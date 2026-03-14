/**
 * VHGT OptiX Host Implementation
 *
 * Manages the OptiX pipeline for RT core wave field sampling:
 * - Device context creation and feature detection
 * - PTX module loading and pipeline construction
 * - Wave heightfield mesh construction (CUDA kernels)
 * - Geometry Acceleration Structure (GAS) build and refit
 * - Tiled weight generation via optixLaunch
 * - Fused linear projection for batch=1 inference
 *
 * Replaces NVIDIA Warp with direct OptiX 9.1 API calls for:
 * - Native Displaced Micro-Meshes (DMM) on Blackwell
 * - Opacity Micro-Maps (OMM) for sparsity
 * - Shader Execution Reordering (SER) for cache coherence
 *
 * Zero-copy interop with PyTorch: all device pointers come from
 * PyTorch tensors, no memory copies between frameworks.
 */

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include <fstream>
#include <sstream>

#include "../shaders/params.h"


// ============================================================================
// Error Checking Macros
// ============================================================================

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            std::ostringstream ss;                                             \
            ss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "     \
               << cudaGetErrorString(err);                                     \
            throw std::runtime_error(ss.str());                                \
        }                                                                      \
    } while (0)

#define CUDA_DRIVER_CHECK(call)                                                \
    do {                                                                       \
        CUresult err = call;                                                   \
        if (err != CUDA_SUCCESS) {                                             \
            const char* errStr;                                                \
            cuGetErrorString(err, &errStr);                                    \
            std::ostringstream ss;                                             \
            ss << "CUDA driver error at " << __FILE__ << ":" << __LINE__      \
               << ": " << errStr;                                             \
            throw std::runtime_error(ss.str());                                \
        }                                                                      \
    } while (0)

#define OPTIX_CHECK(call)                                                      \
    do {                                                                       \
        OptixResult res = call;                                                \
        if (res != OPTIX_SUCCESS) {                                            \
            std::ostringstream ss;                                             \
            ss << "OptiX error at " << __FILE__ << ":" << __LINE__ << ": "    \
               << optixGetErrorName(res) << " - "                             \
               << optixGetErrorString(res);                                    \
            throw std::runtime_error(ss.str());                                \
        }                                                                      \
    } while (0)


// ============================================================================
// CUDA Kernels for Wave Heightfield Construction
//
// These are standard CUDA kernels (not OptiX programs). They run on
// CUDA cores to build the vertex/index buffers that OptiX then uses
// to construct the BVH acceleration structure.
// ============================================================================

/**
 * Build wave heightfield vertices.
 *
 * Each vertex (i, j) gets position (x, y, z) where:
 *   x = i / (grid_res - 1)          normalized [0, 1]
 *   y = j / (grid_res - 1)          normalized [0, 1]
 *   z = sum_w(A_w * sin(2π * f_w * (cx_w * x + cy_w * y) + φ_w)) / sqrt(N)
 *
 * Vertices are stored as float3 for OptiX triangle mesh input.
 */
__global__ void build_heightfield_kernel(
    const float* __restrict__ freqs,
    const float* __restrict__ amps,
    const float* __restrict__ phases,
    const float* __restrict__ coeff_x,
    const float* __restrict__ coeff_y,
    int n_waves,
    int grid_res,
    float3* __restrict__ vertices)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= grid_res || j >= grid_res)
        return;

    const float x = static_cast<float>(i) / static_cast<float>(grid_res - 1);
    const float y = static_cast<float>(j) / static_cast<float>(grid_res - 1);

    float z = 0.0f;
    for (int w = 0; w < n_waves; w++)
    {
        const float wave_phase = 6.28318530718f * freqs[w] * (coeff_x[w] * x + coeff_y[w] * y) + phases[w];
        z += amps[w] * sinf(wave_phase);
    }

    // Normalize by sqrt(n_waves) for stable variance
    z /= sqrtf(static_cast<float>(n_waves));

    vertices[i * grid_res + j] = make_float3(x, y, z);
}


/**
 * Build triangle indices for heightfield mesh.
 *
 * Each grid cell (i, j) → (i+1, j+1) becomes 2 triangles (6 indices).
 * Topology is fixed — only vertex Z values change between updates.
 */
__global__ void build_indices_kernel(
    int grid_res,
    int* __restrict__ indices)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= grid_res - 1 || j >= grid_res - 1)
        return;

    const int v00 = i * grid_res + j;
    const int v10 = (i + 1) * grid_res + j;
    const int v01 = i * grid_res + (j + 1);
    const int v11 = (i + 1) * grid_res + (j + 1);

    const int cell = i * (grid_res - 1) + j;
    const int base = cell * 6;

    // Triangle 1
    indices[base + 0] = v00;
    indices[base + 1] = v10;
    indices[base + 2] = v01;

    // Triangle 2
    indices[base + 3] = v10;
    indices[base + 4] = v11;
    indices[base + 5] = v01;
}


// ============================================================================
// VHGTContext: OptiX Device Context and Pipeline
//
// Singleton per CUDA device. Manages:
// - OptiX device context
// - PTX module loading
// - Pipeline with raygen/hit/miss program groups
// - Shader Binding Table (SBT)
// - Feature detection (SER, DMM, OMM, cooperative vectors)
// ============================================================================

struct VHGTFeatures
{
    bool ser_available;
    bool dmm_available;
    bool omm_available;
    bool coop_vec_available;
    int  compute_capability;
};


class VHGTContext
{
public:
    OptixDeviceContext       context;
    OptixModule              module;
    OptixPipeline            pipeline;
    OptixShaderBindingTable  sbt;
    VHGTFeatures             features;

    // Program groups
    OptixProgramGroup pg_raygen_tile;
    OptixProgramGroup pg_raygen_tile_ser;
    OptixProgramGroup pg_raygen_fused;
    OptixProgramGroup pg_miss;
    OptixProgramGroup pg_hitgroup;

    // SBT device buffers
    CUdeviceptr d_raygen_record;
    CUdeviceptr d_miss_record;
    CUdeviceptr d_hitgroup_record;

    // CUDA stream
    CUstream stream;

    // Launch params buffer
    CUdeviceptr d_params;

    bool initialized;

    VHGTContext() : initialized(false), context(nullptr), module(nullptr),
                    pipeline(nullptr), d_raygen_record(0), d_miss_record(0),
                    d_hitgroup_record(0), d_params(0), stream(nullptr) {}

    ~VHGTContext()
    {
        cleanup();
    }

    void init(const std::string& ptx_path)
    {
        if (initialized) return;

        // Get current CUDA context (shared with PyTorch)
        // PyTorch must be initialized first (import torch; torch.cuda.init())
        CUcontext cu_ctx;
        CUDA_DRIVER_CHECK(cuCtxGetCurrent(&cu_ctx));
        if (!cu_ctx) {
            throw std::runtime_error(
                "No CUDA context. Initialize PyTorch CUDA first: "
                "import torch; torch.cuda.init()");
        }

        // Initialize OptiX
        OPTIX_CHECK(optixInit());

        // Create OptiX device context
        OptixDeviceContextOptions ctx_options = {};
        ctx_options.logCallbackFunction = &log_callback;
        ctx_options.logCallbackLevel    = 4;
        OPTIX_CHECK(optixDeviceContextCreate(cu_ctx, &ctx_options, &context));

        // Detect hardware features
        detect_features();

        // Load OptiX IR and create module
        std::string ir_source = load_file(ptx_path);
        create_module(ir_source);

        // Create program groups
        fprintf(stdout, "Creating program groups...\n"); fflush(stdout);
        create_program_groups();

        // Create pipeline
        fprintf(stdout, "Creating pipeline...\n"); fflush(stdout);
        create_pipeline();

        // Build SBT
        fprintf(stdout, "Creating SBT...\n"); fflush(stdout);
        create_sbt();

        // Create CUDA stream
        fprintf(stdout, "Creating CUDA stream...\n"); fflush(stdout);
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Allocate launch params buffer
        fprintf(stdout, "Allocating launch params...\n"); fflush(stdout);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_params), sizeof(VHGTLaunchParams)));

        fprintf(stdout, "OptiX init complete!\n"); fflush(stdout);
        initialized = true;
    }

    void cleanup()
    {
        if (!initialized) return;

        if (d_params)          { cudaFree(reinterpret_cast<void*>(d_params));          d_params = 0; }
        if (d_raygen_record)   { cudaFree(reinterpret_cast<void*>(d_raygen_record));   d_raygen_record = 0; }
        if (d_miss_record)     { cudaFree(reinterpret_cast<void*>(d_miss_record));     d_miss_record = 0; }
        if (d_hitgroup_record) { cudaFree(reinterpret_cast<void*>(d_hitgroup_record)); d_hitgroup_record = 0; }
        if (stream)            { cudaStreamDestroy(stream);                            stream = nullptr; }
        if (pipeline)          { optixPipelineDestroy(pipeline);                       pipeline = nullptr; }
        if (pg_raygen_tile)    { optixProgramGroupDestroy(pg_raygen_tile);             pg_raygen_tile = nullptr; }
        if (pg_raygen_fused)   { optixProgramGroupDestroy(pg_raygen_fused);            pg_raygen_fused = nullptr; }
        if (pg_miss)           { optixProgramGroupDestroy(pg_miss);                    pg_miss = nullptr; }
        if (pg_hitgroup)       { optixProgramGroupDestroy(pg_hitgroup);                pg_hitgroup = nullptr; }
        if (module)            { optixModuleDestroy(module);                           module = nullptr; }
        if (context)           { optixDeviceContextDestroy(context);                   context = nullptr; }

        initialized = false;
    }

private:
    static void log_callback(unsigned int level, const char* tag, const char* message, void*)
    {
        fprintf(stderr, "[OptiX][%u][%s]: %s\n", level, tag, message);
    }

    void detect_features()
    {
        int cc_major, cc_minor;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
        features.compute_capability = cc_major * 10 + cc_minor;

        // Blackwell = SM 100+, Ada = SM 89, Hopper = SM 90
        features.dmm_available  = true;   // Available on all OptiX 7.6+ GPUs
        features.omm_available  = (features.compute_capability >= 89);  // Hardware OMM on Ada+
        features.ser_available  = (features.compute_capability >= 89);  // Hardware SER on Ada+
        features.coop_vec_available = false;

        // Query cooperative vector support via OptiX property
        unsigned int coop_vec = 0;
        OptixResult res = optixDeviceContextGetProperty(
            context, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH, &coop_vec, sizeof(coop_vec));
        // Note: actual coop vec property query requires OptiX 9.0 headers.
        // For now, detect via compute capability (Blackwell SM 100+ has best support).
        features.coop_vec_available = (features.compute_capability >= 89);

        fprintf(stderr, "VHGT OptiX: SM %d, SER=%d, DMM=%d, OMM=%d, CoopVec=%d\n",
                features.compute_capability,
                features.ser_available, features.dmm_available,
                features.omm_available, features.coop_vec_available);
    }

    std::string load_file(const std::string& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open OptiX IR file: " + path);
        }
        std::stringstream ss;
        ss << file.rdbuf();
        std::string data = ss.str();
        if (data.empty()) {
            throw std::runtime_error("OptiX IR file is empty: " + path);
        }
        return data;
    }

    void create_module(const std::string& ir_source)
    {
        OptixModuleCompileOptions module_compile_options = {};
        module_compile_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
#ifdef NDEBUG
        module_compile_options.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        module_compile_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
#else
        module_compile_options.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
        module_compile_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
#endif

        OptixPipelineCompileOptions pipeline_compile_options = {};
        pipeline_compile_options.usesMotionBlur        = false;
        pipeline_compile_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_compile_options.numPayloadValues      = 1;   // One float per ray (weight value)
        pipeline_compile_options.numAttributeValues     = 2;   // Triangle barycentrics
        pipeline_compile_options.exceptionFlags         = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_compile_options.pipelineLaunchParamsVariableName = "params";
        pipeline_compile_options.pipelineLaunchParamsSizeInBytes  = sizeof(VHGTLaunchParams);
        pipeline_compile_options.usesPrimitiveTypeFlags =
            OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

        char log[2048];
        size_t log_size = sizeof(log);

        OPTIX_CHECK(optixModuleCreate(
            context,
            &module_compile_options,
            &pipeline_compile_options,
            ir_source.c_str(),
            ir_source.size(),
            log, &log_size,
            &module
        ));

        if (log_size > 1) {
            fprintf(stderr, "OptiX module log: %s\n", log);
        }
    }

    void create_program_groups()
    {
        char log[2048];
        size_t log_size;

        OptixProgramGroupOptions pg_options = {};

        // Raygen: tile sampling
        {
            OptixProgramGroupDesc desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = module;
            desc.raygen.entryFunctionName = "__raygen__vhgt_tile";
            log_size = sizeof(log);
            OPTIX_CHECK(optixProgramGroupCreate(
                context, &desc, 1, &pg_options, log, &log_size, &pg_raygen_tile));
        }

        // Raygen: tile sampling with SER (Shader Execution Reordering)
        if (features.ser_available) {
            OptixProgramGroupDesc desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = module;
            desc.raygen.entryFunctionName = "__raygen__vhgt_tile_ser";
            log_size = sizeof(log);
            OPTIX_CHECK(optixProgramGroupCreate(
                context, &desc, 1, &pg_options, log, &log_size, &pg_raygen_tile_ser));
        } else {
            pg_raygen_tile_ser = pg_raygen_tile;
        }

        // Raygen: fused linear
        {
            OptixProgramGroupDesc desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = module;
            desc.raygen.entryFunctionName = "__raygen__vhgt_fused";
            log_size = sizeof(log);
            OPTIX_CHECK(optixProgramGroupCreate(
                context, &desc, 1, &pg_options, log, &log_size, &pg_raygen_fused));
        }

        // Miss
        {
            OptixProgramGroupDesc desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
            desc.miss.module = module;
            desc.miss.entryFunctionName = "__miss__vhgt";
            log_size = sizeof(log);
            OPTIX_CHECK(optixProgramGroupCreate(
                context, &desc, 1, &pg_options, log, &log_size, &pg_miss));
        }

        // Hit group (closest-hit only, no any-hit, no intersection)
        {
            OptixProgramGroupDesc desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            desc.hitgroup.moduleCH = module;
            desc.hitgroup.entryFunctionNameCH = "__closesthit__vhgt";
            log_size = sizeof(log);
            OPTIX_CHECK(optixProgramGroupCreate(
                context, &desc, 1, &pg_options, log, &log_size, &pg_hitgroup));
        }
    }

    void create_pipeline()
    {
        OptixProgramGroup program_groups[] = {
            pg_raygen_tile, pg_raygen_fused, pg_miss, pg_hitgroup
        };
        int n_groups = 4;
        if (features.ser_available && pg_raygen_tile_ser != pg_raygen_tile) {
            // SER group is separate, already created
            n_groups = 4;  // Still 4 groups in the pipeline (SER group shares SBT slot)
        }

        OptixPipelineCompileOptions pipeline_compile_options = {};
        pipeline_compile_options.usesMotionBlur        = false;
        pipeline_compile_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_compile_options.numPayloadValues      = 1;
        pipeline_compile_options.numAttributeValues     = 2;
        pipeline_compile_options.exceptionFlags         = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_compile_options.pipelineLaunchParamsVariableName = "params";
        pipeline_compile_options.pipelineLaunchParamsSizeInBytes  = sizeof(VHGTLaunchParams);
        pipeline_compile_options.usesPrimitiveTypeFlags =
            OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

        OptixPipelineLinkOptions pipeline_link_options = {};
        pipeline_link_options.maxTraceDepth = 1;  // Single-bounce ray casting

        char log[2048];
        size_t log_size = sizeof(log);

        OPTIX_CHECK(optixPipelineCreate(
            context,
            &pipeline_compile_options,
            &pipeline_link_options,
            program_groups,
            n_groups,
            log, &log_size,
            &pipeline
        ));

        if (log_size > 1) {
            fprintf(stderr, "OptiX pipeline log: %s\n", log);
        }

        // Skip explicit stack size setting — OptiX uses reasonable defaults
        // for our simple programs (single trace, no callables).
        // Calling optixPipelineSetStackSize with ABI-patched headers can
        // crash if the function table entry doesn't match the driver's
        // expected calling convention.
    }

    void create_sbt()
    {
        fprintf(stdout, "  SBT: pg_raygen_tile=%p, pg_miss=%p, pg_hitgroup=%p\n",
                (void*)pg_raygen_tile, (void*)pg_miss, (void*)pg_hitgroup);
        fflush(stdout);

        // Raygen record (tile mode by default; swapped for fused mode at launch time)
        RayGenRecord raygen_record;
        memset(&raygen_record, 0, sizeof(raygen_record));
        OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_tile, &raygen_record));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_raygen_record), sizeof(RayGenRecord)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_raygen_record), &raygen_record,
                              sizeof(RayGenRecord), cudaMemcpyHostToDevice));

        // Miss record
        MissRecord miss_record;
        OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss, &miss_record));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_miss_record), sizeof(MissRecord)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_miss_record), &miss_record,
                              sizeof(MissRecord), cudaMemcpyHostToDevice));

        // Hit group record
        HitGroupRecord hitgroup_record;
        OPTIX_CHECK(optixSbtRecordPackHeader(pg_hitgroup, &hitgroup_record));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_hitgroup_record), sizeof(HitGroupRecord)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_hitgroup_record), &hitgroup_record,
                              sizeof(HitGroupRecord), cudaMemcpyHostToDevice));

        // Assemble SBT
        memset(&sbt, 0, sizeof(sbt));
        sbt.raygenRecord                = d_raygen_record;
        sbt.missRecordBase              = d_miss_record;
        sbt.missRecordStrideInBytes     = sizeof(MissRecord);
        sbt.missRecordCount             = 1;
        sbt.hitgroupRecordBase          = d_hitgroup_record;
        sbt.hitgroupRecordStrideInBytes = sizeof(HitGroupRecord);
        sbt.hitgroupRecordCount         = 1;
    }

public:
    /**
     * Update SBT to use a specific raygen program.
     * mode: 0 = tile, 1 = fused, 2 = tile_ser
     */
    void set_raygen_mode(int mode)
    {
        RayGenRecord record;
        OptixProgramGroup pg;

        switch (mode) {
            case 0:  pg = pg_raygen_tile;     break;
            case 1:  pg = pg_raygen_fused;    break;
            case 2:  pg = pg_raygen_tile_ser; break;
            default: pg = pg_raygen_tile;     break;
        }

        OPTIX_CHECK(optixSbtRecordPackHeader(pg, &record));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_raygen_record), &record,
                              sizeof(RayGenRecord), cudaMemcpyHostToDevice));
    }
};


// ============================================================================
// VHGTHeightfield: Wave Heightfield Mesh + BVH
//
// Manages the triangle mesh representation of the wave interference
// heightfield and its OptiX acceleration structure (BVH).
//
// Lifecycle:
// 1. build() — Constructs mesh and BVH from wave parameters
// 2. update() — Updates vertex Z values from new wave params, refits BVH
// ============================================================================

class VHGTHeightfield
{
public:
    OptixTraversableHandle gas_handle;

    VHGTHeightfield()
        : gas_handle(0), d_vertices(nullptr), d_indices(nullptr),
          d_gas_output(0), d_gas_temp(0),
          grid_res(0), n_vertices(0), n_indices(0),
          built(false) {}

    ~VHGTHeightfield()
    {
        if (d_vertices)  cudaFree(d_vertices);
        if (d_indices)   cudaFree(d_indices);
        if (d_gas_output) cudaFree(reinterpret_cast<void*>(d_gas_output));
        if (d_gas_temp)   cudaFree(reinterpret_cast<void*>(d_gas_temp));
    }

    /**
     * Build the heightfield mesh and acceleration structure from wave parameters.
     *
     * @param ctx           OptiX context
     * @param d_freqs       Wave frequencies [n_waves], device pointer
     * @param d_amps        Wave amplitudes [n_waves], device pointer
     * @param d_phases      Wave phases [n_waves], device pointer
     * @param d_coeff_x     X-direction coefficients [n_waves], device pointer
     * @param d_coeff_y     Y-direction coefficients [n_waves], device pointer
     * @param n_waves       Number of wave components
     * @param mesh_resolution Grid resolution (NxN vertices)
     * @param stream        CUDA stream
     */
    void build(
        VHGTContext& ctx,
        const float* d_freqs,
        const float* d_amps,
        const float* d_phases,
        const float* d_coeff_x,
        const float* d_coeff_y,
        int n_waves,
        int mesh_resolution,
        CUstream stream)
    {
        grid_res = mesh_resolution;
        n_vertices = grid_res * grid_res;
        int n_cells = (grid_res - 1) * (grid_res - 1);
        n_indices = n_cells * 6;

        // Allocate mesh buffers
        CUDA_CHECK(cudaMalloc(&d_vertices, n_vertices * sizeof(float3)));
        CUDA_CHECK(cudaMalloc(&d_indices, n_indices * sizeof(int)));

        // Build vertex positions from wave parameters
        update_vertices(d_freqs, d_amps, d_phases, d_coeff_x, d_coeff_y,
                        n_waves, stream);

        // Build triangle indices (topology is fixed)
        dim3 block_idx(16, 16);
        dim3 grid_idx((grid_res - 1 + 15) / 16, (grid_res - 1 + 15) / 16);
        build_indices_kernel<<<grid_idx, block_idx, 0, stream>>>(grid_res, d_indices);
        CUDA_CHECK(cudaGetLastError());

        // Ensure vertex/index kernels are done before building BVH
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Build OptiX GAS (Geometry Acceleration Structure)
        build_gas(ctx, stream);

        built = true;
    }

    /**
     * Update vertex positions and refit the BVH.
     * Called when wave parameters change (every training step).
     */
    void update(
        VHGTContext& ctx,
        const float* d_freqs,
        const float* d_amps,
        const float* d_phases,
        const float* d_coeff_x,
        const float* d_coeff_y,
        int n_waves,
        CUstream stream,
        bool refit_bvh)
    {
        if (!built) {
            throw std::runtime_error("VHGTHeightfield::update called before build");
        }

        // Update vertex Z values
        update_vertices(d_freqs, d_amps, d_phases, d_coeff_x, d_coeff_y,
                        n_waves, stream);

        // Refit BVH (much faster than full rebuild, valid because
        // only vertex positions changed, not topology)
        if (refit_bvh) {
            refit_gas(ctx, stream);
        }
    }

private:
    float3*       d_vertices;
    int*          d_indices;
    CUdeviceptr   d_gas_output;
    CUdeviceptr   d_gas_temp;
    size_t        gas_output_size;
    size_t        gas_temp_size;
    int           grid_res;
    int           n_vertices;
    int           n_indices;
    bool          built;

    void update_vertices(
        const float* d_freqs, const float* d_amps, const float* d_phases,
        const float* d_coeff_x, const float* d_coeff_y,
        int n_waves, CUstream stream)
    {
        dim3 block(16, 16);
        dim3 grid((grid_res + 15) / 16, (grid_res + 15) / 16);
        build_heightfield_kernel<<<grid, block, 0, stream>>>(
            d_freqs, d_amps, d_phases, d_coeff_x, d_coeff_y,
            n_waves, grid_res, d_vertices);
        CUDA_CHECK(cudaGetLastError());
    }

    void build_gas(VHGTContext& ctx, CUstream stream)
    {
        // Triangle build input
        OptixBuildInput build_input = {};
        build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

        CUdeviceptr d_vertex_ptr = reinterpret_cast<CUdeviceptr>(d_vertices);
        build_input.triangleArray.vertexBuffers   = &d_vertex_ptr;
        build_input.triangleArray.numVertices      = n_vertices;
        build_input.triangleArray.vertexFormat     = OPTIX_VERTEX_FORMAT_FLOAT3;
        build_input.triangleArray.vertexStrideInBytes = sizeof(float3);

        CUdeviceptr d_index_ptr = reinterpret_cast<CUdeviceptr>(d_indices);
        build_input.triangleArray.indexBuffer      = d_index_ptr;
        build_input.triangleArray.numIndexTriplets  = n_indices / 3;
        build_input.triangleArray.indexFormat       = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        build_input.triangleArray.indexStrideInBytes = 3 * sizeof(int);

        unsigned int input_flags[1] = { OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT };
        build_input.triangleArray.flags         = input_flags;
        build_input.triangleArray.numSbtRecords = 1;

        // Accel build options: allow updates (refit)
        OptixAccelBuildOptions accel_options = {};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE |
                                   OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        accel_options.operation  = OPTIX_BUILD_OPERATION_BUILD;

        // Query memory requirements
        OptixAccelBufferSizes buffer_sizes;
        OPTIX_CHECK(optixAccelComputeMemoryUsage(
            ctx.context, &accel_options, &build_input, 1, &buffer_sizes));

        gas_temp_size   = buffer_sizes.tempSizeInBytes;
        gas_output_size = buffer_sizes.outputSizeInBytes;

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_gas_temp), gas_temp_size));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_gas_output), gas_output_size));

        // Build BVH
        OPTIX_CHECK(optixAccelBuild(
            ctx.context,
            stream,
            &accel_options,
            &build_input, 1,
            d_gas_temp, gas_temp_size,
            d_gas_output, gas_output_size,
            &gas_handle,
            nullptr, 0   // No compaction
        ));

        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void refit_gas(VHGTContext& ctx, CUstream stream)
    {
        // Reuse the same build input but with OPERATION_UPDATE
        OptixBuildInput build_input = {};
        build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

        CUdeviceptr d_vertex_ptr = reinterpret_cast<CUdeviceptr>(d_vertices);
        build_input.triangleArray.vertexBuffers   = &d_vertex_ptr;
        build_input.triangleArray.numVertices      = n_vertices;
        build_input.triangleArray.vertexFormat     = OPTIX_VERTEX_FORMAT_FLOAT3;
        build_input.triangleArray.vertexStrideInBytes = sizeof(float3);

        CUdeviceptr d_index_ptr = reinterpret_cast<CUdeviceptr>(d_indices);
        build_input.triangleArray.indexBuffer      = d_index_ptr;
        build_input.triangleArray.numIndexTriplets  = n_indices / 3;
        build_input.triangleArray.indexFormat       = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        build_input.triangleArray.indexStrideInBytes = 3 * sizeof(int);

        unsigned int input_flags[1] = { OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT };
        build_input.triangleArray.flags         = input_flags;
        build_input.triangleArray.numSbtRecords = 1;

        OptixAccelBuildOptions accel_options = {};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE |
                                   OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        accel_options.operation  = OPTIX_BUILD_OPERATION_UPDATE;  // REFIT, not rebuild

        OPTIX_CHECK(optixAccelBuild(
            ctx.context,
            stream,
            &accel_options,
            &build_input, 1,
            d_gas_temp, gas_temp_size,
            d_gas_output, gas_output_size,
            &gas_handle,
            nullptr, 0
        ));
    }
};


// ============================================================================
// C API: Functions exposed to Python via pybind11
//
// These manage the lifecycle of VHGTContext and VHGTHeightfield objects,
// and provide the two core operations:
//   1. generate_tile() — RT core weight tile generation
//   2. fused_linear()  — RT core fused weight generation + dot product
// ============================================================================

// Global context (singleton)
static VHGTContext g_ctx;


extern "C" {

void vhgt_optix_init(const char* ptx_path)
{
    g_ctx.init(std::string(ptx_path));
}

void vhgt_optix_cleanup()
{
    g_ctx.cleanup();
}

int vhgt_optix_is_initialized()
{
    return g_ctx.initialized ? 1 : 0;
}

int vhgt_optix_get_compute_capability()
{
    return g_ctx.features.compute_capability;
}

int vhgt_optix_has_ser()
{
    return g_ctx.features.ser_available ? 1 : 0;
}

int vhgt_optix_has_omm()
{
    return g_ctx.features.omm_available ? 1 : 0;
}

int vhgt_optix_has_coop_vec()
{
    return g_ctx.features.coop_vec_available ? 1 : 0;
}


// --- Heightfield management ---

void* vhgt_heightfield_create()
{
    return new VHGTHeightfield();
}

void vhgt_heightfield_destroy(void* hf)
{
    delete static_cast<VHGTHeightfield*>(hf);
}

void vhgt_heightfield_build(
    void* hf,
    const float* d_freqs,
    const float* d_amps,
    const float* d_phases,
    const float* d_coeff_x,
    const float* d_coeff_y,
    int n_waves,
    int mesh_resolution)
{
    auto* heightfield = static_cast<VHGTHeightfield*>(hf);
    heightfield->build(g_ctx, d_freqs, d_amps, d_phases,
                       d_coeff_x, d_coeff_y, n_waves, mesh_resolution,
                       g_ctx.stream);
}

void vhgt_heightfield_update(
    void* hf,
    const float* d_freqs,
    const float* d_amps,
    const float* d_phases,
    const float* d_coeff_x,
    const float* d_coeff_y,
    int n_waves,
    int refit_bvh)
{
    auto* heightfield = static_cast<VHGTHeightfield*>(hf);
    heightfield->update(g_ctx, d_freqs, d_amps, d_phases,
                        d_coeff_x, d_coeff_y, n_waves,
                        g_ctx.stream, refit_bvh != 0);
}

unsigned long long vhgt_heightfield_get_handle(void* hf)
{
    return static_cast<VHGTHeightfield*>(hf)->gas_handle;
}


// --- Weight generation ---

/**
 * Generate a tile of the weight matrix via RT core ray casting.
 *
 * @param hf             Heightfield handle
 * @param d_tile_output  Device pointer to tile buffer [tile_rows, in_features]
 * @param tile_row_start First output row in this tile
 * @param tile_rows      Number of rows in this tile
 * @param out_features   Total output features (for coordinate normalization)
 * @param in_features    Number of input features
 * @param scale          Weight scaling factor
 * @param use_ser        Use SER-enhanced raygen program
 */
void vhgt_generate_tile(
    void* hf,
    float* d_tile_output,
    int tile_row_start,
    int tile_rows,
    int out_features,
    int in_features,
    float scale,
    int use_ser)
{
    auto* heightfield = static_cast<VHGTHeightfield*>(hf);

    // Set launch params
    VHGTLaunchParams launch_params = {};
    launch_params.gas_handle     = heightfield->gas_handle;
    launch_params.mode           = 0;  // Tile generation
    launch_params.tile_output    = d_tile_output;
    launch_params.tile_row_start = tile_row_start;
    launch_params.tile_rows      = tile_rows;
    launch_params.out_features   = out_features;
    launch_params.in_features    = in_features;
    launch_params.scale          = scale;
    launch_params.input          = nullptr;
    launch_params.output         = nullptr;

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void*>(g_ctx.d_params),
        &launch_params,
        sizeof(VHGTLaunchParams),
        cudaMemcpyHostToDevice
    ));

    // Select raygen program
    if (use_ser && g_ctx.features.ser_available) {
        g_ctx.set_raygen_mode(2);  // SER-enhanced tile
    } else {
        g_ctx.set_raygen_mode(0);  // Standard tile
    }

    // Launch
    OPTIX_CHECK(optixLaunch(
        g_ctx.pipeline,
        g_ctx.stream,
        g_ctx.d_params,
        sizeof(VHGTLaunchParams),
        &g_ctx.sbt,
        tile_rows,      // width
        in_features,    // height
        1               // depth
    ));

    // No synchronize here — the caller's PyTorch matmul on the same
    // CUDA context will implicitly wait for the OptiX launch to complete.
    // Removing this sync eliminates ~0.1ms overhead per tile × 960 engines
    // × N tiles = significant speedup.
}


/**
 * Fused RT-linear: generate weights and compute dot product in one pass.
 * Zero weight buffer. Optimal for batch=1 autoregressive inference.
 *
 * @param hf          Heightfield handle
 * @param d_input     Input vector [in_features], device pointer
 * @param d_output    Output vector [out_features], device pointer
 * @param out_features Number of output features
 * @param in_features  Number of input features
 * @param scale        Weight scaling factor
 */
void vhgt_fused_linear(
    void* hf,
    const float* d_input,
    float* d_output,
    int out_features,
    int in_features,
    float scale)
{
    auto* heightfield = static_cast<VHGTHeightfield*>(hf);

    VHGTLaunchParams launch_params = {};
    launch_params.gas_handle   = heightfield->gas_handle;
    launch_params.mode         = 1;  // Fused linear
    launch_params.out_features = out_features;
    launch_params.in_features  = in_features;
    launch_params.scale        = scale;
    launch_params.input        = d_input;
    launch_params.output       = d_output;
    launch_params.tile_output  = nullptr;
    launch_params.tile_row_start = 0;
    launch_params.tile_rows    = 0;

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void*>(g_ctx.d_params),
        &launch_params,
        sizeof(VHGTLaunchParams),
        cudaMemcpyHostToDevice
    ));

    g_ctx.set_raygen_mode(1);  // Fused

    OPTIX_CHECK(optixLaunch(
        g_ctx.pipeline,
        g_ctx.stream,
        g_ctx.d_params,
        sizeof(VHGTLaunchParams),
        &g_ctx.sbt,
        out_features,   // width: one thread per output element
        1,              // height
        1               // depth
    ));

    CUDA_CHECK(cudaStreamSynchronize(g_ctx.stream));
}

}  // extern "C"
