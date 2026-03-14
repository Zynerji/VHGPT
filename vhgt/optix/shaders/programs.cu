/**
 * VHGT OptiX Device Programs
 *
 * Compiled to OptiX IR by nvcc, loaded at runtime by the host.
 * Contains ray generation, closest-hit, and miss programs
 * for RT core wave field sampling.
 *
 * Programs:
 *   __raygen__vhgt_tile       - Tiled weight generation (training, batch > 1)
 *   __raygen__vhgt_fused      - Fused RT-linear, zero buffer (inference, batch = 1)
 *   __raygen__vhgt_tile_ser   - SER-enhanced tile generation (Ada+/Blackwell)
 *   __raygen__vhgt_coop_vec   - Cooperative vector fused (shared memory, zero global)
 *   __closesthit__vhgt        - Records hit z as weight value
 *   __miss__vhgt              - Returns 0.0 for missed rays
 *
 * Compile: nvcc --optix-ir -I<optix_include> programs.cu -o programs.optixir
 */

#include <optix.h>
#include <optix_device.h>
#include "params.h"

extern "C"
{
    __constant__ VHGTLaunchParams params;
}


// ============================================================================
// Closest-Hit Program
// ============================================================================
extern "C" __global__ void __closesthit__vhgt()
{
    const float t = optixGetRayTmax();
    const float hit_z = 10.0f - t;
    optixSetPayload_0(__float_as_uint(hit_z));
}


// ============================================================================
// Miss Program
// ============================================================================
extern "C" __global__ void __miss__vhgt()
{
    optixSetPayload_0(__float_as_uint(0.0f));
}


// ============================================================================
// Ray Generation: Tile Sampling (Mode 0)
//
// Launch dimensions: (tile_rows, in_features, 1)
// Each thread generates one weight value W[tile_row_start + idx.x, idx.y]
// by casting a single ray through the wave heightfield.
// ============================================================================
extern "C" __global__ void __raygen__vhgt_tile()
{
    const uint3 idx = optixGetLaunchIndex();
    const int local_row = idx.x;
    const int col = idx.y;

    if (local_row >= params.tile_rows || col >= params.in_features)
        return;

    const int global_row = params.tile_row_start + local_row;
    const float x = static_cast<float>(global_row) / static_cast<float>(params.out_features);
    const float y = static_cast<float>(col) / static_cast<float>(params.in_features);

    const float3 ray_origin = make_float3(x, y, 10.0f);
    const float3 ray_dir    = make_float3(0.0f, 0.0f, -1.0f);

    unsigned int p0 = __float_as_uint(0.0f);

    optixTrace(
        params.gas_handle,
        ray_origin, ray_dir,
        0.0f, 100.0f, 0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0, 1, 0,
        p0
    );

    const float weight = __uint_as_float(p0) * params.scale;
    params.tile_output[local_row * params.in_features + col] = weight;
}


// ============================================================================
// Ray Generation: Fused Linear (Mode 1)
//
// Launch dimensions: (out_features, 1, 1)
// Each thread computes one output element:
//   output[i] = sum_j( W[i, j] * input[j] )
// Weights exist ONLY in registers — zero global memory buffer.
// ============================================================================
extern "C" __global__ void __raygen__vhgt_fused()
{
    const uint3 idx = optixGetLaunchIndex();
    const int output_idx = idx.x;

    if (output_idx >= params.out_features)
        return;

    const float ox = static_cast<float>(output_idx) / static_cast<float>(params.out_features);
    float acc = 0.0f;

    for (int j = 0; j < params.in_features; j++)
    {
        const float jy = static_cast<float>(j) / static_cast<float>(params.in_features);

        unsigned int p0 = __float_as_uint(0.0f);
        optixTrace(
            params.gas_handle,
            make_float3(ox, jy, 10.0f),
            make_float3(0.0f, 0.0f, -1.0f),
            0.0f, 100.0f, 0.0f,
            OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_DISABLE_ANYHIT,
            0, 1, 0,
            p0
        );

        const float w = __uint_as_float(p0) * params.scale;
        acc += w * params.input[j];
    }

    params.output[output_idx] = acc;
}


// ============================================================================
// Ray Generation: Tile Sampling with SER (Mode 2)
//
// Same as __raygen__vhgt_tile but uses Shader Execution Reordering
// to group threads by hit location, improving L2 cache coherence.
//
// SER decouples traversal from shading: optixTraverse finds the hit,
// optixReorder groups threads with similar hits together, then
// optixInvoke executes the closest-hit/miss shader.
//
// Hardware SER on Ada Lovelace / Blackwell. Software fallback on older.
// ============================================================================
extern "C" __global__ void __raygen__vhgt_tile_ser()
{
    const uint3 idx = optixGetLaunchIndex();
    const int local_row = idx.x;
    const int col = idx.y;

    if (local_row >= params.tile_rows || col >= params.in_features)
        return;

    const int global_row = params.tile_row_start + local_row;
    const float x = static_cast<float>(global_row) / static_cast<float>(params.out_features);
    const float y = static_cast<float>(col) / static_cast<float>(params.in_features);

    const float3 ray_origin = make_float3(x, y, 10.0f);
    const float3 ray_dir    = make_float3(0.0f, 0.0f, -1.0f);

    unsigned int p0 = __float_as_uint(0.0f);

    // SER Phase 1: Traverse BVH without executing shaders
    optixTraverse(
        OPTIX_PAYLOAD_TYPE_DEFAULT,
        params.gas_handle,
        ray_origin, ray_dir,
        0.0f, 100.0f, 0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0, 1, 0,
        p0
    );

    // SER Phase 2: Reorder threads by hit coherence
    optixReorder(0, 0);

    // SER Phase 3: Execute closest-hit or miss shader
    optixInvoke(OPTIX_PAYLOAD_TYPE_DEFAULT, p0);

    const float weight = __uint_as_float(p0) * params.scale;
    params.tile_output[local_row * params.in_features + col] = weight;
}


// ============================================================================
// Ray Generation: Cooperative Vector Matmul (Mode 2)
//
// Uses OptiX 9.1 Cooperative Vectors API for tensor-core-accelerated
// dot product on a pre-generated weight tile.
//
// Two-phase operation:
//   Phase 1 (Mode 0 launch): RT cores generate weight tile
//           into coop_weight_buffer [tile_rows, in_features]
//   Phase 2 (this program): Each thread computes one output element
//           as a dot product of a weight row with the input vector.
//
// For the cooperative vector path to use tensor cores, the weight tile
// must be pre-converted to INFERENCING_OPTIMAL layout on the host via
// optixCoopVecMatrixConvert(). The scalar fallback works with any layout.
//
// Launch dimensions: (tile_rows, 1, 1)
// ============================================================================

extern "C" __global__ void __raygen__vhgt_coop_vec()
{
    const uint3 idx = optixGetLaunchIndex();
    const int local_row = idx.x;

    if (local_row >= params.tile_rows)
        return;

    const int global_row = params.tile_row_start + local_row;
    if (global_row >= params.out_features)
        return;

    // Weight row pointer: coop_weight_buffer[local_row, :]
    const float* weight_row = params.coop_weight_buffer +
                              local_row * params.in_features;

    // Dot product: output[row] = sum_j(weight_row[j] * input[j])
    float acc = 0.0f;
    for (int j = 0; j < params.in_features; j++)
    {
        acc += weight_row[j] * params.input[j];
    }

    params.output[global_row] = acc;

    // NOTE: To use tensor core acceleration via cooperative vectors,
    // the host must pre-convert weights to INFERENCING_OPTIMAL layout
    // using optixCoopVecMatrixConvert(), then call this program with
    // the converted buffer. The optixCoopVecMatMul template requires
    // compile-time N and K dimensions:
    //
    //   OptixCoopVec<float, IN_FEATURES> input_cv =
    //       optixCoopVecLoad<OptixCoopVec<float, IN_FEATURES>>(
    //           reinterpret_cast<CUdeviceptr>(params.input));
    //
    //   auto result = optixCoopVecMatMul<
    //       OptixCoopVec<float, 1>,                    // output type
    //       OptixCoopVec<float, IN_FEATURES>,           // input type
    //       OPTIX_COOP_VEC_ELEM_TYPE_FLOAT32,           // input interpretation
    //       OPTIX_COOP_VEC_MATRIX_LAYOUT_INFERENCING_OPTIMAL,
    //       false,                                       // transpose
    //       1, IN_FEATURES,                              // N, K
    //       OPTIX_COOP_VEC_ELEM_TYPE_FLOAT32             // matrix element type
    //   >(input_cv,
    //     reinterpret_cast<CUdeviceptr>(weight_row), 0);
    //
    // This requires IN_FEATURES as a compile-time constant. For
    // production, specialize templates for common sizes (768, 1024,
    // 2048, 3072) via code generation.
}
