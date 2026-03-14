/**
 * pybind11 bindings for VHGT OptiX extension.
 *
 * Exposes the C API functions to Python, accepting PyTorch tensor
 * data pointers directly (zero-copy interop).
 */

#include <torch/torch.h>
#include <torch/python.h>
#include <pybind11/pybind11.h>
#include <string>

namespace py = pybind11;

// C API declarations (defined in vhgt_optix.cu)
extern "C" {
    void vhgt_optix_init(const char* ptx_path);
    void vhgt_optix_cleanup();
    int  vhgt_optix_is_initialized();
    int  vhgt_optix_get_compute_capability();
    int  vhgt_optix_has_ser();
    int  vhgt_optix_has_omm();
    int  vhgt_optix_has_coop_vec();

    void* vhgt_heightfield_create();
    void  vhgt_heightfield_destroy(void* hf);
    void  vhgt_heightfield_build(void* hf,
              const float* d_freqs, const float* d_amps, const float* d_phases,
              const float* d_coeff_x, const float* d_coeff_y,
              int n_waves, int mesh_resolution);
    void  vhgt_heightfield_update(void* hf,
              const float* d_freqs, const float* d_amps, const float* d_phases,
              const float* d_coeff_x, const float* d_coeff_y,
              int n_waves, int refit_bvh);
    unsigned long long vhgt_heightfield_get_handle(void* hf);

    void vhgt_generate_tile(void* hf, float* d_tile_output,
             int tile_row_start, int tile_rows,
             int out_features, int in_features, float scale, int use_ser);
    void vhgt_fused_linear(void* hf, const float* d_input, float* d_output,
             int out_features, int in_features, float scale);
}


// Heightfield wrapper class for Python
class PyHeightfield {
    void* handle;
public:
    PyHeightfield() : handle(vhgt_heightfield_create()) {}
    ~PyHeightfield() { if (handle) vhgt_heightfield_destroy(handle); }

    // Non-copyable
    PyHeightfield(const PyHeightfield&) = delete;
    PyHeightfield& operator=(const PyHeightfield&) = delete;

    void build(torch::Tensor freqs, torch::Tensor amps, torch::Tensor phases,
               torch::Tensor coeff_x, torch::Tensor coeff_y, int mesh_resolution) {
        TORCH_CHECK(freqs.is_cuda(), "freqs must be CUDA tensor");
        TORCH_CHECK(amps.is_cuda(), "amps must be CUDA tensor");
        TORCH_CHECK(phases.is_cuda(), "phases must be CUDA tensor");
        TORCH_CHECK(coeff_x.is_cuda(), "coeff_x must be CUDA tensor");
        TORCH_CHECK(coeff_y.is_cuda(), "coeff_y must be CUDA tensor");

        int n_waves = freqs.size(0);
        vhgt_heightfield_build(handle,
            freqs.data_ptr<float>(), amps.data_ptr<float>(), phases.data_ptr<float>(),
            coeff_x.data_ptr<float>(), coeff_y.data_ptr<float>(),
            n_waves, mesh_resolution);
    }

    void update(torch::Tensor freqs, torch::Tensor amps, torch::Tensor phases,
                torch::Tensor coeff_x, torch::Tensor coeff_y, bool refit_bvh) {
        int n_waves = freqs.size(0);
        vhgt_heightfield_update(handle,
            freqs.data_ptr<float>(), amps.data_ptr<float>(), phases.data_ptr<float>(),
            coeff_x.data_ptr<float>(), coeff_y.data_ptr<float>(),
            n_waves, refit_bvh ? 1 : 0);
    }

    void generate_tile(torch::Tensor tile_output,
                       int tile_row_start, int tile_rows,
                       int out_features, int in_features,
                       float scale, bool use_ser) {
        TORCH_CHECK(tile_output.is_cuda(), "tile_output must be CUDA tensor");
        TORCH_CHECK(tile_output.is_contiguous(), "tile_output must be contiguous");
        vhgt_generate_tile(handle, tile_output.data_ptr<float>(),
                           tile_row_start, tile_rows,
                           out_features, in_features, scale,
                           use_ser ? 1 : 0);
    }

    void fused_linear(torch::Tensor input, torch::Tensor output,
                      int out_features, int in_features, float scale) {
        TORCH_CHECK(input.is_cuda(), "input must be CUDA tensor");
        TORCH_CHECK(output.is_cuda(), "output must be CUDA tensor");
        TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
        TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
        vhgt_fused_linear(handle, input.data_ptr<float>(), output.data_ptr<float>(),
                          out_features, in_features, scale);
    }

    void* raw_handle() { return handle; }
};


PYBIND11_MODULE(vhgt_optix_ext, m) {
    m.doc() = "VHGT OptiX 9.0 RT Core Extension";

    // Context management
    m.def("init", [](const std::string& ptx_path) {
        vhgt_optix_init(ptx_path.c_str());
    }, "Initialize OptiX context and pipeline", py::arg("ptx_path"));

    m.def("cleanup", &vhgt_optix_cleanup, "Destroy OptiX context");
    m.def("is_initialized", []() { return vhgt_optix_is_initialized() != 0; });
    m.def("compute_capability", &vhgt_optix_get_compute_capability);
    m.def("has_ser", []() { return vhgt_optix_has_ser() != 0; });
    m.def("has_omm", []() { return vhgt_optix_has_omm() != 0; });
    m.def("has_coop_vec", []() { return vhgt_optix_has_coop_vec() != 0; });

    // Heightfield class
    py::class_<PyHeightfield>(m, "Heightfield")
        .def(py::init<>())
        .def("build", &PyHeightfield::build,
             py::arg("freqs"), py::arg("amps"), py::arg("phases"),
             py::arg("coeff_x"), py::arg("coeff_y"), py::arg("mesh_resolution"))
        .def("update", &PyHeightfield::update,
             py::arg("freqs"), py::arg("amps"), py::arg("phases"),
             py::arg("coeff_x"), py::arg("coeff_y"), py::arg("refit_bvh"))
        .def("generate_tile", &PyHeightfield::generate_tile,
             py::arg("tile_output"), py::arg("tile_row_start"), py::arg("tile_rows"),
             py::arg("out_features"), py::arg("in_features"), py::arg("scale"),
             py::arg("use_ser") = false)
        .def("fused_linear", &PyHeightfield::fused_linear,
             py::arg("input"), py::arg("output"),
             py::arg("out_features"), py::arg("in_features"), py::arg("scale"));
}
