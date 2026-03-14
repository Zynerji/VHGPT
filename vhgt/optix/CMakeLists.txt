cmake_minimum_required(VERSION 3.18)
project(vhgt_optix LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- Find dependencies ---

find_package(CUDAToolkit REQUIRED)

# OptiX SDK
if(NOT DEFINED OptiX_INSTALL_DIR)
    if(EXISTS "/usr/local/optix")
        set(OptiX_INSTALL_DIR "/usr/local/optix")
    elseif(EXISTS "$ENV{HOME}/NVIDIA-OptiX-SDK")
        set(OptiX_INSTALL_DIR "$ENV{HOME}/NVIDIA-OptiX-SDK")
    elseif(EXISTS "/opt/optix")
        set(OptiX_INSTALL_DIR "/opt/optix")
    else()
        message(FATAL_ERROR "OptiX SDK not found. Set OptiX_INSTALL_DIR.")
    endif()
endif()
set(OptiX_INCLUDE_DIR "${OptiX_INSTALL_DIR}/include")
if(NOT EXISTS "${OptiX_INCLUDE_DIR}/optix.h")
    message(FATAL_ERROR "optix.h not found in ${OptiX_INCLUDE_DIR}")
endif()

# PyTorch
execute_process(
    COMMAND python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
find_package(Torch REQUIRED)

# Python + pybind11 (use Python's include/lib directly)
execute_process(
    COMMAND python3 -c "import sysconfig; print(sysconfig.get_path('include'))"
    OUTPUT_VARIABLE PYTHON_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(
    COMMAND python3 -c "import pybind11; print(pybind11.get_include())"
    OUTPUT_VARIABLE PYBIND11_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(
    COMMAND python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    OUTPUT_VARIABLE PYTHON_EXT_SUFFIX OUTPUT_STRIP_TRAILING_WHITESPACE)

# Detect CUDA arch
execute_process(
    COMMAND python3 -c "import torch; print(torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1])"
    OUTPUT_VARIABLE GPU_ARCH OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT GPU_ARCH)
    set(GPU_ARCH "89")  # Default to Ada
endif()
message(STATUS "GPU arch: sm_${GPU_ARCH}")


# --- Compile OptiX device programs to OptiX IR ---
#
# Use --optix-ir instead of -ptx to avoid ptxas running on OptiX intrinsics.
# OptiX IR is the native input format for optixModuleCreate.

set(SHADER_SOURCE "${CMAKE_SOURCE_DIR}/shaders/programs.cu")
set(SHADER_OPTIXIR "${CMAKE_BINARY_DIR}/programs.optixir")

add_custom_command(
    OUTPUT ${SHADER_OPTIXIR}
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE}
        --optix-ir
        -I${OptiX_INCLUDE_DIR}
        -I${CMAKE_SOURCE_DIR}/shaders
        --use_fast_math
        --gpu-architecture=compute_${GPU_ARCH}
        -o ${SHADER_OPTIXIR}
        ${SHADER_SOURCE}
    DEPENDS ${SHADER_SOURCE} ${CMAKE_SOURCE_DIR}/shaders/params.h
    COMMENT "Compiling OptiX device programs to OptiX IR (sm_${GPU_ARCH})"
    VERBATIM
)
add_custom_target(compile_optixir ALL DEPENDS ${SHADER_OPTIXIR})


# --- Build host library ---

add_library(vhgt_optix_host STATIC src/vhgt_optix.cu)
target_include_directories(vhgt_optix_host PUBLIC
    ${OptiX_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/shaders
    ${TORCH_INCLUDE_DIRS}
)
target_link_libraries(vhgt_optix_host CUDA::cuda_driver CUDA::cudart)
set_target_properties(vhgt_optix_host PROPERTIES CUDA_SEPARABLE_COMPILATION ON)


# --- Build Python extension (manual, no pybind11 cmake module) ---

add_library(vhgt_optix_ext SHARED src/binding.cpp)
target_include_directories(vhgt_optix_ext PRIVATE
    ${PYTHON_INCLUDE}
    ${PYBIND11_INCLUDE}
    ${OptiX_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/shaders
    ${TORCH_INCLUDE_DIRS}
)
# libtorch_python.so contains pybind11 type casters for at::Tensor
execute_process(
    COMMAND python3 -c "import torch; import os; print(os.path.join(os.path.dirname(torch.__file__), 'lib', 'libtorch_python.so'))"
    OUTPUT_VARIABLE TORCH_PYTHON_LIB OUTPUT_STRIP_TRAILING_WHITESPACE)

target_link_libraries(vhgt_optix_ext PRIVATE
    vhgt_optix_host
    ${TORCH_LIBRARIES}
    ${TORCH_PYTHON_LIB}
    CUDA::cuda_driver
    CUDA::cudart
)
# Python extension naming: vhgt_optix_ext.cpython-312-x86_64-linux-gnu.so
set_target_properties(vhgt_optix_ext PROPERTIES
    PREFIX ""
    SUFFIX "${PYTHON_EXT_SUFFIX}"
)
add_dependencies(vhgt_optix_ext compile_optixir)


message(STATUS "=== VHGT OptiX Build ===")
message(STATUS "  OptiX:   ${OptiX_INCLUDE_DIR}")
message(STATUS "  CUDA:    ${CUDAToolkit_VERSION}")
message(STATUS "  GPU:     sm_${GPU_ARCH}")
message(STATUS "  Python:  ${PYTHON_INCLUDE}")
message(STATUS "  pybind:  ${PYBIND11_INCLUDE}")
message(STATUS "  Suffix:  ${PYTHON_EXT_SUFFIX}")
