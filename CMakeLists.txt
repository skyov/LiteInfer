
cmake_minimum_required(VERSION 3.22)

project(LiteInfer
    VERSION 0.1.0
    LANGUAGES CXX CUDA
)

# Provide per-target include paths to clangd and VS Code IntelliSense.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA 标准
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 5060
set(CMAKE_CUDA_ARCHITECTURES 120)

# CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# 算子库
add_library(liteinfer STATIC
    src/cuda/gemm/gemm_naive.cu
    src/cuda/gemm/gemm_coalesced.cu
    src/cuda/activation.cu
    src/cuda/normalization.cu
    src/cuda/softmax.cu
    src/cuda/rope.cu
    src/cuda/quantized_matvec.cu
)

target_include_directories(liteinfer
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(liteinfer
    PUBLIC
        CUDA::cudart
)

# 原有 GEMM 测试
add_executable(test_gemm
    tests/test_gemm.cpp
)

target_link_libraries(test_gemm
    PRIVATE
        liteinfer
)

# Register Tiling 正确性测试
add_executable(test_register
    tests/test_register.cu
)

target_link_libraries(test_register
    PRIVATE
        liteinfer
)
# GEMM Benchmark
add_executable(bench_gemm
    benchmarks/bench_gemm.cu
)

target_link_libraries(bench_gemm
    PRIVATE
        liteinfer
        CUDA::cublas
)
# Memory Coalescing Benchmark
add_executable(bench_memory
    benchmarks/bench_memory.cu
)

target_link_libraries(bench_memory
    PRIVATE
        CUDA::cudart
)
add_executable(bench_bank_conflict
    benchmarks/bench_bank_conflict.cu
)

target_link_libraries(bench_bank_conflict
    PRIVATE
        CUDA::cudart
)
target_sources(liteinfer PRIVATE
    src/cuda/transpose/transpose.cu
)
add_executable(test_transpose
    tests/test_transpose.cu
)

target_link_libraries(test_transpose
    PRIVATE
        liteinfer
)
add_executable(bench_transpose
    benchmarks/bench_transpose.cu
)

target_link_libraries(bench_transpose
    PRIVATE
        liteinfer
)

enable_testing()
add_executable(test_inference_ops tests/test_inference_ops.cu)
target_link_libraries(test_inference_ops PRIVATE liteinfer)
add_test(NAME inference_ops COMMAND test_inference_ops)

# Optional GGUF reader (uses ggml for mixed quantization decoding).
option(LITEINFER_WITH_GGUF "Build the GGUF model loader" OFF)
set(LITEINFER_GGML_ROOT "" CACHE PATH "Path to a local llama.cpp checkout")
if(LITEINFER_WITH_GGUF)
    if(NOT EXISTS "${LITEINFER_GGML_ROOT}/ggml/include/gguf.h")
        message(FATAL_ERROR "Set LITEINFER_GGML_ROOT to a llama.cpp checkout")
    endif()
    find_library(GGML_BASE_LIBRARY NAMES ggml-base
        PATHS "${LITEINFER_GGML_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
    add_library(liteinfer_gguf STATIC src/model/gguf_loader.cpp)
    target_include_directories(liteinfer_gguf PUBLIC
        ${PROJECT_SOURCE_DIR}/include
        "${LITEINFER_GGML_ROOT}/ggml/include")
    target_link_libraries(liteinfer_gguf PUBLIC "${GGML_BASE_LIBRARY}")
    add_executable(model_op_smoke tools/model_op_smoke.cu)
    target_link_libraries(model_op_smoke PRIVATE liteinfer_gguf liteinfer)
    add_executable(inspect_gguf tools/inspect_gguf.cpp)
    target_link_libraries(inspect_gguf PRIVATE liteinfer_gguf)
    add_executable(validate_quantized_matvec tools/validate_quantized_matvec.cu)
    target_link_libraries(validate_quantized_matvec PRIVATE liteinfer_gguf liteinfer)
    find_library(LLAMA_LIBRARY NAMES llama
        PATHS "${LITEINFER_GGML_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
    add_executable(llama_reference tools/llama_reference.cpp)
    target_include_directories(llama_reference PRIVATE "${LITEINFER_GGML_ROOT}/include")
    target_link_libraries(llama_reference PRIVATE liteinfer_gguf CUDA::cudart "${LLAMA_LIBRARY}")
    add_executable(liteinfer_generate src/model/generate.cu)
    target_include_directories(liteinfer_generate PRIVATE "${LITEINFER_GGML_ROOT}/include")
    target_link_libraries(liteinfer_generate PRIVATE liteinfer_gguf liteinfer
        CUDA::cublas "${LLAMA_LIBRARY}")
endif()
