cmake_minimum_required(VERSION 3.22.1)
project(gpt2 CXX)
add_library(gpt2 SHARED gpt2.cpp qwen.cpp jni_bridge.cpp)
set_target_properties(gpt2 PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# Always optimize the math (even in debug builds); OpenMP spreads matmuls over the CPU cores.
target_compile_options(gpt2 PRIVATE -O3 -fopenmp -ffp-contract=fast)
# -static-openmp bundles the OpenMP runtime; 16 KB page alignment is required on newer Android devices.
target_link_options(gpt2 PRIVATE -fopenmp -static-openmp -Wl,-z,max-page-size=16384)
target_link_libraries(gpt2 log)
