cmake_minimum_required(VERSION 3.22.1)
project(gpt2 C CXX)
add_library(gpt2 SHARED gpt2.cpp lm.cpp lm_q8.cpp jni_bridge.cpp)
# Only the int8 dot-product kernels use the ARMv8.2 dotprod instructions; lm.cpp checks the CPU before calling them.
if(ANDROID_ABI STREQUAL "arm64-v8a")
    set_source_files_properties(lm_q8.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
endif()
set_target_properties(gpt2 PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# Always optimize the math (even in debug builds); OpenMP spreads matmuls over the CPU cores.
target_compile_options(gpt2 PRIVATE -O3 -fopenmp -ffp-contract=fast)
# -static-openmp bundles the OpenMP runtime; 16 KB page alignment is required on newer Android devices.
target_link_options(gpt2 PRIVATE -fopenmp -static-openmp -Wl,-z,max-page-size=16384)
target_link_libraries(gpt2 log)

# ---------------------------------------------------------------- picture engine (libimagine.so)
# stable-diffusion.cpp, pinned to one commit, built for the phone's CPU. Kept in its own library so the
# chat engine never depends on it.
include(FetchContent)
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    # The Fold 7's cores all have dot-product and half-precision maths; this makes the picture model several times faster.
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
endif()
# Debug builds (used for the screenshot run) still optimize the engine; unoptimized it would take hours per picture.
foreach(lang C CXX)
    set(CMAKE_${lang}_FLAGS_DEBUG "-O3 -DNDEBUG")
endforeach()
FetchContent_Declare(sdcpp
    GIT_REPOSITORY https://github.com/leejet/stable-diffusion.cpp.git
    GIT_TAG master-902-e6281b6
    GIT_SHALLOW TRUE
    GIT_SUBMODULES ggml)
FetchContent_GetProperties(sdcpp)
if(NOT sdcpp_POPULATED)
    FetchContent_Populate(sdcpp)
    add_subdirectory(${sdcpp_SOURCE_DIR} ${sdcpp_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()
add_library(imagine SHARED imagine/imagine_core.cpp imagine/imagine_jni.cpp)
set_target_properties(imagine PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(imagine PRIVATE ${sdcpp_SOURCE_DIR}/include)
target_link_libraries(imagine PRIVATE stable-diffusion log)
target_link_options(imagine PRIVATE -Wl,-z,max-page-size=16384)
