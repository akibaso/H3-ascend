cmake_minimum_required(VERSION 3.16)
project(h3_ascend LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
    set(_DEFAULT_CANN_PKG "$ENV{ASCEND_CANN_PACKAGE_PATH}")
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    if(EXISTS "$ENV{ASCEND_HOME_PATH}/x86_64-linux/include/acl/acl.h")
        set(_DEFAULT_CANN_PKG "$ENV{ASCEND_HOME_PATH}")
    else()
        get_filename_component(_DEFAULT_CANN_PKG "$ENV{ASCEND_HOME_PATH}" DIRECTORY)
    endif()
else()
    set(_DEFAULT_CANN_PKG "/usr/local/Ascend/cann")
endif()

set(ASCEND_CANN_PACKAGE_PATH "${_DEFAULT_CANN_PKG}" CACHE PATH "Ascend CANN package root")
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include/acl/acl.h")
    set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux")
else()
    set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}")
endif()

if(NOT EXISTS "${CANN_ROOT}/include/acl/acl.h")
    message(FATAL_ERROR "acl/acl.h not found under ${CANN_ROOT}/include (set ASCEND_CANN_PACKAGE_PATH or ASCEND_HOME_PATH)")
endif()

set(SOC_VERSION "Ascend310P3" CACHE STRING "Ascend SoC version")
set(RUN_MODE "npu" CACHE STRING "Ascend C run mode")

set(CMAKE_BUILD_RPATH "${CANN_ROOT}/lib64;${CMAKE_BINARY_DIR};${CMAKE_BINARY_DIR}/lib;${CMAKE_BINARY_DIR}/kernels")
set(CMAKE_INSTALL_RPATH "${CANN_ROOT}/lib64")

find_package(Threads REQUIRED)

set(H3_COMMON_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter)
set(H3_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/models
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/aclnnop
)

# ---- Ascend C fused kernels (K1-K8: ConvRot/AdaLN/RoPE/Audio + K7 H3FlashAttn2 + K8 H3SageAttn) ----
add_subdirectory(kernels)

# ---- Core ACL/CANN runtime (NZ-B QMM_V4, K7 H3FlashAttn2 / PFA_V3, SP-2 SDMA, .h3bin mmap loader) ----
add_library(h3_runtime SHARED
    csrc/runtime/acl_env.cpp
    csrc/runtime/op_cache.cpp
    csrc/runtime/p2p_comm.cpp
    csrc/runtime/linear_nz.cpp
    csrc/runtime/attention.cpp
    csrc/runtime/weight_loader.cpp
)
target_include_directories(h3_runtime PUBLIC ${H3_INCLUDE_DIRS})
target_link_directories(h3_runtime PUBLIC ${CANN_ROOT}/lib64)
target_link_libraries(h3_runtime
    PUBLIC
        h3_kernels
        ascendcl
        nnopbase
        opapi
        Threads::Threads
)
target_compile_options(h3_runtime PRIVATE ${H3_COMMON_CXX_FLAGS})

# ---- MiniMax-H3 20B DiT + TokenRefiner + Online Hadamard LoRA ----
add_library(h3_dit SHARED
    csrc/models/h3_dit.cpp
)
target_include_directories(h3_dit PUBLIC ${H3_INCLUDE_DIRS})
target_link_libraries(h3_dit PUBLIC h3_runtime)
target_compile_options(h3_dit PRIVATE ${H3_COMMON_CXX_FLAGS})

# ---- Text Encoder (Qwen3-VL) + Video VAE + Audio VAE ----
add_library(h3_m2 SHARED
    csrc/models/h3_m2_common.cpp
    csrc/models/h3_audio_vae.cpp
    csrc/models/h3_video_vae.cpp
    csrc/models/h3_qwen3vl.cpp
)
target_include_directories(h3_m2 PUBLIC ${H3_INCLUDE_DIRS})
target_link_libraries(h3_m2 PUBLIC h3_runtime ${CMAKE_DL_LIBS})
target_compile_options(h3_m2 PRIVATE ${H3_COMMON_CXX_FLAGS})

# ---- End-to-End Ref2VA / T2VA CLI ----
add_executable(h3_ref2va_cli
    csrc/cli/h3_ref2va_cli.cpp
)
target_include_directories(h3_ref2va_cli PRIVATE ${H3_INCLUDE_DIRS})
target_link_libraries(h3_ref2va_cli PRIVATE h3_dit h3_m2 h3_runtime)
target_compile_options(h3_ref2va_cli PRIVATE ${H3_COMMON_CXX_FLAGS})

# ---- Verification & Numerical Gate Tests ----
add_executable(test_m0_kernels tests/test_m0_kernels.cpp)
target_include_directories(test_m0_kernels PRIVATE ${H3_INCLUDE_DIRS})
target_link_libraries(test_m0_kernels PRIVATE h3_runtime)
target_compile_options(test_m0_kernels PRIVATE ${H3_COMMON_CXX_FLAGS})

add_executable(test_m1_dit tests/test_m1_dit.cpp)
target_include_directories(test_m1_dit PRIVATE ${H3_INCLUDE_DIRS})
target_link_libraries(test_m1_dit PRIVATE h3_dit h3_runtime)
target_compile_options(test_m1_dit PRIVATE ${H3_COMMON_CXX_FLAGS})

add_executable(test_m2_te_vae tests/test_m2_te_vae.cpp)
target_include_directories(test_m2_te_vae PRIVATE ${H3_INCLUDE_DIRS})
target_link_libraries(test_m2_te_vae PRIVATE h3_m2 h3_runtime)
target_compile_options(test_m2_te_vae PRIVATE ${H3_COMMON_CXX_FLAGS})

add_executable(test_p0_fixes tests/test_p0_fixes.cpp)
target_include_directories(test_p0_fixes PRIVATE ${H3_INCLUDE_DIRS})
target_link_libraries(test_p0_fixes PRIVATE h3_m2 h3_runtime)
target_compile_options(test_p0_fixes PRIVATE ${H3_COMMON_CXX_FLAGS})

add_executable(test_h3_flash_attn2 tests/test_h3_flash_attn2.cpp)
target_include_directories(test_h3_flash_attn2 PRIVATE ${H3_INCLUDE_DIRS})
target_link_libraries(test_h3_flash_attn2 PRIVATE h3_runtime)
target_compile_options(test_h3_flash_attn2 PRIVATE ${H3_COMMON_CXX_FLAGS})
