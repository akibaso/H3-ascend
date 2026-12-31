if(NOT DEFINED CANN_ROOT)
    if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}" CACHE PATH "Ascend CANN package root")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann" CACHE PATH "Ascend CANN package root")
    endif()
    if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
        set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux")
    else()
        set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}")
    endif()
endif()

set(CMAKE_MODULE_PATH "${CANN_ROOT}/tikcpp/ascendc_kernel_cmake")
include(${CANN_ROOT}/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(h3_kernels SHARED
    h3_convrot256_quant.cpp
    h3_adaln_modulate.cpp
    h3_qknorm_mrope_bnsd.cpp
    h3_bnsd_to_bsnd.cpp
    h3_swiglu_convrot_quant.cpp
    h3_audio_ops.cpp
    h3_flash_attn2.cpp
    h3_sage_attn.cpp
)

ascendc_include_directories(h3_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
