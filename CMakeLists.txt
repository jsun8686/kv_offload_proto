# ----------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# KV offload prototype is licensed under Mulan PSL v2.
# ----------------------------------------------------------------------------------------------------------
# 顶层构建：emsd（通用 C++，无 CANN 依赖）+ kvc 内核（fatbin，需 NPU 机 CANN 环境）。
# pybind 扩展（ems_client._cli / kvops_ext._kvops）走 setup.py（build.sh 统一入口）。
#
# 构建：
#   emsd（资源节点/任意 Linux）：cmake -B build-emsd -D_TARGET=emsd && cmake --build build-emsd
#   内核 fatbin（NPU 机，先 source CANN set_env.sh）：
#       cmake -B build-kernel -D_TARGET=kernel && cmake --build build-kernel
#   SOC_VERSION 默认 ascend950pr_9599（A5），板型确认：npu-smi info -t board -i <id>
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(kv_offload_proto LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED _TARGET)
    set(_TARGET "all" CACHE STRING "build target: emsd | kernel | all")
endif()

if(_TARGET STREQUAL "emsd" OR _TARGET STREQUAL "all")
    add_executable(emsd
        ems/emsd/main.cc
        ems/emsd/ctrl_server.cc
        ems/emsd/hcomm_host.cc
        ems/emsd/pool_mgr.cc
        common/ems_eid.cc
    )
    # include 形如 "common/kv_proto.h"（带前缀）→ 以仓库根为 include 根
    target_include_directories(emsd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(emsd PRIVATE dl pthread)
endif()

if(_TARGET STREQUAL "kernel" OR _TARGET STREQUAL "all")
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ASCEND_HOME_PATH not set, please source CANN set_env.sh first (kernel target)")
    endif()
    if(NOT DEFINED SOC_VERSION)
        set(SOC_VERSION "ascend950pr_9599" CACHE STRING "SoC version for ascendc fatbin build")
    endif()
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
        if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
        else()
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
        endif()
    endif()
    set(ASCENDC_CMAKE "$ENV{ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    if(NOT EXISTS ${ASCENDC_CMAKE})
        message(FATAL_ERROR "${ASCENDC_CMAKE} not found, check CANN(>=9.2.1) install")
    endif()
    include(${ASCENDC_CMAKE})

    # hcomm 头来源（优先级）：
    # 1) CANN 自带 devkit（9.3.0-beta.1+）：$ASCEND_HOME_PATH/asc 含 adv_api/hcomm 与 impl/，与运行时同包配套；
    # 2) 回退 asc-comm 源码仓（旧版 CANN）：configure 期重排为 devkit 兼容布局（映射同官方 build_package.sh）。
    # 两种来源均补 CANN 主 include：asc/include/c_api/defs/type.h 依赖 version/asc_devkit_version.h，
    # 该头只在 $ASCEND_HOME_PATH/include/version/ 下（beta 包未随 asc/ 暴露），须显式加 -I。
    set(HCOMM_INCLUDE_DIRS "")
    if(EXISTS "$ENV{ASCEND_HOME_PATH}/asc/include/adv_api/hcomm/hcomm.h")
        list(APPEND HCOMM_INCLUDE_DIRS "$ENV{ASCEND_HOME_PATH}/asc/include")
    else()
        if(NOT ASC_COMM_ROOT)
            set(ASC_COMM_ROOT "$ENV{HOME}/asc-comm" CACHE PATH "asc-comm source root for hcomm headers")
        endif()
        if(NOT EXISTS ${ASC_COMM_ROOT}/include/aicore/hcomm/hcomm.h)
            message(FATAL_ERROR "no bundled devkit at $ENV{ASCEND_HOME_PATH}/asc, and "
                "${ASC_COMM_ROOT}/include/aicore/hcomm/hcomm.h not found, set -DASC_COMM_ROOT")
        endif()
        # asc-comm 源码布局 → devkit 兼容布局（include/aicore/hcomm→adv_api/hcomm，
        # src/aicore/hcomm→impl/comm_api/aicore/hcomm，hcomm.h 相对回溯在树内闭环）
        set(HCOMM_COMPAT_DIR ${CMAKE_BINARY_DIR}/hcomm_compat)
        file(COPY ${ASC_COMM_ROOT}/include/aicore/hcomm/ DESTINATION ${HCOMM_COMPAT_DIR}/include/adv_api/hcomm)
        file(COPY ${ASC_COMM_ROOT}/src/aicore/hcomm/ DESTINATION ${HCOMM_COMPAT_DIR}/impl/comm_api/aicore/hcomm)
        list(APPEND HCOMM_INCLUDE_DIRS ${HCOMM_COMPAT_DIR}/include)
    endif()
    if(EXISTS "$ENV{ASCEND_HOME_PATH}/include/version/asc_devkit_version.h")
        list(APPEND HCOMM_INCLUDE_DIRS "$ENV{ASCEND_HOME_PATH}/include")
    endif()

ascendc_fatbin_library(kvc_kernel
${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel/kvc_scatter_rows_alllayer.cpp
${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel/dsa_gather_rmt.cpp
    )
    if(COMMAND ascendc_include_directories)
        ascendc_include_directories(kvc_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel
            ${HCOMM_INCLUDE_DIRS}
        )
    else()
        target_include_directories(kvc_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel
            ${HCOMM_INCLUDE_DIRS}
        )
    endif()
endif()
