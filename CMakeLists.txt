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
    # 先定格 CANN 根为普通变量：CANN 的 ascendc.cmake 在 include 过程中会改写
    # ENV{ASCEND_HOME_PATH}（实测 include 后 $ENV 展开的 EXISTS 判假、include 前同款检查通过），
    # 此后只引用 ${CANN_ROOT}，不再触碰任何 $ENV。
    set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
    if(NOT DEFINED SOC_VERSION)
        set(SOC_VERSION "ascend950pr_9599" CACHE STRING "SoC version for ascendc fatbin build")
    endif()
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
        if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
        else()
            set(ASCEND_CANN_PACKAGE_PATH "${CANN_ROOT}")
        endif()
    endif()
    set(ASCENDC_CMAKE "${CANN_ROOT}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    if(NOT EXISTS ${ASCENDC_CMAKE})
        message(FATAL_ERROR "${ASCENDC_CMAKE} not found, check CANN(>=9.2.1) install")
    endif()
    include(${ASCENDC_CMAKE})

    # asccomm 唯一来源：CANN 标准落位（对齐官方 asc-comm scripts/package/build_package.sh 布局）——
    #   $ASCEND_HOME_PATH/asc/include/comm_api/aicore/asccomm（公共头）
    #   $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/asccomm（impl 树，asccomm.h 相对回溯依赖）
    # beta.1 未随包，按布局手工放置两棵树；另补 ${CANN_ROOT}/include 供
    # asc/include/c_api/defs/type.h 依赖的 version/asc_devkit_version.h（beta 包只在 include/version/）。
    set(ASCCOMM_INC "${CANN_ROOT}/asc/include/comm_api/aicore")
    if(NOT EXISTS "${ASCCOMM_INC}/asccomm/asccomm.h")
        message(FATAL_ERROR "asccomm/asccomm.h not found: ${ASCCOMM_INC}/asccomm/asccomm.h\n"
            "按 CANN 标准布局放置（对齐 asc-comm scripts/package/build_package.sh）：\n"
            "  cp -r <asc-comm>/include/aicore/asccomm $ASCEND_HOME_PATH/asc/include/comm_api/aicore/\n"
            "  cp -r <asc-comm>/src/aicore/asccomm     $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/")
    endif()

    ascendc_fatbin_library(kvc_kernel
${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel/kvc_scatter_rows_alllayer.cpp
${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel/dsa_gather_rmt.cpp
    )
    if(COMMAND ascendc_include_directories)
        ascendc_include_directories(kvc_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel
            ${ASCCOMM_INC}
            ${CANN_ROOT}/include
        )
    else()
        target_include_directories(kvc_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel
            ${ASCCOMM_INC}
            ${CANN_ROOT}/include
        )
    endif()
endif()
