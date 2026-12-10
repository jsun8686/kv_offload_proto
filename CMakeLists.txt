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

    # asccomm 头来源（内核 asc::asccomm 数据面，样例15 同款链）：
    # 1) CANN devkit（9.3.0 正式随包）：$ASCEND_HOME_PATH/asc/include/comm_api/aicore/asccomm/asccomm.h，
    #    其相对回溯的 impl/ 在 devkit 树内闭环；
    # 2) beta.1 无 asccomm → 本地拼装的 toolkit 风格头文件树（asc-comm 仓拼出，见样例15）：
    #    默认 ~/asc-extra/asc（须含 include/comm_api/aicore/asccomm 与兄弟 impl/ 树），-DASC_EXTRA_ROOT 覆盖。
    # 两种来源均补 CANN 主 include：asc/include/c_api/defs/type.h 依赖 version/asc_devkit_version.h，
    # 该头只在 $ASCEND_HOME_PATH/include/version/ 下（beta 包未随 asc/ 暴露），须显式加 -I。
    set(ASCCOMM_INCLUDE_DIRS "")
    set(ASCCOMM_FOUND OFF)
    if(EXISTS "$ENV{ASCEND_HOME_PATH}/asc/include/comm_api/aicore/asccomm/asccomm.h")
        list(APPEND ASCOMM_INCLUDE_DIRS "$ENV{ASCEND_HOME_PATH}/asc/include/comm_api/aicore")
        set(ASCCOMM_FOUND ON)
    else()
        if(NOT ASC_EXTRA_ROOT)
            set(ASC_EXTRA_ROOT "$ENV{HOME}/asc-extra/asc" CACHE PATH
                "toolkit-style assembled asccomm header tree root (include/ + impl/ siblings)")
        endif()
        if(EXISTS "${ASC_EXTRA_ROOT}/include/comm_api/aicore/asccomm/asccomm.h")
            list(APPEND ASCOMM_INCLUDE_DIRS "${ASC_EXTRA_ROOT}/include/comm_api/aicore")
            set(ASCCOMM_FOUND ON)
        endif()
    endif()
    if(NOT ASCOMM_FOUND)
        message(FATAL_ERROR "asccomm/asccomm.h not found: CANN devkit 无 asccomm（beta.1），且 "
            "拼装树缺 ${ASC_EXTRA_ROOT}/include/comm_api/aicore/asccomm/asccomm.h——按样例15 拼装头"
            "文件树（include/ + impl/ 兄弟布局）或 -DASC_EXTRA_ROOT=<root> 指定")
    endif()
    if(EXISTS "$ENV{ASCEND_HOME_PATH}/include/version/asc_devkit_version.h")
        list(APPEND ASCOMM_INCLUDE_DIRS "$ENV{ASCEND_HOME_PATH}/include")
    endif()

    ascendc_fatbin_library(kvc_kernel
${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel/kvc_scatter_rows_alllayer.cpp
${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel/dsa_gather_rmt.cpp
    )
    if(COMMAND ascendc_include_directories)
        ascendc_include_directories(kvc_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel
            ${ASCCOMM_INCLUDE_DIRS}
        )
    else()
        target_include_directories(kvc_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/kvops/kernel
            ${ASCCOMM_INCLUDE_DIRS}
        )
    endif()
endif()
