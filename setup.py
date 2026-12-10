# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# KV offload prototype is licensed under Mulan PSL v2.
# pybind 扩展打包：ems_client._cli（NPU 侧建链）+ kvops_ext._kvops（AIV launch）。
# 构建需 pybind11（pip install pybind11 setuptools）。
# include 目录使用绝对路径：pip 构建子进程 CWD 不保证为项目根，相对路径会解析失败。

import os
import platform

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ROOT = os.path.dirname(os.path.abspath(__file__))


def _asccomm_host_include_dirs():
    """asc::asccomm host 头（asccomm/asccomm_host.h 及其 hcomm/hccl/acl 依赖链）的 include 根
    集合，只认 CANN 标准落位（对齐 asc-comm scripts/package/build_package.sh 布局）；beta.1
    未随包，须已按布局手工放置（asc/include/comm_api/aicore/asccomm + 兄弟 asc/impl 树）。
    返回真实存在的目录列表；asccomm_host.h 缺失时构建期显性报错。"""
    ascend = os.environ.get("ASCEND_HOME_PATH", "")
    if not ascend:
        raise RuntimeError("ASCEND_HOME_PATH not set: source CANN set_env.sh 后重试（cli ext 编译依赖）")
    arch = platform.machine() or "aarch64"
    cands = [
        os.path.join(ascend, "asc", "include", "comm_api", "aicore"),
        os.path.join(ascend, "asc", "include", "comm_api"),
        os.path.join(ascend, arch + "-linux", "pkg_inc"),
        os.path.join(ascend, arch + "-linux", "include"),
        os.path.join(ascend, arch + "-linux", "include", "hcomm"),
        os.path.join(ascend, "include"),
    ]
    dirs = [d for d in cands if os.path.isdir(d)]
    if not any(os.path.isfile(os.path.join(d, "asccomm", "asccomm_host.h")) for d in dirs):
        raise RuntimeError(
            "asccomm/asccomm_host.h not found (cli ext 需要 asc::make_multi_channel_handle)："
            "按 CANN 标准布局放置（对齐 asc-comm scripts/package/build_package.sh）：\n"
            "  cp -r <asc-comm>/include/aicore/asccomm $ASCEND_HOME_PATH/asc/include/comm_api/aicore/\n"
            "  cp -r <asc-comm>/src/aicore/asccomm     $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/")
    return dirs


setup(
    name="kv_offload_proto",
    version="0.1.0",
    description="XDS KV cache AIV offload prototype (ems_client / kvops_ext / xds)",
    packages=["ems_client", "kvops_ext", "xds"],
    package_dir={"ems_client": "ems/ems_client", "kvops_ext": "kvops/kvops_ext", "xds": "xds"},
    ext_modules=[
        Pybind11Extension(
            "ems_client._cli",
            sources=[os.path.join("ems", "ems_client", "hcomm_cli_ext.cpp"),
                     os.path.join("common", "ems_eid.cc")],
            # 仓库根（common/ems_eid.h 带前缀）+ asccomm host 头链（asccomm/asccomm_host.h
            # 自带 hcomm/hcomm_res.h 全链——ext 不再使用 vendored common/hcomm 头）
            include_dirs=[ROOT] + _asccomm_host_include_dirs(),
            cxx_std=17,
        ),
        Pybind11Extension(
            "kvops_ext._kvops",
            sources=[os.path.join("kvops", "kvops_ext", "kvops_ext.cpp")],
            # include 形如 "kvc_args.h"（无前缀）→ kernel 目录
            include_dirs=[os.path.join(ROOT, "kvops", "kernel")],
            cxx_std=17,
        ),
    ],
    cmdclass={"build_ext": build_ext},
    python_requires=">=3.8",
)
