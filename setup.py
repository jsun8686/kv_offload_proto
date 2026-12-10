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
    集合，样例15 同款链：CANN devkit 优先（9.3.0 正式随包），beta.1 回退本地拼装树
    （默认 ~/asc-extra/asc，可用 ASC_EXTRA_ROOT 覆盖；须含 include/comm_api/aicore/asccomm
    与兄弟 impl/ 树）。返回真实存在的目录列表；asccomm_host.h 缺失时构建期显性报错。"""
    ascend = os.environ.get("ASCEND_HOME_PATH", "")
    extra = os.environ.get("ASC_EXTRA_ROOT",
                           os.path.join(os.path.expanduser("~"), "asc-extra", "asc"))
    arch = platform.machine() or "aarch64"
    cands = []
    if ascend:
        cands += [
            os.path.join(ascend, "asc", "include", "comm_api", "aicore"),
            os.path.join(ascend, "asc", "include", "comm_api"),
            os.path.join(ascend, arch + "-linux", "pkg_inc"),
            os.path.join(ascend, arch + "-linux", "include"),
            os.path.join(ascend, arch + "-linux", "include", "hcomm"),
            os.path.join(ascend, "include"),
        ]
    cands += [
        os.path.join(extra, "include", "comm_api", "aicore"),
        os.path.join(extra, "include", "comm_api"),
    ]
    dirs = [d for d in cands if os.path.isdir(d)]
    if not any(os.path.isfile(os.path.join(d, "asccomm", "asccomm_host.h")) for d in dirs):
        raise RuntimeError(
            "asccomm/asccomm_host.h not found (cli ext 需要 asc::make_multi_channel_handle)："
            "source CANN set_env.sh 后重试；beta.1 无 asccomm 时按样例15 拼装 toolkit 风格头文件树"
            "（默认 ~/asc-extra/asc，可用 ASC_EXTRA_ROOT 覆盖）")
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
