# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# KV offload prototype is licensed under Mulan PSL v2.
# EmsPool（替换原 mempoolhost.py）：对 xds_offload 提供初始化池 / 行分配 / 批量读写接口。
# 内部：EMS 控制面（建池+建链）+ kvops 批量算子（AIV 直驱，图捕获安全）。
#
# 行分配连续性契约：alloc 优先返回连续行区间（decode 追加行同段延伸），离散段 ≤ 4 兜底
# —— 内核侧 src 行号 = req_host_base[req] + tokenPos 的公式依赖此契约。

import time
from typing import List, Optional

import torch

try:
    from ems_client import EmsClient
except ImportError:  # 本地离线单测（未安装扩展包，NPU 机 pip -e 安装后可用）
    EmsClient = None
try:
    import kvops_ext._kvops as _kvops
except ImportError:  # 本地离线单测（无 NPU 环境）
    _kvops = None
try:
    import ems_client._cli as _cli
except ImportError:
    _cli = None


def _ptr(x) -> int:
    """tensor（含 data_ptr）或已是指针 int → device 地址"""
    if isinstance(x, int):
        return x
    dp = getattr(x, "data_ptr", None)
    if dp is None:
        raise TypeError("expect tensor or int address, got {}".format(type(x)))
    return dp()


class EmsPool:
    """EMS 远端内存池 + 批量读写算子门面（设计文档 §4.2.4 接口语义）。

    对 XDS 的唯一接口面：master 地址传入即可（EmsClient 为内部实现，外部不感知）。
    """

    def __init__(self, master_ip: str, master_port: int, device_id: int, layer_num: int, layer_rows: int,
                 row_bytes: int, stripe_rows: int = 1, acl_lib: str = "libascendcl.so",
                 hcomm_lib: str = "libhcomm.so", rootinfo_path: str = "/etc/hccl_rootinfo.json",
                 timeout_sec: float = 120.0):
        if layer_num < 1 or layer_rows < 1 or row_bytes <= 0 or row_bytes % 128 != 0:
            raise ValueError("invalid pool dims: L={} rows={} rowBytes={}".format(layer_num, layer_rows, row_bytes))
        if EmsClient is None:
            raise RuntimeError("ems_client package not installed (NPU host only)")
        self._ems = EmsClient(master_ip, master_port, timeout_sec)
        self.device_id = device_id
        self.rootinfo_path = rootinfo_path  # EID 自动：device→phyId→rootinfo 匹配（与 emsd 同链路）
        self.layer_num = layer_num
        self.layer_rows = layer_rows
        self.row_bytes = row_bytes
        self.stripe_rows = stripe_rows
        self.acl_lib = acl_lib
        self.hcomm_lib = hcomm_lib
        self.pool = None
        self.node_num = 0
        self.per_layer_seg_rows = 0
        # D2d per-core 多通道句柄：self.mc[g] = 核 g 的 multi_channel_handle（挂独立 endpoint，
        # 独享 Jetty/SQ）；mc_table/seg_base_table 为 launch 用 int64 device 常驻表（建池固化）
        self.mc = []
        self.mc_table = None        # int64 [n_core]，内核 rmtMultiChannels 表
        self.seg_base_table = None  # int64 [node_num]，内核段基址表（scatter 全段路由）
        self._status_base = 0
        self._status_count = 0
        self._status_cursor = 0
        self.last_write_status = None  # 最近一次 batch write 的状态槽（status_diag 用）
        self.last_write_rowcnt = 0      # 最近一次 batch write 的行数（dump 自证）
        # 单次 launch 写行数上限（WJE 深度保护，见 batch_write_alllayers 注释）
        self._write_chunk_rows = 512

    # ── 生命周期 ────────────────────────────────────────────────────────────
    def create_pool(self, hbm_pool_base: int, hbm_pool_size: int, fatbin_path: str,
                    ems_size_bytes: Optional[int] = None, n_channels: int = 1) -> None:
        """EMS 建池（master 打散）→ NPU 侧每核 endpoint（同 EID）→ 注册 HBM 池 → 逐段
        LINK_EXCHANGE（声明 n_channels 条通道，emsd 按需开通）→ 逐段导入远端内存 →
        每核 asc::make_multi_channel_handle（一 handle 覆盖全部段）→ kvops.init。"""
        if _cli is None or _kvops is None:
            raise RuntimeError("kvops_ext / ems_client native ext not installed (NPU host only)")
        if n_channels < 1 or n_channels > 48:
            raise ValueError("n_channels must be in [1,48], got %d" % n_channels)
        self._ems.connect()
        self._ems.ping()  # 建池前连通性自检（失败含 master 地址，便于定位）
        if ems_size_bytes is None:
            ems_size_bytes = self.layer_num * self.layer_rows * self.row_bytes
        self.pool = self._ems.pool_create(ems_size_bytes, self.layer_num, self.layer_rows, self.row_bytes,
                                          self.stripe_rows)
        self.node_num = self.pool.node_num
        self.per_layer_seg_rows = (self.layer_rows + self.node_num - 1) // self.node_num

        # n_cores = 每核并发提交流数（blockDim 口径）：每核独立 endpoint（同 EID，独立 Jetty）
        _cli.init(self.device_id, self.rootinfo_path, self.acl_lib, self.hcomm_lib, n_cores=n_channels)
        _cli.mem_reg(hbm_pool_base, hbm_pool_size, "kv_hbm")
        local_desc = _cli.local_desc()
        mem_desc = _cli.mem_desc()

        self.mc = []
        self.mc_table = None
        self.seg_base_table = None
        try:
            # 先收集 peer 描述并导入远端段内存（endpoint 级注册，与配对波次无关；
            # mem_desc 来自建池应答，import 须先于通道配对——exchangeAllMems 交换依赖）
            peer_descs, ports, tags = [], [], []
            for seg in self.pool.segments:
                # remoteEndpoint 必须是该资源节点（server 侧）的 endpoint 描述——
                # 传本端 local_desc 会让 client 向自己发起建链，channel 永远 READY 不了
                if not seg.ep_desc:
                    raise RuntimeError("seg {} has no endpoint desc (emsd too old?): ctrl={}:{}".format(
                        seg.node_id, seg.ctrl_ip, seg.ctrl_port))
                remote_addr, _size, _t = _cli.mem_import(seg.mem_desc)
                if remote_addr != seg.seg_base:
                    raise RuntimeError("seg base mismatch, node {}: ems={} import={}".format(
                        seg.node_id, seg.seg_base, remote_addr))
                peer_descs.append(seg.ep_desc)
                ports.append(seg.hcomm_listen_port)
                tags.append(seg.channel_tag)

            # D2d 波次建链（镜像样例15 时序）：第 g 波先逐段 LINK_EXCHANGE(channel_count=1)
            # ——emsd 即刻只建本段第 g 条通道（tag_g）——再建该核句柄配对：pending 恒 1↔1，
            # 波内完成再进下一波。旧"一次声明 N + 逐核建句柄"在首波失衡（emsd 批量 N
            # vs client 1）→ ch0 配对 7s FAILED、client 死等（bd>=2 实测）。
            for g in range(n_channels):
                for seg in self.pool.segments:
                    status = self._ems.link_exchange(seg, local_desc, mem_desc, channel_count=1)
                    if status != 0:
                        raise RuntimeError("link_exchange failed on node {} {}: status={}".format(
                            seg.node_id, seg.ctrl_ip, status))
                self.mc.append(_cli.make_mc_core(g, peer_descs, ports, tags))

            # launch 用常驻表（int64 device）：CPU 构造再 .to(dev)（避开 torch_npu 直接在
            # NPU 上建 int64 张量的 internal-format 告警，对齐 export 路径既有纪律）
            dev = torch.device("npu", self.device_id)
            self.mc_table = torch.tensor([int(h) for h in self.mc], dtype=torch.int64).to(dev)
            self.seg_base_table = torch.tensor([int(s.seg_base) for s in self.pool.segments],
                                               dtype=torch.int64).to(dev)

            _kvops.init(self.device_id, fatbin_path)
            # 槽池覆盖：gather 每核 1 槽 + 导出单 launch 每核 1 槽（8× 取整对齐既有口径）
            self._status_count = 8 * max(self.node_num, n_channels)
            self._status_base = _kvops.alloc_status(self._status_count)
        except Exception:
            # 失败回滚（样例15 逆序纪律）：mc 句柄（通道随句柄批量销毁）→ close（MemUnreg×
            # nCore + EndpointDestroy×nCore）——否则进程退出阶段 libhcomm 带活通道清理会 Bus error
            for fn, what in ((_cli.destroy_mc, "destroy_mc"), (_cli.close, "close")):
                try:
                    fn()
                except Exception as de:  # noqa: BLE001
                    print("[pool] warn: rollback {} failed: {}".format(what, de))
            self.mc = []
            self.mc_table = None
            self.seg_base_table = None
            raise

    def next_status(self, slots: int = 1) -> int:
        # 每 block 占 64B 槽（与内核 KvcStatusInit 的 blockIdx*64、KvcStatusFlush 整页 64B 刷写一致）；
        # blockDim>1 时按方法预订 slots 槽（跨 op 复用，上 op 已 wait 完成后其槽可复用）。
        # 环回保护：剩余槽不足时回卷到 0——否则从 cursor 起连续 slots 会写出缓冲尾部
        # （实测症状：1 槽 op 后接 8 槽 op，memset 512B 越界 64B，driver 报 Invalid addr）。
        if self._status_cursor + slots > self._status_count:
            self._status_cursor = 0
        addr = self._status_base + self._status_cursor * 64
        self._status_cursor = (self._status_cursor + slots) % self._status_count
        return addr

    def destroy(self) -> None:
        # 控制面尽力清理：任一阶段失败仅告警不抛出（联调实证：emsd 侧拆池异常时 raise 会
        # 掩盖已通过的 golden 结论并留僵尸状态）。全程阶段计时打印，与 emsd 日志对照定位。
        # 顺序（样例15 逆序纪律）：destroy_mc（通道随句柄批量销毁）→ close（MemUnreg×nCore
        # + EndpointDestroy×nCore，Jetty/SQ/CQ device 资源随 endpoint 真实释放）。
        t0 = time.time()

        def _elap():
            return time.time() - t0

        if _cli is not None:
            if self.mc:
                try:
                    print("[pool] destroy_mc begin (+%.1fs)" % _elap())
                    _cli.destroy_mc()
                    print("[pool] destroy_mc done (+%.1fs)" % _elap())
                except Exception as e:  # noqa: BLE001
                    print("[pool] warn: destroy_mc failed: %s" % e)
            if self.pool is not None:
                try:
                    print("[pool] cli close begin (+%.1fs)" % _elap())
                    _cli.close()
                    print("[pool] cli close done (+%.1fs)" % _elap())
                except Exception as e:  # noqa: BLE001
                    print("[pool] warn: cli close failed: %s" % e)
        self.mc = []
        self.mc_table = None
        self.seg_base_table = None
        if _kvops is not None:
            try:
                _kvops.close()
            except Exception as e:  # noqa: BLE001
                print("[pool] warn: kvops close failed: %s" % e)
        if self.pool is not None:
            try:
                print("[pool] pool_destroy req begin (+%.1fs)" % _elap())
                self._ems.pool_destroy(self.pool.pool_id, timeout_sec=300)
                print("[pool] pool_destroy req done (+%.1fs)" % _elap())
            except Exception as e:  # noqa: BLE001
                print("[pool] warn: pool_destroy failed (检查 emsd 日志): %s" % e)
            self.pool = None
        self._ems.close()

    def batch_write_alllayers(self, row_lo: int, row_cnt: int, src_layer0_base, src_layer_stride: int, stream: int = 0,
                              block_dim: int = 1) -> int:
        if self.pool is None:
            raise RuntimeError("pool not created")
        # 单次 launch 行数上限：write_nbi 累积 WQE 达 32 才 batch_commit，单核在途有界但
        # 队列深度有限——全量一次 launch 在大流量档（604MB/4096+ 行）实证溢出（errCode=
        # Commit ret 255，2026-11-26 跨机大档）。分片串行：每片独立 launch（内核内
        # commit+drain 清队列）+ wait 后发下一片（导出为一次性建池操作，串行等待非热路径）。
        chunk = self._write_chunk_rows
        if row_cnt <= chunk:
            return self._batch_write_once(row_lo, row_cnt, src_layer0_base, src_layer_stride, stream, block_dim)
        st = 0
        for sub_lo in range(0, row_cnt, chunk):
            sub_cnt = min(chunk, row_cnt - sub_lo)
            # 内核源寻址相对本片首行（src = srcLayer + (row - rowLo)*rowBytes），
            # 故片间平移 src 基址；层间隔 stride 不受行平移影响。
            st = self._batch_write_once(row_lo + sub_lo, sub_cnt,
                                        src_layer0_base + sub_lo * self.row_bytes, src_layer_stride, stream,
                                        block_dim)
            self.wait(st, block_dim=block_dim)
        return st  # 最后一片 status（已 wait；调用方再 wait 无害——槽已终态）

    def _batch_write_once(self, row_lo: int, row_cnt: int, src_layer0_base, src_layer_stride: int, stream: int = 0,
                          block_dim: int = 1) -> int:
        if stream == 0:  # 同 batch_read：对齐 torch_npu 当前流
            stream = torch.npu.current_stream().npu_stream
        # 单 launch 全段路由（D2d）：每核用自己的 multi_channel_handle（mc_table[core]），
        # 行→段 KvcNodeOf 核内直算 + seg_base_table 段基址；槽区 = blockDim（每核独立 64B 槽）
        status = self.next_status(block_dim)
        self.last_write_status = status  # dump 诊断：暴露给调用方读状态字
        self.last_write_rowcnt = row_cnt  # dump 诊断：python 侧传入的行数（与内核 word2 自证核对）
        _kvops.export_alllayer(self.mc_table.data_ptr(), self.seg_base_table.data_ptr(),
                               self.per_layer_seg_rows, self.row_bytes, row_lo, row_cnt, self.layer_num,
                               _ptr(src_layer0_base), src_layer_stride, self.stripe_rows, self.node_num,
                               status, stream, block_dim)
        return status

    def status_diag(self, status: int, block_dim: int = 1):
        """读各核状态槽 4 字（dump v2）：word0=终态字、word1=搬运行数、
        word2=(coreCount<<32)|rowCnt 内核视角自证、word3=构建标签。"""
        if _kvops is None:
            raise RuntimeError("kvops ext missing")
        return [[_kvops.peek_status(status + b * 64 + i * 8) for i in range(4)] for b in range(block_dim)]

    # ── 完成等待：聚合各核状态槽（单 launch 全段路由后槽区 = blockDim） ──────────
    # ==== V1.1/V2：full 池两区导出（每段 kv 大区 + rope 大区）并生成 full_rmt_* 表 ====
    # 段内布局：[kv 大区: per_node 块 × BS*kvDim fp16][rope 大区: per_node 块 × BS*ropeDim fp16]（满容量对齐，尾段留洞）
    # 行交错分布（kv_layout 语义，stripe_rows=1）：全局行 r → 段 r%n、段内行 r//n，
    # 段 s 的段内连续区 = 全局行 {t*n+s}。导出构造"全局交错源"（[段][段内行] 转置为 [段内行][段]），
    # 一次全区 batch_write 由内核 KvcNodeOf 自动分发到各段；段内两区连续故表寻址为段内字节偏移。
    # 内核寻址约定（gather_selection_rmt）：块内 kv 连续 / 块内 rope 连续，addr 表给每块基址。
    # perm[q] = 块 q 的全局槽位（None 恒等：段 q//per_node、槽 q%per_node）。
    def export_full_rmt_pool(self, full_kv, full_rope, block_size: int, kv_dim: int, rope_dim: int,
                             perm=None, stream: int = 0, n_core: int = 1, prefill: bool = False):
        if self.pool is None or not self.mc:
            raise RuntimeError("pool not created")
        n = self.node_num
        f_blk = full_kv.shape[0]
        if full_kv.shape != (f_blk, block_size, kv_dim) or full_rope.shape != (f_blk, block_size, rope_dim):
            raise ValueError("pool/source shape mismatch: kv={} rope={}".format(full_kv.shape, full_rope.shape))
        if self.row_bytes != kv_dim * 2:
            raise ValueError("pool row_bytes {} != kv_dim*2 {}".format(self.row_bytes, kv_dim * 2))
        if block_size * rope_dim * 2 % self.row_bytes:
            raise ValueError("rope block bytes not multiple of row_bytes %d" % self.row_bytes)
        if self.stripe_rows != 1:
            raise ValueError("export layout requires stripe_rows=1 (row interleave), got %d" % self.stripe_rows)

        per_node = (f_blk + n - 1) // n
        seg_rows = per_node * block_size * (kv_dim + rope_dim) // kv_dim  # 每段满容量行数
        if self.layer_rows < n * seg_rows:
            raise ValueError("pool rows {} < {}x{} (per-node seg rows)".format(self.layer_rows, n, seg_rows))

        dev = full_kv.device
        # 块路由索引只有 f_blk(≈32) 个元素，全程 CPU 计算：
        # 避开 torch_npu 在 NPU 上建 int64 中间张量的 internal-format 告警，
        # 以及 int64 ArgSort 落到 AiCPU 的告警；最后按需 .to(dev) 供高级索引使用。
        if perm is None:
            gslot = torch.arange(f_blk, dtype=torch.int64)
        else:
            gslot = perm.detach().to("cpu", torch.int64)
            if gslot.shape[0] != f_blk or sorted(gslot.tolist()) != list(range(f_blk)):
                raise ValueError("perm must be a permutation of [0, f_blk)")
        route = gslot // per_node   # 块 q 所在段
        slot = gslot % per_node     # 段内槽位

        if prefill:
            # 方案6 诊断模式：不构造段内容、不跑批量写（scatter/write_nbi 路径全跳过）。
            # 池内容 = emsd SegAlloc 后预填充图案（fp16 元素 E → ((E//512)%512)+(E%512)，
            # 布局无关整段覆盖）。仅支持恒等 perm（表地址即内容地址）；表组照常构建下发。
            kv_rows_full = per_node * block_size
            blk_kv_bytes = block_size * kv_dim * 2
            blk_rope_bytes = block_size * rope_dim * 2
            rope_region_off = kv_rows_full * self.row_bytes
            seg_base = self.seg_base_table
            if self.mc_table.shape[0] < n_core:
                raise ValueError("n_core={} exceeds linked cores (re-create pool with larger n_channels)".format(
                    n_core))
            route = route.to(dev)
            slot = slot.to(dev)
            rmt_multi_channels = self.mc_table  # int64 [n_core]
            rmt_channel_idx = route            # int64 [f_blk]
            rmt_kv_addr = seg_base[route] + slot * blk_kv_bytes
            rmt_rope_addr = seg_base[route] + rope_region_off + slot * blk_rope_bytes
            return rmt_multi_channels, rmt_channel_idx, rmt_kv_addr, rmt_rope_addr

        # 段内容：[n, per_node*BS, D]（kv/rope 各一份，槽序连续；尾段不满留 0）
        seg_kv = torch.zeros((n, per_node * block_size, kv_dim), dtype=full_kv.dtype, device=dev)
        seg_rope = torch.zeros((n, per_node * block_size, rope_dim), dtype=full_rope.dtype, device=dev)
        for s in range(n):
            mask = (route == s)
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            idx = torch.nonzero(mask).flatten()   # 块 q 列表（CPU）
            order = torch.argsort(slot[mask])     # 段内槽序 → 连续源重排（CPU）
            idx = idx[order].to(dev)
            seg_kv[s, :cnt * block_size] = full_kv[idx].reshape(cnt * block_size, kv_dim)
            seg_rope[s, :cnt * block_size] = full_rope[idx].reshape(cnt * block_size, rope_dim)

        # 段内行流：[kv 区 per_node*BS 行（每行 kv_dim 元素=整行）][rope 区字节流按行切]
        row_elems = self.row_bytes // 2
        kv_rows_full = per_node * block_size
        rope_rows_full = per_node * block_size * rope_dim * 2 // self.row_bytes
        seg_stream = torch.zeros((n, seg_rows, row_elems), dtype=full_kv.dtype, device=dev)
        seg_stream[:, :kv_rows_full, :kv_dim] = seg_kv
        seg_stream[:, kv_rows_full:, :] = seg_rope.reshape(n, rope_rows_full, row_elems)
        # 全局交错源：[段][段内行] → 转置 [段内行][段] → 展平（全局行 x = t*n + s）
        gsrc = seg_stream.transpose(0, 1).reshape(n * seg_rows, row_elems).contiguous()
        # 单 launch 全段路由 + 每核独立 handle 并行导出（block_dim = n_core）
        st = self.batch_write_alllayers(0, n * seg_rows, gsrc.data_ptr(), 0, stream=stream, block_dim=n_core)
        self.wait(st, block_dim=n_core)

        # 表组（D2d）：rmt_multi_channels [n_core] 每核 multi_channel_handle（块级共用）+
        # rmt_channel_idx [f_blk] 块→段号（get_handle_ref 的 channel_idx）；kv/rope addr 表
        # 长度不变（地址与通道无关）。n_core=1 时表语义与单通道时代一致。
        blk_kv_bytes = block_size * kv_dim * 2
        blk_rope_bytes = block_size * rope_dim * 2
        rope_region_off = kv_rows_full * self.row_bytes
        seg_base = self.seg_base_table  # int64 [n] device（建池时固化）
        if self.mc_table.shape[0] < n_core:
            raise ValueError("n_core={} exceeds linked cores (re-create pool with larger n_channels)".format(
                n_core))
        route = route.to(dev)
        slot = slot.to(dev)
        rmt_multi_channels = self.mc_table  # int64 [n_core]
        rmt_channel_idx = route            # int64 [f_blk]，块 q → 段号（值域 [0, n) 由构造保证）
        rmt_kv_addr = seg_base[route] + slot * blk_kv_bytes
        rmt_rope_addr = seg_base[route] + rope_region_off + slot * blk_rope_bytes
        return rmt_multi_channels, rmt_channel_idx, rmt_kv_addr, rmt_rope_addr

    def wait(self, status: int, timeout_us: int = 60_000_000, block_dim: int = 1) -> None:
        if _kvops is None:
            raise RuntimeError("kvops ext missing")
        for b in range(block_dim):
            slot = status + b * 64
            rc = _kvops.poll_status(slot, timeout_us)
            if rc != 0:
                # 负哨兵为 poll 自身失败（与内核 errCode 分开报，避免误读为内核错误）
                if rc == -0x1000:
                    raise RuntimeError(
                        "kv op poll memcpy failed on block {}".format(b))
                if rc == -0x2000:
                    # 超时兜底诊断：读回整个 64B 槽定位内核卡在哪一步。
                    # word0 = 阶段码（0=未初始化 / 0xE2=INIT_OK / 0xE3=QUEUE_OK /
                    # 0xE4=COMMIT_OK）或终态字；(word0>>32)==1 即其实已完成、
                    # 是轮询侧没看到；word1 = 搬运行数诊断。
                    words = [_kvops.peek_status(slot + i * 8) for i in range(4)]
                    raise RuntimeError(
                        "kv op poll timeout on block {} (kernel doneSeq not set in {:.0f}s, "
                        "slot=[0x{:016x} 0x{:016x} 0x{:016x} 0x{:016x}])".format(
                            b, timeout_us / 1e6, words[0], words[1], words[2], words[3]))
                raise RuntimeError("kv op failed on block {}: errCode=0x{:x}".format(
                    b, rc & 0xFFFFFFFF))
