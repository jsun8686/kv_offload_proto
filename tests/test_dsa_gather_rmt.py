# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# KV offload prototype is licensed under Mulan PSL v2.
"""dsa_gather_rmt 唯一测试：torch_npu 两件套原语 + 正确性对拍 + 性能摸底矩阵。

接口面：仅 torch_npu 属性（load 挂载两件套原语）——
    torch_npu.npu_dsa_gather_rmt_submit(...)   纯提交（图捕获区间 / 性能计时通用）
    torch_npu.npu_dsa_gather_rmt_result(h)     结果校验（调用方须已 synchronize）
eager 语义 = 显式三件组合：submit → torch.npu.synchronize() → result。

流程（单 (blockDim, mode) 点）：建池(n_channels=bd, per-core endpoints + make_multi_channel_handle)
    → 导出表组（rmt_multi_channels/rmt_channel_idx/rmt_kv/rmt_rope）→ eager warmup 首跑 → golden
    对拍一次（PASS 行，不计入计时）→ Event 计时（warmup×3 + repeat 中位）→ 结果行（time_us /
    records / moved_MB / BW_GB/s）。

多 blockDim 矩阵 = 外层循环多次调用（每 bd 独立进程）——规避进程内多池重建的
    hcomm device 状态问题（见 doc/dsa_gather_rmt.md 遗留问题）：
    for bd in 1 2 4 8; do python -m tests.test_dsa_gather_rmt --block-dim $bd ...; done

规模全参数化（对齐 vllm-ascend-csrc dsa_gather golden.py 命名）：
    --bs（num_requests）--query-count（每请求 top-K query 槽位）
    --key-len（每池行 KV 序列长度）--misses-per-req（每请求 miss 记录数，均匀散布）    --perm：远端块布局随机洗牌（验证查表寻址；多节点下即"打散"placement 策略，
    任意 miss 局部性被平均摊到各段 → 带宽聚合）。

用法：python -m tests.test_dsa_gather_rmt --device 0 --ems-master <ip:port>
    [--bs 4 --query-count 256 --key-len 4096 --misses-per-req 64]
    [--block-dim 1] [--mode eager|graph|both] [--repeat 10] [--perm]
    [--prefill]（方案6：跳写只读对拍图案）[--dump]（写路径落地分类诊断）
"""

import argparse
import os
import sys

import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torchops import load_dsa_gather_rmt_op  # noqa: E402
from xds.xds_ems_pool import EmsPool  # noqa: E402

FATBIN_CANDIDATES = [
    "/usr/local/fatbin/kvc_kernel/kvc_kernel.o",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build/kernel/kvc_kernel.o"),
]

BLOCK_SIZE = 128
KV_DIM, ROPE_DIM = 512, 64
SENTINEL = -1000.0
# 每 miss 记录搬运字节 = 单 token 的 kv+rope（fp16）。
# 粒度铁证（对齐原版 dsa_gather）：原版内核 DataCopy len = kvRecordElements = 张量 size(3)（单
# token 向量，dsa_gather.cpp:130-139 / dsa_gather_torch_adpt.h:293-296），per-token 换入；
# 本仓内核 ReadNbi len = kvDim*elemSize 同粒度。早期版本误乘 BLOCK_SIZE（虚高 128 倍，已修正）。
REC_BYTES = (KV_DIM + ROPE_DIM) * 2


def fill_staging(flat, offset):
    """按 golden.py 公式填充：value = (token % 512) + channel_idx + offset。"""
    tok = torch.arange(flat.shape[0], dtype=torch.int32).remainder(512)
    flat.copy_(tok.view(-1, 1).to(flat.dtype))
    flat.add_(torch.arange(flat.shape[1], dtype=flat.dtype, device=flat.device).view(1, -1))
    flat.add_(offset)


def golden_check(host_kv, host_rope, res_kv, res_rope, pool_idx, topk, slots, mask, ctx):
    """对拍 golden.py：written 集合数据 + sentinel untouched 精确一致（CPU 标准答案）。"""
    bs = ctx["bs"]
    active = mask.cpu().to(torch.bool)
    batch_rows = torch.arange(bs, dtype=torch.int64).view(-1, 1).expand_as(active)
    source_slots = (pool_idx.cpu().view(-1, 1).to(torch.int64) * ctx["host_slots_per_entry"] +
                    topk.cpu().to(torch.int64))[active]
    dest_flat = (batch_rows * ctx["res_slots_per_req"] + slots.cpu().to(torch.int64))[active]
    expected_sources = torch.full((ctx["res_blk_num"] * BLOCK_SIZE,), -1, dtype=torch.int64)
    expected_sources[dest_flat] = source_slots
    written = expected_sources.ge(0).nonzero(as_tuple=False).flatten()
    src = expected_sources.index_select(0, written)

    kv_exp = src.remainder(512).to(torch.float16).view(-1, 1) + torch.arange(KV_DIM, dtype=torch.float16).view(1, -1)
    rope_exp = (src.remainder(512).to(torch.float16).view(-1, 1) +
                torch.arange(ROPE_DIM, dtype=torch.float16).view(1, -1) + 1024)
    kv_flat = res_kv.view(-1, KV_DIM)
    rope_flat = res_rope.view(-1, ROPE_DIM)
    dev_idx = written.to(res_kv.device)
    assert torch.equal(kv_flat.index_select(0, dev_idx).cpu(), kv_exp), "kv records mismatch"
    assert torch.equal(rope_flat.index_select(0, dev_idx).cpu(), rope_exp), "rope records mismatch"
    touched = kv_flat.ne(SENTINEL).any(dim=1) | rope_flat.ne(SENTINEL).any(dim=1)
    assert torch.equal(touched.cpu(), expected_sources.ge(0)), "untouched destinations mismatch (zero-copy broken)"
    return int(written.numel())


def golden_check_prefill(res_kv, res_rope, pool_idx, topk, slots, mask, ctx, node_num):
    """方案6 预填充对拍（恒等布局）：池内容为 emsd SegAlloc 预填充图案——
    段内 fp16 元素 E 的值 = ((E//512)%512) + (E%512)（值域 0..1022，fp16 精确；每段同图案）。
    读地址映射（恒等 perm，段内相对）：段内槽位序 seg_local = 源槽位 mod 每段槽数；
    kv 元素 E = seg_local*kv_dim + i；rope 元素 E = 每段槽数*kv_dim + seg_local*rope_dim + j。"""
    bs = ctx["bs"]
    active = mask.cpu().to(torch.bool)
    batch_rows = torch.arange(bs, dtype=torch.int64).view(-1, 1).expand_as(active)
    source_slots = (pool_idx.cpu().view(-1, 1).to(torch.int64) * ctx["host_slots_per_entry"] +
                    topk.cpu().to(torch.int64))[active]
    dest_flat = (batch_rows * ctx["res_slots_per_req"] + slots.cpu().to(torch.int64))[active]
    expected_sources = torch.full((ctx["res_blk_num"] * BLOCK_SIZE,), -1, dtype=torch.int64)
    expected_sources[dest_flat] = source_slots
    written = expected_sources.ge(0).nonzero(as_tuple=False).flatten()
    src = expected_sources.index_select(0, written)

    def _pattern(elems):  # 元素序号张量 → 期望值（fp16）
        return ((elems // 512) % 512 + elems % 512).to(torch.float16)

    seg_slots = -(-ctx["host_blk_num"] // node_num) * BLOCK_SIZE  # per_node*BS（每段槽数）
    seg_local = src % seg_slots  # 恒等布局：读地址的段内槽位序
    kv_elems = seg_local.view(-1, 1) * KV_DIM + torch.arange(KV_DIM).view(1, -1)
    rope_base = seg_slots * KV_DIM  # 段内 rope 区元素序号基
    rope_elems = rope_base + seg_local.view(-1, 1) * ROPE_DIM + torch.arange(ROPE_DIM).view(1, -1)
    kv_exp = _pattern(kv_elems)
    rope_exp = _pattern(rope_elems)
    kv_flat = res_kv.view(-1, KV_DIM)
    rope_flat = res_rope.view(-1, ROPE_DIM)
    dev_idx = written.to(res_kv.device)
    assert torch.equal(kv_flat.index_select(0, dev_idx).cpu(), kv_exp), "kv records mismatch (prefill)"
    assert torch.equal(rope_flat.index_select(0, dev_idx).cpu(), rope_exp), "rope records mismatch (prefill)"
    touched = kv_flat.ne(SENTINEL).any(dim=1) | rope_flat.ne(SENTINEL).any(dim=1)
    assert torch.equal(touched.cpu(), expected_sources.ge(0)), "untouched destinations mismatch (prefill)"
    return int(written.numel())


def _dump_bits(t):
    """前 8 元素的 fp16 位型（int16 重释）——NaN 安全且位型可判垃圾来源：
    0x7Exx≈未初始化 HBM、0x1200xxxx≈地址/WQE 控制字节泄漏、正常 staging 值可人工比对。"""
    return [int(v) for v in t[:8].view(torch.int16).tolist()]


def golden_check_dump(res_kv, res_rope, pool_idx, topk, slots, mask, ctx, node_num, show=6):
    """dump 分类诊断（正常导出后 gather 读回，不 assert）：逐记录判定实际值归属——
    staging 命中=写正确落地；pattern 命中=写未落地（池底还是 emsd 预填充图案，
    H1 未注册本地源/写不可见）；zero=引擎读到全零源；other=错位/损坏（样本人工定位）。
    注：n=1 及常用配置下 kv 区两候选恒等（staging 公式与图案在 kv 区同构，双计数属预期），
    rope 区（staging 含 +1024 基）才是判别主战场。"""
    bs = ctx["bs"]
    active = mask.cpu().to(torch.bool)
    batch_rows = torch.arange(bs, dtype=torch.int64).view(-1, 1).expand_as(active)
    source_slots = (pool_idx.cpu().view(-1, 1).to(torch.int64) * ctx["host_slots_per_entry"] +
                    topk.cpu().to(torch.int64))[active]
    dest_flat = (batch_rows * ctx["res_slots_per_req"] + slots.cpu().to(torch.int64))[active]
    expected_sources = torch.full((ctx["res_blk_num"] * BLOCK_SIZE,), -1, dtype=torch.int64)
    expected_sources[dest_flat] = source_slots
    written = expected_sources.ge(0).nonzero(as_tuple=False).flatten()
    src = expected_sources.index_select(0, written)

    seg_slots = -(-ctx["host_blk_num"] // node_num) * BLOCK_SIZE
    seg_local = src % seg_slots

    def _pattern(elems):  # 元素序号张量 → 池底图案期望值（fp16）
        return ((elems // 512) % 512 + elems % 512).to(torch.float16)

    ar_kv = torch.arange(KV_DIM, dtype=torch.float16).view(1, -1)
    ar_rope = torch.arange(ROPE_DIM, dtype=torch.float16).view(1, -1)
    kv_stage = (src % 512).to(torch.float16).view(-1, 1) + ar_kv          # 候选1：staging（写落地）
    rope_stage = (src % 512).to(torch.float16).view(-1, 1) + ar_rope + 1024
    kv_pat = _pattern(seg_local.view(-1, 1) * KV_DIM + ar_kv)             # 候选2：池底图案（写未落地）
    rope_pat = _pattern(seg_slots * KV_DIM + seg_local.view(-1, 1) * ROPE_DIM + ar_rope)

    kv_flat = res_kv.view(-1, KV_DIM)
    rope_flat = res_rope.view(-1, ROPE_DIM)
    dev_idx = written.to(res_kv.device)
    kv_act = kv_flat.index_select(0, dev_idx).cpu()
    rope_act = rope_flat.index_select(0, dev_idx).cpu()

    kv_ms = (kv_act == kv_stage).all(dim=1)
    kv_mp = (kv_act == kv_pat).all(dim=1)
    kv_mz = (kv_act == 0).all(dim=1)
    rope_ms = (rope_act == rope_stage).all(dim=1)
    rope_mp = (rope_act == rope_pat).all(dim=1)
    rope_mz = (rope_act == 0).all(dim=1)
    n = int(written.numel())

    def _report(tag, ms, mp, mz):
        other = n - int((ms | mp | mz).sum())
        print("[dump] %-5s records=%d staging=%d pattern=%d zero=%d other=%d" % (
            tag, n, int(ms.sum()), int(mp.sum()), int(mz.sum()), other))
    _report("kv", kv_ms, kv_mp, kv_mz)
    _report("rope", rope_ms, rope_mp, rope_mz)
    print("[dump] NaN census: kv=%d/%d rope=%d/%d" % (
        int(torch.isnan(kv_act).sum()), kv_act.numel(),
        int(torch.isnan(rope_act).sum()), rope_act.numel()))

    for tag, m in (("rope:pattern", rope_mp), ("rope:zero", rope_mz),
                   ("rope:other", ~(rope_ms | rope_mp | rope_mz))):
        ids = m.nonzero().flatten()
        if ids.numel():
            print("[dump] %s n=%d src_slots[:24]=%s" % (tag, int(ids.numel()), src[ids][:24].tolist()))

    bad = ~(kv_ms & rope_ms)
    if int(bad.sum()) == 0:
        print("[dump] all records match staging — 写路径本次正确（golden 等价 PASS）")
    for i in bad.nonzero().flatten()[:show].tolist():
        kv0 = float(kv_act[i][0])  # staging 首元素 = src%512（fill_staging 自识别值）
        print("[dump] sample dest_row=%d src=%d seg_local=%d blk=%d off=%d kv_act0=%r\n"
              "        kv   bits act=%s\n             stage=%s\n             pat  =%s\n"
              "        rope bits act=%s\n              stage=%s\n              pat  =%s" % (
                  int(written[i]), int(src[i]), int(seg_local[i]), int(src[i]) // BLOCK_SIZE,
                  int(src[i]) % BLOCK_SIZE, kv0,
                  _dump_bits(kv_act[i]), _dump_bits(kv_stage[i]), _dump_bits(kv_pat[i]),
                  _dump_bits(rope_act[i]), _dump_bits(rope_stage[i]), _dump_bits(rope_pat[i])))

    touched = kv_flat.ne(SENTINEL).any(dim=1) | rope_flat.ne(SENTINEL).any(dim=1)
    extra = int((touched.cpu() & ~expected_sources.ge(0)).sum())
    print("[dump] untouched-violation rows=%d (written outside expected set)" % extra)
    return n


def build_case(bs, query_count, key_len, misses_per_req, perm, dev):
    """按参数构造张量组与索引元数据（推导量与 golden 语义对齐）。"""
    host_blk_per_req = key_len // BLOCK_SIZE
    host_blk_num = bs * host_blk_per_req
    total_slots = query_count  # resident slot 容量 = 每请求 query 槽位（恒等分配）
    res_blk_per_req = (total_slots + BLOCK_SIZE - 1) // BLOCK_SIZE
    res_blk_num = bs * res_blk_per_req
    pool_rows = host_blk_num * BLOCK_SIZE * (KV_DIM + ROPE_DIM) // KV_DIM
    ctx = dict(bs=bs, host_slots_per_entry=host_blk_per_req * BLOCK_SIZE,
               res_slots_per_req=res_blk_per_req * BLOCK_SIZE, res_blk_num=res_blk_num,
               host_blk_num=host_blk_num)

    hbm_elems = (host_blk_num + res_blk_num) * BLOCK_SIZE * (KV_DIM + ROPE_DIM)
    hbm = torch.empty(hbm_elems, dtype=torch.float16, device=dev)
    h_num = host_blk_num * BLOCK_SIZE
    host_kv = hbm[:h_num * KV_DIM].view(host_blk_num, BLOCK_SIZE, KV_DIM)
    host_rope = hbm[h_num * KV_DIM:h_num * (KV_DIM + ROPE_DIM)].view(host_blk_num, BLOCK_SIZE, ROPE_DIM)
    r_off = h_num * (KV_DIM + ROPE_DIM)
    res_kv = hbm[r_off:r_off + res_blk_num * BLOCK_SIZE * KV_DIM].view(res_blk_num, BLOCK_SIZE, KV_DIM)
    res_rope = hbm[r_off + res_blk_num * BLOCK_SIZE * KV_DIM:].view(res_blk_num, BLOCK_SIZE, ROPE_DIM)
    fill_staging(host_kv.view(-1, KV_DIM), 0)
    fill_staging(host_rope.view(-1, ROPE_DIM), 1024)
    res_kv.fill_(SENTINEL)
    res_rope.fill_(SENTINEL)

    host_tbl = torch.arange(host_blk_num, dtype=torch.int32, device=dev).view(bs, host_blk_per_req)
    res_tbl = torch.arange(res_blk_num, dtype=torch.int32, device=dev).view(bs, res_blk_per_req)
    pool_idx = torch.roll(torch.arange(bs, dtype=torch.int32), shifts=1).to(dev)  # 两跳寻址验证
    step = max(1, key_len // query_count)
    topk = (torch.arange(query_count, dtype=torch.int32) * step).remainder(key_len).view(1, -1).repeat(bs, 1).to(dev)
    slots = torch.arange(query_count, dtype=torch.int32).view(1, -1).repeat(bs, 1).to(dev)
    miss_pos = torch.arange(misses_per_req, dtype=torch.int64) * query_count // max(misses_per_req, 1)
    mask_row = torch.zeros(query_count, dtype=torch.int32)
    mask_row[miss_pos] = 1
    mask = mask_row.view(1, -1).repeat(bs, 1).to(dev)

    records = int(mask.sum().item())
    return dict(hbm=hbm, host_kv=host_kv, host_rope=host_rope, res_kv=res_kv, res_rope=res_rope,
                host_tbl=host_tbl, res_tbl=res_tbl, pool_idx=pool_idx, topk=topk, slots=slots, mask=mask,
                pool_rows=pool_rows, ctx=ctx, records=records,
                perm=torch.randperm(host_blk_num) if perm else None)


def median_us(launch, repeat):
    """Event 计时中位数（μs）：量 stream 上内核数据面时间（submit→record，含 ReadNbi+Drain 收尾）。"""
    for _ in range(3):  # warmup（hcomm.Init 首执行、fatbin lazy load 已由外层 eager 首跑覆盖）
        launch()
    torch.npu.synchronize()
    ts = []
    for _ in range(repeat):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        launch()
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)  # ms → us
    ts.sort()
    return ts[len(ts) // 2]


def run_bd(bd, case, ip, port, device, fatbin, mode, repeat, prefill=False, dump=False):
    """单 bd 点：建池 → 导出 → eager warmup+对拍 → eager/graph 计时。

    pool.destroy 进 finally：任何失败（内核 errCode/poll 超时）都保证通道/池清理执行
    （实测异常退出时跳过 destroy 会残留 hcomm 通道状态，进程退出触发 Bus error）。
    """
    pool = EmsPool(ip, port, device, layer_num=1, layer_rows=case["pool_rows"], row_bytes=KV_DIM * 2)
    try:
        return _run_bd_inner(bd, case, ip, port, device, fatbin, mode, repeat, pool, prefill, dump)
    finally:
        pool.destroy()


def _run_bd_inner(bd, case, ip, port, device, fatbin, mode, repeat, pool, prefill=False, dump=False):
    if prefill and case["perm"] is not None:
        raise ValueError("--prefill 仅支持恒等布局（不要同时传 --perm）")
    if prefill and dump:
        raise ValueError("--prefill 与 --dump 互斥（dump 走正常导出写路径）")
    pool.create_pool(case["hbm"].data_ptr(), case["hbm"].numel() * 2, fatbin, n_channels=bd)
    rmt_multi_channels, rmt_channel_idx, rmt_kv, rmt_rope = pool.export_full_rmt_pool(
        case["host_kv"], case["host_rope"], BLOCK_SIZE, KV_DIM, ROPE_DIM, case["perm"], n_core=bd,
        prefill=prefill)
    kv4 = case["res_kv"].view(case["res_kv"].shape[0], BLOCK_SIZE, 1, KV_DIM)
    rope4 = case["res_rope"].view(case["res_rope"].shape[0], BLOCK_SIZE, 1, ROPE_DIM)
    bs = case["mask"].shape[0]

    def submit():
        return torch_npu.npu_dsa_gather_rmt_submit(
            kv4, rope4, case["res_tbl"], case["host_tbl"], case["pool_idx"], case["topk"],
            case["slots"], case["mask"], BLOCK_SIZE, bs, rmt_multi_channels, rmt_channel_idx,
            rmt_kv, rmt_rope, block_dim=bd)

    # eager warmup 首跑（fatbin lazy load 图外纪律）：显式三件组合 + 正确性对拍（不计入计时）
    h = submit()
    torch.npu.synchronize()
    torch_npu.npu_dsa_gather_rmt_result(h)
    if prefill:
        # 方案6：池内容为 emsd 预填充图案（写路径全跳过），只对拍 gather 读回
        n = golden_check_prefill(case["res_kv"], case["res_rope"], case["pool_idx"], case["topk"],
                                 case["slots"], case["mask"], case["ctx"], pool.node_num)
    elif dump:
        # dump v2：状态槽全 4 字 + python 侧 rowcnt 自证，随后逐记录分类
        # （word1=本核 queued 行数；word2=(coreCount<<32)|rowCnt 内核视角；word3=构建标签）
        words = pool.status_diag(pool.last_write_status, block_dim=bd)
        print("[dump] scatter status words per core: %s" % [
            " ".join("w%d=0x%016x" % (i, w) for i, w in enumerate(ws)) for ws in words])
        print("[dump] python rowcnt=%d — 核对: w1低32=queued（应=python rowcnt）、"
              "w2=内核视角 rowCnt、w3=0x64d2d11（构建标签，不符即 fatbin 陈旧）" % pool.last_write_rowcnt)
        n = golden_check_dump(case["res_kv"], case["res_rope"], case["pool_idx"], case["topk"],
                              case["slots"], case["mask"], case["ctx"], pool.node_num)
        print("[test] dump done (bd=%d records=%d)" % (bd, n))
    else:
        n = golden_check(case["host_kv"], case["host_rope"], case["res_kv"], case["res_rope"],
                         case["pool_idx"], case["topk"], case["slots"], case["mask"], case["ctx"])
    print("[test] golden PASS (bd=%d records=%d perm=%s%s%s)" % (
        bd, n, "on" if case["perm"] is not None else "off", " prefill" if prefill else "",
        " dump" if dump else ""))

    results = {}
    if mode in ("eager", "both"):
        results["eager"] = median_us(submit, repeat)

    if mode in ("graph", "both"):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=True):
            submit()
        results["graph"] = median_us(lambda: graph.replay(), repeat)

    # pool.destroy 由 run_bd 的 finally 单点负责（此处再调会双执行——实测两轮 channel_destroy）
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--ems-master", type=str, default="10.83.40.200:27000")
    ap.add_argument("--bs", type=int, default=4, help="num_requests")
    ap.add_argument("--query-count", type=int, default=256, help="每请求 top-K query 槽位数")
    ap.add_argument("--key-len", type=int, default=4096, help="每池行 KV 序列长度（token 数）")
    ap.add_argument("--misses-per-req", type=int, default=64, help="每请求 miss 记录数（均匀散布）")
    ap.add_argument("--perm", action="store_true", help="远端块布局随机洗牌（打散 placement）")
    ap.add_argument("--block-dim", type=int, default=1, help="每进程单值（多 bd 用外层循环独立进程）")
    ap.add_argument("--mode", type=str, default="both", choices=["eager", "graph", "both"])
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--prefill", action="store_true",
                    help="方案6 诊断：池内容用 emsd SegAlloc 预填充图案，跳过批量写（scatter/write_nbi），"
                         "只测 gather 读路径（与 --perm 互斥）")
    ap.add_argument("--dump", action="store_true",
                    help="dump 诊断：正常导出后逐记录分类读回值（staging/pattern/zero/other），"
                         "判写路径落地形态（与 --prefill/--perm 互斥）")
    args = ap.parse_args()
    assert args.query_count > 0 and args.key_len % BLOCK_SIZE == 0 and 0 < args.misses_per_req <= args.query_count, \
        "query_count>0, key_len must be multiple of BLOCK_SIZE(128), 0<misses_per_req<=query_count"
    assert not (args.prefill and args.perm), "--prefill 与 --perm 互斥"
    assert not (args.dump and (args.prefill or args.perm)), "--dump 与 --prefill/--perm 互斥"

    torch.manual_seed(42)
    dev = torch.device("npu", args.device)
    torch.npu.set_device(dev)
    fatbin = next((p for p in FATBIN_CANDIDATES if os.path.exists(p)), None)
    assert fatbin, "fatbin not found: %s" % FATBIN_CANDIDATES
    load_dsa_gather_rmt_op()
    ip, port = args.ems_master.rsplit(":", 1)

    case = build_case(args.bs, args.query_count, args.key_len, args.misses_per_req, args.perm, dev)
    bd = args.block_dim
    assert bd >= 1, "block-dim must be >= 1"
    print("[test] bs=%d query_count=%d key_len=%d misses_per_req=%d → records=%d rec_bytes=%d moved=%.1f MB" % (
        args.bs, args.query_count, args.key_len, args.misses_per_req,
        case["records"], REC_BYTES, case["records"] * REC_BYTES / 1e6))
    print("[test] point: block_dim=%d mode=%s repeat=%d perm=%s prefill=%s dump=%s" % (
        bd, args.mode, args.repeat, "on" if args.perm else "off",
        "on" if args.prefill else "off", "on" if args.dump else "off"))

    res = run_bd(bd, case, ip, int(port), args.device, fatbin, args.mode, args.repeat,
                 prefill=args.prefill, dump=args.dump)
    moved = case["records"] * REC_BYTES
    for m, us in res.items():
        bw = moved / (us / 1e6) / 1e9
        print("[test] bd=%d %s=%.1fus BW=%.2f GB/s (%d records, %.1f MB moved)" % (
            bd, m, us, bw, case["records"], moved / 1e6))
    print("\n[test] done. （time=stream 内核数据面中位；moved=miss 记录 per-token kv+rope 净载荷字节；"
          "参照基线：原版 910_93 H2D 164 token 记录 98.78us≈1.9 GB/s（同 per-token 口径））")
    return 0


if __name__ == "__main__":
    sys.exit(main())
