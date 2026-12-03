/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * kvc_scatter_rows_alllayer：全层连续区间导出（HBM 层池 → 远端段）。
 * 每资源节点一次 launch，内核内层循环 + 行归属过滤。
 *
 * 搬运：Hcomm<UB_CTP> 批量 WriteNbi（CANN 9.2.1 MakeBatchHandle/BatchCommit/Drain）。
 * 单通道单区域，一个 batch handle：行 WQE 追加进 UB 准备缓冲（单 SGE WQE=1 WQEBB），
 * 达 32 条（2KB）分批 BatchCommit，收尾一次 Drain。条带聚合大 WQE（sg 变体）留 M3 优化。
 * MakeBatchHandle 的 remoteAddr 取首行目的地址（解析远端注册缓冲用，须落在注册段内）。
 * 错误码：0x100+=Init、0x2xx=行追加（编码行内偏移，[16:24]=hcomm ret）、
 *        0x300+=MakeBatchHandle、0x400+=BatchCommit、0x500+=Drain。
 */

#include "kvc_common.h"
#include "kvc_args.h"

namespace {

constexpr uint32_t KVC_BATCH_BUF_SIZE = 2048; // WQE 准备缓冲（字节），须小于 SQ 容量（impl 默认 jetty
                                             // sqDepth=8192，WQEBB 口径更宽）
constexpr uint32_t KVC_BATCH_WQEBB_LIMIT = KVC_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限（单 SGE WQE 恰 1 WQEBB）
constexpr uint32_t KVC_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值：impl 契约"多批 commit
                                                // 后一次 Drain 由调用方保证 SQ/CQ 不溢出"，行总数无上界，
                                                // 触发即 Drain 界住在途 ≤ 512+32

}  // namespace

// fatbin 纯设备编译路径（ascendc_fatbin_library）无 auto-gen 包装：kernel 实参就是
// host 参数块本身（kvops_ext LaunchCommon 按结构体 memcpy 后 aclrtLaunchKernelWithHostArgs
// 原样下发），不是"指向参数块的 GM 指针"。旧签名 GM_ADDR argsBuf 会把结构体首字段
// channel 误当 GM 指针解引用，args->status 等字段读出垃圾地址，MTE3 写状态页即
// "DDR address out of range"（aivec errcode 95，kvc_scatter_rows_alllayer+0x34c 实测）。
// 故签名与 KvcScatterAllArgs 字段顺序/类型严格一致（自然对齐打包，尾置 reserved 省略），
// 体内重组为结构体，下游代码不变。
extern "C" __global__ __aicore__ void kvc_scatter_rows_alllayer(uint64_t channel, uint64_t segBase,
                                                                uint64_t srcLayer0Base, uint64_t srcLayerStride,
                                                                uint64_t status, uint32_t perLayerSegRows,
                                                                uint32_t rowBytes, uint32_t rowLo, uint32_t rowCnt,
                                                                uint32_t layerNum, uint32_t stripeRows,
                                                                uint32_t nodeNum, uint32_t myNode)
{
    KvcScatterAllArgs argsStorage{};
    argsStorage.channel = channel;
    argsStorage.segBase = segBase;
    argsStorage.srcLayer0Base = srcLayer0Base;
    argsStorage.srcLayerStride = srcLayerStride;
    argsStorage.status = status;
    argsStorage.perLayerSegRows = perLayerSegRows;
    argsStorage.rowBytes = rowBytes;
    argsStorage.rowLo = rowLo;
    argsStorage.rowCnt = rowCnt;
    argsStorage.layerNum = layerNum;
    argsStorage.stripeRows = stripeRows;
    argsStorage.nodeNum = nodeNum;
    argsStorage.myNode = myNode;
    const KvcScatterAllArgs *args = &argsStorage;
    if (GetBlockIdx() != 0) {
        KvcKernelEpilogue();  // c310 收尾序列所有核统一执行（对齐 PoC 约定）
        return;
    }
    KvcStatusWriter w;
    // 与 gather 同契约：每 block 独占 64B 状态槽（整页 64B 刷出不跨槽），当前 blockDim=1
    KvcStatusInit(w, args->status + static_cast<uint64_t>(GetBlockIdx()) * 64);

    TBuf<TPosition::VECOUT> wsBuf;
    w.pipe.InitBuffer(wsBuf, KVC_HCOMM_WS_SIZE);
    LocalTensor<uint8_t> ws = wsBuf.Get<uint8_t>();
    TBuf<TPosition::VECOUT> batchBuf;
    w.pipe.InitBuffer(batchBuf, KVC_BATCH_BUF_SIZE);
    LocalTensor<uint8_t> batchBase = batchBuf.Get<uint8_t>();

    Hcomm<COMM_PROTOCOL_UB_CTP> hcomm;
    int32_t ret = hcomm.Init(ws, KVC_HCOMM_WS_SIZE);
    if (ret != 0) {
        KvcStatusFinish(w, 0x100 + static_cast<uint64_t>(ret));
        KvcKernelEpilogue();
        return;
    }
    KvcStatusSet(w, 0, KVC_STAGE_INIT_OK);

    BatchHandle<ChannelHandle> bh{};  // impl 契约：创建失败为 channelHandle=0 的空 handle
    uint32_t pending = 0;
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t queued = 0;
    for (uint32_t l = 0; l < args->layerNum; l++) {
        const uint64_t srcLayer = args->srcLayer0Base + static_cast<uint64_t>(l) * args->srcLayerStride;
        const uint64_t segLayer = static_cast<uint64_t>(l) * args->perLayerSegRows;
        for (uint32_t row = args->rowLo; row < args->rowLo + args->rowCnt; row++) {
            if (KvcNodeOf(row, args->stripeRows, args->nodeNum) != args->myNode) {
                continue;
            }
            const uint64_t segRow = KvcSegRowOf(row, args->stripeRows, args->nodeNum);
            // src 基址语义 = 本次调用区域的第 0 行（row_lo 相对寻址）：
            // export_full_rmt_pool 第二段导出传 rope 区首行 + row_lo=kv_rows，
            // 若按绝对行号乘 rowBytes 会从 src 越界 256KB 读到已被 zero_() 的 sel 区，
            // 远端 rope 表被写成全 0（gather 读回全 0，实测 rope mismatch 且 sel_rope 0/512 非零）
            GM_ADDR src = reinterpret_cast<GM_ADDR>(srcLayer +
                                                    static_cast<uint64_t>(row - args->rowLo) * args->rowBytes);
            GM_ADDR dst = reinterpret_cast<GM_ADDR>(args->segBase + (segLayer + segRow) * args->rowBytes);
            if (bh.channelHandle == 0U) {  // 首行创建 handle（remoteAddr 解析远端注册缓冲）
                bh = hcomm.MakeBatchHandle(args->channel, batchBase, KVC_BATCH_BUF_SIZE, dst);
                if (bh.channelHandle == 0U) {
                    KvcStatusFinish(w, 0x300 + static_cast<uint64_t>(l));
                    KvcKernelEpilogue();
                    return;
                }
            }
            ret = hcomm.WriteNbi(bh, dst, src, args->rowBytes);
            if (ret != 0) {
                KvcStatusFinish(w, 0x200 + ((l * args->rowCnt + (row - args->rowLo)) & 0xFF) +
                                        (static_cast<uint64_t>(ret) << 16));
                KvcKernelEpilogue();
                return;
            }
            queued++;
            if (++pending == KVC_BATCH_WQEBB_LIMIT) {
                ret = hcomm.BatchCommit(bh);
                if (ret != 0) {
                    KvcStatusFinish(w, 0x400 + static_cast<uint64_t>(ret));
                    KvcKernelEpilogue();
                    return;
                }
                pending = 0;
                committed += KVC_BATCH_WQEBB_LIMIT;
                if (committed >= KVC_BATCH_DRAIN_LIMIT) {  // 在途界护：旧单条路径有逐请求溢出检查
                    // （PollCqWhenSqOverflow），批量路径由调用方自查——行总数无上界，
                    // 达阈值即 Drain（此时 preSqCnt==0，满足前置）
                    ret = hcomm.template Drain<PIPE_MTE3>(bh);
                    if (ret != 0) {
                        KvcStatusFinish(w, 0x500 + static_cast<uint64_t>(ret));
                        KvcKernelEpilogue();
                        return;
                    }
                    committed = 0;
                }
            }
        }
    }
    KvcStatusSet(w, 0, KVC_STAGE_QUEUE_OK);

    if (pending > 0) {  // 末批提交（Drain 要求 preSqCnt==0）
        ret = hcomm.BatchCommit(bh);
        if (ret != 0) {
            KvcStatusFinish(w, 0x400 + static_cast<uint64_t>(ret));
            KvcKernelEpilogue();
            return;
        }
    }
    KvcStatusSet(w, 0, KVC_STAGE_COMMIT_OK);
    ret = queued > 0 ? hcomm.template Drain<PIPE_MTE3>(bh) : 0;  // 无行归属本节点时无需等待
    KvcStatusSet(w, 1, queued);  // 诊断区：搬运行数（poll 不读）
    KvcStatusFinish(w, ret == 0 ? 0 : 0x500 + static_cast<uint64_t>(ret));
    KvcKernelEpilogue();
}
