/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * kvc_scatter_rows_alllayer：全层连续区间导出（HBM 层池 → 远端段）。
 * 单 launch 全段路由（D2d）：一次 launch 覆盖全部远端段——行→段由 KvcNodeOf 核内直算
 * （stripe 行交错），目的段基址经 segBaseTbl 表下发；行区间按核均分（尾核 +1），
 * 每核持自己的 multi_channel_handle（独立 Jetty/SQ），核间零依赖。替代旧版"每段一次
 * launch + 行归属过滤 + 单通道"串行链路。
 *
 * 搬运：asc::asccomm<UB_CTP> 批量 write_nbi（单 SGE WQE = 1 WQEBB，批量缓冲达 32 条
 * （2KB）分批 batch_commit，在途达 512 界护 Drain，收尾一次 Drain）。条带聚合大 WQE
 * （sg 变体）留后续优化。get_handle_ref(chIdx=段号, remoteAddr=dst) 解析远端注册缓冲，
 * dst 须落在注册段内。批量接口无需 asccomm_init。
 * 错误码：0x2xx=行追加（编码行内偏移，[16:24]=ret）、0x4xx=batch_commit、0x5xx=drain。
 */

#include "kvc_common.h"
#include "kvc_args.h"

namespace {

constexpr uint32_t KVC_BATCH_BUF_SIZE = 2048; // WQE 准备缓冲（字节），须小于 SQ 容量（impl 默认
                                              // jetty sqDepth=8192，WQEBB 口径更宽）；32B 对齐
constexpr uint32_t KVC_BATCH_WQEBB_LIMIT = KVC_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限（单 SGE
                                              // 批量 WQE 恰 1 WQEBB，追加计数达限即 batch_commit）
constexpr uint32_t KVC_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值：impl 契约
                                                // "多批 commit 后一次 Drain 由调用方保证 SQ/CQ
                                                // 不溢出"，行总数无上界，触发即 Drain 界住在途
                                                // ≤ 512+32

}  // namespace

// fatbin 纯设备编译路径（ascendc_fatbin_library）无 auto-gen 包装：kernel 实参就是
// host 参数块本身（kvops_ext LaunchCommon 按结构体 memcpy 后 aclrtLaunchKernelWithHostArgs
// 原样下发），不是"指向参数块的 GM 指针"。旧签名 GM_ADDR argsBuf 会把结构体首字段
// 误当 GM 指针解引用，args->status 等字段读出垃圾地址，MTE3 写状态页即
// "DDR address out of range"（aivec errcode 95 实测）。
// 故签名与 KvcScatterAllArgs 字段顺序/类型严格一致（自然对齐打包，尾置 reserved 省略），
// 体内重组为结构体，下游代码不变。
extern "C" __global__ __aicore__ void kvc_scatter_rows_alllayer(uint64_t mcTable, uint64_t segBaseTbl,
                                                                uint64_t srcLayer0Base, uint64_t srcLayerStride,
                                                                uint64_t status, uint32_t perLayerSegRows,
                                                                uint32_t rowBytes, uint32_t rowLo,
                                                                uint32_t rowCnt, uint32_t layerNum,
                                                                uint32_t stripeRows, uint32_t nodeNum)
{
    KvcScatterAllArgs argsStorage{};
    argsStorage.mcTable = mcTable;
    argsStorage.segBaseTbl = segBaseTbl;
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
    const KvcScatterAllArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    KvcStatusWriter w;
    // 每核独占 64B 状态槽（整页 64B 刷出不跨槽）：单 launch 全段路由后槽区 = blockDim
    KvcStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);

    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->mcTable);
    __gm__ int64_t *segBase = reinterpret_cast<__gm__ int64_t *>(args->segBaseTbl);

    // 行区间按核均分（尾核 +1；对齐 gather 的 pair 均分 idiom），核间零依赖
    const uint64_t rowCount = args->rowCnt;
    const uint64_t rowsPerCore = rowCount / coreCount;
    const uint64_t tailCores = rowCount % coreCount;
    const uint64_t coreRows = rowsPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t rowOff = static_cast<uint64_t>(coreId) * rowsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t rowBegin = args->rowLo + rowOff;
    const uint64_t rowEnd = rowBegin + coreRows;

    if (rowBegin >= rowEnd) {  // 无行归属：不触碰句柄直接成功收尾（免空批建 handle）
        KvcStatusSet(w, 1, 0);
        KvcStatusFinish(w, 0);
        KvcKernelEpilogue();
        return;
    }

    // 每核一条 multi_channel_handle（host per-core endpoint 创建，独享 Jetty/SQ）；
    // get_handle_ref 的 channel_idx = 行归属段号（KvcNodeOf 核内直算，无需路由表）
    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[KVC_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, KVC_BATCH_BUF_SIZE);

    uint32_t pending = 0;
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t queued = 0;
    for (uint32_t l = 0; l < args->layerNum; l++) {
        const uint64_t srcLayer = args->srcLayer0Base + static_cast<uint64_t>(l) * args->srcLayerStride;
        const uint64_t segLayer = static_cast<uint64_t>(l) * args->perLayerSegRows;
        for (uint64_t row = rowBegin; row < rowEnd; ++row) {
            const uint32_t seg = KvcNodeOf(static_cast<uint32_t>(row), args->stripeRows, args->nodeNum);
            const uint32_t segRow = KvcSegRowOf(static_cast<uint32_t>(row), args->stripeRows, args->nodeNum);
            // src 基址语义 = 本次调用区域的第 0 行（row_lo 相对寻址）：
            // export_full_rmt_pool 第二段导出传 rope 区首行 + row_lo=kv_rows，
            // 若按绝对行号乘 rowBytes 会从 src 越界读到已被 zero_() 的区域（实测教训保留）
            GM_ADDR src = reinterpret_cast<GM_ADDR>(srcLayer + (row - args->rowLo) * args->rowBytes);
            GM_ADDR dst = reinterpret_cast<GM_ADDR>(segBase[seg] + (segLayer + segRow) * args->rowBytes);
            auto &ref = asccomm.get_handle_ref(bh, seg, dst);  // 段路由 + 远端注册缓冲解析
            int32_t ret = asccomm.write_nbi(ref, dst, src, args->rowBytes);
            if (ret != asc::HCOMM_SUCCESS) {
                KvcStatusFinish(w, 0x200 + ((l * args->rowCnt + static_cast<uint32_t>(row - args->rowLo)) & 0xFF) +
                                        (static_cast<uint64_t>(ret) << 16));
                KvcKernelEpilogue();
                return;
            }
            queued++;
            if (++pending == KVC_BATCH_WQEBB_LIMIT) {
                ret = asccomm.batch_commit(bh);
                if (ret != asc::HCOMM_SUCCESS) {
                    KvcStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    KvcKernelEpilogue();
                    return;
                }
                pending = 0;
                committed += KVC_BATCH_WQEBB_LIMIT;
                if (committed >= KVC_BATCH_DRAIN_LIMIT) {  // 在途界护：行总数无上界（旧单条路径有
                    // 逐请求溢出检查，批量路径由调用方自查），达阈值即 Drain（此时 preSqCnt==0）
                    ret = asccomm.drain(bh);
                    if (ret != asc::HCOMM_SUCCESS) {
                        KvcStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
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
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            KvcStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            KvcKernelEpilogue();
            return;
        }
    }
    KvcStatusSet(w, 0, KVC_STAGE_COMMIT_OK);
    int32_t ret = queued > 0 ? asccomm.drain(bh) : asc::HCOMM_SUCCESS;  // 无行归属本核时无需等待
    KvcStatusSet(w, 1, queued);  // 诊断区：本核搬运行数（poll 不读）
    // dump v2 自证字：word2 = (coreCount<<32)|rowCnt（内核视角入参，核对 HostArgs 交付）；
    // word3 = 构建标签（fatbin 新旧自证——函数名跨版本不变，陈旧二进制按旧签名解释新参数块
    // 时行数/内容皆错且自报成功，正是 288 行+NaN 垃圾的候选解释之一）
    KvcStatusSet(w, 2, (static_cast<uint64_t>(coreCount) << 32) | (rowCount & 0xFFFFFFFFULL));
    KvcStatusSet(w, 3, 0x64D2D11ULL);
    KvcStatusFinish(w, ret == asc::HCOMM_SUCCESS ? 0 : 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
    KvcKernelEpilogue();
}
