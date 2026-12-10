/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * dsa_gather_rmt：dsa_gather 远端池适配版（纯远端，无本地分支/无 0 哨兵）。
 *
 * 语义基准：vllm-ascend-csrc dsa_gather golden.py——miss_mask 唯一闸门（命中/padding 零搬运）
 * + pool_entry 两跳源寻址（batch 行→稳定池行→源物理块）+ req_id 一跳目标寻址
 * + 三层校验（索引非负/逻辑块不越表宽/物理块不越池，全在 AIV 上，不回 CPU）。
 * 搬运：asc::asccomm<UB_CTP> 批量 read_nbi（单 SGE WQE = SQE 48B + SGE 16B = 1 WQEBB[64B]，
 * 批量缓冲按 32 WQEBB 提交）。无 UB staging（GM 直写）。并行：pair（req_id×query_id）按核
 * 均分（尾核+1），核间零依赖（数据并行原生多核，blockDim=1 即单核）；status 每核独立 64B 槽。
 *
 * D2d per-core endpoint 改造（对齐样例15 v5）：每核一条 multi_channel_handle（host 在每核
 * 独立 endpoint 上经 asc::make_multi_channel_handle 创建，逻辑通道 = 远端段，共享该核唯一
 * Jetty/SQ）——核间提交物理隔离；核内经 get_handle_ref(channelIdx) 按源块所在段路由逻辑通道。
 * 表入参可靠性（rmtMultiChannels 长度 = blockDim、rmtChannelIdx ∈ [0, 段数)）由 host 侧
 * export/build 全量校验保证，内核不做重复防御；越界由 impl get_handle_ref 的
 * channel_idx >= channel_num 硬检查兜底。
 * 单 handle 单流（kv/rope 同 handle 无快照冲突 → 旧版 kv/rope 分相与 cqTail 对齐删除）。
 * 错误码：0x2xx=kv 追加（xx=pair 低位，[16:24]=ret）、0x3xx=rope 追加、
 *        0x4xx=batch_commit、0x5xx=drain（[16:24]=ret）。
 */

#include "kvc_common.h"
#include "kvc_args.h"

namespace {

constexpr uint32_t KVC_BATCH_BUF_SIZE = 2048; // WQE 准备缓冲（字节），须小于 SQ 容量（impl 默认
                                              // jetty sqDepth=8192，WQEBB 口径更宽）；32B 对齐
constexpr uint32_t KVC_BATCH_WQEBB_LIMIT = KVC_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限；
                                              // 单 SGE 批量 WQE 恰 1 WQEBB，追加计数达限即 commit
constexpr uint32_t KVC_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值（触发即 Drain，
                                              // 在途上限 512+32）。impl 契约"多批 commit 后一次
                                              // Drain 由调用方保证 SQ/CQ 不溢出"——BatchCommit 只查
                                              // 单批 < sqDepth 不查累积在途；界住单核极端集中分布。
                                              // 正常分档（~44 WQEBB/通道）永不触发，仅极端路径保险

// pair 解析结果：校验通过且 miss 时填充，调用方据此追加批量读
struct RmtPairInfo {
    int64_t channelIdx;    // 源块所在段号（rmtChannelIdx[srcBlk]，get_handle_ref 的 channel_idx）
    uint64_t dstKvOff;     // resident KV 池内目标偏移（字节）
    uint64_t dstRopeOff;   // resident RoPE 池内目标偏移（字节）
    GM_ADDR srcKv;         // 远端 kv 区源地址
    GM_ADDR srcRope;       // 远端 rope 区源地址
};

// 三层校验 + miss 闸门，与旧版逐行逻辑一致；返回 false 表示本 pair 不搬运。
// reqId 由 pair 直接除取（AIV 无硬件除法，软件除约数十周期，相对 RDMA 搬运可忽略）。
static inline __aicore__ bool RmtResolvePair(const DsaGatherRmtArgs *args, uint64_t pair, RmtPairInfo &out)
{
    __gm__ int32_t *poolIdx = reinterpret_cast<__gm__ int32_t *>(args->requestPoolIndices);
    __gm__ int32_t *topkPos = reinterpret_cast<__gm__ int32_t *>(args->topkTokenPositions);
    __gm__ int32_t *resSlots = reinterpret_cast<__gm__ int32_t *>(args->residentSlots);
    __gm__ int32_t *mask = reinterpret_cast<__gm__ int32_t *>(args->missMask);
    __gm__ int32_t *hostTbl = reinterpret_cast<__gm__ int32_t *>(args->hostBlockTable);
    __gm__ int32_t *resTbl = reinterpret_cast<__gm__ int32_t *>(args->residentBlockTable);
    __gm__ int64_t *chIdxTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtChannelIdx);
    __gm__ int64_t *kvAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtKvAddr);
    __gm__ int64_t *ropeAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtRopeAddr);

    const uint32_t reqId = static_cast<uint32_t>(pair / args->queryCount);
    const int32_t poolEntry = poolIdx[reqId];
    if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= args->hostPoolCapacity || mask[pair] == 0) {
        return false;
    }
    const int32_t token = topkPos[pair];
    const int32_t slot = resSlots[pair];
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t bs = args->blockSize;
    const uint32_t srcLogical = static_cast<uint32_t>(token) / bs;
    const uint32_t srcOff = static_cast<uint32_t>(token) % bs;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) / bs;
    const uint32_t dstOff = static_cast<uint32_t>(slot) % bs;
    if (srcLogical >= args->hostTableWidth || dstLogical >= args->residentTableWidth) {
        return false;
    }
    const int32_t srcBlk = hostTbl[static_cast<uint64_t>(poolEntry) * args->hostTableWidth + srcLogical];
    const int32_t dstBlk = resTbl[static_cast<uint64_t>(reqId) * args->residentTableWidth + dstLogical];
    if (srcBlk < 0 || dstBlk < 0 || static_cast<uint32_t>(srcBlk) >= args->hostBlkNum ||
        static_cast<uint32_t>(dstBlk) >= args->residentBlkNum) {
        return false;
    }
    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;
    out.channelIdx = chIdxTbl[srcBlk];  // 值域由 host export 保证（[0, 段数)），impl 兜底硬检查
    out.dstKvOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * kvRecBytes;
    out.dstRopeOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * ropeRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(kvAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * kvRecBytes);
    out.srcRope = reinterpret_cast<GM_ADDR>(ropeAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * ropeRecBytes);
    return true;
}

// 追加闸门：每 WQEBB 计 1（kv/rope 各自追加后各调一次），达 32 提交、在途达 512 Drain。
// 返回 0 成功；非 0 为 hcomm ret，stage=1 提交失败 / 2 Drain 失败（调用方据此分段编码错误码）。
template <typename BH>
static __aicore__ inline int32_t RmtAppendGate(asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> &ac, BH &bh,
                                               uint32_t &pending, uint32_t &committed, int32_t &stage)
{
    stage = 0;
    if (++pending != KVC_BATCH_WQEBB_LIMIT) {
        return asc::HCOMM_SUCCESS;
    }
    int32_t ret = ac.batch_commit(bh);
    if (ret != asc::HCOMM_SUCCESS) {
        stage = 1;
        return ret;
    }
    pending = 0;
    committed += KVC_BATCH_WQEBB_LIMIT;
    if (committed >= KVC_BATCH_DRAIN_LIMIT) {  // 在途界护（此时 preSqCnt==0，满足 Drain 前置）
        ret = ac.drain(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            stage = 2;
            return ret;
        }
        committed = 0;
    }
    return asc::HCOMM_SUCCESS;
}

}  // namespace

extern "C" __global__ __aicore__ void dsa_gather_rmt(
    uint64_t residentKv, uint64_t residentRope, uint64_t residentBlockTable, uint64_t hostBlockTable,
    uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots, uint64_t missMask,
    uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t rmtRopeAddr,
    uint64_t statusGm, uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim,
    uint32_t ropeDim, uint32_t kvElemSize, uint32_t ropeElemSize, uint32_t hostPoolCapacity,
    uint32_t hostTableWidth, uint32_t residentTableWidth, uint32_t hostBlkNum, uint32_t residentBlkNum,
    uint32_t residentInit)
{
    DsaGatherRmtArgs argsStorage{};
    argsStorage.residentKv = residentKv;
    argsStorage.residentRope = residentRope;
    argsStorage.residentBlockTable = residentBlockTable;
    argsStorage.hostBlockTable = hostBlockTable;
    argsStorage.requestPoolIndices = requestPoolIndices;
    argsStorage.topkTokenPositions = topkTokenPositions;
    argsStorage.residentSlots = residentSlots;
    argsStorage.missMask = missMask;
    argsStorage.rmtMultiChannels = rmtMultiChannels;
    argsStorage.rmtChannelIdx = rmtChannelIdx;
    argsStorage.rmtKvAddr = rmtKvAddr;
    argsStorage.rmtRopeAddr = rmtRopeAddr;
    argsStorage.status = statusGm;
    argsStorage.numRequests = numRequests;
    argsStorage.queryCount = queryCount;
    argsStorage.blockSize = blockSize;
    argsStorage.kvDim = kvDim;
    argsStorage.ropeDim = ropeDim;
    argsStorage.kvElemSize = kvElemSize;
    argsStorage.ropeElemSize = ropeElemSize;
    argsStorage.hostPoolCapacity = hostPoolCapacity;
    argsStorage.hostTableWidth = hostTableWidth;
    argsStorage.residentTableWidth = residentTableWidth;
    argsStorage.hostBlkNum = hostBlkNum;
    argsStorage.residentBlkNum = residentBlkNum;
    argsStorage.residentInit = residentInit;
    const DsaGatherRmtArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    KvcStatusWriter w;
    KvcStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);  // 每核独立槽

    const uint64_t pairCount = static_cast<uint64_t>(args->numRequests) * args->queryCount;
    const uint32_t coreCount = GetBlockNum();
    const uint64_t pairsPerCore = pairCount / coreCount;
    const uint64_t tailCores = pairCount % coreCount;
    const uint64_t corePairCount = pairsPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t pairBegin = static_cast<uint64_t>(coreId) * pairsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t pairEnd = pairBegin + corePairCount;

    __gm__ uint8_t *resKvGm = reinterpret_cast<__gm__ uint8_t *>(args->residentKv);
    __gm__ uint8_t *resRopeGm = reinterpret_cast<__gm__ uint8_t *>(args->residentRope);
    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->rmtMultiChannels);

    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;

    if (pairBegin >= pairEnd) {  // 无任务：不触碰句柄直接成功收尾（空批 make_batch_handle 无意义）
        KvcStatusSet(w, 1, 0);
        KvcStatusFinish(w, 0);
        KvcKernelEpilogue();
        return;
    }

    // 每核一条 multi_channel_handle（host per-core endpoint 创建，独享 Jetty/SQ）；
    // get_handle_ref 的 channel_idx = 源块所在段号。批量接口无需 asccomm_init。
    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[KVC_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, KVC_BATCH_BUF_SIZE);
    uint32_t pending = 0;    // UB 准备缓冲内未提交的 WQEBB（每 read_nbi 追加 1 WQEBB：kv/rope 各计）
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t copied = 0;

    for (uint64_t pair = pairBegin; pair < pairEnd; ++pair) {
        RmtPairInfo rp;
        if (!RmtResolvePair(args, pair, rp)) {
            continue;
        }
        const uint32_t channelIdx = static_cast<uint32_t>(rp.channelIdx);  // 值域 host 保证

        // kv：get_handle_ref 选段（逻辑通道 + 远端注册区），read_nbi 立即追加进批量缓冲
        auto &kvRef = asccomm.get_handle_ref(bh, channelIdx, rp.srcKv);
        int32_t ret = asccomm.read_nbi(kvRef, reinterpret_cast<GM_ADDR>(resKvGm + rp.dstKvOff), rp.srcKv,
                                       static_cast<uint32_t>(kvRecBytes));
        if (ret != asc::HCOMM_SUCCESS) {
            KvcStatusFinish(w, 0x200 + (pair & 0xFF) + (static_cast<uint64_t>(ret) << 16));
            KvcKernelEpilogue();
            return;
        }
        int32_t stage = 0;
        ret = RmtAppendGate(asccomm, bh, pending, committed, stage);
        if (ret != asc::HCOMM_SUCCESS) {
            KvcStatusFinish(w, (stage == 2 ? 0x500 : 0x400) + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            KvcKernelEpilogue();
            return;
        }
        if (ropeRecBytes > 0) {  // rope 与 kv 同流同 handle（无分相：单 handle 无快照冲突）
            auto &ropeRef = asccomm.get_handle_ref(bh, channelIdx, rp.srcRope);
            ret = asccomm.read_nbi(ropeRef, reinterpret_cast<GM_ADDR>(resRopeGm + rp.dstRopeOff), rp.srcRope,
                                   static_cast<uint32_t>(ropeRecBytes));
            if (ret != asc::HCOMM_SUCCESS) {
                KvcStatusFinish(w, 0x300 + (pair & 0xFF) + (static_cast<uint64_t>(ret) << 16));
                KvcKernelEpilogue();
                return;
            }
            ret = RmtAppendGate(asccomm, bh, pending, committed, stage);
            if (ret != asc::HCOMM_SUCCESS) {
                KvcStatusFinish(w, (stage == 2 ? 0x500 : 0x400) + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                KvcKernelEpilogue();
                return;
            }
        }
        copied++;
    }
    if (pending > 0) {  // 末批提交（Drain 要求 preSqCnt==0）
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            KvcStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            KvcKernelEpilogue();
            return;
        }
    }
    KvcStatusSet(w, 1, copied);  // 诊断区：本核搬运 record 数（poll 不读）
    int32_t ret = asccomm.drain(bh);  // 单 handle 单次收尾 Drain（kv/rope 同流，CQE 顺序自洽）
    if (ret != asc::HCOMM_SUCCESS) {
        KvcStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
        KvcKernelEpilogue();
        return;
    }
    KvcStatusFinish(w, 0);
    KvcKernelEpilogue();
}
