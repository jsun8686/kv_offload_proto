/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * dsa_gather_rmt：dsa_gather 远端池适配版（纯远端，无本地分支/无 0 哨兵）。
 *
 * 语义基准：vllm-ascend-csrc dsa_gather golden.py——miss_mask 唯一闸门（命中/padding 零搬运）
 * + pool_entry 两跳源寻址（batch 行→稳定池行→源物理块）+ req_id 一跳目标寻址
 * + 三层校验（索引非负/逻辑块不越表宽/物理块不越池，全在 AIV 上，不回 CPU）。
 * 搬运：Hcomm<UB_CTP> 批量 ReadNbi（CANN 9.2.1 MakeBatchHandle/BatchCommit/Drain，
 * 单 SGE WQE = SQE 48B + SGE 16B = 1 WQEBB[64B]，批量缓冲按 32 WQEBB 提交）。
 * 无 UB staging（GM 直写）。并行：pair（req_id×query_id）按核均分（尾核+1），
 * 核间零依赖（数据并行原生多核，blockDim=1 即单核）；status 每核独立 64B 槽。
 *
 * 批量结构（源码实证约束，asc-comm v9.2.1 hcomm_aiv_urma.h）：
 * - BatchCommit 以 handle 创建时快照的 cursor.sqHead 为 SQ 起始槽并回写
 *   channelEntity->sqHead；同一通道并存两个 handle（kv/rope 远端注册缓冲不同、
 *   token 各异）会因快照互相覆盖 SQ 槽位。故按区域分相——kv 相全部追加并
 *   BatchCommit 完毕后，rope 相才创建 handle（快照已含 kv WQE 的生产者位置）。
 * - Drain(batchHandle) 要求 preSqCnt==0（全部 BatchCommit 完成），按 handle 内
 *   cqHead 计数轮询 CQ；URMA 按序完成，收尾按 kv→rope 顺序 Drain 即顺序消费 CQE。
 * - MakeBatchHandle 的 remoteAddr 用于解析远端注册缓冲（HcommFindBufferIdx），
 *   kv/rope 各传本区域基址，两区域同缓冲时自然归一到同一 token。
 * 错误码：0x100+=Init、0x2xx=kv 追加（xx=pair 低位，[16:24]=hcomm ret）、
 *        0x3xx=rope 追加、0x400+=MakeBatchHandle（[16:24]=区域 0=kv/1=rope）、
 *        0x5xx=BatchCommit（[24]=slot）、0x6xx=Drain（[24]=slot，[16]=区域）、
 *        0x182=通道超上限、0x183=rope 相通道未登记（防御，逻辑不可达）。
 */

#include "kvc_common.h"
#include "kvc_args.h"

namespace {

constexpr uint32_t KVC_MAX_RMT_CH = 8;        // 单核去重通道上限（与旧版一致）
constexpr uint32_t KVC_BATCH_BUF_SIZE = 2048; // 每 batch handle 的 WQE 准备缓冲（字节），
                                              // 须小于 SQ 容量（impl 默认 jetty sqDepth=8192，WQEBB 口径更宽）
constexpr uint32_t KVC_BATCH_WQEBB_LIMIT = KVC_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限；
                                              // 单 SGE 批量 WQE 恰 1 WQEBB，追加计数达限即 BatchCommit
constexpr uint32_t KVC_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值（触发即 Drain，含当批
                                              // 在途上限 512+32）。impl 契约"多批 commit 后一次 Drain 由
                                              // 调用方保证 SQ/CQ 不溢出"——BatchCommit 只查单批 < sqDepth
                                              // 不查累积在途；界住单核极端集中分布。正常分档（~44 WQEBB/
                                              // 通道）永不触发，仅极端路径保险

// pair 解析结果：校验通过且 miss 时填充，调用方据此追加批量读
struct RmtPairInfo {
    ChannelHandle ch;    // D2a 每核独立通道：chTbl[srcBlk*coreCount+coreId]
    uint64_t dstKvOff;   // resident KV 池内目标偏移（字节）
    uint64_t dstRopeOff; // resident RoPE 池内目标偏移（字节）
    GM_ADDR srcKv;       // 远端 kv 区源地址
    GM_ADDR srcRope;     // 远端 rope 区源地址
};

// 三层校验 + miss 闸门，与旧版逐行逻辑一致；返回 false 表示本 pair 不搬运。
// reqId 由 pair 直接除取（AIV 无硬件除法，软件除约数十周期，相对 RDMA 搬运可忽略）。
static inline __aicore__ bool RmtResolvePair(const DsaGatherRmtArgs *args, uint64_t pair, uint32_t coreId,
                                             uint32_t coreCount, RmtPairInfo &out)
{
    __gm__ int32_t *poolIdx = reinterpret_cast<__gm__ int32_t *>(args->requestPoolIndices);
    __gm__ int32_t *topkPos = reinterpret_cast<__gm__ int32_t *>(args->topkTokenPositions);
    __gm__ int32_t *resSlots = reinterpret_cast<__gm__ int32_t *>(args->residentSlots);
    __gm__ int32_t *mask = reinterpret_cast<__gm__ int32_t *>(args->missMask);
    __gm__ int32_t *hostTbl = reinterpret_cast<__gm__ int32_t *>(args->hostBlockTable);
    __gm__ int32_t *resTbl = reinterpret_cast<__gm__ int32_t *>(args->residentBlockTable);
    __gm__ int64_t *chTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtChannel);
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
    out.ch = static_cast<ChannelHandle>(chTbl[static_cast<uint64_t>(srcBlk) * coreCount + coreId]);
    out.dstKvOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * kvRecBytes;
    out.dstRopeOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * ropeRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(kvAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * kvRecBytes);
    out.srcRope = reinterpret_cast<GM_ADDR>(ropeAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * ropeRecBytes);
    return true;
}

// 去重通道表中查 slot；未找到返回 -1（调用方负责登记新 slot）
static inline __aicore__ int32_t RmtChSlot(const ChannelHandle *chs, uint32_t cnt, ChannelHandle ch)
{
    for (uint32_t i = 0; i < cnt; ++i) {
        if (chs[i] == ch) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

}  // namespace

extern "C" __global__ __aicore__ void dsa_gather_rmt(
    uint64_t residentKv, uint64_t residentRope, uint64_t residentBlockTable, uint64_t hostBlockTable,
    uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots, uint64_t missMask,
    uint64_t rmtChannel, uint64_t rmtKvAddr, uint64_t rmtRopeAddr, uint64_t statusGm, uint32_t numRequests,
    uint32_t queryCount, uint32_t blockSize, uint32_t kvDim, uint32_t ropeDim, uint32_t kvElemSize,
    uint32_t ropeElemSize, uint32_t hostPoolCapacity, uint32_t hostTableWidth, uint32_t residentTableWidth,
    uint32_t hostBlkNum, uint32_t residentBlkNum, uint32_t residentInit)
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
    argsStorage.rmtChannel = rmtChannel;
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

    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;

    TBuf<TPosition::VECOUT> wsBuf;
    w.pipe.InitBuffer(wsBuf, KVC_HCOMM_WS_SIZE);
    LocalTensor<uint8_t> ws = wsBuf.Get<uint8_t>();
    // 批量 WQE 准备缓冲：每（通道, 区域）一段 KVC_BATCH_BUF_SIZE，单 TBuf 连续划分
    TBuf<TPosition::VECOUT> batchBuf;
    w.pipe.InitBuffer(batchBuf, KVC_MAX_RMT_CH * 2 * KVC_BATCH_BUF_SIZE);
    LocalTensor<uint8_t> batchBase = batchBuf.Get<uint8_t>();

    Hcomm<COMM_PROTOCOL_UB_CTP> hcomm;
    bool hcommInited = false;
    ChannelHandle rmtChs[KVC_MAX_RMT_CH];
    uint32_t rmtChCnt = 0;
    // kv 相 / rope 相各自独立 handle（错峰创建，避免同通道双 handle 快照冲突）
    BatchHandle<ChannelHandle> kvBh[KVC_MAX_RMT_CH]{};
    BatchHandle<ChannelHandle> ropeBh[KVC_MAX_RMT_CH]{};
    uint32_t kvPending[KVC_MAX_RMT_CH] = {0};
    uint32_t ropePending[KVC_MAX_RMT_CH] = {0};
    uint32_t kvCommitted[KVC_MAX_RMT_CH] = {0};   // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain）
    uint32_t ropeCommitted[KVC_MAX_RMT_CH] = {0};
    bool kvActive[KVC_MAX_RMT_CH] = {false};
    bool ropeActive[KVC_MAX_RMT_CH] = {false};
    uint64_t copied = 0;

    if (pairBegin < pairEnd && !hcommInited) {  // 有任务才初始化通信 workspace
        int32_t ret = hcomm.Init(ws, KVC_HCOMM_WS_SIZE);
        if (ret != 0) {
            KvcStatusFinish(w, 0x100 + static_cast<uint64_t>(ret));
            KvcKernelEpilogue();
            return;
        }
        hcommInited = true;
    }

    // ── kv 相：追加本核全部 kv 批量读，按 handle 缓冲达限分批 BatchCommit ──
    for (uint64_t pair = pairBegin; pair < pairEnd; ++pair) {
        RmtPairInfo rp;
        if (!RmtResolvePair(args, pair, coreId, coreCount, rp)) {
            continue;
        }
        int32_t slot = RmtChSlot(rmtChs, rmtChCnt, rp.ch);
        if (slot < 0) {  // 新通道登记（kv 相首个 pair 时必走此处建表）
            if (rmtChCnt >= KVC_MAX_RMT_CH) {
                KvcStatusFinish(w, 0x182);
                KvcKernelEpilogue();
                return;
            }
            slot = static_cast<int32_t>(rmtChCnt++);
            rmtChs[slot] = rp.ch;
        }
        if (kvBh[slot].channelHandle == 0U) {  // impl 契约：创建失败返回 channelHandle=0 的空 handle
            kvBh[slot] = hcomm.MakeBatchHandle(rp.ch, batchBase[slot * 2 * KVC_BATCH_BUF_SIZE],
                                               KVC_BATCH_BUF_SIZE, rp.srcKv);
            if (kvBh[slot].channelHandle == 0U) {
                KvcStatusFinish(w, 0x400 + (0ULL << 16));
                KvcKernelEpilogue();
                return;
            }
            kvActive[slot] = true;
        }
        // 批量 ReadNbi 的 len 为 uint32_t；kv record 远小于 4GB，直接窄化
        int32_t ret = hcomm.ReadNbi(kvBh[slot], reinterpret_cast<GM_ADDR>(resKvGm + rp.dstKvOff), rp.srcKv,
                                    static_cast<uint32_t>(kvRecBytes));
        if (ret != 0) {
            KvcStatusFinish(w, 0x200 + (pair & 0xFF) + (static_cast<uint64_t>(ret) << 16));
            KvcKernelEpilogue();
            return;
        }
        if (++kvPending[slot] == KVC_BATCH_WQEBB_LIMIT) {
            ret = hcomm.BatchCommit(kvBh[slot]);
            if (ret != 0) {
                KvcStatusFinish(w, 0x500 + (static_cast<uint64_t>(slot) << 24) +
                                       (static_cast<uint64_t>(ret) & 0xFFFFFF));
                KvcKernelEpilogue();
                return;
            }
            kvPending[slot] = 0;
            kvCommitted[slot] += KVC_BATCH_WQEBB_LIMIT;
            if (kvCommitted[slot] >= KVC_BATCH_DRAIN_LIMIT) {  // 在途界护（此时 preSqCnt==0，满足 Drain 前置）
                ret = hcomm.template Drain<PIPE_MTE3>(kvBh[slot]);
                if (ret != 0) {
                    KvcStatusFinish(w, 0x600 + (static_cast<uint64_t>(slot) << 24) + (0ULL << 16) +
                                           (static_cast<uint64_t>(ret) & 0xFFFF));
                    KvcKernelEpilogue();
                    return;
                }
                kvCommitted[slot] = 0;
            }
        }
        copied++;
    }
    for (uint32_t slot = 0; slot < rmtChCnt; ++slot) {  // kv 相收尾提交（快照冻结，之后才能建 rope handle）
        if (kvPending[slot] > 0) {
            int32_t ret = hcomm.BatchCommit(kvBh[slot]);
            if (ret != 0) {
                KvcStatusFinish(w, 0x500 + (static_cast<uint64_t>(slot) << 24) +
                                       (static_cast<uint64_t>(ret) & 0xFFFFFF));
                KvcKernelEpilogue();
                return;
            }
            kvPending[slot] = 0;
        }
    }

    // ── rope 相：与 kv 相同结构，handle 创建于 kv 相提交之后（快照含 kv WQE 位置）──
    if (ropeRecBytes > 0) {
        for (uint64_t pair = pairBegin; pair < pairEnd; ++pair) {
            RmtPairInfo rp;
            if (!RmtResolvePair(args, pair, coreId, coreCount, rp)) {
                continue;
            }
            const int32_t slot = RmtChSlot(rmtChs, rmtChCnt, rp.ch);  // 通道表已在 kv 相建全
            if (slot < 0) {  // 防御兜底：两相同遍历同解析，逻辑不可达；防回归静默越界
                KvcStatusFinish(w, 0x183);
                KvcKernelEpilogue();
                return;
            }
            if (ropeBh[slot].channelHandle == 0U) {
                ropeBh[slot] = hcomm.MakeBatchHandle(rp.ch, batchBase[(slot * 2 + 1) * KVC_BATCH_BUF_SIZE],
                                                     KVC_BATCH_BUF_SIZE, rp.srcRope);
                if (ropeBh[slot].channelHandle == 0U) {
                    KvcStatusFinish(w, 0x400 + (1ULL << 16));
                    KvcKernelEpilogue();
                    return;
                }
                ropeActive[slot] = true;
            }
            int32_t ret = hcomm.ReadNbi(ropeBh[slot], reinterpret_cast<GM_ADDR>(resRopeGm + rp.dstRopeOff),
                                        rp.srcRope, static_cast<uint32_t>(ropeRecBytes));
            if (ret != 0) {
                KvcStatusFinish(w, 0x300 + (pair & 0xFF) + (static_cast<uint64_t>(ret) << 16));
                KvcKernelEpilogue();
                return;
            }
            if (++ropePending[slot] == KVC_BATCH_WQEBB_LIMIT) {
                ret = hcomm.BatchCommit(ropeBh[slot]);
                if (ret != 0) {
                    KvcStatusFinish(w, 0x500 + (static_cast<uint64_t>(slot) << 24) +
                                           (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    KvcKernelEpilogue();
                    return;
                }
                ropePending[slot] = 0;
                ropeCommitted[slot] += KVC_BATCH_WQEBB_LIMIT;
                if (ropeCommitted[slot] >= KVC_BATCH_DRAIN_LIMIT) {  // 在途界护（同 kv 相）
                    ret = hcomm.template Drain<PIPE_MTE3>(ropeBh[slot]);
                    if (ret != 0) {
                        KvcStatusFinish(w, 0x600 + (static_cast<uint64_t>(slot) << 24) + (1ULL << 16) +
                                               (static_cast<uint64_t>(ret) & 0xFFFF));
                        KvcKernelEpilogue();
                        return;
                    }
                    ropeCommitted[slot] = 0;
                }
            }
        }
        for (uint32_t slot = 0; slot < rmtChCnt; ++slot) {
            if (ropePending[slot] > 0) {
                int32_t ret = hcomm.BatchCommit(ropeBh[slot]);
                if (ret != 0) {
                    KvcStatusFinish(w, 0x500 + (static_cast<uint64_t>(slot) << 24) +
                                       (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    KvcKernelEpilogue();
                    return;
                }
                ropePending[slot] = 0;
            }
        }
    }

    // ── 收尾：每通道 kv→rope 顺序 Drain（URMA 按序完成，CQE 按序消费）──
    for (uint32_t slot = 0; slot < rmtChCnt; ++slot) {
        if (kvActive[slot]) {
            int32_t ret = hcomm.template Drain<PIPE_MTE3>(kvBh[slot]);
            if (ret != 0) {
                KvcStatusFinish(w, 0x600 + (static_cast<uint64_t>(slot) << 24) + (0ULL << 16) +
                                       (static_cast<uint64_t>(ret) & 0xFFFF));
                KvcKernelEpilogue();
                return;
            }
        }
        if (ropeActive[slot]) {
            if (kvActive[slot]) {  // rope handle 的 cqTail 快照建于创建时刻（早于 kv 最终 Drain），
                // 对齐到 kv 已消费位置，免 rope Drain 从旧快照起重复回扫 kv 的 CQE（PollBatchCq 以
                // handle.cursor.cqTail 为起点，impl hcomm_aiv_urma.h:840）
                ropeBh[slot].cursor.cqTail = kvBh[slot].cursor.cqTail;
            }
            int32_t ret = hcomm.template Drain<PIPE_MTE3>(ropeBh[slot]);
            if (ret != 0) {
                KvcStatusFinish(w, 0x600 + (static_cast<uint64_t>(slot) << 24) + (1ULL << 16) +
                                       (static_cast<uint64_t>(ret) & 0xFFFF));
                KvcKernelEpilogue();
                return;
            }
        }
    }
    KvcStatusSet(w, 1, copied);  // 诊断区：本核搬运 record 数
    KvcStatusFinish(w, 0);
    KvcKernelEpilogue();
}
