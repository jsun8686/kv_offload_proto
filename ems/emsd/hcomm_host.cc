/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * emsd HCOMM host 侧建链实现（dlsym libhcomm，noDevice 基线）。
 */

#include "hcomm_host.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
// 握手阶段计时（联调插桩）：定位建链 35s 花在 ChannelCreate 内部还是 READY 轮询期
const char *TsNow()
{
    static thread_local char buf[32];
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm tmv{};
    localtime_r(&ts.tv_sec, &tmv);
    (void)snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
                   static_cast<int>(ts.tv_nsec / 1000000));
    return buf;
}
}  // namespace

// LINK_EXCHANGE 帧内 desc 缓冲与 EndpointDesc ABI 的锚定：hcomm 头文件升级导致
// sizeof(EndpointDesc) 变化时此处编译失败，避免再次线上才发现 KV_EP_DESC_BUF 不够用
static_assert(sizeof(EndpointDesc) <= KV_EP_DESC_BUF, "KV_EP_DESC_BUF too small for EndpointDesc ABI");

#define EMSD_DLSYM(var, name)                                                                                \
    do {                                                                                                     \
        (var) = reinterpret_cast<decltype(var)>(dlsym(dlHandle_, (name)));                                    \
        if ((var) == nullptr) {                                                                              \
            printf("[emsd][ERROR] dlsym %s failed, lib=%s, err=%s\n", (name), libPath_.c_str(), dlerror());   \
            return -1;                                                                                       \
        }                                                                                                    \
    } while (0)

int EmsdDynApi::Load(const std::string &libPath)
{
    void *h = dlopen(libPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        printf("[emsd][ERROR] dlopen %s failed: %s\n", libPath.c_str(), dlerror());
        return -1;
    }
    auto load = [h](auto &fn, const char *name) -> int {
        using FnT = std::remove_reference_t<decltype(fn)>;  // 剥引用：decltype(fn) 为函数指针引用，直接 cast 非法
        fn = reinterpret_cast<FnT>(dlsym(h, name));
        if (fn == nullptr) {
            printf("[emsd][ERROR] dlsym %s failed: %s\n", name, dlerror());
            return -1;
        }
        return 0;
    };
    if (load(HcommEndpointCreate, "HcommEndpointCreate") != 0 || load(HcommEndpointDestroy, "HcommEndpointDestroy") != 0 ||
        load(HcommMemReg, "HcommMemReg") != 0 || load(HcommMemUnreg, "HcommMemUnreg") != 0 ||
        load(HcommMemExport, "HcommMemExport") != 0 || load(HcommMemImport, "HcommMemImport") != 0 ||
        load(HcommMemUnimport, "HcommMemUnimport") != 0 || load(HcommChannelCreate, "HcommChannelCreate") != 0 ||
        load(HcommChannelGetStatus, "HcommChannelGetStatus") != 0 || load(HcommChannelDestroy, "HcommChannelDestroy") != 0) {
        dlclose(h);
        return -1;
    }
    return 0;
}

int EmsdHcomm::Init(const std::string &hcommLib, const std::string &aclLib, int32_t deviceId,
                    const std::string &rootinfoPath, bool hostLoc, const std::string &hostAddr)
{
    libPath_ = hcommLib;
    hostLoc_ = hostLoc;
    deviceId_ = deviceId;
    std::array<uint8_t, EMS_EID_LEN> eid{};
    int32_t phyId = -1;

    if (hostLoc) {
        // host 模式（跨模式/noDevice 构建包环境）：不依赖 NPU runtime；
        // 地址由使用方手填（--host-addr，ipourma 的 host IPv6，V6 即 EID 载体）
        if (hostAddr.empty()) {
            printf("[emsd][ERROR] --loc host requires --host-addr <ipv6>\n");
            return -1;
        }
    } else {
        // device 模式（当前 CANN 包可用）：挂 NPU runtime 上下文（host endpoint 初始化经
        // hrtGetDevice 查当前 device，顺序关键）→ phyId → rootinfo 匹配 EID
        aclLib_ = aclLib;
        aclLibHandle_ = dlopen(aclLib.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (aclLibHandle_ == nullptr) {
            printf("[emsd][ERROR] dlopen %s failed: %s\n", aclLib.c_str(), dlerror());
            return -1;
        }
        auto aclrtSetDevice = reinterpret_cast<int32_t (*)(int32_t)>(dlsym(aclLibHandle_, "aclrtSetDevice"));
        if (aclrtSetDevice == nullptr) {
            printf("[emsd][ERROR] dlsym aclrtSetDevice failed, lib=%s, err=%s\n", aclLib.c_str(), dlerror());
            return -1;
        }
        int32_t retDev = aclrtSetDevice(deviceId);
        if (retDev != 0) {
            printf("[emsd][ERROR] aclrtSetDevice failed, deviceId=%d ret=%d\n", deviceId, retDev);
            return -1;
        }
        // 供 BindDeviceCtx 在工作线程重绑（设备上下文线程私有）
        aclrtSetDeviceFn_ = aclrtSetDevice;
        printf("[emsd] aclrtSetDevice ok, deviceId=%d\n", deviceId);
        // rtGetDeviceInfo（内部接口）查拓扑三元组：缺失时容忍降级为 0（对齐 PoC 策略）
        rtGetDeviceInfoFn_ = reinterpret_cast<int32_t (*)(uint32_t, int32_t, int32_t, int64_t *)>(
            dlsym(aclLibHandle_, "rtGetDeviceInfo"));
        if (rtGetDeviceInfoFn_ == nullptr) {
            printf("[emsd][WARN] rtGetDeviceInfo unavailable, topology fields stay 0: %s\n", dlerror());
        }

        auto aclrtGetPhyDevIdByLogicDevId =
            reinterpret_cast<int32_t (*)(int32_t, int32_t *)>(dlsym(aclLibHandle_, "aclrtGetPhyDevIdByLogicDevId"));
        if (aclrtGetPhyDevIdByLogicDevId == nullptr) {
            printf("[emsd][ERROR] dlsym aclrtGetPhyDevIdByLogicDevId failed, err=%s\n", dlerror());
            return -1;
        }
        if (aclrtGetPhyDevIdByLogicDevId(deviceId, &phyId) != 0 || phyId < 0) {
            printf("[emsd][ERROR] aclrtGetPhyDevIdByLogicDevId failed, deviceId=%d phyId=%d\n", deviceId, phyId);
            return -1;
        }
        if (EmsGetEid(rootinfoPath, static_cast<uint32_t>(phyId), eid) != 0) {
            printf("[emsd][ERROR] EmsGetEid failed, phyId=%d rootinfo=%s\n", phyId, rootinfoPath.c_str());
            return -1;
        }
        printf("[emsd] EID resolved, deviceId=%d phyId=%d eid=%s\n", deviceId, phyId, EmsEidToString(eid).c_str());
    }

    if (api_.Load(hcommLib) != 0) {
        return -1;
    }
    dlHandle_ = nullptr;  // 句柄由 Load 内部持有（原型不重复关闭）

    if (EndpointDescInit(&localDesc_, 1) != 0) {
        printf("[emsd][ERROR] EndpointDescInit failed\n");
        return -1;
    }
    localDesc_.protocol = COMM_PROTOCOL_UBC_CTP;  // = COMM_PROTOCOL_UB_CTP（跨节点 UBC，阶段一）
    if (hostLoc) {
        // HOST 形态：commAddr=IP_V6（noDevice 仓 rank_graph 标准填法）；loc.host.id——
        // 不写 loc.device.*（union 会覆盖 host.id，MemFabric 同款注释）
        localDesc_.commAddr.type = COMM_ADDR_TYPE_IP_V6;
        if (inet_pton(AF_INET6, hostAddr.c_str(), &localDesc_.commAddr.addr6) != 1) {
            printf("[emsd][ERROR] invalid --host-addr ipv6: %s\n", hostAddr.c_str());
            return -1;
        }
        localDesc_.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        localDesc_.loc.host.id = 0;
    } else {
        // DEVICE 形态：commAddr=EID + device 四元组（devPhyId=phyId，PoC 卡到卡同款）
        localDesc_.commAddr.type = COMM_ADDR_TYPE_EID;
        memcpy(localDesc_.commAddr.eid, eid.data(), EMS_EID_LEN);  // 16B 有效（PoC 同款填法）
        localDesc_.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
        localDesc_.loc.device.devPhyId = static_cast<uint32_t>(phyId);
        // 拓扑四元组对齐 aiv_urma_poc（缺这些字段时 UBC_CTP 握手无法推进，实测卡 IN_PROGRESS）：
        //   sdid/serverIdx/superPodIdx 经 rtGetDeviceInfo 查询（infoType 复刻 MemFabric hybm_define.h）
        if (rtGetDeviceInfoFn_ != nullptr) {
            constexpr int32_t kInfoSdid = 26;
            constexpr int32_t kInfoServerId = 27;
            constexpr int32_t kInfoSuperPodId = 28;
            int64_t v = 0;
            uint32_t sdid = 0, serverIdx = 0, superPodIdx = 0;
            if (rtGetDeviceInfoFn_(static_cast<uint32_t>(deviceId), 0, kInfoSdid, &v) == 0) {
                sdid = static_cast<uint32_t>(v);
            }
            if (rtGetDeviceInfoFn_(static_cast<uint32_t>(deviceId), 0, kInfoServerId, &v) == 0) {
                serverIdx = static_cast<uint32_t>(v);
            }
            if (rtGetDeviceInfoFn_(static_cast<uint32_t>(deviceId), 0, kInfoSuperPodId, &v) == 0) {
                superPodIdx = static_cast<uint32_t>(v);
            }
            localDesc_.loc.device.superDevId = sdid;
            localDesc_.loc.device.serverIdx = serverIdx;
            localDesc_.loc.device.superPodIdx = superPodIdx;
            printf("[emsd] topology: deviceId=%d phyId=%d sdid=%u serverIdx=%u superPodIdx=%u\n", deviceId, phyId,
                   sdid, serverIdx, superPodIdx);
        }
    }

    HcommResult ret = api_.HcommEndpointCreate(&localDesc_, &endpoint_);
    if (ret != 0 || endpoint_ == nullptr) {
        printf("[emsd][ERROR] HcommEndpointCreate ret=%d, loc=%s addr=%s\n", ret, hostLoc ? "host" : "device",
               hostLoc ? hostAddr.c_str() : EmsEidToString(eid).c_str());
        return -1;
    }
    printf("[emsd] EndpointCreate ok, loc=%s handle=%p addr=%s\n", hostLoc ? "host" : "device", endpoint_,
           hostLoc ? hostAddr.c_str() : EmsEidToString(eid).c_str());
    return 0;
}

void EmsdHcomm::Close()
{
    for (uint32_t i = 0; i < KV_MAX_SEG_NUM; i++) {
        if (segs_[i].used) {
            (void)SegRelease(i, true);
        }
    }
    if (endpoint_ != nullptr) {
        (void)api_.HcommEndpointDestroy(endpoint_);
        endpoint_ = nullptr;
    }
}

int EmsdHcomm::SegRegister(uint32_t segIndex, uint32_t poolId, void *base, uint64_t size, uint16_t hcommListenPort,
                           const std::string &channelTag)
{
    if (segIndex >= KV_MAX_SEG_NUM || base == nullptr || size == 0) {
        return KV_ERR_PARAM;
    }
    EmsdSeg &seg = segs_[segIndex];
    if (seg.used) {
        return KV_ERR_STATE;
    }
    char memTag[64];
    (void)snprintf(memTag, sizeof(memTag), "kv_seg_%u_%u", poolId, segIndex);
    CommMem commMem{};
    // DEVICE 内存（HBM）注册：AIV 通道 exchangeAllMems 握手交换 DVA 域 mem key，
    // 裸 mmap host 页无 DVA 时握手无法完成（联调实证：双端 60s IN_PROGRESS、server GetStatus 报错）。
    // 对齐 aiv_urma_poc（aclrtMalloc + COMM_MEM_TYPE_DEVICE）；host DRAM 池待跨模式包/VA manager 后置。
    commMem.type = COMM_MEM_TYPE_DEVICE;
    commMem.addr = base;
    commMem.size = size;
    HcommResult ret = api_.HcommMemReg(endpoint_, memTag, &commMem, &seg.memHandle);
    if (ret != 0 || seg.memHandle == nullptr) {
        printf("[emsd][ERROR] MemReg failed, poolId=%u segIndex=%u addr=%p size=%llu ret=%d\n", poolId, segIndex,
               base, (unsigned long long)size, ret);
        return KV_ERR_HCOMM;
    }
    void *desc = nullptr;
    uint32_t descLen = 0;
    ret = api_.HcommMemExport(endpoint_, seg.memHandle, &desc, &descLen);
    if (ret != 0 || desc == nullptr || descLen == 0 || descLen > KV_MAX_MEM_DESC) {
        printf("[emsd][ERROR] MemExport failed, poolId=%u segIndex=%u ret=%d descLen=%u\n", poolId, segIndex, ret,
               descLen);
        return KV_ERR_HCOMM;
    }
    seg.memDesc.assign(static_cast<uint8_t *>(desc), static_cast<uint8_t *>(desc) + descLen);
    seg.used = true;
    seg.poolId = poolId;
    seg.base = base;
    seg.size = size;
    seg.hcommListenPort = hcommListenPort;
    seg.channelTag = channelTag;
    printf("[emsd] SegRegister ok, poolId=%u segIndex=%u base=%p size=%llu memDescLen=%u\n", poolId,
           segIndex, base, (unsigned long long)size, descLen);
    return KV_OK;
}

int EmsdHcomm::LinkServer(uint32_t segIndex, const uint8_t *peerDesc, uint32_t peerDescLen,
                          const uint8_t *peerMemDesc, uint32_t peerMemDescLen, uint32_t readyTimeoutSec,
                          uint32_t nChannels)
{
    if (segIndex >= KV_MAX_SEG_NUM || !segs_[segIndex].used) {
        return KV_ERR_NOT_FOUND;
    }
    if (nChannels < 1 || nChannels > KV_MAX_SEG_CHANNELS) {
        printf("[emsd][ERROR] LinkServer invalid nChannels=%u (valid 1..%u), segIndex=%u\n", nChannels,
               KV_MAX_SEG_CHANNELS, segIndex);
        return KV_ERR_PARAM;
    }
    EmsdSeg &seg = segs_[segIndex];
    // D2d 波次语义：本波在 base=segChannels 起创建（每核一波 channelCount=1 时 base 即核号 g；
    // 旧协议单波 N 同样兼容）。多次 LINK_EXCHANGE 允许，累计不越界。
    const uint32_t base = seg.segChannels;
    if (base + nChannels > KV_MAX_SEG_CHANNELS) {
        printf("[emsd][ERROR] LinkServer wave overflow, segIndex=%u base=%u nChannels=%u cap=%u\n", segIndex, base,
               nChannels, KV_MAX_SEG_CHANNELS);
        return KV_ERR_STATE;
    }
    if (peerDescLen != sizeof(EndpointDesc)) {
        return KV_ERR_PROTO;
    }
    // 导入对端（框架/NPU 侧）内存描述：本端 host 大块对框架可见，框架侧内存对本端可见
    // （数据面单边直驱仅要求对端可写本段，import 为交换协议完整性保留）。
    // 仅首波执行：per-core 波次会重复携带同一张 client memDesc，重复 import 失败（-4 根因）。
    if (!seg.remoteImported) {
        CommMem remoteMem{};
        printf("[emsd] %s LinkServer MemImport enter, segIndex=%u\n", TsNow(), segIndex);
        HcommResult ret = api_.HcommMemImport(endpoint_, peerMemDesc, peerMemDescLen, &remoteMem);
        printf("[emsd] %s LinkServer MemImport ret=%d, segIndex=%u\n", TsNow(), ret, segIndex);
        if (ret != 0) {
            printf("[emsd][ERROR] MemImport failed, poolId=%u segIndex=%u ret=%d\n", seg.poolId, segIndex, ret);
            return KV_ERR_HCOMM;
        }
        seg.remoteImported = true;
        seg.peerMemDesc.assign(peerMemDesc, peerMemDesc + peerMemDescLen);
    }
    // per-core channels（波次创建），配对规则（源码实证，两轮踩坑沉淀）：
    //   1) listen 是 endpoint 级单端口（StartListen→HcommEndpointStartListen 幂等），port=base+i 会被
    //      架空——ch2 永远等不到 60002 上的连接，ChannelCreate 内阻塞 110s 卡死 LINK_EXCHANGE 应答；
    //      故所有通道 port 全部用 base。
    //   2) 多通道的区分维度是 channelName（SocketConfig=(link, port, tag, role)，hccpTag=tag+ip+ip+port）：
    //      每通道 tag 唯一化（tag_i，两端同规则）→ 各自独立 socketMap entry → 按 hccp tag 配对建链。
    //   3) 波次平衡（样例15 镜像）：emsd 一次性批量建 N 而 client 逐核各建 1 时，首波 pending
    //      N vs 1 失衡 → ch0 配对 7s FAILED、client 死等（bd>=2 实测）。改为每波（每核）
    //      exchange 一次、emsd 即刻建 1 条（本波序号 tag_g），client 紧跟建该核句柄——
    //      pending 恒 1↔1，波内完成再进下一波。
    // Each core submits WQE on its own channel only — concurrent SQ writers on one channel lose WQEs (D2c proven).
    const uint32_t nCh = nChannels;
    std::array<HcommChannelDesc, KV_MAX_SEG_CHANNELS> descs{};
    std::array<std::string, KV_MAX_SEG_CHANNELS> chNames{};
    if (HcommChannelDescInit(descs.data(), nCh) != 0) {  // 连续初始化 nCh 个 desc（官方批量语义）
        return KV_ERR_HCOMM;
    }
    for (uint32_t ch = 0; ch < nCh; ++ch) {
        descs[ch].remoteEndpoint = *reinterpret_cast<const EndpointDesc *>(peerDesc);
        descs[ch].notifyNum = 1;
        descs[ch].exchangeAllMems = true;  // 每段单内存
        descs[ch].role = HCOMM_SOCKET_ROLE_SERVER;
        descs[ch].port = seg.hcommListenPort;  // 全部用 base：listen 是 endpoint 级，非通道级
        descs[ch].qos = 0;
        chNames[ch] = seg.channelTag + "_" + std::to_string(base + ch);  // tag 唯一化（配对键），持有所有权防悬垂
        descs[ch].channelName = const_cast<char *>(chNames[ch].c_str());
    }
    printf("[emsd] %s LinkServer ChannelCreate(server,wave) enter, segIndex=%u portBase=%u wave=[%u,%u)\n", TsNow(),
           segIndex, seg.hcommListenPort, base, base + nCh);
    // 端口复用重试：上一 run 的 server 通道刚 ChannelDestroy 时，driver 侧监听 socket 可能尚未完全释放，
    // 立刻同端口重建可能失败；退避重试 3 次（attempt 打日志便于区分是端口残留还是真失败）。
    // 注意：只清零本波槽位——已建波次的句柄不可动。
    HcommResult ret = 0;
    for (int attempt = 0; attempt < 3; ++attempt) {
        for (uint32_t ch = 0; ch < nCh; ++ch) {
            seg.channels[base + ch] = 0;
        }
        ret = api_.HcommChannelCreate(endpoint_, COMM_ENGINE_AIV, descs.data(), nCh, &seg.channels[base]);
        printf("[emsd] %s LinkServer ChannelCreate(server,wave) ret=%d, segIndex=%u wave=[%u,%u) attempt=%d\n",
               TsNow(), ret, segIndex, base, base + nCh, attempt);
        if (ret == 0) {
            break;
        }
        if (attempt < 2) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
    if (ret != 0) {
        printf("[emsd][ERROR] ChannelCreate(AIV,server,wave) failed, poolId=%u segIndex=%u portBase=%u wave=[%u,%u) "
               "ret=%d\n",
               seg.poolId, segIndex, seg.hcommListenPort, base, base + nCh, ret);
        return KV_ERR_HCOMM;
    }
    seg.segChannels = base + nCh;
    // 创建即返回：server 侧 READY 依赖框架侧 client 通道建链完成后由 hcomm 内部交换推进，
    // 此处阻塞轮询会与 client 侧建链互等（client 需先收到本响应才会发起 ChannelCreate）。
    // READY 以框架侧 client 通道 GetStatus 为准。readyTimeoutSec 保留给联调期诊断开关。
    seg.linked = true;
    printf("[emsd] LinkServer wave created, poolId=%u segIndex=%u wave=[%u,%u) total=%u ch=0x%llx\n", seg.poolId,
           segIndex, base, base + nCh, seg.segChannels, (unsigned long long)seg.channels[base]);
    // server 侧状态机驱动线程（非纯诊断）：HcommChannelGetStatus 是建链状态机的推进器
    // （官方 API 文档语义；socket 层 connect 异步结果收割/GetOneSocket 配对均由其触发）。
    // D2a 实测教训：只轮 ch0 时 ch1 的 server 侧 connect 无人收割——tag 永不发给对端，
    // 配对永不发生（client[1] 永远 IN_PROGRESS）。波次语义下每波线程只轮本波切片
    // [base, base+nCh)（绝对序号）直至 READY——不触碰其它波次句柄。
    // 状态语义（对齐 MemFabric hcomm_api_wrapper）：READY=0 / IN_PROGRESS=1 / FAILED=2 / TIMEOUT=3。
    {
        const uint32_t poolId = seg.poolId, segIdx = segIndex, nChs = nCh, waveBase = base;
        std::thread([this, poolId, segIdx, nChs, waveBase] {
            (void)BindDeviceCtx();  // GetStatus 依赖线程私有 device 上下文
            std::array<ChannelHandle, KV_MAX_SEG_CHANNELS> chs{};
            std::array<int32_t, KV_MAX_SEG_CHANNELS> statuses{};
            std::array<int32_t, KV_MAX_SEG_CHANNELS> lastStatuses{};
            lastStatuses.fill(-99);
            for (int i = 0; i < 120; ++i) {  // 120s 窗口 @1s：覆盖握手全程，翻转即打时间戳
                const EmsdSeg *seg = this->GetSeg(segIdx);  // 段已 SegRelease：勿再查已销毁句柄（r=4 噪声）
                if (seg == nullptr) {
                    printf("[emsd] %s chStatus poolId=%u segIndex=%u seg released, stop poll\n", TsNow(), poolId,
                           segIdx);
                    break;
                }
                if (seg->segChannels < waveBase + nChs) {  // 段被重建（SegRelease 后新段）：本波作废
                    break;
                }
                (void)memcpy(chs.data(), seg->channels.data() + waveBase, nChs * sizeof(ChannelHandle));
                const int r = api_.HcommChannelGetStatus(chs.data(), nChs, statuses.data());
                bool anyFlip = false;
                bool allReady = true;
                bool anyTerminal = false;
                for (uint32_t c = 0; c < nChs; ++c) {
                    if (statuses[c] != lastStatuses[c]) {
                        anyFlip = true;
                        lastStatuses[c] = statuses[c];
                    }
                    if (statuses[c] != 0) {
                        allReady = false;
                    }
                    if (statuses[c] >= 2) {  // 失败终态：2=FAILED/3=TIMEOUT/4=本端资源不足/5=对端资源不足（9.2.1 契约 >=2 即失败）
                        anyTerminal = true;
                    }
                }
                if (anyFlip || i % 10 == 0) {
                    printf("[emsd] %s chStatus poolId=%u segIndex=%u r=%d (0=READY 1=IN_PROGRESS >=2=FAIL: "
                           "2=FAILED 3=TIMEOUT 4=RES_LOC 5=RES_RMT):",
                           TsNow(), poolId, segIdx, r);
                    for (uint32_t c = 0; c < nChs; ++c) {
                        printf(" [%u]=%d", waveBase + c, statuses[c]);
                    }
                    printf("%s\n", anyFlip ? " FLIP" : "");
                }
                if (allReady || anyTerminal) {
                    break;
                }
                fflush(stdout);
                if (r != 0) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }).detach();
    }
    return KV_OK;
}

int EmsdHcomm::BindDeviceCtx()
{
    if (hostLoc_) {
        return 0;  // host 模式不依赖 NPU runtime 上下文
    }
    if (aclrtSetDeviceFn_ == nullptr || aclrtSetDeviceFn_(deviceId_) != 0) {
        printf("[emsd][ERROR] BindDeviceCtx failed, deviceId=%d\n", deviceId_);
        return -1;
    }
    return 0;
}

int EmsdHcomm::SegRelease(uint32_t segIndex, bool destroyChannel)
{
    if (segIndex >= KV_MAX_SEG_NUM || !segs_[segIndex].used) {
        return KV_ERR_NOT_FOUND;
    }
    EmsdSeg &seg = segs_[segIndex];
    printf("[emsd] SegRelease begin, poolId=%u segIndex=%u linked=%d channels=%u ch0=0x%llx\n", seg.poolId, segIndex,
           seg.linked ? 1 : 0, seg.segChannels, (unsigned long long)seg.channels[0]);
    // 释放对端 import：emsd 常驻，重复 import 同一张 client memDesc 会失败（重跑 -4 的根因）
    if (seg.remoteImported) {
        printf("[emsd] SegRelease HcommMemUnimport begin, segIndex=%u len=%u\n", segIndex,
               static_cast<uint32_t>(seg.peerMemDesc.size()));
        (void)api_.HcommMemUnimport(endpoint_, seg.peerMemDesc.data(),
                                    static_cast<uint32_t>(seg.peerMemDesc.size()));
        printf("[emsd] SegRelease HcommMemUnimport done, segIndex=%u\n", segIndex);
    }
    if (destroyChannel && seg.linked) {
        for (uint32_t ch = 0; ch < seg.segChannels; ++ch) {
            if (seg.channels[ch] == 0) {
                continue;
            }
            printf("[emsd] SegRelease HcommChannelDestroy begin, segIndex=%u ch=%u/%u\n", segIndex, ch + 1,
                   seg.segChannels);
            (void)api_.HcommChannelDestroy(&seg.channels[ch], 1);
            printf("[emsd] SegRelease HcommChannelDestroy done, segIndex=%u ch=%u/%u\n", segIndex, ch + 1,
                   seg.segChannels);
        }
    }
    if (seg.memHandle != nullptr) {
        printf("[emsd] SegRelease HcommMemUnreg begin, segIndex=%u\n", segIndex);
        (void)api_.HcommMemUnreg(endpoint_, seg.memHandle);
        printf("[emsd] SegRelease HcommMemUnreg done, segIndex=%u\n", segIndex);
    }
    printf("[emsd] SegRelease done, poolId=%u segIndex=%u\n", seg.poolId, segIndex);
    seg = EmsdSeg{};
    return KV_OK;
}

const EmsdSeg *EmsdHcomm::GetSeg(uint32_t segIndex) const
{
    if (segIndex >= KV_MAX_SEG_NUM || !segs_[segIndex].used) {
        return nullptr;
    }
    return &segs_[segIndex];
}
