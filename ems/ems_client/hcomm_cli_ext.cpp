/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * 框架侧（NPU 卡上进程）HCOMM 建链 pybind 扩展：dlsym libascendcl + libhcomm。
 * Endpoint(DEVICE, UB_CTP, EID) + MemReg(HBM KV 池) + Export/Import + Channel(AIV, client)。
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <dlfcn.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/ems_eid.h"
#include "common/hcomm/hcomm_res.h"

namespace py = pybind11;

namespace {
// 握手阶段计时：定位建链 35s 花在 ChannelCreate 调用内部还是返回后的状态轮询期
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

// HcommChannelGetStatus 出参状态名（9.2.1 契约：≥2 均为建链失败，新增状态只许尾部追加；
// 4=本端资源不足 / 5=对端资源不足为 v9.2.x 新增终态，判敛必须按 >= 2 而非枚举穷举）
const char *ChannelStatusName(int32_t s)
{
    switch (s) {
        case 0:
            return "READY";
        case 1:
            return "CONNECTING";
        case 2:
            return "FAILED";
        case 3:
            return "TIMEOUT";
        case 4:
            return "RES_LOC_UNAVAIL";
        case 5:
            return "RES_RMT_UNAVAIL";
        default:
            return "UNKNOWN";
    }
}

struct DynApi {
    int32_t (*aclrtSetDevice)(int32_t);
    int32_t (*aclrtGetPhyDevIdByLogicDevId)(int32_t, int32_t *);
    int32_t (*rtGetDeviceInfo)(uint32_t, int32_t, int32_t, int64_t *);  // 内部接口，可能缺失（PoC 同款容忍）
    HcommResult (*HcommEndpointCreate)(const EndpointDesc *, EndpointHandle *);
    HcommResult (*HcommEndpointDestroy)(EndpointHandle);
    HcommResult (*HcommMemReg)(EndpointHandle, const char *, const CommMem *, HcommMemHandle *);
    HcommResult (*HcommMemUnreg)(EndpointHandle, HcommMemHandle);
    HcommResult (*HcommMemExport)(EndpointHandle, HcommMemHandle, void **, uint32_t *);
    HcommResult (*HcommMemImport)(EndpointHandle, const void *, uint32_t, CommMem *);
    HcommResult (*HcommMemUnimport)(EndpointHandle, const void *, uint32_t);
    HcommResult (*HcommChannelCreate)(EndpointHandle, CommEngine, HcommChannelDesc *, uint32_t, ChannelHandle *);
    HcommResult (*HcommChannelGetStatus)(const ChannelHandle *, uint32_t, int32_t *);
    HcommResult (*HcommChannelDestroy)(const ChannelHandle *, uint32_t);
};

DynApi g_api{};
void *g_aclLib = nullptr;
void *g_hcommLib = nullptr;
EndpointHandle g_endpoint = nullptr;
EndpointDesc g_localDesc{};
HcommMemHandle g_memHandle = nullptr;
void *g_memDesc = nullptr;
uint32_t g_memDescLen = 0;
bool g_inited = false;

template <typename T>
T Sym(void *h, const char *name)
{
    auto fn = reinterpret_cast<T>(dlsym(h, name));
    if (fn == nullptr) {
        throw std::runtime_error(std::string("dlsym ") + name + " failed: " + dlerror());
    }
    return fn;
}
}  // namespace

// 初始化（EID 全自动，对齐 PoC/emsd 链路）：
//   SetDevice(deviceId) → aclrtGetPhyDevIdByLogicDevId 取 phyId
//   → rootinfo 按 device_id==phyId 匹配 EID（16B/32hex）
//   → EndpointCreate(DEVICE, UB_CTP, COMM_ADDR_TYPE_EID)
void cli_init(int deviceId, const std::string &rootinfoPath, const std::string &aclLib, const std::string &hcommLib)
{
    if (g_inited) {
        throw std::runtime_error("cli already inited");
    }
    g_aclLib = dlopen(aclLib.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (g_aclLib == nullptr) {
        throw std::runtime_error(std::string("dlopen acl failed: ") + dlerror());
    }
    g_hcommLib = dlopen(hcommLib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (g_hcommLib == nullptr) {
        throw std::runtime_error(std::string("dlopen hcomm failed: ") + dlerror());
    }
    g_api.aclrtSetDevice = Sym<decltype(g_api.aclrtSetDevice)>(g_aclLib, "aclrtSetDevice");
    g_api.aclrtGetPhyDevIdByLogicDevId =
        Sym<decltype(g_api.aclrtGetPhyDevIdByLogicDevId)>(g_aclLib, "aclrtGetPhyDevIdByLogicDevId");
    // rtGetDeviceInfo 为内部接口：符号缺失时降级为 0（对齐 PoC 的容忍策略，不视为致命错误）
    g_api.rtGetDeviceInfo = reinterpret_cast<decltype(g_api.rtGetDeviceInfo)>(dlsym(g_aclLib, "rtGetDeviceInfo"));
    if (g_api.rtGetDeviceInfo == nullptr) {
        printf("[cli][WARN] rtGetDeviceInfo unavailable, topology fields stay 0: %s\n", dlerror());
    }
    g_api.HcommEndpointCreate = Sym<decltype(g_api.HcommEndpointCreate)>(g_hcommLib, "HcommEndpointCreate");
    g_api.HcommEndpointDestroy = Sym<decltype(g_api.HcommEndpointDestroy)>(g_hcommLib, "HcommEndpointDestroy");
    g_api.HcommMemReg = Sym<decltype(g_api.HcommMemReg)>(g_hcommLib, "HcommMemReg");
    g_api.HcommMemUnreg = Sym<decltype(g_api.HcommMemUnreg)>(g_hcommLib, "HcommMemUnreg");
    g_api.HcommMemExport = Sym<decltype(g_api.HcommMemExport)>(g_hcommLib, "HcommMemExport");
    g_api.HcommMemImport = Sym<decltype(g_api.HcommMemImport)>(g_hcommLib, "HcommMemImport");
    g_api.HcommMemUnimport = Sym<decltype(g_api.HcommMemUnimport)>(g_hcommLib, "HcommMemUnimport");
    g_api.HcommChannelCreate = Sym<decltype(g_api.HcommChannelCreate)>(g_hcommLib, "HcommChannelCreate");
    g_api.HcommChannelGetStatus = Sym<decltype(g_api.HcommChannelGetStatus)>(g_hcommLib, "HcommChannelGetStatus");
    g_api.HcommChannelDestroy = Sym<decltype(g_api.HcommChannelDestroy)>(g_hcommLib, "HcommChannelDestroy");

    if (g_api.aclrtSetDevice(deviceId) != 0) {
        throw std::runtime_error("aclrtSetDevice failed, deviceId=" + std::to_string(deviceId));
    }
    int32_t phyId = -1;
    if (g_api.aclrtGetPhyDevIdByLogicDevId(deviceId, &phyId) != 0 || phyId < 0) {
        throw std::runtime_error("aclrtGetPhyDevIdByLogicDevId failed, deviceId=" + std::to_string(deviceId));
    }
    std::array<uint8_t, EMS_EID_LEN> eid{};
    if (EmsGetEid(rootinfoPath, static_cast<uint32_t>(phyId), eid) != 0) {
        throw std::runtime_error("EmsGetEid failed, phyId=" + std::to_string(phyId) + " rootinfo=" + rootinfoPath);
    }
    printf("[cli] EID resolved, deviceId=%d phyId=%d eid=%s\n", deviceId, phyId, EmsEidToString(eid).c_str());

    if (EndpointDescInit(&g_localDesc, 1) != 0) {
        throw std::runtime_error("EndpointDescInit failed");
    }
    g_localDesc.protocol = COMM_PROTOCOL_UBC_CTP;
    g_localDesc.commAddr.type = COMM_ADDR_TYPE_EID;
    memcpy(g_localDesc.commAddr.eid, eid.data(), EMS_EID_LEN);  // 16B 有效（PoC 同款填法）
    g_localDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    g_localDesc.loc.device.devPhyId = static_cast<uint32_t>(phyId);  // 用 phyId（PoC 同款：desc 填物理 ID）
    // 拓扑四元组对齐 aiv_urma_poc（缺这些字段时 UBC_CTP 握手无法推进，实测卡 IN_PROGRESS）：
    //   sdid/serverIdx/superPodIdx 经 rtGetDeviceInfo 查询（infoType 复刻 MemFabric hybm_define.h）
    if (g_api.rtGetDeviceInfo != nullptr) {
        constexpr int32_t kInfoSdid = 26;
        constexpr int32_t kInfoServerId = 27;
        constexpr int32_t kInfoSuperPodId = 28;
        int64_t v = 0;
        uint32_t sdid = 0, serverIdx = 0, superPodIdx = 0;
        if (g_api.rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSdid, &v) == 0) {
            sdid = static_cast<uint32_t>(v);
        }
        if (g_api.rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoServerId, &v) == 0) {
            serverIdx = static_cast<uint32_t>(v);
        }
        if (g_api.rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSuperPodId, &v) == 0) {
            superPodIdx = static_cast<uint32_t>(v);
        }
        g_localDesc.loc.device.superDevId = sdid;
        g_localDesc.loc.device.serverIdx = serverIdx;
        g_localDesc.loc.device.superPodIdx = superPodIdx;
        printf("[cli] topology: phyId=%d sdid=%u serverIdx=%u superPodIdx=%u\n", phyId, sdid, serverIdx, superPodIdx);
    }
    HcommResult ret = g_api.HcommEndpointCreate(&g_localDesc, &g_endpoint);
    if (ret != 0 || g_endpoint == nullptr) {
        throw std::runtime_error("HcommEndpointCreate ret=" + std::to_string(ret) + " eid=" +
                                 EmsEidToString(eid));
    }
    g_inited = true;
}

py::bytes cli_local_desc()
{
    return py::bytes(reinterpret_cast<const char *>(&g_localDesc), sizeof(EndpointDesc));
}

// 注册框架侧 HBM KV 池（exchangeAllMems 用）：addr 为 device 指针（tensor.data_ptr()）
void cli_mem_reg(uint64_t addr, uint64_t size, const std::string &tag)
{
    if (!g_inited || g_memHandle != nullptr) {
        throw std::runtime_error("state error: not inited or already registered");
    }
    CommMem mem{};
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void *>(addr);
    mem.size = size;
    HcommResult ret = g_api.HcommMemReg(g_endpoint, tag.c_str(), &mem, &g_memHandle);
    if (ret != 0 || g_memHandle == nullptr) {
        throw std::runtime_error("MemReg ret=" + std::to_string(ret));
    }
    ret = g_api.HcommMemExport(g_endpoint, g_memHandle, &g_memDesc, &g_memDescLen);
    if (ret != 0 || g_memDesc == nullptr) {
        throw std::runtime_error("MemExport ret=" + std::to_string(ret));
    }
}

py::bytes cli_mem_desc()
{
    if (g_memDesc == nullptr) {
        throw std::runtime_error("mem not registered");
    }
    return py::bytes(static_cast<const char *>(g_memDesc), g_memDescLen);
}

py::tuple cli_mem_import(const std::string &memDesc)
{
    CommMem remote{};
    HcommResult ret = g_api.HcommMemImport(g_endpoint, memDesc.data(), static_cast<uint32_t>(memDesc.size()), &remote);
    if (ret != 0) {
        throw std::runtime_error("MemImport ret=" + std::to_string(ret));
    }
    return py::make_tuple(reinterpret_cast<uint64_t>(remote.addr), static_cast<uint64_t>(remote.size),
                          static_cast<int>(remote.type));
}

// client 通道：与某资源节点 server 建立 AIV 通道，返回 ChannelHandle（u64，内核入参）
py::tuple cli_link_channel(const std::string &peerDescBytes, uint16_t hcommPort, const std::string &channelTag,
                           uint32_t readyTimeoutSec)
{
    if (!g_inited) {
        throw std::runtime_error("not inited");
    }
    if (peerDescBytes.size() != sizeof(EndpointDesc)) {
        throw std::runtime_error("peer desc size mismatch");
    }
    HcommChannelDesc chDesc;
    if (HcommChannelDescInit(&chDesc, 1) != 0) {
        throw std::runtime_error("HcommChannelDescInit failed");
    }
    chDesc.remoteEndpoint = *reinterpret_cast<const EndpointDesc *>(peerDescBytes.data());
    chDesc.notifyNum = 1;
    chDesc.exchangeAllMems = true;
    chDesc.role = HCOMM_SOCKET_ROLE_CLIENT;
    chDesc.port = hcommPort;  // 对端（资源节点）监听端口
    chDesc.qos = 0;
    chDesc.channelName = const_cast<char *>(channelTag.c_str());
    ChannelHandle channel = 0;
    printf("[cli] %s ChannelCreate(client) enter, port=%u\n", TsNow(), hcommPort);
    HcommResult ret = g_api.HcommChannelCreate(g_endpoint, COMM_ENGINE_AIV, &chDesc, 1, &channel);
    printf("[cli] %s ChannelCreate(client) ret=%d, port=%u\n", TsNow(), ret, hcommPort);
    if (ret != 0 || channel == 0) {
        throw std::runtime_error("ChannelCreate(client) ret=" + std::to_string(ret) + " port=" +
                                 std::to_string(hcommPort));
    }
    // 状态语义（9.2.1 对外契约）：0=READY / 1=CONNECTING，>=2 均为建链失败终态：
    // 2=FAILED / 3=TIMEOUT / 4=RES_LOC_UNAVAIL(本端资源不足) / 5=RES_RMT_UNAVAIL(对端资源不足，v9.2.x 新增)。
    // 只认 0 会把失败终态吞成"等满超时"，握手失败的真实原因不可见——必须按 >=2 区分并报出。
    // 联调插桩：状态翻转即打时间戳（区分耗时在 Create 内部还是轮询期；轮询间隔 100ms）
    int32_t lastStatus = -99;
    for (uint32_t waited = 0; waited < readyTimeoutSec * 10U; waited++) {
        int32_t status = -1;
        ret = g_api.HcommChannelGetStatus(&channel, 1, &status);
        if (ret != 0) {
            (void)g_api.HcommChannelDestroy(&channel, 1);
            throw std::runtime_error("ChannelGetStatus ret=" + std::to_string(ret));
        }
        if (status != lastStatus) {
            printf("[cli] %s status %d -> %d, port=%u waited=%u.%us\n", TsNow(), lastStatus, status, hcommPort,
                   waited / 10U, (waited % 10U) * 100U);
            lastStatus = status;
        }
        if (status == 0) {  // READY
            printf("[cli] channel READY, port=%u channel=0x%llx\n", hcommPort, (unsigned long long)channel);
            return py::make_tuple(static_cast<uint64_t>(channel), status);
        }
        if (status >= 2) {  // 失败终态（FAILED/TIMEOUT/资源不足），立即报错带状态值
            (void)g_api.HcommChannelDestroy(&channel, 1);
            throw std::runtime_error(std::string("channel handshake ") + ChannelStatusName(status) +
                                     " (status=" + std::to_string(status) + "), port=" + std::to_string(hcommPort));
        }
        usleep(100 * 1000);
    }
    (void)g_api.HcommChannelDestroy(&channel, 1);
    throw std::runtime_error("channel not ready in " + std::to_string(readyTimeoutSec) + "s, port=" +
                             std::to_string(hcommPort));
}

// D2a 批量 client 通道（官方姿势）：一次 HcommChannelCreate 传 descs[count]。
// 配对规则（源码实证）：listen 是 endpoint 级单端口，所有通道 port 全部用 base；
// 多通道区分维度是 channelName——每通道 tag 唯一化（tag_i，与 emsd 同规则）作 hccp 配对键。
// 逐条独立调用 N 次 (num=1) 时第 2 条在 SocketMgr::GetSocket 撞等自旋 110s 超时，批量是官方姿势。
std::vector<uint64_t> cli_link_channels(const std::string &peerDescBytes, uint16_t hcommPort,
                                        const std::string &channelTag, uint32_t count, uint32_t readyTimeoutSec)
{
    if (!g_inited) {
        throw std::runtime_error("not inited");
    }
    if (peerDescBytes.size() != sizeof(EndpointDesc)) {
        throw std::runtime_error("peer desc size mismatch");
    }
    if (count == 0 || count > 48) {
        throw std::runtime_error("channel count must be in [1,48], got " + std::to_string(count));
    }
    std::vector<HcommChannelDesc> descs(count);
    std::vector<std::string> chNames(static_cast<size_t>(count));  // 持有所有权防悬垂
    if (HcommChannelDescInit(descs.data(), count) != 0) {  // 连续初始化 count 个 desc（官方批量语义）
        throw std::runtime_error("HcommChannelDescInit failed");
    }
    for (uint32_t i = 0; i < count; ++i) {
        descs[i].remoteEndpoint = *reinterpret_cast<const EndpointDesc *>(peerDescBytes.data());
        descs[i].notifyNum = 1;
        descs[i].exchangeAllMems = true;
        descs[i].role = HCOMM_SOCKET_ROLE_CLIENT;
        descs[i].port = hcommPort;  // 全部用 base：listen 是 endpoint 级，非通道级
        descs[i].qos = 0;
        chNames[i] = channelTag + "_" + std::to_string(i);  // tag 唯一化（配对键），与 emsd 同规则
        descs[i].channelName = const_cast<char *>(chNames[i].c_str());
    }
    std::vector<ChannelHandle> channels(count, 0);
    printf("[cli] %s ChannelCreate(client,batch) enter, portBase=%u count=%u\n", TsNow(), hcommPort, count);
    HcommResult ret = g_api.HcommChannelCreate(g_endpoint, COMM_ENGINE_AIV, descs.data(), count, channels.data());
    printf("[cli] %s ChannelCreate(client,batch) ret=%d, portBase=%u count=%u\n", TsNow(), ret, hcommPort, count);
    if (ret != 0) {
        for (uint32_t i = 0; i < count; ++i) {
            if (channels[i] != 0) {
                (void)g_api.HcommChannelDestroy(&channels[i], 1);
            }
        }
        throw std::runtime_error("ChannelCreate(client,batch) ret=" + std::to_string(ret) + " portBase=" +
                                 std::to_string(hcommPort));
    }
    // GetStatus 是建链状态机的推进器（官方 API 文档）：数组轮询直至全部 READY
    std::vector<int32_t> statuses(count, -1);
    std::vector<int32_t> lastStatuses(count, -99);
    for (uint32_t waited = 0; waited < readyTimeoutSec * 10U; waited++) {
        ret = g_api.HcommChannelGetStatus(channels.data(), count, statuses.data());
        if (ret != 0) {
            for (uint32_t i = 0; i < count; ++i) {
                (void)g_api.HcommChannelDestroy(&channels[i], 1);
            }
            throw std::runtime_error("ChannelGetStatus(batch) ret=" + std::to_string(ret));
        }
        bool allReady = true;
        bool anyTerminal = false;
        bool anyFlip = false;
        int32_t terminalIdx = -1;
        int32_t terminalStatus = -1;
        for (uint32_t i = 0; i < count; ++i) {
            if (statuses[i] != lastStatuses[i]) {
                anyFlip = true;
                lastStatuses[i] = statuses[i];
            }
            if (statuses[i] != 0) {
                allReady = false;
            }
            if (statuses[i] >= 2) {  // 失败终态：FAILED/TIMEOUT/RES_LOC/RES_RMT（9.2.1 契约 >=2 即失败）
                anyTerminal = true;
                terminalIdx = static_cast<int32_t>(i);
                terminalStatus = statuses[i];
            }
        }
        if (anyFlip) {
            printf("[cli] %s status(batch) portBase=%u waited=%u.%us:", TsNow(), hcommPort, waited / 10U,
                   (waited % 10U) * 100U);
            for (uint32_t i = 0; i < count; ++i) {
                printf(" [%u]=%d", i, statuses[i]);
            }
            printf("\n");
        }
        if (allReady) {
            printf("[cli] channels READY(batch), portBase=%u count=%u\n", hcommPort, count);
            std::vector<uint64_t> handles;
            handles.reserve(count);
            for (uint32_t i = 0; i < count; ++i) {
                handles.push_back(static_cast<uint64_t>(channels[i]));
            }
            return handles;
        }
        if (anyTerminal) {  // 任一失败终态（>=2）：销毁整批并报出
            for (uint32_t i = 0; i < count; ++i) {
                (void)g_api.HcommChannelDestroy(&channels[i], 1);
            }
            throw std::runtime_error("channel[" + std::to_string(terminalIdx) + "] handshake " +
                                     ChannelStatusName(terminalStatus) + " (status=" +
                                     std::to_string(terminalStatus) + "), portBase=" + std::to_string(hcommPort));
        }
        usleep(100 * 1000);
    }
    for (uint32_t i = 0; i < count; ++i) {
        (void)g_api.HcommChannelDestroy(&channels[i], 1);
    }
    throw std::runtime_error("channels(batch) not ready in " + std::to_string(readyTimeoutSec) + "s, portBase=" +
                             std::to_string(hcommPort));
}

void cli_channel_destroy(uint64_t channel)
{
    ChannelHandle h = static_cast<ChannelHandle>(channel);
    (void)g_api.HcommChannelDestroy(&h, 1);
}

void cli_close()
{
    if (g_memHandle != nullptr) {
        (void)g_api.HcommMemUnreg(g_endpoint, g_memHandle);
        g_memHandle = nullptr;
    }
    if (g_endpoint != nullptr) {
        (void)g_api.HcommEndpointDestroy(g_endpoint);
        g_endpoint = nullptr;
    }
    g_inited = false;
}

PYBIND11_MODULE(_cli, m)
{
    m.doc() = "ems client side hcomm binding (NPU device process)";
    m.def("init", &cli_init, py::arg("device_id"), py::arg("rootinfo") = "/etc/hccl_rootinfo.json",
          py::arg("acl_lib") = "libascendcl.so", py::arg("hcomm_lib") = "libhcomm.so");
    m.def("local_desc", &cli_local_desc);
    m.def("mem_reg", &cli_mem_reg, py::arg("addr"), py::arg("size"), py::arg("tag") = "kv_hbm");
    m.def("mem_desc", &cli_mem_desc);
    m.def("mem_import", &cli_mem_import, py::arg("mem_desc"));
    m.def("link_channel", &cli_link_channel, py::arg("peer_desc"), py::arg("hcomm_port"), py::arg("channel_tag"),
          py::arg("ready_timeout_sec") = 60);
    m.def("link_channels", &cli_link_channels, py::arg("peer_desc"), py::arg("hcomm_port"), py::arg("channel_tag"),
          py::arg("count"), py::arg("ready_timeout_sec") = 60);
    m.def("channel_destroy", &cli_channel_destroy, py::arg("channel"));
    m.def("close", &cli_close);
}
