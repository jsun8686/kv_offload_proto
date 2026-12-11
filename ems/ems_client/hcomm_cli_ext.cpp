/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * KV offload prototype is licensed under Mulan PSL v2.
 * 框架侧（NPU 卡上进程）HCOMM 建链 pybind 扩展：dlsym libascendcl + libhcomm。
 *
 * D2d per-core endpoint 改造（对齐样例15 v5）：
 *   - 每核一个独立 Endpoint（同一 EID、同一份 desc 重复创建）——JettyContext 按 endpoint
 *     对象私有（urma_endpoint.cc GetCommQueueContext 按实例 call_once），同 endpoint 内所有
 *     channel 共享唯一 Jetty/SQ；核间并发提交要物理隔离就必须每核独立 endpoint。
 *     ctxHandle/硬件 MR 按 (devPhyId,protocol,loc,EID) 进程级去重复用，驱动资源不随核数翻倍。
 *   - 每核经 asc::make_multi_channel_handle(endpoint[g], descs[nSeg], &mc[g]) 建一个多通道
 *     句柄：逻辑通道 = 远端段（IS_SHARED_QUEUE=1 共享该核唯一 Jetty），内部批量建链
 *     （HcommChannelCreateWithConfig，官方批量姿势）+ 就绪轮询（120s 上限）+ 设备侧实体构建。
 *   - 通道名 tag_g 与 emsd 侧第 g 条通道（tag_i 同规则）逐字节一致——emsd 零改动，
 *     配对键/port=base 语义与旧版完全相同，仅 client 侧分组方式变化。
 *   - 销毁逆序（样例15 纪律）：destroy_multi_channel_handle×nCore → MemUnreg×nCore →
 *     EndpointDestroy×nCore。SQ/CQ/JFC 归属 JettyContext，endpoint 销毁真实释放 device 资源。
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
#include "asccomm/asccomm_host.h"  // 自带 hcomm/hcomm_res.h 全链 + asc::make_multi_channel_handle

namespace py = pybind11;

namespace {

constexpr uint32_t CLI_MAX_CORES = 48;  // 对齐 KV_MAX_SEG_CHANNELS / 样例15 MAX_CORES

// 阶段计时：定位建链耗时在 Create 内部还是状态轮询期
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
};

DynApi g_api{};
void *g_aclLib = nullptr;
void *g_hcommLib = nullptr;
EndpointDesc g_localDesc{};
// per-core 资源（g = 核号 = 通道并发提交者编号）
EndpointHandle g_endpoints[CLI_MAX_CORES]{};      // 每核一个独立 endpoint（同 EID）
uint32_t g_endpointNum = 0;
HcommMemHandle g_memHandles[CLI_MAX_CORES]{};     // 各 endpoint 上本端 HBM 池的注册句柄
uint32_t g_memNum = 0;
asc::multi_channel_handle g_mc[CLI_MAX_CORES]{};  // 每核一个多通道句柄（挂 endpoint[g]）
uint32_t g_mcNum = 0;
void *g_memDesc = nullptr;   // g=0 的导出 desc（跨 g 一致性由 mem_reg 内部校验背书）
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
//   → EndpointDesc(DEVICE, UB_CTP, COMM_ADDR_TYPE_EID)
//   → 每核 HcommEndpointCreate(同 desc) ×nCores（hcomm 无 EID 判重，ctxHandle/MR 进程级去重）
void cli_init(int deviceId, const std::string &rootinfoPath, const std::string &aclLib,
              const std::string &hcommLib, uint32_t nCores)
{
    if (g_inited) {
        throw std::runtime_error("cli already inited");
    }
    if (nCores == 0 || nCores > CLI_MAX_CORES) {
        throw std::runtime_error("n_cores must be in [1," + std::to_string(CLI_MAX_CORES) + "], got " +
                                 std::to_string(nCores));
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
    // 每核一个独立 endpoint（同一份 desc 重复创建；样例15 create_per_core_endpoints 同款）
    for (uint32_t g = 0; g < nCores; ++g) {
        HcommResult ret = g_api.HcommEndpointCreate(&g_localDesc, &g_endpoints[g]);
        if (ret != 0 || g_endpoints[g] == nullptr) {
            for (uint32_t j = 0; j < g; ++j) {  // 失败回滚：逆序销毁已建 endpoint
                (void)g_api.HcommEndpointDestroy(g_endpoints[j]);
                g_endpoints[j] = nullptr;
            }
            g_endpointNum = 0;
            throw std::runtime_error("HcommEndpointCreate(core " + std::to_string(g) + ") ret=" +
                                     std::to_string(ret) + " eid=" + EmsEidToString(eid));
        }
        g_endpointNum = g + 1;
    }
    printf("[cli] per-core endpoints ok (same EID, independent Jetty per endpoint), endpoints=%u\n", nCores);
    g_inited = true;
}

py::bytes cli_local_desc()
{
    return py::bytes(reinterpret_cast<const char *>(&g_localDesc), sizeof(EndpointDesc));
}

// 注册框架侧 HBM KV 池（exchangeAllMems 用）：addr 为 device 指针（tensor.data_ptr()）。
// 每核 endpoint 各自注册同一块 buffer（进程级 MR 去重复用）；desc 取 g=0，
// 跨 g 导出长度一致性校验（内容同源，正常恒等——不等即底层假设被打破，显式报错）。
void cli_mem_reg(uint64_t addr, uint64_t size, const std::string &tag)
{
    if (!g_inited || g_memNum != 0) {
        throw std::runtime_error("state error: not inited or already registered");
    }
    CommMem mem{};
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void *>(addr);
    mem.size = size;
    for (uint32_t g = 0; g < g_endpointNum; ++g) {
        HcommResult ret = g_api.HcommMemReg(g_endpoints[g], tag.c_str(), &mem, &g_memHandles[g]);
        if (ret != 0 || g_memHandles[g] == nullptr) {
            throw std::runtime_error("MemReg(core " + std::to_string(g) + ") ret=" + std::to_string(ret));
        }
        g_memNum = g + 1;
        void *desc = nullptr;
        uint32_t descLen = 0;
        ret = g_api.HcommMemExport(g_endpoints[g], g_memHandles[g], &desc, &descLen);
        if (ret != 0 || desc == nullptr || descLen == 0) {
            throw std::runtime_error("MemExport(core " + std::to_string(g) + ") ret=" + std::to_string(ret));
        }
        if (g == 0) {
            g_memDesc = desc;
            g_memDescLen = descLen;
        } else if (descLen != g_memDescLen) {
            throw std::runtime_error("mem desc len differs across cores: g0=" + std::to_string(g_memDescLen) +
                                     " g" + std::to_string(g) + "=" + std::to_string(descLen));
        }
    }
}

py::bytes cli_mem_desc()
{
    if (g_memDesc == nullptr) {
        throw std::runtime_error("mem not registered");
    }
    return py::bytes(static_cast<const char *>(g_memDesc), g_memDescLen);
}

// 导入远端（emsd 段）内存：每核 endpoint 各自导入（核 g 的通道集挂 endpoint[g]，其远端
// MR registry 需有该段）；跨 g 解析地址一致性校验后返回 g=0 的结果（对齐样例15 防御）。
py::tuple cli_mem_import(const std::string &memDesc)
{
    if (!g_inited) {
        throw std::runtime_error("not inited");
    }
    uint64_t addr0 = 0;
    uint64_t size0 = 0;
    int type0 = 0;
    for (uint32_t g = 0; g < g_endpointNum; ++g) {
        CommMem remote{};
        HcommResult ret = g_api.HcommMemImport(g_endpoints[g], memDesc.data(),
                                                static_cast<uint32_t>(memDesc.size()), &remote);
        if (ret != 0) {
            throw std::runtime_error("MemImport(core " + std::to_string(g) + ") ret=" + std::to_string(ret));
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(remote.addr);
        if (g == 0) {
            addr0 = addr;
            size0 = remote.size;
            type0 = static_cast<int>(remote.type);
        } else if (addr != addr0) {
            throw std::runtime_error("remote addr differs across cores: g0=0x" + std::to_string(addr0) +
                                     " g" + std::to_string(g) + "=0x" + std::to_string(addr));
        }
    }
    return py::make_tuple(addr0, size0, type0);
}

// 每核建一个多通道句柄（D2d 核心）：核 g 的句柄建在 endpoint[g] 上——nSeg 条逻辑通道
// 单核建链（D2d 波次）：在 endpoint[g] 上建 multi_channel_handle（nSeg 条逻辑通道，
// IS_SHARED_QUEUE=1 共享该核唯一 Jetty/SQ）。须按 g=0,1,2,... 顺序调用（g_mcNum==g），
// 与 emsd 波次序号（第 g 波 exchange 建 tag_g）一一对齐——pending 恒 1↔1，波内完成再进下一波。
// 通道名 = tag[s] + "_" + g：与 emsd 侧第 g 条通道（tag_i 同规则）逐字节一致；
// port 全部用段监听 base（listen 是 endpoint 级，配对维度是 channelName）。
uint64_t cli_make_mc_core(uint32_t g, const std::vector<std::string> &peerDescs,
                          const std::vector<uint16_t> &ports, const std::vector<std::string> &tags)
{
    if (!g_inited) {
        throw std::runtime_error("not inited");
    }
    const uint32_t nSeg = static_cast<uint32_t>(peerDescs.size());
    if (ports.size() != nSeg || tags.size() != nSeg) {
        throw std::runtime_error("peer_descs/ports/tags size mismatch: " + std::to_string(peerDescs.size()) +
                                 "/" + std::to_string(ports.size()) + "/" + std::to_string(tags.size()));
    }
    if (nSeg == 0) {
        throw std::runtime_error("no segments to link");
    }
    if (g >= g_endpointNum) {
        throw std::runtime_error("core index " + std::to_string(g) + " out of range (endpoints=" +
                                 std::to_string(g_endpointNum) + ")");
    }
    if (g != g_mcNum) {
        throw std::runtime_error("make_mc_core out of order: g=" + std::to_string(g) +
                                 " expect=" + std::to_string(g_mcNum) + " (sequential waves required)");
    }
    for (uint32_t s = 0; s < nSeg; ++s) {
        if (peerDescs[s].size() != sizeof(EndpointDesc)) {
            throw std::runtime_error("peer desc size mismatch on seg " + std::to_string(s));
        }
    }
    std::vector<HcommChannelDesc> descs(nSeg);
    std::vector<std::string> chNames(nSeg);  // 持有所有权防悬垂
    if (HcommChannelDescInit(descs.data(), nSeg) != 0) {  // 连续初始化 nSeg 个 desc（官方批量语义）
        throw std::runtime_error("HcommChannelDescInit failed");
    }
    for (uint32_t s = 0; s < nSeg; ++s) {
        descs[s].remoteEndpoint = *reinterpret_cast<const EndpointDesc *>(peerDescs[s].data());
        descs[s].notifyNum = 1;
        descs[s].exchangeAllMems = true;  // 每段单内存，建链时全量交换
        descs[s].role = HCOMM_SOCKET_ROLE_CLIENT;
        descs[s].port = ports[s];  // 全部用 base：listen 是 endpoint 级，非通道级
        descs[s].qos = 0;
        chNames[s] = tags[s] + "_" + std::to_string(g);  // tag 唯一化（配对键），与 emsd tag_i 同规则
        descs[s].channelName = const_cast<char *>(chNames[s].c_str());
    }
    printf("[cli] %s make_multi_channel_handle(core %u) enter, segs=%u\n", TsNow(), g, nSeg);
    HcommResult ret = asc::make_multi_channel_handle(g_endpoints[g], descs.data(), nSeg, &g_mc[g]);
    printf("[cli] %s make_multi_channel_handle(core %u) ret=%d\n", TsNow(), g, ret);
    if (ret != 0 || g_mc[g] == 0) {
        for (uint32_t j = 0; j < g; ++j) {  // 失败回滚：销毁已建句柄（通道随句柄批量销毁）
            (void)asc::destroy_multi_channel_handle(g_mc[j]);
            g_mc[j] = 0;
        }
        g_mcNum = 0;
        throw std::runtime_error("make_multi_channel_handle(core " + std::to_string(g) + ") ret=" +
                                 std::to_string(ret) + " (check peer emsd state / readiness log)");
    }
    g_mcNum = g + 1;
    return g_mc[g];
}

// 全核建链（兼容入口）：内部按波次顺序逐核调用 cli_make_mc_core。
// 返回 [nCores] 个 multi_channel_handle（u64 设备地址，内核 rmt_multi_channels 表元素）。
std::vector<uint64_t> cli_make_mc(const std::vector<std::string> &peerDescs,
                                  const std::vector<uint16_t> &ports, const std::vector<std::string> &tags)
{
    if (!g_inited) {
        throw std::runtime_error("not inited");
    }
    if (g_mcNum != 0) {
        throw std::runtime_error("mc already created (destroy_mc first)");
    }
    std::vector<uint64_t> handles(g_endpointNum, 0);
    for (uint32_t g = 0; g < g_endpointNum; ++g) {
        handles[g] = cli_make_mc_core(g, peerDescs, ports, tags);
    }
    printf("[cli] make_mc ok (per-core handles, shared Jetty per core), cores=%u segs=%u\n", g_endpointNum,
           static_cast<uint32_t>(peerDescs.size()));
    return handles;
}

// 销毁全部多通道句柄（通道随句柄批量销毁）。须先于 close（endpoint 销毁）调用。
void cli_destroy_mc()
{
    if (!g_inited) {
        return;
    }
    for (uint32_t g = 0; g < g_mcNum; ++g) {
        printf("[cli] %s destroy_multi_channel_handle(core %u) begin, mc=0x%llx\n", TsNow(), g,
               (unsigned long long)g_mc[g]);
        HcommResult ret = asc::destroy_multi_channel_handle(g_mc[g]);
        printf("[cli] %s destroy_multi_channel_handle(core %u) ret=%d\n", TsNow(), g, ret);
        g_mc[g] = 0;
    }
    g_mcNum = 0;
}

// 关闭：样例15 逆序纪律——mc 句柄 → MemUnreg → EndpointDestroy（防御性先清残留 mc）。
void cli_close()
{
    if (!g_inited) {
        return;
    }
    if (g_mcNum != 0) {  // 防御：mc 未显式销毁（销毁 endpoint 前须销毁其上共享 Jetty 的通道）
        cli_destroy_mc();
    }
    for (uint32_t g = 0; g < g_memNum; ++g) {
        if (g_memHandles[g] != nullptr && g_endpoints[g] != nullptr) {
            (void)g_api.HcommMemUnreg(g_endpoints[g], g_memHandles[g]);
        }
        g_memHandles[g] = nullptr;
    }
    g_memNum = 0;
    g_memDesc = nullptr;
    g_memDescLen = 0;
    for (uint32_t g = 0; g < g_endpointNum; ++g) {
        if (g_endpoints[g] != nullptr) {
            (void)g_api.HcommEndpointDestroy(g_endpoints[g]);
            g_endpoints[g] = nullptr;
        }
    }
    g_endpointNum = 0;
    g_inited = false;
}

PYBIND11_MODULE(_cli, m)
{
    m.doc() = "ems client side hcomm binding (per-core endpoints + asc::make_multi_channel_handle)";
    m.def("init", &cli_init, py::arg("device_id"), py::arg("rootinfo") = "/etc/hccl_rootinfo.json",
          py::arg("acl_lib") = "libascendcl.so", py::arg("hcomm_lib") = "libhcomm.so", py::arg("n_cores") = 1);
    m.def("local_desc", &cli_local_desc);
    m.def("mem_reg", &cli_mem_reg, py::arg("addr"), py::arg("size"), py::arg("tag") = "kv_hbm");
    m.def("mem_desc", &cli_mem_desc);
    m.def("mem_import", &cli_mem_import, py::arg("mem_desc"));
    m.def("make_mc", &cli_make_mc, py::arg("peer_descs"), py::arg("ports"), py::arg("tags"));
    m.def("make_mc_core", &cli_make_mc_core, py::arg("g"), py::arg("peer_descs"), py::arg("ports"),
          py::arg("tags"));
    m.def("destroy_mc", &cli_destroy_mc);
    m.def("close", &cli_close);
}
