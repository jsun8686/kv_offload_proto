# 设计：dsa_gather × 远端内存池适配（dsa_gather_rmt）

> 状态：**D1.0 / D1.1 / D1.2(图模式) / D2a(多核) 已验收**（远端 golden + torch e2e + NPUGraph +
> block-dim {1,2,4,8}×{恒等,perm,graph} 全绿，2026-11-24）；**跨机性能净载荷口径收口**
> （2026-11-26：大档 graph bd=2/4/8 = 1.41/2.94/**5.78 GB/s**，通道线性，瓶颈=WJE 消息率，
> UB 带宽未触及，§8.1；**粒度口径修正**——原版与内核均 per-token，早期 BW 数字虚高 128 倍已作废）
> **每进程单 bd 值 + 重要测试前重启 emsd**约束见 §9 遗留问题
> 上游参照：vllm-ascend-csrc `csrc/attention/dsa_gather`（原算子：Host swap memory → resident HBM，
> H2D 透明搬运）；golden 基准 = 其 `golden.py`（miss_mask 唯一闸门 + sentinel 零搬运对拍）
> 本仓已简化为 dsa_gather_rmt 单算子形态（gather_selection 系列及 V0 流水已移除，git 历史可溯）

## 1. 背景与定位

原版 `dsa_gather`（DSA = DeepSeek Sparse Attention）在 decode 流水回源 miss 记录：源是
**Host swap memory**（swapped memory 的 NPU VA，`DataCopy` 读触发 H2D 引擎透明搬运——慢路径，
与权重加载争 PCIe）。`dsa_gather_rmt` 把源替换为**远端 EMS 池**（emsd 段 HBM，URMA ReadNbi
按需回源，走独立超节点互连平面）——**纯远端**：无本地分支、无 0 哨兵（对比 gather_selection_rmt
保留 full 张量是接口同构包袱，本算子从设计之初砍掉源池张量）。

DSA 三算子流水位置不变：`lookup → (hit SFA ∥ gather(miss)) → miss SFA → DA merge`，gather 独立
stream 与 hit SFA 重叠（原版实测 98%+ 区间重叠）。

## 2. 接口（11 tensor + 2 attr = dsa_gather 8 保留 + 删 2 + 新增 3 rmt 表 + block_dim）

```python
h = torch_npu.npu_dsa_gather_rmt_submit(     # 纯提交原语（图捕获区间 / eager 通用）
    resident_kv_cache,         # [P_dst, BS, 1, kvDim] 原地写
    resident_rope_cache,       # [P_dst, BS, 1, ropeDim] 原地写
    resident_block_table,      # [numReq, W_dst] int32 batch 行→目标物理块
    host_block_table,          # [poolCap, W_src] int32 池行→源物理块（远端池页表，原样使用）
    request_pool_indices,      # [numReq] int32 batch 行→稳定池行（两跳源寻址的桥）
    topk_token_positions,      # [numReq, queryCount] int32 源 token 位置
    resident_slots,            # [numReq, queryCount] int32 目标 slot（lookup 输出）
    miss_mask,                 # [numReq, queryCount] int32 唯一搬运开关（1=miss 才搬）
    block_size, num_requests,  # attr（原样）
    # ★ 新增三表（源物理块坐标系 [P_src] int64，src_blk 查表，无 0 语义）
    host_rmt_channel,          # 块×核平铺→ChannelHandle（真实值，[P_src × blockDim]）
    host_rmt_kv_addr,          # 块→远端 kv 区基址（块内 [BS, kvDim] 连续）
    host_rmt_rope_addr,        # 块→远端 rope 区基址（块内连续）
)
torch.npu.synchronize()                       # 完成判定（stream 同步归调用方）
torch_npu.npu_dsa_gather_rmt_result(h)        # 结果校验原语（错误码）
# eager 语义 = 上述三行显式组合（原地写，返回前数据已就绪）
```

**变化**：删 `host_kv_cache/host_rope_cache`（源恒远端）；增三表（`EmsPool.export_full_rmt_pool`
直接复用——远端布局与 gather_selection_rmt 同构：段内 [kv 大区][rope 大区]，行交错多节点）。
attr、resident 侧、pool entry 间接层、mask/校验语义**全部不变**。

**寻址链（miss pair）**：
`pool_entry = request_pool_indices[req_id]` → `src_blk = host_block_table[pool_entry][token/BS]`
→ `ch/addr = host_rmt_*[src_blk]` → `ReadNbi(ch, dst=resident 直写, src=addr+块内偏移×rec_bytes, len=rec_bytes)`。

## 3. 内核（kvops/kernel/dsa_gather_rmt.cpp，自研 kvops 风格）

- 语义基准 = golden.py：miss_mask 闸门（命中/padding 零搬运）→ 索引非负 → 逻辑块不越表宽 →
  物理块不越池（三层校验全在 AIV，不回 CPU）
- **纯 ReadNbi 直写 resident 池**（无 UB staging、无本地 MTE 流水——比 gather_selection_rmt 更薄）；
  **per-token 粒度** kv/rope 各一发（1KB/128B，ReadNbi 无对齐/粒度约束已实证）——
  **与原版逐语义对齐**（原版 dsa_gather.cpp:130-139 `DataCopy len=kvRecordElements=size(3)`
  单 token 向量；host 头 :293-296 "record dimension"=第 3 维——原版"record"即 token 级向量，
  本仓早期 REC_BYTES 误乘 BLOCK_SIZE 的口径已修正，§8.1）
- **原生多核数据并行**：pair（req_id×query_id）按核均分（尾核+1），核间零依赖；blockDim=1 即单核
  （同一代码路径，非独立分支）；status 每核独立 64B 槽（status + blockIdx*64）
- 行首元数据（pool_entry）提循环外，行切换重取；`pair+1 < pairEnd` 防尾读
- 收尾：去重通道集（≤8）逐个 `Commit<PIPE_MTE3> + Drain`（V2 多通道成果移植）
- 错误码：`0x1xx` hcomm Init / `0x2xx` kv ReadNbi / `0x3xx` rope ReadNbi（`xx`=pair 序号，
  `[16:24]`=hcomm ret）/ `0x4xx·0x5xx` Commit/Drain（`[24]`=通道序号）/ `0x180+` 通道超上限
- 字节寻址参数化（kvElemSize/ropeElemSize ∈ {1,2}）支持 INT8+BF16 dtype 配对（V1 测试跑 fp16）
- residentInit 预留（恒 0=dense decode 布局；紧凑初始化布局 V1.1）

## 4. 并行策略（D2，三级递进——已收官）

| 级 | 方案 | 结论 |
|---|---|---|
| D2c | 直接多核共享 channel（blockDim=2） | ✗ **复现丢 WQE**：golden mismatch 且 rc=0 假完成（V0 结论坐实：同 channel 并发提交静默丢 WQE，非 9.2.1 特有） |
| D2a | 每核专属 channel（通道表平铺 + 批量建链） | ✅ **全绿收官**：block-dim {1,2,4,8} × {恒等, perm, graph} 全 PASS；建链 7~8s 全 READY；多核×图模式首验通过 |

### D2a 多通道机制（四轮实证踩坑沉淀，后续算子多核化直接复用）

1. **官方批量姿势**：一次 `HcommChannelCreate(descs[N], N, channels)` 数组调用。逐条独立调用
   N 次 (num=1) 时第 2 条在 `SocketMgr::GetSocket` 的 inUse 自旋等 `HCCL_CONNECT_TIMEOUT(120s)-10s`
   超时（SocketConfig 撞等前条未释放）——批量是官方文档明示的多通道用法（channelNum [1,1048576]）。
2. **配对维度是 channelName（tag）非 port**：listen 是 **endpoint 级单端口**（`StartListen→HcommEndpointStartListen`
   幂等），port=base+i 被架空。正确姿势：全部通道同 base port + **tag 唯一化**（`tag_i`，两端同规则）。
3. **GetStatus 是建链状态机推进器（功能件非查询件）**：connect 异步结果的收割（`RaGetAsyncReqResult`）、
   tag 发送、`GetOneSocket` 配对全部由其触发——**两侧都必须数组轮询全部 N 条**。emsd 侧"诊断线程"
   实为 server 侧驱动线程（只轮 ch0 时 ch1 成为孤儿通道：connect 无人收割 → 配对永不发生）。
4. **协议**：client 在 LINK_EXCHANGE 帧尾声明 channelCount（+4B），emsd 按需批量开通——通道数随
   `--block-dim` 单一事实源流动（协议零配置）。三表平铺 `[F_BLK × n_core]`（kv/rope addr 表不变），
   内核 `chTbl[q*coreCount+coreId]`，n_core=1 时与旧布局逐字节兼容。

建链形态：批量 Create 秒回（server/client 两侧）→ 两侧驱动轮询 → 7~8s 全 READY → N 条独立
数据面通道（每核独占 SQ → 无并发提交竞态，根治丢 WQE）。

## 5. golden 对拍（tests/test_dsa_gather_rmt.py）

- 数据公式照搬 golden.py：host 池按 `(global_token % 512) + ch + {0(kv),1024(rope)}` 填充 staging
  → `export_full_rmt_pool` 导出 + 三表；resident 池 fill(-1000) sentinel
- 期望映射：`source_slot = pool_entry × host_slots_per_entry + token`（active=miss 集合）；
  `dest_flat = batch_row × resident_slots_per_req + slot`；数据 + **untouched sentinel 精确对拍**
  （零搬运性质：touched ≡ miss 集合）
- 用例矩阵：恒等 / `--perm`（乱序槽位）/ `--block-dim {1,2,4,8}`（D2 矩阵）
- 规模：缩档（bs=4、QUERY=256、key_len=4096）跑正确性；原版规模（bs=4、QUERY=2048、
  key_len=128K）跑性能对照
- 约束：resident 池须在 cli mem_reg 注册范围（ReadNbi dst）——staging+resident 同一大 hbm 张量

## 6. 阶段计划

| 阶段 | 内容 | 验收 |
|---|---|---|
| **D1.0** | 文档 + 内核（多核结构、纯远端）+ args/launch/pybind + golden 测试 | ✅ 单核远端 golden PASS（恒等+perm，records=256） |
| **D1.1** | torch 壳 `torchops/dsa_gather_rmt_op.py` → `torch_npu.npu_dsa_gather_rmt` + e2e | ✅ e2e PASS（恒等+perm） |
| **D1.2 图模式** | 两层 API（submit/wait 拆分 + status 槽池化）+ `--graph` 用例 | ✅ dsa(恒等+perm) + gather_selection 图 e2e PASS（`tests/test_graph_probe.py` 实证 HostArgs 可捕获；EE1016 值校验陷阱已修，见 §7） |
| **D2** | block-dim 矩阵实测（D2c → 依结果 D2a） | ✅ D2c 负结果（共享 channel 丢 WQE 复现）；D2a 全绿：bd {1,2,4,8}×{恒等,perm}+bd8 graph e2e PASS（多通道机制见 §4） |

## 7. 图模式（NPUGraph，两层 API）

**Step1 实证**：`LaunchKernelWithHostArgs`+attrs 可被 NPUGraph 记录，远端 ReadNbi 数据面随图
重放正确（姿势 `torch.npu.graph(auto_dispatch_capture=True)`，对齐 sglang-0730 `NPUGraphRunner`）。

```python
h = npu_dsa_gather_rmt_submit(...)   # 纯提交（capture 区间内调用；launch 层零改造）
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph, auto_dispatch_capture=True):
    h = npu_dsa_gather_rmt_submit(...)
for _ in range(N):
    reset_outputs()                   # 图外 sentinel 重置
    graph.replay(); torch.npu.synchronize()
    npu_dsa_gather_rmt_result(h)      # 可选：图外错误码校验（golden 对拍亦兜底；纯读，不等待）
```

纪律（对齐 MemFabric 用例14）：warmup 图外 eager 首跑（内核 hcomm.Init 首执行不得在 capture 中）；
三表/页表/输出张量引用持有至最后回放；status 槽模块级池化复用（地址固定）。
eager 语义 = 外层显式三件组合（submit → synchronize → result），旧调用方按此拼装。
完成判定归 stream 同步（synchronize/Event）；result 只读结果——完成位契约校验（未同步误用显性报错）
+ 错误码校验（图回放下拿到内核错误码的唯一通道）。

## 8. 性能摸底（tests/test_dsa_gather_rmt.py，唯一测试）

**接口面**：仅 `torch_npu` 两件套原语（`load_dsa_gather_rmt_op` 挂载 submit/result；
eager = 外层显式组合三件）。
**流程**：每 (blockDim, mode) 点 = 建池(n_channels=bd) → 导出（`--perm` 可选打散布局；
大池导出按 512 行/片串行 launch+wait——`xds_ems_pool._write_chunk_rows`，WJE 深度保护，
见 §9.3）→ eager warmup 首跑 + **golden 对拍一次（PASS 行，不计入计时）** →
`torch.npu.Event` 计时（warmup×3 + repeat 中位）→ 结果行（time_us / records / moved_MB / BW_GB/s）。
**每进程单 bd 值**（规避 §9 遗留问题）；**重要测试前重启 emsd**（规避 §9.2 跨池累积）；
多 bd 矩阵 = 外层循环独立进程：

```
python -m tests.test_dsa_gather_rmt --device 0 --ems-master <ip:port>
    [--bs 4 --query-count 256 --key-len 4096 --misses-per-req 64]    # 规模全参数化（golden.py 命名）
    [--block-dim 1] [--mode eager|graph|both] [--repeat 10] [--perm]
# 矩阵（bash）：for bd in 1 2 4 8; do python -m tests.test_dsa_gather_rmt --block-dim $bd ...; done
```

| 参数 | 含义（对齐 vllm-ascend-csrc dsa_gather） | 性能量级示例 |
|---|---|---|
| `--bs` | num_requests | 4 |
| `--query-count` | 每请求 top-K query 槽位（决定 miss 记录数上限） | 256 / 2048 |
| `--key-len` | 每池行 KV 序列长度（决定远端池容量） | 4096 / 32768 / 131072（生产形状≈585MB 池） |
| `--misses-per-req` | 每请求 miss 记录数（均匀散布合成 miss_mask） | 64 / 512 / 2048 |
| `--perm` | 远端块布局随机洗牌 | 多节点打散 placement（任意 miss 局部性摊到各段→带宽聚合）；防内核顺序假设作弊 |

单 miss 记录 = 单 token 的 kv+rope = **1,152 B**（kv 1024B + rope 128B，fp16；与原版同
per-token 口径）；每次调用净载荷 = `bs×misses_per_req×1152B`（大档 8192×1152 ≈ 9.4MB）。

### 8.1 性能收口（2026-11-26，跨机 238→200，950PR，重启后干净态，净载荷口径）

> **口径修正**：早期 REC_BYTES 误乘 BLOCK_SIZE（虚高 128 倍，所有旧 BW 数字作废）；修正后
> 口径与原版/内核实现一致（per-token，§3 铁证）。**指标本质 = 消息率（WJE 吞吐）而非带宽**。

| 大档 graph（跨机，1,632~6,700us） | time_us | 净载荷 BW | 消息率 | 扩展比 |
|---|---|---|---|---|
| bd=2 | 6,700.5 | 1.41 GB/s | 2.44 M rec/s | 1x |
| bd=4 | 3,211.0 | 2.94 GB/s | 5.10 M rec/s | 2.09x |
| bd=8 | 1,632.2 | **5.78 GB/s** | **10.03 M rec/s** | 4.11x |

| 小档（跨机，bd=2） | eager | graph |
|---|---|---|
| time_us / 净载荷 BW | 223.3 / 1.46 GB/s | 202.3 / 1.46 GB/s |

- **通道严格线性**（每通道 ~2.5M rec/s 恒定）——D2a 每核独立通道扩展性保持；
- **真实瓶颈 = WJE 消息提交率**：bd=8 ≈ 10M 发/s（16384 发/1632us ≈ 100ns/发）——
  **UB 带宽从未被触及**（5.78 vs 双 plane 400 GB/s，利用率 1.4%）——1152B 小包下
  单位时间受限的是"发"数而非字节数；
- **跨机 = 同机**（时延无差、扩展同形——UB fabric 跨 Server 零损耗在消息率口径下保持）；
- **带宽优化方向（backlog）**：同块 miss 合并为整块 ReadNbi（len×128=144KB/发）→
  单发字节数×128，同等消息率下带宽口径可达 ~400 GB/s（8 通道饱和）——语义变化
  （同块 hit token 连带搬运，golden sentinel 对拍需联动），列为优化实验而非 bug。

**UB 物理上限分档**（`hccn_tool -g dev_info` 实证每口 400 Gbps=50 GB/s；rootinfo 分层）：
单口 50 / plane1（die0 双口）100 / plane2（die1 六口）300 / 双 plane 400 / 全卡 17 口
850 GB/s。当前建链取层 0 本卡端点 EID（`0000:0300`），hccp 按 EID 内嵌 server 字段跨层
路由（fabric 内 ECMP 多口负载均衡）。

参照基线：原版 910_93 H2D 路径 164 token 记录 98.78μs ≈ **1.9 GB/s**（swap 缺页式换入，
同 per-token 口径；本仓小档 1.46 GB/s 同量级，公平对拍需同规模条件，待 backlog）。

## 9. 遗留问题（open）

### 9.1 进程内多池重建 × block_dim≥2：hcomm device 侧状态污染（必挂）

**现象**（2026-11-25，稳定复现）：同一测试进程内跑完首个 bd 点（池销毁重建）后，后续任何
bd≥2 的点，warmup 首跑 `result` 报 `core 1 rc=0x10004ff`（Commit 失败：`0x400 + (ci<<24) +
ret=255`）。与 graph/eager、升/降序、launch 次数均无关；bd=1 作为后续点不挂（无 core1 参与）。

| 首点→次点 | 结果 | 次点 core1 参与 |
|---|---|---|
| 1→2 / 4→2 / 2→4 | 挂 core1 ci=1 ret=255 | ✓ |
| 2→1 | PASS | ✗（bd=1 仅 core0） |
| 单点 / 独立进程每 bd | 全 PASS | —（首点） |

**数学矛盾（未解）**：bd=2 单节点下 core1 去重后必然仅 1 条通道（`chTbl[q*2+1]` 恒 h1），
Commit 循环 `ci` 只能为 0；实测恒 ci=1 → 错误码本身证明内核行为已偏离预期语义（ci 编码
误读 / 内核读到 stale 表 / hcomm device 状态污染使计数错乱，三者未定）。

**根因线索（源码实证，hcomm=D:\code\hcomm，与当时 NPU 9.1.0 二进制行号精确一致；基线已迁 9.2.1，行号仅供历史对照）**：
- `AicpuTsChannelHelper::g_BinHandle`（静态全局，仅 AICPU/AICPU_TS 引擎路径赋值）——
  我们全程 `COMM_ENGINE_AIV` → 恒 null → `HcommChannelDestroy` 内
  `if (!deviceHandles.empty() && binHandle)` 静默跳过 `ChannelKernelDestroy`
  （"RunAicpuChannelDestroyV2"）→ **AIV 通道 device 侧实体从不清理**（host 两张表清理正常）。
- 日志佐证：`[pool] channel_destroy done (+0.0s)` 瞬间返回，无内核下发痕迹。
- 已排除：本仓 host/Python/内核三层无"只首次赋值"全局（逐层排查过）；
  impl 层（`asc/impl/.../platform_v310|hcomm_aiv_urma.h`）Commit ret=255 语义未取得。

**规避（已落地）**：测试改 `--block-dim` 单值/进程（§8）；矩阵 = 外层循环独立进程。

**待办**：① 回传 platform impl 头（device 侧 Commit/Init 与 255 返回点）；② emsd plog
`pre-alloc dev entity` 行对比两次 ChannelCreate 的实体地址（复用旧位 vs 新分配）；③ 依据
根因评估 kvops close→re-init 强制 device 上下文重建，或向 hcomm 侧上报（bug 素材已齐）。

### 9.2 emsd 跨池累积（跨机放大）：多池后通道批量创建 HCCL_E_INTERNAL（重启恢复）

**现象**（2026-11-26，跨机 238→200）：emsd（15:09 起）连续服务 4 个池（累计 10 条通道）
后，第 5 池 `n_channels=8` 的 client 批量 `HcommChannelCreate` 返回 `ret=4`
（`HCCL_E_INTERNAL`，hcomm 枚举实证）。**重启 emsd → 8 通道一次成功**（READY 全绿，
性能正常）。

**判别结论**：与 §9.1 同族的**跨机放大**——AIV 通道 device 实体不清理（§9.1 根因线索
同源）+ URMA 资源随池数增长，触某个上限后批量创建报内部错误。规避 = **重要测试前重启
emsd**（§8 纪律）；根治同 §9.1 待办（hcomm 侧）。

### 9.3 失败池污染次池：首跑慢路径（归档，根因已消除）

**现象链**（2026-11-26）：大档导出 0x3ff 失败（当时 scatter 单次 launch 全量行，Commit
ret=255，§9.1 同族）→ 该池异常退出后**下一个池** gather graph 首组计时 306ms/3.94 GB/s
（同命令稳态 6.7ms/180 GB/s，差 45.7 倍）→ 再下一个池自愈恢复；重启后首池首跑直接
正常（1,632us）。**归因**：失败池通道残留 WJE（destroy 只清 host 侧）污染复用同地址的
次池通道（首几批慢/重传），非"首跑慢"本身。

**根治（已落地）**：导出分片（`batch_write_alllayers` 512 行/片串行 launch+wait，WJE
深度保护）消灭 0x3ff 根因；`run_bd` try/finally 保证 destroy 执行（消灭 Bus error 次生、
双执行已修）。此路径不再出现，归档备查。
