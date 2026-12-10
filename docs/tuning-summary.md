# DeepSelect BF16 调优记录

更新时间：2026-10-19（Asia/Shanghai）

## 当前基线

- 算子：BF16 DeepSelect TopK，目标设备 BW1100/HCU，gfx938。
- 正确性基线：用户已确认当前版本完整 BF16 golden 为 `All 46818 cases passed!`。
- 构建：HIP，`DEEP_SELECT_HIP_OPT_LEVEL=1`，`DEEP_SELECT_HIP_JOIN_GLOBALCOPIES=0`，公共头文件变更后强制 `touch csrc/hip_kernels/v3/instantiations/*.hip`。
- 双 buffer：`smem.tma_load_buf[2][...]` 保留，后续可用于真正的软件流水和预取；本记录中的候选没有删除或改变它。
- 性能基线文件：[`perf/hytopk_bf16_pre_tune_baseline.csv`](../perf/hytopk_bf16_pre_tune_baseline.csv)。

## 已完成的调优和实验

### 1. MLS / 2048 档

曾尝试在 2048 档使用 MLS，并完成编译、布局探针和多组正确性测试。由于 HIP 镜像同步、同步边界和偶发正确性问题，最终恢复为 plain global load；当前版本不使用 MLS。

相关记录：

- `verify/mls_bf16_compile_smoke.cpp`
- `verify/mls_bf16_layout_probe.cpp`
- `verify/full_bf16_golden_plain_2048_no_mls.log`
- `docs/current-correctness-debug-status-2026-10-14.md`

结论：MLS 版本没有作为当前性能基线保留。

### 2. 双 histogram

尝试过每个 wave 使用独立 histogram 副本，生成了 [`perf/hytopk_bf16_two_hist_perf.csv`](../perf/hytopk_bf16_two_hist_perf.csv)。相对当时基线，四档结果如下：

| batch | K | 基线 us | 双 histogram us | speedup |
|---:|---:|---:|---:|---:|
| 256 | 512 | 3779.635 | 4080.158 | 0.9263x |
| 256 | 1024 | 4091.078 | 4397.918 | 0.9302x |
| 256 | 2048 | 7084.865 | 7427.516 | 0.9539x |
| 256 | 4096 | 8696.320 | 8897.115 | 0.9774x |

结论：双 histogram 未作为当前版本保留；早期测量在当时基线上回归。后续如有新的冲突证据，可在当前稳定基线上单独重新评估；这不等于双 buffer 被删除。

### 3. 删除相邻冗余 `__syncthreads()`

尝试删除 LSB pivot histogram 后两个相邻同步点中的一个，修改位置为 `csrc/cuda_kernels/common_parts.cuh` 的 `compute_pivot_and_quota()`，并同步到 HIP 镜像。定向编译成功，但四档 CSV 没有稳定收益：

| K | 候选相对基线 |
|---:|---:|
| 512 | 慢约 0.52% |
| 1024 | 快约 0.57% |
| 2048 | 慢约 0.61% |
| 4096 | 慢约 0.18% |

因此该候选已恢复。记录和备份：

- [`perf/hytopk_bf16_no_redundant_lsb_barrier.csv`](../perf/hytopk_bf16_no_redundant_lsb_barrier.csv)
- `verify/backup_before_remove_redundant_barrier.patch`
- `verify/build_restore_redundant_lsb_barrier.log`

### 4. 长行重构触发阈值 `/4 -> /2`

已保留的候选位于 `common_parts.cuh` 的 `reconstruct_trigger`：长行减少重构频率，保留短行路径不变。该候选不改变选择规则、索引布局、NaN 判定或双 buffer。

状态：源码已同步、扩展已编译。`verify/replay_reconstruct_half_threshold.log` 已完成 5 轮历史失败用例回放，末尾为 `NO_FAILURE_CAPTURED`。首轮四档性能已生成于 `perf/hytopk_bf16_reconstruct_half_threshold.csv`：

| K | 基线 us | `/2` us | speedup |
|---:|---:|---:|---:|
| 512 | 4055.436 | 3879.20 | 1.045x |
| 1024 | 4414.636 | 4120.08 | 1.071x |
| 2048 | 7384.634 | 6907.27 | 1.069x |
| 4096 | 8872.552 | 7903.59 | 1.123x |

首轮结果显示四档均有收益，K=4096 约提升 10.9%。

重复测量 `perf/hytopk_bf16_reconstruct_half_threshold_repeat2.csv` 已完成，结果保持稳定：

| K | 首轮 us | 重复 us | 相对基线提升（重复） |
|---:|---:|---:|---:|
| 512 | 3879.20 | 3880.08 | 4.32% |
| 1024 | 4120.08 | 4121.76 | 6.63% |
| 2048 | 6907.27 | 6912.47 | 6.39% |
| 4096 | 7903.59 | 7906.63 | 10.88% |

`perf/profile_out/xprof_hytopk_b256_v1048576_k2048/1684771_python3.10.perf` 和
`perf/profile_out/xprof_hytopk_b256_v1048576_k4096/1685080_python3.10.perf` 已生成；`.perf`
需要在 XCompute 中查看具体计数，当前环境不能直接解析其内容。

完整 BF16 golden 已由用户确认通过（`All 46818 cases passed!`）。因此该候选满足正确性门槛。

### 5. 长行重构触发阈值 `/2 -> /1`

在 `/2` 基线上继续评估：所有长行均在 `RECONSTRUCT_THRESHOLD` 满时才触发已有的
`reconstruct()`，不改变比较、选择、索引、NaN、LDS 布局、同步顺序或 `tma_load_buf[2]`。
它减少长行扫描期间的重构 histogram、LDS 访问和 block 同步次数。

两次 K=4096 定向测量为 7374.633 / 7379.596 us；`/2` 的重复测量为 7906.634 us，
K=4096 约提升 6.7%。定向历史回放（K=4096 相关 case 4、6、7 各 3 次）全部通过，
记录在 `verify/replay_reconstruct_full_threshold_k4096.log`。四档结果如下：

| K | `/2` us | `/1` us | 相对 `/2` 提升 |
|---:|---:|---:|---:|
| 512 | 3880.077 | 3840.960 | 1.01% |
| 1024 | 4121.757 | 3970.080 | 3.68% |
| 2048 | 6912.474 | 6672.080 | 3.48% |
| 4096 | 7906.634 | 7378.560 | 6.68% |

性能文件为 [`perf/hytopk_bf16_reconstruct_full_threshold.csv`](../perf/hytopk_bf16_reconstruct_full_threshold.csv)，
构建日志为 `verify/build_reconstruct_full_threshold.log`。

Skill 的 `orchestrate.py open-iter` 使用 XCU 对 K=4096 再采样，结果位于
`perf/skill_runs/run_20261019_160615/iterv2/`：目标 kernel 时长为 7337.12 us，
收集到 198 项指标；roofline 记录 HBM 106.73 GB/s、LDS bank conflict/access 0.50、
L2 hit 61.26%。完整 BF16 golden 已通过：
`verify/full_bf16_golden_reconstruct_full_threshold.log` 末尾为
`All 46818 cases passed!`。

### 6. 初始化阶段直接写入 `init_buf`

按 skill 的 `memory.lds_tiling` 方向尝试：初始化轮次原先经过
`tma_load_buf[0]`，再复制到 `incoming_topk_pairs` 中的 `init_buf`。候选改为直接
向最终的 swizzled `init_buf` 写入，主扫描的 `tma_load_buf[2]` 双 buffer 完全不变。

定向回放 `verify/replay_direct_init_load.log` 中 case 4、6、7 各两次均通过。四档
150-run 测量结果为 `perf/hytopk_bf16_direct_init_load.csv`：K=512 快约 1.0%，K=2048
快约 1.3%，但 K=1024 慢约 0.3%，K=4096 持平。因此没有形成稳定收益，候选已完整撤回；
源码工作树只保留本轮开始前已有的同步改动。

### 7. 单份寄存器 survivor buffer（已撤回）

按 skill 的 `compute.register_pressure_control` 方向，尝试把 `reg_surv[2]` 改为
`reg_surv[1]`，固定写回槽 0。该方案保持 `tma_load_buf[2]` LDS 双 buffer 不变；进入
`reg_surv_scatter()` 前所有线程已完成旧 survivor 的读取和 `local_selected` 构造，因此定向
正确性回放（case 4、6、7 各 3 次）全部通过，记录在
`verify/replay_one_reg_survivor.log`。

四档 150-run 结果为 `perf/hytopk_bf16_one_reg_survivor.csv`。K=4096 为 7555.44 us，
劣于当前 `/1` 基线约 7378.56 us；候选没有稳定收益，已完整撤回并重新构建基线扩展。

### 8. reconstruct 写回循环取消强制展开（已撤回）

第 6 轮 skill/XCU 采样在 HCU 2 上仍显示低执行 IPC 和高 stall，而 HBM 与 LDS bank
conflict 没有饱和。按 `compute.register_pressure_control`，候选仅将 reconstruct 写回筛选循环
从 `CUTE_UNROLL` 改为 `#pragma unroll 1`，以降低 `pair_words`、比较临时量和
`local_selected` 的寄存器活跃范围。定向回放 case 4、6、7 各两次均通过，记录在
`verify/replay_reconstruct_writeback_no_unroll.log`。

四档 150-run 测量位于 `perf/hytopk_bf16_reconstruct_writeback_no_unroll.csv`。K=4096 为
7378.00 us，与基线无可归因差异；没有稳定收益，因此候选已撤回并重新构建基线。

### 9. LSB histogram 同地址原子合并（已撤回）

按 skill 的 memory.lds_bank_conflict 方向，尝试在 LSB radix histogram 中将同一
bf16x2 的两个相同 bucket 原子 +1 合并为单次 +2。这在非 pivot MSB bucket 的
sink bucket（256）上可减少同地址原子操作，且不改变 histogram 计数、LDS 布局或同步。

历史失败用例 case 4、6、7 各 3 次以及全相等 BF16 压力测试（四档 K、sorted/unsorted、
每组 20 次）均通过。四档 150-run 结果为
perf/hytopk_bf16_lsb_same_bucket_atomic_merge.csv：K=512/1024/2048 仅约
0.3%–0.9% 改善，K=4096 为 7375.92 us，与 /1 基线约 7378.56 us 无可归因差异。
收益不稳定，候选已撤回并重建基线。

### 10. direct global-to-LDS loader（已撤回）

按 skill 的 memory.global_to_lds_async 方向，新增
verify/raw_buffer_load_lds_probe.cpp。该最小探针验证
__builtin_amdgcn_raw_buffer_load_lds 在 gfx938 上可编译且线性 16B/lane 传输正确，
日志为 verify/raw_buffer_load_lds_probe.log。

随后仅替换主 loader 的完整 16B 分支，保留尾部标量填充、swizzle、双 buffer 与现有
wait/barrier。不幸的是，历史失败回放立即出现大规模结果错误，说明线性探针的 raw-buffer
descriptor/offset 语义不足以覆盖本算子的置换段和 swizzled LDS 地址契约。该集成没有
进入性能测试，已完整撤回并重建基线；最小 probe 保留在 verify/ 供后续单独研究。

### 11. reconstruct pivot invariant hoisting（已撤回）

按 skill 的 `latency.invariant_hoisting`，尝试将 reconstruct 写回选择循环中不随 `m`
变化的 pivot BF16 值及其 distorted 值移出循环。该改动不改变数据布局、选择语义、LDS
读写或同步边界。历史失败回放 7 个用例各 2 轮均通过，见
`verify/replay_reconstruct_pivot_invariant_hoist.log`。

四档 150-run 结果位于 `perf/hytopk_bf16_reconstruct_pivot_invariant_hoist.csv`。K=4096
为 7364.24 us，对 /1 基线约 7378.56 us 的差异仅约 0.19%，其余档位没有一致收益；
视为测量噪声，候选已撤回并重建基线。

### 12. survivor LDS 向量读取（已撤回）

按 skill 的 `memory.lds_tiling`，尝试在 `reg_surv_scatter()` 的发布阶段，将连续且 16B
对齐的两个 survivor pair 合为一次 `ld_shared<4>` 读取；K=512 保留原单 pair 路径，三个
既有 block 同步均未修改。历史失败回放 7 个用例各 2 轮均通过，见
`verify/replay_reg_surv_vector_lds_load.log`。

性能结果为 `perf/hytopk_bf16_reg_surv_vector_lds_load.csv`。K=4096 变为 7531.84 us，较
/1 基线约慢 2.1%，故该候选已撤回并重新构建基线。这表明此路径的原有 64-bit LDS 读取更适合
当前寄存器和 LDS 调度。

## Profile 观察

XCompute/xprof 截图显示：

- K=4096 的 LDS bank conflict/access 约 0.89%，K=2048 约 0.45%，不是当前首要瓶颈。
- K=2048/4096 的资源使用和驻留更差，K=4096 代表实例约 112 SGPR/wave、较低 active waves，并有明显寄存器压力。
- 直接删除同步点收益不足，说明单纯减少一个 block barrier 不是有效方向。

更新后的 XCU 环境已可用。XCU 对当前 `/2` 候选在 `batch=256, vocab=1048576` 下采样：

- K=512 目标 kernel 的执行 IPC 为 0.56，LDS bank conflict/access 为 0.16，LDS latency 为 67.5 cycles。
- K=4096 目标 kernel 的执行 IPC 降到 0.33，LDS bank conflict/access 为 0.63，LDS latency 为 99.8 cycles；VMEM Util 仅 0.32%。
- K=4096 的 LDS bank conflict cycles 和 address conflict cycles 分别约为 3,645 万和 2,265 万。因此下一项候选应聚焦重构阶段的 LDS 访问映射与寄存器/共享内存往返，不能把重点放在 HBM 带宽。

采样产物在 `perf/xcu/hytopk_b256_v1048576_k512_minimal/` 与
`perf/xcu/hytopk_b256_v1048576_k4096/`。XCU 的 `-K topk_kernel` 过滤曾导致被包装进程退出；当前可靠命令不使用过滤器，再通过 dispatch summary 选择目标 kernel。

这些数值来自用户导出的 `.perf` 截图；CSV 用于端到端时间和带宽比较，`.perf` 用于解释瓶颈和确认资源变化。

## 后续调优规则

1. 每次只改一个局部机制，优先选择能保持算法和同步语义不变的候选。
2. 先编译，再做 K=2048/4096 定向正确性和历史失败用例回放；通过后再跑四档 CSV。
3. 四档没有稳定收益，或任一正确性测试失败，立即撤销候选。
4. 只有稳定收益并完成完整 golden 后，才抓对应 XCU profile 并提交。
5. 以 `csrc/cuda_kernels/` 为源文件；构建生成 HIP 侧内容。公共 `.cuh` 修改后必须强制重编译全部 HIP 实例，确认扩展时间戳更新。
6. 临时验证脚本和日志只放 `verify/`；性能 CSV、xprof 输出和性能日志只放 `perf/`；报告放 `docs/`。

## 当前结论

长行重构阈值 `/1` 已由四档基准、K=4096 重复测量、历史失败用例回放、完整 BF16 golden 与 XCU profile 验证，作为当前有效基线保留。双 histogram 当前未保留，但可在后续以当前基线重新单独评估；删除相邻同步点没有稳定收益。

### 13. lane prefix 从五次 ballot 缩为四次（待完整 golden）

按 skill 的 `latency.wavefront_shuffle_reduction` / 指令数方向检查主扫描路径。已启用的四个
BF16 实例均满足每线程每轮最多八个元素，因此 `num_new_incomers` 只可能使用二进制位 0–3。
原实现固定执行五次 wave ballot 来计算 lane prefix；本轮改为四次，并以
`static_assert(NUM_ELEMS_PER_THREAD_PER_ROUND <= 8)` 固定这一前提。该改动不调整 LDS
布局、双 buffer、原子直方图、barrier 或选择规则。

历史七个失败形状连续两轮均通过，记录于
`verify/replay_lane_prefix_four_ballots.log`。两次四档 150-run 测量分别为
`perf/hytopk_bf16_lane_prefix_four_ballots.csv` 和
`perf/hytopk_bf16_lane_prefix_four_ballots_repeat.csv`。第二次的中位数为：K=512
3799.84 us、K=1024 3958.40 us、K=2048 6574.96 us、K=4096 7366.16 us；相对 `/1`
基线约提升 1.1%、0.3%、1.5%、0.2%。正在进行完整 BF16 golden 验证。

### 14. 主扫描循环真实软件流水 + scatter 位循环改为静态展开（已写回，skill 闭环）

通过 `hygon-hip-kernel-optimizer` skill 完整走完一轮 branch-and-select 闭环（run
`verify/skill_case/run_20261020_203623`）。结构化预分析发现 `scan_segs` 主循环（`common_parts.cuh`）
虽然声明了 `tma_load_buf[2]` 双缓冲，但每轮都是"等待→加载→等待→计算"同步执行，round i+1 的
全局加载从未在 round i 的计算期间提前发出；同时 scatter 阶段的 `while(mask!=0)` 逐位弹出循环的
循环次数（0-8）按 lane 变化，导致整个 wavefront 卡在最慢的 lane 上。

两处改动（均不改变选择规则、LDS 布局、原子直方图或双 buffer declare）：
- `memory.software_pipelining`：主循环改为真正的 prologue/steady-state 流水：循环外发出 round 0
  的加载；循环内每轮只等待"已经在途"的数据，立刻把 round i+1 的加载发到另一个 buffer 槛，再做
  round i 的计算，去掉了原来每轮一对多余的"加载前"等待/barrier。
- `latency.branch_divergence_elimination`：把 scatter 的 `while(mask)` 逐位弹出改为对
  `NUM_ELEMS_PER_THREAD_PER_ROUND`（≤8）的静态展开循环，消除按 lane 变化的循环次数。

另外尝试 `compute.launch_config_wave64`（把 K=4096 档的 `TARGET_OCCUPANCY` 从 1 提到 2）在编译期
成功，但在 **launch 期触发硬断言** `smem_size * TARGET_OCCUPANCY <= args.shared_memory_size_per_sm`
(`topk_select.cuh:217`)：K=4096 档的共享内存已经接近占满 64KB LDS，occupancy=2 必然超限；gx938 也
没有 cluster/多 CTA/行 的路径可以替代增大 grid。该候选已完整撤回（`csrc/api.cpp` 与 8 个
`maxtopk_4096_numthreads_256` 实例文件均恢复为 occ=1），不在最终写回中。

四档 150-run 对照（同一 GPU、同一会话内先后测量，baseline 用备份的 `.so` 重新基准，排除跨会话噪声）：

| K | 基线 us（2 次均值） | 候选 us（2 次均值） | 相对变化 |
|---:|---:|---:|---:|
| 512 | 3851.5 | 3851.0 | -0.01%（噪声内） |
| 1024 | 4005.6 | 4005.2 | -0.01%（噪声内） |
| 2048 | 6732.3 | 6729.8 | -0.04%（噪声内） |
| 4096 | 7510.4 | 7348.0 | **-2.14%** |

历史 7 个失败用例（`verify/replay_golden_failures.py`，含窄值域高并列场景）全部通过。完整 BF16
golden 回归 `verify/full_bf16_golden_skill_loop_result.log` 结尾为 `All 46818 cases passed!`。

该候选已写回 `csrc/cuda_kernels/common_parts.cuh`（源码树当前状态即为写回后状态）。skill 内部单次
分支基准测得 1.76% 提升，略低于 skill 默认 2.0% 噪声阈值，因此 `state.json` 未自动把它标记为
"improved"；但多次独立重复测量（skill 分支基准两次、本记录的受控 A/B 两次）一致落在 1.8%-2.1% 区间，
明显超出测量噪声，故作为真实、窄域（仅影响长行/K=4096 档，K=512/1024/2048 完全不受影响）的收益保留。

### 15. K=2048/4096 档 producer/consumer wave 拆分（已写回，commit `ce25f2b`）

**背景**：在双缓冲基础上继续尝试"真正解耦的 producer/consumer 流水"（让 producer warp 提前多轮发出
全局加载，不必每轮都跟 consumer 对齐）。排查发现 GCN/CDNA 的 `s_barrier` 是整个 workgroup 级别的硬件
屏障——同一个 workgroup 内的所有 wave 必须执行相同次数、相同顺序的 `s_barrier`，否则先到的 wave 会
死等永远不会再执行这条 barrier 的 wave。这排除了"producer 跳过部分 barrier 独自超前"的设计，因此选择
风险更低的路线：producer/consumer 仍然按轮同步（每轮执行同样多次 `s_barrier`），只是轮内分工不同——
consumer warp 做本轮 `hit_mask` 计算，producer warp 提前发出下一轮的全局加载，二者在硬件 wave 调度器
层面自然重叠，不需要任何新的同步原语。

**实现**：`common_parts.cuh` 新增 `USE_PRODUCER_CONSUMER_SPLIT`，由
`NUM_SEGS_PER_ROUND * 2 == NUM_WARPS` 这个几何关系自动判定（不新增 Config 参数）；consumer warp 固定在
`warp_idx < NUM_ROLE_WARPS`（前半，threadIdx.x/warp_idx 语义与未拆分版本完全一致，几何公式零改动），
producer warp 在后半，只需要一个本地下标重映射来发起加载调用。`NUM_THREADS` 翻倍（4 wave → 8
wave），`b`（elements_per_round）、`reconstruct_threshold` 不变。K=512/1024 未受影响，仍是 8
wave 原生配置（不是拆分出来的）。

**K=2048 档**（4 wave → 8 wave，4 consumer + 4 producer）：三轮验证（冒烟 → 方向性重放×3 →
`perf_check.py`×3）显示名义收益约 6.610ms → 6.38~6.44ms（-2.65%左右），但同一批测量里未改动的
512/1024/4096 档也出现了 1-1.6% 的系统级漂移，扣除漂移后保守估计真实收益约 1-1.5%。

**K=4096 档**（同样 4 wave → 8 wave，`b`/`reconstruct_threshold` 不变）：收益明显更大，~7.339ms →
~6.901ms（**约 -6%**）。做了受控拆解实验定位收益来源：在相同 8-wave/split 结构下，用一个额外的
全体共享屏障强制 consumer 也等 producer 的 load 落地后才开始计算（消除重叠，但保留线程数翻倍），测得
~7.112ms。三段对比：
  - unified 4-wave（7.339ms）→ split 8-wave 无重叠（7.112ms）：**-3.10%**，纯粹是 `reconstruct()`
    寄存器路径（`MAX_TOPK>1024`）获得双倍线程并行度带来的，和 producer/consumer 重叠无关；
  - split 8-wave 无重叠（7.112ms）→ split 8-wave 有重叠（6.901ms）：**-2.96%**，才是真正的
    预取/计算重叠收益。
  两个效应大致五五开。K=2048 档同样做了"有重叠 vs 无重叠"对照（6.663ms → 6.381ms，重叠本身贡献
  -4.24%），但因为 `reconstruct_threshold` 只有 K=4096 档的一半，翻倍线程本身能白捡的那部分收益很小，
  所以 K=2048 档的净收益几乎全部来自重叠本身。

**反向实验（已撤销，无收益）**：尝试过不拆分 warp、只把 unified 循环里"发 load → 等 load → 计算"的发出
时机往前挪一轮（shift-by-one 软件流水，同一组线程内重排指令，不增加 wave 数），在 K=4096 档实测收益
~0%（7.339ms → 7.339ms，噪声内）。说明这一层的访存延迟本来就已经被现有双缓冲充分掩盖，光靠重排指令
拿不到额外收益；K=4096 档真正见效的是"wave 数翻倍"这个动作本身（既带来线程并行度，也带来重叠窗口）。
该实验已完整撤销，不在最终写回中。

**校验**：完整 BF16 golden（46818/46818 用例）全部通过，历史 7 个失败用例重放×3 稳定通过。已提交
commit `ce25f2b`（`csrc/api.cpp`、`common_parts.cuh`、`setup.py`、16 个新/改名实例化 `.cu` 文件），
已推送到 `origin/main`；与 `deeplearing/main` 远端分叉后已完成 merge（`44882cf`/`8d7129e`/`00e702e`
三个对方 commit 带回了一批生成产物——`.pyc`/`.o`/`.so`/build 日志等，已确认构建流程会在下次编译时
自动用 hipify 重新生成并覆盖这些生成文件，不影响正确性），合并后重新跑过一遍完整 golden 回归同样
`All 46818 cases passed!`，已推送到 `deeplearing/main`。
