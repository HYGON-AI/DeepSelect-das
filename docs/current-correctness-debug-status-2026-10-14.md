# BF16 正确性调试现状（2026-10-14）

## 当前状态

当前工作区的 2048 档已经**不再使用 MLS**。`common_parts.cuh` 中不存在
`matrix_load`、`load_main_round_from_gmem_mls` 或 MLS 资源描述符；四档主扫描均通过
`load_round_from_gmem()` 将数据写入原有 swizzle LDS 布局。

当前扩展能够编译，BF16 NaN guard 的 512 / 1024 / 2048 / 4096 四档测试通过。
但完整 BF16 golden 仍未全通过，因此当前版本不能作为正确性完成版本，也不应以它作为
后续性能调优的基线。

## 观测到的问题

完整 golden 包含 46818 个 BF16 case。失败具有以下表现：

- `unique index`：输出中出现重复 index；
- `index range`：少数输出 index 超出本行有效范围；
- `topk gathered value`：若请求 value，value 与 input[index] 不一致；
- `topk condition`：部分行选出的最小值小于未选元素的最大值。

这些错误不是确定性复现：固定的失败 `TestParam` 单独重复运行时通常通过，但长时间完整
golden 会偶发出现失败，且每次失败的 case 集合和数量会变化。因此它更像共享内存发布、
寄存器/LDS survivor 转移或编译生成代码的低概率时序问题；目前没有证据证明是某一条确定
的数学选择规则错误。

## 已完成的完整 golden

| 版本 / 日志 | 结果 | 说明 |
| --- | ---: | --- |
| `verify/mls_2048_full_bf16_golden.log` | 2153 / 46818 failed | MLS 初始构建，且公共头文件变更后只有部分实例被重编译，存在混合对象。该结果不能用于比较算法本身。 |
| `verify/mls_2048_full_bf16_golden_after_full_rebuild.log` | 7 / 46818 failed | 强制重编译全部实例后，MLS 版本的早期结果。 |
| `verify/full_bf16_golden_after_lds_wait_fixes.log` | 14 / 46818 failed | 加入局部 LDS 等待后的结果。 |
| `verify/full_bf16_golden_after_tie_fixes.log` | 21 / 46818 failed | 后续 BF16 tie 路径修改后的结果。 |
| `verify/full_bf16_golden_after_tie_fixes_hcu0.log` | 29 / 46818 failed | 曾尝试广泛替换 LDS barrier/等待，错误反而增加；该修改已经撤销。 |
| `verify/full_bf16_golden_plain_2048_no_mls.log` | 3 / 46818 failed | 去掉 2048 MLS 后的第一次完整 golden。 |
| `verify/full_bf16_golden_plain_2048_no_mls_repeat2.log` | 7 / 46818 failed | 相同版本的第二次完整 golden。失败集合与第一次不同。 |

不能把 29 → 3 简单解释为 MLS 是全部根因：第二次无 MLS 仍出现 7 例，且错误会漂移。
不过 MLS 初始混合构建确实曾造成大量错误，所以每次公共 `.cuh` 改动后都必须强制重建
所有实例。

## 当前失败 case 的共同特征与排除项

第二次无 MLS 完整 golden 的 7 个失败跨越多个组合：

- 分派到 512、2048、4096 档；
- `sorted_index` 同时包含 `false` 和 `true`；
- 同时包含 `enable_end_position=false` 和 `true`；
- 同时包含 `return_value=false` 和 `true`；
- batch 从 15、512 到 4096；
- 同时出现 i32 / i64 输出 index。

因此目前可排除下列“唯一根因”假设：

1. 仅 2048 MLS：2048 已回退到朴素加载，且 512/4096 仍失败。
2. 仅按 index 排序输出：存在 `sorted_index=false` 的失败。
3. 仅 dynamic end：存在 `enable_end_position=false` 的失败。
4. 仅某一个 top-k 档位或某一种输出 index 类型。

现有失败 case 的显著共同点是 BF16 输入位模式分布很窄，例如
`0x00000000..0x00000020` 或 `0x00008000..0x0000ff80`。这种分布会产生大量重复或接近
重复的 BF16 值，并频繁触发 pivot 相等值配额、survivor 重构以及大量 incomer 的路径。

这使以下公共路径成为主要怀疑对象，但尚未证明：

```text
compute_pivot_and_quota
  -> get_census_counts
  -> compute_equal_quota_and_prefix
  -> reg_surv_scatter
  -> 重构后的 register survivor / incoming_topk_pairs 交替复用
```

`reg_surv_scatter()` 已保留三处显式 `s_waitcnt lgkmcnt(0)` + `s_barrier`，用于保护
`incoming_topk_pairs` 作为跨 wave scratch 的读、写、再次复用边界。不要在没有复现证据时
对所有 `__syncthreads()` 全局追加 wait：此前的广泛改动已使 golden 失败数增加。

## 已完成的定向验证

### 构建与基础回归

- 使用 HIP/DTK 为 gfx938 构建扩展成功。
- 头文件变更后采用强制重建：

  ```bash
  touch csrc/cuda_kernels/v3/instantiations/*.cu
  MAX_JOBS=1 \
  DEEP_SELECT_BUILD_TARGET_PLATFORM=HIP \
  DEEP_SELECT_BUILD_MAX_TOPK=4096 \
  DEEP_SELECT_HIP_OPT_LEVEL=1 \
  DEEP_SELECT_HIP_JOIN_GLOBALCOPIES=0 \
  python3 setup.py build_ext --inplace
  ```

- 512 / 1024 / 2048 / 4096 四档 BF16 NaN guard 均返回约定 sentinel：
  `PASS: BF16 NaN guard`。
- 2048 档朴素加载后的 tie 样例通过：
  `N=32769, K=2048, sorted_index=True, int64, return_value=True`。

### 原 golden 失败输入的重放

- 无 MLS 的第一次 full golden 中，三个失败输入曾分别重复运行；其中最严重的
  `batch=4096, vocab=998123, topk=2333, seed=40773` 连续 20 次通过。
- 该 case 原始失败包含 index 越界、重复 index、gathered value 错和 top-k 条件错误；
  20 次通过证明它不是稳定的输入逻辑错误，而不能证明内核已正确。

### 全相等 tie 压力测试

脚本：`verify/all_equal_tie_stress.py`。

- 每行 262144 个元素均为同一 BF16 位模式 `0x0000`；
- 覆盖 K=512 / 1024 / 2048 / 4096；
- 每档各覆盖 `sorted_index=false/true`；
- 每个组合重复 20 次，共 160 次。

结果：

```text
FAILED_TIE_STRESS: []
```

这说明全相等时 `eq_quota` 的基本选择路径可以工作；不能据此断言 packed GT/EQ 前缀和
有确定性溢出或错误。问题更可能要求“多个离散值 + 长行扫描 + 多次重构”的组合才会触发。

## 已实施且仍保留的正确性相关修改

1. BF16 比较统一使用 `distort<uint16_t>` 的位序，而不依赖 BF16 转 float；这避免目标端
   对 BF16 subnormal 的转换/flush 与 radix 选择路径不一致。
2. Init 阶段和主轮次的朴素 global-to-LDS 加载使用显式等待与 CTA barrier，确保复用 LDS
   staging buffer 前，上轮读写已完成。
3. `reg_surv_scatter()` 在 scratch 的读前、写后、复用前保留 LDS wait + barrier。
4. 2048 MLS 路径已完整移除，2048 回到与其它档一致的朴素加载和 swizzle 读取布局。

这些修改尚未获得“46818 / 46818 全部通过”的最终验证。

## 后续定位建议

下一步不应再次盲目修改同步或重写前缀和。先补充一个比“全相等”更贴近失败数据的
**离散 tie 压力测试**：

- 每个元素只从 32 个 BF16 bit pattern 中随机选择；
- 先测 `batch=512, vocab=225467, K=4096`，再测 `batch=4096, vocab=418673, K=2048`；
- 分别运行 sorted / unsorted、return value on / off；
- 每个 case 连续重复至少 20 次。

若该测试复现，再在失败现场记录：每个错误 batch row 的 `end`、第一处重复/越界 index、
输出 pair 的 value/index，以及该行输入对应位置的原始 BF16 bits。届时可区分：

- 在重构前候选集已损坏；
- `reg_surv_scatter` 写入或回收 scratch 时损坏；
- 仅在 output sort / epilogue 时损坏。

只有确定了阶段，才对该阶段做最小的 wait、LDS 布局或 prefix 修复；每次修改都应先跑
定向压力测试，再跑完整 golden。

## 操作注意事项

- 源码只修改 `csrc/cuda_kernels/**`；`csrc/hip_kernels/**` 是 `setup.py` 自动转换结果，
  不手工修改。
- `.cuh` 的依赖不会可靠触发 Ninja 重编译，必须 `touch` 实例 `.cu` 后完整构建。
- `-O1` 且 `-mllvm=-join-globalcopies=false` 是当前能稳定构建的组合；不要把 O3 性能结果
  与当前正确性二进制混在一起。
- 每次 full golden 使用独立日志名，避免覆盖上一轮证据。
