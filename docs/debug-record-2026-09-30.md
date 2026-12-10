# DCU BF16 TopK 调试记录（2026-09-30）

## 产物与构建

- 旧扩展生成于 2026-09-29 21:01（文件显示为 +08:00），SHA256：`d67dd0409ae1caaf37bc661a6c0ef64a5440c2dcbf4626e78cae12466b688d10`。备份在 `build/previous/deep_select_cuda_20260929.cpython-310-x86_64-linux-gnu.so`。
- 当前完整扩展位于 `deep_select/deep_select_cuda.cpython-310-x86_64-linux-gnu.so`，SHA256：`254e429fd45ff45f663dec846c61d9fdab88082e0b792ad31037d33429e44ca4`。
- 完整扩展构建命令：`DEEP_SELECT_BUILD_TARGET_PLATFORM=HIP DEEP_SELECT_HIP_OPT_LEVEL=0 MAX_JOBS=2 python setup.py build_ext --build-temp /tmp/deepselect_full_o0/obj --build-lib /tmp/deepselect_full_o0/lib`。构建成功后，将产物复制到项目默认导入位置。
- `-O1`、`-O2`、`-O3` 编译 4096 档的一个代表实例时，DTK `dcc` 均在 `Simple Register Coalescing` 阶段段错误。`-O0` 编译成功。因此当前完整扩展是正确性验证用的 `-O0` 产物，性能尚未验证。诊断日志：`/tmp/deepselect_4096_o1.log`、`/tmp/deepselect_4096_o2.log`、`/tmp/deepselect_full1_build.log`。
- `DEEP_SELECT_BUILD_MAX_TOPK=1024` 可只构建 512/1024 档，并使更大的 K 明确报错；该选项用于隔离 4096 编译器问题。默认仍包含全部三档。
- 完整 HIP 构建默认使用 `-O0` 以绕过上述编译器崩溃；仅构建 512/1024 档时默认使用 `-O3`。可以用 `DEEP_SELECT_HIP_OPT_LEVEL` 显式覆盖。

## 已修改的源码

1. `setup.py`、`csrc/api.cpp`：增加 512/1024 诊断构建选项及 HIP 优化级别选项。
2. `csrc/cuda_kernels/common_parts.cuh`：初始化加载和跨线程复制之间增加 block 同步；长输入加载按“尾部优先、其余 segment 置换”的访问顺序映射到真实输入地址。
3. 同一文件：重构时，512/1024 档将寄存器 survivor 暂存到空闲加载缓冲区；4096 档直接读取每个线程自己的 survivor 寄存器。incoming 候选仍从独立的共享缓冲区读取。
4. `csrc/hip_kernels/common_parts.cuh`：同步以上内核改动到 PyTorch 构建所使用的 HIP 文件。
5. `test_small_correctness.py`：打印实际加载的 `.so` 路径；增加失败后继续执行的能力、非 4096 矩阵以及可变长度和索引偏移用例。

## 验证结果

测试在 BW1100 上运行，使用上述新完整扩展。

| 测试 | 结果 | 日志 |
| --- | --- | --- |
| 4096 分派边界与输出配置，`--stage boundaries --keep-going` | 128/128 通过 | `/tmp/deepselect_full_o0_boundaries.log` |
| 512/1024 分派边界、窗口边界、随机值和重复值，`--stage non4096` | 160/160 通过 | `/tmp/deepselect_full_o0_non4096.log` |
| 不同 `end`、`output_idx_offset`、填充值，`--stage variable` | 16/16 通过 | `/tmp/deepselect_full_o0_variable.log` |
| 项目默认导入位置，`--stage smoke` | 6/6 通过 | `/tmp/deepselect_default_smoke.log` |
| 大词表 `N=129280/204800`，`K=512/1024/4096` | 3/3 通过 | `/tmp/deepselect_large_rows.log` |

测试比较了索引范围与唯一性、索引排序、返回值与原输入的对应关系、TopK 值集合和短行填充值。

## 后续事项

- 2026-09-30 后续调试：确认 DTK `dcc` 17 在 4096 实例的跨基本块寄存器副本合并（`Simple Register Coalescing`）中段错误。`-mllvm=-join-globalcopies=false` 可避开该后端缺陷；仅切换 SGPR/VGPR allocator、关闭 early inline 或关闭 fast math 均无效。
- 采用 `DEEP_SELECT_HIP_OPT_LEVEL=1` 和 `DEEP_SELECT_HIP_JOIN_GLOBALCOPIES=0` 的完整构建已成功生成 24 个实例并链接。BW1100 上的优化版回归：smoke 6/6、4096 分派和边界 128/128、可变 `end` / `output_idx_offset` 16/16。
- `setup.py` 现在对全档 HIP 构建默认选择该组合；可设 `DEEP_SELECT_HIP_JOIN_GLOBALCOPIES=1` 还原原始编译器行为。
- 2048 独立档尚未加入；本轮保持原有 512/1024/4096 分派。下一步应测量该 `-O1` 版本性能，再决定 2048 的独立配置。

## `-O1` 性能基线（BW1100）

用 `benchmark_dcu_bf16.py --runs 50 --warmup 20` 测量，输入为 BF16，`sorted=False`、`sorted_index=False`、`indices_type=int32`、`return_value=False`；计时只包含算子调用与其输出分配，单位为每次调用的 event median。`torch.topk` 作为同输入对照。

| batch | N | K | DeepSelect (us) | torch.topk (us) | torch / DeepSelect |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 129280 | 512 | 225.20 | 95.52 | 0.42x |
| 1 | 129280 | 1024 | 269.20 | 101.28 | 0.38x |
| 1 | 129280 | 4096 | 652.00 | 99.76 | 0.15x |
| 1 | 204800 | 512 | 295.44 | 107.60 | 0.36x |
| 1 | 204800 | 1024 | 334.88 | 101.92 | 0.30x |
| 1 | 204800 | 4096 | 781.12 | 106.40 | 0.14x |
| 16 | 129280 | 512 | 230.56 | 243.28 | 1.06x |
| 16 | 129280 | 1024 | 269.44 | 244.96 | 0.91x |
| 16 | 129280 | 4096 | 638.96 | 248.32 | 0.39x |
| 16 | 204800 | 512 | 296.56 | 261.44 | 0.88x |
| 16 | 204800 | 1024 | 338.96 | 267.04 | 0.79x |
| 16 | 204800 | 4096 | 768.96 | 273.52 | 0.36x |

当前优化优先级：先定位 4096 的重建路径和全局内存加载；2048 独立档的基线见下节。原始输出：`/tmp/deepselect_o1_perf_20260930.log`。

## 2048 独立档（已加入，未调优）

- 分派范围调整为：`K <= 512`、`513 <= K <= 1024`、`1025 <= K <= 2048`、`2049 <= K <= 4096`。2048 档采用 `TopkSelectConfig<..., 2048, 256, 1, 2048, 2048, 2>`，并生成 int32/int64、`sorted_index` 开关和返回值开关的 8 个显式实例。
- 完整 HIP 扩展以 `-O1` 和 `-mllvm=-join-globalcopies=false` 构建成功，产物已复制至默认导入路径；新扩展 SHA256 为 `0e7071f3ddf41652708da5933c2d4748b3a5f861377de180a7692a33008393f5`。替换前的优化版备份为 `/tmp/deepselect_default_o1_before_2048.so`。
- `test_small_correctness.py --stage boundaries --keep-going` 在 BW1100 上通过 160/160；新增 `N=8192, K=2048` 和 `N=8192, K=2049`，覆盖 2048 分派本身和其到 4096 档的边界。日志：`/tmp/deepselect_2048_boundaries.log`。

| batch | N | K | hytopk (us) | torch.topk (us) | torch / hytopk |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 129280 | 2048 | 468.08 | 98.40 | 0.21x |
| 1 | 204800 | 2048 | 572.72 | 104.80 | 0.18x |
| 16 | 129280 | 2048 | 451.52 | 240.72 | 0.53x |
| 16 | 204800 | 2048 | 577.68 | 266.40 | 0.46x |

性能测量使用 `benchmark_dcu_bf16.py --runs 50 --warmup 20 --topks 2048`，BF16、`sorted=False`、`sorted_index=False`、int32 索引、`return_value=False`；数值为 event median。日志：`/tmp/deepselect_2048_perf.log`。

作为对照，临时恢复旧扩展（2048 走 4096 档）运行完全相同的基准后已恢复新扩展：`batch/N = 1/129280, 1/204800, 16/129280, 16/204800` 分别为 `497.28, 583.04, 481.28, 603.44 us`。对应新档为 `468.08, 572.72, 451.52, 577.68 us`，改善 `5.9%, 1.8%, 6.2%, 4.3%`。旧路径日志：`/tmp/deepselect_4096path_2048_perf.log`。

## HIP 头文件修改后的强制重编译规则（2026-10-10）

当前 `setup.py` 生成的 Ninja 构建没有可靠记录 HIP 实例对象对公共 `.cuh` 头文件的依赖。修改或重新 hipify `csrc/cuda_kernels/*.cuh` 后，即使 `csrc/hip_kernels/*.cuh` 已更新，Ninja 仍可能报告部分实例 `no work to do`，随后把新对象和陈旧对象一起链接进同一个 `.so`。

本次加入 2048 档 MLS 后只强制重编译了 2048 实例，4096 的 8 个对象仍停留在 2026-10-09，而公共头文件和最终 `.so` 已是 2026-10-10。这个混合构建在完整 golden 中造成 2132/2333/4096 档大量 NaN guard 失败。强制重编译全部 4096 实例后，四档 NaN guard 再次通过。

从现在开始执行以下硬性规则：

1. 修改 `common_parts.cuh`、`plain_utils.cuh`、`utils.cuh`、`topk_select.cuh`、配置头文件或其他实例共用头文件后，不能依赖 Ninja 自动判断；必须先强制更新全部实例源文件的时间戳：

   ```bash
   touch csrc/hip_kernels/v3/instantiations/*.hip
   ```

2. 仅当改动在编译期已严格限定于某一档，并且确认其他档不受公共模板或内联函数影响时，才可以只更新该档。例如强制重编译 4096 档：

   ```bash
   touch csrc/hip_kernels/v3/instantiations/*maxtopk_4096*.hip
   ```

3. 完整构建继续使用 DTK 编译器规避参数：

   ```bash
   MAX_JOBS=1 \
   DEEP_SELECT_BUILD_TARGET_PLATFORM=HIP \
   DEEP_SELECT_BUILD_MAX_TOPK=4096 \
   DEEP_SELECT_HIP_OPT_LEVEL=1 \
   DEEP_SELECT_HIP_JOIN_GLOBALCOPIES=0 \
   python3 setup.py build_ext --inplace
   ```

4. 链接完成不代表所有档都已更新。必须检查 512/1024/2048/4096 对象时间，确认它们晚于本次头文件修改时间：

   ```bash
   find build -type f -name 'value_bf16_*.o' \
     -printf '%TY-%Tm-%Td %TH:%TM:%TS %p\n' | sort
   ```

5. 构建后先运行四档 NaN 回归，再运行 focused correctness、完整 golden 和性能测试：

   ```bash
   HIP_VISIBLE_DEVICES=7 python3 /tmp/test_hytopk_nan_guard.py
   ```

本次修复后的输出为 512/1024/2048/4096 四档全部返回 NaN guard 哨兵 `1061109567`，最终显示 `PASS: BF16 NaN guard`。日志：`verify/nan_guard_all_tiers_after_rebuild.log`；4096 强制重编译日志：`verify/rebuild_4096_after_mls.log`。
