# HCU 输出阶段 survivor 与窗口表重叠

记录日期：2026-09-29。状态：源码检查确认，尚未修复；当前构建受容量断言阻塞，未通过设备运行复现。

## 位置与证据

源文件：`csrc/cuda_kernels/common_parts.cuh`，函数 `stage_output_and_epilogue()`。以下行号对应记录时版本；不要修改自动生成的 `csrc/hip_kernels/` 副本。

- 827 行：将寄存器 survivor 写入 `incoming_topk_pairs[0..MAX_TOPK-1]`（实际写回的是配置容量 MAX_TOPK，不仅是 args.topk）。
- 829 行：block 同步，完成上述写回。
- 835 行：`window_scatter_delta` 以 `uint32_t*` 指向同一数组的起始地址。
- 845–854 行：索引排序分支将前 `num_windows` 个 uint32 清零。
- 856 行：block 同步，保证清零发生在后续读取之前。
- 849、860 行：从已被覆盖的 survivor 读取 index，计算窗口号并进行计数。计数写入与 survivor 读取也继续使用重叠存储。
- 896、911 行：后续仍从该数组读取 survivor index/pair。

## 触发条件和影响

必须实际进入此函数，且 `SORT_BY_INDEX=true`、`end_vocab_idx > NUM_ELEMS_IN_INIT_WINDOW`。BF16 下初始化窗口为 `32768 / 2 = 16384` 个元素。短输入或未排序路径不执行这次窗口表清零，但这不代表其他内存布局问题已经解决。

设数组起始地址为 B：

- survivor 占用 `[B, B + 8 * MAX_TOPK)`。
- 窗口表清零占用 `[B, B + 4 * ceil(end_vocab_idx / 512))`。

两个区域从同一地址开始，必然重叠。每两个窗口表条目覆盖一个完整 uint64 pair；奇数个条目还覆盖下一 pair 的低 32 位 index。例：`end_vocab_idx=32768` 时有 64 个窗口，清零 256 字节，覆盖前 32 个 pair。

这不是增加同步可以解决的问题：现有同步已经保证旧数据先写回、再被清零。可能产生错误窗口计数、索引、值和排序结果。应与窗口表容量不足区分：即使表没有越界，重叠仍会破坏数据。

## 建议解决方案

优先方案：移除输出阶段的全词表窗口表，改为只排序选出的 K 个 pair。

1. `sorted_index=false`：从 `reg_surv` 直接写全局输出，保留有效数量、return_value、输出偏移、填充值和短输入等语义。
2. `sorted_index=true`：扫描/重构结束并完成 block 同步后，复用 `incoming_topk_pairs` 存放 MAX_TOPK 个 pair，按原始 index 做 block 内排序（先采用可验证的 bitonic sort）。value 随 index 移动，无效槽位使用末尾哨兵并在输出时恢复填充值。排序完直接输出，不再建立 value/index 的额外暂存区。
3. 移除窗口表相关读写后，将旧窗口表容量断言改为实际排序缓冲区容量检查，保留初始化、重构约束，并检查完整 SharedMemoryPlan 在 gfx938 上不超过 65536 字节。

该排序数组最大为 4096 * 8 = 32768 字节，可装入现有 incoming 区域；排序实现可能增加运行时间，需要正确性通过后再评估性能。

备选方案：保留窗口算法，但 survivor、窗口表、输出暂存必须在同时存活期间具有互不重叠的存储；可考虑全局 scratch 或分阶段 kernel。最大窗口表本身已占 64 KiB，不能简单在 LDS 中追加另一个完整窗口表，也不能仅将表指针移到 survivor 后方而不重新核算容量。寄存器 survivor 的跨线程相邻元素读取也需要重新设计。

禁止作为修复：仅删除断言、只增加 __syncthreads、清零后重新向同一地址写回 survivor（会反过来破坏窗口表）。

## 相关独立问题

当前输出暂存从 `incoming_topk_pairs + MAX_TOPK` 开始。BF16 的 value/index 暂存需 6 * MAX_TOPK 字节，加 survivor 共需 14 * MAX_TOPK 字节。MAX_TOPK=4096 时需 57344 字节，但 incoming 区域仅有 49152 字节。以上直接输出方案同时避免该暂存区不足；若保留旧路径，必须单独修复。

## 验证要求

- 用短输入与长输入对照：16384、16385、32768，以及更大输入；确认目标排序分支实际执行。
- 覆盖 K 的三个配置档及非整档 K、int32/int64 索引、return_value 开关。
- 检查索引合法且唯一、索引递增、返回 value 与 input[index] 一致、选中值满足 TopK 条件。
- 覆盖重复值、有效长度限制、索引偏移和填充值；并回归 sorted_index=false。
- 对完整扩展进行构建、运行验证及 LDS 用量检查；记录排序性能变化。
