import argparse
import torch
import deep_select


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def run_case(n, k, sorted_index, indices_type, return_value, pattern):
    batch = 2

    # 在 CPU 创建参考数据，避免参考计算受自定义内核影响。
    generator = torch.Generator().manual_seed(2026 + n + k)

    if pattern == "random":
        x_cpu = torch.randn(batch, n, generator=generator).to(torch.bfloat16)
    elif pattern == "ties":
        x_cpu = torch.randint(
            -4, 5, (batch, n), generator=generator
        ).to(torch.bfloat16)
    else:
        raise ValueError(pattern)

    # 按当前接口要求对齐行步长。
    alignment_bytes = deep_select.get_stride_requirement()[0]
    element_bytes = x_cpu.element_size()
    check(alignment_bytes % element_bytes == 0, "输入对齐要求异常")
    alignment_elements = alignment_bytes // element_bytes
    pitch = (
        (n + alignment_elements - 1)
        // alignment_elements
        * alignment_elements
    )

    storage = torch.full(
        (batch, pitch),
        float("-inf"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = storage[:, :n]
    x.copy_(x_cpu)

    label = (
        f"N={n}, K={k}, sorted_index={sorted_index}, "
        f"indices={indices_type}, return_value={return_value}, "
        f"pattern={pattern}"
    )
    print(f"RUN  {label}", flush=True)

    values, indices = deep_select.topk(
        x,
        k,
        sorted=False,  # BF16 不支持按值排序
        sorted_index=sorted_index,
        indices_type=indices_type,
        return_value=return_value,
        idx_oob_fill_value=-1,
        value_oob_fill_value=float("-inf"),
    )

    # GPU 执行是异步的，在这里暴露启动/执行错误。
    torch.cuda.synchronize()

    check(indices.shape == (batch, k), "索引形状错误")
    check(indices.dtype == indices_type, "索引类型错误")

    if return_value:
        check(values is not None, "缺少返回值")
        check(values.shape == (batch, k), "返回值形状错误")
        check(values.dtype == torch.bfloat16, "返回值类型错误")
        values_cpu = values.cpu()
    else:
        check(values is None, "return_value=False 时应返回 None")
        values_cpu = None

    indices_cpu = indices.cpu().to(torch.int64)
    valid_k = min(n, k)
    selected = indices_cpu[:, :valid_k]

    check(
        bool(((selected >= 0) & (selected < n)).all()),
        f"索引越界，前 16 个索引：{selected[0, :16].tolist()}",
    )

    for row in range(batch):
        check(
            selected[row].unique().numel() == valid_k,
            f"第 {row} 行存在重复索引",
        )

    if sorted_index and valid_k > 1:
        check(
            bool((selected[:, 1:] >= selected[:, :-1]).all()),
            "sorted_index=True，但索引没有升序排列",
        )

    gathered = x_cpu.gather(1, selected)

    if values_cpu is not None:
        check(
            torch.equal(values_cpu[:, :valid_k], gathered),
            "返回 value 与 input[index] 不一致：优先检查加载地址和索引映射",
        )

    # 比较所选值的多重集合，允许重复值对应不同的合法索引。
    reference = torch.topk(
        x_cpu.float(), valid_k, dim=1, sorted=True
    ).values
    actual = gathered.float().sort(dim=1, descending=True).values

    if not torch.equal(actual, reference):
        for row in range(batch):
            print(f"第 {row} 行：", flush=True)
            print("返回索引：", selected[row, :16].tolist(), flush=True)
            print("索引对应值：", gathered[row, :16].float().tolist(), flush=True)
            print("预期 TopK 值：", reference[row, :16].tolist(), flush=True)

            ref_indices = torch.topk(
                x_cpu[row].float(), valid_k, sorted=True
            ).indices
            print("参考索引：", ref_indices[:16].tolist(), flush=True)

        raise AssertionError("选中的值不是正确的 TopK")

    if k > n:
        check(
            bool((indices_cpu[:, n:] == -1).all()),
            "短输入的索引填充值错误",
        )
        if values_cpu is not None:
            check(
                bool(torch.isneginf(values_cpu[:, n:]).all()),
                "短输入的 value 填充值错误",
            )

    print(f"PASS {label}", flush=True)


def run_variable_case(sorted_index, indices_type, return_value, pattern):
    n, k = 32769, 512
    ends = [32769, 16385, 128]
    offsets = [11, -7, 3]
    generator = torch.Generator().manual_seed(9501)
    if pattern == "random":
        x_cpu = torch.randn(3, n, generator=generator).to(torch.bfloat16)
    else:
        x_cpu = torch.randint(-4, 5, (3, n), generator=generator).to(torch.bfloat16)

    alignment = deep_select.get_stride_requirement()[0] // x_cpu.element_size()
    pitch = (n + alignment - 1) // alignment * alignment
    storage = torch.full((3, pitch), float("-inf"), device="cuda", dtype=torch.bfloat16)
    x = storage[:, :n]
    x.copy_(x_cpu)
    end_tensor = torch.tensor(ends, device="cuda", dtype=torch.int32)
    offset_tensor = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    label = (f"variable, sorted_index={sorted_index}, indices={indices_type}, "
             f"return_value={return_value}, pattern={pattern}")
    print(f"RUN  {label}", flush=True)
    values, indices = deep_select.topk(
        x, k, end=end_tensor, output_idx_offset=offset_tensor,
        sorted_index=sorted_index, indices_type=indices_type,
        return_value=return_value, idx_oob_fill_value=-1,
        value_oob_fill_value=float("-inf"),
    )
    torch.cuda.synchronize()
    indices_cpu = indices.cpu().to(torch.int64)
    values_cpu = values.cpu() if values is not None else None
    for row, end in enumerate(ends):
        valid_k = min(end, k)
        selected = indices_cpu[row, :valid_k] - offsets[row]
        check(bool(((selected >= 0) & (selected < end)).all()), f"{label}, row={row}: 索引越界")
        check(selected.unique().numel() == valid_k, f"{label}, row={row}: 重复索引")
        if sorted_index and valid_k > 1:
            check(bool((selected[1:] >= selected[:-1]).all()), f"{label}, row={row}: 索引未排序")
        gathered = x_cpu[row, selected]
        expected = torch.topk(x_cpu[row, :end].float(), valid_k).values
        check(torch.equal(gathered.float().sort(descending=True).values, expected),
              f"{label}, row={row}: TopK 值错误")
        if values_cpu is not None:
            check(torch.equal(values_cpu[row, :valid_k], gathered),
                  f"{label}, row={row}: value 与索引不匹配")
        if end < k:
            check(bool((indices_cpu[row, end:] == -1).all()), f"{label}, row={row}: 索引填充错误")
            if values_cpu is not None:
                check(bool(torch.isneginf(values_cpu[row, end:]).all()),
                      f"{label}, row={row}: value 填充错误")
    print(f"PASS {label}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["smoke", "boundaries", "non4096", "variable"], default="smoke"
    )
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    check(torch.cuda.is_available(), "当前环境无法访问 HCU")
    print("设备：", torch.cuda.get_device_name(0), flush=True)
    print("扩展：", deep_select.interface._backend.__file__, flush=True)

    if args.stage == "variable":
        passed, failed = 0, []
        for sorted_index in [False, True]:
            for indices_type in [torch.int32, torch.int64]:
                for return_value in [False, True]:
                    for pattern in ["random", "ties"]:
                        try:
                            run_variable_case(sorted_index, indices_type, return_value, pattern)
                            passed += 1
                        except Exception as exc:
                            failed.append(str(exc))
                            print(f"FAIL variable: {exc}", flush=True)
        print(f"\n测试结果：通过 {passed}，失败 {len(failed)}", flush=True)
        if failed:
            raise SystemExit(1)
        return

    if args.stage == "smoke":
        # 短输入、正常选择，以及超过初始化窗口的长输入。
        cases = [(128, 256), (4096, 512), (32768, 512)]
        index_types = [torch.int64]
        return_modes = [True]
        patterns = ["random"]
    elif args.stage == "boundaries":
        # 覆盖 K 分派边界、初始化窗口边界和非整齐尾部。
        cases = [
            (4096, 1),
            (4096, 511),
            (4096, 513),
            (4096, 1024),
            (4096, 1025),
            (8192, 2048),
            (8192, 2049),
            (16384, 4096),
            (16385, 4096),
            (32769, 4096),
        ]
        index_types = [torch.int32, torch.int64]
        return_modes = [False, True]
        patterns = ["random", "ties"]
    else:
        cases = [
            (128, 256),
            (4096, 1),
            (4096, 511),
            (4096, 512),
            (4096, 513),
            (4096, 1024),
            (16384, 512),
            (16385, 512),
            (32768, 512),
            (32769, 1024),
        ]
        index_types = [torch.int32, torch.int64]
        return_modes = [False, True]
        patterns = ["random", "ties"]

    passed = 0
    failed = []
    for n, k in cases:
        for sorted_index in [False, True]:
            for indices_type in index_types:
                for return_value in return_modes:
                    for pattern in patterns:
                        try:
                            run_case(
                                n, k, sorted_index,
                                indices_type, return_value, pattern,
                            )
                            passed += 1
                        except Exception as exc:
                            if not (args.keep_going or args.stage == "non4096"):
                                raise
                            label = (
                                f"N={n}, K={k}, sorted_index={sorted_index}, "
                                f"indices={indices_type}, return_value={return_value}, "
                                f"pattern={pattern}"
                            )
                            failed.append((label, str(exc)))
                            print(f"FAIL {label}: {exc}", flush=True)

    print(f"\n测试结果：通过 {passed}，失败 {len(failed)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
