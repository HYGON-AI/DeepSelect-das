import os

import pytest
import torch

import deep_select


MODES = ["candidates", "candidates_global", "global_histogram", "global_both"]
if os.environ.get("DEEP_SELECT_TEST_GDS") == "1":
    MODES += ["candidates_gds", "gds_histogram", "gds_both"]

GPU_AVAILABLE = torch.cuda.is_available()
if not GPU_AVAILABLE and os.environ.get("DEEP_SELECT_REQUIRE_GPU") == "1":
    raise RuntimeError("HIP GPU is required for this comparison")
pytestmark = pytest.mark.skipif(not GPU_AVAILABLE, reason="HIP GPU unavailable")


@pytest.fixture(scope="session")
def execution_stream():
    return torch.cuda.Stream()


@pytest.fixture(autouse=True)
def configure_stream(execution_stream):
    with torch.cuda.stream(execution_stream):
        yield
        execution_stream.synchronize()


def score_keys(scores):
    bits = scores.view(torch.int16).to(torch.int32) & 65535
    return torch.where((bits & 32768) != 0, bits ^ 65535, bits ^ 32768)


def make_scores(batch, vocab, pattern="normal", seed=0):
    generator = torch.Generator().manual_seed(seed)
    scores = torch.randn(batch, vocab, generator=generator).to(torch.bfloat16)
    if pattern == "ties":
        scores = torch.randint(-4, 5, (batch, vocab), generator=generator).to(torch.bfloat16)
    elif pattern == "constant":
        scores.fill_(1)
    elif pattern.startswith("dominant"):
        scores.fill_(-10)
        begin = 0 if pattern == "dominant_first" else vocab - 512
        scores[:, begin:begin + 512] = (torch.arange(512).float() / 128 + 10).to(torch.bfloat16)
    elif pattern == "negative":
        scores = -scores.abs() - 1
    elif pattern == "infinities":
        scores[:, ::53] = float("inf")
        scores[:, ::47] = float("-inf")
    elif pattern == "negative_infinity":
        scores.fill_(float("-inf"))
    elif pattern == "subnormals":
        raw = torch.tensor([0, -32768, 1, 2, 127, 255, -32767, -32766, -32641], dtype=torch.int16)
        scores = raw.repeat((batch * vocab + raw.numel() - 1) // raw.numel())[:batch * vocab].reshape(batch, vocab).view(torch.bfloat16)
    return scores


def verify(scores_cpu, values, indices, offsets=None):
    indices_cpu = indices.cpu().long()
    if offsets is not None:
        indices_cpu -= offsets.cpu().long()[:, None]
    assert ((indices_cpu >= 0) & (indices_cpu < scores_cpu.shape[1])).all()
    ordered = indices_cpu.sort(dim=1).values
    assert (ordered[:, 1:] != ordered[:, :-1]).all()
    keys = score_keys(scores_cpu)
    selected_keys = keys.gather(1, indices_cpu).sort(dim=1).values
    expected_keys = keys.topk(indices.shape[1], dim=1, sorted=True).values.sort(dim=1).values
    assert torch.equal(selected_keys, expected_keys)
    if values is not None:
        expected_bits = scores_cpu.view(torch.int16).gather(1, indices_cpu)
        assert torch.equal(values.cpu().view(torch.int16), expected_bits)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("parts", [4, 8, 12])
@pytest.mark.parametrize("pattern", [
    "normal", "ties", "constant", "dominant_first", "dominant_last",
    "negative", "infinities", "subnormals",
])
def test_adversarial_selection(monkeypatch, mode, parts, pattern):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", str(parts))
    scores_cpu = make_scores(6, 131072, pattern)
    values, indices = deep_select.topk(scores_cpu.cuda(), 512, indices_type=torch.int32)
    verify(scores_cpu, values, indices)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch", [6, 16])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("return_value", [False, True])
def test_long_rows(monkeypatch, mode, batch, indices_type, return_value):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", "8")
    scores_cpu = make_scores(batch, 1048576)
    offsets = (torch.arange(batch, dtype=torch.int32) * 41 - 97).cuda()
    values, indices = deep_select.topk(
        scores_cpu.cuda(), 512, indices_type=indices_type,
        return_value=return_value, output_idx_offset=offsets,
    )
    assert indices.dtype == indices_type
    assert (values is not None) == return_value
    verify(scores_cpu, values, indices, offsets)


@pytest.mark.parametrize("parts", [None, "auto"])
@pytest.mark.parametrize("batch", range(1, 17))
def test_automatic_parts(monkeypatch, parts, batch):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", "global_histogram")
    if parts is None:
        monkeypatch.delenv("DEEP_SELECT_SPLIT_PARTS", raising=False)
    else:
        monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", parts)
    scores_cpu = make_scores(batch, 1048576)
    values, indices = deep_select.topk(scores_cpu.cuda(), 512, indices_type=torch.int32)
    verify(scores_cpu, values, indices)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("calls_per_capture", [1, 3])
def test_graph_reinitializes_state(monkeypatch, mode, calls_per_capture, execution_stream):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", "8")
    scores_cpu = make_scores(6, 131072)
    scores = scores_cpu.cuda()
    deep_select.topk(scores, 512)
    execution_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=execution_stream):
        outputs = [deep_select.topk(scores, 512) for _ in range(calls_per_capture)]
        copied_values = outputs[-1][0].clone()
        copied_indices = outputs[-1][1].clone()
    for seed in [1, 2, 3]:
        replacement = make_scores(6, 131072, seed=seed)
        scores.copy_(replacement)
        for values, indices in outputs:
            values.fill_(float("nan"))
            indices.fill_(-1)
        copied_values.fill_(float("nan"))
        copied_indices.fill_(-1)
        graph.replay()
        for values, indices in outputs:
            verify(replacement, values, indices)
        verify(replacement, copied_values, copied_indices)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
def test_nan_in_late_partition(monkeypatch, mode, indices_type):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", "8")
    scores_cpu = make_scores(6, 131072)
    scores_cpu[[2, 5], -1] = float("nan")
    values, indices = deep_select.topk(
        scores_cpu.cuda(), 512, indices_type=indices_type, abort_when_nan_found=False,
    )
    assert (indices[[2, 5], 0].cpu() == 0x3F3F3F3F).all()
    rows = [0, 1, 3, 4]
    verify(scores_cpu[rows], values[rows], indices[rows])


@pytest.mark.parametrize("mode", MODES)
def test_end_lengths_fall_back(monkeypatch, mode):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    scores_cpu = make_scores(6, 131072)
    ends = torch.tensor([0, 1, 511, 512, 513, 1024], dtype=torch.int32)
    values, indices = deep_select.topk(
        scores_cpu.cuda(), 512, end=ends.cuda(), idx_oob_fill_value=-1,
    )
    values_cpu = values.cpu()
    indices_cpu = indices.cpu()
    for row, length in enumerate(ends.tolist()):
        valid = min(length, 512)
        selected = indices_cpu[row, :valid].long()
        assert ((selected >= 0) & (selected < length)).all()
        assert selected.unique().numel() == valid
        assert torch.equal(values_cpu[row, :valid], scores_cpu[row, selected])
        expected = scores_cpu[row, :length].float().topk(valid).values.sort().values
        assert torch.equal(values_cpu[row, :valid].float().sort().values, expected)
        assert (indices_cpu[row, valid:] == -1).all()
        assert torch.isneginf(values_cpu[row, valid:]).all()


@pytest.mark.parametrize("mode", MODES)
def test_sorted_indices(monkeypatch, mode):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    scores_cpu = make_scores(6, 131072)
    values, indices = deep_select.topk(scores_cpu.cuda(), 512, sorted_index=True)
    assert (indices[:, 1:] >= indices[:, :-1]).all()
    verify(scores_cpu, values, indices)


@pytest.mark.parametrize("mode", ["global_histogram", "global_both"])
@pytest.mark.parametrize("parts", [4, 8, 12, "inf"])
@pytest.mark.parametrize("topk", [1, 3, 16, 32, 64, 128, 256, 511, 513, 1024, 1231, 2048, 2049, 4096])
@pytest.mark.parametrize("sorted_index", [False, True])
@pytest.mark.parametrize("pattern", ["normal", "ties", "negative_infinity"])
def test_split_all_tiers(monkeypatch, mode, parts, topk, sorted_index, pattern):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", str(parts))
    scores_cpu = make_scores(2, 131584, pattern)
    values, indices = deep_select.topk(scores_cpu.cuda(), topk, sorted_index=sorted_index)
    if sorted_index:
        assert (indices[:, 1:] > indices[:, :-1]).all()
    verify(scores_cpu, values, indices)


@pytest.mark.parametrize("parts", [4, 8, 12, "inf"])
@pytest.mark.parametrize("topk", [1, 1024, 2048, 4096])
@pytest.mark.parametrize("sorted_index", [False, True])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
def test_split_large_grid(monkeypatch, parts, topk, sorted_index, indices_type):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", "global_histogram")
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", str(parts))
    scores_cpu = make_scores(16, 1048576)
    offsets = (torch.arange(16, dtype=torch.int32) * 41 - 97).cuda()
    values, indices = deep_select.topk(
        scores_cpu.cuda(), topk, sorted_index=sorted_index,
        indices_type=indices_type, output_idx_offset=offsets,
    )
    if sorted_index:
        assert (indices[:, 1:] > indices[:, :-1]).all()
    verify(scores_cpu, values, indices, offsets)


@pytest.mark.parametrize("topk", [1, 16, 128, 256, 512])
@pytest.mark.parametrize("sorted_index", [False, True])
@pytest.mark.parametrize("pattern", ["ties", "negative_infinity", "dominant_last", "subnormals"])
def test_inf_single_row(monkeypatch, topk, sorted_index, pattern):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", "global_histogram")
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", "inf")
    scores_cpu = make_scores(1, 1048576, pattern)
    values, indices = deep_select.topk(scores_cpu.cuda(), topk, sorted_index=sorted_index)
    if sorted_index:
        assert (indices[:, 1:] > indices[:, :-1]).all()
    verify(scores_cpu, values, indices)


@pytest.mark.parametrize("sorted_index", [False, True])
@pytest.mark.parametrize("pattern", ["normal", "negative_infinity"])
def test_oversplit_falls_back(monkeypatch, sorted_index, pattern):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", "global_histogram")
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", "64")
    scores_cpu = make_scores(1, 131072, pattern)
    values, indices = deep_select.topk(scores_cpu.cuda(), 4096, sorted_index=sorted_index)
    if sorted_index:
        assert (indices[:, 1:] > indices[:, :-1]).all()
    verify(scores_cpu, values, indices)


@pytest.mark.parametrize("mode", ["global_histogram", "global_both"])
@pytest.mark.parametrize("topk", [1, 513, 1231, 4096])
@pytest.mark.parametrize("sorted_index", [False, True])
@pytest.mark.parametrize("parts", [4, 12, "inf"])
def test_split_all_tiers_graph(monkeypatch, mode, topk, sorted_index, parts, execution_stream):
    monkeypatch.setenv("DEEP_SELECT_SPLIT_MODE", mode)
    monkeypatch.setenv("DEEP_SELECT_SPLIT_PARTS", str(parts))
    scores = make_scores(16, 131072).cuda()
    deep_select.topk(scores, topk, sorted_index=sorted_index)
    execution_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=execution_stream):
        values, indices = deep_select.topk(scores, topk, sorted_index=sorted_index, abort_when_nan_found=False)
        copied_values, copied_indices = values.clone(), indices.clone()
    for seed in [1, 2]:
        replacement = make_scores(16, 131072, seed=seed)
        scores.copy_(replacement)
        values.fill_(float("nan"))
        indices.fill_(-1)
        graph.replay()
        if sorted_index:
            assert (indices[:, 1:] > indices[:, :-1]).all()
        verify(replacement, values, indices)
        verify(replacement, copied_values, copied_indices)
    scores[0, -1] = float("nan")
    graph.replay()
    assert indices[0, 0].item() == 0x3F3F3F3F
