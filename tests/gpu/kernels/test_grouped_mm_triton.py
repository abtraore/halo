#!/usr/bin/env python
"""The Triton grouped GEMM of ``halo/kernels/grouped_mm.py``. Its two kernels are called directly, so every GPU checks
them, against an fp64 product per group at Inkling-2-Mini's expert shapes and on ragged layouts in NaN-padded operands
and sentinel outputs: every operand orientation torch accepts, offsets as torch's slices read them, a receive past
2**31 elements, and one binary for every row count and offsets address. Then the dispatch: the kernels run exactly
where torch's grouped GEMM syncs the host, operands torch refuses stay with torch, results are strided as torch's,
a second derivative raises, a frozen bank's GEMM runs without a sync, and nothing compiles after real EP layers'
warm-up."""

import itertools
import os
from unittest import mock

import torch
import torch.nn.functional as F

from halo.hardware import has_native_grouped_mm
from halo.kernels import grouped_mm as kernels
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_product, uses_triton_grouped_mm
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
from tests.common.ep_reference import dispatched_receive_counts
from tests.common.grouped_gemm_layers import SWEPT_ROWS_PER_EXPERT, gemm_layer, routed_receive
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

DEV = "cuda"
KNOB = "HALO_TRITON_GROUPED_MM"
# Inkling-2-Mini's experts: hidden width, GLU half width, routed experts and experts a token.
MINI_HIDDEN, MINI_HALF, MINI_EXPERTS, MINI_TOP_K = 2304, 1152, 128, 8
# A kernel's product holds within this of the fp64 product's peak (bf16's rounding), or within ``STOCK_ERROR_RATIO``
# times what torch's grouped GEMM loses on the same operands, whichever is larger.
FLOOR = 2.0**-8
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed product must miss the same bound by.
CONTROL_MARGIN = 10.0
# Groups on both sides of the 64-row tile, empty inside and at the end, at widths off every tile.
RAGGED_COUNTS = (63, 64, 65, 0, 1, 129, 0)
RAGGED_INNER, RAGGED_COLS = 100, 200
# Rows past the last offset, which no group owns.
SPARE_ROWS = 3
# What an output buffer holds before the call, exact in bf16, so a stray or a missing write shows.
SENTINEL = -3072.0
# Offsets start this many int32 into a longer tensor, after a value past every row count: a read before group 0
# shows, and the address is 4-byte aligned only, as a slice of a larger buffer can be.
OFFS_LEAD = 3
PAST_EVERY_ROW = 2**30
# A receive past 2**31 elements at Inkling-2-Mini's hidden width (an EP rank routed over 932k rows), its last group's
# rows, an output as narrow as an expert-LoRA rank's, and the device memory the case needs.
LARGE_RECEIVE_ROWS = 2**31 // MINI_HIDDEN + 64
LARGE_RECEIVE_LAST_GROUP = 64
LARGE_RECEIVE_COLS = 16
LARGE_RECEIVE_MIN_GIB = 8
_KERNELS = (kernels._grouped_mm_kernel, kernels._grouped_mm_weight_grad_kernel)
# (family, layout, variant) of the EP layers whose warm-up must leave nothing to compile: three families, expert TP,
# expert LoRA at rank 8 and the fake-quant mxfp8 compute.
WARM_UP_CASES = (
    ("gpt_oss", "ep2", "defaults"),
    ("qwen3_moe", "etp2", "defaults"),
    ("qwen3_5_moe", "ep1", "defaults"),
    ("qwen3_5_moe", "ep2", "expert_lora"),
    ("qwen3_5_moe", "ep1", "mxfp8"),
)


def knob(value: str):
    return mock.patch.dict(os.environ, {KNOB: value})


def _inside(shape: tuple[int, ...], fill: float) -> torch.Tensor:
    """A bf16 view of ``shape`` in a buffer of ``fill`` with a row more at each end and 8 to 15 more columns, its row
    stride a multiple of 8 elements as torch requires, so a read or a write past a mask meets ``fill``."""
    *lead, rows, cols = shape
    buffer = torch.full((*lead, rows + 2, (cols + 15) // 8 * 8), fill, device=DEV, dtype=torch.bfloat16)
    return buffer[..., 1 : rows + 1, :cols]


def _random_inside(shape: tuple[int, ...], seed: int, *, transposed: bool = False, scale: float = 1.0) -> torch.Tensor:
    """Normal values times ``scale`` in a NaN-padded :func:`_inside` view; ``transposed`` stores the last two dimensions
    column-major."""
    stored = (*shape[:-2], shape[-1], shape[-2]) if transposed else tuple(shape)
    view = _inside(stored, float("nan"))
    generator = torch.Generator(device=DEV).manual_seed(seed)
    view.copy_(torch.randn(stored, generator=generator, device=DEV) * scale)
    return view.transpose(-2, -1) if transposed else view


def _relaid(operand: torch.Tensor, transposed: bool) -> torch.Tensor:
    """``operand``'s values in a NaN-padded :func:`_inside` view, its last two dimensions column-major if
    ``transposed``."""
    *lead, rows, cols = operand.shape
    view = _inside((*lead, cols, rows), float("nan")).transpose(-2, -1) if transposed else _inside(operand.shape, 0.0)
    return view.copy_(operand)


def _offsets(counts) -> torch.Tensor:
    return _offsets_at(itertools.accumulate(counts))


def _offsets_at(ends) -> torch.Tensor:
    """``ends`` as int32 offsets ``OFFS_LEAD`` values into a longer tensor."""
    values = [PAST_EVERY_ROW] * OFFS_LEAD + list(ends)
    return torch.tensor(values, dtype=torch.int32, device=DEV)[OFFS_LEAD:]


def _routed_offsets(tokens: int, experts: int, top_k: int, seed: int = 0) -> torch.Tensor:
    """The offsets of ``tokens`` each routed to ``top_k`` distinct experts at random."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    picks = torch.rand(tokens, experts, generator=generator, device=DEV).topk(top_k, dim=-1).indices.flatten()
    return torch.bincount(picks, minlength=experts).cumsum(0).to(torch.int32)


def _rows_reference(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """fp64 ``mat_a[rows of g] @ mat_b[g]`` over the rows the groups own."""
    out = torch.zeros((int(offs[-1]), mat_b.shape[-1]), dtype=torch.float64, device=DEV)
    start = 0
    for group, end in enumerate(offs.tolist()):
        out[start:end] = mat_a[start:end].double() @ mat_b[group].double()
        start = end
    return out


def _weight_grad_reference(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """fp64 ``mat_a[:, rows of g] @ mat_b[rows of g]`` per group."""
    out = torch.zeros((offs.shape[0], mat_a.shape[0], mat_b.shape[1]), dtype=torch.float64, device=DEV)
    start = 0
    for group, end in enumerate(offs.tolist()):
        out[group] = mat_a[:, start:end].double() @ mat_b[start:end].double()
        start = end
    return out


def _rows_mm(mat_a, mat_b, offs) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows kernel into a sentinel buffer: the output view and its whole buffer."""
    out = _inside((mat_a.shape[0], mat_b.shape[-1]), SENTINEL)
    kernels._grouped_rows_mm(mat_a, mat_b, offs, out)
    return out, out._base


def _weight_grad_mm(mat_a, mat_b, offs) -> tuple[torch.Tensor, torch.Tensor]:
    """The weight-gradient kernel into a sentinel buffer: the output view and its whole buffer."""
    out = _inside((offs.shape[0], mat_a.shape[0], mat_b.shape[1]), SENTINEL)
    kernels._grouped_weight_grad_mm(mat_a, mat_b, offs, out)
    return out, out._base


def _bound(stock: torch.Tensor, reference: torch.Tensor) -> float:
    return max(FLOOR, STOCK_ERROR_RATIO * max_abs_rel_err(stock, reference))


def _check(actual: torch.Tensor, stock: torch.Tensor, reference: torch.Tensor, label: str) -> None:
    bound = _bound(stock, reference)
    error = max_abs_rel_err(actual, reference)
    assert error <= bound, f"{label}: error {error:.2e} past {bound:.2e}"
    log(f"  {label}: error {error:.2e}, bound {bound:.2e}")


def _stray_writes(buffer: torch.Tensor, written: tuple[slice, ...]) -> int:
    """Elements of ``buffer`` outside ``written`` that no longer hold the sentinel."""
    outside = torch.ones(buffer.shape, dtype=torch.bool, device=DEV)
    outside[written] = False
    return int((buffer[outside] != SENTINEL).sum())


def _check_rows(mat_a, mat_b, offs, label: str) -> None:
    """The rows kernel against fp64 on the rows the groups own, its bound from torch's product of row-major copies, a
    layout every torch kernel takes; every other element keeps the sentinel."""
    owned = int(offs[-1])
    out, buffer = _rows_mm(mat_a, mat_b, offs)
    stock = F.grouped_mm(_relaid(mat_a, False), _relaid(mat_b, False), offs=offs)[:owned]
    _check(out[:owned], stock, _rows_reference(mat_a, mat_b, offs), label)
    stray = _stray_writes(buffer, (slice(1, owned + 1), slice(0, out.shape[1])))
    assert stray == 0, f"{label}: {stray} elements written outside the groups' rows"


def test_mini_shapes_match_fp64():
    """Each expert GEMM of Inkling-2-Mini's forward and input gradient at 1,024 tokens, top-8 of 128 experts."""
    offs = _routed_offsets(1024, MINI_EXPERTS, MINI_TOP_K)
    rows = int(offs[-1])
    gate_up = _random_inside((MINI_EXPERTS, MINI_HIDDEN, 2 * MINI_HALF), 1, scale=MINI_HIDDEN**-0.5)
    down = _random_inside((MINI_EXPERTS, MINI_HALF, MINI_HIDDEN), 2, scale=MINI_HALF**-0.5)
    tokens = _random_inside((rows, MINI_HIDDEN), 3)
    _check_rows(tokens, gate_up, offs, "gate_up forward")
    _check_rows(_random_inside((rows, MINI_HALF), 4), down, offs, "down forward")
    _check_rows(_random_inside((rows, 2 * MINI_HALF), 5), gate_up.transpose(-2, -1), offs, "gate_up input gradient")
    _check_rows(tokens, down.transpose(-2, -1), offs, "down input gradient")


def test_ragged_layouts_write_only_their_groups():
    """Groups off the tile, empty ones and a single row, with the tokens and the weight each row- and column-major, one
    weight for every group, a group stride off 16 bytes (torch checks only the last two strides), expert-LoRA widths,
    384 groups and one; rows past the last offset and the padding keep the sentinel."""
    offs = _offsets(RAGGED_COUNTS)
    rows = sum(RAGGED_COUNTS) + SPARE_ROWS
    a = _random_inside((rows, RAGGED_INNER), 6)
    b = _random_inside((len(RAGGED_COUNTS), RAGGED_INNER, RAGGED_COLS), 7)
    for a_transposed, b_transposed in itertools.product((False, True), repeat=2):
        label = f"ragged, {'column' if a_transposed else 'row'}-major tokens, {'column' if b_transposed else 'row'}"
        _check_rows(_relaid(a, a_transposed), _relaid(b, b_transposed), offs, f"{label}-major weight")
    _check_rows(a, b[:1].expand(b.shape), offs, "one weight for every group")
    group_stride = RAGGED_INNER * RAGGED_COLS + 3
    spread = torch.full((len(RAGGED_COUNTS) * group_stride,), float("nan"), device=DEV, dtype=torch.bfloat16)
    spread = spread.as_strided(b.shape, (group_stride, RAGGED_COLS, 1)).copy_(b)
    _check_rows(a, spread, offs, "a group stride of 6 bytes past a multiple of 16")
    for inner, cols in ((MINI_HIDDEN, 8), (MINI_HIDDEN, 16), (8, MINI_HIDDEN), (16, MINI_HIDDEN)):
        lora_b = _random_inside((len(RAGGED_COUNTS), inner, cols), 8)
        _check_rows(_random_inside((rows, inner), 9), lora_b, offs, f"LoRA {inner}x{cols}")
    for counts in ((3,) * 384, (130,), (0, 0, 70, 0)):
        b = _random_inside((len(counts), RAGGED_INNER, RAGGED_COLS), 10)
        _check_rows(_random_inside((sum(counts), RAGGED_INNER), 11), b, _offsets(counts), f"{len(counts)} groups")
    out, _ = _rows_mm(a[:0], b, _offsets((0,) * b.shape[0]))
    assert out.shape == (0, RAGGED_COLS)


def test_weight_gradient_matches_fp64_and_zeroes_empty_groups():
    """Both operands in both orientations, the bound from torch's product on the layout its backward passes (the
    tokens column-major, the gradient row-major); then the width of Inkling-2-Mini's gate_up."""
    offs = _offsets(RAGGED_COUNTS)
    rows = sum(RAGGED_COUNTS) + SPARE_ROWS
    a = _random_inside((rows, RAGGED_INNER), 12).transpose(-2, -1)
    b = _random_inside((rows, RAGGED_COLS), 13)
    stock, reference = F.grouped_mm(a, b, offs=offs), _weight_grad_reference(a, b, offs)
    for a_transposed, b_transposed in itertools.product((True, False), (False, True)):
        label = f"{'column' if a_transposed else 'row'}-major tokens, {'column' if b_transposed else 'row'}-major"
        out, buffer = _weight_grad_mm(_relaid(a, a_transposed), _relaid(b, b_transposed), offs)
        _check(out, stock, reference, f"ragged weight gradient, {label} gradient")
        for group, count in enumerate(RAGGED_COUNTS):
            assert count or out[group].abs().max().item() == 0.0, f"{label}: empty group {group} is not zero"
        stray = _stray_writes(buffer, (slice(None), slice(1, RAGGED_INNER + 1), slice(0, RAGGED_COLS)))
        assert stray == 0, f"{label}: the weight gradient wrote {stray} elements past its matrices"
    offs = _routed_offsets(1024, 32, MINI_TOP_K)
    tokens = _random_inside((int(offs[-1]), MINI_HIDDEN), 14).transpose(-2, -1)
    grad = _random_inside((int(offs[-1]), 2 * MINI_HALF), 15)
    stock, reference = F.grouped_mm(tokens, grad, offs=offs), _weight_grad_reference(tokens, grad, offs)
    _check(_weight_grad_mm(tokens, grad, offs)[0], stock, reference, "Mini-width weight gradient")


def test_a_moved_boundary_fails_the_comparison():
    """One row moved across a group boundary misses the bound by ``CONTROL_MARGIN``, in both kernels."""
    counts, moved = (40, 70, 33), (41, 69, 33)
    a = _random_inside((sum(counts), RAGGED_INNER), 16)
    b = _random_inside((len(counts), RAGGED_INNER, RAGGED_COLS), 17)
    reference = _rows_reference(a, b, _offsets(counts))
    bound = _bound(F.grouped_mm(a, b, offs=_offsets(counts)), reference)
    wrong = max_abs_rel_err(_rows_mm(a, b, _offsets(moved))[0], reference)
    assert wrong > CONTROL_MARGIN * bound, f"rows: a moved boundary scored {wrong:.2e} against {bound:.2e}"
    a_t, grad = a.transpose(-2, -1), _random_inside((sum(counts), RAGGED_COLS), 18)
    reference = _weight_grad_reference(a_t, grad, _offsets(counts))
    bound = _bound(F.grouped_mm(a_t, grad, offs=_offsets(counts)), reference)
    wrong = max_abs_rel_err(_weight_grad_mm(a_t, grad, _offsets(moved))[0], reference)
    assert wrong > CONTROL_MARGIN * bound, f"weight gradient: a moved boundary scored {wrong:.2e} against {bound:.2e}"


def test_offsets_read_as_torchs_slices():
    """Offsets past the row count, which torch's loop clamps as it slices, then one back below it, whose group is
    empty however far back it goes; and negative ones, which count from the end (one past the start is read as 0).
    Both kernels give the product of the offsets as torch reads them and write nothing past the rows."""
    b = _random_inside((4, RAGGED_INNER, RAGGED_COLS), 31)
    # Each case's row count, offsets, and the same groups as torch's loop reads them.
    cases = {
        "past the rows": (50, (10, 30, 70, 20), (10, 30, 50, 50)),
        "back by more than a tile": (250, (10, 250, 20, 20), (10, 250, 250, 250)),
        "negative": (50, (-60, 5, -10, 50), (0, 5, 40, 50)),
    }
    for label, (rows, ends, as_read) in cases.items():
        a, grad = _random_inside((rows, RAGGED_INNER), 30), _random_inside((rows, RAGGED_COLS), 32)
        a_t = a.transpose(-2, -1)
        offs, read = _offsets_at(ends), _offsets_at(as_read)
        out, buffer = _rows_mm(a, b, offs)
        _check(out, F.grouped_mm(a, b, offs=read), _rows_reference(a, b, read), f"rows, offsets {label}")
        stray = _stray_writes(buffer, (slice(1, rows + 1), slice(0, RAGGED_COLS)))
        assert stray == 0, f"offsets {label}: {stray} elements written outside the rows"
        stock, reference = F.grouped_mm(a_t, grad, offs=read), _weight_grad_reference(a_t, grad, read)
        _check(_weight_grad_mm(a_t, grad, offs)[0], stock, reference, f"weight gradient, offsets {label}")


def test_row_counts_and_offsets_addresses_share_a_binary():
    """After one call of each kernel, other row counts with offsets 4 bytes into a longer tensor compile nothing:
    neither the row count nor the offsets' address selects a binary."""
    b = _random_inside((4, RAGGED_INNER, RAGGED_COLS), 33)
    sizes = ((16, 16, 16, 16), (1, 2, 3, 5), (63, 0, 65, 1))
    # The first offsets are a tensor of their own, aligned as an allocation is; the others start 4 bytes into one.
    offsets = [torch.tensor([16, 32, 48, 64], dtype=torch.int32, device=DEV)] + [_offsets(c) for c in sizes[1:]]
    _clear_kernel_caches()
    compiled = []
    for seed, (counts, offs) in enumerate(zip(sizes, offsets, strict=True), start=34):
        a = _random_inside((sum(counts), RAGGED_INNER), seed)
        _rows_mm(a, b, offs)
        _weight_grad_mm(a.transpose(-2, -1), _random_inside((sum(counts), RAGGED_COLS), seed), offs)
        compiled.append(_compiled_binaries())
    assert compiled == [2, 2, 2], f"binaries after each size: {compiled}"


def test_large_receive_int64_offsets():
    """The last group of a receive past 2**31 elements, whose addresses wrap negative in int32, in both kernels: the
    other rows are zeros, so only that group's product and weight gradient are compared with fp64."""
    offs = _offsets((LARGE_RECEIVE_ROWS - LARGE_RECEIVE_LAST_GROUP, LARGE_RECEIVE_LAST_GROUP))
    last = slice(LARGE_RECEIVE_ROWS - LARGE_RECEIVE_LAST_GROUP, LARGE_RECEIVE_ROWS)
    generator = torch.Generator(device=DEV).manual_seed(40)
    tokens = torch.zeros((LARGE_RECEIVE_ROWS, MINI_HIDDEN), device=DEV, dtype=torch.bfloat16)
    tokens[last] = torch.randn((LARGE_RECEIVE_LAST_GROUP, MINI_HIDDEN), generator=generator, device=DEV)
    grad = torch.zeros((LARGE_RECEIVE_ROWS, LARGE_RECEIVE_COLS), device=DEV, dtype=torch.bfloat16)
    grad[last] = torch.randn((LARGE_RECEIVE_LAST_GROUP, LARGE_RECEIVE_COLS), generator=generator, device=DEV)
    weight = _random_inside((2, MINI_HIDDEN, LARGE_RECEIVE_COLS), 41, scale=MINI_HIDDEN**-0.5)
    out = torch.empty((LARGE_RECEIVE_ROWS, LARGE_RECEIVE_COLS), device=DEV, dtype=torch.bfloat16)
    kernels._grouped_rows_mm(tokens, weight, offs, out)
    error = max_abs_rel_err(out[last], tokens[last].double() @ weight[1].double())
    assert error <= FLOOR, f"rows kernel: the last group's error {error:.2e} past {FLOOR:.2e}"
    weight_grad = torch.empty((2, MINI_HIDDEN, LARGE_RECEIVE_COLS), device=DEV, dtype=torch.bfloat16)
    kernels._grouped_weight_grad_mm(tokens.t(), grad, offs, weight_grad)
    error = max_abs_rel_err(weight_grad[1], tokens[last].t().double() @ grad[last].double())
    assert error <= FLOOR, f"weight gradient: the last group's error {error:.2e} past {FLOOR:.2e}"


def test_runs_repeat_bitwise():
    offs = _offsets(RAGGED_COUNTS)
    a = _random_inside((sum(RAGGED_COUNTS), RAGGED_INNER), 19)
    b = _random_inside((len(RAGGED_COUNTS), RAGGED_INNER, RAGGED_COLS), 20)
    grad = _random_inside((sum(RAGGED_COUNTS), RAGGED_COLS), 21)
    assert torch.equal(_rows_mm(a, b, offs)[0], _rows_mm(a, b, offs)[0]), "the rows kernel"
    a_t = a.transpose(-2, -1)
    assert torch.equal(_weight_grad_mm(a_t, grad, offs)[0], _weight_grad_mm(a_t, grad, offs)[0]), "the weight gradient"


def _syncs(fn) -> bool:
    """Whether ``fn`` synchronizes host and device, by CUDA's sync debug mode."""
    try:
        with cuda_syncs_are_errors():
            fn()
    except RuntimeError as error:
        if "synchroniz" not in str(error).lower():
            raise
        return True
    return False


def _forward_backward(mat_a, mat_b, offs, cotangent) -> None:
    mat_a, mat_b = mat_a.detach().requires_grad_(), mat_b.detach().requires_grad_()
    grouped_mm(mat_a, mat_b, offs=offs).backward(cotangent)


def test_the_kernels_run_exactly_where_torch_syncs():
    """torch's grouped GEMM syncs the host where it has no kernel of its own: the Triton path runs there and only
    there, forward and backward without a sync; with the knob off, Halo's call does what torch's does."""
    offs = _routed_offsets(64, 8, 2)
    x = _random_inside((int(offs[-1]), 256), 22)
    w = _random_inside((8, 256, 128), 23)
    cotangent = torch.randn((x.shape[0], 128), device=DEV, dtype=torch.bfloat16)
    for value in ("1", "0"):
        with knob(value):
            _forward_backward(x, w, offs, cotangent)
    torch.cuda.synchronize()
    torch_syncs = _syncs(lambda: F.grouped_mm(x, w, offs=offs))
    assert has_native_grouped_mm() is not torch_syncs, f"torch syncs: {torch_syncs}, native: {has_native_grouped_mm()}"
    with knob("1"):
        assert uses_triton_grouped_mm(x, w, offs) is torch_syncs
        assert not _syncs(lambda: _forward_backward(x, w, offs, cotangent)), "Halo's grouped GEMM synced the host"
    with knob("0"):
        assert not uses_triton_grouped_mm(x, w, offs)
        assert _syncs(lambda: _forward_backward(x, w, offs, cotangent)) is torch_syncs


def test_what_torch_refuses_stays_with_torch():
    """Operands torch raises on, the tokens' or the weight's, fp32 operands and an offsets-free batch never take the
    kernels, so code that runs here also runs where torch has its own kernel."""
    offs = _offsets((5, 11))
    x = _random_inside((16, 64), 24)
    w = _random_inside((2, 64, 32), 25)
    shifted = torch.empty(x.numel() + 1, device=DEV, dtype=torch.bfloat16)[1:].view(x.shape).copy_(x)
    shifted_w = torch.empty(w.numel() + 1, device=DEV, dtype=torch.bfloat16)[1:].view(w.shape).copy_(w)
    # Row strides of 60 elements, 120 bytes: not a multiple of 16.
    narrow = torch.randn((16, 60), device=DEV).to(torch.bfloat16)
    narrow_w = torch.randn((2, 60, 32), device=DEV).to(torch.bfloat16)
    wide_w = torch.randn((2, 64, 60), device=DEV).to(torch.bfloat16)
    raises = {
        "address off 16 bytes": (shifted, w, offs),
        "zero strides": (x[:1].expand(x.shape), w, offs),
        "row stride off 16 bytes": (narrow, narrow_w, offs),
        "weight address off 16 bytes": (x, shifted_w, offs),
        "weight with a zero stride": (x, w[..., :1].expand(w.shape), offs),
        "weight row stride off 16 bytes": (x, wide_w, offs),
        "weight on the host": (x, w.cpu(), offs),
        "offsets on the host": (x, w, offs.cpu()),
        "fp32 weight": (x, w.float(), offs),
        "inner widths differ": (x, w[:, :32], offs),
        "fewer offsets than groups": (x, w, offs[:1]),
        "int64 offsets": (x, w, offs.long()),
    }
    runs = {
        "fp32": (x.float(), w.float(), offs),
        "no offsets": (x.view(2, 8, 64), w, None),
        "offsets with a stride": (x, w, torch.stack([offs, offs], dim=1)[:, 0]),
    }
    with knob("1"):
        assert uses_triton_grouped_mm(x, w, offs) is not has_native_grouped_mm()
        for label, operands in {**raises, **runs}.items():
            assert not uses_triton_grouped_mm(*operands), f"{label} would take the kernels"
        # Triton launches on the current device, whatever device the tensors are on.
        with mock.patch.object(torch.cuda, "current_device", return_value=x.device.index + 1):
            assert not uses_triton_grouped_mm(x, w, offs), "operands off the current device would take the kernels"
        for label, operands in raises.items():
            try:
                grouped_mm_product(*operands)
            except RuntimeError:
                continue
            raise AssertionError(f"{label} did not raise, as torch's grouped GEMM does")


def test_a_frozen_banks_gemm_matches_its_dequantized_weight():
    experts, inner, cols = 8, 256, 192
    generator = torch.Generator(device=DEV).manual_seed(27)
    data = (torch.randn((experts, cols, inner), generator=generator, device=DEV) * 50).to(torch.float8_e4m3fn)
    scales = torch.randint(118, 130, (experts, cols, inner // 32), generator=generator, device=DEV, dtype=torch.uint8)
    bank = FrozenExpertBank("mxfp8", data, scales)
    weight = bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2)
    offs = _offsets((30, 0, 64, 65, 1, 7, 0, 33))
    x = _random_inside((int(offs[-1]), inner), 28).detach().requires_grad_()
    cotangent = torch.randn((x.shape[0], cols), generator=generator, device=DEV).to(torch.bfloat16)
    with knob("1"):
        out = frozen_bank_grouped_mm(x, bank, offs=offs)
        out.backward(cotangent)
    grad, x, weight_t = x.grad, x.detach(), weight.transpose(1, 2)
    _check(out.detach(), F.grouped_mm(x, weight, offs=offs), _rows_reference(x, weight, offs), "frozen bank forward")
    stock, reference = F.grouped_mm(cotangent, weight_t, offs=offs), _rows_reference(cotangent, weight_t, offs)
    _check(grad, stock, reference, "frozen bank input gradient")
    fresh = x.detach().requires_grad_()
    with knob("1"):
        synced = _syncs(lambda: frozen_bank_grouped_mm(fresh, bank, offs=offs).backward(cotangent))
        twice = _raises_on_a_second_derivative(lambda x: frozen_bank_grouped_mm(x, bank, offs=offs), x.detach())
    assert not synced, "a frozen bank's GEMM synced the host"
    assert twice, "a second derivative through a frozen bank's GEMM did not raise"


def test_results_are_strided_as_torchs():
    """A result whose last dimension is off 8 elements (a column-major weight 12 wide, which torch accepts) is strided
    as torch strides its own, the last dimension padded to 16 bytes, so it can be the next grouped GEMM's operand."""
    offs = _offsets((5, 11))
    x = _random_inside((16, 64), 42)
    w = _random_inside((2, 64, 12), 43, transposed=True)
    products = {"rows": (x, w), "weight gradient": (x.transpose(-2, -1), _random_inside((16, 12), 44))}
    with knob("1"):
        for label, (mat_a, mat_b) in products.items():
            ours, torchs = grouped_mm_product(mat_a, mat_b, offs), F.grouped_mm(mat_a, mat_b, offs=offs)
            assert ours.stride() == torchs.stride(), f"{label}: strides {ours.stride()}, torch's {torchs.stride()}"
        grouped_mm_product(grouped_mm_product(x, w, offs), _random_inside((2, 12, 32), 45), offs)


def _raises_on_a_second_derivative(fn, x: torch.Tensor) -> bool:
    x = x.detach().requires_grad_()
    (grad,) = torch.autograd.grad(fn(x).square().sum(), x, create_graph=True)
    try:
        grad.sum().backward()
    except RuntimeError as error:
        if "differentiate twice" not in str(error):
            raise
        return True
    return False


def test_a_second_derivative_raises():
    """The backward is once-differentiable on every GPU, so a second derivative through the expert GEMMs raises instead
    of losing their terms where the Triton kernels record no graph."""
    offs = _offsets((5, 11))
    w = _random_inside((2, 64, 32), 47)
    with knob("1"):
        twice = _raises_on_a_second_derivative(lambda x: grouped_mm(x, w, offs=offs), _random_inside((16, 64), 46))
    assert twice, "a second derivative through grouped_mm did not raise"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNELS)


def _clear_kernel_caches() -> None:
    for fn in _KERNELS:
        fn.device_caches.clear()


def _receives(layer):
    """``(tokens, experts, weights, counts)`` at every swept size, then with half the experts idle, then empty."""
    receives = [routed_receive(layer, rows_per_expert) for rows_per_expert in SWEPT_ROWS_PER_EXPERT]
    tokens, experts, weights, _ = routed_receive(layer, 64)
    idle = experts % max(1, layer.experts_per_rank // 2) * 2
    receives.append((tokens, idle, weights, dispatched_receive_counts(layer, idle)))
    none = experts[:0]
    receives.append((tokens[:0], none, weights[:0], dispatched_receive_counts(layer, none)))
    return receives


def _run_receives(layer, receives) -> None:
    for tokens, experts, weights, counts in receives:
        out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
        # An empty receive takes the per-expert loop, whose output has no graph.
        if out.requires_grad:
            torch.autograd.backward(out, torch.ones_like(out))


def test_no_compile_after_an_ep_layers_warm_up():
    """Every receive size, idle experts and an empty receive compile nothing after the layer's own warm-up; with no
    warm-up the first receive compiles, so the count sees a missing one."""
    device = torch.device(DEV, torch.cuda.current_device())
    with knob("1"):
        for family, layout, variant in WARM_UP_CASES:
            layer = gemm_layer(family, layout, variant, device=device)
            receives = _receives(layer)
            _clear_kernel_caches()
            layer._warm_expert_kernels(device, torch.bfloat16, layer.hidden_dim, layer.top_k)
            warm = _compiled_binaries()
            assert warm > 0, f"{family} {layout} {variant}: the warm-up compiled no grouped-GEMM kernel"
            _run_receives(layer, receives)
            grown = _compiled_binaries() - warm
            assert grown == 0, f"{family} {layout} {variant}: {grown} binaries compiled after the warm-up"
            log(f"  {family} {layout} {variant}: {warm} binaries at the warm-up, none after")
        layer = gemm_layer(*WARM_UP_CASES[0], device=device)
        _clear_kernel_caches()
        _run_receives(layer, _receives(layer)[:1])
        assert _compiled_binaries() > 0, "an unwarmed receive compiled nothing"


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_triton", partial_state=False)
def run(ctx) -> dict:
    name, capability = torch.cuda.get_device_name(), torch.cuda.get_device_capability()
    log(f"Triton grouped GEMM on {name} {capability}; torch's own grouped kernel: {has_native_grouped_mm()}")
    checks: dict[str, bool] = {}
    record_check(checks, "mini_shapes", test_mini_shapes_match_fp64)
    record_check(checks, "ragged_layouts", test_ragged_layouts_write_only_their_groups)
    record_check(checks, "weight_gradient", test_weight_gradient_matches_fp64_and_zeroes_empty_groups)
    record_check(checks, "negative_controls", test_a_moved_boundary_fails_the_comparison)
    record_check(checks, "offsets_read_as_torchs_slices", test_offsets_read_as_torchs_slices)
    record_check(checks, "one_binary_per_layout", test_row_counts_and_offsets_addresses_share_a_binary)
    total_gib = torch.cuda.mem_get_info()[1] / 2**30
    if total_gib >= LARGE_RECEIVE_MIN_GIB:
        record_check(checks, "large_receive_int64_offsets", test_large_receive_int64_offsets)
    else:
        log(f"large_receive_int64_offsets not run: needs ~{LARGE_RECEIVE_MIN_GIB} GiB, have {total_gib:.0f} GiB")
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "runs_exactly_where_torch_syncs", test_the_kernels_run_exactly_where_torch_syncs)
    record_check(checks, "torch_refusals_stay_with_torch", test_what_torch_refuses_stays_with_torch)
    record_check(checks, "results_strided_as_torchs", test_results_are_strided_as_torchs)
    record_check(checks, "second_derivative_raises", test_a_second_derivative_raises)
    record_check(checks, "frozen_bank", test_a_frozen_banks_gemm_matches_its_dequantized_weight)
    if has_native_grouped_mm():
        log("  torch's own grouped kernel runs here, so the EP warm-up compiles no Triton binary")
    else:
        record_check(checks, "no_compile_after_ep_warm_up", test_no_compile_after_an_ep_layers_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
