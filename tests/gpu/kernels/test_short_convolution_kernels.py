#!/usr/bin/env python
"""Inkling 2's static short convolution kernels against upstream's module on the causal_conv1d package, forward and
backward, at Inkling-2-Mini's widths and off them, in bf16, fp16 and fp32: upstream's bits on rows of one document,
with no padding mask, a mask of 0 and 1 and a fractional one, each document's bits alone on packed rows and on rows
with their own position ids, a token's own tap at a position below 0, fp64 no worse than the family's eager packed
path, the calls that stay eager and the calls both paths refuse, negative controls, repeated runs, inputs off the
compiled layout, the compile count after the warm-up, and both tiny Inkling 2 models with the kernels on and off under
LoRA, both checkpointing modes and FSDP2."""

import contextlib
import copy
import importlib.util
import math
import os
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.kernels import short_convolution as kernels
from halo.kernels.short_convolution import short_convolution
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_short_convolutions
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_SHORT_CONVOLUTION_KERNELS"
KERNEL_SIZE = 4
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Batch, tokens, channels: Inkling-2-Mini's key-value and hidden widths, widths off the kernels' 128-channel block,
# token counts off their 32-token block, a lone token, 512 tokens, which Triton would specialize on as a multiple of
# 16, beside odd counts, and 8 channels, the fewest upstream's package takes.
SHAPES = ((1, 1024, 1024), (1, 1024, 2304), (2, 77, 200), (3, 37, 96), (1, 1, 2304), (1, 513, 1024), (2, 512, 8))
# Packed documents in one row, some shorter than the taps. The family packs documents only in a batch of one row; rows
# with their own position ids hold one document each, here from positions 0, 7 and 300.
PACKED = (1, 2, 3, 5, 200, 777, 4, 1000)
ROW_STARTS = (0, 7, 300)
# A kernel output or gradient on packed rows holds under this floor for its dtype or ``EAGER_ERROR_RATIO`` times what
# the family's eager packed path loses against fp64 at the same dtype, whichever is larger.
FLOORS = {torch.float32: 5e-6, torch.float16: 1e-3, torch.bfloat16: 4e-3}
EAGER_ERROR_RATIO = 1.5
# What a wrongly computed convolution must miss the same bound by.
CONTROL_MARGIN = 10.0
# The fp32 tiny models run the convolutions at fp32's precision in both modes, so the loss and gradients hold tight
# bounds: on packed rows the eager path subtracts the taps that cross a document start after summing them.
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
_LORA_RANK = 4
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)
# A step of one token, odd counts and 512, which Triton specializes on where it may.
SEQUENCE_LENGTHS = (1, 37, 512, 513)


class _Subclass(torch.Tensor):
    """A tensor subclass in place of a DTensor, whose local shard the kernels would read as the whole tensor."""


class _Sharded(torch.nn.Parameter):
    """Stands in for a DTensor parameter, which this test cannot build without a sharded mesh."""


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _convolution(
    channels: int, weight_dtype: torch.dtype, modeling=inkling2_loop_modeling, kernel_size: int = KERNEL_SIZE
) -> torch.nn.Module:
    """A frozen static short convolution of ``channels`` and ``kernel_size`` taps from ``modeling``, its taps drawn and
    cast to ``weight_dtype``."""
    prefix = "Inkling2Loop" if modeling is inkling2_loop_modeling else "Inkling2"
    module = getattr(modeling, f"{prefix}ShortConvolution")(channels, kernel_size, layer_idx=0, conv_idx=0)
    generator = torch.Generator().manual_seed(channels)
    with torch.no_grad():
        module.conv1d.weight.normal_(0.0, 0.5, generator=generator)
    return module.to("cuda", weight_dtype).requires_grad_(False)


def _states(batch: int, tokens: int, channels: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(batch * tokens + channels)
    return torch.randn(batch, tokens, channels, generator=generator, device="cuda").to(dtype)


def _leaf(states: torch.Tensor) -> torch.Tensor:
    return states.detach().clone().requires_grad_()


def _one_document(batch: int, tokens: int) -> torch.Tensor:
    return torch.arange(tokens, device="cuda").unsqueeze(0)


def _packed(lengths) -> torch.Tensor:
    return torch.cat([torch.arange(length, device="cuda") for length in lengths]).unsqueeze(0)


def _padding(batch: int, tokens: int, fractional: bool = False) -> torch.Tensor:
    """A padding mask that drops a fifth of the tokens at random and the first third of the last row. A ``fractional``
    one weighs each kept token by a draw in [0, 1), so each product with it rounds, where 0 and 1 multiply exactly."""
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    keep = torch.rand(batch, tokens, generator=generator, device="cuda") > 0.2
    keep[-1, : tokens // 3] = False
    if fractional:
        return keep * torch.rand(batch, tokens, generator=generator, device="cuda")
    return keep


def _cotangent(shape, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda").to(dtype)


def _run(module, leaf: torch.Tensor, positions, mode: str, conv_mask=None, grad=None, **kwargs) -> dict:
    """Output and states gradient of one call on ``leaf`` with the knob at ``mode``, ``positions`` set as the decoder
    layer sets them, and ``grad`` (by default a fixed cotangent) as the output's gradient."""
    module.document_positions = positions
    try:
        with knob(mode):
            out = module(leaf, conv_mask=conv_mask, **kwargs)
    finally:
        module.document_positions = None
    out.backward(_cotangent(out.shape, out.dtype) if grad is None else grad)
    return {"out": out.detach(), "dstates": leaf.grad}


def _vjp(module, states: torch.Tensor, positions, mode: str, conv_mask=None, grad=None) -> dict:
    """:func:`_run` on a fresh copy of ``states``. With the knob on the call must run the kernels, so a silent fallback
    cannot pass for them."""
    leaf = _leaf(states)
    with mock.patch.object(family, "short_convolution", wraps=short_convolution) as kernel:
        result = _run(module, leaf, positions, mode, conv_mask, grad)
    assert kernel.call_count == (mode == "1"), f"knob {mode}: {kernel.call_count} kernel calls"
    return result


# Integer views of each float dtype, so the bit checks tell -0 from +0 and compare NaN payloads.
_BIT_VIEWS = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _assert_same_bits(candidate: dict, expected: dict, case: str) -> None:
    for name, value in expected.items():
        ours, theirs = (x.view(_BIT_VIEWS[x.dtype]) for x in (candidate[name], value))
        assert torch.equal(ours, theirs), f"{case}: {name} differs at {int((ours != theirs).sum())}"


def _starts(row_positions: torch.Tensor) -> list[int]:
    return sorted({0, *(row_positions == 0).nonzero().flatten().tolist()})


def _documents_alone(module, states: torch.Tensor, positions: torch.Tensor, conv_mask=None) -> dict:
    """Upstream's forward and backward on each document of each row alone, under the slices of the cotangent
    :func:`_vjp` draws for the whole call."""
    grad = _cotangent(states.shape, states.dtype)
    positions = positions.expand(states.shape[:2])
    outs, dstates = [], []
    for row in range(states.shape[0]):
        bounds = [*_starts(positions[row]), states.shape[1]]
        pieces = []
        for start, end in zip(bounds, bounds[1:], strict=False):
            piece = (slice(row, row + 1), slice(start, end))
            mask = None if conv_mask is None else conv_mask[piece]
            pieces.append(_vjp(module, states[piece], _one_document(1, end - start), "0", mask, grad[piece]))
        outs.append(torch.cat([piece["out"] for piece in pieces], dim=1))
        dstates.append(torch.cat([piece["dstates"] for piece in pieces], dim=1))
    return {"out": torch.cat(outs), "dstates": torch.cat(dstates)}


def test_one_document_rows_keep_upstreams_bits(dtype: torch.dtype) -> None:
    """Where a row holds one document the knob off runs upstream's forward, whose causal_conv1d kernel sums the taps
    oldest first in fp32 fused multiply-adds, as the kernels do: both modeling modules' classes, no padding mask, a mask
    of 0 and 1 and a fractional one, the weight in the states' dtype and in fp32, and rows that start a document or
    continue one from position 7, whose taps still stop at the row's first token."""
    assert importlib.util.find_spec("causal_conv1d"), "premise: upstream convolves on the causal_conv1d package"
    for index, (batch, tokens, channels) in enumerate(SHAPES):
        modeling = (inkling2_modeling, inkling2_loop_modeling)[index % 2]
        for weight_dtype in {dtype, torch.float32}:
            module = _convolution(channels, weight_dtype, modeling)
            states = _states(batch, tokens, channels, dtype)
            for start in (0, 7):
                positions = _one_document(batch, tokens) + start
                for conv_mask in (None, _padding(batch, tokens), _padding(batch, tokens, fractional=True)):
                    case = (
                        f"{batch}x{tokens}x{channels}, {dtype}, weight {weight_dtype}, from position {start}, "
                        f"mask {getattr(conv_mask, 'dtype', None)}"
                    )
                    eager = _vjp(module, states, positions, "0", conv_mask)
                    _assert_same_bits(_vjp(module, states, positions, "1", conv_mask), eager, case)


def test_packed_rows_keep_each_documents_bits(dtype: torch.dtype) -> None:
    """A packed row convolves each document as upstream's forward convolves it alone, a padding mask included, and rows
    with their own position ids convolve as upstream convolves each row, their taps stopping at the row's first token
    whatever its position. The premise checks that the documents convolve differently as one."""
    module = _convolution(1024, dtype)
    states = _states(1, sum(PACKED), 1024, dtype)
    positions = _packed(PACKED)
    for conv_mask in (None, _padding(1, sum(PACKED))):
        alone = _documents_alone(module, states, positions, conv_mask)
        _assert_same_bits(_vjp(module, states, positions, "1", conv_mask), alone, f"packed, {dtype}")
    whole = _vjp(module, states, _one_document(1, sum(PACKED)), "1")
    assert not torch.equal(whole["out"], _documents_alone(module, states, positions)["out"]), "premise: one document"
    module = _convolution(2304, dtype)
    tokens = 516
    states = _states(len(ROW_STARTS), tokens, 2304, dtype)
    positions = torch.cat([_one_document(1, tokens) + start for start in ROW_STARTS])
    _assert_same_bits(
        _vjp(module, states, positions, "1"), _documents_alone(module, states, positions), f"rows, {dtype}"
    )


def _reference(module, states: torch.Tensor, positions: torch.Tensor) -> dict:
    """The convolution in fp64 from the same states, taps and rounded cotangent, each document alone."""
    leaf = states.detach().double().requires_grad_()
    weight = module.conv1d.weight.squeeze(1).double()
    reach = positions.expand(states.shape[:2])
    convolved = torch.zeros_like(leaf)
    for tap in range(KERNEL_SIZE):
        lag = KERNEL_SIZE - 1 - tap
        source = torch.nn.functional.pad(leaf, (0, 0, lag, 0))[:, : states.shape[1]]
        convolved = convolved + weight[:, tap] * source * (reach >= lag)[..., None]
    out = (convolved + leaf) / math.sqrt(KERNEL_SIZE + 1)
    out.backward(_cotangent(out.shape, states.dtype).double())
    return {"out": out.detach(), "dstates": leaf.grad}


def _errors(candidate: dict, reference: dict) -> dict[str, float]:
    return {name: fro_rel_err(candidate[name], value) for name, value in reference.items()}


def _bound(dtype: torch.dtype, eager_errors: dict[str, float], name: str) -> float:
    return max(FLOORS[dtype], EAGER_ERROR_RATIO * eager_errors[name])


def test_packed_rows_match_fp64_no_worse_than_eager(dtype: torch.dtype) -> None:
    """Against fp64, no further than the family's eager packed path, which subtracts the taps that cross a document
    start from upstream's sums and so rounds differently there."""
    module = _convolution(1024, dtype)
    states, positions = _states(1, sum(PACKED), 1024, dtype), _packed(PACKED)
    reference = _reference(module, states, positions)
    eager = _errors(_vjp(module, states, positions, "0"), reference)
    for name, error in _errors(_vjp(module, states, positions, "1"), reference).items():
        bound = _bound(dtype, eager, name)
        assert error <= bound, f"{dtype}: {name} {error:.2e} > {bound:.2e}"


def test_calls_the_kernels_cannot_serve_stay_eager():
    """Each such call runs upstream's forward, or the family's eager packed path, bit for bit as with the knob off, and
    the states, and a trained weight, get their gradient."""
    channels, tokens = 200, 77
    module = _convolution(channels, torch.bfloat16)
    states, positions = _states(2, tokens, channels, torch.bfloat16), _one_document(2, tokens)
    trained = copy.deepcopy(module)
    trained.conv1d.weight.requires_grad_(True)
    sharded = copy.deepcopy(module)
    sharded.conv1d.weight = _Sharded(sharded.conv1d.weight.detach(), requires_grad=False)
    biased = copy.deepcopy(module)
    biased.conv1d.bias = torch.nn.Parameter(torch.randn(channels, device="cuda").bfloat16(), requires_grad=False)
    seq_idx = torch.zeros(2, tokens, dtype=torch.int32, device="cuda")
    cases = {
        "fp64 states": (module, states.double(), positions, {}),
        "states that are a tensor subclass": (module, states.as_subclass(_Subclass), positions, {}),
        "a trained weight": (trained, states, positions, {}),
        "a weight that is a tensor subclass": (sharded, states, positions, {}),
        "a bias": (biased, states, positions, {}),
        "seq_idx": (module, states, positions, {"seq_idx": seq_idx}),
        "no position ids": (module, states, None, {}),
        "position ids of other tokens": (module, states, _one_document(1, tokens + 1), {}),
        "position ids of more rows than the states": (module, states[:1], positions.expand(2, -1), {}),
        "a trained weight on a packed row": (trained, states[:1], _packed((30, 47)), {}),
        "states stored channels first": (module, states.transpose(1, 2).contiguous().transpose(1, 2), positions, {}),
        "a padding mask of two rows over one": (module, states[:1], positions, {"conv_mask": _padding(2, tokens)}),
        "position ids on the host": (module, states, positions.cpu(), {}),
    }
    for label, (candidate, candidate_states, candidate_positions, kwargs) in cases.items():
        expected = _run(
            candidate, candidate_states.detach().clone().requires_grad_(), candidate_positions, "0", **kwargs
        )
        leaf = candidate_states.detach().clone().requires_grad_()
        with mock.patch.object(family, "short_convolution", wraps=short_convolution) as kernel:
            got = _run(candidate, leaf, candidate_positions, "1", **kwargs)
        assert kernel.call_count == 0, f"{label}: the kernels ran"
        _assert_same_bits(got, expected, label)
        assert leaf.grad is not None, f"{label}: no states gradient"
    assert trained.conv1d.weight.grad is not None, "a trained weight got no gradient"


def test_calls_the_eager_path_refuses_raise_with_the_kernels_too():
    """Position ids that restart inside one of several rows, one restarting row shared by several, and what upstream's
    causal_conv1d package refuses (a width off a multiple of 8, 5 taps, unmasked fp32 states it reads at a token stride
    off a multiple of 8) raise the same error with the knob on as with it off, so the kernels never run a call the
    eager path refuses."""
    assert importlib.util.find_spec("causal_conv1d"), "premise: upstream convolves on the causal_conv1d package"
    wide, narrow = _convolution(1024, torch.bfloat16), _convolution(5, torch.bfloat16)
    five_taps = _convolution(1024, torch.bfloat16, kernel_size=5)
    packings = "packed documents run as one [1, N] row"
    cases = {
        "a restart inside one of two rows": (
            wide,
            _states(2, 8, 1024, torch.bfloat16),
            torch.cat([_packed((3, 5)), _one_document(1, 8)]),
            ValueError,
            packings,
        ),
        "one restarting row shared by two": (
            wide,
            _states(2, 8, 1024, torch.bfloat16),
            _packed((3, 5)),
            ValueError,
            packings,
        ),
        "a width off a multiple of 8": (
            narrow,
            _states(1, 37, 5, torch.bfloat16),
            _one_document(1, 37),
            RuntimeError,
            "divisible by 8",
        ),
        "5 taps": (five_taps, _states(1, 37, 1024, torch.bfloat16), _one_document(1, 37), RuntimeError, "width"),
        "unmasked fp32 states 1,028 channels apart": (
            wide,
            _states(1, 37, 1028, torch.float32)[..., :1024],
            _one_document(1, 37),
            RuntimeError,
            "multiples of 8",
        ),
    }
    for case, (module, states, positions, error_type, message) in cases.items():
        for mode in ("0", "1"):
            with mock.patch.object(family, "short_convolution", wraps=short_convolution) as kernel:
                try:
                    # A detached view keeps the states' strides, which upstream's package checks.
                    _run(module, states.detach().requires_grad_(), positions, mode)
                except error_type as error:
                    assert message in str(error), f"{case}, knob {mode}: {error}"
                else:
                    raise AssertionError(f"{case}, knob {mode}: the call ran")
            assert kernel.call_count == 0, f"{case}, knob {mode}: the kernels ran"


def test_the_entry_point_reads_each_rows_position_ids(dtype: torch.dtype) -> None:
    """Called directly, the kernels read each row's own position ids, which may restart anywhere: each document of
    each row convolves as upstream's forward convolves it alone. The family refuses such rows, so only the entry point
    takes them."""
    module = _convolution(1024, dtype)
    states = _states(3, 300, 1024, dtype)
    positions = torch.cat([_packed(lengths) for lengths in ((5, 100, 195), (1, 2, 297), (300,))])
    got = _entry_vjp(_leaf(states), module.conv1d.weight.squeeze(1), positions)
    _assert_same_bits(got, _documents_alone(module, states, positions), f"rows, {dtype}")


def test_the_entry_point_refuses_a_trained_weight():
    module = _convolution(200, torch.bfloat16)
    states = _states(1, 77, 200, torch.bfloat16)
    weight = module.conv1d.weight.squeeze(1).detach().clone().requires_grad_()
    try:
        short_convolution(states, weight, _one_document(1, 77))
    except ValueError:
        return
    raise AssertionError("the entry point ran with a trained weight")


def test_negative_controls_fail_the_comparison():
    """A call that convolves a packed row of 4-token documents as one document, and a lost backward, miss the fp64
    bound by ``CONTROL_MARGIN``; taps in reverse order fail the bit comparison."""
    module = _convolution(1024, torch.bfloat16)
    states, positions = _states(1, 1024, 1024, torch.bfloat16), _packed((4,) * 256)
    reference = _reference(module, states, positions)
    eager = _errors(_vjp(module, states, positions, "0"), reference)
    bound = max(_bound(torch.bfloat16, eager, name) for name in eager)
    assert max(_errors(_vjp(module, states, positions, "1"), reference).values()) <= bound

    def one_document(states, weight, positions, keep=None):
        return short_convolution(states, weight, _one_document(1, states.shape[1]), keep)

    with mock.patch.object(family, "short_convolution", one_document):
        crossed = _run(module, states.detach().clone().requires_grad_(), positions, "1")
    wrong = max(_errors(crossed, reference).values())
    assert wrong > CONTROL_MARGIN * bound, f"taps across documents scored {wrong:.2e} against {bound:.2e}"

    def lost_gradient(ctx, grad_out):
        shape, dtype, *_ = ctx.arguments
        return grad_out.new_zeros(shape, dtype=dtype), None, None, None

    with mock.patch.object(kernels._ShortConvolution, "backward", lost_gradient):
        broken = max(_errors(_vjp(module, states, positions, "1"), reference).values())
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"

    def reversed_taps(states, weight, positions, keep=None):
        return short_convolution(states, weight.flip(-1), positions, keep)

    single = _one_document(1, 1024)
    expected = _vjp(module, states, single, "0")
    with mock.patch.object(family, "short_convolution", reversed_taps):
        flipped = _run(module, states.detach().clone().requires_grad_(), single, "1")
    assert not torch.equal(flipped["out"], expected["out"]), "taps in reverse order kept upstream's bits"


def test_runs_repeat_bitwise():
    module = _convolution(2304, torch.bfloat16)
    states, positions = _states(1, 300, 2304, torch.bfloat16), _packed((100, 3, 197))
    first, second = (_vjp(module, states, positions, "1", _padding(1, 300)) for _ in range(2))
    _assert_same_bits(second, first, "repeat")


def _off_layout(base: torch.Tensor, layout: str) -> torch.Tensor:
    """A leaf holding ``base``'s values where the kernels cannot read it in place: starting off a 16-byte boundary,
    with its channels two elements apart, or stored channels before tokens."""
    if layout == "misaligned":
        leaf = base.new_zeros(base.numel() + 1)[1:].view(base.shape)
    elif layout == "strided":
        leaf = base.new_zeros(*base.shape[:-1], 2 * base.shape[-1])[..., ::2]
    else:
        leaf = base.new_zeros(base.shape[0], base.shape[2], base.shape[1]).transpose(1, 2)
    leaf.copy_(base)
    return leaf.detach().requires_grad_()


def _entry_vjp(leaf: torch.Tensor, weight, positions, keep=None, grad=None) -> dict:
    """The entry point's output and states gradient on ``leaf``, with ``grad`` (by default a fixed cotangent) as the
    output's gradient."""
    out = short_convolution(leaf, weight, positions, keep)
    out.backward(_cotangent(out.shape, out.dtype) if grad is None else grad)
    return {"out": out.detach(), "dstates": leaf.grad}


def _shifted(x: torch.Tensor) -> torch.Tensor:
    """A contiguous copy of ``x`` that starts one element past a 16-byte boundary."""
    shifted = x.new_zeros(x.numel() + 1)[1:].view(x.shape).copy_(x)
    assert shifted.data_ptr() % 16, "premise: the copy starts off 16 bytes"
    return shifted


def test_inputs_off_the_compiled_layout_run_as_their_copy():
    """Called directly, the kernels run each operand off the warm-up's layout as a contiguous, aligned copy: through
    the variant the aligned call compiled, to the same bits, with the gradient reaching the states. So does a gradient
    stored channels before tokens. The family runs states whose channels are not contiguous eagerly, so only the
    entry point takes those."""
    weight = _convolution(1024, torch.bfloat16).conv1d.weight.squeeze(1)
    states, positions, keep = _states(1, 300, 1024, torch.bfloat16), _packed((120, 180)), _padding(1, 300).float()
    expected = _entry_vjp(_leaf(states), weight, positions, keep)
    cases = {
        "states off 16 bytes": (_off_layout(states, "misaligned"), weight, positions, keep),
        "states with their channels two apart": (_off_layout(states, "strided"), weight, positions, keep),
        "states stored channels first": (_off_layout(states, "channels first"), weight, positions, keep),
        "a weight off 16 bytes": (_leaf(states), _shifted(weight), positions, keep),
        "position ids off 16 bytes": (_leaf(states), weight, _shifted(positions), keep),
        "an fp32 padding mask off 16 bytes": (_leaf(states), weight, positions, _shifted(keep)),
    }
    assert cases["states off 16 bytes"][0].data_ptr() % 16, "premise: the states start off 16 bytes"
    for case, operands in cases.items():
        compiled = _compiled_binaries()
        got = _entry_vjp(*operands)
        assert _compiled_binaries() == compiled, f"{case}: the call compiled its own variant"
        _assert_same_bits(got, expected, case)
    cotangent = _cotangent(states.shape, states.dtype)
    transposed = cotangent.transpose(1, 2).contiguous().transpose(1, 2)
    assert not transposed.is_contiguous(), "premise: the gradient's channels come before its tokens"
    compiled = _compiled_binaries()
    got = _entry_vjp(_leaf(states), weight, positions, keep, grad=transposed)
    assert _compiled_binaries() == compiled, "the transposed gradient compiled its own variant"
    assert torch.equal(got["dstates"], expected["dstates"]), "the transposed gradient"


def test_a_position_below_0_keeps_its_own_tap():
    """A token whose position id is below 0 keeps its own tap and reads no earlier token, as at position 0: the rule
    of the family's eager path, which removes only the taps that reach back."""
    weight = _convolution(1024, torch.bfloat16).conv1d.weight.squeeze(1)
    states, below = _states(1, 300, 1024, torch.bfloat16), _packed((120, 180))
    below[0, 120:123] = -1
    expected = _entry_vjp(_leaf(states), weight, below.clamp(min=0))
    _assert_same_bits(_entry_vjp(_leaf(states), weight, below), expected, "position ids below 0")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _static_convolutions(model) -> list[torch.nn.Module]:
    return [module for module in model.modules() if isinstance(module, family._SHORT_CONVOLUTIONS)]


def _model(family_name: str, dtype: torch.dtype) -> torch.nn.Module:
    """A tiny model whose static convolutions' taps are frozen, as LoRA leaves them."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name])
    convolutions = _static_convolutions(model)
    assert convolutions, "premise: the model has static short convolutions"
    for convolution in convolutions:
        convolution.conv1d.weight.requires_grad_(False)
    return model.to("cuda", dtype).train()


def _batch(model, length: int = 48) -> dict:
    """Two rows of one document each, the second left-padded."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device="cuda", generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, : length // 6] = 0
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _packed_batch(model, lengths=(20, 3, 25)) -> dict:
    """One row of packed documents, some shorter than the taps."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    input_ids = torch.randint(3, model.config.vocab_size, (1, sum(lengths)), device="cuda", generator=generator)
    return {"input_ids": input_ids, "position_ids": _packed(lengths), "labels": input_ids.clone()}


def _loss_and_grads(model, batch: dict, mode: str) -> tuple[float, dict]:
    """Loss and gradients of one step. With the knob on, every static convolution call must have run the kernels (a
    decoder layer's again in its checkpoint's recompute), so a silent fallback cannot make the modes agree."""
    model.zero_grad(set_to_none=True)
    calls = []
    handles = [module.register_forward_pre_hook(lambda *_: calls.append(1)) for module in _static_convolutions(model)]
    try:
        with knob(mode), mock.patch.object(family, "short_convolution", wraps=short_convolution) as kernel:
            loss = model(use_cache=False, **batch).loss
            loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    expected = len(calls) if mode == "1" else 0
    assert calls and kernel.call_count == expected, f"knob {mode}: {kernel.call_count} of {len(calls)} on the kernels"
    grads = {n: p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for n, p in model.named_parameters()}
    return loss.item(), {n: g.detach().clone() for n, g in grads.items() if g is not None}


def _assert_grads_agree(grads: dict, expected: dict, label: str) -> None:
    assert grads.keys() == expected.keys(), sorted(grads.keys() ^ expected.keys())
    errors = {n: fro_rel_err(grads[n], g) for n, g in expected.items() if g.norm() > 0}
    worst = max(errors, key=errors.get)
    assert errors[worst] < MODEL_FP32_GRAD_TOL, f"{label}: {worst} {errors[worst]:.2e}"


def _assert_models_agree(model, batch: dict, label: str) -> None:
    eager_loss, eager = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1")
    assert abs(loss - eager_loss) <= MODEL_FP32_LOSS_TOL * abs(eager_loss), (label, loss, eager_loss)
    _assert_grads_agree(grads, eager, label)


def test_model_matches_eager(model, label):
    """Rows of one document each, one left-padded, and a row of packed documents."""
    _assert_models_agree(model, _batch(model), f"{label}, padded rows")
    _assert_models_agree(model, _packed_batch(model), f"{label}, packed row")


def test_lora_gradients_flow_through_the_kernels(model, family_name):
    targets = TINY_MOE_FAMILIES[family_name].attention_targets
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=_LORA_RANK, target_modules=list(targets)))
    batch = _packed_batch(peft_model)
    _, grads = _loss_and_grads(peft_model, batch, "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and any(g.abs().sum() > 0 for g in adapters.values()), "no adapter gradient"
    assert not any(n.endswith("conv1d.weight") for n in grads), "a frozen convolution got a gradient"


def test_checkpointing_matches_the_plain_backward(model, reentrant):
    batch = _packed_batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    try:
        _, checkpointed = _loss_and_grads(model, batch, "1")
    finally:
        model.gradient_checkpointing_disable()
    _assert_grads_agree(checkpointed, plain, f"reentrant={reentrant}")


def test_fsdp2_matches_a_plain_run(model):
    """Each layer's pre-forward hook hands its convolutions plain parameters, so the kernels see no DTensor."""
    batch = _packed_batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    model.zero_grad(set_to_none=True)
    sharded = copy.deepcopy(model)
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(sharded, DeviceMesh("cuda", [0]), policy, False, IdentityParamSet())
    weights = [module.conv1d.weight for module in _static_convolutions(sharded)]
    assert weights and all(isinstance(weight, DTensor) for weight in weights), "premise: the taps are sharded"
    _, grads = _loss_and_grads(sharded, batch, "1")
    _assert_grads_agree(grads, plain, "fsdp2")


def test_no_compile_after_the_warm_up(model, label):
    _clear_kernel_caches()
    with knob("1"):
        warm_short_convolutions(model)
    warm = _compiled_binaries()
    assert warm > 0, f"{label}: the warm-up compiled nothing"
    for length in SEQUENCE_LENGTHS:
        _loss_and_grads(model, _batch(model, length), "1")
        _loss_and_grads(model, _packed_batch(model, (length, 3)), "1")
    # Direct calls at a width that is a multiple of 16 and at one that is not, with a padding mask and without.
    for channels in (1024, 200):
        weight = torch.randn(channels, KERNEL_SIZE, device="cuda", dtype=torch.bfloat16)
        for keep in (None, _padding(1, 37)):
            leaf = _leaf(_states(1, 37, channels, torch.bfloat16))
            short_convolution(leaf, weight, _one_document(1, 37), keep).sum().backward()
    assert _compiled_binaries() == warm, f"{label}: {_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = {name: p for p, name in zip(fn.params, fn.arg_names, strict=True)}
        assert not any(sizes[name].is_constexpr for name in ("tokens", "channels", "positions_stride")), (
            f"{fn.__name__} compiles per size"
        )
        assert sizes["tokens"].do_not_specialize and sizes["positions_stride"].do_not_specialize, (
            f"{fn.__name__} specializes on a length"
        )
        assert not sizes["channels"].do_not_specialize, f"{fn.__name__} reads rows without the width's divisibility"


def test_a_removed_warm_up_is_caught_by_the_count(model):
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    _clear_kernel_caches()
    _loss_and_grads(model, _batch(model), "1")
    assert _compiled_binaries() > 0


def test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step(model):
    _clear_kernel_caches()
    with knob("1"):
        finalize_loaded_model(model)
    warm = _compiled_binaries()
    assert warm > 0, "finalizing warmed no kernel"
    _loss_and_grads(model, _packed_batch(model), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after finalizing"


@gpu_test_main(exact_world_size=1, prefix="short_convolution_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(checks, f"upstream_bits[{dtype}]", lambda: test_one_document_rows_keep_upstreams_bits(dtype))
        record_check(checks, f"packed_bits[{dtype}]", lambda: test_packed_rows_keep_each_documents_bits(dtype))
        record_check(checks, f"packed_fp64[{dtype}]", lambda: test_packed_rows_match_fp64_no_worse_than_eager(dtype))
        record_check(checks, f"entry_rows[{dtype}]", lambda: test_the_entry_point_reads_each_rows_position_ids(dtype))
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_stay_eager)
    record_check(checks, "eager_refusals", test_calls_the_eager_path_refuses_raise_with_the_kernels_too)
    record_check(checks, "refused_calls", test_the_entry_point_refuses_a_trained_weight)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "off_layout", test_inputs_off_the_compiled_layout_run_as_their_copy)
    record_check(checks, "negative_positions", test_a_position_below_0_keeps_its_own_tap)
    for family_name in ("inkling2_text", "inkling2_loop_text"):
        model = _model(family_name, torch.float32)
        record_check(checks, f"model[{family_name}]", lambda: test_model_matches_eager(model, family_name))
        record_check(
            checks, f"lora[{family_name}]", lambda: test_lora_gradients_flow_through_the_kernels(model, family_name)
        )
        for reentrant in (True, False):
            record_check(
                checks,
                f"checkpointing[{family_name}, reentrant={reentrant}]",
                lambda: test_checkpointing_matches_the_plain_backward(model, reentrant),
            )
        record_check(checks, f"fsdp2[{family_name}]", lambda: test_fsdp2_matches_a_plain_run(model))
        bf16 = _model(family_name, torch.bfloat16)
        record_check(
            checks,
            f"no_compile_after_warm_up[{family_name}]",
            lambda: test_no_compile_after_the_warm_up(bf16, family_name),
        )
        record_check(
            checks, f"no_warm_up_compiles[{family_name}]", lambda: test_a_removed_warm_up_is_caught_by_the_count(bf16)
        )
        record_check(
            checks,
            f"finalizing_warms[{family_name}]",
            lambda: test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step(bf16),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
