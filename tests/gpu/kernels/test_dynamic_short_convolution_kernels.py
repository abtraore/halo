#!/usr/bin/env python
"""Inkling 2's dynamic short convolution kernels against upstream's module, forward and backward, at Inkling-2-Mini's
widths and off them, with 1 to 4 taps, in bf16, fp16 and fp32: upstream's bits for the output and the gradients of the
states, the per-token weights, the projection's input and the projection's weight on rows of one document, with no
padding mask, a mask of 0 and 1 and a fractional one, the family's eager packed path's bits on packed rows, an inf that
stays in its document, each document's bits alone on packed rows and on rows with their own position ids, a token's own
tap at a position below 0, the calls that stay eager and the calls both paths refuse, negative controls, repeated runs,
inputs off the compiled layout, the compile count after the warm-up, and both tiny Inkling 2 models with the kernels on
and off under LoRA, both checkpointing modes and FSDP2."""

import contextlib
import copy
import itertools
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
from halo.kernels.short_convolution import dynamic_short_convolution
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_short_convolutions
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_SHORT_CONVOLUTION_KERNELS"
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Batch, tokens, channels, heads: Inkling-2-Mini's key-value width in 8 heads of 128 channels, widths off the kernels'
# 128-channel block and off a multiple of 16, heads of 1 to 48 channels and one head of 200, token counts off the
# 32-token block, rows of 1 to 3 tokens, and 512 tokens, which Triton would specialize on as a multiple of 16. On 2
# tokens with 3 or 4 taps, and on 3 with 4, upstream's product lays the tokens innermost, so torch sums the taps along a
# strided dimension. Over a head of one channel upstream's backward sums nothing.
SHAPES = (
    (1, 1024, 1024, 8),
    (2, 77, 200, 5),
    (3, 37, 96, 2),
    (1, 1, 1024, 8),
    (1, 513, 1024, 8),
    (2, 512, 6, 2),
    (1, 2, 1024, 8),
    (2, 3, 1024, 8),
    (1, 37, 6, 6),
    (2, 77, 200, 1),
)
# Mini's hidden width, which the per-token weights are projected from.
INPUT_SIZE = 2304
# Packed documents in one row, some shorter than the taps; rows with their own position ids hold one document each.
PACKED = (1, 2, 3, 5, 200, 777, 4, 1000)
ROW_STARTS = (0, 7, 300)
# Torch sums each head's channels for the gradient of the per-token weights in an order it picks by the tensor's
# shape: on an RTX 5090, 67 of the 70,144 fp32 sums over a packed row of these documents differ in their last bits
# from the sums over its slices. Against each document alone that gradient holds within these floors, where taps
# across documents miss by 6.8e-2; the eager packed path, which sums the whole row as the kernels do, keeps its bits.
ORDER_FLOORS = {torch.float32: 1e-6, torch.float16: 1e-4, torch.bfloat16: 1e-4}
# The fp32 tiny models run the convolutions at fp32's precision in both modes, so the loss and gradients hold tight
# bounds: on packed rows the static convolutions' eager path subtracts the taps that cross a document start after
# summing them.
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
_LORA_RANK = 4
_KERNEL_FUNCTIONS = (kernels._dynamic_fwd_kernel, kernels._dynamic_bwd_kernel)
# A step of one token, odd counts and 512, which Triton specializes on where it may.
SEQUENCE_LENGTHS = (1, 37, 512, 513)


class _Subclass(torch.Tensor):
    """A tensor subclass in place of a DTensor, whose local shard the kernels would read as the whole tensor."""


class _Sharded(torch.nn.Parameter):
    """Stands in for a DTensor parameter, which this test cannot build without a sharded mesh."""


class _SubclassProjection(torch.nn.Linear):
    """A projection whose per-token weights come back as a tensor subclass."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x).as_subclass(_Subclass)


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
    channels: int,
    heads: int,
    static_dtype: torch.dtype,
    projection_dtype: torch.dtype,
    modeling=inkling2_loop_modeling,
    kernel_size: int = 4,
) -> torch.nn.Module:
    """A dynamic short convolution of ``channels`` in ``heads`` heads and ``kernel_size`` taps from ``modeling``, its
    static taps drawn, cast to ``static_dtype`` and frozen, and its projection drawn and cast to ``projection_dtype``."""
    prefix = "Inkling2Loop" if modeling is inkling2_loop_modeling else "Inkling2"
    convolution = getattr(modeling, f"{prefix}DynamicShortConvolution")
    module = convolution(channels, INPUT_SIZE, heads, kernel_size, layer_idx=0, conv_idx=0)
    generator = torch.Generator().manual_seed(channels + kernel_size)
    with torch.no_grad():
        module.static_weight.normal_(0.0, 0.5, generator=generator)
        module.weight_proj.weight.normal_(0.0, INPUT_SIZE**-0.5, generator=generator)
    module.static_weight = torch.nn.Parameter(
        module.static_weight.detach().to("cuda", static_dtype), requires_grad=False
    )
    module.weight_proj.to("cuda", projection_dtype)
    return module


def _projected(channels: int, heads: int, dtype: torch.dtype, kernel_size: int = 4) -> torch.nn.Module:
    """A convolution that reads its per-token weights as its input, so a call on part of a row sees the bits the whole
    row's projection gave that part: upstream's forward with an identity projection."""
    module = _convolution(channels, heads, dtype, dtype, kernel_size=kernel_size)
    module.weight_proj = torch.nn.Identity()
    return module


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


def _run(module, leaf, dynamic_leaf, positions, mode: str, conv_mask=None, grad=None, **kwargs) -> dict:
    """Output and gradients of one call on ``leaf`` and ``dynamic_leaf`` with the knob at ``mode``, ``positions`` set
    as the decoder layer sets them, and ``grad`` (by default a fixed cotangent) as the output's gradient: the states',
    the projection input's, and the projection weight's where it trains."""
    projection = getattr(module.weight_proj, "weight", None)
    if projection is not None:
        projection.grad = None
    module.document_positions = positions
    try:
        with knob(mode):
            out = module(leaf, dynamic_leaf, conv_mask=conv_mask, **kwargs)
    finally:
        module.document_positions = None
    out.backward(_cotangent(out.shape, out.dtype) if grad is None else grad)
    result = {"out": out.detach(), "dstates": leaf.grad, "dinput": dynamic_leaf.grad}
    if projection is not None and projection.requires_grad:
        result["dprojection"] = projection.grad
    return result


def _vjp(module, states, dynamic_input, positions, mode: str, conv_mask=None, grad=None) -> dict:
    """:func:`_run` on fresh copies of ``states`` and ``dynamic_input``. With the knob on the call must run the
    kernels, so a silent fallback cannot pass for them."""
    with mock.patch.object(family, "dynamic_short_convolution", wraps=dynamic_short_convolution) as kernel:
        result = _run(module, _leaf(states), _leaf(dynamic_input), positions, mode, conv_mask, grad)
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
    assert candidate.keys() == expected.keys(), f"{case}: {sorted(candidate.keys() ^ expected.keys())}"
    for name, value in expected.items():
        ours, theirs = (x.view(_BIT_VIEWS[x.dtype]) for x in (candidate[name], value))
        assert torch.equal(ours, theirs), f"{case}: {name} differs at {int((ours != theirs).sum())}"


def _starts(row_positions: torch.Tensor) -> list[int]:
    return sorted({0, *(row_positions == 0).nonzero().flatten().tolist()})


def _documents_alone(module, states, dynamic_weights, positions, conv_mask=None) -> dict:
    """Upstream's forward and backward on each document of each row alone, ``module`` reading ``dynamic_weights`` as
    its input (:func:`_projected`), under the slices of the cotangent :func:`_vjp` draws for the whole call."""
    grad = _cotangent(states.shape, states.dtype)
    positions = positions.expand(states.shape[:2])
    rows = []
    for row in range(states.shape[0]):
        bounds = [*_starts(positions[row]), states.shape[1]]
        pieces = []
        for start, end in zip(bounds, bounds[1:], strict=False):
            piece = (slice(row, row + 1), slice(start, end))
            mask = None if conv_mask is None else conv_mask[piece]
            pieces.append(
                _vjp(
                    module,
                    states[piece],
                    dynamic_weights[piece],
                    _one_document(1, end - start),
                    "0",
                    mask,
                    grad[piece],
                )
            )
        rows.append({name: torch.cat([piece[name] for piece in pieces], dim=1) for name in pieces[0]})
    return {name: torch.cat([row[name] for row in rows]) for name in rows[0]}


def _assert_documents_alone(candidate: dict, alone: dict, case: str, dtype: torch.dtype) -> None:
    """The output and the states' gradient bit for bit with each document alone, and the per-token weights' gradient
    within its floor in ``ORDER_FLOORS``."""
    _assert_same_bits(
        {name: candidate[name] for name in ("out", "dstates")},
        {name: alone[name] for name in ("out", "dstates")},
        case,
    )
    error = fro_rel_err(candidate["dinput"], alone["dinput"])
    assert error <= ORDER_FLOORS[dtype], f"{case}: dinput {error:.2e} > {ORDER_FLOORS[dtype]:.2e}"


def _dynamic_weights(batch: int, tokens: int, heads: int, dtype: torch.dtype, kernel_size: int = 4) -> torch.Tensor:
    return 0.5 * _states(batch, tokens, heads * kernel_size, dtype)


def test_one_document_rows_keep_upstreams_bits(dtype: torch.dtype) -> None:
    """Where a row holds one document the knob off runs upstream's forward, which sums each token's taps in the order
    of its torch operations and each head's gradient of the per-token weights in torch's own sum, as the kernels do:
    both modeling modules' classes, 1 to 4 taps, no padding mask, a mask of 0 and 1 and a fractional one, the static
    taps and the projection each in the states' dtype and in fp32, and rows that start a document or continue one from
    position 7, whose taps still stop at the row's first token. An identity projection hands the kernels the per-token
    weights as a leaf, so the sign of a zero in their gradient counts, which a projection's matmul would lose."""
    for index, (batch, tokens, channels, heads) in enumerate(SHAPES):
        modeling = (inkling2_modeling, inkling2_loop_modeling)[index % 2]
        states = _states(batch, tokens, channels, dtype)
        masks = (None, _padding(batch, tokens), _padding(batch, tokens, fractional=True))
        for kernel_size in (1, 2, 3, 4):
            calls = [
                (
                    _convolution(channels, heads, static_dtype, projection_dtype, modeling, kernel_size),
                    _states(batch, tokens, INPUT_SIZE, projection_dtype),
                    f"static {static_dtype}, projection {projection_dtype}",
                )
                for static_dtype, projection_dtype in itertools.product({dtype, torch.float32}, repeat=2)
            ]
            identity = _projected(channels, heads, dtype, kernel_size)
            calls.append((identity, _dynamic_weights(batch, tokens, heads, dtype, kernel_size), "identity projection"))
            for (module, dynamic_input, label), start, conv_mask in itertools.product(calls, (0, 7), masks):
                positions = _one_document(batch, tokens) + start
                case = (
                    f"{batch}x{tokens}x{channels} in {heads} heads, {kernel_size} taps, {dtype}, {label}, from "
                    f"position {start}, mask {getattr(conv_mask, 'dtype', None)}"
                )
                eager = _vjp(module, states, dynamic_input, positions, "0", conv_mask)
                _assert_same_bits(_vjp(module, states, dynamic_input, positions, "1", conv_mask), eager, case)


def test_packed_rows_keep_the_eager_packed_bits(dtype: torch.dtype) -> None:
    """On a packed row the family's eager path reads +0 where a tap would reach into the previous document and sums as
    upstream does, which is the kernels' arithmetic, a padding mask included: through Mini's projection, and with the
    per-token weights as a leaf over heads of one channel, where the sign of each zero in their gradient counts. A row
    of 3 tokens in documents of 1 and 2, fewer than the 4 taps, gives the eager path's windows another layout. The
    premise checks that the documents convolve differently as one."""
    module = _convolution(1024, 8, dtype, dtype)
    one_channel_heads = _projected(6, 6, dtype)
    for lengths in (PACKED, (1, 2)):
        tokens, positions = sum(lengths), _packed(lengths)
        calls = (
            (module, _states(1, tokens, 1024, dtype), _states(1, tokens, INPUT_SIZE, dtype)),
            (one_channel_heads, _states(1, tokens, 6, dtype), _dynamic_weights(1, tokens, 6, dtype)),
        )
        for (call, states, call_input), conv_mask in itertools.product(calls, (None, _padding(1, tokens))):
            case = f"documents {lengths}, {states.shape[-1]} channels, {dtype}, mask {conv_mask is not None}"
            eager = _vjp(call, states, call_input, positions, "0", conv_mask)
            _assert_same_bits(_vjp(call, states, call_input, positions, "1", conv_mask), eager, case)
    states, dynamic_input = _states(1, sum(PACKED), 1024, dtype), _states(1, sum(PACKED), INPUT_SIZE, dtype)
    whole = _vjp(module, states, dynamic_input, _one_document(1, sum(PACKED)), "1")
    assert not torch.equal(whole["out"], _vjp(module, states, dynamic_input, _packed(PACKED), "1")["out"]), "premise"


def test_a_non_finite_state_stays_in_its_document(dtype: torch.dtype) -> None:
    """Infinite states at the end of a packed document reach no tap of the next document, on the kernels and on the
    eager packed path alike, as upstream convolves each document alone: the next document's output and gradients stay
    finite and keep the same bits on both paths."""
    lengths = (40, 60)
    module = _projected(1024, 8, dtype)
    states = _states(1, sum(lengths), 1024, dtype)
    states[0, lengths[0] - 3 : lengths[0]] = float("inf")
    weights = _dynamic_weights(1, sum(lengths), 8, dtype)
    after = {
        mode: {
            name: value[:, lengths[0] :]
            for name, value in _vjp(module, states, weights, _packed(lengths), mode).items()
        }
        for mode in ("0", "1")
    }
    for mode, result in after.items():
        assert all(value.isfinite().all() for value in result.values()), (
            f"knob {mode}: an inf crossed a document start"
        )
    _assert_same_bits(after["1"], after["0"], f"the document after infinite states, {dtype}")


def test_packed_rows_keep_each_documents_bits(dtype: torch.dtype) -> None:
    """With the per-token weights fixed, a packed row convolves each document as upstream's forward convolves it alone,
    a padding mask included, and rows with their own position ids convolve as upstream convolves each row, their taps
    stopping at the row's first token whatever its position (:func:`_assert_documents_alone`). The projection drops
    out because cuBLAS may sum a part of a row in another order than the whole row."""
    module = _projected(1024, 8, dtype)
    states = _states(1, sum(PACKED), 1024, dtype)
    weights = _dynamic_weights(1, sum(PACKED), 8, dtype)
    positions = _packed(PACKED)
    for conv_mask in (None, _padding(1, sum(PACKED))):
        alone = _documents_alone(module, states, weights, positions, conv_mask)
        _assert_documents_alone(_vjp(module, states, weights, positions, "1", conv_mask), alone, "packed", dtype)
    module = _projected(2304, 8, dtype)
    tokens = 516
    states = _states(len(ROW_STARTS), tokens, 2304, dtype)
    weights = _dynamic_weights(len(ROW_STARTS), tokens, 8, dtype)
    positions = torch.cat([_one_document(1, tokens) + start for start in ROW_STARTS])
    alone = _documents_alone(module, states, weights, positions)
    _assert_documents_alone(_vjp(module, states, weights, positions, "1"), alone, "rows", dtype)


def test_calls_the_kernels_cannot_serve_stay_eager():
    """Each such call runs upstream's forward, or the family's eager packed path, bit for bit as with the knob off, and
    the states, the projection's input and a trained static weight get their gradient."""
    channels, heads, tokens = 200, 5, 77
    module = _convolution(channels, heads, torch.bfloat16, torch.bfloat16)
    states, positions = _states(2, tokens, channels, torch.bfloat16), _one_document(2, tokens)
    dynamic_input = _states(2, tokens, INPUT_SIZE, torch.bfloat16)
    trained = copy.deepcopy(module)
    trained.static_weight.requires_grad_(True)
    sharded = copy.deepcopy(module)
    sharded.static_weight = _Sharded(sharded.static_weight.detach(), requires_grad=False)
    subclass_weights = copy.deepcopy(module)
    subclass_weights.weight_proj = _SubclassProjection(INPUT_SIZE, heads * 4, bias=False, device="cuda")
    subclass_weights.weight_proj.to(torch.bfloat16).load_state_dict(module.weight_proj.state_dict())
    fp64_projection = _convolution(channels, heads, torch.bfloat16, torch.float64)
    five_taps = _convolution(channels, heads, torch.bfloat16, torch.bfloat16, kernel_size=5)
    seq_idx = torch.zeros(2, tokens, dtype=torch.int32, device="cuda")
    cases = {
        "fp64 states": (module, states.double(), dynamic_input, positions, {}),
        "states that are a tensor subclass": (module, states.as_subclass(_Subclass), dynamic_input, positions, {}),
        "a trained static weight": (trained, states, dynamic_input, positions, {}),
        "a static weight that is a tensor subclass": (sharded, states, dynamic_input, positions, {}),
        "per-token weights that are a tensor subclass": (subclass_weights, states, dynamic_input, positions, {}),
        "fp64 per-token weights": (fp64_projection, states, dynamic_input.double(), positions, {}),
        "5 taps": (five_taps, states, dynamic_input, positions, {}),
        "seq_idx": (module, states, dynamic_input, positions, {"seq_idx": seq_idx}),
        "no position ids": (module, states, dynamic_input, None, {}),
        "position ids of other tokens": (module, states, dynamic_input, _one_document(1, tokens + 1), {}),
        "position ids of more rows than the states": (
            module, states[:1], dynamic_input[:1], positions.expand(2, -1), {},
        ),
        "a trained static weight on a packed row": (trained, states[:1], dynamic_input[:1], _packed((30, 47)), {}),
        "position ids on the host": (module, states, dynamic_input, positions.cpu(), {}),
    }  # fmt: skip
    for label, (candidate, candidate_states, candidate_input, candidate_positions, kwargs) in cases.items():
        expected = _run(candidate, _leaf(candidate_states), _leaf(candidate_input), candidate_positions, "0", **kwargs)
        leaf, dynamic_leaf = _leaf(candidate_states), _leaf(candidate_input)
        with mock.patch.object(family, "dynamic_short_convolution", wraps=dynamic_short_convolution) as kernel:
            got = _run(candidate, leaf, dynamic_leaf, candidate_positions, "1", **kwargs)
        assert kernel.call_count == 0, f"{label}: the kernels ran"
        _assert_same_bits(got, expected, label)
        assert leaf.grad is not None and dynamic_leaf.grad is not None, f"{label}: no states or input gradient"
    assert trained.static_weight.grad is not None, "a trained static weight got no gradient"


def test_calls_the_eager_path_refuses_raise_with_the_kernels_too():
    """Position ids that restart inside one of several rows, one restarting row shared by several, heads that do not
    split the channels, per-token weights for other tokens, and a padding mask of more rows than the states, which
    upstream's dynamic forward cannot broadcast, raise the same error with the knob on as with it off, so the kernels
    never run a call the eager path refuses."""
    module = _convolution(1024, 8, torch.bfloat16, torch.bfloat16)
    uneven = _convolution(100, 3, torch.bfloat16, torch.bfloat16)
    packings = "packed documents run as one [1, N] row"
    two_rows = {"conv_mask": _padding(2, 37)}
    cases = {
        "a restart inside one of two rows": (
            module, 2, 8, 8, torch.cat([_packed((3, 5)), _one_document(1, 8)]), {}, ValueError, packings,
        ),
        "one restarting row shared by two": (module, 2, 8, 8, _packed((3, 5)), {}, ValueError, packings),
        "3 heads over 100 channels": (uneven, 1, 37, 37, _one_document(1, 37), {}, RuntimeError, "invalid for input"),
        "per-token weights for one more token": (module, 1, 37, 38, _one_document(1, 37), {}, RuntimeError, "invalid"),
        "a padding mask of two rows over one": (module, 1, 37, 37, _one_document(1, 37), two_rows, RuntimeError, "match"),
    }  # fmt: skip
    for case, (candidate, batch, tokens, input_tokens, positions, kwargs, error_type, message) in cases.items():
        channels = candidate.static_weight.shape[1]
        states = _states(batch, tokens, channels, torch.bfloat16)
        dynamic_input = _states(batch, input_tokens, INPUT_SIZE, torch.bfloat16)
        for mode in ("0", "1"):
            with mock.patch.object(family, "dynamic_short_convolution", wraps=dynamic_short_convolution) as kernel:
                try:
                    _run(candidate, _leaf(states), _leaf(dynamic_input), positions, mode, **kwargs)
                except error_type as error:
                    assert message in str(error), f"{case}, knob {mode}: {error}"
                else:
                    raise AssertionError(f"{case}, knob {mode}: the call ran")
            assert kernel.call_count == 0, f"{case}, knob {mode}: the kernels ran"


def _entry_vjp(leaf, dynamic_leaf, static_weight, positions, keep=None, grad=None) -> dict:
    """The entry point's output and the gradients of the states and the per-token weights, with ``grad`` (by default a
    fixed cotangent) as the output's gradient."""
    out = dynamic_short_convolution(leaf, dynamic_leaf, static_weight, positions, keep)
    out.backward(_cotangent(out.shape, out.dtype) if grad is None else grad)
    return {"out": out.detach(), "dstates": leaf.grad, "dinput": dynamic_leaf.grad}


def test_the_entry_point_reads_each_rows_position_ids(dtype: torch.dtype) -> None:
    """Called directly, the kernels read each row's own position ids, which may restart anywhere: each document of
    each row convolves as upstream's forward convolves it alone. The family refuses such rows, so only the entry point
    takes them."""
    module = _projected(1024, 8, dtype)
    states, weights = _states(3, 300, 1024, dtype), _dynamic_weights(3, 300, 8, dtype)
    positions = torch.cat([_packed(lengths) for lengths in ((5, 100, 195), (1, 2, 297), (300,))])
    got = _entry_vjp(_leaf(states), _leaf(weights), module.static_weight, positions)
    _assert_documents_alone(got, _documents_alone(module, states, weights, positions), "rows", dtype)


def test_the_entry_point_refuses_what_it_cannot_convolve():
    """A trained static weight, 5 taps, a static weight of other channels, heads that do not split the channels, and
    per-token weights of another shape raise before any launch."""
    states, positions = _states(1, 77, 200, torch.bfloat16), _one_document(1, 77)
    static = torch.randn(4, 200, device="cuda", dtype=torch.bfloat16)
    cases = {
        "a trained static weight": (static.clone().requires_grad_(), _dynamic_weights(1, 77, 5, torch.bfloat16)),
        "5 taps": (torch.randn_like(static[:1]).expand(5, -1), _dynamic_weights(1, 77, 5, torch.bfloat16, 5)),
        "a static weight of other channels": (static[:, :100], _dynamic_weights(1, 77, 5, torch.bfloat16)),
        "3 heads over 200 channels": (static, _dynamic_weights(1, 77, 3, torch.bfloat16)),
        "per-token weights of other tokens": (static, _dynamic_weights(1, 78, 5, torch.bfloat16)),
    }
    for case, (static_weight, dynamic_weights) in cases.items():
        try:
            dynamic_short_convolution(states, dynamic_weights, static_weight, positions)
        except ValueError:
            continue
        raise AssertionError(f"{case}: the entry point ran")


def test_negative_controls_fail_the_comparisons():
    """Taps across documents and taps in reverse order fail the comparison with each document alone, a lost backward
    fails it on both gradients, and each head's gradient of the per-token weights summed over its channels in reverse
    fails the bit comparison with the eager packed path."""
    dtype = torch.float32
    module = _projected(1024, 8, dtype)
    states, weights, positions = (
        _states(1, 1024, 1024, dtype),
        _dynamic_weights(1, 1024, 8, dtype),
        _packed((4,) * 256),
    )
    alone = _documents_alone(module, states, weights, positions)
    eager = _vjp(module, states, weights, positions, "0")
    served = _vjp(module, states, weights, positions, "1")
    _assert_documents_alone(served, alone, "premise: the kernels keep each document's bits", dtype)
    _assert_same_bits(served, eager, "premise: the kernels keep the eager packed bits")

    def one_document(states, dynamic_weights, static_weight, positions, keep=None):
        single = _one_document(1, states.shape[1])
        return dynamic_short_convolution(states, dynamic_weights, static_weight, single, keep)

    with mock.patch.object(family, "dynamic_short_convolution", one_document):
        crossed = _run(module, _leaf(states), _leaf(weights), positions, "1")
    assert not torch.equal(crossed["out"], alone["out"]), "taps across documents kept the documents' bits"
    error = fro_rel_err(crossed["dinput"], alone["dinput"])
    assert error > ORDER_FLOORS[dtype], f"taps across documents kept the per-token weights' gradient at {error:.2e}"

    def reversed_taps(states, dynamic_weights, static_weight, positions, keep=None):
        flipped = dynamic_weights.unflatten(-1, (8, -1)).flip(-1).flatten(-2)
        return dynamic_short_convolution(states, flipped, static_weight.flip(0), positions, keep)

    with mock.patch.object(family, "dynamic_short_convolution", reversed_taps):
        reversed_out = _run(module, _leaf(states), _leaf(weights), positions, "1")["out"]
    assert not torch.equal(reversed_out, alone["out"]), "taps in reverse order kept the documents' bits"

    def lost_gradient(ctx, grad_out):
        states, dynamic_weights, *_ = ctx.saved_tensors
        return torch.zeros_like(states), torch.zeros_like(dynamic_weights), None, None, None, None

    with mock.patch.object(kernels._DynamicShortConvolution, "backward", lost_gradient):
        lost = _run(module, _leaf(states), _leaf(weights), positions, "1")
    assert not torch.equal(lost["dstates"], alone["dstates"]), "a lost backward kept the states' gradient"
    assert fro_rel_err(lost["dinput"], alone["dinput"]) > ORDER_FLOORS[dtype], "a lost backward kept the weights'"

    real_sum = torch.Tensor.sum

    def reversed_sum(self, *args, **kwargs):
        if self.dim() == 5 and args == (3,) and kwargs == {"keepdim": True}:
            return real_sum(self.flip(3), 3, keepdim=True)
        return real_sum(self, *args, **kwargs)

    with mock.patch.object(torch.Tensor, "sum", reversed_sum):
        flipped = _run(module, _leaf(states), _leaf(weights), positions, "1")
    assert torch.equal(flipped["dstates"], eager["dstates"]), "premise: the reversed sum changes only the weights'"
    assert not torch.equal(flipped["dinput"], eager["dinput"]), "a reversed head sum kept the eager packed bits"


def test_runs_repeat_bitwise():
    module = _convolution(1024, 8, torch.bfloat16, torch.bfloat16)
    states, dynamic_input = _states(1, 300, 1024, torch.bfloat16), _states(1, 300, INPUT_SIZE, torch.bfloat16)
    positions = _packed((100, 3, 197))
    first, second = (_vjp(module, states, dynamic_input, positions, "1", _padding(1, 300)) for _ in range(2))
    _assert_same_bits(second, first, "repeat")


def _off_layout(base: torch.Tensor, layout: str) -> torch.Tensor:
    """A leaf holding ``base``'s values where the kernels cannot read it in place: starting off a 16-byte boundary,
    with its last dimension two elements apart, or stored last dimension before tokens."""
    if layout == "misaligned":
        leaf = base.new_zeros(base.numel() + 1)[1:].view(base.shape)
    elif layout == "strided":
        leaf = base.new_zeros(*base.shape[:-1], 2 * base.shape[-1])[..., ::2]
    else:
        leaf = base.new_zeros(base.shape[0], base.shape[2], base.shape[1]).transpose(1, 2)
    leaf.copy_(base)
    return leaf.detach().requires_grad_()


def _shifted(x: torch.Tensor) -> torch.Tensor:
    """A contiguous copy of ``x`` that starts one element past a 16-byte boundary."""
    shifted = x.new_zeros(x.numel() + 1)[1:].view(x.shape).copy_(x)
    assert shifted.data_ptr() % 16, "premise: the copy starts off 16 bytes"
    return shifted


def test_inputs_off_the_compiled_layout_run_as_their_copy():
    """Called directly, the kernels run each operand off the warm-up's layout as a contiguous, aligned copy: through
    the variant the aligned call compiled, to the same bits, with the gradients reaching the states and the per-token
    weights. So does a gradient stored channels before tokens."""
    static = _convolution(1024, 8, torch.bfloat16, torch.bfloat16).static_weight
    states, weights = _states(1, 300, 1024, torch.bfloat16), _dynamic_weights(1, 300, 8, torch.bfloat16)
    positions, keep = _packed((120, 180)), _padding(1, 300).float()
    expected = _entry_vjp(_leaf(states), _leaf(weights), static, positions, keep)
    cases = {
        "states off 16 bytes": (_off_layout(states, "misaligned"), _leaf(weights), static, positions, keep),
        "states with their channels two apart": (_off_layout(states, "strided"), _leaf(weights), static, positions, keep),
        "states stored channels first": (_off_layout(states, "channels first"), _leaf(weights), static, positions, keep),
        "per-token weights off 16 bytes": (_leaf(states), _off_layout(weights, "misaligned"), static, positions, keep),
        "per-token weights two apart": (_leaf(states), _off_layout(weights, "strided"), static, positions, keep),
        "per-token weights stored taps first": (
            _leaf(states), _off_layout(weights, "taps first"), static, positions, keep,
        ),
        "a static weight off 16 bytes": (_leaf(states), _leaf(weights), _shifted(static), positions, keep),
        "position ids off 16 bytes": (_leaf(states), _leaf(weights), static, _shifted(positions), keep),
        "an fp32 padding mask off 16 bytes": (_leaf(states), _leaf(weights), static, positions, _shifted(keep)),
    }  # fmt: skip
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
    got = _entry_vjp(_leaf(states), _leaf(weights), static, positions, keep, grad=transposed)
    assert _compiled_binaries() == compiled, "the transposed gradient compiled its own variant"
    _assert_same_bits(got, expected, "the transposed gradient")


def test_a_position_below_0_keeps_its_own_tap():
    """A token whose position id is below 0 keeps its own tap and reads no earlier token, as at position 0, on the
    kernels and on the family's eager packed path alike, which zero only the taps that reach back."""
    module = _convolution(1024, 8, torch.bfloat16, torch.bfloat16)
    states, weights = _states(1, 300, 1024, torch.bfloat16), _dynamic_weights(1, 300, 8, torch.bfloat16)
    below = _packed((120, 180))
    below[0, 120:123] = -1
    static = module.static_weight
    expected = _entry_vjp(_leaf(states), _leaf(weights), static, below.clamp(min=0))
    _assert_same_bits(_entry_vjp(_leaf(states), _leaf(weights), static, below), expected, "position ids below 0")
    dynamic_input = _states(1, 300, INPUT_SIZE, torch.bfloat16)
    eager = _vjp(module, states, dynamic_input, below, "0")
    _assert_same_bits(
        _vjp(module, states, dynamic_input, below, "1"), eager, "position ids below 0, eager packed path"
    )


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _dynamic_convolutions(model) -> list[torch.nn.Module]:
    return [module for module in model.modules() if isinstance(module, family._DYNAMIC_SHORT_CONVOLUTIONS)]


def _model(family_name: str, dtype: torch.dtype) -> torch.nn.Module:
    """A tiny model whose short convolutions' static taps are frozen, as LoRA leaves them."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name])
    convolutions = _dynamic_convolutions(model)
    assert convolutions, "premise: the model has dynamic short convolutions"
    for convolution in convolutions:
        convolution.static_weight.requires_grad_(False)
    for convolution in model.modules():
        if isinstance(convolution, family._SHORT_CONVOLUTIONS):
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
    """Loss and gradients of one step. With the knob on, every dynamic convolution call must have run the kernels (a
    decoder layer's again in its checkpoint's recompute), so a silent fallback cannot make the modes agree."""
    model.zero_grad(set_to_none=True)
    calls = []
    handles = [module.register_forward_pre_hook(lambda *_: calls.append(1)) for module in _dynamic_convolutions(model)]
    try:
        with (
            knob(mode),
            mock.patch.object(family, "dynamic_short_convolution", wraps=dynamic_short_convolution) as kernel,
        ):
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
    _, grads = _loss_and_grads(peft_model, _packed_batch(peft_model), "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and any(g.abs().sum() > 0 for g in adapters.values()), "no adapter gradient"
    assert not any(n.endswith("static_weight") for n in grads), "a frozen convolution got a gradient"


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
    weights = [module.static_weight for module in _dynamic_convolutions(sharded)]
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
    for channels, heads in ((1024, 8), (200, 5)):
        static = torch.randn(4, channels, device="cuda", dtype=torch.bfloat16)
        for keep in (None, _padding(1, 37)):
            leaf = _leaf(_states(1, 37, channels, torch.bfloat16))
            dynamic_leaf = _leaf(_dynamic_weights(1, 37, heads, torch.bfloat16))
            dynamic_short_convolution(leaf, dynamic_leaf, static, _one_document(1, 37), keep).sum().backward()
    assert _compiled_binaries() == warm, f"{label}: {_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = {name: p for p, name in zip(fn.params, fn.arg_names, strict=True)}
        lengths = ("tokens", "head_channels", "positions_stride")
        assert not any(sizes[name].is_constexpr for name in (*lengths, "channels")), f"{fn.__name__} compiles per size"
        assert all(sizes[name].do_not_specialize for name in lengths), f"{fn.__name__} specializes on a length"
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


@gpu_test_main(exact_world_size=1, prefix="dynamic_short_convolution_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(checks, f"upstream_bits[{dtype}]", lambda: test_one_document_rows_keep_upstreams_bits(dtype))
        record_check(checks, f"eager_packed[{dtype}]", lambda: test_packed_rows_keep_the_eager_packed_bits(dtype))
        record_check(checks, f"packed_bits[{dtype}]", lambda: test_packed_rows_keep_each_documents_bits(dtype))
        record_check(checks, f"non_finite[{dtype}]", lambda: test_a_non_finite_state_stays_in_its_document(dtype))
        record_check(checks, f"entry_rows[{dtype}]", lambda: test_the_entry_point_reads_each_rows_position_ids(dtype))
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_stay_eager)
    record_check(checks, "eager_refusals", test_calls_the_eager_path_refuses_raise_with_the_kernels_too)
    record_check(checks, "refused_calls", test_the_entry_point_refuses_what_it_cannot_convolve)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparisons)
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
