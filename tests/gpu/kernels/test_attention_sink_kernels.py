#!/usr/bin/env python
"""Inkling 2's attention sink kernels against the sinks in fp64 and in torch operations, forward and backward, at
Inkling-2-Mini's and Inkling-2-Small's shapes and off them, in bf16, fp16 and fp32: bit for bit where nothing sums over
the head width, the padding queries' gradient, the calls that stay in torch operations, the entry point's refusals,
negative controls, repeated runs, inputs off the compiled layout, the compile count after the attention's warm-up and
one attention call at Mini's shape with the kernels on and off."""

import contextlib
import os
from unittest import mock

import torch

from halo.kernels import attention_sinks as kernels
from halo.kernels.attention_sinks import apply_sinks, apply_sinks_eager
from halo.models.attention import inkling2_relative_flex as attention
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KNOB = "HALO_ATTENTION_SINK_KERNELS"
# A kernel output or gradient holds under the floor of its own dtype (the normalizer's gradient is fp32 at every run
# dtype) or ``EAGER_ERROR_RATIO`` times what the torch operations lose against fp64, whichever is larger.
FLOORS = {torch.float32: 5e-6, torch.float16: 1e-3, torch.bfloat16: 4e-3}
EAGER_ERROR_RATIO = 1.5
# The normalizer's gradient sums over the head width in another order than the torch operations', and in fp32 runs Triton
# fuses each product into that sum where torch rounds it first.
WIDTH_SUM_BOUND = 1e-5
# One fp32 bit pattern at a random offset in each run of this many: 2^24 logits of every exponent and both signs, with
# NaNs, the infinities and both zeros.
LOGIT_BITS_STRIDE = 256
# What a wrongly computed share or gradient must miss the same bound by.
CONTROL_MARGIN = 10.0
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Batch, heads, queries, queries with the padding FlexAttention's calls add under 129, head width.
CASES = {
    "mini": (1, 24, 300, 300, 128),
    "small": (1, 48, 200, 200, 128),
    "padded": (1, 24, 50, 129, 128),
    "two rows": (2, 4, 160, 160, 128),
    "width 96": (1, 3, 70, 70, 96),
    "width 5, padded": (2, 2, 33, 129, 5),
}
LAYOUTS = ("layers", "contiguous")
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)
# Triton specializes an integer argument on divisibility by 16, so 512 tokens are in beside the odd counts.
SEQUENCE_LENGTHS = (1, 37, 512, 513)
_SIZES = ("rows", "length", "padded", "heads")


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


def _inputs(case: str, dtype: torch.dtype, layout: str = "layers", seed: int = 0) -> dict:
    """One FlexAttention call's output and normalizer and its sink logits: the normalizer about the logits' scale,
    every tenth query with no key in reach (lse -inf), the logits laid out ``[batch, tokens, heads]`` and transposed,
    as the layers pass them, or contiguous."""
    batch, heads, length, padded, width = CASES[case]
    generator = torch.Generator(device=DEV).manual_seed(seed)
    out = torch.randn(batch, heads, padded, width, device=DEV, generator=generator).to(dtype)
    lse = torch.randn(batch, heads, padded, device=DEV, generator=generator) * 2 + 1
    lse[..., :length:10] = float("-inf")
    if layout == "layers":
        sinks = (2 * torch.randn(batch, length, heads, device=DEV, generator=generator)).to(dtype)
        sinks = sinks.transpose(1, 2).unsqueeze(-1)
    else:
        sinks = (2 * torch.randn(batch, heads, length, 1, device=DEV, generator=generator)).to(dtype)
    return {"out": out, "lse": lse, "sinks": sinks, "length": length}


def _cotangent(inputs: dict, seed: int = 1) -> torch.Tensor:
    batch, heads, _, width = inputs["out"].shape
    generator = torch.Generator(device=DEV).manual_seed(seed)
    shape = (batch, inputs["length"], heads, width)
    return torch.randn(*shape, device=DEV, generator=generator).to(inputs["out"].dtype)


def _leaf(tensor: torch.Tensor) -> torch.Tensor:
    """A leaf holding ``tensor`` in its layout."""
    return tensor.detach().clone().requires_grad_()


def _vjp(fn, inputs: dict, cotangent: torch.Tensor, leaves: dict | None = None) -> dict:
    leaves = leaves or {name: _leaf(inputs[name]) for name in ("out", "lse", "sinks")}
    y = fn(leaves["out"], leaves["lse"], leaves["sinks"], inputs["length"])
    y.backward(cotangent)
    return {"y": y.detach(), **{f"d{name}": leaf.grad for name, leaf in leaves.items()}}


def _sinks_fp64(out, lse, sinks, length):
    share = torch.sigmoid(lse[:, :, :length] - sinks.squeeze(-1))
    return (out[:, :, :length] * share.unsqueeze(-1)).transpose(1, 2)


def _reference(inputs: dict, cotangent: torch.Tensor) -> dict:
    fp64 = {name: value.double() if torch.is_tensor(value) else value for name, value in inputs.items()}
    return _vjp(_sinks_fp64, fp64, cotangent.double())


def _errors(candidate: dict, reference: dict) -> dict[str, float]:
    return {name: fro_rel_err(candidate[name], ref) for name, ref in reference.items()}


def _bound(dtype: torch.dtype, eager_error: float) -> float:
    return max(FLOORS[dtype], EAGER_ERROR_RATIO * eager_error)


def test_kernels_match_fp64_no_worse_than_torch(dtype: torch.dtype) -> None:
    for case in CASES:
        for layout in LAYOUTS:
            inputs = _inputs(case, dtype, layout)
            cotangent = _cotangent(inputs)
            reference = _reference(inputs, cotangent)
            eager = _errors(_vjp(apply_sinks_eager, inputs, cotangent), reference)
            fused = _vjp(apply_sinks, inputs, cotangent)
            for name, error in _errors(fused, reference).items():
                bound = _bound(fused[name].dtype, eager[name])
                assert error <= bound, f"{case}, {layout}, {dtype}: {name} {error:.2e} > {bound:.2e}"


def test_the_output_and_its_gradient_match_torch_bit_for_bit(dtype: torch.dtype) -> None:
    """Both take the share in the operations of torch's sigmoid and the product in fp32, rounded once. The normalizer's
    and the sink logits' gradients differ in their sum over the head width: its order, and in fp32 its fused products."""
    for case in CASES:
        for layout in LAYOUTS:
            inputs = _inputs(case, dtype, layout)
            cotangent = _cotangent(inputs)
            fused, eager = (_vjp(fn, inputs, cotangent) for fn in (apply_sinks, apply_sinks_eager))
            for name in ("y", "dout"):
                assert torch.equal(fused[name], eager[name]), f"{case}, {layout}, {dtype}: {name}"
            assert fused["y"].is_contiguous(), "the output projection reads a contiguous [batch, tokens, heads, width]"


def test_the_normalizer_gradient_differs_from_torch_in_the_width_sum_alone(dtype: torch.dtype) -> None:
    for case in CASES:
        for layout in LAYOUTS:
            inputs = _inputs(case, dtype, layout)
            cotangent = _cotangent(inputs)
            fused, eager = (_vjp(fn, inputs, cotangent) for fn in (apply_sinks, apply_sinks_eager))
            error = fro_rel_err(fused["dlse"], eager["dlse"])
            assert error <= WIDTH_SUM_BOUND, f"{case}, {layout}, {dtype}: dlse {error:.2e} from the torch operations'"


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise equality that takes NaN as NaN's and -0 as +0's."""
    return (a == b) | (a.isnan() & b.isnan())


def test_width_one_matches_torch_bit_for_bit_over_the_fp32_logits(dtype: torch.dtype) -> None:
    """At width 1 nothing sums over the head width, so the output and all three gradients take the torch operations'
    bits, the sigmoid's derivative in its order ``(g * (1 - s)) * s`` included, at 2^24 logits ``lse - sink``."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    patterns = torch.arange(0, 2**32, LOGIT_BITS_STRIDE, dtype=torch.int64, device=DEV)
    offsets = torch.randint(0, LOGIT_BITS_STRIDE, patterns.shape, device=DEV, generator=generator)
    # The run's first pattern alone holds an infinity or a zero; an offset would turn it into a NaN or a subnormal.
    kept = (patterns & 0x7FFFFFFF == 0x7F800000) | (patterns & 0x7FFFFFFF == 0)
    patterns = patterns + torch.where(kept, 0, offsets)
    lse = torch.where(patterns >= 2**31, patterns - 2**32, patterns).to(torch.int32).view(torch.float32)
    rows = lse.numel()
    inputs = {
        "out": torch.randn(1, 1, rows, 1, device=DEV, generator=generator).to(dtype),
        "lse": lse.view(1, 1, rows),
        "sinks": torch.zeros(1, 1, rows, 1, device=DEV, dtype=dtype),
        "length": rows,
    }
    cotangent = torch.randn(1, rows, 1, 1, device=DEV, generator=generator).to(dtype)
    fused, eager = (_vjp(fn, inputs, cotangent) for fn in (apply_sinks, apply_sinks_eager))
    for name, value in fused.items():
        differs = ~_same_bits(value, eager[name]).flatten()
        if differs.any():
            first = lse[differs.nonzero()[0]].item()
            raise AssertionError(f"{dtype}: {name} differs at {differs.sum().item()} logits, the first {first!r}")


def _free_blocks_holding_nan(*tensors: torch.Tensor) -> None:
    """Free one block of each tensor's size holding NaN, which the caching allocator hands to the next allocation of
    that size: memory a kernel leaves unwritten then reads as NaN, not as the zeros fresh memory often holds."""
    for tensor in tensors:
        torch.empty_like(tensor).fill_(float("nan"))


def test_padding_queries_take_no_gradient() -> None:
    inputs = _inputs("padded", torch.bfloat16)
    leaves = {name: _leaf(inputs[name]) for name in ("out", "lse", "sinks")}
    y = apply_sinks(leaves["out"], leaves["lse"], leaves["sinks"], inputs["length"])
    cotangent = _cotangent(inputs)
    _free_blocks_holding_nan(leaves["out"], leaves["lse"])
    y.backward(cotangent)
    length = inputs["length"]
    assert not leaves["out"].grad[:, :, length:].any(), "a padding query's output took a gradient"
    assert not leaves["lse"].grad[:, :, length:].any(), "a padding query's normalizer took a gradient"


def test_calls_the_kernels_cannot_serve_stay_in_torch_operations() -> None:
    standard = _inputs("mini", torch.bfloat16)
    fp64 = {name: value.double() if torch.is_tensor(value) else value for name, value in standard.items()}
    shared_sink = {**standard, "sinks": standard["sinks"][:, :, :1].contiguous()}
    empty = {**_inputs("padded", torch.bfloat16), "length": 0}
    empty["sinks"] = empty["sinks"][:, :, :0]
    calls = {
        "the knob at 0": ("0", standard),
        "an fp64 call, whose normalizer is fp64": ("1", fp64),
        "one sink logit for every query": ("1", shared_sink),
        "no query": ("1", empty),
    }
    logged = []
    with (
        mock.patch.object(attention, "_warned_sink_fallbacks", set()),
        mock.patch.object(
            attention.logger, "warning", side_effect=lambda message, *args: logged.append(message % args)
        ),
    ):
        for label, (value, inputs) in calls.items():
            for _ in range(2):
                with knob(value), mock.patch.object(attention, "apply_sinks", side_effect=AssertionError(label)):
                    got = attention._apply_sinks(inputs["out"], inputs["lse"], inputs["sinks"], inputs["length"])
                expected = apply_sinks_eager(inputs["out"], inputs["lse"], inputs["sinks"], inputs["length"])
                assert torch.equal(got, expected), label
        attention._warned_sink_fallbacks.clear()
        with knob("1"), mock.patch.object(attention, "is_global_main_process", return_value=False):
            attention._apply_sinks(fp64["out"], fp64["lse"], fp64["sinks"], fp64["length"])
    # Once per reason on rank 0, for the two calls the knob would take: the knob at 0 and an empty call are expected.
    fallback = "Inkling 2's attention sinks run in torch operations on calls with"
    reasons = ["a normalizer in torch.float64, not fp32", "sink logits that are not one per query"]
    assert logged == [f"{fallback} {reason}." for reason in reasons], logged
    with knob("1"), mock.patch.object(attention, "apply_sinks", wraps=apply_sinks) as kernel_call:
        attention._apply_sinks(standard["out"], standard["lse"], standard["sinks"], standard["length"])
    assert kernel_call.call_count == 1, "a standard call stayed off the kernels"


def test_the_entry_point_refuses_what_it_cannot_compute() -> None:
    inputs = _inputs("mini", torch.bfloat16)
    out, lse, sinks, length = inputs["out"], inputs["lse"], inputs["sinks"], inputs["length"]
    refusals = {
        "a normalizer one query short": (out, lse[:, :, 1:], sinks, length),
        "a bf16 normalizer": (out, lse.to(torch.bfloat16), sinks, length),
        "sink logits for another query count": (out, lse, sinks[:, :, 1:], length),
        "more queries than the output holds": (out, lse, torch.cat([sinks, sinks], dim=2), 2 * length),
    }
    for label, arguments in refusals.items():
        try:
            apply_sinks(*arguments)
        except ValueError:
            continue
        raise AssertionError(f"{label}: the entry point ran")


def test_negative_controls_fail_the_comparison() -> None:
    inputs = _inputs("mini", torch.bfloat16)
    cotangent = _cotangent(inputs)
    reference = _reference(inputs, cotangent)
    eager = _errors(_vjp(apply_sinks_eager, inputs, cotangent), reference)
    fused = _vjp(apply_sinks, inputs, cotangent)
    bound = max(_bound(fused[name].dtype, eager[name]) for name in eager)
    assert max(_errors(fused, reference).values()) <= bound

    def doubled_sinks(out, lse, sinks, length):
        return apply_sinks(out, lse, 2 * sinks, length)

    wrong = max(_errors(_vjp(doubled_sinks, inputs, cotangent), reference).values())
    assert wrong > CONTROL_MARGIN * bound, f"doubled sink logits scored {wrong:.2e} against {bound:.2e}"

    def lost_gradient(ctx, grad_y):
        out, lse, sinks = ctx.saved_tensors
        return torch.zeros_like(out), torch.zeros_like(lse), torch.zeros_like(sinks), None

    with mock.patch.object(kernels._AttentionSinks, "backward", lost_gradient):
        broken = max(_errors(_vjp(apply_sinks, inputs, cotangent), reference).values())
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise() -> None:
    for case in ("mini", "two rows"):
        inputs = _inputs(case, torch.bfloat16)
        cotangent = _cotangent(inputs)
        first, second = (_vjp(apply_sinks, inputs, cotangent) for _ in range(2))
        assert all(torch.equal(first[name], second[name]) for name in first), case


def _off_layout(base: torch.Tensor, layout: str) -> torch.Tensor:
    """A leaf holding ``base``'s values starting off a 16-byte boundary, or with its last dimension padded to a
    stride the kernels' rows do not take."""
    if layout == "misaligned":
        leaf = base.new_zeros(base.numel() + 1)[1:].view(base.shape)
    else:
        leaf = base.new_zeros(*base.shape[:-1], base.shape[-1] + 2)[..., : base.shape[-1]]
    leaf.copy_(base)
    return leaf.detach().requires_grad_()


def test_inputs_off_the_compiled_layout_run_as_their_copy() -> None:
    """Each such input runs as a contiguous copy, through the variant the standard call compiled and to the same bits,
    and its gradient reaches it. So does a gradient laid out heads before tokens."""
    inputs = _inputs("mini", torch.bfloat16)
    cotangent = _cotangent(inputs)
    expected = _vjp(apply_sinks, inputs, cotangent)
    for name in ("out", "lse", "sinks"):
        for layout in ("misaligned", "padded"):
            leaves = {other: _leaf(inputs[other]) for other in ("out", "lse", "sinks")}
            leaves[name] = _off_layout(inputs[name], layout)
            compiled = _compiled_binaries()
            got = _vjp(apply_sinks, inputs, cotangent, leaves)
            assert _compiled_binaries() == compiled, f"{name}, {layout}: the call compiled its own variant"
            assert all(torch.equal(got[key], expected[key]) for key in expected), f"{name}, {layout}"
    transposed = cotangent.transpose(1, 2).contiguous().transpose(1, 2)
    assert not transposed.is_contiguous(), "premise: the gradient's heads come before its tokens"
    compiled = _compiled_binaries()
    got = _vjp(apply_sinks, inputs, transposed)
    assert _compiled_binaries() == compiled, "the transposed gradient compiled its own variant"
    assert all(torch.equal(got[key], expected[key]) for key in expected), "the transposed gradient"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _model(family_name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name]).to(DEV, torch.bfloat16).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    return model


def _step(model, input_ids: torch.Tensor, **kwargs) -> None:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    logits.float().square().mean().backward()


def _rows(model) -> list[dict]:
    generator = torch.Generator(device=DEV).manual_seed(2)

    def ids(*shape):
        return torch.randint(3, model.config.vocab_size, shape, device=DEV, generator=generator)

    rows = [{"input_ids": ids(1, length)} for length in SEQUENCE_LENGTHS]
    padded = ids(2, 40)
    attention_mask = torch.ones_like(padded)
    attention_mask[1, :7] = 0
    return [*rows, {"input_ids": padded, "attention_mask": attention_mask}]


def test_no_compile_after_the_warm_up(model, label) -> None:
    """The attention's warm-up passes contiguous sink logits; the layers pass them transposed, which the kernels read
    through runtime strides."""
    _clear_kernel_caches()
    with knob("1"):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)
        warm = _compiled_binaries()
        assert warm > 0, f"{label}: the warm-up compiled nothing"
        for row in _rows(model):
            _step(model, **row)
    assert _compiled_binaries() == warm, f"{label}: {_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        runtime = [name for name in fn.arg_names if name in _SIZES or name.startswith(("sink_", "dsink_"))]
        params = {name: p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in runtime}
        assert len(params) >= 7 and not any(p.is_constexpr for p in params.values()), f"{fn.__name__}: {runtime}"
        assert all(p.do_not_specialize for p in params.values()), f"{fn.__name__} specializes on a size or stride"


def test_a_removed_warm_up_is_caught_by_the_count(model) -> None:
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    _clear_kernel_caches()
    with knob("1"):
        _step(model, **_rows(model)[1])
    assert _compiled_binaries() > 0


def test_attention_matches_with_the_kernels_off() -> None:
    """One call at Inkling-2-Mini's shape, 24 query and 8 KV heads of 128 and a relative extent of 1,024, over 1,500
    tokens in bf16: the same output bits, and gradients within bf16's floor of each other, as the normalizer's
    gradient sums in another order."""
    heads, kv_heads, head_dim, extent, length = 24, 8, 128, 1024, 1500
    generator = torch.Generator(device=DEV).manual_seed(5)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, generator=generator).to(torch.bfloat16)

    # Laid out as the layers pass them: tokens before heads, transposed, but the relative logits heads first.
    inputs = {
        "query": tensor(1, length, heads, head_dim).transpose(1, 2),
        "key": tensor(1, length, kv_heads, head_dim).transpose(1, 2),
        "value": tensor(1, length, kv_heads, head_dim).transpose(1, 2),
        "position_bias": tensor(1, heads, length, extent),
        "sinks": tensor(1, length, heads).transpose(1, 2).unsqueeze(-1),
    }
    cotangent = tensor(1, length, heads, head_dim)

    class Layer(torch.nn.Module):
        num_key_value_groups = heads // kv_heads
        training = True

    def run(value: str) -> dict:
        leaves = {name: _leaf(tensor) for name, tensor in inputs.items()}
        with knob(value):
            out, _ = inkling2_relative_flex_attention(
                Layer(), leaves["query"], leaves["key"], leaves["value"], None, head_dim**-0.5,
                position_bias=leaves["position_bias"], sinks=leaves["sinks"],
            )  # fmt: skip
            out.backward(cotangent)
        return {"output": out.detach(), **{name: leaf.grad for name, leaf in leaves.items()}}

    on, off = run("1"), run("0")
    assert torch.equal(on["output"], off["output"]), "the output's bits"
    for name in inputs:
        error = fro_rel_err(on[name], off[name])
        assert error <= FLOORS[torch.bfloat16], f"{name} gradient {error:.2e} from the torch operations'"


@gpu_test_main(exact_world_size=1, prefix="attention_sink_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_kernels_match_fp64_no_worse_than_torch(dtype))
        record_check(
            checks, f"bitwise[{dtype}]", lambda: test_the_output_and_its_gradient_match_torch_bit_for_bit(dtype)
        )
        record_check(
            checks,
            f"width_sum[{dtype}]",
            lambda: test_the_normalizer_gradient_differs_from_torch_in_the_width_sum_alone(dtype),
        )
        record_check(
            checks, f"width_one[{dtype}]", lambda: test_width_one_matches_torch_bit_for_bit_over_the_fp32_logits(dtype)
        )
    record_check(checks, "padding_gradient", test_padding_queries_take_no_gradient)
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_stay_in_torch_operations)
    record_check(checks, "refused_calls", test_the_entry_point_refuses_what_it_cannot_compute)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "off_layout", test_inputs_off_the_compiled_layout_run_as_their_copy)
    for family_name in ("inkling2_text", "inkling2_loop_text"):
        model = _model(family_name)
        record_check(
            checks,
            f"no_compile_after_warm_up[{family_name}]",
            lambda: test_no_compile_after_the_warm_up(model, family_name),
        )
        record_check(
            checks, f"no_warm_up_compiles[{family_name}]", lambda: test_a_removed_warm_up_is_caught_by_the_count(model)
        )
    record_check(checks, "attention_on_and_off", test_attention_matches_with_the_kernels_off)
    return {"checks": checks}


if __name__ == "__main__":
    run()
