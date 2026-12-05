#!/usr/bin/env python
"""Inkling 2's attention residual kernels against the residual in fp64 and the family's matmul forward, forward and
backward, over one to sixteen states, one to four queries and widths off the column block; every residual class on the
kernels with frozen and trained queries; the calls the kernels cannot serve on the matmuls; negative controls; repeated
runs; the compile count after the warm-up; and the tiny Inkling 2 and Inkling-2-Mini with the kernels on and off, under
LoRA, both checkpointing modes and FSDP2."""

import contextlib
import copy
import itertools
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.kernels import attention_residual as kernels
from halo.kernels.attention_residual import attention_residual
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.liger.fused_modules import _native_rms_norm_class
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_attention_residuals
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
EPS = 1e-6
# A kernel output or gradient holds under this floor for its dtype or ``MATMUL_ERROR_RATIO`` times what the matmul
# forward loses against fp64 at the same dtypes, whichever is larger. The fp32 floor leaves room for the query gradient
# of a one-row call: 2.2e-6 off fp64, about 18 fp32 ulps, at two states and width 100 on an RTX 5090.
FLOORS = {torch.float32: 5e-6, torch.bfloat16: 4e-3, torch.float16: 5e-4}
MATMUL_ERROR_RATIO = 1.5
# What a wrongly computed residual must miss the same bound by.
CONTROL_MARGIN = 10.0
# Block and partial state dtypes: Inkling 2's run dtype with the fp32 residual stream its MLP input reads, the run dtype
# alone, fp32, and fp16.
DTYPES = (
    (torch.bfloat16, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float32),
    (torch.float16, torch.float16),
)
# One state up to the kernels' sixteen, on both state tiles.
STATES = (1, 2, 5, 9, 16)
QUERIES = (1, 3, 4)
# Widths under, at and off the 128-column block.
WIDTHS = (100, 256, 1100)
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
_LORA_RANK = 4
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)
# Triton specializes an integer argument on divisibility by 16, so 512 tokens are in beside the odd counts.
SEQUENCE_LENGTHS = (1, 37, 512, 513)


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


def _residual(width: int, queries: int, *, trained: bool = True) -> torch.nn.Module:
    """An Inkling 2 block residual with its queries drawn at unit scale: the release starts them at zero, which weighs
    every state the same."""
    config = SimpleNamespace(hidden_size=width, _attn_implementation="eager")
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=queries).cuda()
    with torch.no_grad():
        module.query.normal_(generator=torch.Generator(device="cuda").manual_seed(width * 10 + queries))
    return module.requires_grad_(trained)


def _inputs(states: int, width: int, rows: tuple[int, int], dtypes: tuple[torch.dtype, torch.dtype]):
    generator = torch.Generator(device="cuda").manual_seed(states * 1000 + width)
    blocks = torch.randn(*rows, states - 1, width, generator=generator, device="cuda") * 3
    partial = torch.randn(*rows, width, generator=generator, device="cuda") * 2
    partial[0, 0] = 0  # A state of zeros, which the weightless norm leaves at zero.
    return blocks.to(dtypes[0]), partial.to(dtypes[1])


def _cotangent(shape) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")


def _vjp(module: torch.nn.Module, blocks: torch.Tensor, partial: torch.Tensor, mode: str) -> dict:
    """Output and gradients of one residual call for a fixed cotangent. With the knob on the call must run the kernels,
    so a silent fallback cannot pass for them."""
    module = copy.deepcopy(module)
    blocks, partial = (t.detach().clone().requires_grad_() for t in (blocks, partial))
    with knob(mode), mock.patch.object(family, "attention_residual", wraps=attention_residual) as kernel:
        out = torch.stack(module(blocks, partial), dim=-2)
    assert kernel.call_count == (mode == "1"), f"knob {mode}: {kernel.call_count} kernel calls"
    out.backward(_cotangent(out.shape))
    return {"out": out.detach(), "dblocks": blocks.grad, "dpartial": partial.grad, "dquery": module.query.grad}


def _reference(module: torch.nn.Module, blocks: torch.Tensor, partial: torch.Tensor) -> dict:
    """The residual in fp64 from the same inputs: stack, the module's weightless norm, softmax over the states, weighted
    sum."""
    blocks, partial = (t.detach().double().requires_grad_() for t in (blocks, partial))
    query = module.query.detach().double().requires_grad_()
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2)
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + module.norm.eps)
    weights = (stacked @ query.view(-1, stacked.shape[-1]).T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    out = weights.transpose(-1, -2) @ stacked
    out.backward(_cotangent(out.shape).double())
    return {"out": out.detach(), "dblocks": blocks.grad, "dpartial": partial.grad, "dquery": query.grad}


def _errors(candidate: dict, reference: dict) -> dict[str, float]:
    """Relative error of each tensor against fp64. One state leaves its softmax at 1 whatever the logits, so the query's
    gradient is zero there, as are the gradients of no block states: those have nothing to compare."""
    return {
        name: fro_rel_err(candidate[name], ref)
        for name, ref in reference.items()
        if candidate[name] is not None and ref.norm() > 0
    }


def _bound(candidate: dict, matmul_errors: dict[str, float], name: str) -> float:
    return max(FLOORS[candidate[name].dtype], MATMUL_ERROR_RATIO * matmul_errors[name])


def test_kernels_match_fp64_no_worse_than_the_matmuls(dtypes):
    for states, queries, width, rows in itertools.product(STATES, QUERIES, WIDTHS, ROW_SHAPES):
        module = _residual(width, queries)
        blocks, partial = _inputs(states, width, rows, dtypes)
        reference = _reference(module, blocks, partial)
        matmuls = _errors(_vjp(module, blocks, partial, "0"), reference)
        fused = _vjp(module, blocks, partial, "1")
        for name, error in _errors(fused, reference).items():
            bound = _bound(fused, matmuls, name)
            case = f"{states} states, {queries} queries, width {width}, rows {rows}, {dtypes}"
            assert error <= bound, f"{case}: {name} {error:.2e} > {bound:.2e}"


def _all_residuals(width: int) -> list[tuple[torch.nn.Module, tuple]]:
    """Each residual class with its extra forward arguments: Inkling 2's and Inkling-2-Mini's block residuals at one and
    three queries, and Mini's message residual, which reads one loop layer's four queries."""
    config = SimpleNamespace(
        hidden_size=width, _attn_implementation="eager", loop_layer_index_start=2, loop_layer_index_end=6
    )
    residuals = [
        (inkling2_modeling.Inkling2BlockAttentionResidual(config), ()),
        (inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=3), ()),
        (inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual(config, num_queries=3), ()),
        (inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual(config), (1,)),
    ]
    generator = torch.Generator(device="cuda").manual_seed(2)
    for module, _ in residuals:
        module.cuda()
        with torch.no_grad():
            module.query.normal_(generator=generator)
    return residuals


def _stacked(out) -> torch.Tensor:
    return torch.stack(out, dim=-2) if isinstance(out, tuple) else out


def test_every_residual_runs_the_kernels_with_frozen_or_trained_queries():
    blocks, partial = _inputs(3, 256, (2, 19), (torch.float32, torch.float32))
    for (module, extra), trained in itertools.product(_all_residuals(256), (True, False)):
        label = f"{type(module).__name__} of query shape {tuple(module.query.shape)}"
        runs = {}
        for mode in ("0", "1"):
            candidate = copy.deepcopy(module).requires_grad_(trained)
            leaves = [t.clone().requires_grad_() for t in (blocks, partial)]
            with knob(mode), mock.patch.object(family, "attention_residual", wraps=attention_residual) as kernel:
                out = _stacked(candidate(*leaves, *extra))
            out.backward(_cotangent(out.shape))
            assert kernel.call_count == (mode == "1"), f"{label}, knob {mode}: {kernel.call_count} kernel calls"
            runs[mode] = (out.detach(), *(leaf.grad for leaf in leaves), candidate.query.grad)
        assert (runs["1"][-1] is not None) == trained, f"{label}, trained={trained}: query gradient"
        for fused, matmul in zip(runs["1"], runs["0"], strict=True):
            if matmul is not None:
                assert fro_rel_err(fused, matmul) < 1e-5, f"{label}, trained={trained}"
        if extra and trained:
            moved = (runs["1"][-1].flatten(1).abs().sum(-1) > 0).tolist()
            assert moved == [layer == extra[0] for layer in range(len(moved))], f"{label}: loop layers moved {moved}"


def test_the_liger_roles_norm_runs_on_the_kernels():
    """The loader swaps the Liger role's subclass in for the weightless norm class before it builds the model; the
    subclass normalizes on torch's fused kernel, which the kernels' own normalization stands in for."""
    module = _residual(256, 3)
    module.norm.__class__ = _native_rms_norm_class(type(module.norm), casting_mode="gemma")
    blocks, partial = _inputs(5, 256, (2, 19), (torch.bfloat16, torch.float32))
    reference = _reference(module, blocks, partial)
    matmuls = _errors(_vjp(module, blocks, partial, "0"), reference)
    fused = _vjp(module, blocks, partial, "1")
    for name, error in _errors(fused, reference).items():
        assert error <= _bound(fused, matmuls, name), f"{name}: {error:.2e}"


def test_calls_the_kernels_cannot_serve_run_the_matmuls():
    module = _residual(256, 3)
    blocks, partial = _inputs(5, 256, (2, 19), (torch.bfloat16, torch.float32))
    hooked = copy.deepcopy(module)
    hooked.norm.register_forward_hook(lambda *_: None)
    weighted = copy.deepcopy(module)
    weighted.norm = inkling2_modeling.Inkling2RMSNorm(256, EPS).cuda()
    many_states = torch.zeros(2, 19, kernels.MAX_STATES, 256, device="cuda", dtype=torch.bfloat16)
    cases = {
        "a hook on the norm": (hooked, blocks, partial, contextlib.nullcontext()),
        "a weighted norm": (weighted, blocks, partial, contextlib.nullcontext()),
        "fp64 states": (module, blocks.double(), partial.double(), contextlib.nullcontext()),
        "one state past the kernels'": (module, many_states, partial, contextlib.nullcontext()),
        "autocast": (module, blocks, partial, torch.autocast("cuda", dtype=torch.bfloat16)),
    }
    for label, (candidate, block_states, partial_state, context) in cases.items():
        with knob("1"), context, mock.patch.object(family, "attention_residual", wraps=attention_residual) as kernel:
            candidate(block_states, partial_state)
        assert kernel.call_count == 0, f"{label}: the kernels ran"
    with knob("1"), mock.patch.object(family, "attention_residual", wraps=attention_residual) as kernel:
        copy.deepcopy(module).cpu()(blocks.cpu(), partial.cpu())
    assert kernel.call_count == 0, "a CPU call ran the kernels"


def test_negative_controls_fail_the_comparison():
    module = _residual(256, 3)
    blocks, partial = _inputs(5, 256, (2, 19), (torch.bfloat16, torch.float32))
    reference = _reference(module, blocks, partial)
    matmuls = _errors(_vjp(module, blocks, partial, "0"), reference)
    fused = _vjp(module, blocks, partial, "1")
    bound = max(_bound(fused, matmuls, name) for name in matmuls)
    assert max(_errors(fused, reference).values()) <= bound
    flipped = copy.deepcopy(module)
    with torch.no_grad():
        flipped.query.neg_()
    wrong = max(_errors(_vjp(flipped, blocks, partial, "1"), reference).values())
    assert wrong > CONTROL_MARGIN * bound, f"flipped queries scored {wrong:.2e} against {bound:.2e}"

    def lost_gradients(ctx, grad_out):
        saved_blocks, saved_partial, query, *_ = ctx.saved_tensors
        block_shape, partial_shape = ctx.shapes
        return (
            saved_blocks.new_zeros(block_shape),
            saved_partial.new_zeros(partial_shape),
            torch.zeros_like(query),
            None,
        )

    with mock.patch.object(kernels._AttentionResidual, "backward", lost_gradients):
        broken = max(_errors(_vjp(module, blocks, partial, "1"), reference).values())
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module = _residual(1100, 4)
    blocks, partial = _inputs(9, 1100, (2, 130), (torch.bfloat16, torch.float32))
    first, second = _vjp(module, blocks, partial, "1"), _vjp(module, blocks, partial, "1")
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_a_strided_slice_of_block_states_runs_as_its_copy():
    """The message residual reads the previous pass's blocks as a slice of its block states, whose rows are strided."""
    module = _residual(256, 4)
    full, partial = _inputs(6, 256, (2, 19), (torch.bfloat16, torch.float32))
    runs = []
    for copied in (False, True):
        leaves = [t.clone().requires_grad_() for t in (full, partial)]
        sliced = leaves[0][..., 2:, :]
        assert copied or not sliced.is_contiguous()
        with knob("1"):
            out = torch.stack(module(sliced.contiguous() if copied else sliced, leaves[1]), dim=-2)
        out.backward(_cotangent(out.shape))
        runs.append((out, *(leaf.grad for leaf in leaves)))
    assert all(torch.equal(strided, contiguous) for strided, contiguous in zip(*runs, strict=True))


def test_an_eps_of_zero_keeps_the_padding_out():
    """Five states on a tile of eight under a norm with eps 0: the padding's zero states must stay out of the output,
    where rsqrt(0) times their zero weights would spread NaN through it."""
    module = _residual(256, 3)
    module.norm.eps = 0.0
    generator = torch.Generator(device="cuda").manual_seed(3)
    blocks = torch.randn(2, 19, 4, 256, generator=generator, device="cuda").to(torch.bfloat16)
    partial = torch.randn(2, 19, 256, generator=generator, device="cuda")
    reference = _reference(module, blocks, partial)
    matmuls = _errors(_vjp(module, blocks, partial, "0"), reference)
    fused = _vjp(module, blocks, partial, "1")
    for name, error in _errors(fused, reference).items():
        assert error <= _bound(fused, matmuls, name), f"{name}: {error:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _model(family_name: str, dtype: torch.dtype) -> torch.nn.Module:
    """A tiny model with every residual query drawn at unit scale and Mini's message gates open."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name])
    excite_messages(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("_input.query"):
                param.normal_()
    return model.to("cuda", dtype).train()


def _batch(model, length: int = 48) -> dict:
    """Two rows, the second left-padded."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device="cuda", generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, : length // 6] = 0
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _loss_and_grads(model, batch: dict, mode: str) -> tuple[float, dict]:
    """Loss and gradients of one step. With the knob on, every residual call must have run the kernels (a decoder
    layer's again in its checkpoint's recompute), so a silent fallback cannot make the modes agree."""
    model.zero_grad(set_to_none=True)
    calls = []
    handles = [
        module.register_forward_pre_hook(lambda *_: calls.append(1))
        for module in model.modules()
        if isinstance(module, family._ATTENTION_RESIDUALS)
    ]
    try:
        with knob(mode), mock.patch.object(family, "attention_residual", wraps=attention_residual) as kernel:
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
    matmul_loss, matmuls = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1")
    assert abs(loss - matmul_loss) <= MODEL_FP32_LOSS_TOL * abs(matmul_loss), (label, loss, matmul_loss)
    _assert_grads_agree(grads, matmuls, label)


def test_model_matches_the_matmuls(model, label):
    _assert_models_agree(model, _batch(model), label)


def test_lora_gradients_flow_through_the_kernels(model, family_name):
    targets = TINY_MOE_FAMILIES[family_name].attention_targets
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=_LORA_RANK, target_modules=list(targets)))
    batch = _batch(peft_model)
    _, grads = _loss_and_grads(peft_model, batch, "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and any(g.abs().sum() > 0 for g in adapters.values()), "no adapter gradient"
    assert not any(n.endswith("_input.query") for n in grads), "a frozen residual query got a gradient"
    _assert_models_agree(peft_model, batch, f"{family_name} lora")


def test_checkpointing_matches_the_plain_backward(model, reentrant):
    batch = _batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    try:
        _, checkpointed = _loss_and_grads(model, batch, "1")
    finally:
        model.gradient_checkpointing_disable()
    _assert_grads_agree(checkpointed, plain, f"reentrant={reentrant}")


def test_fsdp2_matches_a_plain_run(model):
    """Each layer's pre-forward hook hands its residuals plain parameters, and the root's the final and message
    residuals, so the kernels see no DTensor; a reshard between forward and backward refills the queries they saved."""
    batch = _batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    model.zero_grad(set_to_none=True)
    sharded = copy.deepcopy(model)
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(sharded, DeviceMesh("cuda", [0]), policy, False, IdentityParamSet())
    assert isinstance(sharded.model.final_input.query, DTensor), "premise: the root shards the final residual"
    _, grads = _loss_and_grads(sharded, batch, "1")
    _assert_grads_agree(grads, plain, "fsdp2")


def test_no_compile_after_the_warm_up(model, label):
    _clear_kernel_caches()
    with knob("1"):
        warm_attention_residuals(model)
    warm = _compiled_binaries()
    assert warm > 0, f"{label}: the warm-up compiled nothing"
    for length in SEQUENCE_LENGTHS:
        _loss_and_grads(model, _batch(model, length), "1")
    assert _compiled_binaries() == warm, f"{label}: {_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("hidden", "states", "queries")]
        assert len(sizes) == 3 and not any(p.is_constexpr for p in sizes), f"{fn.__name__} compiles per size"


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
    _loss_and_grads(model, _batch(model), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after finalizing"


@gpu_test_main(exact_world_size=1, prefix="attention_residual_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtypes in DTYPES:
        record_check(
            checks, f"matches_fp64{dtypes}", lambda: test_kernels_match_fp64_no_worse_than_the_matmuls(dtypes)
        )
    record_check(checks, "every_residual", test_every_residual_runs_the_kernels_with_frozen_or_trained_queries)
    record_check(checks, "liger_norm", test_the_liger_roles_norm_runs_on_the_kernels)
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_run_the_matmuls)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "strided_slice", test_a_strided_slice_of_block_states_runs_as_its_copy)
    record_check(checks, "zero_eps", test_an_eps_of_zero_keeps_the_padding_out)
    for family_name in ("inkling2_text", "inkling2_loop_text"):
        model = _model(family_name, torch.float32)
        record_check(checks, f"model[{family_name}]", lambda: test_model_matches_the_matmuls(model, family_name))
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
