#!/usr/bin/env python
"""Inkling 2's L2 clip kernels against the clips in fp64 and the family's eager forward, forward and backward, for the
key clip and the scaled and log-scaled clips, at Inkling-2-Mini's widths and off them, in bf16, fp16 and fp32: the eager
forward's bits where no row clips and on all but a few elements of the rows that clip, the calls that stay eager,
negative controls, repeated runs, inputs off the compiled layout, the compile count after the warm-up, and both tiny
Inkling 2 models with the kernels on and off under LoRA, both checkpointing modes and FSDP2."""

import contextlib
import copy
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.kernels import l2_clip as kernels
from halo.kernels.l2_clip import l2_clip
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_l2_clips
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_L2_CLIP_KERNELS"
# The release's thresholds for the queries and keys, and for the relative states.
QK_THRESHOLD = 22.627416997969522
REL_THRESHOLD = 8.0
ALPHA = 0.1
# A log scale floor that most tokens of a short sequence pass, as most of an 8,192-token sequence pass the release's.
SMALL_FLOOR = 8
# A kernel output or gradient holds under this floor for its dtype or ``EAGER_ERROR_RATIO`` times what the eager
# forward loses against fp64 at the same dtype, whichever is larger.
FLOORS = {torch.float32: 5e-6, torch.float16: 1e-3, torch.bfloat16: 4e-3}
EAGER_ERROR_RATIO = 1.5
# What a wrongly computed clip must miss the same bound by.
CONTROL_MARGIN = 10.0
# On rows that clip, the kernels and the eager forward each round once from fp32 values that differ in the norm's
# summation order alone, so in bf16 and fp16 their bits differ on few elements. A rounding inside the clip, of the
# factor or of the scaled states, changes about a quarter of them.
MAX_CLIPPED_BITS_SHARE = 0.01
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Heads, width, threshold, scaled, log-scaled: Inkling-2-Mini's clips, and widths off a power of two, which the kernels
# pad to their block.
CLIPS = {
    "key": (8, 128, QK_THRESHOLD, False, False),
    "query": (24, 128, QK_THRESHOLD, True, False),
    "relative": (24, 16, REL_THRESHOLD, True, False),
    "log query": (24, 128, QK_THRESHOLD, True, True),
    "log relative": (24, 16, REL_THRESHOLD, True, True),
    "query, width 96": (3, 96, QK_THRESHOLD, True, False),
    "log relative, width 5": (2, 5, REL_THRESHOLD, True, True),
}
TOKENS = 37
# The fp32 tiny models run the clips at fp32's precision in both modes, so the loss and gradients hold tight bounds.
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
# The bf16 tiny models' loss is one scalar, so each mode's error against the fp32 reference is a single draw, held to a
# floor; the worst gradient keeps the floor of a bf16 kernel output.
MODEL_BF16_LOSS_FLOOR = 1e-4
_LORA_RANK = 4
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)
# Triton specializes an integer argument on divisibility by 16, so 512 tokens are in beside the odd counts.
SEQUENCE_LENGTHS = (1, 37, 512, 513)


class _Subclass(torch.Tensor):
    """A tensor subclass in place of a DTensor, whose local shard the kernels would read as the whole tensor."""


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


def _clip(kind: str, scale_dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """A frozen clip of ``kind`` with its scale drawn in ``[0.5, 1.5)`` and cast to ``scale_dtype``."""
    heads, width, threshold, scaled, log_scaled = CLIPS[kind]
    if log_scaled:
        config = SimpleNamespace(log_scaling_alpha=ALPHA, log_scaling_n_floor=SMALL_FLOOR)
        module = inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip(config, heads, width, threshold)
    elif scaled:
        module = inkling2_loop_modeling.Inkling2LoopScaledL2Clip(heads, width, threshold)
    else:
        module = inkling2_loop_modeling.Inkling2LoopL2Clip(threshold)
    if scaled:
        generator = torch.Generator().manual_seed(heads * 1000 + width)
        with torch.no_grad():
            module.scale.uniform_(0.5, 1.5, generator=generator)
    return module.to("cuda", scale_dtype).requires_grad_(False)


def _threshold(module: torch.nn.Module) -> float:
    return module.l2_clip.threshold if hasattr(module, "l2_clip") else module.threshold


def _states(kind: str, dtype: torch.dtype, clipped: bool = True, tokens: int = TOKENS) -> torch.Tensor:
    """``[2, tokens, heads, width]`` states whose first row is zeros. With ``clipped`` the other rows' norms run from a
    fifth of the threshold to five times it, so about half of them clip; without, under 0.6 of it, which a scale under
    1.5 keeps under the threshold."""
    heads, width, threshold, *_ = CLIPS[kind]
    generator = torch.Generator(device="cuda").manual_seed(heads * 1000 + width + tokens)
    direction = torch.randn(2, tokens, heads, width, generator=generator, device="cuda")
    direction = direction / direction.norm(dim=-1, keepdim=True)
    draw = torch.empty(2, tokens, heads, 1, device="cuda")
    if clipped:
        norms = threshold * draw.uniform_(-1.6, 1.6, generator=generator).exp()
    else:
        norms = threshold * draw.uniform_(0.05, 0.6, generator=generator)
    states = direction * norms
    states[0, 0, 0] = 0
    return states.to(dtype)


def _positions(tokens: int = TOKENS) -> torch.Tensor:
    """Position ids of two packed documents, for both rows: most of them past ``SMALL_FLOOR``."""
    return (torch.arange(tokens, device="cuda") % (tokens // 2 + 1)).unsqueeze(0)


def _cotangent(shape, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda").to(dtype)


def _call(module: torch.nn.Module, states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    if isinstance(module, inkling2_loop_modeling.Inkling2LoopL2Clip):
        return module(states)
    return module(states, position_ids)


def _vjp(module: torch.nn.Module, states: torch.Tensor, position_ids: torch.Tensor, mode: str) -> dict:
    """Output and states gradient of one call for a fixed cotangent, on a fresh copy of ``states``."""
    return _vjp_of(module, states.detach().clone().requires_grad_(), position_ids, mode)


def _vjp_of(module: torch.nn.Module, leaf: torch.Tensor, position_ids: torch.Tensor, mode: str, grad=None) -> dict:
    """:func:`_vjp` on the leaf itself, in its own layout, with ``grad`` in place of the cotangent where given. With the
    knob on the call must run the kernels, so a silent fallback cannot pass for them."""
    with knob(mode), mock.patch.object(family, "l2_clip", wraps=l2_clip) as kernel:
        out = _call(module, leaf, position_ids)
    assert kernel.call_count == (mode == "1"), f"knob {mode}: {kernel.call_count} kernel calls"
    out.backward(_cotangent(out.shape, out.dtype) if grad is None else grad)
    return {"out": out.detach(), "dstates": leaf.grad}


def _reference(module: torch.nn.Module, states: torch.Tensor, position_ids: torch.Tensor) -> dict:
    """The clip in fp64 from the same states, scale and rounded cotangent, without the rounding in between."""
    leaf = states.detach().double().requires_grad_()
    scaled = leaf * module.scale.double() if hasattr(module, "scale") else leaf
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    out = scaled * (_threshold(module) / (norm + 1e-6)).clamp(max=1.0)
    if hasattr(module, "log_scale"):
        log_scale = module.log_scale
        tau = 1.0 + log_scale.log_scaling_alpha * torch.log(
            ((position_ids + 1).double() / log_scale.log_scaling_n_floor).clamp(min=1.0)
        )
        out = out * tau[..., None, None]
    out.backward(_cotangent(out.shape, states.dtype).double())
    return {"out": out.detach(), "dstates": leaf.grad}


def _errors(candidate: dict, reference: dict) -> dict[str, float]:
    return {name: fro_rel_err(candidate[name], ref) for name, ref in reference.items()}


def _bound(dtype: torch.dtype, eager_errors: dict[str, float], name: str) -> float:
    return max(FLOORS[dtype], EAGER_ERROR_RATIO * eager_errors[name])


def _assert_no_worse_than_eager(module, states, position_ids, case: str) -> None:
    reference = _reference(module, states, position_ids)
    eager = _errors(_vjp(module, states, position_ids, "0"), reference)
    for name, error in _errors(_vjp(module, states, position_ids, "1"), reference).items():
        bound = _bound(states.dtype, eager, name)
        assert error <= bound, f"{case}: {name} {error:.2e} > {bound:.2e}"


def test_kernels_match_fp64_no_worse_than_eager(dtype: torch.dtype) -> None:
    for kind in CLIPS:
        module = _clip(kind, dtype)
        states = _states(kind, dtype)
        _assert_no_worse_than_eager(module, states, _positions(), f"{kind}, {dtype}")
    # The scale in fp32 beside states in a lower dtype, as an fp32 model's clips see under autocast.
    if dtype != torch.float32:
        _assert_no_worse_than_eager(
            _clip("log query"), _states("log query", dtype), _positions(), f"fp32 scale, {dtype}"
        )


def test_unclipped_rows_match_the_eager_forward_bit_for_bit(dtype: torch.dtype) -> None:
    """Where no row clips, each clip is a product with its scale and the log scale's two roundings, which the kernels
    run in upstream's order; the zero row included. Past a small floor the log scale is not 1, so a kernel that rounds
    once in place of twice, or drops the log scale from its backward, fails here: the premise checks that rounding once
    changes these outputs."""
    for kind in CLIPS:
        module = _clip(kind, dtype)
        states = _states(kind, dtype, clipped=False)
        eager = _vjp(module, states, _positions(), "0")
        fused = _vjp(module, states, _positions(), "1")
        for name in eager:
            assert torch.equal(fused[name], eager[name]), f"{kind}, {dtype}: {name}"
        if hasattr(module, "log_scale") and dtype != torch.float32:
            tau = family._log_scales(module.log_scale, _positions())
            once = (states.float() * module.scale.float() * tau[..., None, None]).to(dtype)
            assert not torch.equal(once, eager["out"]), f"premise: {kind}, {dtype} rounds the same once or twice"


def _clipped_rows(module: torch.nn.Module, states: torch.Tensor) -> torch.Tensor:
    scaled = states.double() * module.scale.double() if hasattr(module, "scale") else states.double()
    return torch.linalg.vector_norm(scaled, dim=-1) + 1e-6 > _threshold(module)


def test_clipped_rows_round_as_the_eager_forward(dtype: torch.dtype) -> None:
    """On rows that clip, in bf16 and fp16, the outputs and gradients whose bits differ from the eager forward's are
    under ``MAX_CLIPPED_BITS_SHARE``: the fp64 bound alone lets a rounding inside the clip through, and where no row
    clips its factor is 1, so the bit-for-bit check above cannot see it either."""
    for kind in CLIPS:
        module = _clip(kind, dtype)
        states = _states(kind, dtype)
        clipped = _clipped_rows(module, states)
        assert 0 < clipped.sum() < clipped.numel(), f"premise: {kind} has rows past and under the threshold"
        eager = _vjp(module, states, _positions(), "0")
        fused = _vjp(module, states, _positions(), "1")
        for name in eager:
            share = (fused[name] != eager[name])[clipped].float().mean().item()
            assert share <= MAX_CLIPPED_BITS_SHARE, f"{kind}, {dtype}: {name} differs on {share:.1%} of clipped rows"


class _Sharded(torch.nn.Parameter):
    """Stands in for a DTensor parameter, which this test cannot build without a sharded mesh."""


def test_calls_the_kernels_cannot_serve_stay_eager():
    """Each such call runs upstream's forward: a scaled clip's entirely, so it matches the knob off bit for bit, and a
    log-scaled clip's around its own clip, which still runs on the kernels, on fp32 states without a scale. No call
    reaches the kernels with the clip's scale, and the states, and a trained scale, get their gradient."""
    key = _clip("key", torch.bfloat16)
    query = _clip("query", torch.bfloat16)
    log_query = _clip("log query", torch.bfloat16)
    key_states, states, positions = _states("key", torch.bfloat16), _states("query", torch.bfloat16), _positions()
    trained = copy.deepcopy(query)
    trained.scale.requires_grad_(True)
    sharded = copy.deepcopy(query)
    sharded.scale = _Sharded(sharded.scale.detach(), requires_grad=False)
    hooked = copy.deepcopy(log_query)
    hooked.l2_clip.register_forward_hook(lambda *_: None)
    backward_hooked = copy.deepcopy(log_query)
    backward_hooked.log_scale.register_full_backward_hook(lambda *_: None)
    replaced = copy.deepcopy(log_query)

    class _OwnClip(inkling2_loop_modeling.Inkling2LoopL2Clip):
        pass

    replaced.l2_clip.__class__ = _OwnClip
    log_trained = copy.deepcopy(log_query)
    log_trained.scale.requires_grad_(True)
    cases = {
        "fp64 key states": (key, key_states.double(), positions),
        "key states that are a tensor subclass": (key, key_states.as_subclass(_Subclass), positions),
        "a trained scale": (trained, states, positions),
        "a scale that is a tensor subclass": (sharded, states, positions),
        "an fp64 scale": (_clip("query", torch.float64), states, positions),
        "fp64 states": (query, states.double(), positions),
        "states that are a tensor subclass": (query, states.as_subclass(_Subclass), positions),
        "states of one head for a scale of 24": (query, states[..., :1, :], positions),
        "a hook on the log-scaled clip's own clip": (hooked, states, positions),
        "a backward hook on the log scale": (backward_hooked, states, positions),
        "a subclass of the release's clip": (replaced, states, positions),
        "a trained log-scaled clip's scale": (log_trained, states, positions),
        "position ids of more rows than the states": (log_query, states[:1], positions.expand(2, -1)),
    }
    for label, (candidate, candidate_states, candidate_positions) in cases.items():
        leaf = candidate_states.detach().clone().requires_grad_()
        with knob("1"), mock.patch.object(family, "l2_clip", wraps=l2_clip) as kernel:
            out = _call(candidate, leaf, candidate_positions)
        scaled = [call for call in kernel.call_args_list if len(call.args) > 2 and call.args[2] is not None]
        assert not scaled, f"{label}: the kernels ran the clip"
        if not kernel.call_count:
            with knob("0"):
                expected = _call(candidate, candidate_states, candidate_positions)
            assert torch.equal(out, expected), f"{label}: not upstream's forward"
        out.float().sum().backward()
        assert leaf.grad is not None, f"{label}: no states gradient"
    assert trained.scale.grad is not None and log_trained.scale.grad is not None, "a trained scale got no gradient"
    with knob("1"), mock.patch.object(family, "l2_clip", wraps=l2_clip) as kernel:
        _call(copy.deepcopy(log_query).cpu(), states.cpu(), positions.cpu())
    assert kernel.call_count == 0, "a CPU call ran the kernels"
    with knob("1"), mock.patch.object(family, "l2_clip", wraps=l2_clip) as kernel:
        _call(log_trained, states, positions)
    assert kernel.call_count == 1 and kernel.call_args.args[0].dtype == torch.float32, "the inner clip stayed eager"


def test_the_entry_point_refuses_what_it_cannot_compute():
    module = _clip("query", torch.bfloat16)
    states = _states("query", torch.bfloat16)
    scale = module.scale.detach()
    cases = {
        "a scale of other heads": (states, QK_THRESHOLD, scale[:4]),
        "a trained scale": (states, QK_THRESHOLD, scale.clone().requires_grad_()),
        "trained token scales": (
            states,
            QK_THRESHOLD,
            scale,
            torch.ones(2, TOKENS, device="cuda", requires_grad=True),
        ),
    }
    for label, arguments in cases.items():
        try:
            l2_clip(*arguments)
        except ValueError:
            continue
        raise AssertionError(f"{label}: the entry point ran")


def test_negative_controls_fail_the_comparison():
    module = _clip("log query", torch.bfloat16)
    states, positions = _states("log query", torch.bfloat16), _positions()
    reference = _reference(module, states, positions)
    eager = _errors(_vjp(module, states, positions, "0"), reference)
    fused = _vjp(module, states, positions, "1")
    bound = max(_bound(torch.bfloat16, eager, name) for name in eager)
    assert max(_errors(fused, reference).values()) <= bound

    def off_threshold(states, threshold, *arguments):
        return l2_clip(states, 0.9 * threshold, *arguments)

    with mock.patch.object(family, "l2_clip", off_threshold):
        leaf = states.detach().clone().requires_grad_()
        with knob("1"):
            out = _call(module, leaf, positions)
        out.backward(_cotangent(out.shape, out.dtype))
    wrong = max(_errors({"out": out.detach(), "dstates": leaf.grad}, reference).values())
    assert wrong > CONTROL_MARGIN * bound, f"a threshold 10% off scored {wrong:.2e} against {bound:.2e}"

    def lost_gradient(ctx, grad_out):
        rows, *_ = ctx.saved_tensors
        return rows.new_zeros(ctx.arguments[-1]), None, None, None

    with mock.patch.object(kernels._L2Clip, "backward", lost_gradient):
        broken = max(_errors(_vjp(module, states, positions, "1"), reference).values())
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    for kind in ("query", "log relative"):
        module = _clip(kind, torch.bfloat16)
        states = _states(kind, torch.bfloat16, tokens=130)
        first, second = (_vjp(module, states, _positions(130), "1") for _ in range(2))
        assert all(torch.equal(first[name], second[name]) for name in first), kind


def _off_layout(base: torch.Tensor, layout: str) -> torch.Tensor:
    """A leaf holding ``base``'s values where the kernels cannot read its rows in place: starting off a 16-byte
    boundary, with its features two elements apart, or with its rows padded to a stride off a multiple of 16."""
    if layout == "misaligned":
        leaf = base.new_zeros(base.numel() + 1)[1:].view(base.shape)
    elif layout == "strided":
        leaf = base.new_zeros(*base.shape[:-1], 2 * base.shape[-1])[..., ::2]
    else:
        leaf = base.new_zeros(*base.shape[:-1], base.shape[-1] + 2)[..., : base.shape[-1]]
    leaf.copy_(base)
    return leaf.detach().requires_grad_()


def test_inputs_off_the_compiled_layout_run_as_their_copy():
    """Each such input runs as a contiguous copy: through the variant the aligned call compiled, to the same bits, with
    its gradient reaching it. So does the gradient attention hands back to the queries and keys, heads before tokens."""
    module = _clip("log query", torch.bfloat16)
    states, positions = _states("log query", torch.bfloat16), _positions()
    expected = _vjp(module, states, positions, "1")
    for layout in ("misaligned", "strided", "padded"):
        leaf = _off_layout(states, layout)
        assert layout != "misaligned" or leaf.data_ptr() % 16, "premise: the states start off 16 bytes"
        compiled = _compiled_binaries()
        got = _vjp_of(module, leaf, positions, "1")
        assert _compiled_binaries() == compiled, f"{layout}: the call compiled its own variant"
        assert all(torch.equal(got[name], expected[name]) for name in expected), layout
    cotangent = _cotangent(states.shape, states.dtype)
    transposed = cotangent.transpose(1, 2).contiguous().transpose(1, 2)
    assert not transposed.is_contiguous(), "premise: the gradient's heads come before its tokens"
    compiled = _compiled_binaries()
    got = _vjp_of(module, states.detach().clone().requires_grad_(), positions, "1", transposed)
    assert _compiled_binaries() == compiled, "the transposed gradient compiled its own variant"
    assert torch.equal(got["dstates"], expected["dstates"]), "the transposed gradient"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _outer_clips(model) -> list[torch.nn.Module]:
    """The clips a forward calls from outside: the query and relative-state clips, and the keys' clip. A log-scaled
    clip's own clip runs inside it."""
    clips = []
    for module in model.modules():
        if isinstance(module, family._SCALED_L2_CLIPS + family._LOG_SCALED_L2_CLIPS):
            clips.append(module)
        elif isinstance(module, family._KEY_VALUE_PROJECTIONS) and isinstance(module.norm, family._L2_CLIPS):
            clips.append(module.norm)
    return clips


def _clip_at_the_median_norm(model, batch: dict) -> None:
    """Each clip's threshold at the median norm its (scaled) states reach in one eager forward, so about half of its
    rows clip, as the release's thresholds leave few to clip in a tiny random model."""
    norms = {}

    def record(module, args):
        states = args[0].float() * (module.scale.float() if hasattr(module, "scale") else 1.0)
        norms.setdefault(module, []).append(states.norm(dim=-1).flatten())

    handles = [clip.register_forward_pre_hook(record) for clip in _outer_clips(model)]
    try:
        with knob("0"), torch.no_grad():
            model(use_cache=False, **batch)
    finally:
        for handle in handles:
            handle.remove()
    assert norms.keys() == set(_outer_clips(model)), "premise: a clip did not run"
    for clip, values in norms.items():
        median = torch.cat(values).median().item()
        if hasattr(clip, "l2_clip"):
            clip.l2_clip.threshold = median
        else:
            clip.threshold = median


def _model(family_name: str, dtype: torch.dtype) -> torch.nn.Module:
    """A tiny model whose clip scales are drawn and frozen, as LoRA leaves them, whose log scale grows past
    ``SMALL_FLOOR`` tokens, and whose clips clip about half their rows."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name], overrides={"log_scaling_n_floor": SMALL_FLOOR})
    with torch.no_grad():
        for clip in _outer_clips(model):
            if hasattr(clip, "scale"):
                clip.scale.uniform_(0.5, 1.5).requires_grad_(False)
    model = model.to("cuda", dtype).train()
    _clip_at_the_median_norm(model, _batch(model))
    return model


def _batch(model, length: int = 48) -> dict:
    """Two rows, the second left-padded."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device="cuda", generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, : length // 6] = 0
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _loss_and_grads(model, batch: dict, mode: str) -> tuple[float, dict]:
    """Loss and gradients of one step. With the knob on, every clip call must have run the kernels (a decoder layer's
    again in its checkpoint's recompute), so a silent fallback cannot make the modes agree."""
    model.zero_grad(set_to_none=True)
    calls = []
    handles = [clip.register_forward_pre_hook(lambda *_: calls.append(1)) for clip in _outer_clips(model)]
    try:
        with knob(mode), mock.patch.object(family, "l2_clip", wraps=l2_clip) as kernel:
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
    _assert_models_agree(model, _batch(model), label)


def _together_error(grads: dict, expected: dict) -> float:
    """One relative error over every gradient at once, which a parameter whose terms nearly cancel cannot dominate."""
    names = sorted(expected)
    return fro_rel_err(
        torch.cat([grads[name].double().flatten() for name in names]),
        torch.cat([expected[name].double().flatten() for name in names]),
    )


def test_bf16_model_runs_no_worse_than_eager(model, label):
    """The bf16 copy of the fp32 model, as a bf16 run computes the clips, against the fp32 model run eagerly: with the
    kernels on, the loss and all gradients together stray no further than ``EAGER_ERROR_RATIO`` times with them off,
    or for the loss, which one value sets, a floor."""
    batch = _batch(model)
    reference_loss, reference = _loss_and_grads(model, batch, "0")
    bf16 = copy.deepcopy(model).to(torch.bfloat16)
    eager_loss, eager = _loss_and_grads(bf16, batch, "0")
    loss, grads = _loss_and_grads(bf16, batch, "1")
    loss_bound = max(MODEL_BF16_LOSS_FLOOR, EAGER_ERROR_RATIO * abs(eager_loss - reference_loss) / abs(reference_loss))
    loss_error = abs(loss - reference_loss) / abs(reference_loss)
    assert loss_error <= loss_bound, f"{label}: loss {loss_error:.2e} > {loss_bound:.2e}"
    together = _together_error(grads, reference)
    together_bound = EAGER_ERROR_RATIO * _together_error(eager, reference)
    assert together <= together_bound, f"{label}: all gradients {together:.2e} > {together_bound:.2e}"


def test_lora_gradients_flow_through_the_kernels(model, family_name):
    targets = TINY_MOE_FAMILIES[family_name].attention_targets
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=_LORA_RANK, target_modules=list(targets)))
    batch = _batch(peft_model)
    _, grads = _loss_and_grads(peft_model, batch, "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and any(g.abs().sum() > 0 for g in adapters.values()), "no adapter gradient"
    assert not any(n.endswith(".scale") for n in grads), "a frozen clip scale got a gradient"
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
    """Each layer's pre-forward hook hands its clips plain parameters, so the kernels see no DTensor; a reshard between
    forward and backward refills the scales they saved."""
    batch = _batch(model)
    _, plain = _loss_and_grads(model, batch, "1")
    model.zero_grad(set_to_none=True)
    sharded = copy.deepcopy(model)
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(sharded, DeviceMesh("cuda", [0]), policy, False, IdentityParamSet())
    scales = [clip.scale for clip in _outer_clips(sharded) if hasattr(clip, "scale")]
    assert scales and all(isinstance(scale, DTensor) for scale in scales), "premise: the scales are sharded"
    _, grads = _loss_and_grads(sharded, batch, "1")
    _assert_grads_agree(grads, plain, "fsdp2")


def test_no_compile_after_the_warm_up(model, label):
    _clear_kernel_caches()
    with knob("1"):
        warm_l2_clips(model)
    warm = _compiled_binaries()
    assert warm > 0, f"{label}: the warm-up compiled nothing"
    for length in SEQUENCE_LENGTHS:
        _loss_and_grads(model, _batch(model, length), "1")
    assert _compiled_binaries() == warm, f"{label}: {_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = {name: p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("rows", "heads")}
        assert len(sizes) == 2 and not any(p.is_constexpr for p in sizes.values()), f"{fn.__name__} compiles per size"
        assert all(p.do_not_specialize for p in sizes.values()), f"{fn.__name__} specializes on a size"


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


@gpu_test_main(exact_world_size=1, prefix="l2_clip_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_kernels_match_fp64_no_worse_than_eager(dtype))
        record_check(
            checks,
            f"unclipped_bitwise[{dtype}]",
            lambda: test_unclipped_rows_match_the_eager_forward_bit_for_bit(dtype),
        )
        if dtype != torch.float32:
            record_check(checks, f"clipped_bits[{dtype}]", lambda: test_clipped_rows_round_as_the_eager_forward(dtype))
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_stay_eager)
    record_check(checks, "refused_calls", test_the_entry_point_refuses_what_it_cannot_compute)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "off_layout", test_inputs_off_the_compiled_layout_run_as_their_copy)
    for family_name in ("inkling2_text", "inkling2_loop_text"):
        model = _model(family_name, torch.float32)
        record_check(checks, f"model[{family_name}]", lambda: test_model_matches_eager(model, family_name))
        record_check(
            checks, f"bf16[{family_name}]", lambda: test_bf16_model_runs_no_worse_than_eager(model, family_name)
        )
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
