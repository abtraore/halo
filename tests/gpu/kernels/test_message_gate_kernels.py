#!/usr/bin/env python
"""Inkling-2-Mini's message gate kernels against the gate in fp64 and the family's eager forward, forward and
backward, over the dtypes the family runs on them and, through the entry point, fp32 projections, at sizes off the
column block and ranks off the rank tile, with inputs in the model's strides; the calls the kernels cannot serve, which
stay eager; negative controls; repeated runs; the compile count after the warm-up; and the tiny Inkling-2-Mini with the
kernels on and off, under LoRA, both checkpointing modes and FSDP2."""

import contextlib
import copy
import itertools
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model, inject_adapter_in_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.kernels import message_gate as kernels
from halo.kernels.message_gate import MAX_RANK, message_gate
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.liger.fused_modules import _native_rms_norm_class
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_message_gates
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_MESSAGE_GATE_KERNELS"
EPS = 1e-6
# A kernel output or gradient holds under this floor for its dtype or ``EAGER_ERROR_RATIO`` times what the eager
# forward loses against fp64 at the same dtypes, whichever is larger.
FLOORS = {torch.float32: 5e-6, torch.bfloat16: 4e-3}
EAGER_ERROR_RATIO = 1.5
# The tiny model's loss is one scalar, so each mode's error against the reference is a single draw, and the loss keeps
# a floor per model dtype. At 48 tokens the kernels miss the reference by 1.4e-6 on the fp32 model and 2.4e-5 on the
# bf16 one, and the eager forward by 1.1e-6 and 1.2e-5.
LOSS_FLOORS = {torch.float32: 1e-5, torch.bfloat16: 1e-4}
# What a wrongly computed gate must miss the same bound by.
CONTROL_MARGIN = 10.0
# Input, down projection and gate projection dtypes the family runs on the kernels: a bf16 run, whose gates read fp32
# attention residual outputs, and bf16 inputs.
ROUTED_DTYPES = (
    (torch.float32, torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
)
# Projections the family keeps eager, which the entry point still takes: fp32 master weights, and the release's fp32
# gate projections beside a bf16 down projection. fp32 holds the kernels' math to fp32's precision.
ENTRY_POINT_DTYPES = (
    (torch.float32, torch.float32, torch.float32),
    (torch.float32, torch.bfloat16, torch.float32),
)
# Hidden size and rank: Mini's, the tiny model's, and sizes off the 64-column block with ranks off the rank tile.
SIZES = ((2304, 64), (128, 8), (96, 24), (1104, 40))
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
# The hidden states are one query's output of a residual with one query, or with three before a full-attention layer.
HIDDEN_QUERIES = (1, 3)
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


def _gate(hidden: int, rank: int, down_dtype: torch.dtype, gate_dtype: torch.dtype) -> torch.nn.Module:
    """A frozen message gate with its projections drawn at a scale that keeps both gates off saturation: the release
    starts the gate projections at zero, which keeps the message out."""
    config = SimpleNamespace(hidden_size=hidden, loop_gate_rank=rank, rms_norm_eps=EPS)
    module = inkling2_loop_modeling.Inkling2LoopMessageGate(config).cuda()
    generator = torch.Generator(device="cuda").manual_seed(hidden * 10 + rank)
    with torch.no_grad():
        module.down_proj.weight.normal_(std=(2 * hidden) ** -0.5, generator=generator)
        module.forget_gate_proj.weight.normal_(std=rank**-0.5, generator=generator)
        module.message_gate_proj.weight.normal_(std=rank**-0.5, generator=generator)
    module.down_proj.to(down_dtype)
    module.forget_gate_proj.to(gate_dtype)
    module.message_gate_proj.to(gate_dtype)
    return module.requires_grad_(False)


def _inputs(hidden: int, rows: tuple[int, ...], dtype: torch.dtype, hidden_queries: int, zero_row: bool = False):
    """The residual outputs a gate reads its inputs from: ``[*rows, hidden_queries, hidden]`` for the hidden states and
    the message residual's ``[*rows, 4, hidden]``. With ``zero_row`` the first hidden row is zeros, which the
    weightless norm leaves at zero. That row's gradient is ``1 / sqrt(eps)`` times the down projection's input
    gradient, so it outweighs every other row of ``dhidden``. Only a case with an fp32 down projection holds it, where
    that gradient keeps fp32's precision; through a bf16 one its error is the rounding of a rank's worth of gate
    gradient, a draw that no ratio to the eager forward's own draw bounds."""
    generator = torch.Generator(device="cuda").manual_seed(hidden + hidden_queries)
    hidden_base = torch.randn(*rows, hidden_queries, hidden, generator=generator, device="cuda") * 3
    message_base = torch.randn(*rows, 4, hidden, generator=generator, device="cuda") * 2
    if zero_row:
        hidden_base[(0,) * len(rows)] = 0
    return hidden_base.to(dtype), message_base.to(dtype)


def _call(module: torch.nn.Module, hidden_base: torch.Tensor, message_base: torch.Tensor) -> torch.Tensor:
    """The gate on its inputs in the model's strides: the first query's output and the message residual's second."""
    return module(hidden_base.unbind(-2)[0], message_base.unbind(-2)[1])


def _cotangent(shape) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")


def _vjp(module: torch.nn.Module, hidden_base: torch.Tensor, message_base: torch.Tensor, mode: str) -> dict:
    """Output and input gradients of one gate call for a fixed cotangent, on fresh copies of the inputs."""
    return _vjp_of(module, *(t.detach().clone().requires_grad_() for t in (hidden_base, message_base)), mode)


def _vjp_of(module: torch.nn.Module, hidden_leaf: torch.Tensor, message_leaf: torch.Tensor, mode: str) -> dict:
    """:func:`_vjp` on the leaves themselves, in their own layout. With the knob on the call must run the kernels, so a
    silent fallback cannot pass for them."""
    with knob(mode), mock.patch.object(family, "message_gate", wraps=message_gate) as kernel:
        out = _call(module, hidden_leaf, message_leaf)
    assert kernel.call_count == (mode == "1"), f"knob {mode}: {kernel.call_count} kernel calls"
    out.backward(_cotangent(out.shape))
    return {"out": out.detach(), "dhidden": hidden_leaf.grad, "dmessage": message_leaf.grad}


def _routed(module: torch.nn.Module, hidden_base: torch.Tensor, message_base: torch.Tensor) -> dict:
    return _vjp(module, hidden_base, message_base, "1")


def _entry_point(module: torch.nn.Module, hidden_base: torch.Tensor, message_base: torch.Tensor) -> dict:
    """:func:`_vjp` of the kernel entry point itself, for projections the family keeps eager."""
    hidden_base, message_base = (t.detach().clone().requires_grad_() for t in (hidden_base, message_base))
    projections = (module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight)
    out = message_gate(hidden_base.unbind(-2)[0], message_base.unbind(-2)[1], *projections, module.norm.eps)
    out.backward(_cotangent(out.shape))
    return {"out": out.detach(), "dhidden": hidden_base.grad, "dmessage": message_base.grad}


def _reference(module: torch.nn.Module, hidden_base: torch.Tensor, message_base: torch.Tensor) -> dict:
    """The gate in fp64 from the same inputs and weights: both halves through the module's weightless norm, the down
    projection, then both gates."""
    hidden_base, message_base = (t.detach().double().requires_grad_() for t in (hidden_base, message_base))
    hidden_states, message = hidden_base.unbind(-2)[0], message_base.unbind(-2)[1]

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.norm.eps)

    gate = torch.cat([norm(hidden_states), norm(message)], dim=-1) @ module.down_proj.weight.double().T
    forget = torch.tanh(gate @ module.forget_gate_proj.weight.double().T)
    gain = torch.tanh(gate @ module.message_gate_proj.weight.double().T)
    out = (1 - forget) * hidden_states + gain * message
    out.backward(_cotangent(out.shape).double())
    return {"out": out.detach(), "dhidden": hidden_base.grad, "dmessage": message_base.grad}


def _errors(candidate: dict, reference: dict) -> dict[str, float]:
    return {name: fro_rel_err(candidate[name], ref) for name, ref in reference.items()}


def _bound(candidate: dict, eager_errors: dict[str, float], name: str) -> float:
    return max(FLOORS[candidate[name].dtype], EAGER_ERROR_RATIO * eager_errors[name])


def _assert_no_worse_than_eager(module, hidden_base, message_base, case: str, kernels=_routed) -> None:
    reference = _reference(module, hidden_base, message_base)
    eager = _errors(_vjp(module, hidden_base, message_base, "0"), reference)
    fused = kernels(module, hidden_base, message_base)
    for name, error in _errors(fused, reference).items():
        bound = _bound(fused, eager, name)
        assert error <= bound, f"{case}: {name} {error:.2e} > {bound:.2e}"


def test_kernels_match_fp64_no_worse_than_eager(dtypes, kernels=_routed):
    input_dtype, down_dtype, gate_dtype = dtypes
    for (hidden, rank), rows, hidden_queries in itertools.product(SIZES, ROW_SHAPES, HIDDEN_QUERIES):
        module = _gate(hidden, rank, down_dtype, gate_dtype)
        zero_row = down_dtype == torch.float32
        hidden_base, message_base = _inputs(hidden, rows, input_dtype, hidden_queries, zero_row)
        case = f"hidden {hidden}, rank {rank}, rows {rows}, {hidden_queries} queries, {dtypes}"
        _assert_no_worse_than_eager(module, hidden_base, message_base, case, kernels)


def test_zero_gate_projections_pass_the_hidden_states_through(dtypes, kernels=_routed):
    """With the gate projections at zero, as the release initializes them, both gates are exactly zero: the gate
    returns the hidden states and hands their cotangent back bit for bit, and nothing reaches the message. A forward
    that rounds both inputs to the projections' dtype before it mixes them fails here."""
    input_dtype, down_dtype, gate_dtype = dtypes
    module = _gate(256, 16, down_dtype, gate_dtype)
    with torch.no_grad():
        module.forget_gate_proj.weight.zero_()
        module.message_gate_proj.weight.zero_()
    hidden_base, message_base = _inputs(256, (2, 19), input_dtype, 3)
    fused = kernels(module, hidden_base, message_base)
    hidden_states = hidden_base.unbind(-2)[0]
    dhidden = torch.zeros_like(hidden_base)
    dhidden.select(-2, 0).copy_(_cotangent(hidden_states.shape))
    assert torch.equal(fused["out"], hidden_states.float()), f"{dtypes}: out"
    assert torch.equal(fused["dhidden"], dhidden), f"{dtypes}: dhidden"
    assert not fused["dmessage"].any(), f"{dtypes}: dmessage"


def test_the_liger_roles_norm_runs_on_the_kernels():
    """The loader swaps the Liger role's subclass in for the weightless norm class before it builds the model; the
    subclass normalizes on torch's fused kernel, which the kernels' own normalization stands in for."""
    module = _gate(256, 16, torch.bfloat16, torch.bfloat16)
    module.norm.__class__ = _native_rms_norm_class(type(module.norm), casting_mode="gemma")
    hidden_base, message_base = _inputs(256, (2, 19), torch.float32, 1)
    _assert_no_worse_than_eager(module, hidden_base, message_base, "liger norm")


def test_calls_the_kernels_cannot_serve_stay_eager():
    module = _gate(256, 16, torch.bfloat16, torch.bfloat16)
    hidden_base, message_base = _inputs(256, (2, 19), torch.float32, 1)
    hooked = copy.deepcopy(module)
    hooked.norm.register_forward_hook(lambda *_: None)
    weighted = copy.deepcopy(module)
    weighted.norm = inkling2_loop_modeling.Inkling2LoopRMSNorm(256, EPS).cuda()
    trained = copy.deepcopy(module)
    trained.forget_gate_proj.weight.requires_grad_(True)
    adapted = inject_adapter_in_model(
        LoraConfig(r=_LORA_RANK, target_modules=["message_gate_proj"]), copy.deepcopy(module)
    )
    wide = _gate(256, MAX_RANK + 16, torch.bfloat16, torch.bfloat16)
    fp32 = _gate(256, 16, torch.float32, torch.float32)
    pinned = _gate(256, 16, torch.bfloat16, torch.float32)
    cases = {
        "a hook on the norm": (hooked, hidden_base, message_base, contextlib.nullcontext()),
        "a weighted norm": (weighted, hidden_base, message_base, contextlib.nullcontext()),
        "a trained projection": (trained, hidden_base, message_base, contextlib.nullcontext()),
        "a LoRA adapter on a projection": (adapted, hidden_base, message_base, contextlib.nullcontext()),
        "a rank past the kernels'": (wide, hidden_base, message_base, contextlib.nullcontext()),
        "fp32 projections": (fp32, hidden_base, message_base, contextlib.nullcontext()),
        "the release's fp32 gate projections": (pinned, hidden_base, message_base, contextlib.nullcontext()),
        "fp16 inputs": (module, hidden_base.half(), message_base.half(), contextlib.nullcontext()),
        "autocast": (module, hidden_base, message_base, torch.autocast("cuda", dtype=torch.bfloat16)),
        "inputs that are tensor subclasses, as DTensors are": (
            module,
            hidden_base.as_subclass(_Subclass),
            message_base.as_subclass(_Subclass),
            contextlib.nullcontext(),
        ),
    }
    for label, (candidate, hidden_input, message_input, context) in cases.items():
        with knob("1"), context, mock.patch.object(family, "message_gate", wraps=message_gate) as kernel:
            _call(candidate, hidden_input, message_input)
        assert kernel.call_count == 0, f"{label}: the kernels ran"
    with knob("1"), mock.patch.object(family, "message_gate", wraps=message_gate) as kernel:
        _call(copy.deepcopy(module).cpu(), hidden_base.cpu(), message_base.cpu())
    assert kernel.call_count == 0, "a CPU call ran the kernels"
    # Upstream's forward raises on a message of another shape or device, and so must the patch, past the kernels.
    for label, message_input in (("shape", message_base[:1]), ("device", message_base.cpu())):
        with knob("1"), mock.patch.object(family, "message_gate", wraps=message_gate) as kernel:
            try:
                _call(module, hidden_base, message_input)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"a message of another {label} ran")
        assert kernel.call_count == 0, f"a message of another {label} reached the kernels"


def test_the_entry_point_refuses_what_it_cannot_compute():
    module = _gate(256, 16, torch.bfloat16, torch.bfloat16)
    down, forget, gain = (p.detach() for p in module.parameters())
    hidden_states, message = (t.unbind(-2)[0] for t in _inputs(256, (2, 19), torch.float32, 1))
    wide = _gate(256, MAX_RANK + 16, torch.bfloat16, torch.bfloat16)
    cases = {
        "a rank past MAX_RANK": (hidden_states, message, *(p.detach() for p in wide.parameters())),
        "a hidden size off 16": (
            hidden_states[..., :248],
            message[..., :248],
            down[:, :496],
            forget[:248],
            gain[:248],
        ),
        "gate projections in two dtypes": (hidden_states, message, down, forget, gain.float()),
        "a trained projection": (hidden_states, message, down, forget.clone().requires_grad_(), gain),
        "a message of another shape": (hidden_states, message[:1], down, forget, gain),
    }
    for label, arguments in cases.items():
        try:
            message_gate(*arguments, EPS)
        except ValueError:
            continue
        raise AssertionError(f"{label}: the entry point ran")


def test_negative_controls_fail_the_comparison():
    module = _gate(2304, 64, torch.bfloat16, torch.bfloat16)
    hidden_base, message_base = _inputs(2304, (2, 19), torch.float32, 1)
    reference = _reference(module, hidden_base, message_base)
    eager = _errors(_vjp(module, hidden_base, message_base, "0"), reference)
    fused = _vjp(module, hidden_base, message_base, "1")
    bound = max(_bound(fused, eager, name) for name in eager)
    assert max(_errors(fused, reference).values()) <= bound
    swapped = copy.deepcopy(module)
    swapped.forget_gate_proj, swapped.message_gate_proj = swapped.message_gate_proj, swapped.forget_gate_proj
    wrong = max(_errors(_vjp(swapped, hidden_base, message_base, "1"), reference).values())
    assert wrong > CONTROL_MARGIN * bound, f"swapped gates scored {wrong:.2e} against {bound:.2e}"

    def lost_gradients(ctx, grad_out):
        hidden_rows, message_rows, *_ = ctx.saved_tensors
        hidden_shape, message_shape = ctx.shapes
        return hidden_rows.new_zeros(hidden_shape), message_rows.new_zeros(message_shape), None, None, None, None

    with mock.patch.object(kernels._MessageGate, "backward", lost_gradients):
        broken = max(_errors(_vjp(module, hidden_base, message_base, "1"), reference).values())
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module = _gate(2304, 64, torch.bfloat16, torch.bfloat16)
    hidden_base, message_base = _inputs(2304, (2, 130), torch.float32, 3)
    first, second = (_vjp(module, hidden_base, message_base, "1") for _ in range(2))
    assert all(torch.equal(first[name], second[name]) for name in first)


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
    its gradient reaching it."""
    module = _gate(256, 16, torch.bfloat16, torch.bfloat16)
    hidden_base, message_base = _inputs(256, (2, 19), torch.float32, 1)
    expected = _vjp(module, hidden_base, message_base, "1")
    for layout in ("misaligned", "strided", "padded"):
        hidden_leaf, message_leaf = _off_layout(hidden_base, layout), _off_layout(message_base, layout)
        assert layout != "misaligned" or message_leaf.data_ptr() % 16, "premise: the message starts off 16 bytes"
        compiled = _compiled_binaries()
        got = _vjp_of(module, hidden_leaf, message_leaf, "1")
        assert _compiled_binaries() == compiled, f"{layout}: the call compiled its own variant"
        assert all(torch.equal(got[name], expected[name]) for name in expected), layout


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _model(dtype: torch.dtype) -> torch.nn.Module:
    """The tiny Inkling-2-Mini in ``dtype`` with its messages open and its message gates frozen in bf16, as a LoRA run
    leaves them and a bf16 run's load casts them: the kernels give the gate projections no gradient and take bf16
    ones."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    for name, param in model.named_parameters():
        if "_message_gate." in name:
            param.requires_grad_(False)
    model = model.to("cuda", dtype).train()
    for module in model.modules():
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            module.to(torch.bfloat16)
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
    """Loss and gradients of one step. With the knob on, every gate call must have run the kernels (a decoder layer's
    again in its checkpoint's recompute), so a silent fallback cannot make the modes agree."""
    model.zero_grad(set_to_none=True)
    calls = []
    handles = [
        module.register_forward_pre_hook(lambda *_: calls.append(1))
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    ]
    try:
        with knob(mode), mock.patch.object(family, "message_gate", wraps=message_gate) as kernel:
            loss = model(use_cache=False, **batch).loss
            loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    expected = len(calls) if mode == "1" else 0
    assert calls and kernel.call_count == expected, f"knob {mode}: {kernel.call_count} of {len(calls)} on the kernels"
    grads = {n: p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for n, p in model.named_parameters()}
    return loss.item(), {n: g.detach().clone() for n, g in grads.items() if g is not None}


def _worst_error(grads: dict, expected: dict) -> tuple[str, float]:
    assert grads.keys() == expected.keys(), sorted(grads.keys() ^ expected.keys())
    errors = {n: fro_rel_err(grads[n], g) for n, g in expected.items() if g.norm() > 0}
    worst = max(errors, key=errors.get)
    return worst, errors[worst]


def _together_error(grads: dict, expected: dict) -> float:
    """One relative error over every gradient at once, which a parameter whose terms nearly cancel cannot dominate."""
    names = sorted(expected)
    return fro_rel_err(
        torch.cat([grads[name].double().flatten() for name in names]),
        torch.cat([expected[name].double().flatten() for name in names]),
    )


def _with_fp32_gates(model) -> torch.nn.Module:
    """A copy of ``model`` with its gate projections in fp32, which the family runs eagerly: the same weights at
    fp32's precision, the reference both modes are measured against."""
    reference = copy.deepcopy(model)
    for module in reference.modules():
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            module.float()
    return reference


def _assert_no_worse_than_eager_in(model, batch: dict, reference_loss: float, reference: dict, label: str) -> None:
    """With the kernels on, the loss, all gradients together and the worst gradient stray from the reference no further
    than ``EAGER_ERROR_RATIO`` times with them off, or for the loss and the worst gradient, which one value sets, a
    floor. Both modes round the bf16 projections' sums at their own points, and a gradient made of terms that nearly
    cancel moves far on either (at 512 tokens the two modes' gradients of one residual query differ by 0.29), so the
    worst gradient is held to eager's worst rather than parameter by parameter."""
    eager_loss, eager = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1")
    loss_bound = max(
        LOSS_FLOORS[model.dtype], EAGER_ERROR_RATIO * abs(eager_loss - reference_loss) / abs(reference_loss)
    )
    loss_error = abs(loss - reference_loss) / abs(reference_loss)
    assert loss_error <= loss_bound, f"{label}: loss {loss_error:.2e} > {loss_bound:.2e}"
    together = _together_error(grads, reference)
    together_bound = EAGER_ERROR_RATIO * _together_error(eager, reference)
    assert together <= together_bound, f"{label}: all gradients {together:.2e} > {together_bound:.2e}"
    name, error = _worst_error(grads, reference)
    bound = max(FLOORS[torch.bfloat16], EAGER_ERROR_RATIO * _worst_error(eager, reference)[1])
    assert error <= bound, f"{label}: {name} {error:.2e} > {bound:.2e}"


def _assert_models_agree(model, batch: dict, label: str) -> None:
    reference_loss, reference = _loss_and_grads(_with_fp32_gates(model), batch, "0")
    _assert_no_worse_than_eager_in(model, batch, reference_loss, reference, label)


def test_model_matches_eager(model):
    _assert_models_agree(model, _batch(model), "model")


def test_lora_gradients_flow_through_the_kernels(model):
    targets = TINY_MOE_FAMILIES["inkling2_loop_text"].attention_targets
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=_LORA_RANK, target_modules=list(targets)))
    batch = _batch(peft_model)
    _, grads = _loss_and_grads(peft_model, batch, "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and any(g.abs().sum() > 0 for g in adapters.values()), "no adapter gradient"
    assert not any("_message_gate." in n for n in grads), "a frozen gate projection got a gradient"
    _assert_models_agree(peft_model, batch, "lora")


def test_checkpointing_runs_no_worse_than_eager(model, reentrant):
    """Under gradient checkpointing, whose recompute runs each gate forward again, against the plain model with fp32
    gate projections. A reentrant checkpoint's backward moves the gradients off a plain run's by itself, with the loss
    unchanged: by 6.3e-7 with fp32 gate projections, and with bf16 ones by 6.0e-4 eagerly and 2.4e-4 on the kernels.
    A non-reentrant checkpoint matches a plain run bit for bit, in both modes."""
    batch = _batch(model)
    reference_loss, reference = _loss_and_grads(_with_fp32_gates(model), batch, "0")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    try:
        _assert_no_worse_than_eager_in(model, batch, reference_loss, reference, f"reentrant={reentrant}")
    finally:
        model.gradient_checkpointing_disable()


def test_fsdp2_matches_a_plain_run(model):
    """Each layer's pre-forward hook hands its gates plain parameters, which the kernels read; a reshard between
    forward and backward refills the projections they saved. The bf16 model under a bf16 policy, which leaves the
    gates' projections in bf16 for the kernels, measured against the plain model with fp32 gate projections."""
    batch = _batch(model)
    reference_loss, reference = _loss_and_grads(_with_fp32_gates(model), batch, "0")
    sharded = copy.deepcopy(model)
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(sharded, DeviceMesh("cuda", [0]), policy, False, IdentityParamSet())
    gates = [m for m in sharded.modules() if isinstance(m, inkling2_loop_modeling.Inkling2LoopMessageGate)]
    assert gates and all(isinstance(g.down_proj.weight, DTensor) for g in gates), "premise: the gates are sharded"
    _assert_no_worse_than_eager_in(sharded, batch, reference_loss, reference, "fsdp2")


def test_no_compile_after_the_warm_up(model):
    _clear_kernel_caches()
    with knob("1"):
        warm_message_gates(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for length in SEQUENCE_LENGTHS:
        _loss_and_grads(model, _batch(model, length), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = {
            name: p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("rows", "hidden", "rank")
        }
        assert len(sizes) == 3 and not any(p.is_constexpr for p in sizes.values()), f"{fn.__name__} compiles per size"
        assert sizes["rows"].do_not_specialize, f"{fn.__name__} specializes on the row count"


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


@gpu_test_main(exact_world_size=1, prefix="message_gate_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtypes in ROUTED_DTYPES:
        record_check(checks, f"matches_fp64{dtypes}", lambda: test_kernels_match_fp64_no_worse_than_eager(dtypes))
        record_check(
            checks, f"zero_gates{dtypes}", lambda: test_zero_gate_projections_pass_the_hidden_states_through(dtypes)
        )
    for dtypes in ENTRY_POINT_DTYPES:
        record_check(
            checks,
            f"entry_point_matches_fp64{dtypes}",
            lambda: test_kernels_match_fp64_no_worse_than_eager(dtypes, _entry_point),
        )
        record_check(
            checks,
            f"entry_point_zero_gates{dtypes}",
            lambda: test_zero_gate_projections_pass_the_hidden_states_through(dtypes, _entry_point),
        )
    record_check(checks, "liger_norm", test_the_liger_roles_norm_runs_on_the_kernels)
    record_check(checks, "unserved_calls", test_calls_the_kernels_cannot_serve_stay_eager)
    record_check(checks, "refused_calls", test_the_entry_point_refuses_what_it_cannot_compute)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "off_layout", test_inputs_off_the_compiled_layout_run_as_their_copy)
    model = _model(torch.float32)
    record_check(checks, "model", lambda: test_model_matches_eager(model))
    record_check(checks, "lora", lambda: test_lora_gradients_flow_through_the_kernels(model))
    for reentrant in (True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: test_checkpointing_runs_no_worse_than_eager(model, reentrant),
        )
    bf16 = _model(torch.bfloat16)
    record_check(checks, "fsdp2", lambda: test_fsdp2_matches_a_plain_run(bf16))
    record_check(checks, "no_compile_after_warm_up", lambda: test_no_compile_after_the_warm_up(bf16))
    record_check(checks, "no_warm_up_compiles", lambda: test_a_removed_warm_up_is_caught_by_the_count(bf16))
    record_check(
        checks, "finalizing_warms", lambda: test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step(bf16)
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
