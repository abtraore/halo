"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router at the run dtype,
the weightless norm on torch's fused kernel, the compact relative logits ``inkling2_relative_flex`` reads, short
convolutions whose taps stop at each packed document's start, the attention output's sigmoid gate on the fused GLU
kernels, and Triton kernels, each behind a ``HALO_*_KERNELS`` knob, for the short convolutions, the L2 clips and Mini's
message gates, which otherwise run eagerly, and for the attention residuals, which otherwise run as matmuls."""

from __future__ import annotations

import functools
import itertools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.attention_residual import (
    MAX_QUERIES,
    MAX_STATES,
    attention_residual,
    warm_attention_residual_kernels,
)
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.l2_clip import l2_clip, warm_l2_clip_kernels
from halo.kernels.message_gate import MAX_RANK, message_gate, warm_message_gate_kernels
from halo.kernels.short_convolution import (
    dynamic_short_convolution,
    short_convolution,
    warm_dynamic_short_convolution_kernels,
    warm_short_convolution_kernels,
)
from halo.log import warn_once
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD = inkling2_modeling.Inkling2GatedOutputProjection.forward
UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD = inkling2_loop_modeling.Inkling2LoopGatedOutputProjection.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_ATTENTION_RESIDUALS = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
_GATED_OUTPUT_PROJECTIONS = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)
_SIGMOID_GATE = GluCombine.sigmoid()
_L2_CLIPS = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SHORT_CONVOLUTIONS = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
_DYNAMIC_SHORT_CONVOLUTIONS = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)
_SCALED_L2_CLIPS = (inkling2_modeling.Inkling2ScaledL2Clip, inkling2_loop_modeling.Inkling2LoopScaledL2Clip)
_LOG_SCALED_L2_CLIPS = (
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_LOG_SCALES = (inkling2_modeling.Inkling2LogScale, inkling2_loop_modeling.Inkling2LoopLogScale)
_KEY_VALUE_PROJECTIONS = (
    inkling2_modeling.Inkling2KeyValueProjection,
    inkling2_loop_modeling.Inkling2LoopKeyValueProjection,
)
# The release's weightless norms.
_WEIGHTLESS_NORMS = (inkling2_modeling.Inkling2UnweightedRMSNorm, inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm)
# The dtypes the residual and L2 clip kernels take their states in.
_STATE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GATE_INPUT_DTYPES = (torch.bfloat16, torch.float32)
# The reason of a call off CUDA, empty, or with shapes or devices upstream's forward rejects: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA, empty or misshapen input"
_warned_fallbacks: set[tuple[str, str]] = set()


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _weightless_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """The release's weightless RMSNorm on torch's fused ``rms_norm``, which rounds differently from the release's
    eager fp32 chain."""
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), eps=self.eps)


def uses_attention_residual_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_ATTENTION_RESIDUAL_KERNELS", True)


def uses_message_gate_kernels() -> bool:
    """Read per call, as :func:`uses_attention_residual_kernels`."""
    return env_flag("HALO_MESSAGE_GATE_KERNELS", True)


def uses_l2_clip_kernels() -> bool:
    """Read per call, as :func:`uses_attention_residual_kernels`."""
    return env_flag("HALO_L2_CLIP_KERNELS", True)


def uses_short_convolution_kernels() -> bool:
    """Read per call, as :func:`uses_attention_residual_kernels`."""
    return env_flag("HALO_SHORT_CONVOLUTION_KERNELS", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _norm_unfusable_reason(norm: nn.Module) -> str | None:
    """Why a kernel cannot normalize in place of ``norm``, or ``None`` for the release's weightless norm holding nothing
    and without hooks."""
    if not isinstance(norm, _WEIGHTLESS_NORMS):
        return f"the norm {type(norm).__name__} in place of the release's weightless one"
    if any(True for _ in itertools.chain(norm.parameters(), norm.buffers())):
        return "a weightless norm that holds a parameter or buffer"
    if _has_hooks(norm):
        return "a forward or backward hook on the norm"
    return None


def _is_fusable(reason: str | None, fallback: str) -> bool:
    """``True`` where a call has no ``reason`` to stay off its kernels. Otherwise logs ``fallback``, a message with one
    ``%s`` for the reason, once per reason on rank 0 (never for the expected fallback), and returns ``False``."""
    if reason is None:
        return True
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(logger, _warned_fallbacks, (fallback, reason), fallback, reason)
    return False


def _query_count(query: torch.Tensor) -> int:
    """How many queries a residual's call attends with: a block residual holds one ``[hidden]`` query or a
    ``[queries, hidden]`` stack, the message residual a ``[queries, hidden]`` stack per looped layer."""
    return query.shape[-2] if query.dim() > 1 else 1


def _residual_unfusable_reason(module: nn.Module, block_states: torch.Tensor, partial: torch.Tensor) -> str | None:
    """Why the residual kernels cannot run this call, or ``None``: the module's norm and query first, then the call's
    states."""
    query = module.query
    reason = _norm_unfusable_reason(module.norm)
    if reason is not None:
        return reason
    # A DTensor is a subclass of Tensor, which this module does not import to test for.
    if type(query) is not nn.Parameter:
        return "a query that is not a plain tensor, as a sharded DTensor is"
    if not partial.is_cuda or partial.numel() == 0:
        return _EXPECTED_FALLBACK
    if (
        block_states.shape[:-2] != partial.shape[:-1]
        or not block_states.shape[-1] == partial.shape[-1] == query.shape[-1]
        or not block_states.device == partial.device == query.device
    ):
        return _EXPECTED_FALLBACK  # upstream's forward raises
    if type(block_states) is not torch.Tensor or type(partial) is not torch.Tensor:
        return "states that are not plain tensors, as DTensors are"
    if block_states.dtype not in _STATE_DTYPES or partial.dtype not in _STATE_DTYPES:
        return f"states in {block_states.dtype} and {partial.dtype} (bf16, fp16 or fp32)"
    if torch.is_autocast_enabled(partial.device.type):
        return "an active autocast, under which the matmuls run in its dtype"
    states, count = block_states.shape[-2] + 1, _query_count(query)
    if states > MAX_STATES or count > MAX_QUERIES:
        return f"{states} states and {count} queries, past the kernels' {MAX_STATES} and {MAX_QUERIES}"
    return None


def is_attention_residual_fusable(module: nn.Module, block_states: torch.Tensor, partial: torch.Tensor) -> bool:
    """Whether an attention residual runs this call on the kernels: the knob is on, the norm is the release's weightless
    one, holds nothing and has no hook, the query is a plain parameter, and the states are plain bf16, fp16 or fp32 CUDA
    tensors outside autocast, at most ``MAX_STATES`` of them (the partial one included) for at most ``MAX_QUERIES``
    queries. Frozen and trained queries both run on the kernels. A call that the knob would take but that cannot run
    logs its reason once on rank 0."""
    if not uses_attention_residual_kernels():
        return False
    return _is_fusable(
        _residual_unfusable_reason(module, block_states, partial),
        "Inkling 2's attention residuals run as matmuls where they have %s.",
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states: on the attention residual kernels where the call can run on
    them (:func:`is_attention_residual_fusable`), else as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times the
    matmuls' peak at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family,
    the same two matmuls."""
    if is_attention_residual_fusable(self, block_states, partial_block_states):
        queries = self.query.float().view(-1, partial_block_states.shape[-1])
        return attention_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    # Viewed after the norm: the backward runs the later of two ready nodes first, so it adds the queries' gradient to
    # the parameter's before the norm's backward allocates, where a view made first would hold it through that peak.
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """Upstream's ``linear(sigmoid(gate_proj(hidden_states)) * attn_output)``, the sigmoid and the product in fp32 and
    rounded to the attention output's dtype. The fused GLU kernels' sigmoid combine computes them in one launch each
    way where the gate and the attention output are plain tensors of one shape and dtype, as a run's are; its eager
    form, on the CPU or under ``HALO_FUSED_GLU=0``, is upstream's."""
    gate = self.gate_proj(hidden_states)
    if (
        type(gate) is torch.Tensor
        and type(attn_output) is torch.Tensor
        and gate.dtype == attn_output.dtype
        and gate.shape == attn_output.shape
    ):
        return self.linear(_SIGMOID_GATE(gate, attn_output))
    return self.linear((attn_output.float() * torch.sigmoid(gate.float())).to(attn_output.dtype))


def _scale_unfusable_reason(scale: torch.Tensor) -> str | None:
    # A DTensor is a subclass of Tensor, which this module does not import to test for.
    if type(scale) is not nn.Parameter:
        return "a scale that is not a plain tensor, as a sharded DTensor is"
    if scale.requires_grad:
        return "a trained scale, whose gradient the kernels do not compute"
    if scale.dtype not in _STATE_DTYPES:
        return f"a scale in {scale.dtype} (bf16, fp16 or fp32)"
    return None


def _clip_states_unfusable_reason(
    states: torch.Tensor, scale: torch.Tensor | None, position_ids: torch.Tensor | None
) -> str | None:
    if not states.is_cuda or states.numel() == 0:
        return _EXPECTED_FALLBACK
    if type(states) is not torch.Tensor:
        return "states that are not plain tensors, as DTensors are"
    if states.dtype not in _STATE_DTYPES:
        return f"states in {states.dtype} (bf16, fp16 or fp32)"
    if scale is not None:
        if scale.device != states.device:
            return _EXPECTED_FALLBACK  # upstream's forward raises
        # Upstream broadcasts the states against the scale, which would give them a shape of the scale's.
        if states.dim() < 2 or tuple(states.shape[-2:]) != tuple(scale.shape):
            return "states whose heads and width are not the scale's shape"
    if position_ids is not None:
        if position_ids.device != states.device:
            return _EXPECTED_FALLBACK  # upstream's forward raises
        # Upstream broadcasts the position ids against the tokens, which would take a larger shape from them.
        tokens = states.shape[:-2]
        if position_ids.dim() > len(tokens) or any(
            size not in (1, token) for size, token in zip(reversed(position_ids.shape), reversed(tokens), strict=False)
        ):
            return "position ids that do not broadcast to the states' tokens"
    return None


def _clip_unfusable_reason(module: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None) -> str | None:
    """Why the L2 clip kernels cannot run this call of ``module``, or ``None``: a log-scaled clip's own clip and log
    scale, which the kernels replace with their release's math, then the scale, then the call's states and position
    ids. The scaled clip takes no position."""
    scale = None
    if isinstance(module, _LOG_SCALED_L2_CLIPS):
        clip, log_scale = module.l2_clip, module.log_scale
        if type(clip) not in _L2_CLIPS or type(log_scale) not in _LOG_SCALES:
            return f"the {type(clip).__name__} and {type(log_scale).__name__} in place of the release's clip and log scale"
        if _has_hooks(clip) or _has_hooks(log_scale):
            return "a forward or backward hook on the clip or the log scale"
        if position_ids is None:
            return _EXPECTED_FALLBACK  # upstream's forward raises
        scale = module.scale
    elif isinstance(module, _SCALED_L2_CLIPS):
        scale, position_ids = module.scale, None
    else:
        position_ids = None
    if scale is not None:
        reason = _scale_unfusable_reason(scale)
        if reason is not None:
            return reason
    return _clip_states_unfusable_reason(states, scale, position_ids)


def is_l2_clip_fusable(module: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None = None) -> bool:
    """Whether an L2 clip, scaled L2 clip or log-scaled L2 clip runs this call on the kernels: the knob is on, the
    states are plain bf16, fp16 or fp32 CUDA tensors, a scale is a frozen plain parameter shaped as their heads, the
    position ids broadcast to their tokens, and a log-scaled clip holds the release's clip and log scale, without
    hooks. A call that the knob would take but that cannot run logs its reason once on rank 0."""
    if not uses_l2_clip_kernels():
        return False
    return _is_fusable(
        _clip_unfusable_reason(module, states, position_ids), "Inkling 2's L2 clips run eagerly where they have %s."
    )


def _log_scales(log_scale: nn.Module, position_ids: torch.Tensor) -> torch.Tensor:
    """Each token's ``1 + alpha * log(max((position + 1) / n_floor, 1))`` in fp32, in the operations upstream's log
    scale runs, so the kernels scale by the same bits."""
    return 1.0 + log_scale.log_scaling_alpha * torch.log(
        ((position_ids + 1).float() / log_scale.log_scaling_n_floor).clamp(min=1.0)
    )


def _clip_on_kernels(module: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None) -> torch.Tensor:
    if isinstance(module, _LOG_SCALED_L2_CLIPS):
        token_scales = _log_scales(module.log_scale, position_ids)
        return l2_clip(states, module.l2_clip.threshold, module.scale, token_scales)
    return l2_clip(states, module.threshold, module.scale if isinstance(module, _SCALED_L2_CLIPS) else None)


def _l2_clip_forward(upstream):
    """Upstream's L2 clip, the keys' and a log-scaled clip's own, on the L2 clip kernels where the call can run on them
    (:func:`is_l2_clip_fusable`)."""

    def forward(self, hidden_states):
        if is_l2_clip_fusable(self, hidden_states):
            return _clip_on_kernels(self, hidden_states, None)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """Upstream's scaled or log-scaled clip of the queries or relative states, on the L2 clip kernels where the call
    can run on them (:func:`is_l2_clip_fusable`)."""

    def forward(self, hidden_states, position_ids=None):
        if is_l2_clip_fusable(self, hidden_states, position_ids):
            return _clip_on_kernels(self, hidden_states, position_ids)
        return upstream(self, hidden_states, position_ids)

    return forward


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _gate_unfusable_reason(module: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> str | None:
    """Why the message gate kernels cannot run this call, or ``None``: the module's norm and projections first, then
    the call's inputs."""
    reason = _norm_unfusable_reason(module.norm)
    if reason is not None:
        return reason
    projections = (module.down_proj, module.forget_gate_proj, module.message_gate_proj)
    # The kernels read the weights directly, past whatever a subclass, an adapter or a hook would add to the call.
    if any(type(linear) is not nn.Linear or _has_hooks(linear) or linear.bias is not None for linear in projections):
        return "a projection that is not a plain linear without bias or hooks, as an adapter makes it"
    down, forget, gain = (linear.weight for linear in projections)
    if any(type(weight) is not nn.Parameter for weight in (down, forget, gain)):
        return "a projection weight that is not a plain tensor, as a sharded DTensor is"
    if down.requires_grad or forget.requires_grad or gain.requires_grad:
        return "a trained projection, whose gradient the kernels do not compute"
    # A bf16 run casts the release's fp32 projections to bf16. fp32 ones run faster eagerly than on the kernels at
    # 1,024 tokens on an RTX 5090, tf32x3 dots included.
    if {down.dtype, forget.dtype, gain.dtype} != {torch.bfloat16}:
        return f"projections in {down.dtype}, {forget.dtype} and {gain.dtype} (the kernels take bf16 ones)"
    hidden, rank = forget.shape[0], down.shape[0]
    if hidden % 16 or rank > MAX_RANK:
        return f"a hidden size of {hidden} and a rank of {rank} (a multiple of 16, at most {MAX_RANK})"
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return _EXPECTED_FALLBACK
    if (
        hidden_states.shape != message.shape
        or hidden_states.shape[-1] != hidden
        or tuple(down.shape) != (rank, 2 * hidden)
        or tuple(gain.shape) != (hidden, rank)
        or not hidden_states.device == message.device == down.device == forget.device == gain.device
    ):
        return _EXPECTED_FALLBACK  # upstream's forward raises
    if type(hidden_states) is not torch.Tensor or type(message) is not torch.Tensor:
        return "inputs that are not plain tensors, as DTensors are"
    if hidden_states.dtype not in _GATE_INPUT_DTYPES or message.dtype not in _GATE_INPUT_DTYPES:
        return f"inputs in {hidden_states.dtype} and {message.dtype} (bf16 or fp32)"
    if torch.is_autocast_enabled(hidden_states.device.type):
        return "an active autocast, under which the projections run in its dtype"
    return None


def is_message_gate_fusable(module: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> bool:
    """Whether a message gate runs this call on the kernels: the knob is on, the norm is the release's weightless one,
    holds nothing and has no hook, the three projections are plain frozen bf16 linears without bias or hook, and the
    inputs are plain bf16 or fp32 CUDA tensors outside autocast, with a hidden size that is a multiple of 16 and a rank
    of at most ``MAX_RANK``. A call that the knob would take but that cannot run logs its reason once on rank 0."""
    if not uses_message_gate_kernels():
        return False
    return _is_fusable(
        _gate_unfusable_reason(module, hidden_states, message),
        "Inkling-2-Mini's message gates run eagerly where they have %s.",
    )


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``: on the message gate kernels where the call can run
    on them (:func:`is_message_gate_fusable`), else eagerly. Upstream runs the two gate projections on fp32 inputs
    against the weights it pins to fp32, which the run dtype casts."""
    if is_message_gate_fusable(self, hidden_states, message):
        return message_gate(
            hidden_states,
            message,
            self.down_proj.weight,
            self.forget_gate_proj.weight,
            self.message_gate_proj.weight,
            self.norm.eps,
        )
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    gain = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget) * hidden_states + gain * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if is_attention_residual_fusable(self, block_states, partial_block_states):
        return attention_residual(
            block_states, partial_block_states, self.query[loop_layer_idx].float(), self.norm.eps
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent], stored in that order:
        # FlexAttention returns the logits' gradient in their layout, and the matmul's backward would copy a transposed
        # one. matmul folds the copied states into one mm, as it folds upstream's, and returns the logits as a tensor
        # of their own: the compiled attention guards on its inputs' bases, and the warm-up's logits have none. A
        # clone, as contiguous() keeps a one-token row's transposed strides, which matmul runs as a bmm where proj is
        # frozen.
        return relative_states.transpose(1, 2).clone(memory_format=torch.contiguous_format) @ self.proj

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _weight_unfusable_reason(weight: torch.Tensor) -> str | None:
    """Why the kernels cannot read a convolution's ``weight``, or ``None`` for a frozen plain parameter in bf16, fp16 or
    fp32."""
    # A DTensor is a subclass of Tensor, which this module does not import to test for.
    if type(weight) is not nn.Parameter:
        return "a weight that is not a plain tensor, as a sharded DTensor is"
    if weight.requires_grad:
        return "a trained weight, whose gradient the kernels do not compute"
    if weight.dtype not in _STATE_DTYPES:
        return f"a weight in {weight.dtype} (bf16, fp16 or fp32)"
    return None


def _states_unfusable_reason(weight: torch.Tensor, states: torch.Tensor, seq_idx: torch.Tensor | None) -> str | None:
    """Why the kernels cannot convolve the call's ``states``, or ``None`` for plain bf16, fp16 or fp32 CUDA states of
    ``[batch, tokens, channels]`` on the weight's device, without ``seq_idx``."""
    if seq_idx is not None:
        return "seq_idx, where the kernels read document starts from the position ids"
    if not states.is_cuda or states.numel() == 0 or states.dim() != 3 or weight.device != states.device:
        return _EXPECTED_FALLBACK
    if type(states) is not torch.Tensor:
        return "states that are not plain tensors, as DTensors are"
    if states.dtype not in _STATE_DTYPES:
        return f"states in {states.dtype} (bf16, fp16 or fp32)"
    return None


def _mask_and_positions_unfusable_reason(
    module: nn.Module, states: torch.Tensor, conv_mask: torch.Tensor | None
) -> str | None:
    """Why the kernels cannot take the call's padding mask or the position ids the decoder layer set on ``module``, or
    ``None``."""
    if conv_mask is not None and (
        conv_mask.dim() != 2
        or conv_mask.device != states.device
        or conv_mask.shape[0] not in (1, states.shape[0])
        or conv_mask.shape[1] not in (1, states.shape[1])
    ):
        return _EXPECTED_FALLBACK  # upstream's forward raises, or broadcasts the states to the mask's rows
    positions = getattr(module, "document_positions", None)
    if (
        positions is None
        or positions.dim() != 2
        or positions.shape[-1] != states.shape[1]
        or positions.shape[0] not in (1, states.shape[0])
        or positions.device != states.device
    ):
        return "no position ids of one row or one per row on the states' device from the decoder layer"
    return None


def _convolution_unfusable_reason(
    module: nn.Module, states: torch.Tensor, conv_mask: torch.Tensor | None, seq_idx: torch.Tensor | None
) -> str | None:
    """Why the static short convolution kernels cannot run this call of ``module``, or ``None``: the weight first, then
    the call's states, padding mask and positions."""
    weight = module.conv1d.weight
    if module.conv1d.bias is not None:
        return "a bias, which the release's convolutions do not hold"
    reason = _weight_unfusable_reason(weight) or _states_unfusable_reason(weight, states, seq_idx)
    if reason is not None:
        return reason
    if tuple(weight.shape) != (states.shape[-1], 1, module.conv_kernel_size):
        return _EXPECTED_FALLBACK  # upstream's forward raises
    if states.shape[-1] % 8 or not 2 <= module.conv_kernel_size <= 4:
        return _EXPECTED_FALLBACK  # the causal_conv1d package upstream calls refuses the width or the tap count
    if states.stride(-1) != 1 or (states.dtype == torch.float32 and conv_mask is None and not states.is_contiguous()):
        # The package sums the backward of states stored channels first in another order. It reads unmasked fp32
        # states as they are, and refuses some of their strides.
        return _EXPECTED_FALLBACK
    return _mask_and_positions_unfusable_reason(module, states, conv_mask)


def is_short_convolution_fusable(
    module: nn.Module, states: torch.Tensor, conv_mask: torch.Tensor | None = None, seq_idx: torch.Tensor | None = None
) -> bool:
    """Whether a static short convolution runs this call on the kernels: the knob is on, the weight is a frozen plain
    parameter without bias, the states are plain bf16, fp16 or fp32 CUDA tensors of ``[batch, tokens, channels]`` with
    their channels contiguous, the padding mask, if any, broadcasts to ``[batch, tokens]``, no ``seq_idx`` is given,
    upstream's package takes the call and the decoder layer set the call's position ids on the states' device. A call
    that the knob would take but that cannot run logs its reason once on rank 0.

    The kernels stop a tap at a position below its lag on every row. The eager path does the same on one row, and on
    several rows convolves each row whole once the family has refused rows that restart at 0. The two part only on a
    row whose position ids drop below a token's index without a 0, which neither Halo's collators nor upstream's
    default position ids write."""
    if not uses_short_convolution_kernels():
        return False
    return _is_fusable(
        _convolution_unfusable_reason(module, states, conv_mask, seq_idx),
        "Inkling 2's static short convolutions run eagerly where they have %s.",
    )


def _dynamic_convolution_unfusable_reason(
    module: nn.Module, states: torch.Tensor, conv_mask: torch.Tensor | None, seq_idx: torch.Tensor | None
) -> str | None:
    """Why the dynamic short convolution kernels cannot run this call of ``module``, or ``None``: the static weight
    first, then the call's states, padding mask and positions. The per-token weights come from the call's projection,
    which :func:`_dynamic_weights_unfusable_reason` checks once it has run."""
    weight = module.static_weight
    reason = _weight_unfusable_reason(weight) or _states_unfusable_reason(weight, states, seq_idx)
    if reason is not None:
        return reason
    kernel_size = module.conv_kernel_size
    if (
        kernel_size < 1
        or tuple(weight.shape) != (kernel_size, states.shape[-1])
        or states.shape[-1] % module.num_heads
    ):
        return _EXPECTED_FALLBACK  # upstream's forward raises
    if kernel_size > 4:
        return f"{kernel_size} taps, where the kernels sum at most 4 in torch's order"
    return _mask_and_positions_unfusable_reason(module, states, conv_mask)


def _dynamic_weights_unfusable_reason(
    module: nn.Module, states: torch.Tensor, dynamic_weights: torch.Tensor
) -> str | None:
    """Why the kernels cannot take the per-token weights ``module``'s projection returned for this call, or ``None`` for
    plain bf16, fp16 or fp32 tensors of ``[batch, tokens, heads * taps]``."""
    if dynamic_weights.shape != (*states.shape[:2], module.num_heads * module.conv_kernel_size):
        return _EXPECTED_FALLBACK  # upstream's forward reshapes them or raises
    if dynamic_weights.device != states.device:
        return _EXPECTED_FALLBACK  # upstream's forward raises
    if type(dynamic_weights) is not torch.Tensor or dynamic_weights.dtype not in _STATE_DTYPES:
        return "per-token weights that are not plain bf16, fp16 or fp32 tensors"
    return None


_DYNAMIC_FALLBACK = "Inkling 2's dynamic short convolutions run eagerly where they have %s."


def is_dynamic_short_convolution_fusable(
    module: nn.Module, states: torch.Tensor, conv_mask: torch.Tensor | None = None, seq_idx: torch.Tensor | None = None
) -> bool:
    """Whether a dynamic short convolution can run this call on the kernels, as :func:`is_short_convolution_fusable`
    decides for a static one: the knob is on, the static weight is a frozen plain parameter of ``[taps, channels]`` with
    at most 4 taps, the heads split the channels, and the states, padding mask, ``seq_idx`` and position ids pass the
    static convolution's checks, without its package's limits on the width and the layout. The per-token weights the
    call's projection returns must be plain bf16, fp16 or fp32 tensors too. A call that cannot run logs its reason once
    on rank 0.

    On every row the kernels sum each token's taps in the order of upstream's torch operations and stop a tap at a
    position below its lag, as the eager path, which zeroes those taps' weights on a packed row, does."""
    if not uses_short_convolution_kernels():
        return False
    return _is_fusable(_dynamic_convolution_unfusable_reason(module, states, conv_mask, seq_idx), _DYNAMIC_FALLBACK)


def _short_convolution_forward(upstream):
    """On the short convolution kernels where the call can run on them (:func:`is_short_convolution_fusable`), each
    document of a packed row convolved alone. Otherwise, on a packed row, the upstream convolution less the taps that
    reach into the previous document, and on a row holding one document the upstream forward. The subtraction cannot
    take back an inf or NaN the whole row's convolution summed, so there a non-finite state before a document start
    also reaches the next document's first outputs."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and is_short_convolution_fusable(self, hidden_states, conv_mask, kwargs.get("seq_idx")):
            weight = self.conv1d.weight.squeeze(1)
            return short_convolution(hidden_states, weight, self.document_positions, conv_mask)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On the short convolution kernels where the call can run on them (:func:`is_dynamic_short_convolution_fusable`),
    each document of a packed row convolved alone. Otherwise, on a packed row, the upstream convolution with each tap
    reading +0 where it would reach into the previous document, as upstream's padding before a row, and on a row
    holding one document the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        seq_idx = kwargs.get("seq_idx")
        if cache is None and is_dynamic_short_convolution_fusable(self, hidden_states, conv_mask, seq_idx):
            # The weights' check reads the projection's output, so a call it refuses projects again on the eager path,
            # and a dropout on the projection draws its mask twice there.
            dynamic_weights = self.weight_proj(dynamic_input)
            reason = _dynamic_weights_unfusable_reason(self, hidden_states, dynamic_weights)
            if _is_fusable(reason, _DYNAMIC_FALLBACK):
                positions = self.document_positions
                return dynamic_short_convolution(
                    hidden_states, dynamic_weights, self.static_weight, positions, conv_mask
                )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position. A
        # token's own tap reads the token itself, so it stays at any position, as on the static convolutions' path.
        # A tap that would reach into the previous document reads +0, so no state, inf or NaN included, and no
        # gradient crosses a document start, and each zero product takes the sign upstream's padding gives it.
        positions = self.document_positions[0].clamp(min=0)
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        windows = torch.where(reach[None, :, None, None, :], windows, 0.0)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _run_dtypes(model: nn.Module) -> set[torch.dtype]:
    """The dtypes a step can hand the residuals their block states in: the input embeddings', and the dtype the model
    was loaded in, which differs where fp32 master weights keep the embeddings in fp32 and FSDP2 computes in it."""
    loaded = getattr(model.config, "dtype", None)
    return {model.get_input_embeddings().weight.dtype} | ({loaded} if loaded in _STATE_DTYPES else set())


def attention_residual_layouts(model: nn.Module) -> set[tuple]:
    """``(device, block dtype, partial dtype, hidden size, most states, queries)`` of each attention residual of
    ``model``. The block states and most partial states come in the run dtype (:func:`_run_dtypes`); the one-query
    residual before each MLP reads the fp32 residual stream. A model has one block state per
    ``n_layers_per_attn_res_block`` layers, and the residual after the last layer reads them all plus its partial
    state."""
    residuals = [module for module in model.modules() if isinstance(module, _ATTENTION_RESIDUALS)]
    if not residuals:
        return set()
    run_dtypes = _run_dtypes(model)
    layouts = set()
    for module, run_dtype in itertools.product(residuals, run_dtypes):
        query, config = module.query, module.config
        queries = _query_count(query)
        most_states = math.ceil(config.num_hidden_layers / config.n_layers_per_attn_res_block) + 1
        for partial_dtype in {run_dtype, torch.float32} if queries == 1 else {run_dtype}:
            layouts.add((query.device, run_dtype, partial_dtype, query.shape[-1], most_states, queries))
    return layouts


def warm_attention_residuals(model: nn.Module) -> None:
    """Compile the kernels each CUDA attention residual of ``model`` runs, so no step compiles one where the model is
    on its GPU when it loads; a model loaded on the CPU compiles them in its first step. Rank-local, no collective; a
    no-op with the knob off."""
    if not uses_attention_residual_kernels() or not torch.cuda.is_available():
        return
    for device, *layout in sorted(attention_residual_layouts(model), key=str):
        if device.type == "cuda":
            warm_attention_residual_kernels(device, *layout)


def gated_output_projection_layouts(model: nn.Module) -> set[tuple]:
    """``(device, dtype, width)`` of each attention output gate of ``model``: the gate projection's output and the
    attention output, in each run dtype (:func:`_run_dtypes`)."""
    projections = [module for module in model.modules() if isinstance(module, _GATED_OUTPUT_PROJECTIONS)]
    if not projections:
        return set()
    run_dtypes = _run_dtypes(model)
    return {
        (module.linear.weight.device, dtype, module.gate_proj.out_features)
        for module, dtype in itertools.product(projections, run_dtypes)
    }


def warm_gated_output_projections(model: nn.Module) -> None:
    """Compile the sigmoid combine each CUDA attention output gate of ``model`` runs, forward and backward, as
    :func:`warm_attention_residuals` does for the residuals. A combine's binary depends on the width and dtype, not on
    the row count, so one row compiles what every step runs. Rank-local, no collective; a no-op with
    ``HALO_FUSED_GLU=0``."""
    if not fused_glu_enabled() or not torch.cuda.is_available():
        return
    for device, dtype, width in sorted(gated_output_projection_layouts(model), key=str):
        if device.type == "cuda":
            gate = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
            attn_output = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
            out = _SIGMOID_GATE(gate, attn_output)
            torch.autograd.grad(out, (gate, attn_output), torch.ones_like(out))


def l2_clip_layouts(model: nn.Module) -> set[tuple]:
    """``(device, states dtype, scale dtype, width, token-scaled)`` of each L2 clip of ``model``: the scale dtype is
    ``None`` for the key clip, and a log-scaled clip is token-scaled. The states come in each run dtype
    (:func:`_run_dtypes`), the scale in its own dtype or a run dtype, as FSDP2 casts it. A log-scaled clip whose scale
    trains falls back to upstream's forward, whose own clip runs on fp32 states without a scale. Whether a scale trains
    is not read: the warm-up may run before PEFT freezes the model."""
    scaled = [module for module in model.modules() if isinstance(module, _SCALED_L2_CLIPS + _LOG_SCALED_L2_CLIPS)]
    keys = [
        module
        for module in model.modules()
        if isinstance(module, _KEY_VALUE_PROJECTIONS) and isinstance(module.norm, _L2_CLIPS)
    ]
    if not scaled and not keys:
        return set()
    run_dtypes = _run_dtypes(model)
    layouts = set()
    for module in scaled:
        scale, log_scaled = module.scale, isinstance(module, _LOG_SCALED_L2_CLIPS)
        width = scale.shape[-1]
        for states_dtype, scale_dtype in itertools.product(run_dtypes, run_dtypes | {scale.dtype}):
            layouts.add((scale.device, states_dtype, scale_dtype, width, log_scaled))
        if log_scaled:
            layouts.add((scale.device, torch.float32, None, width, False))
    for module in keys:
        for states_dtype in run_dtypes:
            layouts.add((module.linear.weight.device, states_dtype, None, module.head_dim, False))
    return layouts


def warm_l2_clips(model: nn.Module) -> None:
    """Compile the kernels each CUDA L2 clip of ``model`` runs, as :func:`warm_attention_residuals` does for the
    residuals. Rank-local, no collective; a no-op with the knob off."""
    if not uses_l2_clip_kernels() or not torch.cuda.is_available():
        return
    for device, *layout in sorted(l2_clip_layouts(model), key=str):
        if device.type == "cuda":
            warm_l2_clip_kernels(device, *layout)


def short_convolution_layouts(model: nn.Module) -> set[tuple]:
    """``(device, states dtype, weight dtype, kernel size)`` of each static short convolution of ``model``. The states
    come in each run dtype (:func:`_run_dtypes`), the weight in its own dtype or a run dtype, as FSDP2 casts it."""
    convolutions = [module for module in model.modules() if isinstance(module, _SHORT_CONVOLUTIONS)]
    if not convolutions:
        return set()
    run_dtypes = _run_dtypes(model)
    layouts = set()
    for module in convolutions:
        weight = module.conv1d.weight
        for states_dtype, weight_dtype in itertools.product(run_dtypes, run_dtypes | {weight.dtype}):
            layouts.add((weight.device, states_dtype, weight_dtype, module.conv_kernel_size))
    return layouts


def dynamic_short_convolution_layouts(model: nn.Module) -> set[tuple]:
    """``(device, states dtype, per-token weights dtype, static weight dtype, kernel size)`` of each dynamic short
    convolution of ``model``. The states come in each run dtype (:func:`_run_dtypes`), and the per-token weights in the
    states' dtype: the projection reads the input the key or value projection reads, its weight cast alike. The static
    weight comes in its own dtype or a run dtype, as FSDP2 casts it."""
    convolutions = [module for module in model.modules() if isinstance(module, _DYNAMIC_SHORT_CONVOLUTIONS)]
    if not convolutions:
        return set()
    run_dtypes = _run_dtypes(model)
    layouts = set()
    for module in convolutions:
        static = module.static_weight
        for states_dtype, static_dtype in itertools.product(run_dtypes, run_dtypes | {static.dtype}):
            layouts.add((static.device, states_dtype, states_dtype, static_dtype, module.conv_kernel_size))
    return layouts


def warm_short_convolutions(model: nn.Module) -> None:
    """Compile the kernels each CUDA short convolution of ``model``, static and dynamic, runs, as
    :func:`warm_attention_residuals` does for the residuals. Rank-local, no collective; a no-op with the knob off."""
    if not uses_short_convolution_kernels() or not torch.cuda.is_available():
        return
    for device, *layout in sorted(short_convolution_layouts(model), key=str):
        if device.type == "cuda":
            warm_short_convolution_kernels(device, *layout)
    for device, *layout in sorted(dynamic_short_convolution_layouts(model), key=str):
        if device.type == "cuda" and layout[-1] <= 4:
            warm_dynamic_short_convolution_kernels(device, *layout)


def message_gate_layouts(model: nn.Module) -> set[tuple]:
    """``(device, hidden dtype, message dtype, down dtype, gate dtype, hidden size, rank)`` of each message gate of
    ``model`` that can run on the kernels: with its projections in bf16, or with bf16 among the run dtypes
    (:func:`_run_dtypes`), which FSDP2 casts all three to. Both inputs are attention residual outputs, fp32."""
    gates = [
        module for module in model.modules() if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    ]
    if not gates:
        return set()
    cast = torch.bfloat16 in _run_dtypes(model)
    layouts = set()
    for gate in gates:
        projections = (gate.down_proj.weight, gate.forget_gate_proj.weight, gate.message_gate_proj.weight)
        if cast or {weight.dtype for weight in projections} == {torch.bfloat16}:
            down, forget, _ = projections
            layouts.add((down.device, torch.float32, torch.float32, torch.bfloat16, torch.bfloat16, *forget.shape))
    return layouts


def warm_message_gates(model: nn.Module) -> None:
    """Compile the kernels each CUDA message gate of ``model`` runs, as :func:`warm_attention_residuals` does for the
    residuals. Rank-local, no collective; a no-op with the knob off."""
    if not uses_message_gate_kernels() or not torch.cuda.is_available():
        return
    for device, *layout in sorted(message_gate_layouts(model), key=str):
        if device.type == "cuda":
            warm_message_gate_kernels(device, *layout)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(cls("UnweightedRMSNorm").forward, ("self", "hidden_states"), "_weightless_norm_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    for name in ("scaled_l2_clip", "log_scaled_l2_clip"):
        verify_upstream_parameters(
            upstream[name], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
        )
    patch_layer_forward(router, _router_forward)
    patch_layer_forward(cls("UnweightedRMSNorm"), _weightless_norm_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once, and the warm-ups of the attention output gates',
    the L2 clips', the attention residuals', the message gates' and the short convolutions' kernels."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    register_kernel_warmup(warm_gated_output_projections)
    register_kernel_warmup(warm_l2_clips)
    register_kernel_warmup(warm_attention_residuals)
    register_kernel_warmup(warm_message_gates)
    register_kernel_warmup(warm_short_convolutions)
