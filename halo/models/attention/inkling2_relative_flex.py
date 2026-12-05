"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer on Triton kernels behind ``HALO_ATTENTION_SINK_KERNELS``, and causality, the sliding window, padding and
packed documents in one block mask per row and forward. A KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.attention_sinks import apply_sinks, apply_sinks_eager
from halo.log import warn_once
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# Tuned per SM major at Inkling 2's head width of 128; any other takes ``_KERNEL_OPTIONS``. On SM120 the forward's
# default tile, 128 queries by 64 keys in two stages, takes twice as long as 64 by 128 in one stage at Inkling-2-Mini's
# shape. The backward's tiles of 16 queries and keys in two stages accumulate in the same 16-row steps as the 32-row
# ones, so under the same forward tile they keep those tiles' gradient bits, and take 12% off a full layer's forward
# and backward at 16,384 tokens.
_SM_KERNEL_OPTIONS = {
    12: {
        "fwd_BLOCK_M": 64,
        "fwd_BLOCK_N": 128,
        "fwd_num_stages": 1,
        "fwd_num_warps": 8,
        "bwd_BLOCK_M1": 16,
        "bwd_BLOCK_N1": 64,
        "bwd_BLOCK_M2": 64,
        "bwd_BLOCK_N2": 16,
        "bwd_num_stages": 2,
        "bwd_num_warps": 4,
    },
}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1
# A CPU or empty call runs the sinks in torch operations without a warning.
_EXPECTED_SINK_FALLBACK = "a CPU or empty call"

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)
_warned_sink_fallbacks: set[str] = set()


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _kernel_options(dtype: torch.dtype, device: torch.device) -> dict[str, int] | None:
    """FlexAttention's default tiles for fp32 inputs, else the tiles of the device's SM major."""
    if dtype == torch.float32:
        return None
    major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else None
    return _SM_KERNEL_OPTIONS.get(major, _KERNEL_OPTIONS)


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def uses_attention_sink_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_ATTENTION_SINK_KERNELS", True)


def _sink_unfusable_reason(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int) -> str | None:
    """Why the sink kernels cannot run this call, or ``None``."""
    if not out.is_cuda or sinks.numel() == 0:
        return _EXPECTED_SINK_FALLBACK
    if lse.dtype != torch.float32:
        return f"a normalizer in {lse.dtype}, not fp32"
    if tuple(sinks.shape) != (out.shape[0], out.shape[1], length, 1):
        return "sink logits that are not one per query"
    return None


def _apply_sinks(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int) -> torch.Tensor:
    """:func:`~halo.kernels.attention_sinks.apply_sinks` where the knob is on and the call can run on the kernels: on
    CUDA, with an fp32 normalizer, as FlexAttention gives bf16, fp16 and fp32 calls, and a sink logit per query. Else
    the same in torch operations. A call that the knob would take but that cannot run logs its reason once on rank 0."""
    if not uses_attention_sink_kernels():
        return apply_sinks_eager(out, lse, sinks, length)
    reason = _sink_unfusable_reason(out, lse, sinks, length)
    if reason is None:
        return apply_sinks(out, lse, sinks, length)
    if reason != _EXPECTED_SINK_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_sink_fallbacks,
            reason,
            "Inkling 2's attention sinks run in torch operations on calls with %s.",
            reason,
        )
    return apply_sinks_eager(out, lse, sinks, length)


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``. That scaling, the cast to the output's dtype and the layout the output projection reads
    run in one kernel forward and one backward (:func:`_apply_sinks`).

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    kernel_options = _kernel_options(query.dtype, query.device)
    # One view per row whose backward joins the rows' gradients in one copy: a slice's backward writes a zero tensor
    # of the whole batch per row, which the autograd engine then sums. A lone row is a view of the whole tensor in its
    # own strides, like the split rows, whose backward copies nothing.
    inputs = (query, key, value, position_bias)
    if batch == 1:
        rows = [tuple(t.expand_as(t) for t in inputs)]
    else:
        rows = list(zip(*(t.split(1) for t in inputs), strict=True))
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for (row_query, row_key, row_value, row_bias), block_mask in zip(rows, block_masks, strict=True):
            out, aux = _compiled_flex(
                row_query,
                row_key,
                row_value,
                score_mod=_relative_score_mod(row_bias),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=kernel_options,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    out = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
    lse = torch.cat(normalizers) if len(normalizers) > 1 else normalizers[0]
    return _apply_sinks(out, lse, sinks, length), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs,
    and with them the sink kernels at ``dtype``, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for records_grad in (True, False):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                None,
                call.scaling,
                # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                position_bias=zeros(1, seq, call.heads, call.extent).transpose(1, 2),
                sinks=zeros(1, call.heads, seq, 1),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
