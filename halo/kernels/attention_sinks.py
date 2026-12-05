"""Triton kernels for the sinks of Inkling 2's attention on FlexAttention: each query's attention output, computed
without its sink, times the share of the softmax mass the sink leaves it, ``sigmoid(lse - sink)``, in fp32, rounded
to the output's dtype and laid out tokens before heads, as the output projection reads it. One launch forward and one
backward, which also hands back the gradients of the normalizer and the sink logits. A program owns a block of rows
and takes no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import exp

# Elements of the attention output a program owns, as in the L2 clip kernels.
_ELEMENTS_PER_PROGRAM = 4096


@triton.jit
def _unravel(row_ids, length, heads):
    """The batch, head and query of each row. Rows run over the queries first, as the attention output lies."""
    query = row_ids % length
    batch_head = row_ids // length
    return batch_head, batch_head // heads, batch_head % heads, query


@triton.jit
def _sink_share(lse_ptr, sinks_ptr, lse_offsets, sink_offsets, in_row):
    """``sigmoid(lse - sink)`` of each row in fp32, in the operations of torch's sigmoid, ``1 / (1 + exp(-x))``."""
    lse = tl.load(lse_ptr + lse_offsets, mask=in_row, other=0.0)
    sink = tl.load(sinks_ptr + sink_offsets, mask=in_row, other=0.0).to(tl.float32)
    return tl.div_rn(1.0, 1.0 + exp(-(lse - sink)))


@triton.jit(do_not_specialize=["rows", "length", "padded", "heads", "sink_batch", "sink_head", "sink_query"])
def _fwd_kernel(
    out_ptr, lse_ptr, sinks_ptr, y_ptr, rows, length, padded, heads, sink_batch, sink_head, sink_query,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):  # fmt: skip
    row_ids = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK)
    in_row = row_ids < rows
    tile = in_row[:, None] & (cols < WIDTH)[None, :]
    batch_head, batch, head, query = _unravel(row_ids, length, heads)
    out_rows = batch_head * padded + query
    sink_offsets = batch * sink_batch + head * sink_head + query * sink_query
    share = _sink_share(lse_ptr, sinks_ptr, out_rows, sink_offsets, in_row)
    out = tl.load(out_ptr + out_rows[:, None] * WIDTH + cols[None, :], mask=tile, other=0.0).to(tl.float32)
    y_rows = (batch * length + query) * heads + head
    y = (out * share[:, None]).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + y_rows[:, None] * WIDTH + cols[None, :], y, mask=tile)


@triton.jit(
    do_not_specialize=[
        "rows", "length", "padded", "heads", "sink_batch", "sink_head", "sink_query", "dsink_batch", "dsink_head",
        "dsink_query",
    ]
)  # fmt: skip
def _bwd_kernel(
    grad_ptr, out_ptr, lse_ptr, sinks_ptr, dout_ptr, dlse_ptr, dsinks_ptr, rows, length, padded, heads,
    sink_batch, sink_head, sink_query, dsink_batch, dsink_head, dsink_query,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):  # fmt: skip
    row_ids = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK)
    in_row = row_ids < rows
    tile = in_row[:, None] & (cols < WIDTH)[None, :]
    batch_head, batch, head, query = _unravel(row_ids, length, heads)
    out_rows = batch_head * padded + query
    share = _sink_share(
        lse_ptr, sinks_ptr, out_rows, batch * sink_batch + head * sink_head + query * sink_query, in_row
    )
    y_rows = (batch * length + query) * heads + head
    grad = tl.load(grad_ptr + y_rows[:, None] * WIDTH + cols[None, :], mask=tile, other=0.0).to(tl.float32)
    out = tl.load(out_ptr + out_rows[:, None] * WIDTH + cols[None, :], mask=tile, other=0.0).to(tl.float32)
    dout = (grad * share[:, None]).to(dout_ptr.dtype.element_ty)
    tl.store(dout_ptr + out_rows[:, None] * WIDTH + cols[None, :], dout, mask=tile)
    # The sigmoid's backward in torch's order, (g * (1 - s)) * s; the logit is lse - sink.
    dlogit = tl.sum(grad * out, axis=1) * (1.0 - share) * share
    tl.store(dlse_ptr + out_rows, dlogit, mask=in_row)
    dsink_offsets = batch * dsink_batch + head * dsink_head + query * dsink_query
    tl.store(dsinks_ptr + dsink_offsets, (-dlogit).to(dsinks_ptr.dtype.element_ty), mask=in_row)


def _launch(rows: int, width: int) -> tuple[tuple[int], dict]:
    """The grid and constexpr options for ``rows`` rows of ``width``."""
    block = triton.next_power_of_2(width)
    block_rows = max(1, _ELEMENTS_PER_PROGRAM // block)
    return (triton.cdiv(rows, block_rows),), {"WIDTH": width, "BLOCK": block, "BLOCK_ROWS": block_rows}


def _aligned(x: torch.Tensor) -> torch.Tensor:
    """``x``, contiguous and 16-byte aligned: the layout the kernels' rows assume."""
    if not x.is_contiguous() or x.data_ptr() % 16:
        return x.clone(memory_format=torch.contiguous_format)
    return x


class _AttentionSinks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, lse, sinks, length: int) -> torch.Tensor:
        batch, heads, padded, width = out.shape
        rows = batch * heads * length
        y = torch.empty(batch, length, heads, width, device=out.device, dtype=out.dtype)
        grid, options = _launch(rows, width)
        _fwd_kernel[grid](out, lse, sinks, y, rows, length, padded, heads, *sinks.stride(), **options)
        ctx.save_for_backward(out, lse, sinks)
        ctx.length = length
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        out, lse, sinks = ctx.saved_tensors
        batch, heads, padded, width = out.shape
        length = ctx.length
        # Padding rows take no gradient.
        empty = torch.empty_like if padded == length else torch.zeros_like
        dout, dlse = empty(out), empty(lse)
        dsinks = torch.empty_like(sinks)
        rows = batch * heads * length
        grid, options = _launch(rows, width)
        _bwd_kernel[grid](
            _aligned(grad_y), out, lse, sinks, dout, dlse, dsinks, rows, length, padded, heads,
            *sinks.stride(), *dsinks.stride(), **options,
        )  # fmt: skip
        return dout, dlse, dsinks, None


def apply_sinks_eager(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int) -> torch.Tensor:
    """:func:`apply_sinks` in torch operations."""
    out, lse = out[:, :, :length], lse[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    return (out.float() * sink_share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()


def apply_sinks(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int) -> torch.Tensor:
    """``out * sigmoid(lse - sinks)`` per query in fp32, in ``out``'s dtype, as a contiguous ``[batch, length, heads,
    head_dim]``: the attention output ``out`` ``[batch, heads, padded, head_dim]`` and the normalizer ``lse`` ``[batch,
    heads, padded]`` in fp32 of a softmax without sinks, and the sink logits ``sinks`` ``[batch, heads, length, 1]``,
    whose column of value zero takes the share ``sigmoid(sink - lse)`` of the softmax mass. The ``padded - length``
    last queries are padding: the result leaves them out and their gradient is zero. On CUDA."""
    batch, heads, padded, _ = out.shape
    if tuple(lse.shape) != (batch, heads, padded) or lse.dtype != torch.float32:
        raise ValueError(
            f"apply_sinks takes an fp32 normalizer of {(batch, heads, padded)} for outputs of {tuple(out.shape)}, not "
            f"{tuple(lse.shape)} in {lse.dtype}; apply_sinks_eager takes a normalizer in another dtype."
        )
    if length > padded:
        raise ValueError(
            f"apply_sinks takes at most the {padded} queries of outputs {tuple(out.shape)}, not {length}."
        )
    if tuple(sinks.shape) != (batch, heads, length, 1):
        raise ValueError(
            f"apply_sinks takes one sink logit per query, {(batch, heads, length, 1)}, not {tuple(sinks.shape)}; "
            f"apply_sinks_eager takes logits that broadcast."
        )
    sinks = sinks.squeeze(-1)
    if sinks.data_ptr() % 16:
        sinks = sinks.clone(memory_format=torch.contiguous_format)
    return _AttentionSinks.apply(_aligned(out), _aligned(lse), sinks, length)
