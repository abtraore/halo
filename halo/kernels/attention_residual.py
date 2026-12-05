"""Triton kernels for Inkling 2's attention residuals: each row's learned queries attend over its block states and its
partial block, every state RMS-normalized without a weight, in one launch forward and one backward, with no stacked or
normalized copy of the states. A row is one program's work with no atomic, so a run is repeatable. The hidden size and
the state and query counts are runtime arguments, the counts padded to one of two tiles each, so a model compiles each
kernel at most four times per pair of state dtypes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The most states (block states plus the partial one) and queries one call takes.
MAX_STATES = 16
MAX_QUERIES = 4
# One program's columns per pass, a power of two as ``tl.arange`` takes, and its warps: on an RTX 5090 at
# Inkling-2-Mini's shapes, eight warps ran the backward eight times slower than two.
_BLOCK = 128
_NUM_WARPS = 2
# Rows whose fp32 states the queries' gradient holds at once.
_QUERY_GRAD_ROWS = 4096


@triton.jit
def _load_states(block_row_ptr, partial_row_ptr, block_stride, states, cols, in_col, STATES_TILE: tl.constexpr):
    """A row's ``states - 1`` block states, then its partial state, over ``cols`` in fp32: ``[STATES_TILE, BLOCK]``,
    zero past the last state."""
    lanes = tl.arange(0, STATES_TILE)
    block_mask = (lanes[:, None] < states - 1) & in_col[None, :]
    blocks = tl.load(block_row_ptr + lanes[:, None] * block_stride + cols[None, :], mask=block_mask, other=0.0)
    partial = tl.load(partial_row_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where(lanes[:, None] == states - 1, partial[None, :], blocks.to(tl.float32))


@triton.jit
def _load_rows(ptr, row, cols, in_col, queries, hidden, QUERIES_TILE: tl.constexpr):
    """``queries`` rows of ``hidden`` values over ``cols`` in fp32, at ``row``'s offset: ``[QUERIES_TILE, BLOCK]``."""
    lanes = tl.arange(0, QUERIES_TILE)
    cells = (row * queries + lanes[:, None]) * hidden + cols[None, :]
    return tl.load(ptr + cells, mask=(lanes[:, None] < queries) & in_col[None, :], other=0.0).to(tl.float32)


@triton.jit
def _softmax_over_states(logits, valid):
    """Each query's softmax down its column of states; padded cells come out zero."""
    logits = tl.where(valid, logits, float("-inf"))
    peak = tl.max(logits, axis=0)
    exps = tl.where(valid, tl.exp(logits - tl.where(valid, peak[None, :], 0.0)), 0.0)
    total = tl.sum(exps, axis=0)
    return tl.div_rn(exps, tl.where(total > 0.0, total, 1.0)[None, :])


@triton.jit(do_not_specialize=["states", "queries"])
def _fwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, out_ptr, rstd_ptr, logit_ptr,
    states, queries, hidden, block_row_stride, block_stride, partial_row_stride, scale, eps,
    STATES_TILE: tl.constexpr, QUERIES_TILE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, STATES_TILE)
    query_lanes = tl.arange(0, QUERIES_TILE)
    block_row_ptr = blocks_ptr + row * block_row_stride
    partial_row_ptr = partial_ptr + row * partial_row_stride
    squares = tl.zeros((STATES_TILE, BLOCK), dtype=tl.float32)
    products = tl.zeros((STATES_TILE, QUERIES_TILE, BLOCK), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(block_row_ptr, partial_row_ptr, block_stride, states, cols, in_col, STATES_TILE)
        query = _load_rows(query_ptr, 0, cols, in_col, queries, hidden, QUERIES_TILE)
        squares += x * x
        products += x[:, None, :] * query[None, :, :]
    # Zero past the last state, where an eps of 0 would leave rsqrt(0) to multiply the padding's zero weights.
    rstd = tl.where(lanes < states, tl.rsqrt(tl.sum(squares, axis=1) / hidden + eps), 0.0)
    valid = (lanes[:, None] < states) & (query_lanes[None, :] < queries)
    logits = tl.sum(products, axis=2) * rstd[:, None] * scale
    weights = _softmax_over_states(logits, valid)
    tl.store(rstd_ptr + row * states + lanes, rstd, mask=lanes < states)
    tl.store(logit_ptr + (row * states + lanes[:, None]) * queries + query_lanes[None, :], logits, mask=valid)
    coefficients = weights * rstd[:, None]
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(block_row_ptr, partial_row_ptr, block_stride, states, cols, in_col, STATES_TILE)
        out = tl.sum(coefficients[:, :, None] * x[:, None, :], axis=0)
        cells = (row * queries + query_lanes[:, None]) * hidden + cols[None, :]
        tl.store(out_ptr + cells, out, mask=(query_lanes[:, None] < queries) & in_col[None, :])


@triton.jit(do_not_specialize=["states", "queries"])
def _bwd_kernel(
    grad_ptr, blocks_ptr, partial_ptr, query_ptr, rstd_ptr, logit_ptr, dblocks_ptr, dpartial_ptr, dlogit_ptr,
    states, queries, hidden, block_row_stride, block_stride, partial_row_stride, scale,
    STATES_TILE: tl.constexpr, QUERIES_TILE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With n_s = r_s * x_s, logits l = scale * <n_s, q>, weights a = softmax_s(l) and out_q = sum_s a_sq * n_s:
    # da_sq = <dout_q, n_s>, dl = a * (da - sum_s a * da), dn_s = sum_q a_sq * dout_q + scale * dl_sq * q, and
    # dx_s = r_s * (dn_s - n_s * mean(dn_s * n_s)), where sum(dn_s * n_s) = sum_q a_sq * da_sq + dl_sq * l_sq.
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, STATES_TILE)
    query_lanes = tl.arange(0, QUERIES_TILE)
    block_row_ptr = blocks_ptr + row * block_row_stride
    partial_row_ptr = partial_ptr + row * partial_row_stride
    valid = (lanes[:, None] < states) & (query_lanes[None, :] < queries)
    logit_cells = (row * states + lanes[:, None]) * queries + query_lanes[None, :]
    rstd = tl.load(rstd_ptr + row * states + lanes, mask=lanes < states, other=0.0)
    logits = tl.load(logit_ptr + logit_cells, mask=valid, other=0.0)
    weights = _softmax_over_states(logits, valid)
    products = tl.zeros((STATES_TILE, QUERIES_TILE, BLOCK), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(block_row_ptr, partial_row_ptr, block_stride, states, cols, in_col, STATES_TILE)
        grad = _load_rows(grad_ptr, row, cols, in_col, queries, hidden, QUERIES_TILE)
        products += x[:, None, :] * grad[None, :, :]
    dweights = tl.sum(products, axis=2) * rstd[:, None]
    dlogits = weights * (dweights - tl.sum(weights * dweights, axis=0)[None, :])
    projection = tl.sum(weights * dweights + dlogits * logits, axis=1) / hidden
    # Stored whether or not the queries train: a few bytes a row, and one backward to compile.
    tl.store(dlogit_ptr + logit_cells, dlogits, mask=valid)
    dqueries = dlogits * scale
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(block_row_ptr, partial_row_ptr, block_stride, states, cols, in_col, STATES_TILE)
        grad = _load_rows(grad_ptr, row, cols, in_col, queries, hidden, QUERIES_TILE)
        query = _load_rows(query_ptr, 0, cols, in_col, queries, hidden, QUERIES_TILE)
        dnormed = tl.sum(weights[:, :, None] * grad[None, :, :] + dqueries[:, :, None] * query[None, :, :], axis=1)
        dx = rstd[:, None] * (dnormed - x * (rstd * projection)[:, None])
        block_cells = (row * (states - 1) + lanes[:, None]) * hidden + cols[None, :]
        block_mask = (lanes[:, None] < states - 1) & in_col[None, :]
        tl.store(dblocks_ptr + block_cells, dx.to(dblocks_ptr.dtype.element_ty), mask=block_mask)
        partial_dx = tl.sum(tl.where(lanes[:, None] == states - 1, dx, 0.0), axis=0)
        tl.store(dpartial_ptr + row * hidden + cols, partial_dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def _tiles(states: int, queries: int) -> dict[str, int]:
    """The padded tile a call runs on: two state and two query sizes, so a model compiles at most four variants."""
    return {"STATES_TILE": 8 if states <= 8 else MAX_STATES, "QUERIES_TILE": 1 if queries == 1 else MAX_QUERIES}


def _query_grad(dlogits, blocks, partial, rstd, scale: float) -> torch.Tensor:
    """``scale * sum_rows sum_s dl_sq * r_s * x_s``, ``_QUERY_GRAD_ROWS`` rows at a time."""
    dquery = torch.zeros(dlogits.shape[-1], partial.shape[-1], device=partial.device, dtype=torch.float32)
    coefficients = dlogits * rstd[:, :, None]
    for start in range(0, partial.shape[0], _QUERY_GRAD_ROWS):
        stop = start + _QUERY_GRAD_ROWS
        dquery += torch.einsum("rsq,rsh->qh", coefficients[start:stop, :-1], blocks[start:stop].float())
        dquery += coefficients[start:stop, -1].T @ partial[start:stop].float()
    return dquery * scale


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
    ) -> torch.Tensor:
        hidden = partial.shape[-1]
        lead = partial.shape[:-1]
        blocks = block_states.reshape(partial.numel() // hidden, block_states.shape[-2], hidden)
        if blocks.stride(-1) != 1:
            blocks = blocks.contiguous()
        partial_rows = partial.reshape(-1, hidden).contiguous()
        query = query.contiguous()
        rows, states, queries = partial_rows.shape[0], blocks.shape[1] + 1, query.shape[0]
        out = torch.empty(rows, queries, hidden, device=partial.device, dtype=torch.float32)
        rstd = torch.empty(rows, states, device=partial.device, dtype=torch.float32)
        logits = torch.empty(rows, states, queries, device=partial.device, dtype=torch.float32)
        scale = hidden**-0.5
        _fwd_kernel[(rows,)](
            blocks, partial_rows, query, out, rstd, logits,
            states, queries, hidden, blocks.stride(0), blocks.stride(1), partial_rows.stride(0), scale, eps,
            **_tiles(states, queries), BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(blocks, partial_rows, query, rstd, logits)
        ctx.shapes = (block_states.shape, partial.shape)
        return out.view(*lead, queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blocks, partial, query, rstd, logits = ctx.saved_tensors
        block_shape, partial_shape = ctx.shapes
        rows, states, queries = logits.shape
        hidden = partial.shape[-1]
        scale = hidden**-0.5
        grad = grad_out.reshape(rows, queries, hidden).float().contiguous()
        dblocks = torch.empty(rows, states - 1, hidden, device=partial.device, dtype=blocks.dtype)
        dpartial = torch.empty_like(partial)
        dlogits = torch.empty_like(logits)
        _bwd_kernel[(rows,)](
            grad, blocks, partial, query, rstd, logits, dblocks, dpartial, dlogits,
            states, queries, hidden, blocks.stride(0), blocks.stride(1), partial.stride(0), scale,
            **_tiles(states, queries), BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )  # fmt: skip
        dquery = None
        if ctx.needs_input_grad[2]:
            dquery = _query_grad(dlogits, blocks, partial, rstd, scale).to(query.dtype)
        return dblocks.view(block_shape), dpartial.view(partial_shape), dquery, None


def attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax_s(<n_s, q> / sqrt(hidden)) @ n`` for each row of the ``[queries, hidden]`` fp32 ``query``, over the
    ``n_s``: each of the ``[..., blocks, hidden]`` ``block_states``, then the ``[..., hidden]``
    ``partial_block_states``, normalized as ``x * rsqrt(mean(x²) + eps)`` in fp32. Returns ``[..., queries, hidden]``
    fp32; the gradients reach the states in their own dtypes. At most ``MAX_STATES`` states and ``MAX_QUERIES``
    queries, on CUDA."""
    states, queries = block_states.shape[-2] + 1, query.shape[0]
    if block_states.shape[:-2] != partial_block_states.shape[:-1] or not (
        block_states.shape[-1] == partial_block_states.shape[-1] == query.shape[-1]
    ):
        raise ValueError(
            f"block states {tuple(block_states.shape)}, partial state {tuple(partial_block_states.shape)} and queries "
            f"{tuple(query.shape)} do not share their rows and hidden size"
        )
    if states > MAX_STATES or queries > MAX_QUERIES:
        raise ValueError(
            f"{states} states and {queries} queries exceed the kernel's {MAX_STATES} and {MAX_QUERIES}; run the "
            "residual's matmul forward instead"
        )
    return _AttentionResidual.apply(block_states, partial_block_states, query, eps)


def warm_attention_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    hidden: int,
    max_states: int,
    queries: int,
) -> None:
    """Compile the forward and backward that calls of 2 to ``max_states`` states and ``queries`` queries run over
    ``hidden`` features, with block states in ``block_dtype`` and the partial state in ``partial_dtype``. One call per
    state count, since a row's stride, which Triton specializes on its divisibility by 16, grows with the count. Frozen
    and trained queries run the same kernels. Rank-local."""
    for states in range(2, max_states + 1):
        blocks = torch.zeros(1, states - 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
        partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
        query = torch.zeros(queries, hidden, device=device)
        out = attention_residual(blocks, partial, query, eps=1e-6)
        torch.autograd.grad(out, (blocks, partial), torch.ones_like(out))
