"""Triton kernels for Inkling 2's L2 clip of per-head states, ``y * min(threshold / (|y| + 1e-6), 1)`` per head vector
``y``, the states in fp32 times an optional frozen per-head scale, optionally followed by a scale per token, as Inkling
2's log scale: one launch forward and one backward, fp32 inside and the states' dtype outside. A program owns a block
of rows and takes no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements a program owns, on 4 warps: within 7% of the fastest of 1,024 to 16,384 elements on 2 to 8 warps, at
# Inkling-2-Mini's widths, 128 and 16, over 8,192 tokens on one RTX 5090.
_ELEMENTS_PER_PROGRAM = 4096


@triton.jit
def _clip_terms(x, threshold):
    """Each row's norm, ``1 / (norm + 1e-6)`` and clip factor, each rounded as upstream's ``vector_norm``,
    ``reciprocal`` and ``clamp`` round them."""
    norm = tl.sqrt_rn(tl.sum(x * x, axis=1))
    reciprocal = tl.div_rn(1.0, norm + 1e-6)
    factor = tl.minimum(reciprocal * threshold, 1.0, propagate_nan=tl.PropagateNan.ALL)
    return norm, reciprocal, factor


@triton.jit
def _scaled_rows(states_ptr, scale_ptr, row_ids, cols, tile, heads, WIDTH: tl.constexpr, SCALED: tl.constexpr):
    """A ``[rows, BLOCK]`` tile of the states in fp32, times each row's head of the scale where ``SCALED``, and that
    scale tile."""
    x = tl.load(states_ptr + row_ids[:, None] * WIDTH + cols[None, :], mask=tile, other=0.0).to(tl.float32)
    if SCALED:
        scale = tl.load(scale_ptr + (row_ids % heads)[:, None] * WIDTH + cols[None, :], mask=tile, other=0.0)
        scale = scale.to(tl.float32)
        x = x * scale
    else:
        scale = x
    return x, scale


@triton.jit(do_not_specialize=["rows", "heads"])
def _fwd_kernel(
    states_ptr, scale_ptr, token_scales_ptr, out_ptr, rows, heads, threshold,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, BLOCK_ROWS: tl.constexpr, SCALED: tl.constexpr,
    TOKEN_SCALED: tl.constexpr,
):  # fmt: skip
    row_ids = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK)
    in_row = row_ids < rows
    tile = in_row[:, None] & (cols < WIDTH)[None, :]
    x, _ = _scaled_rows(states_ptr, scale_ptr, row_ids, cols, tile, heads, WIDTH, SCALED)
    _, _, factor = _clip_terms(x, threshold)
    out = (x * factor[:, None]).to(out_ptr.dtype.element_ty)
    if TOKEN_SCALED:
        # Upstream rounds the clipped states to their dtype before it scales them, and rounds again after.
        token_scale = tl.load(token_scales_ptr + row_ids // heads, mask=in_row, other=1.0)
        out = (out.to(tl.float32) * token_scale[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row_ids[:, None] * WIDTH + cols[None, :], out, mask=tile)


@triton.jit(do_not_specialize=["rows", "heads"])
def _bwd_kernel(
    grad_ptr, states_ptr, scale_ptr, token_scales_ptr, dstates_ptr, rows, heads, threshold,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, BLOCK_ROWS: tl.constexpr, SCALED: tl.constexpr,
    TOKEN_SCALED: tl.constexpr,
):  # fmt: skip
    row_ids = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK)
    in_row = row_ids < rows
    tile = in_row[:, None] & (cols < WIDTH)[None, :]
    cells = row_ids[:, None] * WIDTH + cols[None, :]
    x, scale = _scaled_rows(states_ptr, scale_ptr, row_ids, cols, tile, heads, WIDTH, SCALED)
    norm, reciprocal, factor = _clip_terms(x, threshold)
    grad = tl.load(grad_ptr + cells, mask=tile, other=0.0).to(tl.float32)
    if TOKEN_SCALED:
        # The token scale passes its gradient back in the states' dtype, which the clip reads in fp32.
        token_scale = tl.load(token_scales_ptr + row_ids // heads, mask=in_row, other=1.0)
        grad = (grad * token_scale[:, None]).to(dstates_ptr.dtype.element_ty).to(tl.float32)
    # The factor's gradient passes the clamp where the factor is at most 1, then the product with the threshold, the
    # reciprocal and the norm, whose gradient is zero on a zero row.
    dfactor = tl.where(reciprocal * threshold <= 1.0, tl.sum(grad * x, axis=1), 0.0)
    dnorm = -(dfactor * threshold) * (reciprocal * reciprocal)
    dnorm_per_unit = tl.where(norm == 0.0, 0.0, tl.div_rn(dnorm, norm))
    dx = grad * factor[:, None] + x * dnorm_per_unit[:, None]
    if SCALED:
        dx = dx * scale
    tl.store(dstates_ptr + cells, dx.to(dstates_ptr.dtype.element_ty), mask=tile)


def _rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` as ``[rows, width]``: a view where it is contiguous and starts 16-byte aligned, the layout the warm-up
    compiles the kernels for, else a contiguous copy, which a fresh allocation aligns."""
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    return x.view(-1, x.shape[-1])


def _launch(rows: int, width: int, scale, token_scales) -> tuple[tuple[int], dict]:
    """The grid and constexpr options for ``rows`` rows of ``width``."""
    block = triton.next_power_of_2(width)
    block_rows = max(1, _ELEMENTS_PER_PROGRAM // block)
    options = {
        "WIDTH": width,
        "BLOCK": block,
        "BLOCK_ROWS": block_rows,
        "SCALED": scale is not None,
        "TOKEN_SCALED": token_scales is not None,
    }
    return (triton.cdiv(rows, block_rows),), options


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, scale, token_scales, threshold: float) -> torch.Tensor:
        rows = _rows(states)
        heads = states.shape[-2] if states.dim() > 1 else 1
        out = torch.empty_like(rows)
        grid, options = _launch(rows.shape[0], rows.shape[1], scale, token_scales)
        _fwd_kernel[grid](rows, scale, token_scales, out, rows.shape[0], heads, threshold, **options)
        ctx.save_for_backward(rows, scale, token_scales)
        ctx.arguments = (heads, threshold, states.shape)
        return out.view(states.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows, scale, token_scales = ctx.saved_tensors
        heads, threshold, shape = ctx.arguments
        grad = _rows(grad_out)
        dstates = torch.empty_like(rows)
        grid, options = _launch(rows.shape[0], rows.shape[1], scale, token_scales)
        _bwd_kernel[grid](grad, rows, scale, token_scales, dstates, rows.shape[0], heads, threshold, **options)
        return dstates.view(shape), None, None, None


def _packed_scale(scale: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """``scale`` checked against the states' last two dimensions, contiguous and 16-byte aligned."""
    if tuple(scale.shape) != tuple(states.shape[-2:]):
        raise ValueError(f"a scale of {tuple(scale.shape)} for states of {tuple(states.shape)}: not [heads, width]")
    if scale.requires_grad:
        raise ValueError("the kernels leave the scale without a gradient; run the eager clip to train it")
    if not scale.is_contiguous() or scale.data_ptr() % 16:
        return scale.clone(memory_format=torch.contiguous_format)
    return scale


def l2_clip(
    states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    token_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """``y * min(threshold / (|y| + 1e-6), 1)`` of each ``[..., heads, width]`` head vector ``y`` of ``states`` in
    fp32, times the frozen ``[heads, width]`` ``scale`` first where given, returned in the states' dtype: Inkling 2's L2
    clip and scaled L2 clip. With ``token_scales``, which broadcast to the states' ``[...]`` tokens, the clipped states
    round to their dtype, take their token's scale in fp32 and round again: Inkling 2's log-scaled clip. The gradient
    reaches the states in their own dtype. On CUDA."""
    if scale is not None:
        scale = _packed_scale(scale, states)
    if token_scales is not None:
        if token_scales.requires_grad:
            raise ValueError("the kernels leave the token scales without a gradient")
        token_scales = token_scales.to(torch.float32).expand(states.shape[:-2]).contiguous()
    return _L2Clip.apply(states, scale, token_scales, threshold)


def warm_l2_clip_kernels(
    device: torch.device,
    states_dtype: torch.dtype,
    scale_dtype: torch.dtype | None,
    width: int,
    token_scaled: bool,
) -> None:
    """Compile the forward and backward that clips of ``width`` run on states in ``states_dtype``, with a scale in
    ``scale_dtype`` (``None`` for none), with token scales or without. Every call runs the one variant this compiles:
    the kernels take any row and head count and copy states the variant does not cover. Rank-local."""
    states = torch.zeros(1, 1, 1, width, device=device, dtype=states_dtype, requires_grad=True)
    scale = None if scale_dtype is None else torch.ones(1, width, device=device, dtype=scale_dtype)
    token_scales = torch.ones(1, 1, device=device) if token_scaled else None
    out = l2_clip(states, 1.0, scale, token_scales)
    torch.autograd.grad(out, states, torch.ones_like(out))
