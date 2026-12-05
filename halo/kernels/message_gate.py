"""Triton kernels for Inkling-2-Mini's message gates, ``(1 - tanh(f)) * h + tanh(a) * m`` where ``f`` and ``a`` are
the two gate projections of the down projection of ``cat(norm(h), norm(m))``: one launch forward and one backward, with
no concatenated, normalized or full-width gate tensor in memory, for frozen projections. A program owns a block of rows
and takes no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# The largest gate rank the kernels take, Inkling-2-Mini's. A pass stages a [rank, BLOCK] tile of each gate projection
# per pipeline stage in shared memory, which fp32 projections at a rank of 128 overflow on an RTX 5090.
MAX_RANK = 64
# Per direction: a program's rows and its columns per pass, each at least the 16 ``tl.dot`` takes, and its warps and
# pipeline stages. Each was the fastest at Mini's shapes, over 1,024 and 8,192 rows on one RTX 5090, of the variants
# that also fit fp32 projections.
_FORWARD = {"BLOCK_ROWS": 16, "BLOCK": 64, "num_warps": 8, "num_stages": 3}
_BACKWARD = {"BLOCK_ROWS": 16, "BLOCK": 64, "num_warps": 8, "num_stages": 2}


@triton.jit
def _load_rows(ptr, row_ids, cols, row_stride, mask):
    """A ``[rows, BLOCK]`` tile of a row-major tensor in fp32."""
    return tl.load(ptr + row_ids[:, None] * row_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _gate_projections(gate_in, forget_ptr, gain_ptr, rank_ids, cols, in_rank, in_col, rank):
    """``tanh`` of both gate projections over ``cols``: ``[rows, BLOCK]`` each, and the two weight tiles, ``[RANK,
    BLOCK]``, the backward reuses."""
    mask = in_rank[:, None] & in_col[None, :]
    forget_weight = tl.load(forget_ptr + cols[None, :] * rank + rank_ids[:, None], mask=mask, other=0.0)
    gain_weight = tl.load(gain_ptr + cols[None, :] * rank + rank_ids[:, None], mask=mask, other=0.0)
    forget = tanh(tl.dot(gate_in, forget_weight, input_precision="ieee"))
    gain = tanh(tl.dot(gate_in, gain_weight, input_precision="ieee"))
    return forget, gain, forget_weight, gain_weight


@triton.jit
def _down_tiles(down_ptr, rank_ids, cols, in_rank, in_col, hidden, down_stride):
    """The down projection's ``[RANK, BLOCK]`` tiles over ``cols`` of its hidden half and of its message half."""
    mask = in_rank[:, None] & in_col[None, :]
    cells = rank_ids[:, None] * down_stride + cols[None, :]
    return tl.load(down_ptr + cells, mask=mask, other=0.0), tl.load(down_ptr + hidden + cells, mask=mask, other=0.0)


@triton.jit(do_not_specialize=["rows"])
def _fwd_kernel(
    hidden_ptr, message_ptr, down_ptr, forget_ptr, gain_ptr, out_ptr, gate_ptr, projected_ptr, rstd_ptr,
    rows, hidden, rank, hidden_stride, message_stride, down_stride, eps,
    RANK: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # Two passes over the program's rows: one for the down projection and the rstd of each half, one for the output.
    # The gate projections' input, the down projection of each unnormalized half and both rstd stay for the backward,
    # which reads the norm's projection term off them instead of passing over the rows a third time.
    row_ids = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    in_row = row_ids < rows
    rank_ids = tl.arange(0, RANK)
    in_rank = rank_ids < rank
    down_dtype = down_ptr.dtype.element_ty
    squares_h = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)
    squares_m = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)
    down_h = tl.zeros((BLOCK_ROWS, RANK), dtype=tl.float32)
    down_m = tl.zeros((BLOCK_ROWS, RANK), dtype=tl.float32)
    # Each half projects unnormalized and takes its rstd after: the norm scales a whole row by one factor.
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        tile = in_row[:, None] & in_col[None, :]
        h = _load_rows(hidden_ptr, row_ids, cols, hidden_stride, tile)
        m = _load_rows(message_ptr, row_ids, cols, message_stride, tile)
        squares_h += tl.sum(h * h, axis=1)
        squares_m += tl.sum(m * m, axis=1)
        down_h_tile, down_m_tile = _down_tiles(down_ptr, rank_ids, cols, in_rank, in_col, hidden, down_stride)
        down_h = tl.dot(h.to(down_dtype), tl.trans(down_h_tile), down_h, input_precision="ieee")
        down_m = tl.dot(m.to(down_dtype), tl.trans(down_m_tile), down_m, input_precision="ieee")
    rstd_h = tl.rsqrt(squares_h / hidden + eps)
    rstd_m = tl.rsqrt(squares_m / hidden + eps)
    # Rounded to the down projection's dtype, as its output is before the gate projections read it.
    gate_in = (rstd_h[:, None] * down_h + rstd_m[:, None] * down_m).to(down_dtype)
    rank_tile = in_row[:, None] & in_rank[None, :]
    tl.store(gate_ptr + row_ids[:, None] * rank + rank_ids[None, :], gate_in.to(tl.float32), mask=rank_tile)
    projected = row_ids[:, None] * (2 * rank) + rank_ids[None, :]
    tl.store(projected_ptr + projected, down_h, mask=rank_tile)
    tl.store(projected_ptr + projected + rank, down_m, mask=rank_tile)
    tl.store(rstd_ptr + row_ids * 2, rstd_h, mask=in_row)
    tl.store(rstd_ptr + row_ids * 2 + 1, rstd_m, mask=in_row)
    gate_in = gate_in.to(forget_ptr.dtype.element_ty)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        tile = in_row[:, None] & in_col[None, :]
        forget, gain, _, _ = _gate_projections(gate_in, forget_ptr, gain_ptr, rank_ids, cols, in_rank, in_col, rank)
        h = _load_rows(hidden_ptr, row_ids, cols, hidden_stride, tile)
        m = _load_rows(message_ptr, row_ids, cols, message_stride, tile)
        tl.store(out_ptr + row_ids[:, None] * hidden + cols[None, :], (1.0 - forget) * h + gain * m, mask=tile)


@triton.jit(do_not_specialize=["rows"])
def _bwd_kernel(
    grad_ptr, hidden_ptr, message_ptr, down_ptr, forget_ptr, gain_ptr, gate_ptr, projected_ptr, rstd_ptr,
    dhidden_ptr, dmessage_ptr, rows, hidden, rank, grad_stride, hidden_stride, message_stride, down_stride,
    RANK: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With n = r * x and r = rsqrt(mean(x²) + eps) for x in (h, m), g = D @ cat(n_h, n_m), f = tanh(F @ g),
    # a = tanh(A @ g) and out = (1 - f) * h + a * m: dg = F^T (-dout * h * (1 - f²)) + A^T (dout * m * (1 - a²)),
    # dn = D^T dg, and dx = (the direct term) + r * (dn - x * r² * mean(dn * x)), the direct terms dout * (1 - f) for h
    # and dout * a for m. dg needs a whole row, so each program passes over its rows twice: once for dg, once for dx.
    # The projection sum(dn * x) is (D_x x) . dg, with D_x x the forward's down projection of the unnormalized half.
    row_ids = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    in_row = row_ids < rows
    rank_ids = tl.arange(0, RANK)
    in_rank = rank_ids < rank
    down_dtype = down_ptr.dtype.element_ty
    gate_dtype = forget_ptr.dtype.element_ty
    rank_tile = in_row[:, None] & in_rank[None, :]
    gate_in = tl.load(gate_ptr + row_ids[:, None] * rank + rank_ids[None, :], mask=rank_tile, other=0.0)
    gate_in = gate_in.to(gate_dtype)
    rstd_h = tl.load(rstd_ptr + row_ids * 2, mask=in_row, other=0.0)
    rstd_m = tl.load(rstd_ptr + row_ids * 2 + 1, mask=in_row, other=0.0)
    dgate = tl.zeros((BLOCK_ROWS, RANK), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        tile = in_row[:, None] & in_col[None, :]
        forget, gain, forget_weight, gain_weight = _gate_projections(
            gate_in, forget_ptr, gain_ptr, rank_ids, cols, in_rank, in_col, rank
        )
        grad = _load_rows(grad_ptr, row_ids, cols, grad_stride, tile)
        h = _load_rows(hidden_ptr, row_ids, cols, hidden_stride, tile)
        m = _load_rows(message_ptr, row_ids, cols, message_stride, tile)
        # Rounded to the gate projections' dtype, as their GEMMs' backward takes the gradient.
        dforget = (-grad * h * (1.0 - forget * forget)).to(gate_dtype)
        dgain = (grad * m * (1.0 - gain * gain)).to(gate_dtype)
        dgate = tl.dot(dforget, tl.trans(forget_weight), dgate, input_precision="ieee")
        dgate = tl.dot(dgain, tl.trans(gain_weight), dgate, input_precision="ieee")
    # Rounded to the down projection's dtype, as its GEMM's backward takes the gradient.
    dgate = dgate.to(down_dtype)
    projected = row_ids[:, None] * (2 * rank) + rank_ids[None, :]
    down_h = tl.load(projected_ptr + projected, mask=rank_tile, other=0.0)
    down_m = tl.load(projected_ptr + projected + rank, mask=rank_tile, other=0.0)
    coefficient_h = rstd_h * rstd_h * rstd_h * tl.sum(dgate.to(tl.float32) * down_h, axis=1) / hidden
    coefficient_m = rstd_m * rstd_m * rstd_m * tl.sum(dgate.to(tl.float32) * down_m, axis=1) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        tile = in_row[:, None] & in_col[None, :]
        forget, gain, _, _ = _gate_projections(gate_in, forget_ptr, gain_ptr, rank_ids, cols, in_rank, in_col, rank)
        down_h_tile, down_m_tile = _down_tiles(down_ptr, rank_ids, cols, in_rank, in_col, hidden, down_stride)
        grad = _load_rows(grad_ptr, row_ids, cols, grad_stride, tile)
        h = _load_rows(hidden_ptr, row_ids, cols, hidden_stride, tile)
        m = _load_rows(message_ptr, row_ids, cols, message_stride, tile)
        dn_h = tl.dot(dgate, down_h_tile, input_precision="ieee")
        dn_m = tl.dot(dgate, down_m_tile, input_precision="ieee")
        dh = grad * (1.0 - forget) + rstd_h[:, None] * dn_h - h * coefficient_h[:, None]
        dm = grad * gain + rstd_m[:, None] * dn_m - m * coefficient_m[:, None]
        cells = row_ids[:, None] * hidden + cols[None, :]
        tl.store(dhidden_ptr + cells, dh.to(dhidden_ptr.dtype.element_ty), mask=tile)
        tl.store(dmessage_ptr + cells, dm.to(dmessage_ptr.dtype.element_ty), mask=tile)


def _rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` as ``[rows, hidden]``: a view where its rows are contiguous, a multiple of 16 elements apart and start
    16-byte aligned, the layout the warm-up compiles the kernels for, else a contiguous copy, which a fresh allocation
    aligns."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(-1) != 1 or rows.stride(0) % 16 or rows.data_ptr() % 16:
        return rows.clone(memory_format=torch.contiguous_format)
    return rows


def _packed(weight: torch.Tensor) -> torch.Tensor:
    """``weight`` contiguous and 16-byte aligned, as the kernels index it, copied where it is not."""
    if not weight.is_contiguous() or weight.data_ptr() % 16:
        return weight.clone(memory_format=torch.contiguous_format)
    return weight


def _launch(config: dict, rows: int, rank: int) -> tuple[tuple[int], dict]:
    """The grid and launch options of ``config`` for ``rows`` rows at ``rank``."""
    return (triton.cdiv(rows, config["BLOCK_ROWS"]),), {"RANK": max(16, triton.next_power_of_2(rank)), **config}


class _MessageGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, down, forget, gain, eps: float) -> torch.Tensor:
        hidden_rows, message_rows = _rows(hidden_states), _rows(message)
        rows, hidden = hidden_rows.shape
        rank = down.shape[0]
        out = torch.empty(rows, hidden, device=hidden_rows.device, dtype=torch.float32)
        gate = torch.empty(rows, rank, device=hidden_rows.device, dtype=torch.float32)
        # Per row, the down projection of the unnormalized hidden half, then of the message half.
        projected = torch.empty(rows, 2 * rank, device=hidden_rows.device, dtype=torch.float32)
        rstd = torch.empty(rows, 2, device=hidden_rows.device, dtype=torch.float32)
        grid, options = _launch(_FORWARD, rows, rank)
        _fwd_kernel[grid](
            hidden_rows, message_rows, down, forget, gain, out, gate, projected, rstd,
            rows, hidden, rank, hidden_rows.stride(0), message_rows.stride(0), down.stride(0), eps, **options,
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows, down, forget, gain, gate, projected, rstd)
        ctx.shapes = (hidden_states.shape, message.shape)
        return out.view(hidden_states.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_rows, message_rows, down, forget, gain, gate, projected, rstd = ctx.saved_tensors
        hidden_shape, message_shape = ctx.shapes
        rows, hidden = hidden_rows.shape
        rank = down.shape[0]
        grad = _rows(grad_out.float())
        dhidden = torch.empty(rows, hidden, device=grad.device, dtype=hidden_rows.dtype)
        dmessage = torch.empty(rows, hidden, device=grad.device, dtype=message_rows.dtype)
        grid, options = _launch(_BACKWARD, rows, rank)
        _bwd_kernel[grid](
            grad, hidden_rows, message_rows, down, forget, gain, gate, projected, rstd, dhidden, dmessage,
            rows, hidden, rank, grad.stride(0), hidden_rows.stride(0), message_rows.stride(0), down.stride(0),
            **options,
        )  # fmt: skip
        return dhidden.view(hidden_shape), dmessage.view(message_shape), None, None, None, None


def message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``(1 - tanh(F @ g)) * h + tanh(A @ g) * m`` for the ``[..., hidden]`` ``hidden_states`` ``h`` and ``message``
    ``m``, where ``g = D @ cat(norm(h), norm(m))`` with ``norm(x) = x * rsqrt(mean(x²) + eps)`` in fp32, ``D`` the
    ``[rank, 2 * hidden]`` ``down_weight`` and ``F``, ``A`` the ``[hidden, rank]`` ``forget_weight`` and
    ``gain_weight``. Returns ``[..., hidden]`` fp32; the gradients reach both inputs in their own dtypes. The weights
    are frozen, bf16 or fp32, the two gate projections in one dtype, with a rank of at most ``MAX_RANK``; on CUDA, with
    ``hidden`` a multiple of 16. With fp32 projections the kernels keep fp32's precision but run slower than the eager
    gate at 1,024 rows."""
    hidden = hidden_states.shape[-1]
    rank = down_weight.shape[0]
    if hidden_states.shape != message.shape or tuple(down_weight.shape) != (rank, 2 * hidden):
        raise ValueError(
            f"hidden states {tuple(hidden_states.shape)}, message {tuple(message.shape)} and down projection "
            f"{tuple(down_weight.shape)} do not share their hidden size"
        )
    if not tuple(forget_weight.shape) == tuple(gain_weight.shape) == (hidden, rank):
        raise ValueError(
            f"gate projections {tuple(forget_weight.shape)} and {tuple(gain_weight.shape)} are not [{hidden}, {rank}]"
        )
    if rank > MAX_RANK or hidden % 16:
        raise ValueError(f"a rank of {rank} or a hidden size of {hidden} the kernels do not take; run the eager gate")
    if forget_weight.dtype != gain_weight.dtype:
        raise ValueError(f"gate projections in {forget_weight.dtype} and {gain_weight.dtype}; cast them to one dtype")
    if down_weight.requires_grad or forget_weight.requires_grad or gain_weight.requires_grad:
        raise ValueError("the kernels leave the projections without a gradient; run the eager gate to train them")
    return _MessageGate.apply(
        hidden_states, message, _packed(down_weight), _packed(forget_weight), _packed(gain_weight), eps
    )


def warm_message_gate_kernels(
    device: torch.device,
    hidden_dtype: torch.dtype,
    message_dtype: torch.dtype,
    down_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    hidden: int,
    rank: int,
) -> None:
    """Compile the forward and backward that gates of ``rank`` over ``hidden`` features run, with inputs in
    ``hidden_dtype`` and ``message_dtype``, the down projection in ``down_dtype`` and the gate projections in
    ``gate_dtype``. Every call runs the one variant this compiles: :func:`message_gate` takes ``hidden`` a multiple of
    16 and copies rows the variant does not cover. Rank-local."""
    hidden_states = torch.zeros(1, hidden, device=device, dtype=hidden_dtype, requires_grad=True)
    message = torch.zeros(1, hidden, device=device, dtype=message_dtype, requires_grad=True)
    down = torch.zeros(rank, 2 * hidden, device=device, dtype=down_dtype)
    forget = torch.zeros(hidden, rank, device=device, dtype=gate_dtype)
    gain = torch.zeros(hidden, rank, device=device, dtype=gate_dtype)
    out = message_gate(hidden_states, message, down, forget, gain, eps=1e-6)
    torch.autograd.grad(out, (hidden_states, message), torch.ones_like(out))
