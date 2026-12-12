"""Fused Triton selective log-softmax matching PyTorch's ``F.log_softmax(logits, dim=-1).gather(-1, index)``
without materializing the ``[N, V]`` log-softmax tensor (saving ~7.6 GB at ``N=25k, V=152k`` and cutting HBM
traffic by ~2-3x in forward+backward). Computes online logsumexp in fp32 and casts output to ``logits.dtype``."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _selective_lse_fwd_kernel(
        logits_ptr,
        index_ptr,
        out_ptr,
        lse_ptr,
        stride_row,
        V: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = logits_ptr + row.to(tl.int64) * stride_row

        m = tl.full((), -float("inf"), dtype=tl.float32)
        d = tl.zeros((), dtype=tl.float32)
        for off in range(0, V, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(x, axis=0)
            new_m = tl.maximum(m, block_max)
            d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
            m = new_m

        lse = m + tl.log(d)
        target_id = tl.load(index_ptr + row).to(tl.int64)
        target_val = tl.load(row_ptr + target_id).to(tl.float32)
        out_val = target_val - lse
        tl.store(lse_ptr + row, lse)
        tl.store(out_ptr + row, out_val.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _selective_lse_bwd_kernel(
        logits_ptr,
        index_ptr,
        lse_ptr,
        grad_out_ptr,
        grad_logits_ptr,
        stride_logits_row,
        stride_grad_row,
        V: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_v = tl.program_id(1)
        cols = pid_v * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < V

        row_logits_ptr = logits_ptr + row.to(tl.int64) * stride_logits_row
        row_grad_ptr = grad_logits_ptr + row.to(tl.int64) * stride_grad_row

        x = tl.load(row_logits_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        lse = tl.load(lse_ptr + row)
        grad_out = tl.load(grad_out_ptr + row).to(tl.float32)
        target_id = tl.load(index_ptr + row)

        probs = tl.exp(x - lse)
        indicator = tl.where(cols == target_id, 1.0, 0.0)
        grad_x = grad_out * (indicator - probs)
        tl.store(row_grad_ptr + cols, grad_x.to(grad_logits_ptr.dtype.element_ty), mask=mask)


class _FastSelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits_2d: torch.Tensor, index_1d: torch.Tensor) -> torch.Tensor:
        logits_2d = logits_2d.contiguous()
        index_1d = index_1d.contiguous()
        N, V = logits_2d.shape
        out = torch.empty(N, dtype=logits_2d.dtype, device=logits_2d.device)
        lse = torch.empty(N, dtype=torch.float32, device=logits_2d.device)
        block_size = 4096 if V >= 4096 else triton.next_power_of_2(max(V, 16))
        num_warps = 8 if block_size >= 4096 else 4
        _selective_lse_fwd_kernel[(N,)](
            logits_2d,
            index_1d,
            out,
            lse,
            logits_2d.stride(0),
            V=V,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        ctx.save_for_backward(logits_2d, index_1d, lse)
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        logits_2d, index_1d, lse = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        N, V = logits_2d.shape
        grad_logits = torch.empty_like(logits_2d)
        block_size = ctx.block_size
        grid = (N, triton.cdiv(V, block_size))
        _selective_lse_bwd_kernel[grid](
            logits_2d,
            index_1d,
            lse,
            grad_out,
            grad_logits,
            logits_2d.stride(0),
            grad_logits.stride(0),
            V=V,
            BLOCK_SIZE=block_size,
            num_warps=ctx.num_warps,
        )
        return grad_logits, None


def fast_selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``F.log_softmax(logits, dim=-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)`` without allocating ``[N, V]``
    log-softmax intermediates on CUDA. Preserves exact ``logits.dtype`` output with fp32 online logsumexp."""
    if logits.shape[:-1] != index.shape:
        raise ValueError(
            f"fast_selective_log_softmax expects logits shape {tuple(index.shape) + (logits.size(-1),)}, "
            f"got {tuple(logits.shape)} and index {tuple(index.shape)}."
        )
    V = logits.size(-1)
    if (
        not _HAS_TRITON
        or not logits.is_cuda
        or V == 0
        or index.numel() == 0
        or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        logps = F.log_softmax(logits, dim=-1)
        return logps.gather(-1, index.unsqueeze(-1)).squeeze(-1)

    flat_logits = logits.reshape(-1, V)
    flat_index = index.reshape(-1)
    return _FastSelectiveLogSoftmax.apply(flat_logits, flat_index).view(index.shape)
