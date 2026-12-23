import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    N, D,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)

    half_d = D // 2
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < half_d

    row_offset = row_idx * D
    cos_sin_offset = row_idx * half_d

    x_even = tl.load(x_ptr + row_offset + 2 * idx, mask=mask, other=0.0)
    x_odd  = tl.load(x_ptr + row_offset + 2 * idx + 1, mask=mask, other=0.0)

    cos = tl.load(cos_ptr + cos_sin_offset + idx, mask=mask, other=0.0)
    sin = tl.load(sin_ptr + cos_sin_offset + idx, mask=mask, other=0.0)

    out_even = x_even * cos - x_odd * sin
    out_odd  = x_even * sin + x_odd * cos

    tl.store(out_ptr + row_offset + 2 * idx, out_even, mask=mask)
    tl.store(out_ptr + row_offset + 2 * idx + 1, out_odd, mask=mask)


def solve(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch the RoPE kernel: rotate pairs of channels with per-row (cos, sin) tables.
    """
    N, D = x.shape
    BLOCK_SIZE = 1
    while BLOCK_SIZE < D // 2:
        BLOCK_SIZE *= 2
    if BLOCK_SIZE < 1:
        BLOCK_SIZE = 1
    grid = (N,)
    rope_kernel[grid](x, cos, sin, out, N, D, BLOCK_SIZE=BLOCK_SIZE)