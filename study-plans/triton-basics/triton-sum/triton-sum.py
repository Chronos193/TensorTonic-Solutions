import torch
import triton
import triton.language as tl


@triton.jit
def sum_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    start = pid*BLOCK_SIZE
    offset = tl.arange(0, BLOCK_SIZE)
    mask = start+offset < n
    x = tl.load(x_ptr+start+offset, mask=mask, other=0.0)
    local_sum = tl.sum(x, axis=0)
    tl.atomic_add(out_ptr, local_sum)
    pass


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch sum_kernel on the provided tensors.
    """
    n = x.numel()
    out.zero_()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    sum_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)