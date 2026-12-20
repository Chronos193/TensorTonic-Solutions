import torch
import triton
import triton.language as tl


@triton.jit
def dropout_kernel(
    x_ptr, mask_ptr, out_ptr,
    n, p,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    start = pid*BLOCK_SIZE
    offset = tl.arange(0, BLOCK_SIZE)
    mask_one = start+offset < n
    mask_two = tl.load(mask_ptr+start+offset, mask=mask_one, other=0.0)

    mask = mask_one and (mask_two != 0.0)

    x = tl.load(x_ptr+start+offset, mask=mask, other=0.0)
    out = x*(1/(1-p))
    
    tl.store(out_ptr+start+offset, out, mask=mask_one)


def solve(x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, p: float) -> None:
    """
    Launch the dropout kernel: 1D grid over the input vector.
    """
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    dropout_kernel[grid](
        x, mask, out,
        n, p,
        BLOCK_SIZE=BLOCK_SIZE,
    )