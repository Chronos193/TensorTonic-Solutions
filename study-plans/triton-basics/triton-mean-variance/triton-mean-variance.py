import torch
import triton
import triton.language as tl


@triton.jit
def mean_var_kernel(x_ptr, sum_ptr, sumsq_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Write code here
    pid = tl.program_id(axis=0)
    offset = pid*BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n

    x = tl.load(x_ptr+offset, mask=mask, other=0.0)
    ref = tl.load(x_ptr)

    x = tl.where(mask, x-ref, 0.0)
    x_sum = tl.sum(x, axis=0)
    x_sumsq = tl.sum(x*x, axis=0)

    tl.atomic_add(sum_ptr, x_sum)
    tl.atomic_add(sumsq_ptr, x_sumsq)


def solve(x: torch.Tensor, mean_out: torch.Tensor, var_out: torch.Tensor) -> None:
    """
    Launch mean_var_kernel and finalize mean and variance.
    """
    n = x.numel()
    sum_buf = torch.zeros(1, device='cuda', dtype=torch.float64)
    sumsq_buf = torch.zeros(1, device='cuda', dtype=torch.float64)
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    mean_var_kernel[grid](x, sum_buf, sumsq_buf, n, BLOCK_SIZE=BLOCK_SIZE)
    mean_delta = sum_buf / n
    mean = x[0].double() + mean_delta
    var = sumsq_buf / n - mean_delta * mean_delta
    mean_out.copy_(mean)
    var_out.copy_(var)