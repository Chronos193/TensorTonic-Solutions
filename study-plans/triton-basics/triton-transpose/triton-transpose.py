import torch
import triton
import triton.language as tl


@triton.jit
def transpose_kernel(
    a_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    stride_on, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Write code here
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    block_a_ptr = tl.make_block_ptr(
        base = a_ptr,
        shape = (M, N),
        strides = (stride_am, stride_an),
        offsets = (pid_row*BLOCK_M, pid_col*BLOCK_N),
        block_shape = (BLOCK_M, BLOCK_N),
        order = (1, 0),
    )
    
    block_o_ptr = tl.make_block_ptr(
        base = out_ptr,
        shape = (N, M),
        strides = (stride_on, stride_om),
        offsets = (pid_col*BLOCK_N, pid_row*BLOCK_M),
        block_shape = (BLOCK_N, BLOCK_M),
        order = (1, 0),
    )

    a_chunk = tl.load(block_a_ptr, boundary_check=(0, 1), padding_option='zero')
    o_chunk = tl.trans(a_chunk, 1, 0)

    tl.store(block_o_ptr, o_chunk, boundary_check=(0, 1))
    


def solve(A: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch transpose_kernel: out[j, i] = A[i, j].
    """
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    transpose_kernel[grid](
        A, out,
        M, N,
        A.stride(0), A.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )