import torch
import triton
import triton.language as tl


@triton.jit
def block_ptr_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    
    block_a_ptr = tl.make_block_ptr(
        base = a_ptr,
        shape = (M, K),
        strides = (stride_am, stride_ak),
        offsets = (pid_row*BLOCK_M, 0),
        block_shape = (BLOCK_M, BLOCK_K),
        order = (1, 0)
    )
    block_b_ptr = tl.make_block_ptr(
        base = b_ptr,
        shape = (K, N),
        strides = (stride_bk, stride_bn),
        offsets = (0, pid_col*BLOCK_N),
        block_shape = (BLOCK_K, BLOCK_N),
        order = (1, 0)
    )
    block_c_ptr = tl.make_block_ptr(
        base = c_ptr,
        shape = (M, N),
        strides = (stride_cm, stride_cn),
        offsets = (pid_row*BLOCK_M, pid_col*BLOCK_N),
        block_shape = (BLOCK_M, BLOCK_N),
        order = (1, 0)
    )

    iters = tl.cdiv(K, BLOCK_K)
    c_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for i in range(iters):
        a_block = tl.load(block_a_ptr, boundary_check=(0, 1), padding_option="zero")
        block_a_ptr = tl.advance(block_a_ptr, (0, BLOCK_K))

        b_block = tl.load(block_b_ptr, boundary_check=(0, 1), padding_option="zero")
        block_b_ptr = tl.advance(block_b_ptr, (BLOCK_K, 0))

        c_acc = tl.dot(a_block, b_block, acc=c_acc, allow_tf32=False)

    tl.store(block_c_ptr, c_acc.to(c_ptr.dtype.element_ty), boundary_check=(0, 1))

    


def solve(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch block_ptr_matmul_kernel using tl.make_block_ptr and tl.advance.
    """
    M, K = A.shape
    K2, N = B.shape
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    block_ptr_matmul_kernel[grid](
        A, B, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )