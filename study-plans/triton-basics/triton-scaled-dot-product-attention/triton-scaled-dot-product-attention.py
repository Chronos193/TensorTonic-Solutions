import torch
import triton
import triton.language as tl


@triton.jit
def matmul_qk_kernel(
    Q_ptr, K_ptr, S_ptr,
    N, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    start_ptr_row = pid_row*D*BLOCK_M
    start_ptr_col = pid_col*BLOCK_N

    iters = tl.cdiv(D, BLOCK_D)

    out_block = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    for i in range(iters):
        start_q = start_ptr_row + i*BLOCK_D
        offset_q = tl.arange(0, BLOCK_M)[:, None]*D + tl.arange(0, BLOCK_D)[None, :]
        mask_q = (pid_row*BLOCK_M + tl.arange(0, BLOCK_M) < N)[:, None] & (i*BLOCK_D + tl.arange(0, BLOCK_D) < D)[None, :]

        q_block = tl.load(Q_ptr + start_q + offset_q, mask=mask_q, other=0.0)

        start_k = pid_col * BLOCK_N * D + i * BLOCK_D
        offset_k = tl.arange(0, BLOCK_N)[:, None] * D + tl.arange(0, BLOCK_D)[None, :]
        mask_k = (pid_col * BLOCK_N + tl.arange(0, BLOCK_N) < N)[:, None] & (i * BLOCK_D + tl.arange(0, BLOCK_D) < D)[None, :]
        k_block = tl.load(K_ptr + start_k + offset_k, mask=mask_k, other=0.0)

        out_block += tl.sum(q_block[:, None, :] * k_block[None, :, :], axis=2)

    out_offset = (pid_row*BLOCK_M + tl.arange(0, BLOCK_M)[:, None])*N + (pid_col*BLOCK_N + tl.arange(0, BLOCK_N)[None, :])
    out_mask = ((pid_row*BLOCK_M + tl.arange(0, BLOCK_M)) < N)[:, None] & ((pid_col*BLOCK_N + tl.arange(0, BLOCK_N)) < N)[None, :]

    tl.store(S_ptr+out_offset, out_block*scale, mask=out_mask)


@triton.jit
def softmax_rows_kernel(
    S_ptr, N, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    start = pid*N
    offset = tl.arange(0, BLOCK_N)
    mask = offset < N
    
    s_row = tl.load(S_ptr+start+offset, mask=mask, other=-float("inf"))
    s_row = s_row - tl.max(s_row, axis=0)
    temp = tl.exp(s_row)
    din = tl.sum(temp, axis=0)
    out = temp/din

    tl.store(S_ptr+start+offset, out, mask=mask)
    pass


@triton.jit
def matmul_av_kernel(
    S_ptr, V_ptr, out_ptr,
    N, D,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    start_ptr_row = pid_row*N*BLOCK_M
    start_ptr_col = pid_col*BLOCK_D

    iters = tl.cdiv(N, BLOCK_N)

    out_block = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    
    for i in range(iters):
        start_s = start_ptr_row + i*BLOCK_N
        offset_s = tl.arange(0, BLOCK_M)[:, None]*N + tl.arange(0, BLOCK_N)[None, :]
        mask_s = (pid_row*BLOCK_M + tl.arange(0, BLOCK_M) < N)[:, None] & (i*BLOCK_N + tl.arange(0, BLOCK_N) < N)[None, :]

        s_block = tl.load(S_ptr + start_s + offset_s, mask=mask_s, other=0.0)

        start_v = i * BLOCK_N * D + pid_col * BLOCK_D
        offset_v = tl.arange(0, BLOCK_N)[:, None] * D + tl.arange(0, BLOCK_D)[None, :]
        mask_v = (i * BLOCK_N + tl.arange(0, BLOCK_N) < N)[:, None] & (pid_col * BLOCK_D + tl.arange(0, BLOCK_D) < D)[None, :]
        v_block = tl.load(V_ptr + start_v + offset_v, mask=mask_v, other=0.0)
        
        out_block += tl.sum(s_block[:, :, None] * v_block[None, :, :], axis=1)

    out_offset = (pid_row*BLOCK_M + tl.arange(0, BLOCK_M)[:, None])*D + (pid_col*BLOCK_D + tl.arange(0, BLOCK_D)[None, :])
    out_mask = ((pid_row*BLOCK_M + tl.arange(0, BLOCK_M)) < N)[:, None] & ((pid_col*BLOCK_D + tl.arange(0, BLOCK_D)) < D)[None, :]

    tl.store(out_ptr+out_offset, out_block, mask=out_mask)


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch the three-stage attention: QK^T -> softmax -> @V.
    """
    N, D = Q.shape
    scale = 1.0 / (D ** 0.5)
    S = torch.empty((N, N), device=Q.device, dtype=torch.float32)

    BLOCK_M = 1
    BLOCK_N = 16
    BLOCK_D = 1
    while BLOCK_D < D:
        BLOCK_D *= 2
    BLOCK_N_PADDED = 1
    while BLOCK_N_PADDED < N:
        BLOCK_N_PADDED *= 2

    grid_qk = ((N + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
    matmul_qk_kernel[grid_qk](
        Q, K, S, N, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    softmax_rows_kernel[(N,)](S, N, BLOCK_N=BLOCK_N_PADDED)

    grid_av = ((N + BLOCK_M - 1) // BLOCK_M,)
    matmul_av_kernel[grid_av](
        S, V, out, N, D,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )