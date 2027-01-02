import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, x_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    # Write code here
    row = tl.program_id(axis=0)
    start = row * x_row_stride
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offset = start + cols

    x = tl.load(x_ptr + offset, mask=mask, other=float('-inf')).to(tl.float32) # just in case...

    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    out = num/den

    tl.store(out_ptr + row*out_row_stride + cols, out, mask=mask)

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch softmax_kernel with one program per row.
    """
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    softmax_kernel[grid](
        x, out, x.stride(0), out.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )