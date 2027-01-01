import torch
import triton
import triton.language as tl


@triton.jit
def vectorized_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Write code here
    pid = tl.program_id(axis=0)
    start = pid * BLOCK_SIZE
    offset = start + tl.arange(0, BLOCK_SIZE)
    mask = offset < n

    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)

    out = x + y

    tl.store(out_ptr + offset, out, mask=mask)

def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch one program per tile of contiguous elements.
    """
    n = x.numel()
    BLOCK_SIZE = 4096
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vectorized_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)