import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, z, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    a = tl.load(x + offsets, mask=mask)
    b = tl.load(y + offsets, mask=mask)

    tl.store(z + offsets, a + b, mask=mask)


n = 10000

x = torch.rand(n, device="cuda")
y = torch.rand(n, device="cuda")
z = torch.empty_like(x)

BLOCK_SIZE = 256
grid = (triton.cdiv(n, BLOCK_SIZE),)

add_kernel[grid](x, y, z, n, BLOCK_SIZE)

torch.cuda.synchronize()

print("最大误差:", (z - (x + y)).abs().max().item())
print("计算正确:", torch.allclose(z, x + y))