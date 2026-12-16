
import torch
import time

assert torch.cuda.is_available(), "CUDA is not available!"

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))

a = torch.randn(8000, 8000, device=device)
b = torch.randn(8000, 8000, device=device)

start = time.time()
c = a @ b
torch.cuda.synchronize()

print("Matrix multiplication successful")
print("Device:", c.device)
print("Time:", round(time.time() - start, 3), "seconds")
print("Allocated VRAM:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
