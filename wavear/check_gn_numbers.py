"""Print the actual error numbers for the chunked GroupNorm (dev check)."""
import torch
import torch.nn.functional as F

from wavear import vae_mem

torch.manual_seed(0)
dev = "cuda"
x = torch.randn(17, 64, 45, 80, device=dev)
w, b = torch.randn(64, device=dev), torch.randn(64, device=dev)

ref32 = F.group_norm(x, 8, w, b, 1e-5)
chunk32 = vae_mem._chunked_group_norm(x, 8, w, b, 1e-5, chunk=2)
print(f"fp32 GPU: chunked vs torch        max|d| = {(chunk32 - ref32).abs().max():.3e}")

cpu_ref = F.group_norm(x.cpu(), 8, w.cpu(), b.cpu(), 1e-5)
print(f"fp32: torch CPU vs torch GPU      max|d| = {(cpu_ref - ref32.cpu()).abs().max():.3e}")

xb, wb, bb = x.bfloat16(), w.bfloat16(), b.bfloat16()
ref_b = F.group_norm(xb, 8, wb, bb, 1e-5).float()
chunk_b = vae_mem._chunked_group_norm(xb, 8, wb, bb, 1e-5, chunk=2).float()
print(f"bf16 GPU: chunked vs torch-bf16   max|d| = {(chunk_b - ref_b).abs().max():.3e}")
print(f"bf16 vs fp32 reference           max|d| = {(chunk_b - ref32).abs().max():.3e}")
print(f"  (GN output scale: mean|y| = {ref32.abs().mean():.3f}, max|y| = {ref32.abs().max():.3f})")
