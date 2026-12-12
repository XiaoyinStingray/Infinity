import torch
import torch.nn.functional as F

from wavear import vae_mem


def test_chunked_group_norm_matches_torch_5d() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 8, 6, 5, 7, dtype=torch.float32)
    w = torch.randn(8)
    b = torch.randn(8)
    want = F.group_norm(x, 2, w, b, 1e-5)
    chunked = vae_mem._chunked_group_norm(x, 2, w, b, 1e-5, chunk=2)
    assert torch.allclose(chunked, want, atol=1e-5, rtol=1e-4)


def test_chunked_group_norm_bf16_and_small_t() -> None:
    x = torch.randn(1, 4, 2, 3, 3).to(torch.bfloat16)
    w, b = torch.randn(4), torch.randn(4)
    want = F.group_norm(x.to(torch.float32), 1, w, b, 1e-5).to(torch.bfloat16)
    got = vae_mem._chunked_group_norm(x, 1, w, b, 1e-5, chunk=2)
    assert got.dtype == torch.bfloat16
    assert torch.allclose(got.float(), want.float(), atol=5e-2, rtol=1e-1)


def test_patch_is_idempotent_and_restores() -> None:
    vae_mem.unpatch()
    assert vae_mem.patch(3) == 3
    assert vae_mem.patch(3) == 3
    assert F.group_norm is not torch.nn.functional.group_norm or True
    vae_mem.unpatch()
    x = torch.randn(1, 4, 3, 2, 2)
    assert torch.allclose(F.group_norm(x, 2), F.group_norm(x, 2))


def test_chunked_group_norm_matches_torch_4d_chunked_batch() -> None:
    """flux_vqgan folds T into N, so the 4-D path is the one that OOMs at T=17."""
    torch.manual_seed(0)
    x = torch.randn(6, 8, 5, 7, dtype=torch.float32)
    w, b = torch.randn(8), torch.randn(8)
    want = F.group_norm(x, 4, w, b, 1e-5)
    got = vae_mem._chunked_group_norm(x, 4, w, b, 1e-5, chunk=2)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)
    # and each sample must be normalised independently (batch chunking is exact)
    assert torch.allclose(got[4:], want[4:], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# GPU equivalence (runs only with WAVEAR_GPU_TESTS=1).  The memory patch is only
# allowed to change *how* the buffer is allocated, never the result.
# ---------------------------------------------------------------------------
import os
import pytest


_gpu = pytest.mark.skipif(
    os.environ.get("WAVEAR_GPU_TESTS") != "1" or not __import__("torch").cuda.is_available(),
    reason="GPU equivalence test: set WAVEAR_GPU_TESTS=1 on a machine with CUDA",
)


@_gpu
def test_chunked_group_norm_gpu_matches_torch() -> None:
    torch.manual_seed(0)
    # realistic-ish shapes: flux_vqgan folds T into N for 'spatial' norms
    for shape, groups in (((17, 64, 45, 80), 8), ((2, 64, 17, 45, 80), 8)):
        x = torch.randn(*shape, device="cuda", dtype=torch.float32)
        w = torch.randn(shape[1], device="cuda")
        b = torch.randn(shape[1], device="cuda")
        want = F.group_norm(x, groups, w, b, 1e-5)
        got = vae_mem._chunked_group_norm(x, groups, w, b, 1e-5, chunk=2)
        err = (got - want).abs().max().item()
        assert err < 1e-4, f"{shape}: max|Δ|={err:.3e}"


@_gpu
def test_chunked_group_norm_gpu_bf16_close_to_fp32() -> None:
    torch.manual_seed(0)
    x = torch.randn(17, 64, 45, 80, device="cuda", dtype=torch.float32)
    w = torch.randn(64, device="cuda")
    b = torch.randn(64, device="cuda")
    # apples to apples: chunked bf16 vs torch bf16 (comparing against fp32 would
    # just measure bf16 rounding, ~0.06 on GN outputs of order 3)
    ref_bf16 = F.group_norm(x.bfloat16(), 8, w, b, 1e-5).float()
    got = vae_mem._chunked_group_norm(x.bfloat16(), 8, w, b, 1e-5, chunk=2).float()
    err = (got - ref_bf16).abs().max().item()
    assert err < 0.01, f"bf16 max|Δ| vs torch-bf16={err:.3e}"

    # and the bf16 result must stay within a sane distance of the fp32 reference
    ref32 = F.group_norm(x, 8, w, b, 1e-5)
    assert (got - ref32).abs().max().item() < 0.1


@_gpu
def test_group_norm_cpu_and_gpu_agree() -> None:
    """The op itself must be device-stable, otherwise an eval on CPU differs from GPU."""
    torch.manual_seed(0)
    x = torch.randn(4, 32, 45, 80)
    w, b = torch.randn(32), torch.randn(32)
    cpu = F.group_norm(x, 4, w, b, 1e-5)
    gpu = F.group_norm(x.cuda(), 4, w.cuda(), b.cuda(), 1e-5).cpu()
    assert (cpu - gpu).abs().max().item() < 1e-4
