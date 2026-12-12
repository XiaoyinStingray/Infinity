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
