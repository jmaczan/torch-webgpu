"""FFT kernels: every code path (direct mixed-radix, four-step, Bluestein),
layouts, normalization, and the stft pipeline of audio models."""

import pytest
import torch
import torch_webgpu  # noqa: F401

pytestmark = pytest.mark.no_fallback

DIRECT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 27, 32, 49, 64, 100, 121, 128, 143, 169, 210, 256, 400, 480, 512, 1024]
LARGE = [2048, 4096, 5000, 16384, 22050, 65536, 3 * 2**15, 2**20]
BLUESTEIN = [17, 19, 31, 34, 97, 221, 257, 1009, 2 * 997]


def _check(a, b, n):
    """Relative to the rms of the spectrum (FFT errors are absolute)."""
    b = b.to(a.dtype)
    err = (a.cpu() - b).abs().max().item()
    rms = b.abs().square().mean().sqrt().item() + 1e-12
    assert err / rms < 4e-6 * (1 + torch.log2(torch.tensor(float(n))).item()), f"n={n}: error {err / rms:.2e}"


@pytest.mark.parametrize("n", DIRECT + LARGE + BLUESTEIN)
def test_lengths(n):
    batch = 3 if n < 2**17 else 1
    x = torch.randn(batch, n, dtype=torch.complex64)
    r = torch.randn(batch, n)
    xd, rd, x64, r64 = x.to("webgpu"), r.to("webgpu"), x.to(torch.complex128), r.double()
    _check(torch.fft.fft(xd), torch.fft.fft(x64), n)
    _check(torch.fft.ifft(xd, norm="forward"), torch.fft.ifft(x64, norm="forward"), n)
    _check(torch.fft.rfft(rd), torch.fft.rfft(r64), n)
    h = torch.fft.rfft(r64)
    _check(torch.fft.irfft(h.to(torch.complex64).to("webgpu"), n=n), torch.fft.irfft(h, n=n), n)


@pytest.mark.parametrize("norm", ["forward", "backward", "ortho"])
def test_multi_dim_and_norm(norm):
    x = torch.randn(2, 6, 10, 17, dtype=torch.complex64)
    for f in (torch.fft.fftn, torch.fft.ifftn):
        torch.testing.assert_close(f(x.to("webgpu"), norm=norm).cpu(), f(x, norm=norm), atol=1e-4, rtol=1e-4)
    r = torch.randn(3, 8, 9, 12)
    a, b = torch.fft.rfftn(r.to("webgpu"), dim=(1, 2, 3), norm=norm), torch.fft.rfftn(r, dim=(1, 2, 3), norm=norm)
    torch.testing.assert_close(a.cpu(), b, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(torch.fft.irfftn(a, s=(8, 9, 12), dim=(1, 2, 3), norm=norm).cpu(), r, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("n", [12, 34, 2048])
def test_layouts(n):
    """Non-last dims, strided / offset / conjugated inputs, many batch rows."""
    x = torch.randn(4, n, 5, dtype=torch.complex64)
    d = x.to("webgpu")
    for f in (lambda t: torch.fft.fft(t, dim=1), lambda t: torch.fft.fft(t[1:, :, ::2], dim=1),
              lambda t: torch.fft.fft(t.conj(), dim=1), lambda t: torch.fft.fft(t.transpose(0, 2), dim=1),
              lambda t: torch.fft.rfft(t.real, dim=1), lambda t: torch.fft.rfft(t.imag[:, :, 1:], dim=1)):
        a, b = f(d).cpu(), f(x)
        torch.testing.assert_close(a, b, atol=1e-6 * n, rtol=1e-4)
    if n == 12:
        y = torch.randn(70001, n, dtype=torch.complex64)  # more rows than workgroups per dimension
        torch.testing.assert_close(torch.fft.fft(y.to("webgpu")).cpu(), torch.fft.fft(y), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n_fft,hop", [(400, 160), (1024, 256), (512, 100)])
def test_stft_istft(n_fft, hop):
    x = torch.randn(2, 16000)
    w = torch.hann_window(n_fft)
    def spec(t, w):
        return torch.stft(t, n_fft, hop, window=w, return_complex=True)
    s, sd = spec(x, w), spec(x.to("webgpu"), w.to("webgpu"))
    torch.testing.assert_close(sd.cpu(), s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close((sd.abs() ** 2).cpu(), s.abs() ** 2, atol=1e-2, rtol=1e-3)
    length = s.shape[-1] * hop - hop
    a = torch.istft(sd, n_fft, hop, window=w.to("webgpu"), length=length)
    torch.testing.assert_close(a.cpu(), torch.istft(s, n_fft, hop, window=w, length=length), atol=1e-5, rtol=1e-4)


def test_grad():
    x = torch.randn(3, 30)
    def f(t):
        t = t.requires_grad_()
        s = torch.fft.rfft(t)
        (torch.fft.irfft(s * s, n=30).square().sum() + s.abs().sum()).backward()
        return t.grad
    torch.testing.assert_close(f(x.to("webgpu")).cpu(), f(x.clone()), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dim,size,step", [(1, 4, 2), (1, 3, 5), (0, 2, 1), (2, 5, 5)])
def test_unfold_backward(dim, size, step):
    x = torch.randn(6, 17, 10)
    def f(t):
        t = t.requires_grad_()
        u = t.unfold(dim, size, step)
        (u * u * torch.arange(u.numel(), device=t.device).view(u.shape)).sum().backward()
        return t.grad
    torch.testing.assert_close(f(x.to("webgpu")).cpu(), f(x.clone()), atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("dims", [(1,), (0, 2), (2, 0, 1)])
@pytest.mark.parametrize("perm", [(0, 1, 2), (2, 0, 1)])
def test_output_layout_matches_meta(dims, perm):
    """Compiled graphs use the strides PyTorch's meta functions predict."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    c = torch.randn(4, 6, 10, dtype=torch.complex64, device="webgpu").permute(perm)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        f = mode.from_tensor(c)
        fr = mode.from_tensor(c.real)
        fake = [torch._fft_c2c(f, dims, 0, True), torch._fft_r2c(fr, dims, 0, True), torch._fft_r2c(fr, dims, 0, False),
                torch._fft_c2r(f, dims, 0, 7)]
    real = [torch._fft_c2c(c, dims, 0, True), torch._fft_r2c(c.real, dims, 0, True), torch._fft_r2c(c.real, dims, 0, False),
            torch._fft_c2r(c, dims, 0, 7)]
    assert [(t.shape, t.stride()) for t in real] == [(t.shape, t.stride()) for t in fake]
