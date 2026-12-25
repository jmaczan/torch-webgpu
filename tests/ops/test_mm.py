import pytest
import torch
import torch_webgpu  # noqa: F401

TOL = 1e-3


def _assert_close_webgpu_cpu(
    webgpu_tensor: torch.Tensor, cpu_tensor: torch.Tensor
) -> None:
    assert torch.allclose(webgpu_tensor.to("cpu"), cpu_tensor, rtol=TOL, atol=TOL)


def test_mm_small_square_happy_path():
    a_cpu = torch.tensor([[1.0, -2.0], [3.5, 0.5]], dtype=torch.float32)
    b_cpu = torch.tensor([[2.0, 1.5], [-1.0, 4.0]], dtype=torch.float32)

    expected = torch.mm(a_cpu, b_cpu)
    result = torch.mm(a_cpu.to(device="webgpu"), b_cpu.to(device="webgpu"))

    _assert_close_webgpu_cpu(result, expected)


def test_mm_rectangular_happy_path():
    a_cpu = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]], dtype=torch.float32)
    b_cpu = torch.tensor([[2.5, -1.0], [0.0, 3.0], [-2.0, 1.5]], dtype=torch.float32)

    expected = torch.mm(a_cpu, b_cpu)
    result = torch.mm(a_cpu.to(device="webgpu"), b_cpu.to(device="webgpu"))

    _assert_close_webgpu_cpu(result, expected)


def test_mm_large_random():
    torch.manual_seed(0)
    a_cpu = torch.randn(128, 96, dtype=torch.float32)
    b_cpu = torch.randn(96, 64, dtype=torch.float32)

    expected = torch.mm(a_cpu, b_cpu)
    result = torch.mm(a_cpu.to(device="webgpu"), b_cpu.to(device="webgpu"))

    _assert_close_webgpu_cpu(result, expected)


def test_mm_incompatible_shapes():
    a_cpu = torch.randn(4, 3)
    b_cpu = torch.randn(2, 4)

    a = a_cpu.to(device="webgpu")
    b = b_cpu.to(device="webgpu")

    with pytest.raises(RuntimeError):
        torch.mm(a, b)


# (B, M, K, N) around the GEMM's 64 x 64 and 128 x 64 tiles (the larger one
# from 256 workgroups on) and its k steps of 16.
TILE_SHAPES = [(1, 17, 16, 65), (1, 63, 17, 129), (1, 65, 33, 63), (3, 130, 15, 66),
               (1, 2049, 18, 1030), (1, 1025, 31, 2047), (40, 256, 20, 250), (1, 2, 1, 700)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize("shape", TILE_SHAPES, ids=str)
@pytest.mark.parametrize("transposed", [False, True])
def test_mm_tile_shapes(shape, transposed, dtype):
    B, M, K, N = shape
    a, w = torch.randn(B, M, K).to(dtype), torch.randn(B, K, N).to(dtype)
    if transposed:  # the other memory order of both operands
        a, w = a.mT.contiguous().mT, w.mT.contiguous().mT
    # an infinite element must only reach its own row / column
    a[0, M - 1, K - 1] = float("inf")
    out = (a.to("webgpu") @ w.to("webgpu")).cpu().float()
    expected = a.float() @ w.float()
    tol = {torch.float32: 1e-4, torch.bfloat16: 3e-2, torch.float16: 3e-3}[dtype]
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32])
@pytest.mark.parametrize("beta,alpha,bias", [(1, 1, (70,)), (2, 3, (20, 70)), (0, 2, (20, 1))])
def test_few_rows_split(dtype, beta, alpha, bias):
    """Few output tiles: K is split over workgroups and the parts are summed."""
    torch.manual_seed(0)
    make = lambda *s: torch.randint(-3, 4, s).to(dtype)  # noqa: E731 (exact in every dtype)
    a, w, b = make(20, 1100), make(1100, 70), make(*bias)
    exact = lambda t: t.double()  # noqa: E731
    expected = beta * exact(b) + alpha * (exact(a) @ exact(w))
    out = torch.addmm(b.to("webgpu"), a.to("webgpu"), w.to("webgpu"), beta=beta, alpha=alpha)
    torch.testing.assert_close(out.cpu(), expected.to(dtype), atol=0, rtol=0)
    # in place, into a strided output
    big = make(20, 141)
    dev = big.to("webgpu")
    dev[:, 1::2].addmm_(a.to("webgpu"), w.to("webgpu"), beta=beta, alpha=alpha)
    big[:, 1::2] = (beta * exact(big[:, 1::2]) + alpha * (exact(a) @ exact(w))).to(dtype)
    torch.testing.assert_close(dev.cpu(), big, atol=0, rtol=0)
