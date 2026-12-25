"""Sparse COO and compressed tensors: every case is compared with the CPU
(layout, indices, values), including gradients and optimizers."""
# ruff: noqa: E731

import io

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_webgpu  # noqa: F401

G = torch.Generator().manual_seed(0)
i = torch.tensor([[0, 2, 1, 2, 0], [1, 3, 0, 3, 1]])  # with duplicates
v = torch.randn(5, generator=G)
hv = torch.randn(5, 6, generator=G)
X = torch.randn(3, 4, generator=G) * (torch.rand(3, 4, generator=G) > 0.5)
Y = torch.randn(3, 4, generator=G) * (torch.rand(3, 4, generator=G) > 0.4)
Z3 = torch.randn(2, 3, 4, generator=G) * (torch.rand(2, 3, 4, generator=G) > 0.5)
M = torch.randn(4, 5, generator=G)


def sp(d):
    return torch.sparse_coo_tensor(i.to(d), v.to(d), (3, 4))


def csr(d):
    return X.to(d).to_sparse_csr()


def emb(d, opt, **kw):
    torch.manual_seed(1)
    m = nn.Embedding(10, 4, sparse=True).to(d)
    o = opt(m.parameters(), **kw)
    for t in range(3):
        o.zero_grad()
        (m(torch.tensor([[1, 2, 2], [7, 1, t]], device=d)) ** 2).sum().backward()
        o.step()
    return m.weight


def bag(d):
    torch.manual_seed(1)
    m = nn.EmbeddingBag(10, 4, sparse=True, mode="sum").to(d)
    m(torch.tensor([[1, 2, 2], [7, 1, 0]], device=d)).square().sum().backward()
    return m.weight.grad


def grad(d, f, *xs):
    xs = [x.detach().to(d).requires_grad_() for x in xs]
    f(*xs).backward()
    return [x.grad for x in xs]


def mm_reduce(d, reduce):
    """Result and gradients, with an empty row, by torch.sparse.mm(a, b, reduce)."""
    a = X.clone()
    a[1] = 0
    a = a.to(d).to_sparse_csr().requires_grad_()
    b = M.clone().to(d).requires_grad_()
    out = torch.sparse.mm(a, b, reduce)
    (out * torch.arange(15.0, device=d).view(3, 5)).sum().backward()
    return [out, a.grad, b.grad]


def inpl(a, f):
    f(a)
    return a


CASES = {
    "create": lambda d: sp(d),
    "dense": lambda d: sp(d).to_dense(),
    "coalesce": lambda d: sp(d).coalesce(),
    "hybrid": lambda d: torch.sparse_coo_tensor(i.to(d),hv.to(d),(3,4,6)).coalesce(),
    "hyb_dense": lambda d: torch.sparse_coo_tensor(i.to(d),hv.to(d),(3,4,6)).to_dense(),
    "to_sparse": lambda d: X.to(d).to_sparse(),
    "to_sparse1": lambda d: X.to(d).to_sparse(1),
    "cpu_to": lambda d: X.to_sparse().to(d),
    "back": lambda d: X.to(d).to_sparse().cpu(),
    "clone": lambda d: sp(d).clone(),
    "dtype": lambda d: sp(d).to(torch.float16),
    "add_ss": lambda d: sp(d)+X.to(d).to_sparse(),
    "sub_ss": lambda d: sp(d)-X.to(d).to_sparse(),
    "add_ds": lambda d: X.to(d)+sp(d),
    "add_ds_a": lambda d: torch.add(X.to(d),sp(d),alpha=-2),
    "iadd": lambda d: inpl(X.to(d).clone(),lambda a:a.add_(sp(d),alpha=.5)),
    "iadd_t": lambda d: inpl(X.to(d).t().contiguous().t(),lambda a:a.add_(sp(d))),
    "mul_s": lambda d: sp(d)*3,
    "mul_ss": lambda d: X.to(d).to_sparse()*Y.to(d).to_sparse(),
    "mul_sd": lambda d: sp(d)*Y.to(d),
    "mul_ds": lambda d: Y.to(d)*sp(d),
    "mul_bc": lambda d: X.to(d).to_sparse()*Y.to(d)[:1],
    "mul_bc1": lambda d: X.to(d).to_sparse()*Y.to(d)[0],
    "div": lambda d: sp(d)/2,
    "neg": lambda d: -sp(d),
    "pow": lambda d: X.to(d).to_sparse()**2,
    "sin": lambda d: sp(d).sin(),
    "relu": lambda d: F.relu(X.to(d).to_sparse()),
    "sqrt": lambda d: X.abs().to(d).to_sparse().sqrt(),
    "abs": lambda d: X.to(d).to_sparse().abs(),
    "isnan": lambda d: X.to(d).to_sparse().isnan(),
    "mm": lambda d: torch.sparse.mm(sp(d),M.to(d)),
    "matmul": lambda d: sp(d)@M.to(d),
    "mv": lambda d: sp(d)@M.to(d)[:,0],
    "addmm": lambda d: torch.sparse.addmm(torch.ones(3,5,device=d),sp(d),M.to(d),beta=.5,alpha=2),
    "smm": lambda d: torch.sparse.mm(X.to(d).to_sparse(),M.to(d).to_sparse()),
    "bmm": lambda d: torch.bmm(Z3.to(d).to_sparse(),torch.ones(2,4,3,device=d)),
    "hspmm": lambda d: torch.hspmm(sp(d),M.to(d)),
    "sum": lambda d: torch.sparse.sum(sp(d)),
    "sum0": lambda d: torch.sparse.sum(sp(d),0),
    "sum1": lambda d: X.to(d).to_sparse().sum(1),
    "norm": lambda d: sp(d).coalesce().norm(),
    "softmax": lambda d: torch.sparse.softmax(sp(d),1),
    "logsm": lambda d: torch.sparse.log_softmax(sp(d),1),
    "isel": lambda d: X.to(d).to_sparse().index_select(0,torch.tensor([2,0,2],device=d)),
    "isel1": lambda d: X.to(d).to_sparse().index_select(1,torch.tensor([3,3,-1,0],device=d)),
    "iselh": lambda d: X.to(d).to_sparse(1).index_select(1,torch.tensor([3,0],device=d)),
    "select": lambda d: X.to(d).to_sparse()[1],
    "narrow": lambda d: X.to(d).to_sparse().narrow_copy(1,1,2),
    "cat": lambda d: torch.cat([sp(d),X.to(d).to_sparse()],0),
    "t": lambda d: sp(d).t(),
    "permute": lambda d: Z3.to(d).to_sparse().permute(2,0,1),
    "unsq": lambda d: sp(d).unsqueeze(0),
    "mask": lambda d: X.to(d).sparse_mask(sp(d).coalesce()),
    "mask_ss": lambda d: X.to(d).to_sparse().sparse_mask(Y.to(d).to_sparse()),
    "zero_": lambda d: sp(d).zero_(),
    "stack": lambda d: torch.stack([sp(d),sp(d)]),
    "any": lambda d: (X.to(d).to_sparse()).any(),
    "empty": lambda d: torch.sparse_coo_tensor(size=(3,4),device=d),
    "sgd": lambda d: emb(d,torch.optim.SGD,lr=.1),
    "sgdm": lambda d: emb(d,torch.optim.SGD,lr=.1,momentum=.9),
    "sadam": lambda d: emb(d,torch.optim.SparseAdam,lr=.1),
    "adagrad": lambda d: emb(d,torch.optim.Adagrad,lr=.1),
    "bag": bag,
    "g_mm": lambda d: grad(d,lambda a,b: torch.sparse.mm(a.to_sparse(),b).square().sum(),X,M),
    "g_dense": lambda d: grad(d,lambda a: (a.to_sparse()*2).to_dense().square().sum(),X),
    "g_vals": lambda d: grad(d,lambda a: torch.sparse_coo_tensor(i.to(d),a,(3,4)).to_dense().square().sum(),v),
    "g_sum": lambda d: grad(d,lambda a: torch.sparse.sum(a.to_sparse(),0).to_dense().square().sum(),X),
    "g_mul": lambda d: grad(d,lambda a,b: torch.sparse.sum(a.to_sparse()*b.to_sparse()),X,Y),
    "g_sm": lambda d: grad(d,lambda a: torch.sparse.softmax(a.to_sparse(),1).to_dense().square().sum(),X),
    "g_gather": lambda d: grad(d,lambda a: torch.gather(a,1,torch.tensor([[1],[0],[2]],device=d),sparse_grad=True).sum(),X),
    "csr": csr,
    "csr_dense": lambda d: csr(d).to_dense(),
    "csc": lambda d: X.to(d).to_sparse_csc(),
    "bsr": lambda d: X[:2].to(d).to_sparse_bsr((1,2)),
    "bsr_d": lambda d: X[:2].to(d).to_sparse_bsr((1,2)).to_dense(),
    "csr_new": lambda d: torch.sparse_csr_tensor(torch.tensor([0,1,2],device=d),torch.tensor([1,0],device=d),torch.tensor([1.,2.],device=d),(2,2)),
    "csr_mm": lambda d: csr(d)@M.to(d),
    "csr_mv": lambda d: csr(d)@M.to(d)[:,1],
    "csr_csr": lambda d: csr(d)@M.to(d).to_sparse_csr(),
    "d_csr": lambda d: M.t().contiguous().to(d)@X.t().contiguous().to(d).to_sparse_csr(),
    "csr_add": lambda d: csr(d)+Y.to(d).to_sparse_csr(),
    "csr_dadd": lambda d: Y.to(d)+csr(d),
    "csr_mul": lambda d: csr(d)*2,
    "csr_mulcsr": lambda d: csr(d)*Y.to(d).to_sparse_csr(),
    "csr_sin": lambda d: csr(d).sin(),
    "csr_coo": lambda d: csr(d).to_sparse_coo(),
    "csr_t": lambda d: csr(d).t(),
    "csr_sum": lambda d: csr(d).sum(),
    "csr_sumd": lambda d: csr(d).sum(dim=0,keepdim=True),
    "csr_cpu": lambda d: csr(d).cpu(),
    "csr_to": lambda d: X.to_sparse_csr().to(d),
    "csr_clone": lambda d: csr(d).clone(),
    "csr_sel": lambda d: csr(d)[1],
    "csr_addmm": lambda d: torch.addmm(torch.ones(3,5,device=d),csr(d),M.to(d),beta=2,alpha=3),
    "csr_g": lambda d: grad(d,lambda a,b: (a.to_sparse_csr()@b).square().sum(),X,M),
    "softmax0": lambda d: torch.sparse.softmax(sp(d),0),
    "softmax_3d": lambda d: torch.sparse.softmax(Z3.to(d).to_sparse(),1),
    "softmax_big": lambda d: torch.sparse.softmax(X.to(d).to_sparse()*200,1),
    "logsm_hyb": lambda d: torch.sparse.log_softmax(torch.sparse_coo_tensor(i.to(d),hv.to(d),(3,4,6)),0),
    "softmax_hyb_dense": lambda d: torch.sparse.softmax(torch.sparse_coo_tensor(i.to(d),hv.to(d),(3,4,6)),2),
    "softmax_huge": lambda d: torch.sparse.softmax(torch.sparse_coo_tensor(i.to(d)*100000,v.to(d),(10**6,10**6)),1).coalesce().values(),
    "g_sm0": lambda d: grad(d,lambda a: torch.sparse.softmax(a.to_sparse(),0).to_dense().square().sum(),X),
    "g_logsm": lambda d: grad(d,lambda a: torch.sparse.log_softmax(a.to_sparse(),1).to_dense().square().sum(),X),
    "g_sm_hyb": lambda d: grad(d,lambda a: torch.sparse.softmax(torch.sparse_coo_tensor(i.to(d),a,(3,4,6)),2).to_dense().square().sum(),hv),
    "g_sum1": lambda d: grad(d,lambda a: torch.sparse.sum(a.to_sparse(),1).to_dense().square().sum(),X),
    "g_sum_hyb": lambda d: grad(d,lambda a: torch.sparse.sum(torch.sparse_coo_tensor(i.to(d),a,(3,4,6)),(0,2)).to_dense().square().sum(),hv),
    "g_sum_all_sparse": lambda d: grad(d,lambda a: torch.sparse.sum(torch.sparse_coo_tensor(i.to(d),a,(3,4,6)),(0,1)).square().sum(),hv),
    "csr_sumd1": lambda d: csr(d).sum(dim=1,keepdim=True),
    "csr_sumd01": lambda d: csr(d).sum(dim=(0,1),keepdim=True),
    "csr_sumd_int": lambda d: (X*9).int().to(d).to_sparse_csr().sum(dim=0,keepdim=True),
    "csr_sumd1_gap": lambda d: torch.tensor([[0.,0,0],[1,0,2],[0,0,0],[0,0,3]],device=d).to_sparse_csr().sum(dim=1,keepdim=True),
    "csr_sumd_none": lambda d: torch.zeros(3,4,device=d).to_sparse_csr().sum(dim=0,keepdim=True),
    "csr_coo_gap": lambda d: torch.tensor([[0.,0,0],[1,0,2],[0,0,0],[0,0,3],[0,0,0]],device=d).to_sparse_csr().to_sparse(),
    "csr_coo_batch": lambda d: torch.tensor([[[0.,0,5],[1,0,0]],[[0,0,0],[1,2,0]]],device=d).to_sparse_csr().to_sparse(),
    "csr_prod0": lambda d: torch.ops.aten._sparse_csr_prod(csr(d),[0],True),
    "csr_prod": lambda d: torch.ops.aten._sparse_csr_prod(csr(d),[1],True),
    "csr_sampled": lambda d: torch.sparse.sampled_addmm(csr(d),M[:3].to(d),torch.ones(5,4,device=d),beta=.5,alpha=2),
    **{f"csr_reduce_{r}": lambda d, r=r: mm_reduce(d, r) for r in ("sum", "mean", "amax", "amin")},
    "coo_mm_csr": lambda d: sp(d)@M.to(d).to_sparse(),
}


def parts(x):
    if isinstance(x, (list, tuple)):
        return [z for y in x for z in parts(y)]
    x = x.detach().cpu()
    sparse = (x.sparse_dim(), x.dense_dim()) if x.is_sparse else ()
    return [((x.layout, x.dtype, tuple(x.shape), *sparse), x.is_sparse and x.is_coalesced(), x.to_dense())]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", CASES)
def test_like_cpu(name):
    before = set(torch_webgpu._C._fallback_ops())
    got = parts(CASES[name]("webgpu"))
    fallback = set(torch_webgpu._C._fallback_ops()) - before
    ref = parts(CASES[name]("cpu"))
    assert len(got) == len(ref)
    for (meta, coalesced, x), (ref_meta, ref_coalesced, y) in zip(got, ref):
        assert meta == ref_meta
        assert coalesced >= ref_coalesced  # (knowing more than the CPU is fine)
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5, equal_nan=True)
    assert not fallback


def test_large():
    """Against the CPU at a size where rows, duplicates and batches of work are many."""
    n, nnz = 3000, 200_000
    idx, val, m = torch.randint(0, n, (2, nnz)), torch.randn(nnz), torch.randn(n, 17)
    a = torch.sparse_coo_tensor(idx, val, (n, n))
    b = torch.sparse_coo_tensor(idx.to("webgpu"), val.to("webgpu"), (n, n))
    c, d = a.coalesce(), b.coalesce()
    assert torch.equal(c.indices(), d.indices().cpu())
    torch.testing.assert_close(d.values().cpu(), c.values(), atol=1e-5, rtol=1e-5)
    for p, q in ((a @ m, b @ m.to("webgpu")), (c @ m, d @ m.to("webgpu")), (c.to_sparse_csr() @ m, d.to_sparse_csr() @ m.to("webgpu"))):
        torch.testing.assert_close(q.cpu(), p, atol=1e-4, rtol=1e-4)


def test_serialization_and_repr():
    for t in (sp("webgpu"), csr("webgpu")):
        assert "webgpu" in repr(t)
        f = io.BytesIO()
        torch.save(t, f)
        f.seek(0)
        u = torch.load(f)
        assert u.device.type == "webgpu" and torch.equal(u.to_dense().cpu(), t.to_dense().cpu())


def test_errors():
    a, m = sp("webgpu"), M.to("webgpu")
    with pytest.raises(RuntimeError):
        a @ m.t()
    with pytest.raises(RuntimeError):
        a + m
    with pytest.raises(IndexError):
        a.index_select(0, torch.tensor([5], device="webgpu"))
