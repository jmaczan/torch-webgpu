// Sparse COO and compressed (CSR, ...) tensors: the operators that need a
// kernel per device. Everything is written with dense operators on the indices
// and values, which run on the GPU; sparse_shared.cpp registers the rest.

#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <ATen/SparseCsrTensorUtils.h>
#include <ATen/native/SparseTensorUtils.h>
#include <ATen/ops/sparse_mask_native.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/Resize.h>
#include <torch/library.h>

#include "core/binding_set.h"
#include "kernels/shader_kit.h"
#include "ops/common.h"

namespace at::native
{
    // Declared in a header that PyTorch doesn't install (sparse/SparseStubs.h).
    using flatten_indices_fn = Tensor (*)(const Tensor &indices, IntArrayRef size);
    DECLARE_DISPATCH(flatten_indices_fn, flatten_indices_stub)
}

namespace torch_webgpu::ops
{
    using at::Tensor;

    namespace
    {
        // Entries of a product computed at once: bounds the memory of nnz x columns.
        constexpr int64_t kMaxProductBytes = int64_t(256) << 20;

        Tensor coo(const Tensor &indices, const Tensor &values, at::IntArrayRef size, bool coalesced)
        {
            return at::_sparse_coo_tensor_unsafe(indices, values, size, values.scalar_type(), at::kSparse, values.device(), false, coalesced);
        }

        // Shapes [n] so that it broadcasts over values of shape [n, dense...].
        Tensor per_value(const Tensor &t, const Tensor &values)
        {
            std::vector<int64_t> shape(values.dim(), 1);
            shape[0] = -1;
            return t.view(shape);
        }

        // Row-major position of each index within the sparse dimensions.
        Tensor flat_indices(const Tensor &indices, at::IntArrayRef size)
        {
            Tensor flat = at::zeros({indices.size(1)}, indices.options());
            for (int64_t d = 0; d < indices.size(0); ++d)
                flat.mul_(size[d]).add_(indices.select(0, d));
            return flat;
        }

        // Sorts by position and sums the values of equal positions.
        Tensor coalesce_fn(const Tensor &self)
        {
            const int64_t nnz = self._nnz();
            if (nnz < 2 || self.sparse_dim() == 0)
            {
                if (self.sparse_dim() == 0 && nnz > 1)
                    return coo(self._indices().narrow(1, 0, 1), self._values().sum(0, true, self.scalar_type()), self.sizes(), true);
                Tensor r = self.clone();
                r._coalesced_(true);
                return r;
            }
            const Tensor indices = self._indices(), values = self._values();
            auto [sorted, perm] = flat_indices(indices, self.sizes()).sort(/*stable=*/true, 0, false);
            Tensor starts = at::ones({nnz}, sorted.options().dtype(at::kBool));
            starts.narrow(0, 1, nnz - 1).copy_(sorted.narrow(0, 1, nnz - 1).ne(sorted.narrow(0, 0, nnz - 1)));
            const Tensor first = starts.nonzero().squeeze(1);
            const int64_t n = first.size(0);
            Tensor vals = values.index_select(0, perm);
            if (n < nnz)
            {
                std::vector<int64_t> shape(vals.sizes().begin(), vals.sizes().end());
                shape[0] = n;
                const Tensor group = starts.cumsum(0, at::kLong).sub_(1);
                if (vals.scalar_type() == at::kBool)
                    vals = at::zeros(shape, vals.options().dtype(at::kInt)).index_add_(0, group, vals.to(at::kInt)).ne(0);
                else
                    vals = at::zeros(shape, vals.options()).index_add_(0, group, vals);
            }
            return coo(indices.index_select(1, perm.index_select(0, first)), vals, self.sizes(), true);
        }

        // ---------------------------------------------------------- add
        // dense += alpha * sparse
        void add_to_dense(Tensor &dense, const Tensor &sparse, const at::Scalar &alpha)
        {
            if (sparse._nnz() == 0)
                return;
            const int64_t sd = sparse.sparse_dim();
            Tensor values = sparse._values().to(dense.scalar_type());
            if (sd == 0)
            {
                dense.add_(values.sum(0), alpha);
                return;
            }
            std::vector<int64_t> shape{-1};
            for (int64_t d = sd; d < dense.dim(); ++d)
                shape.push_back(dense.size(d));
            shape[0] = c10::multiply_integers(dense.sizes().slice(0, sd));
            const Tensor at = flat_indices(sparse._indices(), sparse.sizes());
            if (dense.is_contiguous())
                dense.view(shape).index_add_(0, at, values, alpha);
            else
                dense.copy_(dense.reshape(shape).index_add(0, at, values, alpha).view(dense.sizes()));
        }

        Tensor &add_out_fn(const Tensor &self, const Tensor &other, const at::Scalar &alpha, Tensor &out)
        {
            TORCH_CHECK(other.is_sparse(), "add(sparse, dense) is not supported. Use add(dense, sparse) instead.");
            const auto common = at::result_type(self, other);
            TORCH_CHECK(at::canCast(common, out.scalar_type()), "Can't convert result type ", common, " to output ", out.scalar_type());
            if (!self.is_sparse())
            {
                TORCH_CHECK(at::is_expandable_to(other.sizes(), self.sizes()), "add: expected 'other' of size ", other.sizes(),
                            " to be expandable to the dense tensor's size ", self.sizes());
                const Tensor o = other.sizes().equals(self.sizes()) ? other : at::_sparse_broadcast_to(other, self.sizes());
                Tensor r = self.is_same(out) ? out : self.to(common);
                if (!self.is_same(out))
                {
                    if (r.is_same(self))
                        r = self.clone(at::MemoryFormat::Contiguous);
                    add_to_dense(r, o, alpha);
                    at::native::resize_output(out, self.sizes());
                    return out.copy_(r);
                }
                add_to_dense(out, o, alpha);
                return out;
            }
            TORCH_CHECK(self.sizes().equals(other.sizes()), "add: expected sizes of 'self' and 'other' to match, but ", self.sizes(),
                        " != ", other.sizes());
            Tensor a = self, b = other;
            if (a.sparse_dim() != b.sparse_dim())
            {
                // Same shape, split differently into sparse and dense dimensions.
                const int64_t sd = std::max(a.sparse_dim(), b.sparse_dim());
                a = a.sparse_dim() == sd ? a : a.to_dense().to_sparse(sd);
                b = b.sparse_dim() == sd ? b : b.to_dense().to_sparse(sd);
            }
            const auto dt = out.scalar_type();
            Tensor bv = b._values().to(common);
            if (!alpha.equal(1))
                bv = bv.mul(alpha);
            Tensor r = coo(at::cat({a._indices(), b._indices()}, 1), at::cat({a._values().to(common), bv}, 0).to(dt), self.sizes(), false);
            if (a._nnz() == 0 || b._nnz() == 0)
                r._coalesced_(a.is_coalesced() && b.is_coalesced());
            else if (r._nnz() > self.numel()) // repeated in-place adds must not grow forever
                r = r.coalesce();
            out.sparse_resize_and_clear_(r.sizes(), r.sparse_dim(), r.dense_dim());
            at::sparse::alias_into_sparse(out, r._indices(), r._values());
            return out._coalesced_(r.is_coalesced());
        }

        // ---------------------------------------------------------- mul
        Tensor mul_sparse_dense(const Tensor &sparse, const Tensor &dense, at::ScalarType dt)
        {
            const auto size = at::infer_size(sparse.sizes(), dense.sizes());
            const Tensor s = sparse.sizes().equals(size) ? sparse : at::_sparse_broadcast_to(sparse, size);
            if (dense.dim() == 0)
                return coo(s._indices().clone(), s._values().mul(dense).to(dt), size, s.is_coalesced());
            // Index only along the dimensions where the dense tensor isn't broadcast.
            const Tensor d = dense.dim() == static_cast<int64_t>(size.size()) ? dense : dense.reshape(at::infer_size(dense.sizes(), std::vector<int64_t>(size.size(), 1)));
            const int64_t sd = s.sparse_dim();
            Tensor idx = s._indices();
            Tensor at = at::zeros({idx.size(1)}, idx.options());
            for (int64_t k = 0; k < sd; ++k)
            {
                at.mul_(d.size(k));
                if (d.size(k) != 1)
                    at.add_(idx.select(0, k));
            }
            std::vector<int64_t> shape(d.sizes().begin() + sd, d.sizes().end());
            shape.insert(shape.begin(), c10::multiply_integers(d.sizes().slice(0, sd)));
            return coo(idx.clone(), s._values().mul(d.reshape(shape).index_select(0, at)).to(dt), size, s.is_coalesced());
        }

        Tensor mul_sparse_sparse(const Tensor &self, const Tensor &other, at::ScalarType dt)
        {
            if (other.dim() == 0 || self.dim() == 0)
            {
                const Tensor &z = other.dim() == 0 ? other : self, &t = other.dim() == 0 ? self : other;
                return mul_sparse_dense(t, z.to_dense(), dt);
            }
            const auto size = at::infer_size(self.sizes(), other.sizes());
            auto expand = [&](const Tensor &t) { return (t.sizes().equals(size) ? t : at::_sparse_broadcast_to(t, size)).coalesce(); };
            const Tensor a = expand(self), b = expand(other);
            TORCH_CHECK(a.sparse_dim() == b.sparse_dim(), "mul(sparse, sparse): the operands must have the same number of sparse dimensions");
            if (a._nnz() == 0 || b._nnz() == 0)
                return coo(a._indices().narrow(1, 0, 0).clone(), a._values().narrow(0, 0, 0).to(dt), size, true);
            // Both lists of positions are sorted: find a's in b's.
            const Tensor pa = flat_indices(a._indices(), size), pb = flat_indices(b._indices(), size);
            const Tensor at = at::searchsorted(pb, pa).clamp_max_(pb.size(0) - 1);
            const Tensor hit = pb.index_select(0, at).eq(pa).nonzero().squeeze(1);
            return coo(a._indices().index_select(1, hit),
                       a._values().index_select(0, hit).mul(b._values().index_select(0, at.index_select(0, hit))).to(dt), size, true);
        }

        Tensor &mul_out_fn(const Tensor &self, const Tensor &other, Tensor &out)
        {
            const auto common = at::result_type(self, other);
            TORCH_CHECK(at::canCast(common, out.scalar_type()), "Can't convert result type ", common, " to output ", out.scalar_type());
            const auto dt = out.scalar_type();
            const Tensor r = self.is_sparse() && other.is_sparse() ? mul_sparse_sparse(self, other, dt)
                             : self.is_sparse()                    ? mul_sparse_dense(self, other, dt)
                                                                   : mul_sparse_dense(other, self, dt);
            TORCH_CHECK(out.is_sparse(), "mul(sparse, dense): the output must be sparse");
            out.sparse_resize_and_clear_(r.sizes(), r.sparse_dim(), r.dense_dim());
            at::sparse::alias_into_sparse(out, r._indices(), r._values());
            return out._coalesced_(r.is_coalesced());
        }

        // ----------------------------------------------- matrix products
        // out[r] += alpha * sum of values[k] * dense[cols[k]] over the entries
        // k in starts[r] .. starts[r + 1], without intermediate buffers.
        // False if the operands don't suit the kernel.
        bool add_row_products(Tensor &out, const Tensor &starts, const Tensor &cols, const Tensor &values, const Tensor &dense, const at::Scalar &alpha)
        {
            const int64_t R = out.size(0), N = out.size(1);
            for (const auto *t : std::initializer_list<const Tensor *>{&out, &values, &dense})
                if (t->scalar_type() != at::kFloat)
                    return false;
            if (alpha.isComplex() || cols.size(0) == 0 || out.numel() == 0 || out.numel() > INT32_MAX || dense.numel() > INT32_MAX)
                return false;
            const Tensor s = starts.to(at::kInt), c = cols.to(at::kInt);
            if (!core::windows_fit({out, s, c, values, dense}))
                return false;
            const Tensor a = at::full({1}, alpha, out.options());
            kernels::run_shader("csr_mm", {{s, "s", "i32", false}, {c, "c", "i32", false}, {values, "v", "f32", false}, {dense, "d", "f32", false},
                                           {a, "a", "f32", false}, {out, "o", "f32", true}},
                                {R * N, N}, core::grid_1d(R * N, 64), R"(@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = gid.x + gid.y * P.row;
    if (at >= P.x0) { return; }
    let r = at / P.x1;
    let n = at % P.x1;
    let end = u32(s_ld(r + 1u, 0u, 0u));
    var sum = 0.0;
    for (var k = u32(s_ld(r, 0u, 0u)); k < end; k++) {
        sum += v_ld(k, 0u, 0u) * d_ld(u32(c_ld(k, 0u, 0u)), n, 0u);
    }
    o_st(r, n, 0u, o_ld(r, n, 0u) + a_ld(0u, 0u, 0u) * sum);
}
)");
            return true;
        }

        // out[rows] += alpha * values * dense[cols], in bounded pieces.
        void add_product(Tensor &out, const Tensor &rows, const Tensor &cols, const Tensor &values, const Tensor &dense, const at::Scalar &alpha)
        {
            const int64_t nnz = rows.size(0), width = std::max<int64_t>(dense.numel() / std::max<int64_t>(dense.size(0), 1), 1);
            const int64_t step = std::max<int64_t>(kMaxProductBytes / (width * static_cast<int64_t>(dense.element_size())), 1);
            for (int64_t s = 0; s < nnz; s += step)
            {
                const int64_t n = std::min(step, nnz - s);
                Tensor part = dense.index_select(0, cols.narrow(0, s, n));
                part.mul_(per_value(values.narrow(0, s, n), part));
                out.index_add_(0, rows.narrow(0, s, n), part, alpha);
            }
        }

        // out = beta * out + alpha * m1 @ m2, with a sparse m1 [r, c].
        Tensor &spmm(Tensor &out, const Tensor &m1, const Tensor &m2, const at::Scalar &beta, const at::Scalar &alpha)
        {
            TORCH_CHECK(m1.sparse_dim() == 2 && m1.dense_dim() == 0, "addmm: expected a sparse matrix with 2 sparse and 0 dense dimensions, got ",
                        m1.sparse_dim(), " and ", m1.dense_dim());
            TORCH_CHECK(!m2.is_sparse() && m2.dim() == 2, "addmm: expected a dense matrix as the second factor");
            TORCH_CHECK(m1.size(1) == m2.size(0), "addmm: Argument #3 (dense): Expected dim 0 size ", m1.size(1), ", got ", m2.size(0));
            TORCH_CHECK(m1.scalar_type() == m2.scalar_type(), "addmm: expected both factors to have the same dtype, got ", m1.scalar_type(), " and ",
                        m2.scalar_type());
            if (beta.equal(0))
                out.zero_();
            else if (!beta.equal(1))
                out.mul_(beta);
            const Tensor idx = m1._indices();
            if (m1.is_coalesced() && m1._nnz() > 0 &&
                add_row_products(out, at::_convert_indices_from_coo_to_csr(idx.select(0, 0), m1.size(0), true), idx.select(0, 1), m1._values(), m2, alpha))
                return out;
            add_product(out, idx.select(0, 0), idx.select(0, 1), m1._values(), m2, alpha);
            return out;
        }

        Tensor addmm_fn(const Tensor &self, const Tensor &m1, const Tensor &m2, const at::Scalar &beta, const at::Scalar &alpha)
        {
            Tensor out = self.expand({m1.size(0), m2.size(1)}).clone(at::MemoryFormat::Contiguous);
            return spmm(out, m1, m2, beta, alpha);
        }
        Tensor &addmm_inplace_fn(Tensor &self, const Tensor &m1, const Tensor &m2, const at::Scalar &beta, const at::Scalar &alpha)
        {
            TORCH_CHECK(self.dim() == 2 && self.size(0) == m1.size(0) && self.size(1) == m2.size(1), "addmm_: expected a result of size [",
                        m1.size(0), ", ", m2.size(1), "], got ", self.sizes());
            return spmm(self, m1, m2, beta, alpha);
        }
        Tensor &addmm_out_fn(const Tensor &self, const Tensor &m1, const Tensor &m2, const at::Scalar &beta, const at::Scalar &alpha, Tensor &out)
        {
            Tensor r = addmm_fn(self, m1, m2, beta, alpha);
            at::native::resize_output(out, r.sizes());
            return out.copy_(r);
        }

        // [b, r, c] sparse @ [b, c, n] dense, as one product with b*r rows.
        Tensor bmm_fn(const Tensor &self, const Tensor &mat2)
        {
            TORCH_CHECK(self.sparse_dim() == 3 && self.dense_dim() == 0 && !mat2.is_sparse() && mat2.dim() == 3,
                        "bmm: expected a sparse [b, n, m] and a dense [b, m, p] tensor");
            TORCH_CHECK(self.size(0) == mat2.size(0) && self.size(2) == mat2.size(1), "bmm: sizes ", self.sizes(), " and ", mat2.sizes(),
                        " don't match");
            const int64_t B = self.size(0), R = self.size(1), C = self.size(2), N = mat2.size(2);
            Tensor out = at::zeros({B * R, N}, mat2.options());
            const Tensor idx = self._indices(), b = idx.select(0, 0);
            add_product(out, b.mul(R).add_(idx.select(0, 1)), b.mul(C).add_(idx.select(0, 2)), self._values(), mat2.reshape({B * C, N}), 1);
            return out.view({B, R, N});
        }
        Tensor &bmm_out_fn(const Tensor &self, const Tensor &mat2, Tensor &out)
        {
            Tensor r = bmm_fn(self, mat2);
            at::native::resize_output(out, r.sizes());
            return out.copy_(r);
        }

        // sparse @ dense with a result that is sparse in its rows.
        Tensor hspmm_fn(const Tensor &m1, const Tensor &m2)
        {
            TORCH_CHECK(m1.sparse_dim() == 2 && m1.dense_dim() == 0 && !m2.is_sparse() && m2.dim() == 2 && m1.size(1) == m2.size(0),
                        "hspmm: expected a sparse [n, m] and a dense [m, p] matrix, got ", m1.sizes(), " and ", m2.sizes());
            const Tensor a = m1.coalesce(), idx = a._indices();
            Tensor v = m2.index_select(0, idx.select(0, 1));
            v.mul_(per_value(a._values(), v));
            return coo(idx.narrow(0, 0, 1).clone(), v, {m1.size(0), m2.size(1)}, false).coalesce();
        }

        // Pairs (i, j) with keys[i] == sorted[j], ordered by i.
        std::pair<Tensor, Tensor> matches(const Tensor &keys, const Tensor &sorted)
        {
            const Tensor k = keys.contiguous(), s = sorted.contiguous();
            const Tensor lo = at::searchsorted(s, k), count = at::searchsorted(s, k, false, /*right=*/true).sub_(lo);
            const Tensor i = at::repeat_interleave(count), begin = count.cumsum(0).sub_(count);
            const Tensor nth = at::arange(i.size(0), i.options()).sub_(begin.index_select(0, i));
            return {i, lo.index_select(0, i).add_(nth)};
        }

        // -------------------------------------------------------- select
        Tensor index_select_fn(const Tensor &self, int64_t dim, const Tensor &index)
        {
            TORCH_CHECK_INDEX(self.dim() > 0, "index_select() cannot be applied to a 0-dim tensor.");
            TORCH_CHECK_INDEX(index.dim() <= 1 && (index.scalar_type() == at::kLong || index.scalar_type() == at::kInt),
                              "index_select() argument index must be a 1-D tensor of int32 or int64");
            dim = at::maybe_wrap_dim(dim, self.dim());
            const Tensor want = index.reshape({-1}).to(at::kLong);
            const int64_t n = want.size(0), size = self.size(dim), sd = self.sparse_dim();
            auto shape = self.sizes().vec();
            shape[dim] = n;
            if (n > 0)
                TORCH_CHECK_INDEX(want.min().item<int64_t>() >= -size && want.max().item<int64_t>() < size,
                                  "index_select(): index out of range for a dimension of size ", size);
            const Tensor nonneg = at::where(want.lt(0), want + size, want);
            if (dim >= sd)
                return coo(self._indices().clone(), self._values().index_select(dim - sd + 1, nonneg), shape, self.is_coalesced());
            // Every (value, position in `index`) pair with equal coordinates.
            const Tensor idx = self._indices();
            if (n == 0 || self._nnz() == 0)
                return coo(idx.narrow(1, 0, 0).clone(), self._values().narrow(0, 0, 0).clone(), shape, true);
            auto [sorted, order] = nonneg.sort(/*stable=*/true, 0, false);
            auto [which, at] = matches(idx.select(0, dim), sorted);
            Tensor out = idx.index_select(1, which);
            out.select(0, dim).copy_(order.index_select(0, at));
            return coo(out, self._values().index_select(0, which), shape, false);
        }

        // ---------------------------------------------------------- mask
        // The values of `self` at the positions of `mask` (0 where it has none).
        Tensor sparse_mask_fn(const Tensor &self, const Tensor &mask)
        {
            if (!self.is_sparse())
                return at::native::sparse_mask(self, mask);
            TORCH_CHECK(self.sizes().equals(mask.sizes()) && self.sparse_dim() == mask.sparse_dim(), "sparse_mask(): expected the same shape and ",
                        "sparse dimensions, got ", self.sizes(), " and ", mask.sizes());
            const Tensor idx = mask._indices(), t = self.coalesce();
            auto shape = t._values().sizes().vec();
            shape[0] = idx.size(1);
            if (shape[0] == 0 || t._nnz() == 0)
                return coo(idx.clone(), at::zeros(shape, t._values().options()), self.sizes(), mask.is_coalesced());
            const Tensor have = flat_indices(t._indices(), t.sizes()), want = flat_indices(idx, mask.sizes());
            const Tensor at = at::searchsorted(have, want).clamp_max_(have.size(0) - 1);
            const Tensor vals = t._values().index_select(0, at);
            return coo(idx.clone(), vals.masked_fill(per_value(have.index_select(0, at).ne(want), vals), 0), self.sizes(), mask.is_coalesced());
        }

        // The values of `self` whose positions `mask` has, the others as 0;
        // optionally times the number of entries `mask` has there.
        Tensor sparse_mask_projection_fn(const Tensor &self, const Tensor &mask, bool accumulate_matches)
        {
            TORCH_CHECK(self.sizes().equals(mask.sizes()) && self.sparse_dim() == mask.sparse_dim(), "_sparse_mask_projection(): expected the ",
                        "same shape and sparse dimensions, got ", self.sizes(), " and ", mask.sizes());
            const Tensor idx = self._indices(), vals = self._values();
            Tensor out;
            if (self._nnz() == 0 || mask._nnz() == 0)
                out = at::zeros_like(vals);
            else
            {
                const Tensor want = flat_indices(idx, self.sizes());
                const Tensor have = std::get<0>(flat_indices(mask._indices(), mask.sizes()).sort());
                const Tensor count = at::searchsorted(have, want, false, /*right=*/true).sub_(at::searchsorted(have, want));
                out = accumulate_matches ? vals.mul(per_value(count, vals).to(vals.scalar_type()))
                                         : vals.masked_fill(per_value(count.eq(0), vals), 0);
            }
            return coo(idx.clone(), out, self.sizes(), self.is_coalesced());
        }

        // Every product of an entry of A with the entries of B in the row of
        // its column, then the sum of those at equal positions.
        Tensor sparse_sparse_matmul_fn(const Tensor &m1, const Tensor &m2)
        {
            TORCH_CHECK(m1.dim() == 2 && m2.dim() == 2 && m1.dense_dim() == 0 && m2.dense_dim() == 0 && m1.size(1) == m2.size(0),
                        "sparse_matmul: expected matrices that can be multiplied, got ", m1.sizes(), " and ", m2.sizes());
            TORCH_CHECK(m1.scalar_type() == m2.scalar_type(), "sparse_matmul: expected the same dtype, got ", m1.scalar_type(), " and ", m2.scalar_type());
            const Tensor a = m1.coalesce(), b = m2.coalesce(), ia = a._indices(), ib = b._indices();
            const std::vector<int64_t> size{m1.size(0), m2.size(1)};
            if (a._nnz() == 0 || b._nnz() == 0)
                return coo(ia.narrow(1, 0, 0).clone(), a._values().narrow(0, 0, 0).clone(), size, true);
            auto [which, at] = matches(ia.select(0, 1), ib.select(0, 0));
            return coo(at::stack({ia.select(0, 0).index_select(0, which), ib.select(0, 1).index_select(0, at)}),
                       a._values().index_select(0, which).mul_(b._values().index_select(0, at)), size, false)
                .coalesce();
        }

        // Row numbers <-> row starts.
        Tensor &coo_to_csr_out_fn(const Tensor &rows, int64_t size, bool out_int32, Tensor &out)
        {
            at::native::resize_output(out, {size + 1});
            return out.copy_(at::searchsorted(rows.to(at::kLong), at::arange(size + 1, rows.options().dtype(at::kLong)), out_int32));
        }
        Tensor &csr_to_coo_out_fn(const Tensor &crow, const Tensor &col, bool out_int32, bool transpose, Tensor &out)
        {
            // (batches have the same number of entries each)
            const int64_t rows = crow.size(-1) - 1, nnz = col.size(-1), batch = c10::multiply_integers(crow.sizes().slice(0, crow.dim() - 1));
            const Tensor starts = crow.reshape({batch, rows + 1}).to(at::kLong);
            const Tensor counts = starts.narrow(1, 1, rows).sub(starts.narrow(1, 0, rows)).reshape({-1});
            const Tensor flat = at::repeat_interleave(counts);
            const Tensor r = flat.remainder(std::max<int64_t>(rows, 1)), c = col.reshape({-1}).to(at::kLong);
            std::vector<Tensor> parts;
            if (crow.dim() > 1)
            {
                const Tensor b = at::arange(batch, r.options()).repeat_interleave(nnz);
                int64_t stride = batch;
                for (int64_t d = 0; d < crow.dim() - 1; ++d)
                {
                    stride /= crow.size(d);
                    parts.push_back(at::floor_divide(b, stride).remainder(crow.size(d)));
                }
            }
            parts.push_back(transpose ? c : r);
            parts.push_back(transpose ? r : c);
            const Tensor res = at::stack(parts).to(out_int32 ? at::kInt : at::kLong);
            at::native::resize_output(out, res.sizes());
            return out.copy_(res);
        }

        // ---------------------------------------------------- compressed
        // out = beta * out + alpha * m1 @ m2, with a compressed m1.
        Tensor &compressed_mm(Tensor &out, const Tensor &m1, const Tensor &m2, const at::Scalar &beta, const at::Scalar &alpha)
        {
            if (m1.layout() == at::kSparseCsr && m1.dim() == 2 && m1.dense_dim() == 0)
            {
                TORCH_CHECK(m1.size(1) == m2.size(0) && m1.scalar_type() == m2.scalar_type(), "addmm: factors ", m1.sizes(), " (", m1.scalar_type(),
                            ") and ", m2.sizes(), " (", m2.scalar_type(), ") don't match");
                if (beta.equal(0))
                    out.zero_();
                else if (!beta.equal(1))
                    out.mul_(beta);
                if (m1._nnz() == 0 || add_row_products(out, m1.crow_indices(), m1.col_indices(), m1.values(), m2, alpha))
                    return out;
                return spmm(out, m1.to_sparse(), m2, 1, alpha);
            }
            return spmm(out, m1.to_sparse(), m2, beta, alpha);
        }

        Tensor to_coo(const Tensor &t) { return t.layout() == at::kSparse || t.layout() == at::kStrided ? t : t.to_sparse(); }

        void replace_compressed(Tensor &out, const Tensor &r)
        {
            const Tensor c = r.layout() == out.layout() ? r : r.to_sparse(out.layout());
            at::native::resize_as_sparse_compressed_(out, c);
            out.copy_(c);
        }

        Tensor &csr_addmm_out_fn(const Tensor &self, const Tensor &m1, const Tensor &m2, const at::Scalar &beta, const at::Scalar &alpha, Tensor &out)
        {
            const bool s1 = m1.layout() != at::kStrided, s2 = m2.layout() != at::kStrided;
            Tensor prod;
            if (s1 && s2)
                prod = at::_sparse_sparse_matmul(to_coo(m1), to_coo(m2));
            else if (s1)
                prod = compressed_mm(prod = at::zeros({m1.size(0), m2.size(1)}, m2.options()), m1, m2, 1, 1);
            else // (m2^T m1^T)^T
                prod = spmm(prod = at::zeros({m2.size(1), m1.size(0)}, m1.options()), to_coo(m2).t(), m1.t().contiguous(), 0, 1).t();
            if (out.layout() == at::kStrided)
            {
                Tensor r = to_coo(prod).layout() == at::kSparse ? prod.to_dense() : prod;
                r = alpha.equal(1) ? r : r.mul(alpha);
                if (!beta.equal(0))
                    r = r.add(self.layout() == at::kStrided ? self : self.to_dense(), beta);
                at::native::resize_output(out, r.sizes());
                return out.copy_(r);
            }
            TORCH_CHECK(s1 && s2, "addmm: a sparse result needs two sparse factors");
            if (!alpha.equal(1))
                prod = prod.mul(at::scalar_tensor(alpha, prod._values().options()));
            if (!beta.equal(0))
                prod = prod.add(to_coo(self), beta).coalesce();
            replace_compressed(out, prod);
            return out;
        }

        Tensor &csr_addmv_out_fn(const Tensor &self, const Tensor &mat, const Tensor &vec, const at::Scalar &beta, const at::Scalar &alpha,
                                 Tensor &out)
        {
            TORCH_CHECK(mat.layout() != at::kStrided && mat.dim() == 2 && vec.dim() == 1 && mat.size(1) == vec.size(0), "addmv: sizes ",
                        mat.sizes(), " and ", vec.sizes(), " don't match");
            Tensor r = beta.equal(0) ? at::zeros({mat.size(0), 1}, vec.options())
                                     : self.expand({mat.size(0)}).unsqueeze(1).clone(at::MemoryFormat::Contiguous);
            compressed_mm(r, mat, vec.unsqueeze(1), beta, alpha);
            at::native::resize_output(out, {mat.size(0)});
            return out.copy_(r.squeeze(1));
        }

        Tensor &csr_add_out_fn(const Tensor &self, const Tensor &other, const at::Scalar &alpha, Tensor &out)
        {
            if (self.layout() == at::kStrided)
            {
                Tensor r = at::add(self, to_coo(other), alpha);
                at::native::resize_output(out, r.sizes());
                return out.copy_(r);
            }
            TORCH_CHECK(other.layout() != at::kStrided, "add(sparse, dense) is not supported. Use add(dense, sparse) instead.");
            TORCH_CHECK(self.sizes().equals(other.sizes()), "add: expected sizes of 'self' and 'other' to match, but ", self.sizes(), " != ",
                        other.sizes());
            replace_compressed(out, at::add(to_coo(self), to_coo(other), alpha).coalesce());
            return out;
        }

        Tensor flatten_indices_kernel(const Tensor &indices, at::IntArrayRef size) { return flat_indices(indices, size); }

        bool not_pinned(const Tensor &, std::optional<at::Device>) { return false; }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("_convert_indices_from_coo_to_csr.out", TORCH_FN(coo_to_csr_out_fn));
        m.impl("_convert_indices_from_csr_to_coo.out", TORCH_FN(csr_to_coo_out_fn));
    }

    TORCH_LIBRARY_IMPL(aten, SparsePrivateUse1, m)
    {
        m.impl("_coalesce", TORCH_FN(coalesce_fn));
        m.impl("add.out", TORCH_FN(add_out_fn));
        m.impl("mul.out", TORCH_FN(mul_out_fn));
        m.impl("addmm", TORCH_FN(addmm_fn));
        m.impl("addmm_", TORCH_FN(addmm_inplace_fn));
        m.impl("addmm.out", TORCH_FN(addmm_out_fn));
        m.impl("bmm", TORCH_FN(bmm_fn));
        m.impl("bmm.out", TORCH_FN(bmm_out_fn));
        m.impl("hspmm", TORCH_FN(hspmm_fn));
        m.impl("index_select", TORCH_FN(index_select_fn));
        m.impl("is_pinned", TORCH_FN(not_pinned));
        m.impl("sparse_mask", TORCH_FN(sparse_mask_fn));
        m.impl("_sparse_mask_projection", TORCH_FN(sparse_mask_projection_fn));
        m.impl("_sparse_sparse_matmul", TORCH_FN(sparse_sparse_matmul_fn));
    }

    TORCH_LIBRARY_IMPL(aten, SparseCsrPrivateUse1, m)
    {
        m.impl("add.out", TORCH_FN(csr_add_out_fn));
        m.impl("addmm.out", TORCH_FN(csr_addmm_out_fn));
        m.impl("addmv.out", TORCH_FN(csr_addmv_out_fn));
        m.impl("is_pinned", TORCH_FN(not_pinned));
    }
}

namespace at::native
{
    REGISTER_PRIVATEUSE1_DISPATCH(flatten_indices_stub, &torch_webgpu::ops::flatten_indices_kernel)
}
