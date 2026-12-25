// Cholesky, LU, triangular solves, and what follows from them (solve, inv,
// det, slogdet, lu_solve, cholesky_solve, ...), QR, and the eigenvalue and
// singular value decompositions of small matrices, with pinv, matrix_rank and
// lstsq, for float32. Cholesky, LU and the solves also for complex64.

#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <ATen/native/LinearAlgebraUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_linalg_det_meta.h>
#include <ATen/ops/_linalg_eigh_meta.h>
#include <ATen/ops/_linalg_slogdet_meta.h>
#include <ATen/ops/_linalg_solve_ex_meta.h>
#include <ATen/ops/_linalg_svd_meta.h>
#include <ATen/ops/linalg_qr_meta.h>
#include <ATen/ops/linalg_cholesky_ex_meta.h>
#include <ATen/ops/linalg_matrix_rank_native.h>
#include <ATen/ops/linalg_pinv_native.h>
#include <ATen/ops/linalg_inv_ex_meta.h>
#include <ATen/ops/linalg_lu_factor_ex_meta.h>
#include <ATen/ops/linalg_lu_meta.h>
#include <ATen/ops/linalg_lu_solve_meta.h>
#include <ATen/ops/lu_unpack_meta.h>
#include <ATen/ops/triangular_solve_meta.h>
#include <torch/library.h>

#include "kernels/factor.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Tensor;

    namespace
    {
        // Other dtypes and empty matrices use the CPU.
        bool ok(std::initializer_list<std::reference_wrapper<const Tensor>> ts)
        {
            for (const Tensor &t : ts)
                if (!is_webgpu(t) || t.scalar_type() != at::kFloat || t.numel() == 0)
                    return false;
            return true;
        }

        // Also complex64, all of the same dtype.
        bool ok_c(std::initializer_list<std::reference_wrapper<const Tensor>> ts)
        {
            for (const Tensor &t : ts)
                if (!is_webgpu(t) || t.scalar_type() != at::kComplexFloat || t.numel() == 0)
                    return ok(ts);
            return true;
        }

        bool lu_ok(const Tensor &a) { return ok_c({a}) && a.dim() >= 2 && std::max(a.size(-1), a.size(-2)) <= kernels::max_lu_rows(a.is_complex()); }

        int64_t batches(at::IntArrayRef sizes, int64_t matrix_dims = 2)
        {
            return c10::multiply_integers(sizes.slice(0, sizes.size() - matrix_dims));
        }

        // [B, m, n] view (or copy) of t. The kernels don't know lazy conjugates.
        Tensor flat(const Tensor &t_)
        {
            const Tensor t = t_.resolve_conj();
            return t.reshape({batches(t.sizes()), t.size(-2), t.size(-1)});
        }

        // A fresh contiguous [B, m, n] copy of t to factor in place.
        Tensor work(const Tensor &t)
        {
            Tensor f = flat(t);
            Tensor w = at::empty(f.sizes(), f.options().memory_format(at::MemoryFormat::Contiguous));
            w.copy_(f);
            return w;
        }

        Tensor ints(at::IntArrayRef sizes, const Tensor &like) { return at::empty(sizes, like.options().dtype(at::kInt)); }

        void put(const Tensor &out, const Tensor &flat_result) { out.copy_(flat_result.reshape(out.sizes())); }

        // Column-major matrices, the layout PyTorch's meta functions predict
        // for these ops.
        Tensor column_major(at::IntArrayRef sizes, const Tensor &like)
        {
            auto t = sizes.vec();
            std::swap(t[t.size() - 1], t[t.size() - 2]);
            return at::empty(t, like.options().memory_format(at::MemoryFormat::Contiguous)).mT();
        }

        Tensor expand_batch(const Tensor &t, at::IntArrayRef like)
        {
            auto shape = like.slice(0, like.size() - 2).vec();
            shape.push_back(t.size(-2));
            shape.push_back(t.size(-1));
            return t.expand(shape);
        }

        struct Lu
        {
            Tensor lu, pivots, info; // [B, m, n], [B, k], [B]
        };
        Lu factor(const Tensor &a, bool pivot = true)
        {
            Lu f{work(a), {}, {}};
            f.pivots = ints({f.lu.size(0), std::min(f.lu.size(1), f.lu.size(2))}, a);
            f.info = ints({f.lu.size(0)}, a);
            kernels::lu_inplace(f.lu, f.pivots, f.info, pivot);
            return f;
        }

        // x <- op(A)^-1 x with A = P L U.
        void lu_solve_inplace(const Tensor &lu, const Tensor &pivots, const Tensor &x, bool transposed)
        {
            if (!transposed)
            {
                kernels::apply_pivots(x, pivots, false);
                kernels::solve_triangular_inplace(lu, x, /*lower=*/true, /*unit=*/true);
                kernels::solve_triangular_inplace(lu, x, false, false);
                return;
            }
            Tensor t = lu.transpose(1, 2);
            kernels::solve_triangular_inplace(t, x, true, false);
            kernels::solve_triangular_inplace(t, x, false, true);
            kernels::apply_pivots(x, pivots, true);
        }

        // Solves op(A) X = b, or X op(A) = b if !left. The adjoint is solved as
        // A^T conj(X) = conj(b).
        Tensor lu_solve(const Tensor &lu, const Tensor &pivots, const Tensor &b, bool left, bool adjoint)
        {
            auto conj = [&](const Tensor &t) { return adjoint ? t.conj() : t; };
            Tensor x = work(conj(left ? b : b.mT()));
            lu_solve_inplace(lu, pivots, x, left ? adjoint : !adjoint);
            return conj(left ? x : x.transpose(1, 2));
        }

        Tensor triangular(const Tensor &t, const Tensor &b, bool upper, bool left, bool unit)
        {
            Tensor x = work(left ? b : b.mT());
            Tensor tf = flat(left ? t : t.mT());
            kernels::solve_triangular_inplace(tf, x, left ? !upper : upper, unit);
            return left ? x : x.transpose(1, 2);
        }

        Tensor diagonal_of(const Lu &f) { return f.lu.diagonal(0, 1, 2); }

        // (-1)^(number of row interchanges), per matrix.
        Tensor pivot_sign(const Lu &f)
        {
            Tensor id = at::arange(1, f.pivots.size(1) + 1, f.pivots.options());
            Tensor swaps = f.pivots.ne(id).to(at::kFloat).sum(-1);
            return 1 - at::remainder(swaps, 2) * 2;
        }

        // ------------------------------------------------------- cholesky
        void cholesky_ex_impl(const Tensor &a, bool upper, bool check, const Tensor &l, const Tensor &info)
        {
            Tensor w = work(upper ? a.mH() : a), i = ints({w.size(0)}, a);
            kernels::cholesky_inplace(w, i);
            w = w.tril();
            put(l, upper ? w.transpose(1, 2).conj() : w);
            put(info, i);
            if (check)
                at::_linalg_check_errors(info, "linalg.cholesky_ex", a.dim() == 2);
        }
        std::tuple<Tensor, Tensor> cholesky_ex_fn(const Tensor &a, bool upper, bool check)
        {
            if (!ok_c({a}))
                return WEBGPU_FALLBACK0(linalg_cholesky_ex)(a, upper, check);
            Functional<at::meta::structured_linalg_cholesky_ex, 2> op;
            op.meta(a, upper, check);
            cholesky_ex_impl(a, upper, check, op.outputs_[0], op.outputs_[1]);
            return {op.outputs_[0], op.outputs_[1]};
        }
        std::tuple<Tensor &, Tensor &> cholesky_ex_out_fn(const Tensor &a, bool upper, bool check, Tensor &l, Tensor &info)
        {
            if (!ok_c({a}))
                return WEBGPU_FALLBACK(linalg_cholesky_ex, L)(a, upper, check, l, info);
            Out<at::meta::structured_linalg_cholesky_ex, 2> op(l, info);
            op.meta(a, upper, check);
            cholesky_ex_impl(a, upper, check, op.maybe_get_output(0), op.maybe_get_output(1));
            op.finish();
            return {l, info};
        }

        // (L L^T)^-1 b, or (U^T U)^-1 b.
        Tensor cholesky_solve_with(const Tensor &factor, const Tensor &b, bool upper)
        {
            Tensor l = flat(upper ? factor.mH() : factor).resolve_conj(), x = work(b);
            kernels::solve_triangular_inplace(l, x, true, false);
            kernels::solve_triangular_inplace(l.transpose(1, 2).conj().resolve_conj(), x, false, false);
            return x;
        }
        Tensor cholesky_solve_helper_fn(const Tensor &b, const Tensor &a, bool upper)
        {
            if (!ok_c({a, b}))
                return WEBGPU_FALLBACK0(_cholesky_solve_helper)(b, a, upper);
            Tensor out = column_major(b.sizes(), b);
            put(out, cholesky_solve_with(a, b, upper));
            return out;
        }
        Tensor cholesky_inverse_fn(const Tensor &a, bool upper)
        {
            if (!ok_c({a}) || a.dim() < 2 || a.size(-1) != a.size(-2))
                return WEBGPU_FALLBACK0(cholesky_inverse)(a, upper);
            Tensor out = column_major(a.sizes(), a);
            put(out, cholesky_solve_with(a, at::eye(a.size(-1), a.options()).expand(a.sizes()), upper));
            return out;
        }
        Tensor &cholesky_inverse_out_fn(const Tensor &a, bool upper, Tensor &out)
        {
            Tensor r = cholesky_inverse_fn(a, upper);
            at::native::resize_output(out, r.sizes());
            out.copy_(r);
            return out;
        }

        // ----------------------------------------------- triangular solves
        Tensor solve_triangular_fn(const Tensor &a, const Tensor &b, bool upper, bool left, bool unit)
        {
            if (!ok_c({a, b}))
                return WEBGPU_FALLBACK0(linalg_solve_triangular)(a, b, upper, left, unit);
            at::native::checkInputsSolver(a, b, left, "linalg.solve_triangular");
            auto [bb, ab] = at::native::_linalg_broadcast_batch_dims(b, a, /*don't check errors*/ nullptr);
            Tensor x = triangular(ab, bb, upper, left, unit);
            Tensor out = column_major(bb.sizes(), b);
            put(out, x);
            return out;
        }
        Tensor &solve_triangular_out_fn(const Tensor &a, const Tensor &b, bool upper, bool left, bool unit, Tensor &out)
        {
            Tensor r = solve_triangular_fn(a, b, upper, left, unit);
            at::native::resize_output(out, r.sizes());
            out.copy_(r);
            return out;
        }

        void triangular_solve_impl(const Tensor &b, const Tensor &a, bool upper, bool transpose, bool unit, const Tensor &x, const Tensor &m)
        {
            Tensor ab = expand_batch(a, x.sizes()), bb = expand_batch(b, x.sizes());
            m.copy_(ab);
            put(x, triangular(transpose ? ab.mT() : ab, bb, transpose ? !upper : upper, true, unit));
        }
        std::tuple<Tensor, Tensor> triangular_solve_fn(const Tensor &b, const Tensor &a, bool upper, bool transpose, bool unit)
        {
            if (!ok_c({a, b}))
                return WEBGPU_FALLBACK0(triangular_solve)(b, a, upper, transpose, unit);
            Functional<at::meta::structured_triangular_solve, 2> op;
            op.meta(b, a, upper, transpose, unit);
            triangular_solve_impl(b, a, upper, transpose, unit, op.outputs_[0], op.outputs_[1]);
            return {op.outputs_[0], op.outputs_[1]};
        }
        std::tuple<Tensor &, Tensor &> triangular_solve_out_fn(const Tensor &b, const Tensor &a, bool upper, bool transpose, bool unit,
                                                               Tensor &x, Tensor &m)
        {
            if (!ok_c({a, b}))
                return WEBGPU_FALLBACK(triangular_solve, X)(b, a, upper, transpose, unit, x, m);
            Out<at::meta::structured_triangular_solve, 2> op(x, m);
            op.meta(b, a, upper, transpose, unit);
            triangular_solve_impl(b, a, upper, transpose, unit, op.maybe_get_output(0), op.maybe_get_output(1));
            op.finish();
            return {x, m};
        }

        // ------------------------------------------------------------- lu
        void lu_factor_ex_impl(const Tensor &a, bool pivot, bool check, const Tensor &lu, const Tensor &pivots, const Tensor &info)
        {
            Lu f = factor(a, pivot);
            put(lu, f.lu);
            put(pivots, f.pivots);
            put(info, f.info);
            if (check)
                at::_linalg_check_errors(info, "torch.linalg.lu_factor_ex", a.dim() == 2);
        }
        std::tuple<Tensor, Tensor, Tensor> lu_factor_ex_fn(const Tensor &a, bool pivot, bool check)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK0(linalg_lu_factor_ex)(a, pivot, check);
            Functional<at::meta::structured_linalg_lu_factor_ex, 3> op;
            op.meta(a, pivot, check);
            lu_factor_ex_impl(a, pivot, check, op.outputs_[0], op.outputs_[1], op.outputs_[2]);
            return {op.outputs_[0], op.outputs_[1], op.outputs_[2]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &> lu_factor_ex_out_fn(const Tensor &a, bool pivot, bool check, Tensor &lu, Tensor &pivots,
                                                                     Tensor &info)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK(linalg_lu_factor_ex, out)(a, pivot, check, lu, pivots, info);
            Out<at::meta::structured_linalg_lu_factor_ex, 3> op(lu, pivots, info);
            op.meta(a, pivot, check);
            lu_factor_ex_impl(a, pivot, check, op.maybe_get_output(0), op.maybe_get_output(1), op.maybe_get_output(2));
            op.finish();
            return {lu, pivots, info};
        }

        // Writes the requested factors; p, l, u may be empty tensors.
        void unpack_impl(const Tensor &lu, const Tensor &pivots, bool data, bool perm, const Tensor &p, const Tensor &l, const Tensor &u)
        {
            const int64_t m = lu.size(1), n = lu.size(2), k = std::min(m, n);
            if (data)
            {
                put(l, lu.narrow(2, 0, k).tril(-1) + at::eye(m, k, lu.options()));
                put(u, lu.narrow(1, 0, k).triu());
            }
            if (perm)
            {
                // rows[i]: the row of A that ends up as row i of L U.
                Tensor rows = at::arange(m, lu.options().dtype(at::kInt)).view({1, m, 1}).repeat({lu.size(0), 1, 1});
                kernels::apply_pivots(rows, pivots, false);
                Tensor pm = at::zeros({lu.size(0), m, m}, lu.options());
                pm.scatter_(1, rows.transpose(1, 2).to(at::kLong), 1.0);
                put(p, pm);
            }
        }
        std::tuple<Tensor, Tensor, Tensor> lu_fn(const Tensor &a, bool pivot)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK0(linalg_lu)(a, pivot);
            Functional<at::meta::structured_linalg_lu, 3> op;
            op.meta(a, pivot);
            Lu f = factor(a, pivot);
            unpack_impl(f.lu, f.pivots, true, pivot, op.outputs_[0], op.outputs_[1], op.outputs_[2]);
            return {op.outputs_[0], op.outputs_[1], op.outputs_[2]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &> lu_out_fn(const Tensor &a, bool pivot, Tensor &p, Tensor &l, Tensor &u)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK(linalg_lu, out)(a, pivot, p, l, u);
            Out<at::meta::structured_linalg_lu, 3> op(p, l, u);
            op.meta(a, pivot);
            Lu f = factor(a, pivot);
            unpack_impl(f.lu, f.pivots, true, pivot, op.maybe_get_output(0), op.maybe_get_output(1), op.maybe_get_output(2));
            op.finish();
            return {p, l, u};
        }

        Tensor flat_pivots(const Tensor &p) { return p.reshape({batches(p.sizes(), 1), p.size(-1)}).contiguous(); }

        std::tuple<Tensor, Tensor, Tensor> lu_unpack_fn(const Tensor &lu, const Tensor &pivots, bool data, bool perm)
        {
            if (!ok_c({lu}) || !is_webgpu(pivots))
                return WEBGPU_FALLBACK0(lu_unpack)(lu, pivots, data, perm);
            Functional<at::meta::structured_lu_unpack, 3> op;
            op.meta(lu, pivots, data, perm);
            unpack_impl(flat(lu), perm ? flat_pivots(pivots) : pivots, data, perm, op.outputs_[0], op.outputs_[1], op.outputs_[2]);
            return {op.outputs_[0], op.outputs_[1], op.outputs_[2]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &> lu_unpack_out_fn(const Tensor &lu, const Tensor &pivots, bool data, bool perm, Tensor &p,
                                                                  Tensor &l, Tensor &u)
        {
            if (!ok_c({lu}) || !is_webgpu(pivots))
                return WEBGPU_FALLBACK(lu_unpack, out)(lu, pivots, data, perm, p, l, u);
            Out<at::meta::structured_lu_unpack, 3> op(p, l, u);
            op.meta(lu, pivots, data, perm);
            unpack_impl(flat(lu), perm ? flat_pivots(pivots) : pivots, data, perm, op.maybe_get_output(0), op.maybe_get_output(1),
                        op.maybe_get_output(2));
            op.finish();
            return {p, l, u};
        }

        void lu_solve_impl(const Tensor &lu, const Tensor &pivots, const Tensor &b, bool left, bool adjoint, const Tensor &out)
        {
            auto pshape = out.sizes().slice(0, out.dim() - 2).vec();
            pshape.push_back(pivots.size(-1));
            put(out, lu_solve(flat(expand_batch(lu, out.sizes())), flat_pivots(pivots.expand(pshape)), expand_batch(b, out.sizes()), left,
                              adjoint));
        }
        Tensor lu_solve_fn(const Tensor &lu, const Tensor &pivots, const Tensor &b, bool left, bool adjoint)
        {
            if (!ok_c({lu, b}) || !is_webgpu(pivots))
                return WEBGPU_FALLBACK0(linalg_lu_solve)(lu, pivots, b, left, adjoint);
            Functional<at::meta::structured_linalg_lu_solve> op;
            op.meta(lu, pivots, b, left, adjoint);
            lu_solve_impl(lu, pivots, b, left, adjoint, op.outputs_[0]);
            return op.outputs_[0];
        }
        Tensor &lu_solve_out_fn(const Tensor &lu, const Tensor &pivots, const Tensor &b, bool left, bool adjoint, Tensor &out)
        {
            if (!ok_c({lu, b}) || !is_webgpu(pivots))
                return WEBGPU_FALLBACK(linalg_lu_solve, out)(lu, pivots, b, left, adjoint, out);
            Out<at::meta::structured_linalg_lu_solve> op(out);
            op.meta(lu, pivots, b, left, adjoint);
            lu_solve_impl(lu, pivots, b, left, adjoint, op.maybe_get_output(0));
            op.finish();
            return out;
        }

        // ----------------------------------------------- solve, inv, det
        void solve_ex_impl(const Tensor &a, const Tensor &b, bool left, bool check, const Tensor &x, const Tensor &lu, const Tensor &pivots,
                           const Tensor &info)
        {
            Lu f = factor(a);
            put(lu, f.lu);
            put(pivots, f.pivots);
            put(info, f.info);
            if (check)
                at::_linalg_check_errors(info, "torch.linalg.solve_ex", a.dim() == 2);
            const bool vector = at::native::linalg_solve_is_vector_rhs(a, b);
            Tensor bm = vector ? b.unsqueeze(-1) : b, xm = vector ? x.unsqueeze(-1) : x;
            Tensor full = expand_batch(bm, xm.sizes());
            Tensor luf = f.lu, pf = f.pivots;
            if (batches(xm.sizes()) != f.lu.size(0)) // A is broadcast
            {
                luf = flat(expand_batch(f.lu.reshape(a.sizes()), xm.sizes()));
                auto ps = xm.sizes().slice(0, xm.dim() - 2).vec();
                ps.push_back(f.pivots.size(1));
                pf = flat_pivots(f.pivots.reshape(pivots.sizes()).expand(ps));
            }
            put(xm, lu_solve(luf, pf, full, left, false));
        }
        std::tuple<Tensor, Tensor, Tensor, Tensor> solve_ex_fn(const Tensor &a, const Tensor &b, bool left, bool check)
        {
            if (!lu_ok(a) || !ok_c({a, b}))
                return WEBGPU_FALLBACK0(_linalg_solve_ex)(a, b, left, check);
            Functional<at::meta::structured__linalg_solve_ex, 4> op;
            op.meta(a, b, left, check);
            auto &o = op.outputs_;
            solve_ex_impl(a, b, left, check, o[0], o[1], o[2], o[3]);
            return {o[0], o[1], o[2], o[3]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &, Tensor &> solve_ex_out_fn(const Tensor &a, const Tensor &b, bool left, bool check, Tensor &x,
                                                                           Tensor &lu, Tensor &pivots, Tensor &info)
        {
            if (!lu_ok(a) || !ok_c({a, b}))
                return WEBGPU_FALLBACK(_linalg_solve_ex, result)(a, b, left, check, x, lu, pivots, info);
            Out<at::meta::structured__linalg_solve_ex, 4> op(x, lu, pivots, info);
            op.meta(a, b, left, check);
            solve_ex_impl(a, b, left, check, op.maybe_get_output(0), op.maybe_get_output(1), op.maybe_get_output(2), op.maybe_get_output(3));
            op.finish();
            return {x, lu, pivots, info};
        }

        void inv_ex_impl(const Tensor &a, bool check, const Tensor &inverse, const Tensor &info)
        {
            Lu f = factor(a);
            put(info, f.info);
            if (check)
                at::_linalg_check_errors(info, "linalg.inv_ex", a.dim() == 2);
            put(inverse, lu_solve(f.lu, f.pivots, at::eye(a.size(-1), a.options()).expand(f.lu.sizes()), true, false));
        }
        std::tuple<Tensor, Tensor> inv_ex_fn(const Tensor &a, bool check)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK0(linalg_inv_ex)(a, check);
            Functional<at::meta::structured_linalg_inv_ex, 2> op;
            op.meta(a, check);
            inv_ex_impl(a, check, op.outputs_[0], op.outputs_[1]);
            return {op.outputs_[0], op.outputs_[1]};
        }
        std::tuple<Tensor &, Tensor &> inv_ex_out_fn(const Tensor &a, bool check, Tensor &inverse, Tensor &info)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK(linalg_inv_ex, inverse)(a, check, inverse, info);
            Out<at::meta::structured_linalg_inv_ex, 2> op(inverse, info);
            op.meta(a, check);
            inv_ex_impl(a, check, op.maybe_get_output(0), op.maybe_get_output(1));
            op.finish();
            return {inverse, info};
        }

        // The LU that det and slogdet return is that of A^T when A is real and
        // contiguous; their backward formulas rely on this.
        Lu det_factor(const Tensor &a, const Tensor &lu, const Tensor &pivots)
        {
            Lu f = factor(a.is_contiguous() && !a.is_complex() ? a.mT() : a);
            put(lu, f.lu);
            put(pivots, f.pivots);
            return f;
        }
        void det_impl(const Tensor &a, const Tensor &result, const Tensor &lu, const Tensor &pivots)
        {
            Lu f = det_factor(a, lu, pivots);
            put(result, diagonal_of(f).prod(-1) * pivot_sign(f));
        }
        std::tuple<Tensor, Tensor, Tensor> det_fn(const Tensor &a)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK0(_linalg_det)(a);
            Functional<at::meta::structured__linalg_det, 3> op;
            op.meta(a);
            det_impl(a, op.outputs_[0], op.outputs_[1], op.outputs_[2]);
            return {op.outputs_[0], op.outputs_[1], op.outputs_[2]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &> det_out_fn(const Tensor &a, Tensor &result, Tensor &lu, Tensor &pivots)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK(_linalg_det, result)(a, result, lu, pivots);
            Out<at::meta::structured__linalg_det, 3> op(result, lu, pivots);
            op.meta(a);
            det_impl(a, op.maybe_get_output(0), op.maybe_get_output(1), op.maybe_get_output(2));
            op.finish();
            return {result, lu, pivots};
        }
        void slogdet_impl(const Tensor &a, const Tensor &sign, const Tensor &logabs, const Tensor &lu, const Tensor &pivots)
        {
            Lu f = det_factor(a, lu, pivots);
            Tensor d = diagonal_of(f);
            put(sign, d.sgn().prod(-1) * pivot_sign(f));
            put(logabs, d.abs().log().sum(-1));
        }
        std::tuple<Tensor, Tensor, Tensor, Tensor> slogdet_fn(const Tensor &a)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK0(_linalg_slogdet)(a);
            Functional<at::meta::structured__linalg_slogdet, 4> op;
            op.meta(a);
            auto &o = op.outputs_;
            slogdet_impl(a, o[0], o[1], o[2], o[3]);
            return {o[0], o[1], o[2], o[3]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &, Tensor &> slogdet_out_fn(const Tensor &a, Tensor &sign, Tensor &logabs, Tensor &lu,
                                                                          Tensor &pivots)
        {
            if (!lu_ok(a))
                return WEBGPU_FALLBACK(_linalg_slogdet, sign)(a, sign, logabs, lu, pivots);
            Out<at::meta::structured__linalg_slogdet, 4> op(sign, logabs, lu, pivots);
            op.meta(a);
            slogdet_impl(a, op.maybe_get_output(0), op.maybe_get_output(1), op.maybe_get_output(2), op.maybe_get_output(3));
            op.finish();
            return {sign, logabs, lu, pivots};
        }

        // ------------------------------------------------------------- qr
        bool qr_ok(const Tensor &a) { return ok({a}) && a.dim() >= 2 && std::max(a.size(-1), a.size(-2)) <= kernels::max_qr_rows(); }

        // Largest magnitude of each matrix ([B, 1, 1], 1 for zero matrices):
        // the kernels square entries, so they run on scaled matrices.
        Tensor scale_of(const Tensor &w)
        {
            Tensor s = w.abs().amax({1, 2}, /*keepdim=*/true);
            return s.masked_fill(s.eq(0), 1.0);
        }

        struct Qr
        {
            Tensor a, tau; // [B, m, n], [B, k]
        };
        Qr qr_factor(const Tensor &a)
        {
            Qr f{work(a), {}};
            f.tau = at::empty({f.a.size(0), std::min(f.a.size(1), f.a.size(2))}, f.a.options());
            Tensor s = scale_of(f.a);
            f.a.div_(s);
            kernels::qr_inplace(f.a, f.tau);
            // Scale R back; the reflectors below the diagonal stay.
            f.a.copy_(f.a.triu() * s + f.a.tril(-1));
            return f;
        }

        // Batch of m x n identities.
        Tensor identity(int64_t b, int64_t m, int64_t n, const Tensor &like)
        {
            Tensor i = at::zeros({b, m, n}, like.options().memory_format(at::MemoryFormat::Contiguous));
            i.diagonal(0, 1, 2).fill_(1);
            return i;
        }

        // One large matrix (or a few) is faster through the CPU.
        bool qr_pays(const Tensor &a) { return batches(a.sizes()) >= 8 || a.size(-1) * a.size(-2) <= 16384; }

        // The first `cols` columns of Q.
        Tensor form_q(const Qr &f, int64_t cols)
        {
            Tensor q = identity(f.a.size(0), f.a.size(1), cols, f.a);
            kernels::apply_reflectors(f.a, f.tau, q, false, /*c_is_identity=*/true);
            return q;
        }

        std::tuple<Tensor, Tensor> geqrf_fn(const Tensor &a)
        {
            if (!qr_ok(a))
                return WEBGPU_FALLBACK0(geqrf)(a);
            Qr f = qr_factor(a);
            Tensor out = column_major(a.sizes(), a);
            put(out, f.a);
            auto ts = a.sizes().slice(0, a.dim() - 2).vec();
            ts.push_back(f.tau.size(1));
            return {out, f.tau.reshape(ts)};
        }
        std::tuple<Tensor &, Tensor &> geqrf_out_fn(const Tensor &a, Tensor &out, Tensor &tau)
        {
            auto [q, t] = geqrf_fn(a);
            at::native::resize_output(out, q.sizes());
            at::native::resize_output(tau, t.sizes());
            out.copy_(q);
            tau.copy_(t);
            return {out, tau};
        }

        Tensor householder_product_fn(const Tensor &a, const Tensor &tau)
        {
            if (!qr_ok(a) || !ok({tau}) || a.size(-2) < a.size(-1) || tau.dim() != a.dim() - 1 || tau.size(-1) > a.size(-1) ||
                !tau.sizes().slice(0, tau.dim() - 1).equals(a.sizes().slice(0, a.dim() - 2)))
                return WEBGPU_FALLBACK0(linalg_householder_product)(a, tau);
            Qr f{flat(a), tau.reshape({batches(a.sizes()), tau.size(-1)})};
            Tensor out = column_major(a.sizes(), a);
            put(out, form_q(f, a.size(-1)));
            return out;
        }
        Tensor &householder_product_out_fn(const Tensor &a, const Tensor &tau, Tensor &out)
        {
            Tensor r = householder_product_fn(a, tau);
            at::native::resize_output(out, r.sizes());
            out.copy_(r);
            return out;
        }

        Tensor ormqr_fn(const Tensor &a, const Tensor &tau, const Tensor &c, bool left, bool transpose)
        {
            const bool shapes_ok = a.dim() >= 2 && c.dim() == a.dim() && tau.dim() == a.dim() - 1 && tau.size(-1) <= a.size(-1) &&
                                   c.size(left ? -2 : -1) == a.size(-2) && tau.size(-1) <= a.size(-2) &&
                                   batches(a.sizes()) == batches(c.sizes()) && batches(tau.sizes(), 1) == batches(a.sizes());
            if (!qr_ok(a) || !ok({tau, c}) || !shapes_ok)
                return WEBGPU_FALLBACK0(ormqr)(a, tau, c, left, transpose);
            // C op(Q) = (op(Q)^T C^T)^T
            Tensor x = work(left ? c : c.mT());
            kernels::apply_reflectors(flat(a), tau.reshape({x.size(0), tau.size(-1)}), x, left ? transpose : !transpose);
            Tensor out = column_major(c.sizes(), c);
            put(out, left ? x : x.transpose(1, 2));
            return out;
        }
        Tensor &ormqr_out_fn(const Tensor &a, const Tensor &tau, const Tensor &c, bool left, bool transpose, Tensor &out)
        {
            Tensor r = ormqr_fn(a, tau, c, left, transpose);
            at::native::resize_output(out, r.sizes());
            out.copy_(r);
            return out;
        }

        void qr_impl(const Tensor &a, const Tensor &q, const Tensor &r)
        {
            Qr f = qr_factor(a);
            put(r, f.a.narrow(1, 0, std::min(r.size(-2), f.a.size(1))).triu());
            if (q.dim() >= 2) // (not mode "r")
                put(q, form_q(f, q.size(-1)));
        }
        std::tuple<Tensor, Tensor> qr_fn(const Tensor &a, std::string_view mode)
        {
            if (!qr_ok(a))
                return WEBGPU_FALLBACK0(linalg_qr)(a, mode);
            Functional<at::meta::structured_linalg_qr, 2> op;
            op.meta(a, mode);
            qr_impl(a, op.outputs_[0], op.outputs_[1]);
            return {op.outputs_[0], op.outputs_[1]};
        }
        std::tuple<Tensor &, Tensor &> qr_out_fn(const Tensor &a, std::string_view mode, Tensor &q, Tensor &r)
        {
            if (!qr_ok(a))
                return WEBGPU_FALLBACK(linalg_qr, out)(a, mode, q, r);
            Out<at::meta::structured_linalg_qr, 2> op(q, r);
            op.meta(a, mode);
            qr_impl(a, op.maybe_get_output(0), op.maybe_get_output(1));
            op.finish();
            return {q, r};
        }

        // ----------------------------------------------------- eigh, svd
        constexpr int64_t kMaxJacobi = 64;
        // Large matrices, and medium ones that are few, are faster through
        // the CPU.
        bool jacobi_ok(const Tensor &a)
        {
            const int64_t n = std::min(a.size(-1), a.size(-2));
            return n <= kMaxJacobi / 2 || (n <= kMaxJacobi && batches(a.sizes()) >= 16);
        }

        void check_finite(const Tensor &info, const char *name, at::IntArrayRef a_sizes)
        {
            at::_linalg_check_errors(info.reshape(a_sizes.slice(0, a_sizes.size() - 2)), name, a_sizes.size() == 2);
        }

        bool eigh_ok(const Tensor &a)
        {
            return ok({a}) && a.dim() >= 2 && a.size(-1) == a.size(-2) && jacobi_ok(a) && kernels::jacobi_fits(a.size(-1), a.size(-1), false);
        }
        void eigh_impl(const Tensor &a, std::string_view uplo, bool compute_v, const Tensor &w, const Tensor &v)
        {
            const bool upper = uplo == "U" || uplo == "u";
            const Tensor x = flat(upper ? a.mT() : a), info = ints({x.size(0)}, a);
            const Tensor wf = at::empty({x.size(0), x.size(1)}, a.options()), vf = compute_v ? at::empty(x.sizes(), a.options()) : Tensor();
            kernels::jacobi_eigh(x, wf, vf, info);
            check_finite(info, "linalg.eigh", a.sizes());
            put(w, wf);
            if (compute_v)
                put(v, vf);
        }
        std::tuple<Tensor, Tensor> eigh_fn(const Tensor &a, std::string_view uplo, bool compute_v)
        {
            if (!eigh_ok(a))
                return WEBGPU_FALLBACK0(_linalg_eigh)(a, uplo, compute_v);
            Functional<at::meta::structured__linalg_eigh, 2> op;
            op.meta(a, uplo, compute_v);
            eigh_impl(a, uplo, compute_v, op.outputs_[0], op.outputs_[1]);
            return {op.outputs_[0], op.outputs_[1]};
        }
        std::tuple<Tensor &, Tensor &> eigh_out_fn(const Tensor &a, std::string_view uplo, bool compute_v, Tensor &w, Tensor &v)
        {
            if (!eigh_ok(a))
                return WEBGPU_FALLBACK(_linalg_eigh, eigenvalues)(a, uplo, compute_v, w, v);
            Out<at::meta::structured__linalg_eigh, 2> op(w, v);
            op.meta(a, uplo, compute_v);
            eigh_impl(a, uplo, compute_v, op.maybe_get_output(0), op.maybe_get_output(1));
            op.finish();
            return {w, v};
        }

        struct Svd
        {
            Tensor u, s, v; // [B, m, k], [B, k], [B, n, k]; k = min(m, n)
        };
        // full: the k columns of u (v if m < n) are extended to a square matrix.
        Svd small_svd(const Tensor &a, bool uv, bool full, const Tensor &info)
        {
            const int64_t B = a.size(0), m = a.size(1), n = a.size(2);
            if (m < n)
            {
                Svd t = small_svd(a.transpose(1, 2), uv, full, info);
                return {t.v, t.s, t.u};
            }
            full = full && uv && m > n;
            Svd r;
            r.s = at::empty({B, n}, a.options());
            if (uv)
                r.v = at::empty({B, n, n}, a.options());
            if (!full && m <= 2 * n && kernels::jacobi_fits(m, n, uv))
            {
                if (uv)
                    r.u = at::empty({B, m, n}, a.options());
                kernels::jacobi_svd(a, r.s, r.u, r.v, info);
                return r;
            }
            // Tall: those of R in A = Q R.
            const Qr f = qr_factor(a);
            const Tensor ur = uv ? identity(B, m, full ? m : n, a) : Tensor();
            kernels::jacobi_svd(f.a.narrow(1, 0, n).triu(), r.s, uv ? ur.narrow(1, 0, n).narrow(2, 0, n) : ur, r.v, info);
            if (uv)
                kernels::apply_reflectors(f.a, f.tau, ur, false);
            r.u = ur;
            return r;
        }
        bool svd_ok(const Tensor &a)
        {
            const int64_t n = std::min(a.size(-1), a.size(-2));
            return qr_ok(a) && qr_pays(a) && jacobi_ok(a) && kernels::jacobi_fits(n, n, true);
        }
        void svd_impl(const Tensor &a, bool full, bool uv, const Tensor &u, const Tensor &s, const Tensor &vh)
        {
            const Tensor x = flat(a), info = ints({x.size(0)}, a);
            const Svd r = small_svd(x, uv, full, info);
            check_finite(info, "linalg.svd", a.sizes());
            put(s, r.s);
            if (uv)
            {
                put(u, r.u);
                put(vh, r.v.transpose(1, 2));
            }
        }
        std::tuple<Tensor, Tensor, Tensor> svd_fn(const Tensor &a, bool full, bool uv, std::optional<std::string_view> driver)
        {
            if (!svd_ok(a))
                return WEBGPU_FALLBACK0(_linalg_svd)(a, full, uv, driver);
            Functional<at::meta::structured__linalg_svd, 3> op;
            op.meta(a, full, uv, driver);
            svd_impl(a, full, uv, op.outputs_[0], op.outputs_[1], op.outputs_[2]);
            return {op.outputs_[0], op.outputs_[1], op.outputs_[2]};
        }
        std::tuple<Tensor &, Tensor &, Tensor &> svd_out_fn(const Tensor &a, bool full, bool uv, std::optional<std::string_view> driver, Tensor &u,
                                                            Tensor &s, Tensor &vh)
        {
            if (!svd_ok(a))
                return WEBGPU_FALLBACK(_linalg_svd, U)(a, full, uv, driver, u, s, vh);
            Out<at::meta::structured__linalg_svd, 3> op(u, s, vh);
            op.meta(a, full, uv, driver);
            svd_impl(a, full, uv, op.maybe_get_output(0), op.maybe_get_output(1), op.maybe_get_output(2));
            op.finish();
            return {u, s, vh};
        }

        // --------------------------------------------- pinv, matrix_rank
        // As in ATen, whose float64 tolerances would run on the CPU.
        // Tolerance of each matrix, given its singular values.
        Tensor tolerance(const Tensor &s, const std::optional<Tensor> &atol, const std::optional<Tensor> &rtol, const Tensor &a, const char *name)
        {
            const auto o = s.options();
            auto get = [&](const std::optional<Tensor> &t)
            {
                TORCH_CHECK(!t->is_complex(), name, ": tolerance tensor of complex type is not supported.");
                return t->to(o);
            };
            const Tensor largest = s.amax(-1);
            const double eps = std::numeric_limits<float>::epsilon() * std::max(a.size(-1), a.size(-2));
            Tensor r;
            if (rtol)
                r = get(rtol) * largest;
            else if (atol)
                r = at::where(get(atol) > 0, at::zeros({}, o), at::full({}, eps, o)) * largest;
            else
                return largest * eps;
            return atol ? at::maximum(get(atol), r) : r;
        }
        std::optional<Tensor> scalar_tolerance(const std::optional<double> &t, const Tensor &a)
        {
            return t ? std::optional<Tensor>(at::full({}, *t, a.options().dtype(at::toRealValueType(a.scalar_type())))) : std::nullopt;
        }
        bool pinv_ok(const Tensor &a, bool hermitian)
        {
            return ok({a}) && a.dim() >= 2 && (!hermitian || a.size(-1) == a.size(-2));
        }

        Tensor pinv_fn(const Tensor &a, const std::optional<Tensor> &atol, const std::optional<Tensor> &rtol, bool hermitian)
        {
            if (!pinv_ok(a, hermitian))
                return at::native::linalg_pinv(a, atol, rtol, hermitian);
            Tensor u, s, vh;
            if (hermitian)
                std::tie(s, u) = at::linalg_eigh(a);
            else
                std::tie(u, s, vh) = at::linalg_svd(a, false);
            const Tensor size = s.abs(), tol = tolerance(size, atol, rtol, a, "torch.linalg.pinv").unsqueeze(-1);
            const Tensor inverse = at::where(size > tol, s.reciprocal(), at::zeros({}, s.options())).unsqueeze(-2);
            return at::matmul((hermitian ? u : vh.mT()) * inverse, u.mT());
        }

        Tensor matrix_rank_tensor_fn(const Tensor &a, const std::optional<Tensor> &atol, const std::optional<Tensor> &rtol, bool hermitian)
        {
            if (!pinv_ok(a, hermitian))
                return at::native::linalg_matrix_rank(a, atol, rtol, hermitian);
            const Tensor s = hermitian ? at::linalg_eigvalsh(a).abs() : at::linalg_svdvals(a);
            return (s > tolerance(s, atol, rtol, a, "torch.linalg.matrix_rank").unsqueeze(-1)).sum(-1);
        }
        Tensor matrix_rank_float_fn(const Tensor &a, std::optional<double> atol, std::optional<double> rtol, bool hermitian)
        {
            return matrix_rank_tensor_fn(a, scalar_tolerance(atol, a), scalar_tolerance(rtol, a), hermitian);
        }
        // (numpy's signature: tol is absolute)
        Tensor matrix_rank_tol_fn(const Tensor &a, double tol, bool hermitian) { return matrix_rank_float_fn(a, tol, 0.0, hermitian); }
        Tensor matrix_rank_tol_tensor_fn(const Tensor &a, const Tensor &tol, bool hermitian)
        {
            return matrix_rank_tensor_fn(a, tol, at::zeros({}, a.options().dtype(at::kFloat)), hermitian);
        }

        void register_matrix_rank(torch::Library &m)
        {
            m.impl("linalg_matrix_rank.atol_rtol_tensor", TORCH_FN(matrix_rank_tensor_fn));
            m.impl("linalg_matrix_rank.atol_rtol_float", TORCH_FN(matrix_rank_float_fn));
            m.impl("linalg_matrix_rank", TORCH_FN(matrix_rank_tol_fn));
            m.impl("linalg_matrix_rank.tol_tensor", TORCH_FN(matrix_rank_tol_tensor_fn));
        }

        // --------------------------------------------------------- lstsq
        struct Lstsq
        {
            Tensor x, residuals, rank, s; // the last three may be undefined
        };
        // For matrices of full rank, whatever the driver. a [B, m, n], b [B, m, k].
        // nullopt if `rcond` is given and a might not have full rank.
        std::optional<Lstsq> lstsq_qr(const Tensor &a, const Tensor &b, std::optional<double> rcond, bool residuals)
        {
            const int64_t m = a.size(1), n = a.size(2), k = std::min(m, n);
            const Qr f = qr_factor(m >= n ? a : a.transpose(1, 2));
            const Tensor r = f.a.narrow(1, 0, k);
            if (rcond)
            {
                // The Frobenius norms of R and R^-1 bound its condition number.
                const Tensor t = r.triu(), inverse = triangular(t, identity(a.size(0), k, k, a), true, true, false);
                const Tensor cond = t.square().sum({1, 2}).sqrt() * inverse.square().sum({1, 2}).sqrt();
                if (!(cond * *rcond < 1.0).all().item<bool>())
                    return std::nullopt;
            }
            else
                at::_linalg_check_errors((r.diagonal(0, 1, 2).eq(0).to(at::kInt) * at::arange(k, 0, -1, a.options().dtype(at::kInt))).amax(-1).neg_().add_(k + 1).remainder_(k + 1),
                                         "torch.linalg.lstsq", a.size(0) <= 1);
            Lstsq out;
            if (m >= n)
            {
                const Tensor c = work(b);
                kernels::apply_reflectors(f.a, f.tau, c, /*transpose=*/true);
                out.x = triangular(r, c.narrow(1, 0, n), true, true, false);
                if (residuals)
                    out.residuals = c.narrow(1, n, m - n).square().sum(1);
                return out;
            }
            // The solution of least norm: A = R^T Q^T.
            out.x = at::zeros({a.size(0), n, b.size(2)}, a.options());
            out.x.narrow(1, 0, m).copy_(triangular(r.transpose(1, 2), b, false, true, false));
            kernels::apply_reflectors(f.a, f.tau, out.x, false);
            return out;
        }
        // Of least norm, for any rank. a [Ba, m, n], b [B, m, k], Ba = B or 1.
        Lstsq lstsq_svd(const Tensor &a, const Tensor &b, double rcond, bool residuals)
        {
            const Tensor info = ints({a.size(0)}, a);
            const Svd f = small_svd(a, true, false, info);
            at::_linalg_check_errors(info, "torch.linalg.lstsq", a.size(0) <= 1);
            const Tensor used = f.s > f.s.amax(-1, true) * rcond;
            Lstsq out;
            out.s = f.s;
            out.rank = used.sum(-1);
            out.x = at::matmul(f.v, at::where(used, f.s.reciprocal(), at::zeros({}, f.s.options())).unsqueeze(-1) * at::matmul(f.u.transpose(1, 2), b));
            if (residuals && (out.rank == a.size(2)).all().item<bool>())
                out.residuals = (b - at::matmul(a, out.x)).square().sum(1);
            return out;
        }

        std::tuple<Tensor &, Tensor &, Tensor &, Tensor &> lstsq_out_fn(const Tensor &a, const Tensor &b, std::optional<double> rcond_opt,
                                                                        std::optional<std::string_view> driver, Tensor &x, Tensor &residuals,
                                                                        Tensor &rank, Tensor &s)
        {
            const std::string d(driver.value_or("gelsy"));
            const bool svd_driver = d == "gelss" || d == "gelsd";
            bool usable = qr_ok(a) && ok({b}) && b.dim() >= 1 && b.dim() <= a.dim() && b.dim() + 1 >= a.dim() && (d == "gels" || d == "gelsy" || svd_driver);
            // One right-hand side per matrix, or a matrix of them?
            const bool vector = usable && at::native::linalg_solve_is_vector_rhs(a, b);
            const Tensor bm = vector ? b.unsqueeze(-1) : b;
            usable = usable && bm.dim() == a.dim() && bm.size(-2) == a.size(-2) && x.scalar_type() == at::kFloat &&
                     residuals.scalar_type() == at::kFloat && s.scalar_type() == at::kFloat && rank.scalar_type() == at::kLong;
            const auto a_batch = a.sizes().slice(0, std::max<int64_t>(a.dim() - 2, 0));
            std::optional<Lstsq> r;
            std::vector<int64_t> batch;
            if (usable)
            {
                batch = at::infer_size(a_batch, bm.sizes().slice(0, bm.dim() - 2));
                const int64_t m = a.size(-2), n = a.size(-1);
                const double rcond = rcond_opt && *rcond_opt > 0 ? *rcond_opt : std::numeric_limits<float>::epsilon() * std::max(m, n);
                auto expanded = [&](const Tensor &t)
                {
                    auto shape = batch;
                    shape.push_back(t.size(-2));
                    shape.push_back(t.size(-1));
                    return flat(t.expand(shape));
                };
                const bool wants_residuals = m > n && d != "gelsy";
                if (qr_pays(a) && (d == "gels" || (!svd_ok(a) && d == "gelsy")))
                {
                    r = lstsq_qr(expanded(a), expanded(bm), d == "gels" ? std::nullopt : std::optional<double>(rcond), wants_residuals);
                    if (r && d == "gelsy")
                        r->rank = at::full({batches(a.sizes())}, std::min(m, n), a.options().dtype(at::kLong));
                }
                else if (svd_ok(a) && d != "gels")
                {
                    const bool same = a_batch.equals(batch);
                    r = lstsq_svd(same || a_batch.empty() ? flat(a) : expanded(a), expanded(bm), rcond, wants_residuals);
                    if (!same && !a_batch.empty())
                    {
                        // Rank and singular values of the unexpanded matrices.
                        auto first = [&](const Tensor &t, at::IntArrayRef rest)
                        {
                            auto shape = batch;
                            shape.insert(shape.end(), rest.begin(), rest.end());
                            Tensor v = t.reshape(shape);
                            for (size_t i = 0; i < a_batch.size(); ++i)
                                v = v.narrow(static_cast<int64_t>(i), 0, a_batch[i]);
                            return v;
                        };
                        r->rank = first(r->rank, {});
                        r->s = first(r->s, r->s.sizes().slice(1));
                    }
                }
            }
            if (!r)
                return WEBGPU_FALLBACK(linalg_lstsq, out)(a, b, rcond_opt, driver, x, residuals, rank, s);
            auto write = [](Tensor &out, const Tensor &value, at::IntArrayRef lead, at::IntArrayRef rest)
            {
                auto shape = lead.vec();
                shape.insert(shape.end(), rest.begin(), rest.end());
                at::native::resize_output(out, value.defined() ? at::IntArrayRef(shape) : at::IntArrayRef({0}));
                if (value.defined())
                    out.copy_(value.reshape(shape));
            };
            write(x, r->x, batch, vector ? r->x.sizes().slice(1, 1) : r->x.sizes().slice(1));
            write(residuals, r->residuals, batch, bm.sizes().slice(bm.dim() - 1));
            write(rank, r->rank, a_batch, {});
            write(s, svd_driver ? r->s : Tensor(), a_batch, r->s.defined() ? r->s.sizes().slice(r->s.dim() - 1) : at::IntArrayRef());
            return {x, residuals, rank, s};
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("linalg_cholesky_ex", TORCH_FN(cholesky_ex_fn));
        m.impl("linalg_cholesky_ex.L", TORCH_FN(cholesky_ex_out_fn));
        m.impl("_cholesky_solve_helper", TORCH_FN(cholesky_solve_helper_fn));
        m.impl("cholesky_inverse", TORCH_FN(cholesky_inverse_fn));
        m.impl("cholesky_inverse.out", TORCH_FN(cholesky_inverse_out_fn));
        m.impl("linalg_solve_triangular", TORCH_FN(solve_triangular_fn));
        m.impl("linalg_solve_triangular.out", TORCH_FN(solve_triangular_out_fn));
        m.impl("triangular_solve", TORCH_FN(triangular_solve_fn));
        m.impl("triangular_solve.X", TORCH_FN(triangular_solve_out_fn));
        m.impl("linalg_lu_factor_ex", TORCH_FN(lu_factor_ex_fn));
        m.impl("linalg_lu_factor_ex.out", TORCH_FN(lu_factor_ex_out_fn));
        m.impl("linalg_lu", TORCH_FN(lu_fn));
        m.impl("linalg_lu.out", TORCH_FN(lu_out_fn));
        m.impl("lu_unpack", TORCH_FN(lu_unpack_fn));
        m.impl("lu_unpack.out", TORCH_FN(lu_unpack_out_fn));
        m.impl("linalg_lu_solve", TORCH_FN(lu_solve_fn));
        m.impl("linalg_lu_solve.out", TORCH_FN(lu_solve_out_fn));
        m.impl("_linalg_solve_ex", TORCH_FN(solve_ex_fn));
        m.impl("_linalg_solve_ex.result", TORCH_FN(solve_ex_out_fn));
        m.impl("linalg_inv_ex", TORCH_FN(inv_ex_fn));
        m.impl("linalg_inv_ex.inverse", TORCH_FN(inv_ex_out_fn));
        m.impl("_linalg_det", TORCH_FN(det_fn));
        m.impl("_linalg_det.result", TORCH_FN(det_out_fn));
        m.impl("_linalg_slogdet", TORCH_FN(slogdet_fn));
        m.impl("_linalg_slogdet.sign", TORCH_FN(slogdet_out_fn));
        m.impl("geqrf", TORCH_FN(geqrf_fn));
        m.impl("geqrf.a", TORCH_FN(geqrf_out_fn));
        m.impl("linalg_householder_product", TORCH_FN(householder_product_fn));
        m.impl("linalg_householder_product.out", TORCH_FN(householder_product_out_fn));
        m.impl("ormqr", TORCH_FN(ormqr_fn));
        m.impl("ormqr.out", TORCH_FN(ormqr_out_fn));
        m.impl("linalg_qr", TORCH_FN(qr_fn));
        m.impl("linalg_qr.out", TORCH_FN(qr_out_fn));
        m.impl("_linalg_eigh", TORCH_FN(eigh_fn));
        m.impl("_linalg_eigh.eigenvalues", TORCH_FN(eigh_out_fn));
        m.impl("_linalg_svd", TORCH_FN(svd_fn));
        m.impl("_linalg_svd.U", TORCH_FN(svd_out_fn));
        m.impl("linalg_pinv.atol_rtol_tensor", TORCH_FN(pinv_fn));
        register_matrix_rank(m);
        m.impl("linalg_lstsq.out", TORCH_FN(lstsq_out_fn));
    }

    // Composite in ATen: torch.compile should see the operators inside.
    TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) { register_matrix_rank(m); }
}
