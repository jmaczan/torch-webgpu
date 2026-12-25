#include "kernels/factor.h"

#include <algorithm>
#include <string>

#include "core/context.h"
#include "core/kernel.h"
#include "kernels/matmul.h"
#include "kernels/shader_kit.h"

namespace torch_webgpu::kernels
{
    using at::Tensor;

    namespace
    {
        constexpr int64_t NB = kFactorBlock;

        // kernels/shader_kit.h with the block size as a WGSL constant.
        void run(const char *label, const std::vector<Operand> &ops, const std::vector<int64_t> &args, const core::Grid &grid,
                 const std::string &body, const std::string &variant = "")
        {
            run_shader(label, ops, args, grid, "const NB = " + std::to_string(NB) + "u;\n" + body, variant + "|" + ops[0].type);
        }

        // The element type T of a kernel, with its arithmetic. t_abs only
        // orders pivots: |re| + |im| for complex numbers, as in LAPACK.
        const char *element(const Tensor &t) { return t.is_complex() ? "c64" : "f32"; }
        std::string arithmetic(const Tensor &t)
        {
            return t.is_complex() ? R"(alias T = vec2<f32>;
const ONE = vec2<f32>(1.0, 0.0);
fn t_mul(a: T, b: T) -> T { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn t_conj(a: T) -> T { return vec2<f32>(a.x, -a.y); }
fn t_real(a: T) -> f32 { return a.x; }
fn t_abs(a: T) -> f32 { return abs(a.x) + abs(a.y); }
fn t_div(a: T, b: T) -> T {
    // Scaled: |b|^2 might overflow.
    let m = max(abs(b.x), abs(b.y));
    let d = b / m;
    return t_mul(a / m, t_conj(d)) / dot(d, d);
}
)"
                                  : R"(alias T = f32;
const ONE = 1.0;
fn t_mul(a: T, b: T) -> T { return a * b; }
fn t_conj(a: T) -> T { return a; }
fn t_real(a: T) -> f32 { return a; }
fn t_abs(a: T) -> f32 { return abs(a); }
fn t_div(a: T, b: T) -> T { return a / b; }
)";
        }

        // Inverse of the lower triangle in workgroup array `a`: each
        // invocation computes a column `x`; then stored to inv[item].
        const char *kInvertBlock = R"(
fn invert_column(c: u32, s: u32, unit: bool) {
    for (var i = 0u; i < NB; i++) {
        var v = select(T(), ONE, i == c);
        if (i < s && c < s && i >= c) {
            for (var k = c; k < i; k++) { v -= t_mul(a[i * NB + k], x[k]); }
            if (!unit) { v = t_div(v, a[i * NB + i]); }
        }
        x[i] = v;
    }
}
)";

        // Factors the block at (k, k) of size s; its inverse goes to inv.
        void potrf_block(const Tensor &w, int64_t k, int64_t s, const Tensor &inv, const Tensor &info)
        {
            run("cholesky_block", {{w, "w", element(w), true}, {inv, "inv", element(w), true}, {info, "info", "i32", true}}, {w.size(0), k, s},
                per_workgroup(w.size(0)), arithmetic(w) + "var<workgroup> a: array<T, 1024>;\nvar<private> x: array<T, NB>;\nvar<workgroup> bad: u32;\n" + kInvertBlock + R"(
@compute @workgroup_size(NB)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x + wid.y * P.row;
    if (b >= P.x0) { return; }
    let k0 = P.x1;
    let s = P.x2;
    if (lid < s) { for (var j = 0u; j <= lid; j++) { a[lid * NB + j] = w_ld(b, k0 + lid, k0 + j); } }
    workgroupBarrier();
    for (var j = 0u; j < s; j++) {
        if (lid == 0u && bad == 0u) {
            let d = t_real(a[j * NB + j]);
            if (d <= 0.0 || (bitcast<u32>(d) & 0x7fffffffu) > 0x7f800000u) { bad = j + 1u; } else { a[j * NB + j] = ONE * sqrt(d); }
        }
        workgroupBarrier();
        let ok = bad == 0u;
        if (ok && lid > j && lid < s) { a[lid * NB + j] /= t_real(a[j * NB + j]); }
        workgroupBarrier();
        if (ok && lid > j && lid < s) {
            let l = a[lid * NB + j];
            for (var c = j + 1u; c <= lid; c++) { a[lid * NB + c] -= t_mul(l, t_conj(a[c * NB + j])); }
        }
        workgroupBarrier();
    }
    invert_column(lid, s, false);
    for (var i = 0u; i < NB; i++) { inv_st(b, i, lid, x[i]); }
    if (lid < s) { for (var j = 0u; j <= lid; j++) { w_st(b, k0 + lid, k0 + j, a[lid * NB + j]); } }
    if (lid == 0u && bad != 0u && info_ld(b, 0u, 0u) == 0) { info_st(b, 0u, 0u, i32(k0 + bad)); }
}
)");
        }

        // Inverses of the diagonal blocks [first, first + count) of a lower
        // triangular t into inv [B, blocks, NB, NB].
        void invert_blocks(const Tensor &t, const Tensor &inv, int64_t first, int64_t count, bool unit)
        {
            const int64_t B = t.size(0), n = std::min(t.size(1), t.size(2));
            run("triangular_block_inverse", {{t, "t", element(t), false}, {inv.flatten(2), "inv", element(t), true}}, {B, first, count, n, unit},
                per_workgroup(B * count), arithmetic(t) + "var<workgroup> a: array<T, 1024>;\nvar<private> x: array<T, NB>;\n" + kInvertBlock + R"(
@compute @workgroup_size(NB)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let item = wid.x + wid.y * P.row;
    if (item >= P.x0 * P.x2) { return; }
    let b = item / P.x2;
    let blk = P.x1 + item % P.x2;
    let k0 = blk * NB;
    let s = min(NB, P.x3 - k0);
    if (lid < s) { for (var j = 0u; j <= lid; j++) { a[lid * NB + j] = t_ld(b, k0 + lid, k0 + j); } }
    workgroupBarrier();
    invert_column(lid, s, P.x4 != 0u);
    for (var i = 0u; i < NB; i++) { inv_st(b, blk, i * NB + lid, x[i]); }
}
)");
        }

        // Rows each invocation of the panel shader holds in private memory
        // (vec4 x NB / 4 each; WGSL allows 8 KiB).
        constexpr int64_t kPanelWorkgroup = 256, kMaxPanelRows = 56, kMaxComplexPanelRows = 24;

        // LU of the panel w[:, k:, k:k+s]; pivots are row numbers of w + 1.
        // Each invocation keeps its rows in private memory; only the pivot
        // row and the row it replaces go through workgroup memory.
        // Complex numbers are packed two to a vec4.
        const char *kPackedReal = R"(
const PER = 4u; // elements per vec4
const LANE = vec4<u32>(0u, 1u, 2u, 3u);
fn entry(v: vec4<f32>, i: u32) -> T { return v[i]; }
fn with_entry(v: vec4<f32>, i: u32, x: T) -> vec4<f32> { var r = v; r[i] = x; return r; }
fn scaled(l: T, v: vec4<f32>) -> vec4<f32> { return l * v; }
)";
        const char *kPackedComplex = R"(
const PER = 2u;
const LANE = vec4<u32>(0u, 0u, 1u, 1u);
fn entry(v: vec4<f32>, i: u32) -> T { return select(v.xy, v.zw, i == 1u); }
fn with_entry(v: vec4<f32>, i: u32, x: T) -> vec4<f32> { return select(vec4<f32>(x, v.zw), vec4<f32>(v.xy, x), i == 1u); }
fn scaled(l: T, v: vec4<f32>) -> vec4<f32> { return l.x * v + l.y * vec4<f32>(-v.y, v.x, -v.w, v.z); }
)";
        void getrf_panel(const Tensor &w, int64_t k, int64_t s, const Tensor &pivots, const Tensor &info, bool pivot)
        {
            const int64_t rows = w.size(1) - k;
            int64_t wg = 32;
            while (wg < kPanelWorkgroup && wg < rows)
                wg *= 2;
            int64_t held = 1; // rows per invocation, rounded to limit the number of pipelines
            while (held * wg < rows)
                held = held < 8 ? held * 2 : held + 8;
            TORCH_CHECK(held * wg <= max_lu_rows(w.is_complex()), "torch_webgpu: matrix is too large for LU");
            run("lu_panel", {{w, "w", element(w), true}, {pivots, "piv", "i32", true}, {info, "info", "i32", true}}, {w.size(0), k, s, rows, pivot},
                per_workgroup(w.size(0)), arithmetic(w) + (w.is_complex() ? kPackedComplex : kPackedReal) + "const WG = " + std::to_string(wg) + "u;\nconst HELD = " + std::to_string(held) + "u;\n" + R"(
const V = NB / PER;
var<workgroup> best: array<f32, WG>;
var<workgroup> best_row: array<u32, WG>;
var<workgroup> pivot_row: u32;
var<workgroup> pr: array<vec4<f32>, V>; // the pivot row
var<workgroup> dr: array<vec4<f32>, V>; // the row it replaces
var<workgroup> bad: u32;
var<private> a: array<vec4<f32>, V * HELD>;
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x + wid.y * P.row;
    if (b >= P.x0) { return; }
    let k0 = P.x1;
    let s = P.x2;
    let rows = P.x3;
    for (var h = 0u; h < HELD; h++) {
        let i = lid + h * WG;
        if (i < rows) { for (var c = 0u; c < s; c++) { a[h * V + c / PER] = with_entry(a[h * V + c / PER], c % PER, w_ld(b, k0 + i, k0 + c)); } }
    }
    for (var j = 0u; j < s; j++) {
        // The largest entry of the column (the first one among equals).
        if (P.x4 != 0u) {
            var v = -1.0;
            var r = j;
            for (var h = 0u; h < HELD; h++) {
                let i = lid + h * WG;
                let e = t_abs(entry(a[h * V + j / PER], j % PER));
                if (i >= j && i < rows && e > v) { v = e; r = i; }
            }
            best[lid] = v;
            best_row[lid] = r;
        }
        // Reduce 16 at a time, then the partial results.
        workgroupBarrier();
        if (P.x4 != 0u && lid % 16u == 0u) {
            for (var i = lid + 1u; i < lid + 16u; i++) {
                if (best[i] > best[lid] || (best[i] == best[lid] && best_row[i] < best_row[lid])) { best[lid] = best[i]; best_row[lid] = best_row[i]; }
            }
        }
        workgroupBarrier();
        if (lid == 0u) {
            var r = j;
            if (P.x4 != 0u) {
                var v = -1.0;
                for (var i = 0u; i < WG; i += 16u) {
                    if (best[i] > v || (best[i] == v && best_row[i] < r)) { v = best[i]; r = best_row[i]; }
                }
            }
            pivot_row = r;
            piv_st(b, k0 + j, 0u, i32(k0 + r + 1u));
        }
        workgroupBarrier();
        let r = pivot_row;
        if (r % WG == lid) { for (var c = 0u; c < V; c++) { pr[c] = a[r / WG * V + c]; } }
        if (j % WG == lid) { for (var c = 0u; c < V; c++) { dr[c] = a[j / WG * V + c]; } }
        workgroupBarrier();
        if (r != j) {
            if (r % WG == lid) { for (var c = 0u; c < V; c++) { a[r / WG * V + c] = dr[c]; } }
            if (j % WG == lid) { for (var c = 0u; c < V; c++) { a[j / WG * V + c] = pr[c]; } }
        }
        let p = entry(pr[j / PER], j % PER);
        if (t_abs(p) == 0.0) {
            if (lid == 0u && bad == 0u) { bad = k0 + j + 1u; }
        } else {
            // Entries of the pivot row right of column j.
            var u: array<vec4<f32>, V>;
            for (var c = j / PER; c < V; c++) {
                u[c] = select(vec4<f32>(0.0), pr[c], vec4<u32>(c * PER) + LANE > vec4<u32>(j));
            }
            for (var h = 0u; h < HELD; h++) {
                let i = lid + h * WG;
                if (i > j && i < rows) {
                    let l = t_div(entry(a[h * V + j / PER], j % PER), p);
                    for (var c = j / PER; c < V; c++) { a[h * V + c] -= scaled(l, u[c]); }
                    a[h * V + j / PER] = with_entry(a[h * V + j / PER], j % PER, l);
                }
            }
        }
        workgroupBarrier();
    }
    for (var h = 0u; h < HELD; h++) {
        let i = lid + h * WG;
        if (i < rows) { for (var c = 0u; c < s; c++) { w_st(b, k0 + i, k0 + c, entry(a[h * V + c / PER], c % PER)); } }
    }
    if (lid == 0u && bad != 0u && info_ld(b, 0u, 0u) == 0) { info_st(b, 0u, 0u, i32(bad)); }
}
)",
                std::to_string(wg) + "x" + std::to_string(held));
        }

        // Row interchanges [k0, k1) on the columns of x outside [ex0, ex1).
        void swap_rows(const Tensor &x, const Tensor &pivots, int64_t k0, int64_t k1, bool reverse, int64_t ex0, int64_t ex1)
        {
            const int64_t cols = x.size(2) - (ex1 - ex0);
            if (cols <= 0 || k1 <= k0)
                return;
            run("row_swaps", {{x, "w", x.is_complex() ? "c64" : "u32", true}, {pivots, "piv", "i32", false}}, {x.size(0), cols, k0, k1, reverse, ex0, ex1 - ex0},
                core::grid_1d(x.size(0) * cols, 64), R"(
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * P.row;
    if (item >= P.x0 * P.x1) { return; }
    let b = item / P.x1;
    var c = item % P.x1;
    if (c >= P.x5) { c += P.x6; }
    for (var q = P.x2; q < P.x3; q++) {
        let i = select(q, P.x3 - 1u - (q - P.x2), P.x4 != 0u);
        let r = u32(piv_ld(b, i, 0u)) - 1u;
        if (r != i) {
            let t = w_ld(b, i, c);
            w_st(b, i, c, w_ld(b, r, c));
            w_st(b, r, c, t);
        }
    }
}
)");
        }

        Tensor sub(const Tensor &t, int64_t r0, int64_t r1, int64_t c0, int64_t c1)
        {
            return t.narrow(1, r0, r1 - r0).narrow(2, c0, c1 - c0);
        }

        Tensor product(const Tensor &a, const Tensor &b)
        {
            if (a.is_complex())
                return at::bmm(a, b);
            Tensor r = at::empty({a.size(0), a.size(1), b.size(2)}, a.options().memory_format(at::MemoryFormat::Contiguous));
            run_matmul(a, b, r, Tensor(), 0, 1);
            return r;
        }

        // Splits [lo, hi) at a block boundary near the middle.
        int64_t middle(int64_t lo, int64_t hi)
        {
            const int64_t blocks = (hi - lo + NB - 1) / NB;
            return lo + (blocks + 1) / 2 * NB;
        }

        int64_t num_blocks(int64_t n) { return (n + NB - 1) / NB; }

        Tensor block_storage(const Tensor &like, int64_t n)
        {
            return at::empty({like.size(0), num_blocks(n), NB, NB}, like.options().memory_format(at::MemoryFormat::Contiguous));
        }

        // Rows [lo, hi) of x <- t[lo:hi, lo:hi]^-1 x[lo:hi], with inv the
        // inverses of t's diagonal blocks (of t^T's if upper).
        void trsm(const Tensor &t, const Tensor &inv, const Tensor &x, int64_t lo, int64_t hi, bool lower)
        {
            if (hi - lo <= NB)
            {
                Tensor i = inv.select(1, lo / NB);
                Tensor xk = x.narrow(1, lo, hi - lo);
                xk.copy_(product(sub(lower ? i : i.transpose(1, 2), 0, hi - lo, 0, hi - lo), xk));
                return;
            }
            const int64_t mid = middle(lo, hi);
            Tensor x1 = x.narrow(1, lo, mid - lo), x2 = x.narrow(1, mid, hi - mid);
            if (lower)
            {
                trsm(t, inv, x, lo, mid, lower);
                x2.sub_(product(sub(t, mid, hi, lo, mid), x1));
                trsm(t, inv, x, mid, hi, lower);
            }
            else
            {
                trsm(t, inv, x, mid, hi, lower);
                x1.sub_(product(sub(t, lo, mid, mid, hi), x2));
                trsm(t, inv, x, lo, mid, lower);
            }
        }

        void cholesky_range(const Tensor &a, const Tensor &inv, const Tensor &info, int64_t lo, int64_t hi)
        {
            if (hi - lo <= NB)
            {
                potrf_block(a, lo, hi - lo, inv.select(1, lo / NB), info);
                return;
            }
            const int64_t mid = middle(lo, hi);
            cholesky_range(a, inv, info, lo, mid);
            trsm(a.conj(), inv.conj(), a.narrow(1, mid, hi - mid).transpose(1, 2), lo, mid, /*lower=*/true); // A21 L11^-H
            Tensor l21 = sub(a, mid, hi, lo, mid);
            sub(a, mid, hi, mid, hi).sub_(product(l21, l21.transpose(1, 2).conj()));
            cholesky_range(a, inv, info, mid, hi);
        }

        void lu_range(const Tensor &a, const Tensor &inv, const Tensor &pivots, const Tensor &info, bool pivot, int64_t lo, int64_t hi)
        {
            const int64_t m = a.size(1), n = a.size(2);
            if (hi - lo <= NB)
            {
                getrf_panel(a, lo, hi - lo, pivots, info, pivot);
                if (pivot)
                    swap_rows(a, pivots, lo, hi, false, lo, hi);
                if (hi < n)
                    invert_blocks(a, inv, lo / NB, 1, /*unit=*/true);
                return;
            }
            const int64_t mid = middle(lo, hi);
            lu_range(a, inv, pivots, info, pivot, lo, mid);
            trsm(a, inv, a.narrow(2, mid, hi - mid), lo, mid, /*lower=*/true);
            if (mid < m)
                sub(a, mid, m, mid, hi).sub_(product(sub(a, mid, m, lo, mid), sub(a, lo, mid, mid, hi)));
            lu_range(a, inv, pivots, info, pivot, mid, hi);
        }
    }

    int64_t max_lu_rows(bool complex) { return kPanelWorkgroup * (complex ? kMaxComplexPanelRows : kMaxPanelRows); }

    void cholesky_inplace(const Tensor &a, const Tensor &info)
    {
        info.zero_();
        cholesky_range(a, block_storage(a, a.size(1)), info, 0, a.size(1));
    }

    void lu_inplace(const Tensor &a, const Tensor &pivots, const Tensor &info, bool pivot)
    {
        info.zero_();
        const int64_t k = std::min(a.size(1), a.size(2));
        Tensor inv = block_storage(a, k);
        lu_range(a, inv, pivots, info, pivot, 0, k);
        if (a.size(2) > k)
            trsm(a, inv, a.narrow(2, k, a.size(2) - k), 0, k, /*lower=*/true);
    }

    void apply_pivots(const Tensor &x, const Tensor &pivots, bool reverse)
    {
        swap_rows(x, pivots, 0, pivots.size(1), reverse, x.size(2), x.size(2));
    }

    void solve_triangular_inplace(const Tensor &t, const Tensor &x, bool lower, bool unit)
    {
        const int64_t n = t.size(1);
        Tensor inv = block_storage(x, n);
        invert_blocks(lower ? t : t.transpose(1, 2), inv, 0, num_blocks(n), unit);
        trsm(t, inv, x, 0, n, lower);
    }

    // ------------------------------------------------------------------ QR
    namespace
    {
        constexpr int64_t QB = 16; // columns per QR panel
        constexpr int64_t kQrWorkgroup = 128, kMaxQrHeld = 112;

        // Reflectors of the panel w[:, k:, k:k+s]. As in the LU panel, every
        // invocation keeps its rows in private memory. One reduction per
        // column gives d = x^T [panel] for the part x of the column below the
        // diagonal: its norm and all products with the reflector.
        void geqrf_panel(const Tensor &w, int64_t k, int64_t s, const Tensor &tau)
        {
            const int64_t rows = w.size(1) - k;
            int64_t wg = 16;
            while (wg < kQrWorkgroup && wg < rows)
                wg *= 2;
            int64_t held = 1;
            while (held * wg < rows)
                held = held < 16 ? held * 2 : held + 16;
            TORCH_CHECK(held <= kMaxQrHeld, "torch_webgpu: matrix is too large for QR");
            run("qr_panel", {{w, "w", "f32", true}, {tau, "tau", "f32", true}}, {w.size(0), k, s, rows}, per_workgroup(w.size(0)),
                "const WG = " + std::to_string(wg) + "u;\nconst HELD = " + std::to_string(held) + "u;\n" + R"(
const QB = 16u;
const V = 4u;
var<workgroup> sums: array<vec4<f32>, WG * V>;
var<workgroup> dd: array<vec4<f32>, V>;
var<workgroup> pr: array<vec4<f32>, V>;
var<private> a: array<vec4<f32>, V * HELD>;
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x + wid.y * P.row;
    if (b >= P.x0) { return; }
    let k0 = P.x1;
    let s = P.x2;
    let rows = P.x3;
    for (var h = 0u; h < HELD; h++) {
        let i = lid + h * WG;
        if (i < rows) { for (var c = 0u; c < s; c++) { a[h * V + c / 4u][c % 4u] = w_ld(b, k0 + i, k0 + c); } }
    }
    for (var j = 0u; j < min(s, rows); j++) {
        var d: array<vec4<f32>, V>;
        // Explicitly: the NVIDIA driver kept the previous iteration's values.
        for (var c = 0u; c < V; c++) { d[c] = vec4<f32>(0.0); }
        for (var h = 0u; h < HELD; h++) {
            let i = lid + h * WG;
            if (i > j && i < rows) {
                let x = a[h * V + j / 4u][j % 4u];
                for (var c = 0u; c < V; c++) { d[c] += x * a[h * V + c]; }
            }
        }
        for (var c = 0u; c < V; c++) { sums[lid * V + c] = d[c]; }
        if (j % WG == lid) { for (var c = 0u; c < V; c++) { pr[c] = a[j / WG * V + c]; } }
        workgroupBarrier();
        // Groups of 4 invocations, one per vec4, then the groups.
        let g = lid / 4u * 4u;
        let q = lid % 4u;
        let part = sums[g * V + q] + sums[(g + 1u) * V + q] + sums[(g + 2u) * V + q] + sums[(g + 3u) * V + q];
        workgroupBarrier();
        sums[g * V + q] = part;
        workgroupBarrier();
        if (lid < V) {
            var t = vec4<f32>(0.0);
            for (var i = 0u; i < WG; i += 4u) { t += sums[i * V + lid]; }
            dd[lid] = t;
        }
        workgroupBarrier();
        let alpha = pr[j / 4u][j % 4u];
        let xx = dd[j / 4u][j % 4u];
        var beta = alpha;
        var t = 0.0;
        var inv = 0.0;
        if (xx > 0.0) {
            beta = sqrt(alpha * alpha + xx);
            if (alpha > 0.0) { beta = -beta; }
            t = (beta - alpha) / beta;
            inv = 1.0 / (alpha - beta);
        }
        var u: array<vec4<f32>, V>; // tau * v^T [columns right of j]
        for (var c = j / 4u; c < V; c++) {
            u[c] = select(vec4<f32>(0.0), t * (pr[c] + inv * dd[c]), vec4<u32>(c * 4u) + vec4<u32>(0u, 1u, 2u, 3u) > vec4<u32>(j));
        }
        for (var h = 0u; h < HELD; h++) {
            let i = lid + h * WG;
            if (i > j && i < rows) {
                let v = a[h * V + j / 4u][j % 4u] * inv;
                for (var c = j / 4u; c < V; c++) { a[h * V + c] -= v * u[c]; }
                a[h * V + j / 4u][j % 4u] = v;
            } else if (i == j) {
                for (var c = j / 4u; c < V; c++) { a[h * V + c] -= u[c]; }
                a[h * V + j / 4u][j % 4u] = beta;
            }
        }
        if (lid == 0u) { tau_st(b, k0 + j, 0u, t); }
        workgroupBarrier();
    }
    for (var h = 0u; h < HELD; h++) {
        let i = lid + h * WG;
        if (i < rows) { for (var c = 0u; c < s; c++) { w_st(b, k0 + i, k0 + c, a[h * V + c / 4u][c % 4u]); } }
    }
}
)",
                std::to_string(wg) + "x" + std::to_string(held));
        }

        // The unit lower trapezoidal reflectors [k, k+s) and the triangular
        // factor t of their product I - v t v^T.
        struct Reflectors
        {
            Tensor v, t;
        };
        Reflectors block_reflector(const Tensor &a, const Tensor &tau, int64_t k, int64_t s)
        {
            Reflectors r;
            r.v = sub(a, k, a.size(1), k, k + s).tril(-1);
            r.v.diagonal(0, 1, 2).fill_(1);
            r.t = product(r.v.transpose(1, 2), r.v);
            run("qr_block_factor", {{r.t, "g", "f32", true}, {tau, "tau", "f32", false}}, {a.size(0), k, s}, per_workgroup(a.size(0)), R"(
var<workgroup> t: array<f32, 256>;
var<workgroup> g: array<f32, 256>;
@compute @workgroup_size(16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) r: u32) {
    let b = wid.x + wid.y * P.row;
    if (b >= P.x0) { return; }
    let s = P.x2;
    if (r < s) { for (var c = 0u; c < s; c++) { g[r * 16u + c] = g_ld(b, r, c); } }
    workgroupBarrier();
    // Rows are independent given the earlier columns of the same row.
    if (r < s) {
        for (var j = r; j < s; j++) {
            let tj = tau_ld(b, P.x1 + j, 0u);
            var x = tj;
            if (j > r) {
                x = 0.0;
                for (var c = r; c < j; c++) { x -= t[r * 16u + c] * g[c * 16u + j]; }
                x *= tj;
            }
            t[r * 16u + j] = x;
        }
        for (var c = 0u; c < s; c++) { g_st(b, r, c, t[r * 16u + c]); }
    }
}
)");
            return r;
        }

        void apply_block(const Reflectors &r, const Tensor &c, bool transpose)
        {
            Tensor w = product(r.v.transpose(1, 2), c);
            c.sub_(product(r.v, product(transpose ? r.t.transpose(1, 2) : r.t, w)));
        }
    }

    int64_t max_qr_rows() { return kQrWorkgroup * kMaxQrHeld; }

    void qr_inplace(const Tensor &a, const Tensor &tau)
    {
        const int64_t m = a.size(1), n = a.size(2), k = std::min(m, n);
        for (int64_t j = 0; j < k; j += QB)
        {
            const int64_t s = std::min(QB, k - j);
            geqrf_panel(a, j, s, tau);
            if (j + s < n)
                apply_block(block_reflector(a, tau, j, s), sub(a, j, m, j + s, n), /*transpose=*/true);
        }
    }

    void apply_reflectors(const Tensor &a, const Tensor &tau, const Tensor &c, bool transpose, bool c_is_identity)
    {
        const int64_t m = a.size(1), k = tau.size(1), blocks = (k + QB - 1) / QB;
        for (int64_t i = 0; i < blocks; ++i)
        {
            const int64_t j = (transpose ? i : blocks - 1 - i) * QB;
            const int64_t first = c_is_identity ? std::min(j, c.size(2)) : 0;
            if (first < c.size(2))
                apply_block(block_reflector(a, tau, j, std::min(QB, k - j)), sub(c, j, m, first, c.size(2)), transpose);
        }
    }
}
