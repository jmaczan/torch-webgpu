// Eigenvalues of small symmetric matrices and singular values of small
// matrices, many at a time, by one-sided Jacobi rotations: pairs of columns
// are rotated until all are orthogonal. The columns of A V are then U times
// the singular values. For a symmetric A the rotations run on A + c I with c
// above the norm of A, whose left singular vectors are A's eigenvectors.
//
// Disjoint pairs are rotated at the same time (round-robin order). Tiny
// matrices take one invocation each, larger ones a workgroup.

#include <algorithm>
#include <string>

#include "core/context.h"
#include "kernels/factor.h"
#include "kernels/shader_kit.h"

namespace torch_webgpu::kernels
{
    using at::Tensor;

    namespace
    {
        constexpr int64_t kPrivateMax = 8; // columns of matrices computed by one invocation

        const char *kBody = R"(
const H = (N + 1u) / 2u;       // pairs of columns
const RM = (M + 3u) / 4u;      // vec4 per column of the matrix
const R = RM + (E + 3u) / 4u;  // and of the rows rotated along (V)
const ZERO = 1e-32;            // squared norm (the largest entry is 1)
var<SPACE> g: array<vec4<f32>, N * R>;
var<SPACE> part: array<vec2<f32>, H>;
var<SPACE> key: array<f32, N>;
var<SPACE> scale: f32;
var<SPACE> shift: f32;
var<SPACE> again: u32;

fn elem(c: u32, r: u32) -> f32 { return g[c * R + r / 4u][r % 4u]; }
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }

// Makes columns a and b orthogonal; false if they are already.
fn rotate(a: u32, b: u32) -> bool {
    var pp = 0.0;
    var qq = 0.0;
    var pq = 0.0;
    for (var i = 0u; i < RM; i++) {
        let p = g[a * R + i];
        let q = g[b * R + i];
        pp += dot(p, p);
        qq += dot(q, q);
        pq += dot(p, q);
    }
    if (pp < ZERO || qq < ZERO || abs(pq) <= TOL * sqrt(pp) * sqrt(qq)) { return false; }
    let z = (qq - pp) / (2.0 * pq);
    var t = 0.0;
    if (abs(z) > 1e10) { t = 0.5 / z; } else { t = 1.0 / (abs(z) + sqrt(1.0 + z * z)); if (z < 0.0) { t = -t; } }
    let s = t * inverseSqrt(1.0 + t * t);
    // cos - 1 = -s h: keeps the rotation orthogonal although sqrt is inexact.
    let h = t / (1.0 + sqrt(1.0 + t * t));
    for (var i = 0u; i < R; i++) {
        let p = g[a * R + i];
        let q = g[b * R + i];
        g[a * R + i] = p - s * (q + h * p);
        g[b * R + i] = q + s * (p - h * q);
    }
    return true;
}

MAIN
    let b = item;
    if (b >= P.x0) { return; }
    var most = 0.0;
    var bad = 0.0;
    for (var c = lid; c < N; c += LANES) {
        for (var r = 0u; r < M; r++) {
            var v = LOAD(b, r, c);
            if (!finite(v)) { bad = 1.0; v = 0.0; }
            most = max(most, abs(v));
            g[c * R + r / 4u][r % 4u] = v;
        }
    }
    part[lid] = vec2<f32>(most, bad);
    BARRIER
    if (lid == 0u) {
        for (var i = 1u; i < LANES; i++) { most = max(most, part[i].x); bad = max(bad, part[i].y); }
        scale = select(most, 1.0, most == 0.0);
        info_st(b, 0u, 0u, i32(bad));
    }
    BARRIER
    // (in two steps: the reciprocal of a large float is denormal)
    let pre = select(select(1.0, 1e19, scale < 1e-19), 1e-19, scale > 1e19);
    let post = 1.0 / (scale * pre);
    for (var c = lid; c < N; c += LANES) {
        for (var i = 0u; i < RM; i++) {
            // Entries past the last row are not loaded: zero them.
            let v = select(vec4<f32>(0.0), g[c * R + i] * pre * post, vec4<u32>(i * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(M));
            g[c * R + i] = v;
        }
        for (var i = RM; i < R; i++) { g[c * R + i] = select(vec4<f32>(0.0), vec4<f32>(1.0), vec4<u32>((i - RM) * 4u) + vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(c)); }
    }
    if (EIGH) {
        // The fourth root of the sum of squares of A^2, a bound of the norm
        // that is close to it.
        BARRIER
        var sum = 0.0;
        for (var c = lid; c < N; c += LANES) {
            for (var k = 0u; k < N; k++) {
                var d = 0.0;
                for (var i = 0u; i < RM; i++) { d += dot(g[c * R + i], g[k * R + i]); }
                sum += d * d;
            }
        }
        part[lid].x = sum;
        BARRIER
        if (lid == 0u) {
            for (var i = 1u; i < LANES; i++) { sum += part[i].x; }
            shift = select(1.25 * sqrt(sqrt(sum)), 1.0, sum == 0.0);
        }
        BARRIER
        for (var c = lid; c < N; c += LANES) { g[c * R + c / 4u][c % 4u] += shift; }
        BARRIER
    }
    for (var sweep = 0u; sweep < SWEEPS; sweep++) {
        var rotated = false;
        for (var round = 0u; round < 2u * H - 1u; round++) {
            BARRIER
            for (var p = lid; p < H; p += LANES) {
                let i = (round + p) % (2u * H - 1u);
                let j = select((round + 2u * H - 1u - p) % (2u * H - 1u), 2u * H - 1u, p == 0u);
                if (i < N && j < N) { if (rotate(min(i, j), max(i, j))) { rotated = true; } }
            }
        }
        part[lid].x = select(0.0, 1.0, rotated);
        BARRIER
        if (lid == 0u) {
            again = 0u;
            for (var i = 0u; i < LANES; i++) { if (part[i].x != 0.0) { again = 1u; } }
        }
        if (LOADED_AGAIN == 0u) { break; }
    }
    // Norms of the columns; with them, unit vectors.
    for (var c = lid; c < N; c += LANES) {
        var ss = 0.0;
        for (var i = 0u; i < RM; i++) { ss += dot(g[c * R + i], g[c * R + i]); }
        let norm = sqrt(ss);
        key[c] = norm;
        let inv = select(1.0 / norm, 0.0, ss < ZERO);
        for (var i = 0u; i < RM; i++) { g[c * R + i] *= inv; }
        if (EIGH) {
            // More exact than norm - shift.
            var q = 0.0;
            for (var r = 0u; r < N; r++) {
                var av = 0.0;
                for (var k = 0u; k < N; k++) { av += LOAD(b, r, k) * pre * post * elem(c, k); }
                q += av * elem(c, r);
            }
            key[c] = q;
        }
    }
    BARRIER
    if (!EIGH && VECTORS && lid == 0u) {
        // Columns of zeros: any unit vector orthogonal to the others. The
        // coordinate vector that they cover least is a good start.
        for (var c = 0u; c < N; c++) {
            if (key[c] * key[c] >= ZERO) { continue; }
            var row = 0u;
            var least = 2.0;
            for (var r = 0u; r < M; r++) {
                var covered = 0.0;
                for (var k = 0u; k < N; k++) { covered += elem(k, r) * elem(k, r); }
                if (covered < least) { least = covered; row = r; }
            }
            g[c * R + row / 4u][row % 4u] = 1.0;
            for (var twice = 0u; twice < 2u; twice++) {
                var ss = 0.0;
                for (var k = 0u; k <= N; k++) {
                    if (k == c) { continue; }
                    let o = select(k, c, k == N); // last: itself
                    var d = 0.0;
                    for (var i = 0u; i < RM; i++) { d += dot(g[o * R + i], g[c * R + i]); }
                    if (k == N) { ss = inverseSqrt(d); }
                    else { for (var i = 0u; i < RM; i++) { g[c * R + i] -= d * g[o * R + i]; } }
                }
                for (var i = 0u; i < RM; i++) { g[c * R + i] *= ss; }
            }
        }
    }
    BARRIER
    for (var c = lid; c < N; c += LANES) {
        var to = 0u; // place in the sorted order
        for (var k = 0u; k < N; k++) {
            if ((key[k] == key[c] && k < c) || (key[k] != key[c] && (key[k] < key[c]) == EIGH)) { to++; }
        }
        s_st(b, to, 0u, key[c] * scale);
        STORE
    }
}
)";

        void replace(std::string &s, const std::string &from, const std::string &to)
        {
            for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size()))
                s.replace(p, from.size(), to);
        }

        int64_t shared_bytes(int64_t m, int64_t n, int64_t extra)
        {
            return 16 * n * ((m + 3) / 4 + (extra + 3) / 4) + 8 * ((n + 1) / 2) + 4 * n + 16;
        }

        void run(const Tensor &a, bool eigh, const Tensor &s, const Tensor &u, const Tensor &v, const Tensor &info)
        {
            const int64_t B = a.size(0), M = a.size(1), N = a.size(2), E = v.defined() ? N : 0;
            const bool single = N <= kPrivateMax && M <= 2 * kPrivateMax, vectors = u.defined();
            std::string body = kBody, store;
            if (vectors)
                store += "for (var r = 0u; r < M; r++) { u_st(b, r, to, elem(c, r)); }\n";
            if (E)
                store += "for (var r = 0u; r < E; r++) { v_st(b, r, to, elem(c, 4u * RM + r)); }\n";
            replace(body, "STORE", store);
            replace(body, "LOADED_AGAIN", single ? "again" : "workgroupUniformLoad(&again)");
            replace(body, "LOAD(b, r, c)", eigh ? "a_ld(b, max(r, c), min(r, c))" : "a_ld(b, r, c)");
            replace(body, "LOAD(b, r, k)", eigh ? "a_ld(b, max(r, k), min(r, k))" : "a_ld(b, r, k)");
            replace(body, "BARRIER", single ? "" : "workgroupBarrier();");
            replace(body, "SPACE", single ? "private" : "workgroup");
            replace(body, "MAIN", single ? "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    let lid = 0u;\n    let item = id.x + id.y * P.row;"
                                         : "@compute @workgroup_size(LANES)\nfn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n    let item = id.x + id.y * P.row;");
            auto c = [](const char *name, int64_t v)
            { return std::string("const ") + name + " = " + std::to_string(v) + "u;\n"; };
            const std::string variant = std::to_string(M) + "x" + std::to_string(N) + "+" + std::to_string(E) + (vectors ? "v" : "") + (eigh ? "s" : "");
            body = c("N", N) + c("M", M) + c("E", E) + c("LANES", single ? 1 : (N + 1) / 2) + c("SWEEPS", 20) + "const EIGH = " + (eigh ? "true" : "false") +
                   ";\nconst VECTORS = " + (vectors ? "true" : "false") + ";\nconst TOL = 2.5e-7;\n" + body;
            std::vector<Operand> ops{{a, "a", "f32", false}, {s, "s", "f32", true}, {info, "info", "i32", true}};
            if (vectors)
                ops.push_back({u, "u", "f32", true});
            if (E)
                ops.push_back({v, "v", "f32", true});
            run_shader(eigh ? "jacobi_eigh" : "jacobi_svd", ops, {B}, single ? core::grid_1d(B, 64) : per_workgroup(B), body, variant);
        }
    }

    bool jacobi_fits(int64_t m, int64_t n, bool rotations)
    {
        return shared_bytes(m, n, rotations ? n : 0) <= int64_t(core::Context::get().limits().maxComputeWorkgroupStorageSize);
    }
    void jacobi_eigh(const Tensor &a, const Tensor &w, const Tensor &vectors, const Tensor &info) { run(a, true, w, vectors, Tensor(), info); }
    void jacobi_svd(const Tensor &a, const Tensor &s, const Tensor &u, const Tensor &v, const Tensor &info) { run(a, false, s, u, v, info); }
}
