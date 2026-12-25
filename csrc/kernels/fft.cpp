// FFT kernels.
//
// Lengths whose prime factors are <= 13 and that fit workgroup memory run as
// one dispatch: every workgroup loads a few rows, runs mixed-radix Stockham
// passes ping-ponging between two shared arrays, and stores them. Longer
// ones are split n = n1 * n2 (four-step algorithm: length-n1 FFTs, twiddles,
// length-n2 FFTs, transposed output), and lengths with larger prime factors
// become a power-of-two convolution (Bluestein). Twiddle factors come from
// tables computed in double precision on the host.

#include "kernels/fft.h"

#include <c10/util/Exception.h>

#include <algorithm>
#include <cmath>
#include <list>
#include <mutex>
#include <sstream>

#include "core/binding_set.h"
#include "core/context.h"
#include "core/kernel.h"
#include "kernels/wgsl.h"

namespace torch_webgpu::kernels
{
    using at::Tensor;

    namespace
    {
        constexpr double kPi = 3.14159265358979323846; // (M_PI is not standard C++)
        constexpr int kMaxBatchDims = 7;
        constexpr int64_t kMaxPrime = 13;

        // Radices for n (product = n), or empty if a prime factor is too big.
        std::vector<int> factorize(int64_t n)
        {
            std::vector<int> f;
            for (int p : {13, 11, 7, 5, 3})
                while (n % p == 0)
                    f.push_back(p), n /= p;
            int twos = 0;
            while (n % 2 == 0)
                ++twos, n /= 2;
            if (n != 1)
                return {};
            // 8s, with the remainder as 4 / 4x4 instead of 2 / 8x2.
            while (twos > 0)
            {
                const int k = twos == 4 || twos == 2 ? 2 : std::min(twos, 3);
                f.push_back(1 << k);
                twos -= k;
            }
            return f;
        }

        // Complex values per shared array (two arrays, 8 bytes per value).
        int64_t shared_capacity()
        {
            static const int64_t cap = std::min<int64_t>(core::Context::get().limits().maxComputeWorkgroupStorageSize / 16, 4096);
            return cap;
        }

        std::string f32_lit(double v)
        {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "(%.9e)", v);
            return buf;
        }

        // Emits an in-place DFT of the named values (natural order in and
        // out); `t` prefixes temporaries.
        void emit_butterfly(std::ostringstream &s, std::vector<std::string> v, bool forward, const std::string &t)
        {
            const int r = static_cast<int>(v.size());
            const double sg = forward ? -1.0 : 1.0;
            const std::string pad = "            ";
            if (r == 2)
            {
                s << pad << "let " << t << "a = " << v[0] << " + " << v[1] << "; " << v[1] << " = " << v[0] << " - " << v[1] << "; "
                  << v[0] << " = " << t << "a;\n";
                return;
            }
            // z * (sg * i)
            auto rot = [&](const std::string &z)
            { return forward ? "vec2<f32>(" + z + ".y, -" + z + ".x)" : "vec2<f32>(-" + z + ".y, " + z + ".x)"; };
            if (r % 2 == 0)
            {
                // Decimation in time: DFTs of the even and odd halves.
                std::vector<std::string> even, odd;
                for (int k = 0; k < r; ++k)
                    (k % 2 ? odd : even).push_back(v[k]);
                emit_butterfly(s, even, forward, t + "e");
                emit_butterfly(s, odd, forward, t + "o");
                for (int k = 0; k < r / 2; ++k)
                {
                    const std::string e = t + "p" + std::to_string(k), o = t + "q" + std::to_string(k);
                    s << pad << "let " << e << " = " << even[k] << "; let " << o << " = ";
                    if (k == 0)
                        s << odd[k];
                    else if (4 * k == r)
                        s << rot(odd[k]);
                    else
                        s << "cm(" << odd[k] << ", vec2<f32>(" << f32_lit(std::cos(2 * kPi * k / r)) << ", "
                          << f32_lit(sg * std::sin(2 * kPi * k / r)) << "))";
                    s << ";\n";
                }
                for (int k = 0; k < r / 2; ++k)
                {
                    const std::string i = std::to_string(k);
                    s << pad << v[k] << " = " << t << "p" << i << " + " << t << "q" << i << "; " << v[k + r / 2] << " = " << t << "p"
                      << i << " - " << t << "q" << i << ";\n";
                }
                return;
            }
            // Odd prime: pair the terms j and r - j.
            const int h = (r - 1) / 2;
            s << pad << "let " << t << "z = " << v[0] << ";\n";
            for (int j = 1; j <= h; ++j)
                s << pad << "let " << t << "a" << j << " = " << v[j] << " + " << v[r - j] << "; let " << t << "b" << j << " = " << v[j]
                  << " - " << v[r - j] << ";\n";
            s << pad << v[0] << " = " << t << "z";
            for (int j = 1; j <= h; ++j)
                s << " + " << t << "a" << j;
            s << ";\n";
            for (int k = 1; k <= h; ++k)
            {
                s << pad << "let " << t << "c" << k << " = " << t << "z";
                for (int j = 1; j <= h; ++j)
                    s << " + " << f32_lit(std::cos(2 * kPi * ((j * k) % r) / r)) << " * " << t << "a" << j;
                s << ";\n" << pad << "let " << t << "d" << k << " = ";
                for (int j = 1; j <= h; ++j)
                    s << (j > 1 ? " + " : "") << f32_lit(std::sin(2 * kPi * ((j * k) % r) / r)) << " * " << t << "b" << j;
                s << ";\n";
                const std::string c = t + "c" + std::to_string(k), d = t + "d" + std::to_string(k);
                s << pad << v[k] << " = " << c << " + " << rot(d) << "; " << v[r - k] << " = " << c << " - " << rot(d) << ";\n";
            }
        }

        // Small cache of host-computed complex tables on the device.
        Tensor cached_table(const std::string &key, const std::function<Tensor()> &make)
        {
            static std::mutex m;
            static auto *cache = new std::list<std::pair<std::string, Tensor>>(); // most recent first
            std::lock_guard<std::mutex> g(m);
            for (auto it = cache->begin(); it != cache->end(); ++it)
                if (it->first == key)
                {
                    cache->splice(cache->begin(), *cache, it);
                    return cache->front().second;
                }
            Tensor t = make();
            cache->emplace_front(key, t);
            if (cache->size() > 32)
                cache->pop_back();
            return t;
        }

        // exp(-2 pi i k / n), k < n.
        Tensor twiddle_table(int64_t n)
        {
            return cached_table("w" + std::to_string(n), [n]
                                {
                Tensor h = at::empty({n}, at::TensorOptions().dtype(at::kComplexFloat));
                auto *p = h.data_ptr<c10::complex<float>>();
                for (int64_t k = 0; k < n; ++k)
                {
                    const double a = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
                    p[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
                }
                return h.to(c10::Device(c10::DeviceType::PrivateUse1)); });
        }

        // One-dispatch FFT of length n over the last dimension. If `post` > 0,
        // output k of batch row j (the innermost batch index) is multiplied
        // by the length-`post` twiddle j * k (four-step algorithm).
        void run_direct(const Tensor &in, const Tensor &out, int64_t n, FftInput kind, bool forward, double scale, int64_t post)
        {
            // Batch dimensions (all but the last), dropping size 1.
            std::vector<int64_t> bs, is, os;
            for (int64_t d = 0; d + 1 < in.dim(); ++d)
                if (in.size(d) != 1 || (post && d + 2 == in.dim()))
                {
                    const bool merge = !bs.empty() && !(post && d + 2 == in.dim()) && is.back() == in.stride(d) * in.size(d) &&
                                       os.back() == out.stride(d) * out.size(d);
                    if (merge)
                    {
                        bs.back() *= in.size(d);
                        is.back() = in.stride(d);
                        os.back() = out.stride(d);
                    }
                    else
                    {
                        bs.push_back(in.size(d));
                        is.push_back(in.stride(d));
                        os.push_back(out.stride(d));
                    }
                }
            TORCH_CHECK(bs.size() <= kMaxBatchDims, "torch_webgpu: FFT with more than ", kMaxBatchDims, " batch dimensions");
            int64_t batch = 1;
            for (auto b : bs)
                batch *= b;
            // Split batches whose windows exceed the binding limit.
            if (!core::windows_fit({in, out}) && !(post && in.dim() <= 2))
            {
                for (int64_t d = 0; d + (post ? 2 : 1) < in.dim(); ++d)
                    if (in.size(d) > 1)
                    {
                        const int64_t h = in.size(d) / 2;
                        run_direct(in.narrow(d, 0, h), out.narrow(d, 0, h), n, kind, forward, scale, post);
                        run_direct(in.narrow(d, h, in.size(d) - h), out.narrow(d, h, in.size(d) - h), n, kind, forward, scale, post);
                        return;
                    }
            }

            const auto radices = factorize(n);
            const int64_t cap = shared_capacity();
            // Rows per workgroup: enough work for the invocations.
            const int64_t rows = std::max<int64_t>(1, std::min<int64_t>({cap / n, 512 / n, batch}));
            const int64_t total = rows * n;
            const auto &lim = core::Context::get().limits();
            const int64_t max_wg = std::min<int64_t>({256, lim.maxComputeInvocationsPerWorkgroup, lim.maxComputeWorkgroupSizeX});
            int64_t wg = 16;
            while (wg < max_wg && wg * 4 < total)
                wg *= 2;
            const bool real_out = out.scalar_type() == at::kFloat;
            const int nb = static_cast<int>(bs.size());

            // A single pass needs no twiddles (and must not bind unused buffers).
            const bool has_tw = radices.size() > 1;
            Tensor tw = has_tw ? twiddle_table(n) : Tensor(), ptw = post ? twiddle_table(post) : Tensor();
            core::BindingSet set;
            const int ri = set.add(in), ro = set.add(out, /*written=*/true), rt = has_tw ? set.add(tw) : -1, rp = post ? set.add(ptw) : -1;
            set.finalize();

            std::ostringstream key;
            key << "fft|" << n << '|' << rows << '|' << wg << '|' << int(kind) << forward << real_out << (post > 0) << '|' << nb << '|'
                << set.binding(ri) << set.binding(ro) << (has_tw ? set.binding(rt) : 9) << (post ? set.binding(rp) : 9);
            const auto &pipeline = core::get_pipeline(key.str(), [&]
                                                      {
                std::ostringstream s;
                auto var = [&](int reg) { return "b" + std::to_string(set.binding(reg)); };
                s << "struct Params { batch: u32, row: u32, post: u32, outs: u32, oi: u32, oo: u32, ot: u32, op: u32,\n"
                     "  ki: u32, ko: u32, scale: f32, _p: u32, bs: array<vec4<u32>, 2>, is: array<vec4<u32>, 2>, os: array<vec4<u32>, 2>, };\n";
                for (size_t b = 0; b < set.bindings().size(); ++b)
                    s << "@group(0) @binding(" << b << ") var<storage, " << (set.bindings()[b].written ? "read_write" : "read") << "> b"
                      << b << ": array<f32>;\n";
                s << "@group(0) @binding(" << set.bindings().size() << ") var<uniform> P: Params;\n"
                  << "var<workgroup> s0: array<vec2<f32>, " << total << ">;\n"
                  << "var<workgroup> s1: array<vec2<f32>, " << total << ">;\n"
                  << "fn cm(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }\n";
                if (has_tw)
                    s << "fn tw(k: u32) -> vec2<f32> { let i = 2u * (P.ot + k); return vec2<f32>(" << var(rt) << "[i], " << (forward ? "" : "-")
                  << var(rt) << "[i + 1u]); }\n";
                if (post)
                    s << "fn ptw(k: u32) -> vec2<f32> { let i = 2u * (P.op + k); return vec2<f32>(" << var(rp) << "[i], "
                      << (forward ? "" : "-") << var(rp) << "[i + 1u]); }\n";
                // (input offset, output offset) of a batch row.
                s << "fn row_offsets(row: u32) -> vec2<u32> {\n    var r = row;\n    var o = vec2<u32>(P.oi, P.oo);\n";
                for (int d = nb - 1; d >= 0; --d)
                {
                    const std::string c = "[" + std::to_string(d / 4) + "][" + std::to_string(d % 4) + "]";
                    s << "    { let i = r % P.bs" << c << "; r = r / P.bs" << c << "; o += vec2<u32>(i * P.is" << c << ", i * P.os" << c << "); }\n";
                }
                s << "    return o;\n}\n"
                  << "@compute @workgroup_size(" << wg << ")\n"
                  << "fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n"
                  << "    let first = (wid.x + wid.y * P.row) * " << rows << "u;\n"
                  << "    if (first >= P.batch) { return; }\n"
                  << "    for (var i = lid; i < " << total << "u; i += " << wg << "u) {\n"
                  << "        let row = first + i / " << n << "u;\n        let k = i % " << n << "u;\n"
                  << "        var v = vec2<f32>(0.0, 0.0);\n        if (row < P.batch) {\n            let base = row_offsets(row).x;\n";
                const std::string in_v = var(ri);
                if (kind == FftInput::Real)
                    s << "            v.x = " << in_v << "[base + k * P.ki];\n";
                else if (kind == FftInput::Complex)
                    s << "            let a = 2u * (base + k * P.ki);\n            v = vec2<f32>(" << in_v << "[a], " << in_v << "[a + 1u]);\n";
                else
                    s << "            let mirror = k > " << n / 2 << "u;\n            let a = 2u * (base + select(k, " << n
                      << "u - k, mirror) * P.ki);\n            v = vec2<f32>(" << in_v << "[a], " << in_v
                      << "[a + 1u]);\n            if (mirror) { v.y = -v.y; }\n";
                s << "        }\n        s0[i] = v;\n    }\n";
                int64_t ns = 1;
                int cur = 0;
                for (int r : radices)
                {
                    const int64_t q = n / r, stride = n / (ns * r);
                    const std::string a = "s" + std::to_string(cur), b = "s" + std::to_string(1 - cur);
                    s << "    workgroupBarrier();\n"
                      << "    for (var j = lid; j < " << rows * q << "u; j += " << wg << "u) {\n"
                      << "        let base = j / " << q << "u * " << n << "u;\n        let t = j % " << q << "u;\n"
                      << "        let k = t % " << ns << "u;\n        let o = base + (t - k) * " << r << "u + k;\n        {\n";
                    std::vector<std::string> v;
                    for (int m = 0; m < r; ++m)
                    {
                        v.push_back("v" + std::to_string(m));
                        const std::string ld = a + "[base + t + " + std::to_string(m * q) + "u]";
                        s << "            var v" << m << " = ";
                        if (m == 0 || ns == 1)
                            s << ld << ";\n";
                        else
                            s << "cm(" << ld << ", tw(k * " << m * stride << "u));\n";
                    }
                    emit_butterfly(s, v, forward, "t");
                    for (int m = 0; m < r; ++m)
                        s << "            " << b << "[o + " << m * ns << "u] = v" << m << ";\n";
                    s << "        }\n    }\n";
                    ns *= r;
                    cur = 1 - cur;
                }
                const std::string out_v = var(ro);
                s << "    workgroupBarrier();\n"
                  << "    for (var i = lid; i < " << total << "u; i += " << wg << "u) {\n"
                  << "        let row = first + i / " << n << "u;\n        let k = i % " << n << "u;\n"
                  << "        if (row >= P.batch || k >= P.outs) { continue; }\n"
                  << "        var v = s" << cur << "[i] * P.scale;\n";
                if (post)
                    s << "        v = cm(v, ptw((row % P.bs[" << (nb - 1) / 4 << "][" << (nb - 1) % 4 << "]) * k));\n";
                s << "        let at = row_offsets(row).y + k * P.ko;\n";
                if (real_out)
                    s << "        " << out_v << "[at] = v.x;\n";
                else
                    s << "        " << out_v << "[2u * at] = v.x;\n        " << out_v << "[2u * at + 1u] = v.y;\n";
                s << "    }\n}\n";
                return s.str(); },
                                                      "fft");

            const uint64_t groups = (batch + rows - 1) / rows;
            const uint64_t max_dim = lim.maxComputeWorkgroupsPerDimension;
            core::Grid grid;
            grid.x = static_cast<uint32_t>(std::min(groups, max_dim));
            grid.y = static_cast<uint32_t>((groups + grid.x - 1) / grid.x);
            TORCH_CHECK(grid.y <= max_dim, "torch_webgpu: FFT batch is too large");
            core::Params p;
            auto u = [&](int64_t v)
            {
                TORCH_CHECK(v >= 0 && v < (int64_t(1) << 31), "torch_webgpu: FFT operand is too large");
                p.u32(static_cast<uint32_t>(v));
            };
            u(batch), u(grid.x), u(post), u(out.size(-1));
            u(set.offset(ri)), u(set.offset(ro)), u(has_tw ? set.offset(rt) : 0), u(post ? set.offset(rp) : 0);
            u(in.stride(-1)), u(out.stride(-1)), p.f32(static_cast<float>(scale)), u(0);
            for (const auto *v : {&bs, &is, &os})
                for (size_t d = 0; d < 8; ++d)
                    u(d < v->size() ? (*v)[d] : (v == &bs ? 1 : 0));
            core::launch(pipeline, set.buffers(), p.data(), p.size(), grid);
        }

        bool fits_direct(int64_t n) { return n <= shared_capacity() && (n == 1 || !factorize(n).empty()); }

        // n = n1 * n2 with n1 the largest factor that fits one dispatch and
        // is at least about sqrt(n) balanced; 0 if n has a large prime.
        int64_t split(int64_t n)
        {
            const auto f = factorize(n);
            if (f.empty())
                return 0;
            const int64_t cap = shared_capacity();
            int64_t best = 0;
            const double root = std::sqrt(static_cast<double>(n));
            // Divisors of a smooth number are plenty; closest to sqrt(n) wins.
            for (int64_t d = std::min<int64_t>(cap, n / 2); d >= 2; --d)
                if (n % d == 0 && (best == 0 || std::abs(std::log(d / root)) < std::abs(std::log(best / root))))
                    best = d;
            return best;
        }

        Tensor as_complex(const Tensor &in, int64_t n, FftInput kind)
        {
            if (kind == FftInput::Complex)
                return in;
            if (kind == FftInput::Real)
                return in.to(at::kComplexFloat);
            // Append conj(x[n - k]) for k > n / 2.
            const int64_t tail = n - (n / 2 + 1);
            Tensor head = in.narrow(-1, 0, n / 2 + 1);
            if (tail == 0)
                return head;
            return at::cat({head, in.narrow(-1, 1, tail).flip({-1}).conj_physical()}, -1);
        }

        void store(const Tensor &out, const Tensor &res)
        {
            Tensor r = res.narrow(-1, 0, out.size(-1));
            out.copy_(out.is_complex() ? r : at::view_as_real(r).select(-1, 0));
        }

        void run_last(const Tensor &in, const Tensor &out, int64_t n, FftInput kind, bool forward, double scale);

        // Chirp-z: X_k = c_k * ((x c) conv conj(c))_k with c_k = exp(-+ pi i k^2 / n).
        void run_bluestein(const Tensor &in, const Tensor &out, int64_t n, FftInput kind, bool forward, double scale)
        {
            int64_t m = 1;
            while (m < 2 * n - 1)
                m *= 2;
            const std::string id = std::to_string(n) + (forward ? "f" : "b");
            Tensor chirp = cached_table("c" + id, [&]
                                        {
                Tensor h = at::empty({n}, at::TensorOptions().dtype(at::kComplexFloat));
                auto *p = h.data_ptr<c10::complex<float>>();
                for (int64_t k = 0; k < n; ++k)
                {
                    const double a = (forward ? -kPi : kPi) * static_cast<double>((k * k) % (2 * n)) / static_cast<double>(n);
                    p[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
                }
                return h.to(in.device()); });
            Tensor filter = cached_table("f" + id, [&]
                                         {
                Tensor h = at::zeros({m}, at::TensorOptions().dtype(at::kComplexFloat));
                auto *p = h.data_ptr<c10::complex<float>>();
                for (int64_t k = 0; k < n; ++k)
                {
                    const double a = (forward ? kPi : -kPi) * static_cast<double>((k * k) % (2 * n)) / static_cast<double>(n);
                    p[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
                    if (k)
                        p[m - k] = p[k];
                }
                // The transform of the filter, in host precision.
                Tensor f = at::fft_fft(h.to(at::kComplexDouble)).to(at::kComplexFloat);
                return f.to(in.device()); });
            auto shape = in.sizes().vec();
            shape.back() = m;
            Tensor a = at::zeros(shape, in.options().dtype(at::kComplexFloat).memory_format(at::MemoryFormat::Contiguous));
            Tensor head = a.narrow(-1, 0, n);
            at::mul_out(head, as_complex(in, n, kind), chirp);
            run_last(a, a, m, FftInput::Complex, true, 1.0);
            a.mul_(filter);
            run_last(a, a, m, FftInput::Complex, false, scale / static_cast<double>(m));
            store(out, a.narrow(-1, 0, n) * chirp);
        }

        // FFT over the last dimension.
        void run_last(const Tensor &in, const Tensor &out, int64_t n, FftInput kind, bool forward, double scale)
        {
            if (fits_direct(n))
            {
                run_direct(in, out, n, kind, forward, scale, 0);
                return;
            }
            const int64_t n1 = split(n);
            if (n1 == 0)
            {
                run_bluestein(in, out, n, kind, forward, scale);
                return;
            }
            // x[j1 * n2 + j2] -> X[k1 + n1 * k2]
            const int64_t n2 = n / n1;
            Tensor x = as_complex(in, n, kind);
            auto shape = x.sizes().vec();
            shape.back() = n2;
            shape.push_back(n1);
            Tensor t = at::empty(shape, x.options().memory_format(at::MemoryFormat::Contiguous)); // [.., j2, k1]
            run_direct(x.unflatten(-1, {n1, n2}).transpose(-1, -2), t, n1, FftInput::Complex, forward, 1.0, n);
            const bool whole = out.is_complex() && out.size(-1) == n && !out.is_alias_of(in);
            Tensor r = whole ? out : at::empty(x.sizes(), x.options().memory_format(at::MemoryFormat::Contiguous));
            run_last(t.transpose(-1, -2), r.unflatten(-1, {n2, n1}).transpose(-1, -2), n2, FftInput::Complex, forward, scale);
            if (!whole)
                store(out, r);
        }
    }

    void run_fft(const Tensor &in, const Tensor &out, int64_t dim, int64_t n, FftInput kind, bool forward, double scale)
    {
        if (out.numel() == 0)
            return;
        run_last(in.movedim(dim, -1), out.movedim(dim, -1), n, kind, forward, scale);
    }
}
