// Fused optimizers (_fused_adam_, _fused_adamw_, _fused_sgd_,
// _fused_adagrad_) and gradient scaling (_amp_*): one dispatch per parameter
// updating it together with its optimizer state.
//
// All tensors of a parameter are walked in memory order. Each invocation
// owns one 32-bit word of every tensor (one f32 or two f16 / bf16 elements),
// so half types need no atomics.

#include <ATen/ATen.h>
#include <torch/library.h>

#include <cmath>
#include <sstream>

#include "core/binding_set.h"
#include "core/kernel.h"
#include "kernels/math.h"
#include "ops/common.h"

namespace torch_webgpu::ops
{
    using at::Scalar;
    using at::Tensor;
    using at::TensorList;

    namespace
    {
        constexpr uint32_t kWorkgroup = 64;

        bool is_half_type(at::ScalarType t) { return t == at::kHalf || t == at::kBFloat16; }
        bool optim_dtype_ok(at::ScalarType t) { return t == at::kFloat || is_half_type(t); }

        // An elementwise in-place update of `arrays` (same dtype and element
        // count, flat and contiguous) reading 0-dim float `scalars`.
        // `body` works on `a0, a1, ...` (var f32) and `c0, c1, ...` (f32
        // scalars) with float parameters `f0, f1, ...`; writes happen after it.
        struct Update
        {
            std::string name;
            std::string setup; // module-level per-invocation constants, run once
            std::string body;
            std::string skip; // bool expression over c*: leave everything untouched
            std::vector<bool> written;
            std::vector<float> floats;
        };

        void run_update_flat(const Update &u, const std::vector<Tensor> &arrays, const std::vector<Tensor> &scalars)
        {
            const int64_t n = arrays[0].numel();
            const auto dtype = arrays[0].scalar_type();
            const int64_t lanes = is_half_type(dtype) ? 2 : 1;
            core::BindingSet bs;
            std::vector<int> ra, rs;
            for (size_t k = 0; k < arrays.size(); ++k)
                ra.push_back(bs.add(arrays[k], u.written[k]));
            for (const auto &s : scalars)
                rs.push_back(bs.add(s));
            if (!bs.fits() || n > (int64_t(1) << 31))
            {
                TORCH_CHECK(n > 1024, "torch_webgpu: optimizer state exceeds the device's binding limits");
                const int64_t h = n / 2 / 256 * 256;
                std::vector<Tensor> lo, hi;
                for (const auto &t : arrays)
                {
                    lo.push_back(t.narrow(0, 0, h));
                    hi.push_back(t.narrow(0, h, n - h));
                }
                run_update_flat(u, lo, scalars);
                run_update_flat(u, hi, scalars);
                return;
            }
            bs.finalize();

            std::string key = "optim|" + u.name + "|" + c10::toString(dtype);
            for (int r : ra)
                key += "," + std::to_string(bs.binding(r));
            key += "|";
            for (int r : rs)
                key += "," + std::to_string(bs.binding(r));
            const size_t noff = arrays.size() + scalars.size();
            const auto &pipeline = core::get_pipeline(key, [&]
                                                      {
                std::ostringstream o;
                o << wgsl::prelude() << kernels::math_wgsl();
                o << "struct Params { n: u32, row: u32, _p0: u32, _p1: u32, off: array<vec4<u32>, " << (noff + 3) / 4
                  << ">, f: array<vec4<f32>, " << std::max<size_t>(1, (u.floats.size() + 3) / 4) << ">, };\n";
                for (size_t b = 0; b < bs.bindings().size(); ++b)
                    o << "@group(0) @binding(" << b << ") var<storage, " << (bs.bindings()[b].written ? "read_write" : "read")
                      << "> b" << b << ": array<u32>;\n";
                o << "@group(0) @binding(" << bs.bindings().size() << ") var<uniform> P: Params;\n";
                auto off = [](size_t k) { return "P.off[" + std::to_string(k / 4) + "][" + std::to_string(k % 4) + "]"; };
                o << "@compute @workgroup_size(" << kWorkgroup << ")\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
                  << "    let i = gid.x + gid.y * P.row;\n    if (i * " << lanes << "u >= P.n) { return; }\n";
                for (size_t k = 0; k < scalars.size(); ++k)
                    o << "    let c" << k << " = bitcast<f32>(b" << bs.binding(rs[k]) << "[" << off(arrays.size() + k) << "]);\n";
                for (size_t k = 0; k < u.floats.size(); ++k)
                    o << "    let f" << k << " = P.f[" << k / 4 << "][" << k % 4 << "];\n";
                if (!u.skip.empty())
                    o << "    if (" << u.skip << ") { return; }\n";
                o << u.setup;
                for (size_t k = 0; k < arrays.size(); ++k)
                    o << "    let at" << k << " = " << off(k) << (lanes == 2 ? " / 2u" : "") << " + i;\n    var w" << k << " = b"
                      << bs.binding(ra[k]) << "[at" << k << "];\n";
                for (int64_t l = 0; l < lanes; ++l)
                {
                    o << "    " << (l ? "if (i * 2u + 1u < P.n) " : "") << "{\n";
                    const std::string sh = std::to_string(16 * l) + "u";
                    for (size_t k = 0; k < arrays.size(); ++k)
                    {
                        o << "        var a" << k << " = ";
                        if (dtype == at::kFloat)
                            o << "bitcast<f32>(w" << k << ");\n";
                        else if (dtype == at::kHalf)
                            o << "unpack2x16float(w" << k << ")[" << l << "];\n";
                        else
                            o << "bitcast<f32>(((w" << k << " >> " << sh << ") & 0xffffu) << 16u);\n";
                    }
                    o << u.body;
                    for (size_t k = 0; k < arrays.size(); ++k)
                    {
                        if (!u.written[k])
                            continue;
                        if (dtype == at::kFloat)
                            o << "        w" << k << " = bitcast<u32>(a" << k << ");\n";
                        else
                            o << "        w" << k << " = (w" << k << " & " << (l ? "0x0000ffffu" : "0xffff0000u") << ") | (("
                              << (dtype == at::kHalf ? "f32_to_f16_bits" : "f32_to_bf16_bits") << "(a" << k
                              << ") & 0xffffu) << " << sh << ");\n";
                    }
                    o << "    }\n";
                }
                for (size_t k = 0; k < arrays.size(); ++k)
                    if (u.written[k])
                        o << "    b" << bs.binding(ra[k]) << "[at" << k << "] = w" << k << ";\n";
                o << "}\n";
                return o.str(); },
                                                      u.name.c_str());
            const auto grid = core::grid_1d((n + lanes - 1) / lanes, kWorkgroup);
            core::Params p;
            p.u32(static_cast<uint32_t>(n)).u32(grid.row_stride).align16();
            for (int r : ra)
                p.u32(bs.offset(r));
            for (int r : rs)
                p.u32(bs.offset(r));
            p.align16();
            for (float f : u.floats)
                p.f32(f);
            if (u.floats.empty())
                p.f32(0);
            p.align16();
            core::launch(pipeline, bs.buffers(), p.data(), p.size(), grid);
        }

        // Handles any layout: tensors that share the first one's dense layout
        // are updated in place, others through contiguous temporaries.
        void run_update(const Update &u, const std::vector<Tensor> &arrays, const std::vector<Tensor> &scalars)
        {
            const Tensor &ref = arrays[0];
            if (ref.numel() == 0)
                return;
            auto word_aligned = [](const Tensor &t)
            { return !is_half_type(t.scalar_type()) || t.storage_offset() % 2 == 0; };
            bool direct = ref.is_non_overlapping_and_dense();
            for (const auto &t : arrays)
                direct = direct && t.strides() == ref.strides() && word_aligned(t);
            std::vector<Tensor> flat;
            for (const auto &t : arrays)
            {
                Tensor c = direct ? t : at::empty(t.sizes(), t.options().memory_format(at::MemoryFormat::Contiguous)).copy_(t);
                flat.push_back(c.as_strided({t.numel()}, {1}, c.storage_offset()));
            }
            run_update_flat(u, flat, scalars);
            if (!direct)
                for (size_t k = 0; k < arrays.size(); ++k)
                    if (u.written[k])
                        arrays[k].copy_(flat[k].view(arrays[k].sizes()));
        }

        // Every list is empty or parallel to `params`, on the webgpu device
        // with the parameter's dtype and shape.
        void check_lists(const char *op, TensorList params, std::initializer_list<TensorList> lists)
        {
            for (const auto &l : lists)
            {
                TORCH_CHECK(l.size() == params.size(), op, ": expected ", params.size(), " tensors per list, got ", l.size());
                for (size_t i = 0; i < params.size(); ++i)
                {
                    TORCH_CHECK(is_webgpu(params[i]) && is_webgpu(l[i]), op, ": all tensors must be on the webgpu device");
                    TORCH_CHECK(l[i].sizes() == params[i].sizes() && l[i].scalar_type() == params[i].scalar_type(), op,
                                ": parameters, gradients and states must have the same dtype and size");
                }
            }
            for (const auto &p : params)
                TORCH_CHECK(optim_dtype_ok(p.scalar_type()), op, " supports float32, float16 and bfloat16 parameters on webgpu, got ",
                            p.scalar_type());
        }

        Tensor device_scalar(const Tensor &t, const Tensor &like)
        {
            return t.to(like.device(), at::kFloat);
        }

        // Appends the optional GradScaler inputs and returns the statements
        // unscaling the gradient a1.
        std::string add_grad_scaler(Update &u, std::vector<Tensor> &scalars, const std::optional<Tensor> &grad_scale,
                                    const std::optional<Tensor> &found_inf, const Tensor &like)
        {
            std::string unscale;
            if (grad_scale.has_value() && grad_scale->defined())
            {
                unscale = "        a1 = a1 / c" + std::to_string(scalars.size()) + ";\n";
                scalars.push_back(device_scalar(*grad_scale, like));
                u.name += "_scaled";
                u.written[1] = true; // like CUDA, .grad holds the unscaled gradient afterwards
            }
            if (found_inf.has_value() && found_inf->defined())
            {
                u.skip = "c" + std::to_string(scalars.size()) + " == 1.0";
                scalars.push_back(device_scalar(*found_inf, like));
                u.name += "_inf";
            }
            return unscale;
        }

        void adam_impl(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs,
                       TensorList max_exp_avg_sqs, TensorList steps, double lr, double beta1, double beta2, double wd,
                       double eps, bool amsgrad, bool maximize, const std::optional<Tensor> &grad_scale,
                       const std::optional<Tensor> &found_inf, bool decoupled)
        {
            if (params.empty())
                return;
            check_lists("_fused_adam_", params, {grads, exp_avgs, exp_avg_sqs});
            if (amsgrad)
                check_lists("_fused_adam_", params, {max_exp_avg_sqs});
            TORCH_CHECK(steps.size() == params.size(), "_fused_adam_: expected one step tensor per parameter");
            Update u;
            u.name = std::string("fused_adam") + (decoupled ? "w" : "") + (amsgrad ? "_amsgrad" : "") +
                     (maximize ? "_max" : "") + (wd != 0 ? "_wd" : "") + (beta1 == 0 ? "_b10" : "") + (beta2 == 0 ? "_b20" : "") +
                     (1.0 - beta1 < 0.5 ? "" : "_l");
            u.written = {true, false, true, true};
            if (amsgrad)
                u.written.push_back(true);
            std::vector<Tensor> common;
            common.push_back(Tensor()); // step
            const std::string unscale = add_grad_scaler(u, common, grad_scale, found_inf, params[0]);
            // 1 - beta^step through expm1: exact for small steps, where
            // beta^step is within a few f32 ulps of 1.
            u.floats = {static_cast<float>(lr),
                        static_cast<float>(1.0 - beta1),
                        static_cast<float>(1.0 - beta2),
                        static_cast<float>(eps),
                        static_cast<float>(decoupled ? lr * wd : wd),
                        static_cast<float>(beta1 > 0 ? std::log(beta1) : 0),
                        static_cast<float>(beta2 > 0 ? std::log(beta2) : 0),
                        static_cast<float>(beta2)};
            u.setup = std::string("    let bc1 = ") + (beta1 == 0 ? "1.0" : "-expm1_f(c0 * f5)") + ";\n" +
                      "    let step_size = f0 / bc1;\n" +
                      "    let bc2_sqrt = " + (beta2 == 0 ? "1.0" : "sqrt(-expm1_f(c0 * f6))") + ";\n";
            u.body = unscale + (maximize ? "        var g = -a1;\n" : "        var g = a1;\n");
            if (wd != 0)
                u.body += decoupled ? "        a0 = a0 - f4 * a0;\n" : "        g = g + f4 * a0;\n";
            // As at::lerp: the form that is exact near the end it starts from.
            u.body += 1.0 - beta1 < 0.5 ? "        a2 = a2 + (g - a2) * f1;\n" : "        a2 = g - (g - a2) * (1.0 - f1);\n";
            u.body += "        a3 = a3 * f7 + g * g * f2;\n";
            if (amsgrad)
                u.body += "        a4 = max_nan(a4, a3);\n";
            u.body += std::string("        a0 = a0 - step_size * a2 / (sqrt(") + (amsgrad ? "a4" : "a3") + ") / bc2_sqrt + f3);\n";
            for (size_t i = 0; i < params.size(); ++i)
            {
                std::vector<Tensor> arrays{params[i], grads[i], exp_avgs[i], exp_avg_sqs[i]};
                if (amsgrad)
                    arrays.push_back(max_exp_avg_sqs[i]);
                common[0] = device_scalar(steps[i], params[i]);
                run_update(u, arrays, common);
            }
        }

#define ADAM_PARAMS(LR)                                                                                                 \
    TensorList self, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, TensorList max_exp_avg_sqs,         \
        TensorList state_steps, LR lr, double beta1, double beta2, double weight_decay, double eps, bool amsgrad,       \
        bool maximize, const std::optional<Tensor> &grad_scale, const std::optional<Tensor> &found_inf
#define ADAM_ARGS(LR, DECOUPLED)                                                                                        \
    self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, LR, beta1, beta2, weight_decay, eps, amsgrad,     \
        maximize, grad_scale, found_inf, DECOUPLED

        void fused_adam(ADAM_PARAMS(double)) { adam_impl(ADAM_ARGS(lr, false)); }
        void fused_adam_tensor_lr(ADAM_PARAMS(const Tensor &)) { adam_impl(ADAM_ARGS(lr.item<double>(), false)); }
        void fused_adamw(ADAM_PARAMS(double)) { adam_impl(ADAM_ARGS(lr, true)); }
        void fused_adamw_tensor_lr(ADAM_PARAMS(const Tensor &)) { adam_impl(ADAM_ARGS(lr.item<double>(), true)); }

        void fused_sgd(TensorList params, TensorList grads, TensorList bufs, double wd, double momentum, double lr,
                       double dampening, bool nesterov, bool maximize, bool is_first_step,
                       const std::optional<Tensor> &grad_scale, const std::optional<Tensor> &found_inf)
        {
            if (params.empty())
                return;
            check_lists("_fused_sgd_", params, {grads});
            const bool mom = momentum != 0;
            if (mom)
                check_lists("_fused_sgd_", params, {bufs});
            Update u;
            u.name = std::string("fused_sgd") + (mom ? is_first_step ? "_first" : "_mom" : "") + (nesterov ? "_nesterov" : "") +
                     (maximize ? "_max" : "") + (wd != 0 ? "_wd" : "");
            u.written = {true, false};
            if (mom)
                u.written.push_back(true);
            std::vector<Tensor> common;
            const std::string unscale = add_grad_scaler(u, common, grad_scale, found_inf, params[0]);
            u.floats = {static_cast<float>(lr), static_cast<float>(wd), static_cast<float>(momentum),
                        static_cast<float>(1.0 - dampening)};
            u.body = unscale + (maximize ? "        var g = -a1;\n" : "        var g = a1;\n");
            if (wd != 0)
                u.body += "        g = g + f1 * a0;\n";
            if (mom)
            {
                u.body += is_first_step ? "        a2 = g;\n" : "        a2 = f2 * a2 + f3 * g;\n";
                u.body += nesterov ? "        g = g + f2 * a2;\n" : "        g = a2;\n";
            }
            u.body += "        a0 = a0 - f0 * g;\n";
            for (size_t i = 0; i < params.size(); ++i)
            {
                std::vector<Tensor> arrays{params[i], grads[i]};
                if (mom)
                    arrays.push_back(bufs[i]);
                run_update(u, arrays, common);
            }
        }
        void fused_sgd_tensor_lr(TensorList params, TensorList grads, TensorList bufs, double wd, double momentum,
                                 const Tensor &lr, double dampening, bool nesterov, bool maximize, bool is_first_step,
                                 const std::optional<Tensor> &grad_scale, const std::optional<Tensor> &found_inf)
        {
            fused_sgd(params, grads, bufs, wd, momentum, lr.item<double>(), dampening, nesterov, maximize, is_first_step,
                      grad_scale, found_inf);
        }

        void fused_adagrad(TensorList params, TensorList grads, TensorList sums, TensorList steps, double lr, double lr_decay,
                           double wd, double eps, bool maximize, const std::optional<Tensor> &grad_scale,
                           const std::optional<Tensor> &found_inf)
        {
            if (params.empty())
                return;
            check_lists("_fused_adagrad_", params, {grads, sums});
            TORCH_CHECK(steps.size() == params.size(), "_fused_adagrad_: expected one step tensor per parameter");
            Update u;
            u.name = std::string("fused_adagrad") + (maximize ? "_max" : "") + (wd != 0 ? "_wd" : "");
            u.written = {true, false, true};
            std::vector<Tensor> common;
            common.push_back(Tensor()); // step
            const std::string unscale = add_grad_scaler(u, common, grad_scale, found_inf, params[0]);
            u.floats = {static_cast<float>(lr), static_cast<float>(lr_decay), static_cast<float>(wd), static_cast<float>(eps)};
            u.setup = "    let clr = f0 / (1.0 + (c0 - 1.0) * f1);\n";
            u.body = unscale + (maximize ? "        var g = -a1;\n" : "        var g = a1;\n");
            if (wd != 0)
                u.body += "        g = g + f2 * a0;\n";
            u.body += "        a2 = a2 + g * g;\n"
                      "        a0 = a0 - clr * g / (sqrt(a2) + f3);\n";
            for (size_t i = 0; i < params.size(); ++i)
            {
                common[0] = device_scalar(steps[i], params[i]);
                run_update(u, {params[i], grads[i], sums[i]}, common);
            }
        }
        void fused_adagrad_tensor_lr(TensorList params, TensorList grads, TensorList sums, TensorList steps, const Tensor &lr,
                                     double lr_decay, double wd, double eps, bool maximize,
                                     const std::optional<Tensor> &grad_scale, const std::optional<Tensor> &found_inf)
        {
            fused_adagrad(params, grads, sums, steps, lr.item<double>(), lr_decay, wd, eps, maximize, grad_scale, found_inf);
        }

        // ------------------------------------------------- GradScaler

        // grads *= inv_scale; found_inf = 1 if any gradient was not finite.
        void amp_unscale_flat(const Tensor &g, const Tensor &found_inf, const Tensor &inv_scale)
        {
            const int64_t n = g.numel();
            if (!core::windows_fit({g}) || n > (int64_t(1) << 31))
            {
                const int64_t h = n / 2 / 256 * 256;
                TORCH_CHECK(h > 0, "torch_webgpu: gradient exceeds the device's binding limits");
                amp_unscale_flat(g.narrow(0, 0, h), found_inf, inv_scale);
                amp_unscale_flat(g.narrow(0, h, n - h), found_inf, inv_scale);
                return;
            }
            const auto dtype = g.scalar_type();
            const uint32_t lanes = is_half_type(dtype) ? 2 : 1;
            const auto &pipeline = core::get_pipeline(std::string("amp_unscale|") + c10::toString(dtype), [&]
                                                      {
                std::ostringstream o;
                o << wgsl::prelude() << R"(
struct Params { n: u32, row: u32, og: u32, oi: u32, fo: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<storage, read_write> g: array<u32>;
@group(0) @binding(1) var<storage, read_write> found: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> inv: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * P.row;
)" << "    if (i * " << lanes << "u >= P.n) { return; }\n    let s = bitcast<f32>(inv[P.oi]);\n    let at = P.og / " << lanes
                  << "u + i;\n    let w = g[at];\n";
                // Finiteness is tested on the loaded bits: tests on computed
                // floats may be folded by the driver.
                if (dtype == at::kFloat)
                    o << "    let bad = (w & 0x7f800000u) == 0x7f800000u;\n    g[at] = bitcast<u32>(bitcast<f32>(w) * s);\n";
                else
                {
                    const bool half = dtype == at::kHalf;
                    const std::string m = half ? "0x7c00u" : "0x7f80u", pack = half ? "f32_to_f16_bits" : "f32_to_bf16_bits";
                    o << "    let two = i * 2u + 1u < P.n;\n    let lo = w & 0xffffu;\n    let hi = w >> 16u;\n"
                      << "    let bad = (lo & " << m << ") == " << m << " || (two && (hi & " << m << ") == " << m << ");\n";
                    if (half)
                        o << "    let v = unpack2x16float(w);\n";
                    else
                        o << "    let v = vec2<f32>(bitcast<f32>(lo << 16u), bitcast<f32>(hi << 16u));\n";
                    o << "    let nlo = " << pack << "(v.x * s) & 0xffffu;\n    let nhi = select(hi, " << pack
                      << "(v.y * s) & 0xffffu, two);\n    g[at] = nlo | (nhi << 16u);\n";
                }
                o << "    if (bad) { atomicStore(&found[P.fo], 0x3f800000u); }\n}\n";
                return o.str(); },
                                                      "amp_unscale");
            const auto wg = core::window_of(g), wf = core::window_of(found_inf), wi = core::window_of(inv_scale);
            const auto grid = core::grid_1d((n + lanes - 1) / lanes, 64);
            const uint32_t params[8] = {static_cast<uint32_t>(n), grid.row_stride, wg.offset, wi.offset, wf.offset, 0, 0, 0};
            core::launch(pipeline, {wg.binding, wf.binding, wi.binding}, params, sizeof(params), grid);
        }

        void amp_unscale(TensorList grads, Tensor &found_inf, const Tensor &inv_scale)
        {
            TORCH_CHECK(found_inf.numel() == 1 && found_inf.scalar_type() == at::kFloat, "found_inf must be a 1-element float tensor.");
            TORCH_CHECK(inv_scale.numel() == 1 && inv_scale.scalar_type() == at::kFloat, "inv_scale must be a 1-element float tensor.");
            // Own buffers: the shader binds each tensor separately.
            Tensor inv = inv_scale.to(found_inf.device());
            if (inv.is_alias_of(found_inf))
                inv = inv.clone();
            for (const Tensor &g : grads)
            {
                if (g.numel() == 0)
                    continue;
                TORCH_CHECK(is_webgpu(g) && g.is_floating_point(), "one of the scaled gradients is not a floating point webgpu tensor");
                const bool direct = optim_dtype_ok(g.scalar_type()) && g.is_non_overlapping_and_dense() &&
                                    (g.scalar_type() == at::kFloat || g.storage_offset() % 2 == 0) && !g.is_alias_of(found_inf) &&
                                    !g.is_alias_of(inv);
                if (direct)
                {
                    amp_unscale_flat(g.as_strided({g.numel()}, {1}, g.storage_offset()), found_inf, inv);
                    continue;
                }
                Tensor bad = at::isfinite(g).logical_not().any().to(at::kFloat).view(found_inf.sizes());
                found_inf.copy_(at::maximum(found_inf, bad));
                g.mul_(inv.to(g.scalar_type()));
            }
        }

        Tensor &amp_update_scale(Tensor &scale, Tensor &tracker, const Tensor &found_inf, double growth, double backoff,
                                 int64_t interval)
        {
            TORCH_CHECK(tracker.numel() == 1 && tracker.scalar_type() == at::kInt, "growth_tracker must be a 1-element int tensor.");
            TORCH_CHECK(scale.numel() == 1 && scale.scalar_type() == at::kFloat, "current_scale must be a 1-element float tensor.");
            TORCH_CHECK(found_inf.numel() == 1 && found_inf.scalar_type() == at::kFloat, "found_inf must be a 1-element float tensor.");
            Tensor found = found_inf.to(scale.device());
            if (found.is_alias_of(scale) || found.is_alias_of(tracker))
                found = found.clone();
            static const std::string src = R"(
struct Params { os: u32, ot: u32, fo: u32, interval: i32, growth: f32, backoff: f32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read_write> scale: array<u32>;
@group(0) @binding(1) var<storage, read_write> tracker: array<u32>;
@group(0) @binding(2) var<storage, read> found: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;
@compute @workgroup_size(1)
fn main() {
    let s = bitcast<f32>(scale[P.os]);
    if ((found[P.fo] & 0x7fffffffu) != 0u) {
        scale[P.os] = bitcast<u32>(s * P.backoff);
        tracker[P.ot] = 0u;
        return;
    }
    let ok = bitcast<i32>(tracker[P.ot]) + 1;
    if (ok == P.interval) {
        // Growing past the largest finite float keeps the scale.
        if (s <= 3.4028234e38 / P.growth) { scale[P.os] = bitcast<u32>(s * P.growth); }
        tracker[P.ot] = 0u;
    } else {
        tracker[P.ot] = bitcast<u32>(ok);
    }
}
)";
            const auto &pipeline = core::get_pipeline(src, "amp_update_scale");
            const auto ws = core::window_of(scale), wt = core::window_of(tracker), wf = core::window_of(found);
            core::Params p;
            p.u32(ws.offset).u32(wt.offset).u32(wf.offset).i32(static_cast<int32_t>(std::min<int64_t>(interval, INT32_MAX)));
            p.f32(static_cast<float>(growth)).f32(static_cast<float>(backoff)).align16();
            core::launch(pipeline, {ws.binding, wt.binding, wf.binding}, p.data(), p.size(), core::Grid{});
            return scale;
        }
    }

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
    {
        m.impl("_fused_adam_", TORCH_FN(fused_adam));
        m.impl("_fused_adam_.tensor_lr", TORCH_FN(fused_adam_tensor_lr));
        m.impl("_fused_adamw_", TORCH_FN(fused_adamw));
        m.impl("_fused_adamw_.tensor_lr", TORCH_FN(fused_adamw_tensor_lr));
        m.impl("_fused_sgd_", TORCH_FN(fused_sgd));
        m.impl("_fused_sgd_.tensor_lr", TORCH_FN(fused_sgd_tensor_lr));
        m.impl("_fused_adagrad_", TORCH_FN(fused_adagrad));
        m.impl("_fused_adagrad_.tensor_lr", TORCH_FN(fused_adagrad_tensor_lr));
        m.impl("_amp_foreach_non_finite_check_and_unscale_", TORCH_FN(amp_unscale));
        m.impl("_amp_update_scale_", TORCH_FN(amp_update_scale));
    }
}
