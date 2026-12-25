// Boxed CPU fallback for ATen ops without a native WebGPU kernel.
//
// Behaviour is controlled by environment variables:
//   TORCH_WEBGPU_DISABLE_CPU_FALLBACK=1  raise instead of falling back
//   TORCH_WEBGPU_FALLBACK_WARN=0         don't warn (default: warn once per op)

#include <ATen/native/CPUFallback.h>
#include <torch/library.h>

#include "ops/common.h"

#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_set>

namespace torch_webgpu::ops
{
    namespace
    {
        bool env_flag(const char *name, bool def)
        {
            const char *v = std::getenv(name);
            if (!v || !*v)
                return def;
            return std::string(v) != "0";
        }

        std::mutex &seen_mutex()
        {
            static std::mutex m;
            return m;
        }
        std::unordered_set<std::string> &seen()
        {
            static auto *s = new std::unordered_set<std::string>();
            return *s;
        }
    }

    namespace
    {
        // A dtype WebGPU hardware can't compute in (float64, complex128, complex32), if
        // any tensor argument has one.
        std::optional<at::ScalarType> unsupported_dtype(const c10::OperatorHandle &op, const torch::jit::Stack *stack)
        {
            const auto n = op.schema().arguments().size();
            auto check = [](const at::Tensor &t) -> std::optional<at::ScalarType>
            {
                if (t.defined() && (t.scalar_type() == at::kDouble || (t.is_complex() && t.scalar_type() != at::kComplexFloat)))
                    return t.scalar_type();
                return std::nullopt;
            };
            for (size_t i = stack->size() - n; i < stack->size(); ++i)
            {
                const auto &v = (*stack)[i];
                if (v.isTensor())
                {
                    if (auto r = check(v.toTensor()))
                        return r;
                }
                else if (v.isTensorList())
                {
                    for (const auto &t : v.toTensorVector())
                        if (auto r = check(t))
                            return r;
                }
            }
            return std::nullopt;
        }
    }

    namespace
    {
        bool is_sparse_layout(const at::Tensor &t) { return t.defined() && t.layout() != at::kStrided; }

        bool has_sparse_argument(const torch::jit::Stack &stack, size_t n)
        {
            for (size_t i = stack.size() - n; i < stack.size(); ++i)
            {
                if (stack[i].isTensor() && is_sparse_layout(stack[i].toTensor()))
                    return true;
                if (stack[i].isTensorList())
                    for (const auto &t : stack[i].toTensorVector())
                        if (is_sparse_layout(t))
                            return true;
            }
            return false;
        }

        // at::native::cpu_fallback handles dense tensors only.
        void sparse_cpu_fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack)
        {
            const auto &schema = op.schema();
            const size_t n = schema.arguments().size(), base = stack->size() - n;
            const std::vector<c10::IValue> args(stack->begin() + base, stack->end());
            std::optional<at::Device> device;
            auto to_cpu = [&](const at::Tensor &t)
            {
                if (is_webgpu(t) && !device)
                    device = t.device();
                return is_webgpu(t) ? t.to(at::kCPU) : t;
            };
            std::vector<at::Tensor> cpu(n);
            for (size_t i = 0; i < n; ++i)
            {
                c10::IValue &v = (*stack)[base + i];
                if (v.isTensor())
                    v = cpu[i] = to_cpu(v.toTensor());
                else if (v.isTensorList())
                {
                    c10::List<at::Tensor> l;
                    for (const auto &t : v.toTensorVector())
                        l.push_back(to_cpu(t));
                    v = l;
                }
                else if (v.isOptionalTensorList())
                {
                    c10::List<std::optional<at::Tensor>> l;
                    for (const auto &t : v.toOptionalTensorVector())
                        l.push_back(t ? std::optional<at::Tensor>(to_cpu(*t)) : t);
                    v = l;
                }
                else if (v.isDevice())
                    v = c10::Device(at::kCPU);
            }
            op.callBoxed(stack);
            for (size_t i = 0; i < n; ++i)
            {
                const auto *alias = schema.arguments()[i].alias_info();
                if (alias && alias->isWrite() && args[i].isTensor() && is_webgpu(args[i].toTensor()))
                {
                    at::Tensor t = args[i].toTensor();
                    if (t.layout() == at::kStrided)
                        at::native::resize_output(t, cpu[i].sizes());
                    t.copy_(cpu[i]);
                }
            }
            const size_t results = schema.returns().size(), first = stack->size() - results;
            for (size_t r = 0; r < results; ++r)
            {
                c10::IValue &v = (*stack)[first + r];
                if (!v.isTensor() || !v.toTensor().defined())
                    continue;
                const at::Tensor t = v.toTensor();
                size_t same = n;
                for (size_t i = 0; i < n; ++i)
                    if (cpu[i].defined() && cpu[i].is_same(t))
                        same = i;
                if (same < n)
                    v = args[same]; // in-place and out= variants return their argument
                else if (device && t.device().is_cpu())
                    v = t.to(*device);
            }
        }
    }

    void cpu_fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack)
    {
        const auto &name = op.schema().operator_name();
        const auto bad_dtype = unsupported_dtype(op, stack);
        const std::string reason = bad_dtype ? std::string(" (") + c10::toString(*bad_dtype) +
                                                   " is not supported by WebGPU hardware; use float32)"
                                             : std::string();
        static const bool disabled = env_flag("TORCH_WEBGPU_DISABLE_CPU_FALLBACK", false);
        TORCH_CHECK_NOT_IMPLEMENTED(!disabled, "torch_webgpu: '", name,
                                    "' is not implemented for the webgpu device", reason,
                                    " and the CPU fallback is disabled (TORCH_WEBGPU_DISABLE_CPU_FALLBACK=1)");
        static const bool warn = env_flag("TORCH_WEBGPU_FALLBACK_WARN", true);
        {
            std::string key = name.name + (name.overload_name.empty() ? "" : "." + name.overload_name);
            if (bad_dtype)
                key += std::string("[") + c10::toString(*bad_dtype) + "]";
            std::lock_guard<std::mutex> g(seen_mutex());
            if (seen().insert(key).second && warn)
            {
                if (bad_dtype)
                {
                    TORCH_WARN("torch_webgpu: '", name, "' runs on the CPU", reason,
                               ". Set TORCH_WEBGPU_FALLBACK_WARN=0 to silence.");
                }
                else
                {
                    TORCH_WARN("torch_webgpu: '", key,
                               "' is not natively supported on webgpu and falls back to the CPU. "
                               "This may hurt performance. Set TORCH_WEBGPU_FALLBACK_WARN=0 to silence.");
                }
            }
        }
        if (has_sparse_argument(*stack, op.schema().arguments().size()))
            sparse_cpu_fallback(op, stack);
        else
            at::native::cpu_fallback(op, stack);
    }

    std::vector<std::string> fallback_ops_seen()
    {
        std::lock_guard<std::mutex> g(seen_mutex());
        return {seen().begin(), seen().end()};
    }

    TORCH_LIBRARY_IMPL(_, PrivateUse1, m)
    {
        m.fallback(torch::CppFunction::makeFromBoxedFunction<&cpu_fallback>());
    }
    TORCH_LIBRARY_IMPL(_, SparsePrivateUse1, m)
    {
        m.fallback(torch::CppFunction::makeFromBoxedFunction<&cpu_fallback>());
    }
    TORCH_LIBRARY_IMPL(_, SparseCsrPrivateUse1, m)
    {
        m.fallback(torch::CppFunction::makeFromBoxedFunction<&cpu_fallback>());
    }
}
