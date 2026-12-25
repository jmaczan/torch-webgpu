#include "kernels/shader_kit.h"

#include <algorithm>
#include <sstream>
#include <string_view>

#include "core/binding_set.h"
#include "core/context.h"

namespace torch_webgpu::kernels
{
    void run_shader(const char *label, const std::vector<Operand> &ops, const std::vector<int64_t> &args, const core::Grid &grid,
             const std::string &body, const std::string &variant)
    {
        core::BindingSet set;
        std::vector<int> regs;
        for (const auto &o : ops)
            regs.push_back(set.add(o.t, o.written));
        set.finalize();
        auto is_vec4 = [](const Operand &o)
        { return std::string_view(o.type) == "vec4<f32>"; };
        std::string key = std::string("kit|") + label + "|" + variant;
        for (int r : regs)
            key += "|" + std::to_string(set.binding(r));
        const auto &pipeline = core::get_pipeline(key, [&]
                                                  {
            std::ostringstream s;
            s << "struct Params { row: u32";
            for (size_t i = 0; i < args.size(); ++i)
                s << ", x" << i << ": u32";
            for (const auto &o : ops)
                s << ", " << o.name << "_o: u32, " << o.name << "_b: u32, " << o.name << "_i: u32, " << o.name << "_j: u32";
            s << ", };\n";
            // Operands sharing a buffer share its binding: all are
            // declared as u32 words and converted on access.
            // (vec4 operands have a binding of their own.)
            std::vector<const char *> words(set.bindings().size(), "u32");
            for (size_t k = 0; k < ops.size(); ++k)
                if (is_vec4(ops[k]))
                {
                    const int b = set.binding(regs[k]);
                    TORCH_CHECK(std::count_if(regs.begin(), regs.end(), [&](int r) { return set.binding(r) == b; }) == 1,
                                "torch_webgpu: a vec4 operand shares its buffer");
                    words[b] = "vec4<f32>";
                }
            for (size_t b = 0; b < set.bindings().size(); ++b)
                s << "@group(0) @binding(" << b << ") var<storage, " << (set.bindings()[b].written ? "read_write" : "read") << "> b" << b
                  << ": array<" << words[b] << ">;\n";
            s << "@group(0) @binding(" << set.bindings().size() << ") var<uniform> P: Params;\n";
            for (size_t k = 0; k < ops.size(); ++k)
            {
                const std::string n = ops[k].name, v = "b" + std::to_string(set.binding(regs[k])), ty = ops[k].type;
                s << "fn " << n << "_at(b: u32, i: u32, j: u32) -> u32 { return P." << n << "_o + b * P." << n << "_b + i * P." << n
                  << "_i + j * P." << n << "_j; }\n";
                if (ty == "c64")
                {
                    s << "fn " << n << "_ld(b: u32, i: u32, j: u32) -> vec2<f32> { let k = 2u * " << n << "_at(b, i, j); return vec2<f32>(bitcast<f32>(" << v
                      << "[k]), bitcast<f32>(" << v << "[k + 1u])); }\n";
                    if (ops[k].written)
                        s << "fn " << n << "_st(b: u32, i: u32, j: u32, x: vec2<f32>) { let k = 2u * " << n << "_at(b, i, j); " << v
                          << "[k] = bitcast<u32>(x.x); " << v << "[k + 1u] = bitcast<u32>(x.y); }\n";
                    continue;
                }
                s << "fn " << n << "_ld(b: u32, i: u32, j: u32) -> " << ty << " { return bitcast<" << ty << ">(" << v << "[" << n
                  << "_at(b, i, j)]); }\n";
                if (ops[k].written)
                    s << "fn " << n << "_st(b: u32, i: u32, j: u32, x: " << ty << ") { " << v << "[" << n
                      << "_at(b, i, j)] = bitcast<" << (is_vec4(ops[k]) ? ty : "u32") << ">(x); }\n";
            }
            s << body;
            return s.str(); },
                                                  label);
        core::Params p;
        auto u = [&](int64_t v)
        {
            TORCH_CHECK(v >= 0 && v < (int64_t(1) << 31), "torch_webgpu: matrix is too large");
            p.u32(static_cast<uint32_t>(v));
        };
        u(grid.row_stride ? grid.row_stride : grid.x);
        for (int64_t a : args)
            u(a);
        for (size_t k = 0; k < ops.size(); ++k)
        {
            const int64_t unit = is_vec4(ops[k]) ? 4 : 1, dims = ops[k].t.dim() - (unit == 4);
            TORCH_CHECK(unit == 1 || (ops[k].t.size(-1) == 4 && ops[k].t.stride(-1) == 1 && set.offset(regs[k]) % 4 == 0),
                        "torch_webgpu: unaligned vec4 operand");
            u(set.offset(regs[k]) / unit);
            for (int64_t d = 0; d < 3; ++d)
                u(d < dims ? ops[k].t.stride(d) / unit : 0);
        }
        p.align16();
        core::launch(pipeline, set.buffers(), p.data(), p.size(), grid);
    }

    core::Grid per_workgroup(int64_t items)
    {
        const int64_t mx = core::Context::get().limits().maxComputeWorkgroupsPerDimension;
        core::Grid g;
        g.x = static_cast<uint32_t>(std::min(items, mx));
        g.y = static_cast<uint32_t>((items + g.x - 1) / g.x);
        TORCH_CHECK(g.y <= mx, "torch_webgpu: too many matrices in one batch");
        return g;
    }
}
