#include "core/stream.h"

#include "core/context.h"

#include <c10/util/Exception.h>

#include <cstdlib>
#include <cstring>
#include <mutex>

namespace torch_webgpu::core
{
    namespace
    {
        size_t env_size(const char *name, size_t def)
        {
            const char *v = std::getenv(name);
            if (!v || !*v)
                return def;
            long long n = std::atoll(v);
            return n > 0 ? static_cast<size_t>(n) : def;
        }

        uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
    }

    Stream &Stream::get()
    {
        static Stream *s = new Stream();
        return *s;
    }

    Stream::Stream()
    {
        auto &ctx = Context::get();
        max_batch_ = std::max<size_t>(env_size("TORCH_WEBGPU_MAX_BATCH", 128), 1);
        min_batch_ = std::min(std::max<size_t>(env_size("TORCH_WEBGPU_MIN_BATCH", 16), 1), max_batch_);
        uniform_align_ = std::max<size_t>(ctx.limits().minUniformBufferOffsetAlignment, 16);
        arena_capacity_ = align_up(env_size("TORCH_WEBGPU_UNIFORM_ARENA", 1 << 20), uniform_align_);
        arena_host_.resize(arena_capacity_);

        wgpu::BufferDescriptor desc{};
        desc.label = "torch_webgpu uniform arena";
        desc.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        desc.size = arena_capacity_;
        arena_ = ctx.device().CreateBuffer(&desc);

        wgpu::BufferDescriptor fdesc{};
        fdesc.label = "torch_webgpu index error flag";
        fdesc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
        fdesc.size = 16;
        error_flag_ = ctx.device().CreateBuffer(&fdesc);
    }

    const wgpu::Buffer &Stream::index_error_flag()
    {
        error_flag_dirty_ = true;
        return error_flag_;
    }

    void Stream::raise_index_error_if_set(uint32_t flag)
    {
        if (flag == 0)
            return;
        static const uint32_t zero[4] = {0, 0, 0, 0};
        Context::get().queue().WriteBuffer(error_flag_, 0, zero, sizeof(zero));
        TORCH_CHECK_INDEX(!(flag & kErrorIndexOutOfBounds),
                          "torch_webgpu: index out of bounds in an indexing kernel (e.g. index_select, gather, "
                          "advanced indexing or embedding). The error is reported asynchronously at the next "
                          "synchronization point, so the failing op ran before this call.");
        TORCH_CHECK(!(flag & kErrorInvalidDistribution),
                    "torch_webgpu: invalid distribution parameters in random sampling (multinomial probabilities "
                    "must be finite, non-negative and not all zero, and without replacement enough of them must be "
                    "non-zero; normal's std must be non-negative). Reported asynchronously at the next "
                    "synchronization point.");
        TORCH_CHECK(!(flag & kErrorDeviceAssert),
                    "torch_webgpu: device-side assertion failed in a compiled kernel (e.g. a class index out of "
                    "range in one_hot). Reported asynchronously at the next synchronization point.");
        TORCH_CHECK(false, "torch_webgpu: a kernel reported error code ", flag);
    }

    wgpu::CommandEncoder &Stream::encoder()
    {
        if (!encoder_)
        {
            wgpu::CommandEncoderDescriptor desc{};
            encoder_ = Context::get().device().CreateCommandEncoder(&desc);
        }
        return encoder_;
    }

    wgpu::ComputePassEncoder &Stream::pass()
    {
        if (!pass_open_)
        {
            wgpu::ComputePassDescriptor desc{};
            pass_ = encoder().BeginComputePass(&desc);
            pass_open_ = true;
        }
        return pass_;
    }

    void Stream::end_pass()
    {
        if (pass_open_)
        {
            pass_.End();
            pass_ = nullptr;
            pass_open_ = false;
        }
    }

    UniformSlice Stream::alloc_uniform(const void *data, size_t size)
    {
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        TORCH_CHECK(size <= arena_capacity_, "torch_webgpu: kernel parameters too large (", size, " bytes)");
        // Uniform bindings must be at least 16 bytes and sized in 16-byte units.
        size_t bind_size = align_up(std::max<size_t>(size, 16), 16);
        if (arena_used_ + bind_size > arena_capacity_)
            flush_locked();
        UniformSlice s{arena_, arena_used_, bind_size};
        std::memcpy(arena_host_.data() + arena_used_, data, size);
        if (bind_size > size)
            std::memset(arena_host_.data() + arena_used_ + size, 0, bind_size - size);
        arena_used_ = align_up(arena_used_ + bind_size, uniform_align_);
        return s;
    }

    void Stream::dispatch(const wgpu::ComputePipeline &pipeline, const wgpu::BindGroup &bind_group,
                          uint32_t x, uint32_t y, uint32_t z, const std::string *label)
    {
        if (x == 0 || y == 0 || z == 0)
            return;
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        if (profiling_)
        {
            if (queries_used_ + 2 > query_capacity_)
                flush_locked();
            end_pass();
            wgpu::PassTimestampWrites tw{};
            tw.querySet = query_set_;
            tw.beginningOfPassWriteIndex = queries_used_;
            tw.endOfPassWriteIndex = queries_used_ + 1;
            wgpu::ComputePassDescriptor desc{};
            desc.timestampWrites = &tw;
            wgpu::ComputePassEncoder p = encoder().BeginComputePass(&desc);
            p.SetPipeline(pipeline);
            p.SetBindGroup(0, bind_group);
            p.DispatchWorkgroups(x, y, z);
            p.End();
            queries_used_ += 2;
            open_records_.push_back({label ? *label : std::string("?"), x, y, z, 0.0});
        }
        else
        {
            auto &p = pass();
            p.SetPipeline(pipeline);
            p.SetBindGroup(0, bind_group);
            p.DispatchWorkgroups(x, y, z);
        }
        ++pending_dispatches_;
        ++pending_commands_;
        ++total_dispatches_;
        if (pending_dispatches_ >= max_batch_ || (pending_dispatches_ % min_batch_ == 0 && gpu_idle()))
            flush_locked();
    }

    void Stream::copy_buffer(const wgpu::Buffer &src, uint64_t src_offset, const wgpu::Buffer &dst,
                             uint64_t dst_offset, uint64_t size)
    {
        if (size == 0)
            return;
        TORCH_INTERNAL_ASSERT(src_offset % 4 == 0 && dst_offset % 4 == 0 && size % 4 == 0,
                              "copy_buffer requires 4-byte aligned offsets and size");
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        end_pass();
        encoder().CopyBufferToBuffer(src, src_offset, dst, dst_offset, size);
        ++pending_commands_;
    }

    void Stream::write_buffer(const wgpu::Buffer &dst, uint64_t dst_offset, const void *data, uint64_t size)
    {
        if (size == 0)
            return;
        TORCH_INTERNAL_ASSERT(dst_offset % 4 == 0 && size % 4 == 0,
                              "write_buffer requires 4-byte aligned offset and size");
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        // A staging buffer filled at creation time and copied inside the
        // encoder keeps the upload ordered with the recorded kernels.
        wgpu::BufferDescriptor desc{};
        desc.label = "torch_webgpu upload";
        desc.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::MapWrite;
        desc.size = size;
        desc.mappedAtCreation = true;
        wgpu::Buffer staging = ctx.device().CreateBuffer(&desc);
        TORCH_CHECK(staging, "torch_webgpu: failed to allocate an upload buffer of ", size, " bytes");
        void *mapped = staging.GetMappedRange(0, size);
        TORCH_CHECK(mapped != nullptr, "torch_webgpu: failed to map upload buffer of ", size, " bytes");
        std::memcpy(mapped, data, size);
        staging.Unmap();
        end_pass();
        encoder().CopyBufferToBuffer(staging, 0, dst, dst_offset, size);
        ++pending_commands_;
    }

    void Stream::read_buffer(const wgpu::Buffer &src, uint64_t src_offset, void *dst, uint64_t size)
    {
        if (size == 0)
            return;
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        uint64_t begin = src_offset / 4 * 4;
        uint64_t end = align_up(src_offset + size, 4);
        TORCH_INTERNAL_ASSERT(end <= src.GetSize(), "read_buffer out of bounds");
        uint64_t n = end - begin;
        const bool check_flag = error_flag_dirty_;
        const uint64_t total = n + (check_flag ? 4 : 0);

        wgpu::BufferDescriptor desc{};
        desc.label = "torch_webgpu readback";
        desc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
        desc.size = total;
        wgpu::Buffer staging = ctx.device().CreateBuffer(&desc);
        TORCH_CHECK(staging, "torch_webgpu: failed to allocate a readback buffer of ", n, " bytes");

        end_pass();
        encoder().CopyBufferToBuffer(src, begin, staging, 0, n);
        if (check_flag)
            encoder().CopyBufferToBuffer(error_flag_, 0, staging, n, 4);
        ++pending_commands_;
        flush_locked();

        bool ok = false;
        std::string err;
        ctx.wait(staging.MapAsync(wgpu::MapMode::Read, 0, total, wgpu::CallbackMode::WaitAnyOnly,
                                  [&](wgpu::MapAsyncStatus status, wgpu::StringView msg)
                                  {
                                      ok = status == wgpu::MapAsyncStatus::Success;
                                      if (!ok && msg.data)
                                          err.assign(msg.data, msg.length == WGPU_STRLEN ? std::strlen(msg.data) : msg.length);
                                  }));
        ctx.check_errors();
        TORCH_CHECK(ok, "torch_webgpu: failed to map readback buffer: ", err);
        const uint8_t *mapped = static_cast<const uint8_t *>(staging.GetConstMappedRange(0, total));
        std::memcpy(dst, mapped + (src_offset - begin), size);
        uint32_t flag = 0;
        if (check_flag)
            std::memcpy(&flag, mapped + n, 4);
        staging.Unmap();
        if (check_flag)
        {
            error_flag_dirty_ = false;
            raise_index_error_if_set(flag);
        }
    }

    void Stream::start_profiling()
    {
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        TORCH_CHECK(ctx.has_timestamp_query(),
                    "torch_webgpu: profiling needs the timestamp-query feature, which this adapter lacks");
        flush_locked();
        if (!query_set_)
        {
            query_capacity_ = 4096;
            wgpu::QuerySetDescriptor desc{};
            desc.label = "torch_webgpu profiler";
            desc.type = wgpu::QueryType::Timestamp;
            desc.count = query_capacity_;
            query_set_ = ctx.device().CreateQuerySet(&desc);
        }
        profile_batches_.clear();
        open_records_.clear();
        queries_used_ = 0;
        profiling_ = true;
    }

    void Stream::resolve_queries_locked()
    {
        if (queries_used_ == 0)
            return;
        auto &ctx = Context::get();
        const uint64_t bytes = uint64_t(queries_used_) * 8;
        wgpu::BufferDescriptor rdesc{};
        rdesc.label = "torch_webgpu profiler resolve";
        rdesc.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
        rdesc.size = bytes;
        wgpu::Buffer resolve = ctx.device().CreateBuffer(&rdesc);
        wgpu::BufferDescriptor bdesc{};
        bdesc.label = "torch_webgpu profiler readback";
        bdesc.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        bdesc.size = bytes;
        wgpu::Buffer readback = ctx.device().CreateBuffer(&bdesc);
        encoder().ResolveQuerySet(query_set_, 0, queries_used_, resolve, 0);
        encoder().CopyBufferToBuffer(resolve, 0, readback, 0, bytes);
        ++pending_commands_;
        profile_batches_.push_back({readback, std::move(open_records_)});
        open_records_.clear();
        queries_used_ = 0;
    }

    std::vector<Stream::ProfileRecord> Stream::stop_profiling()
    {
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        TORCH_CHECK(profiling_, "torch_webgpu: profiling was not started");
        synchronize();
        profiling_ = false;
        std::vector<ProfileRecord> out;
        for (auto &b : profile_batches_)
        {
            const uint64_t bytes = b.records.size() * 16;
            bool ok = false;
            ctx.wait(b.readback.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::WaitAnyOnly,
                                         [&](wgpu::MapAsyncStatus status, wgpu::StringView)
                                         { ok = status == wgpu::MapAsyncStatus::Success; }));
            TORCH_CHECK(ok, "torch_webgpu: failed to read profiler timestamps");
            const uint64_t *ts = static_cast<const uint64_t *>(b.readback.GetConstMappedRange(0, bytes));
            for (size_t i = 0; i < b.records.size(); ++i)
            {
                ProfileRecord r = std::move(b.records[i]);
                const uint64_t t0 = ts[2 * i], t1 = ts[2 * i + 1];
                r.gpu_us = t1 > t0 ? double(t1 - t0) / 1000.0 : 0.0;
                out.push_back(std::move(r));
            }
            b.readback.Unmap();
        }
        profile_batches_.clear();
        return out;
    }

    bool Stream::gpu_idle()
    {
        if (!submit_pending_)
            return true;
        // A zero timeout polls without blocking.
        if (Context::get().instance().WaitAny(last_submit_, 0) == wgpu::WaitStatus::Success)
            submit_pending_ = false;
        return !submit_pending_;
    }

    void Stream::flush_locked()
    {
        auto &ctx = Context::get();
        end_pass();
        if (profiling_)
            resolve_queries_locked();
        if (pending_commands_ == 0 && !encoder_)
        {
            ctx.check_errors();
            return;
        }
        if (arena_used_ > 0)
        {
            // Executes before the command buffer below, after all earlier submits.
            ctx.queue().WriteBuffer(arena_, 0, arena_host_.data(), arena_used_);
            arena_used_ = 0;
        }
        wgpu::CommandBuffer cb = encoder().Finish();
        encoder_ = nullptr;
        ctx.queue().Submit(1, &cb);
        last_submit_ = ctx.queue().OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                                       [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {});
        submit_pending_ = true;
        pending_dispatches_ = 0;
        pending_commands_ = 0;
        ++total_submits_;
        ctx.check_errors();
    }

    void Stream::flush()
    {
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        flush_locked();
    }

    wgpu::QueueWorkDoneStatus Stream::wait_submitted()
    {
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        wgpu::QueueWorkDoneStatus result = wgpu::QueueWorkDoneStatus::Success;
        submit_pending_ = false; // (everything submitted is done below)
        ctx.wait(ctx.queue().OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                                 [&](wgpu::QueueWorkDoneStatus status, wgpu::StringView)
                                                 { result = status; }));
        return result;
    }

    void Stream::synchronize()
    {
        auto &ctx = Context::get();
        std::lock_guard<std::recursive_mutex> g(ctx.mutex());
        flush_locked();
        const wgpu::QueueWorkDoneStatus result = wait_submitted();
        ctx.check_errors();
        TORCH_CHECK(result == wgpu::QueueWorkDoneStatus::Success, "torch_webgpu: queue synchronization failed");
        if (error_flag_dirty_)
        {
            uint32_t flag = 0;
            read_buffer(error_flag_, 0, &flag, 4); // also clears the dirty bit and raises
        }
    }
}
