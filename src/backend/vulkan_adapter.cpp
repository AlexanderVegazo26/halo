// The Vulkan backend adapter (ADR-001 §5.1, WS-BI-5 / WS-F2 V5): halo::backend::Backend over
// the halo::vulkan operators. See vulkan_adapter.h for the memory, status and aliasing
// contract. Every op validates its TensorRefs here against the interface's rules (ownership,
// logical range, alignment, the neutral aliasing rule of backend.h), converts them to
// vulkan::BufferViews and records the named halo::vulkan op into the stream.

#include "backend/vulkan_adapter.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <initializer_list>
#include <deque>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "halo/backends/vulkan/buffer.h"
#include "halo/backends/vulkan/context.h"
#include "halo/backends/vulkan/kernel.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/core/error.h"

namespace halo::backend {

namespace {

namespace hv = halo::vulkan;

constexpr std::uint64_t kF32 = 4;

hv::KvType to_vk_kv_type(KvType t) {
    switch (t) {
        case KvType::F32: return hv::KvType::F32;
        case KvType::F16: return hv::KvType::F16;
        case KvType::Q8: return hv::KvType::Q8;
    }
    throw_error(ErrorCode::Kernel, "unknown KV type {}", static_cast<unsigned>(t));
}
constexpr std::uint32_t kStatusChunkWords = 256;
// PARTIAL_ROPE's indexed cos/sin tables (VulkanBackend::rope_table): at least 4096 positions, at most
// 64 MiB (262144 positions at rot_dims 64); positions past that use a per-step staged table.
constexpr std::uint32_t kRopeTableMinRows = 4096;
constexpr std::uint64_t kRopeTableMaxBytes = std::uint64_t{64} << 20;
constexpr std::uint32_t kMaxGdnChunk = 64;   // vulkan gated_delta_rule_chunked
constexpr std::uint32_t kMaxConvK = 8;       // vulkan causal_conv1d_silu
constexpr std::uint32_t kMaxTopK = 1024;     // vulkan top_k
constexpr std::uint32_t kMaxHeadDim = 256;   // vulkan attention (and <= 4 * attention_workgroup)

std::uint64_t round_up4(std::uint64_t v) { return (v + 3) / 4 * 4; }

std::uint64_t mul_u64(std::uint64_t a, std::uint64_t b, const char* op, const char* what) {
    HALO_CHECK(b == 0 || a <= std::numeric_limits<std::uint64_t>::max() / b, ErrorCode::Kernel, "{}: {} size overflows", op,
               what);
    return a * b;
}

class VulkanBackend;

// ---------------------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------------------

class VkBuf final : public Buffer {
public:
    VkBuf(VulkanBackend* owner, hv::Buffer dev, std::uint64_t bytes, Tier tier, bool writable, const std::byte* ro_host,
          std::span<std::byte> rw_host,
          std::uint64_t wb_limit = std::numeric_limits<std::uint64_t>::max());
    ~VkBuf() override;
    VkBuf(const VkBuf&) = delete;
    VkBuf& operator=(const VkBuf&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept override { return bytes_; }
    [[nodiscard]] Tier tier() const noexcept override { return tier_; }
    [[nodiscard]] const Backend* backend() const noexcept override;
    [[nodiscard]] bool writable() const noexcept override { return writable_; }
    // Not host-addressable (ADR A-4), imports included: the device copy is the operand.
    [[nodiscard]] const std::byte* host_data() const noexcept override { return nullptr; }
    [[nodiscard]] std::byte* host_ptr() const noexcept override { return nullptr; }

    [[nodiscard]] const hv::Buffer& dev() const noexcept { return dev_; }
    /// The caller's bytes of a read-only import (fixed while the buffer lives), else null.
    [[nodiscard]] const std::byte* ro_host() const noexcept { return ro_host_; }
    /// The caller's memory a writable import mirrors, else empty.
    [[nodiscard]] std::span<std::byte> rw_host() const noexcept { return rw_host_; }

    /// allocate() zero-fills lazily: the fill is recorded into the stream of the first op
    /// that touches the buffer (stream-ordered before it), never as its own submission.
    /// take_needs_zero() clears the flag; the recording stream re-marks it if the recording
    /// is discarded before submission (the fill never ran then).
    [[nodiscard]] bool take_needs_zero() const { return std::exchange(needs_zero_, false); }
    void remark_zero() const { needs_zero_ = true; }

    /// An import_step_readonly buffer (refresh_step_input may rewrite it): what blocks a refresh,
    /// else null. Shared, so a stream that outlives the buffer still releases it safely.
    struct StepMarks {
        std::uint32_t busy = 0;    // streams whose current recording or run reads it
        std::uint32_t pinned = 0;  // kept replayable recordings that baked its host bytes in
    };
    void make_step_input() { step_ = std::make_shared<StepMarks>(); }
    [[nodiscard]] const std::shared_ptr<StepMarks>& step_marks() const noexcept { return step_; }

    /// A writable import: expires with the buffer, so a stream that still holds a write to it can
    /// tell it is gone (its address may be another buffer's by then).
    [[nodiscard]] std::weak_ptr<const void> import_token() const noexcept { return import_token_; }
    /// Where the write-back of a write ending at byte `hi` stops (import_host_writeonly's prefix).
    [[nodiscard]] std::uint64_t writeback_end(std::uint64_t hi) const noexcept { return std::min({hi, bytes_, wb_limit_}); }

private:
    VulkanBackend* owner_;
    hv::Buffer dev_;
    std::uint64_t bytes_;
    Tier tier_;
    bool writable_;
    const std::byte* ro_host_;
    std::span<std::byte> rw_host_;
    /// Write-back ceiling for write-only imports (the untouched suffix stays caller-owned).
    std::uint64_t wb_limit_ = std::numeric_limits<std::uint64_t>::max();
    std::shared_ptr<const void> import_token_;  // import_token(); set for writable imports only
    mutable bool needs_zero_ = false;
    std::shared_ptr<StepMarks> step_;  // make_step_input()
};

/// Byte ranges [first, second), sorted and disjoint.
using ByteRanges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

/// Adds [lo, hi) to `ranges`, merging the ranges it overlaps or touches.
void add_range(ByteRanges& ranges, std::uint64_t lo, std::uint64_t hi) {
    const auto first = std::ranges::find_if(ranges, [&](const auto& r) { return r.second >= lo; });
    auto last = first;
    for (; last != ranges.end() && last->first <= hi; ++last) {
        lo = std::min(lo, last->first);
        hi = std::max(hi, last->second);
    }
    ranges.emplace(ranges.erase(first, last), lo, hi);
}

// ---------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------

class VkStream final : public Stream {
public:
    VkStream(VulkanBackend* owner, std::shared_ptr<hv::Context> ctx) : owner_(owner), ctx_(ctx), s_(std::move(ctx)) {}
    ~VkStream() override { abort(); }
    VkStream(const VkStream&) = delete;
    VkStream& operator=(const VkStream&) = delete;

    void submit() override {
        submitted_ = true;
        s_.submit();
    }
    void wait() override;
    [[nodiscard]] bool replayable() const noexcept override {
        return replay_.valid && !replaying_ && s_.replayable() && s_.recording_id() == replay_.recording_id;
    }
    void replay() override;
    void abort() noexcept override {
        // A discarded (never submitted) recording's zero-fills never ran: re-mark those
        // buffers so their next use fills them again. After a submission the fills ran (or
        // the device is lost and every buffer's content is undefined anyway).
        if (!submitted_) {
            for (const VkBuf* b : zeroed_) b->remark_zero();
        }
        s_.discard();
        release_held(held_);
        clear();
        drop_replay();
    }
    /// Records the deferred zero-fill of an allocate()d buffer (see VkBuf::remark_zero),
    /// in stream order before the op that first touches it.
    void zero_fill(const VkBuf& b) {
        s_.fill(b.dev(), 0, b.dev().size(), 0u);
        zeroed_.push_back(&b);
    }

    [[nodiscard]] hv::Stream& s() noexcept { return s_; }
    [[nodiscard]] const VulkanBackend* owner() const noexcept { return owner_; }

    /// A fresh 4-byte status word for one op call (zeroed by the op itself).
    hv::BufferView status_word(std::string_view op) {
        if (status_ops_.size() == std::size_t{status_chunks_.size()} * kStatusChunkWords) {
            status_chunks_.push_back(hv::Buffer::create(ctx_, kStatusChunkWords * 4, hv::MemoryUsage::HostCached));
        }
        const std::size_t i = status_ops_.size();
        status_ops_.emplace_back(op);
        return hv::BufferView(status_chunks_[i / kStatusChunkWords], (i % kStatusChunkWords) * 4, 4);
    }
    /// Device scratch (workspace) alive until the next wait()/abort().
    hv::BufferView scratch(std::uint64_t bytes) {
        keep_.push_back(hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(bytes), 4), hv::MemoryUsage::DeviceLocal));
        return hv::BufferView(keep_.back(), 0, bytes);
    }
    /// Host bytes staged in a host-visible buffer alive until the next wait()/abort().
    const hv::Buffer& stage(std::span<const std::byte> bytes) {
        keep_.push_back(hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(bytes.size()), 4), hv::MemoryUsage::HostVisible));
        if (!bytes.empty()) keep_.back().upload(bytes);
        return keep_.back();
    }
    /// Keeps `b` alive for as long as this recording may run: until the next wait()/abort(), or, when
    /// the recording is replayable, until a later recording's wait(), abort() or the stream's end.
    /// A buffer this recording binds that its owner may drop meanwhile (an outgrown RoPE table,
    /// VulkanBackend::rope_table).
    void hold(const std::shared_ptr<const hv::Buffer>& b) {
        if (std::ranges::find(held_, b) == held_.end()) held_.push_back(b);
    }
    /// A write of this recording to a writable import: this stream's wait() mirrors the union of
    /// these ranges to the caller's memory, and so does the wait() of each replay. Per stream, so a
    /// wait() never takes over (and mirrors too early) what another stream has yet to complete.
    void note_import_write(const VkBuf& b, std::uint64_t lo, std::uint64_t hi) {
        if (b.rw_host().empty()) return;
        hi = b.writeback_end(hi);
        if (hi <= lo) return;
        auto it = std::ranges::find_if(import_writes_, [&](const ImportWrites& w) { return w.buf == &b && !w.alive.expired(); });
        if (it == import_writes_.end()) {
            it = import_writes_.insert(import_writes_.end(), ImportWrites{.buf = &b, .alive = b.import_token(), .ranges = {}});
        }
        add_range(it->ranges, lo, hi);
    }
    /// This recording reads step input `b` (refresh_step_input refuses it until wait()/abort(); a
    /// replay of the recording marks it busy again).
    void note_step_input(const VkBuf& b) {
        const auto& m = b.step_marks();
        if (!m || std::ranges::find(step_uses_, m) != step_uses_.end()) return;
        step_uses_.push_back(m);
        ++m->busy;
    }
    /// This recording baked step input `b`'s host bytes in at record time (RoPE without a replay
    /// range): while it is kept for replay(), refresh_step_input refuses `b` (a replay would not
    /// see the new bytes).
    void note_host_read(const VkBuf& b) {
        const auto& m = b.step_marks();
        if (m && std::ranges::find(host_reads_, m) == host_reads_.end()) host_reads_.push_back(m);
    }
    /// Records src -> a host-cached staging buffer; `dst` is filled at wait().
    void add_download(const hv::Buffer& src, std::uint64_t offset, std::span<std::byte> dst) {
        hv::Buffer staging = hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(dst.size()), 4), hv::MemoryUsage::HostCached);
        s_.copy(src, offset, staging, 0, dst.size());
        downloads_.push_back(Pending{std::move(staging), dst});
    }

private:
    /// Drops `held`, except on a hung device: the GPU may still run this recording, and a freed buffer
    /// goes to the context's recycle cache for reuse, so the backend keeps them until it goes away.
    void release_held(std::vector<std::shared_ptr<const hv::Buffer>>& held) noexcept;
    struct Pending {
        hv::Buffer staging;
        std::span<std::byte> dst;
    };
    struct ImportWrites {
        const VkBuf* buf;                 // dereferenced only while `alive`
        std::weak_ptr<const void> alive;  // VkBuf::import_token()
        ByteRanges ranges;
    };
    /// The device's bytes of a completed run's import writes -> the caller's memory, skipping
    /// imports the caller has released since.
    static void write_back(const std::vector<ImportWrites>& writes) {
        for (const ImportWrites& w : writes) {
            if (w.alive.expired()) continue;
            for (const auto& [lo, hi] : w.ranges) w.buf->dev().download(w.buf->rw_host().subspan(lo, hi - lo), lo);
        }
    }
    /// A completed replayable recording's per-recording state (replay()): what wait() needs to run it
    /// again (status words to check, downloads to copy) and the buffers it binds.
    struct Recorded {
        bool valid = false;
        std::uint64_t recording_id = 0;  // hv::Stream::recording_id() of the recording
        std::deque<hv::Buffer> keep;
        std::vector<std::shared_ptr<const hv::Buffer>> held;
        std::vector<Pending> downloads;
        std::vector<std::string> status_ops;
        std::vector<ImportWrites> import_writes;
        std::vector<std::shared_ptr<VkBuf::StepMarks>> step_inputs;  // not counted busy while kept
        std::vector<std::shared_ptr<VkBuf::StepMarks>> host_reads;   // counted pinned while kept
    };
    /// Moves a recording's host reads in / out of the kept recording, pinning them while kept.
    void keep_host_reads(std::vector<std::shared_ptr<VkBuf::StepMarks>> v) noexcept {
        for (const auto& m : v) ++m->pinned;
        replay_.host_reads = std::move(v);
    }
    [[nodiscard]] std::vector<std::shared_ptr<VkBuf::StepMarks>> take_host_reads() noexcept {
        for (const auto& m : replay_.host_reads) --m->pinned;
        return std::exchange(replay_.host_reads, {});
    }
    void drop_replay() noexcept {
        static_cast<void>(take_host_reads());
        release_held(replay_.held);
        replay_ = Recorded{};
    }
    [[nodiscard]] bool recording_empty() const noexcept {
        return keep_.empty() && held_.empty() && downloads_.empty() && status_ops_.empty() && zeroed_.empty() &&
               import_writes_.empty();
    }
    void clear() noexcept {
        keep_.clear();
        held_.clear();
        downloads_.clear();
        status_ops_.clear();
        zeroed_.clear();
        import_writes_.clear();
        for (const auto& m : step_uses_) --m->busy;
        step_uses_.clear();
        host_reads_.clear();
        submitted_ = false;
        replaying_ = false;
        window_first_id_ = s_.recording_id();
    }

    VulkanBackend* owner_;
    std::shared_ptr<hv::Context> ctx_;
    hv::Stream s_;
    std::deque<hv::Buffer> keep_;  // deque: references stay valid as it grows
    std::vector<std::shared_ptr<const hv::Buffer>> held_;  // shared buffers this recording binds (hold())
    std::vector<Pending> downloads_;
    std::deque<hv::Buffer> status_chunks_;  // reused across waits
    std::vector<std::string> status_ops_;
    std::vector<const VkBuf*> zeroed_;      // deferred zero-fills recorded in this recording
    std::vector<ImportWrites> import_writes_;  // this recording's writes to writable imports (note_import_write)
    std::vector<std::shared_ptr<VkBuf::StepMarks>> step_uses_;   // step inputs it reads, each counted busy once
    std::vector<std::shared_ptr<VkBuf::StepMarks>> host_reads_;  // step inputs it baked in (note_host_read)
    bool submitted_ = false;                // the current recording was (at least once) submitted
    Recorded replay_;                       // the last completed recording, while replayable (replay())
    bool replaying_ = false;                // the current run is replay() of replay_'s recording
    std::uint64_t window_first_id_ = 0;     // s_.recording_id() at the last wait()/abort() (clear())
};

// ---------------------------------------------------------------------------------------
// Operand resolution (the interface's rules; backend.h)
// ---------------------------------------------------------------------------------------

enum class Access : std::uint8_t { Read, Write };

struct Ref {
    hv::BufferView view{};
    const VkBuf* buf = nullptr;
    std::uint64_t begin = 0;   // byte offset in the buffer
    std::uint64_t extent = 0;  // bytes touched from begin
    std::uint64_t stride = 0;
    const char* name = "";
};

class Resolver {
public:
    Resolver(const Backend* self, const char* op, VkStream& st) : self_(self), op_(op), st_(&st) {}

    Ref get(const TensorRef& ref, std::uint64_t rows, std::uint64_t row_bytes, std::uint64_t align, Access access,
            const char* name, bool track = true) const {
        Ref o;
        o.name = name;
        o.stride = ref.row_stride != 0 ? ref.row_stride : row_bytes;
        if ((rows == 0 || row_bytes == 0) && ref.empty()) return o;
        HALO_CHECK(!ref.empty(), ErrorCode::Kernel, "{}: operand {} is empty", op_, name);
        const auto* b = dynamic_cast<const VkBuf*>(ref.buffer);
        HALO_CHECK(b != nullptr && b->backend() == self_, ErrorCode::Kernel, "{}: operand {} belongs to another backend", op_,
                   name);
        HALO_CHECK(access == Access::Read || b->writable(), ErrorCode::Kernel, "{}: output {} is read-only", op_, name);
        HALO_CHECK(rows <= 1 || o.stride >= row_bytes, ErrorCode::Kernel, "{}: operand {} row stride {} < row bytes {}", op_,
                   name, o.stride, row_bytes);
        o.extent = rows == 0 ? 0 : mul_u64(rows - 1, o.stride, op_, name) + row_bytes;
        HALO_CHECK(ref.offset <= b->bytes(), ErrorCode::Kernel, "{}: operand {} offset {} past buffer end {}", op_, name,
                   ref.offset, b->bytes());
        const std::uint64_t avail = b->bytes() - ref.offset;
        const std::uint64_t limit = ref.bytes != 0 ? ref.bytes : avail;
        HALO_CHECK(limit <= avail, ErrorCode::Kernel, "{}: operand {} range [{}, +{}) exceeds buffer of {} bytes", op_, name,
                   ref.offset, ref.bytes, b->bytes());
        HALO_CHECK(o.extent <= limit, ErrorCode::Kernel, "{}: operand {} needs {} bytes, view has {}", op_, name, o.extent,
                   limit);
        HALO_CHECK(ref.offset % align == 0 && o.stride % align == 0, ErrorCode::Kernel,
                   "{}: operand {} is not {}-byte aligned (offset {}, stride {})", op_, name, align, ref.offset, o.stride);
        o.buf = b;
        o.begin = ref.offset;
        o.view = hv::BufferView(b->dev(), ref.offset, limit, rows > 1 ? o.stride : 0);
        // The deferred zero-fill of an allocate()d buffer, stream-ordered before this op.
        if (b->take_needs_zero()) st_->zero_fill(*b);
        // A step input this recording reads may not be refreshed until it completes.
        st_->note_step_input(*b);
        // Writable imports are mirrored to the caller's memory at wait(): track what ops write.
        if (track && access == Access::Write) st_->note_import_write(*b, o.begin, o.begin + o.extent);
        return o;
    }

    Ref f32(const TensorRef& ref, std::uint64_t rows, std::uint64_t cols, Access access, const char* name,
            bool track = true) const {
        return get(ref, rows, mul_u64(cols, kF32, op_, name), kF32, access, name, track);
    }

    /// Rejects any overlap of `out` with `other`; identical views only if `allow_identical`.
    void no_overlap(const Ref& out, const Ref& other, bool allow_identical = false) const {
        if (out.extent == 0 || other.extent == 0 || out.buf != other.buf) return;
        const bool overlap = out.begin < other.begin + other.extent && other.begin < out.begin + out.extent;
        if (!overlap) return;
        const bool identical = out.begin == other.begin && out.stride == other.stride && out.extent == other.extent;
        HALO_CHECK(allow_identical && identical, ErrorCode::Kernel, "{}: output {} overlaps operand {}{}", op_, out.name,
                   other.name, allow_identical ? " (only an identical view may alias)" : "");
    }

    [[nodiscard]] const char* op() const noexcept { return op_; }

private:
    const Backend* self_;
    const char* op_;
    VkStream* st_;
};

void check_kernel(const KernelChoice& k, OpId op) {
    HALO_CHECK(k.variant_id == 0, ErrorCode::Config, "{}: unknown kernel variant id {} on the vulkan backend (only 0)",
               op_name(op), k.variant_id);
}

void check_status(const StatusRef& s, OpId op) {
    HALO_CHECK(s.empty(), ErrorCode::Unsupported,
               "{}: per-sequence status words need the step status array of ADR-001 WS-BI-2; the vulkan backend raises "
               "device data errors as Error(Kernel) at Stream::wait()",
               op_name(op));
}

/// StateRing::live_word (next.md step 4): checks the word on the host when the op is recorded (ring.live 0, a
/// read-only host import holding a slot in [0, ring.p)) and returns the 4-byte view the device reads when the
/// dispatch runs; empty without a word. (The word cannot overlap the slab or out: a read-only host import is never
/// written.)
hv::BufferView ring_live_word(const Resolver& r, const StateRing& ring) {
    if (ring.live_word.empty()) return {};
    HALO_CHECK(ring.live == 0, ErrorCode::Kernel,
               "{}: with ring.live_word the live slot is read from it; ring.live must be 0, got {}", r.op(), ring.live);
    const Ref w = r.get(ring.live_word, 1, 4, 4, Access::Read, "ring.live_word");
    HALO_CHECK(w.buf->ro_host() != nullptr, ErrorCode::Unsupported,
               "{}: the vulkan backend checks the live slot on the host; ring.live_word must be a read-only host import "
               "(import_host_readonly or import_step_readonly)",
               r.op());
    std::int32_t live = 0;
    std::memcpy(&live, w.buf->ro_host() + w.begin, 4);
    HALO_CHECK(live >= 0 && std::uint64_t(live) < ring.p, ErrorCode::Kernel,
               "{}: live slot word {} is outside [0, ring.p {})", r.op(), live, ring.p);
    hv::BufferView v = w.view;
    v.bytes = 4;  // the device reads exactly the one word
    return v;
}

std::uint64_t weight_row_bytes(DType t, std::uint32_t cols) { return hv::matvec_row_bytes(t, cols); }

// Gemv: id 0 = the raw GGUF block layout; id kGemvRepacked = the planar layout of
// tensor::gemv_repack (Q5_K / Q6_K / IQ4_XS only; opt-in, see halo/tensor/repack.h).
constexpr std::array<VariantInfo, 2> kGemvVariants{{
    {0, "vulkan", OpId::Gemv, {}},
    {kGemvRepacked, "vulkan_repacked", OpId::Gemv, {}},
}};

constexpr std::array<VariantInfo, kOpCount> kVariants{{
    {0, "vulkan", OpId::GetRows, {}},        {0, "vulkan", OpId::RmsNorm, {}},
    {0, "vulkan", OpId::AddRmsNorm, {}},     {0, "vulkan", OpId::Gemv, {}},
    {0, "vulkan", OpId::GdnGates, {}},       {0, "vulkan", OpId::Conv1dSilu, {}},
    {0, "vulkan", OpId::GatedDeltaRule, {}}, {0, "vulkan", OpId::GatedRmsNorm, {}},
    {0, "vulkan", OpId::PartialRope, {}},    {0, "vulkan", OpId::KvWrite, {}},
    {0, "vulkan", OpId::Attention, {}},      {0, "vulkan", OpId::Swiglu, {}},
    {0, "vulkan", OpId::MulSigmoid, {}},     {0, "vulkan", OpId::Add, {}},
    {0, "vulkan", OpId::LmHead, {}},         {0, "vulkan", OpId::Argmax, {}},
    {0, "vulkan", OpId::TopK, {}},           {0, "vulkan", OpId::Copy, {}},
}};

// ---------------------------------------------------------------------------------------
// The backend
// ---------------------------------------------------------------------------------------

class VulkanBackend final : public Backend {
public:
    VulkanBackend(std::shared_ptr<hv::Context> ctx, const VulkanBackendOptions& o)
        : ctx_(std::move(ctx)), options_(o), ops_(ctx_, o.ops) {}
    ~VulkanBackend() override = default;
    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    [[nodiscard]] Kind kind() const noexcept override { return Kind::Vulkan; }
    [[nodiscard]] bool lost() const noexcept override { return ctx_->hung(); }
    [[nodiscard]] std::string describe() const override {
        const hv::DeviceInfo& i = ctx_->info();
        return std::format("vulkan ({}, {}{})", i.name, i.driver_name, i.correctness_only ? ", correctness-only CPU device" : "");
    }
    [[nodiscard]] Limits limits() const noexcept override {
        Limits l;
        l.max_gdn_dk = options_.ops.gdn_max_dk;
        l.max_gdn_chunk = kMaxGdnChunk;
        l.max_head_dim = std::min(kMaxHeadDim, 4 * options_.ops.attention_workgroup);
        l.max_conv_k = kMaxConvK;
        l.max_top_k = kMaxTopK;
        l.max_rope_dims = std::numeric_limits<std::uint32_t>::max();  // host cos/sin table; rot <= head_dim
        l.max_rope_replay_table_bytes = kRopeTableMaxBytes;  // RopeArgs::replay_positions never stages past it
        l.gdn_chunked = true;
        l.lm_head_ids = true;
        l.gemv_gdn_gates = true;  // Ops gemv with GemvArgs::gate_n_v (matvec_{f32,q8_0}_gates)
        l.max_gemv_swiglu_bytes = ops_.swiglu_max_weight_bytes();  // GemvArgs::swiglu (matvec_<type>_swiglu)
        // matvec_<type>_normed always reduces with the shared-memory tree, and its row RMS matches
        // rms_norm.comp only at WG 256: with subgroupAdd matvecs or another reduce workgroup, fusing would
        // make R == 1 decode differ from the R > 1 verify forward (MTP on/off greedy output).
        l.max_fused_norm_cols =
            !ops_.subgroup_reduce() && options_.ops.reduce_workgroup == 256 ? ops_.fused_norm_max_cols() : 0u;
        l.max_import_bytes = ctx_->info().max_memory_allocation_size;  // RADV: 4 GiB
        // A KV pool buffer is bound whole as one storage-buffer descriptor (ops_paged.cpp
        // pool_operand): it must fit both the allocation cap and maxStorageBufferRange.
        {
            const std::uint64_t alloc = ctx_->info().max_memory_allocation_size;
            const std::uint64_t range = ctx_->info().max_storage_buffer_range;
            l.max_pool_buffer_bytes = alloc == 0 ? range : range == 0 ? alloc : std::min(alloc, range);
        }
        return l;
    }

    // ---- memory --------------------------------------------------------------------------

    std::unique_ptr<Buffer> allocate(std::uint64_t bytes, Tier tier) override {
        const hv::MemoryUsage usage = tier == Tier::Vram  ? hv::MemoryUsage::DeviceLocal
                                      : tier == Tier::Gtt ? hv::MemoryUsage::HostVisible
                                                          : hv::MemoryUsage::HostCached;
        hv::Buffer b = hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(bytes), 4), usage);
        // Zero-filled, as the CPU backend — but lazily (WS-BI-7): the fill is recorded, in
        // stream order, ahead of the first op that touches the buffer (Resolver::get). A
        // synchronous fill per allocation was a full GPU round trip each, and the step
        // arena allocates ~35 buffers per forward.
        auto r = std::make_unique<VkBuf>(this, std::move(b), bytes, tier, true, nullptr, std::span<std::byte>());
        r->remark_zero();
        return r;
    }
    std::unique_ptr<Buffer> import_host(std::span<std::byte> bytes) override {
        const auto lo = std::bit_cast<std::uintptr_t>(bytes.data());
        for (const VkBuf* b : imports_) {
            const auto blo = std::bit_cast<std::uintptr_t>(b->rw_host().data());
            HALO_CHECK(bytes.empty() || b->rw_host().empty() || lo + bytes.size() <= blo || blo + b->rw_host().size() <= lo,
                       ErrorCode::Kernel, "vulkan import_host: [{:#x}, +{}) overlaps a live writable import", lo, bytes.size());
        }
        // Host-cached, not device-local: a writable import is uploaded at import and mirrored
        // back at every Stream::wait(). As a mapped buffer both directions are plain memcpys
        // and the kernels read/write the state over the unified fabric; as a device-local
        // buffer each direction is a staged GPU transfer with a fence round-trip per 16 MiB
        // chunk, which dominated decode time (~500 blocking round-trips per token).
        hv::Buffer d = hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(bytes.size()), 4),
                                          hv::MemoryUsage::HostCached);
        if (!bytes.empty()) d.upload(bytes);
        return std::make_unique<VkBuf>(this, std::move(d), bytes.size(), Tier::Vram, true, nullptr, bytes);
    }
    std::unique_ptr<Buffer> import_host_writeonly(std::span<std::byte> bytes, std::uint64_t writeback_bytes) override {
        // Same host-cached placement as import_host, but no upload: the device only writes the
        // buffer (rollback-slot snapshots), and the write-back is clamped to the prefix the op
        // actually writes — the untouched suffix stays caller-owned (backend.h).
        hv::Buffer d = hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(bytes.size()), 4),
                                          hv::MemoryUsage::HostCached);
        return std::make_unique<VkBuf>(this, std::move(d), bytes.size(), Tier::Vram, true, nullptr, bytes,
                                       writeback_bytes);
    }
    std::unique_ptr<Buffer> import_host_readonly(std::span<const std::byte> bytes) override {
        hv::Buffer d = device_copy(bytes);
        return std::make_unique<VkBuf>(this, std::move(d), bytes.size(), Tier::Vram, false, bytes.data(),
                                       std::span<std::byte>());
    }
    std::unique_ptr<Buffer> import_step_readonly(std::span<const std::byte> bytes) override {
        // Host-visible (Gtt), not device-local: a forward imports its ids, positions, tree
        // parents and block tables (a few KiB). As a device-local copy each import was a staged
        // upload behind the context's transfer fence (a blocking GPU round trip per import,
        // several per forward); mapped, the upload is a memcpy (Buffer::upload). On the UMA
        // target (Strix Halo) host-visible memory is the same RAM the device-local heap is, so
        // the kernels lose nothing reading it in place. On a discrete card the block tables would
        // be read over PCIe in every attention layer: a stream-recorded staged copy is the
        // alternative there (state.md halo backlog).
        hv::Buffer d = device_copy(bytes, hv::MemoryUsage::HostVisible);
        auto b = std::make_unique<VkBuf>(this, std::move(d), bytes.size(), Tier::Gtt, false, bytes.data(),
                                         std::span<std::byte>());
        b->make_step_input();
        return b;
    }
    void refresh_step_input(const Buffer& buf) override {
        const auto* b = dynamic_cast<const VkBuf*>(&buf);
        HALO_CHECK(b != nullptr && b->backend() == this && b->step_marks() != nullptr, ErrorCode::Api,
                   "refresh_step_input: not an import_step_readonly buffer of this backend");
        HALO_CHECK(!lost(), ErrorCode::Backend, "refresh_step_input: the device is lost");
        const VkBuf::StepMarks& m = *b->step_marks();
        HALO_CHECK(m.busy == 0, ErrorCode::Kernel,
                   "refresh_step_input: {} stream(s) recorded an op that reads this step input and have not "
                   "completed it; wait() or abort() first",
                   m.busy);
        HALO_CHECK(m.pinned == 0, ErrorCode::Kernel,
                   "refresh_step_input: {} stream(s) keep a replayable recording that read this step input on the "
                   "host (PARTIAL_ROPE without replay_positions), so a replay would not see new bytes; record it "
                   "with replay_positions, or abort() that stream",
                   m.pinned);
        // Host-visible memory: a memcpy (staged behind the transfer fence only under force_staging).
        if (b->bytes() != 0) const_cast<hv::Buffer&>(b->dev()).upload(std::span(b->ro_host(), b->bytes()));
    }
    std::unique_ptr<Stream> create_stream() override { return std::make_unique<VkStream>(this, ctx_); }

    void upload(Stream& s, TensorRef dst, std::span<const std::byte> src) override {
        VkStream& st = stream(s, "upload");
        const Resolver r(this, "upload", st);
        const Ref d = r.get(dst, 1, src.size(), 1, Access::Write, "dst");
        if (src.empty()) return;
        const hv::Buffer& staging = st.stage(src);
        st.s().copy(staging, 0, d.buf->dev(), d.begin, src.size());
    }
    void download(Stream& s, TensorRef src, std::span<std::byte> dst) override {
        VkStream& st = stream(s, "download");
        const Resolver r(this, "download", st);
        const Ref o = r.get(src, 1, dst.size(), 1, Access::Read, "src");
        if (dst.empty()) return;
        st.add_download(o.buf->dev(), o.begin, dst);
    }

    [[nodiscard]] std::span<const VariantInfo> variants(OpId op, std::string_view /*form*/) const override {
        const auto i = static_cast<std::size_t>(op);
        HALO_CHECK(i < kVariants.size(), ErrorCode::Api, "variants: unknown op id {}", i);
        if (op == OpId::Gemv) return kGemvVariants;  // default + the opt-in repacked-weights variant
        return std::span<const VariantInfo>(&kVariants[i], 1);
    }

    // ---- ops -----------------------------------------------------------------------------

    void get_rows(Stream& s, const GetRowsArgs& a) override {
        VkStream& st = stream(s, "GET_ROWS");
        check_kernel(a.kernel, OpId::GetRows);
        check_status(a.status, OpId::GetRows);
        const Resolver r(this, "GET_ROWS", st);
        const std::uint64_t rb = weight_row_bytes(a.type, a.cols);
        const Ref table = r.get(a.table, a.n_rows, rb, a.type == DType::F32 ? kF32 : 1, Access::Read, "table");
        const Ref ids = r.get(a.ids, 1, mul_u64(a.n_ids, 4, r.op(), "ids"), 4, Access::Read, "ids");
        const Ref out = r.f32(a.out, a.n_ids, a.cols, Access::Write, "out");
        r.no_overlap(out, table);
        r.no_overlap(out, ids);
        if (a.n_ids == 0) return;
        ops_.get_rows(st.s(), hv::GetRowsArgs{a.type, table.view, a.n_rows, a.cols, ids.view, a.n_ids, out.view,
                                              st.status_word("GET_ROWS")});
    }

    void rms_norm(Stream& s, const RmsNormArgs& a) override {
        VkStream& st = stream(s, "RMS_NORM");
        check_kernel(a.kernel, OpId::RmsNorm);
        const Resolver r(this, "RMS_NORM", st);
        const Ref x = r.f32(a.x, a.rows, a.cols, Access::Read, "x");
        const Ref w = r.f32(a.w, 1, a.cols, Access::Read, "w");
        const Ref out = r.f32(a.out, a.rows, a.cols, Access::Write, "out");
        r.no_overlap(out, x);
        r.no_overlap(out, w);
        if (a.rows == 0) return;
        ops_.rms_norm(st.s(), x.view, w.view, out.view, a.rows, a.cols, a.eps);
    }

    void add_rms_norm(Stream& s, const AddRmsNormArgs& a) override {
        VkStream& st = stream(s, "ADD_RMS_NORM");
        check_kernel(a.kernel, OpId::AddRmsNorm);
        const Resolver r(this, "ADD_RMS_NORM", st);
        const Ref x = r.f32(a.a, a.rows, a.cols, Access::Read, "a");
        const Ref y = r.f32(a.b, a.rows, a.cols, Access::Read, "b");
        const Ref h = r.f32(a.h, a.rows, a.cols, Access::Write, "h");
        const Ref w = r.f32(a.w, 1, a.cols, Access::Read, "w");
        const Ref out = r.f32(a.out, a.rows, a.cols, Access::Write, "out");
        r.no_overlap(h, x, true);
        r.no_overlap(h, y);
        r.no_overlap(h, w);
        r.no_overlap(out, x);
        r.no_overlap(out, y);
        r.no_overlap(out, h);
        r.no_overlap(out, w);
        if (a.rows == 0) return;
        ops_.add_rms_norm(st.s(), hv::AddRmsNormArgs{x.view, y.view, h.view, w.view, out.view, a.rows, a.cols, a.eps});
    }

    void gemv(Stream& s, const GemvArgs& a) override {
        VkStream& st = stream(s, "MATMUL");
        const bool repacked = a.kernel.variant_id == kGemvRepacked;
        if (!repacked) check_kernel(a.kernel, OpId::Gemv);
        const Resolver r(this, "MATMUL", st);
        // Before the norm_w / gates operand checks below, which size y for the plain gemv.
        HALO_CHECK(!a.swiglu || (a.norm_w.empty() && a.gates.n_v == 0), ErrorCode::Unsupported,
                   "MATMUL: the SwiGLU epilogue cannot be combined with a fused norm or the GDN gates epilogue");
        hv::GemvArgs g = resolve_gemv(r, a, true);
        if (!a.norm_w.empty()) {
            HALO_CHECK(!repacked, ErrorCode::Unsupported, "MATMUL: a fused norm cannot be combined with the repacked variant");
            const Ref nw = r.f32(a.norm_w, 1, a.cols, Access::Read, "norm_w");
            r.no_overlap(r.f32(a.y, a.n_vec, a.rows, Access::Write, "y"), nw);
            g.norm_w = nw.view;
            g.norm_eps = a.norm_eps;
        }
        if (a.gates.n_v != 0) {
            const Ref dt = r.f32(a.gates.dt_bias, 1, a.gates.n_v, Access::Read, "gates.dt_bias");
            const Ref ga = r.f32(a.gates.a, 1, a.gates.n_v, Access::Read, "gates.a");
            const Ref y = r.f32(a.y, a.n_vec, a.rows, Access::Write, "y");
            r.no_overlap(y, dt);
            r.no_overlap(y, ga);
            g.gate_n_v = a.gates.n_v;
            g.gate_dt_bias = dt.view;
            g.gate_ssm_a = ga.view;
        }
        if (a.n_vec == 0 || a.rows == 0) return;
        if (repacked)
            ops_.gemv_repacked(st.s(), g);
        else
            ops_.gemv(st.s(), g);
    }

    void gdn_gates(Stream& s, const GdnGateArgs& a) override {
        VkStream& st = stream(s, "GDN_GATES");
        check_kernel(a.kernel, OpId::GdnGates);
        const Resolver r(this, "GDN_GATES", st);
        const std::uint32_t T = a.n_tokens, nv = a.n_heads;
        const Ref alpha = r.f32(a.alpha, T, nv, Access::Read, "alpha");
        const Ref beta = r.f32(a.beta, T, nv, Access::Read, "beta");
        const Ref dt = r.f32(a.dt_bias, 1, nv, Access::Read, "dt_bias");
        const Ref av = r.f32(a.a, 1, nv, Access::Read, "a");
        const Ref g = r.f32(a.g_out, T, nv, Access::Write, "g_out");
        const Ref bo = r.f32(a.beta_out, T, nv, Access::Write, "beta_out");
        for (const Ref* o : {&g, &bo}) {
            r.no_overlap(*o, alpha);
            r.no_overlap(*o, beta);
            r.no_overlap(*o, dt);
            r.no_overlap(*o, av);
        }
        r.no_overlap(g, bo);
        if (T == 0 || nv == 0) return;
        ops_.gdn_gates(st.s(), hv::GdnGateArgs{beta.view, alpha.view, dt.view, av.view, bo.view, g.view, T, nv});
    }

    void conv1d_silu(Stream& s, const Conv1dArgs& a) override {
        VkStream& st = stream(s, "CONV1D_SHORT");
        check_kernel(a.kernel, OpId::Conv1dSilu);
        const Resolver r(this, "CONV1D_SHORT", st);
        HALO_CHECK(a.kernel_size > 0, ErrorCode::Kernel, "CONV1D_SHORT: kernel_size is 0");
        HALO_CHECK(a.kernel_size <= kMaxConvK, ErrorCode::Unsupported, "CONV1D_SHORT: kernel {} exceeds the vulkan limit {}",
                   a.kernel_size, kMaxConvK);
        const std::uint32_t T = a.n_tokens, C = a.channels, K = a.kernel_size;
        const Ref x = r.f32(a.x, T, C, Access::Read, "x");
        const Ref w = r.f32(a.weight, C, K, Access::Read, "weight");
        const Ref out = r.f32(a.out, T, C, Access::Write, "out");
        const std::uint64_t state_floats = mul_u64(K - 1, C, r.op(), "conv_state");
        r.no_overlap(out, x);
        r.no_overlap(out, w);
        if (a.ring) {
            // ADR-001 §5.3: conv_state is the whole slab of P dense conv states; the kernel
            // derives input/final/slot addresses from the ring.
            const Ref slab = r.f32(a.conv_state, a.ring->p, state_floats, Access::Write, "conv_state slab");
            HALO_CHECK(a.state_slots.empty(), ErrorCode::Kernel,
                       "CONV1D_SHORT: with a state ring, state_slots is derived from the slab and must be empty");
            r.no_overlap(out, slab);
            r.no_overlap(slab, x);
            r.no_overlap(slab, w);
            HALO_CHECK(a.ring->live_word.empty() || K >= 2, ErrorCode::Kernel,
                       "CONV1D_SHORT: a kernel_size 1 conv has no state; ring.live_word needs kernel_size >= 2");
            const hv::BufferView live_word = ring_live_word(r, *a.ring);
            if (T == 0 || C == 0) return;
            hv::Conv1dArgs c;
            c.x = x.view;
            c.weight = w.view;
            if (state_floats > 0) c.conv_state = slab.view;
            c.out = out.view;
            c.n_tokens = T;
            c.channels = C;
            c.kernel = K;
            c.n_slots = a.n_slots;
            c.ring = hv::GdnRing{a.ring->p, a.ring->live};
            if (!live_word.empty()) {
                c.live_word = live_word;
                c.live_status = st.status_word("CONV1D_SHORT");
            }
            ops_.causal_conv1d_silu(st.s(), c);
            return;
        }
        const Ref cs = r.f32(a.conv_state, K - 1, C, Access::Write, "conv_state");
        const std::uint64_t slot_floats = mul_u64(mul_u64(a.n_slots, K - 1, r.op(), "slots"), C, r.op(), "slots");
        const Ref sl = r.f32(a.state_slots, 1, slot_floats, Access::Write, "state_slots");
        HALO_CHECK(cs.extent == 0 || cs.stride == std::uint64_t{C} * kF32, ErrorCode::Kernel,
                   "CONV1D_SHORT: conv_state must be dense");
        r.no_overlap(out, cs);
        r.no_overlap(out, sl);
        r.no_overlap(cs, x);
        r.no_overlap(cs, w);
        r.no_overlap(sl, x);
        r.no_overlap(sl, w);
        r.no_overlap(sl, cs);
        if (T == 0 || C == 0) return;
        hv::Conv1dArgs c;
        c.x = x.view;
        c.weight = w.view;
        c.conv_state = cs.view;
        c.out = out.view;
        c.state_slots = slot_floats > 0 ? sl.view : hv::BufferView();
        c.n_tokens = T;
        c.channels = C;
        c.kernel = K;
        c.n_slots = slot_floats > 0 ? a.n_slots : 0;
        ops_.causal_conv1d_silu(st.s(), c);
    }

    void gated_delta_rule(Stream& s, const GdnArgs& a) override {
        VkStream& st = stream(s, "GATED_DELTANET");
        check_kernel(a.kernel, OpId::GatedDeltaRule);
        check_status(a.status, OpId::GatedDeltaRule);
        const Resolver r(this, "GATED_DELTANET", st);
        HALO_CHECK(a.mapping == GdnHeadMapping::Tiled, ErrorCode::Unsupported,
                   "GATED_DELTANET: the vulkan kernels implement the GGUF tiled head mapping only");
        HALO_CHECK(a.d_k <= options_.ops.gdn_max_dk, ErrorCode::Unsupported, "GATED_DELTANET: d_k {} exceeds the vulkan limit {}",
                   a.d_k, options_.ops.gdn_max_dk);
        const bool chunked = a.form == GdnForm::Chunked;
        if (chunked) {
            HALO_CHECK(a.chunk_size >= 1, ErrorCode::Kernel, "GATED_DELTANET: chunk_size is 0");
            HALO_CHECK(a.chunk_size <= kMaxGdnChunk, ErrorCode::Unsupported,
                       "GATED_DELTANET: chunk_size {} exceeds the vulkan limit {}", a.chunk_size, kMaxGdnChunk);
        }
        const std::uint32_t T = a.n_tokens;
        const std::uint64_t qk_cols = std::uint64_t{a.n_k} * a.d_k;
        const std::uint64_t v_cols = std::uint64_t{a.n_v} * a.d_v;
        const std::uint64_t state_floats = mul_u64(mul_u64(a.n_v, a.d_k, r.op(), "state"), a.d_v, r.op(), "state");
        const Ref q = r.f32(a.q, T, qk_cols, Access::Read, "q");
        const Ref k = r.f32(a.k, T, qk_cols, Access::Read, "k");
        const Ref v = r.f32(a.v, T, v_cols, Access::Read, "v");
        const Ref g = r.f32(a.g, T, a.n_v, Access::Read, "g");
        const Ref beta = r.f32(a.beta, T, a.n_v, Access::Read, "beta");
        const Ref out = r.f32(a.out, T, v_cols, Access::Write, "out");
        if (a.ring) {
            // ADR-001 §5.3: state is the whole slab of P dense states; the kernel derives
            // the input (slab[live]), final state and rollback slots from the ring.
            const Ref slab = r.f32(a.state, a.ring->p, state_floats, Access::Write, "state slab");
            HALO_CHECK(a.state_slots.empty(), ErrorCode::Kernel,
                       "GATED_DELTANET: with a state ring, state_slots is derived from the slab and must be empty");
            for (const Ref* i : {&q, &k, &v, &g, &beta}) r.no_overlap(slab, *i);
            r.no_overlap(out, slab);
            HALO_CHECK(a.ring->live_word.empty() || !chunked, ErrorCode::Unsupported,
                       "GATED_DELTANET: the chunked form has no replay form (ring.live_word must be empty)");
            const hv::BufferView live_word = ring_live_word(r, *a.ring);
            if (T == 0) return;
            hv::GdnDecodeArgs d;
            d.q = q.view;
            d.k = k.view;
            d.v = v.view;
            d.g = g.view;
            d.beta = beta.view;
            d.state = slab.view;
            d.out = out.view;
            d.n_v = a.n_v;
            d.n_k = a.n_k;
            d.d_k = a.d_k;
            d.d_v = a.d_v;
            d.n_tokens = T;
            d.n_slots = a.n_slots;
            d.qk_l2norm = a.qk_l2norm;
            d.q_scale = a.q_scale;
            d.ring = hv::GdnRing{a.ring->p, a.ring->live};
            if (!live_word.empty()) {
                d.live_word = live_word;
                d.live_status = st.status_word("GATED_DELTANET");
            }
            if (!chunked) {
                ops_.gated_delta_rule_decode(st.s(), d);
                return;
            }
            hv::GdnChunkedArgs c;
            c.gdn = d;
            c.chunk_size = a.chunk_size;
            c.workspace = st.scratch(hv::gdn_chunked_workspace_bytes(d, a.chunk_size));
            c.status = st.status_word("GATED_DELTANET (chunked)");
            ops_.gated_delta_rule_chunked(st.s(), c);
            return;
        }
        const Ref stt = r.f32(a.state, 1, state_floats, Access::Write, "state");
        const std::uint64_t slot_floats = mul_u64(a.n_slots, state_floats, r.op(), "slots");
        const Ref sl = r.f32(a.state_slots, 1, slot_floats, Access::Write, "state_slots");
        for (const Ref* o : {&stt, &sl, &out}) {
            for (const Ref* i : {&q, &k, &v, &g, &beta}) r.no_overlap(*o, *i);
        }
        r.no_overlap(out, stt);
        r.no_overlap(out, sl);
        r.no_overlap(sl, stt);
        if (T == 0) return;
        hv::GdnDecodeArgs d;
        d.q = q.view;
        d.k = k.view;
        d.v = v.view;
        d.g = g.view;
        d.beta = beta.view;
        d.state = stt.view;
        d.state_slots = slot_floats > 0 ? sl.view : hv::BufferView();
        d.out = out.view;
        d.n_v = a.n_v;
        d.n_k = a.n_k;
        d.d_k = a.d_k;
        d.d_v = a.d_v;
        d.n_tokens = T;
        d.n_slots = slot_floats > 0 ? a.n_slots : 0;
        d.qk_l2norm = a.qk_l2norm;
        d.q_scale = a.q_scale;
        if (!chunked) {
            ops_.gated_delta_rule_decode(st.s(), d);
            return;
        }
        hv::GdnChunkedArgs c;
        c.gdn = d;
        c.chunk_size = a.chunk_size;
        c.workspace = st.scratch(hv::gdn_chunked_workspace_bytes(d, a.chunk_size));
        c.status = st.status_word("GATED_DELTANET (chunked)");
        ops_.gated_delta_rule_chunked(st.s(), c);
    }

    void gated_rms_norm(Stream& s, const GatedNormArgs& a) override {
        VkStream& st = stream(s, "GATED_NORM");
        check_kernel(a.kernel, OpId::GatedRmsNorm);
        const Resolver r(this, "GATED_NORM", st);
        const Ref x = r.f32(a.x, a.rows, a.cols, Access::Read, "x");
        const Ref z = r.f32(a.z, a.rows, a.cols, Access::Read, "z");
        const Ref w = r.f32(a.w, 1, a.cols, Access::Read, "w");
        const Ref out = r.f32(a.out, a.rows, a.cols, Access::Write, "out");
        r.no_overlap(out, x);
        r.no_overlap(out, z);
        r.no_overlap(out, w);
        if (a.rows == 0) return;
        ops_.gated_rms_norm(st.s(), hv::GatedNormArgs{x.view, z.view, w.view, out.view, a.rows, a.cols, a.eps});
    }

    void partial_rope(Stream& s, const RopeArgs& a) override {
        VkStream& st = stream(s, "PARTIAL_ROPE");
        check_kernel(a.kernel, OpId::PartialRope);
        const Resolver r(this, "PARTIAL_ROPE", st);
        HALO_CHECK(a.n_heads > 0, ErrorCode::Kernel, "PARTIAL_ROPE: n_heads is 0");
        const std::uint64_t hs = a.head_stride == 0 ? a.head_dim : a.head_stride;
        HALO_CHECK(hs >= a.head_dim, ErrorCode::Kernel, "PARTIAL_ROPE: head_stride {} < head_dim {}", hs, a.head_dim);
        const std::uint64_t row_cols = (std::uint64_t{a.n_heads} - 1) * hs + a.head_dim;
        const Ref x = r.f32(a.x, a.n_tokens, row_cols, Access::Write, "x");
        const Ref pos = r.get(a.positions, 1, mul_u64(a.n_tokens, 4, r.op(), "positions"), 4, Access::Read, "positions");
        r.no_overlap(x, pos);
        if (a.n_tokens == 0) return;
        // Checked here too (Ops::partial_rope_neox checks them again) so no table is built for a bad call.
        HALO_CHECK(a.rot_dims > 0 && a.rot_dims % 2 == 0 && a.rot_dims <= a.head_dim, ErrorCode::Kernel,
                   "PARTIAL_ROPE: rot_dims {} must be even, > 0 and <= head_dim {}", a.rot_dims, a.head_dim);
        // The cos/sin table is the CPU op's own fp32 angles evaluated in double on the host
        // (vulkan::rope_cos_sin_table), so the kernel is bit-identical to cpu::partial_rope_neox.
        // The positions are checked on the host, so they must be a read-only host import.
        HALO_CHECK(pos.buf->ro_host() != nullptr, ErrorCode::Unsupported,
                   "PARTIAL_ROPE: the vulkan backend checks the positions on the host; positions must be a "
                   "read-only host import (import_host_readonly or import_step_readonly)");
        std::vector<std::int32_t> p(a.n_tokens);
        std::memcpy(p.data(), pos.buf->ro_host() + pos.begin, p.size() * 4);
        // Without a replay range the recording bakes these positions in (the table's size, or a staged
        // per-step table, and no status word): a refreshed positions buffer would be silently wrong.
        if (a.replay_positions == 0) st.note_host_read(*pos.buf);
        hv::RopeArgs ra;
        ra.x = x.view;
        // Positions in [0, kRopeTableMaxBytes / row) read their rows on the device from a table of
        // positions 0..rows-1 built once per (rot_dims, theta): nothing per step is baked into the
        // recording (next.md step 4). Others get a per-step table staged in the stream, except a replayable
        // call (RopeArgs::replay_positions), which never stages: it throws Unsupported past the cap instead.
        const auto [lo, hi] = std::ranges::minmax(p);
        const std::uint64_t row_bytes = std::uint64_t{a.rot_dims} * 4;
        // A replayable call (RopeArgs::replay_positions) sizes the table for every position a replay may
        // write into the positions buffer, not just this call's: the shader leaves a token past the
        // recorded table untouched, and the per-step staged table bakes these positions in.
        std::uint64_t need = std::uint64_t(std::int64_t{hi} + 1);
        if (a.replay_positions > 0) {
            for (std::size_t t = 0; t < p.size(); ++t) {
                HALO_CHECK(p[t] >= 0 && std::uint32_t(p[t]) < a.replay_positions, ErrorCode::Kernel,
                           "PARTIAL_ROPE: position {} of token {} is outside the replay range [0, {})", p[t], t,
                           a.replay_positions);
            }
            HALO_CHECK(std::uint64_t{a.replay_positions} * row_bytes <= kRopeTableMaxBytes, ErrorCode::Unsupported,
                       "PARTIAL_ROPE: replay range of {} positions at rot_dims {} is past the {}-byte indexed table cap",
                       a.replay_positions, a.rot_dims, kRopeTableMaxBytes);
            need = a.replay_positions;
        }
        if (lo >= 0 && need * row_bytes <= kRopeTableMaxBytes) {
            const RopeTable& t = rope_table(a.rot_dims, a.theta, static_cast<std::uint32_t>(need));
            ra.cos_sin = *t.buf;
            st.hold(t.buf);  // an outgrown table is freed only once no recording binds it
            ra.table_rows = t.rows;
            ra.positions = pos.view;
            // A replayable recording gets a status word: a replay may rewrite the positions past what the
            // host checked here, and the shader flags one outside the table (k_status_bad_index) instead of
            // skipping it silently. Read at this stream's wait(), and again at the wait() after each
            // Stream::replay() of a kept recording. Other calls had every
            // position checked above and skip it (status words share chunk buffers: each costs barriers).
            if (a.replay_positions > 0) ra.status = st.status_word("PARTIAL_ROPE");
        } else {
            const std::vector<float> table = hv::rope_cos_sin_table(p, a.rot_dims, a.theta);
            ra.cos_sin = st.stage(std::as_bytes(std::span(table)));
        }
        ra.n_tokens = a.n_tokens;
        ra.n_heads = a.n_heads;
        ra.head_dim = a.head_dim;
        ra.rot_dims = a.rot_dims;
        ra.head_stride = a.head_stride;
        ops_.partial_rope_neox(st.s(), ra);
    }

    void kv_write(Stream& s, const KvWriteArgs& a) override {
        VkStream& st = stream(s, "KV_WRITE");
        check_kernel(a.kernel, OpId::KvWrite);
        check_status(a.status, OpId::KvWrite);
        const Resolver r(this, "KV_WRITE", st);
        // Replay form (KvWriteArgs::start_row): the device reads the start word when the dispatch runs and
        // the table is bound for replay_rows rows; the host checks the word's value at record time, and
        // the op's status word (read at every wait(), replays included) flags a replayed start past it.
        const bool replay = !a.start_row.empty();
        HALO_CHECK(replay == (a.replay_rows > 0), ErrorCode::Kernel,
                   "KV_WRITE: start_row and replay_rows go together (start_row {}, replay_rows {})",
                   replay ? "set" : "empty", a.replay_rows);
        Ref sr;
        if (replay) {
            HALO_CHECK(a.start == 0, ErrorCode::Kernel, "KV_WRITE: with start_row the start is read from it; start must be 0, got {}",
                       a.start);
            sr = r.get(a.start_row, 1, 4, 4, Access::Read, "start_row");
            HALO_CHECK(sr.buf->ro_host() != nullptr, ErrorCode::Unsupported,
                       "KV_WRITE: the vulkan backend checks the start row on the host; start_row must be a read-only "
                       "host import (import_host_readonly or import_step_readonly)");
            std::int32_t s0 = 0;
            std::memcpy(&s0, sr.buf->ro_host() + sr.begin, 4);
            HALO_CHECK(s0 >= 0 && std::uint64_t(s0) + a.n_tokens <= a.replay_rows, ErrorCode::Kernel,
                       "KV_WRITE: start row {} + {} tokens is outside the replay range [0, {})", s0, a.n_tokens, a.replay_rows);
        }
        const std::uint64_t end = replay ? std::uint64_t{a.replay_rows} : std::uint64_t{a.start} + a.n_tokens;
        const PoolRefs p = pool_refs(r, a.kv_pool, a.block_table, a.n_pool_blocks, a.n_layers, a.layer, a.block_tokens, a.kv_dim,
                                     a.n_block_table, end, Access::Write, a.kv_type);
        const Ref k = r.f32(a.k, a.n_tokens, a.kv_dim, Access::Read, "k");
        const Ref v = r.f32(a.v, a.n_tokens, a.kv_dim, Access::Read, "v");
        r.no_overlap(p.pool, k);
        r.no_overlap(p.pool, v);
        if (replay) r.no_overlap(p.pool, sr);
        if (a.n_tokens == 0) return;
        // The KV pool is a device-resident State-arena buffer (ADR-001 §5.2, WS-BI-2): the
        // kernel's writes stay on the device; there is no import write-back to track.
        hv::KvWriteArgs w;
        w.kv_pool = p.pool.view;
        w.n_pool_blocks = a.n_pool_blocks;
        w.n_layers = a.n_layers;
        w.layer = a.layer;
        w.block_tokens = a.block_tokens;
        w.kv_dim = a.kv_dim;
        w.block_table = p.table.view;
        w.start = a.start;
        w.n_tokens = a.n_tokens;
        w.k = k.view;
        w.v = v.view;
        w.status = st.status_word("KV_WRITE");
        w.kv_type = to_vk_kv_type(a.kv_type);
        if (replay) {
            w.start_row = sr.view;
            w.start_row.bytes = 4;  // the device reads exactly the one word
            w.rows_cap = a.replay_rows;
        }
        ops_.kv_write(st.s(), w);
    }

    void attention(Stream& s, const AttentionArgs& a) override {
        VkStream& st = stream(s, "ATTENTION");
        check_kernel(a.kernel, OpId::Attention);
        check_status(a.status, OpId::Attention);
        const Resolver r(this, "ATTENTION", st);
        HALO_CHECK(a.n_head > 0 && a.n_kv_head > 0 && a.n_head % a.n_kv_head == 0, ErrorCode::Kernel,
                   "ATTENTION: n_head {} / n_kv_head {}", a.n_head, a.n_kv_head);
        const std::uint64_t hd = a.head_dim, T = a.n_tokens;
        const std::uint64_t kvd = std::uint64_t{a.n_kv_head} * hd;
        const std::uint64_t qhs = a.q_head_stride == 0 ? hd : a.q_head_stride;
        HALO_CHECK(qhs >= hd, ErrorCode::Kernel, "ATTENTION: q_head_stride {} < head_dim {}", qhs, hd);
        const std::uint64_t q_cols = (std::uint64_t{a.n_head} - 1) * qhs + hd;
        // Replay form (AttentionArgs::q_offset_word): the device reads the length word when the dispatch runs and
        // the table is bound for replay_rows rows; the host checks the word's value at record time, and the op's
        // status word (read at every wait(), replays included) flags a replayed length past it.
        const bool replay = !a.q_offset_word.empty();
        HALO_CHECK(replay == (a.replay_rows > 0), ErrorCode::Kernel,
                   "ATTENTION: q_offset_word and replay_rows go together (q_offset_word {}, replay_rows {})",
                   replay ? "set" : "empty", a.replay_rows);
        Ref qw;
        if (replay) {
            HALO_CHECK(a.q_offset == 0, ErrorCode::Kernel,
                       "ATTENTION: with q_offset_word the q_offset is read from it; q_offset must be 0, got {}", a.q_offset);
            HALO_CHECK(a.tree_parent.empty(), ErrorCode::Unsupported,
                       "ATTENTION: tree attention has no replay form (q_offset_word must be empty)");
            qw = r.get(a.q_offset_word, 1, 4, 4, Access::Read, "q_offset_word");
            HALO_CHECK(qw.buf->ro_host() != nullptr, ErrorCode::Unsupported,
                       "ATTENTION: the vulkan backend checks the history length on the host; q_offset_word must be a "
                       "read-only host import (import_host_readonly or import_step_readonly)");
            std::int32_t s0 = 0;
            std::memcpy(&s0, qw.buf->ro_host() + qw.begin, 4);
            HALO_CHECK(s0 >= 0 && std::uint64_t(s0) + T <= a.replay_rows, ErrorCode::Kernel,
                       "ATTENTION: history length {} is outside [0, replay_rows {} - n_tokens {}]", s0, a.replay_rows, T);
        }
        const std::uint64_t rows = replay ? std::uint64_t{a.replay_rows} : std::uint64_t{a.q_offset} + T;
        HALO_CHECK(kvd <= std::numeric_limits<std::uint32_t>::max(), ErrorCode::Kernel, "ATTENTION: kv_dim overflows");
        const PoolRefs p = pool_refs(r, a.kv_pool, a.block_table, a.n_pool_blocks, a.n_layers, a.layer, a.block_tokens,
                                     static_cast<std::uint32_t>(kvd), a.n_block_table, rows, Access::Read, a.kv_type);
        const Ref q = r.f32(a.q, T, q_cols, Access::Read, "q");
        const Ref out = r.f32(a.out, T, std::uint64_t{a.n_head} * hd, Access::Write, "out");
        r.no_overlap(out, q);
        r.no_overlap(out, p.pool);
        r.no_overlap(out, p.table);
        // (The length word cannot overlap out here: it must be a read-only host import, and out is written.)
        Ref tree_parent;
        if (!a.tree_parent.empty()) {
            tree_parent = r.get(a.tree_parent, 1, mul_u64(T, 4, r.op(), "tree_parent"), 4, Access::Read, "tree_parent");
            r.no_overlap(out, tree_parent);
        }
        if (T == 0) return;
        hv::AttentionArgs at;
        at.tree_parent = tree_parent.view;
        at.q = q.view;
        at.q_head_stride = a.q_head_stride;
        at.kv_pool = p.pool.view;
        at.n_pool_blocks = a.n_pool_blocks;
        at.n_layers = a.n_layers;
        at.layer = a.layer;
        at.block_tokens = a.block_tokens;
        at.block_table = p.table.view;
        at.n_head = a.n_head;
        at.n_kv_head = a.n_kv_head;
        at.head_dim = a.head_dim;
        at.n_tokens = a.n_tokens;
        at.q_offset = a.q_offset;
        at.scale = a.scale;
        at.out = out.view;
        at.status = st.status_word("ATTENTION");
        at.kv_type = to_vk_kv_type(a.kv_type);
        if (replay) {
            at.q_offset_word = qw.view;
            at.q_offset_word.bytes = 4;  // the device reads exactly the one word
            at.rows_cap = a.replay_rows;
        }
        ops_.attention(st.s(), at);
    }

    void swiglu(Stream& s, const EltwiseArgs& a) override { eltwise(s, a, OpId::Swiglu); }
    void mul_sigmoid(Stream& s, const EltwiseArgs& a) override { eltwise(s, a, OpId::MulSigmoid); }
    void add(Stream& s, const EltwiseArgs& a) override { eltwise(s, a, OpId::Add); }

    void lm_head(Stream& s, const LmHeadArgs& a) override {
        VkStream& st = stream(s, "LM_HEAD");
        check_kernel(a.kernel, OpId::LmHead);
        check_kernel(a.gemv.kernel, OpId::LmHead);
        check_status(a.status, OpId::LmHead);
        const Resolver r(this, "LM_HEAD", st);
        const GemvArgs& g = a.gemv;
        HALO_CHECK(g.norm_w.empty(), ErrorCode::Unsupported, "LM_HEAD: a fused norm is not supported");
        HALO_CHECK(g.gates.n_v == 0, ErrorCode::Unsupported, "LM_HEAD: the GDN gates epilogue is not supported");
        HALO_CHECK(!g.swiglu, ErrorCode::Unsupported, "LM_HEAD: the SwiGLU epilogue is not supported");
        const hv::GemvArgs hg = resolve_gemv(r, g, !g.y.empty());
        const Ref w = r.get(g.w, g.rows, weight_row_bytes(g.wtype, g.cols), g.wtype == DType::F32 ? kF32 : 1, Access::Read, "w");
        const Ref x = r.f32(g.x, g.n_vec, g.cols, Access::Read, "x");
        const Ref y = g.y.empty() ? Ref{} : r.f32(g.y, g.n_vec, g.rows, Access::Write, "logits");
        const Ref res =
            r.get(a.result, 1, mul_u64(g.n_vec, kArgmaxResultBytes, r.op(), "result"), 4, Access::Write, "result");
        for (const Ref* o : {&y, &res}) {
            r.no_overlap(*o, x);
            r.no_overlap(*o, w);
        }
        r.no_overlap(res, y);
        Ref ids{};
        if (!a.ids.empty()) {
            ids = r.get(a.ids, 1, mul_u64(g.n_vec, 4, r.op(), "ids"), 4, Access::Write, "ids");
            for (const Ref* o : {&x, &w, &y, &res}) r.no_overlap(ids, *o);
        }
        HALO_CHECK(a.ids_slots.empty() == a.ids_scatter.empty() && (a.ids_scatter.empty() || !a.ids.empty()), ErrorCode::Api,
                   "LM_HEAD: ids_slots and ids_scatter go together, and only with ids");
        Ref slots{}, scat{};
        if (!a.ids_scatter.empty()) {
            // The whole view is an output (a writable import is mirrored back over all of it).
            const std::uint64_t scat_bytes = a.ids_scatter.view_bytes() / 4 * 4;
            HALO_CHECK(scat_bytes >= 4, ErrorCode::Api, "LM_HEAD: ids_scatter of {} bytes holds no int32",
                       a.ids_scatter.view_bytes());
            slots = r.get(a.ids_slots, 1, mul_u64(g.n_vec, 4, r.op(), "ids_slots"), 4, Access::Read, "ids_slots");
            scat = r.get(a.ids_scatter, 1, scat_bytes, 4, Access::Write, "ids_scatter");
            for (const Ref* o : std::initializer_list<const Ref*>{&x, &w, &y, &res, &ids, &slots}) r.no_overlap(scat, *o);
            // ids_slots is read in the dispatch that writes ids (and after result/logits): no aliasing.
            for (const Ref* o : std::initializer_list<const Ref*>{&y, &res, &ids}) r.no_overlap(*o, slots);
        }
        Ref map{};
        if (!a.id_map.empty()) {
            HALO_CHECK(!a.ids.empty(), ErrorCode::Api, "LM_HEAD: id_map only goes with ids");
            map = r.get(a.id_map, 1, mul_u64(g.rows, 4, r.op(), "id_map"), 4, Access::Read, "id_map");
            for (const Ref* o : std::initializer_list<const Ref*>{&y, &res, &ids, &scat}) r.no_overlap(*o, map);
        }
        if (g.n_vec == 0 || g.rows == 0) return;
        hv::LmHeadArgs l;
        l.gemv = hg;
        l.workspace = st.scratch(ops_.lm_head_workspace_bytes(g.rows, g.n_vec, g.y.empty()));
        l.result = res.view;
        l.valid_rows = a.valid_rows;
        if (!a.ids.empty()) l.ids = ids.view;
        if (!a.ids_scatter.empty()) {
            l.ids_slots = slots.view;
            l.ids_scatter = scat.view;
        }
        if (!a.id_map.empty()) l.id_map = map.view;
        ops_.lm_head(st.s(), l);
    }

    void argmax(Stream& s, const ArgmaxArgs& a) override {
        VkStream& st = stream(s, "ARGMAX_FUSED");
        check_kernel(a.kernel, OpId::Argmax);
        check_status(a.status, OpId::Argmax);
        const Resolver r(this, "ARGMAX_FUSED", st);
        const Ref l = r.f32(a.logits, a.n_vec, a.n, Access::Read, "logits");
        const Ref res = r.get(a.result, 1, mul_u64(a.n_vec, kArgmaxResultBytes, r.op(), "result"), 4, Access::Write, "result");
        r.no_overlap(res, l);
        if (a.n_vec == 0 || a.n == 0) return;
        const std::uint64_t sb = ops_.argmax_scratch_bytes(a.n);
        const hv::BufferView scratch = st.scratch(sb * a.n_vec);
        for (std::uint32_t i = 0; i < a.n_vec; ++i) {
            ops_.argmax(st.s(), hv::BufferView(l.buf->dev(), l.begin + i * l.stride, std::uint64_t{a.n} * kF32), a.n,
                        hv::BufferView(*scratch.buffer, i * sb, sb),
                        hv::BufferView(res.buf->dev(), res.begin + std::uint64_t{i} * kArgmaxResultBytes, kArgmaxResultBytes));
        }
    }

    void top_k(Stream& s, const TopKArgs& a) override {
        VkStream& st = stream(s, "TOP_K");
        check_kernel(a.kernel, OpId::TopK);
        check_status(a.status, OpId::TopK);
        const Resolver r(this, "TOP_K", st);
        const Ref l = r.f32(a.logits, a.n_vec, a.n, Access::Read, "logits");
        const Ref ids = r.get(a.ids, a.n_vec, mul_u64(a.k, 4, r.op(), "ids"), 4, Access::Write, "ids");
        const Ref vals = r.f32(a.values, a.n_vec, a.k, Access::Write, "values");
        r.no_overlap(ids, l);
        r.no_overlap(vals, l);
        r.no_overlap(ids, vals);
        HALO_CHECK(a.k <= kMaxTopK, ErrorCode::Unsupported, "TOP_K: k {} exceeds the vulkan limit {}", a.k, kMaxTopK);
        if (a.n_vec == 0) return;
        hv::TopKArgs t;
        t.logits = l.view;
        t.n = a.n;
        t.k = a.k;
        t.n_vec = a.n_vec;
        const std::uint64_t ws = hv::topk_workspace_bytes(a.n, a.k, a.n_vec);
        if (ws > 0) t.workspace = st.scratch(ws);
        t.ids = ids.view;
        t.values = vals.view;
        t.status = st.status_word("TOP_K");
        ops_.top_k(st.s(), t);
    }

    void copy(Stream& s, const CopyArgs& a) override {
        VkStream& st = stream(s, "COPY");
        check_kernel(a.kernel, OpId::Copy);
        const Resolver r(this, "COPY", st);
        const Ref src = r.get(a.src, 1, a.bytes, 1, Access::Read, "src");
        const Ref dst = r.get(a.dst, 1, a.bytes, 1, Access::Write, "dst");
        r.no_overlap(dst, src);
        if (a.bytes == 0) return;
        st.s().copy(src.buf->dev(), src.begin, dst.buf->dev(), dst.begin, a.bytes);
    }

    // ---- adapter internals ------------------------------------------------------------------

    /// Keeps `held` until the backend goes away (VkStream::release_held on a hung device).
    void keep_for_hung_device(std::vector<std::shared_ptr<const hv::Buffer>>& held) {
        hung_held_.insert(hung_held_.end(), std::make_move_iterator(held.begin()), std::make_move_iterator(held.end()));
    }

    /// vulkan_rope_table_stats (vulkan_adapter.h).
    [[nodiscard]] VulkanRopeTableStats rope_table_stats() const noexcept {
        VulkanRopeTableStats r;
        r.live = rope_tables_.size();
        for (const auto& w : retired_rope_tables_) {
            if (const auto b = w.lock()) {
                ++r.retired;
                r.retired_bytes += b->size();
            }
        }
        return r;
    }

    void register_import(VkBuf* b) { imports_.push_back(b); }
    void unregister_import(const VkBuf* b) noexcept { std::erase(imports_, b); }

private:
    VkStream& stream(Stream& s, const char* op) const {
        auto* vs = dynamic_cast<VkStream*>(&s);
        HALO_CHECK(vs != nullptr && vs->owner() == this, ErrorCode::Api, "{}: stream of another backend", op);
        return *vs;
    }

    /// PARTIAL_ROPE's indexed cos/sin table: rope_cos_sin_table(0..rows-1, rot_dims, theta).
    struct RopeTable {
        std::uint32_t rot_dims = 0;
        std::uint32_t theta_bits = 0;
        std::uint32_t rows = 0;
        std::shared_ptr<const hv::Buffer> buf;  // shared with the streams whose recordings bind it
        /// The same rows on the host, so growing copies them from here: never a read of buf, whose
        /// host-visible mapping is uncached (slow CPU reads) and, under force_staging, a staged download.
        std::vector<float> host;
    };
    /// The (rot_dims, theta) table covering positions [0, need), need <= the 64 MiB cap's row count,
    /// grown to a power of two of at least kRopeTableMinRows rows. Growing computes only the new rows
    /// and keeps the old ones (a row depends only on its own position: the same bits). An outgrown
    /// table's buffer is retired: freed as soon as no stream's recording binds it (VkStream::hold;
    /// a recording lives until its stream's wait() or abort(), or while it is kept for
    /// Stream::replay(), until the stream's next recording's wait(), abort() or the stream's end).
    const RopeTable& rope_table(std::uint32_t rot_dims, float theta, std::uint32_t need) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(theta);
        auto it = std::ranges::find_if(rope_tables_, [&](const RopeTable& t) { return t.rot_dims == rot_dims && t.theta_bits == bits; });
        if (it != rope_tables_.end() && it->rows >= need) return *it;
        const std::uint32_t max_rows = static_cast<std::uint32_t>(kRopeTableMaxBytes / (std::uint64_t{rot_dims} * 4));
        HALO_CHECK(need <= max_rows, ErrorCode::Kernel, "PARTIAL_ROPE: {} table rows past the {}-row cap", need,
                   max_rows);
        const std::uint32_t rows = std::min(std::bit_ceil(std::max(need, kRopeTableMinRows)), max_rows);
        if (it == rope_tables_.end()) it = rope_tables_.insert(rope_tables_.end(), RopeTable{rot_dims, bits, 0, {}, {}});
        const std::uint32_t kept = it->rows;  // < rows: need > kept and need <= rows
        std::vector<std::int32_t> fresh(rows - kept);
        for (std::uint32_t i = 0; i < rows - kept; ++i) fresh[i] = static_cast<std::int32_t>(kept + i);
        const std::vector<float> tail = hv::rope_cos_sin_table(fresh, rot_dims, theta);
        std::erase_if(retired_rope_tables_, [](const auto& w) { return w.expired(); });
        retired_rope_tables_.reserve(retired_rope_tables_.size() + 1);  // the push_back below can't throw
        const std::size_t old_len = it->host.size();
        it->host.insert(it->host.end(), tail.begin(), tail.end());
        // Host-visible like the per-step table it replaces: filled by a memcpy, so building it adds no transfer
        // fence to the step (VulkanBackend.StepReadonlyImportsNeedNoTransferFence).
        std::shared_ptr<const hv::Buffer> buf;
        try {
            buf = std::make_shared<const hv::Buffer>(device_copy(std::as_bytes(std::span(it->host)), hv::MemoryUsage::HostVisible));
        } catch (...) {
            it->host.resize(old_len);  // host stays rows x rot_dims, so a retry appends the same rows once
            throw;
        }
        if (it->buf) retired_rope_tables_.push_back(it->buf);  // weak: the holding streams own it
        it->buf = std::move(buf);
        it->rows = rows;
        return *it;
    }

    /// A `usage` buffer holding a copy of `bytes` (at least 4 bytes, rounded up to 4).
    hv::Buffer device_copy(std::span<const std::byte> bytes, hv::MemoryUsage usage = hv::MemoryUsage::DeviceLocal) {
        hv::Buffer d = hv::Buffer::create(ctx_, std::max<std::uint64_t>(round_up4(bytes.size()), 4), usage);
        if (!bytes.empty()) d.upload(bytes);
        return d;
    }

    hv::GemvArgs resolve_gemv(const Resolver& r, const GemvArgs& a, bool want_y) const {
        const std::uint64_t rb = weight_row_bytes(a.wtype, a.cols);
        const Ref w = r.get(a.w, a.rows, rb, a.wtype == DType::F32 ? kF32 : 1, Access::Read, "w");
        const Ref x = r.f32(a.x, a.n_vec, a.cols, Access::Read, "x");
        // The SwiGLU epilogue stores rows / 2 values per vector (silu(gate) * up of the two row halves).
        HALO_CHECK(!a.swiglu || a.rows % 2 == 0, ErrorCode::Unsupported, "{}: the SwiGLU epilogue needs an even "
                   "row count (got {})", r.op(), a.rows);
        const Ref y = want_y ? r.f32(a.y, a.n_vec, a.swiglu ? a.rows / 2 : a.rows, Access::Write, "y") : Ref{};
        r.no_overlap(y, x);
        r.no_overlap(y, w);
        hv::GemvArgs g{a.wtype, w.view, x.view, y.view, a.rows, a.cols, a.n_vec};
        g.allow_gemm = a.allow_gemm;
        g.swiglu = a.swiglu;
        return g;
    }

    struct PoolRefs {
        Ref pool, table;
    };
    PoolRefs pool_refs(const Resolver& r, const TensorRef& pool, const TensorRef& table, std::uint32_t n_pool_blocks,
                       std::uint32_t n_layers, std::uint32_t layer, std::uint32_t block_tokens, std::uint32_t kv_dim,
                       std::uint32_t n_table, std::uint64_t rows_needed, Access access, KvType kv_type) const {
        HALO_CHECK(block_tokens > 0 && n_layers > 0 && layer < n_layers, ErrorCode::Kernel,
                   "{}: block_tokens {} / layer {} of {}", r.op(), block_tokens, layer, n_layers);
        PoolRefs p;
        // Bytes per K (or V) row in the pool's format (fp32: kv_dim floats; see backend::KvType).
        const std::uint64_t row_bytes = kv_row_bytes(kv_type, kv_dim);
        const std::uint64_t block_bytes =
            mul_u64(mul_u64(mul_u64(n_layers, 2, r.op(), "pool"), block_tokens, r.op(), "pool"), row_bytes, r.op(), "pool");
        // Not dirty-tracked: the pool is a device-resident State-arena buffer (ADR-001 §5.2,
        // WS-BI-2 stage 2), so its writes never mirror back to host memory.
        p.pool = r.get(pool, n_pool_blocks, block_bytes, kF32, access, "kv_pool", /*track=*/false);
        HALO_CHECK(p.pool.extent == 0 || p.pool.stride == block_bytes, ErrorCode::Kernel, "{}: kv_pool must be dense",
                   r.op());
        p.table = r.get(table, 1, mul_u64(n_table, 4, r.op(), "block_table"), 4, Access::Read, "block_table");
        const std::uint64_t needed = (rows_needed + block_tokens - 1) / block_tokens;
        HALO_CHECK(needed <= n_table, ErrorCode::Kernel, "{}: {} rows need {} blocks, table has {}", r.op(), rows_needed, needed,
                   n_table);
        // The device reads exactly the entries it needs, bounded by the table view.
        if (p.table.extent > 0) p.table.view.bytes = std::uint64_t{n_table} * 4;
        return p;
    }

    void eltwise(Stream& s, const EltwiseArgs& a, OpId op) {
        const char* name = op == OpId::Swiglu ? "SWIGLU" : op == OpId::MulSigmoid ? "MUL_SIGMOID" : "ADD";
        VkStream& st = stream(s, name);
        check_kernel(a.kernel, op);
        const Resolver r(this, name, st);
        const Ref x = r.f32(a.a, a.rows, a.cols, Access::Read, "a");
        const Ref y = r.f32(a.b, a.rows, a.cols, Access::Read, "b");
        const Ref out = r.f32(a.out, a.rows, a.cols, Access::Write, "out");
        r.no_overlap(out, x, op == OpId::Add);  // the residual accumulate out == a (ADD only)
        r.no_overlap(out, y);
        if (a.rows == 0) return;
        const hv::EltwiseArgs e{x.view, y.view, out.view, a.rows, a.cols};
        switch (op) {
            case OpId::Swiglu: ops_.swiglu(st.s(), e); break;
            case OpId::MulSigmoid: ops_.mul_sigmoid(st.s(), e); break;
            default: ops_.add(st.s(), e); break;
        }
    }

    std::shared_ptr<hv::Context> ctx_;
    VulkanBackendOptions options_;
    hv::Ops ops_;
    std::vector<VkBuf*> imports_;  // live writable imports (import_host's overlap check)
    std::deque<RopeTable> rope_tables_;              // deque: references stay valid as it grows
    std::vector<std::shared_ptr<const hv::Buffer>> hung_held_;  // VkStream::release_held on a hung device
    std::vector<std::weak_ptr<const hv::Buffer>> retired_rope_tables_;  // outgrown; alive while a recording binds one
};

// ---------------------------------------------------------------------------------------

VkBuf::VkBuf(VulkanBackend* owner, hv::Buffer dev, std::uint64_t bytes, Tier tier, bool writable, const std::byte* ro_host,
             std::span<std::byte> rw_host, std::uint64_t wb_limit)
    : owner_(owner), dev_(std::move(dev)), bytes_(bytes), tier_(tier), writable_(writable), ro_host_(ro_host),
      rw_host_(rw_host), wb_limit_(std::min(wb_limit, bytes)) {
    if (!rw_host_.empty()) {
        import_token_ = std::make_shared<char>();
        owner_->register_import(this);
    }
}

VkBuf::~VkBuf() {
    if (!rw_host_.empty()) owner_->unregister_import(this);
}

const Backend* VkBuf::backend() const noexcept { return owner_; }

void VkStream::release_held(std::vector<std::shared_ptr<const hv::Buffer>>& held) noexcept {
    if (ctx_->hung() && !held.empty()) {
        try {
            owner_->keep_for_hung_device(held);
        } catch (...) {
            // Out of memory: leak them rather than recycle memory the device may still read.
            for (auto& b : held) static_cast<void>(new (std::nothrow) std::shared_ptr<const hv::Buffer>(std::move(b)));
        }
    }
    held.clear();
}

void VkStream::replay() {
    HALO_CHECK(!replaying_, ErrorCode::Kernel, "Stream::replay: a replay is in flight; wait() for it first");
    HALO_CHECK(recording_empty(), ErrorCode::Kernel,
               "Stream::replay: something was recorded since the last wait(); wait() for it first");
    HALO_CHECK(replayable(), ErrorCode::Kernel,
               "Stream::replay: the last recording cannot be replayed (none completed through wait() since the "
               "last abort() or data error, a new one began, it zero-filled a fresh buffer, or it split / holds "
               "timestamps)");
    s_.replay();
    // wait() checks and downloads it again, then keeps it for the next replay.
    keep_ = std::move(replay_.keep);
    held_ = std::move(replay_.held);
    downloads_ = std::move(replay_.downloads);
    status_ops_ = std::move(replay_.status_ops);
    import_writes_ = std::move(replay_.import_writes);
    // Merged: an op that failed validation since the last wait() may already have marked some.
    for (const auto& m : replay_.step_inputs) {
        if (std::ranges::find(step_uses_, m) == step_uses_.end()) {
            step_uses_.push_back(m);
            ++m->busy;
        }
    }
    host_reads_ = take_host_reads();
    replay_ = Recorded{};
    replay_.valid = true;
    replay_.recording_id = s_.recording_id();
    replaying_ = true;
    submitted_ = true;
}

void VkStream::wait() {
    try {
        s_.submit();
        s_.wait();
        for (const Pending& d : downloads_) d.staging.download(d.dst);
    } catch (...) {
        abort();
        throw;
    }
    std::string errors;
    for (std::size_t i = 0; i < status_ops_.size(); ++i) {
        const std::uint32_t w = hv::read_status(status_chunks_[i / kStatusChunkWords], (i % kStatusChunkWords) * 4);
        if (w == 0) continue;
        if (!errors.empty()) errors += "; ";
        errors += std::format("{} (op #{}): status 0x{:x}{}{}{}", status_ops_[i], i, w,
                              (w & kStatusPositiveG) != 0 ? " positive-g" : "", (w & kStatusNaN) != 0 ? " NaN" : "",
                              (w & (kStatusBadBlock | kStatusBadIndex)) != 0 ? " out-of-range id" : "");
    }
    // Copied: the recording's own list may be kept for replay() below.
    const std::vector<ImportWrites> writes = import_writes_;
    // Keep a completed replayable recording for replay(). Not one that zero-filled a fresh buffer
    // (a replay would zero it again) or flagged a data error. A second wait() with nothing recorded
    // in between keeps the one already kept.
    const std::uint64_t id = s_.recording_id();
    const bool fresh = !replay_.valid || replay_.recording_id != id || replaying_;
    // Since the last wait() exactly one recording began (or this run is a replay of it): a submit()
    // followed by more ops begins a second one, and hv::Stream::replay() would rerun only that part.
    // After replay(), the kept id: ops recorded after replay() and before wait() began a new one.
    const bool whole = replaying_ ? id == replay_.recording_id : id == window_first_id_ + 1;
    if (!errors.empty() || !zeroed_.empty() || !s_.replayable() || (fresh && !whole) ||
        (!fresh && !recording_empty())) {
        // (The last case: buffers staged or held since the kept recording, with nothing recorded.)
        drop_replay();
    } else if (fresh) {
        drop_replay();
        replay_ = Recorded{.valid = true,
                           .recording_id = id,
                           .keep = std::move(keep_),
                           .held = std::move(held_),
                           .downloads = std::move(downloads_),
                           .status_ops = std::move(status_ops_),
                           .import_writes = std::move(import_writes_),
                           .step_inputs = step_uses_,
                           .host_reads = {}};
        keep_host_reads(std::move(host_reads_));
    }
    clear();
    if (!errors.empty()) {
        // The host keeps its pre-step state: this run's import writes are dropped, not left for a later wait().
        throw_error(ErrorCode::Kernel, "vulkan backend: device data error: {}", errors);
    }
    write_back(writes);
}

}  // namespace

VulkanRopeTableStats vulkan_rope_table_stats(const Backend& be) {
    const auto* vb = dynamic_cast<const VulkanBackend*>(&be);
    HALO_CHECK(vb != nullptr, ErrorCode::Api, "vulkan_rope_table_stats: not a vulkan backend");
    return vb->rope_table_stats();
}

std::unique_ptr<Backend> make_vulkan_backend(std::shared_ptr<vulkan::Context> ctx, const VulkanBackendOptions& options) {
    HALO_CHECK(ctx != nullptr, ErrorCode::Kernel, "make_vulkan_backend: null context");
    return std::make_unique<VulkanBackend>(std::move(ctx), options);
}

}  // namespace halo::backend
