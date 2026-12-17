#pragma once
/// \file
/// Compute kernels and command recording (TRD §20).
///
/// `Kernel` = SPIR-V module + specialization constants + push-constant block + N storage
/// buffer bindings (binding i = buffer i, set 0), compiled once into a compute pipeline
/// through the Context's VkPipelineCache. Kernels are immutable after construction and
/// may be shared across threads/streams.
///
/// `Stream` = command pool + command buffer + fence + descriptor pools + timestamp query
/// pool. Record dispatches/copies, `submit()`, then `wait()`. Waiting uses the stream's
/// fence only — never vkDeviceWaitIdle / vkQueueWaitIdle.
///
/// Synchronization inside a recording is automatic: a dispatch/copy/fill is preceded by a
/// full compute+transfer memory barrier iff one of its buffers was written since the last
/// barrier (RAW/WAW), or it writes a buffer read since the last barrier (WAR); two
/// dispatches that only read the same buffers share one barrier-free stretch. The recording
/// ends with a device->host barrier so results are visible to mapped reads.
///
/// Lifetime: resources bound in a recording (buffers, kernels) must stay alive until the
/// stream has been waited on. A Stream is not thread-safe; use one per thread.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "halo/backends/vulkan/shaders.h"

namespace halo::vulkan {

class Buffer;
class Context;

struct SpecConstant {
    std::uint32_t id = 0;
    std::uint32_t value = 0;  ///< 32-bit payload (uint/int/float bits)
};

struct KernelDesc {
    const EmbeddedShader* shader = nullptr;
    std::uint32_t num_buffers = 0;          ///< storage buffers at bindings 0..n-1
    std::uint32_t push_constant_bytes = 0;  ///< multiple of 4, <= device limit
    std::vector<SpecConstant> spec_constants;
    /// Effective local size after specialization (validated against device limits).
    std::array<std::uint32_t, 3> local_size{1, 1, 1};
};

class Kernel {
public:
    /// Throws Error(Kernel) on invalid descriptions (limits, push size, missing shader),
    /// Error(Backend) on Vulkan failures.
    Kernel(std::shared_ptr<Context> ctx, KernelDesc desc);
    ~Kernel();
    Kernel(Kernel&& other) noexcept;
    Kernel& operator=(Kernel&& other) noexcept;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    [[nodiscard]] const KernelDesc& desc() const noexcept { return desc_; }
    [[nodiscard]] std::string_view name() const noexcept { return desc_.shader->name; }
    [[nodiscard]] VkPipeline pipeline() const noexcept { return pipeline_; }
    [[nodiscard]] VkPipelineLayout layout() const noexcept { return layout_; }
    [[nodiscard]] VkDescriptorSetLayout set_layout() const noexcept { return set_layout_; }

private:
    void release() noexcept;
    std::shared_ptr<Context> ctx_;
    KernelDesc desc_;
    VkShaderModule module_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
};

/// A storage-buffer binding: [offset, offset+range) of `buffer`. `range == 0` means
/// "to the end of the buffer". Offsets must honour minStorageBufferOffsetAlignment.
struct BufferBinding {
    const Buffer* buffer = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
};

using GroupCount = std::array<std::uint32_t, 3>;

/// Split `n` workgroups into a 2-D grid within the device X limit:
/// x = min(n, max_x), y = ceil(n / x). Shaders recover the linear id as
/// `gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x` and must discard ids >= n.
/// Throws Error(Kernel) if n == 0 or the grid cannot fit.
[[nodiscard]] GroupCount grid_1d(std::uint64_t n, std::uint32_t max_x, std::uint32_t max_y);

/// Value of HALO_VK_SYNC_EVERY (see Stream): empty or "0" = off (0), otherwise a decimal count N >= 1
/// (sync every N dispatches). Anything else (signs, spaces, letters, more than uint32) throws
/// Error(Config) instead of silently syncing every dispatch, as std::atoi made of "abc" and "0".
[[nodiscard]] std::uint32_t parse_sync_every(std::string_view value);

class Stream {
public:
    explicit Stream(std::shared_ptr<Context> ctx, std::uint32_t max_timestamps = 64);
    /// Waits for in-flight work on this stream's fences (the last submission and a submit
    /// split's earlier part), at most kDiscardWaitNs (errors are logged, not thrown). If the work never completes the context is marked hung and the
    /// stream's Vulkan objects are left alone (a pending submission still uses them).
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    /// Record a dispatch. `push` must be exactly the kernel's push_constant_bytes.
    /// Validates binding count, ranges, alignment, maxStorageBufferRange and group limits.
    /// write_mask: bit i = binding i is written by the kernel (default: all bindings, the
    /// conservative answer). Read-only bindings let the barrier elision skip a barrier
    /// between two dispatches that only READ the same buffer.
    /// A command buffer holds at most 512 dispatches (longer ones wedge the compute ring on
    /// gfx1151 / RADV). The dispatch past that submits the full one and goes on recording into
    /// the stream's second command buffer behind a full barrier, without waiting: the host
    /// blocks only when a recording needs a third buffer (the oldest is then waited for and
    /// reused) and in wait(). Timestamps (HALO_VK_OP_TIMINGS) don't add waits: the query pool is
    /// a ring, and a split reads back the slots of the parts it knows are done and reuses them,
    /// so a profiled recording of any length waits exactly where an unprofiled one does. (Only
    /// when one part's own timestamps fill the pool past room for another full buffer's -- a
    /// caller's own timestamp() calls are not budgeted -- does the split wait as before.)
    void dispatch(const Kernel& kernel, std::span<const BufferBinding> buffers,
                  std::span<const std::byte> push, GroupCount groups, std::uint64_t write_mask = ~0ULL);

    template <typename Push>
        requires std::is_trivially_copyable_v<Push>
    void dispatch(const Kernel& kernel, std::span<const BufferBinding> buffers, const Push& push,
                  GroupCount groups, std::uint64_t write_mask = ~0ULL) {
        dispatch(kernel, buffers, std::as_bytes(std::span(&push, 1)), groups, write_mask);
    }

    void copy(const Buffer& src, VkDeviceSize src_offset, const Buffer& dst,
              VkDeviceSize dst_offset, VkDeviceSize size);

    /// Record a fill of `size` bytes at `offset` of `dst` with the 32-bit `value`
    /// (vkCmdFillBuffer; offset and size must be non-zero multiples of 4). Ordered after
    /// all previously recorded work, like a dispatch.
    void fill(const Buffer& dst, VkDeviceSize offset, VkDeviceSize size, std::uint32_t value);

    /// Record a timestamp after all previously recorded work; returns its id within the current
    /// recording (for elapsed_ns), or nullopt when the queue has no timestamp support or the
    /// recording holds max_timestamps not yet read back (see dispatch()).
    std::optional<std::uint32_t> timestamp();

    /// Submit the recording (no-op if nothing was recorded). Non-blocking.
    void submit();
    /// Wait for the last submission (and the earlier part of the same recording that a
    /// submit split left in flight, see dispatch()). Throws Error(Backend) on timeout / device
    /// loss; a timeout marks the context hung (Context::hung()).
    ///
    /// Lost submissions: every command buffer ends with a fill of a per-stream completion mark
    /// (after a barrier on all its work), and every successful fence wait -- here, in a submit
    /// split and before a replay -- checks that the mark was written. On gfx1151 / RADV a ring
    /// reset can cancel a submission and still signal its fence (VK_SUCCESS), leaving outputs
    /// unwritten (Q-0086: all-zero hidden states and logits). A missing mark throws
    /// Error(Backend) "submission lost" and marks the context hung instead of returning that
    /// garbage. Contexts with force_staging skip the mark (its staged reads would add transfers).
    void wait(std::uint64_t timeout_ns = kWaitNs);
    /// Fault injection for tests: the next vkQueueSubmit of this stream (submit(), a submit
    /// split's or replay()'s) is checked as if its command buffer never ran to its end -- its
    /// completion mark reads what the slot held just before the GPU started it -- while its
    /// work still runs. No effect on contexts without marks (force_staging).
    void lose_next_submission_for_testing() noexcept { lose_next_submission_ = true; }
    /// Default budget of wait(), also used for a submit split's wait for the oldest buffer.
    static constexpr std::uint64_t kWaitNs = 120'000'000'000ull;
    /// Upper bound of the wait in discard() and ~Stream(). Short: discard() runs after wait()
    /// already spent its whole budget on the same fence, on the engine's only worker thread.
    static constexpr std::uint64_t kDiscardWaitNs = 5'000'000'000ull;
    /// Drop the unsubmitted part of a recording (nothing of it executes; parts a submit split
    /// already submitted do run, as they did when the split waited) and wait for whatever is
    /// in flight for at most kDiscardWaitNs (errors are logged, not thrown). The
    /// stream is Idle afterwards -- unless the submission did not complete: then the context is
    /// marked hung and this stream stays unusable (every later use throws Error(Backend)).
    void discard() noexcept;
    void submit_and_wait() {
        submit();
        wait();
    }

    /// Submit the last submitted recording again, unchanged, without recording anything (next.md
    /// step 4, "record the fixed-shape decode command buffer once and replay it"): the same
    /// dispatches, push constants, bindings and barriers run over the buffers' current contents,
    /// so a caller that rewrites its inputs in place (host-visible buffers, or device writes
    /// ordered before) gets a fresh run for one fence and no per-dispatch CPU cost. A Submitted
    /// stream is waited for first. The caller keeps every buffer the recording bound, and every
    /// Kernel it dispatched (the Ops that owns them: their pipelines are in the recording), alive.
    /// Throws Error(Kernel) while a recording is in progress or when replayable() is false.
    void replay();
    /// True when replay() can resubmit the last recording: one was submitted and completed or is
    /// in flight, it fit in one command buffer (no submit split, see dispatch()), it holds no
    /// timestamps (timestamp(), HALO_VK_OP_TIMINGS) and HALO_VK_SYNC_EVERY is off; a new recording,
    /// discard() or a hung device (this stream's or another's on the context) clears it.
    [[nodiscard]] bool replayable() const noexcept;
    /// Counts the recordings begun on this stream (recording anything after a submit(), wait() or
    /// discard() begins a new one), so a caller can tell whether replay() would still resubmit the
    /// recording it saw complete.
    [[nodiscard]] std::uint64_t recording_id() const noexcept { return recording_id_; }

    /// Nanoseconds between two timestamp ids of the last completed recording
    /// (ticks * timestampPeriod), or nullopt if unavailable.
    [[nodiscard]] std::optional<double> elapsed_ns(std::uint32_t begin, std::uint32_t end) const;

    [[nodiscard]] std::uint32_t dispatch_count() const noexcept { return dispatches_; }
    /// Descriptor pools this stream has created (they are reused across recordings). Stays 0 when the
    /// context pushes descriptors (Context::push_descriptors_enabled()): no set is ever allocated.
    [[nodiscard]] std::size_t descriptor_pool_count() const noexcept {
        return desc_pools_.size() + other_pools_.size();
    }
    /// True once a submit split (see dispatch()) has created the stream's second command buffer
    /// and fence; a stream that never records more than 512 dispatches never creates them.
    [[nodiscard]] bool has_split_buffer() const noexcept { return other_cmd_ != VK_NULL_HANDLE; }

private:
    enum class State { Idle, Recording, Submitted, Hung };
    void ensure_recording();
    void barrier();
    /// A barrier iff the op touching `buffers` (written per write_mask bits) hazards with
    /// the buffers touched since the last barrier; then records this op's touches.
    void barrier_for(std::span<const BufferBinding> buffers, std::uint64_t write_mask);
    void mark_touched(const Buffer* buf, bool write);
    VkDescriptorSet allocate_set(VkDescriptorSetLayout layout);
    /// The submit split in dispatch(): submit the recording and continue it in the other
    /// command buffer (waiting for that one first if a previous split left it in flight).
    void split_submit();
    /// Create the second command buffer and fence for split_submit() (first split only).
    void allocate_split_buffer();
    /// Reset `cmd` and `pools` (both idle) and begin recording into `cmd`.
    void begin_command_buffer(VkCommandBuffer cmd, std::span<const VkDescriptorPool> pools);
    /// Calls fn(first slot, count, first id) for the query-pool slots of timestamp ids
    /// [first, last): id i lives in slot i % max_timestamps_, so a range wraps at most once.
    template <typename Fn>
    void for_timestamp_slots(std::uint32_t first, std::uint32_t last, Fn&& fn) const;
    /// Read the (completed) timestamps of ids [first, last) into harvested_values_.
    void read_timestamps(std::uint32_t first, std::uint32_t last);
    void release() noexcept;
    /// Before a vkQueueSubmit of `cmd_`: zero its completion-mark slot (no-op without marks).
    void arm_mark();
    /// After a VK_SUCCESS wait on the fence of the command buffer whose slot is `slot`
    /// (expected value `mark`): throws Error(Backend) and marks the context hung if unwritten.
    void check_mark(std::uint32_t slot, std::uint32_t mark, const char* what);

    std::shared_ptr<Context> ctx_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    // The command buffer being recorded, its fence and descriptor pools (desc_pools_ below),
    // and the other set split_submit() swaps in (other_cmd_ / other_fence_ stay null until the
    // first split, see allocate_split_buffer). other_pending_: the other command buffer was
    // submitted by a split of the current recording and has not been waited for.
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkCommandBuffer other_cmd_ = VK_NULL_HANDLE;
    VkFence other_fence_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> other_pools_;
    bool other_pending_ = false;
    // replay(): the current recording has split (only its last part is in cmd_), and the last
    // submitted recording can be resubmitted as is (see replayable()).
    bool recording_split_ = false;
    bool replayable_ = false;
    std::uint64_t recording_id_ = 0;  // recording_id()
    // Fence waits split_submit() did inside the current recording; wait() writes their
    // "# wait" lines to the HALO_VK_OP_TIMINGS profile after the recording's kernel lines.
    std::uint32_t split_waits_ = 0;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    std::uint32_t max_timestamps_ = 0;
    // Timestamp ids of the current recording: [0, used_timestamps_) were written, the parts before
    // the current command buffer's (ids < part_first_timestamp_) are done once split_submit() has
    // waited for the other buffer, and ids < harvested_timestamps_ are already read back into
    // harvested_values_ and their slots reset for reuse (the pool is a ring, see dispatch()).
    std::uint32_t used_timestamps_ = 0;
    std::uint32_t part_first_timestamp_ = 0;
    std::uint32_t harvested_timestamps_ = 0;
    std::vector<std::uint64_t> harvested_values_;
    std::vector<std::uint64_t> timestamp_values_;  // the last completed recording's, by id
    std::vector<VkDescriptorPool> desc_pools_;
    std::size_t current_pool_ = 0;
    State state_ = State::Idle;
    // Barrier elision: per-buffer {read, written} marks since the last barrier. A flat array
    // with linear lookup (a handful of entries between barriers): no per-dispatch hashing or
    // allocation. barrier_for() forces a barrier -- always sound -- before it could overflow.
    struct Touch {
        const Buffer* buf = nullptr;
        bool read = false;
        bool written = false;
    };
    static constexpr std::size_t kMaxTouched = 64;
    std::array<Touch, kMaxTouched> touched_{};
    // Completion marks (see wait()): one host-visible uint32 slot per command buffer, created by
    // the first submit() (null with force_staging). mark_slot_ / mark_ belong to cmd_ and swap
    // with other_mark_slot_ / other_mark_ in split_submit(); a mark of 0 means none recorded.
    std::unique_ptr<Buffer> marks_;
    std::uint32_t mark_slot_ = 0;
    std::uint32_t other_mark_slot_ = 1;
    std::uint32_t mark_ = 0;
    std::uint32_t other_mark_ = 0;
    std::uint32_t next_mark_ = 0;
    bool marks_tried_ = false;  // marks_ creation attempted (it is not retried after a failure)
    bool lose_next_submission_ = false;
    std::array<std::optional<std::uint32_t>, 2> lost_marks_{};  // per slot, set by the fault hook
    std::size_t n_touched_ = 0;
    std::uint32_t dispatches_ = 0;
    // HALO_VK_OP_TIMINGS=<path>: per-dispatch GPU timestamps, appended to <path> at wait()
    // as "<kernel> <ns>" lines, then one "# wait" line per completed fence wait
    // (diagnostics; off by default, one branch per dispatch).
    bool op_timings_ = false;
    std::string op_timings_path_;
    // HALO_VK_SYNC_EVERY=N: log each dispatch's kernel name to stderr and submit+wait every
    // N dispatches (1 = sync each). Diagnostics for device-lost hangs: the last logged
    // batch brackets the faulting kernel. Drastically slows execution; 0 (default) = off.
    std::uint32_t sync_every_ = 0;
    std::uint32_t sync_logged_ = 0;  // monotonic; dispatches_ resets per command buffer
    struct OpMark {
        std::string name;
        std::uint32_t begin, end;
    };
    std::vector<OpMark> op_marks_;
};

}  // namespace halo::vulkan
