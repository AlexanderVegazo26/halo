#pragma once
/// \file
/// Vulkan instance + logical device ownership (TRD §20).
///
/// Ownership / lifetime: `Instance` and `Context` are always held by `std::shared_ptr`.
/// Every resource created from a Context (Buffer, Kernel, Stream) keeps a shared_ptr to
/// it, so the VkDevice outlives all of its child objects regardless of destruction order
/// (TRD §32: GPU resources are released on every path, including exceptions).
///
/// Thread safety: a Context may be used from several threads. Queue submission and the
/// internal transfer path are serialized by an internal mutex (Vulkan requires external
/// synchronization of VkQueue). Streams are single-threaded objects.
///
/// Environment:
///  - `HALO_VK_DEVICE=<index|name substring>` overrides device selection (config wins).
///  - `HALO_VK_VALIDATION=1` enables `VK_LAYER_KHRONOS_validation` when it is installed
///    (a warning is logged when requested but unavailable).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <vulkan/vulkan.h>

#include "halo/backends/vulkan/device.h"

namespace halo::vulkan {

class Instance {
public:
    struct Options {
        /// nullopt: read HALO_VK_VALIDATION from the environment.
        std::optional<bool> validation;
    };

    /// Throws Error(Device) if the Vulkan loader or an instance is unavailable.
    [[nodiscard]] static std::shared_ptr<Instance> create(const Options& options);
    [[nodiscard]] static std::shared_ptr<Instance> create() { return create(Options{}); }

    ~Instance();
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    [[nodiscard]] VkInstance handle() const noexcept { return instance_; }
    [[nodiscard]] std::uint32_t api_version() const noexcept { return api_version_; }
    [[nodiscard]] bool validation_enabled() const noexcept { return validation_; }
    /// Number of validation-layer errors reported so far (0 when validation is off).
    [[nodiscard]] std::uint64_t validation_errors() const noexcept;

    /// Physical devices, described. `physical_device(i)` matches `devices()[i]`.
    [[nodiscard]] const std::vector<DeviceInfo>& devices() const noexcept { return infos_; }
    [[nodiscard]] VkPhysicalDevice physical_device(std::uint32_t index) const;

    /// Construction goes through create(); the key keeps the constructor unusable elsewhere
    /// while still allowing std::make_shared.
    class Key {
        friend class Instance;
        Key() = default;
    };
    explicit Instance(Key /*key*/) {}

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    std::uint32_t api_version_ = 0;
    bool validation_ = false;
    // Heap-allocated so the debug callback's user pointer stays valid.
    std::unique_ptr<std::atomic<std::uint64_t>> validation_errors_;
    std::vector<VkPhysicalDevice> physical_;
    std::vector<DeviceInfo> infos_;
};

struct ContextOptions {
    /// Device override (index or name substring); nullopt: HALO_VK_DEVICE, then policy.
    std::optional<std::string> device;
    Instance::Options instance;
    /// Route Buffer::upload/download through a staging buffer + GPU copy even when the
    /// destination is host-visible. Exercises the staging path on UMA/CPU devices.
    bool force_staging = false;
    /// Capacity of the context's one reusable staging buffer (code review N-1). Staged
    /// transfers larger than this are split into chunks of at most this many bytes, so
    /// host-side staging memory is bounded no matter how large a weight upload is. Must be
    /// > 0; clamped to maxMemoryAllocationSize.
    std::uint64_t staging_bytes = 16ull << 20;
    /// Initial VkPipelineCache contents (e.g. from a previous run). Ignored with a log
    /// line when the driver rejects it; the driver validates its own header.
    std::vector<std::byte> pipeline_cache_data;
    /// Enable VK_KHR_cooperative_matrix for the matmul_cm_* prefill GEMMs (next.md step 7). nullopt:
    /// HALO_COOPMAT == "1". true on a device without f16 x f16 -> f32 16x16x16 subgroup matrices only
    /// logs a warning (coopmat_enabled() stays false); false never enables it, whatever the env says.
    std::optional<bool> coopmat;
    /// Enable VK_KHR_push_descriptor (next.md step 4, per-dispatch CPU cost): every Kernel's set layout
    /// becomes a push-descriptor layout and Stream::dispatch records its bindings with
    /// vkCmdPushDescriptorSetKHR instead of allocating + writing a descriptor set from a pool per dispatch.
    /// The bound buffers are the same, so results are bitwise unchanged. nullopt: HALO_VK_PUSH_DESCRIPTORS
    /// == "1". true on a device without the extension (or with maxPushDescriptors below the most bindings
    /// a dispatch may have) only logs a warning (push_descriptors_enabled() stays false); false never
    /// enables it, whatever the env says.
    std::optional<bool> push_descriptors;
};

class Context : public std::enable_shared_from_this<Context> {
public:
    /// Creates an instance, selects a device per the ICD policy, creates the logical
    /// device + compute queue. Throws Error(Device) when no suitable device exists.
    [[nodiscard]] static std::shared_ptr<Context> create(const ContextOptions& options);
    [[nodiscard]] static std::shared_ptr<Context> create() { return create(ContextOptions{}); }

    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    [[nodiscard]] const DeviceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const DeviceSelection& selection() const noexcept { return selection_; }
    [[nodiscard]] const Instance& instance() const noexcept { return *instance_; }
    [[nodiscard]] VkDevice device() const noexcept { return device_; }
    [[nodiscard]] VkPhysicalDevice physical_device() const noexcept { return physical_; }
    [[nodiscard]] VkQueue queue() const noexcept { return queue_; }
    [[nodiscard]] std::uint32_t queue_family() const noexcept { return queue_family_; }
    [[nodiscard]] VkPipelineCache pipeline_cache() const noexcept { return pipeline_cache_; }
    [[nodiscard]] bool force_staging() const noexcept { return force_staging_; }
    /// VK_KHR_cooperative_matrix (+ shaderFloat16, vulkanMemoryModel) was enabled on this device:
    /// HALO_COOPMAT=1 was set AND the device offers f16 x f16 -> f32 16x16x16 subgroup matrices.
    /// False by default (device creation is then unchanged); gates the matmul_cm_* prefill GEMMs.
    [[nodiscard]] bool coopmat_enabled() const noexcept { return coopmat_enabled_; }
    /// VkPhysicalDeviceVulkan13Features::maintenance4 was enabled (always: every embedded shader's
    /// LocalSizeId needs it; scan_device_needs).
    [[nodiscard]] bool maintenance4_enabled() const noexcept { return maintenance4_enabled_; }
    /// vulkanMemoryModelDeviceScope was enabled, with coopmat_enabled()'s vulkanMemoryModel: once
    /// that is on, every shader's Device-scope atomics need it (scan_device_needs).
    [[nodiscard]] bool memory_model_device_scope_enabled() const noexcept {
        return memory_model_device_scope_enabled_;
    }
    /// VK_KHR_push_descriptor was enabled on this device (ContextOptions::push_descriptors). Kernels
    /// created on this context then have push-descriptor set layouts and streams never allocate
    /// descriptor sets. False by default.
    [[nodiscard]] bool push_descriptors_enabled() const noexcept { return push_descriptor_fn_ != nullptr; }
    /// vkCmdPushDescriptorSetKHR of this device; null unless push_descriptors_enabled().
    [[nodiscard]] PFN_vkCmdPushDescriptorSetKHR push_descriptor_fn() const noexcept { return push_descriptor_fn_; }
    /// Most storage-buffer bindings one dispatch may have (Stream's descriptor pools are sized for it,
    /// and push descriptors need maxPushDescriptors >= it).
    static constexpr std::uint32_t kMaxBindings = 16;

    /// Thread-safe vkQueueSubmit of one command buffer signalling `fence`.
    void submit(VkCommandBuffer cmd, VkFence fence);

    /// A submission on this device did not complete within its wait budget (a hung GPU or a
    /// lost device): set by Stream when a bounded fence wait times out and by a staged transfer
    /// whose fence wait fails, never cleared. While it is set, streams refuse to record, submit
    /// or wait and staged transfers / copy_buffer_sync refuse to run (Error(Backend)) instead of
    /// blocking on a fence that will not signal or re-recording a command buffer the GPU may
    /// still execute, and teardown skips the waits and frees it cannot do safely.
    void mark_hung() noexcept { hung_.store(true, std::memory_order_relaxed); }
    [[nodiscard]] bool hung() const noexcept { return hung_.load(std::memory_order_relaxed); }

    /// Synchronous GPU buffer-to-buffer copy on an internal command buffer (staging
    /// path). Waits on its own fence only — never on device idle.
    void copy_buffer_sync(VkBuffer src, VkBuffer dst, VkDeviceSize src_offset,
                          VkDeviceSize dst_offset, VkDeviceSize size);

    /// Lost transfers (Q-0086, as Stream::wait()): every copy of copy_buffer_sync and of the
    /// staged transfers ends with a fill of a completion mark, checked after its VK_SUCCESS fence
    /// wait. On gfx1151 / RADV a ring reset can cancel a submission and still signal its fence;
    /// a transfer whose mark is missing throws Error(Backend) "transfer lost" and marks the
    /// context hung instead of leaving a weight upload or a readback silently unwritten. If the
    /// mark's 4 host-visible bytes can't be allocated, transfers run unchecked (retrying it per copy).
    /// Fault injection for tests: the next transfer copy is checked as if its command buffer never
    /// ran to its end (its mark reads what it held just before the GPU started it) while the copy
    /// itself still runs. Stays armed while there is no mark buffer.
    void lose_next_transfer_for_testing();

    /// Staged transfers used by Buffer::upload/download (code review N-1): the data goes
    /// through the context's single reusable staging buffer (created on first use, never
    /// grown past ContextOptions::staging_bytes) in chunks of at most that size, each
    /// chunk one synchronous GPU copy. Serialized with other transfers on this context.
    void staged_upload(VkBuffer dst, VkDeviceSize dst_offset, std::span<const std::byte> data);
    void staged_download(VkBuffer src, VkDeviceSize src_offset, std::span<std::byte> out);

    struct StagingStats {
        VkDeviceSize capacity = 0;      ///< bytes of the staging buffer (0 = not created yet)
        std::uint64_t allocations = 0;  ///< staging buffers ever created (1 once used)
        std::uint64_t chunks = 0;       ///< GPU copies issued by staged transfers
    };
    [[nodiscard]] StagingStats staging_stats() const;

    /// Current VkPipelineCache contents (driver-validated header + blob). Pair it with
    /// `shader_set_hash()` when persisting.
    [[nodiscard]] std::vector<std::byte> pipeline_cache_data() const;

    /// One retired Buffer allocation, kept fully set up (memory bound; still mapped when
    /// host-visible) so Buffer::create can adopt it without any driver call. Recycled
    /// content is unspecified: callers that need zeros must fill (the adapter does).
    struct RecycledBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::byte* mapped = nullptr;    ///< persistent mapping of `memory` (null if not host-visible)
        VkDeviceSize alloc_size = 0;    ///< bytes of the memory allocation
        VkDeviceSize buffer_size = 0;   ///< size `buffer` was created with
        std::uint32_t memory_type = 0;  ///< memory type index of `memory`
    };
    /// Takes the newest cached allocation of `memory_type` that fits a buffer of `size`
    /// bytes with requirements `req_size`: buffer_size >= size, alloc_size >= req_size, and
    /// alloc_size <= max(req_size*4, req_size + 64 MiB) so a huge block never serves a tiny
    /// request. nullopt when nothing fits. Never throws.
    [[nodiscard]] std::optional<RecycledBuffer> recycle_take(std::uint32_t memory_type,
                                                             VkDeviceSize size,
                                                             VkDeviceSize req_size) noexcept;
    /// Returns a complete buffer to the cache (called from Buffer::release). When the ~2 GiB
    /// total cap would be exceeded, the oldest cached allocations are destroyed instead.
    /// Never throws: on any internal failure the allocation is destroyed outright.
    void recycle_put(RecycledBuffer rb) noexcept;

    /// JSON description: selected device, policy warnings, all enumerated devices.
    [[nodiscard]] nlohmann::json describe() const;

    class Key {
        friend class Context;
        Key() = default;
    };
    explicit Context(Key /*key*/) {}

private:
    std::shared_ptr<Instance> instance_;
    DeviceInfo info_;
    DeviceSelection selection_;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::uint32_t queue_family_ = 0;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    bool force_staging_ = false;
    bool coopmat_enabled_ = false;
    PFN_vkCmdPushDescriptorSetKHR push_descriptor_fn_ = nullptr;
    bool maintenance4_enabled_ = false;
    bool memory_model_device_scope_enabled_ = false;
    std::atomic<bool> hung_{false};

    std::mutex queue_mutex_;
    mutable std::mutex transfer_mutex_;
    VkCommandPool transfer_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer transfer_cmd_ = VK_NULL_HANDLE;
    VkFence transfer_fence_ = VK_NULL_HANDLE;

    // Reusable staging buffer (guarded by transfer_mutex_). Raw handles rather than a
    // Buffer: a Buffer holds a shared_ptr to its Context, which would be a cycle here.
    // copy_locked submits one copy and waits on transfer_fence_; with HALO_VK_OP_TIMINGS=<path>
    // set it appends "# transfer <bytes>" to <path> per completed copy (a host round-trip that
    // is not a Stream fence: scripts/op_profile.py counts both).
    void copy_locked(VkBuffer src, VkBuffer dst, VkDeviceSize src_offset, VkDeviceSize dst_offset,
                     VkDeviceSize size);
    void ensure_staging_locked();
    void flush_staging_locked(VkDeviceSize size) const;
    void invalidate_staging_locked(VkDeviceSize size) const;
    // Completion mark of transfer_cmd_ (see lose_next_transfer_for_testing), guarded by
    // transfer_mutex_: raw handles like the staging buffer, created by the first copy and retried
    // until it succeeds (null = transfers run unchecked; warned once). transfer_mark_ = last value used.
    void ensure_transfer_mark_locked();
    VkBuffer transfer_mark_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory transfer_mark_memory_ = VK_NULL_HANDLE;
    std::uint32_t* transfer_mark_mapped_ = nullptr;
    std::uint32_t transfer_mark_ = 0;
    bool transfer_mark_warned_ = false;
    bool lose_next_transfer_ = false;
    VkDeviceSize staging_capacity_ = 0;
    VkBuffer staging_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory_ = VK_NULL_HANDLE;
    VkDeviceSize staging_alloc_size_ = 0;
    VkMemoryPropertyFlags staging_flags_ = 0;
    std::byte* staging_mapped_ = nullptr;
    std::uint64_t staging_allocations_ = 0;
    std::uint64_t staging_chunks_ = 0;

    // Buffer recycling cache (guarded by recycle_mutex_): retired buffers, front = oldest.
    // Raw handles for the same reason as the staging buffer (a Buffer would create a
    // shared_ptr cycle). Destroyed in ~Context before vkDestroyDevice.
    void recycle_destroy(RecycledBuffer& rb) noexcept;
    std::mutex recycle_mutex_;
    std::deque<RecycledBuffer> recycle_;
    VkDeviceSize recycle_bytes_ = 0;
};

/// JSON for one device (all fields of DeviceInfo, flags decoded).
[[nodiscard]] nlohmann::json to_json(const DeviceInfo& info);

/// Enumerate + select without creating a logical device (for `halo devices`). Returns
/// `{"available": false, "error": ...}` when there is no loader / instance.
[[nodiscard]] nlohmann::json describe_devices(std::optional<std::string_view> override = std::nullopt);

}  // namespace halo::vulkan
