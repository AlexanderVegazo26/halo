#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "halo/backends/vulkan/shaders.h"
#include "halo/core/error.h"
#include "shader_registry.h"

namespace halo::vulkan {

static_assert(std::endian::native == std::endian::little,
              "embedded SPIR-V words are hashed as little-endian bytes");

std::span<const EmbeddedShader* const> embedded_shaders() noexcept { return detail::k_shaders; }

const EmbeddedShader& find_shader(std::string_view name) {
    for (const EmbeddedShader* s : detail::k_shaders) {
        if (s->name == name) return *s;
    }
    throw_error(ErrorCode::Kernel, "no embedded Vulkan shader named '{}'", name);
}

bool verify_shader(const EmbeddedShader& shader) {
    return sha256_hex(std::as_bytes(shader.spirv)) == shader.sha256;
}

namespace {

// SPIR-V opcodes and enumerants used by scan_device_needs (SPIR-V 1.6 unified spec).
constexpr std::uint32_t kOpMemoryModel = 14, kOpExecutionMode = 16, kOpConstant = 43, kOpSpecConstant = 50,
                        kOpLoad = 61, kOpStore = 62, kOpCopyMemory = 63, kOpControlBarrier = 224,
                        kOpMemoryBarrier = 225, kOpAtomicLoad = 227, kOpAtomicStore = 228,
                        kOpAtomicXor = 242, kOpAtomicFlagTestAndSet = 318, kOpAtomicFlagClear = 319,
                        kOpExecutionModeId = 331, kOpAtomicFMinEXT = 5614, kOpAtomicFMaxEXT = 5615,
                        kOpAtomicFAddEXT = 6035;
constexpr std::uint32_t kMemoryModelVulkan = 3, kExecutionModeLocalSizeId = 38, kScopeDevice = 1;
constexpr std::uint32_t kMemAccessAligned = 0x2, kMemAccessMakePointerAvailable = 0x8,
                        kMemAccessMakePointerVisible = 0x10;
constexpr std::size_t kHeaderWords = 5;

}  // namespace

ShaderDeviceNeeds scan_device_needs(std::span<const std::uint32_t> spirv) noexcept {
    ShaderDeviceNeeds needs;
    if (spirv.size() < kHeaderWords) return needs;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> constants;  // (id, first value word)
    bool device_scope = false;
    // Scope operands are <id>s of OpConstant/OpSpecConstant, defined before any use.
    const auto is_device = [&constants](std::uint32_t id) {
        for (const auto& [cid, value] : constants) {
            if (cid == id) return value == kScopeDevice;
        }
        return false;
    };
    // A memory-operands mask at word `at` of `ins`: its Available/Visible scope ids follow the
    // Aligned literal, in bit order.
    const auto scan_mem_operands = [&](std::span<const std::uint32_t> ins, std::size_t at) {
        if (at >= ins.size()) return;
        const std::uint32_t mask = ins[at];
        std::size_t next = at + 1;
        if ((mask & kMemAccessAligned) != 0) ++next;
        for (const std::uint32_t bit : {kMemAccessMakePointerAvailable, kMemAccessMakePointerVisible}) {
            if ((mask & bit) == 0) continue;
            if (next < ins.size() && is_device(ins[next])) device_scope = true;
            ++next;
        }
    };
    std::size_t i = kHeaderWords;
    while (i < spirv.size()) {
        const std::uint32_t count = spirv[i] >> 16;
        const std::uint32_t op = spirv[i] & 0xffffu;
        if (count == 0 || i + count > spirv.size()) break;
        const std::span<const std::uint32_t> ins = spirv.subspan(i, count);
        const auto scope_at = [&](std::size_t w) {
            if (w < ins.size() && is_device(ins[w])) device_scope = true;
        };
        switch (op) {
            case kOpMemoryModel:
                if (count >= 3 && ins[2] == kMemoryModelVulkan) needs.vulkan_memory_model = true;
                break;
            case kOpExecutionMode:
            case kOpExecutionModeId:
                if (count >= 3 && ins[2] == kExecutionModeLocalSizeId) needs.maintenance4 = true;
                break;
            case kOpConstant:
            case kOpSpecConstant:
                if (count >= 4) constants.emplace_back(ins[2], ins[3]);
                break;
            case kOpControlBarrier:
                scope_at(1);
                scope_at(2);
                break;
            case kOpMemoryBarrier:
                scope_at(1);
                break;
            case kOpAtomicStore:
            case kOpAtomicFlagClear:
                scope_at(2);
                break;
            case kOpLoad:
                scan_mem_operands(ins, 4);
                break;
            case kOpStore:
            case kOpCopyMemory:
                scan_mem_operands(ins, 3);
                break;
            default:
                // OpAtomicLoad, Exchange .. Xor, FlagTestAndSet and the float atomics:
                // result type, result id, pointer, then the scope.
                if ((op >= kOpAtomicLoad && op <= kOpAtomicXor && op != kOpAtomicStore) ||
                    op == kOpAtomicFlagTestAndSet || op == kOpAtomicFMinEXT || op == kOpAtomicFMaxEXT ||
                    op == kOpAtomicFAddEXT)
                    scope_at(4);
                break;
        }
        i += count;
    }
    needs.device_scope = device_scope;
    return needs;
}

std::string shader_set_hash() {
    std::string manifest;
    for (const EmbeddedShader* s : detail::k_shaders) {
        manifest += s->name;
        manifest += ':';
        manifest += s->sha256;
        manifest += '\n';
    }
    return sha256_hex(std::as_bytes(std::span(manifest.data(), manifest.size())));
}

}  // namespace halo::vulkan
