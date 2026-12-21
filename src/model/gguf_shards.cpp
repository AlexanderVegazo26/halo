#include "halo/model/gguf_shards.h"

#include <format>
#include <set>
#include <string>
#include <string_view>

#include "halo/core/error.h"

namespace halo::model {
namespace {

constexpr std::uint32_t kMaxShards = 99999;  // five digits in the file name

std::string shard_suffix(std::uint32_t index, std::uint32_t count) {
    return std::format("-{:05}-of-{:05}.gguf", index + 1, count);
}

}  // namespace

std::vector<GgufFile> open_shards(const std::filesystem::path& path, GgufMode mode) {
    std::vector<GgufFile> shards;
    shards.push_back(GgufFile::open(path, mode));
    const std::uint32_t count = shards[0].get_u32("split.count").value_or(1);
    if (count <= 1) return shards;
    const std::string source = shards[0].source();
    HALO_CHECK(count <= kMaxShards, ErrorCode::Model, "{}: split.count {} is out of range", source, count);
    const std::uint32_t no = shards[0].get_u32("split.no").value_or(0);
    HALO_CHECK(no == 0, ErrorCode::Model, "{}: this is shard {} of {}; open the first shard", source, no + 1, count);

    const std::string name = path.filename().string();
    const std::string first = shard_suffix(0, count);
    HALO_CHECK(name.ends_with(first), ErrorCode::Model,
               "{}: split.count is {} but the file name does not end with '{}', so the other shards cannot be found",
               source, count, first);
    const std::string prefix = name.substr(0, name.size() - first.size());
    for (std::uint32_t i = 1; i < count; ++i) {
        shards.push_back(GgufFile::open(path.parent_path() / (prefix + shard_suffix(i, count)), mode));
        const GgufFile& f = shards.back();
        HALO_CHECK(f.get_u32("split.count") == count && f.get_u32("split.no") == i, ErrorCode::Model,
                   "{}: split.no / split.count do not match shard {} of {}", f.source(), i + 1, count);
    }

    std::set<std::string_view> names;
    for (const GgufFile& f : shards) {
        for (const GgufTensorInfo& t : f.tensors()) {
            HALO_CHECK(names.insert(t.name).second, ErrorCode::Model, "{}: tensor '{}' is also in an earlier shard",
                       f.source(), t.name);
        }
    }
    if (const auto total = shards[0].get_uint("split.tensors.count")) {
        HALO_CHECK(*total == names.size(), ErrorCode::Model, "{}: split.tensors.count is {} but the shards hold {} tensors",
                   source, *total, names.size());
    }
    return shards;
}

}  // namespace halo::model
