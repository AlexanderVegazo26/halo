#pragma once
// Split GGUF models (llama.cpp `gguf-split`, "<prefix>-00001-of-00003.gguf"): one model whose
// tensors are spread over several files. The first shard carries the model metadata.

#include <filesystem>
#include <vector>

#include "halo/model/gguf.h"

namespace halo::model {

/// Opens `path` and, when its `split.count` is above 1, every other shard beside it. Returns the
/// shards in order; a file that is not split yields one entry. `path` must be the first shard.
/// Throws Error(Model) for a wrong first shard, a file name that does not follow the
/// "-%05d-of-%05d.gguf" pattern, inconsistent split.* keys, a tensor present in two shards or a
/// tensor count other than split.tensors.count, and Error(Io) for a missing shard.
[[nodiscard]] std::vector<GgufFile> open_shards(const std::filesystem::path& path, GgufMode mode = GgufMode::Full);

}  // namespace halo::model
