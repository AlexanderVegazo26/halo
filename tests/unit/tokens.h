#pragma once
// Token-list comparison for the tests, as a gtest assertion that says where two generations diverge:
// EXPECT_TRUE(halo::test::same_tokens(got, want, "replay vs plain")) fails with the number of differing
// steps, the first and last one, and the longest run of one id on each side, then both lists, instead of
// two bare vectors. The Q-0086 GPU-gate flakes give wholly wrong outputs (all-zero logits argmax to one
// id); a long one-id run on one side shows that from the log alone, without rerunning the flake.
// Header-only; include it as "../tokens.h" from a tests/unit/<area>/ file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <sstream>
#include <string>
#include <string_view>

namespace halo::test {

// How many leading tokens a and b share.
inline std::size_t common_prefix(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// "[1 2 3]"
inline std::string token_list(std::span<const std::int32_t> t) {
    std::ostringstream s;
    s << '[';
    for (std::size_t i = 0; i < t.size(); ++i) s << (i ? " " : "") << t[i];
    s << ']';
    return s.str();
}

namespace detail {

// "R x id I": the longest run of one id in t[from..].
inline std::string longest_run(std::span<const std::int32_t> t, std::size_t from) {
    if (from >= t.size()) return "none";
    std::size_t best = 0, best_at = from, run = 0;
    for (std::size_t i = from; i < t.size(); ++i) {
        run = (i > from && t[i] == t[i - 1]) ? run + 1 : 1;
        if (run > best) {
            best = run;
            best_at = i;
        }
    }
    std::ostringstream s;
    s << best << " x id " << t[best_at];
    return s.str();
}

}  // namespace detail

// Equality of two generated token lists. A failure names the size mismatch (if any), the number of
// differing steps over the common length, the first differing step with both ids, the last one, the
// longest one-id run on each side from the first difference on, then both lists.
inline ::testing::AssertionResult same_tokens(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
                                              std::string_view what = {}) {
    if (a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin())) {
        return ::testing::AssertionSuccess() << "all " << a.size() << " tokens equal";
    }
    const std::size_t n = std::min(a.size(), b.size());
    const std::size_t first = common_prefix(a, b);
    std::size_t diffs = 0, last = first;
    for (std::size_t i = first; i < n; ++i) {
        if (a[i] == b[i]) continue;
        ++diffs;
        last = i;
    }
    ::testing::AssertionResult r = ::testing::AssertionFailure();
    if (!what.empty()) r << what << ": ";
    if (a.size() != b.size()) r << "sizes differ: " << a.size() << " vs " << b.size() << "; ";
    if (diffs == 0) {
        r << "the first " << n << " tokens are equal";
    } else {
        r << diffs << " of " << n << " tokens differ; first at step " << first << ": " << a[first] << " vs " << b[first]
          << "; last at step " << last;
    }
    r << "; longest one-id run from step " << first << ": " << detail::longest_run(a, first) << " vs "
      << detail::longest_run(b, first) << "\n  got  " << token_list(a) << "\n  want " << token_list(b);
    return r;
}

}  // namespace halo::test
