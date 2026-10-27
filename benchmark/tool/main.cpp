// benchmark-tool: thin CLI over the instinct_benchmark library.
//
//   benchmark-tool compare <actual.f32> <expected.f32>
//       [--atol V] [--rtol V] [--exact] [--top1]
//   benchmark-tool tokens <actual.i32> <expected.i32>
//
// Raw f32 dumps are compared element-wise with |a-b| <= atol + rtol*|b|.
// --exact compares the raw bytes instead. --top1 reports argmax/margin for both
// buffers and makes an argmax mismatch fail the comparison. `tokens` compares
// i32 token sequences and reports their equal leading prefix, so a shorter
// sequence that hits EOS is not a size error. Exit code 0 means the buffers
// match, 1 means they do not, 2 means a usage or I/O error.

#include "benchmark/compare.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: benchmark-tool compare <actual.f32> <expected.f32> "
                 "[--atol V] [--rtol V] [--exact] [--top1]\n"
                 "       benchmark-tool tokens <actual.i32> <expected.i32>\n");
}

bool parse_tolerance(const char* text, double* value) {
    char* end = nullptr;
    const double parsed = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) return false;
    *value = parsed;
    return true;
}

// Reads a dump in one pass. T is the element type used for comparison, so float
// dumps are read directly into floats instead of bytes plus a second copy.
template <typename T>
bool read_dump(const char* path, std::vector<T>* data, std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        *error = std::string("cannot open ") + path;
        return false;
    }
    const std::streamoff bytes = stream.tellg();
    if (bytes <= 0) {
        *error = std::string("empty or unreadable dump: ") + path;
        return false;
    }
    if (static_cast<std::uintmax_t>(bytes) % sizeof(T) != 0) {
        *error = std::string("dump size is not a multiple of the element size: ") + path;
        return false;
    }
    data->resize(static_cast<std::size_t>(bytes) / sizeof(T));
    stream.seekg(0, std::ios::beg);
    stream.read(reinterpret_cast<char*>(data->data()), bytes);
    if (!stream) {
        *error = std::string("cannot read ") + path;
        return false;
    }
    return true;
}

void print_diff(const benchmark::Diff& diff) {
    std::printf("exact=%d mismatches=%zu max_abs=%.9g max_rel=%.9g ",
                diff.exact ? 1 : 0, diff.mismatches, diff.max_abs, diff.max_rel);
    if (diff.first_bad == benchmark::Diff::npos) {
        std::printf("first_bad=none\n");
    } else {
        std::printf("first_bad=%zu\n", diff.first_bad);
    }
}

struct Top1 {
    std::size_t index = 0;
    float value = 0.0f;
    float margin = 0.0f;
};

Top1 top1(const std::vector<float>& values) {
    Top1 result;
    result.index = static_cast<std::size_t>(
        std::max_element(values.begin(), values.end()) - values.begin());
    result.value = values[result.index];
    float second = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != result.index && values[i] > second) second = values[i];
    }
    result.margin = result.value - second;
    return result;
}

int compare_tokens(const char* actual_path, const char* expected_path) {
    std::string error;
    std::vector<std::int32_t> actual;
    std::vector<std::int32_t> expected;
    if (!read_dump(actual_path, &actual, &error) ||
        !read_dump(expected_path, &expected, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 2;
    }
    const benchmark::TokenDiff diff = benchmark::compare_token_sequences(
        actual.data(), actual.size(), expected.data(), expected.size());
    std::printf("tokens=%zu expected_tokens=%zu matched_prefix=%zu %s\n",
                diff.actual_size, diff.expected_size, diff.matched_prefix,
                diff.same ? "MATCH" : "MISMATCH");
    // Only the divergence needs reading: a whole-stream dump is unreadable for
    // long generations and tells nothing beyond matched_prefix.
    if (!diff.same) {
        constexpr std::size_t kContext = 3;
        const std::size_t first = diff.matched_prefix > kContext ? diff.matched_prefix - kContext : 0;
        for (const bool is_actual : {true, false}) {
            const std::vector<std::int32_t>& stream = is_actual ? actual : expected;
            const std::size_t last = std::min(stream.size(), diff.matched_prefix + kContext);
            std::fputs(is_actual ? "actual:" : "expected:", stdout);
            for (std::size_t i = first; i < last; ++i) {
                std::printf(is_actual && i == diff.matched_prefix ? " [%d]" : " %d", stream[i]);
            }
            std::printf("\n");
        }
    }
    return diff.same ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        usage();
        return 2;
    }
    const char* actual_path = argv[2];
    const char* expected_path = argv[3];
    if (std::strcmp(argv[1], "tokens") == 0) {
        if (argc != 4) {
            usage();
            return 2;
        }
        return compare_tokens(actual_path, expected_path);
    }
    if (std::strcmp(argv[1], "compare") != 0) {
        usage();
        return 2;
    }
    double atol = 0.0;
    double rtol = 0.0;
    bool exact = false;
    bool check_top1 = false;

    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--exact") == 0) {
            exact = true;
        } else if (std::strcmp(argv[i], "--top1") == 0) {
            check_top1 = true;
        } else if (std::strcmp(argv[i], "--atol") == 0) {
            if (i + 1 >= argc || !parse_tolerance(argv[++i], &atol)) {
                std::fprintf(stderr, "error: --atol requires a finite non-negative value\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--rtol") == 0) {
            if (i + 1 >= argc || !parse_tolerance(argv[++i], &rtol)) {
                std::fprintf(stderr, "error: --rtol requires a finite non-negative value\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "error: unknown option: %s\n", argv[i]);
            usage();
            return 2;
        }
    }

    std::string error;
    if (exact) {
        std::vector<unsigned char> actual;
        std::vector<unsigned char> expected;
        if (!read_dump(actual_path, &actual, &error) ||
            !read_dump(expected_path, &expected, &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 2;
        }
        if (actual.size() != expected.size()) {
            std::fprintf(stderr, "error: size mismatch (%zu vs %zu bytes)\n", actual.size(),
                         expected.size());
            return 2;
        }
        const benchmark::Diff diff =
            benchmark::compare_exact(actual.data(), expected.data(), actual.size());
        print_diff(diff);
        return diff.exact ? 0 : 1;
    }

    std::vector<float> actual;
    std::vector<float> expected;
    if (!read_dump(actual_path, &actual, &error) ||
        !read_dump(expected_path, &expected, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 2;
    }
    if (actual.size() != expected.size()) {
        std::fprintf(stderr, "error: size mismatch (%zu vs %zu floats)\n", actual.size(),
                     expected.size());
        return 2;
    }

    const benchmark::Diff diff =
        benchmark::compare_floats(actual.data(), expected.data(), actual.size(), atol, rtol);
    const Top1 actual_top = top1(actual);
    const Top1 expected_top = top1(expected);
    const bool top1_match = actual_top.index == expected_top.index;
    std::printf("top1: actual=%zu (%.9g, margin %.9g) expected=%zu (%.9g, margin %.9g) %s\n",
                actual_top.index, actual_top.value, actual_top.margin, expected_top.index,
                expected_top.value, expected_top.margin,
                top1_match ? "match" : "MISMATCH");
    print_diff(diff);
    return (diff.mismatches == 0 && (!check_top1 || top1_match)) ? 0 : 1;
}
