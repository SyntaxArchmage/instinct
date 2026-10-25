// benchmark-tool: thin CLI over the instinct_benchmark library.
//
//   benchmark-tool compare <actual.f32> <expected.f32> [--atol V] [--rtol V] [--exact]
//
// Raw f32 dumps are compared element-wise with |a-b| <= atol + rtol*|b|.
// --exact compares the raw bytes instead. Exit code 0 means the buffers match,
// 1 means they do not, 2 means a usage or I/O error.

#include "benchmark/compare.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: benchmark-tool compare <actual.f32> <expected.f32> "
                 "[--atol V] [--rtol V] [--exact]\n");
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || std::strcmp(argv[1], "compare") != 0) {
        usage();
        return 2;
    }

    const char* actual_path = argv[2];
    const char* expected_path = argv[3];
    double atol = 0.0;
    double rtol = 0.0;
    bool exact = false;

    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--exact") == 0) {
            exact = true;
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
    print_diff(diff);
    return diff.mismatches == 0 ? 0 : 1;
}
