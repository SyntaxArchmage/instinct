// benchmark-tool: thin CLI over the instinct_benchmark library.
//
//   benchmark-tool compare <actual.f32> <expected.f32>
//       [--atol V] [--rtol V] [--exact] [--top1] [--top1-margin V]
//       [--topk N] [--json-out FILE]
//   benchmark-tool tokens <actual.i32> <expected.i32> [--json-out FILE]
//
// Raw f32 dumps are compared element-wise with |a-b| <= atol + rtol*|b|.
// --exact compares the raw bytes instead. --top1 reports argmax/margin for both
// buffers and makes an argmax mismatch fail the comparison;
// --top1-margin V tolerates a mismatch when the expected margin is below V.
// KL(P_expected || P_actual) is always reported, and --topk N additionally
// reports the overlap of the two top-N token sets. --json-out FILE writes the
// same verdict as an instinct-compare.v1 (compare) or instinct-token-compare.v1
// (tokens) report for machine consumers.
// `tokens` compares i32 token sequences
// and reports their equal leading prefix, so a shorter sequence that hits EOS
// is not a size error. Exit code 0 means the buffers match, 1 means they do
// not, 2 means a usage or I/O error.

#include "benchmark/compare.h"

#include "option_parse.h"

#include <algorithm>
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
                 "[--atol V] [--rtol V] [--exact] [--top1] [--top1-margin V] "
                 "[--topk N] [--json-out FILE]\n"
                 "       benchmark-tool tokens <actual.i32> <expected.i32> "
                 "[--json-out FILE]\n");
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

// JSON has no NaN/Infinity: a value the comparison could not bound (an infinite
// top-1 margin, a relative error against a zero reference) is reported as null.
void append_json_number(std::string* out, double value) {
    if (!std::isfinite(value)) {
        *out += "null";
        return;
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    *out += buffer;
}

void append_json_uint(std::string* out, std::size_t value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%zu", value);
    *out += buffer;
}

// instinct-compare.v1 (contract/schema/instinct-compare.v1.json). The readout
// harness reads this instead of parsing the human report, so a parity entry
// carries the distribution metrics it was decided on.
std::string compare_report_json(const benchmark::Diff& diff,
                                const benchmark::DistributionDiff& distribution,
                                std::size_t top_k, bool check_top1,
                                bool gated_mismatch, bool ok) {
    std::string out;
    out.reserve(512);
    out += "{\"schema\":\"instinct-compare.v1\",\"ok\":";
    out += ok ? "true" : "false";
    out += ",\"mismatches\":";
    append_json_uint(&out, diff.mismatches);
    out += ",\"first_bad\":";
    if (diff.first_bad == benchmark::Diff::npos) {
        out += "null";
    } else {
        append_json_uint(&out, diff.first_bad);
    }
    out += ",\"max_abs\":";
    append_json_number(&out, diff.max_abs);
    out += ",\"max_rel\":";
    append_json_number(&out, diff.max_rel);
    out += ",\"top1_actual\":";
    append_json_uint(&out, distribution.top1_actual);
    out += ",\"top1_expected\":";
    append_json_uint(&out, distribution.top1_expected);
    out += ",\"top1_match\":";
    out += distribution.top1_actual == distribution.top1_expected ? "true" : "false";
    out += ",\"top1_gated\":";
    out += check_top1 ? (gated_mismatch ? "true" : "false") : "null";
    out += ",\"margin_actual\":";
    append_json_number(&out, distribution.margin_actual);
    out += ",\"margin_expected\":";
    append_json_number(&out, distribution.margin_expected);
    out += ",\"kl_expected_actual\":";
    append_json_number(&out, distribution.kl_expected_actual);
    out += ",\"topk\":";
    if (top_k == 0) {
        out += "null";
    } else {
        append_json_uint(&out, distribution.topk_actual.size());
    }
    out += ",\"topk_overlap\":";
    if (top_k == 0) {
        out += "null";
    } else {
        append_json_uint(&out, distribution.topk_overlap);
    }
    out += "}\n";
    return out;
}


// Bound the printed set; the comparison itself clamps to the dump length.
constexpr long kMaxTopK = 1024;

// instinct-token-compare.v1 (contract/schema/instinct-token-compare.v1.json).
// The token stream's equivalence metric is the equal leading prefix, so that is
// what a generation parity entry records instead of only an exit code.
std::string token_report_json(const benchmark::TokenDiff& diff) {
    std::string out;
    out.reserve(160);
    out += "{\"schema\":\"instinct-token-compare.v1\",\"ok\":";
    out += diff.same ? "true" : "false";
    out += ",\"tokens\":";
    append_json_uint(&out, diff.actual_size);
    out += ",\"expected_tokens\":";
    append_json_uint(&out, diff.expected_size);
    out += ",\"matched_prefix\":";
    append_json_uint(&out, diff.matched_prefix);
    out += "}\n";
    return out;
}

int compare_tokens(const char* actual_path, const char* expected_path,
                   const char* json_out) {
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
    if (json_out != nullptr &&
        !benchmark_tool::write_raw(json_out, token_report_json(diff))) {
        return 2;
    }
    return diff.same ? 0 : 1;
}

}  // namespace

// Every value-bearing option in this tool is `--flag V`; one reader keeps the
// missing-value error identical across subcommands.
const char* option_value(int argc, char** argv, int index) {
    if (index + 1 >= argc) {
        std::fprintf(stderr, "error: %s requires a value\n", argv[index]);
        return nullptr;
    }
    return argv[index + 1];
}

int main(int argc, char** argv) {
    if (argc < 4) {
        usage();
        return 2;
    }
    const char* actual_path = argv[2];
    const char* expected_path = argv[3];
    if (std::strcmp(argv[1], "tokens") == 0) {
        // `tokens` has exactly one option, so anything else is a mistake.
        const char* json_out = nullptr;
        for (int i = 4; i < argc; ++i) {
            if (std::strcmp(argv[i], "--json-out") != 0) {
                std::fprintf(stderr, "error: unknown option: %s\n", argv[i]);
                usage();
                return 2;
            }
            json_out = option_value(argc, argv, i);
            if (json_out == nullptr) return 2;
            ++i;
        }
        return compare_tokens(actual_path, expected_path, json_out);
    }
    if (std::strcmp(argv[1], "compare") != 0) {
        usage();
        return 2;
    }
    double atol = 0.0;
    double rtol = 0.0;
    bool exact = false;
    bool check_top1 = false;
    double top1_margin = 0.0;
    std::size_t top_k = 0;
    const char* json_out = nullptr;

    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--exact") == 0) {
            exact = true;
        } else if (std::strcmp(argv[i], "--json-out") == 0) {
            json_out = option_value(argc, argv, i);
            if (json_out == nullptr) return 2;
            ++i;
            continue;
        } else if (std::strcmp(argv[i], "--top1") == 0) {
            check_top1 = true;
        } else if (std::strcmp(argv[i], "--topk") == 0) {
            long parsed = 0;
            if (i + 1 >= argc ||
                !benchmark_tool::parse_long_option(argv[++i], 0, kMaxTopK, &parsed)) {
                std::fprintf(stderr, "error: --topk requires an integer in [0, %ld]\n",
                             kMaxTopK);
                return 2;
            }
            top_k = static_cast<std::size_t>(parsed);
        } else if (std::strcmp(argv[i], "--top1-margin") == 0) {
            if (i + 1 >= argc || !parse_tolerance(argv[++i], &top1_margin)) {
                std::fprintf(stderr,
                             "error: --top1-margin requires a finite non-negative value\n");
                return 2;
            }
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
    const benchmark::DistributionDiff distribution = benchmark::compare_distributions(
        actual.data(), expected.data(), actual.size(), top_k);
    const bool top1_match = distribution.top1_actual == distribution.top1_expected;
    // An argmax mismatch is only informative when the reference is confident;
    // below the gate the reference itself cannot distinguish the top tokens.
    const bool gated_mismatch =
        check_top1 && !top1_match && distribution.margin_expected < top1_margin;
    std::printf("top1: actual=%zu (margin %.9g) expected=%zu (margin %.9g) %s\n",
                distribution.top1_actual, distribution.margin_actual,
                distribution.top1_expected, distribution.margin_expected,
                top1_match ? "match" : (gated_mismatch ? "MISMATCH (gated)" : "MISMATCH"));
    std::printf("kl: expected||actual=%.9g\n", distribution.kl_expected_actual);
    const auto print_set = [](const char* label, const std::vector<std::size_t>& indices) {
        std::printf("%s:", label);
        for (const std::size_t index : indices) std::printf(" %zu", index);
        std::printf("\n");
    };
    if (top_k > 0) {
        std::printf("topk: k=%zu overlap=%zu\n", distribution.topk_actual.size(),
                    distribution.topk_overlap);
        print_set("topk_actual", distribution.topk_actual);
        print_set("topk_expected", distribution.topk_expected);
    }
    print_diff(diff);
    const bool ok =
        diff.mismatches == 0 && (!check_top1 || top1_match || gated_mismatch);
    if (json_out != nullptr &&
        !benchmark_tool::write_raw(
            json_out, compare_report_json(diff, distribution, top_k, check_top1,
                                          gated_mismatch, ok))) {
        return 2;
    }
    return ok ? 0 : 1;
}
