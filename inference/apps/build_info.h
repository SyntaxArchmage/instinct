#pragma once

// Engine binaries print their build identity as an instinct-build.v1 JSON
// object, parsed by benchmark/harness/bench.py. The values come from the
// generated stamp header; a tree built without it reports an unknown commit
// and dirty, so the readout gate refuses to attribute its numbers to a commit.
#if __has_include("instinct-build-stamp.h")
#include "instinct-build-stamp.h"
#else
#define INSTINCT_BUILD_COMMIT "unknown"
#define INSTINCT_BUILD_DIRTY 1
#endif

#include <cstdio>
#include <cstring>

#include <string_view>

// The commit this binary was built from, empty when the build tree has no
// stamp. Shared by --build-info and the /model identity block so both report
// the same thing about one binary.
inline std::string_view build_commit() {
    return std::strcmp(INSTINCT_BUILD_COMMIT, "unknown") == 0
               ? std::string_view{}
               : std::string_view(INSTINCT_BUILD_COMMIT);
}

inline bool build_dirty() { return INSTINCT_BUILD_DIRTY != 0; }

inline void print_build_info() {
    const std::string_view commit = build_commit();
    if (commit.empty()) {
        std::printf("{\"schema\":\"instinct-build.v1\",\"commit\":null,"
                    "\"dirty\":true}\n");
        return;
    }
    std::printf("{\"schema\":\"instinct-build.v1\",\"commit\":\"%s\","
                "\"dirty\":%s}\n", commit.data(),
                build_dirty() ? "true" : "false");
}