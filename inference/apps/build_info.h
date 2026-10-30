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

inline void print_build_info() {
    if (std::strcmp(INSTINCT_BUILD_COMMIT, "unknown") == 0) {
        std::printf("{\"schema\":\"instinct-build.v1\",\"commit\":null,"
                    "\"dirty\":true}\n");
        return;
    }
    std::printf("{\"schema\":\"instinct-build.v1\",\"commit\":\"%s\","
                "\"dirty\":%s}\n", INSTINCT_BUILD_COMMIT,
                INSTINCT_BUILD_DIRTY ? "true" : "false");
}