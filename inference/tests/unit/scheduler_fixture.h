#pragma once

// Shared by the scheduler unit tests: the failure convention (a thrown
// runtime_error carrying the failed expression) and the invalid-argument
// probe. The macro guard matches cuda_fixture.h, so a test that includes two
// fixtures still compiles.

#include <stdexcept>
#include <string>

#ifndef INSTINCT_TEST_CHECK
#define INSTINCT_TEST_CHECK
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)
#endif

namespace instinct::test {
// Passes when `call` throws std::invalid_argument; otherwise reports which
// misuse was wrongly accepted.
template <typename F>
void expect_invalid_argument(F&& call, const char* what) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("accepted: ") + what);
}
}  // namespace instinct::test