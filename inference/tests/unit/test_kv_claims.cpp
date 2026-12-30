#include "scheduler/kv_claims.h"

#include "scheduler_fixture.h"
#include <numeric>

int main() {
    using instinct::scheduler::KvClaims;
    // Logical reservations alone reject three 32K+128 requests at 576 blocks.
    // Actual common128 block ownership makes the same three requests fit.
    std::vector<int> a(257), b(257), c(257);
    std::iota(a.begin(), a.end(), 0);
    std::iota(b.begin(), b.end(), 0);
    std::iota(c.begin(), c.end(), 0);
    std::iota(b.begin() + 128, b.end(), 300);
    std::iota(c.begin() + 128, c.end(), 600);
    KvClaims claims;
    claims.add(259, a);
    claims.add(259, b);
    CHECK(claims.used() == 390);
    CHECK(claims.need(259, c) == 131);
    CHECK(claims.used() + claims.need(259, c) == 521);
    CHECK(3 * 259 > 576 && 521 <= 576);
    // Missing physical evidence earns no candidate credit. Future headroom is
    // still reserved even when only a small prefix has been allocated so far.
    CHECK(claims.need(259, {}) == 259);
    KvClaims growing;
    growing.add(10, {0, 1});
    growing.add(10, {0, 2});
    CHECK(growing.used() == 19);
    CHECK(growing.need(10, {0, 0, -1, 9}) == 9);
    // Rebuilding after a live request ends removes its ownership evidence;
    // recycled IDs cannot inherit sharing credit from an earlier request.
    KvClaims remaining;
    remaining.add(10, {2});
    CHECK(remaining.used() == 10);
    CHECK(remaining.need(10, {0, 1}) == 10);
    KvClaims unknown;
    unknown.add(10, {});
    unknown.add(10, {});
    CHECK(unknown.used() == 20 && unknown.need(10, {0}) == 10);
}
