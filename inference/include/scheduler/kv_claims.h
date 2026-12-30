#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace instinct::scheduler {
// Rebuilt from current live tables on each admission check. Future allocations
// keep their full reservation; only already shared physical blocks earn credit.
class KvClaims {
public:
    void add(int reservation, const std::vector<int>& physical) {
        used_ += reservation;
        for (int id : physical) {
            if (id >= 0 && !physical_.insert(id).second) --used_;
        }
    }
    std::int64_t used() const { return used_; }
    int need(int reservation, const std::vector<int>& exact_source) const {
        std::unordered_set<int> credited;
        for (int id : exact_source) {
            if (id >= 0 && physical_.count(id)) credited.insert(id);
        }
        return std::max(0, reservation - static_cast<int>(credited.size()));
    }
private:
    std::int64_t used_ = 0;
    std::unordered_set<int> physical_;
};
}  // namespace instinct::scheduler
