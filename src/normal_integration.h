// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <span>

namespace materialize {

inline constexpr int normalIntegrationDirections = 99;

inline std::span<const int> normalIntegrationPassEnds(bool interactive)
{
    // The original Height and AO editors yield after every five directions.
    static constexpr auto checkpoints = [] {
        constexpr int groupSize = 5;
        std::array<int, (normalIntegrationDirections + groupSize - 1) / groupSize> passes{};
        for (std::size_t i = 0; i < passes.size(); ++i)
            passes[i] = std::min(int(i + 1) * groupSize, normalIntegrationDirections);
        return passes;
    }();
    const std::span<const int> ends(checkpoints);
    return interactive ? ends : ends.last(1);
}

class NormalIntegrationOrientation {
public:
    explicit NormalIntegrationOrientation(const std::atomic_bool *sourceFlipped) : sourceFlipped_(sourceFlipped) {}

    bool live() const { return sourceFlipped_ != nullptr; }
    bool flipped() const { return sourceFlipped_ && sourceFlipped_->load(std::memory_order_relaxed); }
    bool sampledFlippedNormal() const { return sampledFlippedNormal_; }

    float multiplier()
    {
        // Flipping the encoded green channel negates the sampled Y slope.
        const bool reversed = flipped();
        sampledFlippedNormal_ |= reversed;
        return reversed ? -1.0f : 1.0f;
    }

private:
    const std::atomic_bool *sourceFlipped_;
    bool sampledFlippedNormal_ = false;
};

} // namespace materialize
