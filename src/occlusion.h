// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "normal_integration.h"

#include <QImage>

#include <array>
#include <atomic>
#include <functional>
#include <vector>

namespace materialize {

struct HeightField;

inline constexpr int occlusionSamples = 50;

const std::array<float, normalIntegrationDirections * 2> &occlusionRays();

bool integrateOcclusionGl(const QImage &normal, const QImage &height, QSize size,
    float spread, float depth, bool directX, std::vector<float> &result, const std::atomic_bool *cancel,
    const std::function<void()> &checkpoint, NormalIntegrationOrientation &orientation,
    const HeightField *detailHeight = nullptr);

} // namespace materialize
