// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "material.h"

namespace materialize {

// Integrates the normal slopes before the Height panel applies gain, contrast, and bias.
std::shared_ptr<const PreviewField> integrateNormalHeight(const QImage &normal,
    float spread, float boost, bool directX, const std::atomic_bool *cancel, const PreviewFieldUpdate &update = {},
    const std::atomic_bool *sourceFlipped = nullptr, QSize targetSize = {});

} // namespace materialize
