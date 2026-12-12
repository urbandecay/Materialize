// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QSize>

#include <atomic>

namespace materialize {

struct DiffuseLayers;

bool filterDiffuseLayersGl(DiffuseLayers &layers, int detailRadius, int averageRadius, const std::atomic_bool *cancel);
bool filterPropertyLayersGl(DiffuseLayers &layers, QSize size, int detailRadius, int sampleRadius,
    const std::atomic_bool *cancel);

} // namespace materialize
