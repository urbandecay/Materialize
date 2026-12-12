// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QSize>

#include <atomic>

namespace materialize {

struct DiffuseHeightLayers;

bool filterDiffuseHeightGl(QSize size, float extraSpread, DiffuseHeightLayers &layers,
                           const std::atomic_bool *cancel);

} // namespace materialize
