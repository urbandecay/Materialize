// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "material.h"

namespace materialize {

class NormalPreviewGl {
public:
    NormalPreviewGl();
    ~NormalPreviewGl();
    bool available(QSize size);
    QImage render(QSize size, const std::vector<NormalBandPixel> *base, const NormalLevels &levels,
        bool directX, const std::atomic_bool *cancel);

private:
    struct State;
    std::unique_ptr<State> state_;
};

bool filterNormalBandsGl(QSize size, NormalBands &bands, const std::atomic_bool *cancel);
bool filterEdgeBandsGl(QSize size, EdgeBands &bands, const std::atomic_bool *cancel);
QImage applyNormalBandsGl(QSize size, const NormalBands &bands, const NormalLevels &levels, bool directX,
    const std::atomic_bool *cancel);
QImage applyEdgeBandsGl(QSize size, const EdgeBands &bands, const EdgeLevels &levels, const std::atomic_bool *cancel);

} // namespace materialize
