// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "material.h"

#include <optional>

namespace materialize {

struct AlignmentTextures {
    unsigned corrected, lens;
};

// The caller owns and activates the OpenGL context.
class AlignmentGl {
public:
    AlignmentTextures render(const QImage &image, const AlignmentTransform &transform, float aspect,
        bool half = false, const std::atomic_bool *cancel = nullptr, QSize targetSize = {}, bool mipmapped = true);
    void clear();

private:
    void upload(const QImage &image, QSize targetSize, unsigned targetFormat, bool mipmapped);

    unsigned program_ = 0;
    std::array<unsigned, 3> textures_{};
    unsigned perspectiveTarget_ = 0;
    std::array<unsigned, 2> perspectiveCoordinates_{};
    std::array<std::optional<float>, 2> perspective_;
    QSize size_;
    qint64 sourceKey_ = -1;
    unsigned targetFormat_ = 0;
    bool mipmapped_ = false;
    int sourceLastLevel_ = 0;
    std::optional<AlignmentTransform> cached_;
    float aspect_ = 1;
};

bool alignMapsGl(Material &material, const AlignmentTransform &transform, float aspect, const std::atomic_bool *cancel);

} // namespace materialize
