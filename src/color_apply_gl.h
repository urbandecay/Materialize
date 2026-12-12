// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "gl_runtime.h"

#include <QImage>

#include <atomic>
#include <span>

namespace materialize {

struct DiffuseLevels;
struct PropertyLevels;
struct PreviewField;

void setDiffuseUniforms(GLuint program, const DiffuseLevels &levels);
void setPropertyUniforms(GLuint program, const PropertyLevels &levels);
QImage applyDiffuseGl(const PreviewField &field, const DiffuseLevels &levels, const std::atomic_bool *cancel);
QImage applyPropertyGl(const PreviewField &field, const PropertyLevels &levels, QSize metalSize,
    std::span<const float> metal, const std::atomic_bool *cancel);

} // namespace materialize
