// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QVector3D>

#include <algorithm>
#include <cmath>

namespace materialize {

inline constexpr float pointLightRange = 200;
inline constexpr float vertexLightAttenuation = 25 / (pointLightRange * pointLightRange);
inline constexpr float gammaDielectricReflectance = 0.2209163f;
// The LightDot material is a fully rough, black dielectric with an emissive tint.
inline constexpr float lightMarkerReflectionWeight = 0.72f * gammaDielectricReflectance;

inline QVector3D vertexPointLight(QVector3D world, QVector3D normal, QVector3D light, QVector3D illumination)
{
    const QVector3D ray = light - world;
    const float squared = std::max(ray.lengthSquared(), 0.000001f);
    const float cosine = std::max(0.0f, QVector3D::dotProduct(normal, ray) / std::sqrt(squared));
    const QVector3D gamma = illumination * (cosine / (1 + vertexLightAttenuation * squared));
    const auto linear = [](float value) {
        return value * (value * (value * 0.305306011f + 0.682171111f) + 0.012522878f);
    };
    return {linear(gamma.x()), linear(gamma.y()), linear(gamma.z())};
}

inline QVector3D gammaVertexLighting(QVector3D linear)
{
    const auto gamma = [](float value) {
        return std::max(0.0f, 1.055f * std::pow(std::max(0.0f, value), 1.0f / 2.4f) - 0.055f);
    };
    return {gamma(linear.x()), gamma(linear.y()), gamma(linear.z())};
}

} // namespace materialize
