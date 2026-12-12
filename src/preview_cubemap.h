// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QVector3D>

#include <cmath>
#include <vector>

namespace materialize::preview_geometry {

struct FaceUv {
    int face;
    float u, v;
};

constexpr int cubeFaceCount = 6;

inline FaceUv cubeUv(QVector3D direction)
{
    const float x = direction.x(), y = direction.y(), z = direction.z();
    const float ax = std::abs(x), ay = std::abs(y), az = std::abs(z);
    if (ax >= ay && ax >= az && ax > 0)
        return x > 0 ? FaceUv{0, -z / ax, -y / ax} : FaceUv{1, z / ax, -y / ax};
    if (ay >= az && ay > 0)
        return y > 0 ? FaceUv{2, x / ay, z / ay} : FaceUv{3, x / ay, -z / ay};
    if (az > 0)
        return z > 0 ? FaceUv{4, x / az, -y / az} : FaceUv{5, -x / az, -y / az};
    return {4, 0, 0};
}

inline QVector3D faceDirection(int face, float u, float v)
{
    switch (face) {
    case 0: return {1, -v, -u};
    case 1: return {-1, -v, u};
    case 2: return {u, 1, v};
    case 3: return {u, -1, -v};
    case 4: return {u, -v, 1};
    default: return {-u, -v, -1};
    }
}

inline float texelDirection(int i, int size)
{
    return (i + 0.5f) * 2 / size - 1;
}

std::vector<FaceUv> captureProbeCoordinates(int side);

} // namespace materialize::preview_geometry
