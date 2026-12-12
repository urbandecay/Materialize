// SPDX-License-Identifier: GPL-3.0-only
#include "preview_environment.h"
#include "bc1.h"
#include "parallel_rows.h"
#include "preview_cubemap.h"
#include "preview_texture.h"

#include <QFile>
#include <QPoint>
#include <QtCore/qfloat16.h>
#include <QtEndian>

#include <array>
#include <bit>
#include <cmath>
#include <cstring>

namespace materialize {
namespace {

using Vec = QVector3D;
constexpr int probeSize = 256;
constexpr int smoothMips = 6;
constexpr int ambientMip = 7;
constexpr int backgroundMip = 1;

using preview_geometry::FaceUv;
using preview_geometry::cubeFaceCount;
using preview_geometry::cubeUv;
using preview_geometry::faceDirection;
using preview_geometry::texelDirection;

struct CubeLevel {
    int size = 0;
    std::vector<Vec> pixels;

    explicit CubeLevel(int side) : size(side), pixels(std::size_t(side) * side * cubeFaceCount) {}

    std::size_t index(int face, int x, int y) const
    {
        return (std::size_t(face) * size + y) * size + x;
    }

    Vec at(int face, int x, int y) const
    {
        const bool insideX = x >= 0 && x < size;
        const bool insideY = y >= 0 && y < size;
        if (insideX && insideY)
            return pixels[index(face, x, y)];
        if (!insideX && !insideY) {
            // Distribute the missing bilinear tap across the three faces at this corner.
            const int sx = std::clamp(x, 0, size - 1);
            const int sy = std::clamp(y, 0, size - 1);
            return (at(face, sx, sy) + at(face, x, sy) + at(face, sx, y)) / 3;
        }

        const auto adjacent = cubeUv(faceDirection(face, texelDirection(x, size), texelDirection(y, size)));
        const int sx = std::clamp(int((adjacent.u + 1) * 0.5f * size), 0, size - 1);
        const int sy = std::clamp(int((adjacent.v + 1) * 0.5f * size), 0, size - 1);
        return pixels[index(adjacent.face, sx, sy)];
    }

    Vec sample(FaceUv uv) const
    {
        return interpolate(uv.face, texel(uv));
    }

    Vec sampleDirect3D(FaceUv uv) const
    {
        return interpolate(uv.face, snapLinearTexel(texel(uv)));
    }

    Vec sampleBackground(Vec normal) const
    {
        constexpr float offset = 0.025f;
        const auto perturbed = [offset](float value) {
            return std::array{value - offset, value + 0.0f, value + offset};
        };
        const std::array coordinates{perturbed(normal.x()), perturbed(normal.y()), perturbed(normal.z())};
        const int face = cubeUv(normal).face;
        const int major = face / 2;
        struct Projection {
            int u, v;
            bool reverseU, reverseV;
        };
        constexpr std::array<Projection, cubeFaceCount> projections{{
            {2, 1, true, true}, {2, 1, false, true}, {0, 2, false, false},
            {0, 2, false, true}, {0, 1, false, true}, {0, 1, true, true},
        }};
        const auto &[uAxis, vAxis, reverseU, reverseV] = projections[face];
        const auto &denominators = coordinates[major];
        const auto largestOffset = [&](int axis) {
            const auto &values = coordinates[axis];
            return std::max(std::abs(values.front()), std::abs(values.back()));
        };
        const float weakestMajor = face % 2 == 0 ? denominators.front() : -denominators.back();
        Vec color;
        if (weakestMajor <= std::max(largestOffset(uAxis), largestOffset(vAxis))) {
            // Near a seam, choose the face separately for each direction.
            for (float z : coordinates[2])
                for (float y : coordinates[1])
                    for (float x : coordinates[0])
                        color += sample(cubeUv({x, y, z}));
            return color;
        }

        // On one face, each projected coordinate depends only on its axis and the major axis.
        std::array<std::array<LinearTap, 3>, 3> u, v;
        for (int i = 0; i < 3; ++i) {
            const float divisor = std::abs(denominators[i]);
            for (int j = 0; j < 3; ++j) {
                const float su = coordinates[uAxis][j], sv = coordinates[vAxis][j];
                u[i][j] = linearTap(texel((reverseU ? -su : su) / divisor));
                v[i][j] = linearTap(texel((reverseV ? -sv : sv) / divisor));
            }
        }
        for (int z = 0; z < 3; ++z) {
            for (int y = 0; y < 3; ++y) {
                for (int x = 0; x < 3; ++x) {
                    const std::array tap{x, y, z};
                    const int i = tap[major];
                    color += interpolate(face, u[i][tap[uAxis]], v[i][tap[vAxis]]);
                }
            }
        }
        return color;
    }

private:
    struct LinearTap {
        int index;
        float fraction;
    };

    float texel(float coordinate) const
    {
        return (coordinate + 1) * 0.5f * size - 0.5f;
    }

    QVector2D texel(FaceUv uv) const
    {
        return {texel(uv.u), texel(uv.v)};
    }

    static LinearTap linearTap(float coordinate)
    {
        const int index = std::floor(coordinate);
        return {index, coordinate - index};
    }

    Vec interpolate(int face, QVector2D atTexel) const
    {
        return interpolate(face, linearTap(atTexel.x()), linearTap(atTexel.y()));
    }

    Vec interpolate(int face, LinearTap x, LinearTap y) const
    {
        const auto [ix, wx] = x;
        const auto [iy, wy] = y;
        Vec topLeft, topRight, bottomLeft, bottomRight;
        if (ix >= 0 && ix < size - 1 && iy >= 0 && iy < size - 1) {
            const auto *top = pixels.data() + index(face, ix, iy);
            const auto *bottom = top + size;
            topLeft = top[0];
            topRight = top[1];
            bottomLeft = bottom[0];
            bottomRight = bottom[1];
        } else {
            topLeft = at(face, ix, iy);
            topRight = at(face, ix + 1, iy);
            bottomLeft = at(face, ix, iy + 1);
            bottomRight = at(face, ix + 1, iy + 1);
        }
        const Vec a = topLeft * (1 - wx) + topRight * wx;
        const Vec b = bottomLeft * (1 - wx) + bottomRight * wx;
        return a * (1 - wy) + b * wy;
    }
};

CubeLevel readCubemap(const QString &name)
{
    QFile file(QStringLiteral(":/materialize/environments/%1.bc1").arg(name));
    if (!file.open(QIODevice::ReadOnly))
        return CubeLevel(0);

    const QByteArray data = file.readAll();
    if (data.size() < 12 || std::memcmp(data.constData(), "MCB1", 4) != 0)
        return CubeLevel(0);

    const auto *bytes = reinterpret_cast<const uchar *>(data.constData());
    const int width = qFromLittleEndian<quint32>(bytes + 4);
    const int levels = qFromLittleEndian<quint32>(bytes + 8);
    if (width != 512 || levels != 10)
        return CubeLevel(0);

    int faceBytes = 0;
    for (int mip = 0; mip < levels; ++mip) {
        const int side = width >> mip;
        faceBytes += bc1Bytes(QSize(side, side));
    }
    if (data.size() != 12 + cubeFaceCount * faceBytes)
        return CubeLevel(0);

    CubeLevel result(width);
    for (int face = 0; face < cubeFaceCount; ++face) {
        decodeBc1(QSize(width, width), bytes + 12 + face * faceBytes,
            [&](int x, int y, Vec color) { result.pixels[result.index(face, x, y)] = color; });
    }
    return result;
}

template<typename Sample>
CubeLevel makeCube(int size, Sample sample, int work = 1)
{
    CubeLevel output(size);
    rows(QSize(size, cubeFaceCount * size), [&](int row) {
        const int face = row / size;
        const int y = row % size;
        for (int x = 0; x < size; ++x) {
            output.pixels[output.index(face, x, y)] = sample(FaceUv{face, texelDirection(x, size), texelDirection(y, size)});
        }
    }, work);
    return output;
}

Vec halfColor(Vec value)
{
    return {float(qfloat16(value.x())), float(qfloat16(value.y())), float(qfloat16(value.z()))};
}

CubeLevel captureProbe(const QString &name)
{
    const auto source = readCubemap(name);
    if (source.size == 0)
        return CubeLevel(0);

    static const auto coordinates = preview_geometry::captureProbeCoordinates(probeSize);
    CubeLevel result(probeSize);
    rows(QSize(probeSize, cubeFaceCount * probeSize), [&](int row) {
        const auto start = std::size_t(row) * probeSize;
        for (std::size_t i = start; i < start + probeSize; ++i) {
            const Vec color = source.sampleDirect3D(coordinates[i]);
            // The probe's sphere shader boosts its environment colors before capture.
            result.pixels[i] = halfColor(color + Vec(color.x() * color.x(), color.y() * color.y(), color.z() * color.z()));
        }
    });
    return result;
}

Vec foldCubeTap(Vec direction, Vec face)
{
    const Vec clamped(std::clamp(direction.x(), -1.0f, 1.0f),
        std::clamp(direction.y(), -1.0f, 1.0f), std::clamp(direction.z(), -1.0f, 1.0f));
    const Vec edge = direction - clamped;
    return clamped - face * std::max({std::abs(edge.x()), std::abs(edge.y()), std::abs(edge.z())});
}

constexpr std::array blurTaps{-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f};
using BlurWeights = std::array<float, blurTaps.size()>;

Vec blurFaceInterior(const CubeLevel &source, int face, int x, int y, const BlurWeights &weights)
{
    // On one face the taps land on exact source texel centers. The shader's
    // two world-space blur axes can run along either face axis in either direction.
    constexpr std::array<QPoint, cubeFaceCount> alongU{{{0, -1}, {0, 1}, {0, 1}, {0, 1}, {1, 0}, {1, 0}}};
    constexpr std::array<QPoint, cubeFaceCount> alongV{{{-1, 0}, {-1, 0}, {1, 0}, {-1, 0}, {0, -1}, {0, 1}}};
    const QPoint axisU = alongU[face], axisV = alongV[face];
    const QPoint direction = axisU + axisV;
    const int firstColumn = 2 * x + (direction.x() > 0 ? -2 : 3);
    const int firstRow = 2 * y + (direction.y() > 0 ? -2 : 3);
    const auto *first = source.pixels.data() + source.index(face, firstColumn, firstRow);
    const int strideU = axisU.x() + axisU.y() * source.size;
    const int strideV = axisV.x() + axisV.y() * source.size;

    Vec sum;
    for (int row = 0; row < int(weights.size()); ++row) {
        for (int column = 0; column < int(weights.size()); ++column)
            sum += first[row * strideV + column * strideU] * (weights[column] * weights[row]);
    }
    return sum;
}

CubeLevel blurProbeMip(const CubeLevel &source)
{
    const int side = source.size / 2;

    // The desktop CubeBlur pass adjusts its Gaussian for the solid angle on each face.
    return makeCube(side, [&](FaceUv uv) {
        const float inverseLength = 1 / std::sqrt(1 + uv.u * uv.u + uv.v * uv.v);
        const float density = inverseLength * inverseLength * inverseLength;
        BlurWeights weights;
        float totalWeight = 0;
        for (std::size_t i = 0; i < blurTaps.size(); ++i) {
            const float distance = 2 * blurTaps[i] * density;
            weights[i] = std::exp(-distance * distance);
            totalWeight += weights[i];
        }

        const int column = (uv.u + 1) * 0.5f * side;
        const int row = (uv.v + 1) * 0.5f * side;
        if (column > 0 && column < side - 1 && row > 0 && row < side - 1)
            return halfColor(blurFaceInterior(source, uv.face, column, row, weights) / (totalWeight * totalWeight));

        const Vec face = faceDirection(uv.face, 0, 0);
        const Vec position = faceDirection(uv.face, uv.u, uv.v);
        const Vec axisU = Vec(face.z(), face.x(), face.y()) / side;
        const Vec axisV = Vec(face.y(), face.z(), face.x()) / side;
        std::array<Vec, blurTaps.size()> foldedU, foldedV;
        for (std::size_t i = 0; i < blurTaps.size(); ++i) {
            foldedU[i] = foldCubeTap(position + axisU * blurTaps[i], face);
            foldedV[i] = foldCubeTap(position + axisV * blurTaps[i], face);
        }

        Vec sum;
        for (std::size_t y = 0; y < blurTaps.size(); ++y) {
            const Vec alongV = axisV * blurTaps[y];
            const bool middleRow = std::abs(blurTaps[y]) == 0.5f;
            for (std::size_t x = 0; x < blurTaps.size(); ++x) {
                const Vec alongU = axisU * blurTaps[x];
                const bool middleColumn = std::abs(blurTaps[x]) == 0.5f;
                Vec tap;
                if (middleRow) {
                    tap = foldedU[x] + alongV;
                } else if (middleColumn) {
                    tap = foldedV[y] + alongU;
                } else {
                    tap = foldCubeTap(position + alongU + alongV, face);
                }
                sum += source.sample(cubeUv(tap)) * (weights[x] * weights[y]);
            }
        }
        return halfColor(sum / (totalWeight * totalWeight));
    }, blurTaps.size() * blurTaps.size());
}

Vec sampleMip(const std::vector<CubeLevel> &levels, FaceUv uv, float lod)
{
    const int last = int(levels.size()) - 1;
    const int low = std::clamp(int(lod), 0, last);
    const int high = std::min(low + 1, last);
    if (high == low)
        return levels[low].sample(uv);

    const float blend = std::clamp(lod - low, 0.0f, 1.0f);
    return levels[low].sample(uv) * (1 - blend) + levels[high].sample(uv) * blend;
}

float probeSourceMip(int level, int maxMip)
{
    if (level == maxMip)
        return maxMip - 1;

    // The Windows player remaps the Gaussian chain for the Standard shader's roughness levels.
    const float width = 2 * probeSize * std::pow(float(level) / smoothMips, 1.9f);
    int base = maxMip - 1;
    float lower = probeSize;
    while (width < lower) {
        lower *= 0.5f;
        --base;
    }
    return base + (width - lower) / lower;
}

} // namespace

struct PreviewEnvironment::Data {
    std::vector<CubeLevel> probe;

    explicit Data(CubeLevel captured)
    {
        constexpr int maxMip = std::bit_width(unsigned(probeSize)) - 1;
        std::vector<CubeLevel> gaussian;
        gaussian.reserve(maxMip + 1);
        gaussian.push_back(std::move(captured));
        for (int level = 1; level <= maxMip; ++level)
            gaussian.push_back(blurProbeMip(gaussian.back()));

        probe.reserve(maxMip + 1);
        for (int level = 1; level <= maxMip; ++level) {
            const float lod = probeSourceMip(level, maxMip);
            probe.push_back(makeCube(probeSize >> level, [&](FaceUv uv) {
                return halfColor(sampleMip(gaussian, uv, lod));
            }));
        }
        probe.insert(probe.begin(), std::move(gaussian.front()));
    }
};

void PreviewEnvironment::load(const QString &name)
{
    auto captured = captureProbe(name);
    data_ = captured.size == 0 ? nullptr : std::make_shared<Data>(std::move(captured));
}

Vec PreviewEnvironment::background(Vec direction) const
{
    if (!data_)
        return Vec(0.27f, 0.27f, 0.27f);

    return data_->probe[backgroundMip].sampleBackground(direction.normalized()) * (0.7f / 27.0f);
}

Vec PreviewEnvironment::reflection(Vec direction, float perceptualRoughness) const
{
    if (!data_)
        return {};
    const float roughness = std::clamp(perceptualRoughness, 0.0f, 1.0f);
    const float lod = roughness * (1.7f - 0.7f * roughness) * smoothMips;
    return sampleMip(data_->probe, cubeUv(direction), lod);
}

Vec PreviewEnvironment::ambientEmission(Vec normal) const
{
    return data_ ? data_->probe[ambientMip].sample(cubeUv(normal)) : Vec();
}

PreviewCubePixels PreviewEnvironment::probePixels(int level) const
{
    if (!data_ || level < 0 || size_t(level) >= data_->probe.size())
        return {};
    const auto &mip = data_->probe[level];
    return {mip.size, mip.pixels};
}

} // namespace materialize
