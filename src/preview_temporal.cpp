// SPDX-License-Identifier: GPL-3.0-only
#include "preview_temporal.h"
#include "parallel_rows.h"

#include <algorithm>
#include <cmath>

namespace materialize {
namespace {

using Vec = QVector3D;
using Uv = QVector2D;
using preview_geometry::Camera;

float halton(int index, int base)
{
    float fraction = 1;
    float value = 0;
    while (index > 0) {
        fraction /= base;
        value += fraction * (index % base);
        index /= base;
    }
    return value;
}

Vec toYCoCg(Vec rgb)
{
    const float r = std::sqrt(std::max(0.0f, rgb.x()));
    const float g = std::sqrt(std::max(0.0f, rgb.y()));
    const float b = std::sqrt(std::max(0.0f, rgb.z()));
    return {(r + 2*g + b) * 0.25f, (r - b) * 0.5f, (2*g - r - b) * 0.25f};
}

Vec fromYCoCg(Vec yCoCg)
{
    const auto [y, co, cg] = std::array{yCoCg.x(), yCoCg.y(), yCoCg.z()};
    const float r = y + co - cg;
    const float g = y + cg;
    const float b = y - co - cg;
    return {r*r, g*g, b*b};
}

TemporalDepth surfaceDepth(const preview_geometry::Fragment &fragment)
{
    if (fragment.reciprocalDepth <= 0)
        return {};
    return {fragment.reciprocalDepth, fragment.frame, fragment.light};
}

bool depthMatches(TemporalDepth expected, TemporalDepth previous)
{
    if (expected.reciprocal == 0)
        return previous.reciprocal == 0;
    return expected.frame == previous.frame && expected.light == previous.light &&
        std::abs(expected.reciprocal - previous.reciprocal) < expected.reciprocal * 0.035f;
}

struct HistorySample {
    Vec color;
    float weight = 0;
};

HistorySample sampleHistory(std::span<const Vec> pixels, std::span<const TemporalDepth> depths,
    QSize size, Uv point, TemporalDepth expectedDepth, bool testDepth)
{
    if (!(point.x() > -1 && point.x() < size.width() && point.y() > -1 && point.y() < size.height()))
        return {};
    const int x = int(std::floor(point.x())), y = int(std::floor(point.y()));
    const Uv fraction = point - Uv(x, y);
    HistorySample sample;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const int sx = x + dx, sy = y + dy;
            if (sx < 0 || sx >= size.width() || sy < 0 || sy >= size.height())
                continue;
            const auto index = std::size_t(sy) * size.width() + sx;
            if (testDepth && !depthMatches(expectedDepth, depths[index]))
                continue;
            const float weight = (dx ? fraction.x() : 1 - fraction.x()) *
                (dy ? fraction.y() : 1 - fraction.y());
            sample.color += pixels[index] * weight;
            sample.weight += weight;
        }
    }
    return sample;
}

Vec clipHistory(std::span<const Vec> colors, QSize size, int x, int y, Vec history)
{
    Vec low = colors[std::size_t(y) * size.width() + x];
    Vec high = low;
    for (int ny = std::max(0, y - 1); ny <= std::min(size.height() - 1, y + 1); ++ny) {
        for (int nx = std::max(0, x - 1); nx <= std::min(size.width() - 1, x + 1); ++nx) {
            const float value = colors[std::size_t(ny) * size.width() + nx].x();
            low.setX(std::min(low.x(), value));
            high.setX(std::max(high.x(), value));
        }
    }

    // As in the original TAA shader, use a narrower neighborhood for chroma.
    const float chroma = (high.x() - low.x()) * 0.125f;
    low -= Vec(0, chroma, chroma);
    high += Vec(0, chroma, chroma);
    const Vec center = (high + low) * 0.5f;
    const Vec extent = (high - low) * 0.5f;
    const Vec distance = history - center;
    const float scale = std::max({1.0f,
        std::abs(distance.x()) / std::max(extent.x(), 0.00001f),
        std::abs(distance.y()) / std::max(extent.y(), 0.00001f),
        std::abs(distance.z()) / std::max(extent.z(), 0.00001f)});
    return center + distance / scale;
}

} // namespace

void PreviewTemporal::reset()
{
    viewport_ = {};
    sample_ = 1;
    stationarySamples_ = 0;
}

Uv PreviewTemporal::jitter() const
{
    // Convert the offsets from Unity's projection matrix to window coordinates.
    return {0.5f - halton(sample_, 2), halton(sample_, 3) - 0.5f};
}

std::span<const Vec> PreviewTemporal::accumulate(std::span<const Vec> pixels,
    const preview_geometry::Raster &raster, const TemporalTransforms &transforms, bool moving)
{
    const QSize size = raster.size;
    if (viewport_.isEmpty()) {
        history_.assign(pixels.begin(), pixels.end());
    } else {
        const bool fixedPose = transforms.camera.position == previous_.camera.position &&
            transforms.model == previous_.model && transforms.environment == previous_.environment &&
            transforms.light == previous_.light;
        const bool samePixel = fixedPose && viewport_ == size;
        currentColors_.resize(pixels.size());
        std::transform(pixels.begin(), pixels.end(), currentColors_.begin(), toYCoCg);
        resolved_.resize(pixels.size());
        const float previousFocal = Camera::focalLength(viewport_);
        const float focal = Camera::focalLength(size);
        const Uv center(size.width() * 0.5f - 0.5f, size.height() * 0.5f - 0.5f);
        const Uv previousCenter(viewport_.width() * 0.5f - 0.5f, viewport_.height() * 0.5f - 0.5f);
        const float viewportScale = previousFocal / focal;
        rows(size, [&](int y) {
            for (int x = 0; x < size.width(); ++x) {
                const auto index = std::size_t(y) * size.width() + x;
                const Uv point(x, y);
                TemporalDepth expected;
                Uv previousPoint = previousCenter + (point - center) * viewportScale;
                if (!fixedPose) {
                    const auto &fragment = raster.fragments[index];
                    const Vec ray = transforms.camera.ray(size, point + Uv(0.5f, 0.5f));
                    Vec previousRelative;
                    if (fragment.reciprocalDepth > 0) {
                        const Vec world = transforms.camera.position + ray / fragment.reciprocalDepth;
                        const Vec previousWorld = fragment.light ? world - transforms.light + previous_.light :
                            previous_.model.forward(transforms.model.inverse(world));
                        previousRelative = previousWorld - previous_.camera.position;
                        expected = {1 / std::max(0.3f, previousRelative.z()), fragment.frame, fragment.light};
                    } else if (fragment.reciprocalDepth < 0) {
                        const Vec world = transforms.camera.position - ray / fragment.reciprocalDepth;
                        const Vec offset = world - preview_geometry::skyCenter;
                        const Vec previousOffset = previous_.environment.forward(transforms.environment.inverse(offset));
                        previousRelative = preview_geometry::skyCenter + previousOffset - previous_.camera.position;
                    } else {
                        previousRelative = previous_.environment.forward(transforms.environment.inverse(ray));
                    }
                    if (previousRelative.z() < (fragment.reciprocalDepth > 0 ? 0.3f : 0.001f)) {
                        resolved_[index] = pixels[index];
                        continue;
                    }
                    // The motion pass measures displacement in the unjittered projection.
                    previousPoint = previousCenter + transforms.camera.jitter * viewportScale +
                        Uv(previousRelative.x(), -previousRelative.y()) * (previousFocal / previousRelative.z());
                }

                const auto sample = samePixel ? HistorySample{history_[index], 1} :
                    sampleHistory(history_, depth_, viewport_, previousPoint, expected, !fixedPose);
                if (sample.weight < 0.25f) {
                    resolved_[index] = pixels[index];
                    continue;
                }

                const Vec scene = currentColors_[index];
                const Vec history = clipHistory(currentColors_, size, x, y, toYCoCg(sample.color / sample.weight));
                const float difference = std::abs(scene.x() - history.x()) / std::max({scene.x(), history.x(), 0.2f});
                const float unbiased = 1 - difference;
                const float feedback = std::lerp(0.85f, 0.95f, unbiased * unbiased);
                resolved_[index] = fromYCoCg(scene * (1 - feedback) + history * feedback);
            }
        });
        history_.swap(resolved_);
    }

    depth_.resize(pixels.size());
    std::transform(raster.fragments.begin(), raster.fragments.end(), depth_.begin(), surfaceDepth);
    viewport_ = size;
    previous_ = transforms;
    sample_ = sample_ % sampleCount + 1;
    stationarySamples_ = moving ? 0 : stationarySamples_ + 1;
    return history_;
}

} // namespace materialize
