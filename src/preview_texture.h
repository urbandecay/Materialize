// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "parallel_rows.h"

#include <QColorSpace>
#include <QImage>
#include <QVector2D>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <utility>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace materialize {

constexpr int textureAnisotropy = 9;

inline float snapLinearTexel(float texel)
{
    // Direct3D's reference sampler calculates its linear weights on a 16.8 grid.
    return std::nearbyint(texel * 256.0f) / 256.0f;
}

#if defined(__SSE2__)
inline __m128i fixedLinearTexel(float x, float y)
{
    const auto coordinates = _mm_setr_ps(x, y, 0, 0);
    return _mm_cvtps_epi32(_mm_mul_ps(coordinates, _mm_set1_ps(256.0f)));
}
#endif

inline QVector2D snapLinearTexel(QVector2D texel)
{
#if defined(__SSE2__)
    const auto rounded = fixedLinearTexel(texel.x(), texel.y());
    const auto snapped = _mm_mul_ps(_mm_cvtepi32_ps(rounded), _mm_set1_ps(1.0f / 256.0f));
    std::array<float, 4> result;
    _mm_storeu_ps(result.data(), snapped);
    return {result[0], result[1]};
#else
    return {snapLinearTexel(texel.x()), snapLinearTexel(texel.y())};
#endif
}

inline auto wrappedBilinear(QSize size, float u, float v)
{
    const auto fraction = [](float value) { return value - std::floor(value); };
    const float x = snapLinearTexel(fraction(u) * size.width() - 0.5f);
    const float y = snapLinearTexel(fraction(v) * size.height() - 0.5f);
    const int ix = std::floor(x), iy = std::floor(y);
    const int x0 = ix < 0 ? size.width() - 1 : ix;
    const int y0 = iy < 0 ? size.height() - 1 : iy;
    const int x1 = x0 + 1 == size.width() ? 0 : x0 + 1;
    const int y1 = y0 + 1 == size.height() ? 0 : y0 + 1;
    return [=](auto pixel) {
        const auto a = pixel(x0, y0) * (1 - x + ix) + pixel(x1, y0) * (x - ix);
        const auto b = pixel(x0, y1) * (1 - x + ix) + pixel(x1, y1) * (x - ix);
        return a * (1 - y + iy) + b * (y - iy);
    };
}

inline QImage previewPixels(const QImage &source, bool preserveGrayscale)
{
    switch (source.format()) {
    case QImage::Format_Grayscale16:
    case QImage::Format_RGBX64:
        return source;
    case QImage::Format_RGBA64:
        return source.convertToFormat(QImage::Format_RGBX64);
    case QImage::Format_RGBA64_Premultiplied: {
        // Sample straight RGB before dropping alpha, including when alpha is very small.
        QImage image(source.size(), QImage::Format_RGBX64);
        if (image.isNull())
            return image;
        for (int y = 0; y < image.height(); ++y) {
            auto *line = reinterpret_cast<QRgba64 *>(image.scanLine(y));
            for (int x = 0; x < image.width(); ++x) {
                line[x] = source.pixelColor(x, y).rgba64();
                line[x].setAlpha(65535);
            }
        }
        return image;
    }
    case QImage::Format_Grayscale8:
        if (preserveGrayscale)
            return source;
        break;
    default:
        break;
    }
    return source.convertToFormat(QImage::Format_RGB32);
}

inline QImage previewSurfacePixels(const QImage &source, bool preserveGrayscale)
{
    // Surface shaders read straight RGB without using alpha. Reuse maps already in that layout.
    if (source.format() == QImage::Format_ARGB32 || source.format() == QImage::Format_RGBA64)
        return source;
    return previewPixels(source, preserveGrayscale);
}

template<typename Sample, int channels>
std::vector<QImage> boxPreviewMips(const QImage &base)
{
    struct Level {
        QImage image;
        bool halveWidth, halveHeight;
        int shift;
        std::vector<quint64> previousRow;
    };
    std::vector<Level> levels;
    int shift = 0;
    for (auto size = base.size(); size.width() > 1 || size.height() > 1; ) {
        const bool halveWidth = size.width() > 1, halveHeight = size.height() > 1;
        size = {std::max(1, size.width() / 2), std::max(1, size.height() / 2)};
        QImage image(size, base.format());
        if (image.isNull())
            break;
        shift += halveWidth + halveHeight;
        levels.push_back({std::move(image), halveWidth, halveHeight, shift,
            std::vector<quint64>(halveHeight ? size.width() * channels : 0)});
    }
    if (levels.empty())
        return {};

    // Carry sums of the original texels through the levels and round only when storing a mip.
    // Keeping one previous row per level avoids a full-sized intermediate image of sums.
    std::vector<quint64> sums(base.width() * channels);
    for (int y = 0; y < base.height(); ++y) {
        const auto *scanline = reinterpret_cast<const Sample *>(base.constScanLine(y));
        std::copy_n(scanline, sums.size(), sums.begin());
        int row = y;
        for (auto &level : levels) {
            const int width = level.image.width();
            const int count = width * channels;
            if (level.halveWidth) {
                for (int x = 0; x < width; ++x) {
                    for (int c = 0; c < channels; ++c)
                        sums[x * channels + c] = sums[2 * x * channels + c] + sums[(2 * x + 1) * channels + c];
                }
            }
            if (level.halveHeight) {
                if (row % 2 == 0) {
                    std::copy_n(sums.begin(), count, level.previousRow.begin());
                    break;
                }
                for (int i = 0; i < count; ++i)
                    sums[i] += level.previousRow[i];
                row /= 2;
            }
            auto *output = reinterpret_cast<Sample *>(level.image.scanLine(row));
            const quint64 half = quint64(1) << (level.shift - 1);
            for (int i = 0; i < count; ++i)
                output[i] = Sample((sums[i] + half) >> level.shift);
        }
    }
    std::vector<QImage> mips;
    mips.reserve(levels.size());
    for (auto &level : levels)
        mips.push_back(std::move(level.image));
    return mips;
}

template<typename Sample, int channels>
QImage areaPreviewMip(const QImage &source)
{
    const QSize size(std::max(1, source.width() / 2), std::max(1, source.height() / 2));
    QImage target(size, source.format());
    if (target.isNull())
        return {};
    target.setColorSpace(source.colorSpace());

    struct Span {
        int first, count;
        std::array<int, 3> weights{};
    };
    const auto coverage = [](int index, int inputSize, int outputSize) {
        // Use integer intervals for the overlap between a destination texel and its source texels.
        const qint64 begin = qint64(index) * inputSize;
        const qint64 end = begin + inputSize;
        const int first = int(begin / outputSize);
        const int last = int((end - 1) / outputSize);
        Span span{first, last - first + 1};
        for (int i = 0; i < span.count; ++i) {
            const qint64 left = qint64(first + i) * outputSize;
            span.weights[i] = int(std::min(end, left + outputSize) - std::max(begin, left));
        }
        return span;
    };

    std::vector<Span> columns;
    columns.reserve(size.width());
    for (int x = 0; x < size.width(); ++x)
        columns.push_back(coverage(x, source.width(), size.width()));

    const auto area = quint64(source.width()) * source.height();
    auto *pixels = target.bits();
    const auto stride = target.bytesPerLine();
    rows(size, [&](int y) {
        auto *output = reinterpret_cast<Sample *>(pixels + y * stride);
        const auto vertical = coverage(y, source.height(), size.height());
        std::array<const Sample *, 3> input{};
        for (int dy = 0; dy < vertical.count; ++dy)
            input[dy] = reinterpret_cast<const Sample *>(source.constScanLine(vertical.first + dy));
        for (const auto &horizontal : columns) {
            std::array<quint64, channels> sums{};
            for (int dy = 0; dy < vertical.count; ++dy) {
                const auto *sample = input[dy] + horizontal.first * channels;
                std::array<quint64, channels> row{};
                for (int dx = 0; dx < horizontal.count; ++dx) {
                    for (int c = 0; c < channels; ++c)
                        row[c] += quint64(sample[dx * channels + c]) * horizontal.weights[dx];
                }
                for (int c = 0; c < channels; ++c)
                    sums[c] += row[c] * vertical.weights[dy];
            }
            for (const auto sum : sums)
                *output++ = Sample((sum + area / 2) / area);
        }
    }, channels);
    return target;
}

template<typename Sample, int channels>
std::vector<QImage> previewMips(const QImage &base)
{
    if (std::has_single_bit(unsigned(base.width())) && std::has_single_bit(unsigned(base.height())))
        return boxPreviewMips<Sample, channels>(base);

    // Area averaging covers odd dimensions, with each straight color channel stored independently.
    std::vector<QImage> mips;
    auto image = base;
    while (image.width() > 1 || image.height() > 1) {
        image = areaPreviewMip<Sample, channels>(image);
        if (image.isNull())
            break;
        mips.push_back(image);
    }
    return mips;
}

inline std::vector<QImage> previewMips(const QImage &base)
{
    switch (base.format()) {
    case QImage::Format_RGB32:
    case QImage::Format_ARGB32:
        return previewMips<uchar, 4>(base);
    case QImage::Format_RGBX64:
    case QImage::Format_RGBA64:
        return previewMips<quint16, 4>(base);
    case QImage::Format_Grayscale8:
        return previewMips<uchar, 1>(base);
    case QImage::Format_Grayscale16:
        return previewMips<quint16, 1>(base);
    default:
        return previewMips<uchar, 4>(base.convertToFormat(QImage::Format_RGB32));
    }
}

struct PreviewMipFootprint {
    int level = 0;
    int samples = 1;
    float blend = 0;
    QVector2D step;

    template<typename Read>
    auto sample(QVector2D uv, Read read) const
    {
        const auto trilinear = [&](QVector2D at) {
            const auto a = read(level, at);
            return blend > 0 ? a + (read(level + 1, at) - a) * blend : a;
        };
        if (samples == 1)
            return trilinear(uv);

        QVector2D tap = uv - step * (0.5f * (samples - 1));
        auto sum = trilinear(tap);
        for (int i = 1; i < samples; ++i) {
            tap += step;
            sum += trilinear(tap);
        }
        return sum / samples;
    }
};

inline PreviewMipFootprint previewMipFootprint(QSize baseSize, int lastLevel, QVector2D dx, QVector2D dy)
{
    if (lastLevel == 0)
        return {};

    const QVector2D dimensions(baseSize.width(), baseSize.height());
    const QVector2D x = dx * dimensions, y = dy * dimensions;
    const float xx = x.lengthSquared(), yy = y.lengthSquared();
    if (xx + yy <= 1)
        return {};

    // The eigenvectors of the texel footprint give the direction of its longest axis.
    const float xy = QVector2D::dotProduct(x, y);
    const float separation = std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
    const float major = std::sqrt((xx + yy + separation) * 0.5f);
    if (!(major > 1) || !std::isfinite(major))
        return {};

    const float minor = std::abs(x.x() * y.y() - x.y() * y.x()) / major;
    const float ratio = std::clamp(major / std::max(1.0f, minor), 1.0f, float(textureAnisotropy));
    const float lod = std::min(std::log2(major / ratio), float(lastLevel));
    const int level = int(lod);
    if (level == lastLevel)
        return {level, 1, 0, {}};

    const float blend = lod - level;
    const int samples = int(std::ceil(ratio - 1e-4f));
    if (samples == 1)
        return {level, samples, blend, {}};

    const QVector2D axis = xx >= yy ? QVector2D(separation + xx - yy, 2 * xy) :
                                      QVector2D(2 * xy, separation + yy - xx);
    const QVector2D direction = axis.normalized();
    const QVector2D step = (dx * direction.x() + dy * direction.y()) / samples;
    return {level, samples, blend, step};
}

template<typename Read>
auto samplePreviewMip(QSize baseSize, int lastLevel, QVector2D uv, QVector2D dx, QVector2D dy, Read read)
{
    return previewMipFootprint(baseSize, lastLevel, dx, dy).sample(uv, read);
}

} // namespace materialize
