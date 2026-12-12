// SPDX-License-Identifier: GPL-3.0-only
#include "preview_post.h"
#include "bc1.h"
#include "parallel_rows.h"

#include <QFile>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>

namespace materialize {
namespace {

using Vec = QVector3D;
using Uv = QVector2D;
using preview_geometry::smoothstep;
using namespace preview_post;

float unit(float value) { return std::clamp(value, 0.0f, 1.0f); }
Vec multiply(Vec a, Vec b) { return {a.x()*b.x(), a.y()*b.y(), a.z()*b.z()}; }
Vec uniform(float v) { return {v, v, v}; }

float fusedMultiplyAdd(float a, float b, float addend)
{
#if defined(FP_FAST_FMAF)
    return std::fma(a, b, addend);
#else
    // The product of two floats is exact in double. Double rounding can change
    // the result when the rounded sum lands on a float midpoint.
    const double wide = double(a) * double(b) + double(addend);
    constexpr int extraBits = std::numeric_limits<double>::digits - std::numeric_limits<float>::digits;
    constexpr auto lowBits = (std::uint64_t(1) << extraBits) - 1;
    constexpr auto midpoint = std::uint64_t(1) << (extraBits - 1);
    constexpr int bias = std::numeric_limits<double>::max_exponent - 1;
    constexpr int minFloatExponent = bias + std::numeric_limits<float>::min_exponent - 1;
    constexpr int maxFloatExponent = bias + std::numeric_limits<float>::max_exponent - 1;
    const auto bits = std::bit_cast<std::uint64_t>(wide);
    const int exponent = int((bits >> 52) & 0x7ff);
    if ((bits & lowBits) == midpoint || exponent < minFloatExponent || exponent > maxFloatExponent)
        return std::fma(a, b, addend);
    return float(wide);
#endif
}

struct TexelPair {
    int first, second;
    float fraction;
};

TexelPair texelPair(float uv, int length, bool repeat)
{
    const float texel = unit(uv) * length - 0.5f;
    // The Direct3D reference sampler chooses linear weights on a 16.8 texel grid.
    const float position = std::nearbyint(texel * 256.0f) * (1.0f / 256.0f);
    const int first = std::floor(position), second = first + 1;
    return {first < 0 ? (repeat ? length - 1 : 0) : first,
        second >= length ? (repeat ? 0 : length - 1) : second, position - first};
}

struct ScreenView {
    QSize size;
    std::span<const Vec> pixels;

    Vec sample(Uv uv, bool repeat = false) const
    {
        return sample(texelPair(uv.x(), size.width(), repeat), texelPair(uv.y(), size.height(), repeat));
    }

    Vec sample(TexelPair x, TexelPair y) const
    {
        const auto *top = pixels.data() + std::size_t(y.first) * size.width();
        const auto *bottom = pixels.data() + std::size_t(y.second) * size.width();
        const Vec a = top[x.first] * (1 - x.fraction) + top[x.second] * x.fraction;
        const Vec b = bottom[x.first] * (1 - x.fraction) + bottom[x.second] * x.fraction;
        return a * (1 - y.fraction) + b * y.fraction;
    }
};

struct ScreenBuffer {
    QSize size;
    std::vector<Vec> pixels;

    explicit ScreenBuffer(QSize dimensions = {0, 0})
        : size(dimensions), pixels(std::size_t(size.width()) * size.height()) {}

    ScreenView view() const { return {size, pixels}; }
};

template<typename Sample>
ScreenBuffer filterPixels(QSize size, Sample sample, int taps, const std::atomic_bool *cancel = nullptr)
{
    ScreenBuffer result(size);
    rows(size, [&](int y) {
        if (previewCancelled(cancel))
            return;
        auto *line = result.pixels.data() + std::size_t(y) * size.width();
        for (int x = 0; x < size.width(); ++x)
            line[x] = sample(x, y);
    }, taps);
    return result;
}

template<typename Sample>
ScreenBuffer filterScreen(QSize size, Sample sample, int taps = 1, const std::atomic_bool *cancel = nullptr)
{
    return filterPixels(size, [&](int x, int y) {
        return sample(Uv((x + 0.5f) / size.width(), (y + 0.5f) / size.height()));
    }, taps, cancel);
}

std::vector<TexelPair> screenAxis(int count, int sourceLength, float offset = 0, bool repeat = false)
{
    std::vector<TexelPair> samples;
    samples.reserve(count);
    for (int i = 0; i < count; ++i)
        samples.push_back(texelPair((i + 0.5f) / count + offset, sourceLength, repeat));
    return samples;
}

struct ScreenSamples {
    std::vector<TexelPair> x, y;

    Vec sample(ScreenView source, int column, int row) const
    {
        return source.sample(x[column], y[row]);
    }
};

ScreenSamples screenSamples(QSize size, QSize source, bool repeat = false)
{
    return {screenAxis(size.width(), source.width(), 0, repeat),
        screenAxis(size.height(), source.height(), 0, repeat)};
}

Mask readMask(const QString &name)
{
    QFile file(QStringLiteral(":/materialize/post/%1.bc1").arg(name));
    if (!file.open(QIODevice::ReadOnly))
        return {};
    const auto data = file.readAll();
    if (data.size() < 16 || std::memcmp(data.constData(), "MTB1", 4) != 0)
        return {};

    const auto *bytes = reinterpret_cast<const uchar *>(data.constData());
    const auto width = qFromLittleEndian<quint32>(bytes + 4);
    const auto height = qFromLittleEndian<quint32>(bytes + 8);
    const int levels = qFromLittleEndian<quint32>(bytes + 12);
    if (!width || !height || width > 1024 || height > 1024 || levels != std::bit_width(std::max(width, height)))
        return {};

    Mask result;
    int offset = 16;
    for (int mip = 0; mip < levels; ++mip) {
        const QSize size(std::max(1u, width >> mip), std::max(1u, height >> mip));
        const int length = bc1Bytes(size);
        if (offset + length > data.size())
            return {};
        auto &level = result.emplace_back(size, std::vector<Vec>(std::size_t(size.width()) * size.height()));
        decodeBc1(size, bytes + offset, [&](int x, int y, Vec color) {
            level.pixels[std::size_t(size.height() - 1 - y) * size.width() + x] = color;
        });
        offset += length;
    }
    return result;
}

ScreenView maskMip(const Mask &mask, QSize target)
{
    if (mask.empty())
        return {};
    const auto &level = mask[maskLevel(mask, target)];
    return {level.size, level.pixels};
}

int display(float color)
{
    return qRound(unit(color) * 255);
}

void fillTexelBoundaries(ScreenBuffer &boundaries, ScreenView source, const std::atomic_bool *cancel)
{
    const int width = source.size.width(), height = source.size.height();
    rows(boundaries.size, [&](int y) {
        if (previewCancelled(cancel))
            return;
        const auto *above = source.pixels.data() + std::size_t(std::max(0, y - 1)) * width;
        const auto *below = source.pixels.data() + std::size_t(std::min(y, height - 1)) * width;
        auto *sample = boundaries.pixels.data() + std::size_t(y) * (width + 1);
        for (int x = 0; x <= width; ++x) {
            const int left = std::max(0, x - 1), right = std::min(x, width - 1);
            sample[x] = (above[left] + above[right] + below[left] + below[right]) * 0.25f;
        }
    });
}

std::vector<TexelPair> scaledBoundaries(int screenLength, int rasterLength)
{
    const float inverseLength = 1.0f / screenLength;
    std::vector<TexelPair> samples;
    samples.reserve(screenLength + 1);
    for (int i = 0; i <= screenLength; ++i)
        samples.push_back(texelPair(i * inverseLength, rasterLength, false));
    return samples;
}

std::vector<Vec> depthOfField(std::span<const Vec> source, const preview_geometry::Raster &raster,
    const FocusSettings &settings, const std::atomic_bool *cancel)
{
    const int maximum = settings.radius;
    if (!maximum || previewCancelled(cancel))
        return {};
    const int width = raster.size.width(), height = raster.size.height();
    const auto prepass = filterScreen(raster.size, [&](Uv uv) {
        const int x = int(uv.x() * width), y = int(uv.y() * height);
        const auto &pixel = raster.pixel(x, y);
        const float depth = pixel.reciprocalDepth > 0 ? 1 / pixel.reciprocalDepth : 1000;
        const float difference = depth - settings.depth;
        const float near = smoothstep(-settings.distance * 0.5f, 0, difference);
        const float far = 1 - smoothstep(0, settings.distance, difference);
        return Vec(float(qfloat16(std::sqrt(1 - near * far))),
            float(qfloat16(unit(difference / (settings.distance * 2) + 0.5f))), shaderNoise(screenUv(x, y, raster.size)));
    }, 1, cancel);
    if (previewCancelled(cancel))
        return {};
    std::vector<Vec> output(source.begin(), source.end());
    std::vector<Vec> next(source.size());
    const int screenWidth = settings.viewport.width(), screenHeight = settings.viewport.height();
    const bool fullResolution = settings.viewport == raster.size;
    const float invWidth = 1.0f / width, invHeight = 1.0f / height;
    const float pixelWidth = 1.0f / screenWidth, pixelHeight = 1.0f / screenHeight;
    const QSize boundarySize = fullResolution ? QSize(width + 1, height + 1) : QSize(0, 0);
    ScreenBuffer focusBoundaries(boundarySize), colorBoundaries(boundarySize);
    std::vector<TexelPair> horizontal, vertical;
    const auto focusView = prepass.view();
    if (fullResolution) {
        fillTexelBoundaries(focusBoundaries, focusView, cancel);
    } else {
        horizontal = scaledBoundaries(screenWidth, width);
        vertical = scaledBoundaries(screenHeight, height);
    }
    constexpr std::array<Uv, 4> offsets = {Uv(-1, -1), Uv(-1, 1), Uv(1, 1), Uv(1, -1)};
    for (int radius = maximum; radius >= 1; radius /= 2) {
        if (previewCancelled(cancel))
            return {};
        const ScreenView colors{raster.size, output};
        if (fullResolution)
            fillTexelBoundaries(colorBoundaries, colors, cancel);
        const float nearFarWeight = std::sqrt(radius / 16.0f);
        const auto weight = [&](float value) { return smoothstep(radius * 0.5f, radius, value * settings.blurAmount); };
        rows(raster.size, [&](int y) {
            if (previewCancelled(cancel))
                return;
            const float v = (height - y - 0.5f) * invHeight;
            for (int x = 0; x < width; ++x) {
                const std::size_t index = std::size_t(y) * width + x;
                const auto focus = prepass.pixels[index];
                const float originWeight = weight(focus.x());
                const float jitter = focus.z();
                const float u = (x + 0.5f) * invWidth;
                Vec sum = output[index];
                float weights = 1;
                for (std::size_t i = 0; i < offsets.size(); ++i) {
                    const Uv delta = offsets[i] * (1 - jitter) + offsets[(i + 1) % offsets.size()] * jitter;
                    // The Windows pass adds each offset in UV space before snapping to the pixel grid.
                    const float tapX = fusedMultiplyAdd(delta.x() * pixelWidth, float(radius), u) * screenWidth;
                    const float tapY = fusedMultiplyAdd(delta.y() * pixelHeight, float(radius), v) * screenHeight;
                    const int xx = std::clamp(int(std::nearbyint(tapX)), 0, screenWidth);
                    const int yy = std::clamp(screenHeight - int(std::nearbyint(tapY)), 0, screenHeight);
                    Vec nearby, color;
                    if (fullResolution) {
                        const auto boundary = std::size_t(yy) * (width + 1) + xx;
                        nearby = focusBoundaries.pixels[boundary];
                        color = colorBoundaries.pixels[boundary];
                    } else {
                        nearby = focusView.sample(horizontal[xx], vertical[yy]);
                        color = colors.sample(horizontal[xx], vertical[yy]);
                    }
                    const float inFront = std::clamp((nearby.y() - focus.y()) * 100000, -1.0f, 1.0f);
                    const float nearbyWeight = weight(nearby.x());
                    const float common = (1 - std::abs(originWeight - nearbyWeight)) * originWeight;
                    const float farther = std::lerp(nearbyWeight, common, unit(inFront));
                    const float closer = std::lerp(originWeight, common, unit(-inFront));
                    const float contribution = std::clamp(std::lerp(farther, closer, nearFarWeight), 0.0001f, 1.0f);
                    sum += color * contribution;
                    weights += contribution;
                }
                next[index] = roundHdr(sum / weights);
            }
        });
        output.swap(next);
    }
    if (previewCancelled(cancel))
        return {};
    return output;
}

template<typename Limit, typename Transform = std::identity>
ScreenBuffer mipScreen(ScreenView source, QSize size, QSize stride, Limit limit, Transform transform = {})
{
    // The shader offsets point right and up in Unity's texture UVs.
    const auto left = screenAxis(size.width(), source.size.width());
    const auto right = screenAxis(size.width(), source.size.width(), 1.0f / stride.width());
    const auto baseY = screenAxis(size.height(), source.size.height());
    const auto offsetY = screenAxis(size.height(), source.size.height(), -1.0f / stride.height());
    return filterPixels(size, [&](int x, int y) {
        return limit((transform(source.sample(left[x], baseY[y])) + transform(source.sample(left[x], offsetY[y])) +
            transform(source.sample(right[x], baseY[y])) + transform(source.sample(right[x], offsetY[y]))) * 0.25f);
    }, 4);
}

Vec clampHdr(Vec value)
{
    return {std::clamp(value.x(), 0.0001f, 100.0f), std::clamp(value.y(), 0.0001f, 100.0f),
        std::clamp(value.z(), 0.0001f, 100.0f)};
}

Vec screenAverage(ScreenView scene, QSize stride)
{
    auto mip = filterScreen(QSize(256, 256), [&](Uv uv) { return roundHdr(scene.sample(uv)); });
    // PostProcess.cs sets _OneOverScreenSize here, but Pass.Mip reads the saved _ScreenX/Y.
    for (int side = 128; side >= 2; side /= 2) {
        mip = mipScreen(mip.view(), QSize(side, side), stride,
            [](Vec value) { return roundHdr(clampHdr(value)); });
    }
    // The final sample and its running average both use ARGBFloat.
    return mipScreen(mip.view(), QSize(1, 1), stride, clampHdr).pixels.front();
}

template<bool horizontal>
ScreenBuffer blur(ScreenView source, QSize size, float step)
{
    constexpr std::array weights = {0.1438749f, 0.1367508f, 0.1167897f, 0.08794503f,
                                    0.05592986f, 0.02708518f, 0.007124048f};
    constexpr int radius = int(weights.size()) - 1;
    const int length = horizontal ? size.width() : size.height();
    const int sourceLength = horizontal ? source.size.width() : source.size.height();
    std::vector<std::array<TexelPair, 2 * radius + 1>> taps(length);
    for (int i = 0; i < length; ++i) {
        const float uv = (i + 0.5f) / length;
        for (int k = -radius; k <= radius; ++k)
            taps[i][k + radius] = texelPair(std::fma(step, float(k), uv), sourceLength, false);
    }
    const auto fixed = horizontal ? screenAxis(size.height(), source.size.height()) :
                                    screenAxis(size.width(), source.size.width());
    return filterPixels(size, [&](int x, int y) {
        const auto &shifted = taps[horizontal ? x : y];
        const auto axis = fixed[horizontal ? y : x];
        const auto tap = [&](int k) {
            if constexpr (horizontal)
                return source.sample(shifted[k + radius], axis);
            else
                return source.sample(axis, shifted[k + radius]);
        };
        const auto addTap = [](Vec color, float weight, Vec sum) {
            return Vec(fusedMultiplyAdd(color.x(), weight, sum.x()), fusedMultiplyAdd(color.y(), weight, sum.y()),
                fusedMultiplyAdd(color.z(), weight, sum.z()));
        };
        // The shipped shader accumulates the center and positive taps before the negative taps.
        Vec value = addTap(tap(0), weights[0], tap(1) * weights[1]);
        for (int k = 2; k < int(weights.size()); ++k)
            value = addTap(tap(k), weights[k], value);
        for (int k = 1; k < int(weights.size()); ++k)
            value = addTap(tap(-k), weights[k], value);
        return roundHdr(value);
    }, 2 * int(weights.size()) - 1);
}

ScreenBuffer bloomImage(ScreenView scene, QSize viewport, float threshold)
{
    const QSize half = downsampleSize(viewport, 2);
    const QSize quarter = downsampleSize(viewport, 4);
    const QSize eighth = downsampleSize(viewport, 8);
    const auto bright = mipScreen(scene, half, half, roundHdr, [&](Vec c) {
        return Vec(std::max(0.0f, c.x() - threshold), std::max(0.0f, c.y() - threshold),
            std::max(0.0f, c.z() - threshold));
    });
    const auto mip = mipScreen(bright.view(), quarter, quarter,
        [](Vec value) { return roundHdr(clampHdr(value)); });
    const float dx = 1.0f / eighth.width(), dy = 1.0f / eighth.height();
    constexpr float spread = 4.0f; // Serialized on the original camera in Materialize 1.78.
    auto bloom = blur<true>(mip.view(), eighth, dx);
    bloom = blur<false>(bloom.view(), eighth, dy);
    bloom = blur<true>(bloom.view(), eighth, dx * spread);
    return blur<false>(bloom.view(), eighth, dy * spread);
}

ScreenBuffer flares(ScreenView bloom, ScreenView flareMask)
{
    struct Ghost { float scale; Vec tint; bool masked; };
    constexpr std::array ghosts = {
        Ghost{0.6f, {0.1f, 0.3f, 1.0f}, false}, Ghost{0.8f, {0.7f, 0.21f, 0.07f}, false},
        Ghost{2.0f, {0.49f, 0.07f, 0.7f}, true}, Ghost{6.0f, {0.1f, 0.9f, 1.0f}, true},
        Ghost{-3.0f, {0.1f, 0.9f, 0.2f}, true}, Ghost{-1.0f, {0.7f, 0.35f, 0.21f}, false},
        Ghost{-0.5f, {0.3f, 0.5f, 1.0f}, false}
    };
    const Uv center(0.5f, 0.5f);
    return filterScreen(bloom.size, [&](Uv uv) {
        Vec color;
        for (const auto &ghost : ghosts) {
            const Uv at = center + (uv - center) * ghost.scale;
            Vec value = multiply(bloom.sample(at), ghost.tint);
            if (ghost.masked && !flareMask.pixels.empty())
                value = multiply(value, flareMask.sample(at));
            color += value;
        }
        return roundHdr(color);
    }, int(ghosts.size()));
}

} // namespace

namespace preview_post {

const Masks &masks()
{
    static const Masks masks{readMask(QStringLiteral("lens_dirt")), readMask(QStringLiteral("flare_mask")),
        readMask(QStringLiteral("vignette"))};
    return masks;
}

int maskLevel(const Mask &mask, QSize target)
{
    const QSize size = mask.front().size;
    const float ratio = std::max(float(size.width()) / target.width(), float(size.height()) / target.height());
    return std::clamp(qRound(std::log2(ratio)), 0, int(mask.size()) - 1);
}

float shaderNoise(QVector2D uv)
{
    const float noise = std::sin(uv.x() * 12.9898f + uv.y() * 78.233f) * 43758.5453f;
    return noise - std::floor(noise);
}

FocusSettings focusSettings(const PostProcessSettings &settings, float focalDepth, QSize viewport)
{
    const float amount = std::clamp(settings.maxBlur, 0.f, 16.f);
    if (!settings.enabled || amount <= 0.5f)
        return {};
    // The pass radii are powers of two. The slider value controls how much each pass contributes.
    return {int(std::bit_ceil(unsigned(std::ceil(amount)))), amount, focalDepth, settings.maxDistance, viewport};
}

QSize downsampleSize(QSize size, int factor)
{
    return {std::max(1, size.width() / factor), std::max(1, size.height() / factor)};
}

} // namespace preview_post

void PreviewPostProcess::copyExposureFrom(const PreviewPostProcess &source)
{
    exposureViewport_ = source.exposureViewport_;
    exposureTargetStride_ = source.exposureTargetStride_;
    average_ = source.average_;
    targetAverage_ = source.targetAverage_;
    hasAverage_ = source.hasAverage_;
}

QSize PreviewPostProcess::exposureStride(QSize viewport) const
{
    return downsampleSize(hasAverage_ ? exposureViewport_ : viewport, 8);
}

bool PreviewPostProcess::exposureNeedsSample(QSize viewport) const
{
    // Unity's first reduction after a resize reads the preceding frame's bloom dimensions.
    return !hasAverage_ || viewport != exposureViewport_ || exposureTargetStride_ != exposureStride(viewport);
}

PostExposure PreviewPostProcess::expose(QSize viewport, const PostProcessSettings &settings, std::optional<QVector3D> sample,
    qint64 steps)
{
    if (sample) {
        targetAverage_ = *sample;
        exposureTargetStride_ = exposureStride(viewport);
    }
    if (!hasAverage_)
        average_ = targetAverage_;
    exposureViewport_ = viewport;
    hasAverage_ = true;
    const bool glare = settings.bloom > 0 || settings.lensFlare > 0;
    // A resize can leave the average unchanged until the next reduction uses the new stride.
    const bool needsSample = exposureNeedsSample(viewport);
    steps = sample || needsSample ? 1 : std::max<qint64>(1, steps);
    PostExposure exposure{};
    // Keep the same rounded blend on each display tick, including the first settled tick.
    do {
        if (average_ != targetAverage_)
            average_ = average_ * 0.97f + targetAverage_ * 0.03f;
        const float luminance = std::max(0.0001f, Vec::dotProduct(average_, {0.2f, 0.5f, 0.3f}));
        const Vec difference = targetAverage_ - average_;
        const float luminanceDelta = std::abs(Vec::dotProduct(difference, {0.2f, 0.5f, 0.3f}));
        const float thresholdDelta = std::abs(Vec::dotProduct(difference, {0.3f, 0.5f, 0.2f}));
        exposure = {std::lerp(luminance, 0.3f, 0.1f) / luminance,
            Vec::dotProduct(average_, {0.3f, 0.5f, 0.2f}) + settings.threshold,
            needsSample || luminanceDelta > luminance * 0.003f || (glare && thresholdDelta > 1.0f / 255)};
    } while (exposure.adapting && --steps > 0);
    return exposure;
}

std::vector<QVector3D> PreviewPostProcess::focus(QSize viewport, std::span<const QVector3D> pixels,
    const preview_geometry::Raster &raster, const PostProcessSettings &settings, float focalDepth,
    const std::atomic_bool *cancel)
{
    return depthOfField(pixels, raster, focusSettings(settings, focalDepth, viewport), cancel);
}

bool PreviewPostProcess::composeScene(QImage &output, QSize viewport, std::span<const QVector3D> pixels,
    const preview_geometry::Raster &raster, const PostProcessSettings &settings, float focalDepth, bool reuseScene,
    const std::atomic_bool *cancel, qint64 exposureSteps)
{
    const auto currentFocus = focusSettings(settings, focalDepth, viewport);
    const bool reuseFocus = reuseScene && currentFocus == lastFocus_;
    if (!reuseFocus) {
        auto focused = depthOfField(pixels, raster, currentFocus, cancel);
        if (previewCancelled(cancel))
            return false;
        focused_ = std::move(focused);
        lastFocus_ = currentFocus;
    }
    return compose(output, viewport, focused_.empty() ? pixels : std::span<const QVector3D>(focused_), settings,
        reuseFocus, cancel, exposureSteps);
}

bool PreviewPostProcess::compose(QImage &output, QSize viewport, std::span<const QVector3D> pixels,
    const PostProcessSettings &settings, bool reuseSource, const std::atomic_bool *cancel, qint64 exposureSteps)
{
    if (previewCancelled(cancel))
        return false;
    const QSize size = output.size();
    const int width = size.width();
    auto *frame = output.bits();
    const qsizetype bytesPerLine = output.bytesPerLine();
    const bool useFlare = settings.enabled && settings.lensFlare > 0;
    const bool glare = settings.enabled && (settings.bloom > 0 || useFlare);
    if (!reuseSource || viewport != exposureViewport_ || !glare)
        bloomThreshold_.reset();
    if (!glare)
        bloom_ = std::vector<Vec>{};
    if (!useFlare)
        flare_ = std::vector<Vec>{};
    if (!settings.enabled) {
        resetExposure();
        dither_ = {};
        rows(size, [&](int y) {
            if (previewCancelled(cancel))
                return;
            auto *line = reinterpret_cast<QRgb *>(frame + y * bytesPerLine);
            for (int x = 0; x < width; ++x) {
                const Vec value = pixels[std::size_t(y) * width + x];
                line[x] = qRgb(display(value.x()), display(value.y()), display(value.z()));
            }
        });
        return false;
    }

    const ScreenView scene{size, pixels};
    const auto target = !reuseSource || exposureNeedsSample(viewport) ?
        std::optional(screenAverage(scene, exposureStride(viewport))) : std::nullopt;
    if (previewCancelled(cancel))
        return false;
    const auto exposure = expose(viewport, settings, target, exposureSteps);
    const auto &mask = masks();
    if (glare && bloomThreshold_ != exposure.threshold) {
        bloom_ = bloomImage(scene, viewport, exposure.threshold).pixels;
        bloomThreshold_ = exposure.threshold;
        flare_.clear();
    }
    if (previewCancelled(cancel))
        return false;
    const auto eighth = downsampleSize(viewport, 8);
    const ScreenView bloom{eighth, bloom_};
    if (useFlare && flare_.empty()) {
        const auto flareMask = mask.flare.empty() ? ScreenView{} : ScreenView{mask.flare.front().size, mask.flare.front().pixels};
        flare_ = flares(bloom, flareMask).pixels;
    }
    const ScreenView flare{eighth, flare_};
    const auto vignette = maskMip(mask.vignette, viewport);
    const auto dirt = maskMip(mask.dirt, viewport);
    const bool useDirt = glare && settings.lensDirt > 0 && !dirt.pixels.empty();
    const bool useVignette = settings.vignette > 0 && !vignette.pixels.empty();
    const auto glareSamples = glare ? screenSamples(size, eighth) : ScreenSamples{};
    const auto dirtSamples = useDirt ? screenSamples(size, dirt.size, true) : ScreenSamples{};
    const auto vignetteSamples = useVignette ? screenSamples(size, vignette.size, true) : ScreenSamples{};
    // Retain both the drag and settled grids for the current viewport.
    if (ditherViewport_ != viewport) {
        dither_ = {};
        ditherViewport_ = viewport;
    }
    auto &dither = dither_.front();
    if (dither.size != size)
        std::swap(dither, dither_.back());
    if (dither.size != size) {
        dither.size = {};
        dither.pixels.resize(pixels.size());
        rows(size, [&](int y) {
            if (previewCancelled(cancel))
                return;
            auto *line = dither.pixels.data() + std::size_t(y) * width;
            for (int x = 0; x < width; ++x)
                line[x] = 0.98f + shaderNoise(screenUv(x, y, size)) * 0.04f;
        });
        if (previewCancelled(cancel))
            return false;
        dither.size = size;
    }

    rows(size, [&](int y) {
        if (previewCancelled(cancel))
            return;
        auto *line = reinterpret_cast<QRgb *>(frame + y * bytesPerLine);
        for (int x = 0; x < width; ++x) {
            const auto i = std::size_t(y) * width + x;
            Vec light;
            if (settings.bloom > 0)
                light += glareSamples.sample(bloom, x, y) * settings.bloom;
            if (useFlare)
                light += glareSamples.sample(flare, x, y) * settings.lensFlare;
            if (useDirt)
                light += multiply(light, dirtSamples.sample(dirt, x, y)) * settings.lensDirt;
            Vec rgb = pixels[i] * exposure.scale + light;
            if (useVignette)
                rgb = multiply(rgb, uniform(1 - settings.vignette) + vignetteSamples.sample(vignette, x, y) * settings.vignette);
            rgb *= dither.pixels[i];
            line[x] = qRgb(display(rgb.x()), display(rgb.y()), display(rgb.z()));
        }
    });
    return exposure.adapting;
}

} // namespace materialize
