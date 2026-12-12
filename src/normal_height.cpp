// SPDX-License-Identifier: GPL-3.0-only
// Adapted from Bounding Box Software's Blit_Height_From_Normal shader.
#include "normal_height.h"
#include "gl_runtime.h"
#include "material.h"
#include "normal_integration.h"
#include "parallel_rows.h"
#include "preview_texture.h"

#include <QLoggingCategory>
#include <QVector2D>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <numbers>

namespace materialize {
namespace {

constexpr int directionCount = normalIntegrationDirections;
constexpr int groupSize = 8;
Q_LOGGING_CATEGORY(heightLog, "materialize.height")

struct NormalHeightKey {
    qint64 image;
    QSize targetSize;
    float spread;
    float boost;
    bool directX;
    QByteArray renderer;

    bool operator==(const NormalHeightKey &) const = default;
};

using PublishProgress = std::function<void(int)>;

void averageHeight(std::vector<float> &slopeSums, float boost, int directionsIntegrated)
{
    const float scale = boost / (100 * directionsIntegrated);
    for (float &sum : slopeSums)
        sum = 0.5f + sum * scale;
}

const auto directions = [] {
    std::array<float, directionCount * 2> result;
    for (int ray = 0; ray < directionCount; ++ray) {
        const float angle = (ray + 1) / 100.0f * (2 * std::numbers::pi_v<float>);
        result[2 * ray] = std::sin(angle);
        result[2 * ray + 1] = std::cos(angle);
    }
    return result;
}();

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

bool integrateGl(const QImage &normal, const NormalHeightKey &key, std::vector<float> &output,
    const std::atomic_bool *cancel, const PublishProgress &checkpoint, NormalIntegrationOrientation &orientation)
try {
    if (key.renderer == "software")
        return false;
    EglContext context;
    if (!context.open(key.renderer == "opengl"))
        return false;

    const int width = key.targetSize.width(), height = key.targetSize.height();
    GLint maximum = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximum);
    if (width > maximum || height > maximum || normal.width() > maximum || normal.height() > maximum)
        return false;

    struct Resources {
        std::array<GLuint, 2> textures{};
        GLuint program = 0;

        ~Resources()
        {
            glDeleteTextures(textures.size(), textures.data());
            if (program)
                glDeleteProgram(program);
        }
    } resources;
    resources.program = compileProgram({{GL_COMPUTE_SHADER, "normal_height.comp", true}});
    glGenTextures(resources.textures.size(), resources.textures.data());
    const auto [input, result] = resources.textures;
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, input);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RG32F, normal.width(), normal.height());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    const bool wide = normal.format() == QImage::Format_RGBA64;
    const auto rgba = wide ? normal : normal.convertToFormat(QImage::Format_RGBA8888);
    if (rgba.isNull())
        return false;
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, normal.width(), normal.height(),
        GL_RGBA, wide ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, rgba.constBits());
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, result);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, width, height);
    glBindImageTexture(0, result, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
    if (glGetError() != GL_NO_ERROR)
        return false;

    const GLuint program = resources.program;
    const int samples = int(key.spread);
    auto rayVectors = directions;
    for (float &component : rayVectors)
        component *= key.spread;
    glUseProgram(program);
    glUniform2fv(glGetUniformLocation(program, "rayVectors[0]"), directionCount, rayVectors.data());
    glUniform1i(glGetUniformLocation(program, "sampleCount"), samples);
    glUniform1f(glGetUniformLocation(program, "spreadBoost"), key.boost);
    const auto normalY = glGetUniformLocation(program, "normalY");
    const auto firstRow = glGetUniformLocation(program, "firstRow");
    const auto lastRow = glGetUniformLocation(program, "lastRow");
    const auto firstDirection = glGetUniformLocation(program, "firstDirection");
    const auto lastDirection = glGetUniformLocation(program, "lastDirection");
    constexpr int tapsPerDispatch = 8 * 1024 * 1024;
    int first = 0;
    // Keep the original accumulation groups for batch processing as well as the live editor.
    for (const int last : normalIntegrationPassEnds(true)) {
        const int bandHeight = std::max(1, tapsPerDispatch / (width * (last - first) * samples));
        glUniform1f(normalY, (key.directX ? -1 : 1) * orientation.multiplier());
        glUniform1i(firstDirection, first);
        glUniform1i(lastDirection, last);
        for (int y = 0; y < height; y += bandHeight) {
            if (canceled(cancel))
                return false;
            const int count = std::min(bandHeight, height - y);
            glUniform1i(firstRow, y);
            glUniform1i(lastRow, y + count);
            glDispatchCompute((width + groupSize - 1) / groupSize, (count + groupSize - 1) / groupSize, 1);
            // Finish one band at a time so superseded previews can stop submitting work.
            glFinish();
        }
        const bool publish = checkpoint && last != directionCount;
        const bool readback = publish || last == directionCount;
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | (readback ? GL_TEXTURE_UPDATE_BARRIER_BIT : 0));
        if (readback) {
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, output.data());
            if (glGetError() != GL_NO_ERROR)
                return false;
            if (publish)
                checkpoint(last);
        }
        first = last;
    }
    if (key.renderer == "opengl")
        qCInfo(heightLog).noquote() << "Normal-to-height compute using" << context.renderer();
    return true;
} catch (const Error &error) {
    qCWarning(heightLog).noquote() << error.what();
    return false;
}

int wrap(int index, int size)
{
    const int remainder = index % size;
    return remainder < 0 ? remainder + size : remainder;
}

float jitter(float seed, float index)
{
    const float phase = seed + index * 137.9462f;
    const float noise = std::sin(phase) * 43758.5453f;
    return noise - std::floor(noise);
}

struct Tap {
    float x, y;
    float fractionX, fractionY;
    int column, row;
};

std::vector<Tap> sampleOffsets(QSize size, float spread, float boost)
{
    const int samples = int(spread);
    std::vector<Tap> taps;
    taps.reserve(samples * directionCount);
    for (int sample = 1; sample <= samples; ++sample) {
        const float distance = float(sample) / samples * boost;
        for (int ray = 0; ray < directionCount; ++ray) {
            const float x = (directions[2 * ray] * spread) * distance;
            const float y = (directions[2 * ray + 1] * spread) * distance;
            const int column = std::floor(x), row = std::floor(-y);
            taps.push_back({x, y, x - column, -y - row, wrap(column, size.width()), wrap(row, size.height())});
        }
    }
    return taps;
}

QVector2D interpolateNormal(const QVector2D *normals, QSize size, int column, int row, float fx, float fy)
{
    const auto weights = snapLinearTexel(QVector2D(fx, fy));
    const int width = size.width();
    const auto *top = normals + std::size_t(row) * width;
    const auto *bottom = row + 1 == size.height() ? normals : top + width;
    const int right = column + 1 == width ? 0 : column + 1;
    const QVector2D a = top[column] + (top[right] - top[column]) * weights.x();
    const QVector2D b = bottom[column] + (bottom[right] - bottom[column]) * weights.x();
    return a + (b - a) * weights.y();
}

QVector2D sampleNormal(const QVector2D *normals, QSize size, int x, int y, const Tap &tap, float jx, float jy)
{
    const int width = size.width(), height = size.height();
    int column = x + tap.column, row = y + tap.row;
    if (column >= width)
        column -= width;
    if (row >= height)
        row -= height;

    float fx = tap.fractionX + jx, fy = tap.fractionY - jy;
    if (fx >= 1) {
        fx -= 1;
        if (++column == width)
            column = 0;
    }
    if (fy < 0) {
        fy += 1;
        if (--row < 0)
            row = height - 1;
    }

    return interpolateNormal(normals, size, column, row, fx, fy);
}

QVector2D sampleNormal(const QVector2D *normals, QSize size, float x, float y)
{
    const int column = std::floor(x), row = std::floor(y);
    return interpolateNormal(normals, size, wrap(column, size.width()), wrap(row, size.height()), x - column, y - row);
}

void integrateCpu(const QImage &normal, const NormalHeightKey &key, std::vector<float> &output,
    const std::atomic_bool *cancel, const PublishProgress &checkpoint, NormalIntegrationOrientation &orientation)
{
    const QSize size = key.targetSize, normalSize = normal.size();
    const int width = size.width(), height = size.height();
    const bool sameSize = size == normalSize;
    const float scaleX = float(normal.width()) / width, scaleY = float(normal.height()) / height;
    const auto taps = sampleOffsets(size, key.spread, key.boost);
    const int samples = int(key.spread);
    const float normalY = key.directX ? -1 : 1;
    const bool wide = normal.format() == QImage::Format_RGBA64;
    std::vector<QVector2D> slopes(std::size_t(normal.width()) * normal.height());
    rows(normalSize, [&](int y) {
        auto *slope = slopes.data() + std::size_t(y) * normal.width();
        if (wide) {
            const auto *line = reinterpret_cast<const QRgba64 *>(normal.constScanLine(y));
            for (int x = 0; x < normal.width(); ++x) {
                const QRgba64 color = line[x];
                slope[x] = {color.red() / 32767.5f - 1, (color.green() / 32767.5f - 1) * normalY};
            }
            return;
        }
        const auto *line = reinterpret_cast<const QRgb *>(normal.constScanLine(y));
        for (int x = 0; x < normal.width(); ++x) {
            const QRgb color = line[x];
            slope[x] = {qRed(color) / 127.5f - 1, (qGreen(color) / 127.5f - 1) * normalY};
        }
    });

    int first = 0;
    for (const int last : normalIntegrationPassEnds(true)) {
        const float sourceY = orientation.multiplier();
        rows(size, [&](int y) {
            auto *line = output.data() + std::size_t(y) * width;
            const float v = (height - y - 0.5f) / height;
            const float centerY = (y + 0.5f) * scaleY - 0.5f;
            for (int x = 0; x < width && !canceled(cancel); ++x) {
                const float u = (x + 0.5f) / width;
                const float centerX = (x + 0.5f) * scaleX - 0.5f;
                const float seedX = u * 12.9898f + v * 78.233f;
                const float seedY = v * 12.9898f + u * 78.233f;
                float sum = 0;
                for (int sample = 1; sample <= samples; ++sample) {
                    const float progress = float(sample) / samples;
                    const float jx = jitter(seedX, sample) * progress * 0.1f;
                    const float jy = jitter(seedY, sample) * progress * 0.1f;
                    const auto *sampleTaps = taps.data() + (sample - 1) * directionCount;
                    float sampleSum = 0;
                    for (int ray = first; ray < last; ++ray) {
                        const auto &tap = sampleTaps[ray];
                        const float dx = tap.x + jx, dy = tap.y + jy;
                        const auto slope = sameSize ? sampleNormal(slopes.data(), size, x, y, tap, jx, jy) :
                            sampleNormal(slopes.data(), normalSize, centerX + dx * scaleX, centerY - dy * scaleY);
                        const float length = std::sqrt(std::max(dx * dx + dy * dy, 1e-12f));
                        sampleSum += (slope.x() * dx + slope.y() * sourceY * dy) / length;
                    }
                    sum += sampleSum;
                }
                line[x] = first == 0 ? sum : line[x] + sum;
            }
        }, (last - first) * samples, &mapFilterPool());
        if (canceled(cancel))
            return;
        if (checkpoint && last != directionCount)
            checkpoint(last);
        first = last;
    }
}

} // namespace

std::shared_ptr<const PreviewField> integrateNormalHeight(const QImage &normal,
    float spread, float boost, bool directX, const std::atomic_bool *cancel, const PreviewFieldUpdate &update,
    const std::atomic_bool *sourceFlipped, QSize targetSize)
{
    static std::mutex mutex;
    static NormalHeightKey previous{};
    static std::weak_ptr<const PreviewField> cache;
    if (targetSize.isEmpty())
        targetSize = normal.size();
    const NormalHeightKey key{normal.cacheKey(), targetSize, spread, boost, directX, qgetenv("MATERIALIZE_RENDERER").toLower()};
    NormalIntegrationOrientation orientation(sourceFlipped);
    const std::scoped_lock lock(mutex);
    if (canceled(cancel))
        throw Error("Height preview canceled.");
    // The final sliders only change the saved levels. Reuse the integrated slopes.
    if (key == previous && !orientation.flipped()) {
        if (const auto cached = cache.lock())
            return cached;
    }

    const auto format = has16BitChannels(normal.format()) ? QImage::Format_RGBA64 : QImage::Format_RGB32;
    const QImage source = normal.convertToFormat(format);
    if (source.isNull())
        throw Error("Could not read the normal map.");
    auto output = std::make_shared<PreviewField>(PreviewField{targetSize, FieldKind::NormalHeight,
        std::vector<float>(std::size_t(targetSize.width()) * targetSize.height())});
    PublishProgress checkpoint;
    if (update) {
        checkpoint = [&](int directionsIntegrated) {
            if (canceled(cancel))
                return;
            auto partial = std::make_shared<PreviewField>(*output);
            averageHeight(partial->values, boost, directionsIntegrated);
            update(std::move(partial));
        };
    }
    const bool gpu = integrateGl(source, key, output->values, cancel, checkpoint, orientation);
    if (!gpu && !canceled(cancel)) {
        if (key.renderer == "opengl")
            qCWarning(heightLog) << "OpenGL normal-to-height compute unavailable. Using the CPU.";
        integrateCpu(source, key, output->values, cancel, checkpoint, orientation);
    }
    if (canceled(cancel))
        throw Error("Height preview canceled.");
    averageHeight(output->values, boost, directionCount);
    if (!orientation.sampledFlippedNormal()) {
        previous = key;
        cache = output;
    }
    return output;
}

} // namespace materialize
