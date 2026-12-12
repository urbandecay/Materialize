// SPDX-License-Identifier: GPL-3.0-only
#include "color_blur_gl.h"
#include "gl_runtime.h"
#include "material.h"

#include <QLoggingCategory>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numbers>

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(colorBlurLog, "materialize.colorblur")
constexpr int groupWidth = 16, groupHeight = 8;
constexpr int maximumRadius = 100;

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

bool filterColorLayersGl(DiffuseLayers &layers, QSize size, int detailRadius, int sampleRadius,
    bool halfPrecision, const std::atomic_bool *cancel)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    const auto sourceSize = layers.source.size();
    const bool mixedSize = sourceSize != size;
    const int width = size.width(), height = size.height();
    if (size.isEmpty() || sourceSize.isEmpty() || renderer == "software" || canceled(cancel) ||
        (renderer != "opengl" && std::size_t(width) * height < 1024 * 1024))
        return false;
    EglContext context;
    if (!context.open(renderer == "opengl"))
        return false;

    GLint maximumSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximumSize);
    if (width > maximumSize || height > maximumSize ||
        sourceSize.width() > maximumSize || sourceSize.height() > maximumSize)
        return false;

    struct Resources {
        GLuint program = 0;
        std::array<GLuint, 3> textures{};
        ~Resources()
        {
            glDeleteTextures(textures.size(), textures.data());
            if (program)
                glDeleteProgram(program);
        }
    } resources;
    resources.program = compileProgram({{GL_COMPUTE_SHADER, "color_blur.comp", true}});
    glGenTextures(resources.textures.size(), resources.textures.data());
    const auto [source, temporary, blurred] = resources.textures;
    glActiveTexture(GL_TEXTURE0);
    const GLenum targetFormat = halfPrecision ? GL_RGBA16F : GL_RGBA8UI;
    for (const auto texture : {temporary, blurred}) {
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexStorage2D(GL_TEXTURE_2D, 1, targetFormat, width, height);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }

    constexpr bool littleEndian = std::endian::native == std::endian::little;
    constexpr auto format = littleEndian ? QImage::Format_RGB32 : QImage::Format_RGBX8888;
    constexpr GLenum channels = littleEndian ? GL_BGRA_INTEGER : GL_RGBA_INTEGER;
    const bool wide = layers.source.format() == QImage::Format_RGBX64;
    const auto input = wide ? layers.source : layers.source.convertToFormat(format);
    if (input.isNull())
        return false;
    glBindTexture(GL_TEXTURE_2D, source);
    glTexStorage2D(GL_TEXTURE_2D, 1, wide ? GL_RGBA16UI : GL_RGBA8UI, sourceSize.width(), sourceSize.height());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, input.bytesPerLine() / (wide ? 8 : 4));
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, sourceSize.width(), sourceSize.height(),
        wide ? GL_RGBA_INTEGER : channels, wide ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, input.constBits());
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    if (glGetError() != GL_NO_ERROR)
        return false;

    glUseProgram(resources.program);
    const GLint horizontal = glGetUniformLocation(resources.program, "horizontal");
    const GLint resizeSource = glGetUniformLocation(resources.program, "resizeSource");
    const GLint readHalf = glGetUniformLocation(resources.program, "readHalf");
    const GLint integerMaximum = glGetUniformLocation(resources.program, "integerMaximum");
    glUniform1i(glGetUniformLocation(resources.program, "writeHalf"), halfPrecision);
    const GLint firstTap = glGetUniformLocation(resources.program, "firstTap");
    const GLint tapStep = glGetUniformLocation(resources.program, "tapStep");
    const GLint firstRow = glGetUniformLocation(resources.program, "firstRow");
    const GLint lastRow = glGetUniformLocation(resources.program, "lastRow");
    const GLint taps = glGetUniformLocation(resources.program, "taps");
    const GLint weights = glGetUniformLocation(resources.program, "weights");
    const GLint normalization = glGetUniformLocation(resources.program, "normalization");
    const auto pass = [&](GLuint from, GLuint to, int radius, int spread, bool alongRow) {
        const int dimension = alongRow ? width : height;
        const bool resize = mixedSize && alongRow;
        const bool fromHalf = halfPrecision && from != source;
        glUniform1i(horizontal, alongRow);
        glUniform1i(resizeSource, resize);
        glUniform1i(readHalf, fromHalf);
        glUniform1f(integerMaximum, wide && from == source ? 65535.0f : 255.0f);
        glUniform1i(firstTap, (((1 - radius) * spread) % dimension + dimension) % dimension);
        glUniform1i(tapStep, spread % dimension);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, fromHalf ? from : 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, fromHalf ? 0 : from);
        glBindImageTexture(halfPrecision ? 1 : 0, to, 0, GL_FALSE, 0, GL_WRITE_ONLY, targetFormat);
        const int block = cancel ? 128 : height;
        for (int y = 0; y < height; y += block) {
            if (canceled(cancel))
                return false;
            const int rows = std::min(block, height - y);
            glUniform1i(firstRow, y);
            glUniform1i(lastRow, y + rows);
            glDispatchCompute((width + groupWidth - 1) / groupWidth, (rows + groupHeight - 1) / groupHeight, 1);
            if (cancel)
                glFinish();
        }
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        return !canceled(cancel);
    };

    const auto filter = [&](int radius, int secondSpread) -> QImage {
        if (radius < 0 || radius > maximumRadius)
            return {};
        const int kernelRadius = std::max(1, radius);
        std::array<float, maximumRadius * 2 - 1> kernel;
        float total = 0;
        for (int i = 1 - kernelRadius; i < kernelRadius; ++i) {
            const float weight = 0.5f + 0.5f * std::cos(std::numbers::pi_v<float> * i / kernelRadius);
            kernel[i + kernelRadius - 1] = weight;
            total += weight;
        }
        const int count = kernelRadius * 2 - 1;
        glUniform1i(taps, count);
        glUniform1fv(weights, count, kernel.data());
        glUniform1f(normalization, 1 / total);
        if (!pass(source, radius > 0 ? temporary : blurred, kernelRadius, 1, true) ||
            (radius > 0 && !pass(temporary, blurred, kernelRadius, 1, false)))
            return {};
        if (secondSpread > 0 && (!pass(blurred, temporary, kernelRadius, secondSpread, true) ||
            !pass(temporary, blurred, kernelRadius, secondSpread, false)))
            return {};

        QImage image(size, halfPrecision ? QImage::Format_RGBX16FPx4 : format);
        if (image.isNull())
            return {};
        glBindTexture(GL_TEXTURE_2D, blurred);
        glPixelStorei(GL_PACK_ROW_LENGTH, image.bytesPerLine() / (halfPrecision ? 8 : 4));
        glGetTexImage(GL_TEXTURE_2D, 0, halfPrecision ? GL_RGBA : channels,
            halfPrecision ? GL_HALF_FLOAT : GL_UNSIGNED_BYTE, image.bits());
        if (glGetError() != GL_NO_ERROR || canceled(cancel))
            return {};
        return halfPrecision ? image : image.convertToFormat(QImage::Format_RGB32);
    };

    auto detail = layers.detail.isNull() ? filter(detailRadius, 0) : layers.detail;
    if (detail.isNull())
        return false;
    auto sample = layers.filtered;
    if (sample.isNull()) {
        const int secondSpread = halfPrecision ? sampleRadius / 5 : 0;
        sample = sampleRadius == detailRadius && secondSpread == 0 ? detail : filter(sampleRadius, secondSpread);
    }
    if (sample.isNull() || canceled(cancel))
        return false;
    layers.detail = std::move(detail);
    layers.filtered = std::move(sample);
    if (renderer == "opengl")
        qCInfo(colorBlurLog).noquote() << (halfPrecision ? "Edit Diffuse blur using" : "Property blur using") << context.renderer();
    return true;
} catch (const Error &error) {
    qCWarning(colorBlurLog).noquote() << error.what();
    return false;
}

} // namespace

bool filterDiffuseLayersGl(DiffuseLayers &layers, int detailRadius, int averageRadius, const std::atomic_bool *cancel)
{
    return filterColorLayersGl(layers, layers.source.size(), detailRadius, averageRadius, true, cancel);
}

bool filterPropertyLayersGl(DiffuseLayers &layers, QSize size, int detailRadius, int sampleRadius, const std::atomic_bool *cancel)
{
    return filterColorLayersGl(layers, size, detailRadius, sampleRadius, false, cancel);
}

} // namespace materialize
