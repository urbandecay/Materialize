// SPDX-License-Identifier: GPL-3.0-only
#include "color_apply_gl.h"
#include "material.h"

#include <QLoggingCategory>

#include <algorithm>
#include <array>
#include <bit>

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(colorApplyLog, "materialize.colorapply")
constexpr int groupWidth = 16, groupHeight = 8;
constexpr bool littleEndian = std::endian::native == std::endian::little;
constexpr auto rgbFormat = littleEndian ? QImage::Format_RGB32 : QImage::Format_RGBX8888;

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

void bindTexture(int unit, GLuint texture)
{
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
}

bool uploadColor(int unit, GLuint texture, const QImage &image, QSize outputSize)
{
    const bool half = image.format() == QImage::Format_RGBX16FPx4;
    const bool wide = image.format() == QImage::Format_RGBX64;
    const auto input = half || wide ? image : image.convertToFormat(rgbFormat);
    if (input.isNull())
        return false;
    const GLenum format = half ? GL_RGBA16F : wide || image.size() != outputSize ? GL_RGBA16 : GL_RGBA8;
    const GLenum channels = half || wide || !littleEndian ? GL_RGBA : GL_BGRA;
    const GLenum type = half ? GL_HALF_FLOAT : wide ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
    bindTexture(unit, texture);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, input.bytesPerLine() / (half || wide ? 8 : 4));
    glTexImage2D(GL_TEXTURE_2D, 0, format, input.width(), input.height(), 0,
        channels, type, input.constBits());
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    return glGetError() == GL_NO_ERROR;
}

QImage applyColorGl(const PreviewField &field, const DiffuseLevels *diffuse, const PropertyLevels *property,
    QSize metalSize, std::span<const float> metal, const std::atomic_bool *cancel)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    const auto size = field.size;
    const int width = size.width(), height = size.height();
    if (size.isEmpty() || renderer == "software" || canceled(cancel) ||
        (renderer != "opengl" && std::size_t(width) * height < 1024 * 1024))
        return {};
    EglContext context;
    if (!context.open(renderer == "opengl"))
        return {};

    const auto &layers = field.diffuse;
    const float zero = 0;
    if (metal.empty()) {
        metalSize = {1, 1};
        metal = {&zero, 1};
    }
    GLint maximum = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximum);
    if (std::max({width, height, layers.source.width(), layers.source.height(), metalSize.width(), metalSize.height()}) > maximum ||
        layers.detail.size() != size || layers.filtered.size() != size ||
        metal.size() != std::size_t(metalSize.width()) * metalSize.height())
        return {};

    struct Resources {
        GLuint program = 0;
        std::array<GLuint, 5> textures{};
        ~Resources()
        {
            glDeleteTextures(textures.size(), textures.data());
            if (program)
                glDeleteProgram(program);
        }
    } resources;
    resources.program = compileProgram({{GL_COMPUTE_SHADER, "color_apply.comp", true, "map_tools.glsl"}});
    glGenTextures(resources.textures.size(), resources.textures.data());
    const auto [source, detail, filtered, metallic, output] = resources.textures;
    if (!uploadColor(0, source, layers.source, size) || !uploadColor(1, detail, layers.detail, size) ||
        !uploadColor(2, filtered, layers.filtered, size))
        return {};
    bindTexture(3, metallic);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, metalSize.width(), metalSize.height(), 0, GL_RED, GL_FLOAT, metal.data());
    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, output);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, width, height);
    glBindImageTexture(0, output, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8UI);
    if (glGetError() != GL_NO_ERROR)
        return {};

    const auto program = resources.program;
    glUseProgram(program);
    glUniform1i(glGetUniformLocation(program, "propertyView"), property ? (property->kind == FieldKind::Smoothness ? 2 : 1) : 0);
    if (diffuse)
        setDiffuseUniforms(program, *diffuse);
    if (property)
        setPropertyUniforms(program, *property);

    const auto firstRow = glGetUniformLocation(program, "firstRow");
    const auto lastRow = glGetUniformLocation(program, "lastRow");
    constexpr int rowsPerDispatch = 128;
    for (int y = 0; y < height; y += rowsPerDispatch) {
        if (canceled(cancel))
            return {};
        const int rows = std::min(rowsPerDispatch, height - y);
        glUniform1i(firstRow, y);
        glUniform1i(lastRow, y + rows);
        glDispatchCompute((width + groupWidth - 1) / groupWidth, (rows + groupHeight - 1) / groupHeight, 1);
        if (cancel)
            glFinish();
    }

    QImage image(size, property ? QImage::Format_Grayscale8 : rgbFormat);
    if (image.isNull() || canceled(cancel))
        return {};
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, image.bytesPerLine() / (property ? 1 : 4));
    glGetTexImage(GL_TEXTURE_2D, 0, property ? GL_RED_INTEGER : littleEndian ? GL_BGRA_INTEGER : GL_RGBA_INTEGER,
        GL_UNSIGNED_BYTE, image.bits());
    if (glGetError() != GL_NO_ERROR || canceled(cancel))
        return {};
    if (renderer == "opengl")
        qCInfo(colorApplyLog).noquote() << "Map export using" << context.renderer();
    return property || littleEndian ? image : image.convertToFormat(QImage::Format_RGB32);
} catch (const Error &error) {
    qCWarning(colorApplyLog).noquote() << error.what();
    return {};
}

} // namespace

void setDiffuseUniforms(GLuint program, const DiffuseLevels &levels)
{
    glUniform4f(glGetUniformLocation(program, "diffuseMasks"),
        levels.lightPower, levels.lightAmount, levels.darkPower, levels.darkAmount);
    glUniform4f(glGetUniformLocation(program, "diffuseSpots"), levels.hot, levels.dark, levels.detailContrast, levels.colorBlend);
    glUniform3f(glGetUniformLocation(program, "diffuseLevels"), levels.contrast, levels.bias, levels.saturation);
}

void setPropertyUniforms(GLuint program, const PropertyLevels &levels)
{
    glUniform1i(glGetUniformLocation(program, "propertyIsolate"), levels.isolate);
    glUniform4f(glGetUniformLocation(program, "propertyParameters"), levels.base, levels.metalAmount, levels.overlay, levels.contrast);
    glUniform1f(glGetUniformLocation(program, "propertyBias"), levels.bias);
    const auto setMask = [&](const char *hsl, const char *weights, const char *range,
                             const ColorMask &mask, float amount, bool enabled) {
        glUniform3f(glGetUniformLocation(program, hsl), mask.reference.x(), mask.reference.y(), mask.reference.z());
        glUniform3f(glGetUniformLocation(program, weights), mask.weights.x(), mask.weights.y(), mask.weights.z());
        glUniform4f(glGetUniformLocation(program, range), mask.low, mask.high, amount, enabled ? 1 : 0);
    };
    setMask("firstHsl", "firstWeights", "firstLevels", levels.first, levels.firstAmount, levels.useFirst);
    setMask("secondHsl", "secondWeights", "secondLevels", levels.second, levels.secondAmount, levels.useSecond);
}

QImage applyDiffuseGl(const PreviewField &field, const DiffuseLevels &levels, const std::atomic_bool *cancel)
{
    return applyColorGl(field, &levels, nullptr, {}, {}, cancel);
}

QImage applyPropertyGl(const PreviewField &field, const PropertyLevels &levels, QSize metalSize,
    std::span<const float> metal, const std::atomic_bool *cancel)
{
    return applyColorGl(field, nullptr, &levels, metalSize, metal, cancel);
}

} // namespace materialize
