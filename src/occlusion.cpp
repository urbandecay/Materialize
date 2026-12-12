// SPDX-License-Identifier: GPL-3.0-only
#include "occlusion.h"
#include "gl_runtime.h"
#include "material.h"

#include <QLoggingCategory>

#include <cmath>
#include <numbers>

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(occlusionLog, "materialize.occlusion")
constexpr int groupSize = 8;

void bindInput(GLuint unit, GLuint texture, const QImage &source, bool depth, const HeightField *detail = nullptr)
{
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, texture);
    if (source.isNull())
        return;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    const auto format = source.format();
    if (detail) {
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, detail->size.width(), detail->size.height(),
            0, GL_RED, GL_HALF_FLOAT, detail->samples.data());
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    } else if (depth && (format == QImage::Format_Grayscale8 || format == QImage::Format_Grayscale16)) {
        const bool wide = format == QImage::Format_Grayscale16;
        glPixelStorei(GL_UNPACK_ROW_LENGTH, source.bytesPerLine() / (wide ? 2 : 1));
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R16, source.width(), source.height(),
            0, GL_RED, wide ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, source.constBits());
    } else if (format == QImage::Format_RGB32 || format == QImage::Format_ARGB32) {
        // Upload Qt's packed 32-bit pixels directly, keeping the 16-bit texture used for filtering.
        glPixelStorei(GL_UNPACK_ROW_LENGTH, source.bytesPerLine() / sizeof(QRgb));
        glTexImage2D(GL_TEXTURE_2D, 0, depth ? GL_R16 : GL_RG16, source.width(), source.height(),
            0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, source.constBits());
    } else {
        const bool wide = has16BitChannels(format);
        const auto rgba = source.convertToFormat(wide ? QImage::Format_RGBA64 : QImage::Format_RGBA8888);
        if (rgba.isNull())
            throw Error("Could not prepare an occlusion input texture.");
        // Widen byte samples before filtering so subpixel heights and slopes retain their precision.
        glTexImage2D(GL_TEXTURE_2D, 0, depth ? GL_R16 : GL_RG16, rgba.width(), rgba.height(),
            0, GL_RGBA, wide ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE, rgba.constBits());
    }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

} // namespace

const std::array<float, normalIntegrationDirections * 2> &occlusionRays()
{
    static const auto directions = [] {
        std::array<float, normalIntegrationDirections * 2> rays{};
        for (int ray = 0; ray < normalIntegrationDirections; ++ray) {
            const float angle = (ray + 1) / 100.0f * (2 * std::numbers::pi_v<float>);
            rays[ray * 2] = std::sin(angle);
            rays[ray * 2 + 1] = std::cos(angle);
        }
        return rays;
    }();
    return directions;
}

bool integrateOcclusionGl(const QImage &normal, const QImage &height, QSize size,
    float spread, float depth, bool directX, std::vector<float> &result, const std::atomic_bool *cancel,
    const std::function<void()> &checkpoint, NormalIntegrationOrientation &orientation, const HeightField *detailHeight)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (renderer == "software")
        return false;
    EglContext context;
    if (!context.open(renderer == "opengl"))
        return false;

    GLint maximum = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximum);
    if (size.width() > maximum || size.height() > maximum ||
        height.width() > maximum || height.height() > maximum)
        return false;

    struct Resources {
        std::array<GLuint, 3> textures{};
        GLuint program = 0;
        ~Resources()
        {
            glDeleteTextures(textures.size(), textures.data());
            if (program)
                glDeleteProgram(program);
        }
    } resources;
    resources.program = compileProgram({{GL_COMPUTE_SHADER, "occlusion.comp", true}});
    glGenTextures(resources.textures.size(), resources.textures.data());
    const auto [normalTexture, heightTexture, output] = resources.textures;
    glBindTexture(GL_TEXTURE_2D, output);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RG32F, size.width(), size.height());
    glBindImageTexture(0, output, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RG32F);
    bindInput(0, normalTexture, normal, false);
    bindInput(1, heightTexture, height, true, detailHeight);
    if (glGetError() != GL_NO_ERROR)
        return false;

    const GLuint program = resources.program;
    glUseProgram(program);
    glUniform2fv(glGetUniformLocation(program, "directions[0]"), normalIntegrationDirections, occlusionRays().data());
    glUniform1f(glGetUniformLocation(program, "spread"), spread);
    glUniform1f(glGetUniformLocation(program, "depth"), depth);
    const auto normalY = glGetUniformLocation(program, "normalY");
    glUniform1i(glGetUniformLocation(program, "useNormal"), !normal.isNull());
    glUniform1i(glGetUniformLocation(program, "useDepth"), !height.isNull());
    const auto firstRow = glGetUniformLocation(program, "firstRow");
    const auto lastRow = glGetUniformLocation(program, "lastRow");
    const auto firstDirection = glGetUniformLocation(program, "firstDirection");
    const auto lastDirection = glGetUniformLocation(program, "lastDirection");
    constexpr int tapsPerDispatch = 8 * 1024 * 1024;
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, output);
    int first = 0;
    for (const int last : normalIntegrationPassEnds(checkpoint || orientation.live())) {
        const int bandHeight = std::max(1, tapsPerDispatch / (size.width() * (last - first) * occlusionSamples));
        glUniform1f(normalY, (directX ? -1 : 1) * orientation.multiplier());
        glUniform1i(firstDirection, first);
        glUniform1i(lastDirection, last);
        for (int row = 0; row < size.height(); row += bandHeight) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return false;
            const int count = std::min(size.height() - row, bandHeight);
            glUniform1i(firstRow, row);
            glUniform1i(lastRow, row + count);
            glDispatchCompute((size.width() + groupSize - 1) / groupSize, (count + groupSize - 1) / groupSize, 1);
            glFinish();
        }
        const bool publish = checkpoint && last != normalIntegrationDirections;
        const bool readback = publish || last == normalIntegrationDirections;
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | (readback ? GL_TEXTURE_UPDATE_BARRIER_BIT : 0));
        if (readback) {
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RG, GL_FLOAT, result.data());
            if (glGetError() != GL_NO_ERROR)
                return false;
            if (publish)
                checkpoint();
        }
        first = last;
    }
    if (renderer == "opengl")
        qCInfo(occlusionLog).noquote() << "Occlusion compute using" << context.renderer();
    return true;
} catch (const Error &error) {
    qCWarning(occlusionLog).noquote() << error.what();
    return false;
}

} // namespace materialize
