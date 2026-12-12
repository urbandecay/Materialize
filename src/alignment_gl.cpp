// SPDX-License-Identifier: GPL-3.0-only
#include "alignment_gl.h"
#include "gl_runtime.h"
#include "preview_texture.h"

#include <QLoggingCategory>

#include <algorithm>
#include <utility>

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(alignmentLog, "materialize.alignment")
constexpr int groupSize = 8;

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

void bindImage(GLuint texture)
{
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void allocateTarget(GLuint texture, QSize size, GLenum format)
{
    bindImage(texture);
    const GLenum channels = format == GL_RGBA8 ? GL_RGBA : GL_RED;
    const GLenum type = format == GL_R16F ? GL_HALF_FLOAT : GL_UNSIGNED_BYTE;
    glTexImage2D(GL_TEXTURE_2D, 0, format, size.width(), size.height(), 0, channels, type, nullptr);
    if (format == GL_R8) {
        constexpr std::array<GLint, 4> grayChannels{GL_RED, GL_RED, GL_RED, GL_ONE};
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, grayChannels.data());
    }
}

QImage download(GLuint texture, QSize size, QImage::Format format)
{
    QImage result(size, format);
    if (result.isNull())
        throw Error("Could not allocate an aligned map.");
    const bool gray = format == QImage::Format_Grayscale8 || format == QImage::Format_Grayscale16;
    const GLenum type = !gray ? GL_UNSIGNED_INT_8_8_8_8_REV :
        format == QImage::Format_Grayscale16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
    glBindTexture(GL_TEXTURE_2D, texture);
    glGetTexImage(GL_TEXTURE_2D, 0, gray ? GL_RED : GL_BGRA, type, result.bits());
    if (glGetError() != GL_NO_ERROR)
        throw Error("The graphics driver could not read the aligned map.");
    return result;
}

} // namespace

void AlignmentGl::clear()
{
    if (!textures_.front())
        return;
    glDeleteTextures(textures_.size(), textures_.data());
    textures_.fill(0);
    glDeleteTextures(1, &perspectiveTarget_);
    perspectiveTarget_ = 0;
    glDeleteTextures(perspectiveCoordinates_.size(), perspectiveCoordinates_.data());
    perspectiveCoordinates_.fill(0);
    perspective_.fill(std::nullopt);
    size_ = {};
    sourceKey_ = -1;
    cached_.reset();
}

void AlignmentGl::upload(const QImage &image, QSize targetSize, GLenum targetFormat, bool mipmapped)
{
    const bool resize = size_ != targetSize || targetFormat_ != targetFormat || !textures_.front();
    if (!resize && image.cacheKey() == sourceKey_ && mipmapped_ == mipmapped)
        return;

    GLint maximumSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximumSize);
    if (std::max({image.width(), image.height(), targetSize.width(), targetSize.height()}) > maximumSize)
        throw Error("The map exceeds the graphics driver's maximum alignment texture size.");
    if (resize) {
        clear();
        glGenTextures(textures_.size(), textures_.data());
        size_ = targetSize;
        targetFormat_ = targetFormat;
        for (std::size_t i = 1; i < textures_.size(); ++i)
            allocateTarget(textures_[i], size_, targetFormat);
    } else if (sourceLastLevel_ > 0) {
        // Release the previous source's mip chain while retaining the render targets.
        glDeleteTextures(1, textures_.data());
        glGenTextures(1, textures_.data());
    }
    bindImage(textures_.front());
    sourceKey_ = -1;
    cached_.reset();
    sourceLastLevel_ = 0;
    // The lens shader reads straight RGB and writes opaque color. Keep grayscale in one channel.
    const auto source = previewSurfacePixels(image, true);
    if (source.isNull())
        throw Error("Could not prepare an alignment input.");
    const bool gray16 = source.format() == QImage::Format_Grayscale16;
    const bool gray = gray16 || source.format() == QImage::Format_Grayscale8;
    const bool color16 = source.format() == QImage::Format_RGBX64 || source.format() == QImage::Format_RGBA64;
    const GLint storage = gray ? (gray16 ? GL_R16 : GL_R8) : (color16 ? GL_RGBA16 : GL_RGBA8);
    const GLenum channels = gray ? GL_RED : (color16 ? GL_RGBA : GL_BGRA);
    const GLenum sampleType = gray16 || color16 ? GL_UNSIGNED_SHORT :
        gray ? GL_UNSIGNED_BYTE : GL_UNSIGNED_INT_8_8_8_8_REV;
    const std::array<GLint, 4> swizzle{GL_RED, gray ? GL_RED : GL_GREEN, gray ? GL_RED : GL_BLUE, GL_ONE};
    glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swizzle.data());
    const auto upload = [&](const QImage &level, int number) {
        glPixelStorei(GL_UNPACK_ROW_LENGTH, level.bytesPerLine() / (level.depth() / 8));
        glTexImage2D(GL_TEXTURE_2D, number, storage, level.width(), level.height(), 0,
            channels, sampleType, level.constBits());
    };
    upload(source, 0);
    if (mipmapped) {
        for (const auto &level : previewMips(source))
            upload(level, ++sourceLastLevel_);
    }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, sourceLastLevel_);
    if (sourceLastLevel_ > 0)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    if (glGetError() != GL_NO_ERROR)
        throw Error("The graphics driver could not allocate the alignment textures.");
    sourceKey_ = image.cacheKey();
    mipmapped_ = mipmapped;
}

AlignmentTextures AlignmentGl::render(const QImage &image, const AlignmentTransform &transform, float aspect,
    bool half, const std::atomic_bool *cancel, QSize targetSize, bool mipmapped)
{
    if (canceled(cancel))
        return {};
    if (!program_)
        program_ = compileProgram({{GL_COMPUTE_SHADER, "alignment.comp", true}});
    glActiveTexture(GL_TEXTURE0);
    const bool grayscale = !half && image.format() == QImage::Format_Grayscale8;
    const GLenum targetFormat = half ? GL_R16F : grayscale ? GL_R8 : GL_RGBA8;
    upload(image, targetSize.isEmpty() ? image.size() : targetSize, targetFormat, mipmapped && !half);
    if (canceled(cancel))
        return {};
    const auto [source, lens, warped] = textures_;
    const std::array perspective{transform.perspectiveX, -transform.perspectiveY};
    const bool usePerspective = perspective[0] != 0 || perspective[1] != 0;
    if (!usePerspective && perspectiveTarget_) {
        glDeleteTextures(1, &perspectiveTarget_);
        perspectiveTarget_ = 0;
    }
    const bool needsLens = !cached_ || aspect != aspect_ || cached_->lens != transform.lens;
    const bool needsWarp = needsLens || cached_->corners != transform.corners;
    const bool needsPerspective = usePerspective && (needsWarp || !perspectiveTarget_ ||
        cached_->perspectiveX != transform.perspectiveX || cached_->perspectiveY != transform.perspectiveY);
    if (!needsWarp && !needsPerspective)
        return {usePerspective ? perspectiveTarget_ : warped, lens};

    cached_.reset();
    glUseProgram(program_);
    glUniform1i(glGetUniformLocation(program_, "highPrecision"), half);
    glUniform1i(glGetUniformLocation(program_, "grayscale"), grayscale);
    glUniform1i(glGetUniformLocation(program_, "sourceLastLevel"), sourceLastLevel_);
    glUniform1f(glGetUniformLocation(program_, "anisotropy"), textureAnisotropy);
    glUniform1f(glGetUniformLocation(program_, "lens"), transform.lens);
    glUniform1f(glGetUniformLocation(program_, "aspect"), aspect);
    std::array<float, 8> corners;
    for (int i = 0; i < 4; ++i) {
        corners[2 * i] = transform.corners[i].x();
        corners[2 * i + 1] = transform.corners[i].y();
    }
    glUniform2fv(glGetUniformLocation(program_, "corners[0]"), 4, corners.data());
    if (needsPerspective) {
        if (!perspectiveTarget_) {
            glGenTextures(1, &perspectiveTarget_);
            allocateTarget(perspectiveTarget_, size_, targetFormat);
        }
        const std::array lengths{size_.width(), size_.height()};
        for (std::size_t axis = 0; axis < perspective.size(); ++axis) {
            const float amount = perspective[axis];
            if (amount == 0)
                continue;
            auto &texture = perspectiveCoordinates_[axis];
            glActiveTexture(GL_TEXTURE1 + axis);
            if (!texture)
                glGenTextures(1, &texture);
            glBindTexture(GL_TEXTURE_1D, texture);
            if (perspective_[axis] != amount) {
                const auto coordinates = alignmentPerspectiveCoordinates(lengths[axis], amount);
                glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                glTexImage1D(GL_TEXTURE_1D, 0, GL_R32F, lengths[axis], 0, GL_RED, GL_FLOAT, coordinates.data());
                if (glGetError() != GL_NO_ERROR) {
                    perspective_[axis].reset();
                    throw Error("The graphics driver could not upload the perspective coordinates.");
                }
                perspective_[axis] = amount;
            }
        }
        glActiveTexture(GL_TEXTURE0);
        glUniform2i(glGetUniformLocation(program_, "perspectiveAxes"), perspective[0] != 0, perspective[1] != 0);
    }

    const GLint pass = glGetUniformLocation(program_, "pass");
    const GLint firstRow = glGetUniformLocation(program_, "firstRow");
    const GLint lastRow = glGetUniformLocation(program_, "lastRow");
    const GLuint imageUnit = half ? 1 : grayscale ? 2 : 0;
    const auto dispatch = [&](int operation, GLuint input, GLuint output) {
        glBindTexture(GL_TEXTURE_2D, input);
        glBindImageTexture(imageUnit, output, 0, GL_FALSE, 0, GL_WRITE_ONLY, targetFormat);
        glUniform1i(pass, operation);
        // Bound queued work so a superseded preview or bake can stop between bands.
        const int bandHeight = cancel ? 256 : size_.height();
        for (int row = 0; row < size_.height() && !canceled(cancel); row += bandHeight) {
            const int count = std::min(bandHeight, size_.height() - row);
            glUniform1i(firstRow, row);
            glUniform1i(lastRow, row + count);
            glDispatchCompute((size_.width() + groupSize - 1) / groupSize, (count + groupSize - 1) / groupSize, 1);
            if (cancel)
                glFinish();
        }
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        return !canceled(cancel);
    };
    if ((needsLens && !dispatch(0, source, lens)) || (needsWarp && !dispatch(1, lens, warped)) ||
        (needsPerspective && !dispatch(2, warped, perspectiveTarget_)))
        return {};

    if (glGetError() != GL_NO_ERROR)
        throw Error("The graphics driver could not process the alignment.");
    cached_ = transform;
    aspect_ = aspect;
    return {usePerspective ? perspectiveTarget_ : warped, lens};
}

bool alignMapsGl(Material &material, const AlignmentTransform &transform, float aspect, const std::atomic_bool *cancel)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (renderer == "software" || canceled(cancel))
        return false;
    EglContext context;
    if (!context.open(renderer == "opengl"))
        return false;

    AlignmentGl alignment;
    std::array<QImage, index(Map::Count)> results;
    for (std::size_t i = 0; i < material.maps.size(); ++i) {
        const auto &image = material.maps[i];
        if (image.isNull())
            continue;
        const bool half = i == index(Map::Height) && image.format() == QImage::Format_Grayscale16;
        const auto textures = alignment.render(image, transform, aspect, half, cancel, {},
            material.hasPreviewMipmaps(static_cast<Map>(i)));
        if (!textures.corrected)
            return false;
        const auto format = half ? QImage::Format_Grayscale16 :
            image.format() == QImage::Format_Grayscale8 ? QImage::Format_Grayscale8 : QImage::Format_RGB32;
        results[i] = download(textures.corrected, image.size(), format);
        if (results[i].isNull())
            return false;
    }
    if (canceled(cancel))
        return false;
    material.maps = std::move(results);
    if (renderer == "opengl")
        qCInfo(alignmentLog).noquote() << "Align maps compute using" << context.renderer();
    return true;
} catch (const Error &error) {
    qCWarning(alignmentLog).noquote() << error.what();
    return false;
}

} // namespace materialize
