// SPDX-License-Identifier: GPL-3.0-only
#include "preview_post_gl.h"
#include "parallel_rows.h"

#include <QDebug>

#include <algorithm>
#include <bit>
#include <cmath>

namespace materialize {
namespace {

using namespace preview_post;

// Keep the post-process samplers clear of the scene's material texture units.
constexpr int firstTextureUnit = 16;
constexpr int exposureByteCount = 4 * sizeof(quint32);

void bindTexture(GLuint index, GLuint texture)
{
    glActiveTexture(GL_TEXTURE0 + firstTextureUnit + index);
    glBindTexture(GL_TEXTURE_2D, texture);
}

void textureParameters(GLenum filter, GLenum wrap)
{
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap);
}

GLuint uploadMask(const Mask &mask, GLenum wrap)
{
    static_assert(sizeof(QVector3D) == 3 * sizeof(float));
    GLuint texture = 0;
    glGenTextures(1, &texture);
    bindTexture(0, texture);
    textureParameters(GL_LINEAR_MIPMAP_NEAREST, wrap);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, std::max(0, int(mask.size()) - 1));
    if (mask.empty()) {
        const float white[3] = {1, 1, 1};
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, 1, 1, 0, GL_RGB, GL_FLOAT, white);
    }
    for (int i = 0; i < int(mask.size()); ++i) {
        const auto &level = mask[i];
        glTexImage2D(GL_TEXTURE_2D, i, GL_RGB32F, level.size.width(), level.size.height(),
            0, GL_RGB, GL_FLOAT, level.pixels.data());
    }
    return texture;
}

void readPreviewImage(QImage &image)
{
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(0, 0, image.width(), image.height(), GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, image.bits());
}

std::array<float, 4> readExposure(QImage &image, GLuint texture, bool packed)
{
    if (glGetError() != GL_NO_ERROR)
        throw Error("Could not read the composed OpenGL preview.");
    if (packed) {
        std::array<quint32, 4> bits{};
        auto *pixels = reinterpret_cast<QRgb *>(image.scanLine(0));
        for (int byte = 0; byte < exposureByteCount; ++byte) {
            bits[byte / 4] |= quint32(qAlpha(pixels[byte])) << (8 * (byte % 4));
            pixels[byte] |= 0xff000000u;
        }
        const auto exposure = std::bit_cast<std::array<float, 4>>(bits);
        const bool validColor = std::all_of(exposure.begin(), exposure.begin() + 3,
            [](float value) { return value > 0.f && value <= 100.f; });
        if (validColor && std::isfinite(exposure.back()))
            return exposure;
    }
    // A narrow viewport or a readback that lost alpha can still use the exposure texture.
    std::array<std::array<float, 4>, 2> reduced{};
    bindTexture(6, texture);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, reduced.data());
    if (glGetError() != GL_NO_ERROR)
        throw Error("Could not read the preview exposure.");
    const auto &[color, values] = reduced;
    return {color[0], color[1], color[2], values[1]};
}

} // namespace

void PreviewPostGl::Target::resize(QSize dimensions, GLenum internalFormat)
{
    if (size == dimensions && format == internalFormat)
        return;
    if (!id)
        glGenTextures(1, &id);
    bindTexture(0, id);
    textureParameters(GL_LINEAR, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, dimensions.width(), dimensions.height(), 0, GL_RGBA, GL_FLOAT, nullptr);
    size = dimensions;
    format = internalFormat;
}

void PreviewPostGl::Target::release()
{
    if (id)
        glDeleteTextures(1, &id);
    *this = {};
}

void PreviewPostGl::initialize(bool groupExposure)
{
    program_ = compileProgram({{GL_VERTEX_SHADER, "fullscreen.vert"},
        {GL_FRAGMENT_SHADER, "preview_post.frag", true, "post_samples.glsl"}});
    glUseProgram(program_);
    constexpr std::array names{"source", "auxiliary", "noiseMap", "dirtMap", "vignetteMap", "flareImage",
        "exposureData"};
    for (int i = 0; i < int(names.size()); ++i)
        glUniform1i(glGetUniformLocation(program_, names[i]), firstTextureUnit + i);
    // Exposure only needs the source texture and the two sampling passes.
    exposureProgram_ = compileProgram({{GL_VERTEX_SHADER, "fullscreen.vert"},
        {GL_FRAGMENT_SHADER, "preview_post.frag", true, "post_samples.glsl", "#define PREVIEW_POST_EXPOSURE\n"}});
    glUseProgram(exposureProgram_);
    glUniform1i(glGetUniformLocation(exposureProgram_, "source"), firstTextureUnit);
    if (groupExposure) {
        try {
            exposureReduceProgram_ = compileProgram(
                {{GL_COMPUTE_SHADER, "exposure_reduce.comp", true, "post_samples.glsl"}});
            glUseProgram(exposureReduceProgram_);
            glUniform1i(glGetUniformLocation(exposureReduceProgram_, "source"), firstTextureUnit);
        } catch (const Error &error) {
            qDebug().noquote() << "Using framebuffer exposure reduction." << error.what();
        }
    }
    glGenVertexArrays(1, &vertexArray_);
    const auto &mask = masks();
    dirt_ = uploadMask(mask.dirt, GL_REPEAT);
    flareMask_ = uploadMask(mask.flare, GL_CLAMP_TO_EDGE);
    vignette_ = uploadMask(mask.vignette, GL_REPEAT);
}

void PreviewPostGl::releaseFrameTargets()
{
    if (!framebuffer_)
        return;
    glDeleteFramebuffers(1, &framebuffer_);
    framebuffer_ = 0;
    for (auto &target : noise_)
        target.release();
    output_.release();
    for (auto &target : reduction_)
        target.release();
    releaseFocusTargets();
    releaseGlareTargets();
    source_ = focused_ = 0;
}

void PreviewPostGl::bindNoise(QSize size, QSize viewport)
{
    // Retain both the drag and settled grids for the current viewport.
    if (noiseViewport_ != viewport) {
        for (auto &target : noise_)
            target.release();
        noiseViewport_ = viewport;
    }
    auto &noise = noise_.front();
    if (noise.size != size)
        std::swap(noise, noise_.back());
    if (noise.size != size) {
        noise.resize(size, GL_R32F);
        std::vector<float> pixels(std::size_t(size.width()) * size.height());
        // Match the software compositor's dither and focus jitter on every driver.
        rows(size, [&](int y) {
            auto *line = pixels.data() + std::size_t(y) * size.width();
            for (int x = 0; x < size.width(); ++x)
                line[x] = shaderNoise(screenUv(x, y, size));
        });
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, size.width(), size.height(), GL_RED, GL_FLOAT, pixels.data());
    }
    bindTexture(2, noise.id);
}

void PreviewPostGl::draw(GLuint program, Pass pass, const Target &target, GLuint source, GLuint auxiliary) const
{
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target.id, 0);
    glViewport(0, 0, target.size.width(), target.size.height());
    glUniform2f(glGetUniformLocation(program, "targetSize"), target.size.width(), target.size.height());
    glUniform1i(glGetUniformLocation(program, "pass"), int(pass));
    glUniform1i(glGetUniformLocation(program, "halfPrecision"), target.format == GL_RGBA16F);
    bindTexture(0, source);
    bindTexture(1, auxiliary);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

void PreviewPostGl::setStride(GLuint program, QSize size, float x, float y) const
{
    glUniform2f(glGetUniformLocation(program, "stride"), x / size.width(), y / size.height());
}

void PreviewPostGl::releaseFocusTargets()
{
    focusData_.release();
    for (auto &target : defocus_)
        target.release();
}

void PreviewPostGl::releaseGlareTargets()
{
    for (auto *target : {&bright_, &quarter_, &bloom_, &blur_, &flare_})
        target->release();
    bloomThreshold_.reset();
    flareReady_ = false;
}

GLuint PreviewPostGl::focus(GLuint source, QSize size, const FocusSettings &settings)
{
    const int maximum = settings.radius;
    if (!maximum) {
        releaseFocusTargets();
        return source;
    }
    if (maximum == 1)
        defocus_[1].release();

    focusData_.resize(size, GL_RG16F);
    glUniform2f(glGetUniformLocation(program_, "focusViewport"), settings.viewport.width(), settings.viewport.height());
    glUniform1f(glGetUniformLocation(program_, "focalDepth"), settings.depth);
    glUniform1f(glGetUniformLocation(program_, "maxDistance"), settings.distance);
    glUniform1f(glGetUniformLocation(program_, "maxBlur"), settings.blurAmount);
    draw(program_, Pass::Focus, focusData_, source);
    int next = 0;
    for (int radius = maximum; radius >= 1; radius /= 2) {
        auto &target = defocus_[next];
        target.resize(size);
        glUniform1f(glGetUniformLocation(program_, "radius"), radius);
        draw(program_, Pass::Defocus, target, source, focusData_.id);
        source = target.id;
        next = 1 - next;
    }
    return source;
}

void PreviewPostGl::reduceExposure(GLuint source, QSize stride, std::optional<QVector3D> previous, float threshold)
{
    glUseProgram(exposureProgram_);
    setStride(exposureProgram_, stride);
    glUniform1i(glGetUniformLocation(exposureProgram_, "hasPreviousAverage"), previous.has_value());
    const auto color = previous.value_or(QVector3D{});
    glUniform3f(glGetUniformLocation(exposureProgram_, "previousAverage"), color.x(), color.y(), color.z());
    glUniform1f(glGetUniformLocation(exposureProgram_, "threshold"), threshold);
    const auto drawLevels = [&](int first, int pastLast) {
        for (int level = first; level < pastLast; ++level) {
            const int side = 256 >> level;
            auto &target = reduction_[level];
            target.resize(QSize(side, side));
            draw(exposureProgram_, level == 0 ? Pass::Copy : Pass::Reduce, target, source);
            source = target.id;
        }
    };
    constexpr int firstComputeLevel = 4;
    const int finalLevel = int(reduction_.size()) - 1;
    drawLevels(0, firstComputeLevel);
    if (exposureReduceProgram_) {
        if (glGetError() != GL_NO_ERROR)
            throw Error("Could not draw the exposure reduction.");
        auto &tail = reduction_[finalLevel - 1];
        tail.resize({2, 2});
        glUseProgram(exposureReduceProgram_);
        setStride(exposureReduceProgram_, stride);
        bindTexture(0, source);
        glBindImageTexture(0, tail.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16F);
        glUseProgram(exposureProgram_);
        if (glGetError() == GL_NO_ERROR) {
            source = tail.id;
        } else {
            qDebug() << "Using framebuffer exposure reduction after a rejected compute pass.";
            glDeleteProgram(exposureReduceProgram_);
            exposureReduceProgram_ = 0;
            tail.release();
        }
    }
    if (!exposureReduceProgram_)
        drawLevels(firstComputeLevel, finalLevel);

    // The final pass stores the reduced color and the exposure terms in two texels.
    auto &average = reduction_.back();
    average.resize({2, 1}, GL_RGBA32F);
    draw(exposureProgram_, Pass::Reduce, average, source);
    glUseProgram(program_);
}

void PreviewPostGl::bloom(GLuint source, QSize viewport, float threshold)
{
    bright_.resize(downsampleSize(viewport, 2));
    quarter_.resize(downsampleSize(viewport, 4));
    const auto eighth = downsampleSize(viewport, 8);
    bloom_.resize(eighth);
    blur_.resize(eighth);
    glUniform1f(glGetUniformLocation(program_, "threshold"), threshold);
    setStride(program_, bright_.size);
    draw(program_, Pass::Threshold, bright_, source);
    setStride(program_, quarter_.size);
    draw(program_, Pass::Reduce, quarter_, bright_.id);
    setStride(program_, eighth, 1, 0);
    draw(program_, Pass::Blur, blur_, quarter_.id);
    setStride(program_, eighth, 0, 1);
    draw(program_, Pass::Blur, bloom_, blur_.id);
    constexpr float spread = 4;
    setStride(program_, eighth, spread, 0);
    draw(program_, Pass::Blur, blur_, bloom_.id);
    setStride(program_, eighth, 0, spread);
    draw(program_, Pass::Blur, bloom_, blur_.id);
}

bool PreviewPostGl::render(GLuint source, QImage &image, QSize viewport, PreviewPostProcess &post,
    const PostProcessSettings &settings, float focalDepth, const std::atomic_bool *cancel, qint64 exposureSteps)
{
    const QSize size = image.size();
    glUseProgram(program_);
    if (!framebuffer_)
        glGenFramebuffers(1, &framebuffer_);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
    glBindVertexArray(vertexArray_);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    bindNoise(size, viewport);
    if (source)
        source_ = source;
    const auto currentFocus = focusSettings(settings, focalDepth, viewport);
    const bool focusChanged = source || currentFocus != lastFocus_;
    if (focusChanged) {
        focused_ = focus(source_, size, currentFocus);
        lastFocus_ = currentFocus;
    }
    const bool sampleExposure = focusChanged || post.exposureNeedsSample(viewport);
    if (sampleExposure) {
        reduceExposure(focused_, post.exposureStride(viewport), post.exposureAverage(), settings.threshold);
        bindTexture(6, reduction_.back().id);
        bloomThreshold_.reset();
    }
    if (previewCancelled(cancel))
        return false;
    auto exposure = sampleExposure ? PostExposure{} : post.expose(viewport, settings, {}, exposureSteps);
    glUniform1i(glGetUniformLocation(program_, "useGpuExposure"), sampleExposure);
    const bool glare = settings.bloom > 0 || settings.lensFlare > 0;
    if (!glare) {
        releaseGlareTargets();
    } else if (settings.lensFlare <= 0 && flare_.id) {
        flare_.release();
        flareReady_ = false;
    }
    if (glare && (bright_.size != downsampleSize(viewport, 2) || bloomThreshold_ != exposure.threshold)) {
        bloom(focused_, viewport, exposure.threshold);
        if (!sampleExposure)
            bloomThreshold_ = exposure.threshold;
        flareReady_ = false;
    }
    if (settings.lensFlare > 0 && !flareReady_) {
        flare_.resize(bloom_.size);
        draw(program_, Pass::Flare, flare_, bloom_.id, flareMask_);
        flareReady_ = true;
    }
    if (previewCancelled(cancel))
        return false;

    const auto &mask = masks();
    glUniform1f(glGetUniformLocation(program_, "exposure"), exposure.scale);
    glUniform4f(glGetUniformLocation(program_, "amount"), settings.bloom, settings.lensFlare,
        mask.dirt.empty() ? 0 : settings.lensDirt, mask.vignette.empty() ? 0 : settings.vignette);
    if (!mask.dirt.empty())
        glUniform1i(glGetUniformLocation(program_, "dirtMip"), maskLevel(mask.dirt, viewport));
    if (!mask.vignette.empty())
        glUniform1i(glGetUniformLocation(program_, "vignetteMip"), maskLevel(mask.vignette, viewport));
    bindTexture(3, dirt_);
    bindTexture(4, vignette_);
    bindTexture(5, settings.lensFlare > 0 ? flare_.id : 0);
    const int packedBytes = sampleExposure && image.format() == QImage::Format_RGB32 &&
        size.width() >= exposureByteCount ? exposureByteCount : 0;
    glUniform1i(glGetUniformLocation(program_, "packedExposureBytes"), packedBytes);
    output_.resize(size, GL_RGBA8);
    glDisable(GL_DITHER);
    draw(program_, Pass::Compose, output_, focused_, glare ? bloom_.id : 0);
    if (!previewCancelled(cancel))
        readPreviewImage(image);
    glEnable(GL_DITHER);
    if (sampleExposure && !previewCancelled(cancel)) {
        const auto [red, green, blue, threshold] = readExposure(image, reduction_.back().id, packedBytes > 0);
        exposure = post.expose(viewport, settings, QVector3D(red, green, blue), exposureSteps);
        if (glare)
            bloomThreshold_ = threshold;
    }
    return exposure.adapting;
}

} // namespace materialize
