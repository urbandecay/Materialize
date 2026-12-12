// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "gl_runtime.h"
#include "preview_post.h"

#include <array>

namespace materialize {

// The caller owns the context and keeps it current during these calls.
class PreviewPostGl {
public:
    void initialize(bool groupExposure);
    void releaseFrameTargets();
    bool render(GLuint source, QImage &image, QSize viewport, PreviewPostProcess &post,
        const PostProcessSettings &settings, float focalDepth, const std::atomic_bool *cancel = nullptr,
        qint64 exposureSteps = 1);

private:
    struct Target {
        GLuint id = 0;
        QSize size;
        GLenum format = 0;
        void resize(QSize dimensions, GLenum internalFormat = GL_RGBA16F);
        void release();
    };

    enum class Pass { Copy, Reduce, Threshold, Blur, Flare, Focus, Defocus, Compose };

    void bindNoise(QSize size, QSize viewport);
    void draw(GLuint program, Pass pass, const Target &target, GLuint source, GLuint auxiliary = 0) const;
    void setStride(GLuint program, QSize size, float x = 1, float y = 1) const;
    void releaseFocusTargets();
    void releaseGlareTargets();
    GLuint focus(GLuint source, QSize size, const preview_post::FocusSettings &settings);
    void reduceExposure(GLuint source, QSize stride, std::optional<QVector3D> previous, float threshold);
    void bloom(GLuint source, QSize viewport, float threshold);

    GLuint program_ = 0;
    GLuint exposureProgram_ = 0;
    GLuint exposureReduceProgram_ = 0;
    GLuint framebuffer_ = 0;
    GLuint vertexArray_ = 0;
    GLuint dirt_ = 0, flareMask_ = 0, vignette_ = 0;
    GLuint source_ = 0, focused_ = 0;
    preview_post::FocusSettings lastFocus_;
    std::optional<float> bloomThreshold_;
    bool flareReady_ = false;
    QSize noiseViewport_;
    std::array<Target, 2> noise_;
    Target focusData_, output_;
    std::array<Target, 9> reduction_;
    std::array<Target, 2> defocus_;
    Target bright_, quarter_, bloom_, blur_, flare_;
};

} // namespace materialize
