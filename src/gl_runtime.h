// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QString>

#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>

#include <initializer_list>
#include <memory>

namespace materialize {

// EGL is loaded at runtime so missing graphics drivers leave the CPU paths usable.
class EglContext {
public:
    EglContext() = default;
    EglContext(const EglContext &) = delete;
    EglContext &operator=(const EglContext &) = delete;
    ~EglContext();
    bool open(bool allowSoftware);
    bool activate() const;
    bool isCurrent() const;
    void release() const;
    QString renderer() const { return renderer_; }
    bool isSoftware() const { return software_; }

private:
    using Display = void *;
    using Context = void *;
    using Surface = void *;
    using Bool = unsigned;

    struct ActiveDisplays;
    bool acquireDisplay(Display display, Bool (*initialize)(Display, int *, int *));

    void close();

    Display display_ = nullptr;
    Context context_ = nullptr;
    Surface surface_ = nullptr;
    Bool (*bindApi_)(unsigned) = nullptr;
    Bool (*makeCurrent_)(Display, Surface, Surface, Context) = nullptr;
    Context (*currentContext_)() = nullptr;
    Bool (*destroyContext_)(Display, Context) = nullptr;
    Bool (*destroySurface_)(Display, Surface) = nullptr;
    Bool (*terminate_)(Display) = nullptr;
    std::shared_ptr<ActiveDisplays> activeDisplays_;
    QString renderer_;
    bool software_ = false;
};

struct ShaderStage {
    GLenum kind;
    const char *file;
    bool common = false;
    const char *library = nullptr;
    const char *preamble = nullptr;
};

GLuint compileProgram(std::initializer_list<ShaderStage> stages);

} // namespace materialize
