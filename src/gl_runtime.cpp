// SPDX-License-Identifier: GPL-3.0-only
#include "gl_runtime.h"
#include "material.h"

#include <QFile>
#include <QLibrary>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace materialize {
namespace {

enum : int {
    None = 0x3038, Extensions = 0x3055, OpenGlApi = 0x30a2, PlatformDevice = 0x313f, PlatformSurfaceless = 0x31dd,
    DeviceAttribute = 0x322c,
    ContextMajor = 0x3098, ContextMinor = 0x30fb, ContextProfile = 0x30fd, CoreProfile = 1,
    SurfaceType = 0x3033, PbufferBit = 1, RenderableType = 0x3040, OpenGlBit = 8,
    RedSize = 0x3024, GreenSize = 0x3023, BlueSize = 0x3022, Width = 0x3057, Height = 0x3056
};

QByteArray shaderSource(const char *name)
{
    QFile file(QStringLiteral(":/materialize/shaders/") + QString::fromLatin1(name));
    if (!file.open(QIODevice::ReadOnly))
        throw Error(QStringLiteral("Could not read shader %1").arg(QString::fromLatin1(name)));
    return file.readAll();
}

template<typename T>
T load(QLibrary &library, const char *name)
{
    return reinterpret_cast<T>(library.resolve(name));
}

} // namespace

bool EglContext::open(bool allowSoftware)
{
    using Config = void *;
    using Device = void *;
    using GetProc = void (*)();

    // Resolve on the creating thread. A retained context can outlive that thread.
    QLibrary egl(QStringLiteral("EGL"), 1);
    egl.setLoadHints(QLibrary::PreventUnloadHint);
    if (!egl.load())
        return false;
    const auto getProc = load<GetProc (*)(const char *)>(egl, "eglGetProcAddress");
    const auto getDisplay = load<Display (*)(void *)>(egl, "eglGetDisplay");
    const auto initialize = load<Bool (*)(Display, int *, int *)>(egl, "eglInitialize");
    bindApi_ = load<Bool (*)(unsigned)>(egl, "eglBindAPI");
    const auto choose = load<Bool (*)(Display, const int *, Config *, int, int *)>(egl, "eglChooseConfig");
    const auto create = load<Context (*)(Display, Config, Context, const int *)>(egl, "eglCreateContext");
    const auto createPbuffer = load<Surface (*)(Display, Config, const int *)>(egl, "eglCreatePbufferSurface");
    makeCurrent_ = load<Bool (*)(Display, Surface, Surface, Context)>(egl, "eglMakeCurrent");
    currentContext_ = load<Context (*)()>(egl, "eglGetCurrentContext");
    destroyContext_ = load<Bool (*)(Display, Context)>(egl, "eglDestroyContext");
    destroySurface_ = load<Bool (*)(Display, Surface)>(egl, "eglDestroySurface");
    terminate_ = load<Bool (*)(Display)>(egl, "eglTerminate");
    if (!getProc || !getDisplay || !initialize || !bindApi_ || !choose || !create || !createPbuffer ||
        !makeCurrent_ || !currentContext_ || !destroyContext_ || !destroySurface_ || !terminate_)
        return false;

    const auto getPlatform = load<Display (*)(unsigned, void *, const std::intptr_t *)>(egl, "eglGetPlatformDisplay");
    const auto getPlatformExt = reinterpret_cast<Display (*)(unsigned, void *, const int *)>(
        getProc("eglGetPlatformDisplayEXT"));
    const auto queryString = load<const char *(*)(Display, int)>(egl, "eglQueryString");
    const auto extensions = QByteArray(queryString ? queryString(nullptr, Extensions) : nullptr).split(' ');
    const auto queryDisplayAttrib = reinterpret_cast<Bool (*)(Display, int, std::intptr_t *)>(
        getProc("eglQueryDisplayAttribEXT"));
    const auto queryDeviceString = reinterpret_cast<const char *(*)(Device, int)>(getProc("eglQueryDeviceStringEXT"));
    const bool canQueryDevice = queryDisplayAttrib && queryDeviceString && extensions.contains("EGL_EXT_device_query");
    const auto isSoftwareDevice = [&](Device device) {
        return queryDeviceString && QByteArray(queryDeviceString(device, Extensions)).split(' ')
            .contains("EGL_MESA_device_software");
    };
    const auto platformDisplay = [&](unsigned platform, void *device) -> Display {
        if (getPlatform) {
            if (const auto display = getPlatform(platform, device, nullptr))
                return display;
        }
        return getPlatformExt ? getPlatformExt(platform, device, nullptr) : nullptr;
    };
    std::vector<Display> softwareDisplays;
    const auto tryDisplay = [&](Display display, bool acceptSoftware = false) {
        if (!acquireDisplay(display, initialize))
            return false;
        display_ = display;
        const auto deferSoftware = [&] {
            if (allowSoftware)
                softwareDisplays.push_back(display);
            close();
            return false;
        };
        std::intptr_t device = 0;
        const bool softwareDevice = canQueryDevice && queryDisplayAttrib(display_, DeviceAttribute, &device) &&
            device && isSoftwareDevice(reinterpret_cast<Device>(device));
        // Mesa can identify a CPU device without creating its OpenGL context.
        if (softwareDevice && !acceptSoftware)
            return deferSoftware();
        if (!bindApi_(OpenGlApi)) {
            close();
            return false;
        }
        constexpr int configAttributes[] = {
            SurfaceType, PbufferBit, RenderableType, OpenGlBit, RedSize, 8, GreenSize, 8, BlueSize, 8, None
        };
        constexpr int contextAttributes[] = {ContextMajor, 4, ContextMinor, 3, ContextProfile, CoreProfile, None};
        Config config = nullptr;
        int count = 0;
        if (choose(display_, configAttributes, &config, 1, &count) && count > 0)
            context_ = create(display_, config, nullptr, contextAttributes);
        bool current = activate();
        if (context_ && !current) {
            constexpr int surfaceAttributes[] = {Width, 1, Height, 1, None};
            surface_ = createPbuffer(display_, config, surfaceAttributes);
            current = surface_ && activate();
        }
        // The viewport and compute passes use their own OpenGL targets.
        if (!current && queryString && QByteArray(queryString(display_, Extensions)).split(' ')
                .contains("EGL_KHR_no_config_context")) {
            if (surface_)
                destroySurface_(display_, surface_);
            if (context_)
                destroyContext_(display_, context_);
            surface_ = nullptr;
            context_ = create(display_, nullptr, nullptr, contextAttributes);
            current = activate();
        }
        if (current) {
            const auto *description = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
            renderer_ = QString::fromLatin1(description);
            const auto name = renderer_.toLower();
            software_ = softwareDevice || name.contains("llvmpipe") || name.contains("softpipe") ||
                name.contains("swrast") || name.contains("software");
            if (!renderer_.isEmpty()) {
                if (!software_ || acceptSoftware)
                    return true;
                return deferSoftware();
            }
        }
        close();
        return false;
    };

    const auto surfaceless = platformDisplay(PlatformSurfaceless, nullptr);
    if (tryDisplay(surfaceless))
        return true;
    const auto defaultDisplay = getDisplay(nullptr);
    if (defaultDisplay != surfaceless && tryDisplay(defaultDisplay))
        return true;

    // Device-backed EGL displays can create the same OpenGL context without X11 or Wayland.
    const auto tryDevices = [&] {
        if (!extensions.contains("EGL_EXT_platform_device"))
            return false;
        const auto queryDevices = reinterpret_cast<Bool (*)(int, Device *, int *)>(getProc("eglQueryDevicesEXT"));
        int count = 0;
        if (!queryDevices || !queryDevices(0, nullptr, &count) || count <= 0)
            return false;
        std::vector<Device> devices(count);
        if (!queryDevices(count, devices.data(), &count))
            return false;
        for (int i = 0; i < count && i < int(devices.size()); ++i) {
            const auto device = devices[i];
            if (!allowSoftware && isSoftwareDevice(device))
                continue;
            const auto display = platformDisplay(PlatformDevice, device);
            if (display != surfaceless && display != defaultDisplay && tryDisplay(display))
                return true;
        }
        return false;
    };
    if (tryDevices())
        return true;
    for (const auto display : softwareDisplays) {
        if (tryDisplay(display, true))
            return true;
    }
    return false;
}

EglContext::~EglContext() { close(); }

bool EglContext::activate() const
{
    return context_ && bindApi_(OpenGlApi) && makeCurrent_(display_, surface_, surface_, context_) != 0;
}

bool EglContext::isCurrent() const
{
    return context_ && currentContext_() == context_;
}

void EglContext::release() const
{
    if (isCurrent())
        makeCurrent_(display_, nullptr, nullptr, nullptr);
}

struct EglContext::ActiveDisplays {
    std::mutex mutex;
    std::unordered_map<Display, std::size_t> users;
};

bool EglContext::acquireDisplay(Display display, Bool (*initialize)(Display, int *, int *))
{
    if (!display)
        return false;
    static const auto displays = std::make_shared<ActiveDisplays>();
    const std::scoped_lock lock(displays->mutex);
    auto [entry, firstUser] = displays->users.try_emplace(display, 0);
    if (firstUser && !initialize(display, nullptr, nullptr)) {
        displays->users.erase(entry);
        return false;
    }
    ++entry->second;
    activeDisplays_ = displays;
    return true;
}

void EglContext::close()
{
    if (!display_)
        return;
    release();
    if (surface_)
        destroySurface_(display_, surface_);
    if (context_)
        destroyContext_(display_, context_);
    // EGL termination invalidates every context on the display.
    {
        const std::scoped_lock lock(activeDisplays_->mutex);
        auto &users = activeDisplays_->users;
        const auto entry = users.find(display_);
        if (--entry->second == 0) {
            terminate_(display_);
            users.erase(entry);
        }
    }
    activeDisplays_.reset();
    surface_ = nullptr;
    context_ = nullptr;
    display_ = nullptr;
}

GLuint compileProgram(std::initializer_list<ShaderStage> stages)
{
    const GLuint program = glCreateProgram();
    for (const auto &stage : stages) {
        QByteArray source("#version 430 core\n");
        if (stage.preamble)
            source.append(stage.preamble).append('\n');
        if (stage.common)
            source += shaderSource("common.glsl") + '\n';
        if (stage.library)
            source += shaderSource(stage.library) + '\n';
        source += shaderSource(stage.file);
        const auto *code = source.constData();
        const GLuint shader = glCreateShader(stage.kind);
        glShaderSource(shader, 1, &code, nullptr);
        glCompileShader(shader);
        GLint valid = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &valid);
        if (!valid) {
            GLint length = 0;
            glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
            QByteArray log(length, '\0');
            glGetShaderInfoLog(shader, length, nullptr, log.data());
            glDeleteShader(shader);
            glDeleteProgram(program);
            throw Error(QStringLiteral("%1\n%2").arg(QString::fromLatin1(stage.file), QString::fromUtf8(log)));
        }
        glAttachShader(program, shader);
        glDeleteShader(shader);
    }

    glLinkProgram(program);
    GLint valid = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &valid);
    if (!valid) {
        GLint length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
        QByteArray log(length, '\0');
        glGetProgramInfoLog(program, length, nullptr, log.data());
        glDeleteProgram(program);
        throw Error(QString::fromUtf8(log));
    }
    return program;
}

} // namespace materialize
