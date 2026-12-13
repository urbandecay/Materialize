// SPDX-License-Identifier: GPL-3.0-only
// GLX and the EGL renderer cannot reliably coexist in one process on some
// NVIDIA drivers. This helper owns no preview data and sleeps between requests.
#include <GL/glx.h>
#include <cstring>
#include <poll.h>
#include <unistd.h>

int main()
{
    Display *display = XOpenDisplay(nullptr);
    if (!display)
        return 1;
    const int screen = DefaultScreen(display);
    const char *extensions = glXQueryExtensionsString(display, screen);
    if (!extensions || !std::strstr(extensions, "GLX_SGI_video_sync"))
        return 1;
    const auto sync = reinterpret_cast<PFNGLXWAITVIDEOSYNCSGIPROC>(
        glXGetProcAddress(reinterpret_cast<const GLubyte *>("glXWaitVideoSyncSGI")));
    int attributes[] = {GLX_RGBA, None};
    XVisualInfo *visual = glXChooseVisual(display, screen, attributes);
    if (!sync || !visual)
        return 1;
    const auto context = glXCreateContext(display, visual, nullptr, True);
    if (!context || !glXIsDirect(display, context))
        return 1;
    const auto root = RootWindow(display, screen);
    XSetWindowAttributes settings{};
    settings.colormap = XCreateColormap(display, root, visual->visual, AllocNone);
    const auto window = XCreateWindow(display, root, 0, 0, 1, 1, 0, visual->depth, InputOutput,
        visual->visual, CWColormap | CWBorderPixel, &settings);
    XFree(visual);
    if (!glXMakeCurrent(display, window, context))
        return 1;

    // Sleep until motion starts, then follow retraces independently of the
    // GUI event loop. EOF also stops the helper if the editor exits.
    unsigned counter = 0;
    bool running = false;
    pollfd input{STDIN_FILENO, POLLIN, 0};
    for (;;) {
        const int result = poll(&input, 1, running ? 0 : -1);
        if (result < 0)
            break;
        if (result) {
            char command;
            if (read(STDIN_FILENO, &command, 1) != 1)
                break;
            running = command == '1';
            continue;
        }
        if (sync(1, 0, &counter) != 0 || write(STDOUT_FILENO, "v", 1) != 1)
            break;
    }
    glXMakeCurrent(display, None, nullptr);
    glXDestroyContext(display, context);
    XDestroyWindow(display, window);
    XFreeColormap(display, settings.colormap);
    XCloseDisplay(display);
}
