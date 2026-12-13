// SPDX-License-Identifier: GPL-3.0-only
#include "cone.h"
#include "gl_runtime.h"
#include "preview.h"
#include "project.h"
#include <QApplication>
#include <QDebug>
#include <QTemporaryDir>
#include <QThread>
#include <cmath>
#include "window.h"
#include "gui_style.h"
#include <QComboBox>
#include <QPushButton>
#include <QDoubleSpinBox>

using namespace materialize;

// Instrument the test executable only. Measure scene draw and resolve,
// excluding the final CPU readback. The harness renders on one thread.
static thread_local GLuint query;
static thread_local double drawMs;
extern "C" void __real_glClearBufferfv(GLenum, GLint, const GLfloat *);
extern "C" void __real_glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
extern "C" void __wrap_glClearBufferfv(GLenum buffer, GLint index, const GLfloat *value)
{
    __real_glClearBufferfv(buffer, index, value);
    if (!query && buffer == GL_COLOR) {
        glGenQueries(1, &query);
        glBeginQuery(GL_TIME_ELAPSED, query);
    }
}
extern "C" void __wrap_glReadPixels(GLint x, GLint y, GLsizei w, GLsizei h, GLenum format, GLenum type, void *data)
{
    if (query) glEndQuery(GL_TIME_ELAPSED);
    __real_glReadPixels(x, y, w, h, format, type, data);
    if (query) {
        GLuint64 ns;
        glGetQueryObjectui64v(query, GL_QUERY_RESULT, &ns);
        drawMs = ns / 1e6;
        glDeleteQueries(1, &query);
        query = 0;
    }
}

static void check(bool ok, const char *message)
{
    if (!ok) qFatal("%s", message);
}

static QImage pattern(int kind)
{
    QImage image(256, 256, QImage::Format_Grayscale8);
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {
            const int u = (x + (y / 32 % 2) * 32) % 64;
            int h = 0;
            switch (kind) {
            case 0: h = u < 4 || y % 32 < 4 ? 15 : 210; break;
            case 1: h = 125 + 50 * sin(0.147262*x + sin(0.098175*y)) + 55 * cos(0.19635*y + sin(0.24544*x)); break;
            case 2: h = (x + int(15*sin(0.098175*y))) % 16 == 0 ? 10 : 205; break;
            case 3: h = x % 32 < 2 ? 255 : 0; break;
            case 4: h = 127 + 120 * sin(0.02454369*x) * cos(0.02454369*y); break;
            }
            image.scanLine(y)[x] = h;
        }
    }
    return image;
}

static void checkCones(const QString &stem)
{
    QImage h(17, 11, QImage::Format_Grayscale16);
    h.fill(Qt::black);
    h.setPixelColor(0, 0, Qt::white);
    for (auto mode : {Relief::Relaxed, Relief::Robust}) {
        auto c = generateCone(h, mode);
        check(!c.image.isNull(), qPrintable(c.error));
        auto at = [&](int x) { return reinterpret_cast<const quint16 *>(c.image.constScanLine(0))[x]; };
        check(at(1) == at(16) && std::abs(at(16) - 65535 / 17) <= 1, "periodic seam");
        check(generateCone(h.copy(), mode).cached, "content cache miss");
        Material m;
        m[Map::Height] = h;
        m.preview.relief = mode;
        exportMaps(m, stem, "png", true);
        auto paths = conePaths(stem, mode);
        const auto png = QImage(paths.first());
        check(png.format() == QImage::Format_Grayscale16 && png == c.image, "lossy cone");
        check(QFileInfo(paths.last()).size() > 100, "metadata missing");
        auto changed = h.copy();
        changed.setPixelColor(3, 3, Qt::white);
        check(generateCone(changed, mode).key != c.key, "edit invalidation");
        check(generateCone(h.scaled(19, 11), mode).key != c.key, "size invalidation");
    }
    const auto a = generateCone(h, Relief::Relaxed), b = generateCone(h, Relief::Robust);
    check(a.key != b.key && a.image != b.image, "cone variants");
    std::atomic_bool cancel = true;
    check(generateCone(pattern(2), Relief::Robust, &cancel).image.isNull(), "cancel");
}

static void depthTest()
{
    using namespace preview_geometry;
    PreviewGl gl;
    PreviewEnvironment env;
    env.load("Buildings");
    PreviewSettings s;
    s.parallax = 0;
    s.strength = 0.8f;
    Material m;
    m[Map::Height] = pattern(0);
    const auto rotation = Rotation::fromAngles(0, 0);
    const auto pose = modelPose(View::Sphere, rotation, 1);
    const QImage empty;
    const std::shared_ptr<const PreviewField> field;
    PreviewScene scene{{320, 240}, View::Sphere, Camera{{0, 0, -16}}, pose, pose, rotation,
        lightPosition({}), {1, 1, 1}, s, m, env, empty, empty, field, EdgeLevels(), OcclusionLevels(),
        DiffuseLevels(), PropertyLevels(), {}, 1, false};
    auto render = [&](Relief mode) {
        s.relief = mode;
        Raster raster;
        std::vector<QVector3D> pixels;
        check(gl.render(scene, raster, pixels), "HDR render");
        return raster;
    };
    auto base = render(Relief::Off), pom = render(Relief::Pom), shell = render(Relief::Shell);
    int added = 0, nearer = 0, behind = 0;
    for (size_t i = 0; i < base.fragments.size(); ++i) {
        const auto &a = base.fragments[i], &b = shell.fragments[i];
        check(a.reciprocalDepth == pom.fragments[i].reciprocalDepth, "POM changed mesh depth");
        check(std::isfinite(b.reciprocalDepth), "invalid shell depth");
        if (b.light || a.light) continue;
        if (a.reciprocalDepth <= 0 && b.reciprocalDepth > 0) ++added;
        if (a.reciprocalDepth > 0 && b.reciprocalDepth > a.reciprocalDepth) ++nearer;
        if (a.reciprocalDepth > 0 && b.reciprocalDepth + 0.0001f < a.reciprocalDepth) ++behind;
    }
    qInfo() << "shell additional pixels, nearer, behind" << added << nearer << behind;
    check(added > 50 && nearer > 1000 && behind < 100, "shell coverage or depth");
}

static void events(int ms)
{
    QElapsedTimer timer;
    timer.start();
    while (timer.elapsed() < ms) {
        qApp->processEvents();
        QThread::msleep(5);
    }
}

static void widgetTest(const QString &output)
{
    Preview p;
    Material material;
    PreviewSettings s;
    s.strength = 0.5f;
    s.relief = Relief::Relaxed;
    p.setSettings(s);
    material[Map::Height] = pattern(4).scaled(1024, 1024);
    p.setMaterial(material);
    events(205);
    for (int i = 0; i < 4; ++i) {
        material[Map::Height] = pattern(i).scaled(217+i, 121);
        p.setMaterial(material);
        events(25);
    }
    s.relief = Relief::Robust;
    p.setSettings(s);
    for (int i = 0; i < 400 && !p.reliefStatus().startsWith("Cone ready"); ++i) events(25);
    check(p.reliefStatus().startsWith("Cone ready"), "supersession timed out");
    check(generateCone(material[Map::Height], s.relief).cached, "superseded cone");
    const auto status = p.reliefStatus();
    s.intensity = 0.2f;
    s.strength = 0.3f;
    p.setSettings(s);
    p.resetView();
    check(p.reliefStatus() == status, "unnecessary regeneration");
    Window window;
    window.resize(1100, 800);
    window.show();
    for (auto button : window.findChildren<QPushButton *>())
        if (button->text().contains("Show Full")) button->click();
    events(100);
    QComboBox *algorithm = nullptr;
    for (auto combo : window.findChildren<QComboBox *>())
        if (combo->accessibleName() == "Parallax Algorithm") algorithm = combo;
    check(algorithm && algorithm->count() == 9 && algorithm->isVisible(), "algorithm selector");
    for (auto input : window.findChildren<QDoubleSpinBox *>()) {
        if (input->accessibleName() == "Parallax (0–1)") input->setValue(0.3);
        if (input->accessibleName() == "Displacement") check(input->value() == 0.5, "displacement widget");
    }
    check(algorithm->currentIndex() == int(Relief::Pom), "automatic POM");
    for (int i = 0; i < 9; ++i) algorithm->setCurrentIndex(i);
    events(250);
    if (!output.isEmpty()) window.grab().save(output+"/panel.png");
    qInfo() << "worker supersession and Qt selector passed";
}

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    installGuiStyle();
    if (qEnvironmentVariableIsSet("RELIEF_WIDGET_TEST")) {
        depthTest();
        widgetTest(argc > 2 ? argv[2] : "");
        return 0;
    }
    QTemporaryDir dir;
    check(dir.isValid(), "temp directory");
    const auto stem = dir.filePath("test");
    checkCones(stem);
    PreviewRenderer renderer;
    PreviewRequest r = {.viewport = {360, 270}, .view = View::Plane,
        .edgeLevels = EdgeLevels(), .occlusionLevels = OcclusionLevels(),
        .diffuseLevels = DiffuseLevels(), .propertyLevels = PropertyLevels()};
    r.material = readProject("Tests/fuckeduptiles.mtz");
    r.settings = r.material.preview;
    r.postProcess.enabled = false;
    r.motion.model = {0.6f, 0.2f};
    auto render = [&] {
        ++r.sceneRevision;
        auto f = renderer.render(r);
        check(f.renderer.contains("OpenGL") && !f.image.isNull(), "OpenGL required");
        return f.image;
    };
    auto &s = r.settings;
    check(s.relief == Relief::Off && s.strength == 0 && s.parallax == 0.5f, "legacy settings");
    const auto baseline = render();
    {
        qputenv("MATERIALIZE_RENDERER", "software");
        PreviewRenderer cpu;
        auto before = cpu.render(r);
        s.relief = Relief::Pom;
        s.strength = 0.5f;
        ++r.sceneRevision;
        check(!before.image.isNull() && before.renderer == "Software (CPU)" &&
            cpu.render(r).image == before.image, "CPU fallback");
        s = r.material.preview;
        qputenv("MATERIALIZE_RENDERER", "opengl");
    }
    if (argc > 1) check(QImage(argv[1]).convertToFormat(baseline.format()) == baseline, "baseline");
    s.relief = Relief::Shell;
    check(render() == baseline, "zero strength");
    s.strength = 0.6f;
    s.relief = Relief::Off;
    check(render() == baseline, "Off");
    s.relief = Relief::Pom;
    const auto combined = render();
    check(combined != baseline, "both controls");
    s.parallax = 0;
    check(combined != render(), "displacement");
    r.material[Map::Height] = pattern(0);
    r.material[Map::Source] = pattern(1);
    r.material[Map::Normal] = r.material[Map::Normal].scaled(256, 256);
    ++r.materialRevision;
    s.samples = 24;
    s.refinement = 6;
    s.adaptive = 0;
    for (auto suffix : {".mtz", ".matproj"}) {
        for (int i = 0; i <= 8; ++i) {
            s.relief = Relief(i);
            r.material.preview = s;
            writeProject(r.material, stem+suffix);
            check(readProject(stem+suffix).preview == s, "round trip");
        }
    }
    auto generated = generateMissing(r.material);
    generated.preview.relief = Relief::Robust;
    exportMaps(generated, stem+"maps", "png", true);
    for (auto path : exportPaths(generated, stem+"maps", "png"))
        check(!readImage(path).isNull(), "standard export");
    qInfo() << "persistence, exports, cache, seam, cancellation and baseline checks passed";
    std::array<double,9> times{}, draws{};
    const int repeats = 3;
    r.motion.cameraOffset = {2, -0.5f, -4};
    s.tilingX = s.tilingY = 2;
    for (int k = 0; k < 5; ++k) {
        r.material[Map::Height] = pattern(k);
        r.material[Map::Source] = pattern(k);
        r.material = process(r.material, Tool::Normal, parameters(Tool::Normal));
        check(!r.material[Map::Normal].isNull(), "normal generation");
        ++r.materialRevision;
        for (int angle = 0; angle < 2; ++angle) {
            r.motion.model = {angle ? 1.25f : 0.0f, 0};
            for (int i = 0; i <= 8; ++i) {
                s.relief = Relief(i);
                if (needsCone(s.relief)) {
                    auto c = generateCone(r.material[Map::Height], s.relief);
                    check(!c.image.isNull(), "cone");
                    if (angle) check(c.cached, "camera changed cone");
                    else qInfo() << "preprocess" << k << i << c.milliseconds << c.image.sizeInBytes();
                    r.cone = c.image;
                }
                const auto warm = render();
                if (argc > 2) warm.save(QString("%1/%2-%3-%4.png").arg(argv[2]).arg(k).arg(angle).arg(i));
                for (int n = 0; n < repeats; ++n) {
                    QElapsedTimer timer;
                    timer.start();
                    const auto result = render();
                    times[i] += timer.nsecsElapsed()/1e6;
                    draws[i] += drawMs;
                    check(result == warm, "static instability");
                }
            }
        }
    }
    for (int i = 0; i <= 8; ++i)
        qInfo() << reliefIds[i] << "GL ms, wall ms, fps" << draws[i]/30 << times[i]/30 << 30000/times[i];
    r.material[Map::Height] = pattern(1);
    r.material[Map::Source] = pattern(1);
    r.material = process(r.material, Tool::Normal, parameters(Tool::Normal));
    ++r.materialRevision;
    r.motion.model = {0.6f, 0.2f};
    for (auto shape : {View::Plane, View::Cube, View::Sphere, View::Cylinder}) {
        r.view = shape;
        std::vector<QImage> images;
        for (int i = 0; i <= 8; ++i) {
            s.relief = Relief(i);
            if (needsCone(s.relief)) r.cone = generateCone(r.material[Map::Height], s.relief).image;
            auto image = render();
            check(std::find(images.begin(),images.end(),image)==images.end(), "duplicate mode");
            if (argc > 2) image.save(QString("%1/shape%2-%3.png").arg(argv[2]).arg(int(shape)).arg(i));
            images.push_back(image);
        }
    }
    qInfo() << "four shapes, distinct modes passed";
    s.relief = Relief::Pom;
    s.adaptive = 1;
    r.postProcess.enabled = true;
    r.moving = true;
    const auto still = render();
    r.motion.model += QVector2D(0.05f, 0.02f);
    check(render() != still, "moving adaptive HDR frame");
    depthTest();
    widgetTest(argc > 2 ? argv[2] : "");
}
