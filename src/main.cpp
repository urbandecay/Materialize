// SPDX-License-Identifier: GPL-3.0-only
#include "gui_style.h"
#include "project.h"
#include "window.h"

#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTextStream>

#include <algorithm>
#include <memory>
#include <string_view>

using namespace materialize;

int main(int argc, char **argv)
{
    const auto endOfOptions = std::find_if(argv + 1, argv + argc, [](const char *argument) {
        return std::string_view(argument) == "--";
    });
    const bool headless = std::any_of(argv + 1, endOfOptions, [](const char *argument) {
        const std::string_view option(argument);
        return option == "--batch" || option.rfind("--batch=", 0) == 0 ||
            option == "--commands" || option.rfind("--commands=", 0) == 0 ||
            option == "--help" || option == "--help-all" || option == "-h" ||
            option == "--version" || option == "-v";
    });
    // Older builds injected this into their restart environment. Qt's GLX
    // backing store can invalidate the EGL preview and trigger 640px rendering.
    if (!headless && qEnvironmentVariableIsSet("MATERIALIZE_RESTART_DIR") &&
        qgetenv("QT_WIDGETS_RHI") == "1" && !qEnvironmentVariableIsSet("QT_WIDGETS_RHI_BACKEND"))
        qunsetenv("QT_WIDGETS_RHI");
    std::unique_ptr<QCoreApplication> app;
    if (headless)
        app = std::make_unique<QCoreApplication>(argc, argv);
    else
        app = std::make_unique<QApplication>(argc, argv);
    QCoreApplication::setOrganizationName("Materialize");
    QCoreApplication::setApplicationName("materialize");
    QCoreApplication::setApplicationVersion(MATERIALIZE_VERSION);

    QCommandLineParser parser;
    parser.setApplicationDescription("Native Linux port of Bounding Box Software’s Materialize.");
    parser.addHelpOption();
    parser.addVersionOption();
    parser.addPositionalArgument("file", "Open a diffuse image or a Materialize project in the desktop app.");
    const QCommandLineOption batch("batch", "Generate all available maps from a diffuse image.", "image");
    const QCommandLineOption commands("commands", "Run a Materialize XML command list.", "xml");
    const QCommandLineOption output("output", "Export populated maps using this path as the filename prefix.", "prefix");
    const QCommandLineOption format("format", "Image format for bulk export and MTZ texture files.", "extension");
    const QCommandLineOption save("save-project", "Save the resulting material as a .matproj or .mtz project.", "path");
    const QCommandLineOption directX("directx", "Use the DirectX normal map convention for batch generation.");
    parser.addOptions({batch, commands, output, format, save, directX});
    parser.process(*app);

    try {
        const bool batchMode = parser.isSet(batch);
        const bool commandMode = parser.isSet(commands);
        const auto positional = parser.positionalArguments();
        if (batchMode || commandMode) {
            if (batchMode == commandMode || !positional.isEmpty())
                throw Error("Use either --batch or --commands with one input file.");
            if (batchMode && !parser.isSet(output) && !parser.isSet(save))
                throw Error("Batch generation requires --output or --save-project.");
            Material material;
            CommandState commandState;
            if (batchMode) {
                material.directX = parser.isSet(directX);
                material[Map::Source] = readImage(parser.value(batch));
                material = generateMissing(std::move(material));
            } else {
                if (parser.isSet(directX))
                    throw Error("Set normal map convention in the XML list when using --commands.");
                const QString path = parser.value(commands);
                QFile file(path);
                if (!file.open(QIODevice::ReadOnly))
                    throw Error(QStringLiteral("%1 — %2").arg(path, file.errorString()));
                runCommands(material, file.readAll(), QFileInfo(path).absolutePath(), &commandState);
            }
            const QString outputFormat = parser.isSet(format) ? parser.value(format) : commandState.format;
            if (parser.isSet(output)) {
                const QString stem = parser.value(output);
                if (!QFileInfo(stem).absoluteDir().exists() && !QDir().mkpath(QFileInfo(stem).absolutePath()))
                    throw Error("Could not create the export directory.");
                exportMaps(material, stem, outputFormat);
                QTextStream(stdout) << "Exported " << exportPaths(material, stem, outputFormat).size() << " maps.\n";
            }
            if (parser.isSet(save))
                writeProject(material, parser.value(save), outputFormat);
            return 0;
        }

        if (positional.size() > 1 || parser.isSet(output) || parser.isSet(format) || parser.isSet(save) || parser.isSet(directX))
            throw Error("Open one image or project, or use --batch / --commands.");
        QApplication::setApplicationDisplayName("Materialize");
        QApplication::setDesktopFileName("materialize-native");
        installGuiStyle();
        QPalette palette;
        palette.setColor(QPalette::Window, QColor("#414141"));
        palette.setColor(QPalette::WindowText, QColor("#ededed"));
        palette.setColor(QPalette::Base, QColor("#454545"));
        palette.setColor(QPalette::AlternateBase, QColor("#383838"));
        palette.setColor(QPalette::Text, QColor("#ededed"));
        palette.setColor(QPalette::Button, QColor("#515151"));
        palette.setColor(QPalette::ButtonText, QColor("#ededed"));
        palette.setColor(QPalette::ToolTipBase, QColor("#343434"));
        palette.setColor(QPalette::ToolTipText, QColor("#f3f3f3"));
        palette.setColor(QPalette::Highlight, QColor("#737373"));
        palette.setColor(QPalette::HighlightedText, Qt::white);
        QApplication::setPalette(palette);
        const auto restartDir = qEnvironmentVariable("MATERIALIZE_RESTART_DIR");
        qunsetenv("MATERIALIZE_RESTART_DIR");
        Window window;
        if (!restartDir.isEmpty()) {
            const QDir session(restartDir);
            try {
                window.restoreSession(session);
                window.show();
                QFile ready(session.filePath("ready"));
                if (!ready.open(QIODevice::WriteOnly | QIODevice::NewOnly))
                    throw Error("The restart session expired.");
            } catch (...) {
                QFile failed(session.filePath("failed"));
                failed.open(QIODevice::WriteOnly | QIODevice::NewOnly);
                throw;
            }
            return app->exec();
        }
        if (positional.isEmpty())
            window.playWelcome();
        window.show();
        if (!positional.isEmpty())
            window.openPath(positional.first());
        return app->exec();
    } catch (const std::exception &error) {
        QTextStream(stderr) << error.what() << '\n';
        return 1;
    }
}
