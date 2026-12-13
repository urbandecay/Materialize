// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "material.h"

#include <functional>
#include <optional>

namespace materialize {

enum class ProjectFormat { Unknown, LegacyMtz, NativeMatproj };

struct ImagePreview {
    QImage image;
    QSize originalSize;
};

using QuickSavePaths = std::array<QString, index(Map::Count)>;

struct CommandState {
    QString format = "png";
    QuickSavePaths quickSavePaths;
    std::optional<bool> postProcessEnabled;
    std::optional<bool> normalMapDirectX;
    QString defaultFormat;
    bool setsPropertyChannels = false;
    bool editedMaps = false;
};

using CommandMapOpened = std::function<void(const Material &, Map, const CommandState &)>;

QStringList textureFileExtensions();
QString resolveExistingPath(const QString &path);
QString resolveSavePath(const QString &path);
QString textureExportPath(const QString &path, const QString &extension);
QImage readImage(const QString &path);
QImage readImageBytes(QByteArray bytes, const QString &format);
// Cancellation can be checked by multiple rows in parallel and stays set once requested.
ImagePreview readImagePreview(const QString &path, int maximumSize, const std::function<bool()> &canceled = {});
QImage imageWithoutColorProfile(QImage image);
void writeImage(const QImage &image, const QString &path);
ProjectFormat detectProjectFormat(const QString &path);
Material readProject(const QString &path, bool legacyDirectX = true, QStringList *unreadableMaps = nullptr);
void writeProject(const Material &material, const QString &path, const QString &legacyFormat = "png",
    ProjectFormat format = ProjectFormat::Unknown);
QStringList projectPaths(const Material &material, const QString &path, const QString &legacyFormat);
QStringList exportPaths(const Material &material, const QString &stem, const QString &extension, bool includeCone = false);
void exportMaps(const Material &material, const QString &stem, const QString &extension, bool includeCone = false);
void runCommands(Material &material, const QByteArray &xml, const QString &directory, CommandState *state = nullptr,
    const CommandMapOpened &mapOpened = {});
void runClipboardCommands(Material &material, const QString &xml, const QString &directory, CommandState &state,
    const CommandMapOpened &mapOpened = {});

} // namespace materialize
