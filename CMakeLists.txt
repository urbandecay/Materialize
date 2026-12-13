cmake_minimum_required(VERSION 3.21)
project(MaterializeNative VERSION 0.1.0 LANGUAGES CXX)

find_package(Qt6 6.4 REQUIRED COMPONENTS Widgets Concurrent Xml)
find_package(OpenGL REQUIRED)
find_package(TIFF QUIET)

set(CMAKE_AUTORCC ON)
add_executable(materialize
    src/main.cpp
    src/material.cpp
    src/cone.cpp
    src/file_browser.cpp
    src/gui_style.cpp
    src/gl_runtime.cpp
    src/color_apply_gl.cpp
    src/color_blur_gl.cpp
    src/height_compute.cpp
    src/normal_bands_gl.cpp
    src/normal_height.cpp
    src/occlusion.cpp
    src/tile_compute.cpp
    src/alignment_gl.cpp
    src/project.cpp
    src/preview.cpp
    src/preview_environment.cpp
    src/preview_geometry.cpp
    src/preview_gl.cpp
    src/preview_post.cpp
    src/preview_post_gl.cpp
    src/preview_renderer.cpp
    src/preview_temporal.cpp
    src/tiff.cpp
    src/window.cpp
    assets/materialize.qrc
)
target_compile_features(materialize PRIVATE cxx_std_20)
target_compile_definitions(materialize PRIVATE MATERIALIZE_VERSION="${PROJECT_VERSION}")
target_link_libraries(materialize PRIVATE Qt6::Widgets Qt6::Concurrent Qt6::Xml OpenGL::OpenGL)
if(TIFF_FOUND)
    target_link_libraries(materialize PRIVATE TIFF::TIFF)
else()
    find_library(MATERIALIZE_TIFF_LIBRARY NAMES libtiff.so.6 libtiff.so.5 REQUIRED)
    target_link_libraries(materialize PRIVATE "${MATERIALIZE_TIFF_LIBRARY}")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(materialize PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Optional integration harness shares the production sources and shader resources.
get_target_property(relief_sources materialize SOURCES)
list(REMOVE_ITEM relief_sources src/main.cpp)
add_executable(relief_test EXCLUDE_FROM_ALL Tests/relief.cpp ${relief_sources})
target_include_directories(relief_test PRIVATE src)
target_compile_features(relief_test PRIVATE cxx_std_20)
target_compile_definitions(relief_test PRIVATE MATERIALIZE_VERSION="${PROJECT_VERSION}")
target_link_libraries(relief_test PRIVATE $<TARGET_PROPERTY:materialize,LINK_LIBRARIES>)
target_link_options(relief_test PRIVATE -Wl,--wrap=glClearBufferfv -Wl,--wrap=glReadPixels)

include(GNUInstallDirs)
find_package(X11 QUIET)
if(TARGET OpenGL::GLX AND TARGET X11::X11)
    add_executable(materialize-video-sync src/video_sync.cpp)
    target_link_libraries(materialize-video-sync PRIVATE X11::X11 OpenGL::GLX)
    add_dependencies(materialize materialize-video-sync)
    install(TARGETS materialize-video-sync RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()
install(TARGETS materialize RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES assets/icon.png DESTINATION "${CMAKE_INSTALL_DATADIR}/icons/hicolor/256x256/apps"
    RENAME materialize-native.png)
install(FILES packaging/materialize-native.xml DESTINATION "${CMAKE_INSTALL_DATADIR}/mime/packages")
configure_file(packaging/install-desktop.cmake.in install-desktop.cmake @ONLY)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install-desktop.cmake")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/materialize")
