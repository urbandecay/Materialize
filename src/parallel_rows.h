// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QSize>
#include <QThread>
#include <QThreadPool>
#include <QtConcurrentMap>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace materialize {

inline QThreadPool &backgroundJobPool()
{
    // Qt can use its global pool for synchronous image scaling during a repaint.
    static QThreadPool pool;
    return pool;
}

inline QThreadPool &rowPool()
{
    // A background job can wait for these rows to finish.
    static QThreadPool pool;
    static const bool configured = [] {
        pool.setMaxThreadCount(std::clamp(QThread::idealThreadCount(), 2, 12));
        return true;
    }();
    Q_UNUSED(configured);
    return pool;
}

inline QThreadPool &mapFilterPool()
{
    // Keep long-running map generation separate from viewport rasterization and compositing.
    static QThreadPool pool;
    static const bool configured = [] {
        pool.setMaxThreadCount(std::clamp(QThread::idealThreadCount() - 2, 1, 8));
        return true;
    }();
    Q_UNUSED(configured)
    return pool;
}

template<typename Fn>
void rows(QSize size, Fn render, int workPerPixel = 1, QThreadPool *workerPool = nullptr)
{
    if (size.width() * std::int64_t(size.height()) * workPerPixel < 95000) {
        for (int y = 0; y < size.height(); ++y)
            render(y);
        return;
    }

    auto &pool = workerPool ? *workerPool : rowPool();
    const int count = std::min(pool.maxThreadCount() * 2, size.height());
    std::vector<int> chunks(count);
    std::iota(chunks.begin(), chunks.end(), 0);
    QtConcurrent::blockingMap(&pool, chunks, [&](int chunk) {
        for (int y = chunk * size.height() / count; y < (chunk + 1) * size.height() / count; ++y)
            render(y);
    });
}

} // namespace materialize
