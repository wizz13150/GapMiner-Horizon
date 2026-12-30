#include "riecoin_result_archive.h"
#include "riecoin_constellation_density.h"
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QTemporaryDir>
#include <QThread>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    QCoreApplication application(argc, argv);
    try {
        QTemporaryDir temporary;
        if (!temporary.isValid()) throw std::runtime_error("temporary directory");
        const auto root = temporary.filePath("source");
        QDir().mkpath(root);
        riecoin_archive::Service service(root, temporary.filePath("cache.sqlite"));
        QElapsedTimer wait; wait.start();
        while (service.snapshot(0).indexing && wait.elapsed() < 3000) QThread::msleep(10);
        if (service.snapshot(0).indexing) throw std::runtime_error("initial discovery incomplete");
        const auto initial = service.tableQueryCounts();
        if (!initial[0] || !initial[1]) throw std::runtime_error("missing initial tables");
        QThread::msleep(10000); // Includes automatic directory rescans, not just one tick.
        if (service.tableQueryCounts() != initial) throw std::runtime_error("idle SQL table rereads");
        riecoin_archive::Query query; query.kind = 3;
        service.request(1, query);
        wait.restart();
        while (service.snapshot(1).query.kind != 3 && wait.elapsed() < 1000) QThread::msleep(10);
        const auto afterQuery = service.tableQueryCounts();
        if (service.snapshot(1).query.kind != 3 || afterQuery[0] != initial[0] ||
            afterQuery[1] != initial[1] + 1) throw std::runtime_error("query slot isolation");
        riecoin_archive::DensityQuery density;
        service.requestDensity(0, density);
        QThread::msleep(400);
        if (service.tableQueryCounts() != afterQuery) throw std::runtime_error("density request rereads table");
        service.rescan();
        wait.restart();
        while (service.tableQueryCounts()[0] == afterQuery[0] && wait.elapsed() < 1000) QThread::msleep(10);
        const auto afterRescan = service.tableQueryCounts();
        if (afterRescan[0] <= afterQuery[0] || afterRescan[1] <= afterQuery[1])
            throw std::runtime_error("explicit rescan not published");
        std::cout << "archive_service_idle PASS idle_ms=10000 initial_queries="
                  << initial[0] << ',' << initial[1] << " slot_query_only=1 rescan=1\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
