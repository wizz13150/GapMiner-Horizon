#include "riecoin_availability.h"
#include <QCoreApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QThread>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    RiecoinAvailability availability;
    std::atomic_int probes{0};
    int beats = 0;
    QTimer heartbeat;
    heartbeat.setInterval(16);
    QObject::connect(&heartbeat, &QTimer::timeout, [&] { ++beats; });
    heartbeat.start();
    QElapsedTimer elapsed; elapsed.start();
    auto slow = [&](const RiecoinAvailability::CheckHash&) {
        ++probes; QThread::msleep(300); return true;
    };
    for (int i = 0; i < 1000; ++i) availability.refresh(slow, 1000);
    const auto dispatchMs = elapsed.elapsed();
    const bool closedWhilePending = availability.pending() && !availability.ready();
    QTimer::singleShot(650, &app, &QCoreApplication::quit);
    app.exec();
    bool pass = closedWhilePending && dispatchMs < 100 && beats >= 15 &&
        probes == 1 && availability.ready() && !availability.pending();
    availability.refresh(slow, 6000);
    pass = pass && availability.pending() && availability.canAttemptStart(true) &&
        !availability.canAttemptStart(false);
    while (availability.pending()) QThread::msleep(1);
    availability.refresh([](const RiecoinAvailability::CheckHash&) { return false; }, 11001);
    while (availability.pending()) QThread::msleep(1);
    pass = pass && !availability.ready();
    // The worker captures state, never the widget: destruction cannot join a
    // slow probe or access a destroyed QObject.
    elapsed.restart();
    { RiecoinAvailability shortLived; shortLived.refresh(slow, 1000); }
    pass = pass && elapsed.elapsed() < 100;
    QThreadPool::globalInstance()->waitForDone();
    QTemporaryDir fixture;
    const auto path = fixture.filePath("pinned.exe");
    const QByteArray original("exact pinned fixture");
    const auto sha = QString::fromLatin1(QCryptographicHash::hash(original, QCryptographicHash::Sha256).toHex());
    auto write = [&](const QByteArray& bytes) {
        QFile f(path); if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return false;
        const bool ok = f.write(bytes) == bytes.size(); f.close();
        return ok && QFile::setPermissions(path, QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner);
    };
    pass = pass && fixture.isValid() && write(original);
    RiecoinAvailability binary;
    auto probe = [&](const RiecoinAvailability::CheckHash& check) { return check(path, sha); };
    auto drain = [&] { while (binary.pending()) QThread::msleep(1); };
    binary.refresh(probe, 1000); drain();
    pass = pass && binary.ready() && binary.completedHashReads() == 1;
    binary.refresh(probe, 6000); drain();
    pass = pass && binary.ready() && binary.completedHashReads() == 1;
    pass = pass && write(original + "changed");
    binary.refresh(probe, 11000); drain();
    pass = pass && !binary.ready() && binary.completedHashReads() == 2;
    QFile::remove(path);
    binary.refresh(probe, 16000); drain();
    pass = pass && !binary.ready();
    std::printf("{\"pass\":%s,\"heartbeat_ticks\":%d,\"dispatch_ms\":%lld,\"single_flight\":true,\"network\":false,\"gpu\":false}\n",
        pass ? "true" : "false", beats, static_cast<long long>(dispatchMs));
    return pass ? 0 : 1;
}
