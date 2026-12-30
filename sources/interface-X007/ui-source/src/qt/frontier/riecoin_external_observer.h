#pragma once

#include <QDateTime>
#include <QHash>
#include <QJsonObject>
#include <QString>
#include <functional>
#include <memory>
#include "riecoin_measured_yield.h"

struct RiecoinObservedProcess {
    bool alive{};
    qint64 createdUtcMs{};
    QString executable;
};
struct RiecoinExternalObservation {
    bool configured{}, identityValid{}, telemetryFresh{}, testActive{};
    QString testLabel;
    QString runId, gpuUuid, gpuPci, runtimeSha256, status;
    QString runtimeLabel; // Derived only from the identity-verified stage file.
    QString archiveSourceRoot; // Verified protocol parent only; never the staging tree.
    qint64 backendPid{}, sampleAgeMs{-1};
    QHash<QString, QString> metrics;
    RiecoinMeasuredYield::Snapshot measuredYield;
};

// Read-only attachment. It owns no miner, never launches/kills a process, never
// rewrites a journal, and cannot turn an externally owned device ON or OFF.
class RiecoinExternalObserver final {
public:
    using Probe = std::function<RiecoinObservedProcess(qint64)>;
    explicit RiecoinExternalObserver(QString manifestPath, Probe probe = {});
    ~RiecoinExternalObserver();
    RiecoinExternalObservation poll();
    RiecoinExternalObservation pollAt(qint64 nowUtcMs, quint64 nowTickMs);
    static RiecoinObservedProcess inspectProcess(qint64 pid);
    static quint64 monotonicMilliseconds();
private:
    struct Impl;
    std::unique_ptr<Impl> d;
};
