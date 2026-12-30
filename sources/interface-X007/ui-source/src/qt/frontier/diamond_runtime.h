#pragma once

#include "telemetry.h"

#include <QFile>
#include <QProcess>
#include <QSet>
#include <QString>
#include <QVector>

#include <functional>
#include <memory>

#ifdef Q_OS_WIN
#include <windows.h>
#endif

struct DiamondRuntimeRequest {
    QString applicationDirectory;
    QString gpuUuid;
    int shift{512};
    int targetMerit{22};
    qint64 maxRows{4194240};
    int batchRows{8192};
    int proofWorkers{2};
    int partitionIndex{0};
    int partitionCount{1};
    bool continuous{true};
};

class DiamondRuntimeController final : public QObject {
public:
    explicit DiamondRuntimeController(QObject* parent = nullptr);
    ~DiamondRuntimeController() override;

    std::function<void(const FrontierTelemetrySnapshot&)> onSnapshot;
    std::function<void(const FrontierGapEvent&)> onGapEvent;
    std::function<void(const QString&)> onStatus;
    std::function<void(int, QProcess::ExitStatus)> onFinished;

    bool start(const DiamondRuntimeRequest& request, QString& error);
    void stop(bool waitForExit = true);
    bool running() const { return m_active; }
    QString runDirectory() const { return m_runDirectory; }
    QString telemetryPath() const { return m_telemetryPath; }

private:
    struct Profile {
        QString id;
        QString path;
        qint64 initialRow{};
        qint64 capacity{};
        double lambda{-1.0};
    };

    bool verifyAndResolvePayload(const DiamondRuntimeRequest& request,
                                 QVector<Profile>& profiles,
                                 QString& error) const;
    bool writeLaunchConfig(const DiamondRuntimeRequest& request,
                           const QString& profilePath,
                           qint64 initialRow,
                           QString& configPath,
                           QString& error);
    bool launchBand(QString& error);
    void handleBandFinished(int exitCode, QProcess::ExitStatus status);
    void consumeOutput();
    void releaseStoppedResources();
#ifdef Q_OS_WIN
    bool createLifetimeJob(QString& error);
    bool bindProcessToLifetimeJob(QString& error);
#endif

    QProcess m_process;
    std::unique_ptr<FrontierTelemetryReader> m_reader;
    QFile m_controllerLog;
    QString m_runDirectory;
    QString m_sessionRunId;
    QString m_telemetryPath;
    QString m_rawResultPath;
    QString m_applicationDirectory;
    DiamondRuntimeRequest m_request;
    QVector<Profile> m_profiles;
    int m_profileIndex{};
    QString m_profilePath;
    qint64 m_initialRow{};
    qint64 m_profileCursor{};
    quint64 m_bandOrdinal{};
    quint64 m_rowsBeforeBand{};
    quint64 m_candidatesBeforeBand{};
    quint64 m_exactTotal{};
    quint64 m_exactBeforeBand{};
    QSet<QString> m_exactCandidateIds;
    quint64 m_bandRowsCurrent{};
    quint64 m_bandCandidatesCurrent{};
    quint64 m_bandPlannedRows{};
    qint64 m_runStartedMs{};
    bool m_active{false};
    bool m_stopRequested{false};
    bool m_stopping{false};
#ifdef Q_OS_WIN
    HANDLE m_lifetimeJob{};
#endif
};
