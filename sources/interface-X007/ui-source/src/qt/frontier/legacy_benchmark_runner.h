#pragma once

#include "benchmark_workspace.h"

#include <QObject>
#include <QByteArray>
#include <QProcess>
#include <QString>

#include <functional>
#include <optional>

// The runner is deliberately a small adapter around the packaged binaries.
// It does not implement a second miner and it never infers a rate from a
// timer or from a device name.  Every rate in BenchmarkResult comes from the
// backend's own summary/JSON contract.
struct LegacyBenchmarkRunnerConfig {
    QString cpuExecutable;       // packaged miner/cpu-crt-bench.exe
    QString gpuExecutable;       // packaged miner/gpu-crt-bench.exe
    QString m22CrtFile;          // the received M22 CRT corpus
    QString receiptRoot;         // existing directory; receipts are children
    int maxDurationSeconds{3600};
    int stopGraceMilliseconds{1500};
    QString rnsC3bExecutable;
    QString rnsC0Fixture;
    QString rnsC1Fixture;
    QString rnsC2Fixture;
};

class LegacyBenchmarkRunner final : public QObject {
public:
    using CompletedCallback = std::function<void(const BenchmarkResult&, const QString& receiptDirectory)>;
    using FailedCallback = std::function<void(const QString& reason, const QString& receiptDirectory)>;
    using ProgressCallback = std::function<void(const BenchmarkProgress&)>;

    explicit LegacyBenchmarkRunner(LegacyBenchmarkRunnerConfig config,
                                   QObject* parent = nullptr);
    ~LegacyBenchmarkRunner() override;

    void setCallbacks(CompletedCallback completed, FailedCallback failed);
    void setProgressCallback(ProgressCallback progress);
    bool start(const BenchmarkRequest& request, QString& error);
    void stop();
    bool isRunning() const noexcept;
    QString receiptDirectory() const { return m_receiptDirectory; }

    // Pure parsers are public so tests can exercise the real backend contract
    // with fake process output and without a GPU.
    static std::optional<BenchmarkResult> parseCpuSummary(
        const BenchmarkRequest& request, const QByteArray& output, QString& error);
    static std::optional<BenchmarkResult> parseGpuBenchmarkJson(
        const BenchmarkRequest& request, const QByteArray& jsonOrTaggedOutput,
        double measuredWallSeconds, QString& error);
    static std::optional<BenchmarkResult> parseRnsC3bSummary(
        const BenchmarkRequest& request, const QByteArray& output,
        double measuredWallSeconds, QString& error);

private:
    bool prepareReceipt(const BenchmarkRequest& request, QString& error);
    bool writeCreateOnly(const QString& path, const QByteArray& bytes, QString& error) const;
    bool copyCreateOnly(const QString& source, const QString& destination,
                        QByteArray& digest, QString& error) const;
    void finishProcess(int exitCode, QProcess::ExitStatus status);
    void fail(const QString& reason);
    static QString sha256Hex(const QByteArray& bytes);
    static QString sha256File(const QString& path, QString& error);

    LegacyBenchmarkRunnerConfig m_config;
    class QProcess* m_process{};
    CompletedCallback m_completed;
    FailedCallback m_failed;
    ProgressCallback m_progress;
    BenchmarkRequest m_request;
    QString m_receiptDirectory;
    QByteArray m_stdout;
    QByteArray m_stderr;
    qint64 m_startedMs{0};
    quint64 m_generation{0};
    bool m_stopping{false};
    bool m_timedOut{false};
    class QTimer* m_progressTimer{};
};
