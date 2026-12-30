#pragma once

#include <QDateTime>
#include <QVector>
#include <QString>
#include <QWidget>

#include <functional>
#include <optional>

enum class BenchmarkState { Idle, Running, Stopping, Complete, Failed };
enum class BenchmarkProfile { PrpPrimitive, EndToEndGapPair, MicroArithmetic };

inline constexpr char BENCHMARK_CONTRACT_NATIVE_PRP[] = "native-prp-v1";
inline constexpr char BENCHMARK_CONTRACT_RNS_C3B[] = "rns-c3b-hot8-v1";

struct BenchmarkDevice {
    QString id;                 // Stable caller supplied CPU/GPU identity.
    QString kind;               // "CPU" or "GPU" only.
    QString name;
    QString backend;
    QString hash;
    // Exact executable/output contract.  Keeping this separate from backend
    // prevents a micro-arithmetic rate from ever being relabelled PRP/s.
    QString contract{QLatin1String(BENCHMARK_CONTRACT_NATIVE_PRP)};
};

struct BenchmarkRequest {
    BenchmarkDevice device;
    // Horizon exposes only the two scales that the packaged backends can
    // actually execute: GPU shift 64 (320 bits) and CPU CRT M22 shift 512
    // (768 bits).  The old Frontier ladder contained research-only scales
    // which could never be dispatched by this workspace.
    int bits{320};
    BenchmarkProfile profile{BenchmarkProfile::PrpPrimitive};
    int durationSeconds{30};
    int warmupSeconds{5};
    int repetitions{3};
};

// A result is accepted only from an execution backend.  The workspace never
// synthesizes throughput, time, energy, or hardware values.
struct BenchmarkResult {
    QString receiptId;
    BenchmarkRequest request;
    QDateTime observedUtc;
    // A primitive run does not produce complete gap pairs.  Keeping this
    // optional prevents the UI/exporter from silently turning "not measured"
    // into a fabricated zero.
    std::optional<double> pairsPerSecond;
    std::optional<double> prpsPerSecond;
    std::optional<double> operationsPerSecond;
    QString operationsUnit;
    std::optional<double> baselineNsPerOperation;
    std::optional<double> candidateNsPerOperation;
    std::optional<double> speedupRatio;
    double wallSeconds{0.0};
    std::optional<double> joulesPerPair;
    // GPU benchmark JSON carries an explicit correctness verdict.  CPU CRT
    // output predates that field, therefore it remains optional there.
    std::optional<bool> correctness;
};

struct BenchmarkProgress {
    QString phase;
    QString arm;
    int leg{0};
    int legs{0};
    qint64 elapsedMs{0};
    qint64 targetMs{0};
    QString exactState;
    std::optional<double> serialGpuMs;
    std::optional<double> parallelGpuMs;
    std::optional<double> speedupRatio;
    std::optional<qulonglong> generated;
    std::optional<qulonglong> terminal;
    std::optional<qulonglong> expected;
};

class BenchmarkWorkspace final : public QWidget {
public:
    using StartCallback = std::function<bool(const BenchmarkRequest&, QString& error)>;
    using StopCallback = std::function<void()>;

    explicit BenchmarkWorkspace(QWidget* parent = nullptr);
    static const QVector<int>& exactBitLadder();
    static bool validateRequest(const BenchmarkRequest& request, QString& error);
    static bool validateResult(const BenchmarkResult& result, QString& error);
    static QString stateLabel(BenchmarkState state);
    static QString profileLabel(BenchmarkProfile profile);

    void setDevices(const QVector<BenchmarkDevice>& devices);
    void setCallbacks(StartCallback start, StopCallback stop);
    BenchmarkState state() const { return m_state; }
    const QVector<BenchmarkResult>& history() const { return m_history; }
    bool requestStart(QString& error);
    void requestStop();
    bool completeFromBackend(const BenchmarkResult& result, QString& error);
    void failFromBackend(const QString& reason);
    void updateProgress(const BenchmarkProgress& progress);
    bool exportJsonCreateOnly(const QString& path, QString& error) const;
    bool exportCsvCreateOnly(const QString& path, QString& error) const;
    bool importReceipt(const QString& path, QString& error);

private:
    void refreshUi();
    BenchmarkRequest currentRequest() const;
    void addResultRow(const BenchmarkResult& result);
    BenchmarkState m_state{BenchmarkState::Idle};
    QVector<BenchmarkDevice> m_devices;
    QVector<BenchmarkResult> m_history;
    QString m_lastError;
    BenchmarkProgress m_progress;
    StartCallback m_start;
    StopCallback m_stop;
    class QComboBox* m_device{}; class QComboBox* m_bits{}; class QComboBox* m_profile{};
    class QSpinBox* m_duration{}; class QSpinBox* m_warmup{}; class QSpinBox* m_repetitions{};
    class QPushButton* m_action{};
    class QLabel* m_stateText{};
    class QLabel* m_latestPairs{};
    class QLabel* m_latestPrps{};
    class QLabel* m_latestEnergy{};
    class QLabel* m_progressText{};
    class QProgressBar* m_progressBar{};
    class QTableWidget* m_table{};
};
