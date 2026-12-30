#include "horizon_coin_status.h"
#include "horizon_mining_clock.h"
#include <QScrollBar>
#include "telemetry.h"
#include "verification_stage_counts.h"
#include "candidate_archive.h"
#include "run_filter.h"
#include "timeline_clock.h"
#include "device_strip_layout.h"
#include "display_rate.h"
#include "gauge_layout.h"
#include "horizon_device_visuals.h"
#include "horizon_coin_navigation.h"
#include "coins/primecoin/primecoin_workspace.h"
#include "horizon_graph_controls.h"
#include "horizon_difficulty_graph.h"
#include "horizon_graph_tooltip.h"
#include "target_curve.h"
#include "run_kpi.h"
#include "search_geometry.h"
#include "tooltip_layout.h"
#include "device_control_sidecar.h"
#include "diamond_runtime.h"
#include "gpu_controller_ui.h"
#include "device_provenance.h"
#include "miner_selection.h"
#include "graph_view.h"
#include "horizon_graph_model.h"
#include "frontier_startup.h"
#include "horizon_workspace_style.h"
#include "gap_event_geometry.h"
#include "gap_science_workspace.h"
#include "archive_export_workspace.h"
#include "blockchain_science_workspace.h"
#include "benchmark_workspace.h"
#include "legacy_benchmark_runner.h"
#include "pool_workspace.h"
#include "riecoin_cuda_workspace.h"
#include "golden_s6_identity.h"
#include "crt_library.h"
#include <utility>
#include <QDesktopServices>
#include <QFileDialog>
#include <string_view>
#include "merit_threshold.h"
#include "prime_gap_signal.h"
#include "producer_rail.h"
#include "proof_state.h"
#include "proof_timeline.h"
#include "verifier_progress.h"
#include "verifier_display_state.h"

#include <QApplication>
#include <QAbstractTextDocumentLayout>
#include <QButtonGroup>
#include <QCommandLineParser>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDebug>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFontMetrics>
#include <QFrame>
#include <QFormLayout>
#include <QGraphicsDropShadowEffect>
#include <QHBoxLayout>
#include <QHash>
#include <QIcon>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QLabel>
#include <QLineEdit>
#include <QLibrary>
#include <QLocale>
#include <QLockFile>
#include <QMainWindow>
#include <QMessageBox>
#include <QMetaObject>
#include <QMouseEvent>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QPainter>
#include <QPainterPath>
#include <QProcess>
#include <QUuid>
#include <QProcessEnvironment>
#include <QProgressBar>
#include <QPointer>
#include <QPushButton>
#include <QCheckBox>
#include <QComboBox>
#include <QRegularExpression>
#include <QScreen>
#include <QScrollArea>
#include <QSettings>
#include <QSet>
#include <QSignalBlocker>
#include <QShortcut>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QSpinBox>
#include <QStyle>
#include <QSysInfo>
#include <QTabBar>
#include <QTabWidget>
#include <QThread>
#include <QStringList>
#include <QTimer>
#include <QTimeZone>
#include <QTextDocument>
#include <QUrl>
#include <QVector>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <QWidget>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

constexpr auto EXPECTED_GENESIS =
    "44bbd1908c09ebeb2c420698d8443f75ead2b51d642b02efe2d82d8e32d22db6";
constexpr auto EXPECTED_CHAIN = "test";
constexpr auto LEGACY_R4_ENGINE_SHA256 =
    "a804e1217b085b67e86bece9eaf2059c980fe6f2c1594c80a13613f06fda179d";
constexpr auto PACER_INFLIGHT_ENGINE_SHA256 =
    "b313f04c7c69c4cde8a26452aa6b88581ccac881ad42819debe1bc63bcb9dd31";
constexpr auto FUSED_HALFSTEP_ENGINE_SHA256 =
    "73d824e1adaa17cde6fa5773e522c51b8a7f74c6a7bff2b94df2724fbd7737cf";
constexpr auto ROTATING_ANCHOR_ENGINE_SHA256 =
    "8b57ee6d5f291c83b5fd591bc48b7210d09b26be1e72b7946faa101326c30d09";
constexpr auto DIAMOND_RC1_NETWORK_ENGINE_SHA256 =
    "bec77a6ff56452edceb0b9536e4ea1498979a00e4c319a5e36ea7c4219ed99a9";
static_assert(std::string_view(DIAMOND_RC1_NETWORK_ENGINE_SHA256)==GoldenS6Identity::Engine);
constexpr auto LEGACY_R4_CUDA_SHA256 =
    "a85f19b9a80e7d40213b462e7a7049bc83afb8a9f8338a04fcd9e897c3d6d74c";
constexpr auto LEGACY_R4_CUDA_WINDOW_SHA256 =
    "32df6b2183af9d8f8df9f8b3d3c865b337ae7803d9a72e9667f59cd43a2f516a";
constexpr auto LEGACY_R4_CUDA_TWO_TIER_SHA256 =
    "6fc55300de4d0438be544311aaf238e2fdea3d167ecda585e6b86ea0bf304363";
constexpr auto STABLE_MACRO_DYNAMIC_CUDA_SHA256 =
    "eabcf6fe65f43483b07a8840fa0c97b42796d6d50db0c037eb8fb42713ef2de7";
constexpr auto DIRECT_LIMB_MACRO_CUDA_SHA256 =
    "97adc4fd32f79924ff0bb7744801834467665b835faede5c3a8d0c5373d08626";
constexpr auto W5_DIRECT_SOURCE_CUDA_SHA256 =
    "9f502074eba67f67f8a96da1c9dc8010f74434b8969d9c4c1dd646bbca67886f";
constexpr auto GOLDEN_SMALLPOWER_CUDA_SHA256 =
    "9ed1599e4aa639bc041efea9bd693446f04cb3d388859380f8414c369e3ad514";
constexpr auto PACER_SORTED_TAIL_CSR_CUDA_SHA256 =
    "eedb2ee285f76f05b7ddf7cb8c5442ed0db6e7e36ef90221226db59f90bf6a45";
constexpr auto FUSED_HALFSTEP_CUDA_SHA256 =
    "5b068de1e276bf348c6f82663e4549ff121a8fbe2b503c7f1b7a533f08280ff7";
constexpr auto ROTATING_ANCHOR_CUDA_SHA256 =
    "b69b57c86a2fd7728dfbda0ac195fa7b96048d989d251ff82d8cf73b6d9f2c77";
constexpr auto DIAMOND_RC1_NETWORK_CUDA_SHA256 =
    "e6e8f97493fcb3fb1b3b79864ba80fff0d99579188ad4846ca8580115993bcc4";
constexpr auto LEGACY_R4_CRT_SHA256 =
    "6d04340bad9d805770a2e87511062b45283e8ba97c1eefe04134d5c84288a565";
constexpr auto GOLDEN_S1024_M22_CRT_SHA256 =
    "d0592bb6dc865bf97bd3d6add0a4fc4237021067b6a5545b7c18bbbe47685978";
constexpr auto TARGET_M30_CRT_SHA256 =
    "182fd89c86021f804a9f5638c691c95812255692d46eacdcc8217fc83eae2c5a";
constexpr auto FUSED_HALFSTEP_PRIMARY_CRT_SHA256 =
    "82d9956758578132d677937176cfb7c4e27d6b83f30caa16b6ef38daec837601";
constexpr auto LEGACY_CPU_BENCH_SHA256 =
    "8e62a9c631b79bab8ca99c5fd844d2ea2b25fb18579f525869eb4ea97baf9a00";
constexpr auto LEGACY_GPU_BENCH_SHA256 =
    "58954479fa78ace5e9ba4060b5a87249a209f02e11f122ed3e7d32ba17d6b601";
constexpr auto RNS_C3B_BENCH_SHA256 =
    "3e78a4f7067b617f9004823b1a640b06474b1e48ea6998f32bf40cc8833f7e5f";

bool ConfigureGpuCrtSieveDepth(QProcessEnvironment& childEnvironment,
                               const QString& childGpuUuid,
                               QString& profileLabel,
                               quint32& activePrimeCount,
                               QString& error)
{
    constexpr quint32 defaultPrimeCount = 1000000u;
    constexpr quint32 minimumPrimeCount = 14u;
    constexpr quint32 maximumPrimeCount = 50000000u;
    const QString childVariable = QStringLiteral("GAPMINER_CRT_SIEVE_PRIMES");
    const QString targetVariable = QStringLiteral("HORIZON_CRT_SIEVE_PRIMES_GPU_UUID");
    const QString depthVariable = QStringLiteral("HORIZON_CRT_SIEVE_PRIMES");

    // Freeze one launch snapshot, then remove all control variables from the
    // child.  An unrelated GPU can therefore never inherit the direct plugin
    // override or the Horizon-only routing policy.
    const bool targetPresent = childEnvironment.contains(targetVariable);
    const bool depthPresent = childEnvironment.contains(depthVariable);
    const QString configuredTarget = childEnvironment.value(targetVariable);
    const QString configuredDepth = childEnvironment.value(depthVariable);
    childEnvironment.remove(childVariable);
    childEnvironment.remove(targetVariable);
    childEnvironment.remove(depthVariable);
    activePrimeCount = defaultPrimeCount;
    profileLabel = QStringLiteral("SIEVE 1M");

    if (!targetPresent && !depthPresent) return true;
    if (!targetPresent || !depthPresent) {
        error = QStringLiteral("Both %1 and %2 are required for a targeted sieve override")
                    .arg(targetVariable, depthVariable);
        return false;
    }

    static const QRegularExpression canonicalGpuUuid(
        QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
    static const QRegularExpression decimalDigits(QStringLiteral("^[0-9]+$"));
    if (!canonicalGpuUuid.match(configuredTarget).hasMatch()) {
        error = QStringLiteral("%1 must contain one full canonical GPU UUID")
                    .arg(targetVariable);
        return false;
    }
    if (!canonicalGpuUuid.match(childGpuUuid).hasMatch()) {
        error = QStringLiteral("A targeted sieve override requires a canonical child GPU UUID");
        return false;
    }
    if (!decimalDigits.match(configuredDepth).hasMatch()) {
        error = QStringLiteral("%1 must be an unsigned decimal integer")
                    .arg(depthVariable);
        return false;
    }
    bool parsed = false;
    const qulonglong requested = configuredDepth.toULongLong(&parsed, 10);
    if (!parsed || requested < minimumPrimeCount || requested > maximumPrimeCount) {
        error = QStringLiteral("%1 must be in [%2,%3]")
                    .arg(depthVariable)
                    .arg(minimumPrimeCount)
                    .arg(maximumPrimeCount);
        return false;
    }

    if (childGpuUuid.compare(configuredTarget, Qt::CaseInsensitive) != 0) return true;
    activePrimeCount = static_cast<quint32>(requested);
    childEnvironment.insert(childVariable, QString::number(activePrimeCount));
    profileLabel = activePrimeCount % 1000000u == 0u
        ? QStringLiteral("SIEVE %1M").arg(activePrimeCount / 1000000u)
        : QStringLiteral("SIEVE %1").arg(activePrimeCount);
    return true;
}

bool ConfigureGpuCrtMacroRows(QProcessEnvironment& childEnvironment,
                              const QString& childGpuUuid,
                              QString& profileLabel,
                              QString& error)
{
    constexpr quint32 defaultRows = 1024u;
    const QString childVariable =
        QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_ROWS");
    const QString targetVariable =
        QStringLiteral("HORIZON_CRT_SPARSE_MACRO_ROWS_GPU_UUID");
    const QString rowsVariable =
        QStringLiteral("HORIZON_CRT_SPARSE_MACRO_ROWS");
    const bool targetPresent = childEnvironment.contains(targetVariable);
    const bool rowsPresent = childEnvironment.contains(rowsVariable);
    const QString configuredTarget = childEnvironment.value(targetVariable);
    const QString configuredRows = childEnvironment.value(rowsVariable);
    childEnvironment.remove(childVariable);
    childEnvironment.remove(targetVariable);
    childEnvironment.remove(rowsVariable);
    profileLabel = QStringLiteral("MACRO%1").arg(defaultRows);

    if (!targetPresent && !rowsPresent) return true;
    if (!targetPresent || !rowsPresent) {
        error = QStringLiteral("Both %1 and %2 are required for a targeted macro-row override")
                    .arg(targetVariable, rowsVariable);
        return false;
    }
    static const QRegularExpression canonicalGpuUuid(
        QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
    static const QRegularExpression decimalDigits(QStringLiteral("^[0-9]+$"));
    if (!canonicalGpuUuid.match(configuredTarget).hasMatch() ||
        !canonicalGpuUuid.match(childGpuUuid).hasMatch()) {
        error = QStringLiteral("A targeted macro-row override requires canonical GPU UUIDs");
        return false;
    }
    if (!decimalDigits.match(configuredRows).hasMatch()) {
        error = QStringLiteral("%1 must be an unsigned decimal integer")
                    .arg(rowsVariable);
        return false;
    }
    bool parsed = false;
    const qulonglong requested = configuredRows.toULongLong(&parsed, 10);
    const bool supported = requested == 128u || requested == 256u ||
                           requested == 512u || requested == 1024u ||
                           requested == 2048u || requested == 4096u;
    if (!parsed || !supported) {
        error = QStringLiteral("%1 must be one of 128,256,512,1024,2048,4096")
                    .arg(rowsVariable);
        return false;
    }
    if (childGpuUuid.compare(configuredTarget, Qt::CaseInsensitive) != 0)
        return true;
    childEnvironment.insert(childVariable, QString::number(requested));
    profileLabel = QStringLiteral("MACRO%1").arg(requested);
    return true;
}

bool ConfigureGpuCrtSparseTpi4(QProcessEnvironment& childEnvironment,
                               const QString& childGpuUuid,
                               bool& enabled,
                               QString& profileLabel,
                               QString& error)
{
    const QString childVariable = QStringLiteral("GAPMINER_CRT_SPARSE_TPI4");
    const QString targetVariable = QStringLiteral("HORIZON_CRT_SPARSE_TPI4_GPU_UUID");
    const QString valueVariable = QStringLiteral("HORIZON_CRT_SPARSE_TPI4");
    const bool targetPresent = childEnvironment.contains(targetVariable);
    const bool valuePresent = childEnvironment.contains(valueVariable);
    const QString target = childEnvironment.value(targetVariable);
    const QString value = childEnvironment.value(valueVariable);
    childEnvironment.remove(childVariable);
    childEnvironment.remove(targetVariable);
    childEnvironment.remove(valueVariable);
    enabled = false;
    profileLabel = QStringLiteral("TPI8");
    if (!targetPresent && !valuePresent) return true;
    if (!targetPresent || !valuePresent || (value != QLatin1String("0") &&
                                             value != QLatin1String("1"))) {
        error = QStringLiteral("Targeted sparse TPI4 requires UUID plus an exact 0 or 1 value");
        return false;
    }
    static const QRegularExpression canonicalGpuUuid(
        QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
    if (!canonicalGpuUuid.match(target).hasMatch() ||
        !canonicalGpuUuid.match(childGpuUuid).hasMatch()) {
        error = QStringLiteral("Targeted sparse TPI4 requires canonical GPU UUIDs");
        return false;
    }
    enabled = childGpuUuid.compare(target, Qt::CaseInsensitive) == 0 &&
              value == QLatin1String("1");
    profileLabel = enabled ? QStringLiteral("TPI4") : QStringLiteral("TPI8");
    return true;
}

bool ConfigureGpuCrtQueueThreads(QProcessEnvironment& childEnvironment,
                                 const QString& childGpuUuid,
                                 quint32& threads,
                                 QString& profileLabel,
                                 QString& error)
{
    const QString childVariable = QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_THREADS");
    const QString targetVariable = QStringLiteral("HORIZON_CRT_SPARSE_QUEUE_THREADS_GPU_UUID");
    const QString valueVariable = QStringLiteral("HORIZON_CRT_SPARSE_QUEUE_THREADS");
    const bool targetPresent = childEnvironment.contains(targetVariable);
    const bool valuePresent = childEnvironment.contains(valueVariable);
    const QString target = childEnvironment.value(targetVariable);
    const QString value = childEnvironment.value(valueVariable);
    childEnvironment.remove(childVariable);
    childEnvironment.remove(targetVariable);
    childEnvironment.remove(valueVariable);
    threads = 64u;
    profileLabel = QStringLiteral("Q64");
    if (!targetPresent && !valuePresent) return true;
    bool parsed = false;
    const uint requested = value.toUInt(&parsed, 10);
    if (!targetPresent || !valuePresent || !parsed ||
        (requested != 32u && requested != 64u && requested != 128u)) {
        error = QStringLiteral("Targeted sparse queue threads require UUID plus 32, 64 or 128");
        return false;
    }
    static const QRegularExpression canonicalGpuUuid(
        QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
    if (!canonicalGpuUuid.match(target).hasMatch() ||
        !canonicalGpuUuid.match(childGpuUuid).hasMatch()) {
        error = QStringLiteral("Targeted sparse queue threads require canonical GPU UUIDs");
        return false;
    }
    if (childGpuUuid.compare(target, Qt::CaseInsensitive) == 0)
        threads = requested;
    profileLabel = QStringLiteral("Q%1").arg(threads);
    return true;
}

bool ConfigureGpuCrtInflightContexts(QProcessEnvironment& childEnvironment,
                                     const QString& childGpuUuid,
                                     quint32& contexts,
                                     QString& error)
{
    const QString childVariable =
        QStringLiteral("GAPMINER_GPU_CRT_INFLIGHT_CONTEXTS");
    const QString targetVariable =
        QStringLiteral("HORIZON_CRT_INFLIGHT_CONTEXTS_GPU_UUID");
    const QString valueVariable =
        QStringLiteral("HORIZON_CRT_INFLIGHT_CONTEXTS");
    const bool targetPresent = childEnvironment.contains(targetVariable);
    const bool valuePresent = childEnvironment.contains(valueVariable);
    const QString target = childEnvironment.value(targetVariable);
    const QString value = childEnvironment.value(valueVariable);
    childEnvironment.remove(childVariable);
    childEnvironment.remove(targetVariable);
    childEnvironment.remove(valueVariable);
    contexts = 1u;
    if (!targetPresent && !valuePresent) return true;
    bool parsed = false;
    const uint requested = value.toUInt(&parsed, 10);
    if (!targetPresent || !valuePresent || !parsed ||
        requested < 1u || requested > 4u) {
        error = QStringLiteral(
            "Targeted GPU-CRT inflight contexts require UUID plus an integer in [1,4]");
        return false;
    }
    static const QRegularExpression canonicalGpuUuid(
        QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
    if (!canonicalGpuUuid.match(target).hasMatch() ||
        !canonicalGpuUuid.match(childGpuUuid).hasMatch()) {
        error = QStringLiteral(
            "Targeted GPU-CRT inflight contexts require canonical GPU UUIDs");
        return false;
    }
    if (childGpuUuid.compare(target, Qt::CaseInsensitive) == 0)
        contexts = requested;
    if (contexts != 1u)
        childEnvironment.insert(childVariable, QString::number(contexts));
    return true;
}

bool ConfigureGpuCrtOccZeroArtifact(QProcessEnvironment& childEnvironment,
                                    const QString& childGpuUuid,
                                    QString& profileLabel,
                                    QString& error)
{
    const QString childVariable =
        QStringLiteral("GAPMINER_CRT_SPARSE_OCC_ZERO_ARTIFACT");
    const QString targetVariable =
        QStringLiteral("HORIZON_CRT_SPARSE_OCC_ZERO_ARTIFACT_GPU_UUID");
    const QString pathVariable =
        QStringLiteral("HORIZON_CRT_SPARSE_OCC_ZERO_ARTIFACT");
    const bool targetPresent = childEnvironment.contains(targetVariable);
    const bool pathPresent = childEnvironment.contains(pathVariable);
    const QString target = childEnvironment.value(targetVariable);
    const QString artifactPath = childEnvironment.value(pathVariable);
    childEnvironment.remove(childVariable);
    childEnvironment.remove(targetVariable);
    childEnvironment.remove(pathVariable);
    profileLabel = QStringLiteral("OCC OFF");

    if (!targetPresent && !pathPresent) return true;
    if (!targetPresent || !pathPresent || artifactPath.isEmpty() ||
        !QDir::isAbsolutePath(artifactPath)) {
        error = QStringLiteral(
            "Targeted OCC-zero requires a GPU UUID and an absolute artifact path");
        return false;
    }
    static const QRegularExpression canonicalGpuUuid(
        QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
    if (!canonicalGpuUuid.match(target).hasMatch() ||
        !canonicalGpuUuid.match(childGpuUuid).hasMatch()) {
        error = QStringLiteral("Targeted OCC-zero requires canonical GPU UUIDs");
        return false;
    }
    const QFileInfo artifact(artifactPath);
    if (!artifact.exists() || !artifact.isFile()) {
        error = QStringLiteral("The targeted OCC-zero artifact does not exist: %1")
                    .arg(artifactPath);
        return false;
    }
    if (childGpuUuid.compare(target, Qt::CaseInsensitive) != 0) return true;
    childEnvironment.insert(childVariable, artifact.absoluteFilePath());
    profileLabel = QStringLiteral("OCC ON");
    return true;
}

QString CompactHash(const QString& value)
{
    if (value.size() < 25) return value;
    return value.left(13) + QString::fromUtf8("\u2026") + value.right(10);
}

#ifdef Q_OS_WIN
QVector<DWORD_PTR> CpuPackageAffinityMasks()
{
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorPackage, nullptr, &bytes);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) return {};
    QByteArray storage(static_cast<qsizetype>(bytes), Qt::Uninitialized);
    auto* first = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
        storage.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorPackage, first, &bytes)) return {};
    QVector<DWORD_PTR> masks;
    DWORD offset = 0;
    while (offset < bytes) {
        auto* item = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
            storage.data() + offset);
        if (item->Size == 0 || offset + item->Size > bytes) return {};
        if (item->Relationship == RelationProcessorPackage &&
            item->Processor.GroupCount == 1 && item->Processor.GroupMask[0].Mask != 0) {
            masks.append(item->Processor.GroupMask[0].Mask);
        }
        offset += item->Size;
    }
    return masks;
}

DWORD_PTR CpuSystemAffinityMask()
{
    DWORD_PTR systemMask = 0;
    for (const DWORD_PTR packageMask : CpuPackageAffinityMasks()) systemMask |= packageMask;
    return systemMask;
}

int AffinityThreadCount(DWORD_PTR mask)
{
    int count = 0;
    while (mask != 0) {
        count += static_cast<int>(mask & 1);
        mask >>= 1;
    }
    return count;
}
#endif

QString HexIntegerToDecimal(const QString& source)
{
    QString hex = source.trimmed();
    const bool prefixed = hex.startsWith(QStringLiteral("0x"), Qt::CaseInsensitive);
    const bool containsHexLetter = hex.contains(
        QRegularExpression(QStringLiteral("[a-f]"),
                           QRegularExpression::CaseInsensitiveOption));
    // Canonical history stores decimal endpoints.  Live engine events are now
    // explicitly 0x-prefixed; older affected events contain hexadecimal
    // letters.  Never reinterpret an all-decimal persisted prime as hex.
    if (!prefixed && !containsHexLetter) return hex;
    if (prefixed) hex.remove(0, 2);
    if (hex.isEmpty()) return {};
    QString decimal = QStringLiteral("0");
    for (const QChar character : hex) {
        const ushort lower = character.toLower().unicode();
        const int digit = character.digitValue() >= 0
            ? character.digitValue()
            : (lower >= 'a' && lower <= 'f' ? 10 + lower - 'a' : -1);
        if (digit < 0 || digit > 15) return {};
        int carry = digit;
        for (qsizetype index = decimal.size(); index-- > 0;) {
            const int value = (decimal.at(index).unicode() - '0') * 16 + carry;
            decimal[index] = QChar::fromLatin1(static_cast<char>('0' + value % 10));
            carry = value / 10;
        }
        while (carry > 0) {
            decimal.prepend(QChar::fromLatin1(static_cast<char>('0' + carry % 10)));
            carry /= 10;
        }
    }
    const qsizetype firstNonZero = decimal.indexOf(
        QRegularExpression(QStringLiteral("[1-9]")));
    return firstNonZero < 0 ? QStringLiteral("0") : decimal.mid(firstNonZero);
}

bool DecimalDifferenceEquals(const QString& left, const QString& right,
                             const QString& expected)
{
    static const QRegularExpression decimal(QStringLiteral("^[1-9][0-9]*$"));
    if (!decimal.match(left).hasMatch() || !decimal.match(right).hasMatch() ||
        !decimal.match(expected).hasMatch() || right.size() < left.size() ||
        (right.size() == left.size() && right <= left)) return false;
    QString difference(right.size(), QLatin1Char('0'));
    int borrow = 0;
    int leftIndex = left.size() - 1;
    for (int rightIndex = right.size() - 1; rightIndex >= 0;
         --rightIndex, --leftIndex) {
        int value = right.at(rightIndex).digitValue() - borrow -
                    (leftIndex >= 0 ? left.at(leftIndex).digitValue() : 0);
        if (value < 0) { value += 10; borrow = 1; } else borrow = 0;
        difference[rightIndex] = QChar(QLatin1Char('0').unicode() + value);
    }
    if (borrow != 0) return false;
    qsizetype first = 0;
    while (first + 1 < difference.size() &&
           difference.at(first) == QLatin1Char('0')) ++first;
    return difference.mid(first) == expected;
}

QString FileSha256(const QString& path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    QCryptographicHash hash(QCryptographicHash::Sha256);
    while (!file.atEnd()) {
        const QByteArray chunk = file.read(1024 * 1024);
        if (chunk.isEmpty() && file.error() != QFileDevice::NoError) return {};
        hash.addData(chunk);
    }
    return QString::fromLatin1(hash.result().toHex());
}

void ApplyFrontierNativeFrame(QWidget* window)
{
#ifdef Q_OS_WIN
    if (!window) return;
    // Retain the native non-client frame (snap, resize, accessibility and
    // system buttons) and theme it through the documented DWM attributes.
    // Dynamic lookup keeps older Windows builds fail-soft.
    QLibrary dwm(QStringLiteral("dwmapi"));
    using SetWindowAttribute = HRESULT (WINAPI*)(HWND, DWORD, LPCVOID, DWORD);
    auto setAttribute = reinterpret_cast<SetWindowAttribute>(
        dwm.resolve("DwmSetWindowAttribute"));
    if (!setAttribute) return;
    const HWND handle = reinterpret_cast<HWND>(window->winId());
    const BOOL dark = TRUE;
    constexpr DWORD useImmersiveDarkMode = 20;
    constexpr DWORD useImmersiveDarkModeLegacy = 19;
    if (FAILED(setAttribute(handle, useImmersiveDarkMode, &dark, sizeof(dark)))) {
        setAttribute(handle, useImmersiveDarkModeLegacy, &dark, sizeof(dark));
    }
    constexpr DWORD borderColorAttribute = 34;
    constexpr DWORD captionColorAttribute = 35;
    constexpr DWORD textColorAttribute = 36;
    const COLORREF border = RGB(23, 70, 83);
    const COLORREF caption = RGB(1, 10, 15);
    const COLORREF text = RGB(219, 255, 249);
    setAttribute(handle, borderColorAttribute, &border, sizeof(border));
    setAttribute(handle, captionColorAttribute, &caption, sizeof(caption));
    setAttribute(handle, textColorAttribute, &text, sizeof(text));
#else
    Q_UNUSED(window);
#endif
}

QString JsonText(const QJsonObject& object, const char* key)
{
    const QJsonValue value = object.value(QLatin1String(key));
    if (value.isString()) return value.toString();
    if (value.isDouble()) return QString::number(value.toDouble(), 'g', 15);
    if (value.isBool()) return value.toBool() ? QStringLiteral("true") : QStringLiteral("false");
    return {};
}

QString JsonInteger(const QJsonObject& object, const char* key)
{
    const QJsonValue value = object.value(QLatin1String(key));
    if (!value.isDouble()) return {};
    return QString::number(value.toVariant().toLongLong());
}

struct RpcReply {
    bool ok{false};
    QJsonObject object;
    QString text;
    QString error;
};

struct Snapshot {
    RpcReply blockchain;
    RpcReply genesis;
    RpcReply network;
    RpcReply mining;
    RpcReply help;
    QDateTime observedUtc;
    QString cliPath;
    QString dataDir;
    bool identityAccepted{false};
    QString identityError;

    bool authoritative() const
    {
        return identityAccepted && blockchain.ok && genesis.ok && network.ok && mining.ok;
    }

    QJsonObject evidence() const
    {
        auto encode = [](const RpcReply& reply) {
            QJsonObject out;
            out.insert(QStringLiteral("ok"), reply.ok);
            if (!reply.object.isEmpty()) out.insert(QStringLiteral("result"), reply.object);
            if (!reply.text.isEmpty()) out.insert(QStringLiteral("text"), reply.text);
            if (!reply.error.isEmpty()) out.insert(QStringLiteral("error"), reply.error);
            return out;
        };
        QJsonObject root;
        root.insert(QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-client-snapshot-v0"));
        root.insert(QStringLiteral("observed_utc"), observedUtc.toString(Qt::ISODateWithMs));
        root.insert(QStringLiteral("cli_path"), cliPath);
        root.insert(QStringLiteral("data_dir"), dataDir);
        root.insert(QStringLiteral("expected_chain"), QString::fromLatin1(EXPECTED_CHAIN));
        root.insert(QStringLiteral("expected_genesis"), QString::fromLatin1(EXPECTED_GENESIS));
        root.insert(QStringLiteral("identity_accepted"), identityAccepted);
        if (!identityError.isEmpty()) root.insert(QStringLiteral("identity_error"), identityError);
        root.insert(QStringLiteral("getblockchaininfo"), encode(blockchain));
        root.insert(QStringLiteral("getblockhash_0"), encode(genesis));
        root.insert(QStringLiteral("getnetworkinfo"), encode(network));
        root.insert(QStringLiteral("getmininginfo"), encode(mining));
        root.insert(QStringLiteral("help"), encode(help));
        return root;
    }
};

class RpcPoller final : public QObject
{
public:
    RpcPoller(QString cliPath, QString dataDir, QString runtimeBin, QObject* parent = nullptr)
        : QObject(parent),
          m_cliPath(std::move(cliPath)),
          m_dataDir(std::move(dataDir)),
          m_runtimeBin(std::move(runtimeBin))
    {
        m_timeout.setSingleShot(true);
        m_timeout.setInterval(4500);
        connect(&m_timeout, &QTimer::timeout, this, [this] {
            if (m_process.state() != QProcess::NotRunning) {
                m_timedOut = true;
                m_process.kill();
            }
        });
        connect(&m_process,
                qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
                this,
                [this](int exitCode, QProcess::ExitStatus status) {
                    consume(exitCode, status);
                });
        connect(&m_process, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
            if (error == QProcess::FailedToStart && m_process.state() == QProcess::NotRunning) {
                consume(-1, QProcess::CrashExit);
            }
        });
    }

    std::function<void(const Snapshot&)> onSnapshot;

    void refresh()
    {
        if (m_busy) return;
        m_busy = true;
        m_index = 0;
        m_consumed = false;
        m_snapshot = Snapshot{};
        m_snapshot.cliPath = QDir::toNativeSeparators(m_cliPath);
        m_snapshot.dataDir = QDir::toNativeSeparators(m_dataDir);
        m_requests = {
            {QStringLiteral("blockchain"), {QStringLiteral("getblockchaininfo")}, true},
            {QStringLiteral("genesis"), {QStringLiteral("getblockhash"), QStringLiteral("0")}, false},
            {QStringLiteral("network"), {QStringLiteral("getnetworkinfo")}, true},
            {QStringLiteral("mining"), {QStringLiteral("getmininginfo")}, true},
            {QStringLiteral("help"), {QStringLiteral("help")}, false},
        };
        launchNext();
    }

private:
    struct Request {
        QString id;
        QStringList rpcArguments;
        bool jsonObject;
    };

    RpcReply& destination(const QString& id)
    {
        if (id == QLatin1String("blockchain")) return m_snapshot.blockchain;
        if (id == QLatin1String("genesis")) return m_snapshot.genesis;
        if (id == QLatin1String("network")) return m_snapshot.network;
        if (id == QLatin1String("mining")) return m_snapshot.mining;
        return m_snapshot.help;
    }

    void launchNext()
    {
        if (m_index >= m_requests.size()) {
            finishCycle();
            return;
        }

        const Request& request = m_requests[m_index];
        RpcReply& reply = destination(request.id);
        if (!QFileInfo::exists(m_cliPath) || !QFileInfo(m_cliPath).isFile()) {
            reply.error = QStringLiteral("CLI executable is missing: %1").arg(m_cliPath);
            ++m_index;
            launchNext();
            return;
        }
        if (!QFileInfo::exists(m_dataDir) || !QFileInfo(m_dataDir).isDir()) {
            reply.error = QStringLiteral("Data directory is missing: %1").arg(m_dataDir);
            ++m_index;
            launchNext();
            return;
        }

        QStringList arguments{
            QStringLiteral("-testnet"),
            QStringLiteral("-datadir=%1").arg(QDir::toNativeSeparators(m_dataDir)),
            QStringLiteral("-rpcclienttimeout=3"),
        };
        arguments.append(request.rpcArguments);

        QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
        QStringList pathParts;
        if (!m_runtimeBin.isEmpty()) pathParts << QDir::toNativeSeparators(m_runtimeBin);
        pathParts << QDir::toNativeSeparators(QFileInfo(m_cliPath).absolutePath());
        const QString inherited = environment.value(QStringLiteral("PATH"));
        if (!inherited.isEmpty()) pathParts << inherited;
        environment.insert(QStringLiteral("PATH"), pathParts.join(QDir::listSeparator()));

        m_consumed = false;
        m_timedOut = false;
        m_process.setProcessEnvironment(environment);
        m_process.setWorkingDirectory(QFileInfo(m_cliPath).absolutePath());
        m_process.setProgram(m_cliPath);
        m_process.setArguments(arguments);
        m_process.setProcessChannelMode(QProcess::SeparateChannels);
        m_process.start();
        m_timeout.start();
    }

    void consume(int exitCode, QProcess::ExitStatus status)
    {
        if (!m_busy || m_index >= m_requests.size() || m_consumed) return;
        m_consumed = true;
        m_timeout.stop();

        const Request request = m_requests[m_index];
        RpcReply& reply = destination(request.id);
        const QString stdoutText = QString::fromUtf8(m_process.readAllStandardOutput()).trimmed();
        const QString stderrText = QString::fromUtf8(m_process.readAllStandardError()).trimmed();

        if (m_timedOut) {
            reply.error = QStringLiteral("RPC timed out after 4.5 seconds");
        } else if (status != QProcess::NormalExit || exitCode != 0) {
            const QString detail = !stderrText.isEmpty() ? stderrText : stdoutText;
            reply.error = QStringLiteral("gapcoin-cli failed (%1): %2")
                              .arg(exitCode)
                              .arg(detail.isEmpty() ? QStringLiteral("no diagnostic") : detail);
        } else if (request.jsonObject) {
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(stdoutText.toUtf8(), &parseError);
            if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
                reply.error = QStringLiteral("RPC returned invalid JSON object: %1")
                                  .arg(parseError.errorString());
            } else {
                reply.ok = true;
                reply.object = document.object();
            }
        } else if (stdoutText.isEmpty()) {
            reply.error = QStringLiteral("RPC returned an empty response");
        } else {
            reply.ok = true;
            reply.text = stdoutText;
        }

        ++m_index;
        QTimer::singleShot(0, this, [this] { launchNext(); });
    }

    void finishCycle()
    {
        m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
        const QString chain = JsonText(m_snapshot.blockchain.object, "chain");
        const QString genesis = m_snapshot.genesis.text.trimmed().toLower();
        const QRegularExpression hashPattern(QStringLiteral("^[0-9a-f]{64}$"));

        if (!m_snapshot.blockchain.ok || !m_snapshot.genesis.ok) {
            m_snapshot.identityError = QStringLiteral("Chain identity RPCs are incomplete");
        } else if (chain != QLatin1String(EXPECTED_CHAIN)) {
            m_snapshot.identityError = QStringLiteral("Rejected chain '%1'; expected Frontier testnet '%2'")
                                           .arg(chain, QString::fromLatin1(EXPECTED_CHAIN));
        } else if (!hashPattern.match(genesis).hasMatch()) {
            m_snapshot.identityError = QStringLiteral("Rejected malformed genesis identity");
        } else if (genesis != QLatin1String(EXPECTED_GENESIS)) {
            m_snapshot.identityError = QStringLiteral("Rejected foreign testnet genesis %1")
                                           .arg(CompactHash(genesis));
        } else {
            m_snapshot.identityAccepted = true;
        }

        m_busy = false;
        if (onSnapshot) onSnapshot(m_snapshot);
    }

    QString m_cliPath;
    QString m_dataDir;
    QString m_runtimeBin;
    QProcess m_process;
    QTimer m_timeout;
    QVector<Request> m_requests;
    qsizetype m_index{0};
    Snapshot m_snapshot;
    bool m_busy{false};
    bool m_timedOut{false};
    bool m_consumed{false};
};

QFrame* Card(const QString& eyebrow, QLabel*& value, QLabel*& detail)
{
    auto* frame = new QFrame;
    frame->setObjectName(QStringLiteral("metricCard"));
    auto* layout = new QVBoxLayout(frame);
    layout->setContentsMargins(20, 17, 20, 15);
    layout->setSpacing(5);
    auto* title = new QLabel(eyebrow.toUpper());
    title->setObjectName(QStringLiteral("eyebrow"));
    value = new QLabel(QString::fromUtf8("\u2014"));
    value->setObjectName(QStringLiteral("metricValue"));
    detail = new QLabel(QStringLiteral("Waiting for authenticated RPC"));
    detail->setObjectName(QStringLiteral("metricDetail"));
    detail->setWordWrap(true);
    layout->addWidget(title);
    layout->addWidget(value);
    layout->addWidget(detail);
    return frame;
}

QLabel* SectionTitle(const QString& text)
{
    auto* label = new QLabel(text);
    label->setObjectName(QStringLiteral("sectionTitle"));
    return label;
}

// A real first-frame surface keeps the desktop from presenting a blank white
// window while the lossless archive, wallet probes and telemetry readers are
// being attached.  It is intentionally self-contained: no RPC or miner is
// started by the splash, and every stage is honest about what is happening.
class HorizonSplashWindow final : public QWidget
{
public:
    HorizonSplashWindow()
    {
        setWindowFlags(Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint | Qt::Tool);
        setAttribute(Qt::WA_TranslucentBackground);
        setFixedSize(620, 350);
        setWindowTitle(QStringLiteral("GapMiner Horizon"));
    }

    void setStage(const QString& stage, int progress)
    {
        m_stage = stage;
        m_progress = std::clamp(progress, 0, 100);
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        QLinearGradient background(0, 0, width(), height());
        background.setColorAt(0.0, QColor(QStringLiteral("#03151c")));
        background.setColorAt(0.52, QColor(QStringLiteral("#071d29")));
        background.setColorAt(1.0, QColor(QStringLiteral("#02080e")));
        painter.setBrush(background);
        painter.setPen(QPen(QColor(QStringLiteral("#2a7380")), 1.2));
        painter.drawRoundedRect(rect().adjusted(1, 1, -1, -1), 20, 20);

        // A restrained horizon grid makes the Frontier/prime-gap metaphor
        // legible without competing with the status copy.
        painter.save();
        painter.setClipRect(rect().adjusted(20, 20, -20, -20));
        painter.setPen(QPen(QColor(71, 223, 195, 24), 1));
        for (int x = 24; x < width(); x += 32) {
            painter.drawLine(QPointF(x, 210), QPointF(x + 130, height() - 24));
        }
        painter.restore();

        const QPixmap logo(QStringLiteral(":/frontier/app-icon.png"));
        if (!logo.isNull()) {
            const QPixmap mark = logo.scaled(QSize(122, 122), Qt::KeepAspectRatio,
                                             Qt::SmoothTransformation);
            painter.drawPixmap(QRectF(46, 43, mark.width(), mark.height()), mark, mark.rect());
        }
        painter.setFont(QFont(QStringLiteral("Segoe UI"), 24, QFont::DemiBold));
        painter.setPen(QColor(QStringLiteral("#ecfffb")));
        painter.drawText(QRectF(190, 57, 390, 36), Qt::AlignLeft,
                         QStringLiteral("GAPMINER HORIZON"));
        painter.setFont(QFont(QStringLiteral("Cascadia Mono"), 10, QFont::DemiBold));
        painter.setPen(QColor(QStringLiteral("#69efc5")));
        painter.drawText(QRectF(193, 98, 390, 22), Qt::AlignLeft,
                         QStringLiteral("PRIME GAPS · GAPCOIN 0.16.3 · FRONTIER"));
        painter.setFont(QFont(QStringLiteral("Segoe UI"), 11));
        painter.setPen(QColor(QStringLiteral("#a7c8ca")));
        painter.drawText(QRectF(48, 193, width() - 96, 24), Qt::AlignLeft, m_stage);

        const QRectF bar(48, 239, width() - 96, 10);
        painter.setBrush(QColor(4, 21, 29, 220));
        painter.setPen(QPen(QColor(44, 91, 101, 180), 1));
        painter.drawRoundedRect(bar, 5, 5);
        painter.setBrush(QColor(QStringLiteral("#69efc5")));
        painter.setPen(Qt::NoPen);
        painter.drawRoundedRect(QRectF(bar.left(), bar.top(),
                                       bar.width() * m_progress / 100.0, bar.height()), 5, 5);
        painter.setFont(QFont(QStringLiteral("Cascadia Mono"), 9, QFont::DemiBold));
        painter.setPen(QColor(QStringLiteral("#8fbabd")));
        painter.drawText(QRectF(48, 260, width() - 96, 18), Qt::AlignRight,
                         QStringLiteral("%1% · READYING THE OBSERVATORY").arg(m_progress));
        painter.setFont(QFont(QStringLiteral("Segoe UI"), 9));
        painter.setPen(QColor(QStringLiteral("#607f85")));
        painter.drawText(QRectF(48, 312, width() - 96, 18), Qt::AlignLeft,
                         QStringLiteral("The long interval, made visible."));
        painter.drawText(QRectF(48, 312, width() - 96, 18), Qt::AlignRight,
                         QStringLiteral("READ-ONLY UI · FAIL-CLOSED DATA"));
    }

private:
    QString m_stage{QStringLiteral("Preparing the Frontier surface…")};
    int m_progress{6};
};

class FrontierWindow final : public QMainWindow
{
public:
    FrontierWindow(QString cliPath,
                   QString dataDir,
                   QString runtimeBin,
                   QString screenshotPath,
                   QString evidencePath,
                   bool exitAfterScreenshot)
        : m_cliPathDisplay(QDir::toNativeSeparators(cliPath)),
          m_poller(std::move(cliPath), std::move(dataDir), std::move(runtimeBin), this),
          m_screenshotPath(std::move(screenshotPath)),
          m_evidencePath(std::move(evidencePath)),
          m_exitAfterScreenshot(exitAfterScreenshot)
    {
        setWindowTitle(QStringLiteral("Gapcoin Frontier — Testnet"));
        resize(1280, 720);
        setMinimumSize(1120, 680);
        buildUi();
        applyStyle();

        m_poller.onSnapshot = [this](const Snapshot& snapshot) {
            render(snapshot);
            writeEvidence(snapshot);
            if (!m_screenshotPath.isEmpty() && !m_captureDone) {
                m_captureDone = true;
                QTimer::singleShot(450, this, [this] { capture(); });
            }
        };
        m_refreshTimer.setInterval(5000);
        connect(&m_refreshTimer, &QTimer::timeout, this, [this] { m_poller.refresh(); });
        m_refreshTimer.start();
        QTimer::singleShot(100, this, [this] { m_poller.refresh(); });
    }

private:
    void buildUi()
    {
        auto* root = new QWidget;
        root->setObjectName(QStringLiteral("root"));
        setCentralWidget(root);
        auto* shell = new QHBoxLayout(root);
        shell->setContentsMargins(0, 0, 0, 0);
        shell->setSpacing(0);

        auto* sidebar = new QFrame;
        sidebar->setObjectName(QStringLiteral("sidebar"));
        sidebar->setFixedWidth(228);
        auto* side = new QVBoxLayout(sidebar);
        side->setContentsMargins(25, 28, 22, 24);
        side->setSpacing(8);

        auto* brand = new QLabel(QStringLiteral("GAPCOIN"));
        brand->setObjectName(QStringLiteral("brand"));
        auto* frontier = new QLabel(QStringLiteral("FRONTIER / P0"));
        frontier->setObjectName(QStringLiteral("brandAccent"));
        side->addWidget(brand);
        side->addWidget(frontier);
        side->addSpacing(31);

        auto addNav = [this, side](const QString& text, int page) {
            auto* button = new QPushButton(text);
            button->setObjectName(QStringLiteral("navButton"));
            button->setCheckable(true);
            button->setAutoExclusive(true);
            if (page == 0) button->setChecked(true);
            connect(button, &QPushButton::clicked, this, [this, page] { m_pages->setCurrentIndex(page); });
            side->addWidget(button);
        };
        addNav(QStringLiteral("Overview"), 0);
        addNav(QStringLiteral("Network"), 1);
        addNav(QStringLiteral("Mining"), 2);
        side->addStretch();

        auto* walletOff = new QLabel(QStringLiteral("WALLET SURFACE OFF"));
        walletOff->setObjectName(QStringLiteral("walletOff"));
        walletOff->setAlignment(Qt::AlignCenter);
        side->addWidget(walletOff);
        auto* build = new QLabel(QStringLiteral("Qt Widgets · RPC boundary\nNo embedded node state"));
        build->setObjectName(QStringLiteral("sideNote"));
        build->setWordWrap(true);
        side->addWidget(build);
        shell->addWidget(sidebar);

        auto* main = new QWidget;
        auto* mainLayout = new QVBoxLayout(main);
        mainLayout->setContentsMargins(36, 25, 36, 25);
        mainLayout->setSpacing(17);

        auto* header = new QHBoxLayout;
        auto* titles = new QVBoxLayout;
        titles->setSpacing(2);
        auto* product = new QLabel(QStringLiteral("Frontier Testnet Console"));
        product->setObjectName(QStringLiteral("productTitle"));
        auto* subtitle = new QLabel(QStringLiteral("Authenticated chain telemetry · functional sandbox"));
        subtitle->setObjectName(QStringLiteral("subtitle"));
        titles->addWidget(product);
        titles->addWidget(subtitle);
        header->addLayout(titles);
        header->addStretch();
        m_observed = new QLabel(QStringLiteral("RPC probe pending"));
        m_observed->setObjectName(QStringLiteral("observed"));
        header->addWidget(m_observed);
        m_statusPill = new QLabel(QStringLiteral("  CONNECTING  "));
        m_statusPill->setObjectName(QStringLiteral("statusPending"));
        m_statusPill->setAlignment(Qt::AlignCenter);
        header->addWidget(m_statusPill);
        mainLayout->addLayout(header);

        m_pages = new QStackedWidget;
        m_pages->addWidget(buildOverview());
        m_pages->addWidget(buildNetwork());
        m_pages->addWidget(buildMining());
        mainLayout->addWidget(m_pages, 1);

        auto* provenance = new QFrame;
        provenance->setObjectName(QStringLiteral("provenance"));
        auto* provenanceLayout = new QVBoxLayout(provenance);
        provenanceLayout->setContentsMargins(12, 6, 12, 6);
        provenanceLayout->setSpacing(1);
        QString host = QSysInfo::machineHostName();
        if (host.isEmpty()) host = QProcessEnvironment::systemEnvironment().value(QStringLiteral("COMPUTERNAME"));
        auto* source = new QLabel(QStringLiteral("HOST  %1    ·    RPC SOURCE  %2")
                                      .arg(host.isEmpty() ? QStringLiteral("UNAVAILABLE") : host,
                                           m_cliPathDisplay));
        source->setObjectName(QStringLiteral("provenanceLine"));
        const QString selfHash = FileSha256(QCoreApplication::applicationFilePath());
        auto* executable = new QLabel(QStringLiteral("EXE SHA256  %1")
                                          .arg(selfHash.isEmpty() ? QStringLiteral("UNAVAILABLE") : selfHash));
        executable->setObjectName(QStringLiteral("provenanceLine"));
        source->setTextInteractionFlags(Qt::TextSelectableByMouse);
        executable->setTextInteractionFlags(Qt::TextSelectableByMouse);
        provenanceLayout->addWidget(source);
        provenanceLayout->addWidget(executable);
        mainLayout->addWidget(provenance);
        shell->addWidget(main, 1);
    }

    QWidget* buildOverview()
    {
        auto* page = new QWidget;
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(16);

        auto* hero = new QFrame;
        hero->setObjectName(QStringLiteral("hero"));
        auto* heroLayout = new QHBoxLayout(hero);
        heroLayout->setContentsMargins(25, 20, 25, 20);
        auto* copy = new QVBoxLayout;
        auto* kicker = new QLabel(QStringLiteral("CANONICAL NETWORK IDENTITY"));
        kicker->setObjectName(QStringLiteral("heroKicker"));
        m_genesis = new QLabel(QString::fromUtf8("Awaiting genesis fingerprint\u2026"));
        m_genesis->setObjectName(QStringLiteral("genesis"));
        m_genesis->setTextInteractionFlags(Qt::TextSelectableByMouse);
        m_genesisDetail = new QLabel(QStringLiteral("The client fails closed on a foreign testnet."));
        m_genesisDetail->setObjectName(QStringLiteral("heroDetail"));
        copy->addWidget(kicker);
        copy->addWidget(m_genesis);
        copy->addWidget(m_genesisDetail);
        heroLayout->addLayout(copy, 1);
        m_identityBadge = new QLabel(QStringLiteral("VERIFYING"));
        m_identityBadge->setObjectName(QStringLiteral("identityPending"));
        m_identityBadge->setAlignment(Qt::AlignCenter);
        heroLayout->addWidget(m_identityBadge);
        layout->addWidget(hero);

        auto* metrics = new QHBoxLayout;
        metrics->setSpacing(13);
        metrics->addWidget(Card(QStringLiteral("Chain height"), m_height, m_heightDetail));
        metrics->addWidget(Card(QStringLiteral("Headers"), m_headers, m_headersDetail));
        metrics->addWidget(Card(QStringLiteral("Peers"), m_peers, m_peersDetail));
        metrics->addWidget(Card(QStringLiteral("Verification"), m_sync, m_syncDetail));
        layout->addLayout(metrics);

        auto* lower = new QHBoxLayout;
        lower->setSpacing(13);
        auto* mining = new QFrame;
        mining->setObjectName(QStringLiteral("panel"));
        auto* miningLayout = new QVBoxLayout(mining);
        miningLayout->setContentsMargins(21, 18, 21, 17);
        miningLayout->addWidget(SectionTitle(QStringLiteral("Consensus experiment")));
        m_workProfile = new QLabel(QString::fromUtf8("\u2014"));
        m_workProfile->setObjectName(QStringLiteral("panelValue"));
        m_workProfile->setWordWrap(true);
        m_minerStatus = new QLabel(QStringLiteral("Mining RPC unavailable"));
        m_minerStatus->setObjectName(QStringLiteral("panelDetail"));
        m_minerStatus->setWordWrap(true);
        miningLayout->addWidget(m_workProfile);
        miningLayout->addWidget(m_minerStatus);
        miningLayout->addStretch();
        lower->addWidget(mining, 3);

        auto* vault = new QFrame;
        vault->setObjectName(QStringLiteral("panel"));
        auto* vaultLayout = new QVBoxLayout(vault);
        vaultLayout->setContentsMargins(21, 18, 21, 17);
        vaultLayout->addWidget(SectionTitle(QStringLiteral("Scientific result vault")));
        m_vaultStatus = new QLabel(QStringLiteral("CHECKING RPC SURFACE"));
        m_vaultStatus->setObjectName(QStringLiteral("panelValue"));
        m_vaultDetail = new QLabel(QStringLiteral("No count is shown until the daemon exposes an authoritative endpoint."));
        m_vaultDetail->setObjectName(QStringLiteral("panelDetail"));
        m_vaultDetail->setWordWrap(true);
        vaultLayout->addWidget(m_vaultStatus);
        vaultLayout->addWidget(m_vaultDetail);
        vaultLayout->addStretch();
        lower->addWidget(vault, 2);
        layout->addLayout(lower, 1);
        return page;
    }

    QWidget* buildNetwork()
    {
        auto* page = new QWidget;
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(14);
        layout->addWidget(SectionTitle(QStringLiteral("Network boundary")));
        auto* row = new QHBoxLayout;
        row->setSpacing(13);
        row->addWidget(Card(QStringLiteral("Network active"), m_networkActive, m_networkActiveDetail));
        row->addWidget(Card(QStringLiteral("Connections"), m_connections, m_connectionsDetail));
        row->addWidget(Card(QStringLiteral("Protocol"), m_protocol, m_protocolDetail));
        layout->addLayout(row);
        auto* panel = new QFrame;
        panel->setObjectName(QStringLiteral("panel"));
        auto* panelLayout = new QVBoxLayout(panel);
        panelLayout->setContentsMargins(24, 21, 24, 21);
        panelLayout->addWidget(SectionTitle(QStringLiteral("Node identity")));
        m_subversion = new QLabel(QString::fromUtf8("\u2014"));
        m_subversion->setObjectName(QStringLiteral("largeMono"));
        m_bestBlock = new QLabel(QStringLiteral("Best block unavailable"));
        m_bestBlock->setObjectName(QStringLiteral("panelDetail"));
        m_bestBlock->setTextInteractionFlags(Qt::TextSelectableByMouse);
        panelLayout->addWidget(m_subversion);
        panelLayout->addWidget(m_bestBlock);
        panelLayout->addStretch();
        layout->addWidget(panel, 1);
        return page;
    }

    QWidget* buildMining()
    {
        auto* page = new QWidget;
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(14);
        layout->addWidget(SectionTitle(QStringLiteral("Mining service")));
        auto* row = new QHBoxLayout;
        row->setSpacing(13);
        row->addWidget(Card(QStringLiteral("Daemon status"), m_minerService, m_minerServiceDetail));
        row->addWidget(Card(QStringLiteral("Required merit Q48"), m_difficulty, m_difficultyDetail));
        row->addWidget(Card(QStringLiteral("Mempool tx"), m_pooledTx, m_pooledTxDetail));
        layout->addLayout(row);
        auto* panel = new QFrame;
        panel->setObjectName(QStringLiteral("panel"));
        auto* panelLayout = new QVBoxLayout(panel);
        panelLayout->setContentsMargins(24, 21, 24, 21);
        panelLayout->addWidget(SectionTitle(QStringLiteral("Declared security boundary")));
        m_securityStatus = new QLabel(QStringLiteral("Mining RPC unavailable"));
        m_securityStatus->setObjectName(QStringLiteral("largeMono"));
        m_securityStatus->setWordWrap(true);
        auto* warning = new QLabel(QStringLiteral("Functional telemetry is not scientific yield, physical hashrate, or a calibrated security claim."));
        warning->setObjectName(QStringLiteral("panelDetail"));
        warning->setWordWrap(true);
        panelLayout->addWidget(m_securityStatus);
        panelLayout->addWidget(warning);
        panelLayout->addStretch();
        layout->addWidget(panel, 1);
        return page;
    }

    void render(const Snapshot& snapshot)
    {
        m_observed->setText(QStringLiteral("Observed %1 UTC")
                                .arg(snapshot.observedUtc.toString(QStringLiteral("HH:mm:ss"))));
        if (snapshot.authoritative()) {
            m_statusPill->setObjectName(QStringLiteral("statusLive"));
            m_statusPill->setText(QStringLiteral("  TESTNET LIVE  "));
        } else {
            m_statusPill->setObjectName(QStringLiteral("statusError"));
            m_statusPill->setText(QStringLiteral("  RPC UNAVAILABLE  "));
        }
        m_statusPill->style()->unpolish(m_statusPill);
        m_statusPill->style()->polish(m_statusPill);

        if (snapshot.identityAccepted) {
            m_genesis->setText(snapshot.genesis.text.toLower());
            m_genesisDetail->setText(QStringLiteral("Frontier testnet v0 · chain '%1' · exact genesis match")
                                         .arg(JsonText(snapshot.blockchain.object, "chain")));
            m_identityBadge->setObjectName(QStringLiteral("identityOk"));
            m_identityBadge->setText(QStringLiteral("IDENTITY MATCH"));
        } else {
            m_genesis->setText(QStringLiteral("Chain identity withheld"));
            m_genesisDetail->setText(snapshot.identityError);
            m_identityBadge->setObjectName(QStringLiteral("identityBad"));
            m_identityBadge->setText(QStringLiteral("REJECTED"));
        }
        m_identityBadge->style()->unpolish(m_identityBadge);
        m_identityBadge->style()->polish(m_identityBadge);

        if (snapshot.identityAccepted && snapshot.blockchain.ok) {
            setMetric(m_height,
                      m_heightDetail,
                      JsonInteger(snapshot.blockchain.object, "blocks"),
                      QStringLiteral("Authenticated active chain"));
            setMetric(m_headers,
                      m_headersDetail,
                      JsonInteger(snapshot.blockchain.object, "headers"),
                      QStringLiteral("Header index"));
            const QJsonValue progress = snapshot.blockchain.object.value(QStringLiteral("verificationprogress"));
            const QString sync = progress.isDouble()
                                     ? QString::number(progress.toDouble() * 100.0, 'f', 2) + QLatin1Char('%')
                                     : QString{};
            setMetric(m_sync, m_syncDetail, sync, QStringLiteral("RPC verification progress"));
            m_bestBlock->setText(QStringLiteral("Best block  %1")
                                     .arg(JsonText(snapshot.blockchain.object, "bestblockhash")));
        } else {
            unavailable(m_height, m_heightDetail, snapshot.blockchain.error);
            unavailable(m_headers, m_headersDetail, snapshot.blockchain.error);
            unavailable(m_sync, m_syncDetail, snapshot.blockchain.error);
            m_bestBlock->setText(QStringLiteral("Best block withheld: chain identity not authenticated"));
        }

        if (snapshot.identityAccepted && snapshot.network.ok) {
            const QString connections = JsonInteger(snapshot.network.object, "connections");
            setMetric(m_peers, m_peersDetail, connections, QStringLiteral("Inbound + outbound RPC count"));
            setMetric(m_connections, m_connectionsDetail, connections, QStringLiteral("Live peer count"));
            setMetric(m_networkActive,
                      m_networkActiveDetail,
                      JsonText(snapshot.network.object, "networkactive").toUpper(),
                      QStringLiteral("Daemon P2P capability"));
            setMetric(m_protocol,
                      m_protocolDetail,
                      JsonInteger(snapshot.network.object, "protocolversion"),
                      QStringLiteral("Negotiation version"));
            m_subversion->setText(JsonText(snapshot.network.object, "subversion"));
        } else {
            unavailable(m_peers, m_peersDetail, snapshot.network.error);
            unavailable(m_connections, m_connectionsDetail, snapshot.network.error);
            unavailable(m_networkActive, m_networkActiveDetail, snapshot.network.error);
            unavailable(m_protocol, m_protocolDetail, snapshot.network.error);
            m_subversion->setText(QStringLiteral("Network RPC unavailable"));
        }

        if (snapshot.identityAccepted && snapshot.mining.ok) {
            const QString profile = JsonText(snapshot.mining.object, "work_profile");
            const QString miner = JsonText(snapshot.mining.object, "frontier_miner_status");
            const QString security = JsonText(snapshot.mining.object, "frontier_security_status");
            m_workProfile->setText(profile.isEmpty() ? QStringLiteral("WORK PROFILE NOT EXPOSED") : profile);
            m_minerStatus->setText(miner.isEmpty() ? QStringLiteral("Miner status field not exposed") : miner);
            const QString service = miner == QLatin1String("builtin-unified-service-not-yet-active")
                                        ? QStringLiteral("NOT ACTIVE")
                                        : (miner.isEmpty() ? QString{} : QStringLiteral("DECLARED"));
            setMetric(m_minerService, m_minerServiceDetail, service, miner);
            setMetric(m_difficulty,
                      m_difficultyDetail,
                      JsonText(snapshot.mining.object, "required_merit_q48"),
                      QStringLiteral("Exact daemon field, not scientific yield"));
            setMetric(m_pooledTx,
                      m_pooledTxDetail,
                      JsonInteger(snapshot.mining.object, "pooledtx"),
                      QStringLiteral("Transactions awaiting template"));
            m_securityStatus->setText(security.isEmpty() ? QStringLiteral("Security status field not exposed") : security);
        } else {
            m_workProfile->setText(QStringLiteral("MINING RPC UNAVAILABLE"));
            m_minerStatus->setText(snapshot.mining.error);
            unavailable(m_minerService, m_minerServiceDetail, snapshot.mining.error);
            unavailable(m_difficulty, m_difficultyDetail, snapshot.mining.error);
            unavailable(m_pooledTx, m_pooledTxDetail, snapshot.mining.error);
            m_securityStatus->setText(QStringLiteral("Mining RPC unavailable"));
        }

        if (snapshot.help.ok) {
            const bool exposed = snapshot.help.text.contains(QStringLiteral("vault"), Qt::CaseInsensitive);
            m_vaultStatus->setText(exposed ? QStringLiteral("RPC EXPOSED") : QStringLiteral("NOT EXPOSED BY DAEMON"));
            m_vaultDetail->setText(
                exposed
                    ? QStringLiteral("A vault command appears in the daemon help surface; integration is pending.")
                    : QStringLiteral("The live daemon help contains no vault RPC. No fabricated count is displayed."));
        } else {
            m_vaultStatus->setText(QStringLiteral("RPC SURFACE UNKNOWN"));
            m_vaultDetail->setText(snapshot.help.error);
        }
    }

    static void setMetric(QLabel* value, QLabel* detail, const QString& text, const QString& note)
    {
        if (text.isEmpty()) {
            unavailable(value, detail, QStringLiteral("Field not exposed by this daemon"));
            return;
        }
        value->setText(text);
        detail->setText(note);
    }

    static void unavailable(QLabel* value, QLabel* detail, const QString& reason)
    {
        value->setText(QStringLiteral("UNAVAILABLE"));
        detail->setText(reason.isEmpty() ? QStringLiteral("No authoritative RPC value") : reason);
    }

    void writeEvidence(const Snapshot& snapshot)
    {
        if (m_evidencePath.isEmpty() || m_evidenceWritten) return;
        QFile file(m_evidencePath);
        if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly)) return;
        const QByteArray bytes = QJsonDocument(snapshot.evidence()).toJson(QJsonDocument::Indented);
        if (file.write(bytes) == bytes.size() && file.flush()) m_evidenceWritten = true;
    }

    void capture()
    {
        QFileInfo target(m_screenshotPath);
        if (!target.absoluteDir().exists() || QFile::exists(m_screenshotPath)) {
            if (m_exitAfterScreenshot) QApplication::exit(4);
            return;
        }
        const bool saved = grab().save(m_screenshotPath, "PNG");
        if (m_exitAfterScreenshot) QApplication::exit(saved ? 0 : 5);
    }

    void applyStyle()
    {
        qApp->setStyleSheet(QStringLiteral(R"CSS(
            * { font-family: "Segoe UI", sans-serif; }
            QWidget#root { background: #08101f; color: #eef4ff; }
            QFrame#sidebar { background: #070c17; border-right: 1px solid #17223b; }
            QLabel#brand { color: #f4f8ff; font-size: 23px; font-weight: 800; letter-spacing: 3px; }
            QLabel#brandAccent { color: #47dfc3; font-size: 12px; font-weight: 700; letter-spacing: 2px; }
            QPushButton#navButton { color: #8290aa; background: transparent; border: none; border-radius: 8px; padding: 11px 13px; text-align: left; font-size: 13px; font-weight: 600; }
            QPushButton#navButton:hover { color: #d9e5fa; background: #101a2c; }
            QPushButton#navButton:checked { color: #f4f8ff; background: #13233a; border-left: 3px solid #47dfc3; }
            QLabel#walletOff { color: #99a8c1; background: #101827; border: 1px solid #24314a; border-radius: 6px; padding: 8px; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
            QLabel#sideNote { color: #5f6d85; font-size: 10px; line-height: 1.4; margin-top: 7px; }
            QLabel#productTitle { color: #f4f8ff; font-size: 21px; font-weight: 700; }
            QLabel#subtitle, QLabel#observed { color: #76859f; font-size: 11px; }
            QLabel#statusPending, QLabel#statusLive, QLabel#statusError { border-radius: 12px; padding: 6px 11px; font-size: 10px; font-weight: 800; letter-spacing: 1px; margin-left: 12px; }
            QLabel#statusPending { color: #f8c966; background: #32280f; border: 1px solid #5c491b; }
            QLabel#statusLive { color: #55e5c9; background: #0b2a27; border: 1px solid #1c574d; }
            QLabel#statusError { color: #ff8792; background: #32151d; border: 1px solid #652634; }
            QFrame#hero { background: #0f1b2e; border: 1px solid #233956; border-radius: 12px; }
            QLabel#heroKicker, QLabel#eyebrow { color: #5d708e; font-size: 9px; font-weight: 800; letter-spacing: 1px; }
            QLabel#genesis { color: #eaf4ff; font-family: "Cascadia Mono", "Consolas", monospace; font-size: 13px; font-weight: 600; }
            QLabel#heroDetail, QLabel#metricDetail, QLabel#panelDetail { color: #72829d; font-size: 10px; }
            QLabel#identityPending, QLabel#identityOk, QLabel#identityBad { border-radius: 6px; min-width: 104px; padding: 9px 11px; font-size: 9px; font-weight: 800; letter-spacing: 1px; }
            QLabel#identityPending { color: #f8c966; background: #2e260f; border: 1px solid #66521e; }
            QLabel#identityOk { color: #55e5c9; background: #0b2a27; border: 1px solid #1f5d51; }
            QLabel#identityBad { color: #ff8792; background: #32151d; border: 1px solid #652634; }
            QFrame#metricCard, QFrame#panel { background: #0d1728; border: 1px solid #1b2a42; border-radius: 10px; }
            QFrame#provenance { background: #0a1322; border: 1px solid #17253a; border-radius: 7px; }
            QLabel#provenanceLine { color: #687995; font-family: "Cascadia Mono", "Consolas", monospace; font-size: 8px; }
            QLabel#metricValue { color: #f5f9ff; font-size: 25px; font-weight: 750; }
            QLabel#sectionTitle { color: #aab9cf; font-size: 11px; font-weight: 750; letter-spacing: 1px; }
            QLabel#panelValue { color: #4ddfc4; font-family: "Cascadia Mono", "Consolas", monospace; font-size: 13px; font-weight: 650; }
            QLabel#largeMono { color: #dce9fa; font-family: "Cascadia Mono", "Consolas", monospace; font-size: 16px; font-weight: 650; }
            QStackedWidget { background: transparent; }
        )CSS"));
    }

    QString m_cliPathDisplay;
    RpcPoller m_poller;
    QTimer m_refreshTimer;
    QStackedWidget* m_pages{};
    QLabel* m_statusPill{};
    QLabel* m_observed{};
    QLabel* m_genesis{};
    QLabel* m_genesisDetail{};
    QLabel* m_identityBadge{};
    QLabel* m_height{};
    QLabel* m_heightDetail{};
    QLabel* m_headers{};
    QLabel* m_headersDetail{};
    QLabel* m_peers{};
    QLabel* m_peersDetail{};
    QLabel* m_sync{};
    QLabel* m_syncDetail{};
    QLabel* m_workProfile{};
    QLabel* m_minerStatus{};
    QLabel* m_vaultStatus{};
    QLabel* m_vaultDetail{};
    QLabel* m_networkActive{};
    QLabel* m_networkActiveDetail{};
    QLabel* m_connections{};
    QLabel* m_connectionsDetail{};
    QLabel* m_protocol{};
    QLabel* m_protocolDetail{};
    QLabel* m_subversion{};
    QLabel* m_bestBlock{};
    QLabel* m_minerService{};
    QLabel* m_minerServiceDetail{};
    QLabel* m_difficulty{};
    QLabel* m_difficultyDetail{};
    QLabel* m_pooledTx{};
    QLabel* m_pooledTxDetail{};
    QLabel* m_securityStatus{};
    QString m_screenshotPath;
    QString m_evidencePath;
    bool m_exitAfterScreenshot{false};
    bool m_captureDone{false};
    bool m_evidenceWritten{false};
};

enum class FrontierDeviceControlStatus {
    Idle,
    Pending,
    Applied,
    Rejected,
};

enum class FrontierDeviceBudgetKind {
    CpuThreads,
    GpuPowerWorkShare,
};

struct FrontierDeviceControlCommand {
    QString requestId;
    QString deviceId;
    FrontierDeviceBudgetKind budgetKind{FrontierDeviceBudgetKind::GpuPowerWorkShare};
    bool enabled{true};
    int budgetPercent{100};
    QDateTime requestedUtc;
};

class ObservatoryCanvas final : public QWidget
{
public:
    ObservatoryCanvas(QString cliPath, QWidget* parent = nullptr, bool legacyR4Mode = false)
        : QWidget(parent),
          m_cliPath(QDir::toNativeSeparators(std::move(cliPath))),
          m_executableHash(FileSha256(QCoreApplication::applicationFilePath())),
          m_logo(QStringLiteral(":/frontier/app-icon.png")),
          m_legacyR4Mode(legacyR4Mode)
    {
        if (m_legacyR4Mode) {
            m_difficultyMode = new HorizonDifficultyMode(HorizonDifficulty::Coin::Gapcoin, this);
            m_difficultyMode->graph()->setSource(QStringLiteral("gapcoin-wallet-observations-v1"),
                QStringLiteral("Gapcoin wallet RPC getmininginfo.difficulty (observation UTC) + getblock.difficulty (block UTC). Native RPC values; no miner merit substituted."),
                QStringLiteral("WALLET OBSERVATIONS · all loaded samples · block/observation UTC · earlier coverage may be missing"));
        }
        // The historical Horizon screen opens on chronology; the newer
        // Frontier scientific screen opens on physical gap length.  Both
        // meanings stay available through the explicit axis switch.
        m_graphXAxisMode = legacyR4Mode ? FrontierGraphXAxis::Time
                                        : FrontierGraphXAxis::Length;
        // Horizon is a persistent observatory: before the first new run,
        // CURRENT is empty while the archive and LATEST GAP tile describe
        // history. Open the legacy/Diamond surface on that same dataset.
        m_showFullHistory = legacyR4Mode;
        m_host = QSysInfo::machineHostName();
        if (m_host.isEmpty()) {
            m_host = QProcessEnvironment::systemEnvironment().value(QStringLiteral("COMPUTERNAME"));
        }
        setFocusPolicy(Qt::StrongFocus);
        setMouseTracking(true);
        setCursor(Qt::CrossCursor);
        QSettings settings;
        settings.beginGroup(QStringLiteral("frontier/device-card-collapsed-v3"));
        for (const QString& deviceId : settings.childKeys()) {
            m_collapsedDevices.insert(deviceId, settings.value(deviceId, true).toBool());
        }
        settings.endGroup();
        // Keep the render clock independent from telemetry without burning a
        // logical CPU on full dashboard/history repaints. Eight frames/s is
        // enough for both active and quiet states; the phase step below is
        // time-normalized, so cadence never changes represented search speed.
        m_animation.setInterval(125);
        connect(&m_animation, &QTimer::timeout, this, [this] {
            // A34: hidden presentation has no animation work. Resource/miner
            // telemetry owns separate timers and stays live for active devices.
            if (!isVisible()) return;
            // Render cadence is fixed and independent from all telemetry
            // processes.  Only the phase velocity follows real emitted work,
            // through a smoothed logarithmic projection: a large throughput
            // change is perceptible without turning the visualization into a
            // strobe or making repaint cost data-dependent.
            double workPerSecond = 0.0;
            bool minerActive = false;
            const auto includeLane = [&workPerSecond, &minerActive](
                                         const FrontierTelemetrySnapshot& lane) {
                if (!minerLaneLive(lane)) return;
                minerActive = true;
                const auto workRate = FrontierFirstPositiveProducerRate(
                    {lane.gapPairsWindowPerSecond, lane.epochGapPairsPerSecond,
                     lane.gapPairsTestedPerSecond, lane.powmPerSecond});
                if (workRate) workPerSecond += *workRate;
            };
            if (m_hasTelemetry) includeLane(m_telemetry);
            if (m_hasSecondaryTelemetry) includeLane(m_secondaryTelemetry);
            for (auto iterator = m_additionalTelemetry.cbegin();
                 iterator != m_additionalTelemetry.cend(); ++iterator) {
                includeLane(iterator.value());
            }
            const int desiredRenderIntervalMs = 125;
            if (m_animation.interval() != desiredRenderIntervalMs) {
                m_animation.setInterval(desiredRenderIntervalMs);
            }
            double target = std::clamp(std::log10(1.0 + workPerSecond) / 6.0, 0.0, 1.0);
            if (workPerSecond <= 0.0 && m_hasResourceTelemetry) {
                double peakUtilization = 0.0;
                for (const FrontierResourceDevice& device : m_resourceTelemetry.devices) {
                    peakUtilization = std::max(
                        peakUtilization, device.utilizationPercent.value_or(0.0));
                }
                target = std::clamp(peakUtilization / 285.0, 0.0, 0.35);
            }
            m_activityAnimationRatio += (target - m_activityAnimationRatio) * 0.075;
            const double elapsedScale = desiredRenderIntervalMs / 33.0;
            const double phaseStep =
                (0.0022 + 0.0218 * m_activityAnimationRatio) * elapsedScale;
            m_phase = std::fmod(m_phase + phaseStep, 1.0);
            update();
        });
        m_animation.start();
    }

    ~ObservatoryCanvas() override
    {
        // Do not leave a worker callback racing the QWidget's member teardown.
        // stop() drops obsolete pending work and joins the one bounded worker
        // before QObject destruction begins.
        m_graphProjectionWorker.stop();
    }

    QImage graphControlQaImage(const QSize& size) {
        // Actual Golden graph painter; no RPC, journals, controllers or miners.
        QImage image(size,QImage::Format_ARGB32_Premultiplied);image.fill(QColor("#02131a"));
        QPainter painter(&image);painter.setRenderHint(QPainter::Antialiasing);
        drawCandidatePlot(painter,QRectF(QPointF(),QSizeF(size)));
        return image;
    }

    void setSnapshot(const Snapshot& snapshot)
    {
        m_snapshot = snapshot;
        m_hasSnapshot = true;
        update();
    }

    void setTelemetrySnapshot(const FrontierTelemetrySnapshot& snapshot, bool secondary = false)
    {
        if (m_legacyR4Mode && snapshot.sourceMode == QLatin1String("live") &&
            !snapshot.runId.isEmpty() && snapshot.observedUtc.isValid() &&
            snapshot.state != QLatin1String("stopped") &&
            snapshot.state != QLatin1String("failed")) {
            const qint64 observedMs = snapshot.observedUtc.toUTC().toMSecsSinceEpoch();
            auto iterator = m_legacyRunStartedUtcMs.find(snapshot.runId);
            if (iterator == m_legacyRunStartedUtcMs.end()) {
                m_legacyRunStartedUtcMs.insert(snapshot.runId, observedMs);
                m_lastLegacyRunStartedUtcMs = observedMs;
            } else {
                *iterator = std::min(*iterator, observedMs);
            }
        }
        recordLaneSample(snapshot, secondary);
        if (secondary) {
            m_secondaryTelemetry = snapshot;
            m_hasSecondaryTelemetry = true;
        } else {
            m_telemetry = snapshot;
            m_hasTelemetry = true;
        }
        update();
    }

    void setAdditionalTelemetrySnapshot(const QString& stableId,
                                        const FrontierTelemetrySnapshot& snapshot)
    {
        if (stableId.isEmpty()) return;
        if (m_legacyR4Mode && snapshot.sourceMode == QLatin1String("live") &&
            !snapshot.runId.isEmpty() && snapshot.observedUtc.isValid() &&
            snapshot.state != QLatin1String("stopped") &&
            snapshot.state != QLatin1String("failed")) {
            const qint64 observedMs = snapshot.observedUtc.toUTC().toMSecsSinceEpoch();
            auto iterator = m_legacyRunStartedUtcMs.find(snapshot.runId);
            if (iterator == m_legacyRunStartedUtcMs.end()) {
                m_legacyRunStartedUtcMs.insert(snapshot.runId, observedMs);
                m_lastLegacyRunStartedUtcMs = observedMs;
            } else {
                *iterator = std::min(*iterator, observedMs);
            }
        }
        m_additionalTelemetry.insert(stableId, snapshot);
        update();
    }

    void setVerifierTelemetrySnapshot(const FrontierTelemetrySnapshot& snapshot)
    {
        m_verifierTelemetry = snapshot;
        m_hasVerifierTelemetry = true;
        update();
    }

    void beginGraphDataBatch()
    {
        ++m_graphDataBatchDepth;
    }

    void endGraphDataBatch()
    {
        if (m_graphDataBatchDepth <= 0) return;
        --m_graphDataBatchDepth;
        if (m_graphDataBatchDepth != 0) return;
        if (m_graphDataBatchNeedsSort) {
            std::stable_sort(m_candidates.begin(), m_candidates.end(),
                             [](const CandidatePoint& a, const CandidatePoint& b) {
                if (a.observedUtc == b.observedUtc) return a.eventId < b.eventId;
                return a.observedUtc < b.observedUtc;
            });
            rebuildCandidateIndex();
            m_graphDataBatchNeedsSort = false;
        }
        if (m_graphDataBatchDirty) {
            m_graphDataBatchDirty = false;
            ++m_graphProjectionGeneration;
            update();
        }
        if (!m_resolvingPendingGapEvents && !m_pendingGapEvents.isEmpty()) {
            requestPendingGapDifficultyRange();
        }
    }

    void markGraphDataChanged()
    {
        if (m_graphDataBatchDepth > 0) {
            m_graphDataBatchDirty = true;
            return;
        }
        ++m_graphProjectionGeneration;
        update();
    }

    void addGapEvent(const FrontierGapEvent& event, bool secondary = false)
    {
        bool gapOk = false;
        bool meritOk = false;
        // Exact receipts upgrade the graph coordinate in every view.  Legacy
        // probable events retain their declared candidate gap, but proof state
        // remains explicit; chronology is metadata and never an X coordinate.
        const QString graphGap = !event.exactGap.isEmpty() ? event.exactGap : event.gap;
        const double gap = graphGap.toDouble(&gapOk);
        const double merit = event.merit.toDouble(&meritOk);
        if (!gapOk || !meritOk || gap <= 0.0 || merit <= 0.0 || !event.observedUtc.isValid()) return;
        // Archive and producer telemetry remain lossless.  An exact durable
        // result also stays visible while authenticated historical difficulty
        // is loading or temporarily unavailable.  It is target-pending, never
        // claimed network-eligible, and the dynamic projection removes it only
        // if a later authenticated target proves it below the boundary.
        const FrontierGapGraphIngestionDecision graphDecision =
            FrontierClassifyGapGraphProjection(
                event.meritQ48.toStdString(), event.networkTargetQ48.toStdString(),
                merit, applicableNetworkDifficulty(event.observedUtc));
        const QString pendingKey = pendingGapEventKey(event, secondary);
        if (graphDecision == FrontierGapGraphIngestionDecision::AwaitNetworkDifficulty) {
            rememberPendingGapEvent(pendingKey, event, secondary);
        } else {
            m_pendingGapEvents.remove(pendingKey);
            if (graphDecision ==
                FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty) return;
        }

        CandidatePoint point;
        point.sequence = event.sequence;
        point.gap = gap;
        point.merit = merit;
        point.meritQ48 = event.meritQ48;
        point.networkTargetQ48 = event.networkTargetQ48;
        point.status = event.proofState.isEmpty() ? QStringLiteral("UNVERIFIED")
                                                  : event.proofState;
        point.terminalDisposition = m_candidateTerminalDispositions.value(
            event.candidateId.trimmed().toLower());
        point.left = event.endpointLeft;
        point.right = event.endpointRight;
        point.leftGlobalIndex = event.leftGlobalIndex;
        point.rightGlobalIndex = event.rightGlobalIndex;
        point.segment = event.segment;
        point.lane = secondary ? QStringLiteral("B") : QStringLiteral("A");
        point.runId = event.runId;
        point.domainId = event.domainId;
        point.candidateId = event.candidateId;
        if (!event.networkOutcome.trimmed().isEmpty()) {
            point.networkOutcome = event.networkOutcome.trimmed().toLower();
            point.networkOutcomeUtc = event.observedUtc.toUTC();
        }
        const auto savedOutcome = m_gapNetworkOutcomes.constFind(
            gapNetworkOutcomeKey(point.runId, point.candidateId));
        if (savedOutcome != m_gapNetworkOutcomes.cend()) {
            point.networkOutcome = savedOutcome->first;
            point.networkOutcomeUtc = savedOutcome->second;
        }
        if (point.terminalDisposition.isEmpty() && candidateRejectedOrStale(point)) {
            point.terminalDisposition = point.networkOutcome.toLower().contains(
                QStringLiteral("stale")) ? QStringLiteral("STALE") : QStringLiteral("REJECTED");
        }
        point.blockHeight = event.blockHeight;
        point.blockHash = event.blockHash;
        point.certificateKind = event.certificateKind;
        point.certificateSha256 = event.certificateSha256;
        point.numberBits = event.numberBits;
        point.computeShift = event.computeShift;
        point.verifiedUtc = event.verifiedUtc.toUTC();
        const FrontierTelemetrySnapshot* sourceLane = secondary
            ? &m_secondaryTelemetry : &m_telemetry;
        if (sourceLane->runId != event.runId) {
            for (auto iterator = m_additionalTelemetry.cbegin();
                 iterator != m_additionalTelemetry.cend(); ++iterator) {
                if (iterator->runId == event.runId ||
                    (!event.gpuUuid.isEmpty() && iterator->gpuUuid.compare(
                         event.gpuUuid, Qt::CaseInsensitive) == 0)) {
                    sourceLane = &iterator.value();
                    break;
                }
            }
        }
        if (sourceLane->runId == event.runId) {
            point.deviceName = sourceLane->gpuName;
            point.deviceId = event.gpuUuid.isEmpty() ? sourceLane->gpuUuid : event.gpuUuid;
            if (!point.numberBits) point.numberBits = sourceLane->numberBits;
            if (!point.computeShift) point.computeShift = sourceLane->computeShift;
        } else if (!event.gpuUuid.isEmpty()) {
            point.deviceId = event.gpuUuid;
        }
        point.observedUtc = event.observedUtc.toUTC();
        const QString stableMaterial = QStringLiteral("%1|%2|%3|%4|%5|%6|%7|%8|%9")
                                           .arg(point.lane,
                                                point.runId,
                                                point.observedUtc.toString(Qt::ISODateWithMs),
                                                graphGap,
                                                event.merit,
                                                point.left,
                                                point.right,
                                                point.leftGlobalIndex,
                                                point.rightGlobalIndex);
        point.eventId = QString::fromLatin1(
            QCryptographicHash::hash(stableMaterial.toUtf8(), QCryptographicHash::Sha256)
                .toHex().left(16));
        // A duplicate may still upgrade proof metadata, merit or chronology.
        // Publication is coalesced when a history chunk is being admitted.
        const qsizetype duplicateIndex = findCandidateIndex(point);
        if (duplicateIndex >= 0) {
            CandidatePoint* duplicate = &m_candidates[static_cast<std::size_t>(duplicateIndex)];
            if (duplicate->deviceId.isEmpty() && !point.deviceId.isEmpty()) {
                duplicate->deviceId = point.deviceId;
                duplicate->deviceName = point.deviceName;
                duplicate->lane = point.lane;
            }
            if (duplicate->meritQ48.isEmpty() && !point.meritQ48.isEmpty()) {
                duplicate->meritQ48 = point.meritQ48;
            }
            if (duplicate->networkTargetQ48.isEmpty() && !point.networkTargetQ48.isEmpty()) {
                duplicate->networkTargetQ48 = point.networkTargetQ48;
            }
            if (candidateRejectedOrStale(point) || duplicate->networkOutcome.isEmpty()) {
                if (!point.networkOutcome.isEmpty()) {
                    duplicate->networkOutcome = point.networkOutcome;
                    duplicate->networkOutcomeUtc = point.networkOutcomeUtc;
                    if (duplicate->terminalDisposition.isEmpty()) {
                        duplicate->terminalDisposition = point.terminalDisposition;
                    }
                }
            }
            if (duplicate->terminalDisposition.isEmpty() &&
                !point.terminalDisposition.isEmpty()) {
                duplicate->terminalDisposition = point.terminalDisposition;
                duplicate->proofTransitionAtMs = QDateTime::currentMSecsSinceEpoch();
            }
            const FrontierProofTimelineTimes mergedTimes = FrontierMergeProofTimelineTimes(
                {duplicate->observedUtc.isValid()
                     ? duplicate->observedUtc.toMSecsSinceEpoch() : -1,
                 duplicate->verifiedUtc.isValid()
                     ? duplicate->verifiedUtc.toMSecsSinceEpoch() : -1},
                {point.observedUtc.isValid() ? point.observedUtc.toMSecsSinceEpoch() : -1,
                 point.verifiedUtc.isValid() ? point.verifiedUtc.toMSecsSinceEpoch() : -1});
            const bool discoveryChanged = mergedTimes.discoveredUtcMs >= 0 &&
                duplicate->observedUtc.toMSecsSinceEpoch() != mergedTimes.discoveredUtcMs;
            if (mergedTimes.discoveredUtcMs >= 0) {
                duplicate->observedUtc = QDateTime::fromMSecsSinceEpoch(
                    mergedTimes.discoveredUtcMs, QTimeZone::UTC);
            }
            if (mergedTimes.verifiedUtcMs >= 0) {
                duplicate->verifiedUtc = QDateTime::fromMSecsSinceEpoch(
                    mergedTimes.verifiedUtcMs, QTimeZone::UTC);
            }
            if (FrontierProofRevisionDominates(duplicate->status.toStdString(),
                                               point.status.toStdString())) {
                duplicate->status = point.status;
                duplicate->gap = point.gap;
                duplicate->merit = point.merit;
                duplicate->left = point.left;
                duplicate->right = point.right;
                duplicate->certificateKind = point.certificateKind;
                duplicate->certificateSha256 = point.certificateSha256;
                duplicate->candidateId = point.candidateId;
                duplicate->proofTransitionAtMs = QDateTime::currentMSecsSinceEpoch();
                if (point.numberBits) duplicate->numberBits = point.numberBits;
                if (point.computeShift) duplicate->computeShift = point.computeShift;
            }
            if (discoveryChanged && m_graphDataBatchDepth > 0) {
                indexCandidate(*duplicate, duplicateIndex);
                m_graphDataBatchNeedsSort = true;
            } else if (discoveryChanged) {
                std::stable_sort(m_candidates.begin(), m_candidates.end(),
                                 [](const CandidatePoint& a, const CandidatePoint& b) {
                    if (a.observedUtc == b.observedUtc) return a.eventId < b.eventId;
                    return a.observedUtc < b.observedUtc;
                });
                rebuildCandidateIndex();
            } else {
                indexCandidate(*duplicate, duplicateIndex);
            }
            markGraphDataChanged();
            return;
        }
        point.appendedAtMs = QDateTime::currentMSecsSinceEpoch();
        point.proofTransitionAtMs = point.appendedAtMs;
        const auto chronologicalLess = [](const CandidatePoint& a, const CandidatePoint& b) {
            if (a.observedUtc == b.observedUtc) return a.eventId < b.eventId;
            return a.observedUtc < b.observedUtc;
        };
        if (m_candidates.empty() || !chronologicalLess(point, m_candidates.back())) {
            m_candidates.append(point);
            indexCandidate(m_candidates.back(),
                           static_cast<qsizetype>(m_candidates.size() - 1));
        } else if (m_graphDataBatchDepth > 0) {
            // Preserve O(1) ingestion inside a chunk.  A single stable sort and
            // index rebuild is paid at the publication boundary, never once
            // per historical row.
            m_candidates.append(point);
            indexCandidate(m_candidates.back(),
                           static_cast<qsizetype>(m_candidates.size() - 1));
            m_graphDataBatchNeedsSort = true;
        } else {
            const auto position = std::lower_bound(m_candidates.begin(), m_candidates.end(),
                                                   point, chronologicalLess);
            m_candidates.insert(position, point);
            rebuildCandidateIndex();
        }
        const qint64 age = point.observedUtc.msecsTo(QDateTime::currentDateTimeUtc());
        if (age >= -1000 && age <= 4000) m_pulsingEventId = point.eventId;
        markGraphDataChanged();
    }

    void setGapNetworkOutcome(const QString& runId,
                              const QString& candidateId,
                              const QString& outcome,
                              const QDateTime& observedUtc)
    {
        const QString canonicalRunId = runId.trimmed();
        const QString canonicalCandidateId = candidateId.trimmed();
        const QString canonicalOutcome = outcome.trimmed().toLower();
        if (canonicalRunId.isEmpty() || canonicalCandidateId.isEmpty() ||
            canonicalOutcome.isEmpty() || !observedUtc.isValid()) return;
        if (!canonicalOutcome.contains(QStringLiteral("accept")) &&
            !canonicalOutcome.contains(QStringLiteral("reject")) &&
            !canonicalOutcome.contains(QStringLiteral("stale"))) return;
        const QDateTime canonicalUtc = observedUtc.toUTC();
        const QString key = gapNetworkOutcomeKey(canonicalRunId, canonicalCandidateId);
        const auto isNegative = [](const QString& value) {
            const QString lowered = value.toLower();
            return lowered.contains(QStringLiteral("reject")) ||
                lowered.contains(QStringLiteral("stale"));
        };
        const auto existing = m_gapNetworkOutcomes.constFind(key);
        if (existing != m_gapNetworkOutcomes.cend()) {
            // A terminal node verdict outranks a reordered or late positive
            // heartbeat; restart replay must not repaint red as accepted.
            if (isNegative(existing->first) && !isNegative(canonicalOutcome)) return;
            if (existing->second > canonicalUtc) return;
            if (existing->second == canonicalUtc && existing->first == canonicalOutcome) return;
        }
        m_gapNetworkOutcomes.insert(key, qMakePair(canonicalOutcome, canonicalUtc));
        bool changed = false;
        for (CandidatePoint& point : m_candidates) {
            if (point.runId != canonicalRunId ||
                point.candidateId.compare(canonicalCandidateId, Qt::CaseInsensitive) != 0) {
                continue;
            }
            if (isNegative(point.networkOutcome) && !isNegative(canonicalOutcome)) continue;
            if (point.networkOutcomeUtc.isValid() && point.networkOutcomeUtc > canonicalUtc) continue;
            if (point.networkOutcome == canonicalOutcome &&
                point.networkOutcomeUtc == canonicalUtc) continue;
            point.networkOutcome = canonicalOutcome;
            point.networkOutcomeUtc = canonicalUtc;
            if (isNegative(canonicalOutcome)) {
                point.terminalDisposition = canonicalOutcome.contains(QStringLiteral("stale"))
                    ? QStringLiteral("STALE") : QStringLiteral("REJECTED");
                m_candidateTerminalDispositions.insert(
                    point.candidateId.trimmed().toLower(), point.terminalDisposition);
            }
            changed = true;
        }
        if (changed) update();
    }

    void markGapEventTerminal(const QString& candidateId,
                              FrontierGapTerminalDisposition disposition)
    {
        const QString key = candidateId.trimmed().toLower();
        if (key.isEmpty() || disposition == FrontierGapTerminalDisposition::None) return;
        const QString label = disposition == FrontierGapTerminalDisposition::Rejected
            ? QStringLiteral("REJECTED") : QStringLiteral("STALE");
        m_candidateTerminalDispositions.insert(key, label);
        bool changed = false;
        for (CandidatePoint& point : m_candidates) {
            if (point.candidateId.trimmed().compare(key, Qt::CaseInsensitive) != 0 ||
                point.terminalDisposition == label) {
                continue;
            }
            point.terminalDisposition = label;
            point.proofTransitionAtMs = QDateTime::currentMSecsSinceEpoch();
            changed = true;
        }
        if (changed) update();
    }

    HorizonDifficultyGraph* networkDifficultyGraph() const
    { return m_difficultyMode ? m_difficultyMode->graph() : nullptr; }
    void addLegacyDifficultySample(const QDateTime& observedUtc, double difficulty,
                                  bool blockTimestamp = false)
    {
        if (!m_legacyR4Mode || !observedUtc.isValid() ||
            !std::isfinite(difficulty) || difficulty <= 0.0) return;
        const qint64 timestamp = observedUtc.toUTC().toMSecsSinceEpoch();
        if (m_difficultyMode) m_difficultyMode->graph()->appendObservation(
            HorizonDifficulty::Coin::Gapcoin, QStringLiteral("gapcoin-wallet-observations-v1"),
            timestamp, difficulty, blockTimestamp ? HorizonDifficulty::Clock::BlockUtc
                                                  : HorizonDifficulty::Clock::ObservationUtc);
        const auto position = std::lower_bound(
            m_legacyDifficulty.begin(), m_legacyDifficulty.end(), timestamp,
            [](const QPair<qint64, double>& sample, qint64 value) {
                return sample.first < value;
            });
        if (position != m_legacyDifficulty.end() && position->first == timestamp) {
            position->second = difficulty;
        } else {
            m_legacyDifficulty.insert(position, qMakePair(timestamp, difficulty));
        }
        constexpr qsizetype kMaximumSamples = 20000;
        if (m_legacyDifficulty.size() > kMaximumSamples) {
            m_legacyDifficulty.remove(0, m_legacyDifficulty.size() - kMaximumSamples);
        }
        markGraphDataChanged();
    }

    void addLegacyDifficultyCoverage(qint64 minimumUtcMs, qint64 maximumUtcMs)
    {
        if (!m_legacyR4Mode || maximumUtcMs < minimumUtcMs) return;
        m_legacyDifficultyCoverage.append(qMakePair(minimumUtcMs, maximumUtcMs));
        constexpr qsizetype kMaximumCoverageRanges = 64;
        if (m_legacyDifficultyCoverage.size() > kMaximumCoverageRanges) {
            m_legacyDifficultyCoverage.remove(
                0, m_legacyDifficultyCoverage.size() - kMaximumCoverageRanges);
        }
        resolvePendingGapEvents();
    }

    void markLegacyRpcSuccess(const QDateTime& observedUtc)
    {
        if (!m_legacyR4Mode || !observedUtc.isValid()) return;
        m_lastLegacyRpcSuccessUtcMs = observedUtc.toUTC().toMSecsSinceEpoch();
        update();
    }

    void setLegacyNetworkStats(std::optional<double> primesPerSecond,
                               std::optional<double> difficulty,
                               std::optional<qulonglong> blockHeight)
    {
        if (!m_legacyR4Mode) return;
        m_legacyNetworkPrimesPerSecond = primesPerSecond;
        m_legacyNetworkDifficulty = difficulty;
        m_legacyNetworkBlockHeight = blockHeight;
        update();
    }

    void setResourceTelemetry(const FrontierResourceTelemetrySnapshot& snapshot)
    {
        if (snapshot.sequence == m_resourceTelemetry.sequence &&
            snapshot.observedUtc == m_resourceTelemetry.observedUtc &&
            snapshot.valid == m_resourceTelemetry.valid &&
            snapshot.stale == m_resourceTelemetry.stale &&
            snapshot.error == m_resourceTelemetry.error) {
            return;
        }
        m_resourceTelemetry = snapshot;
        m_hasResourceTelemetry = snapshot.valid;
        if (snapshot.valid && !snapshot.stale) {
            for (const FrontierResourceDevice& device : snapshot.devices) {
                QVector<LaneSample>& history = m_resourceHistories[device.deviceId];
                if (!history.isEmpty() && history.constLast().sequence == snapshot.sequence) continue;
                LaneSample sample;
                sample.sequence = snapshot.sequence;
                sample.observedUtc = snapshot.observedUtc;
                sample.utilizationEmitted = device.utilizationPercent.has_value();
                sample.utilization = device.utilizationPercent.value_or(0.0);
                bool usedOk = false;
                bool totalOk = false;
                const double used = device.memoryUsedBytes.toDouble(&usedOk);
                const double total = device.memoryTotalBytes.toDouble(&totalOk);
                sample.vramEmitted = usedOk && totalOk && total > 0.0;
                sample.vramFraction = sample.vramEmitted ? used / total : 0.0;
                sample.powerEmitted = device.powerWatts.has_value();
                sample.powerWatts = device.powerWatts.value_or(0.0);
                sample.temperatureEmitted = device.temperatureC.has_value();
                sample.temperatureC = device.temperatureC.value_or(0.0);
                history.append(sample);
                while (history.size() > 240) history.removeFirst();
            }
        }
        update();
    }

    void setTargetCurve(const FrontierTargetCurveLoadResult& curve)
    {
        if (curve.accepted == m_targetCurve.accepted &&
            curve.error == m_targetCurve.error &&
            curve.snapshot.observedUtc == m_targetCurve.snapshot.observedUtc) {
            return;
        }
        m_targetCurve = curve;
        ++m_graphProjectionGeneration;
        resolvePendingGapEvents();
        update();
    }

    void setDeviceControlHandler(std::function<void(const FrontierDeviceControlCommand&)> handler)
    {
        m_deviceControlHandler = std::move(handler);
        update();
    }

    void setGpuControllerSnapshot(const FrontierGpuControllerUi::Snapshot& snapshot)
    {
        m_gpuControllerSnapshot = snapshot;
        update();
    }

    void setLegacyDifficultyRangeHandler(
        std::function<void(qint64, qint64)> handler)
    {
        m_legacyDifficultyRangeHandler = std::move(handler);
        requestPendingGapDifficultyRange();
    }

    void resolveDeviceControl(const QString& deviceId,
                              const QString& requestId,
                              bool applied,
                              const QString& detail)
    {
        auto iterator = m_deviceControls.find(deviceId);
        if (iterator == m_deviceControls.end() || iterator->requestId != requestId) return;
        if (!applied && iterator->toggleRequestPending) {
            iterator->enabled = iterator->enabledBeforeRequest;
        }
        iterator->toggleRequestPending = false;
        iterator->status = applied ? FrontierDeviceControlStatus::Applied
                                   : FrontierDeviceControlStatus::Rejected;
        iterator->detail = detail;
        update();
    }

    void setQaCollapsedDevices(const QStringList& deviceIds)
    {
        if (!deviceIds.isEmpty()) m_collapsedDevices.clear();
        for (const QString& deviceId : deviceIds) {
            if (!deviceId.trimmed().isEmpty()) m_collapsedDevices[deviceId] = true;
        }
        update();
    }

    void setQaGraphState(bool fullHistory, int zoomSteps)
    {
        m_showFullHistory = fullHistory;
        m_qaPendingZoomSteps = std::max(0, zoomSteps);
        update();
    }

    void setMinimumMeritFilterMode(bool enabled)
    {
        m_minimumMeritFilterMode = enabled;
        if (enabled) m_showFullHistory = true;
        update();
    }

    void setQaDeviceScrollEnd(bool scrollEnd)
    {
        m_qaDeviceScrollEnd = scrollEnd;
        update();
    }

    void setExactReceiptInventory(qulonglong count)
    {
        if (m_exactReceiptInventory == count) return;
        m_exactReceiptInventory = count;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        m_uiTooltipHits.clear();
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setRenderHint(QPainter::TextAntialiasing, true);
        painter.setRenderHint(QPainter::SmoothPixmapTransform, true);

        QLinearGradient background(0, 0, width(), height());
        background = HorizonDeviceVisuals::canvasBrush(QRectF(0,0,width(),height()));
        painter.fillRect(rect(), background);

        drawFieldTexture(painter);
        drawTopTelemetry(painter);
        drawDashboard(painter);
        drawBottomTelemetry(painter);
        drawUiTooltip(painter);
    }

    void wheelEvent(QWheelEvent* event) override
    {
        const QPoint angle = event->angleDelta();
        const QPoint pixel = event->pixelDelta();
        const bool hasPixelDelta = !pixel.isNull();
        const int dominant = hasPixelDelta
            ? (std::abs(pixel.x()) > std::abs(pixel.y()) ? pixel.x() : pixel.y())
            : (std::abs(angle.x()) > std::abs(angle.y()) ? angle.x() : angle.y());
        const double steps = dominant / (hasPixelDelta ? 50.0 : 120.0);
        if (std::abs(steps) < 1.0e-6) return;
        if (m_candidateGraphRect.contains(event->position()) && m_graphBoundsValid) {
            const double xRatio = (event->position().x() - m_candidateGraphRect.left()) /
                m_candidateGraphRect.width();
            const double yRatio = (event->position().y() - m_candidateGraphRect.top()) /
                m_candidateGraphRect.height();
            m_graphView = m_graphXAxisMode == FrontierGraphXAxis::Time
                ? FrontierZoomGraphView(m_graphView, xRatio, yRatio, steps,
                                        60.0 * 1000.0)
                : FrontierZoomGapGraphView(m_graphView, xRatio, yRatio, steps);
            m_graphZoomActive = true;
            update();
            event->accept();
            return;
        }
        if (m_deviceStripRect.contains(event->position()) && m_deviceScrollMaximum > 0.0) {
            m_deviceScrollX = std::clamp(m_deviceScrollX - steps * 92.0,
                                         0.0, m_deviceScrollMaximum);
            update();
            event->accept();
            return;
        }
        event->ignore();
    }

    void mousePressEvent(QMouseEvent* event) override
    {
        if (event->button() == Qt::LeftButton && m_legacyR4Mode) {
            for (const auto& preset : m_legacyTimeScaleHits) {
                if (!preset.first.contains(event->position())) continue;
                const int presetIndex = std::clamp(
                    preset.second, 0,
                    static_cast<int>(FrontierTimeRangePresetCount) - 1);
                m_legacyTimeRangeIndex = presetIndex;
                m_legacyShowAllHistory = FrontierTimeRangePresets[presetIndex].allHistory;
                if (!m_legacyShowAllHistory) {
                    m_legacyIntervalHours = std::max(1, static_cast<int>(
                        FrontierTimeRangePresets[presetIndex].spanMs /
                        (60LL * 60LL * 1000LL)));
                }
                m_graphZoomActive = false;
                m_hoveredEventId.clear();
                update();
                event->accept();
                return;
            }
        }
        if (event->button() == Qt::LeftButton) {
            for (const auto& axis : m_graphXAxisModeHits) {
                if (!axis.first.contains(event->position())) continue;
                if (m_graphXAxisMode == axis.second) break;
                m_graphXAxisMode = axis.second;
                m_graphZoomActive = false;
                m_hoveredEventId.clear();
                update();
                event->accept();
                return;
            }
        }
        if (event->button() == Qt::LeftButton && !m_legacyR4Mode &&
            m_graphXAxisMode == FrontierGraphXAxis::Time) {
            for (const auto& range : m_graphRangeHits) {
                if (!range.first.contains(event->position())) continue;
                if (m_graphRange == range.second) break;
                m_graphRange = range.second;
                m_graphZoomActive = false;
                m_hoveredEventId.clear();
                update();
                event->accept();
                return;
            }
        }
        if (event->button() == Qt::LeftButton && m_graphResetHit.contains(event->position())) {
            m_graphZoomActive = false;
            m_hoveredEventId.clear();
            update();
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton &&
            m_candidateGraphRect.contains(event->position())) {
            const bool pointHit = std::any_of(m_candidateHits.cbegin(), m_candidateHits.cend(),
                                              [event](const CandidateHit& hit) {
                                                  return hit.area.contains(event->position());
                                              });
            if (!pointHit) {
                m_graphDragMode = GraphDragMode::Pan;
                m_graphDragStart = event->position();
                m_graphDragStartView = m_graphView;
                m_graphDragMoved = false;
                setCursor(Qt::ClosedHandCursor);
            }
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton) {
            for (const DeviceCollapseHit& hit : m_deviceCollapseHits) {
                if (hit.area.contains(event->position())) {
                    const bool collapsed = !m_collapsedDevices.value(hit.deviceId, true);
                    m_collapsedDevices[hit.deviceId] = collapsed;
                    QSettings settings;
                    settings.beginGroup(QStringLiteral("frontier/device-card-collapsed-v3"));
                    settings.setValue(hit.deviceId, collapsed);
                    settings.endGroup();
                    update();
                    event->accept();
                    return;
                }
            }
            for (const DeviceControlHit& hit : m_deviceControlHits) {
                if (hit.toggle.contains(event->position())) {
                    if (m_deviceControlHandler && hit.supported) {
                        DeviceControlState& state = m_deviceControls[hit.deviceId];
                        state.enabledBeforeRequest = state.enabled;
                        state.enabled = !state.enabled;
                        state.toggleRequestPending = true;
                    }
                    requestDeviceControl(hit);
                    event->accept();
                    return;
                }
                if (hit.slider.contains(event->position())) {
                    if (!m_deviceControlHandler || !hit.supported) {
                        requestDeviceControl(hit);
                        event->accept();
                        return;
                    }
                    m_draggingBudgetDevice = hit.deviceId;
                    setBudgetFromPosition(hit, event->position().x());
                    setCursor(Qt::SizeHorCursor);
                    event->accept();
                    return;
                }
            }
        }
        if (event->button() == Qt::LeftButton && m_deviceStripRect.contains(event->position()) &&
            m_deviceScrollMaximum > 0.0) {
            m_draggingDevices = true;
            m_deviceDragAnchor = event->position().x() + m_deviceScrollX;
            setCursor(Qt::ClosedHandCursor);
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton && m_currentRunToggleHit.contains(event->position())) {
            m_showFullHistory = false;
            m_hoveredEventId.clear();
            update();
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton && m_fullHistoryToggleHit.contains(event->position())) {
            m_showFullHistory = true;
            m_hoveredEventId.clear();
            update();
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton && m_graphXAxisHit.contains(event->position())) {
            m_graphDragMode = GraphDragMode::PanX;
            m_graphDragStart = event->position();
            m_graphDragStartView = m_graphView;
            setCursor(Qt::SizeHorCursor);
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton && m_graphYAxisHit.contains(event->position())) {
            m_graphDragMode = GraphDragMode::PanY;
            m_graphDragStart = event->position();
            m_graphDragStartView = m_graphView;
            setCursor(Qt::SizeVerCursor);
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton &&
            m_candidateGraphRect.contains(event->position())) {
            QVector<QString> clustered;
            for (const CandidateHit& hit : m_candidateHits) {
                if (hit.area.contains(event->position())) clustered.append(hit.eventId);
            }
            if (!clustered.isEmpty()) {
                int index = clustered.indexOf(m_hoveredEventId);
                m_hoveredEventId = clustered.at((index + 1) % clustered.size());
                update();
                event->accept();
                return;
            }
        }
        if (event->button() == Qt::LeftButton &&
            (m_previousMinerHit.contains(event->position()) ||
             m_nextMinerHit.contains(event->position()))) {
            const int count = minerLanes().size();
            if (count > 1) {
                const int delta = m_previousMinerHit.contains(event->position()) ? -1 : 1;
                m_minerSelection.index = (m_minerSelection.index + delta + count) % count;
                m_minerSelection.explicitNavigation = true;
                m_minerSelection.explicitUntilMs =
                    QDateTime::currentMSecsSinceEpoch() + 24 * 60 * 60 * 1000;
                const QVector<const FrontierTelemetrySnapshot*> lanes = minerLanes();
                m_minerSelection.selectedWasLive =
                    minerLaneLive(*lanes.at(m_minerSelection.index));
                update();
            }
            event->accept();
            return;
        }
        QWidget::mousePressEvent(event);
    }

    void mouseMoveEvent(QMouseEvent* event) override
    {
        // Candidate tooltips are anchored to the actual cursor position.  Do
        // this before the early return for a point hit so the fixed +24/+18
        // placement never reuses a stale position.
        m_mousePosition = event->position();
        if (m_graphDragMode != GraphDragMode::None) {
            const QPointF delta = event->position() - m_graphDragStart;
            if (m_graphDragMode == GraphDragMode::Pan) {
                if (FrontierGraphDragExceedsThreshold(delta.x(), delta.y())) {
                    m_graphDragMoved = true;
                }
                if (m_graphDragMoved) {
                    m_graphView = FrontierPanGraphView(
                        m_graphDragStartView,
                        delta.x() / std::max(1.0, m_candidateGraphRect.width()),
                        delta.y() / std::max(1.0, m_candidateGraphRect.height()));
                    m_graphZoomActive = true;
                }
                setCursor(Qt::ClosedHandCursor);
            } else if (m_graphDragMode == GraphDragMode::PanX) {
                m_graphView = FrontierPanSingleGraphAxis(
                    m_graphDragStartView, true,
                    delta.x() / std::max(1.0, m_candidateGraphRect.width()));
                m_graphZoomActive = true;
                setCursor(Qt::SizeHorCursor);
            } else if (m_graphDragMode == GraphDragMode::PanY) {
                m_graphView = FrontierPanSingleGraphAxis(
                    m_graphDragStartView, false,
                    delta.y() / std::max(1.0, m_candidateGraphRect.height()));
                m_graphZoomActive = true;
                setCursor(Qt::SizeVerCursor);
            }
            update();
            event->accept();
            return;
        }
        if (!m_draggingBudgetDevice.isEmpty()) {
            for (const DeviceControlHit& hit : m_deviceControlHits) {
                if (hit.deviceId == m_draggingBudgetDevice) {
                    setBudgetFromPosition(hit, event->position().x());
                    setCursor(Qt::SizeHorCursor);
                    event->accept();
                    return;
                }
            }
        }
        if (m_draggingDevices) {
            m_deviceScrollX = std::clamp(m_deviceDragAnchor - event->position().x(),
                                         0.0, m_deviceScrollMaximum);
            update();
            event->accept();
            return;
        }
        QString hovered;
        double nearestDistance = std::numeric_limits<double>::max();
        for (const CandidateHit& hit : m_candidateHits) {
            if (hit.area.contains(event->position())) {
                if (hit.eventId == m_hoveredEventId) {
                    hovered = hit.eventId;
                    nearestDistance = -1.0;
                    break;
                }
                const double dx = hit.center.x() - event->position().x();
                const double dy = hit.center.y() - event->position().y();
                const double distance = dx * dx + dy * dy;
                if (distance < nearestDistance) {
                    nearestDistance = distance;
                    hovered = hit.eventId;
                }
            }
        }
        if (hovered != m_hoveredEventId) {
            m_hoveredEventId = hovered;
            update();
        }
        if (!hovered.isEmpty()) {
            m_hoveredUiTooltip.clear();
            setCursor(Qt::PointingHandCursor);
            event->accept();
            return;
        }
        QString uiTooltip;
        for (const UiTooltipHit& hit : m_uiTooltipHits) {
            if (hit.area.contains(event->position())) {
                uiTooltip = hit.text;
                break;
            }
        }
        if (uiTooltip != m_hoveredUiTooltip) {
            m_hoveredUiTooltip = uiTooltip;
            update();
        }
        if (!uiTooltip.isEmpty()) {
            setCursor(Qt::PointingHandCursor);
            event->accept();
            return;
        }
        if (m_previousMinerHit.contains(event->position()) ||
            m_nextMinerHit.contains(event->position())) {
            setCursor(Qt::PointingHandCursor);
        } else {
            bool overControl = std::any_of(
                m_deviceCollapseHits.cbegin(), m_deviceCollapseHits.cend(),
                [event](const DeviceCollapseHit& hit) {
                    return hit.area.contains(event->position());
                });
            for (const DeviceControlHit& hit : m_deviceControlHits) {
                if (hit.toggle.contains(event->position()) || hit.slider.contains(event->position())) {
                    overControl = true;
                    break;
                }
            }
            if (overControl) {
                setCursor(Qt::PointingHandCursor);
                QWidget::mouseMoveEvent(event);
                return;
            }
            setCursor(m_deviceStripRect.contains(event->position()) && m_deviceScrollMaximum > 0.0
                          ? Qt::OpenHandCursor
                          : Qt::CrossCursor);
        }
        QWidget::mouseMoveEvent(event);
    }

    void leaveEvent(QEvent* event) override
    {
        if (!m_hoveredEventId.isEmpty() || !m_hoveredUiTooltip.isEmpty()) {
            m_hoveredEventId.clear();
            m_hoveredUiTooltip.clear();
            update();
        }
        QWidget::leaveEvent(event);
    }

    void mouseReleaseEvent(QMouseEvent* event) override
    {
        if ((event->button() == Qt::LeftButton && m_graphDragMode == GraphDragMode::Pan) ||
            (event->button() == Qt::LeftButton &&
             (m_graphDragMode == GraphDragMode::PanX ||
              m_graphDragMode == GraphDragMode::PanY))) {
            m_graphDragMode = GraphDragMode::None;
            m_graphDragMoved = false;
            setCursor(Qt::CrossCursor);
            update();
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton && !m_draggingBudgetDevice.isEmpty()) {
            for (const DeviceControlHit& hit : m_deviceControlHits) {
                if (hit.deviceId == m_draggingBudgetDevice) {
                    requestDeviceControl(hit);
                    break;
                }
            }
            m_draggingBudgetDevice.clear();
            setCursor(Qt::PointingHandCursor);
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton && m_draggingDevices) {
            m_draggingDevices = false;
            setCursor(Qt::CrossCursor);
            event->accept();
            return;
        }
        QWidget::mouseReleaseEvent(event);
    }

public:
    double animationPhaseForQa() const { return m_phase; }
    QVariantList miningCardStates() const {
        QVariantList result;
        for(const auto& card:miningLaneCards())result.append(HorizonCardState(card.stableId,card.snapshot.gpuName.isEmpty()?card.label:card.snapshot.gpuName,
            card.snapshot.raw.contains("legacy_miner_bound")?card.snapshot.raw.value("legacy_miner_bound").toBool():minerLaneLive(card.snapshot)));
        return result;
    }
private:
    enum class GraphDragMode { None, Pan, PanX, PanY };

    struct LaneSample {
        qint64 sequence{-1};
        QDateTime observedUtc;
        bool utilizationEmitted{false};
        double utilization{0.0};
        bool vramEmitted{false};
        double vramFraction{0.0};
        bool powerEmitted{false};
        double powerWatts{0.0};
        bool temperatureEmitted{false};
        double temperatureC{0.0};
        bool rateEmitted{false};
        double positionsPerSecond{0.0};
    };

    struct CandidatePoint {
        QString eventId;
        qint64 sequence{-1};
        double gap{0.0};
        double merit{0.0};
        QString meritQ48;
        QString networkTargetQ48;
        QString status;
        QString networkOutcome;
        QString terminalDisposition;
        QString left;
        QString right;
        QString lane;
        QString deviceName;
        QString deviceId;
        QString runId;
        QString domainId;
        QString magnitude;
        QString logN;
        QString candidateId;
        QString row;
        QString blockHeight;
        QString blockHash;
        QString segment;
        QString leftGlobalIndex;
        QString rightGlobalIndex;
        QString certificateKind;
        QString certificateSha256;
        std::optional<int> numberBits;
        std::optional<int> computeShift;
        QDateTime observedUtc;
        QDateTime verifiedUtc;
        QDateTime networkOutcomeUtc;
        qint64 appendedAtMs{0};
        qint64 proofTransitionAtMs{0};
    };

    struct PendingGapEvent {
        FrontierGapEvent event;
        bool secondary{false};
    };

    static QString pendingGapEventKey(const FrontierGapEvent& event, bool secondary)
    {
        const QString material = QStringLiteral("%1|%2|%3|%4|%5|%6|%7|%8")
            .arg(secondary ? QStringLiteral("B") : QStringLiteral("A"),
                 event.runId,
                 QString::number(event.sequence),
                 event.observedUtc.toUTC().toString(Qt::ISODateWithMs),
                 event.candidateId,
                 event.exactGap.isEmpty() ? event.gap : event.exactGap,
                 event.meritDecimal.isEmpty() ? event.merit : event.meritDecimal,
                 event.certificateSha256);
        return QString::fromLatin1(
            QCryptographicHash::hash(material.toUtf8(), QCryptographicHash::Sha256).toHex());
    }

    bool legacyDifficultyCovers(qint64 observedUtcMs) const
    {
        for (const auto& coverage : m_legacyDifficultyCoverage) {
            if (observedUtcMs >= coverage.first && observedUtcMs <= coverage.second) return true;
        }
        return false;
    }

    std::optional<double> applicableNetworkDifficulty(const QDateTime& observedUtc) const
    {
        if (!observedUtc.isValid()) return std::nullopt;
        if (m_legacyR4Mode) {
            const qint64 observedUtcMs = observedUtc.toUTC().toMSecsSinceEpoch();
            if (legacyDifficultyCovers(observedUtcMs)) {
                return FrontierApplicableNetworkDifficulty(m_legacyDifficulty, observedUtcMs);
            }
            // A newly discovered live gap must not disappear from the graph
            // while the authenticated historical staircase is being fetched.
            // The wallet snapshot is authoritative only in a narrow live
            // window; it is never projected backwards onto old history.
            const qint64 liveAgeMs = std::llabs(
                QDateTime::currentDateTimeUtc().toMSecsSinceEpoch() - observedUtcMs);
            const QJsonValue liveDifficulty = m_telemetry.raw.value(
                QStringLiteral("legacy_network_difficulty"));
            if (liveAgeMs <= 10 * 60 * 1000 && liveDifficulty.isDouble() &&
                std::isfinite(liveDifficulty.toDouble()) &&
                liveDifficulty.toDouble() > 0.0) {
                return liveDifficulty.toDouble();
            }
            return std::nullopt;
        }
        if (!m_targetCurve.accepted) return std::nullopt;
        const FrontierTargetCurvePoint* target =
            m_targetCurve.snapshot.lookupAtOrBefore(observedUtc);
        return target == nullptr ? std::nullopt
                                 : std::optional<double>{target->targetMerit};
    }

    void rememberPendingGapEvent(const QString& key,
                                 const FrontierGapEvent& event,
                                 bool secondary)
    {
        m_pendingGapEvents.insert(key, PendingGapEvent{event, secondary});
        // A history chunk can contribute thousands of target-dependent rows.
        // Scan their range once at endGraphDataBatch(), never after every row.
        if (!m_resolvingPendingGapEvents && m_graphDataBatchDepth == 0)
            requestPendingGapDifficultyRange();
    }

    void requestPendingGapDifficultyRange()
    {
        if (!m_legacyR4Mode || !m_legacyDifficultyRangeHandler ||
            m_pendingGapEvents.isEmpty()) return;
        qint64 minimumUtcMs = std::numeric_limits<qint64>::max();
        qint64 maximumUtcMs = std::numeric_limits<qint64>::min();
        for (auto iterator = m_pendingGapEvents.cbegin();
             iterator != m_pendingGapEvents.cend(); ++iterator) {
            const qint64 observedUtcMs =
                iterator->event.observedUtc.toUTC().toMSecsSinceEpoch();
            minimumUtcMs = std::min(minimumUtcMs, observedUtcMs);
            maximumUtcMs = std::max(maximumUtcMs, observedUtcMs);
        }
        if (minimumUtcMs > maximumUtcMs) return;
        // Include a small predecessor/successor margin so the staircase lookup
        // always has the block target in force immediately before the event.
        constexpr qint64 kDifficultyMarginMs = 60'000;
        minimumUtcMs -= kDifficultyMarginMs;
        maximumUtcMs += kDifficultyMarginMs;
        const auto handler = m_legacyDifficultyRangeHandler;
        QTimer::singleShot(0, this, [handler, minimumUtcMs, maximumUtcMs] {
            handler(minimumUtcMs, maximumUtcMs);
        });
    }

    void resolvePendingGapEvents()
    {
        if (m_pendingGapEvents.isEmpty() || m_resolvingPendingGapEvents) return;
        const QList<PendingGapEvent> pending = m_pendingGapEvents.values();
        m_pendingGapEvents.clear();
        m_resolvingPendingGapEvents = true;
        beginGraphDataBatch();
        for (const PendingGapEvent& item : pending) {
            addGapEvent(item.event, item.secondary);
        }
        endGraphDataBatch();
        m_resolvingPendingGapEvents = false;
        requestPendingGapDifficultyRange();
    }

    FrontierGapGraphIngestionDecision candidateGraphDecision(
        const CandidatePoint& point) const
    {
        return FrontierClassifyGapGraphProjection(
            point.meritQ48.toStdString(), point.networkTargetQ48.toStdString(),
            point.merit, applicableNetworkDifficulty(point.observedUtc));
    }

    bool candidateNetworkEligible(const CandidatePoint& point) const
    {
        return candidateGraphDecision(point) !=
            FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty;
    }

    static bool candidateExact(const CandidatePoint& point)
    {
        if (FrontierProofStateRank(point.status.toStdString()) == FrontierProofRank::Exact) {
            return true;
        }
        // Gapcoin 0.16.3 calls the terminal independent endpoint replay
        // "host_validated".  It is exact for this legacy consensus predicate
        // when (and only when) the canonical adjacency certificate and both
        // endpoints are present.  Treating the bare status as probable made
        // the header lag behind the graph even though the durable journal had
        // already accepted the same result as EXACT_GAPCOIN_PRP.
        return (point.status.compare(QStringLiteral("host_validated"), Qt::CaseInsensitive) == 0 ||
                point.status == QLatin1String("node_accepted_pending_canonical")) &&
            point.certificateKind == QLatin1String("GAPCOIN-0.16.3-PRP-ADJACENCY") &&
            !point.left.isEmpty() && !point.right.isEmpty();
    }

    static QString gapNetworkOutcomeKey(const QString& runId, const QString& candidateId)
    {
        return runId.trimmed().toLower() + QChar(0x1f) + candidateId.trimmed().toLower();
    }

    static bool candidateRejectedOrStale(const CandidatePoint& point)
    {
        const FrontierGraphStatus status = FrontierClassifyGraphStatus(
            point.status, point.networkOutcome);
        return status == FrontierGraphStatus::Rejected || status == FrontierGraphStatus::Stale;
    }

    static QStringList candidateIdentityKeys(const CandidatePoint& point)
    {
        const QChar separator(0x1f);
        const QString statusLower = point.status.toLower();
        const bool filterPoint = statusLower.contains(QStringLiteral("filter_off")) ||
            statusLower.contains(QStringLiteral("filter_on"));
        const QString filterLane = statusLower.contains(QStringLiteral("filter_off"))
            ? QStringLiteral("FILTER_OFF")
            : (statusLower.contains(QStringLiteral("filter_on"))
                   ? QStringLiteral("FILTER_ON") : QString{});
        const QString phasePrefix = filterPoint ? filterLane + separator : QString{};
        QStringList keys{QStringLiteral("EVENT") + separator + phasePrefix + point.eventId};
        if (!point.left.isEmpty() && !point.right.isEmpty()) {
            keys.append(QStringLiteral("ENDPOINTS") + separator +
                        phasePrefix +
                        point.left + separator + point.right);
        }
        if (!point.runId.isEmpty() && !point.leftGlobalIndex.isEmpty() &&
            !point.rightGlobalIndex.isEmpty()) {
            keys.append(QStringLiteral("INDICES") + separator + phasePrefix +
                        point.runId + separator +
                        point.leftGlobalIndex + separator + point.rightGlobalIndex);
        }
        if (!point.runId.isEmpty() && !point.candidateId.isEmpty()) {
            keys.append(QStringLiteral("CANDIDATE") + separator + phasePrefix +
                        point.runId + separator +
                        point.candidateId);
        }
        return keys;
    }

    qsizetype findCandidateIndex(const CandidatePoint& point) const
    {
        for (const QString& key : candidateIdentityKeys(point)) {
            const auto indexed = m_candidateIdentityIndex.constFind(key);
            if (indexed != m_candidateIdentityIndex.cend()) return indexed.value();
        }
        return -1;
    }

    void indexCandidate(const CandidatePoint& point, qsizetype index)
    {
        for (const QString& key : candidateIdentityKeys(point)) {
            m_candidateIdentityIndex.insert(key, index);
        }
    }

    void rebuildCandidateIndex()
    {
        m_candidateIdentityIndex.clear();
        for (std::size_t index = 0; index < m_candidates.size(); ++index) {
            indexCandidate(m_candidates[index], static_cast<qsizetype>(index));
        }
    }

    const CandidatePoint* candidateByEventId(const QString& eventId) const
    {
        if (eventId.isEmpty()) return nullptr;
        CandidatePoint probe;
        probe.eventId = eventId;
        const qsizetype index = findCandidateIndex(probe);
        if (index < 0 || static_cast<std::size_t>(index) >= m_candidates.size()) return nullptr;
        return &m_candidates[static_cast<std::size_t>(index)];
    }

    struct CandidateHit {
        QRectF area;
        QPointF center;
        QString eventId;
    };

    struct DeviceControlState {
        bool enabled{true};
        bool enabledBeforeRequest{true};
        bool toggleRequestPending{false};
        int budgetPercent{100};
        FrontierDeviceControlStatus status{FrontierDeviceControlStatus::Idle};
        QString requestId;
        QString detail;
    };

    struct DeviceControlHit {
        QString deviceId;
        QString kind;
        QRectF toggle;
        QRectF slider;
        bool supported{false};
    };

    struct DeviceCollapseHit {
        QString deviceId;
        QRectF area;
    };

    struct UiTooltipHit {
        QRectF area;
        QString text;
    };

    static QFont Font(int pixels, int weight = QFont::Normal, bool mono = false)
    {
        return HorizonDeviceVisuals::font(pixels,weight,mono);
    }

    static QColor Alpha(const QColor& color, int alpha)
    {
        QColor result = color;
        result.setAlpha(alpha);
        return result;
    }

    void drawModulo30Signature(QPainter& painter, const QPointF& center)
    {
        // Number-theory signature: primes > 5 can only occupy these eight
        // residue classes modulo 30.  It is deliberately tiny: an easter egg,
        // not decoration competing with the mining telemetry.
        const QColor mint(QStringLiteral("#69efc5"));
        const QColor cyan(QStringLiteral("#46c8ee"));
        const QVector<int> residues{1, 7, 11, 13, 17, 19, 23, 29};
        constexpr qreal radius = 20.0;
        painter.save();
        painter.setBrush(Qt::NoBrush);
        painter.setPen(QPen(QColor(48, 104, 108, 105), 1));
        painter.drawEllipse(center, radius, radius);
        painter.setPen(QPen(QColor(52, 101, 105, 48), 1));
        painter.drawEllipse(center, radius - 5.0, radius - 5.0);
        for (int index = 0; index < residues.size(); ++index) {
            const double angle = (-90.0 + residues.at(index) * 12.0) *
                3.14159265358979323846 / 180.0;
            const QPointF direction(std::cos(angle), std::sin(angle));
            const QPointF node = center + direction * radius;
            painter.setPen(Qt::NoPen);
            painter.setBrush(index % 2 == 0 ? Alpha(mint, 205) : Alpha(cyan, 205));
            painter.drawEllipse(node, 2.15, 2.15);
        }
        painter.setFont(Font(6, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#8eb8b4")));
        painter.drawText(QRectF(center.x() - 14, center.y() - 8, 28, 12),
                         Qt::AlignCenter, QStringLiteral("MOD"));
        painter.setFont(Font(8, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#e8f7f4")));
        painter.drawText(QRectF(center.x() - 14, center.y() + 1, 28, 12),
                         Qt::AlignCenter, QStringLiteral("30"));
        painter.restore();
        m_uiTooltipHits.append({QRectF(center.x() - radius - 5, center.y() - radius - 5,
                                       (radius + 5) * 2, (radius + 5) * 2),
            QStringLiteral("Prime wheel modulo 30: every prime greater than 5 lies in residue class 1, 7, 11, 13, 17, 19, 23 or 29")});
    }

    void drawPrimePipeline(QPainter& painter,
                           const QRectF& area,
                           const QVector<const FrontierTelemetrySnapshot*>& lanes,
                           int activeVerifierCount)
    {
        const QColor mint(QStringLiteral("#69efc5"));
        const QColor cyan(QStringLiteral("#46c8ee"));
        const QColor amber(QStringLiteral("#ffad4a"));
        const QColor exact(QStringLiteral("#75ff9f"));
        const QColor quiet(QStringLiteral("#50716f"));
        bool searchActive = false;
        bool survivorSignal = false;
        bool pairSignal = false;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            if (!minerLaneLive(*lane)) continue;
            searchActive = true;
            bool ok = false;
            const qulonglong survivors = lane->survivors.toULongLong(&ok);
            survivorSignal = survivorSignal || (ok && survivors > 0);
            pairSignal = pairSignal ||
                (lane->gapPairsWindowPerSecond && *lane->gapPairsWindowPerSecond > 0.0) ||
                (lane->epochGapPairsPerSecond && *lane->epochGapPairsPerSecond > 0.0) ||
                (lane->gapPairsTestedPerSecond && *lane->gapPairsTestedPerSecond > 0.0);
        }
        bool candidateSignal = false;
        bool exactSignal = immutableExactReceiptCount() > 0;
        for (auto iterator = m_candidates.crbegin(); iterator != m_candidates.crend(); ++iterator) {
            if (!iterator->observedUtc.isValid() ||
                iterator->observedUtc.toMSecsSinceEpoch() < m_uiSessionStartedUtcMs) continue;
            candidateSignal = true;
            const QString state = iterator->status.toLower();
            if (state.startsWith(QStringLiteral("exact")) ||
                state.contains(QStringLiteral("certified")) ||
                state.contains(QStringLiteral("verified"))) exactSignal = true;
            break;
        }

        struct Stage { QString label; bool active; QColor color; };
        const QVector<Stage> stages{
            {QStringLiteral("SEARCH"), searchActive, cyan},
            {QStringLiteral("SIEVE"), searchActive, mint},
            {QStringLiteral("SURVIVORS"), survivorSignal, mint},
            {QStringLiteral("PAIRS"), pairSignal, amber},
            {QStringLiteral("PRP"), candidateSignal || activeVerifierCount > 0, amber},
            {QStringLiteral("EXACT"), exactSignal, exact},
        };

        painter.save();
        painter.setBrush(QColor(2, 13, 20, 205));
        painter.setPen(QPen(QColor(42, 82, 88, 105), 1));
        painter.drawRoundedRect(area, 10, 10);
        const qreal labelWidth = 142.0;
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#89aaa7")));
        painter.drawText(QRectF(area.left() + 12, area.top(), labelWidth - 18, area.height()),
                         Qt::AlignLeft | Qt::AlignVCenter,
                         QStringLiteral("PRIME FILTER PIPELINE"));
        const qreal lineLeft = area.left() + labelWidth;
        const qreal lineRight = area.right() - 14.0;
        const qreal y = area.center().y();
        const qreal step = stages.size() > 1
            ? (lineRight - lineLeft) / (stages.size() - 1) : 0.0;
        painter.setPen(QPen(QColor(58, 91, 96, 100), 1.3));
        painter.drawLine(QPointF(lineLeft, y), QPointF(lineRight, y));
        for (int index = 0; index < stages.size(); ++index) {
            const Stage& stage = stages.at(index);
            const QPointF node(lineLeft + index * step, y);
            const QColor stageColor = stage.active ? stage.color : quiet;
            if (stage.active) {
                painter.setPen(Qt::NoPen);
                painter.setBrush(Alpha(stageColor, 26));
                painter.drawEllipse(node, 9.0, 9.0);
            }
            painter.setBrush(QColor(2, 15, 22, 245));
            painter.setPen(QPen(Alpha(stageColor, stage.active ? 235 : 115),
                                stage.active ? 2.0 : 1.0));
            painter.drawEllipse(node, 4.0, 4.0);
            if (stage.active) {
                painter.setBrush(stageColor);
                painter.setPen(Qt::NoPen);
                painter.drawEllipse(node, 1.7, 1.7);
            }
            painter.setFont(Font(6, QFont::DemiBold, true));
            painter.setPen(Alpha(stageColor, stage.active ? 225 : 130));
            painter.drawText(QRectF(node.x() - step * 0.46, area.top() + 2,
                                    step * 0.92, 11),
                             Qt::AlignCenter, stage.label);
        }
        painter.restore();
        m_uiTooltipHits.append({area,
            QStringLiteral("Live prime-gap pipeline. Color is state, not decoration: search → sieve → survivors → adjacent pairs → probable-prime verification → exact receipt")});
    }

    [[nodiscard]] qulonglong immutableExactReceiptCount() const
    {
        if (m_exactReceiptInventory > 0) return m_exactReceiptInventory;
        qulonglong count = 0;
        for (const CandidatePoint& point : m_candidates) {
            const bool exact = candidateExact(point);
            // Only a sealed receipt has certificate provenance.  A producer's
            // own "verified" label must not inflate the immutable total.
            if (exact && !point.certificateSha256.isEmpty()) ++count;
        }
        return count;
    }

    [[nodiscard]] FrontierVerifierProgress verifierProgress(
        const FrontierTelemetrySnapshot& lane) const
    {
        const auto counter = [](const QString& text) {
            bool ok = false;
            const qulonglong value = text.toULongLong(&ok);
            return ok ? static_cast<std::uint64_t>(value) : std::uint64_t{0};
        };
        return {
            counter(lane.verifierQueueClaimed),
            counter(lane.verifierQueueVerified),
            counter(lane.verifierQueueExact),
            counter(lane.verifierQueueErrors),
            counter(lane.verifierQueueSeen),
            static_cast<std::uint64_t>(immutableExactReceiptCount()),
        };
    }

    [[nodiscard]] QString verifierProgressText(
        const FrontierTelemetrySnapshot& lane) const
    {
        const FrontierVerifierProgress progress = verifierProgress(lane);
        return QStringLiteral("SESSION %1/%2 · TOTAL %3/%4 · PENDING %5 · %6")
            .arg(progress.sessionVerified)
            .arg(progress.sessionTotal())
            .arg(progress.totalVerified())
            .arg(progress.sourceSeenTotal)
            .arg(progress.totalPending())
            .arg(progress.caughtUp() ? QStringLiteral("CAUGHT UP")
                                     : QStringLiteral("WORKING"));
    }

    [[nodiscard]] QString verifierRateText(
        const FrontierTelemetrySnapshot& lane) const
    {
        const FrontierVerifierProgress progress = verifierProgress(lane);
        if (lane.verifierItemsPerSecond && *lane.verifierItemsPerSecond > 0.0) {
            return QStringLiteral("VERIFY WINDOW %1/s")
                .arg(*lane.verifierItemsPerSecond, 0, 'f', 2);
        }
        return progress.caughtUp() ? QStringLiteral("IDLE")
                                   : QStringLiteral("AWAITING RATE");
    }

    [[nodiscard]] FrontierVerifierDisplayState verifierDisplayState(
        const FrontierTelemetrySnapshot& lane) const
    {
        return FrontierVerifierDisplay(
            true, minerLaneLive(lane), lane.terminalSealed,
            lane.state.toStdString(), verifierProgress(lane));
    }

    [[nodiscard]] bool deviceHasFreshGapPulse(const QString& deviceId,
                                              qint64 nowMs) const
    {
        if (deviceId.isEmpty() || m_pulsingEventId.isEmpty()) return false;
        const CandidatePoint* point = candidateByEventId(m_pulsingEventId);
        return point && point->deviceId.compare(deviceId, Qt::CaseInsensitive) == 0 &&
            point->appendedAtMs > 0 && nowMs >= point->appendedAtMs &&
            nowMs - point->appendedAtMs < 3000;
    }

    void drawUiTooltip(QPainter& painter)
    {
        if (m_hoveredUiTooltip.isEmpty()) return;
        painter.save();
        painter.setFont(Font(8, QFont::DemiBold, true));
        const QFontMetrics metrics(painter.font());
        const qreal boxWidth = std::clamp<qreal>(metrics.horizontalAdvance(m_hoveredUiTooltip) + 24,
                                                 190.0, 470.0);
        const QRect measured = metrics.boundingRect(
            QRect(0, 0, qRound(boxWidth - 20), 200),
            Qt::AlignLeft | Qt::AlignTop | Qt::TextWordWrap,
            m_hoveredUiTooltip);
        const qreal boxHeight = std::clamp<qreal>(measured.height() + 12, 30.0, 120.0);
        const FrontierTooltipPlacement placement = FrontierPlaceFixedTooltip(
            QRectF(8, 78, width() - 16, height() - 106),
            m_mousePosition, m_mousePosition, QSizeF(boxWidth, boxHeight));
        const QRectF box = placement.rect;
        painter.setBrush(QColor(1, 9, 16, 250));
        painter.setPen(QPen(QColor(QStringLiteral("#69efc5")), 1));
        painter.drawRoundedRect(box, 8, 8);
        painter.setPen(QColor(QStringLiteral("#edf9f7")));
        painter.drawText(box.adjusted(10, 4, -10, -4),
                         Qt::AlignLeft | Qt::AlignVCenter | Qt::TextWordWrap,
                         m_hoveredUiTooltip);
        painter.restore();
    }

    QVector<const FrontierTelemetrySnapshot*> minerLanes() const
    {
        QVector<const FrontierTelemetrySnapshot*> lanes;
        // Operational carousel is deliberately live-only. Stale/inactive
        // devices remain visible as physical cards but cannot displace an
        // active producer in the central view. The exact CPU service is a
        // verifier, never a mining lane.
        if (m_hasTelemetry && minerLaneLive(m_telemetry)) lanes.append(&m_telemetry);
        if (m_hasSecondaryTelemetry && minerLaneLive(m_secondaryTelemetry)) {
            lanes.append(&m_secondaryTelemetry);
        }
        QStringList additionalIds = m_additionalTelemetry.keys();
        std::sort(additionalIds.begin(), additionalIds.end(),
                  [](const QString& left, const QString& right) {
                      return left.compare(right, Qt::CaseInsensitive) < 0;
        });
        for (const QString& id : additionalIds) {
            const auto iterator = m_additionalTelemetry.constFind(id);
            if (iterator != m_additionalTelemetry.cend() && minerLaneLive(iterator.value())) {
                lanes.append(&iterator.value());
            }
        }
        return lanes;
    }

    static bool minerLaneLive(const FrontierTelemetrySnapshot& lane)
    {
        if (!lane.authoritative || lane.stale || lane.terminalSealed || lane.runId.isEmpty()) return false;
        const QString state = lane.state.toLower();
        return state != QLatin1String("complete") && state != QLatin1String("failed") &&
            state != QLatin1String("disconnected") && state != QLatin1String("stopped");
    }

    bool includeCandidate(const CandidatePoint& point,
                          const std::vector<std::string>& activeRunIds,
                          bool fullHistory) const
    {
        return FrontierIncludeGapEvent(point.runId.toStdString(), activeRunIds,
                                       fullHistory,
                                       point.observedUtc.toMSecsSinceEpoch(),
                                       m_uiSessionStartedUtcMs);
    }

    std::optional<qulonglong> sessionCandidateDelta(
        const FrontierTelemetrySnapshot& lane) const
    {
        if (lane.runId.isEmpty()) return std::nullopt;
        bool currentOk = false;
        const qulonglong current = lane.cumulativeGapCandidates.toULongLong(&currentOk);
        const auto baseline = m_sessionCandidateBaselines.constFind(lane.runId);
        if (!currentOk || baseline == m_sessionCandidateBaselines.cend()) return std::nullopt;
        return FrontierSessionCounterDelta(current, baseline.value());
    }

    void setBudgetFromPosition(const DeviceControlHit& hit, qreal x)
    {
        DeviceControlState& state = m_deviceControls[hit.deviceId];
        const double fraction = std::clamp((x - hit.slider.left()) / hit.slider.width(), 0.0, 1.0);
        state.budgetPercent = std::clamp(qRound(fraction * 20.0) * 5, 5, 100);
        state.status = FrontierDeviceControlStatus::Idle;
        state.detail.clear();
        update();
    }

    void requestDeviceControl(const DeviceControlHit& hit)
    {
        DeviceControlState& state = m_deviceControls[hit.deviceId];
        state.requestId = QStringLiteral("ui-%1-%2")
                              .arg(QDateTime::currentMSecsSinceEpoch())
                              .arg(++m_deviceRequestSequence);
        if (!m_deviceControlHandler || !hit.supported) {
            // An unavailable capability is neutral, not a rejected command:
            // no backend request was emitted and no failure should be painted.
            state.status = FrontierDeviceControlStatus::Idle;
            state.requestId.clear();
            state.detail = hit.kind == QLatin1String("GPU")
                ? QStringLiteral("GPU CONTROL HANDLER NOT CONNECTED · NO COMMAND SENT")
                : QStringLiteral("BACKEND CONTROL NOT CONNECTED");
            update();
            return;
        }
        state.status = FrontierDeviceControlStatus::Pending;
        state.detail = QStringLiteral("AWAITING BACKEND");
        FrontierDeviceControlCommand command;
        command.requestId = state.requestId;
        command.deviceId = hit.deviceId;
        command.budgetKind = hit.kind == QLatin1String("CPU")
            ? FrontierDeviceBudgetKind::CpuThreads
            : FrontierDeviceBudgetKind::GpuPowerWorkShare;
        command.enabled = state.enabled;
        command.budgetPercent = state.budgetPercent;
        command.requestedUtc = QDateTime::currentDateTimeUtc();
        m_deviceControlHandler(command);
        update();
    }

    void recordLaneSample(const FrontierTelemetrySnapshot& snapshot, bool secondary)
    {
        if (!snapshot.authoritative || snapshot.stale || snapshot.sequence < 0) return;
        if (!snapshot.runId.isEmpty() && !m_sessionCandidateBaselines.contains(snapshot.runId)) {
            bool baselineOk = false;
            const qulonglong baseline = snapshot.cumulativeGapCandidates.toULongLong(&baselineOk);
            if (baselineOk) m_sessionCandidateBaselines.insert(snapshot.runId, baseline);
        }
        QVector<LaneSample>& history = secondary ? m_secondaryHistory : m_primaryHistory;
        if (!history.isEmpty() && history.constLast().sequence == snapshot.sequence) return;
        LaneSample sample;
        sample.sequence = snapshot.sequence;
        sample.observedUtc = snapshot.observedUtc;
        sample.utilizationEmitted = snapshot.gpuSmUtilPercent.has_value();
        sample.utilization = snapshot.gpuSmUtilPercent.value_or(0.0);
        bool usedOk = false;
        bool totalOk = false;
        const double used = snapshot.gpuVramUsedBytes.toDouble(&usedOk);
        const double total = snapshot.gpuVramTotalBytes.toDouble(&totalOk);
        sample.vramEmitted = usedOk && totalOk && total > 0.0;
        sample.vramFraction = sample.vramEmitted ? used / total : 0.0;
        sample.powerEmitted = snapshot.gpuPowerWatts.has_value();
        sample.powerWatts = snapshot.gpuPowerWatts.value_or(0.0);
        sample.temperatureEmitted = snapshot.gpuTemperatureC.has_value();
        sample.temperatureC = snapshot.gpuTemperatureC.value_or(0.0);
        const std::optional<double> displayedPositions = FrontierDisplayedRate(
            snapshot.e2eWindowPositionsPerSecond, snapshot.e2ePositionsPerSecond);
        sample.rateEmitted = displayedPositions.has_value();
        sample.positionsPerSecond = displayedPositions.value_or(0.0);
        history.append(sample);
        while (history.size() > 180) history.removeFirst();
    }

    void drawFieldTexture(QPainter& painter)
    {
        painter.save();
        painter.setPen(Qt::NoPen);
        for (int y = 86; y < height() - 55; y += 34) {
            for (int x = 26 + ((y / 34) % 2) * 17; x < width() - 25; x += 34) {
                const int alpha = 8 + ((x * 13 + y * 7) % 11);
                painter.setBrush(QColor(74, 222, 196, alpha));
                painter.drawEllipse(QPointF(x, y), 0.8, 0.8);
            }
        }
        painter.restore();
    }

    void drawRunKpis(QPainter& painter,
                     const QRectF& area,
                     const QVector<const FrontierTelemetrySnapshot*>& lanes)
    {
        std::vector<FrontierPairCheckLane> pairLanes;
        QSet<QString> activeSearchRunIds;
        QHash<QString, qulonglong> cumulativeCandidatesByRun;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            const bool active = minerLaneLive(*lane);
            const bool searchLane = lane->engineId != QLatin1String("frontier-exact-cpu-verifier");
            if (!active || !searchLane) continue;
            activeSearchRunIds.insert(lane->runId);
            const std::optional<qulonglong> sessionCandidates = sessionCandidateDelta(*lane);
            if (sessionCandidates) {
                cumulativeCandidatesByRun[lane->runId] = std::max(
                    cumulativeCandidatesByRun.value(lane->runId, 0ULL), *sessionCandidates);
            }
            QString partitionStart;
            QString partitionEnd;
            if (lane->raw.value(QStringLiteral("data")).isObject()) {
                const QJsonObject data = lane->raw.value(QStringLiteral("data")).toObject();
                if (data.value(QStringLiteral("search_partition")).isObject()) {
                    const QJsonObject partition =
                        data.value(QStringLiteral("search_partition")).toObject();
                    partitionStart = partition.value(QStringLiteral("start")).toString();
                    partitionEnd = partition.value(QStringLiteral("end")).toString();
                }
            }
            const std::optional<double> pairRate = lane->gapPairsWindowPerSecond
                ? lane->gapPairsWindowPerSecond
                : (lane->epochGapPairsPerSecond ? lane->epochGapPairsPerSecond
                                                 : lane->gapPairsTestedPerSecond);
            pairLanes.push_back({true,
                                 pairRate,
                                 partitionStart.toStdString(),
                                 partitionEnd.toStdString()});
        }
        qulonglong candidates = 0;
        for (auto it = cumulativeCandidatesByRun.constBegin();
             it != cumulativeCandidatesByRun.constEnd(); ++it) candidates += it.value();
        int exact = 0;
        std::optional<double> bestRunMerit;
        std::optional<double> bestAllMerit;
        const CandidatePoint* latestGap = nullptr;
        for (const CandidatePoint& point : m_candidates) {
            if (!candidateNetworkEligible(point)) continue;
            const bool isExact = candidateExact(point);
            if (isExact && (!bestAllMerit || point.merit > *bestAllMerit)) {
                bestAllMerit = point.merit;
            }
            const bool inSelectedDataset = m_showFullHistory ||
                activeSearchRunIds.contains(point.runId);
            if (isExact && inSelectedDataset && point.observedUtc.isValid() &&
                (!latestGap || point.observedUtc > latestGap->observedUtc)) {
                latestGap = &point;
            }
            if (!activeSearchRunIds.contains(point.runId)) continue;
            const bool inUiSession =
                point.observedUtc.toMSecsSinceEpoch() >= m_uiSessionStartedUtcMs;
            if (inUiSession && isExact) ++exact;
            if (inUiSession && isExact &&
                (!bestRunMerit || point.merit > *bestRunMerit)) {
                bestRunMerit = point.merit;
            }
        }
        qint64 activeRunStartMs = -1;
        for (const QString& runId : activeSearchRunIds) {
            const auto started = m_legacyRunStartedUtcMs.constFind(runId);
            if (started == m_legacyRunStartedUtcMs.cend()) continue;
            activeRunStartMs = activeRunStartMs < 0
                ? *started : std::min(activeRunStartMs, *started);
        }
        const qint64 exactWindowStartMs = activeRunStartMs >= 0
            ? std::max(activeRunStartMs, m_uiSessionStartedUtcMs)
            : -1;
        const double exactElapsedSeconds = exactWindowStartMs >= 0
            ? std::max(0.001, (QDateTime::currentMSecsSinceEpoch() - exactWindowStartMs) / 1000.0)
            : 0.0;
        const std::optional<double> exactGapsPerSecond = exactElapsedSeconds > 0.0
            ? std::optional<double>(static_cast<double>(exact) / exactElapsedSeconds)
            : std::nullopt;
        const auto adaptiveExactRate = [](const std::optional<double>& perSecond) {
            if (!perSecond || !std::isfinite(*perSecond) || *perSecond < 0.0)
                return QStringLiteral("AWAIT");
            double value = *perSecond * 3600.0;
            QString unit = QStringLiteral("gaps/h");
            if (*perSecond >= 1.0) {
                value = *perSecond;
                unit = QStringLiteral("gaps/s");
            } else if (*perSecond * 60.0 >= 1.0) {
                value = *perSecond * 60.0;
                unit = QStringLiteral("gaps/min");
            }
            const int decimals = value >= 100.0 ? 1 : (value >= 10.0 ? 2 : 3);
            return QStringLiteral("%1 %2").arg(value, 0, 'f', decimals).arg(unit);
        };
        const auto exactHourlyRate = [](const std::optional<double>& perSecond) {
            if (!perSecond || !std::isfinite(*perSecond) || *perSecond < 0.0)
                return QStringLiteral("AWAIT");
            const double perHour = *perSecond * 3600.0;
            return QStringLiteral("%1 gaps/h").arg(qRound64(perHour));
        };
        const auto compactRate = [](const std::optional<double>& rate) {
            if (!rate) return QStringLiteral("AWAIT");
            if (*rate >= 1.0e9) return QStringLiteral("%1 G").arg(*rate / 1.0e9, 0, 'f', 2);
            if (*rate >= 1.0e6) return QStringLiteral("%1 M").arg(*rate / 1.0e6, 0, 'f', 2);
            if (*rate >= 1.0e3) return QStringLiteral("%1 K").arg(*rate / 1.0e3, 0, 'f', 1);
            return QString::number(*rate, 'f', 0);
        };
        if (m_legacyR4Mode) {
            // Wallet/network telemetry is independent of a miner lane.  Keep
            // the authoritative RPC sample outside the rapidly replaced
            // per-GPU snapshots; otherwise the next Diamond journal heartbeat
            // can erase the tile back to AWAIT.
            std::optional<double> networkPps = m_legacyNetworkPrimesPerSecond;
            std::optional<double> networkDifficulty = m_legacyNetworkDifficulty;
            std::optional<double> minerPps;
            std::optional<double> physicalPrp;
            std::optional<double> physicalPairs;
            std::optional<double> diamondRows;
            double diamondRowsScanned = 0.0;
            qulonglong diamondExactTotal = 0;
            bool diamondActive = false;
            QStringList profiles;
            QStringList activeShifts;
            QStringList activeMerits;
            qulonglong acceptedBlocks = 0;
            qulonglong rejectedBlocks = 0;
            qulonglong staleBlocks = 0;
            static const QRegularExpression blockStatus(
                QStringLiteral("^A(\\d+)/R(\\d+)/S(\\d+)$"));
            for (const FrontierTelemetrySnapshot* lane : lanes) {
                if (!lane) continue;
                const bool diamondLane = lane->engineId.contains(
                    QStringLiteral("diamond"), Qt::CaseInsensitive) ||
                    lane->raw.value(QStringLiteral("diamond_continuous")).toBool(false);
                diamondActive = diamondActive || (diamondLane && minerLaneLive(*lane));
                if (!lane->engineProfile.isEmpty() && !profiles.contains(lane->engineProfile)) {
                    profiles.append(lane->engineProfile);
                }
                if (!diamondLane && minerLaneLive(*lane)) {
                    if (lane->computeShift) {
                        const QString shift = QString::number(*lane->computeShift);
                        if (!activeShifts.contains(shift)) activeShifts.append(shift);
                    }
                    static const QRegularExpression meritPattern(
                        QStringLiteral("(?:^|[^A-Z0-9])M([0-9]+(?:\\.[0-9]+)?)"),
                        QRegularExpression::CaseInsensitiveOption);
                    const auto meritMatch = meritPattern.match(lane->engineProfile);
                    if (meritMatch.hasMatch() &&
                        !activeMerits.contains(meritMatch.captured(1))) {
                        activeMerits.append(meritMatch.captured(1));
                    }
                }
                const auto accumulate = [](std::optional<double>& total,
                                           const std::optional<double>& value) {
                    if (!value || !std::isfinite(*value) || *value < 0.0) return;
                    total = total.value_or(0.0) + *value;
                };
                accumulate(physicalPrp, lane->powmPerSecond);
                accumulate(physicalPairs, lane->gapPairsTestedPerSecond);
                if (diamondLane) {
                    accumulate(diamondRows, FrontierDisplayedRate(
                        lane->e2eWindowPositionsPerSecond,
                        lane->e2ePositionsPerSecond));
                    const QJsonValue scannedValue = lane->raw.value(
                        QStringLiteral("diamond_cumulative_rows"));
                    if (scannedValue.isDouble() && scannedValue.toDouble() > 0.0) {
                        diamondRowsScanned += scannedValue.toDouble();
                    }
                    const QJsonValue exactValue = lane->raw.value(
                        QStringLiteral("diamond_exact_total"));
                    if (exactValue.isDouble() && exactValue.toDouble() >= 0.0) {
                        diamondExactTotal +=
                            static_cast<qulonglong>(exactValue.toDouble());
                    }
                }
                const QJsonValue minerValue = lane->raw.value(
                    QStringLiteral("legacy_estimated_pps"));
                if (minerValue.isDouble() && std::isfinite(minerValue.toDouble()) &&
                    minerValue.toDouble() >= 0.0) {
                    minerPps = minerPps.value_or(0.0) + minerValue.toDouble();
                }
                const QJsonValue networkValue = lane->raw.value(
                    QStringLiteral("legacy_network_primesps"));
                if (!networkPps && networkValue.isDouble() &&
                    std::isfinite(networkValue.toDouble()) && networkValue.toDouble() >= 0.0) {
                    networkPps = networkValue.toDouble();
                }
                const QJsonValue difficultyValue = lane->raw.value(
                    QStringLiteral("legacy_network_difficulty"));
                if (!networkDifficulty && difficultyValue.isDouble() &&
                    std::isfinite(difficultyValue.toDouble()) &&
                    difficultyValue.toDouble() > 0.0) {
                    networkDifficulty = difficultyValue.toDouble();
                }
                const auto match = blockStatus.match(lane->bestStatus);
                if (match.hasMatch()) {
                    acceptedBlocks += match.captured(1).toULongLong();
                    rejectedBlocks += match.captured(2).toULongLong();
                    staleBlocks += match.captured(3).toULongLong();
                }
            }
            QString configValue = profiles.isEmpty()
                ? QStringLiteral("AWAIT")
                : profiles.join(QStringLiteral(" + ")).toUpper();
            if (!diamondActive && (!activeShifts.isEmpty() || !activeMerits.isEmpty())) {
                QStringList exactConfig;
                if (!activeShifts.isEmpty())
                    exactConfig.append(QStringLiteral("S%1").arg(activeShifts.join(QStringLiteral("/S"))));
                if (!activeMerits.isEmpty())
                    exactConfig.append(QStringLiteral("M%1").arg(activeMerits.join(QStringLiteral("/M"))));
                configValue = exactConfig.join(QStringLiteral(" · "));
            }
            // What the card is really mining, or the choice of tab 02 while it is stopped.
            const QString configuredShift = qEnvironmentVariable("GAPMINER_SHOWN_SHIFT");
            const QString configuredMerit = qEnvironmentVariable("GAPMINER_SHOWN_MERIT");
            const QString configuredCrt = qEnvironmentVariable("GAPMINER_SHOWN_CRT");
            if (!configuredShift.isEmpty())
                configValue = configuredMerit.isEmpty()
                    ? QStringLiteral("SHIFT %1").arg(configuredShift)
                    : QStringLiteral("SHIFT %1 · M%2").arg(configuredShift, configuredMerit);
            const QString latestLabel = latestGap
                ? QStringLiteral("LATEST GAP · %1 · S%2")
                      .arg(latestGap->observedUtc.toLocalTime().toString(QStringLiteral("HH:mm")),
                           latestGap->computeShift
                               ? QString::number(*latestGap->computeShift)
                               : QString::fromUtf8("—"))
                : QStringLiteral("LATEST GAP");
            const QString latestValue = latestGap
                ? QStringLiteral("Δ %1 · M %2")
                      .arg(latestGap->gap, 0, 'f', 0)
                      .arg(latestGap->merit, 0, 'f', 6)
                : QStringLiteral("AWAIT");
            const QString latestTooltip = latestGap
                ? QStringLiteral("Latest exact gap · %1 · Δ %2 · merit %3 · shift %4 · device %5 · proof %6")
                      .arg(latestGap->observedUtc.toLocalTime().toString(QStringLiteral("dd/MM/yyyy HH:mm:ss")))
                      .arg(latestGap->gap, 0, 'f', 0)
                      .arg(latestGap->merit, 0, 'f', 6)
                      .arg(latestGap->computeShift
                               ? QString::number(*latestGap->computeShift)
                               : QString::fromUtf8("—"),
                           latestGap->deviceName.isEmpty() ? latestGap->deviceId
                                                           : latestGap->deviceName,
                           latestGap->status)
                : QStringLiteral("No exact live gap has been emitted in this UI history yet.");
            const QLocale metricLocale(QLocale::English);
            const std::optional<double> candidatesPerMillion =
                diamondRowsScanned > 0.0
                    ? std::optional<double>(static_cast<double>(candidates) * 1.0e6 /
                                            diamondRowsScanned)
                    : std::nullopt;
            const QString workLabel = diamondActive
                ? QStringLiteral("CRST ROWS/s · CAND/M ROWS")
                : QStringLiteral("MINER PPS · PHYSICAL PRP/s");
            const QString workValue = diamondActive
                ? QStringLiteral("%1 · %2")
                      .arg(compactRate(diamondRows), compactRate(candidatesPerMillion))
                : QStringLiteral("%1 · %2")
                      .arg(compactRate(minerPps), compactRate(physicalPrp));
            const QString workTooltip = diamondActive
                ? QStringLiteral("CRST rows/s is measured complete geometry-row throughput. CAND/M rows is the observed probable-candidate yield normalized per million CRST rows; it is not a probability or Gapcoin PPS.")
                : QStringLiteral("MINER PPS is the legacy Gapcoin engine's calibrated/model work-rate metric. PHYSICAL PRP/s is the measured base-2 probable-prime test completion rate. They are different units and are never substituted for each other.");
            const QString yieldLabel = diamondActive
                ? QStringLiteral("CANDIDATES · EXACT CLOSED · EXACT GAP RATE")
                : QStringLiteral("INTERVALS/s · GAPS/h · A/R/S");
            const QString yieldValue = diamondActive
                ? QStringLiteral("%1 · %2 · %3")
                      .arg(metricLocale.toString(candidates),
                           metricLocale.toString(diamondExactTotal),
                           adaptiveExactRate(exactGapsPerSecond))
                : QStringLiteral("%1 · %2 · %3/%4/%5")
                      .arg(compactRate(physicalPairs), exactHourlyRate(exactGapsPerSecond))
                      .arg(acceptedBlocks).arg(rejectedBlocks).arg(staleBlocks);
            const QString yieldTooltip = diamondActive
                ? QStringLiteral("Current Diamond run: distinct probable candidates, independently closed exact gaps, and their exact wall-clock production rate. The unit changes from gaps/h to gaps/min to gaps/s; CRST rows remaining stay in the central live dashboard.")
                : QStringLiteral("Intervals/s is the instantaneous physical completed search-interval rate. Gaps/h is the rounded exact-gap rate observed in the active UI/run window over that same wall-clock window; it is empirical, not a theoretical guarantee. A/R/S are wallet submissions accepted by the node / rejected by the node / stale because the chain tip changed.");
            struct LegacyKpi {
                QString label;
                QString value;
                QColor color;
                QString tooltip;
            };
            const QVector<LegacyKpi> legacyKpis{
                {configuredCrt.isEmpty() ? QStringLiteral("MINER CONFIG") : configuredCrt, configValue,
                 QColor(QStringLiteral("#69efc5")),
                 QStringLiteral("CRT file, shift and merit being mined. Choose them in tab 02.")},
                {workLabel, workValue,
                 QColor(QStringLiteral("#46c8ee")),
                 workTooltip},
                {yieldLabel, yieldValue,
                   QColor(QStringLiteral("#ffd166")),
                   yieldTooltip},
                {QStringLiteral("NETWORK PPS · NETWORK DIFFICULTY"),
                  QStringLiteral("%1 · %2")
                      .arg(compactRate(networkPps),
                           networkDifficulty
                               ? QString::number(*networkDifficulty, 'f', 3)
                               : QStringLiteral("AWAIT")),
                  QColor(QStringLiteral("#e28cff")),
                  QStringLiteral("Network prime-search rate (networkprimesps, PPS) and current network difficulty reported directly by the selected Gapcoin wallet getmininginfo RPC. PPS is Gapcoin's network-work unit; it is not SHA hash/s.")},
                {latestLabel, latestValue, QColor(QStringLiteral("#ffad4a")), latestTooltip},
            };
            const qreal gap = 6.0;
            // The configuration tile contains the shortest payload, while the
            // physical-yield tile carries three independent units.  Equal
            // fifths made the leading part of "INTERVALS/s" disappear at the
            // compact window width, so distribute the same total width by
            // content instead of shrinking the label until it is unreadable.
            const QVector<qreal> tileWeights{0.72, 1.08, 1.32, 1.08, 0.80};
            const qreal usableWidth = area.width() - gap * (legacyKpis.size() - 1);
            qreal tileLeft = area.left();
            for (int index = 0; index < legacyKpis.size(); ++index) {
                const LegacyKpi& kpi = legacyKpis.at(index);
                const qreal tileWidth = index + 1 == legacyKpis.size()
                    ? area.right() - tileLeft
                    : usableWidth * tileWeights.at(index) / 5.0;
                const QRectF tile(tileLeft, area.top(), tileWidth, area.height());
                painter.setBrush(QColor(2, 16, 24, 235));
                painter.setPen(QPen(Alpha(kpi.color, 120), 1));
                painter.drawRoundedRect(tile, 7, 7);
                QFont labelFont = Font(7, QFont::DemiBold, true);
                while (labelFont.pointSize() > 6 &&
                       QFontMetrics(labelFont).horizontalAdvance(kpi.label) >
                           qFloor(tile.width() - 14)) {
                    labelFont.setPointSize(labelFont.pointSize() - 1);
                }
                const int labelWidth = QFontMetrics(labelFont).horizontalAdvance(kpi.label);
                if (labelWidth > qFloor(tile.width() - 14)) {
                    labelFont.setStretch(std::clamp(
                        qFloor(100.0 * (tile.width() - 14) / labelWidth), 1, 100));
                }
                painter.setFont(labelFont);
                painter.setPen(Alpha(kpi.color, 190));
                const QRectF labelRect = tile.adjusted(7, 1, -7, -15);
                painter.drawText(labelRect, Qt::AlignRight | Qt::AlignVCenter, kpi.label);
                QFont valueFont = Font(11, QFont::DemiBold, true);
                while (valueFont.pointSize() > 7 &&
                       QFontMetrics(valueFont).horizontalAdvance(kpi.value) >
                           qFloor(tile.width() - 14)) {
                    valueFont.setPointSize(valueFont.pointSize() - 1);
                }
                const int valueWidth = QFontMetrics(valueFont).horizontalAdvance(kpi.value);
                if (valueWidth > qFloor(tile.width() - 14)) {
                    valueFont.setStretch(std::clamp(
                        qFloor(100.0 * (tile.width() - 14) / valueWidth), 1, 100));
                }
                painter.setFont(valueFont);
                painter.setPen(QColor(QStringLiteral("#f2fffc")));
                const QRectF valueRect = tile.adjusted(7, 10, -7, -1);
                painter.drawText(valueRect, Qt::AlignRight | Qt::AlignVCenter, kpi.value);
                m_uiTooltipHits.append({tile, kpi.tooltip});
                tileLeft += tileWidth + gap;
            }
            return;
        }
        const FrontierTelemetrySnapshot* active281 = nullptr;
        const FrontierTelemetrySnapshot* active16640 = nullptr;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            if (!minerLaneLive(*lane) || lane->sourceMode != QLatin1String("live")) continue;
            if (lane->numberBits && *lane->numberBits == 281 && !active281) active281 = lane;
            if (lane->numberBits && *lane->numberBits == 16640 && !active16640) active16640 = lane;
        }
        QString reference281 = QStringLiteral("NOT ACTIVE · WALL — · KERNEL —");
        if (active281) {
            const std::optional<double> wallPairs = active281->gapPairsWindowPerSecond
                ? active281->gapPairsWindowPerSecond
                : active281->epochGapPairsPerSecond;
            const QJsonObject data = active281->raw.value(QStringLiteral("data")).toObject();
            std::optional<double> kernelPairs;
            const QJsonValue emittedKernel = data.value(QStringLiteral("kernel_pair_checks_s"));
            if (emittedKernel.isDouble() && std::isfinite(emittedKernel.toDouble()) &&
                emittedKernel.toDouble() >= 0.0) kernelPairs = emittedKernel.toDouble();
            reference281 = QStringLiteral("ACTIVE · WALL %1 · KERNEL %2")
                .arg(compactRate(wallPairs), compactRate(kernelPairs));
        }
        QString extreme16640 = QStringLiteral("NOT ACTIVE · LAST COMPLETED —");
        if (active16640) {
            extreme16640 = QStringLiteral("ACTIVE · LAST COMPLETED %1 FERMAT/s")
                .arg(compactRate(active16640->powmPerSecond));
        }
        std::optional<double> latestTargetMerit;
        if (m_targetCurve.accepted && m_targetCurve.snapshot.points.size() > 0) {
            latestTargetMerit = m_targetCurve.snapshot.points.back().targetMerit;
        }
        QString frontierMeritValue = QStringLiteral("RUN %1 · ALL %2")
            .arg(bestRunMerit ? QString::number(*bestRunMerit, 'f', 3)
                              : QString::fromUtf8("—"),
                 bestAllMerit ? QString::number(*bestAllMerit, 'f', 3)
                              : QString::fromUtf8("—"));
        if (bestAllMerit && latestTargetMerit) {
            const double delta = *bestAllMerit - *latestTargetMerit;
            frontierMeritValue = QStringLiteral("%1  /  T %2  /  Δ %3%4")
                .arg(*bestAllMerit, 0, 'f', 3)
                .arg(*latestTargetMerit, 0, 'f', 3)
                .arg(delta >= 0.0 ? QStringLiteral("+") : QString{})
                .arg(delta, 0, 'f', 3);
        }
        struct Kpi { QString label; QString value; QColor color; };
        const QVector<Kpi> kpis{
            {QStringLiteral("281b REFERENCE / ACTIVE"), reference281,
             QColor(QStringLiteral("#69efc5"))},
            {QStringLiteral("DETAIL EXTREME 16640b"), extreme16640,
             QColor(QStringLiteral("#ffad4a"))},
            {m_legacyR4Mode ? QStringLiteral("SESSION MERIT") : QStringLiteral("FRONTIER MERIT"), frontierMeritValue,
             QColor(QStringLiteral("#e28cff"))},
        };
        const qreal gap = 6.0;
        const qreal tileWidth = (area.width() - gap * (kpis.size() - 1)) / kpis.size();
        for (int index = 0; index < kpis.size(); ++index) {
            const Kpi& kpi = kpis.at(index);
            const QRectF tile(area.left() + index * (tileWidth + gap), area.top(),
                              tileWidth, area.height());
            painter.setBrush(QColor(2, 16, 24, 235));
            painter.setPen(QPen(Alpha(kpi.color, 120), 1));
            painter.drawRoundedRect(tile, 7, 7);
            painter.setFont(Font(7, QFont::DemiBold, true));
            painter.setPen(Alpha(kpi.color, 190));
            painter.drawText(tile.adjusted(7, 1, -7, -15),
                             Qt::AlignLeft | Qt::AlignVCenter, kpi.label);
            painter.setFont(Font(11, QFont::DemiBold, true));
            painter.setPen(QColor(QStringLiteral("#f2fffc")));
            painter.drawText(tile.adjusted(7, 10, -7, -1),
                             Qt::AlignRight | Qt::AlignVCenter, kpi.value);
            if (index == 0) {
                m_uiTooltipHits.append({tile,
                    active281
                        ? QStringLiteral("Only a physically active source=live 281-bit lane may populate this reference. WALL is a wall-window/epoch pair rate; KERNEL remains unavailable unless the producer emits kernel_pair_checks_s explicitly.")
                        : QStringLiteral("No physically active source=live 281-bit lane. The UI refuses to relabel a 16640-bit ledger result as the 281-bit reference.")});
            } else if (index == 1) {
                m_uiTooltipHits.append({tile,
                    QStringLiteral("Extreme-size detail is isolated from the 281-bit reference. LAST COMPLETED is the producer-emitted completed-ledger Fermat rate, never an instantaneous active-slice rate.")});
            }
        }
    }

    void drawTopTelemetry(QPainter& painter)
    {
        const QColor mint(QStringLiteral("#69efc5"));
        const QColor cyan(QStringLiteral("#46c8ee"));
        painter.fillRect(QRectF(0, 0, width(), 82), QColor(1, 9, 14, 226));
        painter.setPen(QPen(QColor(40, 93, 103, 160), 1));
        painter.drawLine(QPointF(0, 81.5), QPointF(width(), 81.5));

        if (!m_logo.isNull()) {
            const QPixmap logo = m_logo.scaled(QSize(78, 78), Qt::KeepAspectRatio,
                                               Qt::SmoothTransformation);
            const QRectF logoTarget(6 + (78 - logo.width()) / 2.0,
                                    2 + (78 - logo.height()) / 2.0,
                                    logo.width(), logo.height());
            painter.drawPixmap(logoTarget, logo, logo.rect());
        }
        painter.setFont(Font(22, QFont::DemiBold));
        painter.setPen(QColor(QStringLiteral("#edf9f7")));
        painter.drawText(QPointF(96, 35), m_legacyR4Mode
            ? QStringLiteral("GAPMINER HORIZON")
            : QStringLiteral("GAPCOIN FRONTIER"));
        if (!m_legacyR4Mode) {
            painter.setFont(Font(10, QFont::DemiBold));
            painter.setPen(mint);
            painter.drawText(QPointF(97, 59),
                             QStringLiteral("PRIME GAP OBSERVATORY · Δ = q − p"));
        }
        if (!m_legacyR4Mode) drawModulo30Signature(painter, QPointF(382, 36));

        const bool legacyRpcFresh = m_legacyR4Mode && m_lastLegacyRpcSuccessUtcMs > 0 &&
            QDateTime::currentMSecsSinceEpoch() - m_lastLegacyRpcSuccessUtcMs <= 30000;
        const bool rpcAuthoritative = (m_hasSnapshot && m_snapshot.authoritative()) ||
            legacyRpcFresh;
        QString rpcTelemetry;
        if (legacyRpcFresh) {
            const QJsonValue heightValue = m_telemetry.raw.value(
                QStringLiteral("legacy_block_height"));
            const QString height = m_legacyNetworkBlockHeight
                ? QString::number(*m_legacyNetworkBlockHeight)
                : heightValue.isDouble()
                ? QString::number(static_cast<qulonglong>(heightValue.toDouble()))
                : QString::fromUtf8("—");
            rpcTelemetry = QStringLiteral("WALLET RPC · CONNECTED · HEIGHT %1").arg(height);
        } else if (rpcAuthoritative) {
            const QString height = JsonInteger(m_snapshot.blockchain.object, "blocks");
            const QString peers = JsonInteger(m_snapshot.network.object, "connections");
            const QString network = JsonText(m_snapshot.network.object, "networkactive").toUpper();
            rpcTelemetry = QStringLiteral("RPC ONLINE  ·  HEIGHT %1  ·  PEERS %2  ·  LAN %3  ·  GENESIS %4")
                               .arg(height.isEmpty() ? QStringLiteral("UNAVAILABLE") : height,
                                    peers.isEmpty() ? QStringLiteral("UNAVAILABLE") : peers,
                                    network.isEmpty() ? QStringLiteral("UNAVAILABLE") : network,
                                    CompactHash(m_snapshot.genesis.text.toLower()));
        } else {
            rpcTelemetry = m_legacyR4Mode
                ? QStringLiteral("WALLET RPC · AWAITING CONNECTION")
                : QStringLiteral("RPC OFFLINE · CHAIN DATA HIDDEN");
        }
        painter.setFont(Font(10, QFont::DemiBold, true));
        painter.setPen(rpcAuthoritative ? mint : QColor(QStringLiteral("#ff7e91")));
        const QRectF telemetryRect(450, 16, width() - 470, 19);
        painter.drawText(telemetryRect, Qt::AlignRight | Qt::AlignVCenter, rpcTelemetry);
        if (!rpcAuthoritative) {
            m_uiTooltipHits.append({telemetryRect,
                QStringLiteral("RPC offline; chain identity and values are withheld, and no substitute values are synthesized")});
        }

        const QVector<const FrontierTelemetrySnapshot*> lanes = minerLanes();
        int liveMinerCount = 0;
        for (const FrontierTelemetrySnapshot* lane : lanes) liveMinerCount += minerLaneLive(*lane) ? 1 : 0;
        const qreal kpiLeft = m_legacyR4Mode ? 96.0 : 450.0;
        drawRunKpis(painter, QRectF(kpiLeft, 43, width() - kpiLeft - 20, 31), lanes);
    }

    void drawGauge(QPainter& painter,
                   const QPointF& center,
                   qreal radius,
                   double fraction,
                   const QColor& color,
                   const QString& value,
                   const QString& label,
                   qreal labelWidth = 0.0)
    {
        HorizonDeviceVisuals::gauge(painter,center,radius,fraction,color,value,label,labelWidth);
    }

    void drawSparkline(QPainter& painter,
                       const QRectF& area,
                       const QVector<LaneSample>& history,
                       const QColor& color,
                       bool showLabel = true)
    {
        painter.save();
        painter.setPen(QPen(QColor(40, 81, 88, 80), 1));
        for (int i = 1; i < 4; ++i) {
            const qreal y = area.top() + area.height() * i / 4.0;
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
        }
        if (history.size() >= 2) {
            QPainterPath path;
            bool drawing = false;
            for (int i = 0; i < history.size(); ++i) {
                const qreal x = area.left() + area.width() * i / static_cast<qreal>(history.size() - 1);
                if (!history.at(i).utilizationEmitted) {
                    drawing = false;
                    continue;
                }
                const qreal y = area.bottom() - area.height() *
                    std::clamp(history.at(i).utilization / 100.0, 0.0, 1.0);
                if (!drawing) {
                    path.moveTo(x, y);
                    drawing = true;
                } else {
                    path.lineTo(x, y);
                }
            }
            painter.setPen(QPen(color, 1.7));
            painter.drawPath(path);
        }
        if (showLabel) {
            painter.setFont(Font(7, QFont::DemiBold, true));
            painter.setPen(Alpha(color, 150));
            painter.drawText(QRectF(area.left(), area.top() - 14, area.width(), 12),
                             Qt::AlignLeft, QStringLiteral("NVML GPU-BUSY SAMPLES / NOT SM OCCUPANCY"));
        }
        painter.restore();
    }

    void drawLaneDashboard(QPainter& painter,
                           const QRectF& card,
                           const FrontierTelemetrySnapshot& lane,
                           const QVector<LaneSample>& history,
                           const QString& laneName,
                           const QColor& color)
    {
        painter.save();
        QLinearGradient panel(card.topLeft(), card.bottomRight());
        panel.setColorAt(0.0, QColor(7, 31, 34, 220));
        panel.setColorAt(1.0, QColor(3, 13, 24, 235));
        painter.setBrush(panel);
        painter.setPen(QPen(Alpha(color, 90), 1));
        painter.drawRoundedRect(card, 14, 14);

        const bool live = lane.authoritative && !lane.stale;
        painter.setFont(Font(10, QFont::DemiBold, true));
        painter.setPen(live ? color : QColor(QStringLiteral("#ff7e91")));
        painter.drawText(QRectF(card.left() + 16, card.top() + 11, card.width() - 32, 18),
                         Qt::AlignLeft | Qt::AlignVCenter,
                         QStringLiteral("GPU %1  /  %2  /  %3")
                             .arg(laneName,
                                  lane.gpuName.isEmpty() ? QStringLiteral("NO PHYSICAL SOURCE") : lane.gpuName,
                                  live ? lane.state.toUpper() : QStringLiteral("DISCONNECTED")));

        std::optional<double> sustainedUtil;
        QString sustainedLabel = QStringLiteral("UNQUALIFIED");
        if (lane.gpuSmUtilMedianPercent && lane.gpuSampleWindowSeconds &&
            *lane.gpuSampleWindowSeconds >= 5.0) {
            sustainedUtil = lane.gpuSmUtilMedianPercent;
            sustainedLabel = QStringLiteral("GPU BUSY MED");
        } else if (lane.kernelDutyFraction) {
            sustainedUtil = std::clamp(*lane.kernelDutyFraction * 100.0, 0.0, 100.0);
            sustainedLabel = QStringLiteral("KERNEL DUTY");
        }
        bool usedOk = false;
        bool totalOk = false;
        const double used = lane.gpuVramUsedBytes.toDouble(&usedOk);
        const double total = lane.gpuVramTotalBytes.toDouble(&totalOk);
        const double vram = usedOk && totalOk && total > 0.0 ? used / total : 0.0;
        drawGauge(painter, QPointF(card.left() + 74, card.top() + 84), 43,
                  sustainedUtil.value_or(0.0) / 100.0, color,
                  live && sustainedUtil
                      ? QStringLiteral("%1%").arg(*sustainedUtil, 0, 'f', 0)
                      : QStringLiteral("--"),
                  sustainedLabel);
        drawGauge(painter, QPointF(card.left() + 174, card.top() + 84), 43, vram, color,
                  live ? QStringLiteral("%1%").arg(vram * 100.0, 0, 'f', 0) : QStringLiteral("--"),
                  QStringLiteral("VRAM"));

        const auto rateText = [](const std::optional<double>& rate) {
            if (!rate) return QStringLiteral("NOT EMITTED");
            if (*rate >= 1.0e9) return QStringLiteral("%1 G/s").arg(*rate / 1.0e9, 0, 'f', 2);
            if (*rate >= 1.0e6) return QStringLiteral("%1 M/s").arg(*rate / 1.0e6, 0, 'f', 2);
            if (*rate >= 1.0e3) return QStringLiteral("%1 K/s").arg(*rate / 1.0e3, 0, 'f', 1);
            return QStringLiteral("%1 /s").arg(*rate, 0, 'f', 0);
        };
        const qreal infoX = card.left() + 232;
        painter.setFont(Font(8, QFont::DemiBold, true));
        painter.setPen(Alpha(color, 170));
        painter.drawText(QRectF(infoX, card.top() + 43, card.right() - infoX - 12, 14),
                         Qt::AlignLeft, QStringLiteral("PHYSICAL TELEMETRY"));
        painter.setFont(Font(10, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#effcf9")));
        painter.drawText(QRectF(infoX, card.top() + 61, card.right() - infoX - 12, 18),
                         Qt::AlignLeft,
                         QStringLiteral("%1 W   ·   %2 °C")
                             .arg(lane.gpuPowerWatts ? QString::number(*lane.gpuPowerWatts, 'f', 1)
                                                     : QStringLiteral("--"),
                                  lane.gpuTemperatureC ? QString::number(*lane.gpuTemperatureC, 'f', 0)
                                                       : QStringLiteral("--")));
        painter.setFont(Font(13, QFont::DemiBold, true));
        painter.setPen(color);
        painter.drawText(QRectF(infoX, card.top() + 84, card.right() - infoX - 12, 22),
                         Qt::AlignLeft,
                         rateText(lane.e2ePositionsPerSecond ? lane.e2ePositionsPerSecond
                                                             : lane.kernelPositionsPerSecond));
        painter.setFont(Font(7, QFont::Normal, true));
        painter.setPen(Alpha(QColor(QStringLiteral("#cce4df")), 150));
        bool cardBestMeritOk = false;
        const double cardBestMerit = lane.bestMerit.toDouble(&cardBestMeritOk);
        const QString cardBestMeritText = cardBestMeritOk && std::isfinite(cardBestMerit)
            ? QString::number(cardBestMerit, 'f', 6)
            : QStringLiteral("NOT EMITTED");
        painter.drawText(QRectF(infoX, card.top() + 110, card.right() - infoX - 12, 30),
                         Qt::AlignLeft | Qt::TextWordWrap,
                         QStringLiteral("SEQ %1  ·  %2\nBEST %3 / MERIT %4")
                             .arg(lane.sequence)
                             .arg(lane.domainId)
                             .arg(lane.bestSpan.isEmpty() ? QStringLiteral("NOT EMITTED") : lane.bestSpan)
                             .arg(cardBestMeritText));
        drawSparkline(painter, QRectF(card.left() + 18, card.bottom() - 53, card.width() - 36, 40),
                      history, color);
        painter.restore();
    }

    QColor candidateColor(const QString& status) const
    {
        const QString lowered = status.toLower();
        // The minimum-merit-filter A/B validation uses these explicit status
        // tokens.  Keep phase colour independent from the physical-GPU ring
        // colour so both cards can be compared in one raw scatter plot.
        if (lowered.contains(QStringLiteral("filter_off")))
            return QColor(QStringLiteral("#ff5f6d"));
        if (lowered.contains(QStringLiteral("filter_on")))
            return QColor(QStringLiteral("#65f29a"));
        if (lowered.contains(QStringLiteral("probable")) ||
            lowered.contains(QStringLiteral("pending")) ||
            lowered.contains(QStringLiteral("base2")))
            return QColor(QStringLiteral("#ffad4a"));
        if (lowered.contains(QStringLiteral("reject")) ||
            lowered.contains(QStringLiteral("stale"))) {
            return QColor(QStringLiteral("#ff314d"));
        }
        if (lowered.contains(QStringLiteral("certified")) ||
            lowered.startsWith(QStringLiteral("exact")))
            return QColor(QStringLiteral("#76f2a8"));
        return QColor(QStringLiteral("#54d8ff"));
    }

    QColor deviceIdentityColor(const QString& stableId,
                               const QString& deviceKind = QString{}) const
    {
        return HorizonDeviceVisuals::identityColor(m_deviceIdentityColors,stableId,deviceKind);
    }

    QColor candidateDeviceColor(const CandidatePoint& point) const
    {
        const bool cpu = point.deviceId.startsWith(QStringLiteral("CPU-"),
                                                   Qt::CaseInsensitive) ||
            point.lane.startsWith(QStringLiteral("CPU"), Qt::CaseInsensitive) ||
            point.deviceName.contains(QStringLiteral("CPU"), Qt::CaseInsensitive);
        const QString identity = !point.deviceId.isEmpty()
            ? point.deviceId
            : (!point.deviceName.isEmpty() ? point.deviceName : point.lane);
        return deviceIdentityColor(identity, cpu ? QStringLiteral("CPU")
                                                : QStringLiteral("GPU"));
    }

    QColor candidateBandColor(const CandidatePoint& point) const
    {
        if (!point.computeShift) return QColor(QStringLiteral("#71858b"));
        const auto index = FrontierShiftBandIndex(*point.computeShift);
        if (!index) return QColor(QStringLiteral("#71858b"));
        const std::array<QColor, 5> colors{
            QColor(QStringLiteral("#69efc5")), QColor(QStringLiteral("#46c8ee")),
            QColor(QStringLiteral("#b58cff")), QColor(QStringLiteral("#ffd166")),
            QColor(QStringLiteral("#ff8f70"))};
        return colors.at(*index);
    }

    QString candidateTargetContext(const CandidatePoint& point) const
    {
        if (!m_targetCurve.accepted || !point.observedUtc.isValid() ||
            point.observedUtc > m_targetCurve.snapshot.observedUtc) {
            return {};
        }
        const FrontierTargetCurvePoint* target =
            m_targetCurve.snapshot.lookupAtOrBefore(point.observedUtc);
        if (target == nullptr) return {};
        const double delta = point.merit - target->targetMerit;
        const QString signedDelta = QStringLiteral("%1%2")
                                        .arg(delta >= 0.0 ? QStringLiteral("+") : QString{})
                                        .arg(delta, 0, 'f', 6);
        return QStringLiteral("HEIGHT %1 · CONSENSUS DIFFICULTY Q48 %2 · TARGET MERIT %3 · DELTA %4")
            .arg(target->height)
            .arg(QString::number(target->requiredMeritQ48))
            .arg(target->targetMerit, 0, 'f', 6)
            .arg(signedDelta);
    }

    void drawCandidatePlot(QPainter& painter, const QRectF& plot)
    {
        m_candidateHits.clear();
        m_legacyTimeScaleHits.clear();
        m_graphXAxisModeHits.clear();
        m_graphRangeHits.clear();
        if (m_difficultyMode) {
            m_difficultyMode->position(plot, 136);
            if (m_difficultyMode->active()) {
                m_candidateGraphRect = {}; m_graphBoundsValid = false;
                return;
            }
        }
        painter.save();
        // The search-space instrumentation is painted first.  Use a fully
        // opaque rectangular underlay (including the rounded corners) and clip
        // every timeline primitive so no rail label can remain behind it.
        QPainterPath plotPath;
        plotPath.addRoundedRect(plot.adjusted(0.5, 0.5, -0.5, -0.5), 14, 14);
        painter.fillPath(plotPath, QColor(2, 12, 20, 255));
        painter.setBrush(Qt::NoBrush);
        painter.setPen(QPen(QColor(44, 92, 103, 170), 1));
        painter.drawPath(plotPath);
        painter.setClipPath(plotPath, Qt::ReplaceClip);
        // Reserve a real left gutter for the rotated Y title and tick labels;
        // the rounded plot clip must never trim the first glyphs.
        // Horizon's time presets occupy two header rows. Keep their summary
        // on a third, disjoint row instead of painting both at y=top+28.
        const QRectF graph = plot.adjusted(88, m_legacyR4Mode ? 66 : 44,
                                           m_legacyR4Mode ? -70 : -20, -48);
        m_candidateGraphRect = graph;
        m_graphXAxisHit = QRectF(graph.left(), graph.bottom(), graph.width(), 31);
        m_graphYAxisHit = QRectF(plot.left() + 2, graph.top(),
                                 graph.left() - plot.left() - 4, graph.height());
        painter.setPen(QPen(QColor(55, 101, 110, 75), 1));
        if (!m_legacyR4Mode) {
            for (int i = 0; i <= 5; ++i) {
                const qreal x = graph.left() + graph.width() * i / 5.0;
                painter.drawLine(QPointF(x, graph.top()), QPointF(x, graph.bottom()));
            }
        }
        // Keep labels disjoint even in the minimum-height live layout.
        const int graphIntervals = std::clamp(static_cast<int>(graph.height()/24.0),1,FrontierGraphIntervalCount);
        for (int i = 0; i <= graphIntervals; ++i) {
            const qreal y = graph.top() + graph.height() * i / static_cast<qreal>(graphIntervals);
            painter.drawLine(QPointF(graph.left(), y), QPointF(graph.right(), y));
        }
        painter.setFont(Font(10, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#dcefed")));
        painter.drawText(QRectF(plot.left() + 16, plot.top() + 7,
                                plot.width() - (m_legacyR4Mode ? 510 : 350), 18),
                         Qt::AlignLeft,
                         m_legacyR4Mode
                             ? (m_graphZoomActive
                                    ? QStringLiteral("LIVE GAP DISTRIBUTION · %1 × MERIT · ZOOMED")
                                    : QStringLiteral("LIVE GAP DISTRIBUTION · %1 × MERIT"))
                                   .arg(m_graphXAxisMode == FrontierGraphXAxis::Time
                                            ? QStringLiteral("TIME") : QStringLiteral("LENGTH"))
                             : m_minimumMeritFilterMode
                             ? (m_graphZoomActive
                                    ? QStringLiteral("MINIMUM MERIT FILTER A/B · %1 × MERIT · ZOOMED")
                                    : QStringLiteral("MINIMUM MERIT FILTER A/B · %1 × MERIT"))
                                   .arg(m_graphXAxisMode == FrontierGraphXAxis::Time
                                            ? QStringLiteral("TIME") : QStringLiteral("LENGTH"))
                             : (m_graphZoomActive
                                    ? QStringLiteral("PRIME-GAP MAP · %1 × MERIT · ZOOMED")
                                    : QStringLiteral("PRIME-GAP MAP · %1 × MERIT"))
                                   .arg(m_graphXAxisMode == FrontierGraphXAxis::Time
                                            ? QStringLiteral("TIME") : QStringLiteral("LENGTH")));
        m_currentRunToggleHit = HorizonGraphControls::current(plot);
        m_fullHistoryToggleHit = HorizonGraphControls::history(plot);
        m_graphResetHit = HorizonGraphControls::reset(plot);
        const auto drawToggle = [&painter](const QRectF& area, const QString& label, bool selected) {
            HorizonGraphControls::drawToggle(painter, area, label, selected);
        };
        drawToggle(m_currentRunToggleHit, QStringLiteral("CURRENT RUN"), !m_showFullHistory);
        drawToggle(m_fullHistoryToggleHit, QStringLiteral("FULL HISTORY"), m_showFullHistory);
        m_uiTooltipHits.append({m_currentRunToggleHit,
            QStringLiteral("Show gaps emitted by the current mining run. Persisted history is retained but hidden.")});
        m_uiTooltipHits.append({m_fullHistoryToggleHit,
            QStringLiteral("Show every persisted exact gap from this installation across miner and UI restarts.")});
        const qreal axisButtonWidth = 56.0;
        const qreal axisButtonGap = 4.0;
        const qreal axisStart = plot.left() + 16.0;
        const QRectF timeAxisButton=HorizonGraphControls::axis(plot,0);
        const QRectF lengthAxisButton=HorizonGraphControls::axis(plot,1);
        m_graphTimeAxisHit = timeAxisButton;
        m_graphLengthAxisHit = lengthAxisButton;
        drawToggle(timeAxisButton, QStringLiteral("TIME"),
                   m_graphXAxisMode == FrontierGraphXAxis::Time);
        drawToggle(lengthAxisButton, QStringLiteral("LENGTH"),
                   m_graphXAxisMode == FrontierGraphXAxis::Length);
        m_graphXAxisModeHits.append({timeAxisButton, FrontierGraphXAxis::Time});
        m_graphXAxisModeHits.append({lengthAxisButton, FrontierGraphXAxis::Length});
        m_uiTooltipHits.append({timeAxisButton,
            QStringLiteral("Chronological X axis. Trading ranges below are minutes/hours/days/years, never months.")});
        m_uiTooltipHits.append({lengthAxisButton,
            QStringLiteral("Physical gap-length X axis (q − p). Points are bucketed to a viewport LOD and the distribution line remains visible at scale.")});
        m_graphRangeHits.clear();
        if (!m_legacyR4Mode && m_graphXAxisMode == FrontierGraphXAxis::Time) {
            const QVector<FrontierGraphRangePreset> ranges = FrontierGraphRangePresets();
            const qreal rangeStart = axisStart + 2.0 * (axisButtonWidth + axisButtonGap) + 8.0;
            const qreal available = std::max<qreal>(120.0, plot.right() - rangeStart - 12.0);
            const qreal rangeGap = 3.0;
            const qreal buttonWidth = std::clamp<qreal>(
                (available - rangeGap * std::max<qsizetype>(0, ranges.size() - 1)) /
                    std::max<qsizetype>(1, ranges.size()), 36.0, 55.0);
            for (int index = 0; index < ranges.size(); ++index) {
                const FrontierGraphRangePreset& preset = ranges.at(index);
                const QRectF button(rangeStart + index * (buttonWidth + rangeGap),
                                    plot.top() + 28.0, buttonWidth, 19.0);
                drawToggle(button, QString::fromLatin1(preset.label).toUpper(),
                           m_graphRange == preset.range);
                m_graphRangeHits.append({button, preset.range});
                m_uiTooltipHits.append({button,
                    preset.durationMs
                        ? QStringLiteral("TIME axis: show the latest %1 of observed events.")
                              .arg(QString::fromLatin1(preset.label))
                        : QStringLiteral("TIME axis: show ALL retained history.")});
            }
        }
        if (m_legacyR4Mode && m_graphXAxisMode == FrontierGraphXAxis::Time) {
            for (int index = 0; index < static_cast<int>(FrontierTimeRangePresetCount); ++index) {
                const FrontierTimeRangePreset& preset = FrontierTimeRangePresets[index];
                const QRectF button=HorizonGraphControls::timeRangeButton(plot,index);
                HorizonGraphControls::drawTimeRange(painter,button,index,
                           !m_graphZoomActive && m_legacyTimeRangeIndex == index);
                m_legacyTimeScaleHits.append({button, index});
                m_uiTooltipHits.append({button,
                    QStringLiteral("Time range: %1 (%2). The range is a viewport only; CURRENT/FULL HISTORY remains a separate dataset selector.")
                        .arg(QString::fromLatin1(preset.label),
                             QString::fromLatin1(preset.tooltip))});
            }
        }
        HorizonGraphControls::drawReset(painter,m_graphResetHit,m_graphZoomActive);
        m_uiTooltipHits.append({m_graphResetHit,
            QStringLiteral("Reset cursor zoom and axis panning to the selected six-interval time window.")});
        painter.setFont(Font(9, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#6fe3ca")));
        painter.drawText(QRectF(graph.left(), graph.bottom() + 28, graph.width(), 15),
                         Qt::AlignCenter,
                           m_graphXAxisMode == FrontierGraphXAxis::Time
                               ? QStringLiteral("TIME · UTC")
                               : m_minimumMeritFilterMode
                              ? QStringLiteral("LENGTH · EXACT GAP SIZE Δ · NETWORK-ELIGIBLE EVENTS")
                              : QStringLiteral("LENGTH · GAP SIZE Δ · ACTIVE SEARCH-POLICY OUTPUT"));
        painter.save();
        painter.translate(plot.left() + 26, graph.center().y());
        painter.rotate(-90);
        painter.drawText(QRectF(-graph.height() / 2.0, 0, graph.height(), 14),
                          Qt::AlignCenter, QStringLiteral("MERIT   Δ / ln(p)"));
        painter.restore();
        if (m_legacyR4Mode && m_graphXAxisMode == FrontierGraphXAxis::Time) {
            painter.save();
            painter.translate(plot.right() - 13, graph.center().y());
            painter.rotate(90);
            painter.setPen(QColor(226, 140, 255, 190));
            painter.drawText(QRectF(-graph.height() / 2.0, 0, graph.height(), 14),
                             Qt::AlignCenter, QStringLiteral("NETWORK DIFFICULTY"));
            painter.restore();
        }

        QVector<const CandidatePoint*> points;
        std::vector<FrontierRunLaneState> laneStates;
        const auto appendLane = [&laneStates](const FrontierTelemetrySnapshot& lane, bool configured) {
            if (!configured) return;
            laneStates.push_back({lane.runId.toStdString(), lane.state.toStdString(),
                                  lane.authoritative, lane.stale, lane.terminalSealed});
        };
        appendLane(m_telemetry, m_hasTelemetry);
        appendLane(m_secondaryTelemetry, m_hasSecondaryTelemetry);
        // CURRENT is a union over every authoritative live producer lane,
        // including auxiliary GPUs discovered after the primary/secondary
        // readers were attached.  Restricting this list to A/B made the
        // graph silently look like a 3090-only view while the device strip
        // and rate tiles already showed the other workers.
        QStringList additionalLaneIds = m_additionalTelemetry.keys();
        std::sort(additionalLaneIds.begin(), additionalLaneIds.end(),
                  [](const QString& left, const QString& right) {
            return left.compare(right, Qt::CaseInsensitive) < 0;
        });
        for (const QString& stableId : additionalLaneIds) {
            const auto iterator = m_additionalTelemetry.constFind(stableId);
            if (iterator != m_additionalTelemetry.cend()) appendLane(iterator.value(), true);
        }
        const std::vector<std::string> activeRunIds = FrontierCurrentRunIds(laneStates);
        const auto pointXValue = [this](const CandidatePoint& point) -> qint64 {
            if (m_graphXAxisMode == FrontierGraphXAxis::Time && point.observedUtc.isValid()) {
                return point.observedUtc.toMSecsSinceEpoch();
            }
            // LENGTH is the physical prime-gap coordinate in every mode. A
            // qint64 is sufficient for the displayed integer gap while the
            // archive keeps the original decimal merit/provenance fields.
            if (std::isfinite(point.gap) && point.gap >= 1.0 &&
                point.gap <= static_cast<double>(std::numeric_limits<qint64>::max())) {
                return qRound64(point.gap);
            }
            return 0;
        };
        const bool projectionSourceChanged = !m_graphProjectionInputValid ||
            m_graphProjectionInputGeneration != m_graphProjectionGeneration ||
            m_graphProjectionInputXAxisMode != m_graphXAxisMode ||
            m_graphProjectionInputFullHistory != m_showFullHistory ||
            m_graphProjectionInputMinimumMeritFilter != m_minimumMeritFilterMode ||
            m_graphProjectionInputActiveRunIds != activeRunIds;
        if (projectionSourceChanged) {
            // Rebuild the lossless index only when data, axis semantics, the
            // CURRENT run union, or the dataset selector actually changed.
            // At the normal 8 Hz repaint cadence a million-point archive is
            // therefore not rescanned just to animate the canvas.
            m_graphProjectionInput.clear();
            m_graphProjectionInput.reserve(m_candidates.size());
            m_graphProjectionCurrentEventCount = 0;
            m_graphProjectionHistoryEventCount = 0;
            m_graphProjectionCurrentAcceptedCount = 0;
            m_graphProjectionCurrentRejectedCount = 0;
            m_graphProjectionCurrentStaleCount = 0;
            m_graphProjectionCurrentPendingCount = 0;
            m_graphProjectionMeritBoundsValid = false;
            for (std::size_t archiveIndex = 0; archiveIndex < m_candidates.size(); ++archiveIndex) {
                const CandidatePoint& point = m_candidates[archiveIndex];
                // Re-evaluate the gate on each source-index rebuild. This
                // removes points loaded before target backfill and keeps
                // unknown target provenance fail-closed.
                if (!candidateNetworkEligible(point)) continue;
                const QString statusLower = point.status.toLower();
                const bool filterPoint = statusLower.contains(QStringLiteral("filter_off")) ||
                    statusLower.contains(QStringLiteral("filter_on"));
                const bool current = FrontierGapGraphAdmits(
                    m_minimumMeritFilterMode, filterPoint,
                    includeCandidate(point, activeRunIds, false));
                const bool history = FrontierGapGraphAdmits(
                    m_minimumMeritFilterMode, filterPoint,
                    includeCandidate(point, activeRunIds, true));
                if (current) {
                    ++m_graphProjectionCurrentEventCount;
                    switch (FrontierClassifyGraphStatus(point.status, point.networkOutcome)) {
                    case FrontierGraphStatus::Accepted:
                        ++m_graphProjectionCurrentAcceptedCount;
                        break;
                    case FrontierGraphStatus::Rejected:
                        ++m_graphProjectionCurrentRejectedCount;
                        break;
                    case FrontierGraphStatus::Stale:
                        ++m_graphProjectionCurrentStaleCount;
                        break;
                    case FrontierGraphStatus::Pending:
                        ++m_graphProjectionCurrentPendingCount;
                        break;
                    }
                }
                if (history) ++m_graphProjectionHistoryEventCount;
                if (!(m_showFullHistory ? history : current)) continue;
                m_graphProjectionInput.push_back({archiveIndex, candidateExact(point),
                                                  candidateRejectedOrStale(point)});
                const qint64 x = pointXValue(point);
                if (!m_graphProjectionMeritBoundsValid) {
                    m_graphProjectionMinimumX = x;
                    m_graphProjectionMaximumX = x;
                    m_graphProjectionMinimumMerit = point.merit;
                    m_graphProjectionMaximumMerit = point.merit;
                    m_graphProjectionMeritBoundsValid = std::isfinite(point.merit);
                } else {
                    m_graphProjectionMinimumX = std::min(m_graphProjectionMinimumX, x);
                    m_graphProjectionMaximumX = std::max(m_graphProjectionMaximumX, x);
                    if (std::isfinite(point.merit)) {
                        m_graphProjectionMinimumMerit = std::min(
                            m_graphProjectionMinimumMerit, point.merit);
                        m_graphProjectionMaximumMerit = std::max(
                            m_graphProjectionMaximumMerit, point.merit);
                    }
                }
            }
            m_graphProjectionInputGeneration = m_graphProjectionGeneration;
            m_graphProjectionInputActiveRunIds = activeRunIds;
            m_graphProjectionInputXAxisMode = m_graphXAxisMode;
            m_graphProjectionInputFullHistory = m_showFullHistory;
            m_graphProjectionInputMinimumMeritFilter = m_minimumMeritFilterMode;
            m_graphProjectionInputValid = true;
        }
        const std::vector<FrontierCandidateProjectionRecord>& projectionInput =
            m_graphProjectionInput;
        const int currentEventCount = m_graphProjectionCurrentEventCount;
        const int historyEventCount = m_graphProjectionHistoryEventCount;
        painter.setFont(Font(9, QFont::Normal, true));
        painter.setPen(QColor(QStringLiteral("#9ec7c1")));
        if (m_targetCurve.accepted) {
            painter.drawText(QRectF(graph.left(), graph.top() - 16, 250, 13),
                             Qt::AlignLeft,
                             QStringLiteral("CONSENSUS TARGET · %1 AUTHENTICATED SAMPLES")
                                 .arg(m_targetCurve.snapshot.points.size()));
        }
        const QString currentSummary = QStringLiteral(
            "CURRENT %1 · A %2 / R %3 / S %4 · PENDING %5 · HISTORY %6 · SHOWING %7")
            .arg(currentEventCount)
            .arg(m_graphProjectionCurrentAcceptedCount)
            .arg(m_graphProjectionCurrentRejectedCount)
            .arg(m_graphProjectionCurrentStaleCount)
            .arg(m_graphProjectionCurrentPendingCount)
            .arg(historyEventCount)
            .arg(points.size());
        painter.drawText(QRectF(graph.left(), graph.top() - 16, graph.width(), 13),
                         Qt::AlignRight,
                         m_legacyR4Mode
                             ? QStringLiteral("CURRENT POINTS %1  ·  HISTORY POINTS %2")
                                   .arg(currentEventCount).arg(historyEventCount)
                             : m_minimumMeritFilterMode
                             ? currentSummary + QStringLiteral("  ·  FILTER OFF RED / ON GREEN")
                             : currentSummary);
        m_uiTooltipHits.append({QRectF(graph.left(), graph.top() - 18, graph.width(), 17),
            QStringLiteral("CURRENT is the union of every authoritative CPU/GPU producer lane. A/R/S/PENDING form a disjoint status partition, so their sum equals CURRENT; rejected or stale terminal outcomes remain red after restart.")});

        // The viewport must end at the actual present, not at the previous
        // minute boundary: otherwise a freshly discovered gap can remain
        // outside the graph for up to 59.999 seconds.  Tick labels are rounded
        // independently below, so seconds never leak into the UI.
        const qint64 legacyNow = QDateTime::currentMSecsSinceEpoch();
        const bool timeAxis = m_graphXAxisMode == FrontierGraphXAxis::Time;
        const std::optional<qint64> selectedTimeRange =
            (!m_legacyR4Mode && timeAxis)
                ? FrontierGraphRangeDurationMs(m_graphRange) : std::nullopt;
        const FrontierTimeRangePreset& activeTimeRange = FrontierTimeRangePresets[
            std::clamp(m_legacyTimeRangeIndex, 0,
                       static_cast<int>(FrontierTimeRangePresetCount) - 1)];
        const qint64 legacyDefaultSpanMs = activeTimeRange.allHistory
            ? 0 : activeTimeRange.spanMs;
        // The explicit trading-style range buttons select one viewport span.
        // The chart always exposes exactly six divisions, independently of
        // the CURRENT RUN / FULL HISTORY dataset selector.  ALL is the only
        // data-driven exception.
        qint64 minTime = (m_legacyR4Mode && timeAxis && legacyDefaultSpanMs > 0)
                                        ? legacyNow - legacyDefaultSpanMs
                         : (selectedTimeRange ? legacyNow - *selectedTimeRange
                                              : (projectionInput.empty() ? 0
                                                                          : m_graphProjectionMinimumX));
        qint64 maxTime = (m_legacyR4Mode && timeAxis && legacyDefaultSpanMs > 0)
                                        ? legacyNow
                         : (selectedTimeRange ? legacyNow
                                               : (projectionInput.empty() ? 1
                                                                           : m_graphProjectionMaximumX));
        double minMerit = m_minimumMeritFilterMode ? 1.0 : 18.0;
        double maxMerit = m_minimumMeritFilterMode ? 20.0 : 23.0;
        bool meritBoundsInitialized = false;
        if (m_graphProjectionMeritBoundsValid &&
            (!m_legacyR4Mode || !timeAxis) && !selectedTimeRange) {
            minTime = std::min(minTime, m_graphProjectionMinimumX);
            maxTime = std::max(maxTime, m_graphProjectionMaximumX);
        }
        if (maxTime <= minTime) {
            minTime = std::max<qint64>(0, minTime - 1);
            maxTime += 1;
        }
        if (m_legacyR4Mode && timeAxis && activeTimeRange.allHistory && !projectionInput.empty()) {
            // ALL is data-driven: include the complete selected dataset and
            // stop at its last immutable event.  Extending the right edge to
            // the live clock made already-found gaps visibly drift left while
            // no data changed (especially in CURRENT RUN + ALL).
            minTime = m_graphProjectionMinimumX;
            maxTime = std::max(minTime + 1, m_graphProjectionMaximumX);
        }
        // Build the paint records once and fit Y from only the points that are
        // actually visible in the selected time/length viewport.  The old
        // archive-wide extrema made a 1/3/6-minute view inherit empty bands
        // from unrelated historical points.
        std::vector<FrontierGraphProjectionRecord> viewportRecords;
        viewportRecords.reserve(projectionInput.size());
        FrontierGraphVerticalBounds visibleMeritBounds;
        for (const FrontierCandidateProjectionRecord& record : projectionInput) {
            const CandidatePoint& point = m_candidates[record.archiveIndex];
            const double x = static_cast<double>(pointXValue(point));
            viewportRecords.push_back({record.archiveIndex, x, point.merit,
                                       record.exact, record.rejectedOrStale});
            FrontierIncludeVisibleGraphPoint(visibleMeritBounds,
                                             static_cast<double>(minTime),
                                             static_cast<double>(maxTime),
                                             x, point.merit);
        }
        if (visibleMeritBounds.valid) {
            minMerit = visibleMeritBounds.minimum;
            maxMerit = visibleMeritBounds.maximum;
            meritBoundsInitialized = true;
        }
        const FrontierTargetCurvePoint* currentTarget =
            m_targetCurve.accepted && !m_targetCurve.snapshot.points.isEmpty()
                ? &m_targetCurve.snapshot.points.back() : nullptr;
        // With no visible point, retain a useful target-centred empty view.
        // When points exist, the target/difficulty overlays must not recreate
        // the empty vertical bands that viewport fitting removes.
        if (!meritBoundsInitialized && currentTarget != nullptr &&
            std::isfinite(currentTarget->targetMerit)) {
            minMerit = currentTarget->targetMerit;
            maxMerit = currentTarget->targetMerit;
            meritBoundsInitialized = true;
        }
        if (!meritBoundsInitialized && m_legacyR4Mode && timeAxis &&
            !m_legacyDifficulty.isEmpty()) {
            const auto firstVisibleDifficulty = std::lower_bound(
                m_legacyDifficulty.cbegin(), m_legacyDifficulty.cend(), minTime,
                [](const QPair<qint64, double>& sample, qint64 timestamp) {
                    return sample.first < timestamp;
                });
            const auto includeDifficulty = [&](double value) {
                if (!std::isfinite(value) || value <= 0.0) return;
                if (!meritBoundsInitialized) {
                    minMerit = value;
                    maxMerit = value;
                    meritBoundsInitialized = true;
                } else {
                    minMerit = std::min(minMerit, value);
                    maxMerit = std::max(maxMerit, value);
                }
            };
            // Difficulty is a staircase.  The sample immediately preceding
            // the viewport remains active at its left edge.
            if (firstVisibleDifficulty != m_legacyDifficulty.cbegin()) {
                includeDifficulty(std::prev(firstVisibleDifficulty)->second);
            }
            for (auto sample = firstVisibleDifficulty;
                 sample != m_legacyDifficulty.cend() && sample->first <= maxTime; ++sample) {
                includeDifficulty(sample->second);
            }
        }
        const double meritPad = maxMerit > minMerit
            ? std::max(0.25, (maxMerit - minMerit) * 0.12)
            : 0.65;
        minMerit = std::max(0.0, minMerit - meritPad);
        maxMerit += meritPad;
        const auto niceStep = [](double raw) {
            const double exponent = std::pow(10.0, std::floor(std::log10(std::max(raw, 1.0e-9))));
            const double fraction = raw / exponent;
            const double nice = fraction <= 1.0 ? 1.0 :
                (fraction <= 2.0 ? 2.0 : (fraction <= 5.0 ? 5.0 : 10.0));
            return nice * exponent;
        };
        double meritStep = (maxMerit - minMerit) / graphIntervals;
        if (!m_legacyR4Mode || !timeAxis) {
            meritStep = niceStep(meritStep);
            minMerit = std::floor(minMerit / meritStep) * meritStep;
            maxMerit = std::ceil(maxMerit / meritStep) * meritStep;
        }

        FrontierGraphView requestedView = m_graphZoomActive
            ? m_graphView
            : FrontierGraphView{static_cast<double>(minTime), static_cast<double>(maxTime),
                                minMerit, maxMerit};
        // Interaction state remains exact double-domain geometry.  Snapping
        // here caused right-drag pan to jump by whole tick intervals and could
        // round a wheel zoom straight back to the previous span.  Only the
        // reset/base view is normalized; ticks are formatted independently.
        m_graphView = m_graphZoomActive ? requestedView
            : (m_legacyR4Mode && timeAxis ? requestedView
                              : FrontierNiceGapGraphView(requestedView, 5));
        if (m_legacyR4Mode && timeAxis) {
            m_graphView = FrontierIntegerMeritGraphView(m_graphView, graphIntervals);
        }
        if (!m_graphZoomActive && m_qaPendingZoomSteps > 0) {
            m_graphView = (m_graphXAxisMode == FrontierGraphXAxis::Time)
                ? FrontierZoomGraphView(m_graphView, 0.15, 0.5, m_qaPendingZoomSteps)
                : FrontierZoomGapGraphView(m_graphView, 0.15, 0.5, m_qaPendingZoomSteps);
            m_graphZoomActive = true;
            m_qaPendingZoomSteps = 0;
        }
        minTime = qRound64(m_graphView.minTimeMs);
        maxTime = qRound64(m_graphView.maxTimeMs);
        minMerit = m_graphView.minMerit;
        maxMerit = m_graphView.maxMerit;
        if (m_legacyR4Mode && timeAxis && m_legacyDifficultyRangeHandler &&
            (std::llabs(minTime - m_lastDifficultyRequestMinMs) >= 60000 ||
             std::llabs(maxTime - m_lastDifficultyRequestMaxMs) >= 60000)) {
            m_lastDifficultyRequestMinMs = minTime;
            m_lastDifficultyRequestMaxMs = maxTime;
            const auto handler = m_legacyDifficultyRangeHandler;
            QTimer::singleShot(0, this, [handler, minTime, maxTime] {
                handler(minTime, maxTime);
            });
        }
        m_graphBoundsValid = maxTime > minTime && maxMerit > minMerit;
        meritStep = (maxMerit - minMerit) / graphIntervals;

        painter.setFont(Font(9, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#9bc7c3")));
        const qint64 spanMs = maxTime - minTime;
        if (timeAxis) {
            constexpr qint64 minuteMs = 60LL * 1000LL;
            constexpr qint64 hourMs = 60LL * 60LL * 1000LL;
            const qint64 rawTickStep = std::max<qint64>(minuteMs, spanMs / graphIntervals);
            // Tick text is always human-aligned.  Interaction geometry remains
            // continuous (so cursor-anchored zoom stays precise); only the
            // displayed clock is quantized, with no seconds or odd offsets.
            const qint64 labelQuantum = rawTickStep >= hourMs ? hourMs
                : rawTickStep >= 30LL * minuteMs ? 30LL * minuteMs
                : rawTickStep >= 15LL * minuteMs ? 15LL * minuteMs
                : rawTickStep >= 5LL * minuteMs ? 5LL * minuteMs
                : minuteMs;
            for (int tick = 0; tick <= graphIntervals; ++tick) {
                const qint64 timestamp = tick == graphIntervals
                    ? maxTime : minTime + qRound64(spanMs * tick /
                                                   static_cast<double>(graphIntervals));
                const qreal x = graph.left() + graph.width() *
                    (timestamp - minTime) / static_cast<double>(spanMs);
                painter.setPen(QPen(QColor(55, 101, 110, 75), 1));
                painter.drawLine(QPointF(x, graph.top()), QPointF(x, graph.bottom()));
                painter.setPen(QColor(QStringLiteral("#9bc7c3")));
                const qint64 roundedTimestamp = qRound64(timestamp /
                    static_cast<double>(labelQuantum)) * labelQuantum;
                const QString label = QDateTime::fromMSecsSinceEpoch(roundedTimestamp).toString(
                    spanMs / graphIntervals >= 24LL * hourMs
                        ? QStringLiteral("dd/MM") : QStringLiteral("dd/MM HH:mm"));
                const qreal labelLeft = std::clamp(x - 43.0, graph.left(), graph.right() - 86.0);
                painter.drawText(QRectF(labelLeft, graph.bottom() + 5, 86, 16),
                                 Qt::AlignCenter, label);
            }
            painter.setPen(QPen(QColor(111, 227, 202, 120), 1));
            painter.drawLine(QPointF(graph.right(), graph.top()),
                             QPointF(graph.right(), graph.bottom()));
        } else {
            const qint64 timeStep = std::max<qint64>(1, spanMs / 5);
            for (int tick = 0; tick <= 5; ++tick) {
                const qint64 timestamp = tick == 5 ? maxTime : minTime + timeStep * tick;
                const qreal x = graph.left() + graph.width() *
                    (timestamp - minTime) / static_cast<double>(spanMs);
                const qreal labelLeft = std::clamp(x - 43.0, graph.left(), graph.right() - 86.0);
                painter.drawText(QRectF(labelLeft, graph.bottom() + 5, 86, 16),
                                 Qt::AlignCenter, QString::number(timestamp));
            }
        }
        // Legacy merit and difficulty share one integral scale at every zoom
        // level.  Arbitrary 22.86/21.97-style labels are forbidden.
        const int meritDecimals = (m_legacyR4Mode && timeAxis) ? 0
            : (meritStep >= 1.0 ? 0 : (meritStep >= 0.1 ? 1 : 2));
        for (int tick = 0; tick <= graphIntervals; ++tick) {
            const double value = tick == graphIntervals ? maxMerit : minMerit + meritStep * tick;
            const qreal y = graph.bottom() - graph.height() *
                (value - minMerit) / (maxMerit - minMerit);
            painter.drawText(QRectF(graph.left() - 60, y - 8, 52, 16),
                             Qt::AlignRight | Qt::AlignVCenter,
                             QString::number(value, 'f', meritDecimals));
        }
        QVector<double> thresholds;
        if (currentTarget != nullptr) thresholds.append(currentTarget->targetMerit);
        for (const double threshold : thresholds) {
            if (threshold < minMerit || threshold > maxMerit) continue;
            const qreal y = graph.bottom() - graph.height() * (threshold - minMerit) / (maxMerit - minMerit);
            const QColor thresholdColor = QColor(226, 140, 255, 165);
            painter.setPen(QPen(thresholdColor, 1, Qt::DashLine));
            painter.drawLine(QPointF(graph.left(), y), QPointF(graph.right(), y));
            painter.setFont(Font(8, QFont::DemiBold, true));
            painter.drawText(QRectF(graph.right() - 132, y - 14, 128, 13),
                             Qt::AlignRight,
                             QStringLiteral("NETWORK M%1").arg(threshold, 0, 'f', 3));
        }
        if (m_legacyR4Mode && timeAxis) {
            // The right axis describes the same merit-domain transform even
            // before RPC has supplied a difficulty history.  Keep its rounded
            // scale visible at all times; only the authoritative curve itself
            // is withheld while the wallet is offline.
            painter.setFont(Font(8, QFont::DemiBold, true));
            painter.setPen(QColor(226, 140, 255, 175));
            for (int tick = 0; tick <= graphIntervals; ++tick) {
                const double value = tick == graphIntervals ? maxMerit : minMerit + meritStep * tick;
                const qreal y = graph.bottom() - graph.height() *
                    (value - minMerit) / (maxMerit - minMerit);
                painter.drawText(QRectF(graph.right() + 5, y - 8, 46, 16),
                                 Qt::AlignLeft | Qt::AlignVCenter,
                                 QString::number(value, 'f', meritDecimals));
            }
            if (!m_legacyDifficulty.isEmpty()) {
                // Difficulty is itself a merit threshold.  Both axes share
                // one exact vertical transform; an independent right-axis
                // auto-scale would visually invert gap-vs-difficulty order.
                QPainterPath difficultyPath;
                const auto sampleAtOrAfter = std::lower_bound(
                    m_legacyDifficulty.cbegin(), m_legacyDifficulty.cend(), minTime,
                    [](const QPair<qint64, double>& sample, qint64 timestamp) {
                        return sample.first < timestamp;
                    });
                auto cursor = sampleAtOrAfter;
                bool started = false;
                double currentDifficulty = 0.0;
                const auto difficultyY = [&](double value) {
                    return graph.bottom() - graph.height() *
                        (value - minMerit) / (maxMerit - minMerit);
                };
                if (sampleAtOrAfter != m_legacyDifficulty.cbegin()) {
                    currentDifficulty = std::prev(sampleAtOrAfter)->second;
                    difficultyPath.moveTo(graph.left(), difficultyY(currentDifficulty));
                    started = true;
                } else if (sampleAtOrAfter != m_legacyDifficulty.cend() &&
                           sampleAtOrAfter->first <= maxTime) {
                    currentDifficulty = sampleAtOrAfter->second;
                    const qreal firstX = graph.left() + graph.width() *
                        (sampleAtOrAfter->first - minTime) /
                        static_cast<double>(maxTime - minTime);
                    difficultyPath.moveTo(firstX, difficultyY(currentDifficulty));
                    started = true;
                    ++cursor;
                }
                for (; cursor != m_legacyDifficulty.cend() && cursor->first <= maxTime;
                     ++cursor) {
                    const qreal x = graph.left() + graph.width() *
                        (cursor->first - minTime) /
                        static_cast<double>(maxTime - minTime);
                    if (!started) {
                        currentDifficulty = cursor->second;
                        difficultyPath.moveTo(x, difficultyY(currentDifficulty));
                        started = true;
                        continue;
                    }
                    // Network difficulty is constant between block changes.
                    // Draw a true staircase instead of a misleading diagonal.
                    difficultyPath.lineTo(x, difficultyY(currentDifficulty));
                    currentDifficulty = cursor->second;
                    difficultyPath.lineTo(x, difficultyY(currentDifficulty));
                }
                if (started) {
                    difficultyPath.lineTo(graph.right(), difficultyY(currentDifficulty));
                }
                painter.save();
                painter.setClipRect(graph, Qt::IntersectClip);
                painter.setPen(QPen(QColor(226, 140, 255, 105), 1.35));
                painter.setBrush(Qt::NoBrush);
                painter.drawPath(difficultyPath);
                painter.restore();
            }
            qint64 currentRunStartMs = -1;
            for (const std::string& activeRunId : activeRunIds) {
                const auto iterator = m_legacyRunStartedUtcMs.constFind(
                    QString::fromStdString(activeRunId));
                if (iterator == m_legacyRunStartedUtcMs.cend()) continue;
                currentRunStartMs = currentRunStartMs < 0
                    ? *iterator : std::min(currentRunStartMs, *iterator);
            }
            if (currentRunStartMs < 0) currentRunStartMs = m_lastLegacyRunStartedUtcMs;
            if (currentRunStartMs >= minTime && currentRunStartMs <= maxTime) {
                const qreal runX = graph.left() + graph.width() *
                    (currentRunStartMs - minTime) /
                    static_cast<double>(maxTime - minTime);
                painter.setPen(QPen(QColor(255, 154, 61, 92), 1, Qt::DashLine));
                painter.drawLine(QPointF(runX, graph.top()), QPointF(runX, graph.bottom()));
                painter.setFont(Font(7, QFont::DemiBold, true));
                painter.setPen(QColor(255, 174, 91, 175));
                painter.drawText(QRectF(std::clamp(runX - 34.0, graph.left(), graph.right() - 68.0),
                                        graph.top() + 4, 68, 13),
                                 Qt::AlignCenter, QStringLiteral("RUN START"));
            }
        }
        // The archive remains lossless, while painting is bounded by the
        // current viewport.  Bucket extrema are selected against the actual
        // X/Y bounds (not against chronology), so LENGTH mode remains a useful
        // distribution instead of a random tail sample.
        const std::size_t maximumPaintPoints = std::max<std::size_t>(
            4096, static_cast<std::size_t>(std::max(1.0, graph.width()) * 8.0));
        const FrontierGraphProjectionResult lod = FrontierViewportGraphProjection(
            viewportRecords,
            static_cast<double>(minTime), static_cast<double>(maxTime),
            minMerit, maxMerit, qRound(graph.width()), maximumPaintPoints);
        points.clear();
        points.reserve(static_cast<qsizetype>(lod.archiveIndices.size()));
        for (const std::size_t archiveIndex : lod.archiveIndices) {
            if (archiveIndex < m_candidates.size()) points.append(&m_candidates[archiveIndex]);
        }
        painter.setFont(Font(8, QFont::DemiBold, true));
        painter.setPen(QColor(QStringLiteral("#779f9d")));
        painter.drawText(QRectF(graph.left(), graph.top() - 31, graph.width(), 12),
                         Qt::AlignRight,
                         lod.sampled
                             ? QStringLiteral("VIEWPORT LOD · %1 / %2 POINTS")
                                   .arg(points.size()).arg(lod.visibleCount)
                             : QStringLiteral("VIEWPORT · %1 POINTS").arg(points.size()));

        if (m_graphXAxisMode == FrontierGraphXAxis::Length && !points.isEmpty()) {
            // A compact mean-merit-by-length line gives the operator a
            // distribution view without pretending the points form a time
            // series.  It is deliberately drawn behind markers and uses 64
            // fixed bins, so its cost is O(plotted points), never O(pixels²).
            constexpr int distributionBins = 64;
            std::array<double, distributionBins> meritSum{};
            std::array<int, distributionBins> meritCount{};
            const double xSpan = std::max(1.0, static_cast<double>(maxTime - minTime));
            for (const CandidatePoint* point : points) {
                const double ratio = std::clamp(
                    (static_cast<double>(pointXValue(*point)) - minTime) / xSpan, 0.0, 1.0);
                const int bin = std::clamp(static_cast<int>(ratio * distributionBins),
                                           0, distributionBins - 1);
                meritSum[bin] += point->merit;
                ++meritCount[bin];
            }
            QPainterPath distribution;
            bool started = false;
            for (int bin = 0; bin < distributionBins; ++bin) {
                if (meritCount[bin] == 0) continue;
                const qreal x = graph.left() + graph.width() *
                    (bin + 0.5) / static_cast<qreal>(distributionBins);
                const qreal y = graph.bottom() - graph.height() *
                    (meritSum[bin] / meritCount[bin] - minMerit) /
                    std::max(1.0e-9, maxMerit - minMerit);
                if (!started) {
                    distribution.moveTo(x, y);
                    started = true;
                } else {
                    distribution.lineTo(x, y);
                }
            }
            if (started) {
                painter.save();
                painter.setClipRect(graph, Qt::IntersectClip);
                painter.setPen(QPen(QColor(255, 209, 102, 175), 1.35, Qt::SolidLine,
                                    Qt::RoundCap, Qt::RoundJoin));
                painter.setBrush(Qt::NoBrush);
                painter.drawPath(distribution);
                painter.restore();
                painter.setFont(Font(7, QFont::DemiBold, true));
                painter.setPen(QColor(255, 209, 102, 175));
                painter.drawText(QRectF(graph.left() + 6, graph.bottom() - 18, 180, 12),
                                 Qt::AlignLeft, QStringLiteral("MEAN MERIT / LENGTH BIN"));
            }
        }
        if (points.isEmpty()) {
            painter.restore();
            return;
        }
        const qint64 nowMs = QDateTime::currentMSecsSinceEpoch();
        struct PlotCluster {
            QPointF center;
            QVector<const CandidatePoint*> members;
        };
        const CandidatePoint* latestPoint = nullptr;
        qint64 latestPointTime = std::numeric_limits<qint64>::min();
        for (const CandidatePoint* candidate : points) {
            const qint64 candidateTime = pointXValue(*candidate);
            // "Latest" means the latest point that is actually visible in the
            // selected viewport.  A point outside a manually panned/zoomed
            // view must not suppress the orange emphasis of the visible tail.
            if (candidateTime < minTime || candidateTime > maxTime ||
                candidate->merit < minMerit || candidate->merit > maxMerit) {
                continue;
            }
            if (candidateTime > latestPointTime ||
                (candidateTime == latestPointTime && latestPoint != nullptr &&
                 candidate->appendedAtMs > latestPoint->appendedAtMs)) {
                latestPoint = candidate;
                latestPointTime = candidateTime;
            }
        }
        QVector<PlotCluster> clusters;
        for (const CandidatePoint* pointPointer : points) {
            const CandidatePoint& point = *pointPointer;
            const qint64 pointTime = pointXValue(point);
            if (pointTime < minTime || pointTime > maxTime ||
                point.merit < minMerit || point.merit > maxMerit) continue;
            const qreal rawX = graph.left() + graph.width() *
                (pointXValue(point) - minTime) /
                static_cast<double>(maxTime - minTime);
            const qreal rawY = graph.bottom() - graph.height() *
                (point.merit - minMerit) / (maxMerit - minMerit);
            const QPointF center(
                FrontierClampMarkerCoordinate(rawX, graph.left(), graph.right(), 12.0),
                FrontierClampMarkerCoordinate(rawY, graph.top(), graph.bottom(), 12.0));
            // One draw record per event.  Overlapping points may overlap on
            // screen, but they are never replaced by a synthetic cluster.
            auto cluster = clusters.end();
            if (cluster == clusters.end()) {
                clusters.append({center, {pointPointer}});
            } else {
                cluster->members.append(pointPointer);
            }
        }
        painter.save();
        painter.setClipRect(graph, Qt::IntersectClip);
        for (const PlotCluster& cluster : clusters) {
            const CandidatePoint& point = *cluster.members.first();
            const qreal x = cluster.center.x();
            const qreal y = cluster.center.y();
            const QString displayStatus = point.terminalDisposition.isEmpty()
                ? point.status : point.terminalDisposition;
            const QColor proofColor = candidateColor(displayStatus);
            const QColor deviceColor = candidateDeviceColor(point);
            const bool terminalRejectedOrStale = !point.terminalDisposition.isEmpty();
            const bool pulse = std::any_of(cluster.members.cbegin(), cluster.members.cend(),
                                           [this, nowMs](const CandidatePoint* member) {
                return member->eventId == m_pulsingEventId &&
                    nowMs - member->appendedAtMs >= 0 && nowMs - member->appendedAtMs < 2800;
            });
            const bool latest = std::any_of(cluster.members.cbegin(), cluster.members.cend(),
                                            [latestPoint](const CandidatePoint* member) {
                return member == latestPoint;
            });
            const QColor latestColor(QStringLiteral("#ffad4a"));
            const bool clustered = cluster.members.size() > 1;
            const QString statusLower = point.status.toLower();
            const bool filterOff = statusLower.contains(QStringLiteral("filter_off"));
            const bool filterOn = statusLower.contains(QStringLiteral("filter_on"));
            const qreal radius = filterOn ? 3.5 : (filterOff ? 5.4 : (clustered ? 7.2 : (pulse
                ? 5.0 + 1.4 * (0.5 + 0.5 * std::sin(m_phase * 18.84955592))
                : 4.2)));
            const QRectF hitArea(x - radius - 6, y - radius - 6,
                                 (radius + 6) * 2, (radius + 6) * 2);
            for (const CandidatePoint* member : cluster.members) {
                m_candidateHits.append({hitArea, cluster.center, member->eventId});
            }
            if (pulse) {
                painter.setPen(QPen(Alpha(deviceColor, 65), 5));
                painter.setBrush(Qt::NoBrush);
                painter.drawEllipse(QPointF(x, y), radius + 5.5, radius + 5.5);
            }
            painter.setPen(QPen(Alpha(deviceColor, 205), latest ? 2.2 : 1.2));
            painter.setBrush(Qt::NoBrush);
            painter.drawEllipse(QPointF(x, y), radius + 2.7, radius + 2.7);
            const QColor bodyColor = terminalRejectedOrStale ? proofColor : deviceColor;
            painter.setPen(QPen(bodyColor, latest ? 2.8 : 2.0));
            painter.setBrush(Alpha(bodyColor, latest ? 235 : 215));
            if (filterOff) {
                painter.setPen(QPen(proofColor, 2.0));
                painter.setBrush(Qt::NoBrush);
                painter.drawEllipse(QPointF(x, y), radius, radius);
            } else if (filterOn) {
                painter.setPen(QPen(proofColor, 1.8));
                painter.setBrush(proofColor);
                QPolygonF diamond;
                diamond << QPointF(x, y - radius) << QPointF(x + radius, y)
                        << QPointF(x, y + radius) << QPointF(x - radius, y);
                painter.drawPolygon(diamond);
            } else if (clustered) {
                painter.drawEllipse(QPointF(x, y), radius, radius);
                painter.setFont(Font(8, QFont::DemiBold, true));
                painter.setPen(QColor(QStringLiteral("#ffffff")));
                painter.drawText(QRectF(x - radius, y - radius, radius * 2, radius * 2),
                                 Qt::AlignCenter, QString::number(cluster.members.size()));
            } else if (point.lane == QLatin1String("B")) {
                QPolygonF diamond;
                diamond << QPointF(x, y - radius - 1) << QPointF(x + radius + 1, y)
                        << QPointF(x, y + radius + 1) << QPointF(x - radius - 1, y);
                painter.drawPolygon(diamond);
            } else if (point.deviceId.startsWith(QStringLiteral("CPU-"),
                                                  Qt::CaseInsensitive) ||
                       point.lane.startsWith(QStringLiteral("CPU"),
                                             Qt::CaseInsensitive)) {
                painter.drawRect(QRectF(x - radius, y - radius, radius * 2, radius * 2));
            } else {
                painter.drawEllipse(QPointF(x, y), radius, radius);
            }
            if (!filterOff && !filterOn) {
                painter.setPen(QPen(QColor(2, 12, 20, 235), 0.8));
                painter.setBrush(proofColor);
                painter.drawEllipse(QPointF(x + radius + 2.0, y - radius - 2.0), 2.2, 2.2);
            }
            const bool clusterHovered = std::any_of(cluster.members.cbegin(), cluster.members.cend(),
                                                    [this](const CandidatePoint* member) {
                return member->eventId == m_hoveredEventId;
            });
            if (clusterHovered) {
                painter.setBrush(Qt::NoBrush);
                painter.setPen(QPen(deviceColor, 1.8));
                painter.drawEllipse(QPointF(x, y), radius + 5.0, radius + 5.0);
            }
            if (latest) {
                // The latest exact gap is deliberately source-agnostic and
                // fully orange.  Resource identity remains available in the
                // card/tooltip, but the most recent scientific result must be
                // unmistakable at a glance on a dense multi-device plot.
                painter.setBrush(latestColor);
                painter.setPen(QPen(QColor(QStringLiteral("#ffe1a6")), 2.2));
                painter.drawEllipse(QPointF(x, y), radius + 2.2, radius + 2.2);
                painter.setBrush(Qt::NoBrush);
                painter.setPen(QPen(Alpha(latestColor, 255), 3.2));
                painter.drawEllipse(QPointF(x, y), radius + 6.0, radius + 6.0);
                const qreal latestGlow = 8.7 + 1.8 *
                    (0.5 + 0.5 * std::sin(m_phase * 6.28318530718));
                painter.setPen(QPen(Alpha(latestColor, 125), 2.4));
                painter.drawEllipse(QPointF(x, y), radius + latestGlow,
                                    radius + latestGlow);
            }
        }
        painter.restore();
        const CandidatePoint* hovered = candidateByEventId(m_hoveredEventId);
        if (hovered) {
            const CandidatePoint& point = *hovered;
            const QColor color = candidateDeviceColor(point);
            QPointF tooltipTarget(
                FrontierClampMarkerCoordinate(
                    graph.left() + graph.width() *
                        (pointXValue(point) - minTime) /
                        static_cast<double>(maxTime - minTime),
                    graph.left(), graph.right(), 12.0),
                FrontierClampMarkerCoordinate(
                    graph.bottom() - graph.height() *
                        (point.merit - minMerit) / (maxMerit - minMerit),
                    graph.top(), graph.bottom(), 12.0));
            for (const CandidateHit& hit : m_candidateHits) {
                if (hit.eventId == point.eventId) {
                    tooltipTarget = hit.center;
                    break;
                }
            }
            const qreal targetX = tooltipTarget.x();
            const qreal targetY = tooltipTarget.y();
            const auto breakableHtml = [](const QString& value, int chunk = 30) {
                QString result;
                for (int offset = 0; offset < value.size(); offset += chunk) {
                    if (offset > 0) result += QStringLiteral("&#8203;");
                    result += value.mid(offset, chunk).toHtmlEscaped();
                }
                return result;
            };
            const auto normalHtml = [](const QString& value) { return value.toHtmlEscaped(); };
            const auto row = [](const QString& label, const QString& value) {
                return QStringLiteral(
                    "<tr><td class='label'>%1</td><td class='value'>%2</td></tr>")
                    .arg(label.toHtmlEscaped(), value);
            };
            QStringList clusterIds;
            QStringList clusterSummary;
            for (const CandidateHit& hit : m_candidateHits) {
                if (std::hypot(hit.center.x() - tooltipTarget.x(),
                               hit.center.y() - tooltipTarget.y()) > 0.1 ||
                    clusterIds.contains(hit.eventId)) continue;
                clusterIds.append(hit.eventId);
                const CandidatePoint* member = candidateByEventId(hit.eventId);
                if (member) {
                    const QString deviceLabel = QString::fromStdString(
                        FrontierDeviceProvenanceLabel(member->deviceName.toStdString(),
                                                      member->deviceId.toStdString()));
                    clusterSummary.append(QStringLiteral("%1 · GAP %2 · MERIT %3 · %4")
                        .arg(member->eventId.left(8),
                             QString::number(member->gap, 'f', 0),
                             QString::number(member->merit, 'f', 6),
                             deviceLabel));
                }
            }
            QString html = QStringLiteral(
                "<div class='headline'>%1EVENT %2 &nbsp;·&nbsp; %3</div>"
                "<div class='device'>%4</div><table>")
                .arg(clusterIds.size() > 1
                         ? QStringLiteral("CLUSTER ×%1 &nbsp;·&nbsp; ").arg(clusterIds.size())
                         : QString{},
                     breakableHtml(point.eventId),
                     normalHtml((point.terminalDisposition.isEmpty()
                                     ? point.status : point.terminalDisposition).toUpper()),
                     normalHtml(QString::fromStdString(FrontierDeviceProvenanceLabel(
                         point.deviceName.toStdString(), point.deviceId.toStdString()))));
            if (clusterSummary.size() > 1) {
                html += row(QStringLiteral("CLUSTER"),
                            clusterSummary.join(QStringLiteral("<br/>"))); 
            }
            html += row(QStringLiteral("DISCOVERED LOCAL"),
                        normalHtml(point.observedUtc.toLocalTime().toString(Qt::ISODateWithMs)));
            html += row(QStringLiteral("DISCOVERED UTC"),
                        normalHtml(point.observedUtc.toString(Qt::ISODateWithMs)));
            html += row(QStringLiteral("VERIFIED UTC"),
                        point.verifiedUtc.isValid()
                            ? normalHtml(point.verifiedUtc.toString(Qt::ISODateWithMs))
                            : QString::fromUtf8("—"));
            if (!point.runId.isEmpty()) html += row(QStringLiteral("RUN"), breakableHtml(point.runId));
            if (!point.domainId.isEmpty()) html += row(QStringLiteral("DOMAIN"), breakableHtml(point.domainId));
            QString gapLine = QStringLiteral("%1 &nbsp; <span class='label'>MERIT</span> %2")
                .arg(QString::number(point.gap, 'f', 0), QString::number(point.merit, 'f', 6));
            if (!point.segment.isEmpty()) {
                gapLine += QStringLiteral(" &nbsp; <span class='label'>SEGMENT</span> %1")
                    .arg(normalHtml(point.segment));
            }
            html += row(QStringLiteral("GAP"), gapLine);
            const QString leftPrimeDisplay = m_legacyR4Mode
                ? HexIntegerToDecimal(point.left) : point.left;
            const QString rightPrimeDisplay = m_legacyR4Mode
                ? HexIntegerToDecimal(point.right) : point.right;
            if (!leftPrimeDisplay.isEmpty()) {
                html += row(QStringLiteral("LEFT PRIME"),
                            breakableHtml(leftPrimeDisplay));
            }
            if (!rightPrimeDisplay.isEmpty()) {
                html += row(QStringLiteral("RIGHT PRIME"),
                            breakableHtml(rightPrimeDisplay));
            }
            if (!point.leftGlobalIndex.isEmpty()) {
                html += row(QStringLiteral("LEFT INDEX"), breakableHtml(point.leftGlobalIndex));
            }
            if (!point.rightGlobalIndex.isEmpty()) {
                html += row(QStringLiteral("RIGHT INDEX"), breakableHtml(point.rightGlobalIndex));
            }
            QStringList proof;
            proof.append(point.status);
            if (!point.terminalDisposition.isEmpty()) {
                proof.append(QStringLiteral("SUBMISSION %1").arg(point.terminalDisposition));
            }
            if (!point.blockHeight.isEmpty()) proof.append(QStringLiteral("BLOCK #%1").arg(point.blockHeight));
            if (!point.blockHash.isEmpty()) proof.append(point.blockHash);
            if (!point.certificateKind.isEmpty()) proof.append(point.certificateKind);
            html += row(QStringLiteral("PROOF"), breakableHtml(proof.join(QStringLiteral(" · "))));
            if (!point.networkOutcome.isEmpty()) {
                QString outcome = point.networkOutcome.toUpper();
                if (point.networkOutcomeUtc.isValid()) {
                    outcome += QStringLiteral(" · %1")
                        .arg(point.networkOutcomeUtc.toString(Qt::ISODateWithMs));
                }
                html += row(QStringLiteral("NETWORK STATUS"), breakableHtml(outcome));
            }
            if (!point.certificateSha256.isEmpty()) {
                html += row(QStringLiteral("CERT SHA"), breakableHtml(point.certificateSha256));
            }
            const QString targetContext = candidateTargetContext(point);
            if (!targetContext.isEmpty()) {
                html += row(QStringLiteral("TARGET"), normalHtml(targetContext));
            }
            const FrontierGapGeometryProvenance geometry = FrontierGapGeometryFromEvent(
                point.left.toStdString(), point.right.toStdString(),
                point.numberBits, point.computeShift);
            const int endpointDigits = std::max(leftPrimeDisplay.size(),
                                                rightPrimeDisplay.size());
            html += row(QStringLiteral("DIGITS"),
                        endpointDigits > 0 ? QString::number(endpointDigits)
                                           : QString::fromUtf8("—"));
            html += row(m_legacyR4Mode ? QStringLiteral("NOMINAL BITS")
                                       : QStringLiteral("ACTUAL BITS"),
                        geometry.actualNumberBits
                            ? QString::number(*geometry.actualNumberBits)
                            : QString::fromUtf8("—"));
            html += row(QStringLiteral("HISTORICAL SHIFT"),
                        geometry.historicalShiftEquivalent
                            ? QString::number(*geometry.historicalShiftEquivalent)
                            : QString::fromUtf8("—"));
            html += QStringLiteral("</table>");

            HorizonGraphTooltip::draw(painter,QRectF(8,78,width()-16,height()-106),
                m_mousePosition,QPointF(targetX,targetY),color,html);
        }
        painter.restore();
    }

    void drawIndexPill(QPainter& painter,
                       const QRectF& area,
                       const QString& label,
                       const std::optional<double>& ratio,
                       const QString& rawValue,
                       const QColor& accent)
    {
        const QColor state = !ratio ? QColor(QStringLiteral("#73908f"))
                                    : (*ratio >= 1.0 ? QColor(QStringLiteral("#78f0aa"))
                                                     : QColor(QStringLiteral("#ffad4a")));
        painter.save();
        painter.setBrush(QColor(1, 12, 20, 218));
        painter.setPen(QPen(Alpha(state, 125), 1));
        painter.drawRoundedRect(area, 8, 8);
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(Alpha(accent, 175));
        painter.drawText(area.adjusted(9, 4, -7, -area.height() / 2.0),
                         Qt::AlignLeft | Qt::AlignVCenter, label);
        painter.setFont(Font(9, QFont::DemiBold, true));
        painter.setPen(state);
        const QString index = ratio ? QStringLiteral("%1×").arg(*ratio, 0, 'f', 2)
                                    : QStringLiteral("NOT CALIBRATED");
        painter.drawText(area.adjusted(9, area.height() / 2.0 - 4, -7, -3),
                         Qt::AlignLeft | Qt::AlignVCenter, index);
        if (!rawValue.isEmpty()) {
            painter.setFont(Font(7, QFont::Normal, true));
            painter.setPen(QColor(QStringLiteral("#9fc5c0")));
            painter.drawText(area.adjusted(7, area.height() / 2.0 - 4, -8, -3),
                             Qt::AlignRight | Qt::AlignVCenter, rawValue);
        }
        painter.restore();
    }

    void drawGpuControllerBadge(QPainter& painter,
                                const QRectF& area,
                                const QString& gpuUuid)
    {
        if (gpuUuid.isEmpty()) return;
        const FrontierGpuControllerUi::Snapshot& controller = m_gpuControllerSnapshot;
        const QString summary = controller.deviceSummary(gpuUuid);
        const bool attention = !controller.configValid || controller.liveMutationViolation ||
            summary.contains(QStringLiteral("BLOCKED")) ||
            summary.contains(QStringLiteral("FAIL-CLOSED"));
        const bool waiting = !attention &&
            (summary.contains(QStringLiteral("WAITING")) ||
             summary.contains(QStringLiteral("NOT CONFIGURED")));
        const QColor color = attention ? QColor(QStringLiteral("#ff7e91"))
            : waiting ? QColor(QStringLiteral("#ffad4a"))
                      : QColor(QStringLiteral("#69efc5"));
        painter.save();
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(Alpha(color, 205));
        painter.drawText(area, Qt::AlignLeft | Qt::AlignVCenter,
                         QFontMetrics(painter.font()).elidedText(
                             summary, Qt::ElideRight, qFloor(area.width())));
        painter.restore();
        m_uiTooltipHits.append({area.intersected(m_deviceStripRect),
            summary + QStringLiteral(" · ") + controller.controllerSummary()});
    }

    void drawThrottleBadge(QPainter& painter,
                           const QRectF& area,
                           const QString& stableDeviceId,
                           const QString& deviceKind)
    {
        // This is an observational badge, not a control-sidecar state.  It
        // remains live when control is absent or disabled and fails closed to
        // UNKNOWN when the resource relay has no authoritative reason set.
        const FrontierResourceDevice* resource = nullptr;
        for (const FrontierResourceDevice& candidate : m_resourceTelemetry.devices) {
            if (candidate.deviceId.compare(stableDeviceId, Qt::CaseInsensitive) == 0) {
                resource = &candidate;
                break;
            }
        }
        const bool fresh = m_hasResourceTelemetry && m_resourceTelemetry.valid &&
            !m_resourceTelemetry.stale && resource != nullptr;
        const QString throttleClass = fresh && resource->throttleTelemetryAuthoritative
            ? resource->throttleClass : QStringLiteral("UNKNOWN");

        QString controlText;
        if (throttleClass != QLatin1String("NONE")) {
            bool controlKnown = false;
            bool controlOn = false;
            const auto control = m_deviceControls.constFind(stableDeviceId);
            if (control != m_deviceControls.cend() &&
                (m_deviceControlHandler || m_legacyR4Mode)) {
                controlKnown = true;
                controlOn = control->enabled;
            } else if (deviceKind == QLatin1String("GPU")) {
                const QString controllerSummary = m_gpuControllerSnapshot.deviceSummary(stableDeviceId);
                if (controllerSummary.contains(QStringLiteral("ENABLED"))) {
                    controlKnown = true;
                    controlOn = true;
                } else if (controllerSummary.contains(QStringLiteral("DISABLED"))) {
                    controlKnown = true;
                    controlOn = false;
                }
            }
            controlText = controlKnown
                ? QStringLiteral(" · CONTROL %1").arg(controlOn ? QStringLiteral("ON")
                                                                  : QStringLiteral("OFF"))
                : QStringLiteral(" · CONTROL UNKNOWN");
        }

        QColor color(QStringLiteral("#ffad4a"));
        if (throttleClass == QLatin1String("NONE")) color = QColor(QStringLiteral("#69efc5"));
        else if (throttleClass == QLatin1String("THERMAL")) color = QColor(QStringLiteral("#ff5d67"));
        else if (throttleClass == QLatin1String("POWER/CURRENT")) color = QColor(QStringLiteral("#ffd166"));
        else if (throttleClass == QLatin1String("CLOCK/POLICY")) color = QColor(QStringLiteral("#c69cff"));

        const QString label = QStringLiteral("THROTTLE %1%2").arg(throttleClass, controlText);
        painter.save();
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(Alpha(color, 215));
        painter.drawText(area, Qt::AlignLeft | Qt::AlignVCenter,
                         QFontMetrics(painter.font()).elidedText(
                             label, Qt::ElideRight, qFloor(area.width())));
        painter.restore();

        QStringList details;
        details.append(QStringLiteral("THROTTLE %1").arg(throttleClass));
        details.append(QStringLiteral("MONITORING INDEPENDENT OF CONTROL"));
        if (resource != nullptr && !resource->throttleReasons.isEmpty()) {
            details.append(QStringLiteral("RAW: %1")
                               .arg(resource->throttleReasons.join(QStringLiteral(" · "))));
        }
        if (resource != nullptr && !resource->throttleDetail.isEmpty()) {
            details.append(resource->throttleDetail);
        }
        if (!controlText.isEmpty()) details.append(controlText.mid(3).trimmed());
        if (!fresh) details.append(QStringLiteral("resource telemetry unavailable or stale"));
        m_uiTooltipHits.append({area.intersected(m_deviceStripRect), details.join(QStringLiteral(" · "))});
    }

    void drawCompactLanePod(QPainter& painter,
                            const QRectF& pod,
                            const FrontierTelemetrySnapshot& lane,
                            const QString& laneName,
                            const QColor& color,
                            const QString& deviceKind,
                            const QString& stableDeviceId)
    {
        painter.save();
        const bool verifier = lane.engineId == QLatin1String("frontier-exact-cpu-verifier");
        const bool liveMiner = !verifier && minerLaneLive(lane);
        QLinearGradient glass(pod.topLeft(), pod.bottomRight());
        glass.setColorAt(0.0, liveMiner ? QColor(6, 47, 43, 255) : QColor(4, 31, 34, 255));
        glass.setColorAt(1.0, QColor(2, 10, 21, 255));
        painter.setBrush(glass);
        painter.setPen(QPen(Alpha(color, liveMiner ? 210 : 115), liveMiner ? 1.6 : 1.0));
        painter.drawRoundedRect(pod, 17, 17);
        if (deviceHasFreshGapPulse(stableDeviceId, QDateTime::currentMSecsSinceEpoch())) {
            const int pulseAlpha = 80 + qRound(95.0 *
                (0.5 + 0.5 * std::sin(m_phase * 18.84955592)));
            painter.setBrush(Qt::NoBrush);
            painter.setPen(QPen(Alpha(color, pulseAlpha), 5.0));
            painter.drawRoundedRect(pod.adjusted(-2, -2, 2, 2), 19, 19);
        }

        const QRectF expandButton(pod.right() - 27, pod.top() + 7, 17, 17);
        painter.setBrush(QColor(4, 24, 31, 235));
        painter.setPen(QPen(Alpha(color, 160), 1));
        painter.drawRoundedRect(expandButton, 7, 7);
        painter.setFont(Font(9, QFont::DemiBold, true));
        painter.setPen(color);
        painter.drawText(expandButton, Qt::AlignCenter, QStringLiteral("+"));
        m_deviceCollapseHits.append({stableDeviceId,
                                     expandButton.adjusted(-7, -7, 7, 7)
                                         .intersected(m_deviceStripRect)});

        const QString controlId = stableDeviceId;
        DeviceControlState& control = m_deviceControls[controlId];
        const bool observedLegacyOn = lane.raw.value(
            QStringLiteral("legacy_miner_bound")).toBool(false);
        if (m_legacyR4Mode && control.status != FrontierDeviceControlStatus::Pending) {
            control.enabled = observedLegacyOn;
            if (control.status != FrontierDeviceControlStatus::Rejected)
                control.status = observedLegacyOn ? FrontierDeviceControlStatus::Applied
                                                  : FrontierDeviceControlStatus::Idle;
        }
        const bool controlConnected = static_cast<bool>(m_deviceControlHandler);
        const QRectF statePill(pod.right() - 103, pod.top() + 7, 66, 17);
        const QColor stateColor = control.status == FrontierDeviceControlStatus::Pending
            ? QColor(QStringLiteral("#ffad4a"))
            : (control.status == FrontierDeviceControlStatus::Rejected
                   ? QColor(QStringLiteral("#ff7e91"))
                   : (control.enabled ? color : QColor(QStringLiteral("#739da8"))));
        painter.setBrush(Alpha(stateColor, 42));
        painter.setPen(QPen(Alpha(stateColor, 190), 1));
        painter.drawRoundedRect(statePill, 8, 8);
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(stateColor);
        painter.drawText(statePill, Qt::AlignCenter,
                         control.enabled ? QStringLiteral("ON")
                                         : QStringLiteral("OFF"));
        if (controlConnected) {
            m_deviceControlHits.append({controlId, deviceKind,
                                        statePill.adjusted(-5, -5, 5, 5)
                                            .intersected(m_deviceStripRect),
                                        QRectF{}, true});
        }
        m_uiTooltipHits.append({statePill.intersected(m_deviceStripRect),
            controlConnected && control.status == FrontierDeviceControlStatus::Rejected
                ? control.detail : controlConnected
                ? QStringLiteral("Turn this %1 mining resource ON or OFF; state changes only after process acknowledgement.")
                      .arg(deviceKind)
                : QStringLiteral("Mining control backend unavailable")});

        painter.setFont(Font(9, QFont::DemiBold, true));
        painter.setPen(color);
        const QRectF titleRect(pod.left() + 12, pod.top() + 7, pod.width() - 124, 17);
        const QString identity = lane.gpuName.isEmpty() ? stableDeviceId : lane.gpuName;
        painter.drawText(titleRect, Qt::AlignLeft | Qt::AlignVCenter,
                         QFontMetrics(painter.font()).elidedText(
                             identity, Qt::ElideRight, qFloor(titleRect.width())));
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(Alpha(color, 190));
        const bool benchmarkSource = lane.sourceMode == QLatin1String("benchmark");
        const bool diamondLane = lane.engineId.contains(QStringLiteral("diamond"),
                                                         Qt::CaseInsensitive) ||
            lane.raw.value(QStringLiteral("diamond_continuous")).toBool(false);
        const bool liveV11 = liveMiner && lane.sourceMode == QLatin1String("live") &&
            lane.engineId == QLatin1String("frontier-xmp-multiscale-campaign-worker-v11");
        const QString activeBits = lane.numberBits
            ? QString::number(*lane.numberBits) : QString::fromUtf8("—");
        const QString completedFermat = lane.powmPerSecond
            ? QString::number(*lane.powmPerSecond, 'f', *lane.powmPerSecond < 1000.0 ? 2 : 0)
            : QString::fromUtf8("—");
        const QString state = verifier
            ? QStringLiteral("EXACT VERIFIER · %1")
                  .arg(minerLaneLive(lane) ? QStringLiteral("ONLINE")
                                           : QStringLiteral("OFFLINE"))
            : (liveV11
                   ? QStringLiteral("ACTIVE %1b · LAST COMPLETED %2 FERMAT/s")
                         .arg(activeBits, completedFermat)
            : (liveMiner && benchmarkSource
                   ? QStringLiteral("BENCHMARK STREAM · NOT SCIENTIFIC")
                   : (liveMiner ? (diamondLane ? QStringLiteral("DIAMOND CRST RUNNING")
                                                : QStringLiteral("MINER RUNNING"))
                         : (deviceKind == QLatin1String("CPU")
                                ? QStringLiteral("MINING DISABLED · TELEMETRY %1")
                                      .arg(lane.stale ? QStringLiteral("STALE")
                                                      : QStringLiteral("LIVE"))
                                : QStringLiteral("MONITOR ONLY · %1")
                                      .arg(lane.state.toUpper())))));
        painter.drawText(QRectF(pod.left() + 12, pod.top() + 27, pod.width() - 24, 13),
                         Qt::AlignLeft | Qt::AlignVCenter, state);
        if(control.enabled)drawThrottleBadge(painter,
                          QRectF(pod.left() + 12, pod.top() + 42,
                                 pod.width() - 24, 11),
                          stableDeviceId, deviceKind);

        const auto compactAbsoluteRate = [](const std::optional<double>& value) {
            if (!value || !std::isfinite(*value) || *value < 0.0) {
                return QString::fromUtf8("—");
            }
            if (*value >= 1.0e9) return QStringLiteral("%1G").arg(*value / 1.0e9, 0, 'f', 2);
            if (*value >= 1.0e6) return QStringLiteral("%1M").arg(*value / 1.0e6, 0, 'f', 2);
            if (*value >= 1.0e3) return QStringLiteral("%1K").arg(*value / 1.0e3, 0, 'f', 1);
            return QString::number(*value, 'f', 0);
        };
        const QString key = stableDeviceId;
        const std::optional<double> positions = FrontierDisplayedRate(
            lane.e2eWindowPositionsPerSecond, lane.e2ePositionsPerSecond);
        const std::optional<double> pairs = lane.gapPairsWindowPerSecond
            ? lane.gapPairsWindowPerSecond
            : (lane.epochGapPairsPerSecond ? lane.epochGapPairsPerSecond
                                           : lane.gapPairsTestedPerSecond);
        std::optional<double> candidatesPerMillion;
        if (diamondLane) {
            const double scanned = lane.raw.value(
                QStringLiteral("diamond_cumulative_rows")).toDouble(0.0);
            bool candidatesOk = false;
            const qulonglong candidateCount = lane.cumulativeGapCandidates.toULongLong(
                &candidatesOk);
            if (scanned > 0.0 && candidatesOk) {
                candidatesPerMillion = static_cast<double>(candidateCount) * 1.0e6 / scanned;
            }
        }
        const auto updatePeak = [](QHash<QString, double>& peaks, const QString& id,
                                   const std::optional<double>& value) {
            if (value && std::isfinite(*value) && *value > 0.0) {
                peaks[id] = std::max(peaks.value(id, 0.0), *value);
            }
            return peaks.value(id, 0.0) * 1.15;
        };
        struct CompactMeter { std::optional<double> value; double scale; QString text; QString label; QColor color; };
        QVector<CompactMeter> meters;
        meters.append({lane.gpuSmUtilPercent, 100.0,
                       lane.gpuSmUtilPercent
                           ? QStringLiteral("%1%").arg(*lane.gpuSmUtilPercent, 0, 'f', 0)
                           : QString::fromUtf8("—"),
                       deviceKind == QLatin1String("CPU")
                           ? (m_legacyR4Mode ? QStringLiteral("HOST LOAD")
                                             : QStringLiteral("CPU"))
                           : QStringLiteral("GPU BUSY"), color});
        if (verifier) {
            const FrontierVerifierProgress progress = verifierProgress(lane);
            const bool verifying = lane.verifierItemsPerSecond &&
                *lane.verifierItemsPerSecond > 0.0;
            meters.append({verifying ? lane.verifierItemsPerSecond : std::nullopt, 0.0,
                           verifying ? compactAbsoluteRate(lane.verifierItemsPerSecond)
                                     : (progress.caughtUp() ? QStringLiteral("IDLE")
                                                            : QStringLiteral("WAIT")),
                           QStringLiteral("VERIFY/s"),
                           QColor(QStringLiteral("#69efc5"))});
            meters.append({std::optional<double>(static_cast<double>(progress.totalPending())),
                           0.0, QString::number(progress.totalPending()),
                           QStringLiteral("PENDING"), QColor(QStringLiteral("#ffad4a"))});
        } else {
            if (m_legacyR4Mode && !diamondLane) {
                const QJsonValue ppsValue = lane.raw.value(QStringLiteral("legacy_estimated_pps"));
                const std::optional<double> minerPps = ppsValue.isDouble() &&
                    std::isfinite(ppsValue.toDouble()) && ppsValue.toDouble() >= 0.0
                    ? std::optional<double>(ppsValue.toDouble()) : std::nullopt;
                meters.append({minerPps,
                               updatePeak(m_devicePositionRatePeaks, key + QStringLiteral("-pps"),
                                          minerPps),
                               compactAbsoluteRate(minerPps), QStringLiteral("PPS"),
                               QColor(QStringLiteral("#b58cff"))});
                meters.append({lane.powmPerSecond,
                               updatePeak(m_devicePositionRatePeaks, key + QStringLiteral("-prp"),
                                          lane.powmPerSecond),
                               compactAbsoluteRate(lane.powmPerSecond), QStringLiteral("PRP/s"),
                               QColor(QStringLiteral("#46c8ee"))});
            } else {
                meters.append({positions, updatePeak(m_devicePositionRatePeaks, key, positions),
                               compactAbsoluteRate(positions),
                               diamondLane ? QStringLiteral("CRST rows/s")
                                           : QStringLiteral("POS/s"),
                               QColor(QStringLiteral("#b58cff"))});
            }
            if (diamondLane) {
                meters.append({candidatesPerMillion,
                               updatePeak(m_devicePairRatePeaks,
                                          key + QStringLiteral("-cand-per-m"),
                                          candidatesPerMillion),
                               candidatesPerMillion
                                   ? QString::number(*candidatesPerMillion, 'f', 3)
                                   : QString::fromUtf8("—"),
                               QStringLiteral("CAND/M"),
                               QColor(QStringLiteral("#ffad4a"))});
            } else {
                meters.append({pairs, updatePeak(m_devicePairRatePeaks, key, pairs),
                               compactAbsoluteRate(pairs),
                               QStringLiteral("PAIRS/s"),
                               QColor(QStringLiteral("#ffad4a"))});
            }
        }
        if (!control.enabled) for(auto& meter:meters){meter.value.reset();meter.text=QStringLiteral("—");}
        for (int index = 0; index < meters.size(); ++index) {
            const CompactMeter& meter = meters.at(index);
            const FrontierGaugeGeometry gauge = FrontierGaugeGeometryForCard(
                pod.left(), pod.width(), index, meters.size(), pod.top() + 78.0, 22.0);
            drawGauge(painter, QPointF(gauge.centerX, pod.top() + 78.0), 22.0,
                      meter.value && meter.scale > 0.0 ? *meter.value / meter.scale : 0.0,
                      meter.color, meter.text, meter.label, gauge.meterWidth - 4.0);
        }
        painter.restore();
    }

    void drawHybridLanePod(QPainter& painter,
                           const QRectF& pod,
                           const FrontierTelemetrySnapshot& lane,
                           const QVector<LaneSample>& history,
                           const QString& laneName,
                           const QColor& color,
                           const QString& deviceKind,
                           const QString& stableDeviceId)
    {
        painter.save();
        const bool diamondLane = lane.engineId.contains(QStringLiteral("diamond"),
                                                         Qt::CaseInsensitive) ||
            lane.raw.value(QStringLiteral("diamond_continuous")).toBool(false);
        const qint64 sampleAgeMs = lane.observedUtc.isValid()
            ? lane.observedUtc.msecsTo(QDateTime::currentDateTimeUtc())
            : std::numeric_limits<qint64>::max();
        const bool fresh = sampleAgeMs >= -5000 && sampleAgeMs <= 12000;
        const bool live = lane.authoritative && !lane.stale && fresh;
        const bool positiveRate = (lane.e2ePositionsPerSecond && *lane.e2ePositionsPerSecond > 0.0) ||
            (lane.kernelPositionsPerSecond && *lane.kernelPositionsPerSecond > 0.0) ||
            (lane.rateRowsPerSecond && *lane.rateRowsPerSecond > 0.0);
        const bool terminalState = lane.state == QLatin1String("complete") ||
            lane.state == QLatin1String("failed") || lane.state == QLatin1String("disconnected");
        const bool exactVerifierCard =
            lane.engineId == QLatin1String("frontier-exact-cpu-verifier");
        const bool active = !exactVerifierCard && live && !lane.terminalSealed && !terminalState &&
            (positiveRate || lane.producerStatus.compare(QStringLiteral("running"),
                                                          Qt::CaseInsensitive) == 0);
        HorizonDeviceVisuals::frame(painter,pod,color,active);
        if (deviceHasFreshGapPulse(stableDeviceId, QDateTime::currentMSecsSinceEpoch())) {
            const int pulseAlpha = 80 + qRound(95.0 *
                (0.5 + 0.5 * std::sin(m_phase * 18.84955592)));
            painter.setBrush(Qt::NoBrush);
            painter.setPen(QPen(Alpha(color, pulseAlpha), 5.0));
            painter.drawRoundedRect(pod.adjusted(-2, -2, 2, 2), 19, 19);
        }
        painter.setPen(QPen(Alpha(color, active ? 235 : 105), active ? 3 : 1,
                            Qt::SolidLine, Qt::RoundCap));
        painter.drawLine(QPointF(pod.left() + 18, pod.top() + 1.5),
                         QPointF(pod.right() - 18, pod.top() + 1.5));

        const QRectF collapseButton(pod.right() - 27, pod.top() + 7, 17, 17);
        painter.setBrush(QColor(4, 24, 31, 235));
        painter.setPen(QPen(Alpha(color, 150), 1));
        painter.drawRoundedRect(collapseButton, 7, 7);
        painter.setFont(Font(9, QFont::DemiBold, true));
        painter.setPen(color);
        painter.drawText(collapseButton, Qt::AlignCenter, QStringLiteral("−"));
        m_deviceCollapseHits.append({stableDeviceId,
                                     collapseButton.adjusted(-7, -7, 7, 7)
                                         .intersected(m_deviceStripRect)});

        const QString controlId = lane.gpuUuid.isEmpty() ? laneName : lane.gpuUuid;
        DeviceControlState& control = m_deviceControls[controlId];
        const bool observedLegacyOn = lane.raw.value(
            QStringLiteral("legacy_miner_bound")).toBool(false);
        if (m_legacyR4Mode && control.status != FrontierDeviceControlStatus::Pending) {
            control.enabled = observedLegacyOn;
            if (control.status != FrontierDeviceControlStatus::Rejected)
                control.status = observedLegacyOn ? FrontierDeviceControlStatus::Applied
                                                  : FrontierDeviceControlStatus::Idle;
        }
        if (lane.engineId == QLatin1String("frontier-exact-cpu-verifier") && live) {
            // Observed physical state outranks a stale response from an older
            // UI request. Never leave a live worker painted as rejected.
            control.enabled = true;
            control.status = FrontierDeviceControlStatus::Applied;
            control.detail = QStringLiteral("OBSERVED PID %1 · %2 THREADS · LIVE HEARTBEAT")
                                 .arg(lane.verifierProcessId, lane.verifierThreads);
        }
        // A configured create-only sidecar makes requests available for both
        // CPU and GPU resource cards.  Only an authenticated response may
        // promote a request to APPLIED; READY never claims a backend action.
        // Legacy R4 has an acknowledged process ON/OFF control, but no honest
        // runtime power/work-budget command.  Keep those capabilities
        // separate: the state pill remains actionable while the slider stays
        // absent.
        const bool controlConnected = static_cast<bool>(m_deviceControlHandler);
        const bool budgetControlConnected = controlConnected && !m_legacyR4Mode;
        const FrontierVerifierDisplayState verifierDisplay = exactVerifierCard
            ? verifierDisplayState(lane) : FrontierVerifierDisplayState::Unavailable;
        const bool verifierOnline = verifierDisplay == FrontierVerifierDisplayState::Online;
        const bool verifierArchive = verifierDisplay == FrontierVerifierDisplayState::SealedArchive;
        const QRectF statePill(pod.right() - 156, pod.top() + 7, 120, 17);
        const QColor controlColor = m_legacyR4Mode ? (observedLegacyOn ? color : QColor(QStringLiteral("#739da8")))
            : verifierOnline
            ? QColor(QStringLiteral("#8ee7c3"))
            : (!controlConnected ? QColor(QStringLiteral("#739da8"))
            : (control.status == FrontierDeviceControlStatus::Rejected
            ? QColor(QStringLiteral("#ff7e91"))
            : (control.status == FrontierDeviceControlStatus::Pending
                   ? QColor(QStringLiteral("#ffad4a"))
                   : color)));
        painter.setBrush(Alpha(controlColor, 42));
        painter.setPen(QPen(Alpha(controlColor, 190), 1));
        painter.drawRoundedRect(statePill, 8, 8);
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(controlColor);
        const QString controlSuffix = control.status == FrontierDeviceControlStatus::Pending
            ? QStringLiteral("PENDING")
            : (control.status == FrontierDeviceControlStatus::Rejected
                   ? QStringLiteral("REJECTED")
                   : (control.status == FrontierDeviceControlStatus::Applied
                           ? QStringLiteral("APPLIED") : QStringLiteral("READY")));
        painter.drawText(statePill, Qt::AlignCenter,
                         m_legacyR4Mode
                             ? (control.enabled ? QStringLiteral("ON")
                                                : QStringLiteral("OFF"))
                         : exactVerifierCard
                             ? (verifierOnline ? QStringLiteral("VERIFIER ONLINE")
                                : (verifierArchive ? QStringLiteral("SEALED EXACT ARCHIVE")
                                                   : QStringLiteral("VERIFIER OFFLINE")))
                             : (controlConnected
                              ? (control.status == FrontierDeviceControlStatus::Idle
                                      ? QStringLiteral("SIDECAR READY")
                                     : QStringLiteral("%1 · %2")
                                           .arg(control.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"),
                                                controlSuffix))
                               : QStringLiteral("NO CONTROL SIDECAR")));
        if (!control.detail.isEmpty()) {
            m_uiTooltipHits.append({statePill.intersected(m_deviceStripRect),
                QStringLiteral("%1 · REQUEST %2")
                    .arg(control.detail,
                         control.requestId.isEmpty() ? QStringLiteral("NONE")
                                                     : control.requestId)});
        }

        painter.setFont(Font(8, QFont::DemiBold, true));
        painter.setPen(live ? color : QColor(QStringLiteral("#ff7e91")));
        const QRectF titleRect(pod.left() + 12, pod.top() + 7, pod.width() - 176, 17);
        QString compactGpuName = lane.gpuName;
        if (deviceKind == QLatin1String("CPU")) {
            compactGpuName.replace(QStringLiteral("(R)"), QString{}, Qt::CaseInsensitive);
            compactGpuName.replace(QStringLiteral("(TM)"), QString{}, Qt::CaseInsensitive);
            compactGpuName.replace(QRegularExpression(QStringLiteral("\\bCPU\\b"),
                                                       QRegularExpression::CaseInsensitiveOption),
                                   QString{});
            compactGpuName.remove(QRegularExpression(QStringLiteral("\\s+@.*$")));
            compactGpuName.remove(QRegularExpression(QStringLiteral("\\s+[0-9]+\\s*$")));
            compactGpuName = compactGpuName.simplified();
        } else {
            compactGpuName.replace(QStringLiteral("NVIDIA GeForce "), QString{});
        }
        const QString title = compactGpuName.isEmpty() ? QStringLiteral("UNBOUND DEVICE")
                                                        : compactGpuName;
        painter.drawText(titleRect, Qt::AlignLeft | Qt::AlignVCenter, title);
        m_uiTooltipHits.append({titleRect.intersected(m_deviceStripRect),
            QStringLiteral("%1 · physical resource telemetry")
                .arg(lane.gpuName.isEmpty() ? QStringLiteral("Unbound device") : lane.gpuName)});

        const auto compactComputeRate = [](const std::optional<double>& value,
                                           const QString& unit) {
            if (!value || !std::isfinite(*value) || *value < 0.0) {
                return QString::fromUtf8("—") + unit;
            }
            if (*value >= 1.0e9) return QStringLiteral("%1G").arg(*value / 1.0e9, 0, 'f', 2) + unit;
            if (*value >= 1.0e6) return QStringLiteral("%1M").arg(*value / 1.0e6, 0, 'f', 1) + unit;
            if (*value >= 1.0e3) return QStringLiteral("%1K").arg(*value / 1.0e3, 0, 'f', 1) + unit;
            return QString::number(*value, 'f', 0) + unit;
        };
        const bool staticProfile = !lane.staticComputeProfile.isEmpty() ||
            lane.staticProfileE2ePositionsPerSecond || lane.staticProfilePowmPerSecond ||
            lane.staticProfileEfficiencyPositionsPerJoule;
        QStringList computeSummary;
        const bool liveV11 = lane.sourceMode == QLatin1String("live") &&
            lane.engineId == QLatin1String("frontier-xmp-multiscale-campaign-worker-v11") &&
            minerLaneLive(lane);
        if (liveV11) {
            const QJsonObject data = lane.raw.value(QStringLiteral("data")).toObject();
            const QString activeBits = lane.numberBits
                ? QString::number(*lane.numberBits) : QString::fromUtf8("—");
            const QString completedFermat = lane.powmPerSecond
                ? QString::number(*lane.powmPerSecond, 'f',
                                  *lane.powmPerSecond < 1000.0 ? 2 : 0)
                : QString::fromUtf8("—");
            const QString ledgerCampaign = JsonInteger(data, "ledger_campaign");
            const QString producerObserved = JsonText(data, "producer_observed_utc");
            QDateTime producerUtc = QDateTime::fromString(producerObserved, Qt::ISODateWithMs);
            if (!producerUtc.isValid()) producerUtc = QDateTime::fromString(producerObserved, Qt::ISODate);
            const QString ledgerAge = producerUtc.isValid()
                ? QStringLiteral("%1s").arg(std::max<qint64>(
                      0, producerUtc.toUTC().secsTo(QDateTime::currentDateTimeUtc())))
                : QString::fromUtf8("—");
            computeSummary.append(
                QStringLiteral("ACTIVE %1b · LAST COMPLETED %2 FERMAT/s · LEDGER %3 · AGE %4")
                    .arg(activeBits, completedFermat,
                         ledgerCampaign.isEmpty() ? QString::fromUtf8("—") : ledgerCampaign,
                         ledgerAge));
        }
        if (lane.engineId == QLatin1String("frontier-exact-cpu-verifier")) {
            computeSummary.append(QStringLiteral("EXACT VERIFIER · %1 THREADS · %2 · %3")
                .arg(lane.verifierThreads, verifierProgressText(lane),
                     verifierRateText(lane)));
        }
        if (!liveV11 && (lane.e2ePositionsPerSecond || lane.powmPerSecond ||
                        lane.efficiencyPositionsPerJoule)) {
            QStringList liveMetrics;
            if (lane.e2ePositionsPerSecond) liveMetrics.append(
                QStringLiteral("E2E %1").arg(compactComputeRate(lane.e2ePositionsPerSecond,
                                                                 QStringLiteral("/s"))));
            if (lane.powmPerSecond) liveMetrics.append(
                QStringLiteral("POWM %1").arg(compactComputeRate(lane.powmPerSecond,
                                                                  QStringLiteral("/s"))));
            if (lane.efficiencyPositionsPerJoule) liveMetrics.append(
                QStringLiteral("EFF %1").arg(compactComputeRate(lane.efficiencyPositionsPerJoule,
                                                                  QStringLiteral("/J"))));
            computeSummary.append(QStringLiteral("LIVE %1").arg(liveMetrics.join(QStringLiteral(" "))));
        }
        if (staticProfile) {
            QStringList profileMetrics;
            if (!lane.staticComputeShift.isEmpty()) profileMetrics.append(
                QStringLiteral("S%1").arg(lane.staticComputeShift));
            if (lane.staticProfileE2ePositionsPerSecond) profileMetrics.append(
                QStringLiteral("E2E %1").arg(compactComputeRate(lane.staticProfileE2ePositionsPerSecond,
                                                                 QStringLiteral("/s"))));
            if (lane.staticProfilePowmPerSecond) profileMetrics.append(
                QStringLiteral("POWM %1").arg(compactComputeRate(lane.staticProfilePowmPerSecond,
                                                                  QStringLiteral("/s"))));
            if (lane.staticProfileEfficiencyPositionsPerJoule) profileMetrics.append(
                QStringLiteral("EFF %1").arg(compactComputeRate(
                    lane.staticProfileEfficiencyPositionsPerJoule, QStringLiteral("/J"))));
            computeSummary.append(QStringLiteral("XMP STATIC %1")
                                      .arg(profileMetrics.join(QStringLiteral(" "))));
        }
        if (!computeSummary.isEmpty()) {
            const QString xmpSummary = computeSummary.join(QStringLiteral("  ·  "));
            const QRectF xmpSummaryRect(pod.left() + 12, pod.top() + 25,
                                         pod.width() - 24, 10);
            painter.setFont(Font(7, QFont::DemiBold, true));
            painter.setPen(Alpha(color, 180));
            painter.drawText(xmpSummaryRect, Qt::AlignLeft | Qt::AlignVCenter,
                             QFontMetrics(painter.font()).elidedText(
                                 xmpSummary, Qt::ElideRight,
                                 qFloor(xmpSummaryRect.width())));
            m_uiTooltipHits.append({xmpSummaryRect.adjusted(0, -2, 0, 2)
                                        .intersected(m_deviceStripRect),
                liveV11
                    ? QStringLiteral("ACTIVE is the current producer bit size. LAST COMPLETED FERMAT/s and LEDGER are the latest completed campaign measurement; they are not an instantaneous active-slice rate.")
                    : staticProfile
                    ? QStringLiteral("Live values come only from the active miner. XMP STATIC profile '%1', emitted shift %2: benchmark E2E/s, POWM/s and efficiency are not current throughput")
                          .arg(lane.staticComputeProfile.isEmpty() ? QStringLiteral("unnamed")
                                                                   : lane.staticComputeProfile,
                               lane.staticComputeShift.isEmpty() ? QStringLiteral("unavailable")
                                                                 : lane.staticComputeShift)
                    : QStringLiteral("Live miner telemetry; unavailable values are hidden")});
        }
        if(control.enabled)drawThrottleBadge(painter,
                          QRectF(pod.left() + 12, pod.top() + 38,
                                 pod.width() - 224, 11),
                          stableDeviceId, deviceKind);

        bool usedOk = false;
        bool totalOk = false;
        const double used = lane.gpuVramUsedBytes.toDouble(&usedOk);
        const double total = lane.gpuVramTotalBytes.toDouble(&totalOk);
        const std::optional<double> vram = usedOk && totalOk && total > 0.0
            ? std::optional<double>(used / total)
            : std::nullopt;
        const std::optional<double> rate = FrontierDisplayedRate(
            lane.e2eWindowPositionsPerSecond, lane.e2ePositionsPerSecond);
        struct Meter {
            std::optional<double> value;
            double scale;
            QString text;
            QString label;
            QString tooltip;
            QColor accent;
        };
        const auto compactGaugeRate = [](const std::optional<double>& value) {
            if (!value) return QString::fromUtf8("—");
            const double absolute = std::abs(*value);
            const auto scaled = [absolute](double divisor, const QString& suffix) {
                const double number = absolute / divisor;
                const int decimals = number >= 100.0 ? 0 : (number >= 10.0 ? 1 : 2);
                return QStringLiteral("%1%2").arg(QString::number(number, 'f', decimals), suffix);
            };
            if (absolute >= 1.0e12) return scaled(1.0e12, QStringLiteral("T"));
            if (absolute >= 1.0e9) return scaled(1.0e9, QStringLiteral("G"));
            if (absolute >= 1.0e6) return scaled(1.0e6, QStringLiteral("M"));
            if (absolute >= 1.0e3) return scaled(1.0e3, QStringLiteral("K"));
            return QString::number(absolute, 'f', absolute >= 10.0 ? 0 : 1);
        };
        const QString unavailable = QString::fromUtf8("—");
        const std::optional<double> gapRate = lane.gapPairsWindowPerSecond
            ? lane.gapPairsWindowPerSecond
            : (lane.epochGapPairsPerSecond ? lane.epochGapPairsPerSecond
                                           : lane.gapPairsTestedPerSecond);
        std::optional<double> candidatesPerMillion;
        if (diamondLane) {
            const double scanned = lane.raw.value(
                QStringLiteral("diamond_cumulative_rows")).toDouble(0.0);
            bool candidatesOk = false;
            const qulonglong candidateCount = lane.cumulativeGapCandidates.toULongLong(
                &candidatesOk);
            if (scanned > 0.0 && candidatesOk) {
                candidatesPerMillion = static_cast<double>(candidateCount) * 1.0e6 / scanned;
            }
        }
        const auto peakScale = [](QHash<QString, double>& peaks,
                                  const QString& key,
                                  const std::optional<double>& current) {
            if (!current || !std::isfinite(*current) || *current <= 0.0) {
                return peaks.value(key, 0.0) * 1.15;
            }
            peaks[key] = std::max(peaks.value(key, 0.0), *current);
            return peaks.value(key) * 1.15;
        };
        const double positionScale = peakScale(m_devicePositionRatePeaks, controlId, rate);
        const double pairScale = peakScale(m_devicePairRatePeaks, controlId, gapRate);
        const QJsonValue legacyPpsValue = lane.raw.value(QStringLiteral("legacy_estimated_pps"));
        const std::optional<double> legacyPps = legacyPpsValue.isDouble() &&
            std::isfinite(legacyPpsValue.toDouble()) && legacyPpsValue.toDouble() >= 0.0
            ? std::optional<double>(legacyPpsValue.toDouble()) : std::nullopt;
        const double legacyPpsScale = peakScale(
            m_devicePositionRatePeaks, controlId + QStringLiteral("-pps"), legacyPps);
        const double prpScale = peakScale(
            m_devicePositionRatePeaks, controlId + QStringLiteral("-prp"), lane.powmPerSecond);
        QVector<Meter> meters{
            {lane.gpuSmUtilPercent, 100.0,
             lane.gpuSmUtilPercent ? QStringLiteral("%1%").arg(*lane.gpuSmUtilPercent, 0, 'f', 0)
                                   : unavailable,
             deviceKind == QLatin1String("CPU")
                 ? (m_legacyR4Mode ? QStringLiteral("HOST LOAD")
                                   : QStringLiteral("CPU"))
                 : QStringLiteral("GPU BUSY"),
             deviceKind == QLatin1String("CPU")
                 ? QStringLiteral("Instant physical CPU utilization")
                 : QStringLiteral("Instant physical NVML GPU-busy value; not SM occupancy"), color},
            {vram, 1.0, vram ? QStringLiteral("%1%").arg(*vram * 100.0, 0, 'f', 0)
                             : unavailable,
             deviceKind == QLatin1String("CPU") ? QStringLiteral("RAM")
                                                  : QStringLiteral("VRAM"),
             deviceKind == QLatin1String("CPU")
                 ? QStringLiteral("System RAM used over total physical RAM")
                 : QStringLiteral("Dedicated VRAM used over total physical VRAM"),
             QColor(QStringLiteral("#62cfff"))},
        };
        if (deviceKind == QLatin1String("GPU")) {
            const double powerScale = lane.gpuPowerLimitWatts.value_or(0.0);
            meters.append({lane.gpuPowerWatts, powerScale,
                           lane.gpuPowerWatts ? QString::number(*lane.gpuPowerWatts, 'f', 0)
                                              : unavailable,
                           QStringLiteral("W"),
                           lane.gpuPowerLimitWatts
                               ? QStringLiteral("Measured board power; arc normalized to emitted NVML power limit %1 W")
                                     .arg(*lane.gpuPowerLimitWatts, 0, 'f', 0)
                               : QStringLiteral("Measured board power; NVML power limit unavailable, so the arc is neutral"),
                           lane.gpuPowerLimitWatts ? QColor(QStringLiteral("#ffd166"))
                                                   : QColor(QStringLiteral("#718b8d"))});
            const QColor temperatureAccent = !lane.gpuTemperatureC
                ? QColor(QStringLiteral("#718b8d"))
                : (*lane.gpuTemperatureC >= 85.0
                       ? QColor(QStringLiteral("#ff5d67"))
                       : (*lane.gpuTemperatureC >= 75.0
                              ? QColor(QStringLiteral("#ffad4a"))
                              : QColor(QStringLiteral("#69efc5"))));
            meters.append({lane.gpuTemperatureC, 100.0,
                           lane.gpuTemperatureC ? QString::number(*lane.gpuTemperatureC, 'f', 0)
                                                : unavailable,
                           QStringLiteral("°C"),
                           QStringLiteral("Physical device temperature on a fixed 0–100 °C scale; orange from 75 °C and red from 85 °C"),
                           temperatureAccent});
        }
        if (m_legacyR4Mode && !diamondLane) {
            meters.append({legacyPps, legacyPpsScale, compactGaugeRate(legacyPps),
                           QStringLiteral("PPS"),
                           QStringLiteral("Legacy Gapcoin miner PPS work-rate metric emitted by the engine; distinct from physical PRP/s, completed pairs/s, and network PPS"),
                           QColor(QStringLiteral("#b58cff"))});
            meters.append({lane.powmPerSecond, prpScale,
                           compactGaugeRate(lane.powmPerSecond), QStringLiteral("PRP/s"),
                           QStringLiteral("Physical base-2 probable-prime tests completed each second by this miner process"),
                           QColor(QStringLiteral("#46c8ee"))});
        } else {
            meters.append({rate, positionScale, compactGaugeRate(rate),
                           diamondLane ? QStringLiteral("CRST rows/s")
                                       : QStringLiteral("pos/s"),
                           diamondLane
                               ? QStringLiteral("Complete CRST geometry rows processed per second; this physical unit is never relabelled as Gapcoin PPS")
                               : QStringLiteral("E2E sliding-window positions per second from data.rows deltas"),
                           QColor(QStringLiteral("#b58cff"))});
        }
        if (diamondLane) {
            const double yieldScale = peakScale(
                m_devicePairRatePeaks, controlId + QStringLiteral("-cand-per-m"),
                candidatesPerMillion);
            meters.append({candidatesPerMillion, yieldScale,
                           candidatesPerMillion
                               ? QString::number(*candidatesPerMillion, 'f', 3)
                               : unavailable,
                           QStringLiteral("CAND/M"),
                           QStringLiteral("Observed probable candidates per million complete CRST rows in this Diamond run; measured yield, not an estimated probability"),
                           QColor(QStringLiteral("#ffad4a"))});
        } else {
            meters.append({gapRate, pairScale, compactGaugeRate(gapRate),
                           QStringLiteral("pairs/s"),
                           lane.engineId == QLatin1String("frontier-xmp-multiscale-campaign-worker-v11")
                               ? QStringLiteral("Endpoint-pair checks completed per second by the v11 pipeline (base-2 probable test stage); not exact certified gaps")
                               : QStringLiteral("Adjacent endpoint-pair rate: cumulative-counter window when emitted, otherwise (probable-1)/explicit epoch timing; not exact certified gaps"),
                           QColor(QStringLiteral("#ffad4a"))});
        }
        if (!control.enabled) for(auto& meter:meters){meter.value.reset();meter.text=QStringLiteral("—");}
        for (int i = 0; i < meters.size(); ++i) {
            const Meter& meter = meters.at(i);
            const FrontierGaugeGeometry gauge = FrontierGaugeGeometryForCard(
                pod.left(), pod.width(), i, meters.size(), pod.top() + 61.0, 22.0);
            const QPointF center(gauge.centerX, pod.top() + 61.0);
            drawGauge(painter, center, 22.0,
                      meter.value && meter.scale > 0.0 ? *meter.value / meter.scale : 0.0,
                      meter.accent, meter.text, meter.label, gauge.meterWidth - 4.0);
            QString metricState = QStringLiteral("LIVE");
            if (!meter.value) {
                if (lane.stale) metricState = QStringLiteral("STALE");
                else if (!lane.error.isEmpty()) metricState = QStringLiteral("ERROR: %1").arg(lane.error);
                else if (!lane.authoritative) metricState = QStringLiteral("WAITING");
                else if (i >= 4) metricState = QStringLiteral("AWAITING DATA");
                else metricState = QStringLiteral("UNAVAILABLE");
            }
            m_uiTooltipHits.append({QRectF(gauge.labelLeft,
                                            gauge.ringTop,
                                            gauge.labelRight - gauge.labelLeft,
                                            gauge.labelBottom - gauge.ringTop).intersected(m_deviceStripRect),
                                    QStringLiteral("%1 · %2").arg(meter.tooltip, metricState)});
        }
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(Alpha(color, 155));
        const QString sampleAge = sampleAgeMs == std::numeric_limits<qint64>::max()
            ? QString::fromUtf8("—")
            : QStringLiteral("%1ms").arg(std::max<qint64>(0, sampleAgeMs));
        std::optional<double> observedCadence = m_resourceTelemetry.samplerObservedIntervalMs;
        if (!observedCadence && history.size() >= 2 &&
            history.at(history.size() - 2).observedUtc.isValid() &&
            history.constLast().observedUtc.isValid()) {
            observedCadence = history.at(history.size() - 2).observedUtc.msecsTo(
                history.constLast().observedUtc);
        }
        const QString sourceInterval = observedCadence
            ? QStringLiteral("%1ms").arg(*observedCadence, 0, 'f', 0)
            : QString::fromUtf8("—");
        const QString relayCost = m_resourceTelemetry.samplerSelfCpuPercentHost
            ? QStringLiteral(" · CPU %1%").arg(*m_resourceTelemetry.samplerSelfCpuPercentHost,
                                                0, 'f', 1)
            : QString{};
        painter.drawText(QRectF(pod.left() + 12, pod.top() + 104, pod.width() - 220, 12),
                         Qt::AlignLeft | Qt::AlignVCenter,
                         QStringLiteral("AGE %1 · OBS %2%3")
                             .arg(sampleAge, sourceInterval, relayCost));
        const QRectF budgetLabel(pod.right() - 205, pod.top() + 104, 193, 12);
        painter.setFont(Font(7, QFont::DemiBold, true));
        painter.setPen(controlColor);
        painter.drawText(
            budgetLabel, Qt::AlignCenter,
            m_legacyR4Mode
                ? QStringLiteral("PROCESS CONTROL · %1")
                      .arg(control.enabled ? QStringLiteral("ENGINE ON")
                                           : QStringLiteral("ENGINE OFF"))
            : !controlConnected
                ? (deviceKind == QLatin1String("CPU")
                       ? QStringLiteral("NO CPU CONTROL SIDECAR")
                       : QStringLiteral("NO GPU CONTROL SIDECAR"))
                : QStringLiteral("%1 %2 %3% · %4")
                      .arg(deviceKind == QLatin1String("CPU") ? QStringLiteral("THREADS")
                                                               : QStringLiteral("POWER/WORK"))
                      .arg(control.status == FrontierDeviceControlStatus::Applied
                               ? QStringLiteral("BUDGET") : QStringLiteral("SIDECAR REQUEST"))
                      .arg(control.budgetPercent)
                      .arg(controlSuffix));
        const QRectF slider(pod.right() - 202, pod.top() + 118, 187, 7);
        const QRectF visibleToggle = statePill.intersected(m_deviceStripRect);
        QRectF visibleSlider;
        if (budgetControlConnected) {
            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(35, 71, 78, 220));
            painter.drawRoundedRect(slider, 4, 4);
            const qreal filled = slider.width() * control.budgetPercent / 100.0;
            painter.setBrush(Alpha(controlColor, 210));
            painter.drawRoundedRect(QRectF(slider.left(), slider.top(), filled, slider.height()), 4, 4);
            painter.setBrush(controlColor);
            painter.drawEllipse(QPointF(slider.left() + filled, slider.center().y()), 4.5, 4.5);
            visibleSlider = slider.adjusted(-4, -5, 4, 5).intersected(m_deviceStripRect);
        }
        if (controlConnected && (!visibleToggle.isEmpty() || !visibleSlider.isEmpty())) {
            m_deviceControlHits.append({controlId, deviceKind, visibleToggle, visibleSlider,
                                        true});
        }
        drawSparkline(painter, QRectF(pod.left() + 12, pod.bottom() - 13, pod.width() - 24, 8),
                      history, color, false);
        painter.restore();
    }

        struct LaneCard {
            FrontierTelemetrySnapshot snapshot;
            QVector<LaneSample> history;
            QString label;
            QColor color;
            QString kind;
            QString stableId;
        };
    QVector<LaneCard> miningLaneCards() const {
        QVector<LaneCard> cards;
        if (m_hasResourceTelemetry) {
            int cpuIndex = 0;
            int gpuIndex = 0;
            for (const FrontierResourceDevice& device : m_resourceTelemetry.devices) {
                FrontierTelemetrySnapshot lane;
                const bool cpuDevice = device.kind.compare(QStringLiteral("CPU"),
                                                            Qt::CaseInsensitive) == 0;
                const bool primaryMatch = m_hasTelemetry &&
                    device.deviceId.compare(m_telemetry.gpuUuid, Qt::CaseInsensitive) == 0;
                const bool secondaryMatch = m_hasSecondaryTelemetry &&
                    device.deviceId.compare(m_secondaryTelemetry.gpuUuid,
                                            Qt::CaseInsensitive) == 0;
                const FrontierTelemetrySnapshot* additionalMatch = nullptr;
                for (auto iterator = m_additionalTelemetry.cbegin();
                     iterator != m_additionalTelemetry.cend(); ++iterator) {
                    if (device.deviceId.compare(iterator->gpuUuid,
                                                Qt::CaseInsensitive) == 0) {
                        additionalMatch = &iterator.value();
                        break;
                    }
                }
                if (primaryMatch) lane = m_telemetry;
                else if (secondaryMatch) lane = m_secondaryTelemetry;
                else if (additionalMatch) lane = *additionalMatch;
                const bool matchedMinerLive = (primaryMatch || secondaryMatch ||
                                               additionalMatch != nullptr) &&
                    minerLaneLive(lane);
                lane.authoritative = m_resourceTelemetry.valid && !m_resourceTelemetry.stale;
                lane.stale = m_resourceTelemetry.stale;
                lane.observedUtc = m_resourceTelemetry.observedUtc;
                lane.gpuUuid = device.deviceId;
                lane.gpuName = device.name;
                lane.gpuSmUtilPercent = device.utilizationPercent;
                lane.gpuMemoryUtilPercent = device.memoryUtilizationPercent;
                lane.gpuVramUsedBytes = device.memoryUsedBytes;
                lane.gpuVramTotalBytes = device.memoryTotalBytes;
                lane.gpuPowerWatts = device.powerWatts;
                lane.gpuPowerLimitWatts = device.powerLimitWatts;
                lane.gpuTemperatureC = device.temperatureC;
                lane.raw.insert(QStringLiteral("legacy_miner_bound"), matchedMinerLive);
                if ((primaryMatch || secondaryMatch || additionalMatch) && !matchedMinerLive) {
                    lane.rateRowsPerSecond.reset();
                    lane.kernelPositionsPerSecond.reset();
                    lane.e2ePositionsPerSecond.reset();
                    lane.e2eWindowPositionsPerSecond.reset();
                    lane.powmPerSecond.reset();
                    lane.gapPairsTestedPerSecond.reset();
                    lane.gapPairsWindowPerSecond.reset();
                    lane.kernelDutyFraction.reset();
                    lane.efficiencyPositionsPerJoule.reset();
                }
                const bool resourceComputeProfile = device.e2ePositionsPerSecond ||
                    device.powmPerSecond || device.efficiencyPositionsPerJoule;
                if (resourceComputeProfile) {
                    // Static XMP profile data remains in a separate namespace;
                    // it never replaces the live miner's E2E/rate fields.
                    lane.staticComputeProfile = device.computeProfile;
                    lane.staticComputeShift = device.computeShift;
                    lane.staticProfileE2ePositionsPerSecond = device.e2ePositionsPerSecond;
                    lane.staticProfilePowmPerSecond = device.powmPerSecond;
                    lane.staticProfileEfficiencyPositionsPerJoule =
                        device.efficiencyPositionsPerJoule;
                }
                const bool physicallyActive = device.utilizationPercent.value_or(0.0) >= 2.0;
                lane.state = (matchedMinerLive || physicallyActive
                           ? QStringLiteral("running") : QStringLiteral("idle"));
                lane.producerStatus = matchedMinerLive
                    ? QStringLiteral("running") : QStringLiteral("idle");
                const bool cpu = cpuDevice;
                const int index = cpu ? cpuIndex++ : gpuIndex++;
                const QColor accent = deviceIdentityColor(device.deviceId, device.kind);
                cards.append({lane,
                              m_resourceHistories.value(device.deviceId),
                               cpu && m_legacyR4Mode
                                   ? QStringLiteral("HOST CPU %1").arg(index)
                                   : QStringLiteral("%1 %2").arg(device.kind).arg(index),
                               accent,
                               device.kind,
                               device.deviceId});
            }
        } else {
            if (m_hasTelemetry) {
                const QString identity = m_telemetry.gpuUuid.isEmpty()
                    ? m_telemetry.runId : m_telemetry.gpuUuid;
                cards.append({m_telemetry, m_primaryHistory,
                              QStringLiteral("GPU 0"),
                              deviceIdentityColor(identity, QStringLiteral("GPU")),
                              QStringLiteral("GPU"), identity});
            }
            if (m_hasSecondaryTelemetry) {
                const QString identity = m_secondaryTelemetry.gpuUuid.isEmpty()
                    ? m_secondaryTelemetry.runId : m_secondaryTelemetry.gpuUuid;
                cards.append({m_secondaryTelemetry, m_secondaryHistory,
                              QStringLiteral("GPU 1"),
                              deviceIdentityColor(identity, QStringLiteral("GPU")),
                              QStringLiteral("GPU"), identity});
            }
        }
        return cards;
    }

    void drawDashboard(QPainter& painter)
    {
        m_deviceControlHits.clear();
        m_deviceCollapseHits.clear();
        const QColor mint(QStringLiteral("#69efc5"));
        const QColor cyan(QStringLiteral("#46c8ee"));
        // Derive this frame's strip before drawing its dependent central area.
        const QRectF scene(28, 82, width() - 56, height() - 108);
        const auto cards=miningLaneCards();
        const qreal podWidth = std::clamp(scene.width() * 0.34, 400.0, 440.0);
        constexpr qreal compactWidth = 270.0;
        const qreal podHeight = 142.0; // Measured-Q card expansion belongs only to Riecoin.
        const qreal cardGap = 14.0;
        m_deviceStripRect = QRectF(scene.left() + 8, scene.top() + 8,
                                   scene.width() - 16, podHeight + 14);
        drawSearchSpace(painter);
        QVector<qreal> cardWidths;
        qreal totalWidth = 0.0;
        for (const LaneCard& card : cards) {
            const qreal width = m_collapsedDevices.value(card.stableId, true)
                ? compactWidth : podWidth;
            cardWidths.append(width);
            totalWidth += width;
        }
        if (!cards.isEmpty()) totalWidth += cardGap * (cards.size() - 1);
        m_deviceScrollMaximum = FrontierDeviceStripMaximumScroll(totalWidth,
                                                                 m_deviceStripRect.width());
        m_deviceScrollX = m_qaDeviceScrollEnd
            ? m_deviceScrollMaximum
            : std::clamp(m_deviceScrollX, 0.0, m_deviceScrollMaximum);
        const qreal startX = FrontierDeviceStripStartX(m_deviceStripRect.left(),
                                                       m_deviceStripRect.width(),
                                                       totalWidth,
                                                       m_deviceScrollX);
        painter.save();
        painter.setClipRect(m_deviceStripRect);
        qreal cardX = startX;
        for (int i = 0; i < cards.size(); ++i) {
            const LaneCard& card = cards.at(i);
            const QRectF cardRect(cardX, m_deviceStripRect.top(), cardWidths.at(i), podHeight);
            if (m_collapsedDevices.value(card.stableId, true)) {
                drawCompactLanePod(painter, cardRect, card.snapshot, card.label,
                                   card.color, card.kind, card.stableId);
            } else {
                drawHybridLanePod(painter, cardRect, card.snapshot, card.history,
                                  card.label, card.color, card.kind, card.stableId);
            }
            cardX += cardWidths.at(i) + cardGap;
        }
        painter.restore();
        if (cards.isEmpty()) {
            painter.setFont(Font(9, QFont::DemiBold, true));
            painter.setPen(QColor(QStringLiteral("#ff9a3d")));
            painter.drawText(m_deviceStripRect, Qt::AlignCenter,
                             QStringLiteral("NO RESOURCE DEVICE TELEMETRY EMITTED"));
        }
        if (m_deviceScrollMaximum > 0.0) {
            const QRectF track(m_deviceStripRect.left() + 80, m_deviceStripRect.bottom() - 6,
                               m_deviceStripRect.width() - 160, 3);
            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(39, 78, 86, 180));
            painter.drawRoundedRect(track, 2, 2);
            const qreal thumbWidth = std::max<qreal>(80.0,
                track.width() * m_deviceStripRect.width() / totalWidth);
            const qreal thumbX = track.left() + (track.width() - thumbWidth) *
                (m_deviceScrollX / m_deviceScrollMaximum);
            painter.setBrush(Alpha(mint, 210));
            painter.drawRoundedRect(QRectF(thumbX, track.top() - 1, thumbWidth, 5), 3, 3);
        }
        const qreal plotWidth = m_legacyR4Mode
            ? std::clamp(scene.width() * 0.91, 900.0, 1200.0)
            : std::clamp(scene.width() * 0.61, 650.0, 800.0);
        const qreal plotHeight = m_legacyR4Mode
            ? (height()<900 ? std::clamp(height()-m_deviceStripRect.bottom()-211.,qreal(100),qreal(300)) : HorizonGraphControls::miningHeight(scene.height()))
            : std::clamp(scene.height() * 0.30, 190.0, 194.0);
        const QRectF plot(scene.center().x() - plotWidth / 2.0,
                          scene.bottom() - plotHeight - 7, plotWidth, plotHeight);
        drawCandidatePlot(painter, plot);
    }

    void drawSearchSpace(QPainter& painter)
    {
        const QColor mint(QStringLiteral("#69efc5"));
        const QColor cyan(QStringLiteral("#46c8ee"));
        const QRectF scene(28, 82, width() - 56, height() - 108);
        const qreal left = scene.left() + 120;
        const qreal right = scene.right() - 120;
        const qreal plotHeight = m_legacyR4Mode
            ? (height()<900 ? std::clamp(height()-m_deviceStripRect.bottom()-211.,qreal(100),qreal(300)) : HorizonGraphControls::miningHeight(scene.height()))
            : std::clamp(scene.height() * 0.30, 190.0, 194.0);
        const qreal plotTop = scene.bottom() - plotHeight - 7;
        // The legacy composition owns a strict central viewport.  Its verifier
        // annotation used to extend into the graph header because the rail was
        // only 22 px above plotTop while its text extended 21 px downward.
        const qreal magnitudeY = m_legacyR4Mode && m_deviceStripRect.isValid()
            ? m_deviceStripRect.bottom() + 12.0
            : scene.top() + 204.0;
        // Keep the shift instrument, producer annotation and animated rail in
        // three disjoint bands.  The previous 52 px separation placed the
        // PRODUCER RAIL caption directly on top of the shift ruler.
        const bool compactTheatre = m_legacyR4Mode && height()<900;
        const qreal producerY = compactTheatre ? magnitudeY+49 : magnitudeY + (m_legacyR4Mode ? 72 : 82);
        // Legacy central layout is divided into reserved horizontal bands:
        // producer rail, primary state, gap badge, verifier rail/annotation,
        // then the graph.  This prevents three independent annotations from
        // occupying the same pixels at 1280x768.
        const qreal verifierY = compactTheatre ? magnitudeY+139 : plotTop - (m_legacyR4Mode ? 30 : 22);
        const qreal centerY = compactTheatre ? magnitudeY+89 : (producerY + verifierY) / 2.0;

        painter.setPen(QPen(QColor(46, 88, 94, 145), 1));
        painter.drawRoundedRect(scene, 17, 17);

        // Gapcoin cards are compact; the remaining central viewport belongs to
        // the producer/verifier instruments even on tall windows.

        painter.save();
        painter.setClipRect(QRectF(scene.left() + 1, scene.top() + 1,
                                   scene.width() - 2,
                                   std::max<qreal>(1.0, plotTop - scene.top() - 8.0)));

        if(compactTheatre) {
            // Reflow the SAME animated theatre; never omit it at a breakpoint.
            // Scale only when the native minimum window cannot hold 166px.
            const qreal available=std::max<qreal>(1,plotTop-magnitudeY-8);
            const qreal scaleY=std::min<qreal>(1,available/166.0);
            painter.translate(0,magnitudeY);
            painter.scale(1,scaleY);
            painter.translate(0,-magnitudeY);
        }
        const qreal instrumentSafeInset = std::clamp(scene.width() * 0.115, 132.0, 155.0);
        drawLogRuler(painter,
                     scene.left() + instrumentSafeInset,
                     scene.right() - instrumentSafeInset,
                     magnitudeY);

        QLinearGradient voidGradient(left, centerY, right, centerY);
        voidGradient.setColorAt(0.0, QColor(30, 118, 101, 72));
        voidGradient.setColorAt(0.18, QColor(5, 19, 24, 18));
        voidGradient.setColorAt(0.50, QColor(0, 3, 9, 210));
        voidGradient.setColorAt(0.82, QColor(4, 18, 25, 18));
        voidGradient.setColorAt(1.0, QColor(26, 112, 124, 72));
        painter.setPen(Qt::NoPen);
        painter.setBrush(voidGradient);
        painter.drawRoundedRect(QRectF(left, producerY - 38, right - left, verifierY - producerY + 76), 58, 58);

        const QVector<const FrontierTelemetrySnapshot*> lanes = minerLanes();
        int activeMinerCount = 0;
        int activeVerifierCount = 0;
        QSet<QString> activeRunIds;
        qint64 verifierObservedMs = 0;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            if (minerLaneLive(*lane)) {
                ++activeMinerCount;
                activeRunIds.insert(lane->runId);
            }
            const QString verifier = lane->verifierStatus.toLower();
            const bool verifierEmitted = !verifier.isEmpty() &&
                !verifier.contains(QStringLiteral("not-emitted")) &&
                !verifier.contains(QStringLiteral("pending"));
            const bool verifierRunning = verifier.contains(QStringLiteral("active")) ||
                verifier.contains(QStringLiteral("running")) ||
                verifier.contains(QStringLiteral("verifying")) ||
                verifier.contains(QStringLiteral("verified")) ||
                verifier.contains(QStringLiteral("exact"));
            if (lane->authoritative && !lane->stale && verifierEmitted && verifierRunning) {
                ++activeVerifierCount;
                if (lane->observedUtc.isValid()) {
                    verifierObservedMs = std::max(verifierObservedMs,
                                                   lane->observedUtc.toMSecsSinceEpoch());
                }
            }
        }
        if (minerLaneLive(m_verifierTelemetry) && m_verifierTelemetry.observedUtc.isValid()) {
            ++activeVerifierCount;
            verifierObservedMs = std::max(verifierObservedMs,
                                           m_verifierTelemetry.observedUtc.toMSecsSinceEpoch());
        }
        const qint64 nowMs = QDateTime::currentMSecsSinceEpoch();
        const CandidatePoint* intervalEvent = nullptr;
        for (auto iterator = m_candidates.crbegin(); iterator != m_candidates.crend(); ++iterator) {
            if (!iterator->observedUtc.isValid() ||
                iterator->observedUtc.toMSecsSinceEpoch() < m_uiSessionStartedUtcMs ||
                !activeRunIds.contains(iterator->runId)) continue;
            const qint64 signalAtMs = iterator->proofTransitionAtMs > 0
                ? iterator->proofTransitionAtMs : iterator->appendedAtMs;
            const qint64 ageMs = signalAtMs > 0 && signalAtMs <= nowMs
                ? nowMs - signalAtMs : -1;
            if (ageMs >= 0 && ageMs <= 4000) {
                intervalEvent = &*iterator;
                break;
            }
        }
        FrontierPrimeGapSignalKind signalKind = FrontierPrimeGapSignalKind::Idle;
        qint64 signalAgeMs = -1;
        if (intervalEvent) {
            const QString state = intervalEvent->status.toLower();
            const qint64 signalAtMs = intervalEvent->proofTransitionAtMs > 0
                ? intervalEvent->proofTransitionAtMs : intervalEvent->appendedAtMs;
            signalAgeMs = signalAtMs > 0 ? nowMs - signalAtMs : -1;
            if (state.contains(QStringLiteral("reject"))) {
                signalKind = FrontierPrimeGapSignalKind::Rejected;
            } else if (state.startsWith(QStringLiteral("exact")) ||
                       state.contains(QStringLiteral("certified")) ||
                       state.contains(QStringLiteral("verified"))) {
                signalKind = FrontierPrimeGapSignalKind::Exact;
            } else {
                signalKind = FrontierPrimeGapSignalKind::Candidate;
            }
        }
        const FrontierPrimeGapVisualState intervalVisual = FrontierPrimeGapVisual(
            signalKind, signalAgeMs, activeVerifierCount > 0, verifierObservedMs, nowMs);
        if (m_legacyR4Mode) {
            drawLegacyActivityMatrix(painter, left + 48, right - 48,
                                     producerY + 7, verifierY - 7);
        }
        if (!m_legacyR4Mode) {
            drawPrimePipeline(painter,
                              QRectF(scene.left() + 130, scene.top() + 159,
                                     scene.width() - 260, 31),
                              lanes, activeVerifierCount);
        }
        const QColor leftBoundaryColor = intervalVisual.exactLocked
            ? QColor(QStringLiteral("#75ff9f")) : mint;
        const QColor rightBoundaryColor = intervalVisual.exactLocked
            ? QColor(QStringLiteral("#75ff9f")) : cyan;
        drawBoundary(painter, QPointF(left, centerY), leftBoundaryColor,
                     QStringLiteral("p"), QStringLiteral("LEFT PRIME"),
                     intervalVisual.boundaryIntensity, intervalVisual.exactLocked);
        drawBoundary(painter, QPointF(right, centerY), rightBoundaryColor,
                     QStringLiteral("q"), QStringLiteral("RIGHT PRIME"),
                     intervalVisual.boundaryIntensity, intervalVisual.exactLocked);
        if (!m_legacyR4Mode) {
            drawPrimeGapInterval(painter, left, right, centerY + 57,
                                 intervalVisual, signalKind, intervalEvent);
        }
        const bool benchmarkOnly = !lanes.isEmpty() && std::all_of(
            lanes.cbegin(), lanes.cend(), [](const FrontierTelemetrySnapshot* lane) {
                return lane->sourceMode == QLatin1String("benchmark");
            });
        bool diamondProducer = false;
        qulonglong diamondCandidates = 0;
        qulonglong diamondExact = 0;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            if (!lane) continue;
            const bool diamondLane = lane->engineId.contains(
                QStringLiteral("diamond"), Qt::CaseInsensitive) ||
                lane->raw.value(QStringLiteral("diamond_continuous")).toBool(false);
            if (!diamondLane) continue;
            diamondProducer = true;
            bool candidatesOk = false;
            const qulonglong laneCandidates = lane->cumulativeGapCandidates.toULongLong(
                &candidatesOk);
            if (candidatesOk) diamondCandidates += laneCandidates;
            const QJsonValue exactValue = lane->raw.value(
                QStringLiteral("diamond_exact_total"));
            if (exactValue.isDouble() && exactValue.toDouble() >= 0.0) {
                diamondExact += static_cast<qulonglong>(exactValue.toDouble());
            }
        }
        const QString producerState = lanes.isEmpty()
            ? QStringLiteral("WAITING FOR LIVE PRODUCER")
            : (diamondProducer
                   ? QStringLiteral("%1/%2 DIAMOND CRST PRODUCERS ACTIVE · UUID-BOUND")
                         .arg(activeMinerCount).arg(lanes.size())
            : (benchmarkOnly
                   ? QStringLiteral("%1/%2 BENCHMARK STREAMS ACTIVE · UUID-DEDUPED")
                         .arg(activeMinerCount).arg(lanes.size())
                   : QStringLiteral("%1/%2 MINERS ACTIVE · UUID-DEDUPED")
                         .arg(activeMinerCount).arg(lanes.size())));
        drawProducerRail(painter, left, right, producerY, lanes, producerState);

        const FrontierVerifierDisplayState verifierDisplay = m_hasVerifierTelemetry
            ? verifierDisplayState(m_verifierTelemetry)
            : FrontierVerifierDisplayState::Unavailable;
        const bool verifierArchive = verifierDisplay == FrontierVerifierDisplayState::SealedArchive;
        bool verifierActive = activeVerifierCount > 0 || verifierArchive;
        QString verifierState = verifierArchive
            ? QStringLiteral("SEALED EXACT ARCHIVE · %1")
                  .arg(verifierProgressText(m_verifierTelemetry))
            : (activeVerifierCount > 0 && m_hasVerifierTelemetry
            ? QStringLiteral("%1 · %2")
                  .arg(verifierProgressText(m_verifierTelemetry),
                       verifierRateText(m_verifierTelemetry))
            : (m_hasSnapshot && m_snapshot.identityAccepted
                   ? QStringLiteral("CHAIN IDENTITY VERIFIED / SCIENTIFIC VERIFIER WAITING")
                   : QStringLiteral("VERIFIER SOURCE OFFLINE")));
        if (m_legacyR4Mode) {
            if (diamondProducer) {
                const qulonglong pending = diamondCandidates > diamondExact
                    ? diamondCandidates - diamondExact : 0;
                verifierActive = diamondCandidates > 0;
                verifierState = QStringLiteral(
                    "DIAMOND EXACT PIPELINE · CANDIDATES %1 · EXACT %2 · PENDING %3")
                    .arg(diamondCandidates).arg(diamondExact).arg(pending);
            } else {
            // Every legacy CPU/GPU worker owns an independent result journal.
            // Reading only the first active lane made the central verifier
            // appear offline while another device was already validating
            // exact gaps.  Aggregate all live lanes, as the footer does.
            const auto legacyCount = [&lanes](const char* key) -> int {
                int total = 0;
                const QString field = QString::fromLatin1(key);
                for (const FrontierTelemetrySnapshot* legacyLane : lanes) {
                    if (legacyLane) total += legacyLane->raw.value(field).toInt(0);
                }
                return total;
            };
            const int validated = legacyCount("legacy_verifier_host_validated");
            const int submitted = legacyCount("legacy_verifier_submitted");
            const int pending = legacyCount("legacy_verifier_pending_canonical");
            const int rejected = legacyCount("legacy_verifier_rejected");
            const int chainErrors = legacyCount("legacy_verifier_chain_errors");
            verifierActive = validated > 0 && chainErrors == 0;
            if (chainErrors > 0) {
                verifierState = QStringLiteral("VERIFIER INTEGRITY ERROR · %1 BROKEN EVENT CHAINS")
                    .arg(chainErrors);
            } else if (pending > 0) {
                verifierState = QStringLiteral("HOST EXACT %1 · SUBMITTED %2 · NODE ACCEPTED %3 · CANONICAL CONFIRMATION PENDING")
                    .arg(validated).arg(submitted).arg(pending);
            } else if (validated > 0) {
                verifierState = QStringLiteral("HOST EXACT %1 · SUBMITTED %2 · REJECTED/STALE %3")
                    .arg(validated).arg(submitted).arg(rejected);
            } else {
                verifierState = QStringLiteral("WAITING FOR FIRST STRUCTURED VERIFICATION CHAIN");
            }
            }
        }
        drawRail(painter,
                 left,
                 right,
                 verifierY,
                 cyan,
                 QStringLiteral("VERIFIER RAIL"),
                 verifierState,
                 verifierActive,
                 std::fmod(m_phase + 0.31, 1.0),
                 true);

        drawLiveMinerTelemetry(painter, left, right, centerY);

        painter.restore();
    }

    void drawLegacyActivityMatrix(QPainter& painter, qreal left, qreal right,
                                  qreal top, qreal bottom)
    {
        if (right <= left || bottom - top < 8.0) return;
        QVector<const FrontierTelemetrySnapshot*> activeLanes;
        for (const FrontierTelemetrySnapshot* lane : minerLanes()) {
            if (lane && minerLaneLive(*lane)) activeLanes.append(lane);
        }
        if (activeLanes.isEmpty()) return;
        // Animation represents emitted mining work only.  Physical resources
        // in MONITOR state used to generate the misleading CPU-MONITOR glyphs
        // behind every label in the centre.  More than two active workers are
        // segmented horizontally rather than stealing vertical space.
        const int laneCount = activeLanes.size();
        const int rowCount = std::min(2, laneCount);
        const int lanesPerRow = (laneCount + rowCount - 1) / rowCount;
        const qreal laneHeight = (bottom - top) / std::max(1, rowCount);
        const qreal segmentWidth = (right - left) / std::max(1, lanesPerRow);
        static constexpr char glyphs[] = "0123456789ABCDEF";
        painter.save();
        painter.setClipRect(QRectF(left, top, right - left, bottom - top));
        painter.setFont(Font(7, QFont::DemiBold, true));
        for (int laneIndex = 0; laneIndex < laneCount; ++laneIndex) {
            const int row = laneIndex % rowCount;
            const int slot = laneIndex / rowCount;
            const qreal segmentLeft = left + slot * segmentWidth;
            const qreal segmentRight = std::min(right, segmentLeft + segmentWidth);
            const int columns = std::clamp(qRound((segmentRight - segmentLeft) / 14.0), 4, 64);
            const FrontierTelemetrySnapshot& lane = *activeLanes.at(laneIndex);
            const std::optional<double> pairRate = lane.gapPairsWindowPerSecond
                ? lane.gapPairsWindowPerSecond
                : (lane.epochGapPairsPerSecond ? lane.epochGapPairsPerSecond
                                                : lane.gapPairsTestedPerSecond);
            const std::optional<double> prpRate = lane.powmPerSecond;
            const bool cpu = lane.engineId.contains(QStringLiteral("cpu"), Qt::CaseInsensitive);
            const QString identity = lane.gpuUuid.isEmpty() ? lane.runId : lane.gpuUuid;
            const QColor base = deviceIdentityColor(identity,
                cpu ? QStringLiteral("CPU") : QStringLiteral("GPU"));
            const qreal y = top + laneHeight * (row + 0.5);
            const double emittedWork = pairRate.value_or(prpRate.value_or(0.0));
            const double workRatio = std::clamp(std::log10(1.0 + emittedWork) / 6.0,
                                                0.0, 1.0);
            const double speed = 0.22 + 1.78 * workRatio;
            for (int column = 0; column < columns; ++column) {
                const double seed = std::fmod(column / static_cast<double>(columns) +
                    m_phase * speed + laneIndex * 0.173, 1.0);
                const qreal x = segmentLeft + seed * (segmentRight - segmentLeft);
                const int head = (column * 11 + laneIndex * 7 +
                                  qRound(m_phase * 500.0)) & 15;
                const int alpha = qRound(20.0 + 120.0 * workRatio *
                    (0.45 + 0.55 * std::fmod(column * 0.37 + laneIndex * 0.19, 1.0)));
                painter.setPen(Alpha(base, std::clamp(alpha, 18, 140)));
                painter.drawText(QRectF(x - 5, y - 7, 10, 14), Qt::AlignCenter,
                                 QString(QChar::fromLatin1(glyphs[head])));
            }
        }
        painter.restore();
    }

    void drawLiveMinerTelemetry(QPainter& painter, qreal left, qreal right, qreal centerY)
    {
        const QColor quiet(QStringLiteral("#759c9a"));
        const QVector<const FrontierTelemetrySnapshot*> lanes = minerLanes();

        painter.save();
        if (lanes.isEmpty()) {
            m_previousMinerHit = {};
            m_nextMinerHit = {};
            painter.setFont(Font(9, QFont::DemiBold, true));
            painter.setPen(quiet);
            const QString status = QStringLiteral("NO LIVE MINER STREAM");
            const QRectF idleStatus = m_legacyR4Mode
                ? QRectF(left + 100, centerY - 25, right - left - 200, 32)
                : QRectF(left + 100, centerY - 22, right - left - 200, 44);
            painter.drawText(idleStatus,
                             Qt::AlignCenter | Qt::TextWordWrap,
                             status);
            painter.restore();
            return;
        }

        std::vector<bool> liveStates;
        liveStates.reserve(lanes.size());
        for (const FrontierTelemetrySnapshot* candidate : lanes) {
            liveStates.push_back(minerLaneLive(*candidate));
        }
        m_minerSelection = FrontierResolveMinerSelection(
            m_minerSelection, liveStates, QDateTime::currentMSecsSinceEpoch());
        const FrontierTelemetrySnapshot& lane = *lanes.at(m_minerSelection.index);
        const bool diamondLane = lane.engineId.contains(QStringLiteral("diamond"),
                                                         Qt::CaseInsensitive) ||
            lane.raw.value(QStringLiteral("diamond_continuous")).toBool(false);
        const bool cpuLane = lane.engineId.contains(QStringLiteral("cpu"),
                                                    Qt::CaseInsensitive);
        const QString laneIdentity = lane.gpuUuid.isEmpty() ? lane.runId : lane.gpuUuid;
        const QColor laneColor = deviceIdentityColor(
            laneIdentity, cpuLane ? QStringLiteral("CPU") : QStringLiteral("GPU"));
        const qreal panelInset = diamondLane ? 76.0 : (m_legacyR4Mode && height()<900 ? 72.0 : 154.0);
        const qreal panelHeight = diamondLane ? 164.0 : 62.0;
        const QRectF informationPanel(left + panelInset,
                                      centerY - panelHeight / 2.0,
                                      right - left - panelInset * 2.0,
                                      panelHeight);
        int activeCount = 0;
        for (const FrontierTelemetrySnapshot* candidate : lanes) {
            activeCount += minerLaneLive(*candidate) ? 1 : 0;
        }
        if (lanes.size() > 1) {
            m_previousMinerHit = QRectF(informationPanel.left() - 35, centerY - 13, 25, 26);
            m_nextMinerHit = QRectF(informationPanel.right() + 10, centerY - 13, 25, 26);
        } else {
            m_previousMinerHit = {};
            m_nextMinerHit = {};
        }
        // A single opaque HUD owns every central label.  It deliberately
        // exposes only decisions an operator needs at a glance; raw run IDs,
        // domains, queues and unavailable epochs belong in logs/science, not
        // in the live search theatre.
        painter.setBrush(QColor(1, 14, 21, 246));
        painter.setPen(QPen(QColor(43, 102, 108, 185), 1));
        painter.drawRoundedRect(informationPanel, 12, 12);
        if (lanes.size() > 1) {
            const auto drawNavigator = [&painter](const QRectF& area,
                                                   const QString& glyph) {
                painter.setBrush(QColor(5, 36, 44, 245));
                painter.setPen(QPen(QColor(QStringLiteral("#69efc5")), 1));
                painter.drawRoundedRect(area, 8, 8);
                painter.setFont(Font(12, QFont::DemiBold, true));
                painter.setPen(QColor(QStringLiteral("#e8fffb")));
                painter.drawText(area, Qt::AlignCenter, glyph);
            };
            drawNavigator(m_previousMinerHit, QStringLiteral("‹"));
            drawNavigator(m_nextMinerHit, QStringLiteral("›"));
            painter.setFont(Font(7, QFont::DemiBold, true));
            painter.setPen(QColor(QStringLiteral("#8fcbd1")));
            painter.drawText(QRectF(informationPanel.center().x() - 55,
                                    informationPanel.top() - 15, 110, 12),
                             Qt::AlignCenter,
                             QStringLiteral("RESOURCE %1 / %2")
                                 .arg(m_minerSelection.index + 1).arg(lanes.size()));
        }

        const auto rate = [](const std::optional<double>& value) {
            if (!value || !std::isfinite(*value) || *value < 0.0) return QStringLiteral("—");
            const double number = *value;
            if (number >= 1.0e9) return QStringLiteral("%1 G").arg(number / 1.0e9, 0, 'f', 2);
            if (number >= 1.0e6) return QStringLiteral("%1 M").arg(number / 1.0e6, 0, 'f', 2);
            if (number >= 1.0e3) return QStringLiteral("%1 K").arg(number / 1.0e3, 0, 'f', 1);
            return QString::number(number, 'f', number < 10.0 ? 1 : 0);
        };

        const CandidatePoint* latestGap = nullptr;
        for (auto candidate = m_candidates.crbegin(); candidate != m_candidates.crend(); ++candidate) {
            if (!candidateExact(*candidate)) continue;
            const bool sameRun = !lane.runId.isEmpty() && candidate->runId == lane.runId;
            const bool uuidFallback = lane.runId.isEmpty() && !lane.gpuUuid.isEmpty() &&
                candidate->deviceId.compare(lane.gpuUuid, Qt::CaseInsensitive) == 0;
            if (sameRun || uuidFallback) {
                latestGap = &*candidate;
                break;
            }
            if (!diamondLane && !latestGap) latestGap = &*candidate;
        }

        constexpr int cellColumns = 3;
        const int cellRows = 1;
        const int cellCount = cellColumns * cellRows;
        const qreal cellWidth = informationPanel.width() / cellColumns;
        const qreal cellHeight = informationPanel.height() / cellRows;
        for (int column = 1; !diamondLane && column < cellColumns; ++column) {
            painter.setPen(QPen(QColor(60, 144, 133, 65), 1));
            const qreal x = informationPanel.left() + cellWidth * column;
            painter.drawLine(QPointF(x, informationPanel.top() + 8),
                             QPointF(x, informationPanel.bottom() - 8));
        }
        if (diamondLane) {
            painter.setPen(QPen(QColor(60, 144, 133, 65), 1));
            painter.drawLine(QPointF(informationPanel.center().x(),
                                     informationPanel.top() + 8),
                             QPointF(informationPanel.center().x(),
                                     informationPanel.bottom() - 8));
        }
        const auto drawCell = [&painter, &informationPanel, cellWidth, cellHeight](
                                  int index, const QString& title,
                                  const QString& value, const QString& detail,
                                  const QColor& color) {
            const int column = index % 3;
            const int row = index / 3;
            const QRectF cell(informationPanel.left() + cellWidth * column + 10,
                              informationPanel.top() + cellHeight * row + 4,
                              cellWidth - 20, cellHeight - 8);
            const auto fitSingleLine = [](QFont font, const QString& text,
                                          qreal width, int minimumPointSize) {
                while (font.pointSize() > minimumPointSize &&
                       QFontMetrics(font).horizontalAdvance(text) > qFloor(width)) {
                    font.setPointSize(font.pointSize() - 1);
                }
                const int measuredWidth = QFontMetrics(font).horizontalAdvance(text);
                if (measuredWidth > qFloor(width)) {
                    font.setStretch(std::clamp(
                        qFloor(100.0 * width / measuredWidth), 1, 100));
                }
                return font;
            };
            painter.setFont(fitSingleLine(Font(7, QFont::DemiBold, true),
                                          title, cell.width(), 5));
            painter.setPen(Alpha(color, 175));
            painter.drawText(QRectF(cell.left(), cell.top(), cell.width(), 13),
                             Qt::AlignRight | Qt::AlignVCenter, title);
            painter.setFont(fitSingleLine(Font(10, QFont::DemiBold, true),
                                          value, cell.width(), 6));
            painter.setPen(QColor(QStringLiteral("#f2fffc")));
            painter.drawText(QRectF(cell.left(), cell.top() + 14, cell.width(), 19),
                             Qt::AlignLeft | Qt::AlignVCenter, value);
            painter.setFont(fitSingleLine(Font(7, QFont::Normal, true),
                                          detail, cell.width(), 5));
            painter.setPen(Alpha(color, 190));
            painter.drawText(QRectF(cell.left(), cell.top() + 36, cell.width(), 13),
                             Qt::AlignLeft | Qt::AlignVCenter, detail);
        };

        if (diamondLane) {
            const auto rawInteger = [&lane](const char* key) -> qint64 {
                const QJsonValue value = lane.raw.value(QString::fromLatin1(key));
                return value.isDouble() && value.toDouble() >= 0.0
                    ? static_cast<qint64>(value.toDouble()) : -1;
            };
            const auto rawDouble = [&lane](const char* key) -> std::optional<double> {
                const QJsonValue value = lane.raw.value(QString::fromLatin1(key));
                if (!value.isDouble() || !std::isfinite(value.toDouble()) ||
                    value.toDouble() < 0.0) return std::nullopt;
                return value.toDouble();
            };
            const QLocale metricLocale(QLocale::English);
            const qint64 rows = rawInteger("diamond_cumulative_rows");
            const qint64 bandRows = rawInteger("diamond_band_rows");
            const qint64 remaining = rawInteger("diamond_geometry_remaining");
            const qint64 capacity = rawInteger("diamond_geometry_capacity");
            const qint64 band = rawInteger("diamond_band_ordinal");
            const qint64 bandsClosed = rawInteger("diamond_bands_closed");
            const qint64 bandCandidates = rawInteger("diamond_band_candidates");
            const qint64 bandExact = rawInteger("diamond_band_exact");
            const qint64 exactTotal = rawInteger("diamond_exact_total");
            const qint64 targetMerit = rawInteger("diamond_target_merit");
            bool candidatesOk = false;
            const qulonglong candidates = lane.cumulativeGapCandidates.toULongLong(
                &candidatesOk);
            const qulonglong exact = exactTotal >= 0
                ? static_cast<qulonglong>(exactTotal) : 0;
            const QString profile = lane.raw.value(
                QStringLiteral("diamond_profile_id")).toString();
            const QString geometryValue = QStringLiteral("S%1 · %2b · M%3")
                .arg(lane.computeShift.value_or(0))
                .arg(lane.numberBits.value_or(0))
                .arg(targetMerit >= 0 ? QString::number(targetMerit)
                                      : QStringLiteral("—"));
            const QString geometryDetail = QStringLiteral("%1 · BAND %2")
                .arg(profile.isEmpty() ? QStringLiteral("CRST PROFILE") : profile,
                     band >= 0 ? QString::number(band) : QStringLiteral("—"));
            const qint64 consumed = bandRows >= 0 ? bandRows
                : (capacity > 0 && remaining >= 0
                    ? std::max<qint64>(0, capacity - remaining) : -1);
            const double completion = capacity > 0 && consumed >= 0
                ? 100.0 * static_cast<double>(consumed) / static_cast<double>(capacity)
                : 0.0;
            const std::optional<double> rowRate = FrontierDisplayedRate(
                lane.e2eWindowPositionsPerSecond, lane.e2ePositionsPerSecond);
            const auto duration = [](double seconds) {
                if (!std::isfinite(seconds) || seconds < 0.0) return QStringLiteral("—");
                if (seconds < 60.0) return QStringLiteral("%1s").arg(seconds, 0, 'f', 0);
                if (seconds < 3600.0) return QStringLiteral("%1m %2s")
                    .arg(static_cast<int>(seconds) / 60)
                    .arg(static_cast<int>(seconds) % 60);
                if (seconds < 86400.0) return QStringLiteral("%1h %2m")
                    .arg(static_cast<int>(seconds) / 3600)
                    .arg((static_cast<int>(seconds) / 60) % 60);
                return QStringLiteral("%1d %2h")
                    .arg(static_cast<int>(seconds) / 86400)
                    .arg((static_cast<int>(seconds) / 3600) % 24);
            };
            const QString eta = remaining >= 0 && rowRate && *rowRate > 0.0
                ? duration(static_cast<double>(remaining) / *rowRate)
                : QStringLiteral("—");
            const QString latestValue = latestGap
                ? QStringLiteral("Δ%1 · M%2")
                      .arg(latestGap->gap, 0, 'f', 0)
                      .arg(latestGap->merit, 0, 'f', 6)
                : QStringLiteral("AWAITING EXACT GAP");
            const auto preciseDecimal = [](const std::optional<double>& value) {
                if (!value || !std::isfinite(*value) || *value < 0.0)
                    return QStringLiteral("—");
                if (*value == 0.0) return QStringLiteral("0.0000");
                const int decimals = std::clamp(
                    static_cast<int>(std::ceil(-std::log10(*value))) + 3, 4, 16);
                return QString::number(*value, 'f', decimals);
            };
            const auto ratioText = [](qint64 numerator, qint64 denominator) {
                return numerator >= 0 && denominator > 0
                    ? QString::number(static_cast<double>(numerator) /
                                          static_cast<double>(denominator), 'f', 6)
                    : QStringLiteral("—");
            };
            const QRectF leftPanel(informationPanel.left() + 12,
                                   informationPanel.top() + 5,
                                   informationPanel.width() / 2.0 - 22,
                                   informationPanel.height() - 10);
            const QRectF rightPanel(informationPanel.center().x() + 10,
                                    informationPanel.top() + 5,
                                    informationPanel.width() / 2.0 - 22,
                                    informationPanel.height() - 10);
            const auto drawDashboard = [&painter](
                const QRectF& area, const QString& heading,
                const QVector<QPair<QString, QString>>& metrics, const QColor& color) {
                painter.setFont(Font(8, QFont::DemiBold, true));
                painter.setPen(color);
                painter.drawText(QRectF(area.left(), area.top(), area.width(), 15),
                                 Qt::AlignLeft | Qt::AlignVCenter, heading);
                const qreal rowHeight = (area.height() - 19.0) /
                    std::max<qsizetype>(1, metrics.size());
                for (qsizetype row = 0; row < metrics.size(); ++row) {
                    const qreal y = area.top() + 19.0 + row * rowHeight;
                    painter.setPen(QPen(QColor(48, 112, 111, 40), 1));
                    if (row) painter.drawLine(QPointF(area.left(), y),
                                              QPointF(area.right(), y));
                    painter.setFont(Font(7, QFont::Normal, true));
                    painter.setPen(Alpha(color, 170));
                    painter.drawText(QRectF(area.left(), y, area.width() * .47,
                                            rowHeight),
                                     Qt::AlignLeft | Qt::AlignVCenter,
                                     metrics[row].first);
                    QFont valueFont = Font(8, QFont::DemiBold, true);
                    painter.setFont(valueFont);
                    const qreal valueWidth = area.width() * .51;
                    while (valueFont.pointSize() > 6 &&
                           painter.fontMetrics().horizontalAdvance(metrics[row].second) >
                               valueWidth) {
                        valueFont.setPointSize(valueFont.pointSize() - 1);
                        painter.setFont(valueFont);
                    }
                    painter.setPen(QColor(QStringLiteral("#f2fffc")));
                    painter.drawText(QRectF(area.right() - valueWidth, y, valueWidth,
                                            rowHeight),
                                     Qt::AlignRight | Qt::AlignVCenter,
                                     metrics[row].second);
                }
            };
            const QString verified = consumed >= 0 && capacity > 0
                ? QStringLiteral("%1 / %2 (%3%)")
                      .arg(metricLocale.toString(consumed), metricLocale.toString(capacity))
                      .arg(completion, 0, 'f', 2)
                : QStringLiteral("AWAITING BAND");
            const QString remainingValue = remaining >= 0
                ? QStringLiteral("%1 · ETA %2")
                      .arg(metricLocale.toString(remaining), eta)
                : QStringLiteral("—");
            const QString bandYield = QStringLiteral("%1 / %2 · %3")
                .arg(bandCandidates >= 0 ? metricLocale.toString(bandCandidates)
                                         : QStringLiteral("—"),
                     bandExact >= 0 ? metricLocale.toString(bandExact)
                                    : QStringLiteral("—"),
                     ratioText(bandExact, bandCandidates));
            const QString liveRatios = QStringLiteral("λ %1 · Qm %2")
                .arg(preciseDecimal(rawDouble("diamond_geometry_lambda")),
                     preciseDecimal(rawDouble("diamond_qm_band_live")));
            const auto expectedMean = rawDouble("diamond_expected_exact_mean");
            const auto expectedLow = rawDouble("diamond_expected_exact_low95");
            const auto expectedHigh = rawDouble("diamond_expected_exact_high95");
            const QString expectedExact = expectedMean && expectedLow && expectedHigh
                ? QStringLiteral("%1 · 95% %2–%3")
                      .arg(*expectedMean, 0, 'f', 2)
                      .arg(*expectedLow, 0, 'f', 2)
                      .arg(*expectedHigh, 0, 'f', 2)
                : QStringLiteral("—");
            const auto elapsed = rawDouble("diamond_elapsed_seconds");
            const QString secondsPerExact = elapsed && exact > 0
                ? duration(*elapsed / static_cast<double>(exact))
                : QStringLiteral("—");
            bool bestMeritOk = false;
            const double bestMerit = lane.bestMerit.toDouble(&bestMeritOk);
            const QString bestOrLatest = !lane.bestGap.isEmpty() && bestMeritOk &&
                    std::isfinite(bestMerit)
                ? QStringLiteral("BEST Δ%1 · M%2")
                      .arg(lane.bestGap, QString::number(bestMerit, 'f', 6))
                : latestValue;
            const QVector<QPair<QString, QString>> liveMetrics{
                {QStringLiteral("GEOMETRY / BAND"), geometryValue +
                    QStringLiteral(" · B%1").arg(band >= 0 ? QString::number(band)
                                                           : QStringLiteral("—"))},
                {QStringLiteral("ROWS VERIFIED"), verified},
                {QStringLiteral("INSTANT CRST ROWS/s"), rate(rowRate)},
                {QStringLiteral("ROWS REMAINING"), remainingValue},
                {QStringLiteral("CAND / EXACT / RATIO"), bandYield},
                {QStringLiteral("λ / Qm LIVE (PROVISIONAL)"), liveRatios},
                {QStringLiteral("EXPECTED EXACTS / BAND (MODEL)"), expectedExact}};
            const QVector<QPair<QString, QString>> historyMetrics{
                {QStringLiteral("BANDS CLOSED"), bandsClosed >= 0
                    ? metricLocale.toString(bandsClosed) : QStringLiteral("—")},
                {QStringLiteral("CUMULATIVE ROWS"), rows >= 0
                    ? metricLocale.toString(rows) : QStringLiteral("—")},
                {QStringLiteral("CUMULATIVE CAND / EXACT"), QStringLiteral("%1 / %2")
                    .arg(candidatesOk ? metricLocale.toString(candidates)
                                      : QStringLiteral("—"),
                         metricLocale.toString(exact))},
                {QStringLiteral("Qm CUMULATIVE"), preciseDecimal(rawDouble("diamond_qm_cumulative"))},
                {QStringLiteral("AVERAGE TIME / EXACT"), secondsPerExact},
                {QStringLiteral("BEST / LATEST EXACT"), bestOrLatest}};
            drawDashboard(leftPanel, QStringLiteral("LIVE · CURRENT BAND"), liveMetrics,
                          QColor(QStringLiteral("#46c8ee")));
            drawDashboard(rightPanel, QStringLiteral("HISTORY · CUMULATIVE"), historyMetrics,
                          QColor(QStringLiteral("#75ff9f")));
            painter.restore();
            return;
        }

        QString workerName;
        if (!lane.gpuUuid.trimmed().isEmpty()) {
            for (const FrontierResourceDevice& device : m_resourceTelemetry.devices) {
                if (device.deviceId.compare(lane.gpuUuid, Qt::CaseInsensitive) == 0 &&
                    !device.name.trimmed().isEmpty()) {
                    workerName = device.name.trimmed();
                    break;
                }
            }
        }
        if (workerName.isEmpty()) workerName = lane.gpuName.trimmed();
        if (workerName.isEmpty()) workerName = lane.engineId;

        int laneExact = 0;
        qint64 laneWindowStartMs = m_uiSessionStartedUtcMs;
        const auto laneStarted = m_legacyRunStartedUtcMs.constFind(lane.runId);
        if (laneStarted != m_legacyRunStartedUtcMs.cend()) {
            laneWindowStartMs = std::max(laneWindowStartMs, *laneStarted);
        }
        for (const CandidatePoint& point : m_candidates) {
            if (!candidateNetworkEligible(point) || !candidateExact(point) ||
                !point.observedUtc.isValid() ||
                point.observedUtc.toMSecsSinceEpoch() < laneWindowStartMs) {
                continue;
            }
            const bool sameRun = !lane.runId.isEmpty() && point.runId == lane.runId;
            const bool uuidFallback = lane.runId.isEmpty() && !lane.gpuUuid.isEmpty() &&
                point.deviceId.compare(lane.gpuUuid, Qt::CaseInsensitive) == 0;
            if (sameRun || uuidFallback) ++laneExact;
        }
        const double laneElapsedSeconds = std::max(
            0.001, (QDateTime::currentMSecsSinceEpoch() - laneWindowStartMs) / 1000.0);
        const double laneGapsPerHour =
            static_cast<double>(laneExact) * 3600.0 / laneElapsedSeconds;
        const QString laneGapRate = QStringLiteral("%1 gaps/h")
            .arg(qRound64(laneGapsPerHour));
        const QString workerDetail = QStringLiteral("%1/%2 ACTIVE · SHIFT %3")
            .arg(activeCount).arg(lanes.size()).arg(lane.computeShift.value_or(512));
        const QString searchValue = QStringLiteral("%1 PRP/s")
            .arg(rate(lane.powmPerSecond));
        QString searchDetail = QStringLiteral("%1 PAIRS/s · %2")
            .arg(rate(lane.gapPairsTestedPerSecond), laneGapRate);
        if (!lane.bestStatus.isEmpty()) searchDetail += QStringLiteral(" · %1").arg(lane.bestStatus);
        const QString gapValue = latestGap
            ? QStringLiteral("Δ %1 · M%2")
                  .arg(latestGap->gap, 0, 'f', 0)
                  .arg(latestGap->merit, 0, 'f', 6)
            : QStringLiteral("SCANNING…");
        const QString gapDetail = latestGap && latestGap->observedUtc.isValid()
            ? QStringLiteral("EXACT · %1")
                  .arg(latestGap->observedUtc.toLocalTime().toString(QStringLiteral("dd/MM HH:mm:ss")))
            : QStringLiteral("NO EXACT GAP IN THIS VIEW YET");
        const QColor latestGapColor = latestGap ? candidateDeviceColor(*latestGap) : quiet;
        drawCell(0, QStringLiteral("ACTIVE WORKER"), workerName,
                 workerDetail, laneColor);
        drawCell(1, QStringLiteral("LIVE SEARCH"), searchValue,
                 searchDetail, laneColor);
        drawCell(2, QStringLiteral("LATEST EXACT GAP"), gapValue,
                 gapDetail, latestGapColor);

        painter.restore();
    }

    void drawLogRuler(QPainter& painter,
                      qreal left,
                      qreal right,
                      qreal y)
    {
        const QColor cyan(QStringLiteral("#46c8ee"));
        const QColor text(QStringLiteral("#dbeceb"));
        const QVector<const FrontierTelemetrySnapshot*> lanes = minerLanes();
        const FrontierTelemetrySnapshot* liveLane = nullptr;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            if (minerLaneLive(*lane)) {
                liveLane = lane;
                break;
            }
        }

        std::optional<int> liveBits;
        std::optional<int> liveShift;
        if (liveLane) {
            liveBits = liveLane->numberBits;
            liveShift = liveLane->computeShift;
        }

        if (m_legacyR4Mode) {
            const QColor mint(QStringLiteral("#69efc5"));
            const QRectF area(left + 2, y + 1, right - left - 4, 36);
            painter.setPen(QPen(QColor(48, 110, 120, 170), 1));
            painter.setBrush(QColor(3, 24, 31, 235));
            painter.drawRoundedRect(area, 8, 8);
            constexpr int minimumShift = 14;
            constexpr int maximumShift = 1024;
            const auto shiftX = [area](int shift) {
                const double ratio = (std::log2(static_cast<double>(shift)) - std::log2(14.0)) /
                    (std::log2(1024.0) - std::log2(14.0));
                return area.left() + 12.0 + std::clamp(ratio, 0.0, 1.0) *
                    (area.width() - 24.0);
            };
            const std::array<int, 8> ticks{14, 32, 64, 128, 256, 512, 768, 1024};
            for (const int shift : ticks) {
                const qreal x = shiftX(shift);
                painter.setPen(QPen(QColor(80, 141, 149, 145), 1));
                painter.drawLine(QPointF(x, area.top() + 13), QPointF(x, area.bottom() - 4));
                painter.setFont(Font(7, QFont::DemiBold, true));
                painter.setPen(QColor(QStringLiteral("#8bb8c5")));
                painter.drawText(QRectF(x - 24, area.top() + 1, 48, 11),
                                 Qt::AlignCenter, QString::number(shift));
            }
            QHash<int, int> activeShiftCounts;
            QHash<int, QStringList> activeShiftResources;
            QHash<int, QVector<QColor>> activeShiftColors;
            for (const FrontierTelemetrySnapshot* lane : lanes) {
                if (!lane || !minerLaneLive(*lane) || !lane->computeShift) continue;
                const int shift = std::clamp(*lane->computeShift, minimumShift, maximumShift);
                activeShiftCounts[shift] += 1;
                const bool cpu = lane->engineId.contains(QStringLiteral("cpu"),
                                                         Qt::CaseInsensitive);
                QString identity = cpu ? QStringLiteral("CPU") : QStringLiteral("GPU");
                if (!lane->gpuName.trimmed().isEmpty()) {
                    identity += QStringLiteral(" · %1").arg(lane->gpuName.trimmed());
                }
                if (!cpu && !lane->gpuUuid.isEmpty()) {
                    identity += QStringLiteral(" · UUID …%1").arg(lane->gpuUuid.right(8));
                }
                activeShiftResources[shift].append(identity);
                const QString stableIdentity = lane->gpuUuid.isEmpty()
                    ? lane->runId : lane->gpuUuid;
                activeShiftColors[shift].append(deviceIdentityColor(
                    stableIdentity, cpu ? QStringLiteral("CPU") : QStringLiteral("GPU")));
            }
            struct ShiftMarker {
                int shift{};
                int resources{};
                qreal x{};
                QStringList identities;
                QVector<QColor> colors;
            };
            QVector<ShiftMarker> markers;
            for (auto iterator = activeShiftCounts.cbegin(); iterator != activeShiftCounts.cend(); ++iterator) {
                markers.append({iterator.key(), iterator.value(), shiftX(iterator.key()),
                                activeShiftResources.value(iterator.key()),
                                activeShiftColors.value(iterator.key())});
            }
            std::sort(markers.begin(), markers.end(), [](const ShiftMarker& a, const ShiftMarker& b) {
                return a.x < b.x;
            });
            // Preserve an exact hairline for every active shift.  Labels are
            // then collision-clustered in screen space, so dozens of devices
            // cannot overwrite one another or become invisible.
            for (const ShiftMarker& marker : markers) {
                const int colorCount = std::max(1, static_cast<int>(marker.colors.size()));
                const qreal totalWidth = std::min<qreal>(8.0, colorCount * 1.8);
                for (int colorIndex = 0; colorIndex < colorCount; ++colorIndex) {
                    const QColor color = marker.colors.isEmpty()
                        ? mint : marker.colors.at(colorIndex);
                    const qreal offset = colorCount == 1 ? 0.0
                        : -totalWidth / 2.0 + (colorIndex + 0.5) * totalWidth / colorCount;
                    painter.setPen(QPen(Alpha(color, 220), 1.5));
                    painter.drawLine(QPointF(marker.x + offset, area.top() + 12),
                                     QPointF(marker.x + offset, area.bottom() - 1));
                }
            }
            struct MarkerCluster {
                QVector<ShiftMarker> members;
                qreal center{};
                int resources{};
            };
            QVector<MarkerCluster> clusters;
            for (const ShiftMarker& marker : markers) {
                if (clusters.isEmpty() || marker.x - clusters.back().center > 46.0) {
                    clusters.append({{marker}, marker.x, marker.resources});
                } else {
                    MarkerCluster& cluster = clusters.back();
                    const int previousResources = cluster.resources;
                    cluster.resources += marker.resources;
                    cluster.center = (cluster.center * previousResources + marker.x * marker.resources) /
                        std::max(1, cluster.resources);
                    cluster.members.append(marker);
                }
            }
            for (const MarkerCluster& cluster : clusters) {
                const qreal halfWidth = std::min<qreal>(31.0,
                    11.0 + std::log2(cluster.resources + 1.0) * 4.0);
                const QRectF active(cluster.center - halfWidth, area.top() + 13,
                                    halfWidth * 2.0, area.height() - 15);
                QVector<QColor> clusterColors;
                for (const ShiftMarker& member : cluster.members) {
                    clusterColors += member.colors;
                }
                if (clusterColors.isEmpty()) clusterColors.append(mint);
                QLinearGradient identityGradient(active.topLeft(), active.topRight());
                for (int colorIndex = 0; colorIndex < clusterColors.size(); ++colorIndex) {
                    const qreal position = clusterColors.size() == 1 ? 0.0
                        : colorIndex / static_cast<qreal>(clusterColors.size() - 1);
                    identityGradient.setColorAt(position, Alpha(clusterColors.at(colorIndex), 180));
                }
                painter.setBrush(identityGradient);
                painter.setPen(QPen(clusterColors.constFirst(), 2));
                painter.drawRoundedRect(active, 6, 6);
                painter.setFont(Font(7, QFont::DemiBold, true));
                painter.setPen(QColor(QStringLiteral("#ffffff")));
                const QString label = cluster.members.size() == 1
                    ? (cluster.resources > 1
                           ? QStringLiteral("%1×%2").arg(cluster.resources).arg(cluster.members.first().shift)
                           : QString::number(cluster.members.first().shift))
                    : QStringLiteral("%1 DEV").arg(cluster.resources);
                painter.drawText(active, Qt::AlignCenter, label);
                QStringList exactShifts;
                QStringList identities;
                for (const ShiftMarker& member : cluster.members) {
                    exactShifts.append(member.resources > 1
                        ? QStringLiteral("%1×%2").arg(member.resources).arg(member.shift)
                        : QString::number(member.shift));
                    for (const QString& identity : member.identities) {
                        identities.append(QStringLiteral("SHIFT %1 · %2")
                                              .arg(member.shift).arg(identity));
                    }
                }
                m_uiTooltipHits.append({active,
                    QStringLiteral("%1 ACTIVE RESOURCES · EXACT SHIFTS %2\n%3")
                        .arg(cluster.resources)
                        .arg(exactShifts.join(QStringLiteral(", ")),
                             identities.join(QLatin1Char('\n')))});
            }
            m_uiTooltipHits.append({area,
                QStringLiteral("Gapcoin 0.16.3 consensus shift domain: 14 through 1024; logarithmic display")});
            return;
        }

        painter.setFont(Font(10, QFont::DemiBold, true));
        painter.setPen(cyan);
        painter.drawText(QRectF(left, y - 29, 300, 18),
                         Qt::AlignLeft | Qt::AlignVCenter,
                         QStringLiteral("SEARCH SHIFT RANGES / NUMBER SIZE"));
        if (liveLane && FrontierHasExactLiveGeometry(liveBits, liveShift)) {
            QStringList emitted;
            if (liveBits) emitted.append(QStringLiteral("%1 BITS").arg(*liveBits));
            if (liveShift) emitted.append(QStringLiteral("SHIFT %1").arg(*liveShift));
            const bool benchmarkGeometry = liveLane->sourceMode == QLatin1String("benchmark");
            const QString geometryState = QStringLiteral("%1 · %2")
                .arg(benchmarkGeometry ? QStringLiteral("BENCHMARK") : QStringLiteral("LIVE"))
                .arg(emitted.join(QStringLiteral(" · ")));
            const QRectF stateRect(right - 360, y - 29, 360, 18);
            painter.setBrush(QColor(3, 25, 31, 235));
            painter.setPen(QPen(Alpha(cyan, 135), 1));
            painter.drawRoundedRect(stateRect, 8, 8);
            painter.setFont(Font(8, QFont::DemiBold, true));
            painter.setPen(text);
            painter.drawText(stateRect.adjusted(8, 0, -8, 0), Qt::AlignCenter, geometryState);
            m_uiTooltipHits.append({stateRect,
                benchmarkGeometry
                    ? QStringLiteral("number_bits and compute_shift carried by the active benchmark adapter; not scientific live-miner telemetry")
                    : QStringLiteral("Exact number_bits/bit_length and compute_shift emitted by the active miner")});
        }

        painter.setPen(QPen(QColor(48, 110, 120, 125), 1));
        painter.drawLine(QPointF(left, y), QPointF(right, y));
        const std::array<QColor, 5> bandColors{
            QColor(QStringLiteral("#69efc5")), QColor(QStringLiteral("#46c8ee")),
            QColor(QStringLiteral("#b58cff")), QColor(QStringLiteral("#ffd166")),
            QColor(QStringLiteral("#ff8f70"))};
        const qreal legendWidth = (right - left) / static_cast<qreal>(FrontierShiftBands.size());
        for (std::size_t index = 0; index < FrontierShiftBands.size(); ++index) {
            const FrontierShiftBand& band = FrontierShiftBands.at(index);
            const QColor& bandColor = bandColors.at(index);
            const bool liveActive = liveShift && *liveShift >= band.from &&
                *liveShift <= band.to;
            const QRectF area(left + index * legendWidth + 2, y + 8,
                              legendWidth - 4, 21);
            painter.setPen(QPen(Alpha(bandColor, liveActive ? 255 : 110),
                                liveActive ? 2.3 : 1));
            painter.setBrush(Alpha(bandColor, liveActive ? 125 : 22));
            painter.drawRoundedRect(area, 7, 7);
            painter.setFont(Font(8, QFont::DemiBold, true));
            painter.setPen(liveActive ? QColor(QStringLiteral("#ffffff")) : bandColor);
            const bool benchmarkActive = liveActive && liveLane &&
                liveLane->sourceMode == QLatin1String("benchmark");
            const QString suffix = liveActive
                ? (benchmarkActive ? QStringLiteral(" · BENCH") : QStringLiteral(" · LIVE"))
                : QString{};
            const QString label = QString::fromLatin1(band.label);
            painter.drawText(area, Qt::AlignCenter, label + suffix);
            const QString tooltip = liveActive
                ? (benchmarkActive
                       ? QStringLiteral("Benchmark adapter carried compute_shift %1 inside informational range %2; number bits: %3")
                       : QStringLiteral("Active miner emitted compute_shift %1 inside informational range %2; exact number bits: %3"))
                      .arg(*liveShift)
                      .arg(label)
                      .arg(liveBits ? QString::number(*liveBits) : QStringLiteral("unavailable"))
                : QStringLiteral("%1 is an informational/filter range, not an engine restriction")
                      .arg(label);
            m_uiTooltipHits.append({area, tooltip});
        }
    }

    void drawPrimeGapInterval(QPainter& painter,
                              qreal left,
                              qreal right,
                              qreal y,
                              const FrontierPrimeGapVisualState& visual,
                              FrontierPrimeGapSignalKind kind,
                              const CandidatePoint* event)
    {
        painter.save();
        const QColor idle(QStringLiteral("#5b8785"));
        const QColor candidate(QStringLiteral("#ffad4a"));
        const QColor exact(QStringLiteral("#75ff9f"));
        const qreal start = left + 35;
        const qreal finish = right - 35;
        const qreal midpoint = (start + finish) / 2.0;
        const QColor bracketColor = visual.exactLocked ? exact : idle;
        painter.setPen(QPen(Alpha(bracketColor,
                                  qRound(75.0 * visual.boundaryIntensity)), 1.2,
                                  Qt::DotLine, Qt::RoundCap));
        painter.drawLine(QPointF(start, y), QPointF(finish, y));
        painter.setPen(QPen(Alpha(bracketColor,
                                  qRound(115.0 * visual.boundaryIntensity)), 1.2));
        painter.drawLine(QPointF(start, y - 6), QPointF(start, y + 4));
        painter.drawLine(QPointF(finish, y - 6), QPointF(finish, y + 4));
        if (!m_legacyR4Mode) {
            painter.setFont(Font(7, QFont::DemiBold, true));
            painter.setPen(Alpha(bracketColor, qRound(155.0 * visual.boundaryIntensity)));
            painter.drawText(QRectF(midpoint - 72, y - 30, 144, 14),
                             Qt::AlignCenter, QStringLiteral("Δ = q − p"));
        }

        if (visual.transferVisible) {
            const qreal head = start + (finish - start) * visual.transferProgress;
            painter.setPen(QPen(Alpha(candidate, 42), 8, Qt::SolidLine, Qt::RoundCap));
            painter.drawLine(QPointF(start, y), QPointF(head, y));
            painter.setPen(QPen(Alpha(candidate, 235), 2.2, Qt::SolidLine, Qt::RoundCap));
            painter.drawLine(QPointF(start, y), QPointF(head, y));
            painter.setPen(Qt::NoPen);
            painter.setBrush(candidate);
            painter.drawEllipse(QPointF(head, y), 3.2, 3.2);
        }

        QString label = QStringLiteral("SEARCHING THE VOID BETWEEN p AND q");
        QColor labelColor = idle;
        if (visual.exactLocked && event) {
            label = QStringLiteral("EXACT Δ %1 · MERIT %2")
                        .arg(QString::number(event->gap, 'f', 0),
                             QString::number(event->merit, 'f', 6));
            labelColor = exact;
        } else if (visual.transferVisible && event) {
            label = QStringLiteral("CANDIDATE Δ %1 · MERIT %2")
                        .arg(QString::number(event->gap, 'f', 0),
                             QString::number(event->merit, 'f', 6));
            labelColor = candidate;
        } else if (kind == FrontierPrimeGapSignalKind::Rejected && visual.rejectedFade) {
            // Rejection deliberately emits no result label: the interval only
            // fades, then returns to its static idle state.
            label.clear();
        }
        if (!label.isEmpty()) {
            const QRectF badge(midpoint - 126, y - 9, 252, 18);
            painter.setBrush(QColor(2, 14, 21, 238));
            painter.setPen(QPen(Alpha(labelColor, 150), 1));
            painter.drawRoundedRect(badge, 8, 8);
            painter.setFont(Font(8, QFont::DemiBold, true));
            painter.setPen(Alpha(labelColor, 225));
            painter.drawText(badge, Qt::AlignCenter, label);
        }
        painter.restore();
    }

    void drawBoundary(QPainter& painter,
                      const QPointF& point,
                      const QColor& color,
                      const QString& symbol,
                      const QString& label,
                      qreal intensity,
                      bool locked)
    {
        painter.save();
        intensity = std::clamp(intensity, 0.0, 1.0);
        painter.setPen(QPen(Alpha(color, qRound(35 * intensity)), 15));
        painter.setBrush(Qt::NoBrush);
        painter.drawEllipse(point, 31, 31);
        painter.setPen(QPen(Alpha(color, qRound(120 * intensity)), 2));
        painter.drawEllipse(point, 25, 25);
        const QVector<int> wheelResidues{1, 7, 11, 13, 17, 19, 23, 29};
        painter.setPen(QPen(Alpha(color, qRound(85 * intensity)), 1.2,
                            Qt::SolidLine, Qt::RoundCap));
        for (int residue : wheelResidues) {
            const double angle = (-90.0 + residue * 12.0) *
                3.14159265358979323846 / 180.0;
            const QPointF direction(std::cos(angle), std::sin(angle));
            painter.drawLine(point + direction * 31.0, point + direction * 34.0);
        }
        painter.setPen(QPen(Alpha(color, qRound(255 * intensity)), locked ? 2.8 : 2));
        painter.setBrush(QColor(4, 23, 27, 245));
        painter.drawEllipse(point, 14, 14);
        if (locked) {
            painter.setBrush(Qt::NoBrush);
            painter.setPen(QPen(color, 2, Qt::SolidLine, Qt::SquareCap));
            constexpr qreal inner = 21;
            constexpr qreal outer = 29;
            painter.drawLine(QPointF(point.x() - outer, point.y() - inner),
                             QPointF(point.x() - outer, point.y() - outer));
            painter.drawLine(QPointF(point.x() - outer, point.y() - outer),
                             QPointF(point.x() - inner, point.y() - outer));
            painter.drawLine(QPointF(point.x() + inner, point.y() - outer),
                             QPointF(point.x() + outer, point.y() - outer));
            painter.drawLine(QPointF(point.x() + outer, point.y() - outer),
                             QPointF(point.x() + outer, point.y() - inner));
        }
        painter.setFont(Font(17, QFont::DemiBold, true));
        painter.setPen(Alpha(color, qRound(255 * intensity)));
        painter.drawText(QRectF(point.x() - 14, point.y() - 14, 28, 28), Qt::AlignCenter, symbol);
        painter.setFont(Font(9, QFont::DemiBold));
        painter.drawText(QRectF(point.x() - 90, point.y() + 37, 180, 14), Qt::AlignCenter, label);
        painter.restore();
    }

    void drawRail(QPainter& painter,
                  qreal left,
                  qreal right,
                  qreal y,
                  const QColor& color,
                  const QString& name,
                  const QString& state,
                  bool active,
                  qreal phase,
                  bool annotationBelow)
    {
        painter.save();
        painter.setPen(QPen(Alpha(color, active ? 160 : 72), 2));
        painter.drawLine(QPointF(left + 35, y), QPointF(right - 35, y));
        painter.setPen(QPen(Alpha(color, 95), 1));
        for (int i = 1; i < 24; ++i) {
            const qreal x = left + 35 + i * ((right - left - 70) / 24.0);
            painter.drawLine(QPointF(x, y - 4), QPointF(x, y + 4));
        }
        if (active) {
            const qreal x = left + 35 + phase * (right - left - 70);
            painter.setPen(QPen(Alpha(color, 38), 13));
            painter.drawEllipse(QPointF(x, y), 4, 4);
            painter.setPen(Qt::NoPen);
            painter.setBrush(color);
            painter.drawEllipse(QPointF(x, y), 4, 4);
        } else {
            painter.setPen(QPen(Alpha(color, 125), 2));
            painter.drawLine(QPointF(left + 45, y - 6), QPointF(left + 57, y + 6));
            painter.drawLine(QPointF(left + 57, y - 6), QPointF(left + 45, y + 6));
        }
        const qreal annotationLeft = left + (m_legacyR4Mode && height()<900 ? 64 : 210);
        const qreal annotationRight = right - (m_legacyR4Mode && height()<900 ? 64 : 210);
        const qreal annotationY = m_legacyR4Mode && height()<900 ? y+6 : (annotationBelow ? y + 6 : y - 30);
        painter.setFont(Font(9, QFont::DemiBold));
        painter.setPen(color);
        painter.drawText(QRectF(annotationLeft, annotationY, 155, 15),
                         Qt::AlignLeft | Qt::AlignVCenter, name);
        painter.setFont(Font(8, QFont::Normal, true));
        painter.setPen(Alpha(color, 165));
        painter.drawText(QRectF(annotationLeft + 165,
                                annotationY,
                                annotationRight - annotationLeft - 165,
                                15),
                         Qt::AlignRight | Qt::AlignVCenter,
                         state);
        painter.restore();
    }

    void drawProducerRail(
        QPainter& painter,
        qreal left,
        qreal right,
        qreal y,
        const QVector<const FrontierTelemetrySnapshot*>& lanes,
        const QString& state)
    {
        const QColor mint(QStringLiteral("#69efc5"));
        const qint64 nowMs = QDateTime::currentMSecsSinceEpoch();
        const qint64 elapsedMs = m_lastProducerAnimationMs > 0
            ? std::clamp<qint64>(nowMs - m_lastProducerAnimationMs, 0, 100)
            : 0;
        m_lastProducerAnimationMs = nowMs;

        struct ProducerDot {
            const FrontierTelemetrySnapshot* lane{};
            QString id;
            QColor color;
            std::optional<double> rate;
        };
        QVector<ProducerDot> dots;
        double maxRate = 0.0;
        bool benchmarkOnly = true;
        for (const FrontierTelemetrySnapshot* lane : lanes) {
            if (!minerLaneLive(*lane)) continue;
            const bool benchmark = lane->sourceMode == QLatin1String("benchmark");
            benchmarkOnly = benchmarkOnly && benchmark;
            const std::optional<double> rate = benchmark
                ? FrontierFirstPositiveProducerRate({lane->gapPairsTestedPerSecond})
                : (m_legacyR4Mode
                       ? FrontierFirstPositiveProducerRate(
                             {lane->gapPairsWindowPerSecond,
                              lane->gapPairsTestedPerSecond,
                              lane->powmPerSecond})
                       : FrontierFirstPositiveProducerRate(
                             {lane->e2eWindowPositionsPerSecond}));
            if (rate && std::isfinite(*rate) && *rate > 0.0) maxRate = std::max(maxRate, *rate);
            const bool cpu = lane->engineId.contains(QStringLiteral("cpu"),
                                                     Qt::CaseInsensitive);
            const QString identity = lane->gpuUuid.isEmpty() ? lane->runId : lane->gpuUuid;
            dots.append({lane,
                         identity,
                         deviceIdentityColor(identity,
                             cpu ? QStringLiteral("CPU") : QStringLiteral("GPU")),
                         rate && std::isfinite(*rate) && *rate > 0.0 ? rate : std::nullopt});
        }

        painter.save();
        painter.setPen(QPen(Alpha(mint, dots.isEmpty() ? 72 : 160), 2));
        painter.drawLine(QPointF(left + 35, y), QPointF(right - 35, y));
        painter.setPen(QPen(Alpha(mint, 95), 1));
        for (int i = 1; i < 24; ++i) {
            const qreal x = left + 35 + i * ((right - left - 70) / 24.0);
            painter.drawLine(QPointF(x, y - 4), QPointF(x, y + 4));
        }
        for (int index = 0; index < dots.size(); ++index) {
            const ProducerDot& dot = dots.at(index);
            if (!m_producerPhases.contains(dot.id)) {
                m_producerPhases.insert(dot.id, dots.size() > 1
                    ? static_cast<qreal>(index) / dots.size() : 0.0);
            }
            const double targetRatio = dot.rate
                ? FrontierProducerRelativeSpeed(*dot.rate, maxRate) : 0.0;
            const double previousRatio = m_producerRateRatios.value(dot.id, targetRatio);
            const double ratio = FrontierSmoothProducerRatio(previousRatio, targetRatio,
                                                              elapsedMs);
            m_producerRateRatios.insert(dot.id, ratio);
            qreal phase = m_producerPhases.value(dot.id);
            phase = FrontierAdvanceProducerPhase(phase, ratio, elapsedMs);
            m_producerPhases.insert(dot.id, phase);
            const qreal x = left + 35 + phase * (right - left - 70);
            const bool eventPulse = deviceHasFreshGapPulse(dot.id, nowMs);
            if (eventPulse) {
                painter.setBrush(Qt::NoBrush);
                painter.setPen(QPen(Alpha(dot.color, 80 + qRound(90 *
                    (0.5 + 0.5 * std::sin(m_phase * 18.84955592)))), 7));
                painter.drawEllipse(QPointF(x, y), 8, 8);
            }
            painter.setPen(QPen(QColor(2, 12, 20, 230), 1));
            painter.setBrush(dot.rate ? dot.color : Alpha(dot.color, 95));
            const bool secondary = dot.lane == &m_secondaryTelemetry;
            if (secondary) {
                QPolygonF diamond;
                diamond << QPointF(x, y - 5) << QPointF(x + 5, y)
                        << QPointF(x, y + 5) << QPointF(x - 5, y);
                painter.drawPolygon(diamond);
            } else {
                painter.drawEllipse(QPointF(x, y), 5, 5);
            }
            const bool benchmark = dot.lane->sourceMode == QLatin1String("benchmark");
            const QString rateText = dot.rate
                ? (benchmark
                       ? QStringLiteral("%1 K pair checks/s").arg(*dot.rate / 1.0e3, 0, 'f', 1)
                       : QStringLiteral("%1 M pos/s").arg(*dot.rate / 1.0e6, 0, 'f', 2))
                : QStringLiteral("AWAITING RATE");
            m_uiTooltipHits.append({QRectF(x - 11, y - 11, 22, 22),
                QStringLiteral("%1 · %2 · RELATIVE SPEED %3×")
                    .arg(dot.lane->gpuName.isEmpty() ? dot.id : dot.lane->gpuName,
                         rateText)
                    .arg(ratio, 0, 'f', 2)});
        }
        if (dots.isEmpty()) {
            painter.setPen(QPen(Alpha(mint, 125), 2));
            painter.drawLine(QPointF(left + 45, y - 6), QPointF(left + 57, y + 6));
            painter.drawLine(QPointF(left + 57, y - 6), QPointF(left + 45, y + 6));
        }
        const qreal annotationLeft = left + (m_legacyR4Mode && height()<900 ? 64 : 210);
        const qreal annotationRight = right - (m_legacyR4Mode && height()<900 ? 64 : 210);
        const QRectF annotationBand(annotationLeft - 8, y - (m_legacyR4Mode && height()<900 ? 9 : 27),
                                    annotationRight - annotationLeft + 16, 19);
        painter.setPen(QPen(Alpha(mint, 72), 1));
        painter.setBrush(QColor(1, 14, 21, 238));
        painter.drawRoundedRect(annotationBand, 7, 7);
        painter.setFont(Font(9, QFont::DemiBold));
        painter.setPen(mint);
        painter.drawText(QRectF(annotationLeft, y - (m_legacyR4Mode && height()<900 ? 7 : 25), 155, 15),
                         Qt::AlignLeft | Qt::AlignVCenter,
                          benchmarkOnly && !dots.isEmpty()
                              ? QStringLiteral("BENCHMARK RAIL")
                              : QStringLiteral("PRODUCER RAIL"));
        painter.setFont(Font(8, QFont::Normal, true));
        painter.setPen(Alpha(mint, 165));
        painter.drawText(QRectF(annotationLeft + 165, y - (m_legacyR4Mode && height()<900 ? 7 : 25),
                                annotationRight - annotationLeft - 165, 15),
                         Qt::AlignRight | Qt::AlignVCenter, state);
        painter.restore();
    }

    void drawVaultMaterial(QPainter& painter,
                           const QRectF& scene,
                           qreal left,
                           qreal right,
                           qreal top)
    {
        const QColor mint(QStringLiteral("#69efc5"));
        const bool helpOk = m_hasSnapshot && m_snapshot.help.ok;
        const bool mentionsVault = helpOk && m_snapshot.help.text.contains(QStringLiteral("vault"), Qt::CaseInsensitive);
        const qreal bottom = scene.bottom() - 17;
        painter.save();
        painter.setClipRect(QRectF(left, top, right - left, std::max(0.0, bottom - top)));
        painter.setPen(QPen(QColor(62, 143, 129, 65), 1));
        painter.setBrush(Qt::NoBrush);
        for (int row = 0; row < 4; ++row) {
            for (int column = 0; column < 56; ++column) {
                const qreal x = left + 22 + column * ((right - left - 44) / 55.0);
                const qreal y = top + 19 + row * 12;
                QPolygonF grain;
                grain << QPointF(x, y - 2.2) << QPointF(x + 2.2, y) << QPointF(x, y + 2.2)
                      << QPointF(x - 2.2, y);
                painter.drawPolygon(grain);
            }
        }
        painter.setClipping(false);
        painter.setFont(Font(8, QFont::DemiBold));
        painter.setPen(Alpha(mint, 160));
        const bool telemetryLive = m_hasTelemetry && m_telemetry.authoritative && !m_telemetry.stale;
        const QString state = telemetryLive
                                  ? QStringLiteral("SCIENTIFIC MATERIAL / BEST SPAN %1 / EXACT QUEUE %2 / CERTIFICATE %3")
                                        .arg(m_telemetry.bestSpan.isEmpty() ? QStringLiteral("NOT EMITTED")
                                                                           : m_telemetry.bestSpan,
                                             m_telemetry.exactPending.isEmpty() ? QStringLiteral("NOT EMITTED")
                                                                                : m_telemetry.exactPending,
                                             m_telemetry.certificateStatus.toUpper())
                                  : (mentionsVault
                                         ? QStringLiteral("VAULT COMMAND DETECTED / MATERIAL COUNTS NOT YET BOUND")
                                         : (helpOk
                                                ? QStringLiteral("VAULT RPC NOT EXPOSED / EMPTY LATTICE, NO FABRICATED COUNT")
                                                : QStringLiteral("VAULT SURFACE UNKNOWN / RPC OFFLINE")));
        painter.drawText(QRectF(left + 35, top + 54, right - left - 70, 15), Qt::AlignCenter, state);
        painter.restore();
    }

    void drawBottomTelemetry(QPainter& painter)
    {
        const QRectF strip(0, height() - 18, width(), 18);
        painter.fillRect(strip, QColor(1, 8, 13, 235));
        painter.setPen(QPen(QColor(36, 87, 96, 155), 1));
        painter.drawLine(QPointF(0, strip.top() + 0.5), QPointF(width(), strip.top() + 0.5));
        painter.setFont(Font(8, QFont::Normal, true));
        painter.setPen(QColor(QStringLiteral("#6f918f")));
        const QString cliName = QFileInfo(m_cliPath).fileName().isEmpty()
            ? QStringLiteral("NOT CONFIGURED")
            : QFileInfo(m_cliPath).fileName();
        QString verifierFooter;
        if (m_legacyR4Mode) {
            int validated = 0;
            int pending = 0;
            int chainErrors = 0;
            bool liveMiner = false;
            for (const FrontierTelemetrySnapshot* lane : minerLanes()) {
                if (!lane) continue;
                liveMiner = liveMiner || minerLaneLive(*lane);
                validated += lane->raw.value(
                    QStringLiteral("legacy_verifier_host_validated")).toInt(0);
                pending += lane->raw.value(
                    QStringLiteral("legacy_verifier_pending_canonical")).toInt(0);
                chainErrors += lane->raw.value(
                    QStringLiteral("legacy_verifier_chain_errors")).toInt(0);
            }
            verifierFooter = chainErrors > 0
                ? QStringLiteral("ERROR %1").arg(chainErrors)
                : validated > 0
                    ? QStringLiteral("HOST EXACT %1%2")
                          .arg(validated)
                          .arg(pending > 0
                                   ? QStringLiteral(" · NODE PENDING %1").arg(pending)
                                   : QString{})
                    : liveMiner ? QStringLiteral("WAITING FOR FIRST GAP")
                                : QStringLiteral("IDLE");
        } else {
            verifierFooter = m_hasVerifierTelemetry &&
                    verifierDisplayState(m_verifierTelemetry) ==
                        FrontierVerifierDisplayState::Online
                ? QStringLiteral("ONLINE")
                : (m_hasVerifierTelemetry &&
                           verifierDisplayState(m_verifierTelemetry) ==
                               FrontierVerifierDisplayState::SealedArchive
                       ? QStringLiteral("ARCHIVE 2/2")
                       : QStringLiteral("OFFLINE"));
        }
        const FrontierGpuControllerUi::Snapshot& controller = m_gpuControllerSnapshot;
        const QString controllerFooter = !controller.configured
            ? QStringLiteral("GPU CTRL OFF")
            : !controller.configValid || controller.liveMutationViolation
                ? QStringLiteral("GPU CTRL FAIL-CLOSED")
                : QStringLiteral("GPU CTRL 82–84 C DRY-RUN");
        const QString footer = QStringLiteral(
            "HOST %1  ·  CLI %2  ·  %3 ACTIVE STREAMS  ·  VERIFIER %4  ·  %5  ·  READ-ONLY")
            .arg(m_host.isEmpty() ? QStringLiteral("UNAVAILABLE") : m_host,
                 cliName,
                 QString::number(minerLanes().size()),
                 verifierFooter,
                 controllerFooter);
        painter.drawText(QRectF(20, strip.top() + 1, width() - 40, 16),
                         Qt::AlignLeft | Qt::AlignVCenter,
                         QFontMetrics(painter.font()).elidedText(
                             footer, Qt::ElideRight, qFloor(width() - 40)));
        m_uiTooltipHits.append({strip, controller.controllerSummary() +
            (controller.error.isEmpty() ? QString{} : QStringLiteral(" · %1").arg(controller.error))});
    }

    QString m_cliPath;
    QString m_host;
    QString m_executableHash;
    QPixmap m_logo;
    QTimer m_animation;
    Snapshot m_snapshot;
    bool m_hasSnapshot{false};
    FrontierTelemetrySnapshot m_telemetry;
    bool m_hasTelemetry{false};
    FrontierTelemetrySnapshot m_secondaryTelemetry;
    bool m_hasSecondaryTelemetry{false};
    QHash<QString, FrontierTelemetrySnapshot> m_additionalTelemetry;
    FrontierTelemetrySnapshot m_verifierTelemetry;
    bool m_hasVerifierTelemetry{false};
    FrontierResourceTelemetrySnapshot m_resourceTelemetry;
    bool m_hasResourceTelemetry{false};
    FrontierTargetCurveLoadResult m_targetCurve;
    QHash<QString, QVector<LaneSample>> m_resourceHistories;
    HorizonDifficultyMode* m_difficultyMode{};
    QVector<QPair<qint64, double>> m_legacyDifficulty;
    QVector<QPair<qint64, qint64>> m_legacyDifficultyCoverage;
    QHash<QString, PendingGapEvent> m_pendingGapEvents;
    bool m_resolvingPendingGapEvents{false};
    int m_graphDataBatchDepth{0};
    bool m_graphDataBatchDirty{false};
    bool m_graphDataBatchNeedsSort{false};
    QHash<QString, qint64> m_legacyRunStartedUtcMs;
    qint64 m_lastLegacyRunStartedUtcMs{-1};
    QHash<QString, double> m_devicePositionRatePeaks;
    QHash<QString, double> m_devicePairRatePeaks;
    mutable QHash<QString, QColor> m_deviceIdentityColors;
    QHash<QString, DeviceControlState> m_deviceControls;
    QHash<QString, bool> m_collapsedDevices;
    QHash<QString, qulonglong> m_sessionCandidateBaselines;
    qulonglong m_exactReceiptInventory{0};
    QVector<DeviceControlHit> m_deviceControlHits;
    QVector<DeviceCollapseHit> m_deviceCollapseHits;
    QVector<UiTooltipHit> m_uiTooltipHits;
    std::function<void(const FrontierDeviceControlCommand&)> m_deviceControlHandler;
    FrontierGpuControllerUi::Snapshot m_gpuControllerSnapshot;
    std::function<void(qint64, qint64)> m_legacyDifficultyRangeHandler;
    qint64 m_lastDifficultyRequestMinMs{std::numeric_limits<qint64>::min() / 2};
    qint64 m_lastDifficultyRequestMaxMs{std::numeric_limits<qint64>::min() / 2};
    QString m_draggingBudgetDevice;
    quint64 m_deviceRequestSequence{0};
    QVector<LaneSample> m_primaryHistory;
    QVector<LaneSample> m_secondaryHistory;
    FrontierLosslessCandidateArchive<CandidatePoint> m_candidates;
    QHash<QString, QPair<QString, QDateTime>> m_gapNetworkOutcomes;
    FrontierGraphProjectionWorker m_graphProjectionWorker;
    std::uint64_t m_graphProjectionGeneration{0};
    std::uint64_t m_graphLodGeneration{0};
    std::uint64_t m_graphProjectionRequestGeneration{0};
    std::uint64_t m_graphLodRequestGeneration{0};
    bool m_graphLodPending{false};
    std::vector<std::size_t> m_graphLodArchiveIndices;
    std::size_t m_graphLodVisibleCount{0};
    bool m_graphLodSampled{false};
    std::size_t m_graphLodSourceCount{0};
    double m_graphLodMinimumX{0.0};
    double m_graphLodMaximumX{0.0};
    double m_graphLodMinimumY{0.0};
    double m_graphLodMaximumY{0.0};
    int m_graphLodViewportPixels{0};
    std::size_t m_graphLodMaximumPoints{0};
    FrontierGraphXAxis m_graphLodXAxisMode{FrontierGraphXAxis::Length};
    bool m_graphLodFullHistory{false};
    bool m_graphLodMinimumMeritFilter{false};
    bool m_graphProjectionInputValid{false};
    std::uint64_t m_graphProjectionInputGeneration{0};
    std::vector<std::string> m_graphProjectionInputActiveRunIds;
    FrontierGraphXAxis m_graphProjectionInputXAxisMode{FrontierGraphXAxis::Length};
    bool m_graphProjectionInputFullHistory{false};
    bool m_graphProjectionInputMinimumMeritFilter{false};
    std::vector<FrontierCandidateProjectionRecord> m_graphProjectionInput;
    int m_graphProjectionCurrentEventCount{0};
    int m_graphProjectionHistoryEventCount{0};
    qulonglong m_graphProjectionCurrentAcceptedCount{0};
    qulonglong m_graphProjectionCurrentRejectedCount{0};
    qulonglong m_graphProjectionCurrentStaleCount{0};
    qulonglong m_graphProjectionCurrentPendingCount{0};
    qint64 m_graphProjectionMinimumX{0};
    qint64 m_graphProjectionMaximumX{0};
    double m_graphProjectionMinimumMerit{0.0};
    double m_graphProjectionMaximumMerit{0.0};
    bool m_graphProjectionMeritBoundsValid{false};
    QHash<QString, qsizetype> m_candidateIdentityIndex;
    QHash<QString, QString> m_candidateTerminalDispositions;
    QVector<CandidateHit> m_candidateHits;
    QString m_hoveredEventId;
    QString m_hoveredUiTooltip;
    QPointF m_mousePosition;
    QString m_pulsingEventId;
    bool m_showFullHistory{false};
    FrontierMinerSelection m_minerSelection;
    QRectF m_previousMinerHit;
    QRectF m_nextMinerHit;
    QRectF m_currentRunToggleHit;
    QRectF m_fullHistoryToggleHit;
    QRectF m_graphResetHit;
    QRectF m_graphTimeAxisHit;
    QRectF m_graphLengthAxisHit;
    QVector<QPair<QRectF, FrontierGraphRange>> m_graphRangeHits;
    FrontierGraphRange m_graphRange{FrontierGraphRange::All};
    QVector<QPair<QRectF, int>> m_legacyTimeScaleHits;
    int m_legacyIntervalHours{4}; // compatibility with older QA state readers
    int m_legacyTimeRangeIndex{8}; // ALL: startup must render retained history, not only count it
    bool m_legacyShowAllHistory{true};
    QVector<QPair<QRectF, FrontierGraphXAxis>> m_graphXAxisModeHits;
    FrontierGraphXAxis m_graphXAxisMode{FrontierGraphXAxis::Length};
    QRectF m_graphXAxisHit;
    QRectF m_graphYAxisHit;
    QRectF m_candidateGraphRect;
    FrontierGraphView m_graphView;
    bool m_graphZoomActive{false};
    bool m_graphBoundsValid{false};
    int m_qaPendingZoomSteps{0};
    GraphDragMode m_graphDragMode{GraphDragMode::None};
    QPointF m_graphDragStart;
    FrontierGraphView m_graphDragStartView;
    bool m_graphDragMoved{false};
    bool m_minimumMeritFilterMode{false};
    QRectF m_deviceStripRect;
    qreal m_deviceScrollX{0.0};
    qreal m_deviceScrollMaximum{0.0};
    bool m_qaDeviceScrollEnd{false};
    qreal m_deviceDragAnchor{0.0};
    bool m_draggingDevices{false};
    qreal m_phase{0.0};
    double m_activityAnimationRatio{0.0};
    bool m_legacyR4Mode{false};
    qint64 m_lastLegacyRpcSuccessUtcMs{0};
    std::optional<double> m_legacyNetworkPrimesPerSecond;
    std::optional<double> m_legacyNetworkDifficulty;
    std::optional<qulonglong> m_legacyNetworkBlockHeight;
    QHash<QString, qreal> m_producerPhases;
    QHash<QString, double> m_producerRateRatios;
    qint64 m_lastProducerAnimationMs{0};
    qint64 m_uiSessionStartedUtcMs{QDateTime::currentDateTimeUtc().toMSecsSinceEpoch()};
};

class ObservatoryWindow final : public QMainWindow
{
public:
    ObservatoryWindow(QString cliPath,
                      QString dataDir,
                      QString runtimeBin,
                      QString telemetryPath,
                      QString secondaryTelemetryPath,
                      QString minimumMeritFilterPrimaryPath,
                      QString minimumMeritFilterSecondaryPath,
                      QString verifierTelemetryPath,
                      QString resourceTelemetryPath,
                      QStringList exactCandidateSources,
                      QString targetCurvePath,
                      QString gpuControllerConfigPath,
                      QString deviceControlSidecarDir,
                      QStringList exactReceiptPaths,
                      QString exactReceiptDir,
                      QStringList qaCollapsedDevices,
                      bool qaFullHistory,
                      int qaZoomSteps,
                      bool qaDeviceScrollEnd,
                      QString screenshotPath,
                      QString evidencePath,
                      bool exitAfterScreenshot,
                      int qaCaptureDelayMs)
        : m_poller(cliPath, std::move(dataDir), std::move(runtimeBin), this),
          m_telemetryReader(telemetryPath, this),
          m_secondaryTelemetryReader(secondaryTelemetryPath, this),
          m_minimumMeritFilterPrimaryReader(minimumMeritFilterPrimaryPath, this, true),
          m_minimumMeritFilterSecondaryReader(minimumMeritFilterSecondaryPath, this, true),
          m_exactCandidateSources{telemetryPath, secondaryTelemetryPath},
          m_exactReceiptDirectoryIndex(m_exactCandidateSources),
          m_canvas(new ObservatoryCanvas(std::move(cliPath), this)),
          m_telemetryConfigured(!telemetryPath.isEmpty()),
          m_secondaryTelemetryConfigured(!secondaryTelemetryPath.isEmpty()),
          m_minimumMeritFilterPrimaryConfigured(!minimumMeritFilterPrimaryPath.isEmpty()),
          m_minimumMeritFilterSecondaryConfigured(!minimumMeritFilterSecondaryPath.isEmpty()),
          m_resourceTelemetryPath(std::move(resourceTelemetryPath)),
          m_resourceTelemetryConfigured(!m_resourceTelemetryPath.isEmpty()),
          m_verifierTelemetryPath(std::move(verifierTelemetryPath)),
          m_verifierTelemetryConfigured(!m_verifierTelemetryPath.isEmpty()),
          m_targetCurvePath(std::move(targetCurvePath)),
          m_targetCurveConfigured(!m_targetCurvePath.isEmpty()),
          m_gpuControllerConfigPath(std::move(gpuControllerConfigPath)),
          m_gpuControllerConfigured(!m_gpuControllerConfigPath.isEmpty()),
          m_deviceControlSidecarDir(std::move(deviceControlSidecarDir)),
          m_deviceControlSidecarConfigured(!m_deviceControlSidecarDir.isEmpty() &&
                                            QDir(m_deviceControlSidecarDir).exists()),
          m_exactReceiptDir(std::move(exactReceiptDir)),
          m_exactReceiptDirConfigured(!m_exactReceiptDir.isEmpty() &&
                                      QDir(m_exactReceiptDir).exists()),
          m_screenshotPath(std::move(screenshotPath)),
          m_evidencePath(std::move(evidencePath)),
          m_exitAfterScreenshot(exitAfterScreenshot),
          m_qaCaptureDelayMs(qaCaptureDelayMs)
    {
        m_networkOutcomePath = QDir(
            QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
            .filePath(QStringLiteral("history/gap-network-outcomes-v1.jsonl"));
        for (const QString& source : exactCandidateSources) {
            if (!source.isEmpty() && !m_exactCandidateSources.contains(source)) {
                m_exactCandidateSources.append(source);
            }
        }
        m_exactReceiptDirectoryIndex = FrontierExactReceiptDirectoryIndex(m_exactCandidateSources);
        setWindowTitle(QStringLiteral("Gapcoin Frontier Observatory — Testnet"));
        setWindowIcon(QIcon(QStringLiteral(":/frontier/app-icon.png")));
        resize(1280, 768);
        setMinimumSize(1080, 680);
        setCentralWidget(m_canvas);
        m_startupOverlay = new FrontierStartupOverlay(this);
        m_startupOverlay->setGeometry(rect());
        m_startupOverlay->setProgress(
            FrontierStartupPhase::Bootstrap, 0.05,
            QStringLiteral("Building the live observatory surface"));
        m_canvas->setGpuControllerSnapshot(
            FrontierGpuControllerUi::DisabledSnapshot());
        m_canvas->setQaCollapsedDevices(qaCollapsedDevices);
        m_canvas->setQaGraphState(qaFullHistory, qaZoomSteps);
        m_canvas->setQaDeviceScrollEnd(qaDeviceScrollEnd);
        m_canvas->setMinimumMeritFilterMode(
            m_minimumMeritFilterPrimaryConfigured ||
            m_minimumMeritFilterSecondaryConfigured);

        m_pendingExactReceiptPaths = exactReceiptPaths;

        m_poller.onSnapshot = [this](const Snapshot& snapshot) {
            m_canvas->setSnapshot(snapshot);
            // The wallet poller has already fetched authoritative
            // getmininginfo data.  Feed the Horizon KPI and difficulty curve
            // from that same accepted snapshot instead of requiring a second,
            // independently discovered gapcoin-cli executable.  Packaged
            // network stages often connect through an explicit wallet profile
            // while no CLI exists below Program Files or the application
            // directory; in that valid configuration the old side probe left
            // NETWORK PPS at AWAIT despite WALLET RPC being CONNECTED.
            std::optional<double> networkPps;
            std::optional<double> networkDifficulty;
            std::optional<qulonglong> networkHeight;
            if (snapshot.authoritative() && snapshot.mining.ok) {
                const QJsonObject& info = snapshot.mining.object;
                const QJsonValue ppsValue = info.value(
                    QStringLiteral("networkprimesps"));
                if (ppsValue.isDouble() && std::isfinite(ppsValue.toDouble()) &&
                    ppsValue.toDouble() >= 0.0) {
                    networkPps = ppsValue.toDouble();
                }
                const QJsonValue difficultyValue = info.value(
                    QStringLiteral("difficulty"));
                if (difficultyValue.isDouble() &&
                    std::isfinite(difficultyValue.toDouble()) &&
                    difficultyValue.toDouble() > 0.0) {
                    networkDifficulty = difficultyValue.toDouble();
                }
                const QJsonValue blocksValue = info.value(
                    QStringLiteral("blocks"));
                if (blocksValue.isDouble() && blocksValue.toDouble() >= 0.0 &&
                    std::floor(blocksValue.toDouble()) == blocksValue.toDouble()) {
                    networkHeight = static_cast<qulonglong>(blocksValue.toDouble());
                }
            }
            m_canvas->setLegacyNetworkStats(networkPps, networkDifficulty,
                                            networkHeight);
            if (snapshot.authoritative()) {
                m_canvas->markLegacyRpcSuccess(snapshot.observedUtc);
                if (networkDifficulty) {
                    m_canvas->addLegacyDifficultySample(snapshot.observedUtc,
                                                        *networkDifficulty);
                }
            }
            m_lastRpc = snapshot;
            m_haveRpc = true;
            finalizeEvidenceAndCaptureIfReady();
        };
        m_telemetryReader.onSnapshot = [this](const FrontierTelemetrySnapshot& snapshot) {
            m_canvas->setTelemetrySnapshot(snapshot);
            m_lastTelemetry = snapshot;
            m_haveTelemetry = true;
            publishExactEvents();
            finalizeEvidenceAndCaptureIfReady();
        };
        m_telemetryReader.onGapEvent = [this](const FrontierGapEvent& event) {
            recordNetworkOutcome(event);
            m_canvas->addGapEvent(event, false);
        };
        m_secondaryTelemetryReader.onSnapshot = [this](const FrontierTelemetrySnapshot& snapshot) {
            m_canvas->setTelemetrySnapshot(snapshot, true);
            m_lastSecondaryTelemetry = snapshot;
            m_haveSecondaryTelemetry = true;
            publishExactEvents();
            finalizeEvidenceAndCaptureIfReady();
        };
        m_secondaryTelemetryReader.onGapEvent = [this](const FrontierGapEvent& event) {
            recordNetworkOutcome(event);
            m_canvas->addGapEvent(event, true);
        };
        const auto publishFilterEvent = [this](const FrontierGapEvent& source) {
            FrontierGapEvent event = source;
            const QString lowered = event.proofState.toLower();
            if (!lowered.contains(QStringLiteral("filter_off")) &&
                !lowered.contains(QStringLiteral("filter_on"))) return;
            bool meritOk = false;
            const double merit = event.merit.toDouble(&meritOk);
            if (!meritOk || !std::isfinite(merit) || merit < 1.0 ||
                event.gpuUuid.isEmpty() || event.leftGlobalIndex.isEmpty() ||
                event.rightGlobalIndex.isEmpty()) return;
            const bool secondary = !event.gpuUuid.isEmpty() &&
                m_haveSecondaryTelemetry &&
                event.gpuUuid.compare(m_lastSecondaryTelemetry.gpuUuid,
                                      Qt::CaseInsensitive) == 0;
            recordNetworkOutcome(event);
            m_canvas->addGapEvent(event, secondary);
        };
        m_minimumMeritFilterPrimaryReader.onGapEvent = publishFilterEvent;
        m_minimumMeritFilterSecondaryReader.onGapEvent = publishFilterEvent;
        m_refreshTimer.setInterval(5000);
        connect(&m_refreshTimer, &QTimer::timeout, this, [this] { m_poller.refresh(); });
        m_refreshTimer.start();
        // Readers and receipt history are attached from bounded startup
        // slices below.  The central canvas can therefore paint before a
        // large append-only history is inspected.
        if (m_verifierTelemetryConfigured) {
            m_verifierTelemetryTimer.setInterval(500);
            connect(&m_verifierTelemetryTimer, &QTimer::timeout, this,
                    [this] { pollVerifierTelemetry(); });
            m_verifierTelemetryTimer.start();
            pollVerifierTelemetry();
        }
        if (m_resourceTelemetryConfigured) {
            m_resourceTimer.setInterval(250);
            connect(&m_resourceTimer, &QTimer::timeout, this, [this] {
                const FrontierResourceTelemetrySnapshot snapshot =
                    LoadFrontierResourceTelemetry(m_resourceTelemetryPath);
                const int nextIntervalMs = (!snapshot.valid || snapshot.stale) ? 500 : 250;
                if (m_resourceTimer.interval() != nextIntervalMs) {
                    m_resourceTimer.setInterval(nextIntervalMs);
                }
                m_canvas->setResourceTelemetry(snapshot);
            });
            m_resourceTimer.start();
        }
        if (m_targetCurveConfigured) {
            m_targetCurveTimer.setInterval(1000);
            connect(&m_targetCurveTimer, &QTimer::timeout, this, [this] {
                m_canvas->setTargetCurve(FrontierLoadTargetCurveSnapshot(m_targetCurvePath));
            });
            m_targetCurveTimer.start();
        }
        if (m_gpuControllerConfigured) {
            m_gpuControllerTimer.setInterval(1000);
            connect(&m_gpuControllerTimer, &QTimer::timeout, this,
                    [this] { pollGpuController(); });
            m_gpuControllerTimer.start();
            pollGpuController();
        }
        if (m_deviceControlSidecarConfigured) {
            m_canvas->setDeviceControlHandler(
                [this](const FrontierDeviceControlCommand& command) {
                    FrontierDeviceControlSidecar::Request request;
                    request.requestId = command.requestId;
                    request.deviceId = command.deviceId;
                    request.budgetKind = command.budgetKind == FrontierDeviceBudgetKind::CpuThreads
                        ? QStringLiteral("cpu_threads")
                        : QStringLiteral("gpu_power_work_share");
                    request.enabled = command.enabled;
                    request.budgetPercent = command.budgetPercent;
                    request.requestedUtc = command.requestedUtc;
                    QString error;
                    if (!FrontierDeviceControlSidecar::WriteRequestCreateOnly(
                            m_deviceControlSidecarDir, request, error)) {
                        m_canvas->resolveDeviceControl(command.deviceId, command.requestId,
                                                       false, error);
                        return;
                    }
                    m_pendingDeviceControls.insert(command.requestId, request);
                });
            m_deviceControlTimer.setInterval(250);
            connect(&m_deviceControlTimer, &QTimer::timeout, this,
                    [this] { pollDeviceControlResponses(); });
            m_deviceControlTimer.start();
        }
        if (m_exactReceiptDirConfigured) {
            m_exactReceiptTimer.setInterval(500);
            connect(&m_exactReceiptTimer, &QTimer::timeout, this,
                    [this] { scanExactReceiptDirectory(); });
            m_exactReceiptTimer.start();
        }
        QTimer::singleShot(100, this, [this] { m_poller.refresh(); });
        if (m_qaCaptureDelayMs > 0 && !m_screenshotPath.isEmpty()) {
            QTimer::singleShot(m_qaCaptureDelayMs, this, [this] {
                if (m_captureDone) return;
                m_captureDone = true;
                capture();
            });
        }
        QTimer::singleShot(0, this, [this] { beginStartup(); });
    }

protected:
    void resizeEvent(QResizeEvent* event) override
    {
        QMainWindow::resizeEvent(event);
        if (m_startupOverlay) {
            m_startupOverlay->setGeometry(rect());
            m_startupOverlay->raise();
        }
    }

private:
    void beginStartup()
    {
        if (!m_startupOverlay) return;
        m_startupOverlay->setProgress(
            FrontierStartupPhase::HistoryIndex, 0.12,
            QStringLiteral("Attaching durable outcomes and exact history in bounded slices"));
        beginPersistedNetworkOutcomes();
        loadPersistedNetworkOutcomeSlice(256);
        m_pendingExactReceiptCursor = 0;
        m_startupHistoryScanned = !m_exactReceiptDirConfigured;
        QTimer::singleShot(0, this, [this] { processStartupHistorySlice(); });
    }

    void processStartupHistorySlice()
    {
        if (!m_startupOverlay) return;
        constexpr qsizetype explicitBudget = 8;
        qsizetype processed = 0;
        while (m_pendingExactReceiptCursor < m_pendingExactReceiptPaths.size() &&
               processed++ < explicitBudget) {
            loadExactReceipt(m_pendingExactReceiptPaths.at(m_pendingExactReceiptCursor++));
        }
        if (m_pendingExactReceiptCursor < m_pendingExactReceiptPaths.size()) {
            const double fraction = 0.15 + 0.25 *
                static_cast<double>(m_pendingExactReceiptCursor) /
                std::max<qsizetype>(1, m_pendingExactReceiptPaths.size());
            m_startupOverlay->setProgress(
                FrontierStartupPhase::HistoryIndex, fraction,
                QStringLiteral("Loading explicit exact receipts %1/%2")
                    .arg(m_pendingExactReceiptCursor).arg(m_pendingExactReceiptPaths.size()));
            QTimer::singleShot(0, this, [this] { processStartupHistorySlice(); });
            return;
        }
        if (!m_startupHistoryScanned) {
            bool complete = false;
            const FrontierExactReceiptDirectoryScan scan =
                m_exactReceiptDirectoryIndex.scanStep(m_exactReceiptDir, 32, &complete);
            consumeExactReceiptScan(scan);
            // One small inventory slice makes the first frame truthful.  The
            // periodic scanner continues in the background after live lane
            // ownership is known; it never monopolizes startup or paint.
            m_startupHistoryScanned = true;
            const double fraction = complete ? 0.55 :
                0.15 + 0.40 * static_cast<double>(scan.inventoryCount + scan.hashedFiles) /
                    std::max<double>(1.0, static_cast<double>(scan.filesDiscovered));
            m_startupOverlay->setProgress(
                FrontierStartupPhase::HistoryIndex, std::clamp(fraction, 0.15, 0.55),
                complete
                    ? QStringLiteral("Indexed %1 exact receipts").arg(scan.inventoryCount)
                    : QStringLiteral("Indexed first slice · %1/%2 files · continuing in background")
                          .arg(scan.hashedFiles).arg(scan.filesDiscovered));
        }
        m_startupOverlay->setProgress(
            FrontierStartupPhase::SourceAttach, 0.62,
            QStringLiteral("Connecting CPU/GPU telemetry sources"));
        m_startupSourceStep = 0;
        QTimer::singleShot(0, this, [this] { attachNextStartupSource(); });
    }

    void attachNextStartupSource()
    {
        if (!m_startupOverlay) return;
        switch (m_startupSourceStep++) {
        case 0:
            if (m_telemetryConfigured) m_telemetryReader.start();
            break;
        case 1:
            if (m_secondaryTelemetryConfigured) m_secondaryTelemetryReader.start();
            break;
        case 2:
            if (m_minimumMeritFilterPrimaryConfigured) m_minimumMeritFilterPrimaryReader.start();
            break;
        case 3:
            if (m_minimumMeritFilterSecondaryConfigured) m_minimumMeritFilterSecondaryReader.start();
            break;
        default:
            m_startupOverlay->setProgress(
                FrontierStartupPhase::LiveReady, 0.92,
                QStringLiteral("Live CPU/GPU sources attached · waiting for first frame"));
            QTimer::singleShot(120, this, [this] {
                if (m_startupOverlay) m_startupOverlay->finish();
            });
            QTimer::singleShot(160, this, [this] { continuePersistedNetworkOutcomes(); });
            return;
        }
        m_startupOverlay->setProgress(
            FrontierStartupPhase::SourceAttach,
            0.62 + 0.25 * static_cast<double>(m_startupSourceStep) / 4.0,
            QStringLiteral("Source %1/4 attached").arg(m_startupSourceStep));
        QTimer::singleShot(0, this, [this] { attachNextStartupSource(); });
    }

    void pollVerifierTelemetry()
    {
        FrontierTelemetrySnapshot snapshot =
            LoadFrontierExactVerifierTelemetry(m_verifierTelemetryPath);
        const bool freshRecord = snapshot.observedUtc.isValid() &&
            snapshot.observedUtc != m_lastVerifierObservedUtc;
        if (freshRecord) {
            snapshot.verifierItemsPerSecond = m_verifierRateWindow.push(
                snapshot.runId, snapshot.observedUtc.toMSecsSinceEpoch(),
                snapshot.verifierQueueVerified);
            m_lastVerifierObservedUtc = snapshot.observedUtc;
            m_lastVerifierRate = snapshot.verifierItemsPerSecond;
        } else {
            snapshot.verifierItemsPerSecond = m_lastVerifierRate;
        }
        if (!freshRecord && snapshot.stale == m_lastVerifierStale &&
            snapshot.error == m_lastVerifierError) return;
        m_lastVerifierStale = snapshot.stale;
        m_lastVerifierError = snapshot.error;
        m_canvas->setVerifierTelemetrySnapshot(snapshot);
    }

    bool loadExactReceipt(const QString& receiptPath, bool directoryInventory = false)
    {
        const QString hash = FileSha256(receiptPath).toLower();
        if (hash.size() != 64) return false;
        if (m_loadedExactReceiptHashes.contains(hash)) {
            if (directoryInventory) {
                m_exactReceiptDirectoryHashes.insert(hash);
                m_canvas->setExactReceiptInventory(m_exactReceiptDirectoryHashes.size());
            }
            return false;
        }
        QString error;
        const auto event = LoadFrontierExactGapReceipt(receiptPath, error,
                                                       m_exactCandidateSources);
        if (!event) return false;
        m_loadedExactReceiptHashes.insert(hash);
        if (directoryInventory) {
            m_exactReceiptDirectoryHashes.insert(hash);
            m_canvas->setExactReceiptInventory(m_exactReceiptDirectoryHashes.size());
        }
        m_exactEvents.append(*event);
        return true;
    }

    void consumeExactReceiptScan(const FrontierExactReceiptDirectoryScan& scan)
    {
        m_canvas->setExactReceiptInventory(scan.inventoryCount);
        bool added = false;
        for (const FrontierIndexedExactReceipt& receipt : scan.added) {
            if (m_loadedExactReceiptHashes.contains(receipt.fileSha256)) continue;
            m_loadedExactReceiptHashes.insert(receipt.fileSha256);
            m_exactReceiptDirectoryHashes.insert(receipt.fileSha256);
            m_exactEvents.append(receipt.event);
            added = true;
        }
        if (added) publishExactEvents();
    }

    void scanExactReceiptDirectory()
    {
        if (!m_startupHistoryScanned) {
            QTimer::singleShot(100, this, [this] { scanExactReceiptDirectory(); });
            return;
        }
        bool complete = false;
        const FrontierExactReceiptDirectoryScan scan =
            m_exactReceiptDirectoryIndex.scanStep(m_exactReceiptDir, 256, &complete);
        consumeExactReceiptScan(scan);
        if (!complete) {
            QTimer::singleShot(0, this, [this] { scanExactReceiptDirectory(); });
        }
    }

    void beginPersistedNetworkOutcomes()
    {
        m_networkOutcomeReader.close();
        m_networkOutcomeLoadComplete = true;
        if (m_networkOutcomePath.isEmpty()) return;
        m_networkOutcomeReader.setFileName(m_networkOutcomePath);
        if (!m_networkOutcomeReader.open(QIODevice::ReadOnly | QIODevice::Text)) return;
        m_networkOutcomeLoadComplete = false;
    }

    bool loadPersistedNetworkOutcomeSlice(qsizetype maximumLines = 128)
    {
        if (m_networkOutcomeLoadComplete) return true;
        maximumLines = std::clamp<qsizetype>(maximumLines, 1, 4096);
        constexpr qint64 maxLineBytes = 16 * 1024;
        for (qsizetype lineIndex = 0;
             lineIndex < maximumLines && !m_networkOutcomeReader.atEnd(); ++lineIndex) {
            const QByteArray line = m_networkOutcomeReader.readLine(maxLineBytes + 1).trimmed();
            if (line.isEmpty() || line.size() > maxLineBytes) continue;
            QJsonParseError parse;
            const QJsonDocument document = QJsonDocument::fromJson(line, &parse);
            if (parse.error != QJsonParseError::NoError || !document.isObject()) continue;
            const auto value = FrontierParseGraphNetworkOutcome(document.object());
            if (!value || m_networkOutcomeIds.contains(value->outcomeId)) continue;
            m_networkOutcomeIds.insert(value->outcomeId);
            m_canvas->setGapNetworkOutcome(value->runId, value->candidateId,
                                            value->outcome, value->observedUtc);
        }
        if (m_networkOutcomeReader.atEnd()) {
            m_networkOutcomeReader.close();
            m_networkOutcomeLoadComplete = true;
        }
        return m_networkOutcomeLoadComplete;
    }

    void continuePersistedNetworkOutcomes()
    {
        if (loadPersistedNetworkOutcomeSlice(128)) return;
        QTimer::singleShot(0, this, [this] { continuePersistedNetworkOutcomes(); });
    }

    bool persistNetworkOutcome(const FrontierGraphNetworkOutcome& value)
    {
        if (m_networkOutcomePath.isEmpty() || value.outcomeId.isEmpty()) return false;
        if (m_networkOutcomeIds.contains(value.outcomeId)) return true;
        const QFileInfo info(m_networkOutcomePath);
        if (!QDir().mkpath(info.absolutePath())) return false;
        QLockFile lock(m_networkOutcomePath + QStringLiteral(".lock"));
        lock.setStaleLockTime(30000);
        if (!lock.tryLock(1000)) return false;
        QFile file(m_networkOutcomePath);
        if (!file.open(QIODevice::ReadWrite)) return false;
        if (file.size() > 0) {
            if (!file.seek(file.size() - 1)) return false;
            const QByteArray tail = file.read(1);
            if (!file.seek(file.size())) return false;
            if (tail != QByteArray("\n", 1) && file.write("\n", 1) != 1) return false;
        }
        const QByteArray payload = QJsonDocument(
            FrontierGraphNetworkOutcomeObject(value)).toJson(QJsonDocument::Compact) + '\n';
        if (file.write(payload) != payload.size() || !file.flush()) return false;
#ifdef Q_OS_WIN
        if (_commit(file.handle()) != 0) return false;
#else
        if (::fsync(file.handle()) != 0) return false;
#endif
        file.close();
        m_networkOutcomeIds.insert(value.outcomeId);
        return true;
    }

    void recordNetworkOutcome(const FrontierGapEvent& event)
    {
        const QString outcome = event.networkOutcome.trimmed().toLower();
        if (event.runId.isEmpty() || event.candidateId.isEmpty() || outcome.isEmpty() ||
            !event.observedUtc.isValid()) return;
        if (!outcome.contains(QStringLiteral("accept")) &&
            !outcome.contains(QStringLiteral("reject")) &&
            !outcome.contains(QStringLiteral("stale"))) return;
        FrontierGraphNetworkOutcome value;
        value.runId = event.runId;
        value.candidateId = event.candidateId;
        value.outcome = outcome;
        value.observedUtc = event.observedUtc.toUTC();
        value.outcomeId = FrontierGraphNetworkOutcomeId(
            value.runId, value.candidateId, value.outcome, value.observedUtc);
        m_canvas->setGapNetworkOutcome(value.runId, value.candidateId,
                                       value.outcome, value.observedUtc);
        if (!persistNetworkOutcome(value)) {
            qWarning().noquote() << "Could not persist Horizon network outcome"
                                 << value.runId << value.candidateId << value.outcome;
        }
    }

    void pollDeviceControlResponses()
    {
        const QList<QString> requestIds = m_pendingDeviceControls.keys();
        const QDateTime now = QDateTime::currentDateTimeUtc();
        for (const QString& requestId : requestIds) {
            const FrontierDeviceControlSidecar::Request request =
                m_pendingDeviceControls.value(requestId);
            const QString responsePath = QDir(m_deviceControlSidecarDir).filePath(
                requestId + QStringLiteral(".response.json"));
            if (!QFileInfo::exists(responsePath)) {
                if (request.requestedUtc.msecsTo(now) >= 15000) {
                    m_canvas->resolveDeviceControl(
                        request.deviceId, request.requestId, false,
                        QStringLiteral("CONTROLLER TIMEOUT · RETRY (REQUEST PRESERVED)"));
                    m_pendingDeviceControls.remove(requestId);
                }
                continue;
            }
            QString error;
            const auto response = FrontierDeviceControlSidecar::ReadResponse(
                responsePath, request, error);
            if (!response) {
                m_canvas->resolveDeviceControl(request.deviceId, request.requestId,
                                               false, error);
            } else {
                m_canvas->resolveDeviceControl(request.deviceId, request.requestId,
                                               response->applied(), response->detail);
            }
            m_pendingDeviceControls.remove(requestId);
        }
    }

    void pollGpuController()
    {
        FrontierGpuControllerUi::Snapshot snapshot;
        QString error;
        if (!FrontierGpuControllerUi::LoadSnapshot(
                m_gpuControllerConfigPath, snapshot, error)) {
            if (snapshot.configPath.isEmpty()) {
                snapshot.configPath = m_gpuControllerConfigPath;
            }
            snapshot.configured = true;
            snapshot.configValid = false;
            snapshot.error = error;
        }
        m_canvas->setGpuControllerSnapshot(snapshot);
    }

    void publishExactEvents()
    {
        if (m_telemetryConfigured && !m_haveTelemetry) return;
        if (m_secondaryTelemetryConfigured && !m_haveSecondaryTelemetry) return;
        // A receipt directory can contain millions of exact events.  Route a
        // bounded prefix per callback and reschedule the remainder so the
        // first live snapshot never becomes a white frame.
        constexpr qsizetype publishBudget = 256;
        const qsizetype publishEnd = std::min(
            m_exactEvents.size(), m_nextExactEventToPublish + publishBudget);
        while (m_nextExactEventToPublish < publishEnd) {
            const FrontierGapEvent& event = m_exactEvents.at(m_nextExactEventToPublish++);
            bool secondary = false;
            bool routed = false;
            if (!event.runId.isEmpty()) {
                if (m_haveSecondaryTelemetry && event.runId == m_lastSecondaryTelemetry.runId) {
                    secondary = true;
                    routed = true;
                } else if (m_haveTelemetry && event.runId == m_lastTelemetry.runId) {
                    routed = true;
                }
            }
            if (!routed && !event.gpuUuid.isEmpty()) {
                if (m_haveSecondaryTelemetry &&
                    event.gpuUuid.compare(m_lastSecondaryTelemetry.gpuUuid,
                                          Qt::CaseInsensitive) == 0) {
                    secondary = true;
                    routed = true;
                } else if (m_haveTelemetry &&
                           event.gpuUuid.compare(m_lastTelemetry.gpuUuid,
                                                 Qt::CaseInsensitive) == 0) {
                    routed = true;
                }
            }
            // Unknown provenance still belongs in the lossless archive.  Lane A is
            // only a visual fallback; addGapEvent preserves the receipt GPU UUID.
            m_canvas->addGapEvent(event, secondary);
        }
        if (m_nextExactEventToPublish > 0 &&
            (m_nextExactEventToPublish == m_exactEvents.size() ||
             m_nextExactEventToPublish >= publishBudget)) {
            m_exactEvents.erase(m_exactEvents.begin(),
                                m_exactEvents.begin() + m_nextExactEventToPublish);
            m_nextExactEventToPublish = 0;
        }
        if (m_nextExactEventToPublish < m_exactEvents.size() &&
            !m_exactPublishScheduled) {
            m_exactPublishScheduled = true;
            QTimer::singleShot(0, this, [this] {
                m_exactPublishScheduled = false;
                publishExactEvents();
            });
        }
    }

    void finalizeEvidenceAndCaptureIfReady()
    {
        const bool telemetryReady = !m_telemetryConfigured ||
            (m_haveTelemetry && m_lastTelemetry.authoritative && !m_lastTelemetry.stale);
        const bool secondaryTelemetryReady = !m_secondaryTelemetryConfigured ||
            (m_haveSecondaryTelemetry && m_lastSecondaryTelemetry.authoritative &&
             !m_lastSecondaryTelemetry.stale);
        if (!m_haveRpc || !m_lastRpc.authoritative() || !telemetryReady ||
            !secondaryTelemetryReady) return;
        writeEvidenceIfReady();
        if (m_qaCaptureDelayMs > 0) return;
        if (!m_screenshotPath.isEmpty() && !m_captureDone) {
            m_captureDone = true;
            QTimer::singleShot(520, this, [this] { capture(); });
        }
    }

    void writeEvidenceIfReady()
    {
        if (m_evidencePath.isEmpty() || m_evidenceWritten) return;
        QFile file(m_evidencePath);
        if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly)) return;
        QJsonObject root;
        root.insert(QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-observatory-evidence-v2"));
        root.insert(QStringLiteral("experience"), QStringLiteral("frontier-observatory-v2-live-miner"));
        root.insert(QStringLiteral("captured_utc"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
        root.insert(QStringLiteral("magnitude_view_exponent"), 85);
        root.insert(QStringLiteral("rpc"), m_lastRpc.evidence());
        root.insert(QStringLiteral("telemetry_configured"), m_telemetryConfigured);
        if (m_telemetryConfigured) {
            QJsonObject telemetryStatus;
            telemetryStatus.insert(QStringLiteral("path"), m_lastTelemetry.telemetryPath);
            telemetryStatus.insert(QStringLiteral("authoritative"), m_lastTelemetry.authoritative);
            telemetryStatus.insert(QStringLiteral("stale"), m_lastTelemetry.stale);
            telemetryStatus.insert(QStringLiteral("run_id"), m_lastTelemetry.runId);
            telemetryStatus.insert(QStringLiteral("sequence"), m_lastTelemetry.sequence);
            if (!m_lastTelemetry.error.isEmpty()) {
                telemetryStatus.insert(QStringLiteral("error"), m_lastTelemetry.error);
            }
            root.insert(QStringLiteral("telemetry_status"), telemetryStatus);
            root.insert(QStringLiteral("telemetry_record"), m_lastTelemetry.raw);
        }
        root.insert(QStringLiteral("secondary_telemetry_configured"), m_secondaryTelemetryConfigured);
        if (m_secondaryTelemetryConfigured) {
            QJsonObject telemetryStatus;
            telemetryStatus.insert(QStringLiteral("path"), m_lastSecondaryTelemetry.telemetryPath);
            telemetryStatus.insert(QStringLiteral("authoritative"), m_lastSecondaryTelemetry.authoritative);
            telemetryStatus.insert(QStringLiteral("stale"), m_lastSecondaryTelemetry.stale);
            telemetryStatus.insert(QStringLiteral("run_id"), m_lastSecondaryTelemetry.runId);
            telemetryStatus.insert(QStringLiteral("sequence"), m_lastSecondaryTelemetry.sequence);
            if (!m_lastSecondaryTelemetry.error.isEmpty()) {
                telemetryStatus.insert(QStringLiteral("error"), m_lastSecondaryTelemetry.error);
            }
            root.insert(QStringLiteral("secondary_telemetry_status"), telemetryStatus);
            root.insert(QStringLiteral("secondary_telemetry_record"), m_lastSecondaryTelemetry.raw);
        }
        const QByteArray bytes = QJsonDocument(root).toJson(QJsonDocument::Indented);
        if (file.write(bytes) == bytes.size() && file.flush()) m_evidenceWritten = true;
    }

    void capture()
    {
        const QFileInfo target(m_screenshotPath);
        if (!target.absoluteDir().exists() || QFile::exists(m_screenshotPath)) {
            if (m_exitAfterScreenshot) QApplication::exit(4);
            return;
        }
        const bool saved = grab().save(m_screenshotPath, "PNG");
        if (m_exitAfterScreenshot) QApplication::exit(saved ? 0 : 5);
    }

    RpcPoller m_poller;
    FrontierTelemetryReader m_telemetryReader;
    FrontierTelemetryReader m_secondaryTelemetryReader;
    FrontierTelemetryReader m_minimumMeritFilterPrimaryReader;
    FrontierTelemetryReader m_minimumMeritFilterSecondaryReader;
    QStringList m_exactCandidateSources;
    FrontierExactReceiptDirectoryIndex m_exactReceiptDirectoryIndex;
    ObservatoryCanvas* m_canvas{};
    FrontierStartupOverlay* m_startupOverlay{};
    QStringList m_pendingExactReceiptPaths;
    qsizetype m_pendingExactReceiptCursor{0};
    int m_startupSourceStep{0};
    bool m_startupHistoryScanned{false};
    QString m_networkOutcomePath;
    QSet<QString> m_networkOutcomeIds;
    QFile m_networkOutcomeReader;
    bool m_networkOutcomeLoadComplete{true};
    QTimer m_refreshTimer;
    QTimer m_resourceTimer;
    QTimer m_targetCurveTimer;
    QTimer m_gpuControllerTimer;
    QTimer m_deviceControlTimer;
    QTimer m_exactReceiptTimer;
    QTimer m_verifierTelemetryTimer;
    Snapshot m_lastRpc;
    FrontierTelemetrySnapshot m_lastTelemetry;
    FrontierTelemetrySnapshot m_lastSecondaryTelemetry;
    QVector<FrontierGapEvent> m_exactEvents;
    qsizetype m_nextExactEventToPublish{0};
    bool m_exactPublishScheduled{false};
    QSet<QString> m_loadedExactReceiptHashes;
    QSet<QString> m_exactReceiptDirectoryHashes;
    bool m_haveRpc{false};
    bool m_haveTelemetry{false};
    bool m_haveSecondaryTelemetry{false};
    bool m_telemetryConfigured{false};
    bool m_secondaryTelemetryConfigured{false};
    bool m_minimumMeritFilterPrimaryConfigured{false};
    bool m_minimumMeritFilterSecondaryConfigured{false};
    QString m_verifierTelemetryPath;
    bool m_verifierTelemetryConfigured{false};
    QDateTime m_lastVerifierObservedUtc;
    FrontierCounterRateWindow m_verifierRateWindow{5000, 500};
    std::optional<double> m_lastVerifierRate;
    bool m_lastVerifierStale{false};
    QString m_lastVerifierError;
    QString m_resourceTelemetryPath;
    bool m_resourceTelemetryConfigured{false};
    QString m_targetCurvePath;
    bool m_targetCurveConfigured{false};
    QString m_gpuControllerConfigPath;
    bool m_gpuControllerConfigured{false};
    QString m_deviceControlSidecarDir;
    bool m_deviceControlSidecarConfigured{false};
    QString m_exactReceiptDir;
    bool m_exactReceiptDirConfigured{false};
    QHash<QString, FrontierDeviceControlSidecar::Request> m_pendingDeviceControls;
    QString m_screenshotPath;
    QString m_evidencePath;
    bool m_exitAfterScreenshot{false};
    int m_qaCaptureDelayMs{0};
    bool m_captureDone{false};
    bool m_evidenceWritten{false};
};

struct LegacyR4MiningConnection {
    bool poolMode{false};
    QString host;
    int port{0};
    QString user;
    QString password;
    QString label;
};

enum class BenchmarkGpuSlot { None, Primary, Auxiliary };

class LegacyR4Window final : public QMainWindow
{
public:
    explicit LegacyR4Window(QString applicationDirectory,
                            QString externalPrimaryJournal = {},
                            QString externalPrimaryGpuUuid = {},
                            QString externalAuxiliaryJournal = {},
                            QString externalAuxiliaryGpuUuid = {})
        : m_applicationDirectory(std::move(applicationDirectory)),
          m_canvas(new ObservatoryCanvas(QString{}, this, true))
    {
        m_externalGpuAttachReadOnly = !externalPrimaryJournal.isEmpty();
        const QString userData = QStandardPaths::writableLocation(
            QStandardPaths::AppLocalDataLocation);
        m_gapHistoryPath = QDir(userData).filePath(
            QStringLiteral("history/exact-gaps-v1.jsonl"));
        m_difficultyDiagnosticPath = QDir(userData).filePath(
            QStringLiteral("logs/difficulty-backfill-v1.jsonl"));
        setWindowTitle(qEnvironmentVariable("GAPMINER_CROSSCOIN_TEST") == QLatin1String("X010")
            ? QStringLiteral("GAPCOIN · X010 TEST · NOT PROMOTED")
            : QStringLiteral("GapMiner Horizon — Gapcoin 0.16.3"));
        setWindowIcon(QIcon(QStringLiteral(":/frontier/app-icon.png")));
        resize(1280, 768);
        setMinimumSize(1080, 680);
        m_tabs = new QTabWidget(this);
        m_tabs->setDocumentMode(true);
        m_tabs->tabBar()->hide();
        m_tabs->setStyleSheet(QStringLiteral(
            "QTabWidget::pane{border:0;background:#02131a;}"));
        auto* miningPageWithClock=new QWidget(m_tabs);
        auto* miningClockLayout=new QVBoxLayout(miningPageWithClock);
        miningClockLayout->setContentsMargins(0,0,0,0);miningClockLayout->setSpacing(0);
        miningClockLayout->addWidget(new HorizonMiningClockStrip("gapcoin",[this]{return horizonMiningWorkers({m_miner.processId(),m_cpuMiner.processId(),m_auxGpuMiner.processId()});},miningPageWithClock));
        // Layout owns the viewport; rendering adapts to it without scrolling.
        m_canvas->setMinimumHeight(0);m_canvas->setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
        miningClockLayout->addWidget(m_canvas,1);
        m_tabs->addTab(miningPageWithClock, QStringLiteral("MINING"));
        m_configPage = buildConfigurationPage();
        m_tabs->addTab(m_configPage, QStringLiteral("CONFIG"));
        m_poolPage = new PoolWorkspace(this);
        m_poolPage->setProfilesChangedCallback([this] {
            // The next asynchronous resource sample rebuilds route choices.
            m_resourceRouteSignature.clear();
        });
        m_tabs->addTab(m_poolPage, QStringLiteral("POOL"));
        m_benchmarkPage = new BenchmarkWorkspace(this);
        const QString benchmarkReceiptRoot = QDir(userData).filePath(
            QStringLiteral("benchmark/receipts-v1"));
        QDir().mkpath(benchmarkReceiptRoot);
        m_benchmarkRunner = new LegacyBenchmarkRunner(
            {QDir(m_applicationDirectory).filePath(QStringLiteral("miner/cpu-crt-bench.exe")),
             QDir(m_applicationDirectory).filePath(QStringLiteral("miner/gpu-crt-bench.exe")),
             QDir(m_applicationDirectory).filePath(
                 QStringLiteral("crt/crt-22m-512s-761-verified.txt")),
             benchmarkReceiptRoot,
             70,
             1500,
             QDir(m_applicationDirectory).filePath(
                 QStringLiteral("miner/e03d-rns-c3b-bench.exe")),
             QDir(m_applicationDirectory).filePath(
                 QStringLiteral("miner/rns-fixtures/c0-fixture.bin")),
             QDir(m_applicationDirectory).filePath(
                 QStringLiteral("miner/rns-fixtures/c1-fixture.bin")),
             QDir(m_applicationDirectory).filePath(
                 QStringLiteral("miner/rns-fixtures/c2-fixture.bin"))},
            this);
        m_benchmarkRunner->setProgressCallback(
            [this](const BenchmarkProgress& progress) {
                m_benchmarkPage->updateProgress(progress);
            });
        m_benchmarkRunner->setCallbacks(
            [this](const BenchmarkResult& result, const QString&) {
                QString error;
                if (!m_benchmarkPage->completeFromBackend(result, error)) {
                    m_benchmarkPage->failFromBackend(
                        QStringLiteral("Benchmark receipt rejected: %1").arg(error));
                }
                restoreGpuAfterBenchmark();
            },
            [this](const QString& reason, const QString&) {
                m_benchmarkPage->failFromBackend(reason);
                restoreGpuAfterBenchmark();
            });
        m_benchmarkPage->setCallbacks(
            [this](const BenchmarkRequest& request, QString& error) {
                return startManagedBenchmark(request, error);
            },
            [this] { stopManagedBenchmark(); });
        m_tabs->addTab(m_benchmarkPage, QStringLiteral("BENCHMARK"));
        m_gapSciencePage = new BlockchainScienceWorkspace(this);
        if (!m_walletDataDirectory.isEmpty()) {
            m_gapSciencePage->setBlocksDirectory(
                QDir(m_walletDataDirectory).filePath(QStringLiteral("blocks")));
        }
        m_tabs->addTab(m_gapSciencePage, QStringLiteral("GAP SCIENCE"));
        m_archiveExportPage = new ArchiveExportWorkspace(this);
        m_archiveExportPage->setDiscovererInput(m_discovererInput);
        m_archiveReceiptDirectory = QDir(userData).filePath(
            QStringLiteral("archive-export/receipts-v1"));
        const int archiveTabIndex = m_tabs->addTab(
            m_archiveExportPage, QStringLiteral("ARCHIVE & EXPORT"));
        m_riecoinCudaPage = new RiecoinCudaWorkspace(m_applicationDirectory, this);
        connect(m_tabs, &QTabWidget::currentChanged, this,
                [this, archiveTabIndex](int index) {
            if (index != archiveTabIndex || m_externalGpuAttachReadOnly ||
                m_archiveInitializationScheduled) {
                return;
            }
            m_archiveInitializationScheduled = true;
            // Archive inventory/backfill is not part of mining startup.  Run
            // it only when the operator explicitly opens the archive page.
            QTimer::singleShot(0, this, [this] {
                initializeArchiveExportWorkspace();
            });
        });

        auto* shell = new QWidget(this);
        auto* shellLayout = new QVBoxLayout(shell);
        shellLayout->setContentsMargins(0, 0, 0, 0);
        shellLayout->setSpacing(0);

        auto* coinNavigation = new QFrame(shell);
        coinNavigation->setObjectName(QStringLiteral("horizonCoinNavigation"));
        coinNavigation->setFixedHeight(43);
        auto* coinNavigationLayout = new QHBoxLayout(coinNavigation);
        coinNavigationLayout->setContentsMargins(14, 5, 14, 5);
        coinNavigationLayout->setSpacing(8);
        auto* coinGroup = new QButtonGroup(coinNavigation);
        coinGroup->setExclusive(true);
        auto* gapcoinButton = new HorizonCoinStatusButton(QStringLiteral("GAPCOIN\nPRIME GAP SEARCH"), coinNavigation);
        auto* riecoinButton = new HorizonCoinStatusButton(QStringLiteral("RIECOIN\nCONSTELLATION SEARCH"), coinNavigation);
        auto* primecoinButton = new HorizonCoinStatusButton(QStringLiteral("PRIMECOIN\nPRIME CHAIN SEARCH"), coinNavigation);
        for (QPushButton* button : {gapcoinButton, riecoinButton, primecoinButton}) {
            button->setCheckable(true);
            button->setCursor(Qt::PointingHandCursor);
            coinNavigationLayout->addWidget(button);
        }
        coinNavigationLayout->addStretch(1);
        coinGroup->addButton(gapcoinButton, 0);
        coinGroup->addButton(riecoinButton, 1);
        coinGroup->addButton(primecoinButton, 2);
        gapcoinButton->setChecked(true);
        coinNavigation->setStyleSheet(QStringLiteral(
            "QFrame#horizonCoinNavigation{background:#01070b;border-bottom:1px solid #123740;}"
            "QPushButton{min-width:210px;background:#03151c;color:#78b9c6;"
            "border:1px solid #123e49;border-radius:9px;padding:2px 14px;text-align:left;"
            "font-family:monospace;font-size:8px;font-weight:700;}"
            "QPushButton:hover{background:#08252d;color:#e5fffb;border-color:#31808a;}"
            "QPushButton:checked{background:#0a3535;color:#69efc5;"
            "border:1px solid #69efc5;border-left:5px solid #ffad4a;}"));

        auto* gapcoinSpace = new QWidget(shell);
        auto* gapcoinSpaceLayout = new QVBoxLayout(gapcoinSpace);
        gapcoinSpaceLayout->setContentsMargins(0, 0, 0, 0);
        gapcoinSpaceLayout->setSpacing(0);
        auto* navigation=HorizonCoinNavigation(m_tabs,{
            {"01  MINING","LIVE SEARCH"},{"02  CONFIG","WALLET + ENGINES"},
            {"03  POOL","SHARED ORBIT"},{"04  BENCHMARK","HARDWARE LAB"},
            {"05  GAP SCIENCE","CHAIN LENS"},{"06  ARCHIVE","PROOF + EXPORT"}},shell);
        gapcoinSpaceLayout->addWidget(navigation);
        gapcoinSpaceLayout->addWidget(m_tabs, 1);
        m_coinSpaces = new QStackedWidget(shell);
        m_coinSpaces->addWidget(gapcoinSpace);
        m_coinSpaces->addWidget(m_riecoinCudaPage);
        auto* primecoinSpace=new PrimecoinWorkspace(m_coinSpaces);
        m_coinSpaces->addWidget(primecoinSpace);
        gapcoinButton->bind([this]{return m_canvas->miningCardStates();});
        riecoinButton->bind([this]{return m_riecoinCudaPage->property("miningCardStates").toList();});
        primecoinButton->bind([primecoinSpace]{return primecoinSpace->miningCardStates();});
        connect(gapcoinButton, &QPushButton::clicked, this,
                [this] { m_coinSpaces->setCurrentIndex(0); });
        connect(riecoinButton, &QPushButton::clicked, this,
                [this] { m_coinSpaces->setCurrentIndex(1); });
        connect(primecoinButton, &QPushButton::clicked, this,
                [this] { m_coinSpaces->setCurrentIndex(2); });
        connect(m_coinSpaces, &QStackedWidget::currentChanged, coinNavigation,
                [coinGroup](int index) {
            if (QAbstractButton* button = coinGroup->button(index)) button->setChecked(true);
        });
        if (qEnvironmentVariableIntValue("HORIZON_RIECOIN_QA_SPACE") == 1) {
            m_coinSpaces->setCurrentIndex(1);
            riecoinButton->setChecked(true);
        } else if (qEnvironmentVariableIntValue("HORIZON_PRIMECOIN_QA_SPACE") == 1) {
            m_coinSpaces->setCurrentIndex(2);
            primecoinButton->setChecked(true);
        }
        shellLayout->addWidget(coinNavigation);
        shellLayout->addWidget(m_coinSpaces, 1);
        setCentralWidget(shell);
        // External attach replays the two live canonical journals.  Loading
        // years of persistent graph history synchronously here can delay the
        // first HWND by minutes; the history remains durable and untouched.
        if (!m_externalGpuAttachReadOnly) {
            // Bootstrap history in bounded GUI slices.  The archive remains
            // lossless, but no single million-line read is allowed to block
            // the first frame or the telemetry timers.
            QTimer::singleShot(3000, this, [this] { loadPersistentGapHistory(); });
        }
        // Persisted results are the useful default when no new run is active.
        // Time presets remain orthogonal and never change this choice.
        m_canvas->setQaGraphState(true, 0);
        m_difficultyRequestTimer.setSingleShot(true);
        m_difficultyRequestTimer.setInterval(450);
        connect(&m_difficultyRequestTimer, &QTimer::timeout, this,
                [this] { startDifficultyBackfill(); });
        m_canvas->setLegacyDifficultyRangeHandler(
            [this](qint64 minimumUtcMs, qint64 maximumUtcMs) {
                if (maximumUtcMs <= minimumUtcMs) return;
                m_requestedDifficultyMinMs = minimumUtcMs;
                m_requestedDifficultyMaxMs = maximumUtcMs;
                m_difficultyRequestTimer.start();
            });
        m_rpcNetwork = new QNetworkAccessManager(this);
        m_difficultyBackfillTimeout.setSingleShot(true);
        m_difficultyBackfillTimeout.setInterval(35000);
        connect(&m_difficultyBackfillTimeout, &QTimer::timeout, this, [this] {
            failDifficultyBackfill(m_difficultyGeneration,
                                   QStringLiteral("JSON-RPC backfill exceeded 35 seconds"));
        });
        m_miner.setProcessChannelMode(QProcess::MergedChannels);
        connect(&m_miner, &QProcess::started, this, [this] {
            m_snapshot.authoritative = true;
            m_snapshot.stale = false;
            m_snapshot.terminalSealed = false;
            m_snapshot.state = QStringLiteral("starting");
            m_snapshot.sequence = ++m_sequence;
            m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setTelemetrySnapshot(m_snapshot);
            if (!m_primaryControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_primaryControlDeviceId,
                                               m_primaryControlRequestId, true,
                                               m_snapshot.engineId.contains(
                                                   QStringLiteral("diamond"), Qt::CaseInsensitive)
                                                   ? QStringLiteral("DIAMOND NETWORK PROCESS STARTED")
                                                   : QStringLiteral("R4 PROCESS STARTED"));
                m_primaryControlRequestId.clear();
            }
            if (m_snapshot.engineId.contains(QStringLiteral("diamond"),
                                             Qt::CaseInsensitive)) {
                if (m_diamondStatus) m_diamondStatus->setText(
                    QStringLiteral("PRIMARY DIAMOND LANE STARTED · AWAITING FIRST TEMPLATE TELEMETRY"));
                if (m_diamondStart) m_diamondStart->setEnabled(false);
                if (m_diamondStop) m_diamondStop->setEnabled(true);
            }
            completeBenchmarkRestore(BenchmarkGpuSlot::Primary);
        });
        connect(&m_miner, &QProcess::readyReadStandardOutput, this, [this] {
            m_pendingOutput += m_miner.readAllStandardOutput();
            while (true) {
                const qsizetype newline = m_pendingOutput.indexOf('\n');
                if (newline < 0) break;
                const QByteArray rawLine = m_pendingOutput.left(newline);
                m_pendingOutput.remove(0, newline + 1);
                consumeLine(QString::fromUtf8(rawLine).trimmed());
            }
        });
        connect(&m_miner, &QProcess::errorOccurred, this,
                [this](QProcess::ProcessError processError) {
            if (processError == QProcess::FailedToStart) {
                failBenchmarkRestore(BenchmarkGpuSlot::Primary, m_miner.errorString());
            }
            if (m_stopping) return;
            const bool failedToStart = processError == QProcess::FailedToStart;
            const bool crashed = processError == QProcess::Crashed;
            const QString failure = failedToStart
                ? QStringLiteral("R4 ENGINE FAILED TO START")
                : (crashed ? QStringLiteral("R4 ENGINE CRASHED")
                           : QStringLiteral("R4 ENGINE PROCESS ERROR"));
            if (!m_primaryControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_primaryControlDeviceId,
                                               m_primaryControlRequestId, false,
                                               QStringLiteral("%1 · %2")
                                                   .arg(failure, m_miner.errorString()));
                m_primaryControlRequestId.clear();
            }
            m_snapshot.authoritative = false;
            m_snapshot.stale = true;
            m_snapshot.state = QStringLiteral("failed");
            m_snapshot.message = QStringLiteral("%1 · %2")
                                     .arg(failure, m_miner.errorString());
            m_snapshot.sequence = ++m_sequence;
            m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setTelemetrySnapshot(m_snapshot);
            // Process failures are represented by the card and the durable run
            // log.  A modal dialog used to claim that a running miner "could
            // not start" after QProcess::Crashed, repeatedly taking control of
            // the desktop while the card remained misleadingly ON.
        });
        connect(&m_miner, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
                [this](int exitCode, QProcess::ExitStatus status) {
            m_pendingOutput += m_miner.readAllStandardOutput();
            if (!m_pendingOutput.trimmed().isEmpty()) {
                const QList<QByteArray> tail = m_pendingOutput.split('\n');
                for (const QByteArray& line : tail) {
                    if (!line.trimmed().isEmpty()) {
                        consumeLine(QString::fromUtf8(line).trimmed());
                    }
                }
            }
            m_pendingOutput.clear();
            drainResultJournal();
            m_snapshot.sequence = ++m_sequence;
            m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_snapshot.authoritative = false;
            m_snapshot.stale = false;
            m_snapshot.state = m_stopping || (exitCode == 0 && status == QProcess::NormalExit)
                ? QStringLiteral("stopped") : QStringLiteral("failed");
            m_snapshot.terminalSealed = true;
            const bool diamondLane = m_snapshot.engineId.contains(
                QStringLiteral("diamond"), Qt::CaseInsensitive);
            m_snapshot.message = QStringLiteral("%1 engine exited with code %2")
                .arg(diamondLane ? QStringLiteral("Diamond network")
                                 : QStringLiteral("R4"))
                .arg(exitCode);
            m_snapshot.rateRowsPerSecond.reset();
            m_snapshot.e2eWindowPositionsPerSecond.reset();
            m_snapshot.e2ePositionsPerSecond.reset();
            m_snapshot.gapPairsTestedPerSecond.reset();
            m_snapshot.powmPerSecond.reset();
             m_canvas->setTelemetrySnapshot(m_snapshot);
            if (!m_primaryControlRequestId.isEmpty()) {
                const bool cleanStop = m_stopping ||
                    (exitCode == 0 && status == QProcess::NormalExit);
                m_canvas->resolveDeviceControl(m_primaryControlDeviceId,
                                               m_primaryControlRequestId, cleanStop,
                                               cleanStop
                                                   ? QStringLiteral("R4 PROCESS STOPPED")
                                                   : m_snapshot.message);
                m_primaryControlRequestId.clear();
            }
            m_stopping = false;
            if (diamondLane) {
                const bool siblingLive = m_auxGpuMiner.state() != QProcess::NotRunning &&
                    m_auxGpuSnapshot.engineId.contains(
                        QStringLiteral("diamond"), Qt::CaseInsensitive);
                if (m_diamondStart) m_diamondStart->setEnabled(
                    diamondModeSelected() && !siblingLive);
                if (m_diamondStop) m_diamondStop->setEnabled(siblingLive);
                if (m_diamondStatus) m_diamondStatus->setText(
                    siblingLive ? QStringLiteral("PRIMARY STOPPED · SECOND DIAMOND LANE ACTIVE")
                                : m_snapshot.message.toUpper());
            }
            m_log.flush();
            m_log.close();
            QTimer::singleShot(0, this, [this] {
                launchPendingBenchmarkAfterMinerStop(BenchmarkGpuSlot::Primary);
            });
         });
        m_cpuMiner.setProcessChannelMode(QProcess::MergedChannels);
        connect(&m_cpuMiner, &QProcess::readyReadStandardOutput, this, [this] {
            m_cpuPendingOutput += m_cpuMiner.readAllStandardOutput();
            while (true) {
                const qsizetype newline = m_cpuPendingOutput.indexOf('\n');
                if (newline < 0) break;
                const QByteArray rawLine = m_cpuPendingOutput.left(newline);
                m_cpuPendingOutput.remove(0, newline + 1);
                consumeCpuMinerLine(QString::fromUtf8(rawLine).trimmed());
            }
        });
        connect(&m_cpuMiner, &QProcess::started, this, [this] {
#ifdef Q_OS_WIN
            const HANDLE process = OpenProcess(PROCESS_SET_INFORMATION |
                                                   PROCESS_QUERY_LIMITED_INFORMATION,
                                               FALSE,
                                               static_cast<DWORD>(m_cpuMiner.processId()));
            const bool affinityApplied = process != nullptr && m_cpuAffinityMask != 0 &&
                SetProcessAffinityMask(process, m_cpuAffinityMask) != FALSE;
            if (process != nullptr) CloseHandle(process);
            if (!affinityApplied) {
                m_cpuStopping = true;
                if (!requestNativeGapcoinStop(m_cpuMiner)) m_cpuMiner.kill();
                if (!m_cpuControlRequestId.isEmpty()) {
                    m_canvas->resolveDeviceControl(
                        m_cpuControlDeviceId, m_cpuControlRequestId, false,
                        QStringLiteral("CPU SOCKET AFFINITY COULD NOT BE APPLIED"));
                    m_cpuControlRequestId.clear();
                }
                return;
            }
#endif
            m_cpuSnapshot.authoritative = true;
            m_cpuSnapshot.stale = false;
            m_cpuSnapshot.terminalSealed = false;
            m_cpuSnapshot.state = QStringLiteral("starting");
            m_cpuSnapshot.sequence = ++m_cpuSequence;
            m_cpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
            if (!m_cpuControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_cpuControlDeviceId, m_cpuControlRequestId,
                                               true, QStringLiteral("CPU-CRT PROCESS STARTED"));
                m_cpuControlRequestId.clear();
            }
        });
        connect(&m_cpuMiner, &QProcess::errorOccurred, this,
                [this](QProcess::ProcessError processError) {
            if (m_cpuStopping) return;
            const QString failure = processError == QProcess::FailedToStart
                ? QStringLiteral("CPU-CRT ENGINE FAILED TO START")
                : (processError == QProcess::Crashed
                       ? QStringLiteral("CPU-CRT ENGINE CRASHED")
                       : QStringLiteral("CPU-CRT ENGINE PROCESS ERROR"));
            if (!m_cpuControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_cpuControlDeviceId, m_cpuControlRequestId,
                                               false, QStringLiteral("%1 · %2")
                                                          .arg(failure, m_cpuMiner.errorString()));
                m_cpuControlRequestId.clear();
            }
            m_cpuSnapshot.authoritative = false;
            m_cpuSnapshot.stale = true;
            m_cpuSnapshot.state = QStringLiteral("failed");
            m_cpuSnapshot.message = QStringLiteral("%1 · %2")
                                        .arg(failure, m_cpuMiner.errorString());
            m_cpuSnapshot.sequence = ++m_cpuSequence;
            m_cpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
        });
        connect(&m_cpuMiner, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
                [this](int exitCode, QProcess::ExitStatus status) {
            m_cpuPendingOutput += m_cpuMiner.readAllStandardOutput();
            if (!m_cpuPendingOutput.trimmed().isEmpty()) {
                const QList<QByteArray> tail = m_cpuPendingOutput.split('\n');
                for (const QByteArray& line : tail) {
                    if (!line.trimmed().isEmpty())
                        consumeCpuMinerLine(QString::fromUtf8(line).trimmed());
                }
            }
            m_cpuPendingOutput.clear();
            drainCpuResultJournal();
            const bool cleanStop = m_cpuStopping ||
                (exitCode == 0 && status == QProcess::NormalExit);
            m_cpuSnapshot.authoritative = false;
            m_cpuSnapshot.stale = false;
            m_cpuSnapshot.terminalSealed = true;
            m_cpuSnapshot.state = cleanStop ? QStringLiteral("stopped")
                                            : QStringLiteral("failed");
            m_cpuSnapshot.message = QStringLiteral("CPU-CRT engine exited with code %1")
                                        .arg(exitCode);
            m_cpuSnapshot.sequence = ++m_cpuSequence;
            m_cpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
            if (!m_cpuControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_cpuControlDeviceId, m_cpuControlRequestId,
                                               cleanStop, cleanStop
                                                   ? QStringLiteral("CPU-CRT PROCESS STOPPED")
                                                   : m_cpuSnapshot.message);
                m_cpuControlRequestId.clear();
            }
            m_cpuStopping = false;
            m_cpuLog.close();
        });
        m_auxGpuMiner.setProcessChannelMode(QProcess::MergedChannels);
        connect(&m_auxGpuMiner, &QProcess::readyReadStandardOutput, this, [this] {
            m_auxGpuPendingOutput += m_auxGpuMiner.readAllStandardOutput();
            while (true) {
                const qsizetype newline = m_auxGpuPendingOutput.indexOf('\n');
                if (newline < 0) break;
                const QByteArray rawLine = m_auxGpuPendingOutput.left(newline);
                m_auxGpuPendingOutput.remove(0, newline + 1);
                consumeAuxGpuLine(QString::fromUtf8(rawLine).trimmed());
            }
        });
        connect(&m_auxGpuMiner, &QProcess::started, this, [this] {
            m_auxGpuSnapshot.authoritative = true;
            m_auxGpuSnapshot.stale = false;
            m_auxGpuSnapshot.terminalSealed = false;
            m_auxGpuSnapshot.state = QStringLiteral("starting");
            m_auxGpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
            if (!m_auxGpuControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_auxGpuUuid, m_auxGpuControlRequestId,
                                               true,
                                               m_auxGpuSnapshot.engineId.contains(
                                                   QStringLiteral("diamond"), Qt::CaseInsensitive)
                                                   ? QStringLiteral("DIAMOND NETWORK PROCESS STARTED")
                                                   : QStringLiteral("GPU-CRT PROCESS STARTED"));
                m_auxGpuControlRequestId.clear();
            }
            if (m_auxGpuSnapshot.engineId.contains(QStringLiteral("diamond"),
                                                   Qt::CaseInsensitive) && m_diamondStatus) {
                m_diamondStatus->setText(
                    QStringLiteral("TWO DIAMOND NETWORK LANES STARTED · AWAITING TELEMETRY"));
            }
            completeBenchmarkRestore(BenchmarkGpuSlot::Auxiliary);
        });
        connect(&m_auxGpuMiner, &QProcess::errorOccurred, this,
                [this](QProcess::ProcessError processError) {
            if (processError == QProcess::FailedToStart) {
                failBenchmarkRestore(BenchmarkGpuSlot::Auxiliary,
                                     m_auxGpuMiner.errorString());
            }
            if (m_auxGpuStopping) return;
            const QString failure = processError == QProcess::FailedToStart
                ? QStringLiteral("GPU-CRT ENGINE FAILED TO START")
                : (processError == QProcess::Crashed
                       ? QStringLiteral("GPU-CRT ENGINE CRASHED")
                       : QStringLiteral("GPU-CRT ENGINE PROCESS ERROR"));
            m_auxGpuSnapshot.authoritative = false;
            m_auxGpuSnapshot.stale = true;
            m_auxGpuSnapshot.state = QStringLiteral("failed");
            m_auxGpuSnapshot.message = QStringLiteral("%1 · %2")
                                           .arg(failure, m_auxGpuMiner.errorString());
            m_auxGpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
            if (!m_auxGpuControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_auxGpuUuid, m_auxGpuControlRequestId,
                                               false, m_auxGpuSnapshot.message);
                m_auxGpuControlRequestId.clear();
            }
        });
        connect(&m_auxGpuMiner,
                qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
                [this](int exitCode, QProcess::ExitStatus status) {
            m_auxGpuPendingOutput += m_auxGpuMiner.readAllStandardOutput();
            if (!m_auxGpuPendingOutput.trimmed().isEmpty()) {
                const QList<QByteArray> tail = m_auxGpuPendingOutput.split('\n');
                for (const QByteArray& line : tail) {
                    if (!line.trimmed().isEmpty())
                        consumeAuxGpuLine(QString::fromUtf8(line).trimmed());
                }
            }
            m_auxGpuPendingOutput.clear();
            drainAuxGpuResultJournal();
            const bool cleanStop = m_auxGpuStopping ||
                (exitCode == 0 && status == QProcess::NormalExit);
            m_auxGpuSnapshot.authoritative = false;
            m_auxGpuSnapshot.stale = false;
            m_auxGpuSnapshot.terminalSealed = true;
            m_auxGpuSnapshot.state = cleanStop ? QStringLiteral("stopped")
                                               : QStringLiteral("failed");
            const bool diamondLane = m_auxGpuSnapshot.engineId.contains(
                QStringLiteral("diamond"), Qt::CaseInsensitive);
            m_auxGpuSnapshot.message = QStringLiteral("%1 engine exited with code %2")
                .arg(diamondLane ? QStringLiteral("Diamond network")
                                 : QStringLiteral("GPU-CRT"))
                .arg(exitCode);
            m_auxGpuSnapshot.rateRowsPerSecond.reset();
            m_auxGpuSnapshot.e2eWindowPositionsPerSecond.reset();
            m_auxGpuSnapshot.e2ePositionsPerSecond.reset();
            m_auxGpuSnapshot.gapPairsTestedPerSecond.reset();
            m_auxGpuSnapshot.powmPerSecond.reset();
            m_auxGpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
            if (!m_auxGpuControlRequestId.isEmpty()) {
                m_canvas->resolveDeviceControl(m_auxGpuUuid, m_auxGpuControlRequestId,
                                               cleanStop, m_auxGpuSnapshot.message);
                m_auxGpuControlRequestId.clear();
            }
            m_auxGpuStopping = false;
            if (diamondLane) {
                const bool primaryLive = m_miner.state() != QProcess::NotRunning &&
                    m_snapshot.engineId.contains(QStringLiteral("diamond"),
                                                 Qt::CaseInsensitive);
                if (m_diamondStart) m_diamondStart->setEnabled(
                    diamondModeSelected() && !primaryLive);
                if (m_diamondStop) m_diamondStop->setEnabled(primaryLive);
                if (m_diamondStatus) m_diamondStatus->setText(
                    primaryLive ? QStringLiteral("SECOND LANE STOPPED · PRIMARY DIAMOND ACTIVE")
                                : m_auxGpuSnapshot.message.toUpper());
            }
            m_auxGpuLog.close();
            QTimer::singleShot(0, this, [this] {
                launchPendingBenchmarkAfterMinerStop(BenchmarkGpuSlot::Auxiliary);
            });
        });
        m_resultJournalTimer.setInterval(250);
        connect(&m_resultJournalTimer, &QTimer::timeout, this,
                [this] {
                    drainResultJournal();
                    drainCpuResultJournal();
                    drainAuxGpuResultJournal();
                });
        m_resultJournalTimer.start();
        if (!externalPrimaryJournal.isEmpty()) {
            attachExternalGpuJournals(
                std::move(externalPrimaryJournal),
                std::move(externalPrimaryGpuUuid),
                std::move(externalAuxiliaryJournal),
                std::move(externalAuxiliaryGpuUuid));
        }
        const QString programFiles = qEnvironmentVariable("ProgramFiles");
        const QStringList cliCandidates{
            qEnvironmentVariable("GAPMINER_R4_WALLET_CLI"),
            QDir(programFiles).filePath(QStringLiteral("Gapcoin/daemon/gapcoin-cli.exe")),
            QDir(m_applicationDirectory).filePath(QStringLiteral("wallet/gapcoin-cli.exe"))};
        for (const QString& candidate : cliCandidates) {
            if (!candidate.isEmpty() && QFileInfo(candidate).isExecutable()) {
                m_walletCliPath = QFileInfo(candidate).absoluteFilePath();
                break;
            }
        }
        m_networkProbe.setProcessChannelMode(QProcess::SeparateChannels);
        connect(&m_networkProbe, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
                [this](int exitCode, QProcess::ExitStatus status) {
            if (status != QProcess::NormalExit || exitCode != 0) return;
            QJsonParseError error;
            const QJsonDocument document = QJsonDocument::fromJson(
                m_networkProbe.readAllStandardOutput().trimmed(), &error);
            if (error.error != QJsonParseError::NoError || !document.isObject()) return;
            const QJsonObject info = document.object();
            const QDateTime rpcObservedUtc = QDateTime::currentDateTimeUtc();
            m_canvas->markLegacyRpcSuccess(rpcObservedUtc);
            const double networkPps = info.value(QStringLiteral("networkprimesps")).toDouble();
            const double difficulty = info.value(QStringLiteral("difficulty")).toDouble();
            const QJsonValue blocksValue = info.value(QStringLiteral("blocks"));
            const std::optional<double> validNetworkPps =
                std::isfinite(networkPps) && networkPps >= 0.0
                    ? std::optional<double>(networkPps) : std::nullopt;
            const std::optional<double> validDifficulty =
                std::isfinite(difficulty) && difficulty > 0.0
                    ? std::optional<double>(difficulty) : std::nullopt;
            const std::optional<qulonglong> validBlockHeight =
                blocksValue.isDouble() && blocksValue.toDouble() >= 0.0 &&
                    std::floor(blocksValue.toDouble()) == blocksValue.toDouble()
                    ? std::optional<qulonglong>(
                          static_cast<qulonglong>(blocksValue.toDouble()))
                    : std::nullopt;
            m_canvas->setLegacyNetworkStats(validNetworkPps, validDifficulty,
                                            validBlockHeight);
            if (std::isfinite(networkPps) && networkPps >= 0.0) {
                m_snapshot.raw.insert(QStringLiteral("legacy_network_primesps"), networkPps);
                m_cpuSnapshot.raw.insert(QStringLiteral("legacy_network_primesps"), networkPps);
            }
            if (blocksValue.isDouble()) {
                m_snapshot.raw.insert(QStringLiteral("legacy_block_height"),
                                      blocksValue);
                m_cpuSnapshot.raw.insert(QStringLiteral("legacy_block_height"),
                                         blocksValue);
            }
            if (std::isfinite(difficulty) && difficulty > 0.0) {
                m_snapshot.raw.insert(QStringLiteral("legacy_network_difficulty"), difficulty);
                m_canvas->addLegacyDifficultySample(rpcObservedUtc, difficulty);
            }
            m_canvas->setTelemetrySnapshot(m_snapshot);
            if (m_cpuMiner.state() != QProcess::NotRunning ||
                m_cpuSnapshot.authoritative) {
                m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
            }
        });
        m_networkTimer.setInterval(10000);
        connect(&m_networkTimer, &QTimer::timeout, this, [this] { refreshNetworkStats(); });
        m_networkTimer.start();
        // Resource sampling must never stall the GUI thread.  The former
        // implementation spawned PowerShell every two seconds and then called
        // waitForFinished(8000) from the paint/event thread.  That made the
        // 33 ms animation clock visibly freeze whenever CIM or nvidia-smi was
        // slow.  Keep two persistent asynchronous samplers instead: GPU data
        // at 250 ms through nvidia-smi/NVML and the much slower CIM CPU data at
        // one second.  This timer is only a cheap crash/restart supervisor.
        m_cpuResourceProbe.setProcessChannelMode(QProcess::SeparateChannels);
        m_gpuResourceProbe.setProcessChannelMode(QProcess::SeparateChannels);
        connect(&m_cpuResourceProbe, &QProcess::readyReadStandardOutput, this,
                [this] { consumeCpuResourceOutput(); });
        connect(&m_gpuResourceProbe, &QProcess::readyReadStandardOutput, this,
                [this] { consumeGpuResourceOutput(); });
#ifdef Q_OS_WIN
        connect(&m_cpuResourceProbe, &QProcess::started, this,
                [this] { bindResourceProbeToLifetimeJob(m_cpuResourceProbe, "CPU"); });
        connect(&m_gpuResourceProbe, &QProcess::started, this,
                [this] { bindResourceProbeToLifetimeJob(m_gpuResourceProbe, "GPU"); });
#endif
        m_resourceTimer.setInterval(2000);
        connect(&m_resourceTimer, &QTimer::timeout, this,
                [this] { ensureResourceProbes(); });
        m_resourceTimer.start();
        m_resourcePublishTimer.setInterval(250);
        connect(&m_resourcePublishTimer,&QTimer::timeout,this,[this]{
            if(m_resourceDirty){m_resourceDirty=false;publishLocalResources(250.0);}
        });
        m_resourcePublishTimer.start();
        m_canvas->setDeviceControlHandler([this](const FrontierDeviceControlCommand& command) {
            // Every GPU card now uses the same wallet/template-bound process
            // slots.  Diamond is a telemetry and algorithm profile on top of
            // the proven Golden work/stale/submission chain, not a detached
            // fixed-domain launcher.
            LegacyR4MiningConnection connection;
            if (command.enabled) {
                QString routeError;
                if (!resolveResourceConnection(command.deviceId, connection, routeError)) {
                    const bool poolRoute = m_resourceRouteTarget.value(
                        command.deviceId, QStringLiteral("solo")) == QLatin1String("pool");
                    if (m_tabs) m_tabs->setCurrentWidget(
                        poolRoute && m_poolPage ? static_cast<QWidget*>(m_poolPage)
                                                : m_configPage);
                    m_canvas->resolveDeviceControl(command.deviceId, command.requestId,
                                                   false, routeError);
                    return;
                }
            }
            if (command.budgetKind == FrontierDeviceBudgetKind::CpuThreads) {
                m_cpuControlRequestId = command.requestId;
                m_cpuControlDeviceId = command.deviceId;
                const bool primaryCpuLive = m_miner.state() != QProcess::NotRunning &&
                    !m_gpuMode;
                if (command.enabled) {
                    if (primaryCpuLive) {
                        m_canvas->resolveDeviceControl(command.deviceId, command.requestId,
                                                       true, QStringLiteral("CPU-CRT ALREADY ON"));
                        m_cpuControlRequestId.clear();
                        return;
                    }
                    if (m_cpuMiner.state() != QProcess::NotRunning) {
                        const bool sameSocket = m_cpuActiveDeviceId.compare(
                            command.deviceId, Qt::CaseInsensitive) == 0;
                        m_canvas->resolveDeviceControl(
                            command.deviceId, command.requestId, sameSocket,
                            sameSocket ? QStringLiteral("THIS CPU SOCKET IS ALREADY ON")
                                       : QStringLiteral("ANOTHER CPU SOCKET WORKER IS ACTIVE"));
                        m_cpuControlRequestId.clear();
                        return;
                    }
                    QString error;
                    if (!startCpuWorker(command.deviceId, connection, error)) {
                        m_canvas->resolveDeviceControl(command.deviceId, command.requestId,
                                                       false, error);
                        m_cpuControlRequestId.clear();
                    }
                } else if (primaryCpuLive) {
                    stopPrimaryMiner();
                    m_canvas->resolveDeviceControl(command.deviceId, command.requestId, true,
                                                   QStringLiteral("CPU-CRT PROCESS STOPPED"));
                    m_cpuControlRequestId.clear();
                } else if (m_cpuMiner.state() == QProcess::NotRunning ||
                           m_cpuActiveDeviceId.compare(command.deviceId,
                                                       Qt::CaseInsensitive) != 0) {
                    m_canvas->resolveDeviceControl(command.deviceId, command.requestId, true,
                                                   QStringLiteral("CPU-CRT ALREADY OFF"));
                    m_cpuControlRequestId.clear();
                } else {
                    stopCpuWorker(false);
                }
                return;
            }
            if (!command.deviceId.startsWith(QStringLiteral("GPU-"),
                                             Qt::CaseInsensitive)) {
                m_canvas->resolveDeviceControl(command.deviceId, command.requestId, false,
                                               QStringLiteral("INVALID GPU UUID"));
                return;
            }
            if (m_externalGpuAttachReadOnly &&
                (m_snapshot.gpuUuid.compare(command.deviceId, Qt::CaseInsensitive) == 0 ||
                 m_auxGpuUuid.compare(command.deviceId, Qt::CaseInsensitive) == 0)) {
                m_canvas->resolveDeviceControl(
                    command.deviceId, command.requestId, false,
                    QStringLiteral("EXTERNAL MINER ATTACHED READ-ONLY"));
                return;
            }
            if (gpuUuidLeased(command.deviceId)) {
                m_canvas->resolveDeviceControl(
                    command.deviceId, command.requestId, false,
                    QStringLiteral("GPU IS LEASED BY THE HORIZON HARDWARE LAB"));
                return;
            }
            const bool primarySame = m_miner.state() != QProcess::NotRunning && m_gpuMode &&
                m_snapshot.gpuUuid.compare(command.deviceId, Qt::CaseInsensitive) == 0;
            const bool auxiliarySame = m_auxGpuMiner.state() != QProcess::NotRunning &&
                m_auxGpuUuid.compare(command.deviceId, Qt::CaseInsensitive) == 0;
            if (!command.enabled) {
                if (primarySame) {
                    m_primaryControlRequestId = command.requestId;
                    m_primaryControlDeviceId = command.deviceId;
                    stopPrimaryMiner(false);
                } else if (auxiliarySame) {
                    m_auxGpuControlRequestId = command.requestId;
                    stopAuxGpuWorker(false);
                } else {
                    m_canvas->resolveDeviceControl(command.deviceId, command.requestId, true,
                                                   QStringLiteral("THIS GPU IS ALREADY OFF"));
                }
                return;
            }
            if (primarySame || auxiliarySame) {
                m_canvas->resolveDeviceControl(
                    command.deviceId, command.requestId, true,
                    diamondModeSelected() ? QStringLiteral("THIS DIAMOND NETWORK LANE IS ALREADY ON")
                                          : QStringLiteral("THIS GPU-CRT ENGINE IS ALREADY ON"));
                return;
            }
            if (m_miner.state() == QProcess::NotRunning) {
                m_primaryControlRequestId = command.requestId;
                m_primaryControlDeviceId = command.deviceId;
                // Bind the process to the physical card that the user clicked;
                // configuration remains an editable default, never a redirect.
                if (!diamondModeSelected()) m_engine->setCurrentIndex(1);
                m_gpuUuid->setText(command.deviceId);
                configureAndStart(connection);
                if (m_miner.state() == QProcess::NotRunning &&
                    !m_primaryControlRequestId.isEmpty()) {
                    m_canvas->resolveDeviceControl(command.deviceId, command.requestId, false,
                                                   diamondModeSelected()
                                                       ? QStringLiteral("DIAMOND NETWORK ENGINE DID NOT START")
                                                       : QStringLiteral("R4 ENGINE DID NOT START"));
                    m_primaryControlRequestId.clear();
                }
                return;
            }
            if (m_auxGpuMiner.state() == QProcess::NotRunning) {
                m_auxGpuControlRequestId = command.requestId;
                QString error;
                if (!startAuxGpuWorker(command.deviceId, connection, error)) {
                    m_canvas->resolveDeviceControl(command.deviceId, command.requestId,
                                                   false, error);
                    m_auxGpuControlRequestId.clear();
                }
                return;
            }
            m_canvas->resolveDeviceControl(command.deviceId, command.requestId, false,
                                           QStringLiteral("ALL LOCAL GPU WORKER SLOTS ARE ACTIVE"));
        });
        auto* shortcut = new QShortcut(QKeySequence(QStringLiteral("Ctrl+R")), this);
        connect(shortcut, &QShortcut::activated, this,
                [this] { m_tabs->setCurrentWidget(m_configPage); });
        ensureResourceProbes();
        // Chain context belongs to the connected wallet, not to a mining
        // process.  Populate network PPS/height and historical difficulty as
        // soon as a wallet profile is available; starting/stopping a miner
        // must not define the beginning of the curve.
        QTimer::singleShot(250, this, [this] {
            refreshNetworkStats();
        });
        if (!m_externalGpuAttachReadOnly &&
            qEnvironmentVariableIntValue("GAPMINER_R4_AUTOSTART") == 1) {
            QTimer::singleShot(0, this, [this] {
                LegacyR4MiningConnection connection;
                QString error;
                if (!currentWalletConnection(connection, error)) {
                    qWarning().noquote() << error;
                    return;
                }
                configureAndStart(connection);
                const QString auxiliaryUuid =
                    qEnvironmentVariable("GAPMINER_R4_AUTOSTART_AUX_GPU_UUID").trimmed();
                if (!auxiliaryUuid.isEmpty()) {
                    auto* auxiliaryAutostart = new QTimer(this);
                    auxiliaryAutostart->setInterval(500);
                    auxiliaryAutostart->setSingleShot(false);
                    connect(auxiliaryAutostart, &QTimer::timeout, this,
                            [this, auxiliaryAutostart, connection, auxiliaryUuid,
                             attempts = 0]() mutable {
                        if (m_auxGpuMiner.state() != QProcess::NotRunning) {
                            auxiliaryAutostart->stop();
                            auxiliaryAutostart->deleteLater();
                            return;
                        }
                        // configureAndStart() is asynchronous.  Do not spend
                        // the auxiliary slot's only attempt while the primary
                        // process is still crossing NotRunning -> Starting.
                        if (m_miner.state() == QProcess::NotRunning) {
                            if (++attempts < 40) return;
                            qWarning().noquote()
                                << QStringLiteral("PRIMARY GPU AUTOSTART DID NOT BECOME ACTIVE");
                            auxiliaryAutostart->stop();
                            auxiliaryAutostart->deleteLater();
                            return;
                        }
                        QString auxiliaryError;
                        if (startAuxGpuWorker(auxiliaryUuid, connection,
                                              auxiliaryError)) {
                            auxiliaryAutostart->stop();
                            auxiliaryAutostart->deleteLater();
                            return;
                        }
                        if (++attempts >= 40) {
                            qWarning().noquote()
                                << QStringLiteral("AUXILIARY GPU AUTOSTART FAILED AFTER RETRIES: %1")
                                       .arg(auxiliaryError);
                            auxiliaryAutostart->stop();
                            auxiliaryAutostart->deleteLater();
                        }
                    });
                    auxiliaryAutostart->start();
                }
            });
        }
        connect(&m_miner, &QProcess::started, this, [this] {
            const int delay = qEnvironmentVariableIntValue("GAPMINER_NATIVE_STOP_QA_MS");
            if (!qEnvironmentVariable("GAPMINER_CROSSCOIN_TEST").startsWith(QLatin1Char('X')) ||
                delay < 1000 || delay > 60000) return;
            const qint64 pid = m_miner.processId();
            QTimer::singleShot(delay, this, [this, pid] {
                if (m_miner.processId() != pid || m_miner.state() == QProcess::NotRunning) return;
                if (qEnvironmentVariableIntValue("GAPMINER_NATIVE_STOP_QA_CLOSE") == 1) close();
                else stopPrimaryMiner(false);
            });
        });
        QTimer::singleShot(0, this, [this] { ApplyFrontierNativeFrame(this); });
    }

    ~LegacyR4Window() override
    {
        if (m_benchmarkRunner) m_benchmarkRunner->stop();
        stopMiner();
        stopResourceProbes();
#ifdef Q_OS_WIN
        if (m_resourceProbeLifetimeJob != nullptr) {
            CloseHandle(m_resourceProbeLifetimeJob);
            m_resourceProbeLifetimeJob = nullptr;
        }
#endif
    }

    bool writeQaStateCreateOnly(const QString& path) const
    {
        QSettings settings;
        const QStringList settingsKeys = settings.allKeys();
        QStringList userSettingsKeys;
        for (const QString& key : settingsKeys) {
            // The read-only Prime Gap List cache may refresh on first launch.
            // Everything else is user/profile state and must be absent in the
            // public fresh-profile smoke.
            if (!key.startsWith(QStringLiteral("horizon/science/pgl/"))) {
                userSettingsKeys.append(key);
            }
        }
        const QJsonObject state{
            {QStringLiteral("schema"), QStringLiteral("gapminer-horizon-fresh-profile-state-v1")},
            {QStringLiteral("application_name"), QCoreApplication::applicationName()},
            {QStringLiteral("application_display_name"), QGuiApplication::applicationDisplayName()},
            {QStringLiteral("application_data_path"), QStandardPaths::writableLocation(
                 QStandardPaths::AppLocalDataLocation)},
            {QStringLiteral("settings_file"), settings.fileName()},
            {QStringLiteral("settings_key_count"), settingsKeys.size()},
            {QStringLiteral("settings_keys"), QJsonArray::fromStringList(settingsKeys)},
            {QStringLiteral("user_settings_key_count"), userSettingsKeys.size()},
            {QStringLiteral("user_settings_keys"), QJsonArray::fromStringList(userSettingsKeys)},
            {QStringLiteral("wallet_profile_count"), m_walletProfile ? m_walletProfile->count() : 0},
            {QStringLiteral("wallet_profile_index"), m_walletProfile ? m_walletProfile->currentIndex() : -1},
            {QStringLiteral("wallet_profile_path"), m_walletProfile
                 ? m_walletProfile->currentData().toString() : QString{}},
            {QStringLiteral("rpc_url"), m_rpcUrl ? m_rpcUrl->text() : QString{}},
            {QStringLiteral("rpc_user_present"), m_rpcUser && !m_rpcUser->text().isEmpty()},
            {QStringLiteral("rpc_password_present"), m_rpcPassword && !m_rpcPassword->text().isEmpty()},
            {QStringLiteral("wallet_data_directory"), m_walletDataDirectory},
            {QStringLiteral("persistent_history_records"), m_persistentHistoryIds.size()},
            {QStringLiteral("gapcoin_animation_phase"), m_canvas->animationPhaseForQa()},
            {QStringLiteral("coin_card_states"), QJsonObject{
                {"gapcoin",QJsonArray::fromVariantList(m_canvas->miningCardStates())},
                {"riecoin",QJsonArray::fromVariantList(m_riecoinCudaPage->property("miningCardStates").toList())},
                {"primecoin",QJsonArray::fromVariantList(static_cast<PrimecoinWorkspace*>(m_coinSpaces->widget(2))->miningCardStates())}}}};
        QFile output(path);
        if (!output.open(QIODevice::WriteOnly | QIODevice::NewOnly)) return false;
        const QByteArray bytes = QJsonDocument(state).toJson(QJsonDocument::Indented);
        if (output.write(bytes) != bytes.size()) return false;
        return output.flush();
    }

protected:
    bool event(QEvent* event) override
    {
        const bool handled = QMainWindow::event(event);
        switch (event->type()) {
        case QEvent::Show:
            if (m_externalGpuAttachReadOnly) {
                m_archiveInitializationScheduled = true;
            }
            [[fallthrough]];
        case QEvent::WinIdChange:
        case QEvent::WindowActivate:
        case QEvent::WindowStateChange:
            // Windows may recreate or retheme the non-client area after a
            // minimize/restore, display change or first activation.  Reapply
            // the native dark frame after the event has completed.
            QTimer::singleShot(0, this, [this] { ApplyFrontierNativeFrame(this); });
            break;
        default:
            break;
        }
        return handled;
    }

    void closeEvent(QCloseEvent* event) override
    {
        stopResourceProbes();
        stopMiner();
        if (nativeGapcoinWorkersActive()) {
            event->ignore();
            if (!m_nativeClosePending) {
                m_nativeClosePending = true;
                QTimer::singleShot(250, this, [this] {
                    m_nativeClosePending = false;
                    close();
                });
            }
            return; // QProcess destructors must not kill a draining GPU owner.
        }
        QMainWindow::closeEvent(event);
    }

private:
    void initializeArchiveExportWorkspace()
    {
        if (m_archiveExportInitialized || !m_archiveExportPage) return;
        m_archiveExportPage->setJournalPath(m_gapHistoryPath);
        m_archiveExportPage->setReceiptDirectory(m_archiveReceiptDirectory);
        m_archiveExportInitialized = true;
    }

    QSet<QString> activeResourceDeviceIds() const
    {
        QSet<QString> active=m_riecoinCudaPage?m_riecoinCudaPage->telemetryActiveDeviceIds():QSet<QString>{};
        if(m_miner.state()!=QProcess::NotRunning && !m_snapshot.gpuUuid.isEmpty())active.insert(m_snapshot.gpuUuid.toUpper());
        if(m_auxGpuMiner.state()!=QProcess::NotRunning && !m_auxGpuUuid.isEmpty())active.insert(m_auxGpuUuid.toUpper());
        if(m_cpuMiner.state()!=QProcess::NotRunning)active.insert(QStringLiteral("CPU-R4-SYSTEM"));
        for(auto it=m_diamondRuntimes.cbegin();it!=m_diamondRuntimes.cend();++it)
            if(it.value() && it.value()->running())active.insert(it.key().toUpper());
        return active;
    }
    static FrontierResourceDevice withoutLiveTelemetry(const FrontierResourceDevice& device)
    {
        FrontierResourceDevice identity;
        identity.deviceId=device.deviceId;identity.kind=device.kind;identity.name=device.name;
        identity.computeProfile=device.computeProfile;identity.computeShift=device.computeShift;
        identity.memoryTotalBytes=device.memoryTotalBytes;
        return identity;
    }
    void ensureResourceProbes()
    {
#ifdef Q_OS_WIN
        // An unbound long-lived sampler is worse than missing resource gauges:
        // killing Horizon must not strand another permanent WMI/nvidia-smi
        // loop.  The job handle belongs only to this process and Windows closes
        // it even when Horizon is terminated forcibly.
        if (!ensureResourceProbeLifetimeJob()) return;
#endif
        const auto active=activeResourceDeviceIds();
        bool cpuOn=false;QStringList gpuOn;
        for(const auto& id:active){if(id.startsWith(QStringLiteral("CPU")))cpuOn=true;else if(id.startsWith(QStringLiteral("GPU-")))gpuOn.append(id);}
        std::sort(gpuOn.begin(),gpuOn.end());
        if(cpuOn!=m_cpuResourceActive){
            m_cpuResourceActive=cpuOn;
            if(m_cpuResourceProbe.state()!=QProcess::NotRunning)m_cpuResourceProbe.kill();
            for(auto& d:m_localCpuDevices)d=withoutLiveTelemetry(d);
            m_resourceDirty=true;
        }
        if(gpuOn!=m_gpuResourceActiveIds){
            m_gpuResourceActiveIds=gpuOn;
            if(m_gpuResourceProbe.state()!=QProcess::NotRunning)m_gpuResourceProbe.kill();
            for(auto it=m_localGpuDevices.begin();it!=m_localGpuDevices.end();++it)
                if(!active.contains(it.key().toUpper()))it.value()=withoutLiveTelemetry(it.value());
            m_resourceDirty=true;
        }
        if (m_cpuResourceProbe.state() == QProcess::NotRunning && (cpuOn || !m_cpuInventoryKnown)) {
            m_cpuProbePending.clear();
            const QString script = QStringLiteral(
                "$ErrorActionPreference='Stop';"
                "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
                "$parent=[Diagnostics.Process]::GetProcessById(%1);"
                "while(-not $parent.HasExited){"
                "$c=@(Get-CimInstance Win32_Processor|Select-Object %2);"
                "$j=[pscustomobject]@{cpus=$c}|ConvertTo-Json -Depth 4 -Compress;"
                "[Console]::Out.WriteLine($j);[Console]::Out.Flush();"
                "%3;Start-Sleep -Milliseconds 1000}")
                .arg(QCoreApplication::applicationPid())
                .arg(cpuOn?QStringLiteral("Name,DeviceID,LoadPercentage"):QStringLiteral("Name,DeviceID"))
                .arg(cpuOn?QString{}:QStringLiteral("break"));
            m_cpuResourceProbe.start(QStringLiteral("powershell.exe"),
                                     {QStringLiteral("-NoProfile"),
                                      QStringLiteral("-NonInteractive"),
                                      QStringLiteral("-Command"), script});
        }
        if (m_gpuResourceProbe.state() == QProcess::NotRunning && (!gpuOn.isEmpty() || !m_gpuInventoryKnown)) {
            m_gpuProbePending.clear();
            QStringList arguments{gpuOn.isEmpty()
                ?QStringLiteral("--query-gpu=uuid,name")
                :QStringLiteral("--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu"),
                QStringLiteral("--format=csv,noheader,nounits")};
            if(!gpuOn.isEmpty()){
                // nvidia-smi UUID matching is case-sensitive although internal keys are not.
                QStringList driverIds;for(const auto& id:gpuOn)driverIds.append(QStringLiteral("GPU-")+id.mid(4).toLower());
                arguments<<QStringLiteral("--id=")+driverIds.join(',')<<QStringLiteral("--loop-ms=250");
            }
            m_gpuResourceProbe.start(
                QStringLiteral("nvidia-smi.exe"),
                arguments);
        }
    }

    void consumeCpuResourceOutput()
    {
        m_cpuProbePending += m_cpuResourceProbe.readAllStandardOutput();
        while (true) {
            const qsizetype newline = m_cpuProbePending.indexOf('\n');
            if (newline < 0) break;
            const QByteArray line = m_cpuProbePending.left(newline).trimmed();
            m_cpuProbePending.remove(0, newline + 1);
            if (line.isEmpty()) continue;
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(line, &parseError);
            if (parseError.error != QJsonParseError::NoError || !document.isObject()) continue;
            QStringList cpuNames;
            double utilizationTotal = 0.0;
            int utilizationSamples = 0;
            const QJsonArray values = document.object().value(QStringLiteral("cpus")).toArray();
            for (int index = 0; index < values.size(); ++index) {
                const QJsonObject cpu = values.at(index).toObject();
                const QString name = cpu.value(QStringLiteral("Name")).toString().trimmed();
                if (!name.isEmpty()) cpuNames.append(name);
                const QJsonValue load = cpu.value(QStringLiteral("LoadPercentage"));
                if (load.isDouble()) {
                    utilizationTotal += load.toDouble();
                    ++utilizationSamples;
                }
            }
            if (!cpuNames.isEmpty()) {
                m_cpuInventoryKnown=true;
                const bool identicalPackages = std::all_of(
                    cpuNames.cbegin(), cpuNames.cend(), [&cpuNames](const QString& name) {
                        return name.compare(cpuNames.constFirst(), Qt::CaseInsensitive) == 0;
                    });
                QString systemName;
                if (identicalPackages && cpuNames.size() > 1) {
                    systemName = QStringLiteral("%1 x %2")
                        .arg(cpuNames.size()).arg(cpuNames.constFirst());
                } else {
                    cpuNames.removeDuplicates();
                    systemName = cpuNames.join(QStringLiteral(" + "));
                }
                FrontierResourceDevice systemCpu;
                systemCpu.deviceId = QStringLiteral("CPU-R4-SYSTEM");
                systemCpu.kind = QStringLiteral("CPU");
                systemCpu.name = systemName;
                if (utilizationSamples > 0)
                    systemCpu.utilizationPercent = utilizationTotal / utilizationSamples;
                m_localCpuDevices = {systemCpu};
                if (m_cpuSnapshot.gpuUuid == QLatin1String("CPU-R4-SYSTEM") &&
                    m_cpuSnapshot.gpuName != systemName) {
                    m_cpuSnapshot.gpuName = systemName;
                    m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
                }
                m_resourceDirty=true;
            }
        }
    }

    void consumeGpuResourceOutput()
    {
        m_gpuProbePending += m_gpuResourceProbe.readAllStandardOutput();
        while (true) {
            const qsizetype newline = m_gpuProbePending.indexOf('\n');
            if (newline < 0) break;
            const QString line = QString::fromUtf8(m_gpuProbePending.left(newline)).trimmed();
            m_gpuProbePending.remove(0, newline + 1);
            if (line.isEmpty()) continue;
            const QStringList fields = line.split(QLatin1Char(','));
            if (fields.size() != 8 && fields.size()!=2) continue;
            FrontierResourceDevice device;
            device.deviceId = fields.at(0).trimmed();
            device.kind = QStringLiteral("GPU");
            device.name = fields.at(1).trimmed();
            m_gpuInventoryKnown=true;
            if(fields.size()==2){m_localGpuDevices.insert(device.deviceId,device);m_resourceDirty=true;continue;}
            bool ok = false;
            const double utilization = fields.at(2).trimmed().toDouble(&ok);
            if (ok) device.utilizationPercent = utilization;
            const double usedMiB = fields.at(3).trimmed().toDouble(&ok);
            if (ok) device.memoryUsedBytes = QString::number(qint64(usedMiB * 1048576.0));
            const double totalMiB = fields.at(4).trimmed().toDouble(&ok);
            if (ok) device.memoryTotalBytes = QString::number(qint64(totalMiB * 1048576.0));
            const double power = fields.at(5).trimmed().toDouble(&ok);
            if (ok) device.powerWatts = power;
            const double powerLimit = fields.at(6).trimmed().toDouble(&ok);
            if (ok) device.powerLimitWatts = powerLimit;
            const double temperature = fields.at(7).trimmed().toDouble(&ok);
            if (ok) device.temperatureC = temperature;
            m_localGpuDevices.insert(device.deviceId, device);
            // Product safety is UUID-scoped.  A second board must never be
            // allowed to sit at the 93 °C state observed during the earlier
            // dual-GPU trial merely because the primary lane is healthy.
            constexpr double kDiamondThermalStopC = 90.0;
            if (device.temperatureC && *device.temperatureC >= kDiamondThermalStopC) {
                DiamondRuntimeController* runtime = diamondRuntime(device.deviceId);
                const QString thermalKey = device.deviceId.trimmed().toUpper();
                const bool primaryNetwork =
                    m_miner.state() != QProcess::NotRunning &&
                    m_snapshot.engineId.contains(QStringLiteral("diamond"),
                                                 Qt::CaseInsensitive) &&
                    m_snapshot.gpuUuid.compare(device.deviceId,
                                               Qt::CaseInsensitive) == 0;
                const bool auxiliaryNetwork =
                    m_auxGpuMiner.state() != QProcess::NotRunning &&
                    m_auxGpuSnapshot.engineId.contains(QStringLiteral("diamond"),
                                                       Qt::CaseInsensitive) &&
                    m_auxGpuUuid.compare(device.deviceId, Qt::CaseInsensitive) == 0;
                if (((runtime && runtime->running()) || primaryNetwork || auxiliaryNetwork) &&
                    !m_diamondThermalStops.contains(thermalKey)) {
                    m_diamondThermalStops.insert(thermalKey);
                    qWarning().noquote() << QStringLiteral(
                        "DIAMOND THERMAL FAIL-CLOSED · %1 · %2 °C")
                        .arg(device.deviceId).arg(*device.temperatureC, 0, 'f', 0);
                    if (m_diamondStatus) m_diamondStatus->setText(QStringLiteral(
                        "THERMAL FAIL-CLOSED · %1 · %2 °C")
                        .arg(device.deviceId.right(8).toUpper())
                        .arg(*device.temperatureC, 0, 'f', 0));
                    m_diamondStopReasons.insert(
                        diamondRuntimeKey(device.deviceId),
                        QStringLiteral("THERMAL FAIL-CLOSED · %1 °C")
                            .arg(*device.temperatureC, 0, 'f', 0));
                    // A graceful terminate only reaches the PyInstaller
                    // launcher and may leave its worker/engine descendants
                    // computing.  Thermal fail-close uses the same bounded
                    // process-tree stop as an explicit OFF command.
                    if (runtime && runtime->running()) runtime->stop(true);
                    if (primaryNetwork) stopPrimaryMiner(false);
                    if (auxiliaryNetwork) stopAuxGpuWorker(false);
                }
            } else if (device.temperatureC && *device.temperatureC < 85.0) {
                m_diamondThermalStops.remove(device.deviceId.trimmed().toUpper());
            }
            m_resourceDirty=true;
        }
    }

    void publishLocalResources(double observedIntervalMs)
    {
        FrontierResourceTelemetrySnapshot resources;
        resources.valid = !m_localCpuDevices.isEmpty() || !m_localGpuDevices.isEmpty();
        if (!resources.valid) return;
        resources.sequence = ++m_resourceSequence;
        resources.observedUtc = QDateTime::currentDateTimeUtc();
        resources.samplerIntervalMs = observedIntervalMs;
        resources.samplerObservedIntervalMs = observedIntervalMs;
        resources.devices = m_localCpuDevices;
        QStringList gpuIds = m_localGpuDevices.keys();
        std::sort(gpuIds.begin(), gpuIds.end());
        for (const QString& gpuId : gpuIds) {
            resources.devices.append(m_localGpuDevices.value(gpuId));
        }
        const auto active=activeResourceDeviceIds();
        for(auto& device:resources.devices)
            if(!active.contains(device.deviceId.toUpper()))device=withoutLiveTelemetry(device);
        m_canvas->setResourceTelemetry(resources);
        if (m_riecoinCudaPage) m_riecoinCudaPage->setResourceTelemetry(resources);
        if(m_coinSpaces&&m_coinSpaces->count()>2){
            QJsonArray inventory;
            for(const auto& d:resources.devices)inventory.append(QJsonObject{{"uuid",d.deviceId},{"kind",d.kind},{"name",d.name}});
            static_cast<PrimecoinWorkspace*>(m_coinSpaces->widget(2))->setResourceInventory(inventory);
        }
        refreshResourceRouting(resources.devices);
        QStringList inventoryKeys;
        for(const auto& device:resources.devices)inventoryKeys.append(device.deviceId+QLatin1Char('|')+device.name);
        const QString inventoryKey=inventoryKeys.join(QLatin1Char('\n'));
        if (m_benchmarkPage && inventoryKey!=m_benchmarkResourceInventory) {
            m_benchmarkResourceInventory=inventoryKey;
            QVector<BenchmarkDevice> benchmarkDevices;
            QStringList cpuNames;
            for (const FrontierResourceDevice& device : resources.devices) {
                const bool gpu = device.kind.compare(QStringLiteral("GPU"),
                                                     Qt::CaseInsensitive) == 0;
                if (!gpu) {
                    if (!cpuNames.contains(device.name)) cpuNames.append(device.name);
                    continue;
                }
                benchmarkDevices.append({device.deviceId,
                                         QStringLiteral("GPU"),
                                         device.name,
                                         QStringLiteral("GPU-CRT M22 native pipeline"),
                                         QLatin1String(LEGACY_GPU_BENCH_SHA256)});
                const QString c3bPath = QDir(m_applicationDirectory).filePath(
                    QStringLiteral("miner/e03d-rns-c3b-bench.exe"));
                if (QFileInfo::exists(c3bPath) &&
                    FileSha256(c3bPath).compare(QLatin1String(RNS_C3B_BENCH_SHA256),
                                                Qt::CaseInsensitive) == 0) {
                    benchmarkDevices.append({device.deviceId,
                                             QStringLiteral("GPU"),
                                             device.name + QStringLiteral(" · C3b"),
                                             QStringLiteral("RNS C3b exact hot8 shootout"),
                                             QLatin1String(RNS_C3B_BENCH_SHA256),
                                             QLatin1String(BENCHMARK_CONTRACT_RNS_C3B)});
                }
            }
            if (!cpuNames.isEmpty()) {
                benchmarkDevices.prepend({QStringLiteral("CPU-AGGREGATE"),
                                          QStringLiteral("CPU"),
                                          QStringLiteral("All local CPU sockets · %1")
                                              .arg(cpuNames.join(QStringLiteral(" + "))),
                                          QStringLiteral("CPU-CRT aggregate PRP primitive"),
                                          QLatin1String(LEGACY_CPU_BENCH_SHA256)});
            }
            m_benchmarkPage->setDevices(benchmarkDevices);
        }
    }

    void stopResourceProbes()
    {
        m_resourceTimer.stop();
        const auto stop = [](QProcess& process) {
            if (process.state() == QProcess::NotRunning) return;
            process.terminate();
            if (!process.waitForFinished(750)) {
                process.kill();
                process.waitForFinished(750);
            }
        };
        stop(m_cpuResourceProbe);
        stop(m_gpuResourceProbe);
    }

#ifdef Q_OS_WIN
    bool ensureResourceProbeLifetimeJob()
    {
        if (m_resourceProbeLifetimeJob != nullptr) return true;
        HANDLE job = CreateJobObjectW(nullptr, nullptr);
        if (job == nullptr) {
            qWarning("RESOURCE PROBE JOB CREATION FAILED (%lu)", GetLastError());
            return false;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                    &limits, sizeof(limits)) == FALSE) {
            const DWORD error = GetLastError();
            CloseHandle(job);
            qWarning("RESOURCE PROBE JOB CONFIGURATION FAILED (%lu)", error);
            return false;
        }
        m_resourceProbeLifetimeJob = job;
        return true;
    }

    void bindResourceProbeToLifetimeJob(QProcess& process, const char* label)
    {
        const DWORD processId = static_cast<DWORD>(process.processId());
        HANDLE child = processId == 0 ? nullptr :
            OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, FALSE, processId);
        const bool assigned = child != nullptr &&
            AssignProcessToJobObject(m_resourceProbeLifetimeJob, child) != FALSE;
        const DWORD error = assigned ? ERROR_SUCCESS :
            (processId == 0 ? ERROR_INVALID_PARAMETER : GetLastError());
        if (child != nullptr) CloseHandle(child);
        if (assigned) return;

        qWarning("%s RESOURCE PROBE JOB ASSIGNMENT FAILED (%lu); PROBE STOPPED",
                 label, error);
        process.kill();
        process.waitForFinished(750);
    }
#endif

    static double parseRate(const QString& number, const QString& suffix)
    {
        bool ok = false;
        double value = number.toDouble(&ok);
        if (!ok || !std::isfinite(value) || value < 0.0) return 0.0;
        if (suffix.compare(QStringLiteral("k"), Qt::CaseInsensitive) == 0) value *= 1.0e3;
        else if (suffix == QLatin1String("M")) value *= 1.0e6;
        else if (suffix == QLatin1String("G")) value *= 1.0e9;
        else if (suffix == QLatin1String("T")) value *= 1.0e12;
        return value;
    }

    QWidget* buildWorkspacePage(const QString& title, const QString& detail)
    {
        auto* page = new QWidget(this);
        page->setStyleSheet(QStringLiteral("background:#02131a;color:#edf9f7;"));
        auto* layout = new QVBoxLayout(page);
        layout->setContentsMargins(36, 30, 36, 30);
        auto* heading = new QLabel(title, page);
        QFont headingFont = heading->font();
        headingFont.setPointSize(16);
        headingFont.setBold(true);
        heading->setFont(headingFont);
        heading->setStyleSheet(QStringLiteral("color:#69efc5;"));
        auto* description = new QLabel(detail, page);
        description->setWordWrap(true);
        description->setStyleSheet(QStringLiteral(
            "color:#8bb8c5;border:1px solid #123b45;background:#061922;"
            "padding:24px;font-family:monospace;"));
        layout->addWidget(heading);
        layout->addWidget(description);
        layout->addStretch(1);
        return page;
    }

    // The CRT file to mine with: merit, then shift, then file. Everything is read
    // from the crt folder and its subfolders; the shift and the engine follow.
    QWidget* buildCrtCard(QWidget* page)
    {
        auto* card = new QFrame(page);
        card->setObjectName(QStringLiteral("configCard"));
        auto* layout = new QVBoxLayout(card);
        layout->setContentsMargins(20, 15, 20, 17);
        auto* title = new QLabel(QStringLiteral("WHAT TO MINE"), card);
        title->setObjectName(QStringLiteral("configCardTitle"));
        layout->addWidget(title);
        auto* form = new QFormLayout;
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        form->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
        form->setHorizontalSpacing(18);
        form->setVerticalSpacing(9);
        auto* merit = new QComboBox(card);
        auto* shift = new QComboBox(card);
        auto* file = new QComboBox(card);
        auto* searchMerit = new QSpinBox(card);
        searchMerit->setRange(1, 100);
        searchMerit->setToolTip(QStringLiteral("Gaps from this merit are reported. Blocks always follow the network difficulty."));
        for (QComboBox* box : {merit, shift, file}) box->setMaxVisibleItems(24);
        form->addRow(QStringLiteral("Merit"), merit);
        form->addRow(QStringLiteral("Shift"), shift);
        form->addRow(QStringLiteral("CRT file"), file);
        form->addRow(QStringLiteral("Report gaps from merit"), searchMerit);
        auto* cascade = new QCheckBox(QStringLiteral("Test only the most promising 20 % of the rows"), card);
        cascade->setChecked(QSettings().value(QStringLiteral("horizon/config/cascade"), true).toBool());
        cascade->setToolTip(QStringLiteral("Every row is scored after a light sieve. The best fifth keeps about 45 % of the gaps."));
        CrtLibrary::setCascade(cascade->isChecked());
        form->addRow(QStringLiteral("Cascade"), cascade);
        layout->addLayout(form);
        auto* status = new QLabel(card);
        status->setObjectName(QStringLiteral("configHint"));
        status->setWordWrap(true);
        layout->addWidget(status);
        auto* actions = new QHBoxLayout;
        auto* start = new QPushButton(QStringLiteral("MINE WITH THIS CRT"), card);
        auto* add = new QPushButton(QStringLiteral("ADD A CRT FILE"), card);
        auto* open = new QPushButton(QStringLiteral("OPEN THE CRT FOLDER"), card);
        auto* refresh = new QPushButton(QStringLiteral("REFRESH"), card);
        for (QPushButton* button : {start, add, open, refresh}) actions->addWidget(button);
        actions->addStretch(1);
        layout->addLayout(actions);

        const auto meritText = [](int value) {
            return value ? QStringLiteral("M%1").arg(value) : QStringLiteral("Other");
        };
        const auto chosen = [this, file]() -> const CrtLibrary::Entry* {
            const int index = file->currentData().isValid() ? file->currentData().toInt() : -1;
            return index >= 0 && index < m_crtEntries.size() ? &m_crtEntries[index] : nullptr;
        };
        const auto publish = [this, chosen, searchMerit, status, start] {
            const auto* entry = chosen();
            start->setEnabled(entry && !m_externalGpuAttachReadOnly);
            if (!entry) {
                status->setText(QStringLiteral("No CRT file found. Put your files in the crt folder, with one subfolder per merit, then press REFRESH."));
                return;
            }
            CrtLibrary::choose(*entry, searchMerit->value());
            if (m_miner.state() == QProcess::NotRunning) CrtLibrary::show();
            const bool fast = CrtLibrary::accelerated(entry->path);
            const QString cascadeNote = !CrtLibrary::cascadeWanted() ? QStringLiteral("cascade off")
                : CrtLibrary::cascadeReady(entry->path) ? QStringLiteral("cascade ON, best 20 % of rows")
                : QStringLiteral("cascade not yet available at this shift");
            status->setText(QStringLiteral("Shift %1 · %2 primes · %3 candidates in %4 numbers · %5")
                .arg(entry->shift).arg(entry->primes).arg(entry->candidates).arg(entry->size)
                .arg((fast ? QStringLiteral("engine made for this file")
                           : QStringLiteral("engine of %1 bits, batches of %2 rows")
                                 .arg(CrtLibrary::engineBits(entry->shift)).arg(CrtLibrary::rowsFor(*entry)))
                     + QStringLiteral(" · ") + cascadeNote));
            QSettings settings;
            settings.setValue(QStringLiteral("horizon/config/crt-file"),
                QDir(CrtLibrary::folder(m_applicationDirectory)).relativeFilePath(entry->path));
            settings.setValue(QStringLiteral("horizon/config/crt-search-merit"), searchMerit->value());
        };
        const auto fillFiles = [this, merit, shift, file, publish] {
            {
                QSignalBlocker blocker(file);
                file->clear();
                int bestRows = 0; // the file that fills the card best is offered first
                for (int i = 0; i < m_crtEntries.size(); ++i) {
                    const auto& entry = m_crtEntries[i];
                    if (entry.merit != merit->currentData().toInt() || entry.shift != shift->currentData().toInt()) continue;
                    file->addItem(QStringLiteral("%1   ·   %2 primes   ·   %3 candidates")
                        .arg(entry.name).arg(entry.primes).arg(entry.candidates), i);
                    const int rows = CrtLibrary::accelerated(entry.path)
                        ? std::numeric_limits<int>::max() : CrtLibrary::rowsFor(entry);
                    if (rows <= bestRows) continue;
                    bestRows = rows;
                    file->setCurrentIndex(file->count() - 1);
                }
            }
            publish();
        };
        const auto fillShifts = [this, merit, shift, fillFiles] {
            const int wanted = shift->currentData().isValid() ? shift->currentData().toInt() : 512;
            {
                QSignalBlocker blocker(shift);
                shift->clear();
                for (const auto& entry : m_crtEntries)
                    if (entry.merit == merit->currentData().toInt() && shift->findData(entry.shift) < 0)
                        shift->addItem(QString::number(entry.shift), entry.shift);
                int nearest = 0;
                for (int i = 1; i < shift->count(); ++i)
                    if (std::abs(shift->itemData(i).toInt() - wanted) < std::abs(shift->itemData(nearest).toInt() - wanted)) nearest = i;
                shift->setCurrentIndex(nearest);
            }
            fillFiles();
        };
        const auto pickSearchMerit = [merit, searchMerit] {
            const int value = merit->currentData().toInt();
            QSignalBlocker blocker(searchMerit);
            searchMerit->setValue(value ? std::min(value, 22) : 22);
        };
        const auto load = [this, merit, shift, file, meritText, fillShifts, fillFiles, publish](const QString& wantedPath) {
            m_crtEntries = CrtLibrary::scan(m_applicationDirectory);
            const CrtLibrary::Entry* wanted = nullptr;
            for (const auto& entry : m_crtEntries)
                if (QFileInfo(entry.path) == QFileInfo(wantedPath)) wanted = &entry;
            if (!wanted)
                for (const auto& entry : m_crtEntries)
                    if (CrtLibrary::accelerated(entry.path)) wanted = &entry;
            {
                QSignalBlocker blocker(merit);
                merit->clear();
                for (const auto& entry : m_crtEntries) {
                    if (merit->findData(entry.merit) >= 0) continue;
                    const auto count = std::count_if(m_crtEntries.cbegin(), m_crtEntries.cend(),
                        [&entry](const CrtLibrary::Entry& other) { return other.merit == entry.merit; });
                    merit->addItem(QStringLiteral("%1   ·   %2 files").arg(meritText(entry.merit)).arg(count), entry.merit);
                }
                if (wanted) merit->setCurrentIndex(merit->findData(wanted->merit));
            }
            fillShifts();
            if (!wanted) return;
            {
                QSignalBlocker blocker(shift);
                shift->setCurrentIndex(shift->findData(wanted->shift));
            }
            fillFiles();
            file->setCurrentIndex(file->findData(int(wanted - m_crtEntries.constData())));
            publish();
        };
        connect(merit, &QComboBox::currentIndexChanged, card, [pickSearchMerit, fillShifts] { pickSearchMerit(); fillShifts(); });
        connect(shift, &QComboBox::currentIndexChanged, card, [fillFiles] { fillFiles(); });
        connect(file, &QComboBox::currentIndexChanged, card, [publish] { publish(); });
        connect(searchMerit, &QSpinBox::valueChanged, card, [publish] { publish(); });
        connect(cascade, &QCheckBox::toggled, card, [publish](bool on) {
            CrtLibrary::setCascade(on);
            QSettings().setValue(QStringLiteral("horizon/config/cascade"), on);
            publish();
        });
        connect(refresh, &QPushButton::clicked, card, [load] { load(CrtLibrary::chosenPath()); });
        connect(open, &QPushButton::clicked, card, [this] {
            QDir().mkpath(CrtLibrary::folder(m_applicationDirectory));
            QDesktopServices::openUrl(QUrl::fromLocalFile(CrtLibrary::folder(m_applicationDirectory)));
        });
        connect(add, &QPushButton::clicked, card, [this, load, status] {
            const QString source = QFileDialog::getOpenFileName(this, QStringLiteral("Add a CRT file"),
                QString{}, QStringLiteral("CRT files (*.txt)"));
            if (source.isEmpty()) return;
            const auto entry = CrtLibrary::read(source);
            if (!entry) {
                status->setText(QStringLiteral("%1 was not added: it is not a CRT file for a shift from %2 to %3.")
                    .arg(QFileInfo(source).fileName()).arg(CrtLibrary::MinimumShift).arg(CrtLibrary::MaximumShift));
                return;
            }
            const QString target = QDir(CrtLibrary::folder(m_applicationDirectory)).filePath(
                entry->merit ? QStringLiteral("M%1").arg(entry->merit) : QStringLiteral("Other"));
            const QString copy = QDir(target).filePath(entry->name);
            if (!QDir().mkpath(target) || (!QFileInfo::exists(copy) && !QFile::copy(source, copy))) {
                status->setText(QStringLiteral("%1 could not be copied into the crt folder.").arg(entry->name));
                return;
            }
            load(copy);
        });
        connect(&m_miner, &QProcess::finished, card, [this] {
            CrtLibrary::show();
            if (!std::exchange(m_crtStartPending, false) || m_nativeClosePending) return;
            QTimer::singleShot(300, this, [this] {
                if (m_miner.state() == QProcess::NotRunning) configureAndStart();
            });
        });
        connect(start, &QPushButton::clicked, card, [this] {
            const int gpu = m_engine->findData(QStringLiteral("gpu-crt"));
            if (gpu >= 0) m_engine->setCurrentIndex(gpu);
            // The button says what it does: no second question. The engine stops in
            // its own time; the new file starts as soon as the card is free.
            if (m_miner.state() == QProcess::NotRunning) {
                configureAndStart();
                return;
            }
            m_crtStartPending = true;
            stopPrimaryMiner(false);
        });
        QSettings settings;
        const QString saved = settings.value(QStringLiteral("horizon/config/crt-file")).toString();
        searchMerit->setValue(std::clamp(settings.value(QStringLiteral("horizon/config/crt-search-merit"), 22).toInt(), 1, 100));
        const QString asked = CrtLibrary::chosenPath();
        load(!asked.isEmpty() ? asked : saved.isEmpty() ? QString{}
            : QDir(CrtLibrary::folder(m_applicationDirectory)).filePath(saved));
        return card;
    }

    QWidget* buildConfigurationPage()
    {
        auto* page = new QWidget(this);
        page->setObjectName(QStringLiteral("horizonConfigWorkspace"));
        page->setAttribute(Qt::WA_StyledBackground, true);
        page->setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
            "QWidget#horizonConfigWorkspace{background:#02131a;color:#edf9f7;}"
            "QFrame#configHero{background:#031820;border:1px solid #16515c;border-radius:14px;}"
            "QFrame#configCard{background:#041b23;border:1px solid #174b56;border-radius:14px;}"
            "QLabel#configEyebrow{color:#48c8ed;font:600 9px monospace;}"
            "QLabel#configTitle{color:#69efc5;font:700 22px monospace;}"
            "QLabel#configSubtitle,QLabel#configHint{color:#83b9c4;font:9px monospace;}"
            "QLabel#configCardTitle{color:#ffad4a;font:700 10px monospace;}"
            "QLabel{color:#b9e5dd;}"
            "QLabel#configTitle{color:#69efc5;}"
            "QLabel#configCardTitle{color:#ffad4a;}"));
        auto* outer = new QVBoxLayout(page);
        outer->setContentsMargins(26, 20, 26, 22);
        outer->setSpacing(12);
        outer->setSizeConstraint(QLayout::SetMinimumSize);
        auto* hero = new QFrame(page);
        hero->setObjectName(QStringLiteral("configHero"));
        auto* heroLayout = new QVBoxLayout(hero);
        heroLayout->setContentsMargins(20, 15, 20, 15);
        auto* eyebrow = new QLabel(QStringLiteral("MISSION CONTROL · WALLET  ↔  RESOURCES  ↔  PROOF"), hero);
        eyebrow->setObjectName(QStringLiteral("configEyebrow"));
        auto* heading = new QLabel(QStringLiteral("CONFIGURATION"), hero);
        heading->setObjectName(QStringLiteral("configTitle"));
        auto* subtitle = new QLabel(QStringLiteral(
            "Pick the merit, the shift and the CRT file, check the wallet, then start. "
            "Passwords stay in memory only."), hero);
        subtitle->setObjectName(QStringLiteral("configSubtitle"));
        subtitle->setWordWrap(true);
        heroLayout->addWidget(eyebrow); heroLayout->addWidget(heading); heroLayout->addWidget(subtitle);
        outer->addWidget(hero);
        outer->addWidget(buildCrtCard(page));

        auto* card = new QFrame(page);
        card->setObjectName(QStringLiteral("configCard"));
        auto* cardLayout = new QVBoxLayout(card);
        cardLayout->setContentsMargins(20, 15, 20, 17);
        auto* cardTitle = new QLabel(QStringLiteral("WALLET + GRAPHICS CARD"), card);
        cardTitle->setObjectName(QStringLiteral("configCardTitle"));
        cardLayout->addWidget(cardTitle);
        auto* form = new QFormLayout;
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        form->setRowWrapPolicy(QFormLayout::DontWrapRows);
        form->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
        form->setHorizontalSpacing(18);
        form->setVerticalSpacing(9);
        m_rpcUrl = new QLineEdit(QStringLiteral("http://127.0.0.1"), page);
        m_rpcPort = new QSpinBox(page);
        m_rpcPort->setRange(1, 65535);
        m_rpcPort->setValue(31397);
        m_rpcUser = new QLineEdit(page);
        m_rpcPassword = new QLineEdit(page);
        m_rpcPassword->setEchoMode(QLineEdit::Password);
        m_walletProfile = new QComboBox(page);
        m_walletProfile->addItem(QStringLiteral("Manual / custom wallet"), QString{});
        m_engine = new QComboBox(page);
        m_engine->addItem(QStringLiteral("CPU-CRT"), QStringLiteral("cpu-crt"));
        m_engine->addItem(QStringLiteral("GPU-CRT"), QStringLiteral("gpu-crt"));
        m_geometry = new QComboBox(page);
        m_geometry->addItem(QStringLiteral("M22"), QStringLiteral("22"));
        m_geometry->addItem(QStringLiteral("M30"), QStringLiteral("30"));
        m_gpuIndex = new QSpinBox(page);
        m_gpuIndex->setRange(0, 15);
        m_gpuUuid = new QLineEdit(page);
        m_gpuUuid->setPlaceholderText(QStringLiteral("preferred GPU-… UUID"));
        m_diamondShift = new QSpinBox(page);
        m_diamondShift->setRange(25, 1024);
        m_diamondShift->setValue(512);
        m_diamondTargetMerit = new QSpinBox(page);
        m_diamondTargetMerit->setRange(1, 1000);
        m_diamondTargetMerit->setValue(22);
        m_diamondRows = new QSpinBox(page);
        m_diamondRows->setRange(0, 100000000);
        m_diamondRows->setSpecialValueText(QStringLiteral("MAX REMAINING"));
        m_diamondRows->setSingleStep(4194240);
        m_diamondRows->setValue(0);
        m_diamondRows->setToolTip(QStringLiteral(
            "Logical rows per live Diamond dashboard band. MAX uses the qualified full-band capacity; network mining remains continuous across bands."));
        m_diamondBatchRows = new QSpinBox(page);
        m_diamondBatchRows->setRange(256, 1048576);
        m_diamondBatchRows->setSingleStep(256);
        m_diamondBatchRows->setValue(8192);
        m_diamondProofWorkers = new QSpinBox(page);
        m_diamondProofWorkers->setRange(1, 64);
        m_diamondProofWorkers->setValue(2);

        const auto loadWalletProfile = [this](int index) {
            const QString configPath = m_walletProfile->itemData(index).toString();
            if (configPath.isEmpty()) return;
            m_walletDataDirectory = QFileInfo(configPath).absolutePath();
            if (m_gapSciencePage) m_gapSciencePage->setBlocksDirectory(
                QDir(m_walletDataDirectory).filePath(QStringLiteral("blocks")));
            QFile config(configPath);
            if (!config.open(QIODevice::ReadOnly | QIODevice::Text)) return;
            for (const QString& sourceLine : QString::fromUtf8(config.readAll()).split('\n')) {
                const QString line = sourceLine.trimmed();
                if (line.startsWith(QLatin1String("rpcuser="))) m_rpcUser->setText(line.mid(8));
                else if (line.startsWith(QLatin1String("rpcpassword="))) m_rpcPassword->setText(line.mid(12));
                else if (line.startsWith(QLatin1String("rpcport="))) m_rpcPort->setValue(line.mid(8).toInt());
                else if (line.startsWith(QLatin1String("rpcconnect="))) {
                    m_rpcUrl->setText(QStringLiteral("http://%1").arg(line.mid(11)));
                }
            }
        };
        const auto discoverWallets = [this, loadWalletProfile] {
            const QString previous = m_walletProfile->currentData().toString();
            QStringList configCandidates;
            const QString privateConfigPath = qEnvironmentVariable("GAPMINER_R4_RPC_CONFIG");
            if (!privateConfigPath.isEmpty()) configCandidates.append(privateConfigPath);
            const QString roaming = qEnvironmentVariable("APPDATA");
            const QString local = qEnvironmentVariable("LOCALAPPDATA");
            for (const QString& base : {roaming, local}) {
                if (base.isEmpty()) continue;
                const QDir baseDirectory(base);
                for (const QString& directory : baseDirectory.entryList(
                         {QStringLiteral("Gapcoin*")}, QDir::Dirs | QDir::NoDotAndDotDot)) {
                    configCandidates.append(QDir(baseDirectory.filePath(directory))
                                                .filePath(QStringLiteral("gapcoin.conf")));
                }
            }
            configCandidates.removeDuplicates();
            QSignalBlocker blocker(m_walletProfile);
            m_walletProfile->clear();
            m_walletProfile->addItem(QStringLiteral("Manual / custom wallet"), QString{});
            for (const QString& candidate : configCandidates) {
                const QFileInfo info(candidate);
                if (!info.isFile()) continue;
                m_walletProfile->addItem(
                    QStringLiteral("%1 — %2").arg(info.dir().dirName(), info.absoluteFilePath()),
                    info.absoluteFilePath());
            }
            QSettings settings;
            const QString wanted = previous.isEmpty()
                ? settings.value(QStringLiteral("horizon/config/wallet-profile-path")).toString()
                : previous;
            int selected = m_walletProfile->findData(wanted);
            // Discovery only proposes local wallets. A clean installation must
            // never select one or ingest its credentials until the user
            // explicitly chooses it. GAPMINER_R4_RPC_CONFIG remains an
            // explicit launch-time opt-in.
            if (selected < 0 && !privateConfigPath.isEmpty()) {
                selected = m_walletProfile->findData(
                    QFileInfo(privateConfigPath).absoluteFilePath());
            }
            // A sole local Gapcoin profile is unambiguous. Load it into memory
            // so wallet-authenticated history/difficulty works on first launch;
            // Diamond search itself remains available when the wallet is off.
            // Multiple wallets still require an explicit operator choice.
            if (wanted.isEmpty() && m_walletProfile->count() == 2) selected = 1;
            m_walletProfile->setCurrentIndex(std::max(0, selected));
            loadWalletProfile(m_walletProfile->currentIndex());
        };
        connect(m_walletProfile, &QComboBox::currentIndexChanged, page, loadWalletProfile);
        if (!m_externalGpuAttachReadOnly) discoverWallets();
        const QString launchOnlyRpcPassword =
            qEnvironmentVariable("GAPMINER_R4_RPC_PASSWORD");
        if (!launchOnlyRpcPassword.isEmpty()) {
            m_rpcPassword->setText(launchOnlyRpcPassword);
            qunsetenv("GAPMINER_R4_RPC_PASSWORD");
        }
        const QString requestedEngine = qEnvironmentVariable("GAPMINER_R4_ENGINE").toLower();
        if (requestedEngine == QLatin1String("gpu") || requestedEngine == QLatin1String("gpu-crt")) {
            m_engine->setCurrentIndex(1);
        } else if (requestedEngine == QLatin1String("diamond") ||
                   requestedEngine == QLatin1String("diamond-crst")) {
            const int diamondIndex = m_engine->findData(QStringLiteral("diamond-crst"));
            if (diamondIndex >= 0) m_engine->setCurrentIndex(diamondIndex);
        }
        bool gpuIndexOk = false;
        const int requestedGpu = qEnvironmentVariableIntValue("GAPMINER_R4_GPU_INDEX", &gpuIndexOk);
        if (gpuIndexOk) m_gpuIndex->setValue(std::clamp(requestedGpu, 0, 15));
        m_gpuUuid->setText(qEnvironmentVariable("GAPMINER_R4_GPU_UUID"));
        const auto updateGpuControls = [this](int index) {
            const QString engineId = m_engine->itemData(index).toString();
            const bool diamond = engineId == QLatin1String("diamond-crst");
            const bool gpu = diamond || engineId == QLatin1String("gpu-crt");
            m_geometry->setEnabled(!diamond);
            m_gpuIndex->setEnabled(gpu && !diamond);
            m_gpuUuid->setEnabled(gpu);
            m_diamondShift->setEnabled(diamond);
            m_diamondTargetMerit->setEnabled(diamond);
            m_diamondRows->setEnabled(diamond);
            m_diamondBatchRows->setEnabled(diamond);
            m_diamondProofWorkers->setEnabled(diamond);
            if (m_diamondStart) m_diamondStart->setEnabled(
                diamond && m_miner.state() == QProcess::NotRunning &&
                m_auxGpuMiner.state() == QProcess::NotRunning);
        };
        connect(m_engine, &QComboBox::currentIndexChanged, page, updateGpuControls);
        updateGpuControls(m_engine->currentIndex());

        form->addRow(QStringLiteral("Wallet profile"), m_walletProfile);
        form->addRow(QStringLiteral("Wallet RPC URL"), m_rpcUrl);
        form->addRow(QStringLiteral("RPC port"), m_rpcPort);
        form->addRow(QStringLiteral("RPC user"), m_rpcUser);
        form->addRow(QStringLiteral("RPC password"), m_rpcPassword);
        form->addRow(QStringLiteral("Engine mode"), m_engine);
        form->addRow(QStringLiteral("CUDA device"), m_gpuIndex);
        form->addRow(QStringLiteral("GPU UUID (preferred)"), m_gpuUuid);
        for (QWidget* retired : {static_cast<QWidget*>(m_geometry), static_cast<QWidget*>(m_diamondShift),
                 static_cast<QWidget*>(m_diamondTargetMerit), static_cast<QWidget*>(m_diamondRows),
                 static_cast<QWidget*>(m_diamondBatchRows), static_cast<QWidget*>(m_diamondProofWorkers)})
            retired->hide();
        cardLayout->addLayout(form);
        auto* profileActions = new QHBoxLayout;
        auto* detectWallets = new QPushButton(QStringLiteral("DETECT / REFRESH WALLETS"), card);
        auto* loadWallet = new QPushButton(QStringLiteral("LOAD SELECTED PROFILE"), card);
        auto* testWallet = new QPushButton(QStringLiteral("CONNECT / TEST WALLET"), card);
        auto* saveSettings = new QPushButton(QStringLiteral("SAVE MINING CONFIGURATION"), card);
        auto* automationStatus = new QLabel(QStringLiteral(
            "AUTO-DETECTION READY · PASSWORDS STAY IN MEMORY"), card);
        automationStatus->setObjectName(QStringLiteral("configHint"));
        detectWallets->setToolTip(QStringLiteral(
            "Rescan the standard Gapcoin data directories and GAPMINER_R4_RPC_CONFIG."));
        loadWallet->setToolTip(QStringLiteral(
            "Reload RPC host, port and credentials from the selected wallet's gapcoin.conf."));
        testWallet->setToolTip(QStringLiteral(
            "Test the selected wallet RPC credentials and report its chain height without starting any miner."));
        saveSettings->setToolTip(QStringLiteral(
            "Save the wallet, engine and per-resource routing used by the next ON action. RPC passwords are never duplicated into Horizon settings."));
        profileActions->addWidget(detectWallets);
        profileActions->addWidget(loadWallet);
        profileActions->addWidget(testWallet);
        profileActions->addWidget(saveSettings);
        profileActions->addStretch(1);
        cardLayout->addLayout(profileActions);
        cardLayout->addWidget(automationStatus);
        connect(detectWallets, &QPushButton::clicked, page,
                [discoverWallets, automationStatus] {
            discoverWallets();
            automationStatus->setText(QStringLiteral("WALLET DISCOVERY REFRESHED"));
        });
        connect(loadWallet, &QPushButton::clicked, page,
                [this, loadWalletProfile, automationStatus] {
            loadWalletProfile(m_walletProfile->currentIndex());
            automationStatus->setText(m_walletProfile->currentData().toString().isEmpty()
                ? QStringLiteral("MANUAL PROFILE · NOTHING TO LOAD")
                : QStringLiteral("SELECTED WALLET PROFILE LOADED"));
        });
        connect(testWallet, &QPushButton::clicked, page,
                [this, automationStatus] { testWalletConnection(automationStatus); });
        connect(saveSettings, &QPushButton::clicked, page,
                [this, automationStatus] {
            QString discovererError;
            const QString discoverer = HorizonDiscovererName(
                m_discoverer ? m_discoverer->text() : QString{}, &discovererError);
            if (discoverer.isEmpty()) {
                automationStatus->setText(
                    QStringLiteral("CONFIGURATION NOT SAVED · %1").arg(discovererError));
                return;
            }
            QSettings settings;
            settings.setValue(QStringLiteral("horizon/config/wallet-profile-path"),
                              m_walletProfile->currentData().toString());
            settings.setValue(QStringLiteral("horizon/config/rpc-url"), m_rpcUrl->text().trimmed());
            settings.setValue(QStringLiteral("horizon/config/rpc-port"), m_rpcPort->value());
            settings.setValue(QStringLiteral("horizon/config/rpc-user"), m_rpcUser->text());
            settings.setValue(QStringLiteral("horizon/config/engine"), m_engine->currentText());
            settings.setValue(QStringLiteral("horizon/config/geometry"), m_geometry->currentText());
            settings.setValue(QStringLiteral("horizon/config/gpu-index"), m_gpuIndex->value());
            settings.setValue(QStringLiteral("horizon/config/gpu-uuid"), m_gpuUuid->text().trimmed());
            settings.setValue(QStringLiteral("horizon/diamond/shift"), m_diamondShift->value());
            settings.setValue(QStringLiteral("horizon/diamond/target-merit"),
                              m_diamondTargetMerit->value());
            settings.setValue(QStringLiteral("horizon/diamond/rows-per-band-v2"),
                              m_diamondRows->value());
            settings.setValue(QStringLiteral("horizon/diamond/batch-rows"),
                              m_diamondBatchRows->value());
            settings.setValue(QStringLiteral("horizon/diamond/proof-workers"),
                              m_diamondProofWorkers->value());
            settings.setValue(QStringLiteral("horizon/science/discoverer-user"),
                              m_discoverer ? m_discoverer->text().trimmed() : QString{});
            for (auto route = m_resourceRouteTarget.cbegin();
                 route != m_resourceRouteTarget.cend(); ++route) {
                settings.setValue(resourceRouteSettingsKey(
                    route.key(), QStringLiteral("target")), route.value());
                settings.setValue(resourceRouteSettingsKey(
                    route.key(), route.value() + QStringLiteral("-profile")),
                    m_resourceRouteProfile.value(route.key()));
            }
            settings.sync();
            if (settings.status() == QSettings::NoError) {
                m_discovererInput = m_discoverer ? m_discoverer->text().trimmed() : QString{};
                if (m_archiveExportPage) {
                    m_archiveExportPage->setDiscovererInput(m_discovererInput);
                }
                if (m_discovererPreview) {
                    m_discovererPreview->setText(
                        QStringLiteral("SAVED AS · %1").arg(discoverer));
                }
            }
            automationStatus->setText(settings.status() == QSettings::NoError
                ? QStringLiteral("MINING CONFIGURATION SAVED · NEXT ON USES THESE VALUES · PASSWORD NOT STORED")
                : QStringLiteral("SETTINGS SAVE FAILED"));
        });
        {
            QSettings settings;
            if (settings.contains(QStringLiteral("horizon/config/rpc-url")))
                m_rpcUrl->setText(settings.value(QStringLiteral("horizon/config/rpc-url")).toString());
            if (settings.contains(QStringLiteral("horizon/config/rpc-port")))
                m_rpcPort->setValue(settings.value(QStringLiteral("horizon/config/rpc-port")).toInt());
            if (settings.contains(QStringLiteral("horizon/config/rpc-user")))
                m_rpcUser->setText(settings.value(QStringLiteral("horizon/config/rpc-user")).toString());
            const int engineIndex = m_engine->findText(
                settings.value(QStringLiteral("horizon/config/engine")).toString());
            if (engineIndex >= 0) m_engine->setCurrentIndex(engineIndex);
            const int geometryIndex = m_geometry->findText(
                settings.value(QStringLiteral("horizon/config/geometry")).toString());
            if (geometryIndex >= 0) m_geometry->setCurrentIndex(geometryIndex);
            if (settings.contains(QStringLiteral("horizon/config/gpu-index")))
                m_gpuIndex->setValue(settings.value(QStringLiteral("horizon/config/gpu-index")).toInt());
            if (settings.contains(QStringLiteral("horizon/config/gpu-uuid")))
                m_gpuUuid->setText(settings.value(QStringLiteral("horizon/config/gpu-uuid")).toString());
            if (settings.contains(QStringLiteral("horizon/diamond/shift")))
                m_diamondShift->setValue(settings.value(QStringLiteral("horizon/diamond/shift")).toInt());
            if (settings.contains(QStringLiteral("horizon/diamond/target-merit")))
                m_diamondTargetMerit->setValue(settings.value(QStringLiteral("horizon/diamond/target-merit")).toInt());
            if (settings.contains(QStringLiteral("horizon/diamond/rows-per-band-v2")))
                m_diamondRows->setValue(settings.value(
                    QStringLiteral("horizon/diamond/rows-per-band-v2")).toInt());
            if (settings.contains(QStringLiteral("horizon/diamond/batch-rows")))
                m_diamondBatchRows->setValue(settings.value(QStringLiteral("horizon/diamond/batch-rows")).toInt());
            if (settings.contains(QStringLiteral("horizon/diamond/proof-workers")))
                m_diamondProofWorkers->setValue(settings.value(QStringLiteral("horizon/diamond/proof-workers")).toInt());
        }
        // Diamond is the product path. Stale per-user Golden settings must
        // never silently route an ON click back into GPU-CRT. A deliberate
        // launch-time override remains available only for internal rollback.
        const QString normalizedEngine = requestedEngine.isEmpty()
            ? QStringLiteral("gpu-crt")
            : (requestedEngine == QLatin1String("diamond")
                   ? QStringLiteral("diamond-crst") : requestedEngine);
        const int requestedIndex = m_engine->findData(normalizedEngine);
        if (requestedIndex >= 0) m_engine->setCurrentIndex(requestedIndex);
        // Explicit launch binding wins over a stale saved selection, just as
        // the explicit engine override above does. Never start a reserved GPU.
        if(gpuIndexOk)m_gpuIndex->setValue(std::max(0,requestedGpu));
        const QString explicitGpuUuid=qEnvironmentVariable("GAPMINER_R4_GPU_UUID").trimmed();
        if(!explicitGpuUuid.isEmpty())m_gpuUuid->setText(explicitGpuUuid);
        if (m_externalGpuAttachReadOnly) {
            m_walletProfile->setEnabled(false);
            m_rpcUrl->setEnabled(false);
            m_rpcPort->setEnabled(false);
            m_rpcUser->setEnabled(false);
            m_rpcPassword->clear();
            m_rpcPassword->setEnabled(false);
            detectWallets->setEnabled(false);
            loadWallet->setEnabled(false);
            testWallet->setEnabled(false);
            saveSettings->setEnabled(false);
            automationStatus->setText(
                QStringLiteral("EXTERNAL JOURNALS · WALLET CREDENTIALS NOT LOADED"));
        }
        outer->addWidget(card);

        auto* diamondCard = new QFrame(page);
        diamondCard->setObjectName(QStringLiteral("configCard"));
        auto* diamondLayout = new QVBoxLayout(diamondCard);
        diamondLayout->setContentsMargins(20, 15, 20, 17);
        auto* diamondTitle = new QLabel(
            QStringLiteral("DIAMOND · CRST GAPCOIN NETWORK ENGINE"), diamondCard);
        diamondTitle->setObjectName(QStringLiteral("configCardTitle"));
        auto* diamondHint = new QLabel(QStringLiteral(
            "Diamond dev consumes real Gapcoin wallet templates continuously, keeps the Golden stale-generation and sole submission chain, and emits SEARCHING → EXACT telemetry per physical GPU. Shift 512 / M22 is the only network-qualified geometry; every other visible target fails closed until measured."),
            diamondCard);
        diamondHint->setObjectName(QStringLiteral("configHint"));
        diamondHint->setWordWrap(true);
        auto* diamondActions = new QHBoxLayout;
        m_diamondStart = new QPushButton(QStringLiteral("START DIAMOND"), diamondCard);
        m_diamondStop = new QPushButton(QStringLiteral("STOP DIAMOND"), diamondCard);
        m_diamondStart->setEnabled(diamondModeSelected());
        m_diamondStop->setEnabled(false);
        m_diamondStatus = new QLabel(QStringLiteral("READY · SELECT DIAMOND ENGINE"), diamondCard);
        m_diamondStatus->setObjectName(QStringLiteral("configHint"));
        m_diamondStatus->setWordWrap(true);
        diamondActions->addWidget(m_diamondStart);
        diamondActions->addWidget(m_diamondStop);
        diamondActions->addStretch(1);
        diamondLayout->addWidget(diamondTitle);
        diamondLayout->addWidget(diamondHint);
        diamondLayout->addLayout(diamondActions);
        diamondLayout->addWidget(m_diamondStatus);
        connect(m_diamondStart, &QPushButton::clicked, page,
                [this] { configureAndStart(); });
        connect(m_diamondStop, &QPushButton::clicked, page,
                [this] {
            stopMiner();
            m_diamondStart->setEnabled(diamondModeSelected());
            m_diamondStop->setEnabled(false);
            m_diamondStatus->setText(QStringLiteral("DIAMOND NETWORK LANES STOPPING"));
        });
        diamondCard->hide();

        m_resourceRouteCard = new QFrame(page);
        m_resourceRouteCard->setObjectName(QStringLiteral("configCard"));
        auto* routeLayout = new QVBoxLayout(m_resourceRouteCard);
        routeLayout->setContentsMargins(20, 15, 20, 17);
        auto* routeTitle = new QLabel(QStringLiteral("RESOURCE ROUTING"), m_resourceRouteCard);
        routeTitle->setObjectName(QStringLiteral("configCardTitle"));
        auto* routeHint = new QLabel(QStringLiteral(
            "Choose independently where every CPU socket and GPU mines. Changing one lane never redirects another active lane."),
            m_resourceRouteCard);
        routeHint->setObjectName(QStringLiteral("configHint"));
        routeHint->setWordWrap(true);
        m_resourceRouteRows = new QVBoxLayout;
        m_resourceRouteRows->setSpacing(7);
        m_resourceRouteEmpty = new QLabel(
            QStringLiteral("DISCOVERING LOCAL CPU/GPU RESOURCES…"), m_resourceRouteCard);
        m_resourceRouteEmpty->setObjectName(QStringLiteral("configHint"));
        m_resourceRouteRows->addWidget(m_resourceRouteEmpty);
        routeLayout->addWidget(routeTitle);
        routeLayout->addWidget(routeHint);
        routeLayout->addLayout(m_resourceRouteRows);
        outer->addWidget(m_resourceRouteCard);

        auto* identityCard = new QFrame(page);
        identityCard->setObjectName(QStringLiteral("configCard"));
        auto* identityLayout = new QVBoxLayout(identityCard);
        identityLayout->setContentsMargins(20, 15, 20, 17);
        auto* identityTitle = new QLabel(QStringLiteral("SCIENTIFIC DISCOVERER IDENTITY"), identityCard);
        identityTitle->setObjectName(QStringLiteral("configCardTitle"));
        auto* identityRow = new QHBoxLayout;
        m_discoverer = new QLineEdit(identityCard);
        m_discoverer->setPlaceholderText(QStringLiteral("Optional username"));
        QSettings identitySettings;
        m_discovererInput = identitySettings.value(
            QStringLiteral("horizon/science/discoverer-user")).toString().trimmed();
        m_discoverer->setText(m_discovererInput);
        m_discovererPreview = new QLabel(identityCard);
        m_discovererPreview->setObjectName(QStringLiteral("configHint"));
        identityRow->addWidget(m_discoverer, 1); identityRow->addWidget(m_discovererPreview, 1);
        auto updateDiscoverer = [this] {
            QString error;
            const QString resolved = HorizonDiscovererName(m_discoverer->text(), &error);
            m_discovererPreview->setText(resolved.isEmpty()
                ? QStringLiteral("INVALID · %1").arg(error)
                : QStringLiteral("READY TO SAVE AS · %1").arg(resolved));
        };
        connect(m_discoverer, &QLineEdit::textChanged, page, updateDiscoverer);
        updateDiscoverer();
        auto* identityHint = new QLabel(QStringLiteral(
            "Empty → gapcoin. A username becomes “username (gapcoin)”; the suffix is fixed."), identityCard);
        identityHint->setObjectName(QStringLiteral("configHint"));
        identityHint->setWordWrap(true);
        identityLayout->addWidget(identityTitle); identityLayout->addLayout(identityRow);
        identityLayout->addWidget(identityHint);
        outer->addWidget(identityCard);
        auto* note = new QLabel(QStringLiteral(
            "Passwords stay in memory only. MINE WITH THIS CRT starts the graphics card; the ON / OFF buttons of tab 01 stop and restart it."), page);
        note->setObjectName(QStringLiteral("configHint"));
        note->setWordWrap(true);
        outer->addWidget(note);
        outer->addStretch(1);
        auto* scroll = new QScrollArea(this);
        scroll->setObjectName(QStringLiteral("horizonConfigScroll"));
        scroll->setFrameShape(QFrame::NoFrame);
        scroll->setWidgetResizable(true);
        scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        scroll->setWidget(page);
        scroll->setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
            "QScrollArea#horizonConfigScroll{background:#02131a;border:0;}"
            "QScrollArea#horizonConfigScroll>QWidget>QWidget{background:#02131a;}"));
        return scroll;
    }

    QString resourceRouteSettingsKey(const QString& deviceId, const QString& field) const
    {
        const QByteArray digest = QCryptographicHash::hash(
            deviceId.toUtf8(), QCryptographicHash::Sha256).toHex().left(16);
        return QStringLiteral("horizon/routes/%1/%2")
            .arg(QString::fromLatin1(digest), field);
    }

    void refreshResourceRouting(const QVector<FrontierResourceDevice>& devices)
    {
        if (!m_resourceRouteRows || !m_walletProfile) return;
        QStringList signatureParts;
        for (const FrontierResourceDevice& device : devices) {
            signatureParts.append(device.deviceId + QLatin1Char('|') + device.name);
        }
        signatureParts.append(QStringLiteral("wallets=%1").arg(m_walletProfile->count()));
        if (m_poolPage) {
            for (const auto& choice : m_poolPage->savedProfileChoices()) {
                signatureParts.append(QStringLiteral("pool=%1|%2")
                    .arg(choice.first, choice.second));
            }
        }
        const QString signature = signatureParts.join(QLatin1Char('\n'));
        if (signature == m_resourceRouteSignature) return;
        m_resourceRouteSignature = signature;

        while (QLayoutItem* item = m_resourceRouteRows->takeAt(0)) {
            if (QWidget* widget = item->widget()) widget->deleteLater();
            delete item;
        }
        m_resourceRouteTargets.clear();
        m_resourceRouteProfiles.clear();
        m_resourceRouteTarget.clear();
        m_resourceRouteProfile.clear();

        if (devices.isEmpty()) {
            m_resourceRouteEmpty = new QLabel(
                QStringLiteral("NO LOCAL MINING RESOURCE DISCOVERED"), m_resourceRouteCard);
            m_resourceRouteEmpty->setObjectName(QStringLiteral("configHint"));
            m_resourceRouteRows->addWidget(m_resourceRouteEmpty);
            return;
        }

        QSettings settings;
        for (const FrontierResourceDevice& device : devices) {
            auto* row = new QFrame(m_resourceRouteCard);
            row->setStyleSheet(QStringLiteral(
                "QFrame{background:#03151c;border:1px solid #1f5660;border-radius:9px;}"
                "QLabel{border:0;color:#dffbf5;font:600 9px monospace;}"));
            auto* rowLayout = new QHBoxLayout(row);
            rowLayout->setContentsMargins(10, 6, 10, 6);
            auto* identity = new QLabel(
                QStringLiteral("%1 · %2").arg(device.kind, device.name), row);
            identity->setToolTip(device.deviceId);
            auto* target = new QComboBox(row);
            target->addItem(QStringLiteral("SOLO WALLET"), QStringLiteral("solo"));
            target->addItem(QStringLiteral("SUPRNOVA POOL"), QStringLiteral("pool"));
            auto* profile = new QComboBox(row);
            const QString savedTarget = settings.value(
                resourceRouteSettingsKey(device.deviceId, QStringLiteral("target")),
                QStringLiteral("solo")).toString();
            const QString savedProfile = settings.value(
                resourceRouteSettingsKey(device.deviceId,
                    savedTarget + QStringLiteral("-profile")),
                settings.value(resourceRouteSettingsKey(
                    device.deviceId, QStringLiteral("profile")),
                    QStringLiteral("manual"))).toString();
            const auto populateProfiles = [this, profile](const QString& destination,
                                                          const QString& selected) {
                profile->blockSignals(true);
                profile->clear();
                if (destination == QLatin1String("pool")) {
                    const auto choices = m_poolPage
                        ? m_poolPage->savedProfileChoices()
                        : QVector<QPair<QString, QString>>{};
                    for (const auto& choice : choices) {
                        profile->addItem(QStringLiteral("POOL · %1").arg(choice.second),
                                         choice.first);
                    }
                    if (profile->count() == 0) {
                        profile->addItem(QStringLiteral("CREATE A POOL PROFILE FIRST"), QString{});
                    }
                } else {
                    profile->addItem(QStringLiteral("CURRENT / MANUAL WALLET"),
                                     QStringLiteral("manual"));
                    for (int index = 1; index < m_walletProfile->count(); ++index) {
                        profile->addItem(m_walletProfile->itemText(index),
                                         m_walletProfile->itemData(index));
                    }
                }
                const int restore = profile->findData(selected);
                profile->setCurrentIndex(restore >= 0 ? restore : 0);
                profile->setEnabled(!(destination == QLatin1String("pool") &&
                                      profile->currentData().toString().isEmpty()));
                profile->blockSignals(false);
            };
            const int targetIndex = target->findData(savedTarget);
            target->setCurrentIndex(targetIndex >= 0 ? targetIndex : 0);
            populateProfiles(target->currentData().toString(), savedProfile);
            m_resourceRouteTarget.insert(device.deviceId, target->currentData().toString());
            m_resourceRouteProfile.insert(device.deviceId, profile->currentData().toString());
            m_resourceRouteTargets.insert(device.deviceId, target);
            m_resourceRouteProfiles.insert(device.deviceId, profile);
            connect(target, &QComboBox::currentIndexChanged, row,
                    [this, deviceId = device.deviceId, target, profile,
                     populateProfiles](int) {
                const QString value = target->currentData().toString();
                QSettings settings;
                const QString selected = settings.value(resourceRouteSettingsKey(
                    deviceId, value + QStringLiteral("-profile")),
                    value == QLatin1String("solo") ? QStringLiteral("manual") : QString{}).toString();
                populateProfiles(value, selected);
                m_resourceRouteTarget.insert(deviceId, value);
                m_resourceRouteProfile.insert(deviceId, profile->currentData().toString());
            });
            connect(profile, &QComboBox::currentIndexChanged, row,
                    [this, deviceId = device.deviceId, profile](int) {
                const QString value = profile->currentData().toString();
                m_resourceRouteProfile.insert(deviceId, value);
            });
            rowLayout->addWidget(identity, 2);
            rowLayout->addWidget(target, 1);
            rowLayout->addWidget(profile, 2);
            m_resourceRouteRows->addWidget(row);
        }
    }

    static bool validateMiningConnection(const LegacyR4MiningConnection& connection,
                                         QString& error)
    {
        if (connection.host.trimmed().isEmpty() || connection.port < 1 ||
            connection.port > 65535 || connection.user.isEmpty() ||
            connection.password.isEmpty()) {
            error = connection.poolMode
                ? QStringLiteral("POOL PROFILE NEEDS A VALID HOST, PORT, WORKER AND SESSION PASSWORD")
                : QStringLiteral("WALLET ROUTE NEEDS A VALID RPC URL, PORT, USER AND PASSWORD");
            return false;
        }
        return true;
    }

    bool currentWalletConnection(LegacyR4MiningConnection& connection,
                                 QString& error) const
    {
        const QString privateConfigPath = qEnvironmentVariable("GAPMINER_R4_RPC_CONFIG");
        if (!privateConfigPath.isEmpty()) {
            QFile config(privateConfigPath);
            if (!config.open(QIODevice::ReadOnly | QIODevice::Text)) {
                error = QStringLiteral("PRIVATE WALLET RPC CONFIG CANNOT BE READ");
                return false;
            }
            QString rpcHost = QStringLiteral("127.0.0.1");
            connection = LegacyR4MiningConnection{};
            connection.port = 31397;
            for (const QString& sourceLine : QString::fromUtf8(config.readAll()).split('\n')) {
                const QString line = sourceLine.trimmed();
                if (line.startsWith(QLatin1String("rpcuser="))) {
                    connection.user = line.mid(8);
                } else if (line.startsWith(QLatin1String("rpcpassword="))) {
                    connection.password = line.mid(12);
                } else if (line.startsWith(QLatin1String("rpcport="))) {
                    connection.port = line.mid(8).toInt();
                } else if (line.startsWith(QLatin1String("rpcconnect="))) {
                    rpcHost = line.mid(11);
                }
            }
            connection.host = QStringLiteral("http://%1").arg(rpcHost);
            connection.label = QStringLiteral("SOLO · PRIVATE CONFIG");
            return validateMiningConnection(connection, error);
        }
        connection = LegacyR4MiningConnection{};
        connection.host = m_rpcUrl ? m_rpcUrl->text().trimmed() : QString{};
        connection.port = m_rpcPort ? m_rpcPort->value() : 0;
        connection.user = m_rpcUser ? m_rpcUser->text() : QString{};
        connection.password = m_rpcPassword ? m_rpcPassword->text() : QString{};
        connection.label = QStringLiteral("SOLO WALLET");
        return validateMiningConnection(connection, error);
    }

    bool resolveResourceConnection(const QString& deviceId,
                                   LegacyR4MiningConnection& connection,
                                   QString& error) const
    {
        const QString destination = m_resourceRouteTarget.value(
            deviceId, QStringLiteral("solo"));
        const QString profileId = m_resourceRouteProfile.value(
            deviceId, destination == QLatin1String("solo")
                ? QStringLiteral("manual") : QString{});
        if (destination == QLatin1String("pool")) {
            if (profileId.isEmpty()) {
                error = QStringLiteral("ASSIGN A SAVED POOL PROFILE TO THIS RESOURCE IN CONFIG");
                return false;
            }
            HorizonPoolProfile profile;
            if (!m_poolPage || !m_poolPage->resolveSavedProfile(profileId, profile, error)) {
                return false;
            }
            connection.poolMode = true;
            connection.host = profile.host.trimmed();
            connection.port = profile.port;
            connection.user = profile.worker;
            connection.password = profile.password;
            connection.label = QStringLiteral("POOL · %1").arg(profile.label);
            return validateMiningConnection(connection, error);
        }
        if (profileId == QLatin1String("manual") || profileId.isEmpty()) {
            return currentWalletConnection(connection, error);
        }
        QFile config(profileId);
        if (!config.open(QIODevice::ReadOnly | QIODevice::Text)) {
            error = QStringLiteral("ASSIGNED WALLET PROFILE CANNOT BE READ");
            return false;
        }
        QString rpcHost = QStringLiteral("127.0.0.1");
        connection = LegacyR4MiningConnection{};
        connection.port = 31397;
        for (const QString& sourceLine : QString::fromUtf8(config.readAll()).split('\n')) {
            const QString line = sourceLine.trimmed();
            if (line.startsWith(QLatin1String("rpcuser="))) connection.user = line.mid(8);
            else if (line.startsWith(QLatin1String("rpcpassword="))) connection.password = line.mid(12);
            else if (line.startsWith(QLatin1String("rpcport="))) connection.port = line.mid(8).toInt();
            else if (line.startsWith(QLatin1String("rpcconnect="))) rpcHost = line.mid(11);
        }
        connection.host = QStringLiteral("http://%1").arg(rpcHost);
        connection.label = QStringLiteral("SOLO · %1").arg(QFileInfo(profileId).fileName());
        return validateMiningConnection(connection, error);
    }

    static void appendMiningConnectionArguments(
        QStringList& args, const LegacyR4MiningConnection& connection)
    {
        args << QStringLiteral("-o") << connection.host
             << QStringLiteral("-p") << QString::number(connection.port)
             << QStringLiteral("-u") << connection.user
             << QStringLiteral("-x") << connection.password;
        if (connection.poolMode) args << QStringLiteral("--stratum");
    }

    static QString persistentGapId(const FrontierGapEvent& event)
    {
        const QString material = QStringLiteral("%1|%2|%3|%4|%5|%6|%7")
            .arg(event.runId,
                 event.candidateId,
                 event.observedUtc.toUTC().toString(Qt::ISODateWithMs),
                 event.exactGap.isEmpty() ? event.gap : event.exactGap,
                 event.meritDecimal.isEmpty() ? event.merit : event.meritDecimal,
                 event.endpointLeft,
                 event.endpointRight);
        return QString::fromLatin1(
            QCryptographicHash::hash(material.toUtf8(), QCryptographicHash::Sha256).toHex());
    }

    static QString explicitHexInteger(QString value)
    {
        value = value.trimmed();
        if (value.startsWith(QStringLiteral("0x"), Qt::CaseInsensitive)) value.remove(0, 2);
        static const QRegularExpression hex(QStringLiteral("^[0-9a-f]+$"),
            QRegularExpression::CaseInsensitiveOption);
        if (!hex.match(value).hasMatch()) return {};
        return QStringLiteral("0x") + value.toLower();
    }

    static QString canonicalHash256(QString value)
    {
        value = value.trimmed();
        if (value.startsWith(QStringLiteral("0x"), Qt::CaseInsensitive)) value.remove(0, 2);
        static const QRegularExpression hex(QStringLiteral("^[0-9a-f]{1,64}$"),
            QRegularExpression::CaseInsensitiveOption);
        if (!hex.match(value).hasMatch()) return {};
        return value.toLower().rightJustified(64, QLatin1Char('0'));
    }

    static std::optional<FrontierGapEvent> canonicalPersistentGapEvent(
        const FrontierGapEvent& source)
    {
        static const QRegularExpression sha256(QStringLiteral("^[0-9a-f]{64}$"),
            QRegularExpression::CaseInsensitiveOption);
        FrontierGapEvent event = source;
        event.endpointLeft = HexIntegerToDecimal(source.endpointLeft);
        event.endpointRight = HexIntegerToDecimal(source.endpointRight);
        const QString exactGap = source.exactGap.isEmpty() ? source.gap : source.exactGap;
        if (!sha256.match(event.candidateId).hasMatch() ||
            event.endpointLeft.isEmpty() || event.endpointRight.isEmpty() ||
            !DecimalDifferenceEquals(event.endpointLeft, event.endpointRight, exactGap) ||
            event.certificateKind != QLatin1String("GAPCOIN-0.16.3-PRP-ADJACENCY")) {
            return std::nullopt;
        }
        event.gap = exactGap;
        event.exactGap = exactGap;
        // Keep the actually observed verifier boundary; node acceptance is not
        // a fabricated host replay or a blockchain inclusion confirmation.
        if (source.proofState != QLatin1String("node_accepted_pending_canonical"))
            event.proofState = QStringLiteral("host_validated");
        event.epistemicStatus = QStringLiteral("EXACT_GAPCOIN_PRP");
        event.certificateSha256 = event.candidateId.toLower();
        event.blockHash = canonicalHash256(event.blockHash);
        return event;
    }

    static QJsonObject persistentGapObject(const FrontierGapEvent& event,
                                           const QString& historyId)
    {
        QJsonObject object;
        object.insert(QStringLiteral("schema"), QStringLiteral("gapminer-r4-exact-gap-history-v1"));
        object.insert(QStringLiteral("history_id"), historyId);
        object.insert(QStringLiteral("run_id"), event.runId);
        object.insert(QStringLiteral("sequence"), static_cast<double>(event.sequence));
        object.insert(QStringLiteral("observed_utc"),
                      event.observedUtc.toUTC().toString(Qt::ISODateWithMs));
        object.insert(QStringLiteral("verified_utc"),
                      event.verifiedUtc.toUTC().toString(Qt::ISODateWithMs));
        object.insert(QStringLiteral("domain_id"), event.domainId);
        object.insert(QStringLiteral("segment"), event.segment);
        object.insert(QStringLiteral("candidate_id"), event.candidateId);
        object.insert(QStringLiteral("gap"), event.gap);
        object.insert(QStringLiteral("exact_gap"), event.exactGap);
        object.insert(QStringLiteral("merit"), event.merit);
        object.insert(QStringLiteral("merit_decimal"), event.meritDecimal);
        object.insert(QStringLiteral("merit_q48"), event.meritQ48);
        object.insert(QStringLiteral("network_target_q48"), event.networkTargetQ48);
        object.insert(QStringLiteral("epistemic_status"), event.epistemicStatus);
        object.insert(QStringLiteral("proof_state"), event.proofState);
        object.insert(QStringLiteral("endpoint_left"), event.endpointLeft);
        object.insert(QStringLiteral("endpoint_right"), event.endpointRight);
        object.insert(QStringLiteral("block_height"), event.blockHeight);
        object.insert(QStringLiteral("block_hash"), event.blockHash);
        object.insert(QStringLiteral("certificate_kind"), event.certificateKind);
        object.insert(QStringLiteral("certificate_sha256"), event.certificateSha256);
        object.insert(QStringLiteral("device_id"), event.gpuUuid);
        if (event.numberBits) object.insert(QStringLiteral("number_bits"), *event.numberBits);
        if (event.computeShift) object.insert(QStringLiteral("compute_shift"), *event.computeShift);
        return object;
    }

    static std::optional<FrontierGapEvent> parsePersistentGapObject(
        const QJsonObject& object, QString& historyId)
    {
        if (object.value(QStringLiteral("schema")).toString() !=
            QLatin1String("gapminer-r4-exact-gap-history-v1")) return std::nullopt;
        historyId = object.value(QStringLiteral("history_id")).toString();
        FrontierGapEvent event;
        event.runId = object.value(QStringLiteral("run_id")).toString();
        const double sequence = object.value(QStringLiteral("sequence")).toDouble(-1.0);
        event.observedUtc = QDateTime::fromString(
            object.value(QStringLiteral("observed_utc")).toString(), Qt::ISODateWithMs);
        event.verifiedUtc = QDateTime::fromString(
            object.value(QStringLiteral("verified_utc")).toString(), Qt::ISODateWithMs);
        event.domainId = object.value(QStringLiteral("domain_id")).toString();
        event.segment = object.value(QStringLiteral("segment")).toString();
        event.candidateId = object.value(QStringLiteral("candidate_id")).toString();
        event.gap = object.value(QStringLiteral("gap")).toString();
        event.exactGap = object.value(QStringLiteral("exact_gap")).toString();
        event.merit = object.value(QStringLiteral("merit")).toString();
        event.meritDecimal = object.value(QStringLiteral("merit_decimal")).toString();
        event.meritQ48 = object.value(QStringLiteral("merit_q48")).toString();
        event.networkTargetQ48 = object.value(QStringLiteral("network_target_q48")).toString();
        event.epistemicStatus = object.value(QStringLiteral("epistemic_status")).toString();
        event.proofState = object.value(QStringLiteral("proof_state")).toString();
        event.endpointLeft = object.value(QStringLiteral("endpoint_left")).toString();
        event.endpointRight = object.value(QStringLiteral("endpoint_right")).toString();
        event.blockHeight = object.value(QStringLiteral("block_height")).toString();
        event.blockHash = object.value(QStringLiteral("block_hash")).toString();
        event.certificateKind = object.value(QStringLiteral("certificate_kind")).toString();
        event.certificateSha256 = object.value(QStringLiteral("certificate_sha256")).toString();
        event.gpuUuid = object.value(QStringLiteral("device_id")).toString();
        if (object.value(QStringLiteral("number_bits")).isDouble()) {
            event.numberBits = object.value(QStringLiteral("number_bits")).toInt();
        }
        if (object.value(QStringLiteral("compute_shift")).isDouble()) {
            event.computeShift = object.value(QStringLiteral("compute_shift")).toInt();
        }
        bool gapOk = false;
        bool meritOk = false;
        const double gap = (event.exactGap.isEmpty() ? event.gap : event.exactGap).toDouble(&gapOk);
        const double merit = (event.meritDecimal.isEmpty() ? event.merit
                                                            : event.meritDecimal).toDouble(&meritOk);
        if (historyId.size() != 64 || event.runId.isEmpty() || event.candidateId.isEmpty() ||
            !event.observedUtc.isValid() || !std::isfinite(sequence) || sequence < 0.0 ||
            std::floor(sequence) != sequence || !gapOk || !meritOk || gap <= 0.0 || merit <= 0.0) {
            return std::nullopt;
        }
        event.sequence = static_cast<qint64>(sequence);
        if (persistentGapId(event).compare(historyId, Qt::CaseInsensitive) != 0) {
            return std::nullopt;
        }
        return event;
    }

    void loadPersistentGapHistory()
    {
        if (m_gapHistoryPath.isEmpty() || m_historyLoader.isOpen()) return;
        // Show the newest durable results first.  A multi-megabyte append-only
        // journal otherwise paints its oldest dates for several frames while
        // the bounded forward scan catches up, which looks like data loss.
        // The forward loader still replays the whole file and the history-id
        // set makes the two passes exactly deduplicating.
        QFile recent(m_gapHistoryPath);
        if (recent.open(QIODevice::ReadOnly)) {
            constexpr qint64 recentWindowBytes = 4 * 1024 * 1024;
            constexpr int recentMaximumLines = 4096;
            constexpr qint64 maxLineBytes = 64 * 1024;
            const qint64 start = std::max<qint64>(0, recent.size() - recentWindowBytes);
            if (recent.seek(start)) {
                if (start > 0) recent.readLine(maxLineBytes + 1);
                const QList<QByteArray> lines = recent.readAll().split('\n');
                const int first = std::max(0, static_cast<int>(lines.size()) -
                                                 recentMaximumLines);
                m_canvas->beginGraphDataBatch();
                for (int index = first; index < lines.size(); ++index) {
                    admitPersistentGapLine(lines.at(index));
                }
                m_canvas->endGraphDataBatch();
            }
        }
        m_historyLoader.setFileName(m_gapHistoryPath);
        if (!m_historyLoader.open(QIODevice::ReadOnly)) return;
        if (!m_historyLoadTimer.isActive()) {
            m_historyLoadTimer.setInterval(0);
            connect(&m_historyLoadTimer, &QTimer::timeout, this,
                    [this] { loadPersistentGapHistoryChunk(); });
            m_historyLoadTimer.start();
        }
    }

    void loadPersistentGapHistoryChunk()
    {
        if (!m_historyLoader.isOpen()) {
            m_historyLoadTimer.stop();
            return;
        }
        constexpr qint64 maxLineBytes = 64 * 1024;
        int lines = 0;
        QElapsedTimer budget;
        budget.start();
        m_canvas->beginGraphDataBatch();
        while (!m_historyLoader.atEnd() && lines++ < 2048 && budget.elapsed() < 12) {
            admitPersistentGapLine(m_historyLoader.readLine(maxLineBytes + 1));
        }
        m_canvas->endGraphDataBatch();
        if (m_historyLoader.atEnd()) {
            m_historyLoadTimer.stop();
            m_historyLoader.close();
        }
    }

    bool admitPersistentGapLine(const QByteArray& rawLine)
    {
        constexpr qint64 maxLineBytes = 64 * 1024;
        const QByteArray line = rawLine.trimmed();
        if (line.isEmpty() || line.size() > maxLineBytes) return false;
        QJsonParseError error;
        const QJsonDocument document = QJsonDocument::fromJson(line, &error);
        if (error.error != QJsonParseError::NoError || !document.isObject()) return false;
        QString historyId;
        const auto event = parsePersistentGapObject(document.object(), historyId);
        if (!event || m_persistentHistoryIds.contains(historyId)) return false;
        m_persistentHistoryIds.insert(historyId);
        const bool cpu = event->gpuUuid.startsWith(QStringLiteral("CPU-"),
                                                    Qt::CaseInsensitive);
        m_canvas->addGapEvent(*event, cpu);
        return true;
    }

    void appendPersistentGapHistory(const FrontierGapEvent& event)
    {
        if (m_gapHistoryPath.isEmpty()) return;
        const QString historyId = persistentGapId(event);
        if (m_persistentHistoryIds.contains(historyId)) return;
        const QFileInfo info(m_gapHistoryPath);
        if (!QDir().mkpath(info.absolutePath())) return;
        QLockFile lock(m_gapHistoryPath + QStringLiteral(".lock"));
        lock.setStaleLockTime(30000);
        if (!lock.tryLock(1000)) return;
        QFile file(m_gapHistoryPath);
        if (!file.open(QIODevice::ReadWrite)) return;
        if (file.size() > 0) {
            if (!file.seek(file.size() - 1)) return;
            const QByteArray tail = file.read(1);
            if (!file.seek(file.size())) return;
            // Isolate a crash-truncated record before appending the next
            // canonical line; the reader rejects that isolated fragment.
            if (tail != QByteArray("\n", 1) && file.write("\n", 1) != 1) return;
        } else if (!file.seek(0)) {
            return;
        }
        const QByteArray payload = QJsonDocument(
            persistentGapObject(event, historyId)).toJson(QJsonDocument::Compact) + '\n';
        if (file.write(payload) != payload.size() || !file.flush()) return;
        // A graph point, science-catalogue row or export candidate must never
        // become visible before its canonical JSONL record has reached the OS
        // durable-write boundary.  QFile::flush() alone only drains Qt's
        // userspace buffer.
#ifdef Q_OS_WIN
        if (_commit(file.handle()) != 0) return;
#else
        if (::fsync(file.handle()) != 0) return;
#endif
        // Close the writer before the science workspace consumes the exact
        // line.  In particular, never clear/reload the catalogue while the
        // Windows append handle is still live.
        file.close();
        m_persistentHistoryIds.insert(historyId);
        // Before the post-show archive bootstrap completes, this durable
        // canonical line is deliberately left for that bootstrap's complete
        // journal scan/backfill.  Once initialized, live admission is O(1).
        if (m_archiveExportPage && m_archiveExportInitialized) {
            QString scienceError;
            if (!m_archiveExportPage->admitDurableJournalLine(payload, &scienceError)) {
                qWarning().noquote() << "Archive rejected persisted record"
                                     << historyId << scienceError;
            }
        }
    }

    void refreshNetworkStats()
    {
        if (m_walletCliPath.isEmpty() || m_networkProbe.state() != QProcess::NotRunning) return;
        QStringList arguments;
        if (!m_walletDataDirectory.isEmpty()) {
            arguments << QStringLiteral("-datadir=%1").arg(m_walletDataDirectory);
        }
        arguments << QStringLiteral("getmininginfo");
        m_networkProbe.start(m_walletCliPath, arguments, QIODevice::ReadOnly);
    }

    void testWalletConnection(QLabel* status)
    {
        LegacyR4MiningConnection connection;
        QString validationError;
        if (!currentWalletConnection(connection, validationError)) {
            if (status) status->setText(
                QStringLiteral("WALLET TEST FAILED · %1").arg(validationError));
            return;
        }
        if (m_rpcNetwork == nullptr || m_walletTestReply != nullptr) {
            if (status) status->setText(m_walletTestReply
                ? QStringLiteral("WALLET TEST ALREADY RUNNING")
                : QStringLiteral("WALLET TEST UNAVAILABLE"));
            return;
        }
        QUrl url(connection.host.trimmed());
        if (!url.isValid() ||
            (url.scheme().compare(QStringLiteral("http"), Qt::CaseInsensitive) != 0 &&
             url.scheme().compare(QStringLiteral("https"), Qt::CaseInsensitive) != 0)) {
            if (status) status->setText(QStringLiteral("WALLET TEST FAILED · INVALID RPC URL"));
            return;
        }
        if (url.port() < 0) url.setPort(connection.port);
        if (url.path().isEmpty()) url.setPath(QStringLiteral("/"));
        QNetworkRequest request(url);
        request.setHeader(QNetworkRequest::ContentTypeHeader,
                          QStringLiteral("application/json"));
        request.setTransferTimeout(6000);
        request.setRawHeader("Authorization", "Basic " +
            QStringLiteral("%1:%2").arg(connection.user, connection.password)
                .toUtf8().toBase64());
        const QJsonObject call{
            {QStringLiteral("jsonrpc"), QStringLiteral("1.0")},
            {QStringLiteral("id"), QStringLiteral("horizon-wallet-test")},
            {QStringLiteral("method"), QStringLiteral("getblockcount")},
            {QStringLiteral("params"), QJsonArray{}}};
        if (status) status->setText(QStringLiteral("CONNECTING TO WALLET RPC…"));
        QNetworkReply* reply = m_rpcNetwork->post(
            request, QJsonDocument(call).toJson(QJsonDocument::Compact));
        m_walletTestReply = reply;
        connect(reply, &QNetworkReply::finished, this, [this, reply, status] {
            if (m_walletTestReply == reply) m_walletTestReply = nullptr;
            const auto networkError = reply->error();
            const QString networkMessage = reply->errorString();
            const QByteArray payload = reply->readAll();
            reply->deleteLater();
            if (networkError != QNetworkReply::NoError) {
                if (status) status->setText(
                    QStringLiteral("WALLET TEST FAILED · %1").arg(networkMessage));
                return;
            }
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(payload, &parseError);
            const QJsonObject object = document.object();
            const QJsonValue rpcError = object.value(QStringLiteral("error"));
            bool heightOk = false;
            const qint64 height = object.value(QStringLiteral("result"))
                .toVariant().toLongLong(&heightOk);
            if (parseError.error != QJsonParseError::NoError || !document.isObject() ||
                (!rpcError.isNull() && !rpcError.isUndefined()) || !heightOk || height < 0) {
                if (status) status->setText(
                    QStringLiteral("WALLET TEST FAILED · INVALID RPC RESPONSE"));
                return;
            }
            m_canvas->markLegacyRpcSuccess(QDateTime::currentDateTimeUtc());
            if (status) status->setText(
                QStringLiteral("WALLET CONNECTED · HEIGHT %1 · MINER NOT STARTED").arg(height));
        });
    }

    using DifficultyRpcResult = QHash<int, QJsonValue>;
    using DifficultyBlockMap = QHash<int, QPair<qint64, double>>;

    void recordDifficultyBackfillDiagnostic(const QString& status,
                                            const QString& detail,
                                            int sampleCount = 0)
    {
        if (m_difficultyDiagnosticPath.isEmpty()) return;
        const QFileInfo info(m_difficultyDiagnosticPath);
        if (!QDir().mkpath(info.absolutePath())) return;
        QUrl rpcUrl(m_rpcUrl ? m_rpcUrl->text().trimmed() : QString{});
        QJsonObject record{
            {QStringLiteral("schema"), QStringLiteral("horizon-difficulty-backfill-diagnostic-v1")},
            {QStringLiteral("utc"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)},
            {QStringLiteral("status"), status},
            {QStringLiteral("detail"), detail},
            {QStringLiteral("generation"), static_cast<qint64>(m_difficultyGeneration)},
            {QStringLiteral("range_min_utc_ms"), m_activeDifficultyMinMs},
            {QStringLiteral("range_max_utc_ms"), m_activeDifficultyMaxMs},
            {QStringLiteral("rpc_host"), rpcUrl.host()},
            {QStringLiteral("rpc_port"), rpcUrl.port(m_rpcPort ? m_rpcPort->value() : -1)},
            {QStringLiteral("rpc_user_present"), m_rpcUser && !m_rpcUser->text().isEmpty()},
            {QStringLiteral("rpc_password_present"), m_rpcPassword && !m_rpcPassword->text().isEmpty()},
            {QStringLiteral("samples"), sampleCount},
            {QStringLiteral("elapsed_ms"), m_difficultyStartedUtcMs > 0
                ? QDateTime::currentMSecsSinceEpoch() - m_difficultyStartedUtcMs : 0}};
        QFile file(m_difficultyDiagnosticPath);
        if (!file.open(QIODevice::WriteOnly | QIODevice::Append)) return;
        file.write(QJsonDocument(record).toJson(QJsonDocument::Compact));
        file.write("\n");
        file.flush();
    }

    void sendDifficultyRpcBatch(
        quint64 generation,
        const QJsonArray& calls,
        std::function<void(const DifficultyRpcResult&, const QString&)> completed)
    {
        if (generation != m_difficultyGeneration || !m_difficultyBackfillStarted ||
            m_rpcNetwork == nullptr || calls.isEmpty()) {
            completed({}, QStringLiteral("stale or empty JSON-RPC request"));
            return;
        }
        QUrl url(m_rpcUrl ? m_rpcUrl->text().trimmed() : QString{});
        if (!url.isValid() ||
            (url.scheme().compare(QStringLiteral("http"), Qt::CaseInsensitive) != 0 &&
             url.scheme().compare(QStringLiteral("https"), Qt::CaseInsensitive) != 0)) {
            completed({}, QStringLiteral("invalid wallet RPC URL"));
            return;
        }
        if (url.port() < 0 && m_rpcPort) url.setPort(m_rpcPort->value());
        if (url.path().isEmpty()) url.setPath(QStringLiteral("/"));
        QNetworkRequest request(url);
        request.setHeader(QNetworkRequest::ContentTypeHeader,
                          QStringLiteral("application/json"));
        request.setTransferTimeout(8000);
        const QByteArray credentials = QStringLiteral("%1:%2")
            .arg(m_rpcUser ? m_rpcUser->text() : QString{},
                 m_rpcPassword ? m_rpcPassword->text() : QString{})
            .toUtf8();
        request.setRawHeader("Authorization", "Basic " + credentials.toBase64());
        const qsizetype expectedResponseCount = calls.size();
        QNetworkReply* reply = m_rpcNetwork->post(
            request, QJsonDocument(calls).toJson(QJsonDocument::Compact));
        m_difficultyReply = reply;
        connect(reply, &QNetworkReply::finished, this,
                [this, reply, generation, expectedResponseCount,
                 completed = std::move(completed)]() mutable {
            if (m_difficultyReply == reply) m_difficultyReply = nullptr;
            const QNetworkReply::NetworkError networkError = reply->error();
            const QString networkMessage = reply->errorString();
            const QByteArray payload = reply->readAll();
            reply->deleteLater();
            if (generation != m_difficultyGeneration || !m_difficultyBackfillStarted) return;
            if (networkError != QNetworkReply::NoError) {
                completed({}, QStringLiteral("wallet JSON-RPC transport: %1")
                                  .arg(networkMessage));
                return;
            }
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(payload, &parseError);
            if (parseError.error != QJsonParseError::NoError ||
                (!document.isArray() && !document.isObject())) {
                completed({}, QStringLiteral("wallet JSON-RPC returned invalid JSON"));
                return;
            }
            QJsonArray responses = document.isArray()
                ? document.array() : QJsonArray{document.object()};
            DifficultyRpcResult results;
            for (const QJsonValue& value : responses) {
                if (!value.isObject()) {
                    completed({}, QStringLiteral("wallet JSON-RPC response is not an object"));
                    return;
                }
                const QJsonObject response = value.toObject();
                const int id = response.value(QStringLiteral("id")).toInt(-1);
                const QJsonValue error = response.value(QStringLiteral("error"));
                if (id < 0 || (!error.isNull() && !error.isUndefined())) {
                    completed({}, QStringLiteral("wallet JSON-RPC rejected a request"));
                    return;
                }
                results.insert(id, response.value(QStringLiteral("result")));
            }
            if (results.size() != expectedResponseCount) {
                completed({}, QStringLiteral("wallet JSON-RPC response count mismatch"));
                return;
            }
            completed(results, {});
        });
    }

    void fetchDifficultyBlocks(
        quint64 generation,
        QVector<int> heights,
        std::function<void(const DifficultyBlockMap&, const QString&)> completed)
    {
        std::sort(heights.begin(), heights.end());
        heights.erase(std::unique(heights.begin(), heights.end()), heights.end());
        QJsonArray hashCalls;
        QHash<int, int> hashIdToHeight;
        for (int height : heights) {
            const int id = ++m_difficultyRpcSerial;
            hashIdToHeight.insert(id, height);
            hashCalls.append(QJsonObject{
                {QStringLiteral("jsonrpc"), QStringLiteral("1.0")},
                {QStringLiteral("id"), id},
                {QStringLiteral("method"), QStringLiteral("getblockhash")},
                {QStringLiteral("params"), QJsonArray{height}}});
        }
        sendDifficultyRpcBatch(generation, hashCalls,
            [this, generation, hashIdToHeight, completed = std::move(completed)](
                const DifficultyRpcResult& hashes, const QString& error) mutable {
            if (!error.isEmpty()) { completed({}, error); return; }
            QJsonArray blockCalls;
            QHash<int, int> blockIdToHeight;
            for (auto iterator = hashIdToHeight.cbegin();
                 iterator != hashIdToHeight.cend(); ++iterator) {
                const QString hash = hashes.value(iterator.key()).toString();
                if (hash.isEmpty()) {
                    completed({}, QStringLiteral("wallet returned an empty block hash"));
                    return;
                }
                const int id = ++m_difficultyRpcSerial;
                blockIdToHeight.insert(id, iterator.value());
                blockCalls.append(QJsonObject{
                    {QStringLiteral("jsonrpc"), QStringLiteral("1.0")},
                    {QStringLiteral("id"), id},
                    {QStringLiteral("method"), QStringLiteral("getblockheader")},
                    {QStringLiteral("params"), QJsonArray{hash}}});
            }
            sendDifficultyRpcBatch(generation, blockCalls,
                [blockIdToHeight, completed = std::move(completed)](
                    const DifficultyRpcResult& blocks, const QString& blockError) mutable {
                if (!blockError.isEmpty()) { completed({}, blockError); return; }
                DifficultyBlockMap parsed;
                for (auto iterator = blockIdToHeight.cbegin();
                     iterator != blockIdToHeight.cend(); ++iterator) {
                    const QJsonObject block = blocks.value(iterator.key()).toObject();
                    const qint64 time = block.value(QStringLiteral("time"))
                        .toVariant().toLongLong();
                    const double difficulty = block.value(QStringLiteral("difficulty")).toDouble();
                    if (time <= 0 || !std::isfinite(difficulty) || difficulty <= 0.0) {
                        completed({}, QStringLiteral("wallet block lacks time or difficulty"));
                        return;
                    }
                    parsed.insert(iterator.value(), qMakePair(time, difficulty));
                }
                completed(parsed, {});
            });
        });
    }

    void fetchDifficultyBlocksChunked(
        quint64 generation,
        const QVector<int>& heights,
        int offset,
        DifficultyBlockMap accumulated,
        std::function<void(const DifficultyBlockMap&, const QString&)> completed)
    {
        if (generation != m_difficultyGeneration || !m_difficultyBackfillStarted) return;
        if (offset >= heights.size()) {
            completed(accumulated, {});
            return;
        }
        // One wallet batch covers the complete 33-point calibration in the
        // ordinary case.  The graph publishes the received block atomically;
        // it never flashes 8 progressively rebuilt partial curves.
        constexpr int chunkSize = 64;
        const int end = std::min(offset + chunkSize, static_cast<int>(heights.size()));
        QVector<int> chunk;
        chunk.reserve(end - offset);
        for (int index = offset; index < end; ++index) chunk.append(heights.at(index));
        fetchDifficultyBlocks(generation, chunk,
            [this, generation, heights, end, accumulated = std::move(accumulated),
             completed = std::move(completed)](
                const DifficultyBlockMap& received, const QString& error) mutable {
            if (!error.isEmpty()) { completed({}, error); return; }
            m_canvas->beginGraphDataBatch();
            for (auto iterator = received.cbegin(); iterator != received.cend(); ++iterator) {
                accumulated.insert(iterator.key(), iterator.value());
                m_canvas->addLegacyDifficultySample(
                    QDateTime::fromSecsSinceEpoch(iterator->first, QTimeZone::UTC),
                    iterator->second, true);
            }
            m_canvas->endGraphDataBatch();
            m_difficultySamplesLoaded = accumulated.size();
            recordDifficultyBackfillDiagnostic(
                QStringLiteral("PROGRESS"),
                QStringLiteral("historical headers admitted progressively"),
                accumulated.size());
            QTimer::singleShot(0, this,
                [this, generation, heights, end, accumulated = std::move(accumulated),
                 completed = std::move(completed)]() mutable {
                    fetchDifficultyBlocksChunked(generation, heights, end,
                                                 std::move(accumulated),
                                                 std::move(completed));
                });
        });
    }

    void failDifficultyBackfill(quint64 generation, const QString& reason)
    {
        if (generation != m_difficultyGeneration) return;
        ++m_difficultyGeneration;
        m_difficultyBackfillTimeout.stop();
        if (m_difficultyReply) {
            QNetworkReply* reply = m_difficultyReply;
            m_difficultyReply = nullptr;
            reply->abort();
        }
        m_difficultyBackfillStarted = false;
        recordDifficultyBackfillDiagnostic(QStringLiteral("FAIL"), reason,
                                           m_difficultySamplesLoaded);
        qWarning().noquote() << "Difficulty backfill failed:" << reason;
        const bool rangeChanged =
            m_requestedDifficultyMinMs != m_activeDifficultyMinMs ||
            m_requestedDifficultyMaxMs != m_activeDifficultyMaxMs;
        if (rangeChanged) m_difficultyRetryCount = 0;
        if (rangeChanged || m_difficultyRetryCount < 1) {
            if (!rangeChanged) ++m_difficultyRetryCount;
            QTimer::singleShot(1500, this, [this] { startDifficultyBackfill(); });
        }
    }

    void completeDifficultyBackfill(quint64 generation,
                                    const DifficultyBlockMap& samples)
    {
        if (generation != m_difficultyGeneration || !m_difficultyBackfillStarted) return;
        // Samples were already admitted by fetchDifficultyBlocksChunked().
        // Replaying all of them here used to pay a second insertion/repaint.
        m_canvas->addLegacyDifficultyCoverage(
            m_activeDifficultyMinMs, m_activeDifficultyMaxMs);
        m_difficultyBackfillTimeout.stop();
        m_difficultyBackfillStarted = false;
        m_difficultyRetryCount = 0;
        m_cachedDifficultyMinMs = m_activeDifficultyMinMs;
        m_cachedDifficultyMaxMs = m_activeDifficultyMaxMs;
        m_difficultySamplesLoaded = samples.size();
        recordDifficultyBackfillDiagnostic(
            QStringLiteral("PASS"), QStringLiteral("viewport covered"), samples.size());
        m_canvas->update();
        if (m_requestedDifficultyMinMs != m_activeDifficultyMinMs ||
            m_requestedDifficultyMaxMs != m_activeDifficultyMaxMs) {
            m_difficultyRequestTimer.start();
        }
    }

    void startEstimatedDifficultySampling(quint64 generation)
    {
        if (generation != m_difficultyGeneration || !m_difficultyBackfillStarted) return;
        const int anchorHeight = std::max(0, m_difficultyTip - 4096);
        fetchDifficultyBlocks(generation, {anchorHeight, m_difficultyTip},
            [this, generation](const DifficultyBlockMap& blocks, const QString& error) {
            if (!error.isEmpty()) { failDifficultyBackfill(generation, error); return; }
            const int anchorHeight = std::max(0, m_difficultyTip - 4096);
            if (!blocks.contains(anchorHeight) || !blocks.contains(m_difficultyTip)) {
                failDifficultyBackfill(generation,
                                       QStringLiteral("difficulty calibration blocks missing"));
                return;
            }
            const qint64 anchorTime = blocks.value(anchorHeight).first;
            const qint64 tipTime = blocks.value(m_difficultyTip).first;
            const int heightDistance = m_difficultyTip - anchorHeight;
            const double secondsPerBlock = heightDistance > 0
                ? static_cast<double>(tipTime - anchorTime) / heightDistance : 150.0;
            if (!std::isfinite(secondsPerBlock) || secondsPerBlock < 10.0 ||
                secondsPerBlock > 3600.0) {
                failDifficultyBackfill(generation,
                                       QStringLiteral("invalid chain-time calibration"));
                return;
            }
            const auto estimatedHeight = [&](qint64 targetSeconds) {
                const double estimate = m_difficultyTip +
                    (targetSeconds - tipTime) / secondsPerBlock;
                return std::clamp(static_cast<int>(std::floor(estimate)),
                                  0, m_difficultyTip);
            };
            int firstEstimate = estimatedHeight(m_difficultyTargets[0]);
            int lastEstimate = estimatedHeight(m_difficultyTargets[1]);
            if (lastEstimate < firstEstimate) std::swap(firstEstimate, lastEstimate);
            const int estimatedSpan = std::max(1, lastEstimate - firstEstimate);
            // A full-span margin on both sides is deliberately conservative:
            // it tolerates large historical variations in block cadence while
            // avoiding dozens of serial binary-search RPC round trips.
            const int margin = std::max(256, estimatedSpan);
            const int first = std::max(0, firstEstimate - margin);
            const int last = std::min(m_difficultyTip, lastEstimate + margin);
            QVector<int> sampleHeights;
            constexpr int sampleCount = 33;
            for (int index = 0; index < sampleCount; ++index) {
                sampleHeights.append(first + static_cast<int>(
                    static_cast<qint64>(last - first) * index / (sampleCount - 1)));
            }
            fetchDifficultyBlocksChunked(generation, sampleHeights, 0, {},
                [this, generation, first, last, tipTime](
                    const DifficultyBlockMap& samples, const QString& sampleError) {
                if (!sampleError.isEmpty()) {
                    failDifficultyBackfill(generation, sampleError);
                    return;
                }
                qint64 minimumTime = std::numeric_limits<qint64>::max();
                qint64 maximumTime = std::numeric_limits<qint64>::min();
                for (const auto& sample : samples) {
                    minimumTime = std::min(minimumTime, sample.first);
                    maximumTime = std::max(maximumTime, sample.first);
                }
                const qint64 requiredMaximum = std::min(m_difficultyTargets[1], tipTime);
                if ((first > 0 && minimumTime > m_difficultyTargets[0]) ||
                    (last < m_difficultyTip && maximumTime < requiredMaximum)) {
                    failDifficultyBackfill(generation,
                                           QStringLiteral("estimated range did not cover viewport"));
                    return;
                }
                completeDifficultyBackfill(generation, samples);
            });
        });
    }

    void startDifficultyBackfill()
    {
        if (m_difficultyBackfillStarted || m_rpcNetwork == nullptr) return;
        if (m_requestedDifficultyMaxMs <= m_requestedDifficultyMinMs) return;
        if (m_cachedDifficultyMinMs <= m_requestedDifficultyMinMs &&
            m_cachedDifficultyMaxMs >= m_requestedDifficultyMaxMs) return;
        m_difficultyBackfillStarted = true;
        m_activeDifficultyMinMs = m_requestedDifficultyMinMs;
        m_activeDifficultyMaxMs = m_requestedDifficultyMaxMs;
        const qint64 fromSeconds = std::max<qint64>(0, m_activeDifficultyMinMs / 1000);
        const qint64 toSeconds = std::max<qint64>(
            fromSeconds + 1, (m_activeDifficultyMaxMs + 999) / 1000);
        const quint64 generation = ++m_difficultyGeneration;
        m_difficultyStartedUtcMs = QDateTime::currentMSecsSinceEpoch();
        m_difficultySamplesLoaded = 0;
        m_difficultyTargets = {fromSeconds, toSeconds};
        recordDifficultyBackfillDiagnostic(
            QStringLiteral("START"), QStringLiteral("direct JSON-RPC progressive backfill"));
        m_difficultyBackfillTimeout.start();
        const int id = ++m_difficultyRpcSerial;
        sendDifficultyRpcBatch(generation,
            QJsonArray{QJsonObject{
                {QStringLiteral("jsonrpc"), QStringLiteral("1.0")},
                {QStringLiteral("id"), id},
                {QStringLiteral("method"), QStringLiteral("getblockcount")},
                {QStringLiteral("params"), QJsonArray{}}}},
            [this, generation, id](const DifficultyRpcResult& results,
                                   const QString& error) {
            if (!error.isEmpty()) { failDifficultyBackfill(generation, error); return; }
            const int tip = results.value(id).toInt(-1);
            if (tip < 0) {
                failDifficultyBackfill(generation,
                                       QStringLiteral("wallet returned an invalid block count"));
                return;
            }
            m_difficultyTip = tip;
            startEstimatedDifficultySampling(generation);
        });
    }

    void attachExternalGpuJournals(QString primaryJournal,
                                   QString primaryGpuUuid,
                                   QString auxiliaryJournal,
                                   QString auxiliaryGpuUuid)
    {
        m_externalGpuAttachReadOnly = true;
        m_gpuMode = true;

        m_resultJournalPath = QFileInfo(primaryJournal).absoluteFilePath();
        m_resultJournalOffset = QFileInfo(m_resultJournalPath).size();
        m_resultJournalPending.clear();
        m_seenResultIds.clear();
        m_resultVerificationStages.clear();
        m_resultVerificationCounts = {};
        m_resultJournalSessionId.clear();
        m_lastResultJournalSequence = 0;
        m_structuredTelemetrySeen = false;
        m_lastStructuredTelemetryUtcMs = 0;
        m_snapshot = FrontierTelemetrySnapshot{};
        m_snapshot.authoritative = false;
        m_snapshot.stale = false;
        m_snapshot.terminalSealed = false;
        m_snapshot.runId = QFileInfo(m_resultJournalPath).absoluteDir().dirName();
        m_snapshot.sequence = ++m_sequence;
        m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_snapshot.state = QStringLiteral("attaching");
        m_snapshot.sourceMode = QStringLiteral("live");
        m_snapshot.engineId = QStringLiteral("gapminer-r4-gpu-crt");
        m_snapshot.engineVersion = QStringLiteral("0.16.3-external-journal-v1");
        m_snapshot.engineProfile = QStringLiteral("GPU-CRT · M22 · EXTERNAL JOURNAL · READ-ONLY");
        m_snapshot.engineShift = QStringLiteral("512");
        m_snapshot.numberBits = 768;
        m_snapshot.computeShift = 512;
        m_snapshot.gpuUuid = primaryGpuUuid;
        m_snapshot.gpuName = QStringLiteral("GPU");
        m_snapshot.cumulativeGapCandidates = QStringLiteral("0");
        m_snapshot.gapCandidates = QStringLiteral("0");
        m_snapshot.message = QStringLiteral("Attaching read-only primary GPU journal");
        m_snapshot.raw.insert(QStringLiteral("external_attach_read_only"), true);
        m_canvas->setTelemetrySnapshot(m_snapshot);

        if(auxiliaryJournal.isEmpty()){drainResultJournal();return;}
        m_auxGpuResultJournalPath = QFileInfo(auxiliaryJournal).absoluteFilePath();
        m_auxGpuResultJournalOffset = QFileInfo(m_auxGpuResultJournalPath).size();
        m_auxGpuResultJournalPending.clear();
        m_auxGpuSeenResultIds.clear();
        m_auxGpuVerificationStages.clear();
        m_auxGpuResultJournalSessionId.clear();
        m_auxGpuLastJournalSequence = 0;
        m_auxGpuStructuredTelemetrySeen = false;
        m_auxGpuLastStructuredUtcMs = 0;
        m_auxGpuUuid = auxiliaryGpuUuid;
        m_auxGpuSnapshot = FrontierTelemetrySnapshot{};
        m_auxGpuSnapshot.authoritative = false;
        m_auxGpuSnapshot.stale = false;
        m_auxGpuSnapshot.terminalSealed = false;
        m_auxGpuSnapshot.runId = QFileInfo(m_auxGpuResultJournalPath).absoluteDir().dirName();
        m_auxGpuSnapshot.sequence = ++m_auxGpuSequence;
        m_auxGpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_auxGpuSnapshot.state = QStringLiteral("attaching");
        m_auxGpuSnapshot.sourceMode = QStringLiteral("live");
        m_auxGpuSnapshot.engineId = QStringLiteral("gapminer-r4-gpu-crt");
        m_auxGpuSnapshot.engineVersion = QStringLiteral("0.16.3-external-journal-v1");
        m_auxGpuSnapshot.engineProfile = QStringLiteral("GPU-CRT · M22 · EXTERNAL JOURNAL · READ-ONLY");
        m_auxGpuSnapshot.engineShift = QStringLiteral("512");
        m_auxGpuSnapshot.numberBits = 768;
        m_auxGpuSnapshot.computeShift = 512;
        m_auxGpuSnapshot.gpuUuid = auxiliaryGpuUuid;
        m_auxGpuSnapshot.gpuName = QStringLiteral("GPU");
        m_auxGpuSnapshot.cumulativeGapCandidates = QStringLiteral("0");
        m_auxGpuSnapshot.gapCandidates = QStringLiteral("0");
        m_auxGpuSnapshot.message = QStringLiteral("Attaching read-only auxiliary GPU journal");
        m_auxGpuSnapshot.raw.insert(QStringLiteral("external_attach_read_only"), true);
        m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);

        drainResultJournal();
        drainAuxGpuResultJournal();
    }

    bool diamondModeSelected() const
    {
        return m_engine &&
            m_engine->currentData().toString() == QLatin1String("diamond-crst");
    }

    qulonglong diamondNetworkBandCapacity() const
    {
        // MAX is the qualified S512/M22 full dashboard band used by the
        // Diamond UI.  It is a display/conservation window only: the network
        // process never stops or refreshes work merely because this boundary
        // is crossed.
        constexpr qulonglong kQualifiedFullBandRows = 26007536ull;
        if (!m_diamondRows || m_diamondRows->value() <= 0) {
            return kQualifiedFullBandRows;
        }
        return static_cast<qulonglong>(m_diamondRows->value());
    }

    void decorateDiamondNetworkTelemetry(FrontierTelemetrySnapshot& snapshot,
                                         const QJsonObject& object,
                                         double instantRowsPerSecond,
                                         qulonglong cumulativeRows,
                                         qulonglong cumulativeCandidates,
                                         qulonglong exactTotal,
                                         bool auxiliary)
    {
        qulonglong& rememberedOrdinal = auxiliary
            ? m_auxDiamondBandOrdinal : m_primaryDiamondBandOrdinal;
        qulonglong& candidateBase = auxiliary
            ? m_auxDiamondCandidateBase : m_primaryDiamondCandidateBase;
        qulonglong& exactBase = auxiliary
            ? m_auxDiamondExactBase : m_primaryDiamondExactBase;
        const qulonglong capacity = std::max<qulonglong>(
            1ull, diamondNetworkBandCapacity());
        const qulonglong bandsClosed = cumulativeRows / capacity;
        const qulonglong ordinal = bandsClosed + 1ull;
        const qulonglong bandRows = cumulativeRows % capacity;
        if (rememberedOrdinal == 0ull) {
            rememberedOrdinal = ordinal;
            if (ordinal > 1ull) {
                candidateBase = cumulativeCandidates;
                exactBase = exactTotal;
            }
        } else if (rememberedOrdinal != ordinal) {
            rememberedOrdinal = ordinal;
            // The journal counters are monotone and authoritative.  Reset only
            // the presentation-window baselines; cumulative conservation is
            // retained independently on the right side of the dashboard.
            candidateBase = cumulativeCandidates;
            exactBase = exactTotal;
        }
        const qulonglong bandCandidates = cumulativeCandidates >= candidateBase
            ? cumulativeCandidates - candidateBase : 0ull;
        const qulonglong bandExact = exactTotal >= exactBase
            ? exactTotal - exactBase : 0ull;
        constexpr double kQualifiedLambda = 14.2687639014589;
        const double modelQm = std::exp(-kQualifiedLambda);
        const double expected = modelQm * static_cast<double>(capacity);
        const double radius = 1.96 * std::sqrt(expected);

        snapshot.rateRowsPerSecond = instantRowsPerSecond;
        snapshot.e2eWindowPositionsPerSecond = instantRowsPerSecond;
        snapshot.e2ePositionsPerSecond = instantRowsPerSecond;
        // Diamond's conserved unit is one complete CRST row. Never leak the
        // legacy PRP/pair counters into a Diamond card: they describe a
        // different decomposition and make R333 look like the Golden miner.
        snapshot.powmPerSecond.reset();
        snapshot.gapPairsTestedPerSecond.reset();
        snapshot.gapPairsWindowPerSecond.reset();
        snapshot.gapCandidates = QString::number(cumulativeCandidates);
        snapshot.cumulativeGapCandidates = snapshot.gapCandidates;
        snapshot.raw.insert(QStringLiteral("diamond_continuous"), true);
        snapshot.raw.insert(QStringLiteral("diamond_network_mode"), true);
        snapshot.raw.insert(QStringLiteral("diamond_profile_id"),
                            QStringLiteral("s512-m22-gapcoin-network"));
        snapshot.raw.insert(QStringLiteral("diamond_target_merit"), 22);
        snapshot.raw.insert(QStringLiteral("diamond_band_ordinal"),
                            static_cast<double>(ordinal));
        snapshot.raw.insert(QStringLiteral("diamond_bands_closed"),
                            static_cast<double>(bandsClosed));
        snapshot.raw.insert(QStringLiteral("diamond_geometry_capacity"),
                            static_cast<double>(capacity));
        snapshot.raw.insert(QStringLiteral("diamond_geometry_remaining"),
                            static_cast<double>(capacity - bandRows));
        snapshot.raw.insert(QStringLiteral("diamond_cumulative_rows"),
                            static_cast<double>(cumulativeRows));
        snapshot.raw.insert(QStringLiteral("diamond_band_rows"),
                            static_cast<double>(bandRows));
        snapshot.raw.insert(QStringLiteral("diamond_band_candidates"),
                            static_cast<double>(bandCandidates));
        snapshot.raw.insert(QStringLiteral("diamond_band_exact"),
                            static_cast<double>(bandExact));
        snapshot.raw.insert(QStringLiteral("diamond_exact_total"),
                            static_cast<double>(exactTotal));
        snapshot.raw.insert(QStringLiteral("diamond_geometry_lambda"),
                            kQualifiedLambda);
        snapshot.raw.insert(QStringLiteral("diamond_model_qm"), modelQm);
        snapshot.raw.insert(QStringLiteral("diamond_expected_exact_mean"), expected);
        snapshot.raw.insert(QStringLiteral("diamond_expected_exact_low95"),
                            std::max(0.0, expected - radius));
        snapshot.raw.insert(QStringLiteral("diamond_expected_exact_high95"),
                            expected + radius);
        snapshot.raw.insert(QStringLiteral("diamond_qm_band_live"),
                            bandRows > 0ull
                                ? static_cast<double>(bandExact) /
                                      static_cast<double>(bandRows)
                                : 0.0);
        snapshot.raw.insert(QStringLiteral("diamond_qm_cumulative"),
                            cumulativeRows > 0ull
                                ? static_cast<double>(exactTotal) /
                                      static_cast<double>(cumulativeRows)
                                : 0.0);
        const auto copyCounter = [&snapshot, &object](const char* source,
                                                       const char* target) {
            const QJsonValue value = object.value(QString::fromLatin1(source));
            if (value.isDouble() && std::isfinite(value.toDouble()) &&
                value.toDouble() >= 0.0) {
                snapshot.raw.insert(QString::fromLatin1(target), value);
            }
        };
        copyCounter("elapsed_seconds", "diamond_elapsed_seconds");
        copyCounter("physical_prp_total", "diamond_physical_prp_total");
        copyCounter("host_pow_evaluation_attempts", "diamond_host_pow_attempts");
        copyCounter("target_eligible_pow_pre_stale", "diamond_target_eligible");
        copyCounter("candidate_plans_materialized", "diamond_candidate_plans");
        copyCounter("empty_rows_observed", "diamond_empty_rows_observed");
        copyCounter("empty_rows_forwarded_to_pow", "diamond_empty_rows_forwarded");
        copyCounter("submitted", "diamond_submitted");
        copyCounter("accepted", "diamond_accepted");
        copyCounter("rejected", "diamond_rejected");
        copyCounter("stale", "diamond_stale");
        copyCounter("errors", "diamond_errors");
        snapshot.message = QStringLiteral(
            "Diamond network telemetry · template-bound · continuous");
    }

    static QString diamondRuntimeKey(const QString& gpuUuid)
    {
        return gpuUuid.trimmed().toLower();
    }

    DiamondRuntimeController* diamondRuntime(const QString& gpuUuid) const
    {
        return m_diamondRuntimes.value(diamondRuntimeKey(gpuUuid), nullptr);
    }

    bool anyDiamondRunning() const
    {
        for (DiamondRuntimeController* runtime : m_diamondRuntimes) {
            if (runtime && runtime->running()) return true;
        }
        return false;
    }

    DiamondRuntimeController* ensureDiamondRuntime(const QString& gpuUuid)
    {
        const QString key = diamondRuntimeKey(gpuUuid);
        if (key.isEmpty()) return nullptr;
        if (DiamondRuntimeController* existing = m_diamondRuntimes.value(key, nullptr)) {
            return existing;
        }
        auto* runtime = new DiamondRuntimeController(this);
        m_diamondRuntimes.insert(key, runtime);
        runtime->onSnapshot = [this, key](const FrontierTelemetrySnapshot& snapshot) {
            FrontierTelemetrySnapshot merged = snapshot;
            static const QStringList networkKeys{
                QStringLiteral("legacy_network_primesps"),
                QStringLiteral("legacy_network_difficulty"),
                QStringLiteral("legacy_block_height")};
            for (const QString& networkKey : networkKeys) {
                if (!merged.raw.contains(networkKey) && m_snapshot.raw.contains(networkKey)) {
                    merged.raw.insert(networkKey, m_snapshot.raw.value(networkKey));
                }
            }
            m_diamondSnapshots.insert(key, merged);
            if (m_primaryDiamondUuid.isEmpty()) m_primaryDiamondUuid = key;
            if (key == m_primaryDiamondUuid) {
                m_snapshot = merged;
                m_canvas->setTelemetrySnapshot(merged);
            } else {
                m_canvas->setAdditionalTelemetrySnapshot(key, merged);
            }
            m_gpuMode = true;
            if (m_diamondStatus) {
                m_diamondStatus->setText(QStringLiteral(
                    "%1 GPU ACTIVE · %2 · %3")
                    .arg(std::count_if(m_diamondRuntimes.cbegin(),
                                       m_diamondRuntimes.cend(),
                                       [](DiamondRuntimeController* item) {
                                           return item && item->running();
                                       }))
                    .arg(merged.state.toUpper(), merged.message));
            }
        };
        runtime->onGapEvent = [this, key](const FrontierGapEvent& event) {
            if (FrontierProofStateRank(event.proofState.toStdString()) ==
                FrontierProofRank::Exact) {
                appendPersistentGapHistory(event);
            }
            m_canvas->addGapEvent(event, key != m_primaryDiamondUuid);
        };
        runtime->onStatus = [this, key](const QString& status) {
            if (m_diamondStatus) {
                m_diamondStatus->setText(QStringLiteral("%1 · %2")
                    .arg(key.right(8).toUpper(), status));
            }
        };
        runtime->onFinished = [this, key](int exitCode, QProcess::ExitStatus exitStatus) {
            const QString explicitReason = m_diamondStopReasons.take(key);
            const bool operatorStop = explicitReason == QLatin1String("OPERATOR STOP");
            const QString terminalReason = !explicitReason.isEmpty()
                ? explicitReason
                : QStringLiteral("ENGINE EXITED · CODE %1 · %2")
                      .arg(exitCode)
                      .arg(exitStatus == QProcess::NormalExit
                               ? QStringLiteral("NORMAL") : QStringLiteral("CRASH"));
            FrontierTelemetrySnapshot terminal = m_diamondSnapshots.value(key);
            terminal.authoritative = true;
            terminal.stale = false;
            terminal.terminalSealed = true;
            terminal.state = operatorStop ? QStringLiteral("stopped")
                                          : QStringLiteral("failed");
            terminal.message = terminalReason;
            terminal.error = operatorStop ? QString{} : terminalReason;
            terminal.observedUtc = QDateTime::currentDateTimeUtc();
            terminal.sequence = ++m_sequence;
            terminal.rateRowsPerSecond.reset();
            terminal.kernelPositionsPerSecond.reset();
            terminal.e2ePositionsPerSecond.reset();
            terminal.e2eWindowPositionsPerSecond.reset();
            terminal.powmPerSecond.reset();
            terminal.gapPairsTestedPerSecond.reset();
            terminal.gapPairsWindowPerSecond.reset();
            terminal.kernelDutyFraction.reset();
            terminal.efficiencyPositionsPerJoule.reset();
            m_diamondSnapshots.insert(key, terminal);
            // Keep a UUID-addressable terminal snapshot even when another GPU
            // becomes primary.  A dead lane must never retain a stale ON pill
            // or its last non-zero rate merely because a sibling is healthy.
            m_canvas->setAdditionalTelemetrySnapshot(key, terminal);
            if (key == m_primaryDiamondUuid) {
                m_snapshot = terminal;
                m_canvas->setTelemetrySnapshot(terminal);
                QString replacement;
                for (auto it = m_diamondRuntimes.cbegin();
                     it != m_diamondRuntimes.cend(); ++it) {
                    if (it.key() != key && it.value() && it.value()->running()) {
                        replacement = it.key();
                        break;
                    }
                }
                m_primaryDiamondUuid = replacement;
                if (!replacement.isEmpty() && m_diamondSnapshots.contains(replacement)) {
                    m_snapshot = m_diamondSnapshots.value(replacement);
                    m_canvas->setTelemetrySnapshot(m_snapshot);
                }
            }
            m_gpuMode = anyDiamondRunning();
            if (m_diamondStatus) m_diamondStatus->setText(terminalReason);
            if (m_diamondStart) m_diamondStart->setEnabled(
                diamondModeSelected() && !m_gpuMode);
            if (m_diamondStop) m_diamondStop->setEnabled(m_gpuMode);
        };
        return runtime;
    }

    bool startDiamondRuntime(const QString& gpuUuid, int partitionIndex,
                             int partitionCount, QString& error)
    {
        DiamondRuntimeController* runtime = ensureDiamondRuntime(gpuUuid);
        if (!runtime) {
            error = QStringLiteral("Diamond GPU UUID is absent");
            return false;
        }
        DiamondRuntimeRequest request;
        request.applicationDirectory = m_applicationDirectory;
        request.gpuUuid = gpuUuid;
        request.shift = m_diamondShift->value();
        request.targetMerit = m_diamondTargetMerit->value();
        request.maxRows = m_diamondRows->value();
        request.batchRows = m_diamondBatchRows->value();
        request.proofWorkers = m_diamondProofWorkers->value();
        request.partitionIndex = partitionIndex;
        request.partitionCount = partitionCount;
        request.continuous = true;

        FrontierTelemetrySnapshot starting;
        starting.authoritative = false;
        starting.stale = false;
        starting.state = QStringLiteral("starting");
        starting.sourceMode = QStringLiteral("benchmark");
        starting.engineId = QStringLiteral("diamond-crst-native");
        starting.engineVersion = QStringLiteral("Diamond-RC1");
        starting.engineProfile = QStringLiteral(
            "CRST · SHIFT %1 · M%2 · PARTITION %3/%4")
            .arg(request.shift).arg(request.targetMerit)
            .arg(partitionIndex + 1).arg(partitionCount);
        starting.engineShift = QString::number(request.shift);
        starting.numberBits = request.shift + 256;
        starting.computeShift = request.shift;
        starting.gpuUuid = request.gpuUuid;
        starting.gpuName = QStringLiteral("NVIDIA CUDA GPU");
        starting.cumulativeGapCandidates = QStringLiteral("0");
        starting.gapCandidates = QStringLiteral("0");
        starting.observedUtc = QDateTime::currentDateTimeUtc();
        starting.sequence = ++m_sequence;
        starting.message = QStringLiteral("Diamond native controller starting");
        const QString key = diamondRuntimeKey(gpuUuid);
        m_diamondStopReasons.remove(key);
        m_diamondSnapshots.insert(key, starting);
        if (m_primaryDiamondUuid.isEmpty()) m_primaryDiamondUuid = key;
        if (key == m_primaryDiamondUuid) {
            m_snapshot = starting;
            m_canvas->setTelemetrySnapshot(starting);
        } else {
            m_canvas->setAdditionalTelemetrySnapshot(key, starting);
        }
        return runtime->start(request, error);
    }

    void configureAndStartDiamond(const QString& requestedGpuUuid = {})
    {
        if (m_externalGpuAttachReadOnly) {
            QMessageBox::critical(this, windowTitle(),
                                  QStringLiteral("External journals are attached read-only."));
            return;
        }
        const QString gpuUuid = (requestedGpuUuid.isEmpty()
            ? m_gpuUuid->text() : requestedGpuUuid).trimmed();
        if (!gpuUuid.startsWith(QStringLiteral("GPU-"), Qt::CaseInsensitive)) {
            QMessageBox::critical(this, windowTitle(),
                                  QStringLiteral("Select a physical GPU UUID first."));
            return;
        }
        for (auto it = m_localGpuDevices.cbegin(); it != m_localGpuDevices.cend(); ++it) {
            if (it.key().compare(gpuUuid, Qt::CaseInsensitive) != 0) continue;
            if (it->temperatureC && *it->temperatureC >= 90.0) {
                const QString refusal = QStringLiteral(
                    "Diamond thermal start refused on %1 at %2 °C (limit 90 °C)")
                    .arg(gpuUuid).arg(*it->temperatureC, 0, 'f', 0);
                if (m_diamondStatus) m_diamondStatus->setText(refusal.toUpper());
                QMessageBox::critical(this, windowTitle(), refusal);
                return;
            }
            if (it->temperatureC && *it->temperatureC < 85.0)
                m_diamondThermalStops.remove(gpuUuid.toUpper());
            break;
        }
        if (DiamondRuntimeController* existing = diamondRuntime(gpuUuid);
            existing && existing->running()) {
            if (m_diamondStatus) m_diamondStatus->setText(
                QStringLiteral("DIAMOND IS ALREADY RUNNING ON %1").arg(gpuUuid));
            return;
        }
        if (m_miner.state() != QProcess::NotRunning ||
            m_cpuMiner.state() != QProcess::NotRunning ||
            m_auxGpuMiner.state() != QProcess::NotRunning) {
            const auto answer = QMessageBox::question(
                this, windowTitle(),
                QStringLiteral("Stop the active legacy engine lanes before starting Diamond?"));
            if (answer != QMessageBox::Yes) return;
            stopMiner();
        }
        // Freeze the physical partition map from the complete local inventory
        // before the first launch.  Hot-adding a second GPU must not stop,
        // repartition or reset the already productive first lane.
        if (m_diamondPartitionUuids.isEmpty()) {
            m_diamondPartitionUuids = m_localGpuDevices.keys();
            m_diamondPartitionUuids.erase(
                std::remove_if(m_diamondPartitionUuids.begin(),
                               m_diamondPartitionUuids.end(),
                               [](const QString& value) {
                                   return !value.startsWith(QStringLiteral("GPU-"),
                                                            Qt::CaseInsensitive);
                               }),
                m_diamondPartitionUuids.end());
            if (!m_diamondPartitionUuids.contains(gpuUuid, Qt::CaseInsensitive)) {
                m_diamondPartitionUuids.append(gpuUuid);
            }
            std::sort(m_diamondPartitionUuids.begin(), m_diamondPartitionUuids.end(),
                      [](const QString& a, const QString& b) {
                          return a.compare(b, Qt::CaseInsensitive) < 0;
                      });
            m_diamondPartitionUuids.removeDuplicates();
        }
        if (m_diamondPartitionUuids.size() > 8) {
            QMessageBox::critical(this, windowTitle(),
                                   QStringLiteral("Diamond RC1 exposes eight disjoint geometry partitions."));
            return;
        }
        int partitionIndex = -1;
        for (int index = 0; index < m_diamondPartitionUuids.size(); ++index) {
            if (m_diamondPartitionUuids.at(index).compare(
                    gpuUuid, Qt::CaseInsensitive) == 0) {
                partitionIndex = index;
                break;
            }
        }
        if (partitionIndex < 0) {
            QMessageBox::critical(this, windowTitle(),
                                  QStringLiteral("Diamond GPU is outside the frozen partition map."));
            return;
        }
        if (m_diamondStart) m_diamondStart->setEnabled(false);
        if (m_diamondStop) m_diamondStop->setEnabled(true);
        if (m_diamondStatus) m_diamondStatus->setText(
            QStringLiteral("STARTING GPU PARTITION %1/%2 · PAYLOAD GATE")
                .arg(partitionIndex + 1)
                .arg(m_diamondPartitionUuids.size()));

        QString error;
        if (!startDiamondRuntime(gpuUuid, partitionIndex,
                                 m_diamondPartitionUuids.size(), error)) {
            if (m_diamondStatus) m_diamondStatus->setText(
                QStringLiteral("REFUSED · %1").arg(error));
            QMessageBox::critical(this, windowTitle(), error);
        }
        m_gpuMode = anyDiamondRunning();
        m_tabs->setCurrentIndex(0);
    }

    void stopDiamond(const QString& gpuUuid = {})
    {
        bool stopped = false;
        if (!gpuUuid.isEmpty()) {
            if (DiamondRuntimeController* runtime = diamondRuntime(gpuUuid);
                runtime && runtime->running()) {
                m_diamondStopReasons.insert(diamondRuntimeKey(gpuUuid),
                                            QStringLiteral("OPERATOR STOP"));
                runtime->stop(true);
                stopped = true;
            }
        } else {
            for (auto iterator = m_diamondRuntimes.cbegin();
                 iterator != m_diamondRuntimes.cend(); ++iterator) {
                if (iterator.value() && iterator.value()->running()) {
                    m_diamondStopReasons.insert(iterator.key(),
                                                QStringLiteral("OPERATOR STOP"));
                    iterator.value()->stop(true);
                    stopped = true;
                }
            }
        }
        if (!stopped) {
            if (m_diamondStatus) m_diamondStatus->setText(
                QStringLiteral("DIAMOND IS ALREADY STOPPED"));
            if (m_diamondStart) m_diamondStart->setEnabled(diamondModeSelected());
            if (m_diamondStop) m_diamondStop->setEnabled(false);
            return;
        }
        m_gpuMode = anyDiamondRunning();
        if (m_diamondStatus) m_diamondStatus->setText(
            m_gpuMode ? QStringLiteral("GPU LANE STOPPED · OTHER DIAMOND LANES ACTIVE")
                      : QStringLiteral("DIAMOND STOPPED · CURSORS CHECKPOINTED"));
    }

    void configureAndStart()
    {
        LegacyR4MiningConnection connection;
        QString error;
        if (!currentWalletConnection(connection, error)) {
            if (m_tabs && m_configPage) m_tabs->setCurrentWidget(m_configPage);
            qWarning().noquote() << error;
            return;
        }
        configureAndStart(connection);
    }

    void configureAndStart(const LegacyR4MiningConnection& connection,
                           bool benchmarkRestore = false)
    {
        if (m_externalGpuAttachReadOnly) {
            qWarning("EXTERNAL GPU JOURNALS ARE ATTACHED READ-ONLY");
            return;
        }
        if (!benchmarkRestore && benchmarkLeaseActive() &&
            m_benchmarkSlot == BenchmarkGpuSlot::Primary) {
            qWarning("PRIMARY GPU SLOT IS RESERVED BY THE HORIZON HARDWARE LAB");
            return;
        }
        if (m_miner.state() != QProcess::NotRunning) {
            const auto answer = QMessageBox::question(this, windowTitle(),
                QStringLiteral("Stop the active R4 engine and start a new configuration?"));
            if (answer != QMessageBox::Yes) return;
            stopMiner();
        }
        QString connectionError;
        if (!validateMiningConnection(connection, connectionError)) {
            if (m_tabs) m_tabs->setCurrentWidget(
                connection.poolMode && m_poolPage ? static_cast<QWidget*>(m_poolPage)
                                                  : m_configPage);
            qWarning().noquote() << connectionError;
            return;
        }
        if (!connection.poolMode) {
            const QString selectedConfig = m_walletProfile->currentData().toString();
            m_walletDataDirectory = selectedConfig.isEmpty()
                ? QString{} : QFileInfo(selectedConfig).absolutePath();
            refreshNetworkStats();
        }

        const bool diamondNetwork = diamondModeSelected();
        if (diamondNetwork &&
            (m_diamondShift->value() != 512 || m_diamondTargetMerit->value() != 22)) {
            QMessageBox::critical(
                this, windowTitle(),
                QStringLiteral("DIAMOND NETWORK FAIL-CLOSED: only shift 512 / M22 is qualified."));
            return;
        }

        const QString minerDirectory = CrtLibrary::engineDirectory(m_applicationDirectory);
        const QString minerPath = QDir(minerDirectory).filePath(QStringLiteral("gapminer.exe"));
        const QString cudaPath = QDir(minerDirectory).filePath(QStringLiteral("gapminer-cuda.dll"));
        const QStringList crtFiles{
            QStringLiteral("crt-22m-512s-761-verified.txt"),
            QStringLiteral("crt-30m-512s.txt")};
        const QString configuredCrtOverride =
            qEnvironmentVariable("GAPMINER_SHIM_CRT").trimmed();
        const QString crtPath = configuredCrtOverride.isEmpty()
            ? QDir(QDir(m_applicationDirectory).filePath(QStringLiteral("crt")))
                  .filePath(diamondNetwork ? crtFiles.front()
                                           : crtFiles.at(m_geometry->currentIndex()))
            : QFileInfo(configuredCrtOverride).absoluteFilePath();
        const bool gpuMode = m_engine->currentData().toString() != QLatin1String("cpu-crt");
        const QString requestedGpuUuid = m_gpuUuid->text().trimmed();
        if (!benchmarkRestore && gpuMode && gpuUuidLeased(requestedGpuUuid)) {
            qWarning("TARGET GPU IS RESERVED BY THE HORIZON HARDWARE LAB");
            return;
        }
        const QString engineSha256 = QFileInfo::exists(minerPath)
            ? FileSha256(minerPath) : QString{};
        const bool engineTrusted = !engineSha256.isEmpty() &&
            (engineSha256.compare(QLatin1String(LEGACY_R4_ENGINE_SHA256),
                                  Qt::CaseInsensitive) == 0 ||
             engineSha256.compare(QLatin1String(PACER_INFLIGHT_ENGINE_SHA256),
                                  Qt::CaseInsensitive) == 0 ||
             engineSha256.compare(QLatin1String(FUSED_HALFSTEP_ENGINE_SHA256),
                                   Qt::CaseInsensitive) == 0 ||
             engineSha256.compare(QLatin1String(ROTATING_ANCHOR_ENGINE_SHA256),
                                   Qt::CaseInsensitive) == 0 ||
             GoldenS6Identity::engine(engineSha256));
        const QString crtSha256 = QFileInfo::exists(crtPath)
            ? FileSha256(crtPath) : QString{};
        const bool crtTrusted =
            CrtLibrary::valid(crtPath) || GoldenS6Identity::crt(crtSha256) ||
            crtSha256.compare(QLatin1String(LEGACY_R4_CRT_SHA256),
                               Qt::CaseInsensitive) == 0 ||
            crtSha256.compare(QLatin1String(GOLDEN_S1024_M22_CRT_SHA256),
                               Qt::CaseInsensitive) == 0 ||
            crtSha256.compare(QLatin1String(TARGET_M30_CRT_SHA256),
                               Qt::CaseInsensitive) == 0 ||
            crtSha256.compare(QLatin1String(FUSED_HALFSTEP_PRIMARY_CRT_SHA256),
                               Qt::CaseInsensitive) == 0;
        const QString cudaSha256 = gpuMode && QFileInfo::exists(cudaPath)
            ? FileSha256(cudaPath) : QString{};
        const bool cudaTrusted = !gpuMode ||
            GoldenS6Identity::cuda(cudaSha256) ||
            cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_SHA256),
                               Qt::CaseInsensitive) == 0 ||
            cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_WINDOW_SHA256),
                               Qt::CaseInsensitive) == 0 ||
            cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_TWO_TIER_SHA256),
                               Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(STABLE_MACRO_DYNAMIC_CUDA_SHA256),
                                  Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(DIRECT_LIMB_MACRO_CUDA_SHA256),
                                  Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(W5_DIRECT_SOURCE_CUDA_SHA256),
                                  Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(GOLDEN_SMALLPOWER_CUDA_SHA256),
                                  Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(PACER_SORTED_TAIL_CSR_CUDA_SHA256),
                               Qt::CaseInsensitive) == 0 ||
            cudaSha256.compare(QLatin1String(FUSED_HALFSTEP_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0 ||
            cudaSha256.compare(QLatin1String(ROTATING_ANCHOR_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0 ||
            cudaSha256.compare(QLatin1String(DIAMOND_RC1_NETWORK_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0;
        if (!engineTrusted || !crtTrusted || !cudaTrusted) {
            QMessageBox::critical(this, windowTitle(),
                QStringLiteral(
                    "Release payload integrity check failed. "
                    "engine=%1 trusted=%2 · crt=%3 trusted=%4 · cuda=%5 trusted=%6")
                    .arg(engineSha256,
                         engineTrusted ? QStringLiteral("1") : QStringLiteral("0"),
                         crtSha256,
                         crtTrusted ? QStringLiteral("1") : QStringLiteral("0"),
                         cudaSha256,
                         cudaTrusted ? QStringLiteral("1") : QStringLiteral("0")));
            return;
        }
        QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
        QString sieveProfile = QStringLiteral("SIEVE 1M");
        quint32 activeSievePrimes = 1000000u;
        QString macroProfile = QStringLiteral("MACRO1024");
        bool sparseTpi4 = false;
        QString tpiProfile = QStringLiteral("TPI8");
        quint32 sparseQueueThreads = 64u;
        quint32 gpuInflightContexts = 1u;
        QString queueProfile = QStringLiteral("Q64");
        QString occProfile = QStringLiteral("OCC OFF");
        QString sieveConfigurationError;
        if (gpuMode) CrtLibrary::prepareCascadeRouting(environment);
        if (gpuMode && !ConfigureGpuCrtSieveDepth(
                           environment, requestedGpuUuid, sieveProfile,
                           activeSievePrimes, sieveConfigurationError)) {
            QMessageBox::critical(this, windowTitle(), sieveConfigurationError);
            return;
        }
        if (gpuMode && !ConfigureGpuCrtQueueThreads(
                           environment, requestedGpuUuid, sparseQueueThreads,
                           queueProfile, sieveConfigurationError)) {
            QMessageBox::critical(this, windowTitle(), sieveConfigurationError);
            return;
        }
        if (gpuMode && !ConfigureGpuCrtInflightContexts(
                           environment, requestedGpuUuid, gpuInflightContexts,
                           sieveConfigurationError)) {
            QMessageBox::critical(this, windowTitle(), sieveConfigurationError);
            return;
        }
        if (gpuMode && !ConfigureGpuCrtSparseTpi4(
                           environment, requestedGpuUuid, sparseTpi4,
                           tpiProfile, sieveConfigurationError)) {
            QMessageBox::critical(this, windowTitle(), sieveConfigurationError);
            return;
        }
        if (gpuMode && !ConfigureGpuCrtMacroRows(
                           environment, requestedGpuUuid, macroProfile,
                           sieveConfigurationError)) {
            QMessageBox::critical(this, windowTitle(), sieveConfigurationError);
            return;
        }
        if (gpuMode && !ConfigureGpuCrtOccZeroArtifact(
                           environment, requestedGpuUuid, occProfile,
                           sieveConfigurationError)) {
            QMessageBox::critical(this, windowTitle(), sieveConfigurationError);
            return;
        }
        if (!gpuMode) {
            environment.remove(QStringLiteral("GAPMINER_CRT_SIEVE_PRIMES"));
            environment.remove(QStringLiteral("HORIZON_CRT_SIEVE_PRIMES_GPU_UUID"));
            environment.remove(QStringLiteral("HORIZON_CRT_SIEVE_PRIMES"));
            environment.remove(QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_ROWS"));
            environment.remove(QStringLiteral("HORIZON_CRT_SPARSE_MACRO_ROWS_GPU_UUID"));
            environment.remove(QStringLiteral("HORIZON_CRT_SPARSE_MACRO_ROWS"));
            environment.remove(QStringLiteral("GAPMINER_CRT_SPARSE_OCC_ZERO_ARTIFACT"));
            environment.remove(QStringLiteral("GAPMINER_CRT_SPARSE_TWO_TIER_TAIL"));
            environment.remove(QStringLiteral("HORIZON_CRT_SPARSE_OCC_ZERO_ARTIFACT_GPU_UUID"));
            environment.remove(QStringLiteral("HORIZON_CRT_SPARSE_OCC_ZERO_ARTIFACT"));
        }
        const QString runId = QStringLiteral("%1-%2-%3")
            .arg(diamondNetwork ? QStringLiteral("DIAMOND-NETWORK")
                                : QStringLiteral("R4"),
                 gpuMode ? QStringLiteral("GPU") : QStringLiteral("CPU"),
                  QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyyMMddTHHmmsszzzZ")));
        const QString runDirectory = QDir(m_applicationDirectory).filePath(QStringLiteral("runs/%1").arg(runId));
        if (!QDir().mkpath(runDirectory)) {
            QMessageBox::critical(this, windowTitle(), QStringLiteral("Cannot create the run directory."));
            return;
        }
        m_log.close();
        m_log.setFileName(QDir(runDirectory).filePath(QStringLiteral("miner-console.log")));
        if (!m_log.open(QIODevice::WriteOnly | QIODevice::NewOnly | QIODevice::Text)) {
            QMessageBox::critical(this, windowTitle(), QStringLiteral("Cannot create the run log."));
            return;
        }
        const QString configuredShiftOverride =
            qEnvironmentVariable("GAPMINER_SHIM_SHIFT").trimmed();
        const QString effectiveShift = diamondNetwork
            ? QString::number(m_diamondShift->value())
            : (configuredShiftOverride.isEmpty()
                   ? QStringLiteral("512") : configuredShiftOverride);
        bool effectiveShiftOk = false;
        const int effectiveShiftValue = effectiveShift.toInt(&effectiveShiftOk);
        if (!effectiveShiftOk ||
            effectiveShiftValue < CrtLibrary::MinimumShift ||
            effectiveShiftValue > CrtLibrary::MaximumShift) {
            QMessageBox::critical(this, windowTitle(),
                                  QStringLiteral("INVALID EXACT COMPUTE SHIFT OVERRIDE"));
            return;
        }
        const QString configuredSearchMeritOverride =
            qEnvironmentVariable("GAPMINER_SHIM_SEARCH_MERIT").trimmed();
        const QString effectiveSearchMerit = diamondNetwork
            ? QString::number(m_diamondTargetMerit->value())
            : (configuredSearchMeritOverride.isEmpty()
                   ? m_geometry->currentData().toString()
                   : configuredSearchMeritOverride);
        bool effectiveSearchMeritOk = false;
        const double effectiveSearchMeritValue =
            effectiveSearchMerit.toDouble(&effectiveSearchMeritOk);
        if (!effectiveSearchMeritOk || effectiveSearchMeritValue <= 0.0 ||
            effectiveSearchMeritValue > 65535.0) {
            QMessageBox::critical(this, windowTitle(),
                                  QStringLiteral("INVALID SCIENTIFIC SEARCH MERIT"));
            return;
        }
        const QString configuredBatchRows =
            qEnvironmentVariable("GAPMINER_CRT_BATCH_ROWS_FORCE").trimmed();
        const QString effectiveBatchRows = diamondNetwork
            ? QString::number(m_diamondBatchRows->value())
            : CrtLibrary::batchRows(configuredBatchRows);
        const QString effectiveProofWorkers = diamondNetwork
            ? QString::number(m_diamondProofWorkers->value())
            : QStringLiteral("2");
        QStringList args{QStringLiteral("--shift"), effectiveShift,
                          QStringLiteral("--mode"), gpuMode ? QStringLiteral("gpu") : QStringLiteral("cpu"),
                          QStringLiteral("--crt"), crtPath,
                          QStringLiteral("--search-merit"), effectiveSearchMerit,
                          QStringLiteral("--crt-batch-rows"), effectiveBatchRows,
                          QStringLiteral("-j"), effectiveProofWorkers,
                          QStringLiteral("--stats"), QStringLiteral("1")};
        appendMiningConnectionArguments(args, connection);
        if (gpuMode && !m_gpuUuid->text().trimmed().isEmpty()) {
            args << QStringLiteral("--gpu-uuid") << m_gpuUuid->text().trimmed();
        } else if (gpuMode) {
            args << QStringLiteral("--gpu-dev") << QString::number(m_gpuIndex->value());
        }
        const bool fusedHalfstep =
            cudaSha256.compare(QLatin1String(FUSED_HALFSTEP_CUDA_SHA256),
                               Qt::CaseInsensitive) == 0;
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_RANK_QUEUE"),
                           fusedHalfstep ? QStringLiteral("0") : QStringLiteral("1"));
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE"),
                           QStringLiteral("1"));
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_TPI4"),
                           sparseTpi4 ? QStringLiteral("1") : QStringLiteral("0"));
        const bool sparseBinaryExponent = !sparseTpi4 &&
            (GoldenS6Identity::cuda(cudaSha256) || cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0 ||
              cudaSha256.compare(QLatin1String(STABLE_MACRO_DYNAMIC_CUDA_SHA256),
                                 Qt::CaseInsensitive) == 0 ||
              cudaSha256.compare(QLatin1String(GOLDEN_SMALLPOWER_CUDA_SHA256),
                                 Qt::CaseInsensitive) == 0 ||
              cudaSha256.compare(QLatin1String(DIRECT_LIMB_MACRO_CUDA_SHA256),
                                 Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(PACER_SORTED_TAIL_CSR_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(DIAMOND_RC1_NETWORK_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0);
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_BINARY_EXPONENT"),
                           sparseBinaryExponent ? QStringLiteral("1") : QStringLiteral("0"));
        const bool sparseTwoTierTail =
            cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_TWO_TIER_SHA256),
                               Qt::CaseInsensitive) == 0 &&
            activeSievePrimes == 16000000u &&
            macroProfile == QStringLiteral("MACRO4096");
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_TWO_TIER_TAIL"),
                           sparseTwoTierTail ? QStringLiteral("1") : QStringLiteral("0"));
        if (sparseTwoTierTail) {
            macroProfile += QStringLiteral("+TAIL4096");
        }
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_BLOCKS_PER_SM"),
                           QStringLiteral("8"));
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_THREADS"),
                           QString::number(sparseQueueThreads));
        environment.insert(QStringLiteral("GAPMINER_CRT_BATCH_ROWS"),
                           effectiveBatchRows);
        environment.insert(QStringLiteral("GAPMINER_GPU_CRT_STABLE_TIP_EPOCH"), QStringLiteral("1"));
        environment.insert(QStringLiteral("GAPMINER_RESULT_JOURNAL"),
                           QDir(runDirectory).filePath(QStringLiteral("gapminer-results.jsonl")));
        m_resultJournalPath = QDir(runDirectory).filePath(
            QStringLiteral("gapminer-results.jsonl"));
        m_resultJournalOffset = 0;
        m_resultJournalPending.clear();
        m_seenResultIds.clear();
        m_resultVerificationStages.clear();
        m_resultVerificationCounts = {};
        m_resultJournalSessionId.clear();
        m_lastResultJournalSequence = 0;
        m_structuredTelemetrySeen = false;
        m_lastStructuredTelemetryUtcMs = 0;
        if (gpuMode) CrtLibrary::applyEngineSettings(environment, effectiveBatchRows);
        prepareNativeGapcoinStop(m_miner, environment, engineSha256);
        m_miner.setProcessEnvironment(environment);
        m_miner.setWorkingDirectory(runDirectory);
        m_pendingOutput.clear();
        m_stopping = false;
        m_gpuMode = gpuMode;
        m_snapshot = FrontierTelemetrySnapshot{};
        m_snapshot.authoritative = false;
        m_snapshot.runId = runId;
        m_snapshot.sequence = ++m_sequence;
        m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_snapshot.state = QStringLiteral("starting");
        m_snapshot.sourceMode = QStringLiteral("live");
        m_snapshot.engineId = diamondNetwork
            ? QStringLiteral("diamond-crst-network")
            : (gpuMode ? QStringLiteral("gapminer-r4-gpu-crt")
                       : QStringLiteral("gapminer-r4-cpu-crt"));
        m_snapshot.engineVersion = diamondNetwork
            ? QStringLiteral("Diamond-dev-network-1")
            : QStringLiteral("0.16.3-desktop-1.0.0");
        m_snapshot.engineProfile = gpuMode
            ? QStringLiteral("%1 · %2 · %3 · %4 · %5 · %6 · %7 · %8 · %9")
                  .arg(m_engine->currentText(),
                       diamondNetwork ? QStringLiteral("M22") : m_geometry->currentText(),
                       sieveProfile, macroProfile, tpiProfile, queueProfile,
                       sparseBinaryExponent ? QStringLiteral("BINEXP")
                                             : QStringLiteral("WINDOW"),
                       occProfile,
                       connection.label)
            : QStringLiteral("%1 · %2 · %3")
                  .arg(m_engine->currentText(), m_geometry->currentText(), connection.label);
        m_snapshot.engineShift = effectiveShift;
        m_snapshot.numberBits = 256 + effectiveShiftValue;
        m_snapshot.computeShift = effectiveShiftValue;
        m_snapshot.gpuUuid = gpuMode ? (!m_gpuUuid->text().trimmed().isEmpty()
                                           ? m_gpuUuid->text().trimmed()
                                           : QStringLiteral("CUDA-DEVICE-%1").arg(m_gpuIndex->value()))
                                     : QStringLiteral("CPU-R4-SYSTEM");
        const auto primaryPhysical = m_localGpuDevices.constFind(m_snapshot.gpuUuid);
        m_snapshot.gpuName = gpuMode
            ? (primaryPhysical != m_localGpuDevices.cend()
                   ? primaryPhysical->name : QStringLiteral("GPU %1").arg(m_gpuIndex->value()))
            : (!m_localCpuDevices.isEmpty() ? m_localCpuDevices.constFirst().name
                                            : QStringLiteral("CPU SYSTEM"));
        m_snapshot.cumulativeGapCandidates = QStringLiteral("0");
        m_snapshot.gapCandidates = QStringLiteral("0");
        m_snapshot.message = diamondNetwork
            ? QStringLiteral("Diamond network engine starting · awaiting wallet template")
            : QStringLiteral("R4 engine starting");
        m_snapshot.raw.insert(QStringLiteral("connection_mode"),
                              connection.poolMode ? QStringLiteral("pool")
                                                  : QStringLiteral("solo"));
        m_snapshot.raw.insert(QStringLiteral("scientific_search_target_merit"),
                              effectiveSearchMeritValue);
        if (diamondNetwork) {
            m_snapshot.raw.insert(QStringLiteral("diamond_continuous"), true);
            m_snapshot.raw.insert(QStringLiteral("diamond_network_mode"), true);
            m_snapshot.raw.insert(QStringLiteral("diamond_target_merit"),
                                  m_diamondTargetMerit->value());
            m_snapshot.raw.insert(QStringLiteral("diamond_profile_id"),
                                  QStringLiteral("s512-m22-gapcoin-network"));
            m_primaryDiamondBandOrdinal = 0;
            m_primaryDiamondCandidateBase = 0;
            m_primaryDiamondExactBase = 0;
            if (m_diamondStart) m_diamondStart->setEnabled(false);
            if (m_diamondStop) m_diamondStop->setEnabled(true);
            if (m_diamondStatus) m_diamondStatus->setText(
                QStringLiteral("STARTING PRIMARY DIAMOND NETWORK LANE · TEMPLATE GATE"));
        }
        if (gpuMode) {
            m_snapshot.raw.insert(QStringLiteral("crt_sieve_primes"),
                                  static_cast<double>(activeSievePrimes));
            if (!diamondNetwork) {
                m_snapshot.message = QStringLiteral("R4 engine starting · %1")
                    .arg(sieveProfile);
            }
        }
        m_canvas->setTelemetrySnapshot(m_snapshot);
        m_primaryActiveConnection = connection;
        m_primaryActiveConnectionValid = true;
        ++m_primaryMinerGeneration;
        CrtLibrary::show();
        m_miner.start(minerPath, args, QIODevice::ReadOnly);
        m_tabs->setCurrentIndex(0);
    }

    bool startAuxGpuWorker(const QString& gpuUuid,
                           const LegacyR4MiningConnection& connection,
                           QString& error,
                           bool benchmarkRestore = false)
    {
        if (m_externalGpuAttachReadOnly) {
            error = QStringLiteral("EXTERNAL GPU JOURNALS ARE ATTACHED READ-ONLY");
            return false;
        }
        if (!benchmarkRestore && benchmarkLeaseActive() &&
            m_benchmarkSlot == BenchmarkGpuSlot::Auxiliary) {
            error = QStringLiteral("AUXILIARY GPU SLOT IS RESERVED BY THE HORIZON HARDWARE LAB");
            return false;
        }
        if (!benchmarkRestore && gpuUuidLeased(gpuUuid)) {
            error = QStringLiteral("TARGET GPU IS RESERVED BY THE HORIZON HARDWARE LAB");
            return false;
        }
        if (m_auxGpuMiner.state() != QProcess::NotRunning) {
            error = QStringLiteral("AUXILIARY GPU WORKER IS ALREADY ACTIVE");
            return false;
        }
        if (!validateMiningConnection(connection, error)) return false;
        const bool diamondNetwork = diamondModeSelected();
        if (diamondNetwork &&
            (m_diamondShift->value() != 512 || m_diamondTargetMerit->value() != 22)) {
            error = QStringLiteral(
                "DIAMOND NETWORK FAIL-CLOSED: ONLY SHIFT 512 / M22 IS QUALIFIED");
            return false;
        }
        if (!gpuUuid.startsWith(QStringLiteral("GPU-"), Qt::CaseInsensitive)) {
            error = QStringLiteral("INVALID GPU UUID");
            return false;
        }
        const QString minerDirectory = CrtLibrary::engineDirectory(m_applicationDirectory);
        const QString minerPath = QDir(minerDirectory).filePath(
            QStringLiteral("gapminer.exe"));
        const QString cudaPath = QDir(minerDirectory).filePath(
            QStringLiteral("gapminer-cuda.dll"));
        const QString configuredCrtOverride =
            qEnvironmentVariable("GAPMINER_SHIM_CRT").trimmed();
        const QString crtPath = configuredCrtOverride.isEmpty()
            ? QDir(QDir(m_applicationDirectory).filePath(QStringLiteral("crt")))
                  .filePath(QStringLiteral("crt-22m-512s-761-verified.txt"))
            : QDir::cleanPath(configuredCrtOverride);
        const QString cudaSha256 = QFileInfo::exists(cudaPath)
            ? FileSha256(cudaPath) : QString{};
        const QString engineSha256 = QFileInfo::exists(minerPath)
            ? FileSha256(minerPath) : QString{};
        if (engineSha256.isEmpty() ||
            (engineSha256.compare(QLatin1String(LEGACY_R4_ENGINE_SHA256),
                                  Qt::CaseInsensitive) != 0 &&
             engineSha256.compare(QLatin1String(PACER_INFLIGHT_ENGINE_SHA256),
                                  Qt::CaseInsensitive) != 0 &&
             engineSha256.compare(QLatin1String(FUSED_HALFSTEP_ENGINE_SHA256),
                                   Qt::CaseInsensitive) != 0 &&
             engineSha256.compare(QLatin1String(ROTATING_ANCHOR_ENGINE_SHA256),
                                   Qt::CaseInsensitive) != 0 &&
             !GoldenS6Identity::engine(engineSha256)) ||
            !QFileInfo::exists(cudaPath) ||
            (!GoldenS6Identity::cuda(cudaSha256) && cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_SHA256),
                                Qt::CaseInsensitive) != 0 &&
             cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_WINDOW_SHA256),
                                Qt::CaseInsensitive) != 0 &&
             cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_TWO_TIER_SHA256),
                                Qt::CaseInsensitive) != 0 &&
             cudaSha256.compare(QLatin1String(STABLE_MACRO_DYNAMIC_CUDA_SHA256),
                                Qt::CaseInsensitive) != 0 &&
             cudaSha256.compare(QLatin1String(DIRECT_LIMB_MACRO_CUDA_SHA256),
                                Qt::CaseInsensitive) != 0 &&
              cudaSha256.compare(QLatin1String(W5_DIRECT_SOURCE_CUDA_SHA256),
                                 Qt::CaseInsensitive) != 0 &&
              cudaSha256.compare(QLatin1String(GOLDEN_SMALLPOWER_CUDA_SHA256),
                                 Qt::CaseInsensitive) != 0 &&
             cudaSha256.compare(QLatin1String(PACER_SORTED_TAIL_CSR_CUDA_SHA256),
                                Qt::CaseInsensitive) != 0 &&
              cudaSha256.compare(QLatin1String(FUSED_HALFSTEP_CUDA_SHA256),
                                 Qt::CaseInsensitive) != 0 &&
              cudaSha256.compare(QLatin1String(ROTATING_ANCHOR_CUDA_SHA256),
                                 Qt::CaseInsensitive) != 0 &&
              cudaSha256.compare(QLatin1String(DIAMOND_RC1_NETWORK_CUDA_SHA256),
                                 Qt::CaseInsensitive) != 0) ||
            !QFileInfo::exists(crtPath) ||
            (!CrtLibrary::valid(crtPath) && !GoldenS6Identity::crt(FileSha256(crtPath)) && FileSha256(crtPath).compare(QLatin1String(LEGACY_R4_CRT_SHA256),
                                         Qt::CaseInsensitive) != 0 &&
             FileSha256(crtPath).compare(QLatin1String(GOLDEN_S1024_M22_CRT_SHA256),
                                         Qt::CaseInsensitive) != 0)) {
            error = QStringLiteral("GPU-CRT RELEASE PAYLOAD IS INCOMPLETE OR UNTRUSTED");
            return false;
        }
        QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
        QString sieveProfile;
        QString macroProfile;
        bool sparseTpi4 = false;
        QString tpiProfile;
        quint32 sparseQueueThreads = 64u;
        quint32 gpuInflightContexts = 1u;
        QString queueProfile;
        QString occProfile;
        quint32 activeSievePrimes = 1000000u;
        CrtLibrary::prepareCascadeRouting(environment);
        if (!ConfigureGpuCrtSieveDepth(environment, gpuUuid, sieveProfile,
                                       activeSievePrimes, error)) {
            return false;
        }
        if (!ConfigureGpuCrtMacroRows(environment, gpuUuid, macroProfile,
                                      error)) {
            return false;
        }
        if (!ConfigureGpuCrtSparseTpi4(environment, gpuUuid, sparseTpi4,
                                       tpiProfile, error)) {
            return false;
        }
        if (!ConfigureGpuCrtQueueThreads(environment, gpuUuid,
                                         sparseQueueThreads, queueProfile,
                                         error)) {
            return false;
        }
        if (!ConfigureGpuCrtInflightContexts(environment, gpuUuid,
                                             gpuInflightContexts, error)) {
            return false;
        }
        if (!ConfigureGpuCrtOccZeroArtifact(environment, gpuUuid, occProfile,
                                            error)) {
            return false;
        }
        const QString runId = QStringLiteral("%1-GPU-%2-%3")
            .arg(diamondNetwork ? QStringLiteral("DIAMOND-NETWORK")
                                : QStringLiteral("R4"),
                 gpuUuid.right(8),
                  QDateTime::currentDateTimeUtc().toString(
                      QStringLiteral("yyyyMMddTHHmmsszzzZ")));
        const QString runDirectory = QDir(m_applicationDirectory).filePath(
            QStringLiteral("runs/%1").arg(runId));
        if (!QDir().mkpath(runDirectory)) {
            error = QStringLiteral("CANNOT CREATE THE GPU-CRT RUN DIRECTORY");
            return false;
        }
        m_auxGpuLog.close();
        m_auxGpuLog.setFileName(QDir(runDirectory).filePath(
            QStringLiteral("miner-console.log")));
        if (!m_auxGpuLog.open(QIODevice::WriteOnly | QIODevice::NewOnly |
                              QIODevice::Text)) {
            error = QStringLiteral("CANNOT CREATE THE GPU-CRT RUN LOG");
            return false;
        }
        const QString journalPath = QDir(runDirectory).filePath(
            QStringLiteral("gapminer-results.jsonl"));
        const QString configuredShiftOverride =
            qEnvironmentVariable("GAPMINER_SHIM_SHIFT").trimmed();
        const QString effectiveShift = diamondNetwork
            ? QString::number(m_diamondShift->value())
            : (configuredShiftOverride.isEmpty()
                   ? QStringLiteral("512") : configuredShiftOverride);
        bool effectiveShiftOk = false;
        const int effectiveShiftValue = effectiveShift.toInt(&effectiveShiftOk);
        if (!effectiveShiftOk ||
            effectiveShiftValue < CrtLibrary::MinimumShift ||
            effectiveShiftValue > CrtLibrary::MaximumShift) {
            error = QStringLiteral("INVALID EXACT COMPUTE SHIFT OVERRIDE");
            return false;
        }
        const QString configuredSearchMeritOverride =
            qEnvironmentVariable("GAPMINER_SHIM_SEARCH_MERIT").trimmed();
        const QString effectiveSearchMerit = diamondNetwork
            ? QString::number(m_diamondTargetMerit->value())
            : (configuredSearchMeritOverride.isEmpty()
                   ? QStringLiteral("22") : configuredSearchMeritOverride);
        bool effectiveSearchMeritOk = false;
        const double effectiveSearchMeritValue =
            effectiveSearchMerit.toDouble(&effectiveSearchMeritOk);
        if (!effectiveSearchMeritOk || effectiveSearchMeritValue <= 0.0 ||
            effectiveSearchMeritValue > 65535.0) {
            error = QStringLiteral("INVALID SCIENTIFIC SEARCH MERIT");
            return false;
        }
        const QString configuredBatchRows =
            qEnvironmentVariable("GAPMINER_CRT_BATCH_ROWS_FORCE").trimmed();
        const QString effectiveBatchRows = diamondNetwork
            ? QString::number(m_diamondBatchRows->value())
            : CrtLibrary::batchRows(configuredBatchRows);
        const QString effectiveProofWorkers = diamondNetwork
            ? QString::number(m_diamondProofWorkers->value()) : QStringLiteral("2");
        QStringList args{QStringLiteral("--shift"), effectiveShift,
                          QStringLiteral("--mode"), QStringLiteral("gpu"),
                          QStringLiteral("--crt"), crtPath,
                          QStringLiteral("--search-merit"),
                           effectiveSearchMerit,
                          QStringLiteral("--crt-batch-rows"), effectiveBatchRows,
                          QStringLiteral("-j"), effectiveProofWorkers,
                          QStringLiteral("--stats"), QStringLiteral("1"),
                          QStringLiteral("--gpu-uuid"), gpuUuid};
        appendMiningConnectionArguments(args, connection);
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_RANK_QUEUE"),
                           QStringLiteral("1"));
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE"),
                           QStringLiteral("1"));
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_TPI4"),
                           sparseTpi4 ? QStringLiteral("1") : QStringLiteral("0"));
        const bool sparseBinaryExponent = !sparseTpi4 &&
            (GoldenS6Identity::cuda(cudaSha256) || cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0 ||
              cudaSha256.compare(QLatin1String(STABLE_MACRO_DYNAMIC_CUDA_SHA256),
                                 Qt::CaseInsensitive) == 0 ||
              cudaSha256.compare(QLatin1String(GOLDEN_SMALLPOWER_CUDA_SHA256),
                                 Qt::CaseInsensitive) == 0 ||
              cudaSha256.compare(QLatin1String(DIRECT_LIMB_MACRO_CUDA_SHA256),
                                 Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(PACER_SORTED_TAIL_CSR_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0 ||
             cudaSha256.compare(QLatin1String(DIAMOND_RC1_NETWORK_CUDA_SHA256),
                                Qt::CaseInsensitive) == 0);
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_BINARY_EXPONENT"),
                           sparseBinaryExponent ? QStringLiteral("1") : QStringLiteral("0"));
        const bool sparseTwoTierTail =
            cudaSha256.compare(QLatin1String(LEGACY_R4_CUDA_TWO_TIER_SHA256),
                               Qt::CaseInsensitive) == 0 &&
            activeSievePrimes == 16000000u &&
            macroProfile == QStringLiteral("MACRO4096");
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_TWO_TIER_TAIL"),
                           sparseTwoTierTail ? QStringLiteral("1") : QStringLiteral("0"));
        if (sparseTwoTierTail) {
            macroProfile += QStringLiteral("+TAIL4096");
        }
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_BLOCKS_PER_SM"),
                           QStringLiteral("8"));
        environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_THREADS"),
                           QString::number(sparseQueueThreads));
        environment.insert(QStringLiteral("GAPMINER_CRT_BATCH_ROWS"),
                           effectiveBatchRows);
        environment.insert(QStringLiteral("GAPMINER_GPU_CRT_STABLE_TIP_EPOCH"),
                           QStringLiteral("1"));
        environment.insert(QStringLiteral("GAPMINER_RESULT_JOURNAL"), journalPath);

        m_auxGpuUuid = gpuUuid;
        m_auxGpuResultJournalPath = journalPath;
        m_auxGpuResultJournalOffset = 0;
        m_auxGpuResultJournalPending.clear();
        m_auxGpuSeenResultIds.clear();
        m_auxGpuVerificationStages.clear();
        m_auxGpuResultJournalSessionId.clear();
        m_auxGpuLastJournalSequence = 0;
        m_auxGpuStructuredTelemetrySeen = false;
        m_auxGpuLastStructuredUtcMs = 0;
        m_auxGpuPendingOutput.clear();
        m_auxGpuStopping = false;
        m_auxGpuSnapshot = FrontierTelemetrySnapshot{};
        m_auxGpuSnapshot.runId = runId;
        m_auxGpuSnapshot.sequence = ++m_auxGpuSequence;
        m_auxGpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_auxGpuSnapshot.state = QStringLiteral("starting");
        m_auxGpuSnapshot.sourceMode = QStringLiteral("live");
        m_auxGpuSnapshot.engineId = diamondNetwork
            ? QStringLiteral("diamond-crst-network")
            : QStringLiteral("gapminer-r4-gpu-crt");
        m_auxGpuSnapshot.engineVersion = diamondNetwork
            ? QStringLiteral("Diamond-dev-network-1")
            : QStringLiteral("0.16.3-desktop-1.1.0");
        m_auxGpuSnapshot.engineProfile = QStringLiteral("%1 · %2 · %3 · %4 · %5 · %6 · %7 · %8")
            .arg(diamondNetwork ? QStringLiteral("DIAMOND CRST NETWORK")
                                : QStringLiteral("GPU-CRT"),
                 sieveProfile, macroProfile, tpiProfile, queueProfile,
                 sparseBinaryExponent ? QStringLiteral("BINEXP")
                                      : QStringLiteral("WINDOW"),
                 occProfile,
                 connection.label);
        m_auxGpuSnapshot.engineShift = effectiveShift;
        m_auxGpuSnapshot.numberBits = 256 + effectiveShiftValue;
        m_auxGpuSnapshot.computeShift = effectiveShiftValue;
        m_auxGpuSnapshot.gpuUuid = gpuUuid;
        const auto physical = m_localGpuDevices.constFind(gpuUuid);
        m_auxGpuSnapshot.gpuName = physical != m_localGpuDevices.cend()
            ? physical->name : QStringLiteral("GPU");
        m_auxGpuSnapshot.cumulativeGapCandidates = QStringLiteral("0");
        m_auxGpuSnapshot.gapCandidates = QStringLiteral("0");
        m_auxGpuSnapshot.message = diamondNetwork
            ? QStringLiteral("Diamond network auxiliary lane starting · awaiting wallet template")
            : QStringLiteral("GPU-CRT engine starting · %1").arg(sieveProfile);
        m_auxGpuSnapshot.raw.insert(QStringLiteral("connection_mode"),
                                    connection.poolMode ? QStringLiteral("pool")
                                                        : QStringLiteral("solo"));
        m_auxGpuSnapshot.raw.insert(QStringLiteral("crt_sieve_primes"),
                                    static_cast<double>(activeSievePrimes));
        if (diamondNetwork) {
            m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_continuous"), true);
            m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_network_mode"), true);
            m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_target_merit"),
                                        m_diamondTargetMerit->value());
            m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_profile_id"),
                                        QStringLiteral("s512-m22-gapcoin-network"));
            m_auxDiamondBandOrdinal = 0;
            m_auxDiamondCandidateBase = 0;
            m_auxDiamondExactBase = 0;
            if (m_diamondStart) m_diamondStart->setEnabled(false);
            if (m_diamondStop) m_diamondStop->setEnabled(true);
            if (m_diamondStatus) m_diamondStatus->setText(
                QStringLiteral("STARTING SECOND DIAMOND NETWORK LANE · TEMPLATE GATE"));
        }
        m_canvas->setAdditionalTelemetrySnapshot(gpuUuid, m_auxGpuSnapshot);
        CrtLibrary::applyEngineSettings(environment, effectiveBatchRows);
        prepareNativeGapcoinStop(m_auxGpuMiner, environment, engineSha256);
        m_auxGpuMiner.setProcessEnvironment(environment);
        m_auxGpuMiner.setWorkingDirectory(runDirectory);
        m_auxGpuActiveConnection = connection;
        m_auxGpuActiveConnectionValid = true;
        ++m_auxGpuMinerGeneration;
        m_auxGpuMiner.start(minerPath, args, QIODevice::ReadOnly);
        return true;
    }

    void consumeAuxGpuLine(const QString& line)
    {
        if (line.isEmpty()) return;
        if (m_auxGpuLog.isOpen()) {
            m_auxGpuLog.write((QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs) +
                               QStringLiteral("  ") + line + QLatin1Char('\n')).toUtf8());
            m_auxGpuLog.flush();
        }
        if (m_auxGpuStructuredTelemetrySeen) return;
        static const QRegularExpression ratePattern(
            QStringLiteral("PRP\\s+([0-9.]+)([kMGT]?)\\/s\\s+\\|\\s+intervals\\s+([0-9.]+)([kMGT]?)\\/s\\s+\\|\\s+legacy\\s+([0-9.]+)([kMGT]?)\\s+PPS"),
            QRegularExpression::CaseInsensitiveOption);
        static const QRegularExpression blocksPattern(
            QStringLiteral("blocks\\s+A(\\d+)\\/R(\\d+)\\/S(\\d+)"),
            QRegularExpression::CaseInsensitiveOption);
        const auto rateMatch = ratePattern.match(line);
        if (!rateMatch.hasMatch()) return;
        m_auxGpuSnapshot.authoritative = true;
        m_auxGpuSnapshot.stale = false;
        m_auxGpuSnapshot.sequence = ++m_auxGpuSequence;
        m_auxGpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_auxGpuSnapshot.state = QStringLiteral("running");
        m_auxGpuSnapshot.message = line;
        m_auxGpuSnapshot.powmPerSecond = parseRate(
            rateMatch.captured(1), rateMatch.captured(2));
        m_auxGpuSnapshot.gapPairsTestedPerSecond = parseRate(
            rateMatch.captured(3), rateMatch.captured(4));
        m_auxGpuSnapshot.raw.insert(QStringLiteral("legacy_estimated_pps"),
                                    parseRate(rateMatch.captured(5), rateMatch.captured(6)));
        const auto blockMatch = blocksPattern.match(line);
        if (blockMatch.hasMatch()) {
            m_auxGpuSnapshot.bestStatus = QStringLiteral("A%1/R%2/S%3")
                .arg(blockMatch.captured(1), blockMatch.captured(2), blockMatch.captured(3));
        }
        m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
    }

    void drainAuxGpuResultJournal()
    {
        if (m_auxGpuStructuredTelemetrySeen && m_auxGpuLastStructuredUtcMs > 0 &&
            QDateTime::currentMSecsSinceEpoch() - m_auxGpuLastStructuredUtcMs > 8000 &&
            !m_auxGpuSnapshot.stale &&
            (m_auxGpuMiner.state() != QProcess::NotRunning ||
             m_externalGpuAttachReadOnly)) {
            m_auxGpuSnapshot.authoritative = false;
            m_auxGpuSnapshot.stale = true;
            m_auxGpuSnapshot.state = QStringLiteral("stale");
            m_auxGpuSnapshot.message = QStringLiteral("GPU-CRT telemetry heartbeat is stale");
            m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
        }
        if (m_auxGpuResultJournalPath.isEmpty()) return;
        QFile journal(m_auxGpuResultJournalPath);
        if (!journal.open(QIODevice::ReadOnly)) return;
        if (journal.size() < m_auxGpuResultJournalOffset) {
            m_auxGpuResultJournalOffset = 0;
            m_auxGpuResultJournalPending.clear();
        }
        if (!journal.seek(m_auxGpuResultJournalOffset)) return;
        const QByteArray appended = journal.readAll();
        m_auxGpuResultJournalOffset += appended.size();
        m_auxGpuResultJournalPending += appended;
        if (m_auxGpuResultJournalPending.size() > 1024 * 1024 &&
            !m_auxGpuResultJournalPending.contains('\n')) {
            m_auxGpuResultJournalPending.clear();
            m_auxGpuSnapshot.authoritative = false;
            m_auxGpuSnapshot.stale = true;
            m_auxGpuSnapshot.state = QStringLiteral("stale");
            m_auxGpuSnapshot.message = QStringLiteral("GPU-CRT journal record exceeds 1 MiB");
            m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
            return;
        }
        while (true) {
            const qsizetype newline = m_auxGpuResultJournalPending.indexOf('\n');
            if (newline < 0) break;
            const QByteArray line = m_auxGpuResultJournalPending.left(newline).trimmed();
            m_auxGpuResultJournalPending.remove(0, newline + 1);
            if (line.isEmpty() || line.size() > 64 * 1024) continue;
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(line, &parseError);
            if (parseError.error != QJsonParseError::NoError || !document.isObject()) continue;
            const QJsonObject object = document.object();
            // Journal v2 adds explicit run/CRT identity; the v1 envelope and
            // exact gap payload fields below retain the same semantics.
            const int journalVersion = object.value(QStringLiteral("version")).toInt(-1);
            if (journalVersion != 1 && journalVersion != 2) continue;
            const QString sessionId = object.value(QStringLiteral("session_id")).toString();
            const double sequenceValue = object.value(QStringLiteral("sequence")).toDouble(-1.0);
            if (sessionId.isEmpty() || !std::isfinite(sequenceValue) || sequenceValue < 1.0 ||
                std::floor(sequenceValue) != sequenceValue ||
                sequenceValue > static_cast<double>(std::numeric_limits<qint64>::max())) continue;
            const qint64 journalSequence = static_cast<qint64>(sequenceValue);
            if (m_auxGpuResultJournalSessionId.isEmpty()) {
                m_auxGpuResultJournalSessionId = sessionId;
            }
            if (sessionId != m_auxGpuResultJournalSessionId ||
                journalSequence <= m_auxGpuLastJournalSequence) continue;
            const QDateTime observed = QDateTime::fromString(
                object.value(QStringLiteral("timestamp_utc")).toString(), Qt::ISODateWithMs);
            if (!observed.isValid()) continue;
            const QString eventName = object.value(QStringLiteral("event")).toString();
            const QString resultId = object.value(QStringLiteral("result_id")).toString();
            const FrontierGapTerminalDisposition terminalDisposition =
                FrontierGapJournalTerminalDisposition(eventName.toStdString());
            if (!resultId.isEmpty() &&
                terminalDisposition != FrontierGapTerminalDisposition::None) {
                m_canvas->markGapEventTerminal(resultId, terminalDisposition);
            }

            int verificationStage = 0;
            bool rejectedStage = false;
            if (eventName == QLatin1String("gpu_gap_discovered")) verificationStage = 1;
            else if (eventName == QLatin1String("gpu_host_validated")) verificationStage = 2;
            else if (eventName == QLatin1String("queued_before_memory_enqueue")) verificationStage = 3;
            else if (eventName == QLatin1String("node_submission_started")) verificationStage = 4;
            else if (eventName == QLatin1String("node_accepted_pending_canonical")) verificationStage = 5;
            else if (eventName == QLatin1String("node_rejected_or_stale")) {
                verificationStage = 5;
                rejectedStage = true;
            }
            if (verificationStage > 0) {
                if (resultId.isEmpty()) continue;
                const int current = m_auxGpuVerificationStages.value(resultId, 0);
                const int magnitude = std::abs(current);
                if (current == -99 || verificationStage < magnitude ||
                    verificationStage > magnitude + 1 ||
                    (verificationStage == magnitude && (current < 0) != rejectedStage)) {
                    m_auxGpuVerificationStages.insert(resultId, -99);
                } else if (verificationStage > magnitude) {
                    m_auxGpuVerificationStages.insert(
                        resultId, rejectedStage ? -verificationStage : verificationStage);
                }
                int validated = 0;
                int submitted = 0;
                int pending = 0;
                int rejected = 0;
                int errors = 0;
                for (auto stage = m_auxGpuVerificationStages.cbegin();
                     stage != m_auxGpuVerificationStages.cend(); ++stage) {
                    if (stage.value() == -99) { ++errors; continue; }
                    if (std::abs(stage.value()) >= 2) ++validated;
                    if (std::abs(stage.value()) >= 4) ++submitted;
                    if (stage.value() == 5) ++pending;
                    if (stage.value() < 0) ++rejected;
                }
                m_auxGpuSnapshot.raw.insert(
                    QStringLiteral("legacy_verifier_host_validated"), validated);
                m_auxGpuSnapshot.raw.insert(
                    QStringLiteral("legacy_verifier_submitted"), submitted);
                m_auxGpuSnapshot.raw.insert(
                    QStringLiteral("legacy_verifier_pending_canonical"), pending);
                m_auxGpuSnapshot.raw.insert(
                    QStringLiteral("legacy_verifier_rejected"), rejected);
                m_auxGpuSnapshot.raw.insert(
                    QStringLiteral("legacy_verifier_chain_errors"), errors);
                m_auxGpuLastJournalSequence = journalSequence;
                m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
            }

            if (eventName == QLatin1String("mining_telemetry")) {
                const auto finiteRate = [&object](const char* key) -> std::optional<double> {
                    const QJsonValue value = object.value(QString::fromLatin1(key));
                    if (!value.isDouble() || !std::isfinite(value.toDouble()) ||
                        value.toDouble() < 0.0) return std::nullopt;
                    return value.toDouble();
                };
                const auto counter = [&object](const char* key) -> std::optional<qulonglong> {
                    const QJsonValue value = object.value(QString::fromLatin1(key));
                    if (!value.isDouble() || value.toDouble() < 0.0 ||
                        std::floor(value.toDouble()) != value.toDouble()) return std::nullopt;
                    return static_cast<qulonglong>(value.toDouble());
                };
                const auto prp = finiteRate("physical_prp_per_second");
                const auto pairs = finiteRate("intervals_per_second");
                const auto pps = finiteRate("legacy_pps");
                const auto accepted = counter("accepted");
                const auto rejected = counter("rejected");
                const auto stale = counter("stale");
                const auto total = counter("intervals_total");
                const auto candidatePlans = counter("candidate_plans_materialized");
                if (object.value(QStringLiteral("source")).toString() !=
                        QLatin1String("gpu-crt") ||
                    !prp || !pairs || !pps || !accepted || !rejected || !stale ||
                    !total) continue;
                m_auxGpuLastJournalSequence = journalSequence;
                m_auxGpuStructuredTelemetrySeen = true;
                m_auxGpuLastStructuredUtcMs = observed.toMSecsSinceEpoch();
                m_auxGpuSnapshot.authoritative = true;
                m_auxGpuSnapshot.stale = false;
                m_auxGpuSnapshot.terminalSealed = false;
                m_auxGpuSnapshot.sequence = journalSequence;
                m_auxGpuSnapshot.observedUtc = observed.toUTC();
                m_auxGpuSnapshot.state = QStringLiteral("running");
                m_auxGpuSnapshot.message = QStringLiteral("Structured GPU-CRT telemetry");
                m_auxGpuSnapshot.powmPerSecond = *prp;
                m_auxGpuSnapshot.gapPairsTestedPerSecond = *pairs;
                m_auxGpuSnapshot.bestStatus = QStringLiteral("A%1/R%2/S%3")
                    .arg(*accepted).arg(*rejected).arg(*stale);
                m_auxGpuSnapshot.raw.insert(QStringLiteral("legacy_estimated_pps"), *pps);
                if (m_auxGpuSnapshot.engineId.contains(
                        QStringLiteral("diamond"), Qt::CaseInsensitive)) {
                    decorateDiamondNetworkTelemetry(
                        m_auxGpuSnapshot, object, *pairs, *total,
                        candidatePlans.value_or(0),
                        static_cast<qulonglong>(m_auxGpuSeenResultIds.size()), true);
                } else {
                    m_auxGpuSnapshot.gapCandidates = QString::number(*total);
                    m_auxGpuSnapshot.cumulativeGapCandidates = QString::number(*total);
                }
                m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid, m_auxGpuSnapshot);
                continue;
            }
            if (eventName != QLatin1String("gpu_gap_discovered") || resultId.isEmpty() ||
                m_auxGpuSeenResultIds.contains(resultId)) continue;
            const double gap = object.value(QStringLiteral("gap_length")).toDouble(-1.0);
            const double merit = object.value(QStringLiteral("merit")).toDouble(-1.0);
            if (!std::isfinite(gap) || !std::isfinite(merit) || gap <= 0.0 || merit <= 0.0) {
                continue;
            }
            FrontierGapEvent event;
            event.runId = m_auxGpuSnapshot.runId;
            event.sequence = journalSequence;
            event.observedUtc = observed.toUTC();
            event.verifiedUtc = observed.toUTC();
            event.domainId = QStringLiteral("gapcoin-0163-live");
            event.segment = QStringLiteral("shift-512");
            event.candidateId = resultId;
            event.gap = QString::number(gap, 'f', 0);
            event.exactGap = event.gap;
            event.merit = QString::number(merit, 'g', 15);
            event.meritDecimal = event.merit;
            event.meritQ48 = object.value(QStringLiteral("merit_fixed")).toString();
            event.networkTargetQ48 = object.value(QStringLiteral("target_fixed")).toString();
            event.endpointLeft = explicitHexInteger(
                object.value(QStringLiteral("gap_start_hex")).toString());
            event.endpointRight = explicitHexInteger(
                object.value(QStringLiteral("gap_end_hex")).toString());
            event.proofState = QStringLiteral("host_validated");
            event.epistemicStatus = QStringLiteral("EXACT_GAPCOIN_PRP");
            event.certificateKind = QStringLiteral("GAPCOIN-0.16.3-PRP-ADJACENCY");
            event.certificateSha256 = resultId.toLower();
            event.blockHash = object.value(QStringLiteral("hash_hex")).toString();
            event.gpuUuid = m_auxGpuUuid;
            event.computeShift = static_cast<int>(
                object.value(QStringLiteral("shift")).toDouble(512));
            event.numberBits = 256 + *event.computeShift;
            m_auxGpuLastJournalSequence = journalSequence;
            m_auxGpuSeenResultIds.insert(resultId);
            if (m_auxGpuSnapshot.engineId.contains(QStringLiteral("diamond"),
                                                    Qt::CaseInsensitive)) {
                const qulonglong exactTotal = static_cast<qulonglong>(
                    m_auxGpuSeenResultIds.size());
                const double rows = m_auxGpuSnapshot.raw.value(
                    QStringLiteral("diamond_cumulative_rows")).toDouble(0.0);
                m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_exact_total"),
                                            static_cast<double>(exactTotal));
                m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_band_exact"),
                    static_cast<double>(exactTotal >= m_auxDiamondExactBase
                        ? exactTotal - m_auxDiamondExactBase : 0ull));
                m_auxGpuSnapshot.raw.insert(QStringLiteral("diamond_qm_cumulative"),
                    rows > 0.0 ? static_cast<double>(exactTotal) / rows : 0.0);
                m_canvas->setAdditionalTelemetrySnapshot(m_auxGpuUuid,
                                                         m_auxGpuSnapshot);
            }
            if (const auto persistent = canonicalPersistentGapEvent(event)) {
                appendPersistentGapHistory(*persistent);
            } else {
                qWarning().noquote() << "Rejected non-canonical auxiliary GPU exact gap"
                                     << resultId;
            }
            m_canvas->addGapEvent(event, false);
        }
    }

    bool startCpuWorker(const QString& deviceId,
                        const LegacyR4MiningConnection& connection,
                        QString& error)
    {
        if (m_cpuMiner.state() != QProcess::NotRunning) return true;
        if (!validateMiningConnection(connection, error)) return false;
        const QString minerDirectory = CrtLibrary::engineDirectory(m_applicationDirectory);
        const QString minerPath = QDir(minerDirectory).filePath(QStringLiteral("gapminer.exe"));
        const QString crtPath = CrtLibrary::chosenPath();
        const QString engineSha256 = QFileInfo::exists(minerPath)
            ? FileSha256(minerPath) : QString{};
        if (!QFileInfo(minerPath).isExecutable() ||
            (engineSha256.compare(QLatin1String(LEGACY_R4_ENGINE_SHA256),
                                  Qt::CaseInsensitive) != 0 &&
             !GoldenS6Identity::engine(engineSha256)) ||
            !QFileInfo::exists(crtPath) ||
            (!CrtLibrary::valid(crtPath) && !GoldenS6Identity::crt(FileSha256(crtPath)) && FileSha256(crtPath).compare(QLatin1String(LEGACY_R4_CRT_SHA256),
                                        Qt::CaseInsensitive) != 0)) {
            error = QStringLiteral("CPU-CRT RELEASE PAYLOAD IS INCOMPLETE");
            return false;
        }
        if (deviceId.compare(QLatin1String("CPU-R4-SYSTEM"),
                             Qt::CaseInsensitive) != 0) {
            error = QStringLiteral("INVALID CPU SYSTEM ID");
            return false;
        }
        int workerThreads = 0;
#ifdef Q_OS_WIN
        m_cpuAffinityMask = CpuSystemAffinityMask();
        workerThreads = AffinityThreadCount(m_cpuAffinityMask);
#else
        error = QStringLiteral("CPU SYSTEM AFFINITY IS NOT IMPLEMENTED ON THIS PLATFORM");
        return false;
#endif
        if (workerThreads < 1) {
            error = QStringLiteral("CPU SYSTEM HAS NO USABLE LOGICAL PROCESSOR");
            return false;
        }
        const QString runId = QStringLiteral("R4-CPU-SYSTEM-%1")
            .arg(QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyyMMddTHHmmsszzzZ")));
        const QString runDirectory = QDir(m_applicationDirectory)
            .filePath(QStringLiteral("runs/%1").arg(runId));
        if (!QDir().mkpath(runDirectory)) {
            error = QStringLiteral("CANNOT CREATE THE CPU-CRT RUN DIRECTORY");
            return false;
        }
        m_cpuLog.close();
        m_cpuLog.setFileName(QDir(runDirectory).filePath(QStringLiteral("miner-console.log")));
        if (!m_cpuLog.open(QIODevice::WriteOnly | QIODevice::NewOnly | QIODevice::Text)) {
            error = QStringLiteral("CANNOT CREATE THE CPU-CRT RUN LOG");
            return false;
        }
        const int cpuShift = qEnvironmentVariableIntValue("GAPMINER_SHIM_SHIFT");
        QStringList args{QStringLiteral("--shift"), QString::number(cpuShift),
                         QStringLiteral("--mode"), QStringLiteral("cpu"),
                         QStringLiteral("--crt"), crtPath,
                         QStringLiteral("--crt-batch-rows"), CrtLibrary::batchRows(QStringLiteral("512")),
                         QStringLiteral("--threads"), QString::number(workerThreads),
                         QStringLiteral("-j"), QStringLiteral("2")};
        appendMiningConnectionArguments(args, connection);
        QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
        environment.insert(QStringLiteral("GAPMINER_RESULT_JOURNAL"),
                           QDir(runDirectory).filePath(QStringLiteral("gapminer-results.jsonl")));
        m_cpuResultJournalPath = QDir(runDirectory).filePath(
            QStringLiteral("gapminer-results.jsonl"));
        m_cpuResultJournalOffset = 0;
        m_cpuResultJournalPending.clear();
        m_cpuSeenResultIds.clear();
        m_cpuResultJournalSessionId.clear();
        m_cpuLastJournalSequence = 0;
        m_cpuStructuredTelemetrySeen = false;
        m_cpuLastStructuredUtcMs = 0;
        m_cpuPendingOutput.clear();
        m_cpuStopping = false;
        m_cpuSnapshot = FrontierTelemetrySnapshot{};
        m_cpuSnapshot.runId = runId;
        m_cpuSnapshot.sequence = ++m_cpuSequence;
        m_cpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_cpuSnapshot.state = QStringLiteral("starting");
        m_cpuSnapshot.sourceMode = QStringLiteral("live");
        m_cpuSnapshot.engineId = QStringLiteral("gapminer-r4-cpu-crt");
        m_cpuSnapshot.engineVersion = QStringLiteral("0.16.3-desktop-1.1.0");
        m_cpuSnapshot.engineProfile = QStringLiteral("CPU-CRT · %1")
            .arg(connection.label);
        m_cpuSnapshot.engineShift = QString::number(cpuShift);
        m_cpuSnapshot.numberBits = 256 + cpuShift;
        m_cpuSnapshot.computeShift = cpuShift;
        m_cpuActiveDeviceId = deviceId;
        m_cpuSnapshot.gpuUuid = deviceId;
        m_cpuSnapshot.gpuName = !m_localCpuDevices.isEmpty()
            ? m_localCpuDevices.constFirst().name : QStringLiteral("CPU SYSTEM");
        m_cpuSnapshot.cumulativeGapCandidates = QStringLiteral("0");
        m_cpuSnapshot.gapCandidates = QStringLiteral("0");
        m_cpuSnapshot.message = QStringLiteral("CPU-CRT engine starting");
        m_cpuSnapshot.raw.insert(QStringLiteral("connection_mode"),
                                 connection.poolMode ? QStringLiteral("pool")
                                                     : QStringLiteral("solo"));
        m_cpuSnapshot.raw.insert(QStringLiteral("legacy_rate_scope"),
                                 QStringLiteral("CPU SYSTEM · %1 THREADS").arg(workerThreads));
        m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
        prepareNativeGapcoinStop(m_cpuMiner, environment, engineSha256);
        m_cpuMiner.setProcessEnvironment(environment);
        m_cpuMiner.setWorkingDirectory(runDirectory);
        m_cpuMiner.start(minerPath, args, QIODevice::ReadOnly);
        return true;
    }

    void consumeCpuMinerLine(const QString& line)
    {
        if (line.isEmpty()) return;
        if (m_cpuLog.isOpen()) {
            m_cpuLog.write((QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs) +
                            QStringLiteral("  ") + line + QLatin1Char('\n')).toUtf8());
            m_cpuLog.flush();
        }
        if (m_cpuStructuredTelemetrySeen) return;
        static const QRegularExpression ratePattern(
            QStringLiteral("PRP\\s+([0-9.]+)([kMGT]?)\\/s\\s+\\|\\s+intervals\\s+([0-9.]+)([kMGT]?)\\/s\\s+\\|\\s+legacy\\s+([0-9.]+)([kMGT]?)\\s+PPS"),
            QRegularExpression::CaseInsensitiveOption);
        static const QRegularExpression blocksPattern(
            QStringLiteral("blocks\\s+A(\\d+)\\/R(\\d+)\\/S(\\d+)"),
            QRegularExpression::CaseInsensitiveOption);
        const auto rateMatch = ratePattern.match(line);
        if (!rateMatch.hasMatch()) return;
        m_cpuSnapshot.authoritative = true;
        m_cpuSnapshot.stale = false;
        m_cpuSnapshot.sequence = ++m_cpuSequence;
        m_cpuSnapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_cpuSnapshot.state = QStringLiteral("running");
        m_cpuSnapshot.message = line;
        m_cpuSnapshot.powmPerSecond = parseRate(rateMatch.captured(1), rateMatch.captured(2));
        m_cpuSnapshot.gapPairsTestedPerSecond =
            parseRate(rateMatch.captured(3), rateMatch.captured(4));
        m_cpuSnapshot.raw.insert(QStringLiteral("legacy_estimated_pps"),
                                 parseRate(rateMatch.captured(5), rateMatch.captured(6)));
        const auto blockMatch = blocksPattern.match(line);
        if (blockMatch.hasMatch()) {
            m_cpuSnapshot.bestStatus = QStringLiteral("A%1/R%2/S%3")
                .arg(blockMatch.captured(1), blockMatch.captured(2), blockMatch.captured(3));
        }
        m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
    }

    void drainCpuResultJournal()
    {
        if (m_cpuStructuredTelemetrySeen && m_cpuLastStructuredUtcMs > 0 &&
            QDateTime::currentMSecsSinceEpoch() - m_cpuLastStructuredUtcMs > 8000 &&
            !m_cpuSnapshot.stale) {
            m_cpuSnapshot.authoritative = false;
            m_cpuSnapshot.stale = true;
            m_cpuSnapshot.state = QStringLiteral("stale");
            m_cpuSnapshot.message = QStringLiteral("CPU-CRT telemetry heartbeat is stale");
            m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
        }
        if (m_cpuResultJournalPath.isEmpty()) return;
        QFile journal(m_cpuResultJournalPath);
        if (!journal.open(QIODevice::ReadOnly)) return;
        if (journal.size() < m_cpuResultJournalOffset) {
            m_cpuResultJournalOffset = 0;
            m_cpuResultJournalPending.clear();
        }
        if (!journal.seek(m_cpuResultJournalOffset)) return;
        const QByteArray appended = journal.readAll();
        m_cpuResultJournalOffset += appended.size();
        m_cpuResultJournalPending += appended;
        if (m_cpuResultJournalPending.size() > 1024 * 1024 &&
            !m_cpuResultJournalPending.contains('\n')) {
            m_cpuResultJournalPending.clear();
            m_cpuSnapshot.authoritative = false;
            m_cpuSnapshot.stale = true;
            m_cpuSnapshot.state = QStringLiteral("stale");
            m_cpuSnapshot.message = QStringLiteral("CPU-CRT journal record exceeds 1 MiB");
            m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
            return;
        }
        while (true) {
            const qsizetype newline = m_cpuResultJournalPending.indexOf('\n');
            if (newline < 0) break;
            const QByteArray line = m_cpuResultJournalPending.left(newline).trimmed();
            m_cpuResultJournalPending.remove(0, newline + 1);
            if (line.isEmpty() || line.size() > 64 * 1024) continue;
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(line, &parseError);
            if (parseError.error != QJsonParseError::NoError || !document.isObject()) continue;
            const QJsonObject object = document.object();
            // Journal v2 adds explicit run/CRT identity; the v1 envelope and
            // exact gap payload fields below retain the same semantics.
            const int journalVersion = object.value(QStringLiteral("version")).toInt(-1);
            if (journalVersion != 1 && journalVersion != 2) continue;
            const QString sessionId = object.value(QStringLiteral("session_id")).toString();
            const double sequenceValue = object.value(QStringLiteral("sequence")).toDouble(-1.0);
            if (sessionId.isEmpty() || !std::isfinite(sequenceValue) || sequenceValue < 1.0 ||
                std::floor(sequenceValue) != sequenceValue ||
                sequenceValue > static_cast<double>(std::numeric_limits<qint64>::max())) continue;
            const qint64 journalSequence = static_cast<qint64>(sequenceValue);
            if (m_cpuResultJournalSessionId.isEmpty()) m_cpuResultJournalSessionId = sessionId;
            if (sessionId != m_cpuResultJournalSessionId ||
                journalSequence <= m_cpuLastJournalSequence) continue;
            const QDateTime observed = QDateTime::fromString(
                object.value(QStringLiteral("timestamp_utc")).toString(), Qt::ISODateWithMs);
            if (!observed.isValid()) continue;
            const QString eventName = object.value(QStringLiteral("event")).toString();
            const QString resultId = object.value(QStringLiteral("result_id")).toString();
            const FrontierGapTerminalDisposition terminalDisposition =
                FrontierGapJournalTerminalDisposition(eventName.toStdString());
            if (!resultId.isEmpty() &&
                terminalDisposition != FrontierGapTerminalDisposition::None) {
                m_canvas->markGapEventTerminal(resultId, terminalDisposition);
            }
            if (eventName == QLatin1String("mining_telemetry")) {
                const QString source = object.value(QStringLiteral("source")).toString();
                if (source != QLatin1String("cpu-crt")) continue;
                const auto finiteRate = [&object](const char* key) -> std::optional<double> {
                    const QJsonValue value = object.value(QString::fromLatin1(key));
                    if (!value.isDouble() || !std::isfinite(value.toDouble()) ||
                        value.toDouble() < 0.0) return std::nullopt;
                    return value.toDouble();
                };
                const auto counter = [&object](const char* key) -> std::optional<qulonglong> {
                    const QJsonValue value = object.value(QString::fromLatin1(key));
                    if (!value.isDouble() || value.toDouble() < 0.0 ||
                        std::floor(value.toDouble()) != value.toDouble()) return std::nullopt;
                    return static_cast<qulonglong>(value.toDouble());
                };
                const auto prp = finiteRate("prp_per_second");
                const auto intervals = finiteRate("intervals_per_second");
                const auto legacyPps = finiteRate("legacy_pps");
                const auto accepted = counter("accepted");
                const auto rejected = counter("rejected");
                const auto stale = counter("stale");
                if (!prp || !intervals || !legacyPps || !accepted || !rejected || !stale) continue;
                m_cpuLastJournalSequence = journalSequence;
                m_cpuStructuredTelemetrySeen = true;
                m_cpuLastStructuredUtcMs = observed.toMSecsSinceEpoch();
                m_cpuSnapshot.authoritative = true;
                m_cpuSnapshot.stale = false;
                m_cpuSnapshot.terminalSealed = false;
                m_cpuSnapshot.sequence = journalSequence;
                m_cpuSnapshot.observedUtc = observed.toUTC();
                m_cpuSnapshot.state = QStringLiteral("running");
                m_cpuSnapshot.message = QStringLiteral("Structured CPU-CRT telemetry");
                m_cpuSnapshot.powmPerSecond = *prp;
                m_cpuSnapshot.gapPairsTestedPerSecond = *intervals;
                m_cpuSnapshot.bestStatus = QStringLiteral("A%1/R%2/S%3")
                    .arg(*accepted).arg(*rejected).arg(*stale);
                m_cpuSnapshot.raw.insert(QStringLiteral("legacy_estimated_pps"), *legacyPps);
                if (const auto total = counter("intervals_total")) {
                    m_cpuSnapshot.gapCandidates = QString::number(*total);
                    m_cpuSnapshot.cumulativeGapCandidates = QString::number(*total);
                }
                m_canvas->setTelemetrySnapshot(m_cpuSnapshot, true);
                continue;
            }
            if (eventName != QLatin1String("cpu_gap_discovered")) continue;
            const double gapValue = object.value(QStringLiteral("gap_length")).toDouble(-1.0);
            const double meritValue = object.value(QStringLiteral("merit")).toDouble(-1.0);
            if (resultId.isEmpty() || m_cpuSeenResultIds.contains(resultId) ||
                !std::isfinite(gapValue) || !std::isfinite(meritValue) ||
                gapValue <= 0.0 || meritValue <= 0.0) continue;
            FrontierGapEvent event;
            event.runId = m_cpuSnapshot.runId;
            event.sequence = journalSequence;
            event.observedUtc = observed.toUTC();
            event.verifiedUtc = observed.toUTC();
            event.domainId = QStringLiteral("gapcoin-0163-live");
            event.segment = QStringLiteral("shift-512");
            event.candidateId = resultId;
            event.gap = QString::number(gapValue, 'f', 0);
            event.exactGap = event.gap;
            event.merit = QString::number(meritValue, 'g', 15);
            event.meritDecimal = event.merit;
            event.meritQ48 = object.value(QStringLiteral("merit_fixed")).toString();
            event.networkTargetQ48 = object.value(QStringLiteral("target_fixed")).toString();
            event.endpointLeft = explicitHexInteger(
                object.value(QStringLiteral("gap_start_hex")).toString());
            event.endpointRight = explicitHexInteger(
                object.value(QStringLiteral("gap_end_hex")).toString());
            event.proofState = QStringLiteral("host_validated");
            event.epistemicStatus = QStringLiteral("EXACT_GAPCOIN_PRP");
            event.certificateKind = QStringLiteral("GAPCOIN-0.16.3-PRP-ADJACENCY");
            event.certificateSha256 = resultId.toLower();
            event.blockHash = object.value(QStringLiteral("hash_hex")).toString();
            event.gpuUuid = m_cpuActiveDeviceId;
            event.computeShift = static_cast<int>(object.value(QStringLiteral("shift")).toDouble(512));
            event.numberBits = 256 + *event.computeShift;
            m_cpuLastJournalSequence = journalSequence;
            m_cpuSeenResultIds.insert(resultId);
            if (const auto persistent = canonicalPersistentGapEvent(event)) {
                appendPersistentGapHistory(*persistent);
            } else {
                qWarning().noquote() << "Rejected non-canonical CPU exact gap" << resultId;
            }
            m_canvas->addGapEvent(event, true);
        }
    }

    void drainResultJournal()
    {
        const auto markStructuredTelemetryStale = [this] {
            if (!m_structuredTelemetrySeen || m_lastStructuredTelemetryUtcMs <= 0) return;
            if (QDateTime::currentMSecsSinceEpoch() - m_lastStructuredTelemetryUtcMs <= 8000) return;
            if (m_snapshot.stale) return;
            m_snapshot.stale = true;
            m_snapshot.authoritative = false;
            m_snapshot.state = QStringLiteral("stale");
            m_snapshot.message = QStringLiteral("Structured miner telemetry heartbeat is stale");
            m_canvas->setTelemetrySnapshot(m_snapshot);
        };
        markStructuredTelemetryStale();
        if (m_resultJournalPath.isEmpty()) return;
        QFile journal(m_resultJournalPath);
        if (!journal.open(QIODevice::ReadOnly)) return;
        if (journal.size() < m_resultJournalOffset) {
            m_resultJournalOffset = 0;
            m_resultJournalPending.clear();
        }
        if (!journal.seek(m_resultJournalOffset)) return;
        const QByteArray appended = journal.readAll();
        m_resultJournalOffset += appended.size();
        m_resultJournalPending += appended;
        constexpr qsizetype maxPendingBytes = 1024 * 1024;
        if (m_resultJournalPending.size() > maxPendingBytes &&
            !m_resultJournalPending.contains('\n')) {
            m_resultJournalPending.clear();
            m_snapshot.stale = true;
            m_snapshot.authoritative = false;
            m_snapshot.state = QStringLiteral("stale");
            m_snapshot.message = QStringLiteral("Result journal contains an overlong partial record");
            m_canvas->setTelemetrySnapshot(m_snapshot);
            return;
        }

        while (true) {
            const qsizetype newline = m_resultJournalPending.indexOf('\n');
            if (newline < 0) break;
            const QByteArray line = m_resultJournalPending.left(newline).trimmed();
            m_resultJournalPending.remove(0, newline + 1);
            if (line.isEmpty()) continue;
            if (line.size() > 64 * 1024) continue;

            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(line, &parseError);
            if (parseError.error != QJsonParseError::NoError || !document.isObject()) continue;
            const QJsonObject object = document.object();
            // Journal v2 adds explicit run/CRT identity; the v1 envelope and
            // exact gap payload fields below retain the same semantics.
            const int journalVersion = object.value(QStringLiteral("version")).toInt(-1);
            if (journalVersion != 1 && journalVersion != 2) continue;
            const QString sessionId = object.value(QStringLiteral("session_id")).toString();
            const QJsonValue sequenceValue = object.value(QStringLiteral("sequence"));
            if (sessionId.isEmpty() || !sequenceValue.isDouble()) continue;
            const double sequenceDouble = sequenceValue.toDouble();
            if (!std::isfinite(sequenceDouble) || sequenceDouble < 1.0 ||
                sequenceDouble > static_cast<double>(std::numeric_limits<qint64>::max()) ||
                std::floor(sequenceDouble) != sequenceDouble) continue;
            const qint64 journalSequence = static_cast<qint64>(sequenceDouble);
            if (m_resultJournalSessionId.isEmpty()) m_resultJournalSessionId = sessionId;
            if (sessionId != m_resultJournalSessionId ||
                journalSequence <= m_lastResultJournalSequence) continue;
            const QString eventName = object.value(QStringLiteral("event")).toString();
            const QDateTime observed = QDateTime::fromString(
                object.value(QStringLiteral("timestamp_utc")).toString(), Qt::ISODateWithMs);
            if (!observed.isValid()) continue;
            const QString resultId = object.value(QStringLiteral("result_id")).toString();
            const FrontierGapTerminalDisposition terminalDisposition =
                FrontierGapJournalTerminalDisposition(eventName.toStdString());
            if (!resultId.isEmpty() &&
                terminalDisposition != FrontierGapTerminalDisposition::None) {
                m_canvas->markGapEventTerminal(resultId, terminalDisposition);
            }

            int verificationStage = 0;
            bool verificationRejected = false;
            if (eventName == QLatin1String("gpu_gap_discovered") ||
                eventName == QLatin1String("cpu_gap_discovered")) verificationStage = 1;
            else if (eventName == QLatin1String("gpu_host_validated")) verificationStage = 2;
            else if (eventName == QLatin1String("queued_before_memory_enqueue")) verificationStage = 3;
            else if (eventName == QLatin1String("node_submission_started")) verificationStage = 4;
            else if (eventName == QLatin1String("node_accepted_pending_canonical")) verificationStage = 5;
            else if (eventName == QLatin1String("node_rejected_or_stale")) {
                verificationStage = 5;
                verificationRejected = true;
            }
            if (verificationStage > 0) {
                if (resultId.isEmpty()) continue;
                const int currentStage = m_resultVerificationStages.value(resultId, 0);
                const int currentMagnitude = std::abs(currentStage);
                // The GPU engine queues a gap only once the host has validated it, so
                // its journal may start at the queue.
                const bool startsAtQueue = currentStage == 0 && verificationStage == 3;
                if (currentStage == -99 || verificationStage < currentMagnitude ||
                    (verificationStage > currentMagnitude + 1 && !startsAtQueue)) {
                    m_resultVerificationStages.insert(resultId, -99);
                } else if (verificationStage == currentMagnitude) {
                    if ((currentStage < 0) != verificationRejected) {
                        m_resultVerificationStages.insert(resultId, -99);
                    }
                } else {
                    m_resultVerificationStages.insert(
                        resultId, verificationRejected ? -verificationStage : verificationStage);
                }
                m_resultVerificationCounts.transition(
                    currentStage, m_resultVerificationStages.value(resultId, 0));
                m_snapshot.raw.insert(QStringLiteral("legacy_verifier_host_validated"),
                                      m_resultVerificationCounts.hostValidated);
                m_snapshot.raw.insert(QStringLiteral("legacy_verifier_submitted"),
                                      m_resultVerificationCounts.submitted);
                m_snapshot.raw.insert(QStringLiteral("legacy_verifier_pending_canonical"),
                                      m_resultVerificationCounts.pendingCanonical);
                m_snapshot.raw.insert(QStringLiteral("legacy_verifier_rejected"),
                                      m_resultVerificationCounts.rejected);
                m_snapshot.raw.insert(QStringLiteral("legacy_verifier_chain_errors"),
                                      m_resultVerificationCounts.chainErrors);
                m_snapshot.raw.insert(QStringLiteral("legacy_verifier_last_utc"),
                                      observed.toUTC().toString(Qt::ISODateWithMs));
                m_lastResultJournalSequence = journalSequence;
                m_canvas->setTelemetrySnapshot(m_snapshot);
            }

            if (eventName == QLatin1String("mining_telemetry")) {
                const QJsonValue prpValue = object.value(QStringLiteral("physical_prp_per_second"));
                const QJsonValue intervalsValue = object.value(QStringLiteral("intervals_per_second"));
                const QJsonValue legacyValue = object.value(QStringLiteral("legacy_pps"));
                const QString source = object.value(QStringLiteral("source")).toString();
                if ((source != QLatin1String("gpu-crt") && source != QLatin1String("cpu-crt")) ||
                    !prpValue.isDouble() || !intervalsValue.isDouble() || !legacyValue.isDouble()) {
                    continue;
                }
                const double prp = prpValue.toDouble();
                const double intervals = intervalsValue.toDouble();
                const double legacyPps = legacyValue.toDouble();
                if (!std::isfinite(prp) || !std::isfinite(intervals) ||
                    !std::isfinite(legacyPps) || prp < 0.0 || intervals < 0.0 ||
                    legacyPps < 0.0) continue;
                const auto counter = [&object](const char* key) -> std::optional<qulonglong> {
                    const QJsonValue value = object.value(QString::fromLatin1(key));
                    if (!value.isDouble() || value.toDouble() < 0.0 ||
                        std::floor(value.toDouble()) != value.toDouble()) return std::nullopt;
                    return static_cast<qulonglong>(value.toDouble());
                };
                const auto accepted = counter("accepted");
                const auto rejected = counter("rejected");
                const auto stale = counter("stale");
                const auto total = counter("intervals_total");
                const auto candidatePlans = counter("candidate_plans_materialized");
                if (!accepted || !rejected || !stale || !total) continue;
                m_lastResultJournalSequence = journalSequence;
                m_structuredTelemetrySeen = true;
                m_lastStructuredTelemetryUtcMs = observed.toMSecsSinceEpoch();
                m_snapshot.authoritative = true;
                m_snapshot.stale = false;
                m_snapshot.sequence = journalSequence;
                m_snapshot.observedUtc = observed.toUTC();
                m_snapshot.state = QStringLiteral("running");
                m_snapshot.message = QStringLiteral("Structured mining telemetry");
                m_snapshot.powmPerSecond = prp;
                m_snapshot.bestStatus = QStringLiteral("A%1/R%2/S%3")
                    .arg(*accepted).arg(*rejected).arg(*stale);
                m_snapshot.raw.insert(QStringLiteral("legacy_estimated_pps"), legacyPps);
                if (m_snapshot.engineId.contains(QStringLiteral("diamond"),
                                                 Qt::CaseInsensitive)) {
                    decorateDiamondNetworkTelemetry(
                        m_snapshot, object, intervals, *total,
                        candidatePlans.value_or(0),
                        static_cast<qulonglong>(m_seenResultIds.size()), false);
                } else {
                    // The legacy engine's `intervals_per_second` is a completed
                    // left/right gap-pair rate.  It is not a sieve-position rate.
                    m_snapshot.e2ePositionsPerSecond.reset();
                    m_snapshot.e2eWindowPositionsPerSecond.reset();
                    m_snapshot.gapPairsTestedPerSecond = intervals;
                    m_snapshot.gapCandidates = QString::number(*total);
                    m_snapshot.cumulativeGapCandidates = QString::number(*total);
                }
                m_canvas->setTelemetrySnapshot(m_snapshot);
                continue;
            }
            const bool nodeAcceptedGap =
                eventName == QLatin1String("node_accepted_pending_canonical") &&
                object.value(QStringLiteral("source")).toString() == QLatin1String("rpc");
            if (eventName != QLatin1String("gpu_gap_discovered") &&
                eventName != QLatin1String("cpu_gap_discovered") && !nodeAcceptedGap) continue;

            if (resultId.isEmpty() || m_seenResultIds.contains(resultId)) continue;
            const QJsonValue gapValue = object.value(QStringLiteral("gap_length"));
            const QJsonValue meritValue = object.value(QStringLiteral("merit"));
            if (!gapValue.isDouble() || !meritValue.isDouble() ||
                gapValue.toDouble() <= 0.0 || meritValue.toDouble() <= 0.0) continue;
            FrontierGapEvent event;
            event.runId = m_snapshot.runId;
            event.sequence = static_cast<qint64>(
                object.value(QStringLiteral("sequence")).toDouble());
            event.observedUtc = observed.toUTC();
            event.verifiedUtc = observed.toUTC();
            event.domainId = QStringLiteral("gapcoin-0163-live");
            event.segment = QStringLiteral("shift-512");
            event.candidateId = resultId;
            event.gap = QString::number(gapValue.toDouble(), 'f', 0);
            event.exactGap = event.gap;
            event.merit = QString::number(meritValue.toDouble(), 'g', 15);
            event.meritDecimal = event.merit;
            event.meritQ48 = object.value(QStringLiteral("merit_fixed")).toString();
            event.networkTargetQ48 = object.value(QStringLiteral("target_fixed")).toString();
            event.endpointLeft = explicitHexInteger(
                object.value(QStringLiteral("gap_start_hex")).toString());
            event.endpointRight = explicitHexInteger(
                object.value(QStringLiteral("gap_end_hex")).toString());
            event.proofState = nodeAcceptedGap ? QStringLiteral("node_accepted_pending_canonical")
                                                : QStringLiteral("host_validated");
            event.epistemicStatus = QStringLiteral("EXACT_GAPCOIN_PRP");
            event.certificateKind = QStringLiteral("GAPCOIN-0.16.3-PRP-ADJACENCY");
            event.certificateSha256 = resultId.toLower();
            event.blockHash = object.value(QStringLiteral("hash_hex")).toString();
            event.gpuUuid = m_snapshot.gpuUuid;
            event.computeShift = static_cast<int>(
                object.value(QStringLiteral("shift")).toDouble(512));
            event.numberBits = 256 + *event.computeShift;
            if (nodeAcceptedGap && !canonicalPersistentGapEvent(event)) continue;
            m_lastResultJournalSequence = journalSequence;
            m_seenResultIds.insert(resultId);
            if (m_snapshot.engineId.contains(QStringLiteral("diamond"),
                                             Qt::CaseInsensitive)) {
                const qulonglong exactTotal = static_cast<qulonglong>(m_seenResultIds.size());
                const double rows = m_snapshot.raw.value(
                    QStringLiteral("diamond_cumulative_rows")).toDouble(0.0);
                m_snapshot.raw.insert(QStringLiteral("diamond_exact_total"),
                                      static_cast<double>(exactTotal));
                m_snapshot.raw.insert(QStringLiteral("diamond_band_exact"),
                    static_cast<double>(exactTotal >= m_primaryDiamondExactBase
                        ? exactTotal - m_primaryDiamondExactBase : 0ull));
                m_snapshot.raw.insert(QStringLiteral("diamond_qm_cumulative"),
                    rows > 0.0 ? static_cast<double>(exactTotal) / rows : 0.0);
                m_canvas->setTelemetrySnapshot(m_snapshot);
            }
            if (const auto persistent = canonicalPersistentGapEvent(event)) {
                appendPersistentGapHistory(*persistent);
            } else {
                qWarning().noquote() << "Rejected non-canonical primary exact gap" << resultId;
            }
            m_canvas->addGapEvent(event, false);
        }
    }

    void consumeLine(const QString& line)
    {
        if (line.isEmpty()) return;
        if (m_log.isOpen()) {
            m_log.write((QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs) +
                         QStringLiteral("  ") + line + QLatin1Char('\n')).toUtf8());
            m_log.flush();
        }
        // Structured JSON telemetry is the sole authority once its first
        // validated heartbeat has arrived.  Console parsing remains a startup
        // fallback for older engines only.
        if (m_structuredTelemetrySeen) return;
        static const QRegularExpression ratePattern(
            QStringLiteral("PRP\\s+([0-9.]+)([kMGT]?)\\/s\\s+\\|\\s+intervals\\s+([0-9.]+)([kMGT]?)\\/s\\s+\\|\\s+legacy\\s+([0-9.]+)([kMGT]?)\\s+PPS"),
            QRegularExpression::CaseInsensitiveOption);
        static const QRegularExpression blocksPattern(
            QStringLiteral("blocks\\s+A(\\d+)\\/R(\\d+)\\/S(\\d+)"),
            QRegularExpression::CaseInsensitiveOption);
        const auto rateMatch = ratePattern.match(line);
        if (!rateMatch.hasMatch()) return;
        const double prp = parseRate(rateMatch.captured(1), rateMatch.captured(2));
        const double intervals = parseRate(rateMatch.captured(3), rateMatch.captured(4));
        m_snapshot.authoritative = true;
        m_snapshot.sequence = ++m_sequence;
        m_snapshot.observedUtc = QDateTime::currentDateTimeUtc();
        m_snapshot.state = QStringLiteral("running");
        m_snapshot.message = line;
        m_snapshot.e2ePositionsPerSecond.reset();
        m_snapshot.e2eWindowPositionsPerSecond.reset();
        m_snapshot.gapPairsTestedPerSecond = intervals;
        m_snapshot.powmPerSecond = prp;
        const auto blockMatch = blocksPattern.match(line);
        if (blockMatch.hasMatch()) {
            m_snapshot.bestStatus = QStringLiteral("A%1/R%2/S%3")
                .arg(blockMatch.captured(1), blockMatch.captured(2), blockMatch.captured(3));
        }
        m_canvas->setTelemetrySnapshot(m_snapshot);
    }

    bool benchmarkLeaseActive() const
    {
        return m_benchmarkPending || m_benchmarkRunner->isRunning() ||
            m_benchmarkRestoreGpu || m_benchmarkRestoring;
    }

    bool gpuUuidLeased(const QString& uuid) const
    {
        return !uuid.trimmed().isEmpty() && benchmarkLeaseActive() &&
            uuid.compare(m_benchmarkGpuUuid, Qt::CaseInsensitive) == 0;
    }

    void clearBenchmarkLease()
    {
        m_benchmarkPending = false;
        m_benchmarkWaitingForMinerStop = false;
        m_benchmarkRestoreGpu = false;
        m_benchmarkCancelRequested = false;
        m_benchmarkRestoring = false;
        m_benchmarkSlot = BenchmarkGpuSlot::None;
        m_benchmarkTargetGeneration = 0;
        m_benchmarkGpuUuid.clear();
        m_benchmarkRestoreConnection = LegacyR4MiningConnection{};
    }

    bool startManagedBenchmark(const BenchmarkRequest& request, QString& error)
    {
        if (m_externalGpuAttachReadOnly) {
            error = QStringLiteral("BENCHMARKS ARE DISABLED WHILE EXTERNAL MINERS ARE ATTACHED");
            return false;
        }
        if (benchmarkLeaseActive()) {
            error = QStringLiteral("ANOTHER MANAGED BENCHMARK OR GPU RESTORE IS ACTIVE");
            return false;
        }
        if (request.device.kind != QLatin1String("GPU")) {
            return m_benchmarkRunner->start(request, error);
        }
        const QString uuid = request.device.id.trimmed();
        const bool primarySame = m_miner.state() != QProcess::NotRunning && m_gpuMode &&
            m_snapshot.gpuUuid.compare(uuid, Qt::CaseInsensitive) == 0;
        const bool auxiliarySame = m_auxGpuMiner.state() != QProcess::NotRunning &&
            m_auxGpuUuid.compare(uuid, Qt::CaseInsensitive) == 0;
        if (primarySame && auxiliarySame) {
            error = QStringLiteral("DUPLICATE GPU OWNERSHIP DETECTED; BENCHMARK REFUSED");
            return false;
        }
        m_benchmarkRequest = request;
        m_benchmarkPending = true;
        m_benchmarkGpuUuid = uuid;
        m_benchmarkSlot = primarySame ? BenchmarkGpuSlot::Primary
            : (auxiliarySame ? BenchmarkGpuSlot::Auxiliary : BenchmarkGpuSlot::None);
        m_benchmarkRestoreGpu = m_benchmarkSlot != BenchmarkGpuSlot::None;
        if (m_benchmarkSlot == BenchmarkGpuSlot::Primary) {
            if (!m_primaryActiveConnectionValid) {
                error = QStringLiteral("PRIMARY MINER LAUNCH RECORD IS UNAVAILABLE");
                clearBenchmarkLease();
                return false;
            }
            m_benchmarkRestoreConnection = m_primaryActiveConnection;
            m_benchmarkTargetGeneration = m_primaryMinerGeneration;
            m_benchmarkWaitingForMinerStop = true;
            stopPrimaryMiner(false);
            return true;
        }
        if (m_benchmarkSlot == BenchmarkGpuSlot::Auxiliary) {
            if (!m_auxGpuActiveConnectionValid) {
                error = QStringLiteral("AUXILIARY MINER LAUNCH RECORD IS UNAVAILABLE");
                clearBenchmarkLease();
                return false;
            }
            m_benchmarkRestoreConnection = m_auxGpuActiveConnection;
            m_benchmarkTargetGeneration = m_auxGpuMinerGeneration;
            m_benchmarkWaitingForMinerStop = true;
            stopAuxGpuWorker(false);
            return true;
        }
        return launchPendingBenchmark(error);
    }

    bool launchPendingBenchmark(QString& error)
    {
        if (!m_benchmarkPending) {
            error = QStringLiteral("NO MANAGED BENCHMARK IS PENDING");
            return false;
        }
        const bool primaryStillLive = m_miner.state() != QProcess::NotRunning && m_gpuMode &&
            m_snapshot.gpuUuid.compare(m_benchmarkGpuUuid, Qt::CaseInsensitive) == 0;
        const bool auxiliaryStillLive = m_auxGpuMiner.state() != QProcess::NotRunning &&
            m_auxGpuUuid.compare(m_benchmarkGpuUuid, Qt::CaseInsensitive) == 0;
        if (primaryStillLive || auxiliaryStillLive) {
            error = QStringLiteral("TARGET GPU MINER HAS NOT REACHED ITS TERMINAL STATE");
            return false;
        }
        m_benchmarkWaitingForMinerStop = false;
        const BenchmarkRequest request = m_benchmarkRequest;
        m_benchmarkPending = false;
        if (!m_benchmarkRunner->start(request, error)) {
            if (m_benchmarkRestoreGpu) {
                if (!m_benchmarkRestoring) restoreGpuAfterBenchmark();
            } else {
                clearBenchmarkLease();
            }
            return false;
        }
        return true;
    }

    void launchPendingBenchmarkAfterMinerStop(BenchmarkGpuSlot finishedSlot)
    {
        if (!m_benchmarkPending || !m_benchmarkWaitingForMinerStop) return;
        if (finishedSlot != m_benchmarkSlot) return;
        const quint64 finishedGeneration = finishedSlot == BenchmarkGpuSlot::Primary
            ? m_primaryMinerGeneration : m_auxGpuMinerGeneration;
        if (finishedGeneration != m_benchmarkTargetGeneration) return;
        if (m_benchmarkCancelRequested) {
            m_benchmarkPending = false;
            m_benchmarkWaitingForMinerStop = false;
            m_benchmarkPage->failFromBackend(
                QStringLiteral("BENCHMARK CANCELLED AFTER CLEAN MINER DRAIN"));
            restoreGpuAfterBenchmark();
            return;
        }
        QString error;
        if (!launchPendingBenchmark(error) && !error.isEmpty()) {
            m_benchmarkPage->failFromBackend(error);
        }
    }

    void stopManagedBenchmark()
    {
        if (m_benchmarkRunner->isRunning()) {
            m_benchmarkRunner->stop();
            return;
        }
        if (!m_benchmarkPending) return;
        m_benchmarkCancelRequested = true;
        if (m_benchmarkWaitingForMinerStop) {
            BenchmarkProgress progress;
            progress.phase = QStringLiteral("CANCELLING · WAITING FOR CLEAN MINER DRAIN");
            progress.exactState = QStringLiteral("PENDING");
            m_benchmarkPage->updateProgress(progress);
            return;
        }
        m_benchmarkPage->failFromBackend(QStringLiteral("BENCHMARK CANCELLED BEFORE GPU ACQUISITION"));
        restoreGpuAfterBenchmark();
    }

    void restoreGpuAfterBenchmark()
    {
        if (!m_benchmarkRestoreGpu) {
            clearBenchmarkLease();
            return;
        }
        const QString uuid = m_benchmarkGpuUuid;
        QString error;
        m_benchmarkPending = false;
        m_benchmarkWaitingForMinerStop = false;
        m_benchmarkCancelRequested = false;
        m_benchmarkRestoring = true;
        if (m_benchmarkSlot == BenchmarkGpuSlot::Primary) {
            if (m_miner.state() != QProcess::NotRunning) {
                error = QStringLiteral("PRIMARY GPU SLOT DID NOT REACH TERMINAL STATE");
            } else {
            m_engine->setCurrentIndex(1);
            m_gpuUuid->setText(uuid);
                configureAndStart(m_benchmarkRestoreConnection, true);
            if (m_miner.state() == QProcess::NotRunning) {
                error = QStringLiteral("GPU MINER RESTORE DID NOT START");
            }
            }
        } else if (m_benchmarkSlot == BenchmarkGpuSlot::Auxiliary) {
            if (m_auxGpuMiner.state() != QProcess::NotRunning) {
                error = QStringLiteral("AUXILIARY GPU SLOT DID NOT REACH TERMINAL STATE");
            } else if (!startAuxGpuWorker(uuid, m_benchmarkRestoreConnection, error, true) &&
                       error.isEmpty()) {
                error = QStringLiteral("AUXILIARY GPU MINER RESTORE FAILED");
            }
        } else {
            error = QStringLiteral("GPU RESTORE SLOT IS UNDEFINED");
        }
        if (!error.isEmpty()) {
            BenchmarkProgress progress;
            progress.phase = QStringLiteral("RESTORE FAILED");
            progress.exactState = QStringLiteral("PASS / RESTORE FAIL");
            m_benchmarkPage->updateProgress(progress);
            qWarning().noquote() << error;
            clearBenchmarkLease();
        }
    }

    void completeBenchmarkRestore(BenchmarkGpuSlot startedSlot)
    {
        if (!m_benchmarkRestoring || startedSlot != m_benchmarkSlot) return;
        qInfo("HORIZON HARDWARE LAB RESTORED THE RESERVED GPU SLOT");
        clearBenchmarkLease();
    }

    void failBenchmarkRestore(BenchmarkGpuSlot failedSlot, const QString& reason)
    {
        if (!m_benchmarkRestoring || failedSlot != m_benchmarkSlot) return;
        BenchmarkProgress progress;
        progress.phase = QStringLiteral("RESTORE FAILED");
        progress.exactState = QStringLiteral("RESTORE FAIL");
        m_benchmarkPage->updateProgress(progress);
        qWarning().noquote() << QStringLiteral("GPU MINER RESTORE FAILED · %1").arg(reason);
        clearBenchmarkLease();
    }

    // Qualified X008 host only. Every Gapcoin child owns a unique stop event;
    // other coins and unmodified legacy executables keep their existing path.
    void prepareNativeGapcoinStop(QProcess& process, QProcessEnvironment& environment,
                                  const QString& engineSha256)
    {
        process.setProperty("gapminer-native-stop-event", QString{});
        process.setProperty("gapminer-native-stop-requested", false);
#ifdef Q_OS_WIN
        if (engineSha256.compare(QLatin1String(GoldenS6Identity::CrosscoinX008Engine),
                                 Qt::CaseInsensitive) != 0) return;
        QString name;
        const QString inherited = environment.value(QStringLiteral("GAPMINER_GRACEFUL_STOP_EVENT"));
        static const QRegularExpression valid(QStringLiteral(
            "^Local\\\\GapMiner\\.X008\\.[0-9a-fA-F-]{36}$"));
        // Preserve the controller's authenticated event in a finite primary
        // TEST only; CPU and auxiliary children must never share that handle.
        if (&process == &m_miner &&
            environment.value(QStringLiteral("GAPMINER_CROSSCOIN_TEST")).startsWith(QLatin1Char('X')) &&
            valid.match(inherited).hasMatch()) name = inherited;
        else name = QStringLiteral("Local\\GapMiner.X008.") +
                    QUuid::createUuid().toString(QUuid::WithoutBraces);
        environment.insert(QStringLiteral("GAPMINER_GRACEFUL_STOP_EVENT"), name);
        process.setProperty("gapminer-native-stop-event", name);
#else
        Q_UNUSED(environment);
        Q_UNUSED(engineSha256);
#endif
    }

    void pollNativeGapcoinStop(QProcess* process, qint64 expectedPid, const QString& name)
    {
        if (!process || process->state() == QProcess::NotRunning ||
            process->property("gapminer-native-stop-event").toString() != name ||
            !process->property("gapminer-native-stop-requested").toBool()) return;
        const qint64 pid = process->processId();
        if (expectedPid != 0 && pid != expectedPid) return;
#ifdef Q_OS_WIN
        if (pid != 0) {
            const HANDLE event = OpenEventW(EVENT_MODIFY_STATE, FALSE,
                                           reinterpret_cast<LPCWSTR>(name.utf16()));
            if (event != nullptr) {
                const bool sent = SetEvent(event) != FALSE;
                CloseHandle(event);
                if (sent) {
                    qInfo() << "Native Gapcoin stop requested for owned PID" << pid;
                    return;
                }
            }
        }
#endif
        // OFF can arrive before the child's event exists. Retry without
        // blocking the UI, terminating the process, or signalling a new PID.
        QTimer::singleShot(250, this, [this, process, pid, name] {
            pollNativeGapcoinStop(process, pid, name);
        });
    }

    bool requestNativeGapcoinStop(QProcess& process)
    {
        const QString name = process.property("gapminer-native-stop-event").toString();
        if (name.isEmpty()) return false;
        if (!process.property("gapminer-native-stop-requested").toBool()) {
            process.setProperty("gapminer-native-stop-requested", true);
            pollNativeGapcoinStop(&process, process.processId(), name);
        }
        return true; // Never fall through to the legacy hard-kill timer.
    }

    bool nativeGapcoinWorkersActive() const
    {
        for (const QProcess* process : {&m_miner, &m_cpuMiner, &m_auxGpuMiner}) {
            if (process->state() != QProcess::NotRunning &&
                !process->property("gapminer-native-stop-event").toString().isEmpty()) return true;
        }
        return false;
    }


    void stopPrimaryMiner(bool closing = true)
    {
        if (m_miner.state() != QProcess::NotRunning) {
            m_stopping = true;
            if (requestNativeGapcoinStop(m_miner)) return;
            const qint64 stoppingPid = m_miner.processId();
            m_miner.terminate();
            if (closing && !m_miner.waitForFinished(2500)) {
                m_miner.kill();
                m_miner.waitForFinished(2500);
            } else if (!closing) {
                QTimer::singleShot(2500, this, [this, stoppingPid] {
                    if (m_miner.state() != QProcess::NotRunning &&
                        m_miner.processId() == stoppingPid) m_miner.kill();
                });
            }
        }
        if (closing || m_miner.state() == QProcess::NotRunning) m_log.close();
    }

    void stopCpuWorker(bool closing)
    {
        if (m_cpuMiner.state() != QProcess::NotRunning) {
            m_cpuStopping = true;
            if (requestNativeGapcoinStop(m_cpuMiner)) return;
            const qint64 stoppingPid = m_cpuMiner.processId();
            m_cpuMiner.terminate();
            // UI-initiated ON/OFF remains asynchronous.  Shutdown owns the
            // process tree and may wait briefly before the hard fallback.
            if (closing && !m_cpuMiner.waitForFinished(2500)) {
                m_cpuMiner.kill();
                m_cpuMiner.waitForFinished(2500);
            } else if (!closing) {
                QTimer::singleShot(2500, this, [this, stoppingPid] {
                    if (m_cpuMiner.state() != QProcess::NotRunning &&
                        m_cpuMiner.processId() == stoppingPid) m_cpuMiner.kill();
                });
            }
        } else {
            m_cpuLog.close();
        }
    }

    void stopAuxGpuWorker(bool closing)
    {
        if (m_auxGpuMiner.state() != QProcess::NotRunning) {
            m_auxGpuStopping = true;
            if (requestNativeGapcoinStop(m_auxGpuMiner)) return;
            const qint64 stoppingPid = m_auxGpuMiner.processId();
            m_auxGpuMiner.terminate();
            if (closing && !m_auxGpuMiner.waitForFinished(2500)) {
                m_auxGpuMiner.kill();
                m_auxGpuMiner.waitForFinished(2500);
            } else if (!closing) {
                QTimer::singleShot(2500, this, [this, stoppingPid] {
                    if (m_auxGpuMiner.state() != QProcess::NotRunning &&
                        m_auxGpuMiner.processId() == stoppingPid) m_auxGpuMiner.kill();
                });
            }
        } else {
            m_auxGpuLog.close();
        }
    }

    void stopMiner()
    {
        for (DiamondRuntimeController* runtime : m_diamondRuntimes) {
            if (runtime) runtime->stop(true);
        }
        stopAuxGpuWorker(true);
        stopCpuWorker(true);
        stopPrimaryMiner(true);
    }

    bool m_nativeClosePending{false};
    QString m_applicationDirectory;
    QString m_gapHistoryPath;
    QString m_difficultyDiagnosticPath;
    QFile m_historyLoader;
    QTimer m_historyLoadTimer;
    QString m_archiveReceiptDirectory;
    QSet<QString> m_persistentHistoryIds;
    ObservatoryCanvas* m_canvas{};
    QTabWidget* m_tabs{};
    QStackedWidget* m_coinSpaces{};
    QWidget* m_configPage{};
    PoolWorkspace* m_poolPage{};
    BenchmarkWorkspace* m_benchmarkPage{};
    LegacyBenchmarkRunner* m_benchmarkRunner{};
    BenchmarkRequest m_benchmarkRequest;
    LegacyR4MiningConnection m_benchmarkRestoreConnection;
    LegacyR4MiningConnection m_primaryActiveConnection;
    LegacyR4MiningConnection m_auxGpuActiveConnection;
    QString m_benchmarkGpuUuid;
    BenchmarkGpuSlot m_benchmarkSlot{BenchmarkGpuSlot::None};
    quint64 m_primaryMinerGeneration{0};
    quint64 m_auxGpuMinerGeneration{0};
    quint64 m_benchmarkTargetGeneration{0};
    bool m_benchmarkPending{false};
    bool m_benchmarkWaitingForMinerStop{false};
    bool m_benchmarkRestoreGpu{false};
    bool m_benchmarkCancelRequested{false};
    bool m_benchmarkRestoring{false};
    bool m_primaryActiveConnectionValid{false};
    bool m_auxGpuActiveConnectionValid{false};
    BlockchainScienceWorkspace* m_gapSciencePage{};
    ArchiveExportWorkspace* m_archiveExportPage{};
    RiecoinCudaWorkspace* m_riecoinCudaPage{};
    bool m_archiveInitializationScheduled{false};
    bool m_archiveExportInitialized{false};
    QString m_discovererInput;
    QLineEdit* m_discoverer{};
    QLabel* m_discovererPreview{};
    QFrame* m_resourceRouteCard{};
    QVBoxLayout* m_resourceRouteRows{};
    QLabel* m_resourceRouteEmpty{};
    QString m_resourceRouteSignature;
    QHash<QString, QComboBox*> m_resourceRouteTargets;
    QHash<QString, QComboBox*> m_resourceRouteProfiles;
    QHash<QString, QString> m_resourceRouteTarget;
    QHash<QString, QString> m_resourceRouteProfile;
    QComboBox* m_walletProfile{};
    QLineEdit* m_rpcUrl{};
    QSpinBox* m_rpcPort{};
    QLineEdit* m_rpcUser{};
    QLineEdit* m_rpcPassword{};
    QComboBox* m_engine{};
    QComboBox* m_geometry{};
    QSpinBox* m_gpuIndex{};
    QLineEdit* m_gpuUuid{};
    QVector<CrtLibrary::Entry> m_crtEntries;
    bool m_crtStartPending{false};
    QSpinBox* m_diamondShift{};
    QSpinBox* m_diamondTargetMerit{};
    QSpinBox* m_diamondRows{};
    QSpinBox* m_diamondBatchRows{};
    QSpinBox* m_diamondProofWorkers{};
    QPushButton* m_diamondStart{};
    QPushButton* m_diamondStop{};
    QLabel* m_diamondStatus{};
    QHash<QString, DiamondRuntimeController*> m_diamondRuntimes;
    QHash<QString, FrontierTelemetrySnapshot> m_diamondSnapshots;
    QString m_primaryDiamondUuid;
    QStringList m_diamondPartitionUuids;
    QSet<QString> m_diamondThermalStops;
    QHash<QString, QString> m_diamondStopReasons;
    qulonglong m_primaryDiamondBandOrdinal{};
    qulonglong m_primaryDiamondCandidateBase{};
    qulonglong m_primaryDiamondExactBase{};
    qulonglong m_auxDiamondBandOrdinal{};
    qulonglong m_auxDiamondCandidateBase{};
    qulonglong m_auxDiamondExactBase{};
    QProcess m_miner;
    QProcess m_cpuMiner;
    QProcess m_auxGpuMiner;
    QProcess m_networkProbe;
    QNetworkAccessManager* m_rpcNetwork{};
    QNetworkReply* m_walletTestReply{};
    QNetworkReply* m_difficultyReply{};
    QProcess m_cpuResourceProbe;
    QProcess m_gpuResourceProbe;
    QTimer m_resourcePublishTimer;
    bool m_resourceDirty{false},m_cpuInventoryKnown{false},m_gpuInventoryKnown{false},m_cpuResourceActive{false};
    QStringList m_gpuResourceActiveIds;
    QString m_benchmarkResourceInventory;
#ifdef Q_OS_WIN
    HANDLE m_resourceProbeLifetimeJob{};
#endif
    QFile m_log;
    QFile m_cpuLog;
    QFile m_auxGpuLog;
    QByteArray m_pendingOutput;
    QByteArray m_cpuPendingOutput;
    QByteArray m_auxGpuPendingOutput;
    QString m_resultJournalPath;
    qint64 m_resultJournalOffset{0};
    QByteArray m_resultJournalPending;
    QSet<QString> m_seenResultIds;
    QHash<QString, int> m_resultVerificationStages;
    FrontierVerificationStageCounts m_resultVerificationCounts;
    QString m_resultJournalSessionId;
    qint64 m_lastResultJournalSequence{0};
    qint64 m_lastStructuredTelemetryUtcMs{0};
    bool m_structuredTelemetrySeen{false};
    QString m_cpuResultJournalPath;
    qint64 m_cpuResultJournalOffset{0};
    QByteArray m_cpuResultJournalPending;
    QSet<QString> m_cpuSeenResultIds;
    QString m_cpuResultJournalSessionId;
    qint64 m_cpuLastJournalSequence{0};
    qint64 m_cpuLastStructuredUtcMs{0};
    bool m_cpuStructuredTelemetrySeen{false};
    QString m_auxGpuResultJournalPath;
    qint64 m_auxGpuResultJournalOffset{0};
    QByteArray m_auxGpuResultJournalPending;
    QSet<QString> m_auxGpuSeenResultIds;
    QHash<QString, int> m_auxGpuVerificationStages;
    QString m_auxGpuResultJournalSessionId;
    qint64 m_auxGpuLastJournalSequence{0};
    qint64 m_auxGpuLastStructuredUtcMs{0};
    bool m_auxGpuStructuredTelemetrySeen{false};
    bool m_externalGpuAttachReadOnly{false};
    QTimer m_resultJournalTimer;
    QTimer m_networkTimer;
    QTimer m_resourceTimer;
    QTimer m_difficultyRequestTimer;
    QTimer m_difficultyBackfillTimeout;
    QByteArray m_cpuProbePending;
    QByteArray m_gpuProbePending;
    QVector<FrontierResourceDevice> m_localCpuDevices;
    QHash<QString, FrontierResourceDevice> m_localGpuDevices;
    QString m_walletCliPath;
    QString m_walletDataDirectory;
    qint64 m_requestedDifficultyMinMs{0};
    qint64 m_requestedDifficultyMaxMs{0};
    qint64 m_activeDifficultyMinMs{0};
    qint64 m_activeDifficultyMaxMs{0};
    qint64 m_cachedDifficultyMinMs{std::numeric_limits<qint64>::max()};
    qint64 m_cachedDifficultyMaxMs{std::numeric_limits<qint64>::min()};
    qint64 m_difficultyStartedUtcMs{0};
    std::array<qint64, 2> m_difficultyTargets{};
    int m_difficultyTip{0};
    int m_difficultyRpcSerial{0};
    int m_difficultyRetryCount{0};
    int m_difficultySamplesLoaded{0};
    quint64 m_difficultyGeneration{0};
    FrontierTelemetrySnapshot m_snapshot;
    FrontierTelemetrySnapshot m_cpuSnapshot;
    FrontierTelemetrySnapshot m_auxGpuSnapshot;
    qint64 m_sequence{0};
    qint64 m_cpuSequence{0};
    qint64 m_auxGpuSequence{0};
    quint64 m_resourceSequence{0};
    bool m_gpuMode{false};
    bool m_stopping{false};
    bool m_cpuStopping{false};
    bool m_auxGpuStopping{false};
    QString m_cpuControlRequestId;
    QString m_cpuControlDeviceId;
    QString m_primaryControlRequestId;
    QString m_primaryControlDeviceId;
    QString m_auxGpuControlRequestId;
    QString m_auxGpuUuid;
    QString m_cpuActiveDeviceId;
#ifdef Q_OS_WIN
    DWORD_PTR m_cpuAffinityMask{0};
#endif
    bool m_difficultyBackfillStarted{false};
};

} // namespace

int main(int argc, char* argv[])
{
    QApplication application(argc, argv);
    const QString executableBaseName =
        QFileInfo(QCoreApplication::applicationFilePath()).completeBaseName();
    const bool legacyBinaryName =
        executableBaseName.compare(QStringLiteral("GapMiner-Horizon"),
                                   Qt::CaseInsensitive) == 0 ||
        executableBaseName.compare(QStringLiteral("GapMiner-R4-Desktop"),
                                   Qt::CaseInsensitive) == 0;
    // The public miner deliberately owns a storage namespace distinct from
    // development/RC builds that used "GapMiner Horizon". This prevents
    // silent import of private RPC profiles and historical gaps. The visible
    // product name remains unchanged through applicationDisplayName.
    application.setApplicationName(legacyBinaryName
        ? QStringLiteral("GapMiner Horizon Community") : QStringLiteral("Gapcoin Frontier"));
    application.setApplicationDisplayName(legacyBinaryName
        ? QStringLiteral("GapMiner Horizon") : QStringLiteral("Gapcoin Frontier"));
    application.setApplicationVersion(legacyBinaryName
        ? QStringLiteral("1.1.0-gapcoin-0.16.3")
        : QStringLiteral("0.5.0-prime-gap-observatory-preview1"));
    application.setOrganizationName(QStringLiteral("Gapcoin"));

    QCommandLineParser parser;
    parser.setApplicationDescription(legacyBinaryName
        ? QStringLiteral("GapMiner Horizon for the Gapcoin 0.16.3 network.")
        : QStringLiteral("Gapcoin Frontier Prime Gap Observatory with fail-closed RPC and live miner telemetry."));
    parser.addHelpOption();
    parser.addVersionOption();
    parser.addOption({QStringLiteral("legacy-r4"),
                      QStringLiteral("Run the Gapcoin 0.16.3 CPU-CRT/GPU-CRT desktop profile.")});
    parser.addOption({QStringLiteral("cli"), QStringLiteral("Path to gapcoin-cli.exe."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("datadir"), QStringLiteral("Frontier testnet data directory."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("runtime-bin"), QStringLiteral("Optional runtime DLL directory prepended to child PATH."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("telemetry"), QStringLiteral("Append-only live highbit producer JSONL source (segmented-v2 or wordmask-v4)."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("telemetry-secondary"), QStringLiteral("Second live highbit producer JSONL source."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("attach-primary-journal"),
                      QStringLiteral("Read-only GapMiner result journal for the primary external GPU."),
                      QStringLiteral("path")});
    parser.addOption({QStringLiteral("attach-primary-gpu-uuid"),
                      QStringLiteral("Canonical GPU UUID for the primary external journal."),
                      QStringLiteral("uuid")});
    parser.addOption({QStringLiteral("attach-secondary-journal"),
                      QStringLiteral("Read-only GapMiner result journal for the secondary external GPU."),
                      QStringLiteral("path")});
    parser.addOption({QStringLiteral("attach-secondary-gpu-uuid"),
                      QStringLiteral("Canonical GPU UUID for the secondary external journal."),
                      QStringLiteral("uuid")});
    parser.addOption({QStringLiteral("minimum-merit-filter-primary"),
                      QStringLiteral("Raw append-only Minimum Merit Filter A/B gap-event JSONL for GPU 1."),
                      QStringLiteral("path")});
    parser.addOption({QStringLiteral("minimum-merit-filter-secondary"),
                      QStringLiteral("Raw append-only Minimum Merit Filter A/B gap-event JSONL for GPU 2."),
                      QStringLiteral("path")});
    parser.addOption({QStringLiteral("verifier-telemetry"), QStringLiteral("Exact CPU verifier heartbeat JSONL source."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("resource-telemetry"), QStringLiteral("Append-only CPU/GPU resource telemetry JSONL source."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("target-curve"), QStringLiteral("Authenticated historical required_merit_q48 target-curve JSON snapshot."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("gpu-controller-config"),
                      QStringLiteral("Optional read-only UUID-scoped GPU thermal-controller config; no controller is launched."),
                      QStringLiteral("path")});
    parser.addOption({QStringLiteral("device-control-sidecar-dir"), QStringLiteral("Create-only device-control request/response directory; controls remain disconnected when omitted."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("exact-receipt"), QStringLiteral("Verified immutable exact-gap receipt JSON (repeatable)."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("exact-receipt-dir"), QStringLiteral("Incrementally scanned create-only exact-gap receipt directory."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("exact-candidate-source"), QStringLiteral("Additional immutable candidate JSONL used to bind exact receipts (repeatable)."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("qa-collapse-device"),
                      QStringLiteral("QA-only stable device_id to render collapsed (repeatable)."),
                      QStringLiteral("device_id")});
    parser.addOption({QStringLiteral("qa-full-history"),
                      QStringLiteral("QA-only: render FULL HISTORY selected.")});
    parser.addOption({QStringLiteral("qa-zoom-steps"),
                      QStringLiteral("QA-only cursor-centered initial graph zoom steps."),
                      QStringLiteral("steps")});
    parser.addOption({QStringLiteral("qa-device-scroll-end"),
                      QStringLiteral("QA-only: render the resource-card strip at its scroll end.")});
    parser.addOption({QStringLiteral("screenshot"), QStringLiteral("Create-only 1280x768 PNG after the first RPC cycle."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("evidence"), QStringLiteral("Create-only JSON snapshot of exact RPC replies."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("qa-state-json"),
                      QStringLiteral("QA-only create-only JSON describing profile isolation state."),
                      QStringLiteral("path")});
    parser.addOption({QStringLiteral("exit-after-screenshot"), QStringLiteral("Exit after screenshot capture (smoke mode).")});
    parser.addOption({QStringLiteral("qa-riecoin-workspace"),
                      QStringLiteral("QA-only: render the isolated Riecoin workspace without constructing Observatory RPC/history/mining paths.")});
    parser.addOption({QStringLiteral("qa-gapcoin-graph"),
                      QStringLiteral("QA-only actual Golden graph painter; no RPC or mining. Width/height use HORIZON_GRAPH_QA_WIDTH/HEIGHT."),QStringLiteral("path")});
    parser.addOption({QStringLiteral("riecoin-vertical"),
                      QStringLiteral("Open the full Horizon shell on the Riecoin coin space with an isolated instance lock.")});
    parser.addOption({QStringLiteral("qa-capture-delay-ms"),
                      QStringLiteral("QA-only capture delay (250-10000 ms), independent of RPC readiness."),
                      QStringLiteral("milliseconds")});
    parser.addOption({QStringLiteral("qa-run-gpu-benchmark"),
                      QStringLiteral("QA-only: execute the packaged GPU benchmark through the Benchmark workspace."),
                      QStringLiteral("gpu_uuid")});
    parser.addOption({QStringLiteral("qa-benchmark-receipt-root"),
                      QStringLiteral("QA-only create-only benchmark receipt parent."),
                      QStringLiteral("path")});
    parser.process(application);

    const QString appDir = QCoreApplication::applicationDirPath();
    if(parser.isSet(QStringLiteral("qa-gapcoin-graph"))) {
        const int width=std::clamp(qEnvironmentVariableIntValue("HORIZON_GRAPH_QA_WIDTH"),800,4096);
        const int height=std::clamp(qEnvironmentVariableIntValue("HORIZON_GRAPH_QA_HEIGHT"),200,2160);
        const QString path=parser.value(QStringLiteral("qa-gapcoin-graph"));
        if(QFileInfo::exists(path))return 3;
        ObservatoryCanvas canvas(QString{},nullptr,true);canvas.setQaGraphState(false,0);
        return canvas.graphControlQaImage(QSize(width,height)).save(path,"PNG")?0:4;
    }
    if (parser.isSet(QStringLiteral("qa-riecoin-workspace"))) {
        RiecoinCudaWorkspace workspace(appDir);
        workspace.resize(1180, 700);
        workspace.show();
        if (!qEnvironmentVariableIsEmpty("HORIZON_RIECOIN_UI_QA_RECEIPT")) {
            QTimer::singleShot(30000, &workspace, [] {
                qCritical("RIECOIN_UI_QA_TIMEOUT");
                QCoreApplication::exit(11);
            });
        }
        return application.exec();
    }
    if (parser.isSet(QStringLiteral("qa-run-gpu-benchmark"))) {
        const QString uuid = parser.value(QStringLiteral("qa-run-gpu-benchmark")).trimmed();
        const QString receiptRoot = QFileInfo(parser.value(
            QStringLiteral("qa-benchmark-receipt-root"))).absoluteFilePath();
        if (uuid.isEmpty() || !parser.isSet(QStringLiteral("qa-benchmark-receipt-root")) ||
            !QDir().mkpath(receiptRoot)) {
            qCritical("QA benchmark requires a GPU UUID and writable receipt root.");
            return 6;
        }
        BenchmarkWorkspace workspace;
        workspace.setDevices({{uuid,
                               QStringLiteral("GPU"),
                               QStringLiteral("QA selected GPU"),
                               QStringLiteral("GPU-CRT M22 native pipeline"),
                               QLatin1String(LEGACY_GPU_BENCH_SHA256)}});
        LegacyBenchmarkRunner runner(
            {QDir(appDir).filePath(QStringLiteral("miner/cpu-crt-bench.exe")),
             QDir(appDir).filePath(QStringLiteral("miner/gpu-crt-bench.exe")),
             QDir(appDir).filePath(QStringLiteral("crt/crt-22m-512s-761-verified.txt")),
             receiptRoot,
             70,
             1500});
        runner.setCallbacks(
            [&workspace](const BenchmarkResult& result, const QString& receipt) {
                QString error;
                if (!workspace.completeFromBackend(result, error)) {
                    qCritical().noquote() << "HORIZON_QA_BENCHMARK REJECTED" << error;
                    QCoreApplication::exit(7);
                    return;
                }
                qInfo().noquote()
                    << "HORIZON_QA_BENCHMARK PASS"
                    << "receipt=" + receipt
                    << "prps=" + (result.prpsPerSecond
                        ? QString::number(*result.prpsPerSecond, 'g', 17)
                        : QStringLiteral("UNAVAILABLE"))
                    << "wall=" + QString::number(result.wallSeconds, 'g', 17);
                QCoreApplication::exit(0);
            },
            [&workspace](const QString& reason, const QString& receipt) {
                workspace.failFromBackend(reason);
                qCritical().noquote()
                    << "HORIZON_QA_BENCHMARK FAILED"
                    << "receipt=" + receipt << reason;
                QCoreApplication::exit(8);
            });
        workspace.setCallbacks(
            [&runner](const BenchmarkRequest& request, QString& error) {
                return runner.start(request, error);
            },
            [&runner] { runner.stop(); });
        QTimer::singleShot(0, &workspace, [&workspace] {
            QString error;
            if (!workspace.requestStart(error)) {
                qCritical().noquote() << "HORIZON_QA_BENCHMARK START_REJECTED" << error;
                QCoreApplication::exit(9);
            }
        });
        QTimer::singleShot(180000, &workspace, [&runner] {
            if (!runner.isRunning()) return;
            runner.stop();
            qCritical("HORIZON_QA_BENCHMARK HOST_TIMEOUT");
            QCoreApplication::exit(10);
        });
        return application.exec();
    }
    const bool riecoinVerticalRequested = parser.isSet(QStringLiteral("riecoin-vertical"));
    const bool legacyR4Requested = parser.isSet(QStringLiteral("legacy-r4")) ||
        legacyBinaryName || riecoinVerticalRequested;
    if (legacyR4Requested) {
        application.setApplicationName(QStringLiteral("GapMiner Horizon Community"));
        application.setApplicationDisplayName(QStringLiteral("GapMiner Horizon"));
        application.setApplicationVersion(QStringLiteral("1.1.0-gapcoin-0.16.3"));
        if (riecoinVerticalRequested)
            qputenv("HORIZON_RIECOIN_QA_SPACE", QByteArray("1"));
        QLockFile legacyLock(QDir(QDir::tempPath()).filePath(
            riecoinVerticalRequested
                ? QStringLiteral("gapminer-horizon-riecoin-vertical.lock")
                : QStringLiteral("gapminer-horizon.lock")));
        if (!legacyLock.tryLock(0)) {
            qCritical("Another GapMiner Horizon instance is already running.");
            return 2;
        }
        const QStringList attachNames{
            QStringLiteral("attach-primary-journal"),
            QStringLiteral("attach-primary-gpu-uuid"),
            QStringLiteral("attach-secondary-journal"),
            QStringLiteral("attach-secondary-gpu-uuid")};
        int attachCount = 0;
        for (const QString& name : attachNames) {
            if (parser.isSet(name)) ++attachCount;
        }
        const bool primaryPair=parser.isSet(attachNames.at(0))&&parser.isSet(attachNames.at(1));
        const bool secondaryPair=parser.isSet(attachNames.at(2))&&parser.isSet(attachNames.at(3));
        if (attachCount != 0 && !(primaryPair&&(attachCount==2||(attachCount==4&&secondaryPair)))) {
            qCritical("External GPU attach requires a primary journal/UUID pair and an optional complete secondary pair.");
            return 11;
        }
        QString attachPrimaryJournal;
        QString attachPrimaryGpuUuid;
        QString attachSecondaryJournal;
        QString attachSecondaryGpuUuid;
        if (primaryPair) {
            const QFileInfo primaryInfo(parser.value(attachNames.at(0)));
            const QFileInfo secondaryInfo(parser.value(attachNames.at(2)));
            attachPrimaryJournal = primaryInfo.canonicalFilePath();
            attachPrimaryGpuUuid = parser.value(attachNames.at(1));
            attachSecondaryJournal = secondaryInfo.canonicalFilePath();
            attachSecondaryGpuUuid = parser.value(attachNames.at(3));
            static const QRegularExpression canonicalGpuUuid(
                QStringLiteral("^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"));
            if (!primaryInfo.isFile() || attachPrimaryJournal.isEmpty() ||
                !canonicalGpuUuid.match(attachPrimaryGpuUuid).hasMatch() ||
                (secondaryPair&&(!secondaryInfo.isFile() || attachSecondaryJournal.isEmpty() ||
                attachPrimaryJournal.compare(attachSecondaryJournal,Qt::CaseInsensitive)==0 ||
                !canonicalGpuUuid.match(attachSecondaryGpuUuid).hasMatch() ||
                attachPrimaryGpuUuid.compare(attachSecondaryGpuUuid,Qt::CaseInsensitive)==0))) {
                qCritical("External GPU attach paths or UUIDs are invalid or duplicated.");
                return 12;
            }
        }
        HorizonSplashWindow splash;
        splash.setStage(QStringLiteral("Checking the Gapcoin Frontier identity…"), 18);
        splash.show();
        splash.raise();
        application.processEvents();
        splash.setStage(QStringLiteral("Opening the Horizon workspace and proof archive…"), 42);
        application.processEvents();
        LegacyR4Window legacyWindow(
            appDir,
            attachPrimaryJournal,
            attachPrimaryGpuUuid,
            attachSecondaryJournal,
            attachSecondaryGpuUuid);
        splash.setStage(QStringLiteral("Attaching CPU/GPU lanes and asynchronous telemetry…"), 78);
        application.processEvents();
        legacyWindow.show();
        legacyWindow.resize(1280, 768);
        if(parser.isSet(QStringLiteral("screenshot"))){
            const int qaWidth=qEnvironmentVariableIntValue("HORIZON_QA_VIEW_WIDTH");
            const int qaHeight=qEnvironmentVariableIntValue("HORIZON_QA_VIEW_HEIGHT");
            if(qaWidth>=1080&&qaWidth<=3840&&qaHeight>=680&&qaHeight<=2160)
                legacyWindow.resize(qaWidth,qaHeight);
            const QString qaMode=qEnvironmentVariable("HORIZON_QA_WINDOW_MODE");
            if(qaMode==QStringLiteral("maximized"))legacyWindow.showMaximized();
            else if(qaMode==QStringLiteral("fullscreen"))legacyWindow.showFullScreen();
            if(qEnvironmentVariableIntValue("HORIZON_QA_SCROLL_BOTTOM")==1)
                QTimer::singleShot(2000,&legacyWindow,[&legacyWindow]{
                    auto* scroll=legacyWindow.findChild<QScrollArea*>(QStringLiteral("gapcoinMiningScroll"));
                    if(scroll)scroll->verticalScrollBar()->setValue(scroll->verticalScrollBar()->maximum());
                });
        }
        splash.setStage(QStringLiteral("Horizon ready · live prime-gap observatory"), 100);
        application.processEvents();
        QTimer::singleShot(180, &splash, &QWidget::close);
        if (parser.isSet(QStringLiteral("screenshot")) ||
            parser.isSet(QStringLiteral("qa-state-json"))) {
            const QString capturePath = parser.isSet(QStringLiteral("screenshot"))
                ? QFileInfo(parser.value(QStringLiteral("screenshot"))).absoluteFilePath()
                : QString{};
            const QString statePath = parser.isSet(QStringLiteral("qa-state-json"))
                ? QFileInfo(parser.value(QStringLiteral("qa-state-json"))).absoluteFilePath()
                : QString{};
            bool delayOk = false;
            const int requestedDelay = parser.value(
                QStringLiteral("qa-capture-delay-ms")).toInt(&delayOk);
            const int captureDelayMs = delayOk
                ? std::clamp(requestedDelay, 250, 10000) : 900;
            const bool exitAfterCapture = parser.isSet(
                QStringLiteral("exit-after-screenshot"));
            QTimer::singleShot(captureDelayMs, &legacyWindow,
                [&legacyWindow, capturePath, statePath, exitAfterCapture] {
                    bool saved = true;
                    if (!capturePath.isEmpty()) {
                        const QFileInfo target(capturePath);
                        const bool admissible = target.absoluteDir().exists() &&
                                                !QFile::exists(capturePath);
                        saved = admissible && legacyWindow.grab().save(capturePath, "PNG");
                    }
                    if (!statePath.isEmpty()) {
                        const QFileInfo target(statePath);
                        saved = saved && target.absoluteDir().exists() &&
                            !QFile::exists(statePath) &&
                            legacyWindow.writeQaStateCreateOnly(statePath);
                    }
                    if (saved && qEnvironmentVariableIntValue("HORIZON_QA_ANIMATION_PAIR")==1 && !capturePath.isEmpty()) {
                        QTimer::singleShot(850, &legacyWindow, [&legacyWindow, capturePath, statePath, exitAfterCapture] {
                            const QString nextPath=capturePath+QStringLiteral(".next.png");
                            bool pairSaved=!QFile::exists(nextPath)&&legacyWindow.grab().save(nextPath,"PNG");
                            if(!statePath.isEmpty())pairSaved=pairSaved&&legacyWindow.writeQaStateCreateOnly(statePath+QStringLiteral(".next.json"));
                            if(exitAfterCapture)QApplication::exit(pairSaved ? 0 : 5);
                        });
                    } else if (exitAfterCapture) QApplication::exit(saved ? 0 : 5);
                });
        }
        return application.exec();
    }
    const QString cli = parser.isSet(QStringLiteral("cli"))
                            ? QFileInfo(parser.value(QStringLiteral("cli"))).absoluteFilePath()
                            : QDir(appDir).absoluteFilePath(QStringLiteral("gapcoin-cli.exe"));
    const QString dataDir = parser.isSet(QStringLiteral("datadir"))
                                ? QFileInfo(parser.value(QStringLiteral("datadir"))).absoluteFilePath()
                                : QString{};
    const QString runtime = parser.isSet(QStringLiteral("runtime-bin"))
                                ? QFileInfo(parser.value(QStringLiteral("runtime-bin"))).absoluteFilePath()
                                : QString{};
    const QString telemetry = parser.isSet(QStringLiteral("telemetry"))
                                  ? QFileInfo(parser.value(QStringLiteral("telemetry"))).absoluteFilePath()
                                  : QString{};
    const QString secondaryTelemetry = parser.isSet(QStringLiteral("telemetry-secondary"))
                                           ? QFileInfo(parser.value(QStringLiteral("telemetry-secondary"))).absoluteFilePath()
                                           : QString{};
    const QString minimumMeritFilterPrimary =
        parser.isSet(QStringLiteral("minimum-merit-filter-primary"))
            ? QFileInfo(parser.value(QStringLiteral("minimum-merit-filter-primary"))).absoluteFilePath()
            : QString{};
    const QString minimumMeritFilterSecondary =
        parser.isSet(QStringLiteral("minimum-merit-filter-secondary"))
            ? QFileInfo(parser.value(QStringLiteral("minimum-merit-filter-secondary"))).absoluteFilePath()
            : QString{};
    const QString verifierTelemetry = parser.isSet(QStringLiteral("verifier-telemetry"))
                                          ? QFileInfo(parser.value(QStringLiteral("verifier-telemetry"))).absoluteFilePath()
                                          : QString{};
    const QString resourceTelemetry = parser.isSet(QStringLiteral("resource-telemetry"))
                                          ? QFileInfo(parser.value(QStringLiteral("resource-telemetry"))).absoluteFilePath()
                                          : QString{};
    const QString targetCurve = parser.isSet(QStringLiteral("target-curve"))
                                    ? QFileInfo(parser.value(QStringLiteral("target-curve"))).absoluteFilePath()
                                    : QString{};
    const QString gpuControllerConfig = parser.isSet(QStringLiteral("gpu-controller-config"))
        ? QFileInfo(parser.value(QStringLiteral("gpu-controller-config"))).absoluteFilePath()
        : QString{};
    const QString deviceControlSidecarDir = parser.isSet(QStringLiteral("device-control-sidecar-dir"))
        ? QFileInfo(parser.value(QStringLiteral("device-control-sidecar-dir"))).absoluteFilePath()
        : QString{};
    QStringList exactReceipts;
    for (const QString& path : parser.values(QStringLiteral("exact-receipt"))) {
        exactReceipts.append(QFileInfo(path).absoluteFilePath());
    }
    const QString exactReceiptDir = parser.isSet(QStringLiteral("exact-receipt-dir"))
        ? QFileInfo(parser.value(QStringLiteral("exact-receipt-dir"))).absoluteFilePath()
        : QString{};
    QStringList exactCandidateSources;
    for (const QString& path : parser.values(QStringLiteral("exact-candidate-source"))) {
        exactCandidateSources.append(QFileInfo(path).absoluteFilePath());
    }
    const QString screenshot = parser.isSet(QStringLiteral("screenshot"))
                                   ? QFileInfo(parser.value(QStringLiteral("screenshot"))).absoluteFilePath()
                                   : QString{};
    const QString evidence = parser.isSet(QStringLiteral("evidence"))
                                 ? QFileInfo(parser.value(QStringLiteral("evidence"))).absoluteFilePath()
                                 : QString{};
    bool qaDelayOk = false;
    const int requestedQaDelay = parser.value(QStringLiteral("qa-capture-delay-ms")).toInt(&qaDelayOk);
    const int qaCaptureDelayMs = parser.isSet(QStringLiteral("qa-capture-delay-ms")) && qaDelayOk
        ? std::clamp(requestedQaDelay, 250, 10000)
        : 0;
    bool qaZoomOk = false;
    const int requestedQaZoom = parser.value(QStringLiteral("qa-zoom-steps")).toInt(&qaZoomOk);
    const int qaZoomSteps = parser.isSet(QStringLiteral("qa-zoom-steps")) && qaZoomOk
        ? std::clamp(requestedQaZoom, 0, 8) : 0;

    QLockFile instanceLock(QDir(QDir::tempPath()).filePath(
        QStringLiteral("gapcoin-frontier-observatory.lock")));
    if (!parser.isSet(QStringLiteral("exit-after-screenshot")) && !instanceLock.tryLock(0)) {
        qCritical("Another Gapcoin Frontier Observatory instance is already running.");
        return 2;
    }

    ObservatoryWindow window(cli,
                             dataDir,
                             runtime,
                             telemetry,
                             secondaryTelemetry,
                             minimumMeritFilterPrimary,
                             minimumMeritFilterSecondary,
                             verifierTelemetry,
                             resourceTelemetry,
                             exactCandidateSources,
                             targetCurve,
                             gpuControllerConfig,
                             deviceControlSidecarDir,
                             exactReceipts,
                             exactReceiptDir,
                             parser.values(QStringLiteral("qa-collapse-device")),
                             parser.isSet(QStringLiteral("qa-full-history")),
                             qaZoomSteps,
                             parser.isSet(QStringLiteral("qa-device-scroll-end")),
                             screenshot,
                             evidence,
                             parser.isSet(QStringLiteral("exit-after-screenshot")),
                             qaCaptureDelayMs);
    window.show();
    window.resize(1280, 768);
    return application.exec();
}
