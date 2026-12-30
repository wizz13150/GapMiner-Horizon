#pragma once
#include <QCryptographicHash>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QProcessEnvironment>
#include <QRegularExpression>
#include <QString>
#include <QVector>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <optional>
#include <utility>

// The CRT files of the crt folder and its subfolders, and the engine that goes
// with each of them. Tab 02 chooses one file; its shift follows. The choice is
// published in GAPMINER_SHIM_CRT, _SHIFT and _SEARCH_MERIT, which every start
// path and the header already read.
namespace CrtLibrary {
struct Entry {
    QString path;        // absolute path
    QString name;        // file name
    int merit{};         // 0 when neither the folder nor the name says it
    int shift{};
    int primes{};
    int size{};
    int candidates{};
    double primorialBits{};
};

// The network accepts shifts 14 to 1024.
inline constexpr int MinimumShift = 14;
inline constexpr int MaximumShift = 1024;
// The accelerated engine computes one file only: shift 512, 73 primes.
inline constexpr auto FastCrtSha256 =
    "edb8beb6cc6b347b6a62820858482915623a5cce6d55a2bb7024c38aeba0574e";

inline double primorialBits(int primes)
{
    double bits = 0.0;
    int found = 0;
    for (int n = 2; found < primes; ++n) {
        bool prime = true;
        for (int d = 2; d * d <= n; ++d)
            if (n % d == 0) { prime = false; break; }
        if (prime) { bits += std::log2(double(n)); ++found; }
    }
    return bits;
}

inline int numberIn(const QString& text, const QString& pattern)
{
    const QRegularExpression expression(pattern, QRegularExpression::CaseInsensitiveOption);
    const auto match = expression.match(text);
    if (!match.hasMatch()) return 0;
    return (match.captured(1).isEmpty() ? match.captured(2) : match.captured(1)).toInt();
}

inline std::optional<Entry> read(const QString& path, const QString& root = {})
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly) || file.size() > 1024 * 1024) return std::nullopt;
    const QString head = QString::fromLatin1(file.read(4096));
    Entry entry;
    entry.path = QFileInfo(path).absoluteFilePath();
    entry.name = QFileInfo(path).fileName();
    entry.primes = numberIn(head, QStringLiteral("n_primes:\\s*(\\d{1,4})\\b"));
    entry.size = numberIn(head, QStringLiteral("(?:^|\\n)size:\\s*(\\d{1,7})\\b"));
    entry.candidates = numberIn(head, QStringLiteral("n_candidates:\\s*(\\d{1,7})\\b"));
    if (entry.primes < 1 || entry.primes > 400 || entry.size < 2 || entry.candidates < 1 ||
        entry.candidates > entry.size || !head.contains(QStringLiteral("offset:")))
        return std::nullopt;
    entry.primorialBits = primorialBits(entry.primes);
    entry.shift = numberIn(entry.name,
        QStringLiteral("(?:^|[-_])(?:s0*(\\d{1,5})|0*(\\d{1,5})s)(?=[-_.])"));
    if (!entry.shift) entry.shift = int(std::ceil(entry.primorialBits));
    if (entry.shift < MinimumShift || entry.shift > MaximumShift ||
        double(entry.shift) < entry.primorialBits)
        return std::nullopt;
    // The nearest folder that names a merit wins, then the file name.
    const QDir base(root.isEmpty() ? QFileInfo(path).absolutePath() : root);
    const auto folders = QFileInfo(base.relativeFilePath(entry.path)).path().split(QLatin1Char('/'));
    for (auto folder = folders.crbegin(); folder != folders.crend() && !entry.merit; ++folder)
        entry.merit = numberIn(*folder, QStringLiteral("(?:^|[-_ ])m(\\d{1,3})(?=$|[-_ ])"));
    if (!entry.merit) entry.merit = numberIn(entry.name,
        QStringLiteral("(?:^|[-_])(?:m0*(\\d{1,3})|0*(\\d{1,3})m)(?=[-_.])"));
    return entry;
}

inline QString folder(const QString& applicationDirectory)
{
    return QDir(applicationDirectory).filePath(QStringLiteral("crt"));
}

inline QVector<Entry> scan(const QString& applicationDirectory)
{
    QVector<Entry> entries;
    const QString root = folder(applicationDirectory);
    QDirIterator files(root, {QStringLiteral("*.txt")}, QDir::Files, QDirIterator::Subdirectories);
    while (files.hasNext())
        if (const auto entry = read(files.next(), root)) entries.append(*entry);
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.merit != b.merit) return a.merit < b.merit;
        if (a.shift != b.shift) return a.shift < b.shift;
        if (a.candidates != b.candidates) return a.candidates < b.candidates;
        return a.path < b.path;
    });
    return entries;
}

inline bool accelerated(const QString& path)
{
    QFile file(path);
    return file.open(QIODevice::ReadOnly) && file.size() < 1024 * 1024 &&
        QString::fromLatin1(QCryptographicHash::hash(file.readAll(), QCryptographicHash::Sha256).toHex())
            == QLatin1String(FastCrtSha256);
}

inline QString chosenPath() { return qEnvironmentVariable("GAPMINER_SHIM_CRT").trimmed(); }

// The header shows this file: the one being mined, or the choice while stopped.
inline void show()
{
    const auto entry = read(chosenPath());
    if (!entry) return;
    qputenv("GAPMINER_SHOWN_SHIFT", QByteArray::number(entry->shift));
    qputenv("GAPMINER_SHOWN_MERIT", entry->merit ? QByteArray::number(entry->merit) : QByteArray());
    qputenv("GAPMINER_SHOWN_CRT", QFileInfo(entry->name).completeBaseName().toUtf8());
}

inline bool valid(const QString& path) { return read(path).has_value(); }

inline void choose(const Entry& entry, int searchMerit)
{
    qputenv("GAPMINER_SHIM_CRT", QDir::toNativeSeparators(entry.path).toLocal8Bit());
    qputenv("GAPMINER_SHIM_SHIFT", QByteArray::number(entry.shift));
    qputenv("GAPMINER_SHIM_SEARCH_MERIT", QByteArray::number(searchMerit));
}

// One cascade engine per number size: 256 bits of block hash plus the shift.
inline int engineBits(int shift)
{
    for (const int bits : {288, 320, 384, 512, 768, 1024, 1280})
        if (256 + shift <= bits) return bits;
    return 1280;
}

// The cascade: after a light sieve every row of a batch is scored and only the
// most promising 20 % go to the deep sieve and the primality tests. About 45 %
// of the gaps are kept for a fifth of the work. On unless the user turns it off.
inline bool cascadeWanted()
{
    return qEnvironmentVariable("GAPMINER_CASCADE", QStringLiteral("1")) != QLatin1String("0");
}

inline void setCascade(bool on) { qputenv("GAPMINER_CASCADE", on ? "1" : "0"); }

// The cascade engine (X091, 1 Oct 2026: rows are ranked after the deep sieve,
// which kept 45.7 % of the known gaps with 20 % of the rows) is qualified for the
// shift 512 file.
inline bool cascadeReady(const QString& path) { return accelerated(path); }

inline bool cascadeActive() { return cascadeWanted() && cascadeReady(chosenPath()); }

inline QString engineDirectory(const QString& applicationDirectory)
{
    const QDir application(applicationDirectory);
    const auto entry = read(chosenPath());
    if (!entry) return application.filePath(QStringLiteral("miner"));
    if (accelerated(entry->path))
        return application.filePath(cascadeWanted() ? QStringLiteral("miner-cascade/x091")
                                                    : QStringLiteral("miner"));
    return application.filePath(QStringLiteral("miner-cascade/%1").arg(engineBits(entry->shift)));
}

// Measured on the RTX 3090, 29 Dec 2026: 50 000 primes at shift 32, 200 000 at
// 64, 1 million at 128 and 256, 50 million at 1024; between, geometric.
inline qulonglong sievePrimes(int shift)
{
    const double points[][2]{{32, 5e4}, {64, 2e5}, {128, 1e6}, {256, 1e6}, {1024, 5e7}};
    if (shift <= 32) return 50000;
    for (int i = 1; i < 5; ++i)
        if (shift <= points[i][0]) {
            const double t = std::log2(shift / points[i - 1][0]) / std::log2(points[i][0] / points[i - 1][0]);
            return qulonglong(points[i - 1][1] * std::pow(points[i][1] / points[i - 1][1], t));
        }
    return 50000000;
}

// Rows of one GPU batch: never more than the shift leaves above the primorial.
inline int rowsFor(const Entry& entry)
{
    const double freeBits = double(entry.shift) - entry.primorialBits;
    if (freeBits >= std::log2(24576.0)) return 24576;
    int rows = 16384;
    while (rows > 1 && std::log2(double(rows)) > freeBits) rows /= 2;
    return rows;
}

inline QString batchRows(const QString& launcherRows)
{
    const QString path = chosenPath();
    if (accelerated(path)) return launcherRows.isEmpty() ? QStringLiteral("512") : launcherRows;
    const auto entry = read(path);
    return QString::number(entry ? rowsFor(*entry) : 256);
}

// The interface routes the sieve depth and the number of contexts to the engine
// itself, from the HORIZON_* variables. The cascade needs its own values there:
// a 500 000 prime sieve (50 million would eat all the time the cascade saves).
// Call this before the interface reads those variables.
inline void prepareCascadeRouting(QProcessEnvironment& environment)
{
    if (!cascadeActive()) return;
    const QString card = environment.value(QStringLiteral("HORIZON_CRT_SIEVE_PRIMES_GPU_UUID"));
    environment.insert(QStringLiteral("HORIZON_CRT_SIEVE_PRIMES"), QStringLiteral("500000"));
    environment.insert(QStringLiteral("HORIZON_CRT_INFLIGHT_CONTEXTS"), QStringLiteral("4"));
    environment.insert(QStringLiteral("HORIZON_CRT_INFLIGHT_CONTEXTS_GPU_UUID"), card);
}

// Launch settings of the cascade engine, as it ran on 1 Oct 2026: the launcher's
// environment of the shift 512 engine, plus these.
inline void applyCascadeSettings(QProcessEnvironment& environment)
{
    const std::initializer_list<std::pair<const char*, const char*>> cascade{
        {"GAPMINER_MITHRIL_INFORMED_PERCENT", "20"}, {"GAPMINER_X088_DEEP_FIRST", "1"}, {"GAPMINER_X088_RANK_ORDERED", "1"}, {"GAPMINER_MITHRIL_SELECTION_STRIDE", "1"},
        {"GAPMINER_MITHRIL_SELECTED_DEEP_SIEVE", "1"}, {"GAPMINER_MITHRIL_FACTOR_LATTICE", "1"},
        {"GAPMINER_MITHRIL_FULL_DOMAIN_SIEVE", "0"}, {"GAPMINER_MITHRIL_AUDIT_EPOCH_GROUP", "16"},
        {"GAPMINER_MITHRIL_OBSERVE_EVERY", "0"}, {"GAPMINER_MITHRIL_HOST_FREE_PREFIX", "1"},
        {"GAPMINER_MITHRIL_OPPORTUNISTIC_GRID", "1"}, {"GAPMINER_MITHRIL_FUSION_WAIT_US", "16000"},
        {"GAPMINER_MITHRIL_FUSED_GRID", "0"}, {"GAPMINER_MITHRIL_PAIRED_PREFIX", "1"},
        {"GAPMINER_MITHRIL_MINIMAL_WITNESS_OWNERS", "8"}, {"GAPMINER_MITHRIL_FUSION_JOBS", "8"},
        {"GAPMINER_MITHRIL_EXACT_ENDPOINT_CACHE", "1"}, {"GAPMINER_ENDPOINT_PREDICATE", "canonical"},
        {"GAPMINER_CRT_SIEVE_DEFAULT_PRIMES", "500000"},
        {"GAPMINER_CRT_SPARSE_DENSE_WAVE_WIDTH_AUTO", "0"}, {"GAPMINER_CRT_INCREMENTAL_REBIND", "1"},
        {"GAPMINER_GPU_CRT_FRONTIER_CANDIDATES", "0"}, {"GAPMINER_GPU_CRT_NONCE_LANES", "2"},
        {"GAPMINER_ASTRA_STARTUP_FAST", "1"}};
    for (const auto& [name, value] : cascade)
        environment.insert(QLatin1String(name), QLatin1String(value));
}

// The cascade settings of September 2026: sieve to 50 million, then stop each
// interval at its first prime instead of testing every number.
inline void applyEngineSettings(QProcessEnvironment& environment, const QString& rows)
{
    if (accelerated(chosenPath())) {
        if (cascadeActive()) applyCascadeSettings(environment);
        return;
    }
    for (const QString& key : environment.keys())
        if (key.startsWith(QLatin1String("GAPMINER_CRT_")) ||
            key.startsWith(QLatin1String("GAPMINER_GPU_CRT_")) ||
            key.startsWith(QLatin1String("GAPMINER_X03")) ||
            key.startsWith(QLatin1String("HORIZON_CRT_")))
            environment.remove(key);
    const std::initializer_list<std::pair<const char*, const char*>> settings{
        {"SPARSE_RANK_QUEUE", "1"}, {"SPARSE_MACRO_SIEVE_CACHE", "1"},
        {"SPARSE_BINARY_EXPONENT", "1"}, {"SPARSE_W5_DIRECT_SOURCE", "1"},
        {"SPARSE_TPI4", "0"}, {"SPARSE_DENSE_TPI4", "1"},
        {"SPARSE_DENSE_ACTIVE_COMPACT", "1"}, {"SPARSE_DENSE_QUEUE", "0"},
        {"SPARSE_DENSE_WAVE_WIDTH", "8"}, {"SPARSE_DENSE_TAIL_WAVE_WIDTH", "8"},
        {"SPARSE_QUEUE_BLOCKS_PER_SM", "8"}, {"SPARSE_QUEUE_THREADS", "64"},
        {"ASTRA_GECC_G1", "0"}};
    for (const auto& [name, value] : settings)
        environment.insert(QStringLiteral("GAPMINER_CRT_") + QLatin1String(name), QLatin1String(value));
    environment.insert(QStringLiteral("GAPMINER_CRT_BATCH_ROWS"), rows);
    environment.insert(QStringLiteral("GAPMINER_CRT_BATCH_ROWS_FORCE"), rows);
    // Sieve depth follows the size of the numbers: a deep sieve only pays when
    // each primality test is expensive.
    const auto entry = read(chosenPath());
    environment.insert(QStringLiteral("GAPMINER_CRT_SIEVE_DEFAULT_PRIMES"),
                       QString::number(entry ? sievePrimes(entry->shift) : 1000000));
    environment.insert(QStringLiteral("GAPMINER_GPU_CRT_STABLE_TIP_EPOCH"), QStringLiteral("1"));
}
} // namespace CrtLibrary
