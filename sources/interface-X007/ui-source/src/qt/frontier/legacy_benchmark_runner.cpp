#include "legacy_benchmark_runner.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRandomGenerator>
#include <QRegularExpression>
#include <QProcessEnvironment>
#include <QTimer>

#include <cmath>
#include <array>

namespace {

bool finitePositive(double value) { return std::isfinite(value) && value > 0.0; }
bool finiteNonNegative(double value) { return std::isfinite(value) && value >= 0.0; }

bool isRnsC3b(const BenchmarkRequest& request) {
    return request.device.contract == QLatin1String(BENCHMARK_CONTRACT_RNS_C3B);
}

std::optional<QString> tokenValue(const QByteArray& output, const char* key) {
    const QRegularExpression expression(
        QStringLiteral("(?:^|\\s)%1=([^\\s]+)")
            .arg(QString::fromLatin1(key)));
    const auto match = expression.match(QString::fromUtf8(output));
    return match.hasMatch() ? std::optional<QString>(match.captured(1)) : std::nullopt;
}

std::optional<double> keyValue(const QByteArray& output, const char* key) {
    const QRegularExpression expression(
        QStringLiteral("(?:^|\\s)%1=([-+]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][-+]?[0-9]+)?)")
            .arg(QString::fromLatin1(key)));
    const auto match = expression.match(QString::fromUtf8(output));
    if (!match.hasMatch()) return std::nullopt;
    bool ok = false;
    const double value = match.captured(1).toDouble(&ok);
    return ok && std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
}

std::optional<QJsonObject> taggedJson(const QByteArray& input) {
    QJsonParseError parseError{};
    const QJsonDocument direct = QJsonDocument::fromJson(input.trimmed(), &parseError);
    if (parseError.error == QJsonParseError::NoError && direct.isObject())
        return direct.object();

    // Accept only the two explicit machine-readable markers used by the
    // packaged benchmark binaries, never arbitrary console prose.
    const QList<QByteArray> lines = input.split('\n');
    for (const QByteArray& line : lines) {
        int marker = line.indexOf("GAPMINER_BENCH_JSON");
        if (marker < 0) marker = line.indexOf("GAPMINER_PIPELINE_JSON");
        if (marker < 0) continue;
        const int begin = line.indexOf('{', marker);
        const int end = line.lastIndexOf('}');
        if (begin < 0 || end <= begin) continue;
        const QJsonDocument tagged = QJsonDocument::fromJson(
            line.mid(begin, end - begin + 1), &parseError);
        if (parseError.error == QJsonParseError::NoError && tagged.isObject())
            return tagged.object();
    }
    return std::nullopt;
}

std::optional<double> jsonNumber(const QJsonObject& object, const char* key) {
    const QJsonValue value = object.value(QLatin1String(key));
    if (!value.isDouble()) return std::nullopt;
    const double result = value.toDouble();
    return std::isfinite(result) ? std::optional<double>(result) : std::nullopt;
}

std::optional<bool> jsonCorrectness(const QJsonObject& object) {
    const QJsonValue value = object.value(QStringLiteral("correctness"));
    if (value.isBool()) return value.toBool();
    if (value.isString()) {
        const QString text = value.toString().trimmed().toLower();
        if (text == QStringLiteral("pass") || text == QStringLiteral("passed") ||
            text == QStringLiteral("ok") || text == QStringLiteral("true")) return true;
        if (text == QStringLiteral("fail") || text == QStringLiteral("failed") ||
            text == QStringLiteral("false") || text == QStringLiteral("error")) return false;
    }
    if (value.isObject()) {
        const QJsonObject nested = value.toObject();
        for (const char* key : {"passed", "pass", "ok", "valid"}) {
            const QJsonValue nestedValue = nested.value(QLatin1String(key));
            if (nestedValue.isBool()) return nestedValue.toBool();
        }
        const QJsonValue status = nested.value(QStringLiteral("status"));
        if (status.isString()) {
            const QString text = status.toString().trimmed().toLower();
            if (text == QStringLiteral("pass") || text == QStringLiteral("passed") ||
                text == QStringLiteral("ok")) return true;
            if (text == QStringLiteral("fail") || text == QStringLiteral("failed")) return false;
        }
    }
    return std::nullopt;
}

QByteArray jsonBytes(const QJsonObject& object) {
    return QJsonDocument(object).toJson(QJsonDocument::Indented);
}

} // namespace

LegacyBenchmarkRunner::LegacyBenchmarkRunner(LegacyBenchmarkRunnerConfig config,
                                               QObject* parent)
    : QObject(parent), m_config(std::move(config)) {}

LegacyBenchmarkRunner::~LegacyBenchmarkRunner() {
    if (m_process) {
        m_process->kill();
        m_process->deleteLater();
        m_process = nullptr;
    }
}

void LegacyBenchmarkRunner::setCallbacks(CompletedCallback completed,
                                          FailedCallback failed) {
    m_completed = std::move(completed);
    m_failed = std::move(failed);
}

void LegacyBenchmarkRunner::setProgressCallback(ProgressCallback progress) {
    m_progress = std::move(progress);
}

bool LegacyBenchmarkRunner::isRunning() const noexcept {
    return m_process && m_process->state() != QProcess::NotRunning;
}

QString LegacyBenchmarkRunner::sha256Hex(const QByteArray& bytes) {
    return QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
}

QString LegacyBenchmarkRunner::sha256File(const QString& path, QString& error) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        error = QStringLiteral("cannot hash %1").arg(path);
        return {};
    }
    QCryptographicHash hash(QCryptographicHash::Sha256);
    while (!file.atEnd()) {
        const QByteArray chunk = file.read(1024 * 1024);
        if (chunk.isEmpty() && file.error() != QFile::NoError) {
            error = QStringLiteral("cannot read %1").arg(path);
            return {};
        }
        hash.addData(chunk);
    }
    return QString::fromLatin1(hash.result().toHex());
}

bool LegacyBenchmarkRunner::writeCreateOnly(const QString& path, const QByteArray& bytes,
                                            QString& error) const {
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly)) {
        error = QStringLiteral("refusing to overwrite receipt file %1").arg(path);
        return false;
    }
    if (file.write(bytes) != bytes.size()) {
        error = QStringLiteral("cannot write receipt file %1").arg(path);
        return false;
    }
    return true;
}

bool LegacyBenchmarkRunner::copyCreateOnly(const QString& source, const QString& destination,
                                           QByteArray& digest, QString& error) const {
    const QString hash = sha256File(source, error);
    if (hash.isEmpty()) return false;
    if (!QFile::copy(source, destination)) {
        error = QStringLiteral("refusing to overwrite received input %1").arg(destination);
        return false;
    }
    digest = hash.toUtf8();
    return true;
}

bool LegacyBenchmarkRunner::prepareReceipt(const BenchmarkRequest& request, QString& error) {
    const QFileInfo rootInfo(m_config.receiptRoot);
    if (!rootInfo.exists() || !rootInfo.isDir()) {
        error = QStringLiteral("receipt root does not exist");
        return false;
    }
    const QFileInfo cpuInfo(m_config.cpuExecutable);
    const QFileInfo gpuInfo(m_config.gpuExecutable);
    const bool c3b = isRnsC3b(request);
    const QFileInfo crtInfo(m_config.m22CrtFile);
    if (!c3b && (!crtInfo.exists() || !crtInfo.isFile())) {
        error = QStringLiteral("M22 CRT corpus is unavailable");
        return false;
    }
    if (c3b) {
        for (const QString& path : {m_config.rnsC3bExecutable, m_config.rnsC0Fixture,
                                    m_config.rnsC1Fixture, m_config.rnsC2Fixture}) {
            if (!QFileInfo(path).isFile()) {
                error = QStringLiteral("RNS C3b executable or fixture is unavailable");
                return false;
            }
        }
    } else if (request.device.kind == QStringLiteral("CPU")) {
        if (!cpuInfo.exists() || !cpuInfo.isFile()) { error = QStringLiteral("CPU benchmark executable is unavailable"); return false; }
    } else if (!gpuInfo.exists() || !gpuInfo.isFile()) {
        error = QStringLiteral("GPU benchmark executable is unavailable");
        return false;
    }
    const QString binary = c3b ? m_config.rnsC3bExecutable
        : (request.device.kind == QStringLiteral("CPU")
            ? m_config.cpuExecutable : m_config.gpuExecutable);
    const QString actualBinaryHash = sha256File(binary, error);
    if (actualBinaryHash.isEmpty()) return false;
    if (actualBinaryHash.compare(request.device.hash, Qt::CaseInsensitive) != 0) {
        error = QStringLiteral("benchmark binary hash does not match the selected resource contract");
        return false;
    }

    QDir root(m_config.receiptRoot);
    for (int attempt = 0; attempt != 16; ++attempt) {
        const QString name = QStringLiteral("benchmark-%1-%2")
            .arg(QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyyMMddTHHmmsszzz")))
            .arg(QRandomGenerator::global()->generate(), 8, 16, QLatin1Char('0'));
        const QString candidate = root.filePath(name);
        if (!root.mkdir(name)) continue;
        m_receiptDirectory = QFileInfo(candidate).absoluteFilePath();
        break;
    }
    if (m_receiptDirectory.isEmpty()) { error = QStringLiteral("cannot create unique receipt directory"); return false; }

    QJsonObject requestJson{{"schema", QStringLiteral("gapminer-benchmark-request-v2")},
                            {"bits", request.bits},
                            {"profile", BenchmarkWorkspace::profileLabel(request.profile)},
                            {"duration_seconds", request.durationSeconds},
                            {"warmup_seconds", request.warmupSeconds},
                            {"repetitions", request.repetitions},
                            {"device_id", request.device.id},
                            {"device_kind", request.device.kind},
                            {"device_name", request.device.name},
                            {"backend", request.device.backend},
                            {"contract", request.device.contract},
                            {"device_hash", request.device.hash}};
    if (!writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("request.json")),
                         QJsonDocument(requestJson).toJson(QJsonDocument::Indented), error)) return false;

    QByteArray binaryHash;
    if (!copyCreateOnly(binary, QDir(m_receiptDirectory).filePath(QFileInfo(binary).fileName()), binaryHash, error)) return false;
    QJsonObject manifest{{"schema", QStringLiteral("gapminer-benchmark-receipt-v2")},
                         {"binary_source", QFileInfo(binary).absoluteFilePath()},
                         {"binary_sha256", QString::fromUtf8(binaryHash)}};
    if (c3b) {
        const std::array<std::pair<QString, QString>, 3> fixtures{{
            {m_config.rnsC0Fixture, QStringLiteral("c0-fixture.bin")},
            {m_config.rnsC1Fixture, QStringLiteral("c1-fixture.bin")},
            {m_config.rnsC2Fixture, QStringLiteral("c2-fixture.bin")},
        }};
        QJsonObject fixtureHashes;
        for (const auto& fixture : fixtures) {
            QByteArray digest;
            if (!copyCreateOnly(fixture.first,
                                QDir(m_receiptDirectory).filePath(fixture.second),
                                digest, error)) return false;
            fixtureHashes.insert(fixture.second, QString::fromUtf8(digest));
        }
        manifest["fixtures_sha256"] = fixtureHashes;
    } else {
        QByteArray crtHash;
        if (!copyCreateOnly(m_config.m22CrtFile,
                            QDir(m_receiptDirectory).filePath(QFileInfo(m_config.m22CrtFile).fileName()),
                            crtHash, error)) return false;
        manifest["crt_source"] = QFileInfo(m_config.m22CrtFile).absoluteFilePath();
        manifest["crt_sha256"] = QString::fromUtf8(crtHash);
    }
    if (!writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("manifest.json")),
                         QJsonDocument(manifest).toJson(QJsonDocument::Indented), error)) return false;
    return true;
}

bool LegacyBenchmarkRunner::start(const BenchmarkRequest& request, QString& error) {
    if (isRunning()) { error = QStringLiteral("benchmark already running"); return false; }
    if (!BenchmarkWorkspace::validateRequest(request, error)) return false;
    if (m_config.maxDurationSeconds < 1 || request.durationSeconds > m_config.maxDurationSeconds) {
        error = QStringLiteral("benchmark duration exceeds configured bound");
        return false;
    }
    if (!prepareReceipt(request, error)) return false;
    m_request = request;
    m_stdout.clear();
    m_stderr.clear();
    m_stopping = false;
    m_timedOut = false;
    ++m_generation;
    const quint64 generation = m_generation;
    m_process = new QProcess(this);
    const bool c3b = isRnsC3b(request);
    const QString sourceExecutable = c3b ? m_config.rnsC3bExecutable
        : (request.device.kind == QStringLiteral("CPU")
            ? m_config.cpuExecutable : m_config.gpuExecutable);
    const QString executable = QDir(m_receiptDirectory).filePath(
        QFileInfo(sourceExecutable).fileName());
    const QString sealedExecutableHash = sha256File(executable, error);
    if (sealedExecutableHash.isEmpty() ||
        sealedExecutableHash.compare(request.device.hash, Qt::CaseInsensitive) != 0) {
        if (error.isEmpty()) error = QStringLiteral("sealed benchmark copy hash mismatch");
        return false;
    }
    QStringList arguments;
    if (c3b) {
        arguments << QStringLiteral("--c0-fixture")
                  << QDir(m_receiptDirectory).filePath(QStringLiteral("c0-fixture.bin"))
                  << QStringLiteral("--expected-c0-sha256")
                  << QStringLiteral("dd20509f87ad5fb05378c2d7b5ad375809dbe7853430c5c19eeab8ef72578140")
                  << QStringLiteral("--c1-fixture")
                  << QDir(m_receiptDirectory).filePath(QStringLiteral("c1-fixture.bin"))
                  << QStringLiteral("--expected-c1-sha256")
                  << QStringLiteral("ec697d4a9dbaeb9d32f54340badabf17f33a15f503c44ff16cf965b8f81b1063")
                  << QStringLiteral("--c2-fixture")
                  << QDir(m_receiptDirectory).filePath(QStringLiteral("c2-fixture.bin"))
                  << QStringLiteral("--expected-c2-sha256")
                  << QStringLiteral("e0232cd9ae88bc08b385e3bbab61b3d6d4f91056545003a48acb2c72f11f7a12")
                  << QStringLiteral("--expected-uuid") << request.device.id
                  << QStringLiteral("--order") << QStringLiteral("ABBA")
                  << QStringLiteral("--target-ms")
                  << QString::number(request.durationSeconds * 1000);
    } else if (request.device.kind == QStringLiteral("CPU")) {
        arguments << QStringLiteral("--shift") << QStringLiteral("512")
                  << QStringLiteral("--crt") << QFileInfo(QDir(m_receiptDirectory).filePath(QFileInfo(m_config.m22CrtFile).fileName())).absoluteFilePath()
                  << QStringLiteral("--seconds") << QString::number(request.durationSeconds)
                  << QStringLiteral("--crt-sieve") << QStringLiteral("combined")
                  << QStringLiteral("--crt-queue-policy") << QStringLiteral("blocking");
    } else {
        const QString jsonPath = QFileInfo(QDir(m_receiptDirectory).filePath(QStringLiteral("gpu-benchmark.json"))).absoluteFilePath();
        arguments << QStringLiteral("--mode") << QStringLiteral("gpu-crt")
                  << QStringLiteral("--device") << QStringLiteral("0")
                  << QStringLiteral("--shift") << QStringLiteral("512")
                  << QStringLiteral("--crt-file")
                  << QFileInfo(QDir(m_receiptDirectory).filePath(
                         QFileInfo(m_config.m22CrtFile).fileName())).absoluteFilePath()
                  << QStringLiteral("--target-merit") << QStringLiteral("22")
                  << QStringLiteral("--warmup") << QString::number(request.warmupSeconds)
                  << QStringLiteral("--seconds") << QString::number(request.durationSeconds)
                  << QStringLiteral("--repeats") << QString::number(request.repetitions)
                  << QStringLiteral("--verify") << QStringLiteral("64")
                  << QStringLiteral("--json") << jsonPath;
    }
    if (request.device.kind == QStringLiteral("GPU")) {
        QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
        if (c3b) {
            for (const QString& key : environment.keys()) {
                if (key.startsWith(QStringLiteral("GAPMINER_"), Qt::CaseInsensitive) ||
                    key.compare(QStringLiteral("HTTP_PROXY"), Qt::CaseInsensitive) == 0 ||
                    key.compare(QStringLiteral("HTTPS_PROXY"), Qt::CaseInsensitive) == 0 ||
                    key.compare(QStringLiteral("ALL_PROXY"), Qt::CaseInsensitive) == 0 ||
                    key.compare(QStringLiteral("NO_PROXY"), Qt::CaseInsensitive) == 0) {
                    environment.remove(key);
                }
            }
        }
        environment.insert(QStringLiteral("CUDA_DEVICE_ORDER"), QStringLiteral("PCI_BUS_ID"));
        environment.insert(QStringLiteral("CUDA_VISIBLE_DEVICES"), request.device.id);
        m_process->setProcessEnvironment(environment);
    }
    m_process->setWorkingDirectory(m_receiptDirectory);
    connect(m_process, &QProcess::readyReadStandardOutput, this, [this] { m_stdout += m_process->readAllStandardOutput(); });
    connect(m_process, &QProcess::readyReadStandardError, this, [this] { m_stderr += m_process->readAllStandardError(); });
    connect(m_process, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
            [this](int code, QProcess::ExitStatus status) { finishProcess(code, status); });
    m_startedMs = QDateTime::currentMSecsSinceEpoch();
    m_process->start(executable, arguments);
    if (!m_process->waitForStarted(1000)) {
        error = QStringLiteral("cannot start benchmark: %1").arg(m_process->errorString());
        fail(error);
        return false;
    }
    if (m_progress) {
        BenchmarkProgress progress;
        progress.phase = c3b ? QStringLiteral("C3B WARMUP + CALIBRATION")
                             : QStringLiteral("NATIVE BENCHMARK");
        progress.arm = c3b ? QStringLiteral("SERIAL ↔ PARALLEL") : QStringLiteral("NATIVE");
        progress.legs = c3b ? 4 : request.repetitions;
        progress.targetMs = qint64(request.durationSeconds) * 1000;
        progress.exactState = QStringLiteral("PENDING");
        m_progress(progress);
    }
    m_progressTimer = new QTimer(this);
    m_progressTimer->setInterval(250);
    connect(m_progressTimer, &QTimer::timeout, this, [this, c3b] {
        if (!m_progress || !isRunning()) return;
        BenchmarkProgress progress;
        progress.phase = c3b ? QStringLiteral("C3B FULL-THROTTLE")
                             : QStringLiteral("NATIVE BENCHMARK");
        progress.arm = c3b ? QStringLiteral("SERIAL ↔ PARALLEL") : QStringLiteral("NATIVE");
        progress.legs = c3b ? 4 : m_request.repetitions;
        progress.elapsedMs = QDateTime::currentMSecsSinceEpoch() - m_startedMs;
        progress.targetMs = qint64(m_request.durationSeconds) * 1000;
        progress.exactState = QStringLiteral("PENDING");
        m_progress(progress);
    });
    m_progressTimer->start();
    const int measuredSeconds = c3b ? request.durationSeconds
        : (request.device.kind == QStringLiteral("GPU")
        ? request.durationSeconds * request.repetitions + request.warmupSeconds
        : request.durationSeconds);
    const int timeout = c3b ? 60000 : measuredSeconds * 1000 + 60000;
    QTimer::singleShot(timeout, this, [this, generation] {
        if (generation != m_generation || !isRunning()) return;
        m_timedOut = true;
        m_process->terminate();
        QTimer::singleShot(m_config.stopGraceMilliseconds, this, [this, generation] {
            if (generation == m_generation && isRunning()) m_process->kill();
        });
    });
    return true;
}

void LegacyBenchmarkRunner::stop() {
    if (!isRunning() || m_stopping) return;
    m_stopping = true;
    m_process->terminate();
    const quint64 generation = m_generation;
    QTimer::singleShot(m_config.stopGraceMilliseconds, this, [this, generation] {
        if (generation == m_generation && isRunning()) m_process->kill();
    });
}

void LegacyBenchmarkRunner::fail(const QString& reason) {
    QString writeError;
    writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("stdout.txt")), m_stdout, writeError);
    writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("stderr.txt")), m_stderr, writeError);
    writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("error.txt")), reason.toUtf8(), writeError);
    if (m_progress) {
        BenchmarkProgress progress;
        progress.phase = QStringLiteral("FAILED");
        progress.elapsedMs = std::max<qint64>(0, QDateTime::currentMSecsSinceEpoch() - m_startedMs);
        progress.targetMs = qint64(m_request.durationSeconds) * 1000;
        progress.exactState = QStringLiteral("FAIL");
        m_progress(progress);
    }
    if (m_failed) m_failed(reason, m_receiptDirectory);
}

void LegacyBenchmarkRunner::finishProcess(int exitCode, QProcess::ExitStatus status) {
    if (!m_process) return;
    if (m_progressTimer) {
        m_progressTimer->stop();
        m_progressTimer->deleteLater();
        m_progressTimer = nullptr;
    }
    m_stdout += m_process->readAllStandardOutput();
    m_stderr += m_process->readAllStandardError();
    const QByteArray combined = m_stdout + QByteArrayLiteral("\n") + m_stderr;
    QString writeError;
    writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("stdout.txt")), m_stdout, writeError);
    writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("stderr.txt")), m_stderr, writeError);
    if (m_stopping) { fail(QStringLiteral("benchmark stopped by user")); }
    else if (m_timedOut) { fail(QStringLiteral("benchmark timed out")); }
    else if (status != QProcess::NormalExit || exitCode != 0) {
        fail(QStringLiteral("benchmark exited with code %1").arg(exitCode));
    } else {
        QString error;
        std::optional<BenchmarkResult> result;
        if (isRnsC3b(m_request)) {
            const double wall = (QDateTime::currentMSecsSinceEpoch() - m_startedMs) / 1000.0;
            result = parseRnsC3bSummary(m_request, combined, wall, error);
        } else if (m_request.device.kind == QStringLiteral("CPU")) {
            result = parseCpuSummary(m_request, combined, error);
        } else {
            QByteArray gpuJson;
            QFile json(QDir(m_receiptDirectory).filePath(QStringLiteral("gpu-benchmark.json")));
            if (json.open(QIODevice::ReadOnly)) gpuJson = json.readAll();
            if (gpuJson.isEmpty()) gpuJson = combined;
            const double wall = (QDateTime::currentMSecsSinceEpoch() - m_startedMs) / 1000.0;
            result = parseGpuBenchmarkJson(m_request, gpuJson, wall, error);
        }
        if (!result) fail(error);
        else {
            result->observedUtc = QDateTime::currentDateTimeUtc();
            result->receiptId = sha256Hex(combined + result->observedUtc.toString(Qt::ISODateWithMs).toUtf8());
            QString resultError;
            QJsonObject resultJson{{"receipt_id", result->receiptId},
                                   {"observed_utc", result->observedUtc.toUTC().toString(Qt::ISODateWithMs)},
                                   {"bits", result->request.bits},
                                   {"profile", BenchmarkWorkspace::profileLabel(result->request.profile)},
                                   {"duration_seconds", result->request.durationSeconds},
                                   {"warmup_seconds", result->request.warmupSeconds},
                                   {"repetitions", result->request.repetitions},
                                   {"device_id", result->request.device.id},
                                   {"device_kind", result->request.device.kind},
                                   {"device_name", result->request.device.name},
                                   {"backend", result->request.device.backend},
                                   {"contract", result->request.device.contract},
                                   {"hash", result->request.device.hash},
                                   {"wall_seconds", result->wallSeconds}};
            if (result->prpsPerSecond) resultJson["prps_per_second"] = *result->prpsPerSecond;
            if (result->operationsPerSecond) resultJson["operations_per_second"] = *result->operationsPerSecond;
            if (!result->operationsUnit.isEmpty()) resultJson["operations_unit"] = result->operationsUnit;
            if (result->baselineNsPerOperation) resultJson["baseline_ns_per_operation"] = *result->baselineNsPerOperation;
            if (result->candidateNsPerOperation) resultJson["candidate_ns_per_operation"] = *result->candidateNsPerOperation;
            if (result->speedupRatio) resultJson["speedup_ratio"] = *result->speedupRatio;
            if (result->correctness) resultJson["correctness"] = *result->correctness;
            if (result->pairsPerSecond) resultJson["pairs_per_second"] = *result->pairsPerSecond;
            const QJsonObject receipt{{"schema", QStringLiteral("gapminer-benchmark-receipt-v1")},
                                      {"result", resultJson}};
            if (!writeCreateOnly(QDir(m_receiptDirectory).filePath(QStringLiteral("result.json")),
                                 jsonBytes(receipt), resultError)) {
                fail(resultError);
            } else if (m_completed) m_completed(*result, m_receiptDirectory);
        }
    }
    m_process->deleteLater();
    m_process = nullptr;
}

std::optional<BenchmarkResult> LegacyBenchmarkRunner::parseCpuSummary(
    const BenchmarkRequest& request, const QByteArray& output, QString& error) {
    if (request.device.kind != QStringLiteral("CPU") || request.bits != 768 ||
        request.profile != BenchmarkProfile::PrpPrimitive || request.warmupSeconds != 0 ||
        request.repetitions != 1) {
        error = QStringLiteral("CPU parser requires the 768-bit primitive M22 request with warmup=0/repetitions=1"); return std::nullopt;
    }
    const auto prps = keyValue(output, "physical_fermat_tests_s");
    const auto pairs = keyValue(output, "valid_gap_intervals_s");
    const auto seconds = keyValue(output, "seconds");
    if (!prps || !finiteNonNegative(*prps)) { error = QStringLiteral("CPU summary missing physical_fermat_tests_s"); return std::nullopt; }
    if (!pairs || !finiteNonNegative(*pairs)) { error = QStringLiteral("CPU summary missing valid_gap_intervals_s"); return std::nullopt; }
    if (!seconds || !finitePositive(*seconds)) { error = QStringLiteral("CPU summary missing seconds"); return std::nullopt; }
    BenchmarkResult result;
    result.request = request;
    result.prpsPerSecond = *prps;
    result.wallSeconds = *seconds;
    // valid_gap_intervals_s is retained in the raw transcript for audit only.
    // It is not a complete p->q measurement and must never be relabelled as
    // complete pairs/s by Horizon.
    Q_UNUSED(pairs);
    return result;
}

std::optional<BenchmarkResult> LegacyBenchmarkRunner::parseGpuBenchmarkJson(
    const BenchmarkRequest& request, const QByteArray& input, double measuredWallSeconds,
    QString& error) {
    if (request.device.kind != QStringLiteral("GPU") || request.bits != 768 ||
        request.profile != BenchmarkProfile::PrpPrimitive) {
        error = QStringLiteral("GPU parser requires the 768-bit GPU-CRT M22/shift-512 primitive request"); return std::nullopt;
    }
    const auto object = taggedJson(input);
    if (!object) { error = QStringLiteral("GPU benchmark JSON is missing or invalid"); return std::nullopt; }
    if (object->value(QStringLiteral("schema")).toString() !=
            QStringLiteral("gapminer-gpu-pipeline-v3") ||
        object->value(QStringLiteral("benchmark_level")).toString() !=
            QStringLiteral("native_pipeline") ||
        object->value(QStringLiteral("mode")).toString() != QStringLiteral("gpu-crt")) {
        error = QStringLiteral("GPU JSON does not describe the native GPU-CRT pipeline");
        return std::nullopt;
    }
    const QJsonObject summary = object->value(QStringLiteral("summary")).toObject();
    const QJsonObject device = object->value(QStringLiteral("device")).toObject();
    const QJsonObject work = object->value(QStringLiteral("work")).toObject();
    const auto mean = jsonNumber(summary, "mean_real_fermat_tests_per_second");
    const auto correctness = jsonCorrectness(*object);
    if (!mean || !finiteNonNegative(*mean)) { error = QStringLiteral("GPU JSON missing mean_real_fermat_tests_per_second"); return std::nullopt; }
    if (!correctness || !*correctness) { error = QStringLiteral("GPU benchmark correctness is not PASS"); return std::nullopt; }
    if (device.value(QStringLiteral("uuid")).toString().compare(
            request.device.id, Qt::CaseInsensitive) != 0 ||
        work.value(QStringLiteral("shift")).toInt(-1) != 512 ||
        work.value(QStringLiteral("bigint_bits")).toInt(-1) != 768) {
        error = QStringLiteral("GPU JSON device or M22/shift-512 work identity mismatch");
        return std::nullopt;
    }
    const double wall = measuredWallSeconds;
    if (!finitePositive(wall)) { error = QStringLiteral("GPU benchmark wall time is unavailable"); return std::nullopt; }
    BenchmarkResult result;
    result.request = request;
    result.prpsPerSecond = *mean;
    result.wallSeconds = wall;
    result.correctness = true;
    return result;
}

std::optional<BenchmarkResult> LegacyBenchmarkRunner::parseRnsC3bSummary(
    const BenchmarkRequest& request, const QByteArray& output,
    double measuredWallSeconds, QString& error) {
    if (!isRnsC3b(request) || request.device.kind != QLatin1String("GPU") ||
        request.bits != 768 || request.profile != BenchmarkProfile::MicroArithmetic) {
        error = QStringLiteral("C3b parser requires the exact 768-bit RNS micro-arithmetic contract");
        return std::nullopt;
    }
    const QList<QByteArray> lines = output.split('\n');
    QByteArray summary;
    for (const QByteArray& line : lines) {
        if (!line.trimmed().startsWith("E03D_RNS_CUDA_C3B ")) continue;
        if (!summary.isEmpty()) {
            error = QStringLiteral("C3b emitted more than one terminal summary");
            return std::nullopt;
        }
        summary = line.trimmed();
    }
    if (summary.isEmpty()) { error = QStringLiteral("C3b terminal summary is missing"); return std::nullopt; }
    const auto status = tokenValue(summary, "status");
    const auto uuid = tokenValue(summary, "device_uuid");
    const auto sameWork = keyValue(summary, "same_work");
    const auto exactClaim = keyValue(summary, "exact_claim");
    const auto microClaim = keyValue(summary, "micro_arithmetic_claim");
    const auto prpClaim = keyValue(summary, "prp_claim");
    const auto e2eClaim = keyValue(summary, "miner_e2e_claim");
    const auto promotion = keyValue(summary, "promotion");
    const auto serialNs = keyValue(summary, "serial_ns_per_target_mont");
    const auto parallelNs = keyValue(summary, "parallel_ns_per_target_mont");
    const auto ratio = keyValue(summary, "serial_over_parallel_ratio");
    const auto generated = keyValue(summary, "generated_per_leg");
    const auto terminal = keyValue(summary, "terminal_per_leg");
    const auto checks = keyValue(summary, "terminal_checks_per_leg");
    const auto padding = keyValue(summary, "host_padding_nonzero");
    const auto traceWrites = keyValue(summary, "trace_writes");
    const auto fingerprintWrites = keyValue(summary, "fingerprint_writes");
    if (!status || *status != QLatin1String("EXACT_PASS_HOT8_SHOOTOUT") ||
        !uuid || uuid->compare(request.device.id, Qt::CaseInsensitive) != 0 ||
        !sameWork || *sameWork != 1.0 || !exactClaim || *exactClaim != 1.0 ||
        !microClaim || *microClaim != 1.0 || !prpClaim || *prpClaim != 0.0 ||
        !e2eClaim || *e2eClaim != 0.0 || !promotion || *promotion != 0.0 ||
        !serialNs || !finitePositive(*serialNs) ||
        !parallelNs || !finitePositive(*parallelNs) ||
        !ratio || !finitePositive(*ratio) ||
        !generated || !terminal || *generated <= 0.0 || *generated != *terminal ||
        !checks || *checks != 808.0 || !padding || *padding != 0.0 ||
        !traceWrites || *traceWrites != 0.0 ||
        !fingerprintWrites || *fingerprintWrites != 0.0 ||
        !finitePositive(measuredWallSeconds)) {
        error = QStringLiteral("C3b exactness, identity, conservation, or scope contract failed");
        return std::nullopt;
    }
    const double recomputedRatio = *serialNs / *parallelNs;
    if (std::abs(recomputedRatio - *ratio) > std::max(1.0e-6, *ratio * 1.0e-5)) {
        error = QStringLiteral("C3b speedup ratio does not match raw timings");
        return std::nullopt;
    }
    BenchmarkResult result;
    result.request = request;
    result.operationsPerSecond = 1.0e9 / *parallelNs;
    result.operationsUnit = QStringLiteral("target Montgomery/s");
    result.baselineNsPerOperation = *serialNs;
    result.candidateNsPerOperation = *parallelNs;
    result.speedupRatio = *ratio;
    result.wallSeconds = measuredWallSeconds;
    result.correctness = true;
    return result;
}
