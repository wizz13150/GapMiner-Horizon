#include "diamond_runtime.h"
#include "proof_state.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QProcessEnvironment>
#include <QStandardPaths>
#include <QTimer>

#include <algorithm>
#include <cmath>

namespace {

QString FileSha256(const QString& path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    QCryptographicHash hash(QCryptographicHash::Sha256);
    if (!hash.addData(&file)) return {};
    return QString::fromLatin1(hash.result().toHex().toUpper());
}

bool WriteJsonCreateOnly(const QString& path, const QJsonObject& object,
                         QString& error)
{
    QFile output(path);
    if (!output.open(QIODevice::WriteOnly | QIODevice::NewOnly)) {
        error = QStringLiteral("Cannot create %1: %2").arg(path, output.errorString());
        return false;
    }
    const QByteArray bytes = QJsonDocument(object).toJson(QJsonDocument::Indented);
    if (output.write(bytes) != bytes.size() || !output.flush()) {
        error = QStringLiteral("Cannot commit %1").arg(path);
        return false;
    }
    return true;
}

QString AbsoluteChild(const QString& root, const QString& relative)
{
    return QFileInfo(QDir(root).filePath(relative)).absoluteFilePath();
}

qint64 JsonInteger(const QJsonValue& value, qint64 fallback = 0)
{
    if (value.isDouble()) return static_cast<qint64>(value.toDouble());
    if (value.isString()) {
        bool ok = false;
        const qint64 parsed = value.toString().toLongLong(&ok);
        if (ok) return parsed;
    }
    return fallback;
}

} // namespace

DiamondRuntimeController::DiamondRuntimeController(QObject* parent)
    : QObject(parent)
{
    m_process.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_process, &QProcess::readyReadStandardOutput, this,
            [this] { consumeOutput(); });
    connect(&m_process, &QProcess::started, this, [this] {
#ifdef Q_OS_WIN
        QString jobError;
        if (!bindProcessToLifetimeJob(jobError)) {
            if (onStatus) onStatus(jobError);
            m_process.kill();
            return;
        }
#endif
        if (onStatus) onStatus(QStringLiteral("DIAMOND PROCESS STARTED"));
    });
    connect(&m_process, &QProcess::errorOccurred, this,
            [this](QProcess::ProcessError error) {
        if (m_stopping || error == QProcess::UnknownError) return;
        if (onStatus) {
            onStatus(QStringLiteral("DIAMOND PROCESS ERROR: %1")
                         .arg(m_process.errorString()));
        }
    });
    connect(&m_process,
            qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
            [this](int exitCode, QProcess::ExitStatus status) {
        handleBandFinished(exitCode, status);
    });
}

DiamondRuntimeController::~DiamondRuntimeController()
{
    stop(true);
}

bool DiamondRuntimeController::verifyAndResolvePayload(
    const DiamondRuntimeRequest& request, QVector<Profile>& profiles,
    QString& error) const
{
    const QString diamondRoot = AbsoluteChild(request.applicationDirectory,
                                               QStringLiteral("diamond"));
    const QString manifestPath = AbsoluteChild(
        diamondRoot, QStringLiteral("runtime-manifest.json"));
    QFile manifestFile(manifestPath);
    if (!manifestFile.open(QIODevice::ReadOnly)) {
        error = QStringLiteral("Diamond payload manifest is absent: %1")
                    .arg(manifestPath);
        return false;
    }
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(
        manifestFile.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        error = QStringLiteral("Diamond payload manifest is invalid JSON");
        return false;
    }
    const QJsonObject manifest = document.object();
    if (manifest.value(QStringLiteral("schema")).toString() !=
        QLatin1String("diamond-native-payload-v1")) {
        error = QStringLiteral("Diamond payload manifest schema mismatch");
        return false;
    }
    for (const QJsonValue& value : manifest.value(QStringLiteral("files")).toArray()) {
        const QJsonObject entry = value.toObject();
        const QString relative = entry.value(QStringLiteral("path")).toString();
        const QString expected = entry.value(QStringLiteral("sha256")).toString();
        if (relative.isEmpty() || relative.contains(QStringLiteral("..")) ||
            expected.size() != 64) {
            error = QStringLiteral("Diamond payload manifest contains an unsafe file entry");
            return false;
        }
        const QString absolute = AbsoluteChild(diamondRoot, relative);
        const QString actual = FileSha256(absolute);
        if (actual.compare(expected, Qt::CaseInsensitive) != 0) {
            error = QStringLiteral("Diamond payload integrity failure: %1")
                        .arg(relative);
            return false;
        }
    }
    for (const QJsonValue& value : manifest.value(QStringLiteral("profiles")).toArray()) {
        const QJsonObject profile = value.toObject();
        if (profile.value(QStringLiteral("shift")).toInt() != request.shift ||
            profile.value(QStringLiteral("merit")).toInt() != request.targetMerit) {
            continue;
        }
        const QString relative = profile.value(QStringLiteral("geometry")).toString();
        if (relative.isEmpty() || relative.contains(QStringLiteral(".."))) continue;
        Profile resolved;
        resolved.id = profile.value(QStringLiteral("id")).toString();
        resolved.path = AbsoluteChild(diamondRoot, relative);
        resolved.initialRow = JsonInteger(profile.value(QStringLiteral("initial_row")));
        resolved.capacity = JsonInteger(profile.value(QStringLiteral("capacity")));
        QFile geometryFile(resolved.path);
        if (geometryFile.open(QIODevice::ReadOnly)) {
            QJsonParseError geometryError;
            const QJsonDocument geometryDocument = QJsonDocument::fromJson(
                geometryFile.readAll(), &geometryError);
            if (geometryError.error == QJsonParseError::NoError &&
                geometryDocument.isObject()) {
                resolved.lambda = geometryDocument.object()
                    .value(QStringLiteral("lambda")).toDouble(-1.0);
            }
        }
        if (resolved.id.isEmpty()) resolved.id = QFileInfo(relative).dir().dirName();
        if (!QFileInfo::exists(resolved.path) || resolved.initialRow < 0 ||
            resolved.capacity <= resolved.initialRow ||
            !std::isfinite(resolved.lambda) || resolved.lambda < 0.0) {
            continue;
        }
        profiles.append(resolved);
    }
    if (request.partitionCount < 1 || request.partitionIndex < 0 ||
        request.partitionIndex >= request.partitionCount) {
        error = QStringLiteral("Diamond GPU partition contract is invalid");
        return false;
    }
    if (request.partitionCount > 1 && !profiles.isEmpty()) {
        QVector<Profile> assigned;
        for (int index = 0; index < profiles.size(); ++index) {
            if (index % request.partitionCount == request.partitionIndex) {
                assigned.append(profiles.at(index));
            }
        }
        profiles = std::move(assigned);
    }
    if (profiles.isEmpty()) {
        error = QStringLiteral(
            "Diamond RC1 has no qualified CRST profile for shift %1 / m%2. "
            "The controls expose the target space, but execution fails closed until a profile is qualified.")
                    .arg(request.shift)
                    .arg(request.targetMerit);
        return false;
    }
    const QStringList required{
        QStringLiteral("runtime/diamond-ui-sidecar.exe"),
        QStringLiteral("runtime/diamond-segment-runner.exe"),
        QStringLiteral("runtime/diamond-proof-builder.exe"),
        QStringLiteral("runtime/diamond-proof-verifier.exe"),
        QStringLiteral("bin/diamond-crst-band-engine.exe"),
        QStringLiteral("bin/gapminer-cuda-r333.dll"),
        QStringLiteral("bin/pari-gp.exe")};
    for (const QString& relative : required) {
        if (!QFileInfo::exists(AbsoluteChild(diamondRoot, relative))) {
            error = QStringLiteral("Diamond payload is incomplete: %1").arg(relative);
            return false;
        }
    }
    return true;
}

bool DiamondRuntimeController::writeLaunchConfig(
    const DiamondRuntimeRequest& request, const QString& profilePath,
    qint64 initialRow, QString& configPath, QString& error)
{
    const QString diamondRoot = AbsoluteChild(request.applicationDirectory,
                                               QStringLiteral("diamond"));
    const QString userRoot = QDir(QStandardPaths::writableLocation(
        QStandardPaths::AppLocalDataLocation)).filePath(QStringLiteral("diamond"));
    const QString uuidTag = request.gpuUuid.right(8).toUpper();
    const QString runId = QStringLiteral("DIAMOND-%1-%2-P%3OF%4")
        .arg(QDateTime::currentDateTimeUtc().toString(
                 QStringLiteral("yyyyMMddTHHmmsszzzZ")),
             uuidTag)
        .arg(request.partitionIndex + 1)
        .arg(request.partitionCount);
    m_runDirectory = QDir(userRoot).filePath(QStringLiteral("runs/%1").arg(runId));
    if (!QDir().mkpath(m_runDirectory) ||
        !QDir().mkpath(QDir(userRoot).filePath(QStringLiteral("state")))) {
        error = QStringLiteral("Cannot create Diamond user-state directories");
        return false;
    }
    m_telemetryPath = QDir(m_runDirectory).filePath(
        QStringLiteral("diamond.telemetry.jsonl"));
    configPath = QDir(m_runDirectory).filePath(QStringLiteral("launch-config.json"));
    const QString resultPath = QDir(m_runDirectory).filePath(
        QStringLiteral("segment-result.json"));
    const QString rawPath = QDir(m_runDirectory).filePath(
        QStringLiteral("segment-raw.json"));
    m_rawResultPath = rawPath;
    const QString receipts = QDir(m_runDirectory).filePath(
        QStringLiteral("exact-receipts"));
    const QString horizonReceipts = QDir(m_runDirectory).filePath(
        QStringLiteral("horizon-exact-receipts"));
    const QString partitionState = QDir(userRoot).filePath(
        QStringLiteral("state/p%1-of-%2")
            .arg(request.partitionIndex + 1)
            .arg(request.partitionCount));
    if (!QDir().mkpath(partitionState)) {
        error = QStringLiteral("Cannot create Diamond partition state directory");
        return false;
    }
    const QString cursor = QDir(partitionState).filePath(
        QStringLiteral("cursor.json"));
    const qint64 segment = QDateTime::currentMSecsSinceEpoch();

    QJsonArray command;
    const auto arg = [&command](const QString& value) { command.append(value); };
    arg(AbsoluteChild(diamondRoot, QStringLiteral("runtime/diamond-segment-runner.exe")));
    arg(QStringLiteral("--engine"));
    arg(AbsoluteChild(diamondRoot, QStringLiteral("bin/diamond-crst-band-engine.exe")));
    arg(QStringLiteral("--cuda-dll"));
    arg(AbsoluteChild(diamondRoot, QStringLiteral("bin/gapminer-cuda-r333.dll")));
    arg(QStringLiteral("--geometry")); arg(profilePath);
    arg(QStringLiteral("--state")); arg(cursor);
    arg(QStringLiteral("--output")); arg(resultPath);
    arg(QStringLiteral("--raw-output")); arg(rawPath);
    arg(QStringLiteral("--receipts-dir")); arg(receipts);
    arg(QStringLiteral("--proof-builder"));
    arg(AbsoluteChild(diamondRoot, QStringLiteral("runtime/diamond-proof-builder.exe")));
    arg(QStringLiteral("--proof-verifier"));
    arg(AbsoluteChild(diamondRoot, QStringLiteral("runtime/diamond-proof-verifier.exe")));
    arg(QStringLiteral("--pari"));
    arg(AbsoluteChild(diamondRoot, QStringLiteral("bin/pari-gp.exe")));
    arg(QStringLiteral("--shift")); arg(QString::number(request.shift));
    arg(QStringLiteral("--target-merit")); arg(QString::number(request.targetMerit));
    arg(QStringLiteral("--gpu-uuid")); arg(request.gpuUuid);
    arg(QStringLiteral("--segment")); arg(QString::number(segment));
    arg(QStringLiteral("--max-rows")); arg(QString::number(request.maxRows));
    arg(QStringLiteral("--batch-rows")); arg(QString::number(request.batchRows));
    arg(QStringLiteral("--proof-workers")); arg(QString::number(request.proofWorkers));
    arg(QStringLiteral("--initial-row")); arg(QString::number(initialRow));

    QJsonObject fields;
    fields.insert(QStringLiteral("candidate_list"), QStringLiteral("qualifying_probable_pairs"));
    fields.insert(QStringLiteral("candidate_alias"), QStringLiteral("qualifying_probable_pair"));
    fields.insert(QStringLiteral("conservation"), QStringLiteral("conservation"));
    fields.insert(QStringLiteral("candidate_count"), QStringLiteral("qualifying_pairs"));
    fields.insert(QStringLiteral("complete"), QStringLiteral("complete"));
    fields.insert(QStringLiteral("segment"), QStringLiteral("segment_ordinal"));
    fields.insert(QStringLiteral("gpu_uuid"), QStringLiteral("gpu_uuid"));
    fields.insert(QStringLiteral("provenance"), QStringLiteral("provenance"));
    fields.insert(QStringLiteral("precommit_sha256"), QStringLiteral("precommit_sha256"));
    fields.insert(QStringLiteral("candidate_id"), QStringLiteral("candidate_id"));
    fields.insert(QStringLiteral("candidate_ordinal"), QStringLiteral("candidate_ordinal"));
    fields.insert(QStringLiteral("start"), QStringLiteral("start"));
    fields.insert(QStringLiteral("end"), QStringLiteral("end"));
    fields.insert(QStringLiteral("gap"), QStringLiteral("gap"));
    fields.insert(QStringLiteral("merit"), QStringLiteral("merit"));
    fields.insert(QStringLiteral("hash_index"), QStringLiteral("hash_index"));
    fields.insert(QStringLiteral("hazard_index"), QStringLiteral("hazard_index"));
    fields.insert(QStringLiteral("hash_hex_be"), QStringLiteral("hash_hex_be"));
    fields.insert(QStringLiteral("row"), QStringLiteral("row"));
    fields.insert(QStringLiteral("start_offset"), QStringLiteral("start_offset_from_row"));
    fields.insert(QStringLiteral("end_offset"), QStringLiteral("end_offset_from_row"));
    fields.insert(QStringLiteral("merit_q48"), QStringLiteral("merit_q48"));

    QJsonObject parser;
    parser.insert(QStringLiteral("type"), QStringLiteral("result-file"));
    parser.insert(QStringLiteral("version"), 1);
    parser.insert(QStringLiteral("result_schema"), QStringLiteral("diamond-direct-segment-v1"));
    parser.insert(QStringLiteral("candidate_id_prefix"), QStringLiteral("diamond-crst-v1"));
    parser.insert(QStringLiteral("publication_policy"), QStringLiteral("hold_until_r283"));
    parser.insert(QStringLiteral("required_root"),
                  QJsonObject{{QStringLiteral("coverage"),
                               QStringLiteral("crst_direct_complete_finite_segment")}});
    parser.insert(QStringLiteral("allowed_root"),
                  QJsonObject{{QStringLiteral("status"),
                               QJsonArray{QStringLiteral("target_candidates_found"),
                                          QStringLiteral("segment_complete_no_target")}}});
    parser.insert(QStringLiteral("required_provenance"),
                  QJsonObject{{QStringLiteral("producer"),
                               QStringLiteral("diamond-direct-segment-runner-v1")}});
    parser.insert(QStringLiteral("fields"), fields);

    QJsonObject paths;
    paths.insert(QStringLiteral("telemetry"), m_telemetryPath);
    paths.insert(QStringLiteral("stdout"), QDir(m_runDirectory).filePath(
                     QStringLiteral("engine.stdout.log")));
    paths.insert(QStringLiteral("stderr"), QDir(m_runDirectory).filePath(
                     QStringLiteral("engine.stderr.log")));
    paths.insert(QStringLiteral("index_db"), QDir(m_runDirectory).filePath(
                     QStringLiteral("diamond.index.sqlite3")));
    paths.insert(QStringLiteral("r283_receipts"), receipts);
    paths.insert(QStringLiteral("r283_index"), QDir(m_runDirectory).filePath(
                     QStringLiteral("exact-index")));
    paths.insert(QStringLiteral("horizon_exact_receipts"), horizonReceipts);

    QJsonObject root;
    root.insert(QStringLiteral("schema"), QStringLiteral("diamond-ui-launch-config-v1"));
    root.insert(QStringLiteral("operation_mode"), QStringLiteral("OFFLINE"));
    root.insert(QStringLiteral("run_id"), runId);
    root.insert(QStringLiteral("source"), QStringLiteral("live"));
    root.insert(QStringLiteral("parser"), parser);
    root.insert(QStringLiteral("domain"),
                QJsonObject{{QStringLiteral("id"),
                             QStringLiteral("DIAMOND-CRST-DIRECT-OFFLINE")},
                            {QStringLiteral("segment"), static_cast<double>(segment)},
                            {QStringLiteral("number_bits"), request.shift + 256},
                            {QStringLiteral("compute_shift"), request.shift}});
    root.insert(QStringLiteral("gpu"),
                QJsonObject{{QStringLiteral("uuid"), request.gpuUuid},
                            {QStringLiteral("name"), QStringLiteral("NVIDIA CUDA GPU")}});
    root.insert(QStringLiteral("cwd"), diamondRoot);
    root.insert(QStringLiteral("command"), command);
    root.insert(QStringLiteral("paths"), paths);
    return WriteJsonCreateOnly(configPath, root, error);
}

bool DiamondRuntimeController::start(const DiamondRuntimeRequest& request,
                                     QString& error)
{
    if (running()) {
        error = QStringLiteral("Diamond is already running");
        return false;
    }
    if (!request.gpuUuid.startsWith(QStringLiteral("GPU-"), Qt::CaseInsensitive)) {
        error = QStringLiteral("Diamond requires a physical NVIDIA GPU UUID");
        return false;
    }
    if (request.shift < 25 || request.shift > 1024 || request.targetMerit < 1 ||
        request.targetMerit > 1000 || request.maxRows < 0 || request.batchRows < 1 ||
        request.proofWorkers < 1) {
        error = QStringLiteral("Diamond launch parameters are outside the finite RC1 contract");
        return false;
    }
    QVector<Profile> profiles;
    if (!verifyAndResolvePayload(request, profiles, error)) return false;
    m_applicationDirectory = request.applicationDirectory;
    m_request = request;
    m_profiles = std::move(profiles);
    m_sessionRunId = QStringLiteral("DIAMOND-SESSION-%1-%2")
        .arg(QDateTime::currentDateTimeUtc().toString(
                 QStringLiteral("yyyyMMddTHHmmsszzzZ")),
             request.gpuUuid.right(8).toUpper());
    m_profileIndex = 0;
    m_bandOrdinal = 0;
    m_rowsBeforeBand = 0;
    m_candidatesBeforeBand = 0;
    m_exactTotal = 0;
    m_exactBeforeBand = 0;
    m_exactCandidateIds.clear();
    m_bandRowsCurrent = 0;
    m_bandCandidatesCurrent = 0;
    m_runStartedMs = QDateTime::currentMSecsSinceEpoch();
    m_stopRequested = false;
    m_stopping = false;
    m_active = true;
    if (!launchBand(error)) {
        m_active = false;
        releaseStoppedResources();
        return false;
    }
    return true;
}

bool DiamondRuntimeController::launchBand(QString& error)
{
    if (!m_active || m_stopRequested || m_profileIndex < 0 ||
        m_profileIndex >= m_profiles.size()) {
        error = QStringLiteral("Diamond has no schedulable geometry");
        return false;
    }
    if (m_process.state() != QProcess::NotRunning) {
        error = QStringLiteral("Diamond backend is still running");
        return false;
    }
    const Profile& profile = m_profiles.at(m_profileIndex);
    m_profilePath = profile.path;
    m_initialRow = profile.initialRow;
    m_profileCursor = profile.initialRow;
    ++m_bandOrdinal;
    m_bandRowsCurrent = 0;
    m_bandCandidatesCurrent = 0;
    m_exactBeforeBand = m_exactTotal;
    DiamondRuntimeRequest effective = m_request;
    if (effective.maxRows == 0) effective.maxRows = profile.capacity;
    const qint64 availableRows = std::max<qint64>(
        0, profile.capacity - profile.initialRow);
    m_bandPlannedRows = static_cast<quint64>(std::min<qint64>(
        availableRows, std::max<qint64>(0, effective.maxRows)));
    QString configPath;
    if (!writeLaunchConfig(effective, profile.path, profile.initialRow,
                           configPath, error)) return false;
    m_controllerLog.setFileName(QDir(m_runDirectory).filePath(
        QStringLiteral("horizon-controller.log")));
    if (!m_controllerLog.open(QIODevice::WriteOnly | QIODevice::NewOnly | QIODevice::Text)) {
        error = QStringLiteral("Cannot create the Diamond controller log");
        return false;
    }
    m_reader = std::make_unique<FrontierTelemetryReader>(m_telemetryPath, this);
    m_reader->onSnapshot = [this](const FrontierTelemetrySnapshot& snapshot) {
        FrontierTelemetrySnapshot aggregate = snapshot;
        // A continuous ON session may rotate across several physical geometry
        // bands.  The filesystem receipt for each band keeps its own immutable
        // run id, but Current Run in Horizon must retain the logical session id
        // or all earlier exact points disappear on every rotation.
        aggregate.runId = m_sessionRunId;
        // Diamond owns an explicit one-CUDA-batch delta rate.  Do not replace
        // it with FrontierTelemetryReader's legacy two-second counter window
        // and never fall back to the cumulative end-of-run average.
        if (snapshot.rateRowsPerSecond &&
            std::isfinite(*snapshot.rateRowsPerSecond) &&
            *snapshot.rateRowsPerSecond >= 0.0) {
            aggregate.e2eWindowPositionsPerSecond = snapshot.rateRowsPerSecond;
            aggregate.e2ePositionsPerSecond = snapshot.rateRowsPerSecond;
        } else {
            aggregate.e2eWindowPositionsPerSecond.reset();
            aggregate.e2ePositionsPerSecond.reset();
        }
        bool rowsOk = false;
        // Compact live heartbeats expose the monotonic cursor as rowsTotal.
        // rowsCompleted is intentionally NOT EMITTED until segment sealing;
        // reading it here froze every live Diamond row/capacity counter at 0.
        const quint64 bandRows = snapshot.rowsTotal.toULongLong(&rowsOk);
        if (rowsOk) m_bandRowsCurrent = std::max(m_bandRowsCurrent, bandRows);
        bool candidatesOk = false;
        const quint64 bandCandidates = snapshot.cumulativeGapCandidates.toULongLong(
            &candidatesOk);
        if (candidatesOk) {
            m_bandCandidatesCurrent = std::max(m_bandCandidatesCurrent,
                                               bandCandidates);
            aggregate.cumulativeGapCandidates = QString::number(
                m_candidatesBeforeBand + m_bandCandidatesCurrent);
        }
        bool startOk = false;
        const qint64 observedStart = snapshot.domainStart.toLongLong(&startOk);
        if (startOk) m_profileCursor = std::max(m_profileCursor, observedStart);
        const qint64 consumed = static_cast<qint64>(m_bandRowsCurrent);
        const qint64 remaining = std::max<qint64>(
            0, m_profiles.at(m_profileIndex).capacity - m_profileCursor - consumed);
        aggregate.raw.insert(QStringLiteral("diamond_continuous"), m_request.continuous);
        aggregate.raw.insert(QStringLiteral("diamond_band_ordinal"),
                             static_cast<double>(m_bandOrdinal));
        aggregate.raw.insert(QStringLiteral("diamond_profile_id"),
                             m_profiles.at(m_profileIndex).id);
        aggregate.raw.insert(QStringLiteral("diamond_geometry_capacity"),
                             static_cast<double>(m_profiles.at(m_profileIndex).capacity));
        aggregate.raw.insert(QStringLiteral("diamond_geometry_remaining"),
                             static_cast<double>(remaining));
        aggregate.raw.insert(QStringLiteral("diamond_cumulative_rows"),
                             static_cast<double>(m_rowsBeforeBand + m_bandRowsCurrent));
        aggregate.raw.insert(QStringLiteral("diamond_band_rows"),
                             static_cast<double>(m_bandRowsCurrent));
        aggregate.raw.insert(QStringLiteral("diamond_band_candidates"),
                             static_cast<double>(m_bandCandidatesCurrent));
        const quint64 bandExact = m_exactTotal >= m_exactBeforeBand
            ? m_exactTotal - m_exactBeforeBand : 0;
        aggregate.raw.insert(QStringLiteral("diamond_band_exact"),
                             static_cast<double>(bandExact));
        aggregate.raw.insert(QStringLiteral("diamond_geometry_lambda"),
                             m_profiles.at(m_profileIndex).lambda);
        const double modelQm = std::exp(-m_profiles.at(m_profileIndex).lambda);
        const double expectedExact = modelQm *
            static_cast<double>(m_bandPlannedRows);
        const double expectedRadius = 1.96 * std::sqrt(expectedExact);
        aggregate.raw.insert(QStringLiteral("diamond_model_qm"), modelQm);
        aggregate.raw.insert(QStringLiteral("diamond_band_planned_rows"),
                             static_cast<double>(m_bandPlannedRows));
        aggregate.raw.insert(QStringLiteral("diamond_expected_exact_mean"),
                             expectedExact);
        aggregate.raw.insert(QStringLiteral("diamond_expected_exact_low95"),
                             std::max(0.0, expectedExact - expectedRadius));
        aggregate.raw.insert(QStringLiteral("diamond_expected_exact_high95"),
                             expectedExact + expectedRadius);
        aggregate.raw.insert(QStringLiteral("diamond_qm_band_live"),
                             m_bandRowsCurrent > 0
                                 ? static_cast<double>(bandExact) /
                                       static_cast<double>(m_bandRowsCurrent)
                                 : 0.0);
        const quint64 cumulativeRows = m_rowsBeforeBand + m_bandRowsCurrent;
        aggregate.raw.insert(QStringLiteral("diamond_qm_cumulative"),
                             cumulativeRows > 0
                                 ? static_cast<double>(m_exactTotal) /
                                       static_cast<double>(cumulativeRows)
                                 : 0.0);
        aggregate.raw.insert(QStringLiteral("diamond_bands_closed"),
                             static_cast<double>(m_bandOrdinal > 0
                                 ? m_bandOrdinal - 1 : 0));
        aggregate.raw.insert(QStringLiteral("diamond_elapsed_seconds"),
                             std::max<qint64>(0,
                                 QDateTime::currentMSecsSinceEpoch() - m_runStartedMs) /
                                 1000.0);
        aggregate.raw.insert(QStringLiteral("diamond_exact_total"),
                             static_cast<double>(m_exactTotal));
        aggregate.raw.insert(QStringLiteral("diamond_target_merit"),
                             m_request.targetMerit);
        aggregate.engineId = QStringLiteral("diamond-crst-native");
        aggregate.engineVersion = QStringLiteral("Diamond-RC1");
        aggregate.engineProfile = QStringLiteral("DIAMOND CRST · SHIFT %1 · M%2 · FULL BAND")
            .arg(m_request.shift).arg(m_request.targetMerit);
        aggregate.engineShift = QString::number(m_request.shift);
        aggregate.numberBits = m_request.shift + 256;
        aggregate.computeShift = m_request.shift;
        if (onSnapshot) onSnapshot(aggregate);
    };
    m_reader->onGapEvent = [this](const FrontierGapEvent& event) {
        FrontierGapEvent sessionEvent = event;
        sessionEvent.runId = m_sessionRunId;
        // One interval is emitted first as probable, then as an exact proof
        // upgrade. Count it at the exact boundary only.
        if (FrontierProofStateRank(event.proofState.toStdString()) ==
                FrontierProofRank::Exact &&
            !event.candidateId.isEmpty()) {
            m_exactCandidateIds.insert(event.candidateId);
            m_exactTotal = static_cast<quint64>(m_exactCandidateIds.size());
        }
        if (onGapEvent) onGapEvent(sessionEvent);
    };
    m_reader->start();
#ifdef Q_OS_WIN
    if (!createLifetimeJob(error)) {
        releaseStoppedResources();
        return false;
    }
#endif
    const QString sidecar = AbsoluteChild(
        AbsoluteChild(m_request.applicationDirectory, QStringLiteral("diamond")),
        QStringLiteral("runtime/diamond-ui-sidecar.exe"));
    // Keep the native UI launch bit-for-bit equivalent to the measured R334
    // speed contract.  These switches select the proven sparse-rank queue and
    // resident macro-sieve path inside the sealed CUDA DLL; inheriting an
    // arbitrary desktop environment silently fell back to the ~7.5k rows/s
    // compatibility path.
    QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
    static const QStringList controlledVariables{
        QStringLiteral("GAPMINER_CRT_SPARSE_RANK_QUEUE"),
        QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE"),
        QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_ROWS"),
        QStringLiteral("GAPMINER_CRT_SPARSE_BINARY_EXPONENT"),
        QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_BLOCKS_PER_SM"),
        QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_THREADS"),
        QStringLiteral("GAPMINER_CRT_SPARSE_TPI4"),
        QStringLiteral("GAPMINER_CRT_SPARSE_SHARED_WINDOW"),
        QStringLiteral("GAPMINER_CRT_SPARSE_SEPARATE_REDUCTION"),
        QStringLiteral("GAPMINER_CRT_DEVICE_WAVEFRONT"),
        QStringLiteral("GAPMINER_CRT_BITMAP_ROW_FRONTIER")};
    for (const QString& name : controlledVariables) environment.remove(name);
    environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_RANK_QUEUE"),
                       QStringLiteral("1"));
    environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE"),
                       QStringLiteral("1"));
    environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_MACRO_ROWS"),
                       QStringLiteral("512"));
    environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_BINARY_EXPONENT"),
                       QStringLiteral("1"));
    environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_BLOCKS_PER_SM"),
                       QStringLiteral("8"));
    environment.insert(QStringLiteral("GAPMINER_CRT_SPARSE_QUEUE_THREADS"),
                       QStringLiteral("64"));
    environment.insert(QStringLiteral("CUDA_VISIBLE_DEVICES"),
                       m_request.gpuUuid);
    m_process.setProcessEnvironment(environment);
    m_process.setWorkingDirectory(m_runDirectory);
    m_process.start(sidecar, {QStringLiteral("--config"), configPath},
                    QIODevice::ReadOnly);
    if (!m_process.waitForStarted(15000)) {
        error = QStringLiteral("Diamond backend failed to start: %1")
                    .arg(m_process.errorString());
        releaseStoppedResources();
        return false;
    }
    if (onStatus) {
        onStatus(QStringLiteral("DIAMOND BAND %1 · %2 · CAPACITY %3 · %4")
                     .arg(m_bandOrdinal)
                     .arg(profile.id)
                     .arg(profile.capacity)
                     .arg(m_request.maxRows == 0
                              ? QStringLiteral("MAX REMAINING")
                              : QStringLiteral("%1 ROWS").arg(m_request.maxRows)));
    }
    return true;
}

void DiamondRuntimeController::handleBandFinished(
    int exitCode, QProcess::ExitStatus status)
{
    consumeOutput();
    if (m_reader) m_reader->pollNow();

    qint64 nextRow = m_profileCursor + static_cast<qint64>(m_bandRowsCurrent);
    qint64 capacity = m_profileIndex >= 0 && m_profileIndex < m_profiles.size()
        ? m_profiles.at(m_profileIndex).capacity : 0;
    QFile rawFile(m_rawResultPath);
    if (rawFile.open(QIODevice::ReadOnly)) {
        QJsonParseError parseError;
        const QJsonDocument rawDocument = QJsonDocument::fromJson(
            rawFile.readAll(), &parseError);
        if (parseError.error == QJsonParseError::NoError && rawDocument.isObject()) {
            const QJsonObject raw = rawDocument.object();
            nextRow = JsonInteger(raw.value(QStringLiteral("next_row")), nextRow);
            capacity = JsonInteger(raw.value(QStringLiteral("band_rows_available")),
                                   capacity);
            m_bandRowsCurrent = static_cast<quint64>(std::max<qint64>(
                0, JsonInteger(raw.value(QStringLiteral("rows_tested")),
                               static_cast<qint64>(m_bandRowsCurrent))));
            m_bandCandidatesCurrent = static_cast<quint64>(std::max<qint64>(
                0, JsonInteger(raw.value(QStringLiteral("probable_target")),
                               static_cast<qint64>(m_bandCandidatesCurrent))));
        }
    }
    releaseStoppedResources();
    m_rowsBeforeBand += m_bandRowsCurrent;
    m_candidatesBeforeBand += m_bandCandidatesCurrent;
    const bool successful = exitCode == 0 && status == QProcess::NormalExit;
    const bool exhausted = capacity > 0 && nextRow >= capacity;
    m_stopping = false;

    if (successful && m_active && !m_stopRequested && m_request.continuous) {
        if (exhausted) ++m_profileIndex;
        if (m_profileIndex >= m_profiles.size()) {
            m_active = false;
            if (onStatus) onStatus(QStringLiteral(
                "DIAMOND ATLAS EXHAUSTED · ALL QUALIFIED GEOMETRIES COMPLETE"));
            if (onFinished) onFinished(exitCode, status);
            return;
        }
        if (onStatus) {
            onStatus(QStringLiteral("BAND %1 COMPLETE · %2 ROWS · NEXT FRESH %3")
                         .arg(m_bandOrdinal)
                         .arg(m_bandRowsCurrent)
                         .arg(exhausted ? QStringLiteral("GEOMETRY")
                                        : QStringLiteral("BAND")));
        }
        // Rotation itself has no artificial dwell.  The next fresh band is
        // scheduled on the next event-loop turn so UI/process teardown can
        // settle without inserting 150 ms of guaranteed idle time.
        QTimer::singleShot(0, this, [this] {
            if (!m_active || m_stopRequested) return;
            QString error;
            if (!launchBand(error)) {
                m_active = false;
                if (onStatus) onStatus(QStringLiteral("DIAMOND SCHEDULER ERROR · %1").arg(error));
                if (onFinished) onFinished(-1, QProcess::CrashExit);
            }
        });
        return;
    }

    m_active = false;
    if (onStatus) {
        onStatus(m_stopRequested
            ? QStringLiteral("DIAMOND STOPPED · CURSOR CHECKPOINTED")
            : QStringLiteral("DIAMOND EXIT %1 · %2")
                  .arg(exitCode)
                  .arg(status == QProcess::NormalExit
                           ? QStringLiteral("NORMAL") : QStringLiteral("CRASHED")));
    }
    m_stopRequested = false;
    if (onFinished) onFinished(exitCode, status);
}

void DiamondRuntimeController::consumeOutput()
{
    const QByteArray bytes = m_process.readAllStandardOutput();
    if (bytes.isEmpty() || !m_controllerLog.isOpen()) return;
    m_controllerLog.write(bytes);
    m_controllerLog.flush();
}

void DiamondRuntimeController::releaseStoppedResources()
{
    if (m_reader) {
        m_reader.reset();
    }
    if (m_controllerLog.isOpen()) {
        m_controllerLog.flush();
        m_controllerLog.close();
    }
#ifdef Q_OS_WIN
    if (m_lifetimeJob != nullptr) {
        CloseHandle(m_lifetimeJob);
        m_lifetimeJob = nullptr;
    }
#endif
}

void DiamondRuntimeController::stop(bool waitForExit)
{
    if (!running()) {
        releaseStoppedResources();
        return;
    }
    m_stopRequested = true;
    m_stopping = true;
    if (m_process.state() == QProcess::NotRunning) {
        m_active = false;
        releaseStoppedResources();
        m_stopping = false;
        if (onStatus) onStatus(QStringLiteral("DIAMOND STOPPED · CURSOR CHECKPOINTED"));
        if (onFinished) onFinished(0, QProcess::NormalExit);
        return;
    }
    m_process.terminate();
    if (waitForExit && !m_process.waitForFinished(2500)) {
#ifdef Q_OS_WIN
        if (m_lifetimeJob != nullptr) TerminateJobObject(m_lifetimeJob, 1);
#endif
        m_process.kill();
        m_process.waitForFinished(2500);
    }
}

#ifdef Q_OS_WIN
bool DiamondRuntimeController::createLifetimeJob(QString& error)
{
    if (m_lifetimeJob != nullptr) CloseHandle(m_lifetimeJob);
    m_lifetimeJob = CreateJobObjectW(nullptr, nullptr);
    if (m_lifetimeJob == nullptr) {
        error = QStringLiteral("Cannot create Diamond process-tree job (%1)")
                    .arg(GetLastError());
        return false;
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (SetInformationJobObject(m_lifetimeJob, JobObjectExtendedLimitInformation,
                                &limits, sizeof(limits)) == FALSE) {
        error = QStringLiteral("Cannot configure Diamond process-tree job (%1)")
                    .arg(GetLastError());
        CloseHandle(m_lifetimeJob);
        m_lifetimeJob = nullptr;
        return false;
    }
    return true;
}

bool DiamondRuntimeController::bindProcessToLifetimeJob(QString& error)
{
    if (m_lifetimeJob == nullptr) {
        error = QStringLiteral("Diamond process-tree job was not created");
        return false;
    }
    const DWORD processId = static_cast<DWORD>(m_process.processId());
    HANDLE process = processId == 0 ? nullptr :
        OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, FALSE, processId);
    const bool assigned = process != nullptr &&
        AssignProcessToJobObject(m_lifetimeJob, process) != FALSE;
    const DWORD winError = assigned ? ERROR_SUCCESS : GetLastError();
    if (process != nullptr) CloseHandle(process);
    if (!assigned) {
        error = QStringLiteral("Cannot bind Diamond process tree (%1)").arg(winError);
        return false;
    }
    return true;
}
#endif
