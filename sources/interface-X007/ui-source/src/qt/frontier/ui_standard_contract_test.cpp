#include "display_rate.h"
#include "telemetry.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonArray>
#include <QJsonObject>
#include <QTemporaryDir>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>

namespace {

void Require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "ui_standard_contract_test: " << message << '\n';
        std::exit(1);
    }
}

QByteArray Compact(const QJsonObject& object)
{
    return QJsonDocument(object).toJson(QJsonDocument::Compact);
}

void WriteNew(const QString& path, const QByteArray& bytes)
{
    QFile file(path);
    Require(file.open(QIODevice::WriteOnly | QIODevice::NewOnly), "fixture create failed");
    Require(file.write(bytes) == bytes.size(), "fixture write failed");
}

QString Sha256(const QByteArray& bytes)
{
    return QString::fromLatin1(
        QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
}

QJsonObject ProducerHeartbeat(qint64 sequence, const QString& observedUtc)
{
    return {
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-telemetry-v1")},
        {QStringLiteral("run_id"), QStringLiteral("ui-standard-live-3060")},
        {QStringLiteral("sequence"), sequence},
        {QStringLiteral("observed_utc"), observedUtc},
        {QStringLiteral("state"), QStringLiteral("running")},
        {QStringLiteral("source"), QStringLiteral("live")},
        {QStringLiteral("engine"), QStringLiteral("frontier-xmp-multiscale-campaign-worker-v11")},
        {QStringLiteral("domain"), QStringLiteral("DISJOINT-FIXTURE")},
        {QStringLiteral("message"), QStringLiteral("flat durable heartbeat fixture")},
        {QStringLiteral("gpu"), QJsonObject{
            {QStringLiteral("uuid"), QStringLiteral("GPU-fixture-3060")},
            {QStringLiteral("name"), QStringLiteral("NVIDIA GeForce RTX 3060")},
            {QStringLiteral("utilization_pct"), 100.0}}},
        {QStringLiteral("data"), QJsonObject{
            // A long GPU slice legitimately repeats its durable row count
            // until the next ledger commit while still emitting a measured
            // positive E2E rate.
            {QStringLiteral("rows"), 524288.0},
            {QStringLiteral("wall_positions_s"), 333.472422863},
            {QStringLiteral("kernel_positions_s"), 333.498195851},
            {QStringLiteral("probable_gap_pairs_tested_s"), 20.4241427814},
            {QStringLiteral("probable"), 32111.0},
            {QStringLiteral("gap_candidates"), 0.0},
            {QStringLiteral("cumulative_gap_candidates"), 0.0}}},
    };
}

QJsonObject Candidate(qint64 sequence, const QString& observedUtc,
                      qulonglong leftIndex, qulonglong rightIndex,
                      qulonglong gap, double merit)
{
    return {
        {QStringLiteral("schema"), QStringLiteral("frontier-highbit-gap-candidate-v2")},
        {QStringLiteral("run_id"), QStringLiteral("archive-run")},
        {QStringLiteral("sequence"), sequence},
        {QStringLiteral("observed_utc"), observedUtc},
        {QStringLiteral("state"), QStringLiteral("candidate")},
        {QStringLiteral("source"), QStringLiteral("live")},
        {QStringLiteral("engine"), QStringLiteral("frontier-highbit-wordmask-v4")},
        {QStringLiteral("domain"), QStringLiteral("ARCHIVE-FIXTURE")},
        {QStringLiteral("segment"), sequence},
        {QStringLiteral("left_global_index"), static_cast<double>(leftIndex)},
        {QStringLiteral("right_global_index"), static_cast<double>(rightIndex)},
        {QStringLiteral("probable_gap"), static_cast<double>(gap)},
        {QStringLiteral("merit_probable"), merit},
        {QStringLiteral("proof_state"), QStringLiteral("BASE2_ENDPOINTS_PENDING_EXACT_CERTIFICATE")},
        {QStringLiteral("number_bits"), 281.0},
        {QStringLiteral("compute_shift"), 25.0},
        {QStringLiteral("gpu_uuid"), QStringLiteral("GPU-fixture-3060")},
    };
}

QJsonObject Receipt(const QString& candidatePath, const QByteArray& candidateLine,
                    qint64 sequence, const QString& verifiedUtc,
                    qulonglong leftIndex, qulonglong rightIndex,
                    qulonglong gap, const QString& merit,
                    const QString& left, const QString& right)
{
    const QString repeatedSha(64, QLatin1Char('a'));
    const QString transcriptSha(64, QLatin1Char('b'));
    return {
        {QStringLiteral("claim_scope"), QStringLiteral("ui-standard-fixture")},
        {QStringLiteral("endpoint_verification"), QJsonObject{
            {QStringLiteral("executable_sha256"), repeatedSha},
            {QStringLiteral("left_isprime"), true},
            {QStringLiteral("method"), QStringLiteral("PARI_GP_ISPRIME_AND_NEXTPRIME")},
            {QStringLiteral("nextprime_left_plus_one_equals_right"), true},
            {QStringLiteral("right_isprime"), true}}},
        {QStringLiteral("gap"), static_cast<double>(gap)},
        {QStringLiteral("input_path"), QStringLiteral("fixture.bin")},
        {QStringLiteral("input_sha256"), repeatedSha},
        {QStringLiteral("left"), left},
        {QStringLiteral("left_global_index"), static_cast<double>(leftIndex)},
        {QStringLiteral("merit"), merit},
        {QStringLiteral("observed_utc"), verifiedUtc},
        {QStringLiteral("pari_transcript_path"), QStringLiteral("fixture.txt")},
        {QStringLiteral("pari_transcript_sha256"), transcriptSha},
        {QStringLiteral("right"), right},
        {QStringLiteral("right_global_index"), static_cast<double>(rightIndex)},
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-exact-gap-receipt-v1")},
        {QStringLiteral("source_candidate_line_sha256"), Sha256(candidateLine)},
        {QStringLiteral("source_candidate_path"), candidatePath},
        {QStringLiteral("source_run_id"), QStringLiteral("archive-run")},
        {QStringLiteral("source_sequence"), sequence},
        {QStringLiteral("status"), QStringLiteral("EXACT_CONSECUTIVE_PRIME_GAP_LOCAL")},
    };
}

} // namespace

int main()
{
    QTemporaryDir temporary;
    Require(temporary.isValid(), "temporary directory unavailable");

    const QDateTime now = QDateTime::currentDateTimeUtc();
    const QString producerPath = temporary.filePath(QStringLiteral("producer.jsonl"));
    WriteNew(producerPath,
             Compact(ProducerHeartbeat(1, now.addSecs(-2).toString(Qt::ISODateWithMs))) + '\n' +
             Compact(ProducerHeartbeat(2, now.addSecs(-1).toString(Qt::ISODateWithMs))) + '\n');
    FrontierTelemetryReader producerReader(producerPath);
    std::optional<FrontierTelemetrySnapshot> producer;
    producerReader.onSnapshot = [&producer](const FrontierTelemetrySnapshot& snapshot) {
        producer = snapshot;
    };
    producerReader.pollNow();
    Require(producer && producer->authoritative && !producer->stale,
            "producer fixture rejected");
    Require(producer->e2eWindowPositionsPerSecond &&
                *producer->e2eWindowPositionsPerSecond == 0.0,
            "fixture must reproduce the flat-counter zero window");
    const std::optional<double> displayed = FrontierDisplayedRate(
        producer->e2eWindowPositionsPerSecond, producer->e2ePositionsPerSecond);
    Require(displayed && std::abs(*displayed - 333.472422863) < 1e-9,
            "positive producer E2E rate was hidden by a zero counter window");

    const QJsonObject throttleReasons3060{
        {QStringLiteral("sw_power_cap"), true},
        {QStringLiteral("sw_thermal_slowdown"), false},
        {QStringLiteral("hw_thermal_slowdown"), false},
        {QStringLiteral("hw_slowdown"), false},
        {QStringLiteral("hw_power_brake_slowdown"), false},
        {QStringLiteral("applications_clocks_setting"), false},
        {QStringLiteral("display_clock_setting"), false},
        {QStringLiteral("sync_boost"), false}};
    const QJsonObject throttleReasons3090{
        // Both causes are active: the normalized class must retain the
        // thermal precedence without discarding the simultaneous power cap.
        {QStringLiteral("sw_power_cap"), true},
        {QStringLiteral("sw_thermal_slowdown"), true},
        {QStringLiteral("hw_thermal_slowdown"), false},
        {QStringLiteral("hw_slowdown"), false},
        {QStringLiteral("hw_power_brake_slowdown"), false},
        {QStringLiteral("applications_clocks_setting"), false},
        {QStringLiteral("display_clock_setting"), false},
        {QStringLiteral("sync_boost"), false}};
    QJsonObject gpu3060{{QStringLiteral("device_id"), QStringLiteral("GPU-fixture-3060")},
                        {QStringLiteral("kind"), QStringLiteral("GPU")},
                        {QStringLiteral("name"), QStringLiteral("NVIDIA GeForce RTX 3060")}};
    gpu3060.insert(QStringLiteral("throttle"), QJsonObject{
        {QStringLiteral("telemetry_available"), true},
        {QStringLiteral("reasons"), throttleReasons3060}});
    QJsonObject gpu3090{{QStringLiteral("device_id"), QStringLiteral("GPU-fixture-3090")},
                        {QStringLiteral("kind"), QStringLiteral("GPU")},
                        {QStringLiteral("name"), QStringLiteral("NVIDIA GeForce RTX 3090")}};
    gpu3090.insert(QStringLiteral("throttle"), QJsonObject{
        {QStringLiteral("telemetry_available"), true},
        {QStringLiteral("reasons"), throttleReasons3090}});
    const QJsonArray resourceDevices{
        QJsonObject{{QStringLiteral("device_id"), QStringLiteral("CPU-CPU0")},
                    {QStringLiteral("kind"), QStringLiteral("CPU")},
                    {QStringLiteral("name"), QStringLiteral("Intel Xeon socket 0")}},
        QJsonObject{{QStringLiteral("device_id"), QStringLiteral("CPU-CPU1")},
                    {QStringLiteral("kind"), QStringLiteral("CPU")},
                    {QStringLiteral("name"), QStringLiteral("Intel Xeon socket 1")}},
        gpu3060,
        gpu3090};
    const QJsonObject resources{
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-resource-telemetry-v1")},
        {QStringLiteral("sequence"), 2.0},
        {QStringLiteral("observed_utc"), now.toString(Qt::ISODateWithMs)},
        {QStringLiteral("host"), QStringLiteral("WIZZ")},
        {QStringLiteral("sampler"), QJsonObject{
            {QStringLiteral("requested_interval_ms"), 250.0},
            {QStringLiteral("effective_interval_ms"), 250.0},
            {QStringLiteral("observed_interval_ms"), 250.0},
            {QStringLiteral("collect_wall_ms"), 20.0},
            {QStringLiteral("self_cpu_pct_host"), 0.5},
            {QStringLiteral("backoff_active"), false}}},
        {QStringLiteral("devices"), resourceDevices}};
    const QString resourcePath = temporary.filePath(QStringLiteral("resources.jsonl"));
    WriteNew(resourcePath, Compact(resources) + '\n');
    const FrontierResourceTelemetrySnapshot resourceSnapshot =
        LoadFrontierResourceTelemetry(resourcePath);
    Require(resourceSnapshot.valid && !resourceSnapshot.stale &&
                resourceSnapshot.devices.size() == 4,
            "standard resource stream did not preserve 2 CPU + 2 GPU cards");
    QSet<QString> resourceIds;
    for (const FrontierResourceDevice& device : resourceSnapshot.devices) {
        resourceIds.insert(device.deviceId);
    }
    Require(resourceIds == QSet<QString>{QStringLiteral("CPU-CPU0"),
                                         QStringLiteral("CPU-CPU1"),
                                         QStringLiteral("GPU-fixture-3060"),
                                         QStringLiteral("GPU-fixture-3090")},
            "standard resource device identities changed");
    const auto resourceById = [&resourceSnapshot](const QString& id) -> const FrontierResourceDevice* {
        for (const FrontierResourceDevice& device : resourceSnapshot.devices) {
            if (device.deviceId == id) return &device;
        }
        return nullptr;
    };
    const FrontierResourceDevice* fixture3060 = resourceById(QStringLiteral("GPU-fixture-3060"));
    const FrontierResourceDevice* fixture3090 = resourceById(QStringLiteral("GPU-fixture-3090"));
    const FrontierResourceDevice* fixtureCpu = resourceById(QStringLiteral("CPU-CPU0"));
    Require(fixture3060 && fixture3060->throttleTelemetryAuthoritative &&
                fixture3060->throttleClass == QStringLiteral("POWER/CURRENT") &&
                fixture3060->throttleReasons.contains(QStringLiteral("sw_power_cap=ACTIVE")),
            "power-cap throttle status was not normalized with raw reason preserved");
    Require(fixture3090 && fixture3090->throttleTelemetryAuthoritative &&
                fixture3090->throttleClass == QStringLiteral("THERMAL") &&
                fixture3090->throttleReasons.contains(QStringLiteral("sw_power_cap=ACTIVE")) &&
                fixture3090->throttleReasons.contains(QStringLiteral("sw_thermal_slowdown=ACTIVE")),
            "thermal throttle status or simultaneous raw reasons were not preserved");
    Require(fixtureCpu && !fixtureCpu->throttleTelemetryAuthoritative &&
                fixtureCpu->throttleClass == QStringLiteral("UNKNOWN"),
            "CPU throttle telemetry must fail closed to UNKNOWN");

    const QJsonObject verifier{
        {QStringLiteral("caught_up"), true},
        {QStringLiteral("device_id"), QStringLiteral("CPU-EXACT-ARCHIVE-FIXTURE")},
        {QStringLiteral("durable_totals"), QJsonObject{
            {QStringLiteral("backlog"), 0.0},
            {QStringLiteral("inflight"), 0.0},
            {QStringLiteral("outcomes_total"), 2.0},
            {QStringLiteral("partial_bytes"), 0.0},
            {QStringLiteral("pending"), 0.0},
            {QStringLiteral("pending_exact_receipts"), 0.0},
            {QStringLiteral("receipts_total"), 2.0},
            {QStringLiteral("source_seen_total"), 2.0}}},
        {QStringLiteral("generation"), QStringLiteral("sealed-archive-fixture")},
        {QStringLiteral("generation_counters"), QJsonObject{
            {QStringLiteral("claimed"), 2.0},
            {QStringLiteral("errors"), 0.0},
            {QStringLiteral("exact"), 2.0},
            {QStringLiteral("verified"), 2.0}}},
        {QStringLiteral("host"), QStringLiteral("WIZZ-SEALED-ARCHIVE")},
        {QStringLiteral("message"), QStringLiteral("SEALED EXACT ARCHIVE 2/2")},
        {QStringLiteral("observed_utc"), now.toString(Qt::ISODateWithMs)},
        {QStringLiteral("pid"), 0.0},
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-exact-verifier-telemetry-v2")},
        {QStringLiteral("state"), QStringLiteral("stopped")},
        {QStringLiteral("threads"), 0.0},
    };
    const QString verifierPath = temporary.filePath(QStringLiteral("verifier.jsonl"));
    WriteNew(verifierPath, Compact(verifier) + '\n');
    const FrontierTelemetrySnapshot archived = LoadFrontierExactVerifierTelemetry(verifierPath);
    Require(archived.authoritative && !archived.stale && archived.error.isEmpty(),
            "valid stopped verifier archive rejected");
    Require(archived.state == QLatin1String("stopped") && archived.terminalSealed,
            "archive state was not preserved");
    Require(archived.verifierQueueClaimed == QLatin1String("2") &&
                archived.verifierQueueVerified == QLatin1String("2") &&
                archived.verifierQueueExact == QLatin1String("2") &&
                archived.verifierQueueErrors == QLatin1String("0"),
            "archive 2/2 counters were not preserved");

    const QJsonObject firstCandidate = Candidate(
        1, QStringLiteral("2026-08-11T17:49:34.000Z"), 100, 101, 2, 1.234);
    const QJsonObject secondCandidate = Candidate(
        2, QStringLiteral("2026-08-11T17:50:55.000Z"), 200, 202, 4, 1.567);
    const QByteArray firstLine = Compact(firstCandidate);
    const QByteArray secondLine = Compact(secondCandidate);
    const QString candidatePath = temporary.filePath(QStringLiteral("candidates.jsonl"));
    WriteNew(candidatePath, firstLine + '\n' + secondLine + '\n');

    const QString receiptDirectory = temporary.filePath(QStringLiteral("receipts"));
    Require(QDir().mkpath(receiptDirectory), "receipt directory create failed");
    WriteNew(QDir(receiptDirectory).filePath(QStringLiteral("first.receipt.json")),
             Compact(Receipt(candidatePath, firstLine, 1,
                             QStringLiteral("2026-08-12T11:45:54.000Z"),
                             100, 101, 2, QStringLiteral("1.234"),
                             QStringLiteral("11"), QStringLiteral("13"))));
    WriteNew(QDir(receiptDirectory).filePath(QStringLiteral("second.receipt.json")),
             Compact(Receipt(candidatePath, secondLine, 2,
                             QStringLiteral("2026-08-12T11:45:55.000Z"),
                             200, 202, 4, QStringLiteral("1.567"),
                             QStringLiteral("13"), QStringLiteral("17"))));
    FrontierExactReceiptDirectoryIndex receiptIndex({candidatePath});
    const FrontierExactReceiptDirectoryScan receipts = receiptIndex.scan(receiptDirectory);
    Require(receipts.filesDiscovered == 2 && receipts.rejectedFiles == 0,
            "one or more full-history receipts were rejected");
    Require(receipts.inventoryCount == 2 && receipts.added.size() == 2,
            "full history did not retain exactly two points");
    Require(receipts.added.at(0).event.observedUtc != receipts.added.at(1).event.observedUtc,
            "full-history points collapsed onto one discovery timestamp");
    Require(!receipts.added.at(0).event.exactGap.isEmpty() &&
                !receipts.added.at(1).event.exactGap.isEmpty(),
            "history points are not exact receipts");

    std::cout << "UI_STANDARD_CONTRACT status=PASS pos_s=" << *displayed
              << " resources=2CPU+2GPU verifier=2/2 history_points="
              << receipts.inventoryCount << '\n';
    return 0;
}
