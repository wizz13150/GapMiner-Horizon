#include "telemetry.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>

#undef assert
#define assert(condition) \
    do { if (!(condition)) { std::cerr << "CHECK failed: " #condition << " line " << __LINE__ << '\n'; std::abort(); } } while (false)

namespace {

QByteArray compact(const QJsonObject& object)
{
    return QJsonDocument(object).toJson(QJsonDocument::Compact);
}

void writeBytes(const QString& path, const QByteArray& bytes)
{
    QFile file(path);
    assert(file.open(QIODevice::WriteOnly | QIODevice::NewOnly));
    assert(file.write(bytes) == bytes.size());
}

QJsonObject producerRecord(const QString& engine, const QString& runId,
                           qint64 sequence, const QString& observedUtc)
{
    return {
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-telemetry-v1")},
        {QStringLiteral("run_id"), runId},
        {QStringLiteral("sequence"), sequence},
        {QStringLiteral("observed_utc"), observedUtc},
        {QStringLiteral("state"), QStringLiteral("running")},
        {QStringLiteral("source"), QStringLiteral("live")},
        {QStringLiteral("engine"), engine},
        {QStringLiteral("domain"), QStringLiteral("CONTIGUOUS-281BIT")},
        {QStringLiteral("data"), QJsonObject{
            {QStringLiteral("rows"), 16777216.0},
            {QStringLiteral("domain_rows"), 16777216.0},
            {QStringLiteral("segments"), 1.0},
            {QStringLiteral("kernel_positions_s"), 58000000.0},
            {QStringLiteral("wall_positions_s"), 57000000.0},
            {QStringLiteral("probable"), 1000.0},
            {QStringLiteral("gap_candidates"), 0.0},
            {QStringLiteral("cumulative_gap_candidates"), 0.0}}},
        {QStringLiteral("gpu"), QJsonObject{
            {QStringLiteral("uuid"), QStringLiteral("GPU-fixture-3060")},
            {QStringLiteral("name"), QStringLiteral("RTX 3060")}}},
        {QStringLiteral("message"), QStringLiteral("fixture")},
    };
}

} // namespace

int main()
{
    QTemporaryDir temporary;
    assert(temporary.isValid());

    // The current producer wire envelope stays v1 while the authoritative
    // highbit engines are segmented-v2 and wordmask-v4. Both must route live.
    const QString liveNow = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    for (const QString& engine : {QStringLiteral("frontier-highbit-segmented-v2"),
                                  QStringLiteral("frontier-highbit-wordmask-v4")}) {
        const QString path = temporary.filePath(engine + QStringLiteral(".jsonl"));
        writeBytes(path, compact(producerRecord(engine, QStringLiteral("run-route"), 1,
                                                 liveNow)) + '\n');
        FrontierTelemetryReader reader(path);
        std::optional<FrontierTelemetrySnapshot> snapshot;
        reader.onSnapshot = [&snapshot](const FrontierTelemetrySnapshot& value) {
            snapshot = value;
        };
        reader.pollNow();
        assert(snapshot && snapshot->authoritative && !snapshot->stale);
        assert(snapshot->engineId == engine);
        assert(snapshot->producerStatus == QLatin1String("running"));
    }

    // Benchmark relays are an explicit provenance class: fresh and
    // authoritative for UI purposes, but never presented as scientific live
    // mining.  The adapter carries the measured pair_checks_s directly.
    const QString benchmarkPath = temporary.filePath(QStringLiteral("benchmark.jsonl"));
    QJsonObject benchmark = producerRecord(
        QStringLiteral("frontier-xmp-m19-field-ab-benchmark-relay-v1"),
        QStringLiteral("benchmark-shift1024-3060-r2long"), 1, liveNow);
    benchmark.insert(QStringLiteral("source"), QStringLiteral("benchmark"));
    QJsonObject benchmarkData = benchmark.value(QStringLiteral("data")).toObject();
    benchmarkData.remove(QStringLiteral("kernel_positions_s"));
    benchmarkData.remove(QStringLiteral("wall_positions_s"));
    benchmarkData.insert(QStringLiteral("number_bits"), 1280.0);
    benchmarkData.insert(QStringLiteral("compute_shift"), 1024.0);
    benchmarkData.insert(QStringLiteral("probable_gap_pairs_tested_s"), 39538.912);
    benchmark.insert(QStringLiteral("data"), benchmarkData);
    writeBytes(benchmarkPath, compact(benchmark) + '\n');
    FrontierTelemetryReader benchmarkReader(benchmarkPath);
    std::optional<FrontierTelemetrySnapshot> benchmarkSnapshot;
    benchmarkReader.onSnapshot = [&benchmarkSnapshot](const FrontierTelemetrySnapshot& value) {
        benchmarkSnapshot = value;
    };
    benchmarkReader.pollNow();
    assert(benchmarkSnapshot && benchmarkSnapshot->authoritative && !benchmarkSnapshot->stale);
    assert(benchmarkSnapshot->sourceMode == QLatin1String("benchmark"));
    assert(benchmarkSnapshot->numberBits == 1280);
    assert(benchmarkSnapshot->computeShift == 1024);
    assert(benchmarkSnapshot->gapPairsTestedPerSecond &&
           std::abs(*benchmarkSnapshot->gapPairsTestedPerSecond - 39538.912) < 0.001);
    assert(!benchmarkSnapshot->e2ePositionsPerSecond);

    // A running heartbeat may repeat the cumulative count and current best on
    // every flush.  It must never synthesize another graph event; only an
    // explicit candidate/exact record or the dedicated candidate schema may do
    // that.
    const QString heartbeatPath = temporary.filePath(QStringLiteral("heartbeat-only.jsonl"));
    QJsonObject heartbeat = producerRecord(
        QStringLiteral("frontier-highbit-wordmask-v4"), QStringLiteral("run-heartbeat"), 7,
        liveNow);
    QJsonObject heartbeatData = heartbeat.value(QStringLiteral("data")).toObject();
    heartbeatData.insert(QStringLiteral("gap_candidates"), 8.0);
    heartbeatData.insert(QStringLiteral("cumulative_gap_candidates"), 8.0);
    heartbeatData.insert(QStringLiteral("best_span"), 4110.0);
    heartbeatData.insert(QStringLiteral("best_merit"), 21.1767);
    heartbeat.insert(QStringLiteral("data"), heartbeatData);
    writeBytes(heartbeatPath, compact(heartbeat) + '\n');
    FrontierTelemetryReader heartbeatReader(heartbeatPath);
    int heartbeatEvents = 0;
    heartbeatReader.onGapEvent = [&heartbeatEvents](const FrontierGapEvent&) {
        ++heartbeatEvents;
    };
    heartbeatReader.pollNow();
    assert(heartbeatEvents == 0);

    const QString explicitPath = temporary.filePath(QStringLiteral("explicit-event.jsonl"));
    QJsonObject explicitEvent = heartbeat;
    explicitEvent.insert(QStringLiteral("sequence"), 8.0);
    explicitEvent.insert(QStringLiteral("state"), QStringLiteral("candidate"));
    writeBytes(explicitPath, compact(explicitEvent) + '\n');
    FrontierTelemetryReader explicitReader(explicitPath);
    int explicitEvents = 0;
    std::optional<FrontierGapEvent> explicitGap;
    explicitReader.onGapEvent = [&explicitEvents, &explicitGap](const FrontierGapEvent& event) {
        ++explicitEvents;
        explicitGap = event;
    };
    explicitReader.pollNow();
    assert(explicitEvents == 1 && explicitGap);
    assert(explicitGap->runId == QLatin1String("run-heartbeat"));
    assert(explicitGap->sequence == 8);
    assert(explicitGap->gap == QLatin1String("4110"));
    assert(explicitGap->merit.startsWith(QLatin1String("21.1767")));

    const QString candidateMirror = temporary.filePath(QStringLiteral("candidate-mirror.jsonl"));
    const QJsonObject producer = producerRecord(
        QStringLiteral("frontier-highbit-segmented-v2"), QStringLiteral("run-bound"), 41,
        QStringLiteral("2026-08-09T16:42:40.000Z"));
    const QJsonObject candidate{
        {QStringLiteral("schema"), QStringLiteral("frontier-highbit-gap-candidate-v2")},
        {QStringLiteral("run_id"), QStringLiteral("run-bound")},
        {QStringLiteral("sequence"), 42.0},
        {QStringLiteral("observed_utc"), QStringLiteral("2026-08-09T16:42:42.704Z")},
        {QStringLiteral("state"), QStringLiteral("candidate")},
        {QStringLiteral("source"), QStringLiteral("live")},
        {QStringLiteral("engine"), QStringLiteral("frontier-highbit-segmented-v2")},
        {QStringLiteral("domain"), QStringLiteral("CONTIGUOUS-281BIT")},
        {QStringLiteral("segment"), 21.0},
        {QStringLiteral("left_global_index"), 100.0},
        {QStringLiteral("right_global_index"), 101.0},
        {QStringLiteral("probable_gap"), 2.0},
        {QStringLiteral("merit_probable"), 1.234},
        {QStringLiteral("proof_state"), QStringLiteral("BASE2_ENDPOINTS_PENDING_EXACT_CERTIFICATE")},
        {QStringLiteral("network_outcome"), QStringLiteral("rejected_or_stale")},
        {QStringLiteral("gpu_uuid"), QStringLiteral("GPU-fixture-3060")},
        {QStringLiteral("number_bits"), 281.0},
        {QStringLiteral("compute_shift"), 25.0},
    };
    const QByteArray candidateLine = compact(candidate);
    writeBytes(candidateMirror, compact(producer) + '\n' + candidateLine + '\n');
    FrontierTelemetryReader dedicatedReader(candidateMirror);
    int dedicatedEvents = 0;
    std::optional<FrontierGapEvent> dedicatedGap;
    dedicatedReader.onGapEvent = [&dedicatedEvents, &dedicatedGap](const FrontierGapEvent& event) {
        ++dedicatedEvents;
        dedicatedGap = event;
    };
    dedicatedReader.pollNow();
    assert(dedicatedEvents == 1 && dedicatedGap);
    assert(dedicatedGap->runId == QLatin1String("run-bound"));
    assert(dedicatedGap->sequence == 42);
    assert(dedicatedGap->gap == QLatin1String("2"));
    assert(dedicatedGap->merit.startsWith(QLatin1String("1.234")));
    assert(dedicatedGap->numberBits == 281);
    assert(dedicatedGap->computeShift == 25);
    assert(dedicatedGap->gpuUuid == QLatin1String("GPU-fixture-3060"));
    assert(dedicatedGap->networkOutcome == QLatin1String("rejected_or_stale"));

    // The dedicated Minimum Merit Filter reader is deliberately stricter than
    // the ordinary producer telemetry path: its x coordinate is an exact gap,
    // and every plotted point must already carry exact epistemic provenance.
    const auto strictCandidate = [&candidate](const QString& runId,
                                              double exactGap = 2.0,
                                              const QString& meritDecimal = QStringLiteral("1.234"),
                                              const QString& epistemic = QStringLiteral("EXACT")) {
        QJsonObject value = candidate;
        value.insert(QStringLiteral("run_id"), runId);
        value.insert(QStringLiteral("exact_gap"), exactGap);
        value.insert(QStringLiteral("merit_decimal"), meritDecimal);
        value.insert(QStringLiteral("epistemic_status"), epistemic);
        value.insert(QStringLiteral("proof_state"),
                     QStringLiteral("EXACT_MINIMUM_MERIT_FILTER_OFF_CONTROL_FILTER_OFF"));
        return value;
    };
    const auto strictAccepts = [&temporary](const QString& name, const QJsonObject& value) {
        const QString path = temporary.filePath(name);
        writeBytes(path, compact(value) + '\n');
        FrontierTelemetryReader reader(path, nullptr, true);
        int events = 0;
        bool authorityWithdrawn = false;
        reader.onGapEvent = [&events](const FrontierGapEvent&) { ++events; };
        reader.onSnapshot = [&authorityWithdrawn](const FrontierTelemetrySnapshot& snapshot) {
            if (!snapshot.authoritative) authorityWithdrawn = true;
        };
        reader.pollNow();
        return std::pair<int, bool>{events, authorityWithdrawn};
    };
    const auto validStrict = strictAccepts(
        QStringLiteral("strict-valid.jsonl"), strictCandidate(QStringLiteral("strict-valid")));
    assert(validStrict.first == 1 && !validStrict.second);
    QJsonObject longMerit = strictCandidate(
        QStringLiteral("strict-gap4002-long-merit"), 2.0,
        QStringLiteral("20.6202341185112695013252395730430738736820989080461"));
    longMerit.insert(QStringLiteral("probable_gap"), 4002.0);
    longMerit.insert(QStringLiteral("exact_gap"), 4002.0);
    longMerit.insert(QStringLiteral("merit_probable"), 20.6202341185112695013252395730430738736820989080461);
    const auto acceptedLongMerit = strictAccepts(
        QStringLiteral("strict-gap4002-long-merit.jsonl"), longMerit);
    assert(acceptedLongMerit.first == 1 && !acceptedLongMerit.second);

    QJsonObject missingExact = strictCandidate(QStringLiteral("strict-missing"));
    missingExact.remove(QStringLiteral("exact_gap"));
    const auto rejectedMissing = strictAccepts(QStringLiteral("strict-missing.jsonl"), missingExact);
    assert(rejectedMissing.first == 0 && rejectedMissing.second);
    const auto rejectedDifferent = strictAccepts(
        QStringLiteral("strict-different.jsonl"),
        strictCandidate(QStringLiteral("strict-different"), 4.0));
    assert(rejectedDifferent.first == 0 && rejectedDifferent.second);
    const auto rejectedFractional = strictAccepts(
        QStringLiteral("strict-fractional.jsonl"),
        strictCandidate(QStringLiteral("strict-fractional"), 2.5));
    assert(rejectedFractional.first == 0 && rejectedFractional.second);
    const auto rejectedOverflow = strictAccepts(
        QStringLiteral("strict-overflow.jsonl"),
        strictCandidate(QStringLiteral("strict-overflow"), 9007199254740992.0));
    assert(rejectedOverflow.first == 0 && rejectedOverflow.second);
    const auto rejectedMerit = strictAccepts(
        QStringLiteral("strict-merit-mismatch.jsonl"),
        strictCandidate(QStringLiteral("strict-merit-mismatch"), 2.0,
                        QStringLiteral("1.25")));
    assert(rejectedMerit.first == 0 && rejectedMerit.second);
    const auto rejectedEpistemic = strictAccepts(
        QStringLiteral("strict-provisional.jsonl"),
        strictCandidate(QStringLiteral("strict-provisional"), 2.0,
                        QStringLiteral("1.234"), QStringLiteral("PROVISIONAL")));
    assert(rejectedEpistemic.first == 0 && rejectedEpistemic.second);
    std::optional<FrontierTelemetrySnapshot> duplicateGapError;
    dedicatedReader.onSnapshot = [&duplicateGapError](const FrontierTelemetrySnapshot& value) {
        duplicateGapError = value;
    };
    {
        QFile append(candidateMirror);
        assert(append.open(QIODevice::WriteOnly | QIODevice::Append));
        assert(append.write(candidateLine + '\n') == candidateLine.size() + 1);
    }
    dedicatedReader.pollNow();
    assert(dedicatedEvents == 1);
    assert(duplicateGapError && !duplicateGapError->authoritative);
    assert(duplicateGapError->error.contains(QLatin1String("duplicate or regression")));
    const QString candidateSha = QString::fromLatin1(
        QCryptographicHash::hash(candidateLine, QCryptographicHash::Sha256).toHex());
    const QString repeatedSha(64, QLatin1Char('a'));
    const QString transcriptSha(64, QLatin1Char('b'));
    const QJsonObject receipt{
        {QStringLiteral("claim_scope"), QStringLiteral("fixture")},
        {QStringLiteral("endpoint_verification"), QJsonObject{
            {QStringLiteral("executable_sha256"), repeatedSha},
            {QStringLiteral("left_isprime"), true},
            {QStringLiteral("method"), QStringLiteral("PARI_GP_ISPRIME_AND_NEXTPRIME")},
            {QStringLiteral("nextprime_left_plus_one_equals_right"), true},
            {QStringLiteral("right_isprime"), true}}},
        {QStringLiteral("gap"), 2.0},
        {QStringLiteral("input_path"), QStringLiteral("fixture.bin")},
        {QStringLiteral("input_sha256"), repeatedSha},
        {QStringLiteral("left"), QStringLiteral("11")},
        {QStringLiteral("left_global_index"), 100.0},
        {QStringLiteral("merit"), QStringLiteral("1.234")},
        {QStringLiteral("observed_utc"), QStringLiteral("2026-08-09T20:10:55.540Z")},
        {QStringLiteral("pari_transcript_path"), QStringLiteral("fixture.txt")},
        {QStringLiteral("pari_transcript_sha256"), transcriptSha},
        {QStringLiteral("right"), QStringLiteral("13")},
        {QStringLiteral("right_global_index"), 101.0},
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-exact-gap-receipt-v1")},
        {QStringLiteral("source_candidate_line_sha256"), candidateSha},
        {QStringLiteral("source_candidate_path"), QStringLiteral("Z:\\unavailable\\remote.jsonl")},
        {QStringLiteral("source_run_id"), QStringLiteral("run-bound")},
        {QStringLiteral("source_sequence"), 42.0},
        {QStringLiteral("status"), QStringLiteral("EXACT_CONSECUTIVE_PRIME_GAP_LOCAL")},
    };
    const QString receiptPath = temporary.filePath(QStringLiteral("bound.receipt.json"));
    writeBytes(receiptPath, compact(receipt));

    QString error;
    const auto unresolved = LoadFrontierExactGapReceipt(receiptPath, error);
    assert(!unresolved);
    assert(error.contains(QStringLiteral("source candidate line")));
    error.clear();
    const auto exact = LoadFrontierExactGapReceipt(receiptPath, error, {candidateMirror});
    assert(exact && error.isEmpty());
    assert(exact->observedUtc == QDateTime::fromString(
        QStringLiteral("2026-08-09T16:42:42.704Z"), Qt::ISODateWithMs));
    assert(exact->verifiedUtc == QDateTime::fromString(
        QStringLiteral("2026-08-09T20:10:55.540Z"), Qt::ISODateWithMs));
    assert(exact->observedUtc != exact->verifiedUtc);
    assert(exact->gpuUuid == QLatin1String("GPU-fixture-3060"));
    assert(exact->numberBits == 281);
    assert(exact->computeShift == 25);

    const QJsonObject verifierV2{
        {QStringLiteral("caught_up"), true},
        {QStringLiteral("device_id"), QStringLiteral("CPU-M19-LIVE")},
        {QStringLiteral("durable_totals"), QJsonObject{
            {QStringLiteral("backlog"), 0.0},
            {QStringLiteral("inflight"), 0.0},
            {QStringLiteral("outcomes_total"), 13.0},
            {QStringLiteral("partial_bytes"), 0.0},
            {QStringLiteral("pending"), 0.0},
            {QStringLiteral("pending_exact_receipts"), 0.0},
            {QStringLiteral("receipts_total"), 13.0},
            {QStringLiteral("source_seen_total"), 13.0}}},
        {QStringLiteral("generation"), QStringLiteral("generation-v2")},
        {QStringLiteral("generation_counters"), QJsonObject{
            {QStringLiteral("claimed"), 2.0},
            {QStringLiteral("errors"), 0.0},
            {QStringLiteral("exact"), 2.0},
            {QStringLiteral("verified"), 2.0}}},
        {QStringLiteral("host"), QStringLiteral("ALEX")},
        {QStringLiteral("message"), QStringLiteral("worker ready")},
        {QStringLiteral("observed_utc"), liveNow},
        {QStringLiteral("pid"), 1234.0},
        {QStringLiteral("schema"),
         QStringLiteral("gapcoin-frontier-exact-verifier-telemetry-v2")},
        {QStringLiteral("state"), QStringLiteral("ready")},
        {QStringLiteral("threads"), 2.0},
        {QStringLiteral("candidate"), QJsonObject{
            {QStringLiteral("source_line_sha256"), candidateSha},
            {QStringLiteral("source_run_id"), QStringLiteral("run-bound")},
            {QStringLiteral("source_sequence"), 42.0}}},
    };
    const QString verifierV2Path = temporary.filePath(QStringLiteral("verifier-v2.jsonl"));
    writeBytes(verifierV2Path, compact(verifierV2) + '\n');
    const FrontierTelemetrySnapshot loadedV2 =
        LoadFrontierExactVerifierTelemetry(verifierV2Path);
    assert(loadedV2.authoritative && !loadedV2.stale && loadedV2.error.isEmpty());
    assert(loadedV2.state == QLatin1String("ready"));
    assert(loadedV2.rowsCompleted == QLatin1String("13"));
    assert(loadedV2.rowsTotal == QLatin1String("13"));
    assert(loadedV2.verifierQueueClaimed == QLatin1String("2"));
    assert(loadedV2.verifierQueueVerified == QLatin1String("2"));
    assert(loadedV2.verifierQueueExact == QLatin1String("2"));
    assert(loadedV2.verifierQueueErrors == QLatin1String("0"));

    QJsonObject verifierV2Unknown = verifierV2;
    verifierV2Unknown.insert(QStringLiteral("forged_counter"), 999.0);
    const QString verifierV2UnknownPath = temporary.filePath(
        QStringLiteral("verifier-v2-unknown.jsonl"));
    writeBytes(verifierV2UnknownPath, compact(verifierV2Unknown) + '\n');
    const FrontierTelemetrySnapshot rejectedV2 =
        LoadFrontierExactVerifierTelemetry(verifierV2UnknownPath);
    assert(!rejectedV2.authoritative);
    assert(rejectedV2.state == QLatin1String("disconnected"));
    assert(rejectedV2.error.contains(QStringLiteral("unknown key")));

    const QString receiptDirectory = temporary.filePath(QStringLiteral("receipts"));
    assert(QDir().mkpath(receiptDirectory));
    const QByteArray receiptBytes = compact(receipt);
    writeBytes(QDir(receiptDirectory).filePath(QStringLiteral("a.receipt.json")),
               receiptBytes);
    FrontierExactReceiptDirectoryIndex receiptIndex({candidateMirror});
    const FrontierExactReceiptDirectoryScan firstReceiptScan =
        receiptIndex.scan(receiptDirectory);
    assert(firstReceiptScan.filesDiscovered == 1);
    assert(firstReceiptScan.hashedFiles == 1 && firstReceiptScan.parsedFiles == 1);
    assert(firstReceiptScan.added.size() == 1 && firstReceiptScan.inventoryCount == 1);
    const FrontierExactReceiptDirectoryScan unchangedReceiptScan =
        receiptIndex.scan(receiptDirectory);
    assert(unchangedReceiptScan.filesDiscovered == 1);
    assert(unchangedReceiptScan.unchangedFiles == 1);
    assert(unchangedReceiptScan.hashedFiles == 0 && unchangedReceiptScan.parsedFiles == 0);
    assert(unchangedReceiptScan.added.isEmpty() && unchangedReceiptScan.inventoryCount == 1);

    // A second path with identical immutable bytes incurs one hash to detect
    // the alias, but never reparses the already accepted receipt.
    writeBytes(QDir(receiptDirectory).filePath(QStringLiteral("b.receipt.json")),
               receiptBytes);
    const FrontierExactReceiptDirectoryScan duplicateReceiptScan =
        receiptIndex.scan(receiptDirectory);
    assert(duplicateReceiptScan.filesDiscovered == 2);
    assert(duplicateReceiptScan.unchangedFiles == 1);
    assert(duplicateReceiptScan.hashedFiles == 1 && duplicateReceiptScan.parsedFiles == 0);
    assert(duplicateReceiptScan.duplicateFiles == 1);
    assert(duplicateReceiptScan.added.isEmpty() && duplicateReceiptScan.inventoryCount == 1);

    writeBytes(QDir(receiptDirectory).filePath(QStringLiteral("partial.receipt.json")),
               QByteArrayLiteral("{\"schema\":"));
    const FrontierExactReceiptDirectoryScan partialReceiptScan =
        receiptIndex.scan(receiptDirectory);
    assert(partialReceiptScan.hashedFiles == 1 && partialReceiptScan.parsedFiles == 1);
    assert(partialReceiptScan.rejectedFiles == 1);
    const FrontierExactReceiptDirectoryScan unchangedPartialScan =
        receiptIndex.scan(receiptDirectory);
    assert(unchangedPartialScan.unchangedFiles == 3);
    assert(unchangedPartialScan.hashedFiles == 0 && unchangedPartialScan.parsedFiles == 0);

    std::cout << "HIGHBIT_SEGMENTED_V2/WORDMASK_V4_ROUTE=PASS "
                 "RUNNING_HEARTBEAT_NEVER_SYNTHESIZES_GAP=PASS "
                 "RECEIPT_SOURCE_LINE_SHA_BOUND DISCOVERY_UTC_IMMUTABLE "
                 "VERIFIED_UTC_SEPARATE GPU/RUN/GEOMETRY_PROVENANCE=PASS "
                 "VERIFIER_V2_STRICT_READY_2/2_TOTAL_13/13=PASS "
                 "RECEIPT_INDEX_UNCHANGED_HASH0_PARSE0 DUPLICATE_PARSE0=PASS\n";
    return 0;
}
