#include "legacy_benchmark_runner.h"

#include <QApplication>
#include <QCryptographicHash>
#include <QEventLoop>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QDir>
#include <QTemporaryDir>
#include <QTimer>

#include <cassert>

namespace {
BenchmarkRequest CpuRequest(BenchmarkProfile profile = BenchmarkProfile::PrpPrimitive) {
    return BenchmarkRequest{{"cpu-1", "CPU", "test cpu", "crt", "device-sha"},
                            768, profile, 1, 0, 1};
}

BenchmarkRequest GpuRequest() {
    return BenchmarkRequest{{"GPU-11111111-2222-3333-4444-555555555555", "GPU", "test gpu", "cuda", "device-sha"},
                            768, BenchmarkProfile::PrpPrimitive, 1, 0, 1};
}

BenchmarkRequest C3bRequest() {
    return BenchmarkRequest{{"GPU-11111111-2222-3333-4444-555555555555", "GPU",
                             "test gpu C3b", "rns", "device-sha",
                             QLatin1String(BENCHMARK_CONTRACT_RNS_C3B)},
                            768, BenchmarkProfile::MicroArithmetic, 20, 0, 1};
}

QString FileHash(const QString& path) {
    QFile file(path);
    assert(file.open(QIODevice::ReadOnly));
    QCryptographicHash hash(QCryptographicHash::Sha256);
    assert(hash.addData(&file));
    return QString::fromLatin1(hash.result().toHex());
}
}

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QString error;

    const auto cpu = LegacyBenchmarkRunner::parseCpuSummary(
        CpuRequest(), QByteArrayLiteral(
            "benchmark complete: shift=512 seconds=2.500 physical_fermat_tests_s=1234.5 "
            "valid_gap_intervals_s=4.25"), error);
    assert(cpu && cpu->prpsPerSecond == 1234.5 && !cpu->pairsPerSecond);
    const auto cpuE2e = LegacyBenchmarkRunner::parseCpuSummary(
        CpuRequest(BenchmarkProfile::EndToEndGapPair), QByteArrayLiteral(
            "seconds=2.5 physical_fermat_tests_s=1234 valid_gap_intervals_s=4.25"), error);
    assert(!cpuE2e); // no current backend exposes complete p->q pairs
    BenchmarkRequest cpuWarmup = CpuRequest();
    cpuWarmup.warmupSeconds = 1;
    assert(!BenchmarkWorkspace::validateRequest(cpuWarmup, error));
    assert(!LegacyBenchmarkRunner::parseCpuSummary(
        CpuRequest(), QByteArrayLiteral("seconds=2.5 valid_gap_intervals_s=4"), error));

    const auto gpu = LegacyBenchmarkRunner::parseGpuBenchmarkJson(
        GpuRequest(), QByteArrayLiteral(
            "GAPMINER_PIPELINE_JSON {\"schema\":\"gapminer-gpu-pipeline-v3\","
            "\"benchmark_level\":\"native_pipeline\",\"mode\":\"gpu-crt\","
            "\"device\":{\"uuid\":\"GPU-11111111-2222-3333-4444-555555555555\"},"
            "\"work\":{\"shift\":512,\"bigint_bits\":768},"
            "\"summary\":{\"mean_real_fermat_tests_per_second\":98765.25},"
            "\"correctness\":{\"passed\":true}}"), 2.0, error);
    assert(gpu && gpu->prpsPerSecond == 98765.25 && gpu->correctness && *gpu->correctness);
    assert(!gpu->pairsPerSecond);
    assert(!LegacyBenchmarkRunner::parseGpuBenchmarkJson(
        GpuRequest(), QByteArrayLiteral(
            "{\"schema\":\"gapminer-gpu-pipeline-v3\",\"benchmark_level\":\"native_pipeline\","
            "\"mode\":\"gpu-crt\",\"device\":{\"uuid\":\"GPU-11111111-2222-3333-4444-555555555555\"},"
            "\"work\":{\"shift\":512,\"bigint_bits\":768},"
            "\"summary\":{\"mean_real_fermat_tests_per_second\":98765},"
            "\"correctness\":false}"), 1.0, error));

    const auto c3b = LegacyBenchmarkRunner::parseRnsC3bSummary(
        C3bRequest(), QByteArrayLiteral(
            "E03D_RNS_CUDA_C3B status=EXACT_PASS_HOT8_SHOOTOUT "
            "device_uuid=GPU-11111111-2222-3333-4444-555555555555 "
            "serial_ns_per_target_mont=170000 parallel_ns_per_target_mont=8000 "
            "serial_over_parallel_ratio=21.25 generated_per_leg=49696 "
            "terminal_per_leg=49696 terminal_checks_per_leg=808 "
            "host_padding_nonzero=0 same_work=1 trace_writes=0 fingerprint_writes=0 "
            "exact_claim=1 micro_arithmetic_claim=1 prp_claim=0 miner_e2e_claim=0 promotion=0"),
        23.0, error);
    assert(c3b && c3b->correctness && *c3b->correctness &&
           c3b->speedupRatio == 21.25 && !c3b->prpsPerSecond &&
           c3b->operationsUnit == QStringLiteral("target Montgomery/s"));

    // Receipt roots and parser tests are intentionally offline; no GPU or
    // network process is required to exercise the backend contract.
    QTemporaryDir temp;
    assert(temp.isValid());

    // End-to-end process/receipt smoke using a deterministic fake executable.
    // The same QProcess path is used by the packaged binaries; this keeps the
    // test independent of CUDA while still exercising launch, capture,
    // timeout bounds, and create-only receipt persistence.
    const QString fakePath = temp.filePath(QStringLiteral("fake-benchmark.cmd"));
    QFile fake(fakePath);
    assert(fake.open(QIODevice::WriteOnly | QIODevice::NewOnly));
    fake.write("@echo off\r\necho seconds=0.1 physical_fermat_tests_s=42 valid_gap_intervals_s=3\r\necho GAPMINER_BENCH_JSON {\"mean_fermat_tests_per_second\":84,\"correctness\":true}\r\n");
    fake.close();
    const QString crtPath = temp.filePath(QStringLiteral("m22.crt"));
    QFile crt(crtPath);
    assert(crt.open(QIODevice::WriteOnly | QIODevice::NewOnly));
    crt.write("M22 TEST CORPUS\n");
    crt.close();
    LegacyBenchmarkRunnerConfig config{fakePath, fakePath, crtPath, temp.path(), 2, 250};
    LegacyBenchmarkRunner runner(config);
    BenchmarkRequest executedCpuRequest = CpuRequest();
    executedCpuRequest.device.hash = FileHash(fakePath);
    bool completed = false;
    QString failure;
    runner.setCallbacks([&](const BenchmarkResult& result, const QString& receipt) {
        completed = result.prpsPerSecond == 42.0 && !result.pairsPerSecond;
        assert(QFileInfo::exists(QDir(receipt).filePath(QStringLiteral("manifest.json"))));
        BenchmarkWorkspace imported;
        imported.setDevices({executedCpuRequest.device});
        QString importError;
        assert(imported.importReceipt(QDir(receipt).filePath(QStringLiteral("result.json")), importError));
        assert(imported.history().size() == 1 && !imported.history().constFirst().pairsPerSecond);
    }, [&](const QString& reason, const QString&) { failure = reason; });
    assert(runner.start(executedCpuRequest, error));
    QEventLoop wait;
    QTimer::singleShot(3000, &wait, &QEventLoop::quit);
    while (runner.isRunning() && failure.isEmpty() && !completed) wait.processEvents(QEventLoop::AllEvents, 50);
    wait.quit();
    assert(failure.isEmpty() && completed);

    const QString slowPath = temp.filePath(QStringLiteral("slow-benchmark.cmd"));
    QFile slow(slowPath);
    assert(slow.open(QIODevice::WriteOnly | QIODevice::NewOnly));
    slow.write("@echo off\r\nping -n 5 127.0.0.1 >nul\r\necho seconds=4 physical_fermat_tests_s=1\r\n");
    slow.close();
    LegacyBenchmarkRunnerConfig cancelConfig{slowPath, slowPath, crtPath, temp.path(), 2, 100};
    LegacyBenchmarkRunner cancelRunner(cancelConfig);
    BenchmarkRequest cancelledCpuRequest = CpuRequest();
    cancelledCpuRequest.device.hash = FileHash(slowPath);
    QString cancelFailure;
    cancelRunner.setCallbacks({}, [&](const QString& reason, const QString&) { cancelFailure = reason; });
    assert(cancelRunner.start(cancelledCpuRequest, error));
    QTimer::singleShot(50, &cancelRunner, [&cancelRunner] { cancelRunner.stop(); });
    QElapsedTimer cancelWait;
    cancelWait.start();
    while (cancelRunner.isRunning() && cancelWait.elapsed() < 3000)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 50);
    assert(cancelFailure == QStringLiteral("benchmark stopped by user"));
    return 0;
}
