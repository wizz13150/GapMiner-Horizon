#include "benchmark_workspace.h"

#include <QApplication>
#include <QFile>
#include <QTemporaryDir>

#include <cassert>

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    QString error;
    BenchmarkDevice native{"gpu-1", "GPU", "RTX 3090", "cuda", "abc"};
    BenchmarkRequest request{native, 768, BenchmarkProfile::PrpPrimitive, 1, 0, 1};
    assert(BenchmarkWorkspace::validateRequest(request, error));
    request.bits = 320;
    assert(!BenchmarkWorkspace::validateRequest(request, error));
    request.bits = 768;
    request.profile = BenchmarkProfile::EndToEndGapPair;
    assert(!BenchmarkWorkspace::validateRequest(request, error));
    request.profile = BenchmarkProfile::PrpPrimitive;

    BenchmarkResult result;
    result.receiptId = "receipt";
    result.request = request;
    result.observedUtc = QDateTime::currentDateTimeUtc();
    result.prpsPerSecond = 2.0;
    result.wallSeconds = 0.1;
    result.correctness = true;
    assert(BenchmarkWorkspace::validateResult(result, error));
    result.pairsPerSecond = 7.0;
    assert(!BenchmarkWorkspace::validateResult(result, error));
    result.pairsPerSecond.reset();
    result.joulesPerPair = 1.0;
    assert(!BenchmarkWorkspace::validateResult(result, error));
    result.joulesPerPair.reset();
    result.wallSeconds = 0.0;
    assert(!BenchmarkWorkspace::validateResult(result, error));

    BenchmarkDevice c3b{"gpu-1", "GPU", "RTX 3090 · C3b", "rns", "def",
                        QLatin1String(BENCHMARK_CONTRACT_RNS_C3B)};
    BenchmarkRequest c3bRequest{c3b, 768, BenchmarkProfile::MicroArithmetic, 20, 0, 1};
    assert(BenchmarkWorkspace::validateRequest(c3bRequest, error));
    BenchmarkResult c3bResult;
    c3bResult.receiptId = "c3b-receipt";
    c3bResult.request = c3bRequest;
    c3bResult.observedUtc = QDateTime::currentDateTimeUtc();
    c3bResult.operationsPerSecond = 125000.0;
    c3bResult.operationsUnit = "target Montgomery/s";
    c3bResult.baselineNsPerOperation = 170000.0;
    c3bResult.candidateNsPerOperation = 8000.0;
    c3bResult.speedupRatio = 21.25;
    c3bResult.wallSeconds = 23.0;
    c3bResult.correctness = true;
    assert(BenchmarkWorkspace::validateResult(c3bResult, error));
    c3bResult.prpsPerSecond = 1.0;
    assert(!BenchmarkWorkspace::validateResult(c3bResult, error));

    BenchmarkDevice cpu{"cpu-1", "CPU", "CPU", "crt", "abc"};
    BenchmarkRequest cpuRequest{cpu, 768, BenchmarkProfile::PrpPrimitive, 1, 0, 1};
    assert(BenchmarkWorkspace::validateRequest(cpuRequest, error));
    cpuRequest.warmupSeconds = 1;
    assert(!BenchmarkWorkspace::validateRequest(cpuRequest, error));
    cpuRequest.warmupSeconds = 0;
    cpuRequest.repetitions = 2;
    assert(!BenchmarkWorkspace::validateRequest(cpuRequest, error));

    QTemporaryDir temporary;
    BenchmarkWorkspace workspace;
    workspace.setDevices({native});
    workspace.setCallbacks([](const BenchmarkRequest&, QString&) { return true; }, [] {});
    assert(workspace.requestStart(error));
    result.wallSeconds = 0.1;
    assert(workspace.completeFromBackend(result, error));
    const QString json = temporary.filePath("out.json");
    assert(workspace.exportJsonCreateOnly(json, error));
    assert(!workspace.exportJsonCreateOnly(json, error));
    QFile invalid(temporary.filePath("bad.json"));
    assert(invalid.open(QIODevice::WriteOnly));
    invalid.write("{}");
    invalid.close();
    assert(!workspace.importReceipt(invalid.fileName(), error));
    return 0;
}
