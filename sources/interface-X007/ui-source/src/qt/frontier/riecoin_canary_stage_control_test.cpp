#include "riecoin_canary_stage_control.h"

#include <QFile>
#include <QJsonDocument>

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
unsigned checks = 0;
void check(bool condition, const char* message)
{
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

QString argument(const QStringList& arguments, const QString& name)
{
    check(arguments.count(name) == 1, "argument occurs exactly once");
    const auto index = arguments.indexOf(name);
    check(index >= 0 && index + 1 < arguments.size(), "argument has a value");
    return arguments.at(index + 1);
}

QStringList baselineArguments(bool canary, int limit = 1)
{
    const int seconds = canary ? 30 : 3600;
    const qulonglong batches = canary ? 131072ULL : 15728640ULL;
    return {QStringLiteral("--live"),
            QStringLiteral("--config"), QStringLiteral("fixture-config"),
            QStringLiteral("--stage-exe"), QStringLiteral("fixture-stage"),
            QStringLiteral("--live-state"), QStringLiteral("fixture-state"),
            QStringLiteral("--control-token"), QStringLiteral("fixture-token"),
            QStringLiteral("--positions"), canary ? QStringLiteral("524288") : QStringLiteral("262144"),
            QStringLiteral("--primorial-number"), QStringLiteral("114"),
            QStringLiteral("--primorial-offset"), QStringLiteral("114023297140211"),
            QStringLiteral("--difficulty-offset"), QStringLiteral("0"),
            QStringLiteral("--device"), QStringLiteral("0"),
            QStringLiteral("--factor-origin"), QStringLiteral("0"),
            QStringLiteral("--production-session-seconds"), QString::number(seconds),
            QStringLiteral("--production-max-batches"), QString::number(batches),
            QStringLiteral("--live-stage-limit"), canary ? QString::number(limit) : QStringLiteral("0"),
            QStringLiteral("--rejected-audit-per-stage"), QStringLiteral("8")};
}

QStringList actualArguments(const RiecoinCanaryStageControl& control, bool canary)
{
    return control.auxiliaryArguments(QStringLiteral("fixture-config"), QStringLiteral("fixture-stage"),
        QStringLiteral("fixture-state"), QStringLiteral("fixture-token"), canary, 262144);
}

void testParsingAndArguments()
{
    RiecoinCanaryStageControl control;
    int limit = 6;
    check(RiecoinCanaryStageControl::parseLimit({}, limit) && limit == 1,
          "absent stage_limit is one, not a previous six");
    control.selectCanary(false);
    check(actualArguments(control, true) == baselineArguments(true), "legacy canary argument vector unchanged");
    check(actualArguments(control, false) == baselineArguments(false), "Silver uses the matched long reservation");
    check(control.watchdogMs() == 150000, "legacy one-stage watchdog unchanged");
    for (int requested = 1; requested <= 10; ++requested) {
        const auto json = QByteArray("{\"stage_limit\":") + QByteArray::number(requested) + '}';
        const auto command = QJsonDocument::fromJson(json).object();
        check(RiecoinCanaryStageControl::parseLimit(command, limit) && limit == requested,
              "bounded integer JSON accepted");
        check(control.queueLimit(limit), "accepted limit queued");
        control.resetActive(); // Silver drain/restart boundary, pending must survive
        control.selectCanary(true);
        const auto arguments = actualArguments(control, true);
        check(arguments == baselineArguments(true, requested), "complete real argument vector");
        const auto ack = RiecoinCanaryStageControl::limitForAck(true, limit);
        check(ack.isDouble() && ack.toInt() == argument(arguments, QStringLiteral("--live-stage-limit")).toInt(),
              "ACK matches actual backend stage limit");
        check(control.watchdogMs() == requested * 150000, "watchdog proportional without overflow");
        check(RiecoinCanaryStageControl::watchdogForAck(true, limit).toInt() == control.watchdogMs(),
              "ACK matches actual watchdog");
        check(argument(arguments, QStringLiteral("--positions")) == QStringLiteral("524288"),
              "canary positions preserved");
        check(argument(arguments, QStringLiteral("--production-session-seconds")) == QStringLiteral("30"),
              "thirty seconds per stage preserved");
        check(actualArguments(control, false) == baselineArguments(false), "Silver cannot inherit a canary limit");
        control.resetActive();
        check(control.activeLimit() == 1, "finished canary resets active limit");
        control.selectCanary(false);
        check(control.activeLimit() == 1 && control.watchdogMs() == 150000,
              "next environment canary is one stage");
        control.selectCanary(true);
        check(control.activeLimit() == 1, "pending value was consumed, not retained");
    }
    for (const auto& token : {QByteArray("null"), QByteArray("true"), QByteArray("false"),
             QByteArray("\"6\""), QByteArray("\"1\""), QByteArray("[]"), QByteArray("{}"),
             QByteArray("0"), QByteArray("-1"), QByteArray("11"), QByteArray("2147483647"),
             QByteArray("1.5"), QByteArray("9.999999"), QByteArray("1.0000000000000002")}) {
        const auto command = QJsonDocument::fromJson(QByteArray("{\"stage_limit\":") + token + '}').object();
        limit = 6;
        const bool valid = RiecoinCanaryStageControl::parseLimit(command, limit);
        check(!valid && limit == 1, "invalid JSON value rejected with no residual six");
        check(RiecoinCanaryStageControl::limitForAck(valid, limit).isNull(), "invalid limit ACK is null");
        check(RiecoinCanaryStageControl::watchdogForAck(valid, limit).isNull(), "invalid watchdog ACK is null");
    }
    for (const double number : {std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        check(!RiecoinCanaryStageControl::parseLimit({{QStringLiteral("stage_limit"), number}}, limit),
              "nonfinite limit rejected");
    }
    for (const auto& token : {QByteArray("1.0"), QByteArray("6e0"), QByteArray("10.0")}) {
        check(RiecoinCanaryStageControl::parseLimit(
                  QJsonDocument::fromJson(QByteArray("{\"stage_limit\":") + token + '}').object(), limit),
              "integral JSON number notation accepted");
    }
    check(!control.queueLimit(0) && !control.queueLimit(11), "invalid pending state cannot be stored");
    check(RiecoinCanaryStageControl::watchdogForLimit(0) == 0 &&
          RiecoinCanaryStageControl::watchdogForLimit(11) == 0, "invalid watchdog request not clamped");
    check(control.queueLimit(6), "six-stage pending request");
    control.cancelPending(); // drain write, hash recheck, or handoff failure
    control.selectCanary(true);
    check(control.activeLimit() == 1, "cancelled request cannot leak its six-stage limit");
    check(control.queueLimit(6), "six-stage request before default next request");
    control.selectCanary(true);
    control.resetActive();
    check(RiecoinCanaryStageControl::parseLimit({}, limit) && control.queueLimit(limit),
          "backward-compatible following control request");
    control.selectCanary(true);
    check(actualArguments(control, true) == baselineArguments(true), "next absent limit returns to one");
}

void testSessionLengthRouting()
{
    RiecoinCanaryStageControl control;
    for (int seconds=30; seconds<=120; ++seconds) {
        int parsed=120;
        check(RiecoinCanaryStageControl::parseSessionSeconds(
            {{QStringLiteral("measured_seconds"),seconds}},parsed) && parsed==seconds,
            "explicit integral session length parsed");
        for (int limit=1; limit<=10; ++limit) {
            check(control.queueLimit(limit,parsed), "count and session budget queued");
            control.resetActive();
            control.selectCanary(true);
            auto expected=baselineArguments(true,limit);
            expected[expected.indexOf(QStringLiteral("--production-session-seconds"))+1]=QString::number(seconds);
            expected[expected.indexOf(QStringLiteral("--production-max-batches"))+1]=
                QString::number(RiecoinCanaryStageControl::productionMaxBatchesForSeconds(seconds));
            check(actualArguments(control,true)==expected,
                  "requested duration and its factor reservation scale together");
            check(control.activeSessionSeconds()==seconds && control.watchdogMs()==(seconds+120)*1000*limit,
                  "active duration and bounded deadline match request");
            check(RiecoinCanaryStageControl::watchdogForAck(true,limit,seconds).toInt()==control.watchdogMs(),
                  "duration-aware ACK matches actual watchdog");
            check(actualArguments(control,false)==baselineArguments(false), "Silver never inherits duration");
            control.selectCanary(true);
            check(control.activeSessionSeconds()==30 && control.activeLimit()==1,
                  "duration and count consumed exactly once");
        }
    }
    for (const auto& token : {QByteArray("null"),QByteArray("true"),QByteArray("\"60\""),
             QByteArray("[]"),QByteArray("{}"),QByteArray("0"),QByteArray("29"),
             QByteArray("121"),QByteArray("-1"),QByteArray("60.5"),QByteArray("1e12")}) {
        int seconds=120;
        check(!RiecoinCanaryStageControl::parseSessionSeconds(QJsonDocument::fromJson(
            QByteArray("{\"measured_seconds\":")+token+'}').object(),seconds) && seconds==30,
            "invalid session rejected without inheriting previous duration");
    }
    int seconds=120;
    check(!RiecoinCanaryStageControl::parseSessionSeconds({},seconds) && seconds==30,
          "missing explicit duration rejected");
    for (const int bad : {-1,0,29,121,2147483647}) {
        check(!control.queueLimit(2,bad), "invalid duration cannot enter pending state");
        check(RiecoinCanaryStageControl::watchdogForLimit(2,bad)==0 &&
              RiecoinCanaryStageControl::watchdogForAck(true,2,bad).isNull(), "invalid watchdog is not clamped");
    }
    check(control.queueLimit(2,120), "queue long session before cancellation");
    control.cancelPending(); control.selectCanary(true);
    check(control.activeSessionSeconds()==30 && actualArguments(control,true)==baselineArguments(true),
          "failed handoff restores old duration");
    check(control.queueLimit(2,120), "queue long session before environment canary");
    control.selectCanary(false);
    check(control.activeSessionSeconds()==30, "environment canary never adopts pending budget");
}

void testRealWorkspaceRouting(const QString& sourcePath)
{
    QFile sourceFile(sourcePath);
    check(sourceFile.open(QIODevice::ReadOnly), "read real Horizon source only");
    check(sourceFile.size() < 512 * 1024, "source contract read bounded");
    const QString source = QString::fromUtf8(sourceFile.readAll());
    const auto controllerStart = source.indexOf(QStringLiteral("connect(canaryControl,&QTimer::timeout"));
    const auto controllerEnd = source.indexOf(QStringLiteral("canaryControl->start();"), controllerStart);
    check(controllerStart >= 0 && controllerEnd > controllerStart, "real control callback located");
    const auto controller = source.mid(controllerStart, controllerEnd - controllerStart);
    const auto parsed = controller.indexOf(QStringLiteral("RiecoinCanaryStageControl::parseLimit(command,stageLimit)"));
    const auto validated = controller.indexOf(QStringLiteral("const bool valid=backendValid && stageLimitValid &&"));
    const auto rejected = controller.indexOf(QStringLiteral("if(!valid)"));
    const auto queued = controller.indexOf(QStringLiteral("m_auxCanaryStageControl.queueLimit(stageLimit,sessionSeconds)"));
    const auto drained = controller.indexOf(QStringLiteral("QSaveFile stopFile(m_auxStopPath)"));
    check(parsed >= 0 && validated > parsed && rejected > validated && queued > rejected && drained > queued,
          "real validation/rejection precedes queue and Silver drain");
    check(controller.contains(QStringLiteral("RiecoinCanaryStageControl::limitForAck(stageLimitValid,stageLimit)")) &&
          controller.contains(QStringLiteral("RiecoinCanaryStageControl::watchdogForAck(stageLimitValid&&sessionValid,stageLimit,sessionSeconds)")),
          "real ACK uses tested normalization");
    check(controller.contains(QStringLiteral("parseSessionSeconds(command,sessionSeconds)")) &&
          controller.contains(QStringLiteral("const bool valid=backendValid && stageLimitValid && sessionValid &&")),
          "real admission requires tested duration parser before changing runtime");
    check(controller.contains(QStringLiteral("RiecoinCanaryStageControl::parseBackend(command,backendPath,backendSha)")) &&
          controller.contains(QStringLiteral("sha256File(backendPath).compare(backendSha,Qt::CaseInsensitive)==0")),
          "canary backend is parsed and hash-verified before admission");
    check(controller.contains(QStringLiteral("m_auxCanaryStageControl.cancelPending()")), "failed drain clears pending budget");
    for (const auto* required : {"RIECOIN_AUXILIARY_GPU_UUID", "C:/Gapcoin/stage/", "riecoin-rlow-e2e",
                                "524288", "measured_seconds", "sha256File(path)", "sha.size()==64"})
        check(controller.contains(QString::fromLatin1(required)), "existing admission guard preserved");

    const auto auxiliaryStart = source.indexOf(QStringLiteral("void RiecoinCudaWorkspace::startAuxiliaryProof("));
    const auto auxiliaryEnd = source.indexOf(QStringLiteral("bool RiecoinCudaWorkspace::persistInflightIntent()"), auxiliaryStart);
    check(auxiliaryStart >= 0 && auxiliaryEnd > auxiliaryStart, "real auxiliary launch located");
    const auto auxiliary = source.mid(auxiliaryStart, auxiliaryEnd - auxiliaryStart);
    check(auxiliary.contains(QStringLiteral("m_auxProcess->setArguments(m_auxCanaryStageControl.auxiliaryArguments(")),
          "actual QProcess consumes tested argument builder");
    check(auxiliary.contains(QStringLiteral("if (m_auxCanary && !RiecoinCanaryStageControl::bindSessionReservation(")),
          "reservation uses active canary session, never changes Silver config");
    check(auxiliary.indexOf(QStringLiteral("bindSessionReservation(")) <
          auxiliary.indexOf(QStringLiteral("QSaveFile savedConfig(configPath)")),
          "reservation is bound before per-device config publication and launch");
    check(auxiliary.contains(QStringLiteral("m_auxCanaryStageControl.activeSessionSeconds()")),
          "CLI and reservation share the same parsed duration");
    check(auxiliary.count(QStringLiteral("m_auxProcess->start();")) == 1,
          "one backend launch, not one root/UI launch per stage");
    check(auxiliary.contains(QStringLiteral("m_auxCanaryStageControl.selectCanary(pendingControl)")),
          "actual launch consumes pending limit once");
    check(auxiliary.contains(QStringLiteral("m_auxCanaryStageControl.resetActive()")) &&
          auxiliary.contains(QStringLiteral("m_auxCanaryStageControl.cancelPending()")),
          "launch reset and failed hash clear routed");
    check(auxiliary.contains(QStringLiteral("QTimer::singleShot(m_auxCanaryStageControl.watchdogMs(),this,[this,generation]")),
          "actual watchdog consumes tested proportional budget");
    check(auxiliary.contains(QStringLiteral("m_auxGeneration==generation")) &&
          auxiliary.count(QStringLiteral("m_auxProcess->kill();")) == 1,
          "existing generation guard and stop mechanism retained");
    for (const auto* required : {"RIECOIN_AUXILIARY_GPU_UUID", "RIECOIN_AUXILIARY_GPU_PCI",
                                "CUDA_VISIBLE_DEVICES", "m_auxGpuUuid", "sha256File(candidate)"})
        check(auxiliary.contains(QString::fromLatin1(required)), "auxiliary identity/hash isolation retained");
    check(source.count(QStringLiteral(".auxiliaryArguments(")) == 1,
          "new routing used only by auxiliary3090, never primary3060");

    const auto finishStart = source.indexOf(QStringLiteral("void RiecoinCudaWorkspace::finishAuxiliaryProof("));
    const auto finishEnd = source.indexOf(QStringLiteral("void RiecoinCudaWorkspace::persistActiveInterruption()"), finishStart);
    const auto finish = source.mid(finishStart, finishEnd - finishStart);
    check(finishStart >= 0 && finishEnd > finishStart, "real auxiliary completion located");
    check(finish.contains(QStringLiteral("m_auxCanaryStageControl.resetActive()")) &&
          finish.contains(QStringLiteral("m_auxCanaryStageControl.cancelPending()")),
          "completion and blocked handoff reset budgets");
    check(finish.contains(QStringLiteral("HORIZON_RIECOIN_CANARY_ROLLBACK")) &&
          finish.contains(QStringLiteral("networkGate.verified()")) &&
          finish.contains(QStringLiteral("handoffGate.verified()")),
          "existing ACK/conservation/autoSilver gates retained");
    check(finish.contains(QStringLiteral("approvedRollback=wasCanary && networkGate.safelyDrained() && journaled")),
          "drained rollback is separate from candidate promotion and preserves receipt");
    check(finish.contains(QStringLiteral("m_auxCanaryNetworkMetrics.cbegin()")) &&
          finish.contains(QStringLiteral("network_receipt")),
          "backend cumulative network receipt retained without per-stage replacement");
}
} // namespace

void testReservationSessionBinding()
{
    const QString sha(64, QLatin1Char('b'));
    const QString other(64, QLatin1Char('c'));
    const QString gpu = QStringLiteral("GPU-test3090");
    const QJsonObject rule{{"gpu_uuid", gpu}, {"positions", 524288},
                           {"measured_seconds", 30}, {"max_batches", 131072}};
    const QJsonObject base{{"credential_source", "unchanged"}, {"payout_label", "unchanged"},
        {"canary_reservations", QJsonObject{{sha, rule}, {other, rule}}}};
    for (int seconds = 30; seconds <= 120; ++seconds) {
        auto next = base;
        check(RiecoinCanaryStageControl::bindSessionReservation(next, sha, gpu, 524288, seconds),
              "explicit duration binds reservation");
        auto entries = next.value("canary_reservations").toObject();
        auto changed = entries.value(sha).toObject();
        check(changed.value("measured_seconds").toInt() == seconds,
              "backend geometry matches requested session");
        changed.insert("measured_seconds", 30);
        entries.insert(sha, changed);
        next.insert("canary_reservations", entries);
        check(next == base, "only selected reservation duration may change");
    }
    for (const auto& pair : QList<QPair<QString, QJsonValue>>{
            {"positions", 524287}, {"positions", "524288"},
            {"max_batches", 0}, {"max_batches", 15}, {"max_batches", 16.5},
            {"max_batches", 9007199254740992.0}, {"max_batches", 35184372088832.0},
            {"measured_seconds", 29}, {"measured_seconds", "30"}}) {
        auto malformed = rule;
        malformed.insert(pair.first, pair.second);
        QJsonObject config{{"canary_reservations", QJsonObject{{sha, malformed}}}};
        const auto before = config;
        check(!RiecoinCanaryStageControl::bindSessionReservation(config, sha, gpu, 524288, 60),
              "bad geometry or overflow rejected before backend launch");
        check(config == before, "invalid binding is atomic");
    }
    auto noChange = base;
    check(RiecoinCanaryStageControl::bindSessionReservation(noChange, sha, "GPU-other", 524288, 60)
          && noChange == base, "other GPU reservation unchanged");
    check(RiecoinCanaryStageControl::bindSessionReservation(noChange, QString(64, 'd'), gpu, 524288, 60)
          && noChange == base, "other executable retains backend default");
}

int main(int argc, char** argv)
{
    try {
        check(argc == 2, "usage: test <path-to-riecoin_cuda_workspace.cpp>");
        QString backendPath,backendSha;
        const QString digest(64,QLatin1Char('a'));
        check(RiecoinCanaryStageControl::parseBackend({},backendPath,backendSha) && backendPath.isEmpty(),"default Silver backend unchanged");
        check(!RiecoinCanaryStageControl::parseBackend({{"backend_exe","candidate"}},backendPath,backendSha),"unhashed backend rejected");
        check(!RiecoinCanaryStageControl::parseBackend({{"backend_sha256",digest}},backendPath,backendSha),"missing backend rejected");
        check(!RiecoinCanaryStageControl::parseBackend({{"backend_exe","candidate"},{"backend_sha256",QString(64,QLatin1Char('z'))}},backendPath,backendSha),"nonhex backend hash rejected");
        check(RiecoinCanaryStageControl::parseBackend({{"backend_exe","candidate"},{"backend_sha256",digest}},backendPath,backendSha) && backendPath=="candidate" && backendSha==digest,"both backend identity fields preserved");
        testParsingAndArguments();
        testSessionLengthRouting();
        testReservationSessionBinding();
        testRealWorkspaceRouting(QString::fromLocal8Bit(argv[1]));
        std::cout << "PASS riecoin_canary_stage_control checks=" << checks
                  << " valid_limits=1..10 default=1 confirmation_limit=6 watchdog6_ms=900000"
                  << " real_argument_builder=1 source_routing=1 QWidget=0 processes_started=0 GPU=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL checks=" << checks << " error=" << error.what() << '\n';
        return 1;
    }
}
