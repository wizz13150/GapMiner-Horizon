#include "benchmark_workspace.h"
#include "horizon_workspace_style.h"

#include <QComboBox>
#include <QCryptographicHash>
#include <QFile>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QPushButton>
#include <QProgressBar>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTableWidget>
#include <QVBoxLayout>

#include <array>
#include <cmath>

namespace {
QString csv(const QString& value) { QString v = value; return QStringLiteral("\"") + v.replace('"', QStringLiteral("\"\"")) + QStringLiteral("\""); }
QString idFor(const BenchmarkResult& r) {
    const QByteArray payload = r.observedUtc.toUTC().toString(Qt::ISODateWithMs).toUtf8() + '|' + r.request.device.id.toUtf8() + '|' + QByteArray::number(r.request.bits) + '|' + QByteArray::number(r.wallSeconds, 'g', 17);
    return QString::fromLatin1(QCryptographicHash::hash(payload, QCryptographicHash::Sha256).toHex());
}
QJsonObject resultJson(const BenchmarkResult& r) {
    QJsonObject o{{"receipt_id", r.receiptId}, {"observed_utc", r.observedUtc.toUTC().toString(Qt::ISODateWithMs)}, {"bits", r.request.bits}, {"profile", BenchmarkWorkspace::profileLabel(r.request.profile)}, {"duration_seconds", r.request.durationSeconds}, {"warmup_seconds", r.request.warmupSeconds}, {"repetitions", r.request.repetitions}, {"device_id", r.request.device.id}, {"device_kind", r.request.device.kind}, {"device_name", r.request.device.name}, {"backend", r.request.device.backend}, {"contract", r.request.device.contract}, {"hash", r.request.device.hash}, {"wall_seconds", r.wallSeconds}};
    if (r.prpsPerSecond) o["prps_per_second"] = *r.prpsPerSecond;
    if (r.operationsPerSecond) o["operations_per_second"] = *r.operationsPerSecond;
    if (!r.operationsUnit.isEmpty()) o["operations_unit"] = r.operationsUnit;
    if (r.baselineNsPerOperation) o["baseline_ns_per_operation"] = *r.baselineNsPerOperation;
    if (r.candidateNsPerOperation) o["candidate_ns_per_operation"] = *r.candidateNsPerOperation;
    if (r.speedupRatio) o["speedup_ratio"] = *r.speedupRatio;
    if (r.pairsPerSecond) o["pairs_per_second"] = *r.pairsPerSecond;
    if (r.joulesPerPair) o["joules_per_pair"] = *r.joulesPerPair;
    if (r.correctness) o["correctness"] = *r.correctness;
    return o;
}
bool resultFromJson(const QJsonObject& o, BenchmarkResult& r, QString& error) {
    const QStringList required{"receipt_id","observed_utc","bits","profile","duration_seconds","warmup_seconds","repetitions","device_id","device_kind","device_name","backend","contract","hash","wall_seconds"};
    for (const auto& k : required) if (!o.contains(k)) { error = QStringLiteral("receipt missing %1").arg(k); return false; }
    auto number = [&o, &error](const char* k, double& v) { if (!o.value(k).isDouble() || !std::isfinite(v = o.value(k).toDouble())) { error = QStringLiteral("invalid %1").arg(QString::fromLatin1(k)); return false; } return true; };
    const QString profile = o.value("profile").toString();
    if (profile != QStringLiteral("PRP PRIMITIVE") && profile != QStringLiteral("E2E GAP-PAIR") && profile != QStringLiteral("MICRO ARITHMETIC")) { error = QStringLiteral("invalid profile"); return false; }
    r.receiptId=o.value("receipt_id").toString(); r.observedUtc=QDateTime::fromString(o.value("observed_utc").toString(), Qt::ISODateWithMs).toUTC();
    r.request.bits=o.value("bits").toInt(); r.request.profile=profile==QStringLiteral("E2E GAP-PAIR") ? BenchmarkProfile::EndToEndGapPair : (profile==QStringLiteral("MICRO ARITHMETIC") ? BenchmarkProfile::MicroArithmetic : BenchmarkProfile::PrpPrimitive);
    r.request.durationSeconds=o.value("duration_seconds").toInt(); r.request.warmupSeconds=o.value("warmup_seconds").toInt(); r.request.repetitions=o.value("repetitions").toInt();
    r.request.device={o.value("device_id").toString(),o.value("device_kind").toString(),o.value("device_name").toString(),o.value("backend").toString(),o.value("hash").toString(),o.value("contract").toString()};
    if (o.contains("pairs_per_second")) { double pairs; if (!number("pairs_per_second", pairs)) return false; r.pairsPerSecond = pairs; }
    double scalar = 0.0;
    if (o.contains("prps_per_second")) { if (!number("prps_per_second", scalar)) return false; r.prpsPerSecond=scalar; }
    if (o.contains("operations_per_second")) { if (!number("operations_per_second", scalar)) return false; r.operationsPerSecond=scalar; }
    r.operationsUnit=o.value("operations_unit").toString();
    if (o.contains("baseline_ns_per_operation")) { if (!number("baseline_ns_per_operation", scalar)) return false; r.baselineNsPerOperation=scalar; }
    if (o.contains("candidate_ns_per_operation")) { if (!number("candidate_ns_per_operation", scalar)) return false; r.candidateNsPerOperation=scalar; }
    if (o.contains("speedup_ratio")) { if (!number("speedup_ratio", scalar)) return false; r.speedupRatio=scalar; }
    if (!number("wall_seconds",r.wallSeconds)) return false;
    if (o.contains("joules_per_pair")) { double j; if (!number("joules_per_pair",j)) return false; r.joulesPerPair=j; }
    if (o.contains("correctness")) {
        if (!o.value("correctness").isBool()) { error = QStringLiteral("invalid correctness"); return false; }
        r.correctness = o.value("correctness").toBool();
    }
    return BenchmarkWorkspace::validateResult(r,error);
}
}

BenchmarkWorkspace::BenchmarkWorkspace(QWidget* parent) : QWidget(parent) {
    setObjectName(QStringLiteral("benchmarkWorkspace"));
    setAttribute(Qt::WA_StyledBackground, true);
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(26, 20, 26, 22);
    root->setSpacing(12);

    auto* hero = new QFrame(this);
    hero->setObjectName(QStringLiteral("labHero"));
    auto* heroLayout = new QVBoxLayout(hero);
    heroLayout->setContentsMargins(20, 15, 20, 15);
    heroLayout->setSpacing(3);
    auto* eyebrow = new QLabel(QStringLiteral("HARDWARE LAB · p  ─────  Δ  ─────  q"), hero);
    eyebrow->setObjectName(QStringLiteral("labEyebrow"));
    auto* title = new QLabel(QStringLiteral("BENCHMARK CONSTELLATION"), hero);
    title->setObjectName(QStringLiteral("labTitle"));
    auto* subtitle = new QLabel(QStringLiteral(
        "One device, one exact scale and one receipt at a time. "
        "No synthetic throughput and no cross-scale extrapolation."), hero);
    subtitle->setObjectName(QStringLiteral("labSubtitle"));
    subtitle->setWordWrap(true);
    heroLayout->addWidget(eyebrow);
    heroLayout->addWidget(title);
    heroLayout->addWidget(subtitle);
    root->addWidget(hero);

    auto* experimentRow = new QHBoxLayout;
    experimentRow->setSpacing(12);
    auto* experiment = new QFrame(this);
    experiment->setObjectName(QStringLiteral("labCard"));
    auto* experimentLayout = new QGridLayout(experiment);
    experimentLayout->setContentsMargins(18, 14, 18, 16);
    experimentLayout->setHorizontalSpacing(12);
    experimentLayout->setVerticalSpacing(8);
    auto* experimentTitle = new QLabel(QStringLiteral("01 · COMPOSE AN EXACT RUN"), experiment);
    experimentTitle->setObjectName(QStringLiteral("labCardTitle"));
    experimentLayout->addWidget(experimentTitle, 0, 0, 1, 4);
    m_device = new QComboBox(experiment);
    m_bits = new QComboBox(experiment);
    for (int bits : exactBitLadder()) m_bits->addItem(QStringLiteral("%1 bits").arg(bits), bits);
    m_profile = new QComboBox(experiment);
    m_profile->addItem(QStringLiteral("PRP primitive · endpoint"));
    const auto refreshScaleForDevice = [this] {
        const BenchmarkDevice selected = m_devices.value(m_device->currentIndex());
        const QString kind = selected.kind;
        const bool c3b = selected.contract == QLatin1String(BENCHMARK_CONTRACT_RNS_C3B);
        const int supportedBits = 768;
        const QSignalBlocker blocker(m_bits);
        m_bits->clear();
        m_bits->addItem(QStringLiteral("%1 bits · shift 512").arg(supportedBits), supportedBits);
        m_profile->clear();
        m_profile->addItem(c3b ? QStringLiteral("Exact micro-arithmetic · no gaps")
                               : QStringLiteral("PRP primitive · endpoint"));
        m_profile->setEnabled(false);
        const bool cpu = kind == QStringLiteral("CPU");
        m_warmup->setEnabled(!cpu && !c3b);
        m_repetitions->setEnabled(!cpu && !c3b);
        m_duration->setRange(c3b ? 20 : 1, c3b ? 30 : 86400);
        if (cpu || c3b) {
            m_warmup->setValue(0);
            m_repetitions->setValue(1);
            if (c3b) {
                m_duration->setValue(20);
            }
        } else if (m_warmup->value() == 0 && m_repetitions->value() == 1) {
            m_warmup->setValue(5);
            m_repetitions->setValue(3);
        }
        refreshUi();
    };
    connect(m_device, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [refreshScaleForDevice](int) { refreshScaleForDevice(); });
    m_duration = new QSpinBox(experiment); m_duration->setRange(1, 86400); m_duration->setValue(30); m_duration->setSuffix(QStringLiteral(" s"));
    m_warmup = new QSpinBox(experiment); m_warmup->setRange(0, 3600); m_warmup->setValue(5); m_warmup->setSuffix(QStringLiteral(" s"));
    m_repetitions = new QSpinBox(experiment); m_repetitions->setRange(1, 1000); m_repetitions->setValue(3);
    const std::array<std::pair<const char*, QWidget*>, 6> fields{{
        {"RESOURCE", m_device}, {"EXACT SCALE", m_bits}, {"MEASUREMENT", m_profile},
        {"MEASURED WINDOW", m_duration}, {"WARM-UP", m_warmup}, {"REPETITIONS", m_repetitions}
    }};
    for (int index = 0; index < static_cast<int>(fields.size()); ++index) {
        auto* label = new QLabel(QString::fromLatin1(fields.at(index).first), experiment);
        label->setObjectName(QStringLiteral("labField"));
        const int row = 1 + index / 3 * 2;
        const int column = index % 3;
        experimentLayout->addWidget(label, row, column);
        experimentLayout->addWidget(fields.at(index).second, row + 1, column);
    }
    m_action = new QPushButton(experiment);
    m_action->setObjectName(QStringLiteral("labPrimary"));
    m_action->setToolTip(QStringLiteral("Start or stop the selected bounded benchmark lane. Mining lanes are not reused implicitly."));
    m_stateText = new QLabel(experiment);
    m_stateText->setObjectName(QStringLiteral("labState"));
    m_stateText->setWordWrap(true);
    experimentLayout->addWidget(m_stateText, 5, 0, 1, 2);
    experimentLayout->addWidget(m_action, 5, 2);
    m_progressText = new QLabel(QStringLiteral("NO ACTIVE EXPERIMENT"), experiment);
    m_progressText->setObjectName(QStringLiteral("labProgress"));
    m_progressText->setWordWrap(true);
    m_progressBar = new QProgressBar(experiment);
    m_progressBar->setRange(0, 1000);
    m_progressBar->setValue(0);
    m_progressBar->setTextVisible(true);
    experimentLayout->addWidget(m_progressText, 6, 0, 1, 3);
    experimentLayout->addWidget(m_progressBar, 7, 0, 1, 3);
    experimentRow->addWidget(experiment, 3);

    auto* contract = new QFrame(this);
    contract->setObjectName(QStringLiteral("labCard"));
    auto* contractLayout = new QVBoxLayout(contract);
    contractLayout->setContentsMargins(18, 14, 18, 16);
    auto* contractTitle = new QLabel(QStringLiteral("02 · PROOF CONTRACT"), contract);
    contractTitle->setObjectName(QStringLiteral("labCardTitle"));
    auto* contractText = new QLabel(QStringLiteral(
        "FIXED BACKEND + SCALE\nPHYSICAL PRP / s\nMEASURED WALL TIME\nCORRECTNESS WHEN AVAILABLE\nBYTE-EXACT RECEIPT"), contract);
    contractText->setObjectName(QStringLiteral("labContract"));
    auto* warning = new QLabel(QStringLiteral(
        "UNAVAILABLE remains unavailable. A missing energy sensor never becomes zero."), contract);
    warning->setObjectName(QStringLiteral("labSubtitle"));
    warning->setWordWrap(true);
    contractLayout->addWidget(contractTitle);
    contractLayout->addWidget(contractText, 1);
    contractLayout->addWidget(warning);
    experimentRow->addWidget(contract, 1);
    root->addLayout(experimentRow);

    auto* metrics = new QHBoxLayout;
    metrics->setSpacing(10);
    m_latestPairs = new QLabel(this);
    m_latestPrps = new QLabel(this);
    m_latestEnergy = new QLabel(this);
    for (QLabel* metric : {m_latestPairs, m_latestPrps, m_latestEnergy}) {
        metric->setObjectName(QStringLiteral("labMetric"));
        metric->setAlignment(Qt::AlignCenter);
        metrics->addWidget(metric, 1);
    }
    root->addLayout(metrics);

    auto* results = new QFrame(this);
    results->setObjectName(QStringLiteral("labCard"));
    auto* resultsLayout = new QVBoxLayout(results);
    resultsLayout->setContentsMargins(14, 12, 14, 14);
    auto* resultsTitle = new QLabel(QStringLiteral("03 · RECEIPT VAULT · COMPARABLE RUNS ONLY"), results);
    resultsTitle->setObjectName(QStringLiteral("labCardTitle"));
    resultsLayout->addWidget(resultsTitle);
    m_table = new QTableWidget(0, 10, results);
    m_table->setHorizontalHeaderLabels({"UTC", "RESOURCE", "MEASURE", "RATE", "UNIT", "BASE ns/op", "CAND ns/op", "GAIN", "WALL", "EXACT"});
    m_table->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    m_table->horizontalHeader()->setStretchLastSection(true);
    m_table->verticalHeader()->hide();
    m_table->setAlternatingRowColors(true);
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_table->setSelectionBehavior(QAbstractItemView::SelectRows);
    resultsLayout->addWidget(m_table, 1);
    root->addWidget(results, 1);

    setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
        "QWidget#benchmarkWorkspace{background:#02131a;color:#e8fffb;}"
        "QFrame#labHero{background:#031820;border:1px solid #16515c;border-radius:14px;}"
        "QLabel#labEyebrow{color:#48c8ed;font:600 9px monospace;}"
        "QLabel#labTitle{color:#69efc5;font:700 22px monospace;}"
        "QLabel#labSubtitle{color:#83b9c4;font:9px monospace;}"
        "QFrame#labCard{background:#041b23;border:1px solid #174b56;border-radius:14px;}"
        "QLabel#labCardTitle{color:#ffad4a;font:700 10px monospace;}"
        "QLabel#labField{color:#69aebb;font:600 8px monospace;}"
        "QLabel#labContract{color:#b5f6e9;font:700 10px monospace;line-height:1.5;}"
        "QLabel#labState{color:#80c9d5;font:700 9px monospace;}"
        "QLabel#labProgress{color:#dffff8;font:700 9px monospace;}"
        "QLabel#labMetric{background:#062832;border:1px solid #24606d;border-radius:10px;"
        "padding:9px;color:#dffff8;font:700 10px monospace;}"
        "QPushButton#labPrimary{background:#0b3939;color:#69efc5;border:1px solid #69efc5;"
        "border-radius:10px;padding:0 18px;font:700 9px monospace;}"
        "QPushButton#labPrimary:disabled{color:#587d84;border-color:#26464d;background:#061a20;}"
        "QTableWidget{border:0;}"));
    connect(m_action, &QPushButton::clicked, this, [this] {
        QString ignored;
        if (m_state == BenchmarkState::Running) requestStop(); else requestStart(ignored);
    });
    refreshUi();
}
const QVector<int>& BenchmarkWorkspace::exactBitLadder(){ static const QVector<int> v{768}; return v; }
QString BenchmarkWorkspace::stateLabel(BenchmarkState s){ return QStringList{"IDLE","RUNNING","STOPPING","COMPLETE","FAILED"}.at(static_cast<int>(s)); }
QString BenchmarkWorkspace::profileLabel(BenchmarkProfile p){
    if (p == BenchmarkProfile::PrpPrimitive) return QStringLiteral("PRP PRIMITIVE");
    if (p == BenchmarkProfile::EndToEndGapPair) return QStringLiteral("E2E GAP-PAIR");
    return QStringLiteral("MICRO ARITHMETIC");
}
bool BenchmarkWorkspace::validateRequest(const BenchmarkRequest& r,QString& e){
    const bool kindOk = r.device.kind == QStringLiteral("CPU") || r.device.kind == QStringLiteral("GPU");
    const bool scaleOk = r.bits == 768;
    const bool c3b = r.device.contract == QLatin1String(BENCHMARK_CONTRACT_RNS_C3B);
    const bool native = r.device.contract == QLatin1String(BENCHMARK_CONTRACT_NATIVE_PRP);
    const bool profileOk = (native && r.profile == BenchmarkProfile::PrpPrimitive) ||
                           (c3b && r.profile == BenchmarkProfile::MicroArithmetic);
    const bool cpuWindowOk = r.device.kind != QStringLiteral("CPU") ||
                             (r.warmupSeconds == 0 && r.repetitions == 1);
    const bool c3bWindowOk = !c3b || (r.device.kind == QStringLiteral("GPU") &&
        r.durationSeconds >= 20 && r.durationSeconds <= 30 &&
        r.warmupSeconds == 0 && r.repetitions == 1);
    if(!scaleOk||!kindOk||!profileOk||!cpuWindowOk||!c3bWindowOk||r.device.id.trimmed().isEmpty()||r.device.name.trimmed().isEmpty()||r.device.backend.trimmed().isEmpty()||r.device.hash.trimmed().isEmpty()||r.durationSeconds<1||r.warmupSeconds<0||r.repetitions<1){e="unsupported benchmark request for this backend";return false;}return true;}
bool BenchmarkWorkspace::validateResult(const BenchmarkResult& r,QString& e){
    if(!validateRequest(r.request,e)||r.receiptId.trimmed().isEmpty()||!r.observedUtc.isValid()||!std::isfinite(r.wallSeconds)||r.wallSeconds<=0||r.pairsPerSecond||r.joulesPerPair||(r.request.device.kind==QStringLiteral("GPU")&&(!r.correctness||!*r.correctness))){e="invalid benchmark result";return false;}
    const bool c3b = r.request.device.contract == QLatin1String(BENCHMARK_CONTRACT_RNS_C3B);
    if (c3b) {
        if (r.prpsPerSecond || !r.operationsPerSecond || !r.baselineNsPerOperation ||
            !r.candidateNsPerOperation || !r.speedupRatio ||
            r.operationsUnit != QLatin1String("target Montgomery/s") ||
            !std::isfinite(*r.operationsPerSecond) || *r.operationsPerSecond <= 0.0 ||
            !std::isfinite(*r.baselineNsPerOperation) || *r.baselineNsPerOperation <= 0.0 ||
            !std::isfinite(*r.candidateNsPerOperation) || *r.candidateNsPerOperation <= 0.0 ||
            !std::isfinite(*r.speedupRatio) || *r.speedupRatio <= 0.0) {
            e="invalid RNS C3b micro-arithmetic result"; return false;
        }
    } else if (!r.prpsPerSecond || !std::isfinite(*r.prpsPerSecond) ||
               *r.prpsPerSecond < 0.0 || r.operationsPerSecond || r.speedupRatio) {
        e="invalid native PRP result"; return false;
    }
    return true;
}
void BenchmarkWorkspace::setDevices(const QVector<BenchmarkDevice>& ds){
    const BenchmarkDevice selected = m_devices.value(m_device->currentIndex());
    const QString selectedKey = selected.id + QLatin1Char('\n') + selected.contract;
    m_devices=ds;
    const QSignalBlocker blocker(m_device);
    m_device->clear();
    int restoredIndex = -1;
    for(int index=0; index<ds.size(); ++index){
        const auto& d=ds[index];
        m_device->addItem(QStringLiteral("%1 · %2 · %3").arg(d.kind,d.name,d.contract==QLatin1String(BENCHMARK_CONTRACT_RNS_C3B)?QStringLiteral("RNS LAB"):QStringLiteral("NATIVE")),d.id);
        if(d.id+QLatin1Char('\n')+d.contract==selectedKey) restoredIndex=index;
    }
    if(!ds.isEmpty())m_device->setCurrentIndex(restoredIndex>=0?restoredIndex:0);
    refreshUi();
}
void BenchmarkWorkspace::setCallbacks(StartCallback s,StopCallback p){m_start=std::move(s);m_stop=std::move(p);refreshUi();}
BenchmarkRequest BenchmarkWorkspace::currentRequest()const{BenchmarkRequest r;r.device=m_devices.value(m_device->currentIndex());r.bits=m_bits->currentData().toInt();r.profile=r.device.contract==QLatin1String(BENCHMARK_CONTRACT_RNS_C3B)?BenchmarkProfile::MicroArithmetic:BenchmarkProfile::PrpPrimitive;r.durationSeconds=m_duration->value();r.warmupSeconds=m_warmup->value();r.repetitions=m_repetitions->value();return r;}
bool BenchmarkWorkspace::requestStart(QString& e){if(m_state==BenchmarkState::Running||m_state==BenchmarkState::Stopping){e="benchmark already active";return false;}const auto r=currentRequest();if(!validateRequest(r,e)||!m_start){if(e.isEmpty())e="no benchmark backend attached";m_lastError=e;m_state=BenchmarkState::Failed;refreshUi();return false;}m_progress=BenchmarkProgress{};m_progress.phase=QStringLiteral("ACQUIRING GPU");m_progress.targetMs=qint64(r.durationSeconds)*1000;m_progress.exactState=QStringLiteral("PENDING");if(!m_start(r,e)){m_lastError=e;m_state=BenchmarkState::Failed;refreshUi();return false;}m_lastError.clear();m_state=BenchmarkState::Running;refreshUi();return true;}
void BenchmarkWorkspace::requestStop(){if(m_state!=BenchmarkState::Running)return;m_state=BenchmarkState::Stopping;if(m_stop)m_stop();refreshUi();}
bool BenchmarkWorkspace::completeFromBackend(const BenchmarkResult&r,QString&e){if(m_state!=BenchmarkState::Running&&m_state!=BenchmarkState::Stopping){e="no benchmark awaiting completion";return false;}if(!validateResult(r,e)){m_lastError=e;refreshUi();return false;}for(const auto& old:m_history)if(old.receiptId==r.receiptId){e="duplicate receipt";m_lastError=e;refreshUi();return false;}m_history.push_back(r);m_progress.phase=QStringLiteral("COMPLETE");m_progress.exactState=QStringLiteral("PASS");m_progress.elapsedMs=qint64(r.wallSeconds*1000.0);m_progress.targetMs=std::max(m_progress.targetMs,m_progress.elapsedMs);m_progress.speedupRatio=r.speedupRatio;addResultRow(r);m_lastError.clear();m_state=BenchmarkState::Complete;refreshUi();return true;}
void BenchmarkWorkspace::failFromBackend(const QString& reason){m_lastError=reason;m_state=BenchmarkState::Failed;m_progress.phase=QStringLiteral("FAILED");m_progress.exactState=QStringLiteral("FAIL");refreshUi();}
void BenchmarkWorkspace::updateProgress(const BenchmarkProgress& progress){m_progress=progress;refreshUi();}
void BenchmarkWorkspace::refreshUi(){
    const bool running = m_state == BenchmarkState::Running;
    const bool stopping = m_state == BenchmarkState::Stopping;
    m_action->setText(running ? QStringLiteral("STOP RUN")
                              : (stopping ? QStringLiteral("STOPPING · DRAINING")
                                          : QStringLiteral("START EXACT RUN")));
    m_action->setEnabled(running || (!stopping && !m_devices.isEmpty() && static_cast<bool>(m_start)));
    m_device->setEnabled(!running && !stopping);
    m_stateText->setText(m_lastError.isEmpty()
        ? QStringLiteral("LANE STATE · %1").arg(stateLabel(m_state))
        : QStringLiteral("LANE STATE · %1\n%2").arg(stateLabel(m_state), m_lastError));
    const qint64 target = std::max<qint64>(1, m_progress.targetMs);
    m_progressBar->setValue(static_cast<int>(std::clamp<qint64>(m_progress.elapsedMs * 1000 / target, 0, 1000)));
    m_progressText->setText(QStringLiteral("%1 · %2 · LEG %3/%4 · %5/%6 s · EXACT %7%8")
        .arg(m_progress.phase.isEmpty()?QStringLiteral("IDLE"):m_progress.phase,
             m_progress.arm.isEmpty()?QStringLiteral("—"):m_progress.arm)
        .arg(m_progress.leg).arg(m_progress.legs)
        .arg(m_progress.elapsedMs/1000.0,0,'f',1).arg(m_progress.targetMs/1000.0,0,'f',1)
        .arg(m_progress.exactState.isEmpty()?QStringLiteral("PENDING"):m_progress.exactState,
             m_progress.speedupRatio?QStringLiteral(" · GAIN %1x").arg(*m_progress.speedupRatio,0,'f',3):QString{}));
    if (m_history.isEmpty()) {
        m_latestPairs->setText(QStringLiteral("COMPLETE PAIRS / s\n—"));
        m_latestPrps->setText(QStringLiteral("PRP / s\n—"));
        m_latestEnergy->setText(QStringLiteral("ENERGY / PAIR\nUNAVAILABLE"));
        return;
    }
    const auto& result = m_history.constLast();
    m_latestPairs->setText(result.pairsPerSecond
        ? QStringLiteral("COMPLETE PAIRS / s\n%1").arg(*result.pairsPerSecond, 0, 'g', 8)
        : QStringLiteral("COMPLETE PAIRS / s\nUNAVAILABLE"));
    m_latestPrps->setText(result.prpsPerSecond
        ? QStringLiteral("PRP / s\n%1").arg(*result.prpsPerSecond, 0, 'g', 8)
        : QStringLiteral("%1\n%2").arg(result.operationsUnit.toUpper(),
             result.operationsPerSecond?QString::number(*result.operationsPerSecond,'g',8):QStringLiteral("UNAVAILABLE")));
    m_latestEnergy->setText(result.joulesPerPair
        ? QStringLiteral("ENERGY / PAIR\n%1 J").arg(*result.joulesPerPair, 0, 'g', 8)
        : QStringLiteral("ENERGY / PAIR\nUNAVAILABLE"));
}
void BenchmarkWorkspace::addResultRow(const BenchmarkResult&r){int row=m_table->rowCount();m_table->insertRow(row);const QString rate=r.prpsPerSecond?QString::number(*r.prpsPerSecond,'g',8):(r.operationsPerSecond?QString::number(*r.operationsPerSecond,'g',8):QStringLiteral("UNAVAILABLE"));const QString unit=r.prpsPerSecond?QStringLiteral("PRP/s"):r.operationsUnit;const QStringList v{r.observedUtc.toUTC().toString(Qt::ISODateWithMs),r.request.device.name,profileLabel(r.request.profile),rate,unit,r.baselineNsPerOperation?QString::number(*r.baselineNsPerOperation,'g',8):QStringLiteral("—"),r.candidateNsPerOperation?QString::number(*r.candidateNsPerOperation,'g',8):QStringLiteral("—"),r.speedupRatio?QStringLiteral("%1x").arg(*r.speedupRatio,0,'f',3):QStringLiteral("—"),QString::number(r.wallSeconds,'g',8),r.correctness&&*r.correctness?QStringLiteral("PASS"):QStringLiteral("UNAVAILABLE")};for(int i=0;i<v.size();++i)m_table->setItem(row,i,new QTableWidgetItem(v[i]));refreshUi();}
bool BenchmarkWorkspace::exportJsonCreateOnly(const QString&p,QString&e)const{QFile f(p);if(!f.open(QIODevice::WriteOnly|QIODevice::NewOnly)){e="refusing to overwrite export";return false;}QJsonArray a;for(const auto&r:m_history)a.append(resultJson(r));f.write(QJsonDocument(QJsonObject{{"schema","gapminer-benchmark-v1"},{"results",a}}).toJson(QJsonDocument::Indented));return true;}
bool BenchmarkWorkspace::exportCsvCreateOnly(const QString&p,QString&e)const{QFile f(p);if(!f.open(QIODevice::WriteOnly|QIODevice::NewOnly)){e="refusing to overwrite export";return false;}f.write("receipt_id,utc,device,profile,prps_per_second,operations_per_second,operations_unit,baseline_ns_per_operation,candidate_ns_per_operation,speedup_ratio,wall_seconds\n");for(const auto&r:m_history)f.write((csv(r.receiptId)+','+csv(r.observedUtc.toUTC().toString(Qt::ISODateWithMs))+','+csv(r.request.device.name)+','+csv(profileLabel(r.request.profile))+','+(r.prpsPerSecond?QString::number(*r.prpsPerSecond,'g',17):QStringLiteral("UNAVAILABLE"))+','+(r.operationsPerSecond?QString::number(*r.operationsPerSecond,'g',17):QStringLiteral("UNAVAILABLE"))+','+csv(r.operationsUnit)+','+(r.baselineNsPerOperation?QString::number(*r.baselineNsPerOperation,'g',17):QStringLiteral("UNAVAILABLE"))+','+(r.candidateNsPerOperation?QString::number(*r.candidateNsPerOperation,'g',17):QStringLiteral("UNAVAILABLE"))+','+(r.speedupRatio?QString::number(*r.speedupRatio,'g',17):QStringLiteral("UNAVAILABLE"))+','+QString::number(r.wallSeconds,'g',17)+'\n').toUtf8());return true;}
bool BenchmarkWorkspace::importReceipt(const QString&p,QString&e){QFile f(p);if(!f.open(QIODevice::ReadOnly)){e="cannot read receipt";return false;}QJsonParseError x;auto doc=QJsonDocument::fromJson(f.readAll(),&x);if(x.error!=QJsonParseError::NoError||!doc.isObject()||doc.object().value("schema").toString()!="gapminer-benchmark-receipt-v1"){e="invalid receipt schema";return false;}BenchmarkResult r;if(!resultFromJson(doc.object().value("result").toObject(),r,e))return false;for(const auto&o:m_history)if(o.receiptId==r.receiptId){e="duplicate receipt";return false;}m_history.push_back(r);addResultRow(r);return true;}
