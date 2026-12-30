#include "riecoin_external_observer.h"
#include "riecoin_runtime_label.h"
#include "riecoin_short_rate.h"
#include "riecoin_science_join.h"
#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <algorithm>
#include <cmath>
#include <limits>
#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
QString scalar(const QJsonValue& value) {
    if (value.isString()) return value.toString();
    if (value.isDouble()) return QString::number(value.toDouble(), 'g', 17);
    if (value.isBool()) return value.toBool()?QStringLiteral("1"):QStringLiteral("0");
    if (value.isArray()) return QString::fromUtf8(QJsonDocument(value.toArray()).toJson(QJsonDocument::Compact));
    return {};
}
bool samePath(const QString& first, const QString& second) {
#ifdef Q_OS_WIN
    return QDir::cleanPath(QDir::fromNativeSeparators(first)).compare(
        QDir::cleanPath(QDir::fromNativeSeparators(second)),Qt::CaseInsensitive)==0;
#else
    return QDir::cleanPath(first)==QDir::cleanPath(second);
#endif
}
QString fileSha(const QString& path) {
    QFile file(path); if(!file.open(QIODevice::ReadOnly)) return {};
    QCryptographicHash hash(QCryptographicHash::Sha256);
    if(!hash.addData(&file)) return {};
    return QString::fromLatin1(hash.result().toHex());
}
bool count(const QJsonValue& value, double& result) {
    bool ok=value.isDouble(); result=ok?value.toDouble():value.toString().toDouble(&ok);
    return ok && std::isfinite(result) && result>=0.;
}
bool prpCount(double q0Entered,const QJsonValue& value, double& result) {
    auto array=value.isArray()?value.toArray():QJsonDocument::fromJson(value.toString().toUtf8()).array();
    // R202 member_tested is Q1..Q6, not a vector including Q0. A seven-item
    // variant is ambiguous until its schema is explicitly qualified.
    if(array.size()!=6) return false;
    result=q0Entered;for(const auto& item:array){double n{};if(!count(item,n))return false;result+=n;}
    return std::isfinite(result);
}
}

struct RiecoinExternalObserver::Impl {
    QString manifestPath; Probe probe; QByteArray manifestBytes;
    QJsonObject manifest; bool bound{};
    struct FileCursor { QString path; qint64 position{-1}; bool discard{}; QByteArray prefix; } telemetry, protocol;
    struct IdentityFile {QString path,sha; qint64 size{},mtime{};} backend,stage;
    QString work; double entered{},wall{},prps{}; bool anchor{},prpAnchor{},sourceClock{};
    qint64 progressTick{-1}; quint64 lastTelemetryTick{},lastProtocolTick{};
    QHash<QString,QString> metrics;
    RiecoinMeasuredYield measuredYield;
    RiecoinScienceJoin scienceJoin;
    RiecoinShortRate shortRate;
    quint64 birthTick{};
    explicit Impl(QString path,Probe function):manifestPath(std::move(path)),probe(std::move(function)){}
    void clearSamples() { work.clear();anchor=prpAnchor=false;progressTick=-1;metrics.clear();lastTelemetryTick=lastProtocolTick=0;measuredYield.bind({},0);scienceJoin.clear();shortRate.clear(); }
    bool verifyFile(IdentityFile& identity,const QString& path,const QString& expected) {
        QFileInfo info(path);
        if(!info.isFile() || !info.isAbsolute() || expected.size()!=64)return false;
        if(identity.path==path && identity.sha==expected && identity.size==info.size() && identity.mtime==info.lastModified().toMSecsSinceEpoch())return true;
        if(fileSha(path)!=expected)return false;
        identity={path,expected,info.size(),info.lastModified().toMSecsSinceEpoch()};return true;
    }
    void consume(const QJsonObject& event,bool isTelemetry,quint64 nowTick,qint64 maxAge) {
        const auto pid=event.value("backend_pid").toInteger(-1);
        if(pid!=manifest.value("backend_pid").toInteger())return;
        const auto signedTick=event.value("event_tick_ms").toInteger(-1);
        if(signedTick<0)return;
        const auto tick=quint64(signedTick);
        if(!isTelemetry && tick>=birthTick && tick<=nowTick) {
            const auto runtime=event.value("runtime_sha256").toString();
            const auto gpu=event.value("gpu_uuid").toString();
            if((gpu.isEmpty() || gpu.compare(manifest.value("gpu_uuid").toString(),Qt::CaseInsensitive)==0) &&
               (runtime.isEmpty() || runtime.compare(manifest.value("stage_sha256").toString(),Qt::CaseInsensitive)==0))
                measuredYield.consume(scienceJoin.enrich(event,manifest),nowTick);
            else measuredYield.gap(nowTick,"runtime identity mismatch");
        }
        if(tick>nowTick || nowTick-tick>quint64(maxAge))return;
        quint64& last=isTelemetry?lastTelemetryTick:lastProtocolTick;
        if(tick<last)return;
        const QString phase=event.value("phase").toString();
        if(!isTelemetry) {
            if(!phase.startsWith("share_") && phase!="outcomes_unknown" && phase!="network_error")return;
            last=tick;
            for(const char* key:{"accepted","rejected","stale","errors","submitted","pending_submissions"})
                if(event.contains(QLatin1String(key)))metrics.insert(QLatin1String(key),scalar(event.value(QLatin1String(key))));
            return;
        }
        if(phase=="stage_started" && event.value("work_id").toString()!=work) {
            shortRate.clear();metrics.remove("live_c_s_average_5s");
            last=tick;
            anchor=prpAnchor=false;progressTick=-1;metrics.remove("live_c_s_instantaneous");metrics.remove("q0_prp_per_s");
            work=event.value("work_id").toString();metrics.insert("work_id",work);return;
        }
        if(phase!="q0_measure_progress" || event.value("terminal_status").toString()!="running" ||
           event.value("gpu_uuid").toString().compare(manifest.value("gpu_uuid").toString(),Qt::CaseInsensitive)!=0)return;
        const QString nextWork=event.value("work_id").toString();
        double nextEntered{},nextWall{},nextPrps{};
        // Match a completed counter to the worker's own frontier clock. The
        // bridge clock is stamped when logs are read and includes publication
        // jitter. Keep it only for older emitters that have no source clock.
        const bool nextSourceClock=event.contains("elapsed_s");
        if(nextWork.isEmpty() || !count(event.value("q0_entered"),nextEntered) ||
           !count(event.value(nextSourceClock?"elapsed_s":"bridge_elapsed_s"),nextWall) || nextWall<=0.) {
            shortRate.clear();metrics.remove("live_c_s_average_5s");
            anchor=prpAnchor=false;metrics.remove("live_c_s_instantaneous");metrics.remove("q0_prp_per_s");return;
        }
        last=tick;
        metrics.remove("live_c_s_average_5s");
        const auto average=shortRate.observe(nextWork+(nextSourceClock?"/worker":"/bridge"),nextEntered,nextWall);
        if(average){metrics.insert("live_c_s_average_5s",QString::number(*average,'g',17));metrics.insert("live_c_s_average_window_s",QString::number(shortRate.duration(),'g',17));}
        const bool hasPrps=prpCount(nextEntered,event.value("member_tested"),nextPrps);
        metrics.remove("live_c_s_instantaneous");metrics.remove("q0_prp_per_s");
        if(anchor && nextWork==work && nextSourceClock==sourceClock && nextEntered>=entered && nextWall>wall) {
            metrics.insert("live_c_s_instantaneous",QString::number((nextEntered-entered)/(nextWall-wall),'g',17));
            if(prpAnchor && hasPrps && nextPrps>=prps)
                metrics.insert("q0_prp_per_s",QString::number((nextPrps-prps)/(nextWall-wall),'g',17));
        }
        work=nextWork;entered=nextEntered;wall=nextWall;prps=nextPrps;anchor=true;prpAnchor=hasPrps;sourceClock=nextSourceClock;
        progressTick=signedTick;metrics.insert("work_id",work);
        for(const char* key:{"target_bits","primorial_number","r","r_emp","r_vector","q0_entered","q0_passed","tuple_counts","member_tested","member_prp_passed"})
            if(event.contains(QLatin1String(key)))metrics.insert(QLatin1String(key),scalar(event.value(QLatin1String(key))));
        if(event.contains("r_emp"))metrics.insert("r",scalar(event.value("r_emp")));
        metrics.insert("candidate_rate_clock",sourceClock?"worker_completed_frontier":"legacy_bridge_observation");
        metrics.insert("rate_scope",sourceClock?
          "external pre-submit; raw worker-frontier interval including search gaps; no smoothing; not pool-ACK throughput":
          "external pre-submit; legacy bridge-observation interval including publication delay; not pool-ACK throughput");
    }
    void readEvents(FileCursor& cursor,bool isTelemetry,quint64 nowTick,qint64 maxAge) {
        QFile file(cursor.path);if(!file.open(QIODevice::ReadOnly)){
            if(!isTelemetry)measuredYield.source(false,false,nowTick);return;
        }
        constexpr qint64 budget=262144,maxLine=65536;
        const bool replaced=!cursor.prefix.isEmpty() && file.read(cursor.prefix.size())!=cursor.prefix;
        if(cursor.position<0 || cursor.position>file.size() || replaced) {
            if(!isTelemetry)measuredYield.gap(nowTick,"startup / journal rotation");
            cursor.position=std::max<qint64>(0,file.size()-budget);cursor.discard=cursor.position>0;
            file.seek(0);cursor.prefix=file.read(std::min<qint64>(256,file.size()));
            if(isTelemetry){anchor=prpAnchor=false;progressTick=-1;shortRate.clear();metrics.remove("live_c_s_average_5s");metrics.remove("live_c_s_instantaneous");metrics.remove("q0_prp_per_s");}
        }
        if(cursor.prefix.isEmpty() && file.size()>0){file.seek(0);cursor.prefix=file.read(std::min<qint64>(256,file.size()));}
        file.seek(cursor.position);qint64 consumed=0;
        for(int lines=0;lines<256 && consumed<budget && !file.atEnd();++lines) {
            const auto start=file.pos();const auto line=file.readLine(std::min(maxLine+1,budget-consumed));consumed+=line.size();
            if(cursor.discard){cursor.discard=!line.endsWith('\n');cursor.position=file.pos();continue;}
            if(line.size()>maxLine){cursor.discard=!line.endsWith('\n');cursor.position=file.pos();if(!isTelemetry)measuredYield.gap(nowTick,"oversized journal record");continue;}
            if(!line.endsWith('\n')){cursor.position=start;break;}
            cursor.position=file.pos();const auto doc=QJsonDocument::fromJson(line);
            if(doc.isObject())consume(doc.object(),isTelemetry,nowTick,maxAge);
            else if(!isTelemetry)measuredYield.gap(nowTick,"malformed journal record");
        }
        if(!isTelemetry)measuredYield.source(true,cursor.position==file.size()&&!cursor.discard,nowTick);
    }
};

RiecoinExternalObserver::RiecoinExternalObserver(QString path,Probe probe)
    :d(std::make_unique<Impl>(std::move(path),probe?std::move(probe):inspectProcess)){}
RiecoinExternalObserver::~RiecoinExternalObserver()=default;
quint64 RiecoinExternalObserver::monotonicMilliseconds() {
#ifdef Q_OS_WIN
    return GetTickCount64();
#else
    QElapsedTimer clock;clock.start();return quint64(clock.msecsSinceReference());
#endif
}
RiecoinObservedProcess RiecoinExternalObserver::inspectProcess(qint64 pid) {
    RiecoinObservedProcess observed;
#ifdef Q_OS_WIN
    if(pid<=0 || quint64(pid)>std::numeric_limits<DWORD>::max())return observed;
    HANDLE process=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,FALSE,DWORD(pid));
    if(!process)return observed;
    FILETIME creation{},exit{},kernel{},user{};wchar_t path[32768];DWORD length=32768;
    if(WaitForSingleObject(process,0)==WAIT_TIMEOUT && GetProcessTimes(process,&creation,&exit,&kernel,&user) &&
       QueryFullProcessImageNameW(process,0,path,&length)) {
        ULARGE_INTEGER ticks;ticks.LowPart=creation.dwLowDateTime;ticks.HighPart=creation.dwHighDateTime;
        observed={true,qint64(ticks.QuadPart/10000ULL-11644473600000ULL),QString::fromWCharArray(path,int(length))};
    }
    CloseHandle(process);
#else
    // Fail closed until a Linux process-birth identity probe is qualified.
    Q_UNUSED(pid);
#endif
    return observed;
}
RiecoinExternalObservation RiecoinExternalObserver::poll() {
    return pollAt(QDateTime::currentMSecsSinceEpoch(),monotonicMilliseconds());
}
RiecoinExternalObservation RiecoinExternalObserver::pollAt(qint64 nowUtc,quint64 nowTick) {
    RiecoinExternalObservation out;out.configured=!d->manifestPath.isEmpty();if(!out.configured)return out;
    const auto invalid=[&](const QString& reason){d->bound=false;d->clearSamples();out.status=reason;return out;};
    QFile file(d->manifestPath);if(!file.open(QIODevice::ReadOnly) || file.size()>16384)return invalid("EXTERNAL / MANIFEST UNAVAILABLE");
    const auto bytes=file.read(16385);const auto manifest=QJsonDocument::fromJson(bytes).object();
    if(manifest.value("schema").toString()!="horizon-riecoin-external-attachment-v1")return invalid("EXTERNAL / BAD MANIFEST");
    const auto started=QDateTime::fromString(manifest.value("backend_started_utc").toString(),Qt::ISODateWithMs);
    const auto pid=manifest.value("backend_pid").toInteger();
    out.runId=manifest.value("run_id").toString();out.gpuUuid=manifest.value("gpu_uuid").toString().toUpper();
    out.gpuPci=manifest.value("gpu_pci").toString();out.backendPid=pid;
    out.runtimeSha256=manifest.value("stage_sha256").toString().toLower();
    // Diagnostic ownership is separate from mining identity and rate freshness.
    // A live, birth-matched controller may label an offline test, never fabricate c/s.
    QFile testFile(d->manifestPath+QStringLiteral(".test.json"));
    if(testFile.open(QIODevice::ReadOnly) && testFile.size()<=4096) {
        const auto test=QJsonDocument::fromJson(testFile.read(4097)).object();
        const auto birth=QDateTime::fromString(test.value("controller_started_utc").toString(),Qt::ISODateWithMs);
        const auto expiry=QDateTime::fromString(test.value("expires_utc").toString(),Qt::ISODateWithMs);
        if(test.value("schema").toString()=="horizon-riecoin-test-display-v1" &&
           test.value("gpu_uuid").toString().compare(out.gpuUuid,Qt::CaseInsensitive)==0 &&
           test.value("controller_pid").toInteger()>0 && birth.isValid() && expiry.isValid() &&
           birth.toMSecsSinceEpoch()<=nowUtc && expiry.toMSecsSinceEpoch()>nowUtc &&
           expiry.toMSecsSinceEpoch()-birth.toMSecsSinceEpoch()<=1800000) {
            const auto controller=d->probe(test.value("controller_pid").toInteger());
            out.testActive=controller.alive && controller.createdUtcMs==birth.toMSecsSinceEpoch() &&
                samePath(controller.executable,test.value("controller_executable").toString());
            if(out.testActive)out.testLabel=test.value("test_id").toString().left(24);
            if(out.testActive && test.contains("stage_pid")) {
                const auto stageBirth=QDateTime::fromString(test.value("stage_started_utc").toString(),Qt::ISODateWithMs);
                const auto stagePid=test.value("stage_pid").toInteger();
                const auto stageProcess=d->probe(stagePid);
                const auto stagePath=test.value("stage_executable").toString();
                const auto stageSha=test.value("stage_sha256").toString().toLower();
                const auto progressPath=test.value("progress_path").toString();
                if(stagePid<=0 || !stageBirth.isValid() || !stageProcess.alive ||
                   stageProcess.createdUtcMs!=stageBirth.toMSecsSinceEpoch() ||
                   !samePath(stageProcess.executable,stagePath) ||
                   !QFileInfo(progressPath).isAbsolute() ||
                   !d->verifyFile(d->stage,stagePath,stageSha))
                    return invalid("TEST / STAGE IDENTITY LOST");
                const auto key=QByteArray("closed-test/")+QByteArray::number(stagePid)+
                    '/'+QByteArray::number(stageBirth.toMSecsSinceEpoch());
                if(!d->bound || d->manifestBytes!=key) {
                    d->clearSamples();d->bound=true;d->manifestBytes=key;
                    d->manifest={{"backend_pid",stagePid},{"gpu_uuid",out.gpuUuid}};
                }
                QFile progress(progressPath);
                if(progress.open(QIODevice::ReadOnly) && progress.size()<=16384) {
                    const auto event=QJsonDocument::fromJson(progress.read(16385)).object();
                    if(event.value("schema").toString()=="horizon-riecoin-closed-progress-v1" &&
                       !test.value("work_id").toString().isEmpty() &&
                       event.value("work_id")==test.value("work_id") &&
                       event.value("event_tick_ms").toInteger(-1)>qint64(d->lastTelemetryTick))
                        d->consume(event,true,nowTick,5000);
                }
                out.identityValid=true;out.backendPid=stagePid;
                out.runId=QString::fromLatin1(key);out.runtimeSha256=stageSha;
                out.runtimeLabel=riecoinRuntimeLabel(stagePath);
                out.sampleAgeMs=d->progressTick<0?-1:qint64(nowTick)-d->progressTick;
                out.telemetryFresh=out.sampleAgeMs>=0 && out.sampleAgeMs<=5000;
                out.metrics=d->metrics;
                if(!out.telemetryFresh){out.metrics.remove("live_c_s_instantaneous");out.metrics.remove("live_c_s_average_5s");out.metrics.remove("q0_prp_per_s");d->shortRate.clear();}
                out.metrics.insert("rate_scope","closed CUDA test; measured worker interval; no pool submissions");
                out.status=out.telemetryFresh?QStringLiteral("TEST / LIVE CLOSED COMPUTE"):QStringLiteral("TEST / WAITING FOR COMPUTE");
                return out; // closed-test data never enters network journals/counters
            }
        }
    }
    if(out.runId.isEmpty() || !out.gpuUuid.startsWith("GPU-") || pid<=0 || !started.isValid() || started.offsetFromUtc()!=0 ||
       started.toMSecsSinceEpoch()>nowUtc || !QFileInfo(manifest.value("telemetry_events").toString()).isAbsolute() ||
       !QFileInfo(manifest.value("protocol_events").toString()).isAbsolute())return invalid("EXTERNAL / INCOMPLETE IDENTITY");
    const auto process=d->probe(pid);
    if(!process.alive || process.createdUtcMs!=started.toMSecsSinceEpoch() ||
       !samePath(process.executable,manifest.value("backend_executable").toString()))return invalid("EXTERNAL / PROCESS IDENTITY LOST");
    if(!d->verifyFile(d->backend,process.executable,manifest.value("backend_sha256").toString().toLower()) ||
       !d->verifyFile(d->stage,manifest.value("stage_executable").toString(),out.runtimeSha256))return invalid("EXTERNAL / BINARY IDENTITY LOST");
    if(!d->bound || bytes!=d->manifestBytes) {
        d->clearSamples();d->telemetry={manifest.value("telemetry_events").toString(),-1,false,{}};
        d->protocol={manifest.value("protocol_events").toString(),-1,false,{}};d->manifest=manifest;d->manifestBytes=bytes;d->bound=true;
        const auto age=quint64(std::max<qint64>(0,nowUtc-started.toMSecsSinceEpoch()));
        d->birthTick=nowTick>=age?nowTick-age:0;
        d->measuredYield.bind(out.gpuUuid+QStringLiteral(" / PID %1 / birth %2 / SHA %3 / run %4")
            .arg(pid).arg(started.toMSecsSinceEpoch()).arg(out.runtimeSha256,out.runId),nowTick);
    }
    const qint64 maxAge=std::clamp<qint64>(manifest.value("freshness_ms").toInteger(5000),250,30000);
    d->readEvents(d->telemetry,true,nowTick,maxAge);d->readEvents(d->protocol,false,nowTick,maxAge);
    out.identityValid=true;out.metrics=d->metrics;
    out.runtimeLabel=riecoinRuntimeLabel(manifest.value("stage_executable").toString());
    out.measuredYield=d->measuredYield.snapshot(nowTick);
    const QFileInfo protocolInfo(manifest.value("protocol_events").toString());
    const QFileInfo protocolParent(protocolInfo.absolutePath());
    if(protocolInfo.isFile() && !protocolInfo.isSymLink() && !protocolParent.isSymLink() &&
       samePath(protocolInfo.absoluteFilePath(),protocolInfo.canonicalFilePath()) &&
       samePath(protocolParent.absoluteFilePath(),protocolParent.canonicalFilePath()))
        out.archiveSourceRoot=protocolParent.canonicalFilePath();
    out.sampleAgeMs=d->progressTick<0?-1:qint64(nowTick)-d->progressTick;
    out.telemetryFresh=out.sampleAgeMs>=0 && out.sampleAgeMs<=maxAge;
    if(!out.telemetryFresh){out.metrics.remove("live_c_s_instantaneous");out.metrics.remove("live_c_s_average_5s");out.metrics.remove("q0_prp_per_s");d->anchor=d->prpAnchor=false;d->shortRate.clear();}
    out.status=out.telemetryFresh?QStringLiteral("EXTERNAL / READ ONLY"):QStringLiteral("EXTERNAL / WAITING FOR LIVE TELEMETRY");
    return out;
}
