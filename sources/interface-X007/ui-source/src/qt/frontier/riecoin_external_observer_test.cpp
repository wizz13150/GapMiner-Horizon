#include "riecoin_external_observer.h"
#include "riecoin_runtime_label.h"
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <cstdlib>
#include <iostream>

namespace {
int checks{};
void check(bool value,const char* text){++checks;if(!value){std::cerr<<"R071 FAIL "<<text<<'\n';std::exit(1);}}
void write(const QString& path,const QByteArray& bytes,bool append=false){
    QFile file(path);check(file.open(QIODevice::WriteOnly|(append?QIODevice::Append:QIODevice::Truncate)),"fixture open");
    check(file.write(bytes)==bytes.size(),"fixture write");
}
QByteArray line(const QJsonObject& value){return QJsonDocument(value).toJson(QJsonDocument::Compact)+'\n';}
QString sha(const QByteArray& value){return QString::fromLatin1(QCryptographicHash::hash(value,QCryptographicHash::Sha256).toHex());}
QJsonObject progress(int tick,int entered,int totalPrps,const QString& work="work-1",const QString& gpu="GPU-fixture"){
    return {{"phase","q0_measure_progress"},{"backend_pid",4242},{"event_tick_ms",tick},
        {"terminal_status","running"},{"gpu_uuid",gpu},{"work_id",work},{"q0_entered",entered},
        {"bridge_elapsed_s",(tick-10000)/1000.},{"member_tested",QJsonArray{totalPrps-entered,0,0,0,0,0}},
        {"accepted",0},{"rejected",0},{"e2e_c_s",99999999},{"q0_prp_per_s",99999999}};
}
}
int main(int argc,char** argv){
    check(riecoinRuntimeLabel("C:/stage/astra-riecoin-r189-production.exe")=="R189","R189 filename version");
    check(riecoinRuntimeLabel("C:/stage/astra-riecoin-compact-planes-a95.exe")=="A95","A95 filename version");
    check(riecoinRuntimeLabel("C:/stage/r190d_band_gate.exe")=="R190D","test filename version");
    check(riecoinRuntimeLabel("C:/stage/custom-miner.exe")=="custom-miner","unknown version retains filename, never fabricates R189");
    check(riecoinRuntimeLabel({}).isEmpty(),"missing executable has no version");
    QCoreApplication app(argc,argv);QTemporaryDir tmp;check(tmp.isValid(),"isolated fixture");
    const auto path=[&](const char* name){return QDir(tmp.path()).filePath(QLatin1String(name));};
    write(path("backend.exe"),"fixture backend not executable");write(path("stage.exe"),"fixture stage not executable");
    write(path("stdout.jsonl"),{});write(path("protocol.jsonl"),{});
    const qint64 created=QDateTime::fromString("2026-09-05T12:00:00.000Z",Qt::ISODateWithMs).toMSecsSinceEpoch();
    QJsonObject manifest{{"schema","horizon-riecoin-external-attachment-v1"},{"run_id","fixture-run"},
        {"backend_pid",4242},{"backend_started_utc","2026-09-05T12:00:00.000Z"},
        {"backend_executable",path("backend.exe")},{"backend_sha256",sha("fixture backend not executable")},
        {"stage_executable",path("stage.exe")},{"stage_sha256",sha("fixture stage not executable")},
        {"gpu_uuid","GPU-fixture"},{"gpu_pci","fixture-pci"},{"telemetry_events",path("stdout.jsonl")},
        {"protocol_events",path("protocol.jsonl")},{"freshness_ms",5000}};
    write(path("attachment.json"),line(manifest));
    RiecoinObservedProcess process{true,created,path("backend.exe")};
    RiecoinExternalObserver observer(path("attachment.json"),[&](qint64 pid){check(pid==4242,"exact pid probed");return process;});
    auto sample=observer.pollAt(created+10000,11000);check(sample.identityValid&&!sample.telemetryFresh,"verified process alone is not live throughput");
    check(sample.runtimeLabel=="stage","version bound to verified stage, not run id");
    check(sample.archiveSourceRoot==QFileInfo(path("protocol.jsonl")).dir().canonicalPath(),"only verified protocol parent exposed to central archive");
    write(path("stdout.jsonl"),line(progress(11000,100,110)),true);
    sample=observer.pollAt(created+10000,11000);check(sample.telemetryFresh&&!sample.metrics.contains("live_c_s_instantaneous"),"first observation anchors; no cumulative rate substituted");
    write(path("protocol.jsonl"),line({{"phase","share_accepted"},{"backend_pid",4242},{"event_tick_ms",11500},{"accepted",8},{"rejected",0}}),true);
    write(path("stdout.jsonl"),line(progress(12000,300,330)),true);
    sample=observer.pollAt(created+10000,12000);
    check(sample.metrics.value("live_c_s_instantaneous").toDouble()==200.,"raw latest candidate delta");
    check(sample.metrics.value("q0_prp_per_s").toDouble()==220.,"raw all-member PRP delta");
    // Same-work source-clock switch must re-anchor. Deliberately bursty bridge
    // delivery must not masquerade as different compute throughput.
    auto clockA=progress(12100,400,440);clockA.insert("elapsed_s",10.0);
    write(path("stdout.jsonl"),line(clockA),true);
    sample=observer.pollAt(created+10000,12100);
    check(!sample.metrics.contains("live_c_s_instantaneous"),"clock domain switch reanchors");
    auto clockB=progress(12400,600,660);clockB.insert("elapsed_s",11.0);
    write(path("stdout.jsonl"),line(clockB),true);
    sample=observer.pollAt(created+10000,12400);
    check(sample.metrics.value("live_c_s_instantaneous").toDouble()==200.,"source interval unaffected by bursty bridge clock");
    check(sample.metrics.value("candidate_rate_clock")=="worker_completed_frontier","source clock explicitly identified");
    check(sample.metrics.value("q0_prp_per_s").toDouble()==220.,"source-clock PRP numerator aligned");
    check(sample.metrics.value("accepted")=="8","pool counter survives telemetry placeholder zeros");
    write(path("stdout.jsonl"),line(progress(12500,999999,999999,"work-1","GPU-other")),true);
    sample=observer.pollAt(created+10000,12500);check(sample.metrics.value("live_c_s_instantaneous").toDouble()==200.,"other GPU cannot contaminate attached device");
    write(path("stdout.jsonl"),line({{"phase","stage_started"},{"backend_pid",4242},{"event_tick_ms",13000},{"work_id","work-2"}}),true);
    sample=observer.pollAt(created+10000,13000);check(!sample.telemetryFresh&&!sample.metrics.contains("live_c_s_instantaneous"),"job transition invalidates rate immediately");
    write(path("stdout.jsonl"),line(progress(14000,100,110,"work-2"))+line(progress(15000,300,330,"work-2")),true);
    sample=observer.pollAt(created+10000,15000);check(sample.metrics.value("live_c_s_instantaneous").toDouble()==200.,"new job has its own two-sample anchor");
    // Actual R202 counter shape and values supplied by root from live stdout.
    // Only the second, doubled sample is synthetic to make the interval exact.
    auto r202=progress(16000,6382244,6689969,"r202-shape");
    r202.insert("member_tested",QJsonArray{256615,10222,10222,10222,10222,10222});
    write(path("stdout.jsonl"),line(r202),true);sample=observer.pollAt(created+10000,16000);
    check(!sample.metrics.contains("q0_prp_per_s"),"real six-member shape first anchors without a job-average substitution");
    r202=progress(17000,12764488,13379938,"r202-shape");
    r202.insert("member_tested",QJsonArray{513230,20444,20444,20444,20444,20444});
    write(path("stdout.jsonl"),line(r202),true);sample=observer.pollAt(created+10000,17000);
    check(sample.metrics.value("live_c_s_instantaneous").toDouble()==6382244.,"R202 delta candidate denominator is Q0 entered");
    check(sample.metrics.value("q0_prp_per_s").toDouble()==6689969.,"R202 PRP includes Q0 plus six downstream counts on same interval");
    r202=progress(18000,12764588,13380038,"r202-shape");
    r202.insert("member_tested",QJsonArray{513230,20444,20444,20444,20444,20444,0});
    write(path("stdout.jsonl"),line(r202),true);sample=observer.pollAt(created+10000,18000);
    check(!sample.metrics.contains("q0_prp_per_s"),"ambiguous seven-member array rejected without an explicit qualified schema");
    sample=observer.pollAt(created+10000,24000);check(!sample.telemetryFresh&&!sample.metrics.contains("live_c_s_instantaneous"),"stale rate is absent, not a frozen historic average");
    // A bounded, live diagnostic-controller lease labels TEST independently of
    // the old miner, with no made-up mining identity or throughput.
    RiecoinObservedProcess testOwner{true,created,path("controller.exe")};
    RiecoinObservedProcess testStage{true,created,path("stage.exe")};
    RiecoinExternalObserver testObserver(path("attachment.json"),[&](qint64 pid){
        return pid==4343?testOwner:pid==4545?testStage:RiecoinObservedProcess{};
    });
    check(!testObserver.pollAt(created+10000,24000).testActive,"no test descriptor, no test flag");
    QJsonObject testRun{{"schema","horizon-riecoin-test-display-v1"},{"gpu_uuid","GPU-fixture"},
        {"controller_pid",4343},{"controller_started_utc","2026-09-05T12:00:00.000Z"},
        {"controller_executable",path("controller.exe")},{"expires_utc","2026-09-05T12:05:00.000Z"},{"test_id","A23"}};
    write(path("attachment.json.test.json"),line(testRun));
    auto testSample=testObserver.pollAt(created+10000,24000);
    check(testSample.testActive&&testSample.testLabel=="A23"&&!testSample.identityValid&&testSample.metrics.isEmpty(),
        "owned offline test flag survives absent miner without fabricated counters");
    ++testOwner.createdUtcMs;
    check(!testObserver.pollAt(created+10000,24000).testActive,"test-controller PID reuse rejected");
    --testOwner.createdUtcMs;testOwner.alive=false;
    check(!testObserver.pollAt(created+10000,24000).testActive,"dead test controller clears flag");
    testOwner.alive=true;
    check(!testObserver.pollAt(created+300001,320000).testActive,"expired test flag rejected");
    testRun.insert("gpu_uuid","GPU-other");write(path("attachment.json.test.json"),line(testRun));
    check(!testObserver.pollAt(created+10000,24000).testActive,"other card test flag rejected");
    testRun.insert("gpu_uuid","GPU-fixture");testRun.insert("stage_pid",4545);
    testRun.insert("stage_started_utc","2026-09-05T12:00:00.000Z");
    testRun.insert("stage_executable",path("stage.exe"));
    testRun.insert("stage_sha256",sha("fixture stage not executable"));
    testRun.insert("progress_path",path("test-progress.json"));
    testRun.insert("work_id","test-work");
    write(path("attachment.json.test.json"),line(testRun));
    auto testProgress=progress(25000,1000,1100,"test-work");
    testProgress.insert("schema","horizon-riecoin-closed-progress-v1");
    testProgress.insert("backend_pid",4545);testProgress.insert("elapsed_s",1.0);
    write(path("test-progress.json"),line(testProgress));
    testSample=testObserver.pollAt(created+10000,25000);
    check(testSample.identityValid&&testSample.testActive&&testSample.telemetryFresh&&!testSample.metrics.contains("live_c_s_instantaneous"),"closed test first sample anchors without inventing rate");
    testProgress.insert("event_tick_ms",26000);testProgress.insert("elapsed_s",2.0);testProgress.insert("q0_entered",1500);
    testProgress.insert("member_tested",QJsonArray{150,0,0,0,0,0});
    write(path("test-progress.json"),line(testProgress));
    testSample=testObserver.pollAt(created+10000,26000);
    check(testSample.metrics.value("live_c_s_instantaneous").toDouble()==500.0&&testSample.metrics.value("q0_prp_per_s").toDouble()==550.0,"closed test uses real worker deltas");
    testSample=testObserver.pollAt(created+10000,26100);
    check(testSample.metrics.value("live_c_s_instantaneous").toDouble()==500.0,"unchanged test snapshot does not erase the last fresh interval");
    check(testSample.archiveSourceRoot.isEmpty()&&!testSample.metrics.contains("accepted"),"closed test excluded from archive and pool counts");
    testSample=testObserver.pollAt(created+10000,32000);
    check(!testSample.telemetryFresh&&!testSample.metrics.contains("live_c_s_instantaneous"),"stale closed test rate cleared");
    ++testStage.createdUtcMs;testSample=testObserver.pollAt(created+10000,26000);
    check(!testSample.identityValid&&testSample.metrics.isEmpty(),"closed test PID reuse invalidates metrics");
    --testStage.createdUtcMs;testOwner.alive=false;
    check(!testObserver.pollAt(created+10000,26000).identityValid,"dead controller cannot authorize live test counters");
    check(QFile::remove(path("attachment.json.test.json")),"remove closed-test fixture before independent reference checks");
    QJsonObject proof{{"phase","share_proof_admitted"},{"backend_pid",4242},{"event_tick_ms",25000},
        {"work_id","w-proof"},{"template_id","t-proof"},{"prime_count",6},{"runtime_sha256",sha("fixture stage not executable")},
        {"nonce_v1_uint256_hex",QString(64,'a')},{"proof_scope","individual_gmp32_min5_with_holes_not_stage_coverage"}};
    write(path("protocol.jsonl"),line(proof),true);auto submitted=proof;submitted.insert("phase","share_submitted");
    write(path("protocol.jsonl"),line(submitted),true);write(path("protocol.jsonl"),line(submitted),true);
    sample=observer.pollAt(created+30000,31000);
    check(sample.measuredYield.cells[RiecoinMeasuredYield::Validated][1][1].count==1,"older than rate freshness still belongs to measured minute");
    check(sample.measuredYield.cells[RiecoinMeasuredYield::Submitted][1][1].count==1,"protocol proof replay deduplicated");
    check(!sample.measuredYield.cells[RiecoinMeasuredYield::Seen][1][1].available,"no invented prevalidation counts");
    auto wrongRuntime=proof;wrongRuntime.insert("runtime_sha256",QString(64,'f'));wrongRuntime.insert("nonce_v1_uint256_hex",QString(64,'b'));
    write(path("protocol.jsonl"),line(wrongRuntime),true);sample=observer.pollAt(created+31000,32000);
    check(sample.measuredYield.cells[RiecoinMeasuredYield::Validated][1][1].count==1,"runtime mismatch never enters counts");
    auto oldBirth=submitted;oldBirth.insert("event_tick_ms",500);oldBirth.insert("nonce_v1_uint256_hex",QString(64,'c'));
    write(path("protocol.jsonl"),line(oldBirth),true);sample=observer.pollAt(created+32000,33000);
    check(sample.measuredYield.cells[RiecoinMeasuredYield::Submitted][1][1].count==1,"events before process birth rejected");
    process.createdUtcMs+=1;
    sample=observer.pollAt(created+10000,21000);check(!sample.identityValid&&sample.metrics.isEmpty(),"PID reuse invalidates every run counter");
    check(sample.runtimeLabel.isEmpty(),"PID reuse clears displayed version");
    check(!sample.measuredYield.cells[RiecoinMeasuredYield::Submitted][1][1].available,"PID reuse invalidates measured yield source");
    check(sample.archiveSourceRoot.isEmpty(),"PID reuse revokes external archive ingestion");
    process.createdUtcMs=created;process.alive=false;
    sample=observer.pollAt(created+10000,21000);check(!sample.identityValid,"stopped process invalidates attachment");
    process.alive=true;write(path("stage.exe"),"changed stage identity");
    sample=observer.pollAt(created+10000,21000);check(!sample.identityValid,"changed executable identity invalidates attachment");
    check(sample.runtimeLabel.isEmpty(),"binary mismatch clears displayed version");
    write(path("astra-riecoin-r189-production.exe"),"fixture stage not executable");
    manifest.insert("stage_executable",path("astra-riecoin-r189-production.exe"));
    write(path("attachment.json"),line(manifest));
    sample=observer.pollAt(created+10000,21000);
    check(sample.identityValid&&sample.runtimeLabel=="R189","promotion updates verified version");
    write(path("astra-riecoin-compact-planes-a95.exe"),"fixture stage not executable");
    manifest.insert("stage_executable",path("astra-riecoin-compact-planes-a95.exe"));
    write(path("attachment.json"),line(manifest));
    sample=observer.pollAt(created+10000,21000);
    check(sample.identityValid&&sample.runtimeLabel=="A95","rollback updates verified version, never sticky R189");
#ifdef Q_OS_WIN
    const auto self=RiecoinExternalObserver::inspectProcess(QCoreApplication::applicationPid());
    check(self.alive&&self.createdUtcMs>0&&!self.executable.isEmpty(),"real Windows process-birth probe without starting any subprocess");
#endif
    std::cout<<"R071 PASS checks="<<checks<<" no_process_started=true no_GPU_started=true journals_read_only=true\n";
}
