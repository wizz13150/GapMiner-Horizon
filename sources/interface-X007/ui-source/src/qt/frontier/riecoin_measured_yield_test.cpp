#include "riecoin_measured_yield.h"
#include "riecoin_science_join.h"
#include <QTemporaryDir>
#include <QCoreApplication>
#include <iostream>
#include <cstdlib>

static int checks;
static void require(bool value,const char* name){++checks;if(!value){std::cerr<<name<<'\n';std::exit(1);}}
static QJsonObject event(quint64 tick,int count,int nonce=1,const QString& phase="share_submitted") {
    return {{"phase",phase},{"event_tick_ms",qint64(tick)},{"prime_count",count},
        {"work_id","w1"},{"template_id","t1"},{"nonce_v1_uint256_hex",QString::number(nonce,16).rightJustified(64,'0')},
        {"proof_scope","individual_gmp32_min5_with_holes_not_stage_coverage"}};
}
int main(int argc,char** argv){
    QCoreApplication app(argc,argv);using M=RiecoinMeasuredYield;M m;
    m.bind("GPU/PID/birth/runtime",100);m.source(true,true,100);
    require(!m.snapshot(100).cells[M::Submitted][0][0].available,"no source schema is N/D, not zero");
    require(m.consume(event(200,5),200),"measured event");
    require(!m.consume(event(210,5),210),"replayed proof deduplicated despite later timestamp");
    require(!m.consume(event(220,6,1,"share_accepted"),220),"ACK not submission");
    require(!m.consume({{"phase","q0_measure_progress"},{"tuple_counts","[1,2,3,4,5,6,7,8]"}},220),"funnel never proof events");
    auto s=m.snapshot(1199);require(s.cells[M::Submitted][0][0].count==1,"right edge inside one second");
    require(m.snapshot(1200).cells[M::Submitted][0][0].count==0,"left boundary excluded (now-window,now]");
    require(m.snapshot(60199).cells[M::Submitted][0][1].count==1,"minute boundary inside");
    require(m.snapshot(60200).cells[M::Submitted][0][1].count==0,"minute boundary excluded");
    require(m.snapshot(300199).cells[M::Submitted][0][2].count==1,"five minute boundary inside");
    require(m.snapshot(300200).cells[M::Submitted][0][2].count==0,"five minute boundary excluded");
    require(m.snapshot(3600199).cells[M::Submitted][0][3].count==1,"hour boundary inside");
    require(m.snapshot(3600200).cells[M::Submitted][0][3].count==0,"hour boundary excluded");
    require(!s.cells[M::Seen][0][0].available,"no prevalidation sensor");
    require(m.consume(event(300,6,2),300),"Q6 event");
    require(m.consume(event(250,7,3),300),"out of order timestamp accepted");
    s=m.snapshot(300);require(s.cells[M::Submitted][0][0].count==1&&s.cells[M::Submitted][1][0].count==1&&s.cells[M::Submitted][2][0].count==1,"mutually exclusive exact classes, no cumulative Qn");
    require(!s.cells[M::Submitted][0][0].complete,"startup partial");
    m.source(true,true,1200);require(m.snapshot(1200).cells[M::Submitted][0][0].complete,"continuous coverage complete");
    m.source(true,false,1250);require(!m.snapshot(1250).cells[M::Submitted][0][0].complete,"partial line/backlog flagged");
    m.source(false,false,1300);require(!m.snapshot(1300).cells[M::Submitted][0][0].available,"missing file N/D");
    m.source(true,true,8000);require(!m.snapshot(8000).cells[M::Submitted][0][1].complete,"poll gap partial");
    m.consume(event(2000,5,99),8100);require(!m.snapshot(8100).cells[M::Submitted][0][0].complete,"late producer event explicitly invalidates coverage");
    auto invalid=event(8100,5,4);invalid.remove("prime_count");m.consume(invalid,8100);
    require(!m.snapshot(8100).cells[M::Submitted][0][0].complete,"missing prime_count breaks coverage");
    require(!m.consume(event(9000,5,4),8200),"future event rejected");
    require(m.consume(event(8200,5,4,"share_proof_admitted"),8200),"separate validation phase");
    require(m.snapshot(8200).cells[M::Validated][0][0].count==1,"validation separate from submission");
    require(!m.consume(event(300,7,2),8300),"conflicting classification refused");
    require(!m.snapshot(8300).cells[M::Submitted][0][0].available,"conflicting class visibly invalid");
    m.bind("GPU/PID/NEW-BIRTH/runtime",8400);m.source(true,true,8400);
    require(m.retained()==0&&!m.snapshot(8400).cells[M::Submitted][0][0].available,"PID reuse/restart cannot inherit counts");
    for(int i=0;i<int(M::Capacity)+1;++i)m.consume(event(8500,5,i),8500);
    require(m.retained()==M::Capacity,"hard memory bound");
    require(!m.snapshot(8500).cells[M::Submitted][0][0].complete,"capacity truncation never claims full counts");
    m.source(true,true,3608500);require(m.retained()==0,"hour expiry bounded dedup");
    QTemporaryDir directory;require(directory.isValid(),"science fixture directory");
    QDir root(directory.path());require(root.mkpath("runs/w1"),"science fixture work");
    const QJsonObject manifest{{"stage_sha256",QString(64,'a')},{"gpu_uuid","GPU-test"},
        {"protocol_events",root.filePath("protocol-events.jsonl")}};
    auto admission=event(100,7,42,"share_proof_admitted");
    admission.insert("admission_journal",root.filePath("runs/w1/proof-admissions.jsonl"));
    QJsonObject record=admission;
    record.insert("schema","riecoin-exact-result-v1");record.insert("event","exact_constellation");
    record.insert("proof_state","riecoin_v1_min5_exact_32_rounds");record.insert("terminal_status","proof_complete");
    record.insert("runtime_sha256",QString(64,'a'));record.insert("gpu_uuid","GPU-test");
    record.insert("strict_science_verifier","gmp_probab_prime_64_rare_tail");
    record.insert("strict_science_scope","independent_probable_prime_replay_not_certificate");
    record.insert("pattern",0);record.insert("offsets",QJsonArray{0,2,6,8,12,18,20});
    record.insert("strict_science_length",9);record.insert("strict_science_q7_replayed",true);
    record.insert("strict_science_offsets",QJsonArray{0,2,6,8,12,18,20,26,30});
    require(!RiecoinScienceJoin::qualify(record,manifest).isEmpty(),"exact scientific Q9 metadata");
    auto corrupt=record;corrupt.insert("strict_science_offsets",QJsonArray{0,2,6,8,12,18,20,26,32});
    require(RiecoinScienceJoin::qualify(corrupt,manifest).isEmpty(),"wrong scientific offsets rejected");
    corrupt=record;corrupt.insert("runtime_sha256",QString(64,'b'));
    require(RiecoinScienceJoin::qualify(corrupt,manifest).isEmpty(),"foreign runtime science rejected");
    corrupt=record;corrupt.remove("strict_science_verifier");
    require(RiecoinScienceJoin::qualify(corrupt,manifest).isEmpty(),"legacy producer remains N/D");
    QFile result(root.filePath("runs/w1/results.jsonl"));require(result.open(QIODevice::WriteOnly),"science fixture file");
    result.write(QJsonDocument(record).toJson(QJsonDocument::Compact)+'\n');result.close();
    RiecoinScienceJoin join;const auto joined=join.enrich(admission,manifest);
    require(joined.value("science_length").toInt()==9,"admitted nonce joined to exact raw proof");
    auto submitted=event(101,7,42);const auto joinedSent=join.enrich(submitted,manifest);
    require(joinedSent.value("science_length").toInt()==9,"same Q7 submission carries scientific association");
    submitted.insert("template_id","foreign");submitted.insert("science_qualified",true);
    require(!join.enrich(submitted,manifest).contains("science_qualified"),"foreign or forged association not inherited");
    RiecoinScienceJoin untrusted;auto escape=admission;escape.insert("admission_journal",root.filePath("elsewhere.jsonl"));
    require(!untrusted.enrich(escape,manifest).contains("science_qualified"),"admission source containment");
    M scientific;scientific.bind("science",0);scientific.source(true,true,100);
    scientific.consume(joined,100);scientific.consume(joinedSent,101);
    auto ss=scientific.snapshot(101);
    require(ss.cells[M::Validated][2][0].count==1&&ss.cells[M::Validated][3][0].count==1&&ss.cells[M::Validated][4][0].count==1,"one Q9 is one Q7 with Q8+ and Q9 extensions");
    require(ss.cells[M::Submitted][4][0].count==1,"scientific sent counts same submitted proof, no extra network share");
    require(!scientific.consume(joined,102)&&scientific.snapshot(102).cells[M::Validated][4][0].count==1,"scientific retransmission dedup");
    require(scientific.snapshot(1100).cells[M::Validated][4][0].count==0,"scientific exact second boundary");
    M late;late.bind("late",0);late.source(true,true,100);late.consume(admission,100);
    require(!late.snapshot(100).cells[M::Validated][4][0].available,"unassociated scientific result unavailable");
    late.consume(joined,101);require(late.snapshot(101).cells[M::Validated][4][0].count==1,"late association repairs same event without duplicate Q7");
    auto conflict=joined;conflict.insert("science_length",8);late.consume(conflict,102);
    require(!late.snapshot(102).cells[M::Validated][4][0].available&&late.snapshot(102).cells[M::Validated][2][0].count==1,"conflict invalidates science not network Q7 count");
    M gap;gap.bind("science-coverage",0);gap.source(true,true,5000);
    auto first=joined;first.insert("event_tick_ms",5000);gap.consume(first,5000);
    require(!gap.snapshot(5000).cells[M::Validated][4][0].complete,"first science does not claim earlier coverage");
    gap.source(true,true,6000);require(gap.snapshot(6000).cells[M::Validated][4][0].complete,"science coverage reaches complete window");
    auto missing=event(6100,7,43,"share_proof_admitted");gap.consume(missing,6100);
    require(!gap.snapshot(6100).cells[M::Validated][4][0].available,"missing science is not zero");
    auto next=joined;next.insert("event_tick_ms",6200);next.insert("nonce_v1_uint256_hex",QString(64,'e'));gap.consume(next,6200);
    require(gap.snapshot(6200).cells[M::Validated][4][0].available&&!gap.snapshot(6200).cells[M::Validated][4][0].complete,"restored science starts partial coverage");
    require(result.open(QIODevice::Append),"append conflicting fixture");
    auto wrongLength=record;wrongLength.insert("strict_science_length",8);wrongLength.insert("strict_science_offsets",QJsonArray{0,2,6,8,12,18,20,26});
    result.write(QJsonDocument(wrongLength).toJson(QJsonDocument::Compact)+'\n');result.close();
    RiecoinScienceJoin conflicting;
    require(!conflicting.enrich(admission,manifest).contains("science_qualified"),"conflicting raw metadata cannot overwrite exact association");
    std::cout<<"R082 measured-yield PASS checks="<<checks<<" synthetic fixtures only\n";
}
