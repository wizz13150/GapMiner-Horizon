#include "riecoin_result_archive.h"
#include "riecoin_result_archive_workspace.h"

#include <QApplication>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSet>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QThread>
#include <QTimer>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace riecoin_archive;
namespace {
int assertions = 0;
void check(bool ok, const char* message) {
    ++assertions;
    if (!ok) throw std::runtime_error(message);
}
QByteArray encode(const QJsonObject& object) { return QJsonDocument(object).toJson(QJsonDocument::Compact) + '\n'; }
void write(const QString& path, const QByteArray& data, bool append = false) {
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile f(path);
    check(f.open(QIODevice::WriteOnly | (append ? QIODevice::Append : QIODevice::Truncate)), "fixture write");
    check(f.write(data) == data.size(), "fixture complete write");
}
QByteArray read(const QString& path) {
    QFile f(path); check(f.open(QIODevice::ReadOnly), "fixture read"); return f.readAll();
}
void drain(Index& index, int steps = 1000) {
    int idle = 0;
    for (int i = 0; i < steps; ++i) {
        const bool more = index.step();
        const auto page = index.page({});
        if (!more && !page.indexing) { if (++idle >= 2) return; } else idle = 0;
    }
}
Row find(const Page& p, const QString& nonce) {
    for (const auto& r : p.rows) if (r.nonce == nonce.toLower()) return r;
    throw std::runtime_error("expected proof missing");
}
QJsonObject event(QString phase, QString work, QString nonce, int request, int pid, int tick) {
    QJsonObject o{{"phase", phase}, {"work_id", work}, {"backend_pid", pid}, {"event_tick_ms", tick}};
    if (!nonce.isEmpty()) o.insert("nonce_v1_uint256_hex", nonce);
    if (request >= 0) o.insert("request_id", request);
    return o;
}
}

int main(int argc, char** argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    try {
        QTemporaryDir dir; check(dir.isValid(), "isolated directory");
        const QString root = QDir(dir.path()).filePath("state/riecoin");
        const QString cache = QDir(dir.path()).filePath("cache/proofs.sqlite");
        const auto fixtureBytes = read(QString::fromUtf8(RIECOIN_ARCHIVE_REAL_FIXTURE));
        const auto fixture = QJsonDocument::fromJson(fixtureBytes).object();
        const auto lanes = fixture.value("lanes").toArray(); check(lanes.size() == 2, "two real GPUs");
        QVector<QJsonObject> proofs;
        QStringList protocols, resultPaths;
        for (const auto laneValue : lanes) {
            const auto lane = laneValue.toObject();
            const QString protocol = QDir(dir.path()).filePath(lane.value("protocol_relative_path").toString().replace('\\', '/'));
            protocols << protocol;
            QByteArray events;
            QVector<QJsonObject> sorted;
            for (const auto exampleValue : lane.value("examples").toArray()) {
                const auto example = exampleValue.toObject();
                const QString resultPath = QDir(dir.path()).filePath(example.value("results_relative_path").toString().replace('\\', '/'));
                resultPaths << resultPath;
                QByteArray records;
                for (const auto proof : example.value("results").toArray()) { records += encode(proof.toObject()); proofs << proof.toObject(); }
                write(resultPath, records);
                for (const auto e : example.value("events").toArray()) sorted << e.toObject();
            }
            std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
                return a.value("event_tick_ms").toInteger() < b.value("event_tick_ms").toInteger();
            });
            for (const auto& e : sorted) events += encode(e);
            write(protocol, events);
        }
        check(proofs.size() == 4, "four real individual proofs");
        const QByteArray original0 = read(resultPaths[0]), original1 = read(resultPaths[1]);
        {
            const QString central=QDir(dir.path()).filePath("central-empty");QDir().mkpath(central);
            const QString externalA=QDir(dir.path()).filePath("resident-a/live-state");
            const QString externalB=QDir(dir.path()).filePath("resident-b/live-state");
            const QString sibling=QDir(dir.path()).filePath("resident-a/outside");
            const QString externalCache=QDir(dir.path()).filePath("central-cache/external.sqlite");
            const QString identity="GPU-qualified-fixture";
            write(QDir(externalA).filePath("results.jsonl"),original0);
            write(QDir(externalB).filePath("results.jsonl"),original0);
            write(QDir(sibling).filePath("results.jsonl"),original1);
            Index attached(central,externalCache);drain(attached);
            check(attached.page({}).rows.isEmpty(),"external journal unauthorized before explicit attache");
            attached.setExternalSource(externalA,identity);drain(attached);
            check(attached.page({}).rows.size()==2,"bounded external source ingested; outside sibling not scanned");
            attached.setExternalSource({},{});
            write(QDir(externalA).filePath("results.jsonl"),original1,true);drain(attached);
            check(attached.page({}).rows.size()==2,"invalidation stops reading, does not erase history");
            attached.setExternalSource(externalB,identity);drain(attached);
            check(attached.page({}).rows.size()==2,"backend replacement deduplicates identical exact proofs");
            write(QDir(externalB).filePath("results.jsonl"),original1,true);attached.rescan();drain(attached);
            check(attached.page({}).rows.size()==4,"new authorized backend extends central history");
            attached.setExternalSource("../resident-a",identity);drain(attached);
            check(attached.page({}).rows.size()==4,"relative/path-escape authorization rejected, history retained");
            check(read(QDir(externalB).filePath("results.jsonl"))==original0+original1,"external journals remain byte-identical");
            Index recovered(central,externalCache);drain(recovered);
            check(recovered.page({}).rows.size()==4,"central exact history persists without reauthorizing old readers");
        }
        {
            const auto central=QDir(dir.path()).filePath("multi-central");QDir().mkpath(central);
            const auto a=QDir(dir.path()).filePath("multi-a/live-state");
            const auto b=QDir(dir.path()).filePath("multi-b/live-state");
            // Exercise attachment-based provenance, independently of embedded
            // UUID deduplication (which correctly merges the same real proof
            // copied into another device's journal).
            const auto sourceOnly = [](const QByteArray& bytes) {
                QByteArray result;
                for (const auto& line : bytes.split('\n')) if (!line.isEmpty()) {
                    auto proof = QJsonDocument::fromJson(line).object();
                    for (const char* key : {"device_uuid", "gpu_uuid", "cpu_uuid"}) proof.remove(QLatin1String(key));
                    result += encode(proof);
                }
                return result;
            };
            const auto source0 = sourceOnly(original0), source1 = sourceOnly(original1);
            write(QDir(a).filePath("results.jsonl"),source0);
            write(QDir(b).filePath("results.jsonl"),source1);
            Index multi(central,QDir(dir.path()).filePath("multi-cache/index.sqlite"));
            multi.setExternalSource(a,"GPU-A","card-a");
            multi.setExternalSource(b,"GPU-B","card-b");drain(multi);
            check(multi.page({}).rows.size()==4,"two device attachments coexist without overwriting either source");
            multi.setExternalSource({}, {}, "card-a");
            write(QDir(a).filePath("results.jsonl"),source1,true);
            write(QDir(b).filePath("results.jsonl"),source0,true);multi.rescan();drain(multi);
            const auto revokedPage = multi.page({});
            if (revokedPage.rows.size() != 6) {
                std::cerr << "revocation rows=" << revokedPage.rows.size()
                          << " indexing=" << revokedPage.indexing
                          << " error=" << revokedPage.error.toStdString() << '\n';
                for (const auto& row : revokedPage.rows)
                    std::cerr << row.gpu.toStdString() << ' ' << row.nonce.toStdString() << '\n';
            }
            check(revokedPage.rows.size()==6,"revoking one device keeps other device live and preserves history");
            multi.setExternalSource(a,"GPU-A","card-a");drain(multi);
            check(multi.page({}).rows.size()==8,"reattaching first device catches up without duplicates");
            multi.setExternalSource(b,"GPU-WRONG","card-c");drain(multi);
            check(multi.page({}).rows.size()==8,"duplicate root cannot be attributed to another device");
            check(read(QDir(a).filePath("results.jsonl"))==source0+source1 &&
                  read(QDir(b).filePath("results.jsonl"))==source1+source0,"both external journals remain byte-identical");
        }
        {
            const auto central = QDir(dir.path()).filePath("uuid-central"); QDir().mkpath(central);
            const auto a = QDir(dir.path()).filePath("uuid-a/live-state");
            const auto b = QDir(dir.path()).filePath("uuid-b/live-state");
            write(QDir(a).filePath("results.jsonl"), original0);
            write(QDir(b).filePath("results.jsonl"), original0);
            Index index(central, QDir(dir.path()).filePath("uuid-cache/index.sqlite"));
            index.setExternalSource(a, "GPU-A", "card-a");
            index.setExternalSource(b, "GPU-B", "card-b"); drain(index);
            check(index.page({}).rows.size() == 2, "embedded UUID deduplicates real proof across distinct attachments");
            index.setExternalSource({}, {}, "card-a");
            write(QDir(a).filePath("results.jsonl"), original1, true); index.rescan(); drain(index);
            check(index.page({}).rows.size() == 2, "revoked UUID source cannot introduce a new proof");
            write(QDir(b).filePath("results.jsonl"), original1, true); index.rescan(); drain(index);
            check(index.page({}).rows.size() == 4, "remaining authorized UUID source still introduces new proofs");
        }
        const QString work = scalar(proofs[0], "work_id"), nonce = scalar(proofs[0], "nonce_v1_uint256_hex");
        const QString nonce2 = scalar(proofs[1], "nonce_v1_uint256_hex");
        qint64 firstCount = 0;
        {
            Index index(root, cache); drain(index);
            auto page = index.page({}); check(page.error.isEmpty(), "index healthy"); check(page.rows.size() == 4, "all actual proof rows");
            QSet<QString> gpus;
            for (const auto& r : page.rows) {
                gpus.insert(r.gpu); check(r.timestamp.isEmpty(), "missing UTC never replaced by file time");
                check(classification(r.data).contains("min5-with-holes"), "actual min5 semantics");
                check(!classification(r.data).contains("strict Q7"), "ACK not Q7");
                const auto text = details(r);
                check(text.contains("D: not recorded"), "D not invented");
                check(text.count("PRP32 validated") == 2, "first two follow min5 proof contract");
                check(text.count("UNKNOWN: no individual") == 5, "other members remain unknown");
                boost::multiprecision::cpp_int n(("0x" + scalar(r.data, "candidate_hex")).toStdString());
                for (const auto off : r.data.value("offsets").toArray()) {
                    const boost::multiprecision::cpp_int member = n + off.toInteger();
                    check(text.contains(QString::fromStdString(member.str())), "independent exact member integer oracle");
                }
            }
            check(gpus == QSet<QString>{"rtx3060", "rtx3090"}, "both GPU lanes visible");
            int linkedAcks = 0;
            for (const auto& laneValue : lanes) for (const auto& exampleValue : laneValue.toObject().value("examples").toArray()) {
                for (const auto& ev : exampleValue.toObject().value("events").toArray()) {
                    const auto e = ev.toObject();
                    if (scalar(e, "phase") != "share_submitted") continue;
                    const auto submittedNonce = scalar(e, "nonce_v1_uint256_hex");
                    bool present = false;
                    for (const auto& r : page.rows) if (r.nonce == submittedNonce) { present = true; check(r.outcomes.contains("ACK"), "real ACK joins explicit nonce/request/session"); ++linkedAcks; }
                    check(present, "fixture submitted proof present");
                }
            }
            check(linkedAcks == 2, "two real ACKs independent of min5 prime count");
            check(find(page, nonce2).outcomes.contains("UNKNOWN"), "unsubmitted proof not attributed by FIFO");
            // A physical copy in the legacy global journal must not duplicate a proof.
            write(QDir(root).filePath("exact-results.jsonl"), original0);
            index.rescan(); drain(index); check(index.page({}).rows.size() == 4, "duplicate journal deduplicated");
            check(read(resultPaths[0]) == original0 && read(resultPaths[1]) == original1, "index never rewrites journals");

            // Explicitly retain negative/uncertain history, even after later events.
            write(protocols[0], encode(event("share_submitted", work, nonce2, 901, 8124, 1097979001)) +
                encode(event("share_rejected", work, {}, 901, 8124, 1097979002)) +
                encode(event("share_stale", work, nonce2, -1, 8124, 1097979003)) +
                encode(event("outcomes_unknown", work, {}, 901, 8124, 1097979004)), true);
            index.rescan(); drain(index);
            auto negative = find(index.page({}), nonce2).outcomes;
            check(negative.contains("REJECTED") && negative.contains("STALE") && negative.contains("UNKNOWN"), "negative and uncertain history retained");

            // Same request number in a different backend session cannot acknowledge the old proof.
            write(protocols[0], encode(event("share_accepted", work, {}, 901, 9999, 1097979010)), true);
            index.rescan(); drain(index); check(!find(index.page({}), nonce2).outcomes.contains("ACK"), "PID/session isolation");

            QJsonObject q7 = proofs[0]; q7["prime_count"] = 7;
            check(classification(q7).contains("strict Q7 / block candidate"), "7/7 candidate not confirmed block");
            Row seven; seven.data = q7;
            check(details(seven).count("PRP32 validated") == 7, "seven-member proof contract without mask");
            QJsonObject stats{{"phase", "q0_measure_progress"}, {"work_id", work}, {"backend_pid", 9999}, {"event_tick_ms", 1097979011}, {"accepted", 114},
                {"strict_prefix_counts", QJsonArray{89318613,3746220,157098,6588,287,12,0,0}}, {"r_vector", QJsonArray{23.84,23.84,23.84,23.84,23.84,QJsonValue(),QJsonValue()}}};
            write(protocols[0], encode(stats), true); index.rescan(); drain(index);
            Query science; science.kind = 3; auto sciencePage = index.page(science);
            check(!sciencePage.rows.isEmpty(), "raw scientific counters available");
            check(sciencePage.rows[0].data.value("accepted").toInt() == 114, "ACK raw count retained as itself");
            check(sciencePage.rows[0].data.value("strict_prefix_counts").toArray()[7].toInt() == 0, "114 ACK coexist with zero strict Q7");

            // Partial final line waits for its newline; invalid oversized records don't hide later data.
            QJsonObject extra = proofs[0]; extra["nonce_v1_uint256_hex"] = QString(64, 'a'); extra["work_id"] = "partial-test";
            const QByteArray line = encode(extra);
            write(resultPaths[0], line.left(line.size() / 2), true); index.rescan(); drain(index, 20);
            check(index.page({}).rows.size() == 4, "partial JSON not committed");
            write(resultPaths[0], line.mid(line.size() / 2), true); index.rescan(); drain(index);
            check(index.page({}).rows.size() == 5, "completed append committed exactly once");
            QJsonObject later = extra; later["nonce_v1_uint256_hex"] = QString(64, 'b');
            write(resultPaths[0], "broken json\n" + QByteArray(70000, 'x') + '\n' + encode(later), true);
            index.rescan(); drain(index);
            check(index.page({}).rows.size() == 6 && index.page({}).invalidRecords >= 2, "oversize/malformed skip bounded, next proof retained");

            // A truncated/rotated source cannot erase already indexed history.
            QJsonObject rotated = extra; rotated["nonce_v1_uint256_hex"] = QString(64, 'c');
            write(resultPaths[0], encode(rotated)); index.rescan(); drain(index);
            check(index.page({}).rows.size() == 7, "rotation retains historical rows");
            QJsonObject conflict = proofs[0]; conflict["candidate_hex"] = "deadbeef";
            write(resultPaths[0], encode(conflict), true); index.rescan(); drain(index);
            check(find(index.page({}), nonce).outcomes.contains("CONFLICTING"), "identity collision surfaced instead of overwrite");

            // Last backend session is explicit and only affects the archive scope.
            QJsonObject fresh = extra; fresh["nonce_v1_uint256_hex"] = QString(64, 'd'); fresh["work_id"] = "current-session-test";
            write(resultPaths[0], encode(fresh), true);
            write(protocols[0], encode(event("share_rejected", "current-session-test", {}, 12, 9999, 1097979040)) +
                encode(event("stage_started", "current-session-test", {}, -1, 10000, 1097979050)) +
                encode(event("share_proof_admitted", "current-session-test", QString(64, 'd'), -1, 10000, 1097979051)), true);
            index.rescan(); drain(index);
            Query current; current.currentSession = true;
            const auto currentPage = index.page(current);
            int primaryRows = 0;
            for (const auto& r : currentPage.rows) if (r.gpu == "rtx3060") { ++primaryRows; check(r.work == "current-session-test", "current scope excludes previous backend run"); }
            check(primaryRows == 1, "current primary proof retained");
            current.kind = 1;
            for (const auto& r : index.page(current).rows) if (r.gpu == "rtx3060")
                check(r.session.endsWith("pid=10000"), "old events from reused work ID excluded from current scope");

            q7["nonce_v1_uint256_hex"] = QString(64, 'e');
            write(resultPaths[0], encode(q7), true); index.rescan(); drain(index);
            Query onlySeven; onlySeven.primeCount = 7;
            check(index.page(onlySeven).rows.size() == 1, "historical 7/7 independently searchable");
            onlySeven.currentSession = true;
            check(index.page(onlySeven).rows.isEmpty(), "historical Q7 not confused with latest session");
            Query exact; exact.identity = QString(64, 'e'); exact.gpu = "rtx3060";
            check(index.page(exact).rows.size() == 1, "exact nonce lookup across full history");
            exact.gpu = "rtx3090"; check(index.page(exact).rows.isEmpty(), "GPU filter exact");
            const QString dispatch = QDir(QFileInfo(protocols[0]).absolutePath()).filePath("dispatch/" + work + ".json");
            write(dispatch, encode(QJsonObject{{"work_id", work}, {"phase", "work_dispatched"}, {"target_bits", 1154}, {"difficulty", 1135.3828125}, {"pool_job_id", "fixture-job"}}));
            index.rescan(); drain(index); exact.gpu = "rtx3060";
            const auto geometry = index.page(exact).rows[0];
            check(scalar(geometry.metadata,"target_bits") == "1154" && scalar(geometry.metadata,"pool_job_id") == "fixture-job", "dispatch metadata linked by GPU/work");
            check(details(geometry).contains("D: 1135.3828125"), "recorded D displayed without deriving it from bits");

            for (const char* terminal : {"completed", "error", "interrupted"}) {
                const QString receipt = QDir(root).filePath(QStringLiteral("devices/rtx3060/archive/%1.json").arg(QString::fromLatin1(terminal)));
                write(receipt, encode(QJsonObject{{"terminal_status", terminal}, {"work_id", work}, {"timestamp_utc", "2026-08-26T12:00:00Z"}, {"accepted", 114}, {"metrics", QJsonObject{{"accepted", "114"}}}}));
            }
            index.rescan(); drain(index); Query terminals; terminals.kind = 2;
            const auto receipts = index.page(terminals);
            check(receipts.rows.size() == 3, "completed/error/interrupted archive receipts retained");
            for (const auto& r : receipts.rows) check(r.timestamp == "2026-08-26T12:00:00Z", "recorded UTC preserved literally");

            Row wide; wide.data = q7; wide.data["candidate_hex"] = QString(1024, 'f'); wide.phase = "exact_constellation";
            const boost::multiprecision::cpp_int largest("0x" + std::string(1024, 'f'));
            QElapsedTimer conversion; conversion.start(); const auto wideText = details(wide);
            const qint64 conversionMs = conversion.elapsed();
            const boost::multiprecision::cpp_int lastMember = largest + 20;
            check(wideText.contains(QString::fromStdString(lastMember.str())), "4096-bit member carry independently verified");
            check(conversionMs < 100, "maximum contract-width member derivation bounded on UI thread");

            // A full history page is bounded, stable under append and never uses OFFSET.
            QByteArray many;
            for (int i = 0; i < 173; ++i) { QJsonObject p = extra; p["nonce_v1_uint256_hex"] = QString::number(i + 1000, 16).rightJustified(64, '0'); many += encode(p); }
            write(resultPaths[0], many, true); index.rescan(); drain(index);
            Query query; query.limit = 5000;
            QSet<QString> ids;
            while (true) {
                auto p = index.page(query); check(p.rows.size() <= 50, "hard page limit");
                for (const auto& r : p.rows) { check(!ids.contains(r.id), "keyset pages disjoint"); ids.insert(r.id); }
                if (!p.hasOlder) break;
                query.before = p.rows.back().sequence;
            }
            firstCount = ids.size(); check(firstCount == 182, "full history traversable without loss");
        }
        {
            Index reopened(root, cache); drain(reopened);
            check(!reopened.page({}).rows.isEmpty(), "cache reopened");
            Query q; QSet<QString> ids; bool negativePresent = false;
            while (true) {
                auto page = reopened.page(q);
                for (const auto& r : page.rows) {
                    ids.insert(r.id);
                    if (r.nonce == nonce2) negativePresent = r.outcomes.contains("REJECTED") && r.outcomes.contains("STALE");
                }
                if (!page.hasOlder) break; q.before = page.rows.back().sequence;
            }
            check(ids.size() == firstCount, "restart does not duplicate or lose rows"); check(negativePresent, "rejected/stale persist across restart");
            check(reopened.page({}).invalidRecords >= 2, "invalid-source warnings persist across restart");
        }
        // Only isolated workspace widgets; never RiecoinCudaWorkspace or a runtime process.
        QElapsedTimer wall; wall.start();
        int ticks = 0; qint64 maxGap = 0, previous = 0, widgetStartup = 0;
        QTimer heartbeat; heartbeat.setInterval(2);
        QObject::connect(&heartbeat, &QTimer::timeout, [&] { const auto now = wall.elapsed(); maxGap = std::max(maxGap, now - previous); previous = now; ++ticks; });
        heartbeat.start();
        {
            auto service = std::make_shared<Service>(root, QDir(dir.path()).filePath("fresh-worker-cache.sqlite"));
            RiecoinResultArchiveWorkspace science(service, 0), archive(service, 1);
            science.resize(1280, 720); archive.resize(1280, 720);
            science.show(); archive.show();
            auto* table = archive.findChild<QTableWidget*>("riecoinArchiveRows");
            auto* scope = archive.findChild<QComboBox*>("riecoinArchiveScope");
            auto* kind = archive.findChild<QComboBox*>("riecoinArchiveKind");
            auto* detail = archive.findChild<QPlainTextEdit*>("riecoinArchiveDetails");
            check(table && scope && kind && detail, "integrated Horizon controls");
            // Cold Qt/style initialization is reported separately; the heartbeat
            // measures the running event loop while the archive worker is active.
            widgetStartup = wall.elapsed(); previous = widgetStartup; maxGap = 0;
            const auto visibleDeadline = wall.elapsed() + 2500;
            while (wall.elapsed() < visibleDeadline && table->rowCount() == 0) { app.processEvents(); QThread::msleep(1); }
            check(table->rowCount() > 0 && table->rowCount() <= 50, "worker publishes bounded visible proof rows");
            check(detail->toPlainText().contains("TESTED MEMBERS"), "visible detailed members");
            scope->setCurrentIndex(1); kind->setCurrentIndex(1);
            const auto until = wall.elapsed() + 500;
            while (wall.elapsed() < until) { app.processEvents(); QThread::msleep(1); }
            check(service->snapshot(1).query.currentSession && service->snapshot(1).query.kind == 1, "independent request slot and scope switching");
            check(!service->snapshot(0).query.currentSession && service->snapshot(0).query.kind == 0, "science slot independent of archive filters");
        }
        heartbeat.stop();
        const QString cancelPath = QDir(root).filePath("devices/rtx3060/runs/cancel-test/results.jsonl");
        write(cancelPath, original0.repeated(2048));
        auto cancelling = std::make_shared<Service>(root, QDir(dir.path()).filePath("cancel-worker-cache.sqlite"));
        QThread::msleep(10);
        QElapsedTimer shutdown; shutdown.start(); cancelling.reset();
        const qint64 cancellationMs = shutdown.elapsed();
        check(cancellationMs < 500, "active background discovery/index cancellation bounded");
        std::cout << "R100 responsiveness ticks=" << ticks << " max_gap_ms=" << maxGap << " widget_startup_ms=" << widgetStartup << " elapsed_ms=" << wall.elapsed() << '\n';
        check(ticks > 20 && maxGap < 250, "UI event loop responsive during background indexing and shutdown");
        std::cout << "R100 PASS assertions=" << assertions << " real_proofs=4 real_gpus=2 real_ACK=2"
                  << " paginated_rows=" << firstCount << " UI_ticks=" << ticks << " max_UI_gap_ms=" << maxGap
                  << " cancel_ms=" << cancellationMs << " elapsed_ms=" << wall.elapsed() << " journals_read_only=verified runtime_or_GPU_started=false\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "R100 FAIL " << e.what() << '\n'; return 1; }
}
