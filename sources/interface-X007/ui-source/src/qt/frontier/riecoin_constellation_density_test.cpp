#include "riecoin_constellation_density.h"
#include "riecoin_science_display.h"
#include "riecoin_constellation_graph.h"
#include "riecoin_result_archive_workspace.h"
#include "horizon_device_visuals.h"

#include <QApplication>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QSet>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QThread>
#include <QTimer>
#include <boost/multiprecision/cpp_int.hpp>
#include <sqlite3.h>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace riecoin_archive;
namespace {
int checks{};
void check(bool value, const char* message) { ++checks; if (!value) throw std::runtime_error(message); }
QByteArray encode(const QJsonObject& value) { return QJsonDocument(value).toJson(QJsonDocument::Compact) + '\n'; }
void write(const QString& path, const QByteArray& bytes, bool append = false) {
    QDir().mkpath(QFileInfo(path).absolutePath()); QFile file(path);
    check(file.open(QIODevice::WriteOnly | (append ? QIODevice::Append : QIODevice::Truncate)), "fixture open");
    check(file.write(bytes) == bytes.size(), "fixture complete write");
}
void drain(Index& index) {
    for (int i = 0, idle = 0; i < 3000; ++i) {
        if (!index.step() && !index.page({}).indexing) { if (++idle == 3) return; } else idle = 0;
    }
    throw std::runtime_error("bounded fixture ingestion failed to drain");
}
DensityFrame finish(Index& index, DensityQuery query, int slot = 0, qint64* maxMicros = nullptr, int* calls = nullptr) {
    DensityFrame frame; qint64 previousVisited = 0;
    for (int i = 0; i < 3000; ++i) {
        QElapsedTimer clock; clock.start(); frame = index.densityStep(slot, query);
        if (maxMicros) *maxMicros = std::max(*maxMicros, clock.nsecsElapsed() / 1000);
        if (calls) ++*calls;
        check(frame.error.isEmpty(), "density SQL healthy");
        check(frame.visited - previousVisited <= 2048, "coordinate scan row budget"); previousVisited = frame.visited;
        check(frame.bins.size() <= 96 * 48 && frame.pickRows.size() <= 50, "bounded output geometry and membership");
        check(frame.lastQueryVmSteps < 200000, "SQL virtual-machine work bounded independently of corpus size");
        if (frame.complete && (!query.pick || frame.pickComplete)) return frame;
    }
    throw std::runtime_error("density did not complete bounded fixture");
}
qint64 sum(const DensityFrame& frame) { qint64 total = 0; for (const auto& bin : frame.bins) total += bin.total(); return total; }
void sql(sqlite3* db, const char* command) {
    char* error{}; const int rc = sqlite3_exec(db, command, nullptr, nullptr, &error);
    if (rc != SQLITE_OK) { const std::string message = error ? error : sqlite3_errmsg(db); sqlite3_free(error); throw std::runtime_error(message); }
}
struct Db {
    sqlite3* value{};
    explicit Db(const QString& path) { check(sqlite3_open(path.toUtf8().constData(), &value) == SQLITE_OK, "isolated SQL fixture open"); }
    ~Db() { sqlite3_close(value); }
};
bool until(const std::function<bool()>& predicate, int ms = 10000) {
    QElapsedTimer clock; clock.start();
    while (clock.elapsed() < ms) { QApplication::processEvents(); if (predicate()) return true; QThread::msleep(1); }
    return false;
}
}

int main(int argc, char** argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen"); QApplication app(argc, argv);
    try {
        QJsonObject science{{"prime_count",7},{"offsets",QJsonArray{0,2,6,8,12,18,20}},
            {"strict_science_length",9},{"strict_science_offsets",QJsonArray{0,2,6,8,12,18,20,26,30}},
            {"strict_science_q7_replayed",true},{"strict_science_verifier","gmp_probab_prime_64_rare_tail"},
            {"strict_science_scope","independent_probable_prime_replay_not_certificate"}};
        check(riecoinScienceDisplayClass(science)==9&&science.value("prime_count").toInt()==7,"qualified Q9 display leaves network Q7 unchanged");
        science["strict_science_length"]=8;science["strict_science_offsets"]=QJsonArray{0,2,6,8,12,18,20,26};
        check(riecoinScienceDisplayClass(science)==8,"qualified Q8 display");
        science["offsets"]=QJsonArray{0,2,8,12,14,18,20};science["strict_science_offsets"]=QJsonArray{-6,0,2,8,12,14,18,20};
        check(riecoinScienceDisplayClass(science)==8,"signed mirror Q8");
        science["strict_science_length"]=9;science["strict_science_offsets"]=QJsonArray{-10,-6,0,2,8,12,14,18,20};
        check(riecoinScienceDisplayClass(science)==9,"signed mirror Q9");
        science["strict_science_q7_replayed"]=false;check(riecoinScienceDisplayClass(science)==7,"unreplayed extension not promoted");
        science["strict_science_q7_replayed"]=true;science["strict_science_verifier"]="fake";check(riecoinScienceDisplayClass(science)==7,"unqualified verifier not promoted");
        science["prime_count"]=6;check(riecoinScienceDisplayClass(science)==6,"min6 cannot become scientific Q9");
        for (int span = 1; span <= 51; ++span) for (int bins = 1; bins <= std::min(span, 13); ++bins) {
            QVector<int> counts(bins);
            for (int value = -17; value < -17 + span; ++value) {
                const int bin = densityBin(value, -17, -17 + span, bins);
                check(bin >= 0 && bin < bins, "integer point assigned to one bin");
                check(value >= densityEdge(-17, -17 + span, bin, bins) && value < densityEdge(-17, -17 + span, bin + 1, bins), "integer edge ownership");
                ++counts[bin];
            }
            for (int n : counts) check(n > 0, "no artificial zero-width bin");
            check(densityBin(-18, -17, -17 + span, bins) == -1 && densityBin(-17 + span, -17, -17 + span, bins) == -1, "half-open outer edges");
        }
        const qint64 min = std::numeric_limits<qint64>::min(), max = std::numeric_limits<qint64>::max();
        check(densityEdge(min, max, 0, 96) == min && densityEdge(min, max, 96, 96) == max, "full signed range edges without overflow");
        check(densityBin(max - 1, min, max, 96) == 95 && densityBin(min, min, max, 96) == 0, "full signed range classification");
        DensityFrame fractional; fractional.viewport = {0, 10, 100, 110}; fractional.columns = fractional.rows = 3;
        check(densityCellAt(fractional, .39, .39) == QPair<int, int>(0, 0), "screen pick follows integer edges, not equal visual thirds");
        check(densityCellAt(fractional, .4, .7) == QPair<int, int>(1, 2), "screen pick at exact edge");
        check(densityCellAt(fractional, 1, 1) == QPair<int, int>(2, 2), "plot border maps final integer cell");
        check(densityCellAt(fractional, -.01, .5).first == -1, "outside screen plot rejected");

        qint64 utc{};
        check(explicitUtcMilliseconds("2026-08-26T12:30:00.123Z", &utc), "explicit UTC accepted");
        qint64 offsetUtc{}; check(explicitUtcMilliseconds("2026-08-26T14:30:00.123+02:00", &offsetUtc) && offsetUtc == utc, "explicit offset normalized to UTC");
        check(!explicitUtcMilliseconds("2026-08-26T12:30:00", &utc), "unqualified local timestamp is unknown");
        check(!explicitUtcMilliseconds("2026-99-26T12:30:00Z", &utc), "invalid timestamp is unknown");
        check(candidateBitLength("0") == 0 && candidateBitLength("xyz") == 0 && candidateBitLength(QString(1025, 'f')) == 0, "invalid integer not a point");
        for (int bits = 1; bits <= 4096; bits += 17) {
            const boost::multiprecision::cpp_int integer = (boost::multiprecision::cpp_int(1) << (bits - 1)) + 1;
            const QString hex = QString::fromStdString(integer.str(0, std::ios_base::hex));
            check(candidateBitLength(hex) == int(boost::multiprecision::msb(integer)) + 1, "independent candidate bit length oracle");
        }

        QTemporaryDir temporary; check(temporary.isValid(), "isolated fixture directory");
        const QString root = QDir(temporary.path()).filePath("state/riecoin"), cache = QDir(temporary.path()).filePath("proofs.sqlite");
        QFile fixtureFile(QString::fromUtf8(RIECOIN_ARCHIVE_REAL_FIXTURE)); check(fixtureFile.open(QIODevice::ReadOnly), "real public fixture open");
        const auto fixture = QJsonDocument::fromJson(fixtureFile.readAll()).object();
        QVector<QJsonObject> proofs; QStringList protocols, paths;
        for (const auto& laneValue : fixture.value("lanes").toArray()) {
            const auto lane = laneValue.toObject();
            protocols << QDir(temporary.path()).filePath(lane.value("protocol_relative_path").toString().replace('\\', '/'));
            QVector<QJsonObject> events;
            for (const auto& exampleValue : lane.value("examples").toArray()) {
                const auto example = exampleValue.toObject(); QByteArray records;
                paths << QDir(temporary.path()).filePath(example.value("results_relative_path").toString().replace('\\', '/'));
                for (const auto& proof : example.value("results").toArray()) { proofs << proof.toObject(); records += encode(proof.toObject()); }
                write(paths.back(), records);
                for (const auto& e : example.value("events").toArray()) events << e.toObject();
            }
            std::stable_sort(events.begin(), events.end(), [](const auto& a, const auto& b) { return a.value("event_tick_ms").toInteger() < b.value("event_tick_ms").toInteger(); });
            QByteArray bytes; for (const auto& e : events) bytes += encode(e); write(protocols.back(), bytes);
        }
        QString stableId; qint64 stableSequence{};
        {
            Index index(root, cache); drain(index);
            DensityQuery query; query.active = true; query.token = 1;
            auto frame = finish(index, query);
            check(frame.matched == 4 && sum(frame) == 4 && frame.knownUtc == 0 && frame.missingUtc == 4, "all four real proofs; UTC absence preserved");
            check(frame.unclassified == 0, "real proof contract classified");
            const auto stableRevision = frame.snapshotRevision;
            write(paths.front(), encode(proofs.front()), true);
            index.rescan(); drain(index);
            auto duplicateFrame = index.densityStep(0, query);
            check(duplicateFrame.complete && duplicateFrame.snapshotRevision == stableRevision && !duplicateFrame.newerData,
                  "duplicate proof ingestion does not invalidate or rebuild an unchanged density snapshot");
            std::array<qint64, (DENSITY_DEVICE_LEGEND + 1) * DENSITY_CLASS_COUNT> expected{};
            for (const auto& row : index.page({}).rows) {
                const auto n = boost::multiprecision::cpp_int(("0x" + scalar(row.data, "candidate_hex")).toStdString());
                check(candidateBitLength(scalar(row.data, "candidate_hex")) == int(boost::multiprecision::msb(n)) + 1, "real candidate bits independent oracle");
                const QString identity = recordedDeviceIdentity(row.data, row.gpu);
                int lane = -1; for (int n = 0; n < frame.devices.size(); ++n) if (frame.devices[n].identity == identity) lane = n;
                check(lane >= 0, "real recorded UUID is the visual identity key");
                ++expected[lane * DENSITY_CLASS_COUNT + row.data.value("prime_count").toInt() - 5];
                if (stableId.isEmpty()) { stableId = row.id; stableSequence = row.sequence; }
            }
            std::array<qint64, (DENSITY_DEVICE_LEGEND + 1) * DENSITY_CLASS_COUNT> actual{}; for (const auto& bin : frame.bins) for (int n = 0; n < int(actual.size()); ++n) actual[n] += bin.counts[n];
            check(actual == expected && actual[2] == 0 && actual[DENSITY_CLASS_COUNT+2] == 0, "actual min5 classes independent from two ACKs, no fake Q7");
            query.axis = DensityAxis::RecordedUtc; ++query.token; frame = finish(index, query);
            check(frame.matched == 0 && frame.missingUtc == 4, "no inferred UTC from mtime or event tick");
            query.axis = DensityAxis::DiscoverySequence; query.currentSession = true; ++query.token; frame = finish(index, query);
            Query current; current.currentSession = true; check(frame.matched == index.page(current).rows.size(), "current scope agrees with exact nonce/session archive links");
            query.currentSession = false; query.gpu = "rtx3060"; ++query.token; check(finish(index, query).matched == 2, "GPU3060 exact scope");
            query.gpu = "rtx3090"; ++query.token; check(finish(index, query, 1).matched == 2, "GPU3090 independent service slot");
            query.gpu.clear(); query.selectedId = stableId; ++query.token; frame = finish(index, query);
            check(frame.selectedFound && frame.selected.id == stableId && frame.selectedInside, "exact immutable selection");
            query.fit = false; query.viewport = {stableSequence + 10000, stableSequence + 10001, 1, 4097}; ++query.token; frame = finish(index, query);
            check(frame.matched == 0 && frame.selectedFound && !frame.selectedInside && frame.selected.id == stableId, "selection retained outside zoom");
            query.fit = true; ++query.token; check(finish(index, query).selectedInside, "selection restored inside fitted viewport");

            // Synthetic proof variants below test archive mechanics only, not
            // new mathematical discoveries or production mining performance.
            QByteArray collisions;
            for (int i = 0; i < 123; ++i) {
                auto proof = proofs.front(); proof["work_id"] = "synthetic-collision-test";
                proof["nonce_v1_uint256_hex"] = QString::number(i + 1, 16).rightJustified(64, '0');
                proof["timestamp_utc"] = "2026-08-26T12:30:00.123Z"; proof["prime_count"] = 5 + i % 3;
                collisions += encode(proof);
            }
            write(paths.front(), collisions, true); index.rescan(); drain(index);
            query = {}; query.active = true; query.token = 20; query.axis = DensityAxis::RecordedUtc; query.columns = 96;
            frame = finish(index, query); check(frame.matched == 123 && frame.missingUtc == 4 && frame.knownUtc == 123, "known UTC versus absent populations separate");
            check(frame.columns == 1 && frame.rows == 1 && frame.bins.front().counts[0] == 41 && frame.bins.front().counts[1] == 41 && frame.bins.front().counts[2] == 41, "maximum zoom collision retains disjoint 5/6/7 counts");
            query.fit = false; query.viewport = frame.viewport; query.pick = true; query.pickArea = densityCell(frame, 0, 0); ++query.token;
            QSet<QString> membership;
            for (int page = 0; page < 3; ++page) {
                frame = finish(index, query);
                check(frame.pickTotal == 123 && frame.pickRows.size() == (page < 2 ? 50 : 23), "collision exact paginated page sizes");
                check(frame.pickHasOlder == (page < 2), "collision older flag exact");
                for (const auto& row : frame.pickRows) { check(!membership.contains(row.id), "collision pages do not duplicate"); membership.insert(row.id); }
                query.pickBefore = frame.pickRows.back().sequence; ++query.token;
            }
            check(membership.size() == 123, "all collision members reachable; no nearest-neighbour substitution");
            query.pick = false; query.currentSession = true; ++query.token;
            check(finish(index, query).matched == 0, "unassociated synthetic proofs not attributed to current run");
            const auto page = index.page({}); check(page.rows.size() == 50 && page.hasOlder, "full archive still paginates all proofs independently");
        }

        // Universal source identities: synthetic mechanics fixtures, including
        // multiple GPUs, CPU UUIDs, absent UUIDs and more devices than the legend.
        const QString genericRoot = QDir(temporary.path()).filePath("generic/state/riecoin");
        const QString genericCache = QDir(temporary.path()).filePath("generic.sqlite");
        QStringList genericIds, genericProtocols;
        for (int device = 0; device < 12; ++device) {
            const QString source = QStringLiteral("source-%1").arg(device, 2, 10, QChar('0'));
            auto proof = proofs.front(); proof.remove("gpu_uuid"); proof.remove("gpu_identity_sha256");
            proof["work_id"] = "generic-work"; proof["nonce_v1_uint256_hex"] = QString(64, '1');
            proof["timestamp_utc"] = "2026-08-26T12:30:00.123Z"; proof["prime_count"] = 5 + device % 3;
            proof["device_name"] = QStringLiteral("Synthetic device %1").arg(device);
            if (device < 3) proof["gpu_uuid"] = QStringLiteral("gpu-synthetic-%1").arg(device);
            else if (device == 3) proof["cpu_uuid"] = "cpu-synthetic-3";
            if (device == 0) proof["device_color"] = "#46c8ee"; // explicit fixture evidence, not a production seed
            genericIds << recordedDeviceIdentity(proof, source);
            const QString bridge = QDir(genericRoot).filePath("devices/" + source + "/generic-bridge");
            genericProtocols << QDir(bridge).filePath("protocol-events.jsonl");
            write(QDir(bridge).filePath("runs/generic-work/results.jsonl"), encode(proof));
            const QJsonObject start{{"phase", "stage_started"}, {"work_id", "generic-work"}, {"backend_pid", 1000 + device}, {"event_tick_ms", 1000}};
            const QJsonObject admitted{{"phase", "share_proof_admitted"}, {"work_id", "generic-work"}, {"backend_pid", 1000 + device}, {"event_tick_ms", 1001}, {"nonce_v1_uint256_hex", QString(64, '1')}};
            write(genericProtocols.back(), encode(start) + encode(admitted));
        }
        QSet<QString> genericProofIds;
        {
            Index index(genericRoot, genericCache); drain(index);
            const auto page = index.page({}); check(page.rows.size() == 12 && page.deviceSources.size() == 12, "arbitrary source directories discovered without hardware allowlist");
            for (const auto& row : page.rows) genericProofIds.insert(row.id);
            check(genericProofIds.size() == 12, "same work and nonce on different GPUs/CPUs preserve identities");
            DensityQuery query; query.active = true; query.token = 700; query.axis = DensityAxis::RecordedUtc;
            auto frame = finish(index, query);
            check(frame.matched == 12 && sum(frame) == 12 && frame.devices.size() == DENSITY_DEVICE_LEGEND && frame.additionalDevices, "bounded legend aggregates additional devices without dropping counts");
            qint64 extra = 0; for (const auto& bin : frame.bins) for (int n = 0; n < DENSITY_CLASS_COUNT; ++n) extra += bin.counts[DENSITY_DEVICE_LEGEND * DENSITY_CLASS_COUNT + n];
            check(extra == 4, "additional device counts explicitly retained");
            bool cpuFound = false; for (const auto& device : frame.devices) if (device.identity == "cpu-synthetic-3") cpuFound = device.kind == "cpu";
            check(cpuFound, "CPU UUID and kind retained, not called GPU");
            query.pick = true; query.fit = false; query.viewport = frame.viewport; query.pickArea = frame.viewport; ++query.token;
            frame = finish(index, query); QSet<QString> memberIdentities;
            for (const auto& row : frame.pickRows) memberIdentities.insert(scalar(row.metadata, "device_identity"));
            check(frame.pickTotal == 12 && memberIdentities.size() == 12, "all exact member device identities retained beyond rendering budget");
            for (const auto& id : genericIds) check(memberIdentities.contains(id), "UUID or observed source ID reachable in exact member list");
            query.pick = false; query.currentSession = true; ++query.token;
            check(finish(index, query).matched == 12, "current-session map covers every arbitrary GPU/CPU/source");
            const auto beforeAck = index.densityStep(0, query);
            write(genericProtocols.front(), encode(QJsonObject{{"phase", "share_proof_admitted"},
                {"work_id", "generic-work"}, {"backend_pid", 1000}, {"event_tick_ms", 3000},
                {"nonce_v1_uint256_hex", QString(64, '1')}}), true);
            index.rescan(); drain(index);
            const auto afterAck = index.densityStep(0, query);
            check(afterAck.complete && afterAck.snapshotRevision == beforeAck.snapshotRevision && !afterAck.newerData,
                  "new outcome for already linked proof does not invalidate current-session coordinates");
            write(genericProtocols.back(), encode(QJsonObject{{"phase", "stage_started"}, {"work_id", "generic-work"}, {"backend_pid", 9011}, {"event_tick_ms", 5000}}), true);
            index.rescan(); drain(index);
            check(index.densityStep(0, query).newerData, "arbitrary source session change invalidates current snapshot");
            ++query.token; check(finish(index, query).matched == 11, "new CPU/device session cannot inherit previous proof");
            query.currentSession = false; query.gpu = genericIds[3]; ++query.token;
            check(finish(index, query).matched == 1, "filter by CPU UUID exact");
            query.gpu = "source-10"; ++query.token; check(finish(index, query).matched == 1, "unlisted source filter exact beyond legend capacity");
            Query archive; archive.gpu = genericIds[3]; const auto cpu = index.page(archive);
            check(cpu.rows.size() == 1 && scalar(cpu.rows.front().data, "cpu_uuid") == genericIds[3], "archive preserves and finds CPU UUID");
        }
        {
            // Exercise cache migration: raw records and source journals survive;
            // only derived coordinate tables are rebuilt incrementally.
            { Db db(genericCache); sql(db.value, "UPDATE stats SET value=1 WHERE key='density_device_schema';"); }
            Index index(genericRoot, genericCache); drain(index); QSet<QString> rebuilt;
            for (const auto& row : index.page({}).rows) rebuilt.insert(row.id);
            DensityQuery query; query.active = true; query.token = 800;
            check(rebuilt == genericProofIds && finish(index, query).matched == 12, "coordinate migration retains all historical raw records and stable IDs");
        }
        {
            auto genericService = std::make_shared<Service>(genericRoot, genericCache);
            RiecoinConstellationGraph genericGraph(genericService, 0); genericGraph.resize(1100, 700); genericGraph.show();
            RiecoinResultArchiveWorkspace genericArchive(genericService, 1); genericArchive.resize(1100, 700); genericArchive.show();
            check(until([&] { return genericGraph.displayedFrame().complete && genericGraph.displayedFrame().matched == 12 && genericService->snapshot(1).rows.size() == 12; }), "generic graph/archive offscreen integration");
            auto* densityLegend = genericGraph.findChild<QLabel*>("riecoinDensityLegend");
            check(densityLegend && densityLegend->text().contains("5-of-7 min5-with-holes") &&
                  densityLegend->text().contains("6-of-7 min5-with-holes") &&
                  densityLegend->text().contains("7-of-7 strict Q7 candidate"),
                  "constellation legend names tuple classes without strict-prefix confusion");
            const QString legend = densityLegend ? densityLegend->text() : QString{};
            check(!legend.contains("RTX") && !legend.contains("Wizz", Qt::CaseInsensitive), "no fixture machine labels in generic UI");
            QHash<QString, QColor> colors;
            for (const auto& device : genericGraph.displayedFrame().devices) {
                const QColor supplied(device.color); if (supplied.isValid()) colors.insert(device.identity, supplied);
                const QColor color = HorizonDeviceVisuals::identityColor(colors, device.identity, device.kind);
                check(legend.contains(QStringLiteral("color:%1'>%2</span>").arg(color.name(), device.name.toHtmlEscaped())), "shared Gapcoin colour function uses recorded UUID/source identity");
            }
            auto* filter = genericArchive.findChild<QComboBox*>("riecoinArchiveGpu"); filter->setEditText(genericIds[3]);
            QMetaObject::invokeMethod(filter->lineEdit(), "editingFinished", Qt::DirectConnection);
            check(until([&] { return genericService->snapshot(1).query.gpu == genericIds[3] && genericService->snapshot(1).rows.size() == 1; }), "editable archive device filter accepts arbitrary CPU UUID");
            check(filter->count() <= 65, "source suggestions bounded independently of device corpus");
            genericGraph.hide(); genericArchive.hide();
        }

        {
            // Regression: globally spaced coordinates with only a small latest
            // session subset must fit CURRENT to that subset, not to the
            // all-history summary envelope.
            const QString scopedRoot = QDir(temporary.path()).filePath("scoped/state/riecoin");
            const QString scopedCache = QDir(temporary.path()).filePath("scoped.sqlite");
            { Index initialize(scopedRoot, scopedCache); }
            {
                Db db(scopedCache);
                sql(db.value,
                    "BEGIN;"
                    "INSERT INTO density_devices(identity,source_id,kind,name,color) VALUES('scope-device','scope-gpu','gpu','Scoped GPU','');"
                    "INSERT INTO density_points(seq,id,gpu,work,nonce,utc,bits,prime_count,device) VALUES"
                    "(100,'scope-old-100','scope-gpu','scope-old','old-100',NULL,2048,5,'scope-device'),"
                    "(10000,'scope-old-10000','scope-gpu','scope-old','old-10000',NULL,2048,5,'scope-device'),"
                    "(20000,'scope-old-20000','scope-gpu','scope-old','old-20000',NULL,2048,5,'scope-device'),"
                    "(900000,'scope-current-900000','scope-gpu','scope-current','current-900000',1787747400123,2048,5,'scope-device'),"
                    "(900050,'scope-current-no-utc','scope-gpu','scope-current','current-no-utc',NULL,2048,5,'scope-device'),"
                    "(900100,'scope-current-900100','scope-gpu','scope-current','current-900100',1787747401123,2048,5,'scope-device');"
                    "INSERT INTO density_summary(gpu,prime_count,timed,n,lo_seq,hi_seq,lo_utc,hi_utc,lo_bits,hi_bits) VALUES('scope-device',5,0,6,100,900100,0,0,2048,2048);"
                    "INSERT INTO density_sessions(point,session,event_seq) VALUES"
                    "(100,'old-session',100),(10000,'old-session',10000),(20000,'old-session',20000),"
                    "(900000,'current-session',900000),(900050,'current-session',900050),(900100,'current-session',900100);"
                    "INSERT INTO latest(gpu,session,mtime,source,position) VALUES('scope-gpu','current-session',1,1,1);"
                    "UPDATE stats SET value=900100 WHERE key='density_cursor';COMMIT;");
            }
            Index index(scopedRoot, scopedCache); drain(index);
            DensityQuery query; query.active = true; query.token = 900; query.currentSession = true;
            auto current = finish(index, query);
            check(current.matched == 3 && current.viewport.left == 900000 && current.viewport.right == 900101,
                  "current-session fit uses the spaced latest subset, not the global envelope");
            query.axis = DensityAxis::RecordedUtc; ++query.token;
            const auto timed = finish(index, query);
            check(timed.matched == 2 && timed.viewport.left == 1787747400123 &&
                  timed.viewport.right == 1787747401124 && timed.viewport.bottom == 2048 &&
                  timed.viewport.top == 2049,
                  "TIME fits only recorded UTC in the current session");
            query.currentSession = false; ++query.token;
            query.axis = DensityAxis::DiscoverySequence;
            const auto full = finish(index, query);
            check(full.matched == 6 && full.viewport.left == 100 && full.viewport.right == 900101,
                  "full-history fit retains every globally spaced coordinate");
        }

        {
            const QString replacedRoot = QDir(temporary.path()).filePath("replacement/state/riecoin");
            QByteArray records;
            for (int n = 0; n < 2; ++n) { auto proof = proofs.front(); proof["gpu_uuid"] = QStringLiteral("gpu-replacement-%1").arg(n); records += encode(proof); }
            write(QDir(replacedRoot).filePath("devices/reused-source/bridge/runs/work/results.jsonl"), records);
            Index index(replacedRoot, QDir(temporary.path()).filePath("replacement.sqlite")); drain(index);
            Query filter; filter.gpu = "gpu-replacement-0";
            check(index.page(filter).rows.size() == 1, "UUID filter must not include another historical device on reused source path");
            filter.gpu = "reused-source"; check(index.page(filter).rows.size() == 2, "source filter intentionally retains every historical UUID on that source");
        }

        const QString largeRoot = QDir(temporary.path()).filePath("empty-source"), largeCache = QDir(temporary.path()).filePath("million.sqlite");
        { Index initialize(largeRoot, largeCache); }
        QElapsedTimer benchmark; benchmark.start();
        {
            Db db(largeCache);
            sql(db.value,
                "BEGIN;"
                "WITH RECURSIVE numbers(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM numbers WHERE n<1000000) "
                "INSERT INTO density_points(seq,id,gpu,work,nonce,utc,bits,prime_count) SELECT n,'synthetic-coordinate:'||n,CASE n%2 WHEN 0 THEN 'synthetic-device-a' ELSE 'synthetic-device-b' END,'synthetic','',CASE WHEN n%5=0 THEN NULL ELSE 1787747400123+CASE WHEN n<20000 THEN 0 ELSE n/200 END END,1154+n%3,5+n%3 FROM numbers;"
                "INSERT INTO density_summary SELECT gpu,prime_count,utc IS NOT NULL,count(*),min(seq),max(seq),coalesce(min(utc),0),coalesce(max(utc),0),min(bits),max(bits) FROM density_points GROUP BY gpu,prime_count,utc IS NOT NULL;"
                "UPDATE stats SET value=1000000 WHERE key='density_cursor';COMMIT;");
        }
        const qint64 fixtureMs = benchmark.elapsed(); benchmark.restart(); qint64 maxStepMicros{}; int scanCalls{};
        {
            Index index(largeRoot, largeCache);
            DensityQuery query; query.active = true; query.token = 1; query.columns = 96; query.rows = 48;
            const auto frame = finish(index, query, 0, &maxStepMicros, &scanCalls);
            check(frame.matched == 1000000 && sum(frame) == 1000000 && frame.visited == 1000000, "one million synthetic coordinate counts conserved exactly");
            check(frame.knownUtc == 800000 && frame.missingUtc == 200000, "million known/absent UTC conserved");
            check(scanCalls == 489, "million scan uses fixed 2048-row batches");
            const qint64 fullScanMs = benchmark.elapsed();
            query.fit = false; query.viewport = {500001, 500011, 1154, 1157}; ++query.token;
            auto narrow = finish(index, query); check(narrow.matched == 10 && narrow.visited == 10, "narrow sequence viewport seeks exact range, no corpus scan");
            query.axis = DensityAxis::RecordedUtc; query.viewport = {1787747400123 + 100, 1787747400123 + 101, 1154, 1157}; ++query.token;
            narrow = finish(index, query); check(narrow.matched == 160 && narrow.visited == 160, "narrow UTC viewport uses indexed range and excludes absent times");
            query.gpu = "synthetic-device-a"; ++query.token; check(finish(index, query).matched == 80, "large index source filter exact");
            query.gpu.clear(); query.viewport = {1787747400123, 1787747400124, 1154, 1157}; ++query.token;
            narrow = finish(index, query); check(narrow.matched == 16000 && narrow.visited == 16000, "large identical-UTC collision keyset remains bounded");
            std::cout << "R111 SYNTHETIC_COORDINATE_ONLY points=1000000 fixture_ms=" << fixtureMs << " full_scan_ms=" << fullScanMs
                      << " calls=" << scanCalls << " max_step_us=" << maxStepMicros << " fixed_bins=" << frame.bins.size()
                      << " max_SQL_VM_steps=" << frame.maxQueryVmSteps
                      << " max_rows_per_step=2048 max_membership_rows=50 real_mining_rate_claim=false\n";
        }

        {
            // UI regression: a replacement scan is double-buffered.  Neither
            // the first large scan nor a changed-axis rescan may expose a
            // same-token partial frame to either shared graph instance.
            auto buffered = std::make_shared<Service>(largeRoot, largeCache);
            RiecoinConstellationGraph graph(buffered, 0); graph.resize(1100, 660); graph.show();
            bool exposedPartial = false;
            check(until([&] {
                const auto raw = buffered->densitySnapshot(0);
                const auto shown = graph.displayedFrame();
                if (raw.token && !raw.complete && shown.token == raw.token && !shown.complete) exposedPartial = true;
                return shown.complete && shown.matched == 1000000;
            }, 30000), "atomic graph first complete snapshot");
            check(!exposedPartial && graph.presentationSwaps() == 1,
                  "partial first scan never published and complete token swaps once");

            const auto stable = graph.displayedFrame();
            auto* axis = graph.findChild<QComboBox*>("riecoinDensityAxis");
            axis->setCurrentIndex(1);
            check(graph.presentationPending() && graph.displayedFrame().token == stable.token,
                  "changed-axis request retains last complete frame immediately");
            bool replacementPartialExposed = false;
            check(until([&] {
                const auto raw = buffered->densitySnapshot(0);
                const auto shown = graph.displayedFrame();
                if (raw.token != stable.token && raw.token && !raw.complete &&
                    (shown.token != stable.token || !shown.complete)) replacementPartialExposed = true;
                return shown.complete && shown.token != stable.token && shown.matched == 800000;
            }, 30000), "atomic changed-axis replacement completes");
            check(!replacementPartialExposed && graph.presentationSwaps() == 2,
                  "stable frame retained throughout replacement and swapped exactly once");
            graph.hide();
        }

        qint64 cancelMs{};
        {
            auto cancelling = std::make_unique<Service>(largeRoot, largeCache);
            DensityQuery active; active.active = true; active.token = 100; cancelling->requestDensity(0, active);
            check(until([&] { return cancelling->densitySnapshot(0).visited > 0; }), "large background scan started for cancellation test");
            QElapsedTimer cancelClock; cancelClock.start(); cancelling.reset(); cancelMs = cancelClock.elapsed();
            check(cancelMs < 2000, "large background query cancellation bounded");
        }

        auto service = std::make_shared<Service>(root, cache);
        RiecoinConstellationGraph graph(service, 1); graph.resize(1100, 660); graph.show();
        check(!graph.findChild<QWidget*>("riecoinTimeRanges")->isVisibleTo(&graph) &&
              graph.findChild<QWidget*>("riecoinTimeControl")->isVisibleTo(&graph),
              "Gapcoin parity: time presets shown on TIME; explicit axis control remains accessible");
        QElapsedTimer heartbeat; heartbeat.start(); qint64 previousTick{}, maxGap{}; int ticks{};
        QTimer timer; timer.setInterval(2); QObject::connect(&timer, &QTimer::timeout, [&] { const auto now = heartbeat.elapsed(); if (ticks) maxGap = std::max(maxGap, now - previousTick); previousTick = now; ++ticks; }); timer.start();
        check(until([&] { return graph.displayedFrame().complete && graph.displayedFrame().matched == 127; }), "offscreen graph gets real plus explicitly synthetic fixture data");
        graph.selectRecord(stableId); check(until([&] { return graph.displayedFrame().selectedFound; }), "widget selected details loaded");
        graph.zoomTo({stableSequence + 10000, stableSequence + 10001, 1, 4097});
        check(until([&] { return graph.displayedFrame().complete && graph.displayedFrame().matched == 0 && !graph.displayedFrame().selectedInside; }), "widget selection stable outside zoom");
        check(graph.selectedRecordId() == stableId && graph.findChild<QPlainTextEdit*>("riecoinDensityDetails")->toPlainText().contains("SELECTED PROOF RETAINED"), "widget retained details explicit");
        auto* axis = graph.findChild<QComboBox*>("riecoinDensityAxis"); axis->setCurrentIndex(1);
        check(graph.findChild<QWidget*>("riecoinTimeRanges")->isVisibleTo(&graph),"TIME shows canonical presets");
        check(until([&] { return graph.displayedFrame().complete && graph.displayedFrame().matched == 123; }), "widget UTC known-only axis");
        graph.pickCell(0, 0); check(until([&] { return graph.displayedFrame().pickComplete; }), "widget exact collision list");
        check(graph.findChild<QTableWidget*>("riecoinDensityMembers")->rowCount() == 50 && graph.selectedRecordId() == stableId, "collision does not arbitrarily replace selection");
        const QPixmap rendered = graph.grab(); check(!rendered.isNull(), "bounded graph canvas renders offscreen");
        DensityQuery slot0; slot0.active = true; slot0.token = 500; slot0.gpu = "rtx3090"; service->requestDensity(0, slot0);
        Query table; table.kind = 1; table.gpu = "rtx3060"; service->request(1, table);
        check(until([&] { return service->densitySnapshot(0).complete && service->snapshot(1).query.kind == 1; }), "graph and table request consumers independent");
        check(service->densitySnapshot(0).matched == 2 && graph.displayedFrame().matched == 123, "two graph slots isolated from each other and archive table");
        check(ticks > 10 && maxGap < 250, "offscreen UI event loop remains responsive");
        timer.stop(); graph.hide();
        std::cout << "R109/R111/R112 PASS checks=" << checks << " real_proofs=4 real_GPUs=2 no_fake_UTC=true collision_records=123 real_Q7_in_fixture=0"
                  << " UI_ticks=" << ticks << " max_UI_gap_ms=" << maxGap << " cancel_ms=" << cancelMs << " runtime_or_GPU_started=false\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "R109/R111/R112 FAIL after_checks=" << checks << " reason=" << error.what() << '\n'; return 1;
    }
}
