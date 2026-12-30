#include "horizon_graph_model.h"

#include <QCoreApplication>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <cassert>
#include <iostream>

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    const auto presets = FrontierGraphRangePresets();
    assert(presets.size() == 12);
    assert(FrontierGraphRangeDurationMs(FrontierGraphRange::OneMinute) == 60'000);
    assert(FrontierGraphRangeDurationMs(FrontierGraphRange::SixMonths).has_value());
    assert(FrontierGraphRangeLabel(FrontierGraphRange::SixMonths) == QStringLiteral("6mo"));
    assert(!FrontierGraphRangeDurationMs(FrontierGraphRange::All).has_value());

    const QVector<FrontierGraphEvent> events{
        {1'000, 101, 20.0, "gpu-a", "GPU", "run-a", "a", "EXACT", "accepted"},
        {2'000, 102, 20.1, "cpu-a", "CPU", "run-a", "b", "EXACT", "rejected_or_stale"},
        {3'000, 103, 20.2, "gpu-b", "GPU", "run-b", "c", "CANDIDATE", "stale"},
        {4'000, 104, 20.3, "cpu-a", "CPU", "run-a", "d", "CANDIDATE", {}},
    };
    const FrontierGraphAggregate all = FrontierAggregateGraphEvents(events);
    assert(all.accepted == 1 && all.rejected == 1 && all.stale == 1 && all.pending == 1);
    assert(all.total() == events.size() && all.countAgrees());
    assert(FrontierClassifyGraphStatus(QStringLiteral("STALE")) == FrontierGraphStatus::Stale);
    assert(FrontierClassifyGraphStatus(QStringLiteral("REJECTED")) == FrontierGraphStatus::Rejected);
    for (const auto* state : {"unverified", "not_exact", "uncertified", "not_host_validated", "unaccepted"})
        assert(FrontierClassifyGraphStatus(QString::fromLatin1(state)) == FrontierGraphStatus::Pending);
    for (const auto* outcomeText : {"unaccepted", "unconfirmed", "not_accepted", "confirmation_pending"})
        assert(FrontierClassifyGraphStatus(QStringLiteral("CANDIDATE"), QString::fromLatin1(outcomeText)) == FrontierGraphStatus::Pending);
    for (const auto* state : {"EXACT", "exact_pass", "exact_gap", "exact_prime_gap", "certified", "host_validated", "verified"})
        assert(FrontierClassifyGraphStatus(QString::fromLatin1(state)) == FrontierGraphStatus::Accepted);
    assert(FrontierClassifyGraphStatus(QStringLiteral("EXACT"), QStringLiteral("rejected")) == FrontierGraphStatus::Rejected);
    assert(FrontierClassifyGraphStatus(QStringLiteral("EXACT"), QStringLiteral("stale")) == FrontierGraphStatus::Stale);
    assert(FrontierClassifyGraphStatus(QStringLiteral("CANDIDATE"), QStringLiteral("accepted_pending_canonical")) == FrontierGraphStatus::Accepted);
    const FrontierGraphAggregate current = FrontierAggregateGraphEvents(
        events, QSet<QString>{QStringLiteral("run-a")}, true, 1'500);
    assert(current.total() == 2 && current.rejected == 1 && current.pending == 1);

    FrontierGraphQuery query;
    query.axis = FrontierGraphXAxis::Length;
    query.minLength = 100;
    query.maxLength = 105;
    query.maxPoints = 2;
    const QVector<FrontierGraphLodPoint> lod = FrontierGraphLodQuery(events, query);
    assert(lod.size() <= 2);
    std::uint64_t members = 0;
    for (const auto& point : lod) members += point.members;
    assert(members == events.size());

    QTemporaryDir temporary;
    assert(temporary.isValid());
    const QString path = temporary.filePath(QStringLiteral("events.jsonl"));
    QFile file(path);
    assert(file.open(QIODevice::WriteOnly | QIODevice::Text));
    for (const FrontierGraphEvent& event : events) {
        const QJsonObject object{
            {QStringLiteral("observed_utc"),
             QDateTime::fromMSecsSinceEpoch(event.timestampMs, QTimeZone::UTC)
                 .toString(Qt::ISODateWithMs)},
            {QStringLiteral("gap"), QString::number(event.length)},
            {QStringLiteral("merit"), QString::number(event.merit, 'g', 17)},
            {QStringLiteral("run_id"), event.runId},
            {QStringLiteral("candidate_id"), event.candidateId},
            {QStringLiteral("proof_state"), event.status},
            {QStringLiteral("network_outcome"), event.networkOutcome},
        };
        file.write(QJsonDocument(object).toJson(QJsonDocument::Compact) + '\n');
    }
    file.close();

    FrontierGraphDataQuery data;
    QString error;
    assert(data.beginIndex(path, &error));
    while (!data.indexComplete()) assert(data.indexStep(1));
    assert(data.indexedLines() == events.size());
    assert(data.sparseIndexSize() >= 1);
    const FrontierGraphDiskQueryResult disk = data.query(query);
    assert(disk.complete && disk.recordsMatched == events.size() && disk.points.size() <= 2);

    const QDateTime when = QDateTime::fromMSecsSinceEpoch(2'000, QTimeZone::UTC);
    FrontierGraphNetworkOutcome outcome;
    outcome.runId = QStringLiteral("run-a");
    outcome.candidateId = QString(64, QLatin1Char('a'));
    outcome.outcome = QStringLiteral("rejected_or_stale");
    outcome.observedUtc = when;
    outcome.outcomeId = FrontierGraphNetworkOutcomeId(
        outcome.runId, outcome.candidateId, outcome.outcome, outcome.observedUtc);
    const auto parsed = FrontierParseGraphNetworkOutcome(
        FrontierGraphNetworkOutcomeObject(outcome));
    assert(parsed.has_value() && parsed->outcome == outcome.outcome);

    std::cout << "HORIZON_GRAPH_MODEL PASS ranges=1m..1y+All lod="
              << lod.size() << " disk_lines=" << disk.linesRead << '\n';
    return 0;
}
