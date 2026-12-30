#include "target_curve.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <cassert>
#include <cstdlib>
#include <functional>
#include <iostream>

#undef assert
#define assert(condition) \
    do { if (!(condition)) { std::cerr << "CHECK failed: " #condition << " line " << __LINE__ << '\n'; std::abort(); } } while (false)

namespace {

const QDateTime NOW_UTC = QDateTime::fromString(
    QStringLiteral("2026-03-29T01:00:10Z"), Qt::ISODate);

QJsonObject Point(qint64 height, const QString& hash, qint64 blockTime,
                  const QString& requiredMeritQ48)
{
    return QJsonObject{
        {QStringLiteral("height"), height},
        {QStringLiteral("block_hash"), hash},
        {QStringLiteral("block_time"), blockTime},
        {QStringLiteral("work_type"), QStringLiteral("frontier-hash-window-v0")},
        {QStringLiteral("confirmations"), 12},
        {QStringLiteral("required_merit_q48"), requiredMeritQ48},
    };
}

QJsonObject ValidRoot()
{
    const qint64 firstTime = QDateTime::fromString(
        QStringLiteral("2026-03-29T00:59:00Z"), Qt::ISODate).toSecsSinceEpoch();
    const qint64 secondTime = QDateTime::fromString(
        QStringLiteral("2026-03-29T01:00:00Z"), Qt::ISODate).toSecsSinceEpoch();
    return QJsonObject{
        {QStringLiteral("schema"), QStringLiteral("gapcoin-frontier-target-curve-v1")},
        {QStringLiteral("source"), QJsonObject{
             {QStringLiteral("rpc"), QStringLiteral("getblockhash+getblockheader")},
             {QStringLiteral("chain"), QStringLiteral("test")},
             {QStringLiteral("genesis"), QStringLiteral(
                  "44bbd1908c09ebeb2c420698d8443f75ead2b51d642b02efe2d82d8e32d22db6")},
         }},
        {QStringLiteral("observed_utc"), QStringLiteral("2026-03-29T01:00:00Z")},
        {QStringLiteral("points"), QJsonArray{
             Point(100, QString(64, QLatin1Char('a')), firstTime,
                   QStringLiteral("5348024557502464")),
             Point(101, QString(64, QLatin1Char('b')), secondTime,
                   QStringLiteral("6051711999279104")),
         }},
    };
}

FrontierTargetCurveLoadResult Parse(const QJsonObject& root)
{
    return FrontierParseTargetCurveSnapshot(
        QJsonDocument(root).toJson(QJsonDocument::Compact), NOW_UTC);
}

void ExpectRejected(const QJsonObject& root)
{
    const FrontierTargetCurveLoadResult result = Parse(root);
    assert(!result.accepted);
    assert(!result.error.isEmpty());
}

QJsonObject FirstPoint(QJsonObject root, const std::function<void(QJsonObject&)>& mutate)
{
    QJsonArray points = root.value(QStringLiteral("points")).toArray();
    QJsonObject point = points.at(0).toObject();
    mutate(point);
    points.replace(0, point);
    root.insert(QStringLiteral("points"), points);
    return root;
}

} // namespace

int main()
{
    const FrontierTargetCurveLoadResult valid = Parse(ValidRoot());
    assert(valid.accepted);
    assert(valid.error.isEmpty());
    assert(valid.snapshot.points.size() == 2);
    assert(valid.snapshot.points.at(0).requiredMeritQ48 == 19ULL * FRONTIER_TARGET_CURVE_Q48);
    assert(valid.snapshot.points.at(0).targetMerit == 19.0);
    assert(valid.snapshot.points.at(1).targetMerit == 21.5);

    const QDateTime utcInstant = QDateTime::fromString(
        QStringLiteral("2026-03-29T01:00:00Z"), Qt::ISODate);
    const QDateTime parisDstInstant = QDateTime::fromString(
        QStringLiteral("2026-03-29T03:00:00+02:00"), Qt::ISODate);
    assert(utcInstant.toSecsSinceEpoch() == parisDstInstant.toSecsSinceEpoch());
    const FrontierTargetCurvePoint* utcPoint = valid.snapshot.lookupAtOrBefore(utcInstant);
    const FrontierTargetCurvePoint* dstPoint = valid.snapshot.lookupAtOrBefore(parisDstInstant);
    assert(utcPoint != nullptr && dstPoint != nullptr);
    assert(utcPoint->height == 101 && dstPoint->height == 101);
    assert(valid.snapshot.lookupAtOrBefore(
        QDateTime::fromString(QStringLiteral("2026-03-29T00:58:59Z"), Qt::ISODate)) == nullptr);

    QJsonObject missingQ48 = FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.remove(QStringLiteral("required_merit_q48"));
    });
    ExpectRejected(missingQ48);

    QJsonObject legacyDifficultyOnly = FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.remove(QStringLiteral("required_merit_q48"));
        point.insert(QStringLiteral("difficulty"), 19.0);
    });
    ExpectRejected(legacyDifficultyOnly);

    QJsonObject wrongIdentity = ValidRoot();
    QJsonObject source = wrongIdentity.value(QStringLiteral("source")).toObject();
    source.insert(QStringLiteral("chain"), QStringLiteral("main"));
    wrongIdentity.insert(QStringLiteral("source"), source);
    ExpectRejected(wrongIdentity);

    QJsonObject wrongSchema = ValidRoot();
    wrongSchema.insert(QStringLiteral("schema"),
                       QStringLiteral("gapcoin-frontier-target-curve-v0"));
    ExpectRejected(wrongSchema);

    QJsonObject wrongRpc = ValidRoot();
    source = wrongRpc.value(QStringLiteral("source")).toObject();
    source.insert(QStringLiteral("rpc"), QStringLiteral("getblockheader"));
    wrongRpc.insert(QStringLiteral("source"), source);
    ExpectRejected(wrongRpc);

    QJsonObject wrongGenesis = ValidRoot();
    source = wrongGenesis.value(QStringLiteral("source")).toObject();
    source.insert(QStringLiteral("genesis"), QString(64, QLatin1Char('0')));
    wrongGenesis.insert(QStringLiteral("source"), source);
    ExpectRejected(wrongGenesis);

    QJsonObject stale = ValidRoot();
    stale.insert(QStringLiteral("observed_utc"), QStringLiteral("2026-03-29T00:59:39Z"));
    ExpectRejected(stale);

    QJsonObject heightGap = ValidRoot();
    QJsonArray gapPoints = heightGap.value(QStringLiteral("points")).toArray();
    QJsonObject second = gapPoints.at(1).toObject();
    second.insert(QStringLiteral("height"), 102);
    gapPoints.replace(1, second);
    heightGap.insert(QStringLiteral("points"), gapPoints);
    ExpectRejected(heightGap);

    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("required_merit_q48"), QStringLiteral("05348024557502464"));
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("required_merit_q48"),
                     QStringLiteral("18446744073709551616"));
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("work_type"), QStringLiteral("legacy-gap-work"));
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("height"), -1);
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("block_hash"), QString(63, QLatin1Char('a')));
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("block_time"), 1.5);
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("confirmations"), -1);
    }));
    ExpectRejected(FirstPoint(ValidRoot(), [](QJsonObject& point) {
        point.insert(QStringLiteral("unexpected"), true);
    }));

    QJsonObject empty = ValidRoot();
    empty.insert(QStringLiteral("points"), QJsonArray{});
    ExpectRejected(empty);

    QJsonArray tooMany;
    const qint64 baseTime = NOW_UTC.toSecsSinceEpoch() - 513;
    for (int index = 0; index < 513; ++index) {
        tooMany.push_back(Point(index, QString(64, QLatin1Char('c')),
                                baseTime + index, QStringLiteral("281474976710656")));
    }
    QJsonObject oversized = ValidRoot();
    oversized.insert(QStringLiteral("points"), tooMany);
    ExpectRejected(oversized);

    std::cout << "TARGET_CURVE_VALID_Q48=19/21.5 DST_EPOCH_INVARIANT "
                 "MISSING_Q48_LEGACY_IDENTITY_STALE_HEIGHTS_REJECTED PASS\n";
    return 0;
}
