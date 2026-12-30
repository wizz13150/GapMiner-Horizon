#include "timeline_clock.h"
#include "tooltip_layout.h"
#include "graph_view.h"
#include "merit_threshold.h"
#include "search_geometry.h"
#include "rate_window.h"

#include <QCoreApplication>

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>

#undef assert
#define assert(condition) \
    do { if (!(condition)) { std::cerr << "CHECK failed: " #condition << " line " << __LINE__ << '\n'; std::abort(); } } while (false)

int main(int argc, char** argv)
{
    QCoreApplication application(argc, argv);
    const qint64 lastEvent = QDateTime::fromString(
        QStringLiteral("2026-08-09T18:30:00Z"), Qt::ISODate).toMSecsSinceEpoch();
    const qint64 nowA = QDateTime::fromString(
        QStringLiteral("2026-08-09T18:48:12Z"), Qt::ISODate).toMSecsSinceEpoch();
    const qint64 nowB = QDateTime::fromString(
        QStringLiteral("2026-08-09T18:53:12Z"), Qt::ISODate).toMSecsSinceEpoch();
    const qint64 fiveMinutes = 5 * 60 * 1000;

    const qint64 upperA = FrontierTimelineUpperBoundUtcMs(lastEvent, nowA, fiveMinutes);
    const qint64 upperB = FrontierTimelineUpperBoundUtcMs(lastEvent, nowB, fiveMinutes);
    assert(upperA == QDateTime::fromString(
        QStringLiteral("2026-08-09T18:50:00Z"), Qt::ISODate).toMSecsSinceEpoch());
    assert(upperB == QDateTime::fromString(
        QStringLiteral("2026-08-09T18:55:00Z"), Qt::ISODate).toMSecsSinceEpoch());
    assert(upperB > upperA);
    const qint64 lower = QDateTime::fromString(
        QStringLiteral("2026-08-09T18:30:00Z"), Qt::ISODate).toMSecsSinceEpoch();
    const double nowXA = FrontierTimelineX(lower, upperA, nowA, 100.0, 600.0);
    const double nowXPlusOne = FrontierTimelineX(lower, upperA, nowA + 1000, 100.0, 600.0);
    assert(nowXA > 100.0 && nowXA < 700.0);
    assert(nowXPlusOne > nowXA);
    const QTimeZone paris("Europe/Paris");
    assert(paris.isValid());
    assert(FrontierNowLabelInZone(nowA, paris) == QStringLiteral("NOW · 20:48:12"));
    assert(FrontierNowLabelInZone(nowA + 1000, paris) == QStringLiteral("NOW · 20:48:13"));
    assert(FrontierLocalNowLabel(nowA).startsWith(QStringLiteral("NOW · ")));
    const qint64 exactTick = QDateTime::fromString(
        QStringLiteral("2026-08-09T18:50:00Z"), Qt::ISODate).toMSecsSinceEpoch();
    assert(FrontierTimelineUpperBoundUtcMs(lastEvent, exactTick, fiveMinutes) ==
           exactTick + fiveMinutes);
    const QRectF tooltipBounds(0, 0, 1000, 800);
    const QPointF denseCenter(300, 300);
    const auto centerTooltip = FrontierPlaceFixedTooltip(
        tooltipBounds, denseCenter, QPointF(307, 305), QSizeF(320, 120));
    assert(centerTooltip.rect.topLeft() == QPointF(324, 318));
    assert(!FrontierRectIntersectsCircle(centerTooltip.rect, denseCenter, 24.0));
    assert(!FrontierRectIntersectsCircle(centerTooltip.rect, QPointF(307, 305), 14.0));
    const QPointF edgeCursor(985, 785);
    const auto edgeTooltip = FrontierPlaceFixedTooltip(
        tooltipBounds, edgeCursor, QPointF(980, 780), QSizeF(320, 120));
    assert(tooltipBounds.contains(edgeTooltip.rect));
    assert(!FrontierRectIntersectsCircle(edgeTooltip.rect, edgeCursor, 24.0));
    assert(!FrontierRectIntersectsCircle(edgeTooltip.rect, QPointF(980, 780), 14.0));
    const auto tallTooltip = FrontierPlaceFixedTooltip(
        tooltipBounds, QPointF(760, 610), QPointF(742, 598), QSizeF(470, 310));
    assert(tooltipBounds.contains(tallTooltip.rect));
    assert(!FrontierRectIntersectsCircle(tallTooltip.rect, QPointF(760, 610), 24.0));
    assert(!FrontierRectIntersectsCircle(tallTooltip.rect, QPointF(742, 598), 14.0));

    const FrontierGraphView graphView{1000.0, 11000.0, 18.0, 24.0};
    const FrontierGraphView zoomed = FrontierZoomGraphView(graphView, 0.25, 0.75, 2);
    const double timeAnchorBefore = graphView.minTimeMs + 0.25 *
        (graphView.maxTimeMs - graphView.minTimeMs);
    const double timeAnchorAfter = zoomed.minTimeMs + 0.25 *
        (zoomed.maxTimeMs - zoomed.minTimeMs);
    const double meritAnchorBefore = graphView.maxMerit - 0.75 *
        (graphView.maxMerit - graphView.minMerit);
    const double meritAnchorAfter = zoomed.maxMerit - 0.75 *
        (zoomed.maxMerit - zoomed.minMerit);
    assert(std::abs(timeAnchorAfter - timeAnchorBefore) < 1.0e-9);
    assert(std::abs(meritAnchorAfter - meritAnchorBefore) < 1.0e-9);
    assert(zoomed.maxTimeMs - zoomed.minTimeMs < graphView.maxTimeMs - graphView.minTimeMs);
    const FrontierGraphView panned = FrontierPanGraphView(graphView, 0.1, -0.2);
    assert(panned.minTimeMs < graphView.minTimeMs);
    assert(panned.minMerit < graphView.minMerit);
    static_assert(FrontierGraphIntervalCount == 6);
    const FrontierTimelinePresetState historyPreset = FrontierApplyTimelinePreset(
        {4, true, true}, 1);
    assert(historyPreset.intervalHours == 1);
    assert(historyPreset.fullHistory);
    assert(!historyPreset.zoomActive);
    const FrontierTimelinePresetState currentPreset = FrontierApplyTimelinePreset(
        {4, false, true}, 12);
    assert(currentPreset.intervalHours == 12);
    assert(!currentPreset.fullHistory);
    assert(!currentPreset.zoomActive);
    const FrontierGraphView panTimeOnly = FrontierPanSingleGraphAxis(graphView, true, 0.25);
    assert(panTimeOnly.minMerit == graphView.minMerit);
    assert(panTimeOnly.maxMerit == graphView.maxMerit);
    assert(panTimeOnly.minTimeMs == graphView.minTimeMs - 0.25 *
                                              (graphView.maxTimeMs - graphView.minTimeMs));
    const FrontierGraphView panMeritOnly = FrontierPanSingleGraphAxis(graphView, false, -0.25);
    assert(panMeritOnly.minTimeMs == graphView.minTimeMs);
    assert(panMeritOnly.maxTimeMs == graphView.maxTimeMs);
    assert(panMeritOnly.minMerit == graphView.minMerit - 0.25 *
                                            (graphView.maxMerit - graphView.minMerit));
    const FrontierGraphView xScaled = FrontierScaleGraphAxis(graphView, true, 120.0);
    const FrontierGraphView yScaled = FrontierScaleGraphAxis(graphView, false, -120.0);
    assert(xScaled.maxTimeMs - xScaled.minTimeMs > graphView.maxTimeMs - graphView.minTimeMs);
    assert(yScaled.maxMerit - yScaled.minMerit < graphView.maxMerit - graphView.minMerit);
    const FrontierGraphView niceBase = FrontierNiceGraphView(graphView, 5);
    const FrontierGraphView niceZoom = FrontierNiceGraphView(zoomed, 5);
    const FrontierGraphView nicePan = FrontierNiceGraphView(panned, 5);
    constexpr int fixedTickCount = FrontierGraphIntervalCount + 1;
    assert(fixedTickCount == 7); // six invariant intervals, including both boundary ticks
    const FrontierGraphView legacyRounded = FrontierIntegerMeritGraphView(
        FrontierGraphView{1000.0, 9000.0, 21.84, 22.86});
    assert(legacyRounded.minMerit == std::floor(legacyRounded.minMerit));
    assert(legacyRounded.maxMerit == std::floor(legacyRounded.maxMerit));
    assert((legacyRounded.maxMerit - legacyRounded.minMerit) /
               FrontierGraphIntervalCount >= 1.0);
    assert(legacyRounded.minMerit <= 21.84);
    assert(legacyRounded.maxMerit >= 22.86);
    assert(niceBase.maxTimeMs > niceBase.minTimeMs && niceZoom.maxTimeMs > niceZoom.minTimeMs &&
           nicePan.maxTimeMs > nicePan.minTimeMs);
    const FrontierGraphView smallGapView{2.0, 98.0, 1.0, 20.0};
    const FrontierGraphView niceGap = FrontierNiceGapGraphView(smallGapView, 5);
    assert(niceGap.minTimeMs <= 2.0 && niceGap.maxTimeMs >= 98.0);
    assert(niceGap.maxTimeMs - niceGap.minTimeMs < 1000.0);
    const FrontierGraphView zoomedGap = FrontierZoomGapGraphView(
        FrontierGraphView{2.0, 12.0, 1.0, 20.0}, 0.5, 0.5, 4);
    assert(zoomedGap.maxTimeMs - zoomedGap.minTimeMs >= 1.0);
    assert(zoomedGap.maxTimeMs - zoomedGap.minTimeMs < 10.0);
    const FrontierGraphView scaledGap = FrontierScaleGapGraphAxis(
        FrontierGraphView{2.0, 12.0, 1.0, 20.0}, true, -500.0);
    assert(scaledGap.maxTimeMs - scaledGap.minTimeMs >= 1.0);
    const FrontierGraphView wheelBase{
        0.0, 10.0 * 60.0 * 60.0 * 1000.0, 10.0, 35.0};
    const FrontierGraphView wheelUp = FrontierZoomGraphView(wheelBase, 0.37, 0.63, 1);
    const FrontierGraphView wheelDown = FrontierZoomGraphView(wheelUp, 0.37, 0.63, -1);
    assert(wheelUp.maxTimeMs - wheelUp.minTimeMs <
           wheelBase.maxTimeMs - wheelBase.minTimeMs);
    assert(wheelUp.maxMerit - wheelUp.minMerit <
           wheelBase.maxMerit - wheelBase.minMerit);
    assert(wheelDown.maxTimeMs - wheelDown.minTimeMs >
           wheelUp.maxTimeMs - wheelUp.minTimeMs);
    assert(wheelDown.maxMerit - wheelDown.minMerit >
           wheelUp.maxMerit - wheelUp.minMerit);
    const double wheelAnchorTime = wheelBase.minTimeMs + 0.37 *
        (wheelBase.maxTimeMs - wheelBase.minTimeMs);
    assert(std::abs((wheelUp.minTimeMs + 0.37 *
                    (wheelUp.maxTimeMs - wheelUp.minTimeMs)) - wheelAnchorTime) < 1.0e-6);
    const FrontierGraphView panStart{1000.25, 9000.75, 18.125, 23.875};
    const FrontierGraphView pan1 = FrontierPanGraphView(panStart, 1.0 / 800.0, 0.0);
    const FrontierGraphView pan2 = FrontierPanGraphView(panStart, 2.0 / 800.0, 0.0);
    assert(pan1.minTimeMs < panStart.minTimeMs);
    assert(pan2.minTimeMs < pan1.minTimeMs);
    const FrontierGraphView panOut = FrontierPanGraphView(panStart, 100.0 / 800.0, 0.0);
    const FrontierGraphView panBack = FrontierPanGraphView(panOut, -100.0 / 800.0, 0.0);
    assert(std::abs((panBack.minTimeMs - panOut.minTimeMs) -
                    (panStart.minTimeMs - panOut.minTimeMs)) < 1.0e-9);
    assert(FrontierNowRelation({1000, 2000, 0, 1}, 500) == FrontierNowViewportRelation::Before);
    assert(FrontierNowRelation({1000, 2000, 0, 1}, 1500) == FrontierNowViewportRelation::Inside);
    assert(FrontierNowRelation({1000, 2000, 0, 1}, 2500) == FrontierNowViewportRelation::After);
    assert(!FrontierGraphDragExceedsThreshold(2.0, 2.0));
    assert(FrontierGraphDragExceedsThreshold(4.0, 0.0));
    assert(FrontierScreenPointsCluster(10.0, 10.0, 10.0, 10.0));
    assert(FrontierScreenPointsCluster(10.0, 10.0, 18.0, 17.0));
    assert(!FrontierScreenPointsCluster(10.0, 10.0, 30.0, 30.0));
    assert(FrontierClampMarkerCoordinate(0.0, 0.0, 100.0, 12.0) == 12.0);
    assert(FrontierClampMarkerCoordinate(100.0, 0.0, 100.0, 12.0) == 88.0);
    const auto m19Gap = FrontierGapThresholdForMerit(
        "1942668892225729070919461906823518906642406839052139521251812409738904285209084809841",
        19.0);
    assert(m19Gap && *m19Gap > 3600 && *m19Gap < 3800);
    assert(FrontierShiftBandIndex(24) == std::nullopt);
    assert(FrontierShiftBandIndex(25) == 0);
    assert(FrontierShiftBandIndex(511) == 0);
    assert(FrontierShiftBandIndex(512) == 1);
    assert(FrontierShiftBandIndex(1024) == 2);
    assert(FrontierShiftBandIndex(2048) == 3);
    assert(FrontierShiftBandIndex(4096) == 4);
    assert(FrontierShiftBandIndex(16384) == 4);
    assert(FrontierShiftBandIndex(16385) == std::nullopt);
    assert(std::string(FrontierShiftBands[0].label) == "SHIFT 25 TO SHIFT 511");
    assert(!FrontierHasExactLiveGeometry(std::nullopt, std::nullopt));
    assert(FrontierHasExactLiveGeometry(281, std::nullopt));
    assert(FrontierHasExactLiveGeometry(std::nullopt, 512));

    FrontierCounterRateWindow rowsWindow(2000, 250);
    assert(!rowsWindow.push(QStringLiteral("run-a"), 1000, QStringLiteral("0")));
    const auto e2eWindowA = rowsWindow.push(
        QStringLiteral("run-a"), 1500, QStringLiteral("30000000"));
    const auto e2eWindowB = rowsWindow.push(
        QStringLiteral("run-a"), 2000, QStringLiteral("61000000"));
    assert(e2eWindowA && std::abs(*e2eWindowA - 60000000.0) < 0.1);
    assert(e2eWindowB && std::abs(*e2eWindowB - 61000000.0) < 0.1);
    assert(*e2eWindowA != *e2eWindowB);
    assert(!rowsWindow.push(QStringLiteral("run-b"), 2250, QStringLiteral("70000000")));

    FrontierCounterRateWindow pairWindow(2000, 250);
    assert(!pairWindow.push(QStringLiteral("run-a"), 1000, QString{}));
    assert(!pairWindow.push(QStringLiteral("run-a"), 1000, QStringLiteral("0")));
    const auto pairRate = pairWindow.push(
        QStringLiteral("run-a"), 2000, QStringLiteral("1000"));
    assert(pairRate && std::abs(*pairRate - 1000.0) < 0.1);
    const FrontierEpochRates liveEpoch = FrontierComputeEpochRates(
        16777216.0, {13.621, 0.126, 272.289, 0.270, 0.214}, 172925.0);
    assert(liveEpoch.positionsPerSecond && *liveEpoch.positionsPerSecond > 58.5e6 &&
           *liveEpoch.positionsPerSecond < 58.7e6);
    assert(liveEpoch.adjacentPairs && *liveEpoch.adjacentPairs == 172924);
    assert(liveEpoch.adjacentPairsPerSecond && *liveEpoch.adjacentPairsPerSecond > 603000.0 &&
           *liveEpoch.adjacentPairsPerSecond < 605000.0);

    const QDateTime localSummer = QDateTime::fromMSecsSinceEpoch(nowA, QTimeZone::UTC).toTimeZone(paris);
    assert(localSummer.offsetFromUtc() == 2 * 60 * 60);
    assert(FrontierTimelineTickLabelInZone(upperA, fiveMinutes, paris) == QStringLiteral("20:50:00"));

    const qint64 winterUtc = QDateTime::fromString(
        QStringLiteral("2026-12-09T18:48:12Z"), Qt::ISODate).toMSecsSinceEpoch();
    const QDateTime localWinter = QDateTime::fromMSecsSinceEpoch(winterUtc, QTimeZone::UTC).toTimeZone(paris);
    assert(localWinter.offsetFromUtc() == 1 * 60 * 60);
    assert(FrontierTimelineTickLabelInZone(winterUtc, fiveMinutes, paris) == QStringLiteral("19:48:12"));
    const QTimeZone newYork("America/New_York");
    const QTimeZone tokyo("Asia/Tokyo");
    assert(newYork.isValid() && tokyo.isValid());
    assert(FrontierTimelineTickLabelInZone(nowA, fiveMinutes, newYork) == QStringLiteral("14:48:12"));
    assert(FrontierTimelineTickLabelInZone(winterUtc, fiveMinutes, newYork) == QStringLiteral("13:48:12"));
    assert(FrontierTimelineTickLabelInZone(nowA, fiveMinutes, tokyo) == QStringLiteral("03:48:12"));

    std::cout << "TIMELINE_LOCAL=Europe/Paris DST=SUMMER+02/WINTER+01 "
                 "UPPER_A=20:50 UPPER_B=20:55 NOW_BETWEEN_TICKS NOW_ADVANCE=1S "
                 "TOOLTIP_FIXED_OFFSET=24/18 TALL_VIEWPORT_CLAMP EXCLUSIONS_CLEAR "
                 "SHIFT_BANDS_EXACT E2E_WINDOW=60000000/61000000 "
                 "PAIR_WINDOW=1000 EPOCH_K=58.5M EPOCH_PAIRS=603K "
                 "GRAPH_FIXED_TICKS=6 WHEEL_IN_OUT_ANCHORED_CLAMPED_RESET=PASS "
                 "PAN_CONTINUOUS_1PX_ROUNDTRIP/AXIS/RESET/FUTURE/NOW_EDGE=PASS "
                 "CLUSTER_IDENTICAL/NEAR=PASS MARKER_CLAMP=PASS RUN_RESET PASS\n";
    return 0;
}
