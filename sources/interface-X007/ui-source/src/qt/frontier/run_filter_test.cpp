#include "run_filter.h"
#include "candidate_archive.h"
#include "device_strip_layout.h"
#include "device_provenance.h"
#include "gauge_layout.h"
#include "gap_event_geometry.h"
#include "run_kpi.h"
#include "miner_selection.h"
#include "prime_gap_signal.h"
#include "producer_rail.h"
#include "proof_state.h"
#include "proof_timeline.h"
#include "verifier_progress.h"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <limits>

#undef assert
#define assert(condition) \
    do { if (!(condition)) { std::cerr << "CHECK failed: " #condition << " line " << __LINE__ << '\n'; std::abort(); } } while (false)

int main()
{
    struct ArchivedFixture {
        int sequence{0};
        bool exact{false};
    };
    FrontierLosslessCandidateArchive<ArchivedFixture> hostileArchive;
    constexpr int hostileCandidateCount = 25'031;
    constexpr int oldExactA = 7;
    constexpr int oldExactB = 181;
    for (int sequence = 0; sequence < hostileCandidateCount; ++sequence) {
        hostileArchive.append({sequence, false});
    }
    assert(hostileArchive.size() == hostileCandidateCount);
    // The receipts arrive only after the full probable backlog.  Upgrading two
    // ancient entries must not move or evict them from the lossless tier.
    hostileArchive[oldExactA].exact = true;
    hostileArchive[oldExactB].exact = true;
    std::vector<FrontierCandidateProjectionRecord> hostileProjectionInput;
    hostileProjectionInput.reserve(hostileArchive.size());
    for (std::size_t index = 0; index < hostileArchive.size(); ++index) {
        hostileProjectionInput.push_back({index, hostileArchive[index].exact});
    }
    const std::vector<std::size_t> hostileProjection =
        FrontierCandidateProjection(hostileProjectionInput, 512);
    assert(hostileProjection.size() == 514);
    assert(std::find(hostileProjection.begin(), hostileProjection.end(), oldExactA) !=
           hostileProjection.end());
    assert(std::find(hostileProjection.begin(), hostileProjection.end(), oldExactB) !=
           hostileProjection.end());
    assert(hostileProjection.front() == 0);
    assert(hostileProjection.back() == hostileCandidateCount - 1);
    const std::vector<std::size_t> losslessProjection =
        FrontierCandidateProjection(hostileProjectionInput, hostileProjectionInput.size());
    assert(losslessProjection.size() == hostileProjectionInput.size());
    for (std::size_t index = 0; index < losslessProjection.size(); ++index) {
        assert(losslessProjection[index] == index);
    }

    // The canonical scientific graph is gap × merit in production as well as
    // in the labelled A/B view.  More than 512 points and coincident OFF/ON
    // coordinates remain distinct source events; no binning or deduplication
    // is allowed at the geometry boundary.
    assert(FrontierExactGapInteger("4002") == 4002);
    assert(!FrontierExactGapInteger("0"));
    assert(!FrontierExactGapInteger("4002.0"));
    std::vector<FrontierExactGapGraphPoint> gapPoints;
    gapPoints.reserve(1026);
    for (std::size_t ordinal = 0; ordinal < 1024; ++ordinal) {
        gapPoints.push_back({static_cast<std::uint64_t>(100 + ordinal),
                             1.0 + static_cast<double>(ordinal) / 100.0,
                             ordinal});
    }
    gapPoints.push_back({4002, 20.62023411851127, 1024}); // FILTER_OFF witness
    gapPoints.push_back({4002, 20.62023411851127, 1025}); // FILTER_ON overlay
    const auto losslessGapPoints = FrontierLosslessExactGapProjection(gapPoints);
    assert(losslessGapPoints.size() == 1026);
    for (std::size_t ordinal = 0; ordinal < losslessGapPoints.size(); ++ordinal) {
        assert(losslessGapPoints[ordinal].sourceOrdinal == ordinal);
    }
    assert(losslessGapPoints[1024].exactGap == 4002);
    assert(losslessGapPoints[1025].exactGap == 4002);
    assert(FrontierGapGraphAdmits(true, true, false));
    assert(!FrontierGapGraphAdmits(true, false, true));
    assert(FrontierGapGraphAdmits(false, false, true));
    assert(!FrontierGapGraphAdmits(false, true, true));

    // Regression for the durable exact Δ2046 / M3.843703098382 record.  The
    // applicable target is time-derived: equality is useful, a historical
    // target transition changes only events after that transition, and absent
    // target provenance stays pending rather than guessing a constant.
    const std::vector<std::pair<long long, double>> networkDifficulty{
        {1'000, 18.5}, {2'000, 21.25}};
    assert(FrontierApplicableNetworkDifficulty(networkDifficulty, 999) == std::nullopt);
    assert(FrontierApplicableNetworkDifficulty(networkDifficulty, 1'999) == 18.5);
    assert(FrontierApplicableNetworkDifficulty(networkDifficulty, 2'000) == 21.25);
    assert(FrontierClassifyGapGraphIngestion(
               3.843703098382,
               FrontierApplicableNetworkDifficulty(networkDifficulty, 2'500)) ==
           FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty);
    assert(FrontierClassifyGapGraphIngestion(18.5,
               FrontierApplicableNetworkDifficulty(networkDifficulty, 1'999)) ==
           FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphIngestion(18.75,
               FrontierApplicableNetworkDifficulty(networkDifficulty, 1'999)) ==
           FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphIngestion(18.75,
               FrontierApplicableNetworkDifficulty(networkDifficulty, 2'500)) ==
           FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty);
    assert(FrontierClassifyGapGraphIngestion(21.25,
               FrontierApplicableNetworkDifficulty(networkDifficulty, 2'500)) ==
           FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphIngestion(3.843703098382, std::nullopt) ==
           FrontierGapGraphIngestionDecision::AwaitNetworkDifficulty);
    assert(FrontierClassifyGapGraphIngestion(3.843703098382,
               FrontierApplicableNetworkDifficulty(networkDifficulty, 2'500)) ==
           FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty);
    constexpr std::uint64_t q48 = 281'474'976'710'656ULL;
    assert(FrontierClassifyGapGraphIngestionQ48(
               std::to_string(21ULL * q48), std::to_string(21ULL * q48)) ==
           FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphIngestionQ48(
               std::to_string(22ULL * q48), std::to_string(21ULL * q48)) ==
           FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphIngestionQ48(
               std::to_string(3ULL * q48), std::to_string(21ULL * q48)) ==
           FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty);
    assert(!FrontierClassifyGapGraphIngestionQ48("", std::to_string(21ULL * q48)));
    // Projection is re-evaluated after target-curve updates.  Immutable source
    // Q48 provenance wins when present; otherwise the current historical curve
    // decides, and missing provenance remains fail-closed.
    assert(FrontierClassifyGapGraphProjection(
               std::to_string(22ULL * q48), std::to_string(21ULL * q48),
               22.0, 23.0) == FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphProjection(
               std::to_string(20ULL * q48), std::to_string(21ULL * q48),
               20.0, 18.0) ==
           FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty);
    assert(FrontierClassifyGapGraphProjection("", "", 18.75, 21.25) ==
           FrontierGapGraphIngestionDecision::RejectBelowNetworkDifficulty);
    assert(FrontierClassifyGapGraphProjection("", "", 21.25, 21.25) ==
           FrontierGapGraphIngestionDecision::Admit);
    assert(FrontierClassifyGapGraphProjection("", "", 21.25, std::nullopt) ==
           FrontierGapGraphIngestionDecision::AwaitNetworkDifficulty);
    assert(FrontierGapJournalTerminalDisposition("node_rejected_or_stale") ==
           FrontierGapTerminalDisposition::Rejected);
    assert(FrontierGapJournalTerminalDisposition("stale_before_queue") ==
           FrontierGapTerminalDisposition::Stale);
    assert(FrontierGapJournalTerminalDisposition("queue_discarded_template_change") ==
           FrontierGapTerminalDisposition::Stale);
    assert(FrontierGapJournalTerminalDisposition("node_accepted_pending_canonical") ==
           FrontierGapTerminalDisposition::None);

    const std::vector<FrontierRunLaneState> lanes{
        {"run-live-3060", "running", true, false, false},
        {"run-live-3090", "running", true, false, false},
        {"run-sealed", "complete", true, false, true},
        {"run-stale", "running", false, true, false},
    };
    const std::vector<std::string> active = FrontierActiveRunIds(lanes);
    assert(active.size() == 2);
    const std::vector<std::string> current = FrontierCurrentRunIds(lanes);
    assert(current.size() == 4);
    assert(std::find(current.cbegin(), current.cend(), "run-sealed") != current.cend());
    assert(std::find(current.cbegin(), current.cend(), "run-stale") != current.cend());

    const std::vector<std::string> fixtureEvents{
        "run-live-3060", "run-live-3090", "run-sealed", "receipt-historical", "run-stale"};
    int currentCount = 0;
    int historyCount = 0;
    constexpr long long sessionStartedUtcMs = 1'000'000;
    for (const std::string& eventRun : fixtureEvents) {
        currentCount += FrontierIncludeGapEvent(eventRun, active, false,
                                                sessionStartedUtcMs + 1,
                                                sessionStartedUtcMs) ? 1 : 0;
        historyCount += FrontierIncludeGapEvent(eventRun, active, true,
                                                sessionStartedUtcMs + 1,
                                                sessionStartedUtcMs) ? 1 : 0;
    }
    assert(currentCount == 2);
    assert(historyCount == 5);
    assert(historyCount > currentCount);

    const std::vector<std::string> runAActive{"run-a"};
    const std::vector<std::string> runBPrelaunch{"run-b"};
    const std::vector<std::string> transitionEvents{"run-a", "run-a"};
    int beforeTransition = 0;
    int afterTransition = 0;
    int transitionHistory = 0;
    for (const std::string& run : transitionEvents) {
        beforeTransition += FrontierIncludeGapEvent(run, runAActive, false,
                                                    sessionStartedUtcMs + 1,
                                                    sessionStartedUtcMs) ? 1 : 0;
        afterTransition += FrontierIncludeGapEvent(run, runBPrelaunch, false,
                                                   sessionStartedUtcMs + 1,
                                                   sessionStartedUtcMs) ? 1 : 0;
        transitionHistory += FrontierIncludeGapEvent(run, runBPrelaunch, true,
                                                     sessionStartedUtcMs + 1,
                                                     sessionStartedUtcMs) ? 1 : 0;
    }
    assert(beforeTransition == 2);
    assert(afterTransition == 0);
    assert(transitionHistory == 2);
    assert(FrontierTelemetryRecordAdvancesRun("run-a", 99, "run-b", "prelaunch", 0));
    assert(!FrontierTelemetryRecordAdvancesRun("run-a", 99, "run-b", "running", 42));

    // A fresh UI session always starts CURRENT at zero, even if the miner run
    // itself predates the UI.  FULL HISTORY remains a strict superset.
    const std::vector<std::string> activeContinuingRun{"run-live-3060"};
    const std::vector<std::pair<std::string, long long>> bootstrapEvents{
        {"run-live-3060", sessionStartedUtcMs - 5000},
        {"run-live-3060", sessionStartedUtcMs - 1000},
        {"", sessionStartedUtcMs - 100},
    };
    int sessionCurrent = 0;
    int sessionHistory = 0;
    for (const auto& [run, observedUtcMs] : bootstrapEvents) {
        sessionCurrent += FrontierIncludeGapEvent(run, activeContinuingRun, false,
                                                  observedUtcMs,
                                                  sessionStartedUtcMs) ? 1 : 0;
        sessionHistory += FrontierIncludeGapEvent(run, activeContinuingRun, true,
                                                  observedUtcMs,
                                                  sessionStartedUtcMs) ? 1 : 0;
    }
    assert(sessionCurrent == 0);
    assert(sessionHistory == 3);
    sessionCurrent += FrontierIncludeGapEvent("run-live-3060", activeContinuingRun, false,
                                              sessionStartedUtcMs + 250,
                                              sessionStartedUtcMs) ? 1 : 0;
    sessionHistory += FrontierIncludeGapEvent("run-live-3060", activeContinuingRun, true,
                                              sessionStartedUtcMs + 250,
                                              sessionStartedUtcMs) ? 1 : 0;
    assert(sessionCurrent == 1);
    assert(sessionHistory == 4);
    assert(sessionHistory > sessionCurrent);

    // UI-session counters baseline an already-running producer. Historical
    // cumulative values do not leak into ACTIVE RUN totals.
    constexpr unsigned long long bootstrapCandidates = 8;
    assert(FrontierSessionCounterDelta(8, bootstrapCandidates) == 0);
    assert(FrontierSessionCounterDelta(9, bootstrapCandidates) == 1);
    assert(FrontierSessionCounterDelta(7, bootstrapCandidates) == 0);
    int sessionExact = 0;
    sessionExact += FrontierIncludeGapEvent("run-live-3060", activeContinuingRun, false,
                                            sessionStartedUtcMs - 1,
                                            sessionStartedUtcMs) ? 1 : 0;
    assert(sessionExact == 0);
    sessionExact += FrontierIncludeGapEvent("run-live-3060", activeContinuingRun, false,
                                            sessionStartedUtcMs + 1,
                                            sessionStartedUtcMs) ? 1 : 0;
    assert(sessionExact == 1);

    FrontierMinerSelection minerSelection;
    minerSelection = FrontierResolveMinerSelection(minerSelection, {false, true}, 1000);
    assert(minerSelection.index == 1);
    assert(!minerSelection.explicitNavigation);
    minerSelection = {0, true, false, 6000}; // recent explicit inspection of terminal lane
    minerSelection = FrontierResolveMinerSelection(minerSelection, {false, true}, 2000);
    assert(minerSelection.index == 0);
    minerSelection = FrontierResolveMinerSelection(minerSelection, {false, true}, 7000);
    assert(minerSelection.index == 1);
    minerSelection = {1, false, true, 0}; // selected live lane later terminates
    minerSelection = FrontierResolveMinerSelection(minerSelection, {true, false}, 8000);
    assert(minerSelection.index == 0);
    assert(!minerSelection.explicitNavigation);
    constexpr int cardCount = 4;
    constexpr double cardWidth = 416.0;
    constexpr double gap = 14.0;
    constexpr double viewportLeft = 36.0;
    constexpr double viewportWidth = 1208.0;
    const double totalWidth = FrontierDeviceStripTotalWidth(cardCount, cardWidth, gap);
    const double maximum = FrontierDeviceStripMaximumScroll(totalWidth, viewportWidth);
    const double startAtEnd = FrontierDeviceStripStartX(viewportLeft, viewportWidth,
                                                        totalWidth, maximum);
    const double lastCardRight = startAtEnd + (cardCount - 1) * (cardWidth + gap) + cardWidth;
    assert(maximum > 0.0);
    assert(lastCardRight == viewportLeft + viewportWidth);
    const std::vector<double> mixedWidths{416.0, 270.0, 416.0, 270.0};
    const double mixedTotal = FrontierDeviceStripMixedTotalWidth(mixedWidths, gap);
    assert(mixedTotal == 1414.0);
    assert(FrontierDeviceStripMaximumScroll(mixedTotal, viewportWidth) == 206.0);
    FrontierGaugeGeometry previous;
    for (int index = 0; index < 6; ++index) {
        const FrontierGaugeGeometry gauge = FrontierGaugeGeometryForCard(
            0.0, cardWidth, index, 6, 61.0, 22.0);
        assert(gauge.ringTop - 3.5 > 35.0);
        assert(gauge.ringBottom + 4.0 == gauge.labelTop);
        assert(gauge.ringBottom < gauge.labelTop);
        assert(gauge.needleInnerRadius > gauge.centerTextGuardRadius);
        assert(gauge.labelLeft >= 0.0);
        assert(gauge.labelRight <= cardWidth);
        if (index > 0) assert(previous.labelRight < gauge.labelLeft);
        previous = gauge;
    }
    const std::vector<FrontierPairCheckLane> disjointLanes{
        {true, 3.5e6, "0", "1000"},
        {true, 4.5e6, "1000", "2000"},
    };
    const auto disjointPairChecks = FrontierDisjointPairChecksPerSecond(disjointLanes);
    assert(disjointPairChecks && *disjointPairChecks == 8.0e6);
    assert(!FrontierDisjointPairChecksPerSecond({
        {true, 3.5e6, "0", "1500"}, {true, 4.5e6, "1000", "2000"}}));
    assert(!FrontierDisjointPairChecksPerSecond({
        {true, 3.5e6, "", ""}, {true, 4.5e6, "", ""}}));
    assert(FrontierDisjointPairChecksPerSecond({{true, 3.5e6, "", ""}}) == 3.5e6);
    const auto idleBoundary = FrontierPrimeGapVisual(
        FrontierPrimeGapSignalKind::Idle, 0, false, 0, 1000);
    const auto verifierPulse = FrontierPrimeGapVisual(
        FrontierPrimeGapSignalKind::Idle, 0, true, 1000, 1450);
    const auto candidateTransfer = FrontierPrimeGapVisual(
        FrontierPrimeGapSignalKind::Candidate, 900, true, 1000, 1900);
    const auto exactLock = FrontierPrimeGapVisual(
        FrontierPrimeGapSignalKind::Exact, 500, false, 0, 1500);
    const auto rejectedFade = FrontierPrimeGapVisual(
        FrontierPrimeGapSignalKind::Rejected, 1200, true, 1000, 2200);
    assert(idleBoundary.boundaryIntensity == 0.72);
    assert(verifierPulse.boundaryIntensity > 0.82);
    assert(candidateTransfer.transferVisible && candidateTransfer.transferProgress == 0.5);
    assert(exactLock.exactLocked && exactLock.boundaryIntensity == 1.0);
    assert(rejectedFade.rejectedFade && rejectedFade.boundaryIntensity < 0.3);
    assert(FrontierProofRevisionDominates("PROBABLE", "EXACT"));
    assert(FrontierProofStateRank("BASE2_ENDPOINTS_PENDING_EXACT_CERTIFICATE") ==
           FrontierProofRank::Probable);
    assert(FrontierProofStateRank("PROBABLE_BASE2") == FrontierProofRank::Probable);
    assert(FrontierProofStateRank("EXACT_CONSECUTIVE_PRIME_GAP") ==
           FrontierProofRank::Exact);
    assert(FrontierProofStateRank("REJECTED_NOT_CONSECUTIVE") ==
           FrontierProofRank::Rejected);
    assert(!FrontierProofRevisionDominates("EXACT", "PROBABLE"));
    assert(!FrontierProofRevisionDominates("EXACT", "REJECTED"));
    assert(FrontierProofRevisionDominates("PROBABLE", "REJECTED"));
    // Six receipts may be verified in the same sub-second backlog drain, but
    // their immutable discovery timestamps remain spread across the original
    // producer window. Proof time never becomes graph x.
    const long long discoveryTimes[] = {
        1'000, 901'000, 1'801'000, 4'501'000, 7'201'000, 12'350'000};
    for (const long long discovered : discoveryTimes) {
        const FrontierProofTimelineTimes merged = FrontierMergeProofTimelineTimes(
            {discovered, -1}, {discovered, 20'000'540});
        assert(merged.discoveredUtcMs == discovered);
        assert(merged.verifiedUtcMs == 20'000'540);
    }
    FrontierProofTimelineTimes exactFirst{20'000'540, 20'000'540};
    exactFirst = FrontierMergeProofTimelineTimes(exactFirst, {1'000, -1});
    assert(exactFirst.discoveredUtcMs == 1'000);
    assert(exactFirst.verifiedUtcMs == 20'000'540);
    const std::string digits281(85, '7');
    const auto geometry281 = FrontierGapGeometryFromEvent(digits281, digits281, 281, 25);
    assert(geometry281.decimalDigits == 85);
    assert(geometry281.actualNumberBits == 281);
    assert(geometry281.historicalShiftEquivalent == 25);
    const std::string digits768(232, '8');
    const auto geometry768 = FrontierGapGeometryFromEvent(digits768, digits768, 768, 512);
    assert(geometry768.decimalDigits == 232);
    assert(geometry768.actualNumberBits == 768);
    assert(geometry768.historicalShiftEquivalent == 512);
    const auto geometryAbsent = FrontierGapGeometryFromEvent({}, {}, std::nullopt,
                                                             std::nullopt);
    assert(!geometryAbsent.decimalDigits && !geometryAbsent.actualNumberBits &&
           !geometryAbsent.historicalShiftEquivalent);
    const FrontierPhysicalGapIdentity probableIdentity{
        "run-live-3060", "100", "2110", "left", "right", "candidate-a"};
    const FrontierPhysicalGapIdentity receiptAlias{
        "run-live-3060", "100", "2110", "left", "right", "receipt-sha"};
    assert(FrontierSamePhysicalGap(probableIdentity, receiptAlias));
    // A mirrored/replayed receipt is the same mathematical point even if it
    // arrived through a different run or lane, provided its endpoints match.
    assert(FrontierSamePhysicalGap(probableIdentity,
                                   {"run-mirror", "900", "3010", "left", "right",
                                    "receipt-other"}));
    // A stable producer candidate id deduplicates aliases only inside its run.
    assert(FrontierSamePhysicalGap(probableIdentity,
                                   {"run-live-3060", "", "", "", "", "candidate-a"}));
    assert(!FrontierSamePhysicalGap(probableIdentity,
                                    {"run-other", "100", "2110", "other-left", "other-right",
                                     "candidate-b"}));
    assert(!FrontierSamePhysicalGap(probableIdentity,
                                    {"run-other", "", "", "", "", "candidate-a"}));
    assert(FrontierProducerRelativeSpeed(100.0, 100.0) == 1.0);
    assert(FrontierProducerRelativeSpeed(25.0, 100.0) == 0.25);
    assert(FrontierProducerRelativeSpeed(0.0, 100.0) == 0.0);
    assert(FrontierSmoothProducerRatio(0.0, 1.0, 225) == 0.5);
    assert(FrontierAdvanceProducerPhase(0.95, 1.0, 1000) > 0.10);
    assert(FrontierAdvanceProducerPhase(0.42, 0.0, 1000) == 0.42);
    const auto legacyPairRate = FrontierFirstPositiveProducerRate(
        {std::nullopt, 19910.0, 489600.0});
    assert(legacyPairRate && *legacyPairRate == 19910.0);
    const auto legacyPrpFallback = FrontierFirstPositiveProducerRate(
        {std::nullopt, 0.0, 489600.0});
    assert(legacyPrpFallback && *legacyPrpFallback == 489600.0);
    assert(!FrontierFirstPositiveProducerRate(
        {std::nullopt, 0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}));
    const std::vector<std::pair<std::string, std::string>> clusterDevices{
        {"RTX 3060", "GPU-aaaa1111"}, {"RTX 3060", "GPU-bbbb2222"},
        {"RTX 3090", "GPU-cccc3333"}, {"", "GPU-dddd4444"},
        {"CPU verifier", "CPU-CPU1"}, {"", ""}};
    for (const auto& [name, id] : clusterDevices) {
        const std::string label = FrontierDeviceProvenanceLabel(name, id);
        assert(!label.empty());
        assert(label.find("DEVICE") != std::string::npos ||
               label.find("RTX") != std::string::npos ||
               label.find("CPU") != std::string::npos);
    }
    assert(FrontierDeviceProvenanceLabel("RTX 3060", "GPU-aaaa1111") !=
           FrontierDeviceProvenanceLabel("RTX 3060", "GPU-bbbb2222"));
    const FrontierVerifierProgress caughtUpVerifier{
        2, 2, 2, 0, 13, 13};
    assert(caughtUpVerifier.sessionTotal() == 2);
    assert(caughtUpVerifier.sessionPending() == 0);
    assert(caughtUpVerifier.totalVerified() == 13);
    assert(caughtUpVerifier.totalPending() == 0);
    assert(caughtUpVerifier.caughtUp());
    const FrontierVerifierProgress workingVerifier{
        4, 2, 2, 0, 15, 13};
    assert(workingVerifier.sessionTotal() == 4);
    assert(workingVerifier.sessionPending() == 2);
    assert(workingVerifier.totalPending() == 2);
    assert(!workingVerifier.caughtUp());
    std::cout << "LOSSLESS_ARCHIVE_25031=PASS OLD_EXACTS_7/181_PINNED "
                 "PROBABLE_RENDER_BUDGET_512=PASS "
                 "GAP_X_LOSSLESS_1026_COLLISION_OVERLAY=PASS AB_ONLY_CONTROL_LANES=PASS "
                 "CURRENT_RUN=2 FULL_HISTORY=5 SESSION_BOOTSTRAP_CURRENT=0 "
                 "SESSION_APPEND_CURRENT=1 HISTORY=4 RUN_A_TO_RUN_B_CURRENT=0 HISTORY=2 "
                 "MINER_AUTOSELECT_LIVE=PASS TERMINAL_EXPLICIT_ONLY=PASS "
                 "SESSION_BASELINE_8=0 APPEND_CANDIDATE=1 APPEND_EXACT=1 "
                 "PAIR_CHECKS_DISJOINT=8M OVERLAP_AMBIGUOUS=WITHHELD "
                 "GAUGE_LABEL_INTERSECTIONS=0 NEEDLE_CENTER_TEXT_INTERSECTIONS=0 LAST_GAUGE_VISIBLE "
                 "PRIME_SIGNAL_IDLE/CANDIDATE/EXACT/REJECTED=PASS "
                 "PROOF_LATTICE_P-E-P/E-P=ONE_EXACT "
                 "DISCOVERY_X_BACKLOG6_INVARIANT VERIFIED_UTC_SEPARATE "
                 "EVENT_GEOMETRY_281/S25_768/S512/ABSENT=PASS "
                 "VERIFIER_SESSION_2/2_TOTAL_13/13_PENDING_0_CAUGHT_UP "
                 "PRODUCER_RAIL_1/2/N_RELATIVE_STALE_ZERO=PASS "
                 "CLUSTER_6_LINES_DEVICE_PROVENANCE_UUID=PASS "
                 "MIXED_CARDS_EXPANDED/COLLAPSED_UUID_LAYOUT=PASS "
                 "LAST_DEVICE_FULLY_REACHABLE PASS\n";
    return 0;
}
