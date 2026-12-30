#include "candidate_archive.h"
#include "graph_view.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <vector>

int main()
{
    assert(FrontierTimeRangePresetCount >= 9);
    assert(FrontierTimeRangePresets[0].spanMs == 60LL * 1000LL);
    assert(FrontierTimeRangePresets[2].spanMs == 6LL * 60LL * 1000LL);
    assert(FrontierTimeRangePresets[7].spanMs == 365LL * 24LL * 60LL * 60LL * 1000LL);
    assert(FrontierTimeRangePresets[8].allHistory);

    FrontierGraphVerticalBounds visibleBounds;
    FrontierIncludeVisibleGraphPoint(visibleBounds, 100.0, 200.0, 50.0, 10.0);
    FrontierIncludeVisibleGraphPoint(visibleBounds, 100.0, 200.0, 120.0, 22.0);
    FrontierIncludeVisibleGraphPoint(visibleBounds, 100.0, 200.0, 180.0, 29.0);
    FrontierIncludeVisibleGraphPoint(visibleBounds, 100.0, 200.0, 250.0, 40.0);
    assert(visibleBounds.valid);
    assert(visibleBounds.minimum == 22.0);
    assert(visibleBounds.maximum == 29.0);
    FrontierGraphVerticalBounds emptyBounds;
    FrontierIncludeVisibleGraphPoint(emptyBounds, 100.0, 200.0, 99.0, 25.0);
    FrontierIncludeVisibleGraphPoint(emptyBounds, 100.0, 200.0, 150.0,
                                     std::numeric_limits<double>::quiet_NaN());
    assert(!emptyBounds.valid);

    std::vector<FrontierGraphProjectionRecord> records;
    records.reserve(1000000);
    for (std::size_t index = 0; index < 1000000; ++index) {
        records.push_back({index, static_cast<double>(index % 1000),
                           static_cast<double>((index * 37) % 100), index % 7 == 0});
    }
    const auto millionStarted = std::chrono::steady_clock::now();
    const FrontierGraphProjectionResult result = FrontierViewportGraphProjection(
        records, 0.0, 999.0, 0.0, 99.0, 800, 3200);
    const auto millionMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - millionStarted).count();
    assert(result.visibleCount == records.size());
    assert(result.sampled);
    assert(result.archiveIndices.size() <= 3200);
    assert(!result.archiveIndices.empty());

    records[543210].rejectedOrStale = true;
    const FrontierGraphProjectionResult terminal = FrontierViewportGraphProjection(
        records, 0.0, 999.0, 0.0, 99.0, 800, 64);
    assert(terminal.sampled);
    assert(std::find(terminal.archiveIndices.cbegin(), terminal.archiveIndices.cend(),
                     static_cast<std::size_t>(543210)) != terminal.archiveIndices.cend());

    const FrontierGraphProjectionResult exact = FrontierViewportGraphProjection(
        records, 12.0, 14.0, 10.0, 20.0, 800, 3200);
    assert(!exact.sampled);
    for (const std::size_t index : exact.archiveIndices) {
        assert(records[index].x >= 12.0 && records[index].x <= 14.0);
        assert(records[index].y >= 10.0 && records[index].y <= 20.0);
    }
    // The million-point path must remain a bounded background projection, not
    // a GUI-thread-sized copy/repaint.  The generous ceiling detects a return
    // to quadratic selection while remaining portable to old QA hosts.
    assert(millionMs < 3000);
    std::cout << "GRAPH_LOD_PASS points=1000000 visible=" << result.visibleCount
              << " published=" << result.archiveIndices.size()
              << " wall_ms=" << millionMs << '\n';
    return 0;
}
