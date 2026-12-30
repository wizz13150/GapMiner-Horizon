#include "horizon_difficulty_index.h"
#include <cassert>
#include <iostream>
#include <limits>
#include <random>
#include <set>

int main()
{
    using namespace HorizonDifficulty;
    Index index;
    assert(!index.insert({0, 1}));
    assert(!index.insert({1, 0}));
    assert(!index.insert({1, std::numeric_limits<double>::infinity()}));
    assert(!index.insert({1, std::numeric_limits<double>::quiet_NaN()}));
    assert(!index.insert({253402300800000LL, 1}));
    std::vector<Sample> samples;
    std::mt19937_64 random(42);
    constexpr std::int64_t base = 1788710400000LL;
    for (int i = 0; i < 100000; ++i) {
        const Sample s{base + std::int64_t(random() % 1000000),
                       1. + double(random() % 100000) / 256.,
                       i % 2 ? Clock::BlockUtc : Clock::ObservationUtc};
        samples.push_back(s); assert(index.insert(s));
    }
    // UTC disorder, coincident blocks, spikes, duplicate delivery and sparse gaps.
    samples.push_back({base + 1, 0.001}); assert(index.insert(samples.back()));
    samples.push_back({base + 1, 9999}); assert(index.insert(samples.back()));
    const auto count = index.retained().timestamps;
    assert(index.insert(samples.back())); assert(index.retained().timestamps == count);
    assert(index.interval(base + 1, base + 2).minimum == 0.001);
    assert(index.interval(base + 1, base + 2).maximum == 9999);
    for (int trial = 0; trial < 12; ++trial) {
        const auto from = base - 10000 + std::int64_t(random() % 600000);
        const auto until = from + 1 + std::int64_t(random() % 800000);
        const int pixels = 1 + int(random() % 64);
        const auto frame = index.frame(from, until, pixels);
        assert(frame.columns.size() == std::size_t(pixels));
        Summary combined;
        for (const auto& column : frame.columns) {
            Summary expected; std::set<std::int64_t> timestamps;
            for (const auto& s : samples) if (s.utcMs >= column.fromUtcMs && s.utcMs < column.untilUtcMs) {
                expected = merge(expected, {s.utcMs, s.utcMs, s.value, s.value, 1, unsigned(s.clock)});
                timestamps.insert(s.utcMs);
            }
            expected.timestamps = timestamps.size();
            assert(column.samples.timestamps == expected.timestamps);
            if (!expected.empty()) {
                assert(column.samples.minimum == expected.minimum);
                assert(column.samples.maximum == expected.maximum);
                assert(column.samples.firstUtcMs == expected.firstUtcMs);
                assert(column.samples.lastUtcMs == expected.lastUtcMs);
                assert(column.samples.clocks == expected.clocks);
            }
            combined = merge(combined, column.samples);
        }
        assert(combined.timestamps == frame.visible.timestamps);
        if (!combined.empty()) {
            assert(combined.minimum == frame.visible.minimum);
            assert(combined.maximum == frame.visible.maximum);
        }
    }
    assert(index.frame(base, base + 1, 9000).columns.size() == 8192);
    assert(index.frame(base, base, 100).columns.empty());
    assert(index.frame(1, 100, 12).visible.empty());
    index.clear(); assert(index.retained().empty());
    std::cout << "PASS: 100k UTC-disordered samples; exact min/max/clock/count vs brute force; duplicates, boundaries, gaps, pixel cap, generation reset\n";
}
