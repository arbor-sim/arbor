#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <arbor/spike_event.hpp>

#include <gtest/gtest.h>
#include "util/enqueue_sort.hpp"
#include "util/skasort.hpp"

using arb::spike_event;
using arb::cell_lid_type;

namespace {

// The result the enqueue needs: the full-key order, byte for byte.
std::vector<spike_event> full_key_order(std::vector<spike_event> v) {
    ska_sort(v.begin(), v.end(), [](const auto& o) { return std::tie(o.time, o.target, o.weight); });
    return v;
}

std::vector<spike_event> sorted_copy(std::vector<spike_event> v) {
    std::vector<spike_event> scratch(v.size());
    std::vector<std::uint32_t> counts;
    std::vector<std::uint16_t> buckets;
    // Both entry points must agree: the in-place form and the one that leaves
    // the result in the caller's scratch buffer (used by the enqueue to avoid
    // copying the sorted events back into the arena).
    auto inplace = v;
    arb::enqueue_sort_inplace(inplace.data(), inplace.data() + inplace.size(), scratch.data(), counts, buckets);
    if (const spike_event* sorted = arb::enqueue_sort(v.data(), v.data() + v.size(), scratch.data(), counts, buckets)) {
        v.assign(sorted, sorted + v.size());
    }
    EXPECT_EQ(inplace, v) << "the two entry points disagree";
    return v;
}

// The sort is a pure function of the per-cell multiset, so the enqueue's
// contract is that the result depends only on that multiset: any starting
// order of the same events has to give the same sequence.
void check_matches_reference(const std::vector<spike_event>& events) {
    SCOPED_TRACE(testing::Message() << "n = " << events.size());

    auto ref = full_key_order(events);
    ASSERT_EQ(ref, sorted_copy(events));

    // Same multiset, different input order.
    auto shuffled = events;
    std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937(17));
    ASSERT_EQ(ref, sorted_copy(shuffled));

    auto reversed = events;
    std::reverse(reversed.begin(), reversed.end());
    ASSERT_EQ(ref, sorted_copy(reversed));
}

// For queues that mix +0.0 and -0.0 times: both sort to a non-decreasing key
// order, but the relative order of records that compare entirely equal (same
// time, target and weight, differing only in a zero's sign bit) is not fixed by
// either sort, so byte equality against ska_sort is the wrong bar. What must
// hold is the same multiset of events, and a non-decreasing key order.
void check_sorted_same_multiset(const std::vector<spike_event>& events) {
    SCOPED_TRACE(testing::Message() << "n = " << events.size());

    auto less_key = [](const auto& a, const auto& b) {
        return std::tie(a.time, a.target, a.weight) < std::tie(b.time, b.target, b.weight);
    };
    // A strict total order on the raw bits, used only to canonicalise the
    // multiset: two events are the same iff all their bits are the same.
    auto less_bits = [](const auto& a, const auto& b) {
        std::uint64_t at, bt;
        std::uint32_t aw, bw;
        std::memcpy(&at, &a.time, sizeof(at));
        std::memcpy(&bt, &b.time, sizeof(bt));
        std::memcpy(&aw, &a.weight, sizeof(aw));
        std::memcpy(&bw, &b.weight, sizeof(bw));
        return std::tie(at, a.target, aw) < std::tie(bt, b.target, bw);
    };

    for (auto input: {events, [&] {
                auto v = events;
                std::shuffle(v.begin(), v.end(), std::mt19937(29));
                return v;
            }()}) {
        auto out = sorted_copy(input);
        EXPECT_TRUE(std::is_sorted(out.begin(), out.end(), less_key));
        auto want = input;
        std::sort(want.begin(), want.end(), less_bits);
        std::sort(out.begin(), out.end(), less_bits);
        EXPECT_EQ(want, out);
    }
}

// A NaN survives a comparison sort only as an artifact of its input order, so
// nothing can be asserted about where a NaN-keyed event ends up relative to the
// others - not even that two runs agree under spike_event's own ==, which
// reports NaN != NaN. What can be asserted is the safety property the sort
// promises, so compare on the raw bits instead.
using event_bits = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

event_bits to_bits(const std::vector<spike_event>& v) {
    auto bits = event_bits{};
    for (const auto& e: v) {
        std::uint64_t t; std::uint32_t w;
        std::memcpy(&t, &e.time, sizeof(t));
        std::memcpy(&w, &e.weight, sizeof(w));
        bits.emplace_back(t, (std::uint64_t(e.target) << 32) | w);
    }
    return bits;
}

event_bits bits_as_set(std::vector<spike_event> v) {
    auto bits = to_bits(v);
    std::sort(bits.begin(), bits.end());
    return bits;
}

} // namespace

TEST(enqueue_sort, small_and_trivial) {
    check_matches_reference({});
    check_matches_reference({spike_event(3, 1.0, 1.f)});
    check_matches_reference({spike_event(1, 1.0, 1.f), spike_event(2, 1.0, 1.f)});
    check_matches_reference({spike_event(2, 1.0, 1.f), spike_event(1, 1.0, 1.f)});

    // Everything the enqueue can be handed: from empty up past the thresholds
    // where the routine switches from insertion sort to the radix pass.
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> time(0, 5);
    std::uniform_int_distribution<int> target(0, 40);
    std::uniform_int_distribution<int> n(0, 300);
    for (int rep = 0; rep < 200; ++rep) {
        std::vector<spike_event> events(n(rng));
        for (auto& e: events) e = spike_event(target(rng), time(rng), 1.2f);
        check_matches_reference(events);
    }
}

TEST(enqueue_sort, bucket_networks) {
    // sort_bucket dispatches to a fixed, branchless sorting network for every
    // bucket length from 2 to 8. Those are what most buckets are, and a wrong
    // network would produce the right answer for most inputs, so check every
    // ordering of every multiset over a small key domain: that covers equal
    // times, equal targets, equal weights and fully equal events, not just
    // distinct ones. The domain has 4 keys, so this is 4^n exhaustive cases for
    // each n, which reaches 65536 for n = 8.
    std::vector<std::pair<double, std::uint32_t>> keys = {
        {0.0, 0}, {0.0, 1}, {1.0, 0}, {-1.0, 0}};
    for (std::size_t n = 1; n <= 8; ++n) {
        // Every sequence of n keys drawn from `keys`.
        std::vector<std::size_t> idx(n, 0);
        for (;;) {
            std::vector<spike_event> events;
            for (std::size_t i = 0; i < n; ++i) {
                events.push_back(spike_event(keys[idx[i]].second, keys[idx[i]].first, 1.f));
            }
            auto ref = full_key_order(events);
            auto got = events;
            arb::enqueue_sort_detail::sort_bucket(got.data(), got.data() + got.size());
            ASSERT_EQ(ref, got) << "network for n = " << n;

            std::size_t i = 0;
            for (; i < n; ++i) {
                if (++idx[i] < keys.size()) break;
                idx[i] = 0;
            }
            if (i == n) break;
        }
    }

    // Above the networks the routine switches to insertion sort and then to
    // std::sort; check every size across those boundaries on a tied input.
    for (std::size_t n = 1; n <= 40; ++n) {
        std::vector<spike_event> events(n);
        for (std::size_t i = 0; i < n; ++i) {
            events[i] = spike_event(std::uint32_t((n - i) % 5), 0.5*double(i % 3), (i & 1) ? 1.2f : -1.2f);
        }
        auto ref = full_key_order(events);
        auto got = events;
        arb::enqueue_sort_detail::sort_bucket(got.data(), got.data() + got.size());
        ASSERT_EQ(ref, got) << "size " << n;
    }
}

TEST(enqueue_sort, large_queues) {
    // A busy cell: ~1e3 events over a narrow time range, with many distinct
    // targets and both weight signs. Every time here is distinct, which is what
    // real queues look like (measured: distinct-times/queue-size is 1.000 at
    // p10, p50 and p90 on captures from Brunel and busyring). `ties_dominate`
    // below covers the opposite case.
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> target(0, 2500);
    for (int rep = 0; rep < 20; ++rep) {
        std::vector<spike_event> events(1200);
        for (auto& e: events) {
            e = spike_event(target(rng), 0.001*double(rng()%64), (rng() & 1)? 1.2f: -1.2f);
        }
        check_matches_reference(events);
    }
}

TEST(enqueue_sort, ties_dominate) {
    // Every event at the same time, so the whole order comes from the tie
    // breakers, and the bucketing must not disturb it.
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> target(0, 2500);
    for (const double t: {0.0, -0.0, 1.0, -3.5, 1e-300, 1e300}) {
        std::vector<spike_event> events(1000);
        for (auto& e: events) e = spike_event(target(rng), t, 1.2f);
        check_matches_reference(events);
    }

    // Both signed zeros at once. They compare equal but have different bit
    // patterns, so the ordinal map has to fold them together or events with
    // "the same" time could be split across buckets and come out in an order
    // that is not non-decreasing on the full key.
    for (const int n: {40, 400, 1200}) {
        std::vector<spike_event> events;
        for (int i = 0; i < n; ++i) {
            events.emplace_back(cell_lid_type(target(rng)), (i & 1)? 0.0: -0.0, 1.2f);
        }
        check_sorted_same_multiset(events);
    }

    // Two distinct times only: the extreme case for the bucket count.
    std::vector<spike_event> events(1000);
    for (std::size_t i = 0; i < events.size(); ++i) {
        events[i] = spike_event(cell_lid_type(i%2500), (i & 1)? 2.0: 2.5, 1.2f);
    }
    check_matches_reference(events);

    // Same time and target, weights the only difference.
    for (std::size_t i = 0; i < events.size(); ++i) {
        events[i] = spike_event(cell_lid_type(7), 5.0, (i & 1)? 1.0f: -1.0f);
    }
    check_matches_reference(events);
}

TEST(enqueue_sort, range_overflow) {
    // A range so wide that hi - lo is not finite. The bucket arithmetic has to
    // step aside rather than compute a garbage index and write out of bounds.
    std::mt19937 rng(6);
    std::uniform_int_distribution<int> target(0, 2500);
    for (const auto& span: {std::pair<double, double>{-1.7e308, 1.7e308},
                            std::pair<double, double>{-5e-324, 5e-324},
                            std::pair<double, double>{0.0, 1.7e308}}) {
        std::vector<spike_event> events(300);
        for (std::size_t i = 0; i < events.size(); ++i) {
            events[i] = spike_event(cell_lid_type(target(rng)),
                                    (i & 1)? span.first: span.second, 1.0f);
        }
        check_matches_reference(events);
    }
}

TEST(enqueue_sort, degenerate_ranges) {
    std::mt19937 rng(4);
    std::uniform_int_distribution<int> target(0, 2500);
    std::vector<spike_event> events(1000);

    // Identical records: nothing to reorder.
    for (auto& e: events) e = spike_event(cell_lid_type(7), 5.0, 1.0f);
    check_matches_reference(events);

    // Already ordered both ways.
    for (std::size_t i = 0; i < events.size(); ++i) {
        events[i] = spike_event(cell_lid_type(target(rng)), 1e-3*double(i), 1.0f);
    }
    check_matches_reference(events);
    std::reverse(events.begin(), events.end());
    check_matches_reference(events);
}

TEST(enqueue_sort, huge_queue_clamps_buckets) {
    // At 0.5 events per bucket a queue needs more than 65535 buckets, which is
    // wider than the cached 16-bit bucket index, once it holds more than 32767
    // events. The bucket count is clamped instead of overflowing the index. The
    // largest queue in the real captures is 2154, so this is only reachable
    // synthetically - but it is new behaviour and it has to be correct, not
    // just fast.
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> target(0, 2500);
    for (const std::size_t n: {std::size_t(32766), std::size_t(33000), std::size_t(70000)}) {
        std::vector<spike_event> events(n);
        for (std::size_t i = 0; i < n; ++i) {
            events[i] = spike_event(cell_lid_type(target(rng)), 1e-3*double(i), 1.0f);
        }
        check_matches_reference(events);
        std::reverse(events.begin(), events.end());
        check_matches_reference(events);

        // Same, with the times all in a handful of distinct values, so the
        // clamped buckets still have to sort on the tie breakers.
        for (std::size_t i = 0; i < n; ++i) {
            events[i] = spike_event(cell_lid_type(target(rng)), double(i % 3), 1.0f);
        }
        check_matches_reference(events);
    }
}

TEST(enqueue_sort, nan_times_stay_defined_and_in_bounds) {
    // A NaN time is invisible to the min/max scan, since fmin/fmax ignore it, so
    // without the floating point clamp the bucket index would come from the
    // undefined conversion of a NaN to an integer. The index is clamped in float
    // instead, so a NaN lands on the last bucket. Pinned here: the run finishes,
    // gives back exactly the events it was handed, and is the same every time.
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> target(0, 50);

    for (const auto n_nan: {1, 5, 999}) {
        auto events = std::vector<spike_event>(1000);
        for (auto& e: events) e = spike_event(cell_lid_type(target(rng)), 1e-3*double(rng()%1000), 1.0f);
        // Spread the NaNs over the front, the middle and the tail of the queue.
        for (int i = 0; i < n_nan; ++i) events[events.size()*std::size_t(i)/std::size_t(n_nan)].time = nan;

        auto scratch = std::vector<spike_event>(events.size());
        auto counts = std::vector<std::uint32_t>{};
        auto buckets = std::vector<std::uint16_t>{};

        auto first = std::vector<spike_event>(events);
        const spike_event* out = arb::enqueue_sort(first.data(), first.data() + first.size(),
                                                  scratch.data(), counts, buckets);
        auto got = std::vector<spike_event>(out, out + first.size());

        auto second = std::vector<spike_event>(events);
        out = arb::enqueue_sort(second.data(), second.data() + second.size(),
                                scratch.data(), counts, buckets);
        auto again = std::vector<spike_event>(out, out + second.size());

        EXPECT_EQ(to_bits(got), to_bits(again)) << "same input, same output";
        EXPECT_EQ(bits_as_set(events), bits_as_set(got)) << "output must be a permutation of the input";
    }
}

TEST(enqueue_sort, awkward_times) {
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> target(0, 2500);

    // Negative times, mixed signs across zero, denormals, and a dynamic range
    // spanning the whole exponent range: the ordinal map has to stay monotone.
    for (int rep = 0; rep < 30; ++rep) {
        std::vector<spike_event> events(500);
        std::uniform_real_distribution<double> neg(-1e3, -1e-3);
        std::uniform_real_distribution<double> mixed(-1e3, 1e3);
        std::uniform_real_distribution<double> expo(-300, 300);
        for (auto& e: events) {
            double t = (rep%2)? neg(rng): mixed(rng);
            if (rep%3 == 0) t = std::pow(10.0, expo(rng));
            if (rep%5 == 0) t = 5e-324*double(rng()%1000);
            e = spike_event(target(rng), t, 1.0f);
        }
        check_matches_reference(events);
    }
}
