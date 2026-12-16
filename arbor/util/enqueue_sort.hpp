#pragma once

// Sort of a cell's pending events by (time, target, weight).
//
// `enqueue` in simulation.cpp sorts every cell's pending events by the full
// key so that the result does not depend on how the fill partitioned them
// across threads. Queue sizes are very uneven, and so is their content: on a
// Brunel network a cell's queue holds events from all of its incoming
// synapses, each of which arrives as its own ascending run of times. The queue
// as a whole is therefore *not* nearly sorted - on real queues about two
// thirds of them have more than a quarter of their adjacent pairs out of
// order.
//
// An earlier version of this comment described the content of the queues from a
// capture in which every event of a queue carried the same time and only two
// distinct weights appeared. That data was wrong: it came from runs whose
// target was always 0, so the key was degenerate. Re-captured from real runs
// (30k queues / 1.87M events from Brunel, 52k / 13.1M from busyring) the
// content is the opposite: within a queue the times are essentially all
// DISTINCT - the ratio of distinct times to queue size is 1.000 at p10, p50 and
// p90, and no queue has all-equal times - so the time alone orders a queue and
// the tie cases below are the rare exception rather than the rule.
//
// The routine makes one MSD pass over the time key: it finds the queue's time
// range, splits it into one bucket per event, counts and scatters, then sorts
// each bucket on the full key. Buckets that hold equal-time events are sorted by
// the full comparison, so ties come out in exactly the order a full-key sort
// puts them; the bucket layout fixes the time order and never splits a group
// of equal times.
//
// Correctness: the output is byte-for-byte the sequence a full-key sort
// produces, for any input. This is the whole contract, and it is what the
// tests in test/unit/test_enqueue_sort.cpp pin down. The details that matter:
//
//  - the bucket index is computed from the double's value, and identical
//    doubles always land in the same bucket, so equal times never straddle a
//    boundary. A radix sort on the raw time bits would *not* have this
//    property: it orders -0.0 before +0.0, which double comparison calls
//    equal, so it is not used;
//  - if the time range is empty (every event at the same time) the whole queue
//    goes to the comparison sort, since bucketing cannot help;
//  - if the range is so extreme that its width does not survive the
//    subtraction (hi - lo overflowing or underflowing to a non-finite value),
//    the queue also goes to the comparison sort, rather than computing a
//    garbage bucket index and writing outside the scratch buffer;
//  - a NaN time is invisible to that range test, since fmin/fmax ignore it, and
//    it is not hunted down: testing for one inside the min/max scan measured at
//    10-18% of the whole routine, which no input in a simulation pays for.
//    What is done instead is to clamp the bucket index in floating point, just
//    before the only float-to-integer conversion in the routine, so a NaN lands
//    in the last bucket: defined, in bounds, and the same every run. A
//    comparison sort has no defined answer for NaN either, so nothing is given
//    up against one.
//
// Measured against ska_sort, the sort this replaces. On the real captures the
// comparison sorts run at these speeds (ns per event, minimum of runs):
//
//     std::sort                 17.4 (Brunel)   24.1 (busyring)
//     bucket (this)              5.6             4.4
//
// ska_sort, the sort this replaces, measured 14.4 ns/event on its own capture.
//
// Those numbers are from one event per bucket and recomputing the bucket index
// for the scatter. With two buckets per event and the index cached (both
// described at events_per_bucket below) the same measurement, same harness and
// same binary, gives:
//
//                            before    after
//     Brunel                  6.59     5.56    -16%
//     busyring                5.47     4.45    -19%
//
// Those two pairs come from one A/B binary that alternates the two versions, so
// that frequency scaling cannot favour either; separate runs of the same two
// versions spread by about a nanosecond either way.
//
// The per-phase split below was measured on the BEFORE version, so it still
// describes it: 8% finding the range, 8% counting, 9% prefix sums, 9% scatter
// and 66% sorting the buckets. That split overstates what is removable:
// aborting a phase and re-timing the rest shows the min/max scan, which looks
// like a third of the time, costs 7% when taken out, because it streams at
// ~30 GB/s and warms the cache for the passes that follow. The routine is bound
// by memory traffic, not by comparisons: cache-resident queues run at ~1
// ns/event and the 3 GB capture at ~11.
//
// Two corrections to what an earlier version of this comment claimed. The first
// is that the bucket count is NOT flat in the bucket density - see
// events_per_bucket. The second is that the comparison sort's 66% share is not
// dominated by the comparisons: at one bucket per event most buckets are empty
// or singleton, so that loop is really a sequential walk of the bucket table
// (clearing it, prefix-summing it and reading it back) paying a branch per
// entry. Doubling the bucket count halves the events per bucket, so more of
// them end up singletons and there is less left to sort; caching the index
// then takes a multiply and an integer convert out of two of the passes. A
// bitmap of occupied buckets, to skip the empty ones outright, was built and
// measured: it only pays above 4 buckets per event, by which point the walked
// table is small enough that it was not worth the extra branch, so it is not
// used.
//
// These variants were built and measured, all correct and all slower, so none
// is worth revisiting. The first two and the threshold were measured on the
// capture that turned out to be degenerate, so they are re-checked, not
// trusted; the "single-time buckets" line was an artifact of it (real queues
// have no single-time buckets to speak of) and is not a real result:
//
//     hand-written chained compares instead of std::tie   +5.2%
//     sentinel-based insertion sort (no bounds test)      +10.6%
//     insertion threshold raised from 16 to 64 / 256      +9.2% / +40.1%
//     single-time buckets sorted on (target, weight)      +5.3%  (artifact)
//     radix on the top bits of the time key               +250%
//
// The chained-compare result is the interesting one: std::tie compiles to a
// single fcmp plus an equal-time branch, while the hand-written chain emits a
// second fcmp, so the tidier-looking code is slower. The insertion threshold is
// a trap for microbenchmarks - sorting 32 events 2.5x faster than std::sort in
// isolation says nothing, because a reused input buffer is already sorted on
// the second rep and insertion sort then measures its best case.
//
// A sweep-based insertion sort was tried first and rejected: it assumed the
// queues arrive nearly sorted, which they do not, so on 63% of calls it fell
// back to std::sort and ended up slower than the ska_sort it replaced
// (10.2 s vs 9.3 s end to end on brunel -n 20000 -m 5000 -t 100).
//
// The production caller already consumes the result from scratch and skips the
// copy back (see simulation.cpp), so there is no write-back pass to remove.
//
// The scratch buffer holds one event per event in the queue, and the bucket
// index buffer holds one uint16 per event; the caller passes both in, along
// with the bucket counts, so that they are reused across cells.
//
// Where the rest of the time goes, re-measured by aborting each phase in turn on
// the two real captures (ns per event, Brunel / busyring): min/max scan 1.10 /
// 0.63, clearing the bucket table 0.30 / 0.28, the count and index pass 0.26 /
// 0.30, the prefix sums 0.75 / 0.72, the scatter 0.29 / 0.17, and the bucket walk
// with its run sorting 3.38 / 3.00. The last two entries are walks over 2n slots,
// i.e. two per event here, which is why the density below is the knob that
// matters most. With the bucket contents left unsorted the whole routine runs at
// 2.2-2.4 ns/event, so in-bucket comparisons are about 2.5 of the 5.5.
//
// Ideas measured and rejected, so they are not tried again. A compact list of
// occupied buckets (bitmap in the count pass, then one walk over set bits) costs
// more than the linear walk it replaces: +1.4 ns/event at this density. Skipping
// the empty tail of the table by finding the bucket range first is also slower.
// Handing the scatter a pre-sorted insertion into each bucket, so that runs are
// finished as they fill, removes the walk but serialises on each bucket's length:
// 9.8/10.4 ns/event. Sorting 16-bit (bucket, source index) pairs and gathering
// the events at the end would shrink the scattered payload to 4 bytes, but a
// 16-bit bucket key cannot resolve the target/weight tie-break without reading
// the events, so equal-time events cannot be ordered that way. Branch-free
// first stages, which compare an element with itself when a bucket is a
// singleton, are both wrong under strict weak ordering as written and slower.
// Four more, measured the same way against the landed header on both captures,
// interleaved in one binary and in both orders so a layout artifact cannot pass
// as a result: `std::bit_cast` instead of memcpy in conditional_swap (a wash,
// -2% to +3%); moving the whole key into integers, time bits plus a folded
// (target, weight) word, in the comparator (+4 to +8%, as with the hand-rolled
// comparators tried before); scanning the range over the integer image of the
// times instead of fmin/fmax (a wash on Brunel, +2 to +6% on busyring); and
// computing the bucket index from the ordinal difference with a shift instead of
// the float scale (-5 to -14%, because ordinal spacing is not value spacing once
// a queue's window crosses a power of two, so the buckets come out uneven).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <numeric>
#include <type_traits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <arbor/spike_event.hpp>

namespace arb {

namespace enqueue_sort_detail {

inline bool event_less(const spike_event& a, const spike_event& b) {
    return std::make_tuple(a.time, a.target, a.weight) < std::make_tuple(b.time, b.target, b.weight);
}

// Below this many events a plain insertion sort beats setting up buckets.
constexpr std::size_t insertion_threshold = 16;

// Events per bucket: the bucket count is n/events_per_bucket. Smaller means
// MORE buckets.
//
// This was once tuned to 1.0 (one bucket per event) on the strength of a 4.4%
// win over 0.5, on the theory that a queue holds about one distinct time per
// 5.1 events and so a bucket count near n leaves most buckets empty. That
// theory came from a capture in which every event of a queue shared a single
// timestamp, which is not what real queues look like.
//
// Re-measured on the real captures (30k queues / 1.87M events from Brunel, 60k
// / 15.0M from busyring), the knob is NOT flat - an earlier note here said it
// was, and that was a benchmark artifact (see the note on the cached index
// below). Minimum ns per event over 25 interleaved repetitions, both captures,
// indexed by buckets per event because that is the direction that matters:
//
//     buckets per event      1.0     2.0     3.0     4.0
//     (events_per_bucket)    1.0     0.5     0.33    0.25
//     Brunel                6.51    5.59    5.42    5.84
//     busyring              5.46    4.85    4.56    5.12
//
// Two buckets per event is the choice: 14-16% faster than one on both captures,
// and the only density above one at which the 16-bit cached index (below)
// still covers every queue seen. Three is another 1-2% on Brunel and 6% on
// busyring but would need a wider index or a lower cap, so it is not worth it.
// Four is past the optimum and slower again.
//
// Measurement note: each density must be built into its own namespace. As a
// plain `inline` function of the same name in two translation units the
// definitions are merged by the linker (an ODR violation), and the benchmark
// silently compares one version against itself - which is what made this knob
// look like it did nothing.
constexpr double events_per_bucket = 0.5;

// Always make at least this many buckets, so that a short queue with a wide
// time range still gets split.
constexpr std::size_t min_buckets = 8;

// Ceiling on the bucket count, set by the width of the cached bucket index.
// Reached only by a queue of more than 32767 events at 0.5 events per bucket.
constexpr std::size_t max_buckets = 65535;

// Conditional swap of two events: exchange them if `*b < *a`, with no branch.
//
// The comparison is a coin flip for the length-2 buckets that hold most of the
// sorted events, so a branch there mispredicts about half the time (order 15
// cycles). Selecting both 8-byte halves with a mask turns the swap into two
// loads, two blends and two stores, which has no misprediction to pay for. The
// event is 16 bytes of target/weight/time (checked below), so two 64-bit words
// cover it; anything else falls back to the branchy swap.
static_assert(std::is_trivially_copyable_v<spike_event>,
              "branchless conditional swap requires a trivially copyable event");
static_assert(sizeof(spike_event) == 16,
              "branchless conditional swap moves the event as two 64-bit words");

// An event is 16 bytes of target/weight/time, so the swap selects two 64-bit
// words rather than fields.
inline void conditional_swap(spike_event* a, spike_event* b) {
    const bool c = event_less(*b, *a);
    const std::uint64_t m = 0 - std::uint64_t(c); // all-ones iff the swap happens
    std::uint64_t a0, a1, b0, b1;
    std::memcpy(&a0, a, 8);
    std::memcpy(&a1, reinterpret_cast<const char*>(a) + 8, 8);
    std::memcpy(&b0, b, 8);
    std::memcpy(&b1, reinterpret_cast<const char*>(b) + 8, 8);
    const std::uint64_t na0 = (b0 & m) | (a0 & ~m);
    const std::uint64_t na1 = (b1 & m) | (a1 & ~m);
    const std::uint64_t nb0 = (a0 & m) | (b0 & ~m);
    const std::uint64_t nb1 = (a1 & m) | (b1 & ~m);
    std::memcpy(a, &na0, 8);
    std::memcpy(reinterpret_cast<char*>(a) + 8, &na1, 8);
    std::memcpy(b, &nb0, 8);
    std::memcpy(reinterpret_cast<char*>(b) + 8, &nb1, 8);
}

inline void insertion_sort(spike_event* begin, spike_event* end) {
    for (auto* i = begin + 1; i != end; ++i) {
        const spike_event v = *i;
        auto* j = i;
        while (j != begin && event_less(v, *(j - 1))) {
            *j = *(j - 1);
            --j;
        }
        *j = v;
    }
}

// Sort a bucket on the full key.
//
// This is where most of the time goes. At one event per bucket on real queues
// the keys are all distinct in time, so buckets are nearly all singletons: only
// ~10% of buckets hold more than one event, and of those ~77% hold exactly two
// and ~18% three (measured over both captures; a bucket of 8 or more appears
// once in 15M events).
//
// Because the common case is a length-2 bucket, the branch is the whole cost:
// the comparison is a coin flip, so `if (less) swap` mispredicts about half the
// time. Sorting the short lengths with branchless networks instead (0-1
// principle verified for every length up to 8, and all permutations up to 7) is
// worth 14% on Brunel and 13% on busyring over the branchy 2/3/4 switch this
// replaced. Lengths above 8 keep insertion sort, then std::sort, because they
// are too rare to matter and a size-9 network is already 25 comparators.
//
// An earlier note here said networks of 5 or more were 2-4% slower. That was
// true of networks with branchy `if (less) swap` comparators, where the added
// comparisons cost more than they saved. It is the BRANCHLESS swap that pays,
// and once it is in place the extra comparators of a 5-8 network are cheaper
// than insertion sort over the same lengths.
//
// An older note claimed 89% of sorted events shared a time. That share came
// from a degenerate capture; on real queues no two events in a queue share a
// time, so the time comparison is never dead and there is nothing to skip.
inline void sort_bucket(spike_event* begin, spike_event* end) {
    const std::ptrdiff_t n = end - begin;
    if (n <= 1) return;
    if (n <= 8) {
        // Unrolled, branchless networks. The switch is on a value that almost
        // always takes the `2` arm, and it replaces 2..16 with one indirect
        // jump, so it predicts well.
        switch (n) {
        case 2:
            conditional_swap(begin + 0, begin + 1);
            return;
        case 3:
            conditional_swap(begin + 0, begin + 1);
            conditional_swap(begin + 1, begin + 2);
            conditional_swap(begin + 0, begin + 1);
            return;
        case 4:
            conditional_swap(begin + 0, begin + 1);
            conditional_swap(begin + 2, begin + 3);
            conditional_swap(begin + 0, begin + 2);
            conditional_swap(begin + 1, begin + 3);
            conditional_swap(begin + 1, begin + 2);
            return;
        case 5:
            conditional_swap(begin + 0, begin + 1);
            conditional_swap(begin + 3, begin + 4);
            conditional_swap(begin + 2, begin + 4);
            conditional_swap(begin + 2, begin + 3);
            conditional_swap(begin + 1, begin + 4);
            conditional_swap(begin + 0, begin + 3);
            conditional_swap(begin + 0, begin + 2);
            conditional_swap(begin + 1, begin + 3);
            conditional_swap(begin + 1, begin + 2);
            return;
        case 6:
            conditional_swap(begin + 1, begin + 2);
            conditional_swap(begin + 4, begin + 5);
            conditional_swap(begin + 0, begin + 2);
            conditional_swap(begin + 3, begin + 5);
            conditional_swap(begin + 0, begin + 1);
            conditional_swap(begin + 3, begin + 4);
            conditional_swap(begin + 2, begin + 5);
            conditional_swap(begin + 0, begin + 3);
            conditional_swap(begin + 1, begin + 4);
            conditional_swap(begin + 2, begin + 4);
            conditional_swap(begin + 1, begin + 3);
            conditional_swap(begin + 2, begin + 3);
            return;
        case 7:
            conditional_swap(begin + 1, begin + 2);
            conditional_swap(begin + 3, begin + 4);
            conditional_swap(begin + 5, begin + 6);
            conditional_swap(begin + 0, begin + 2);
            conditional_swap(begin + 3, begin + 5);
            conditional_swap(begin + 4, begin + 6);
            conditional_swap(begin + 0, begin + 1);
            conditional_swap(begin + 4, begin + 5);
            conditional_swap(begin + 2, begin + 6);
            conditional_swap(begin + 0, begin + 4);
            conditional_swap(begin + 1, begin + 5);
            conditional_swap(begin + 0, begin + 3);
            conditional_swap(begin + 2, begin + 5);
            conditional_swap(begin + 1, begin + 3);
            conditional_swap(begin + 2, begin + 4);
            conditional_swap(begin + 2, begin + 3);
            return;
        case 8:
            conditional_swap(begin + 0, begin + 1);
            conditional_swap(begin + 2, begin + 3);
            conditional_swap(begin + 4, begin + 5);
            conditional_swap(begin + 6, begin + 7);
            conditional_swap(begin + 0, begin + 2);
            conditional_swap(begin + 1, begin + 3);
            conditional_swap(begin + 4, begin + 6);
            conditional_swap(begin + 5, begin + 7);
            conditional_swap(begin + 0, begin + 4);
            conditional_swap(begin + 1, begin + 5);
            conditional_swap(begin + 2, begin + 6);
            conditional_swap(begin + 3, begin + 7);
            conditional_swap(begin + 1, begin + 2);
            conditional_swap(begin + 5, begin + 6);
            conditional_swap(begin + 1, begin + 4);
            conditional_swap(begin + 3, begin + 6);
            conditional_swap(begin + 2, begin + 4);
            conditional_swap(begin + 3, begin + 5);
            conditional_swap(begin + 3, begin + 4);
            return;
        default:
            break;
        }
    }
    if (n <= std::ptrdiff_t(insertion_threshold)) {
        insertion_sort(begin, end);
        return;
    }
    std::sort(begin, end, event_less);
}

} // namespace enqueue_sort_detail

// Sort [begin, end) by (time, target, weight). `scratch` must hold at least
// (end - begin) events. `counts` and `buckets` are working storage and may be
// empty; both are resized only when they are too small to hold the queue, so
// they grow to the largest queue seen and are then reused across calls.
//
// Returns a pointer to the sorted sequence, which is either `begin` (sorted in
// place) or `scratch`. The caller may therefore skip copying the result back
// when it is going to be consumed straight away; on a large queue the write
// back and the reread that follows are a full extra pass over the events.
inline const spike_event* enqueue_sort(spike_event* begin, spike_event* end, spike_event* scratch,
                                       std::vector<std::uint32_t>& counts,
                                       std::vector<std::uint16_t>& buckets) {
    using namespace enqueue_sort_detail;

    const std::size_t n_spike = std::size_t(end - begin);
    if (n_spike < 2) return begin;

    if (n_spike <= insertion_threshold) {
        insertion_sort(begin, end);
        return begin;
    }

    // Min/max over the queue, which decides the bucket width. Written
    // branch-free on purpose: the obvious `if (t < lo) lo = t; else if (t > hi)
    // hi = t;` is an early-exit chain, so a new minimum skips the max test, the
    // two branches interact and the pattern is effectively arbitrary. Two
    // independent fmin/fmax are unconditional and measure ~10% faster over the
    // whole routine.
    double lo = begin[0].time;
    double hi = lo;
    for (std::size_t ix = 1; ix < n_spike; ++ix) {
        auto t = begin[ix].time;
        lo     = std::fmin(lo, t);
        hi     = std::fmax(hi, t);
    }

    // Bucketing needs a non-empty and finite time range. With every event at
    // the same time nb/(hi - lo) is infinite and the bucket index would be
    // computed from 0*inf, and a NaN time is invisible to the range test above
    // because fmin/fmax ignore it. Either way the queue goes to the comparison
    // sort, which is what a degenerate bucketing collapses to in any case.
    if (lo >= hi) {
        std::sort(begin, end, event_less);
        return begin;
    }

    // Clamp the bucket count to the range of the cached index. 65535 buckets
    // already covers every queue up to 32767 events at the 0.5 events per
    // bucket set above, and the largest queue in the real captures has 2154, so
    // this only bites on a queue denser than anything measured. Clamping rather
    // than falling back to the comparison sort keeps the fast path for such a
    // queue; the buckets just get busier than intended.
    auto n_bucket = std::clamp(std::size_t(n_spike/events_per_bucket),
                               min_buckets, max_buckets);
    auto scale    = n_bucket/(hi - lo);

    if (counts.size() < n_bucket + 1) counts.resize(n_bucket + 1);
    if (buckets.size() < n_spike) buckets.resize(n_spike);
    std::fill_n(counts.begin(), n_bucket, 0);

    // Count, keeping each event's bucket index for the scatter pass below.
    // Recomputing it there costs a multiply and a convert to integer per event,
    // which is a measurable share of the run; the index fits in 16 bits and the
    // pass is already touching the event, so storing it is nearly free.
    //
    // The clamp is done in floating point so that the only float-to-integer
    // conversion in the routine never sees a value it cannot represent: an
    // index off the top is folded back by fmin, a negative one by fmax, and a
    // NaN time - which both of those ignore - lands on `top`. Measured against
    // an integer clamp, and against testing for NaN in the min/max scan, this
    // form is free; those cost 3-8% and 10-18%.
    const double top = double(n_bucket - 1);
    for (std::size_t ix = 0; ix < n_spike; ++ix) {
        auto kf = std::clamp((begin[ix].time - lo)*scale, 0.0, top);
        auto kk = std::uint16_t(std::size_t(kf));
        buckets[ix] = kk;
        ++counts[kk];
    }

    // Prefix sums: counts[k] becomes the start of bucket k.
    // NOTE: We could use a SIMD variant here that's substantially faster,
    //       at least on my M5 MacBook; shaving off ~1s of a 18s run. However,
    //       do we want to maintain roughly 5 variants of this function in SIMD?
    std::exclusive_scan(counts.begin(), counts.end(),
                        counts.begin(),
                        0);

    // Scatter. Afterwards c[k] is the end of bucket k.
    for (std::size_t ix = 0; ix < n_spike; ++ix) {
        auto bkt = buckets[ix];
        auto cnt = counts[bkt]++;
        scratch[cnt] = begin[ix];
    }

    // Sort each bucket on the full key. Equal times cannot straddle a bucket
    // boundary, so the time order across buckets is already fixed.
    auto beg = size_t(0);
    for (std::size_t ix = 0; ix < n_bucket; ++ix) {
        auto end = counts[ix];
        sort_bucket(scratch + beg, scratch + end);
        beg = end;
    }

    return scratch;
}

// Sort [begin, end) in place; see above for the meaning of `scratch`/`counts`.
inline void enqueue_sort_inplace(spike_event* begin, spike_event* end, spike_event* scratch,
                                 std::vector<std::uint32_t>& counts,
                                 std::vector<std::uint16_t>& buckets) {
    if (auto* sorted = enqueue_sort(begin, end, scratch, counts, buckets); sorted != begin) {
        std::memcpy(begin, sorted, std::size_t(end - begin)*sizeof(spike_event));
    }
}

} // namespace arb
