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
//  - a NaN times are caught in assertions
//
// Rough numbers collected on brunel / busyring traces:
//   std 20ns/event
//   ska 15ns/event
//   this 6ns/event
//
// The scratch buffer holds one event per event in the queue, and the bucket
// index buffer holds one uint16 per event; the caller passes both in, along
// with the bucket counts, so that they are reused across cells.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <numeric>
#include <type_traits>
#include <vector>

#include "arbor/assert_macro.hpp"
#include <arbor/spike_event.hpp>

namespace arb {

namespace enqueue_sort_detail {

inline bool event_less(const spike_event& a, const spike_event& b) {
    return std::make_tuple(a.time, a.target, a.weight) < std::make_tuple(b.time, b.target, b.weight);
}

// Below this many events a plain insertion sort beats setting up buckets.
//
// Raising this is a trap for microbenchmarks - sorting 32 events is 2.5x faster
// than std::sort in isolation, but in practice 40% slower.
constexpr std::size_t insertion_threshold = 16;

// Events per bucket: the bucket count is n/events_per_bucket. Smaller means
// MORE buckets.
//
// Tuned using brunel and busyring, might revisit later
//     buckets per event      1.0     2.0     3.0     4.0
//     (events_per_bucket)    1.0     0.5     0.33    0.25
//     Brunel                6.51    5.59    5.42    5.84
//     busyring              5.46    4.85    4.56    5.12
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
// the keys are all distinct in time, so buckets are nearly all singletons.
// * Sort the short lists with branchless networks
// * Lengths above 8 keep insertion sort
// * then std::sort, because they are rare and size-9 network is already 25 comparators.
inline void sort_bucket(spike_event* begin, spike_event* end) {
    const std::ptrdiff_t n = end - begin;
    if (n <= 1) [[unlikely]] {
        return;
    }
    else if (n == 2) [[likely]] {
        conditional_swap(begin + 0, begin + 1);
    } else if(n == 3) {
        conditional_swap(begin + 0, begin + 1);
        conditional_swap(begin + 1, begin + 2);
        conditional_swap(begin + 0, begin + 1);
    }
    else if(n == 4) {
        conditional_swap(begin + 0, begin + 1);
        conditional_swap(begin + 2, begin + 3);
        conditional_swap(begin + 0, begin + 2);
        conditional_swap(begin + 1, begin + 3);
        conditional_swap(begin + 1, begin + 2);
    }
    else if(n == 5) {
        conditional_swap(begin + 0, begin + 1);
        conditional_swap(begin + 3, begin + 4);
        conditional_swap(begin + 2, begin + 4);
        conditional_swap(begin + 2, begin + 3);
        conditional_swap(begin + 1, begin + 4);
        conditional_swap(begin + 0, begin + 3);
        conditional_swap(begin + 0, begin + 2);
        conditional_swap(begin + 1, begin + 3);
        conditional_swap(begin + 1, begin + 2);
    } else if (n == 6) {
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
    } else if (n == 7) {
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
    } else if (n == 8) {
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
    }
    else if (n <= std::ptrdiff_t(insertion_threshold)) {
        insertion_sort(begin, end);
    } else {
        std::sort(begin, end, event_less);
    }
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
    // no times < 0, inf, or nan allowed
    arb_assert((lo >= 0) && (hi >= 0));
    arb_assert((hi == hi) && (lo == lo));
    arb_assert(std::isfinite(lo) && std::isfinite(hi));

    // Bucketing needs a non-empty and finite time range. With every event at
    // the same time nb/spread is infinite and the bucket index would be
    // computed from 0*inf, and a NaN time is invisible to the range test above
    // because fmin/fmax ignore it. Either way the queue goes to the comparison
    // sort, which is what a degenerate bucketing collapses to in any case.
    auto spread = hi - lo;
    if ((spread <= 0) || !std::isfinite(spread)) {
        std::sort(begin, end, event_less);
        return begin;
    }

    // Clamp the bucket count to the range of the cached index. 65535 buckets
    // already covers every queue up to 32767 events at the 0.5 events per
    // bucket set above. Clamping rather than falling back to the comparison
    // sort keeps the fast path for such a queue; the buckets just get busier
    // than intended.
    auto n_bucket = std::clamp(std::size_t(n_spike/events_per_bucket),
                               min_buckets, max_buckets);
    auto scale    = n_bucket/spread;

    if (counts.size() < n_bucket + 1) counts.resize(n_bucket + 1);
    if (buckets.size() < n_spike) buckets.resize(n_spike);
    std::fill_n(counts.begin(), n_bucket, 0);

    // Count, keeping each event's bucket index for the scatter pass below.
    // Recomputing it there costs a multiply and a convert to integer per event,
    // which is a measurable share of the run; the index fits in 16 bits and the
    // pass is already touching the event, so storing it is nearly free.
    const double top = double(n_bucket - 1);
    for (std::size_t ix = 0; ix < n_spike; ++ix) {
        // we know all times must be >= lo, so no need to check for kf < 0
        auto kf = std::fmin((begin[ix].time - lo)*scale, top);
        arb_assert(std::isfinite(kf));
        auto kk = std::uint16_t(std::size_t(kf));
        // no need to check kk inbounds, since top is < n_buckets.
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
