#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>

#include "util/tourney_tree.hpp"
#include "merge_events.hpp"

#include <arbor/event_generator.hpp>
#include <arbor/schedule.hpp>

constexpr auto T = 1000.0*arb::units::ms; // ms

// ---------------------------------------------------------------------------
// Three-way merge candidate ladder (k == 3 fixed).
//
// Data shape: three sorted spike_event streams, equal or skewed rates, merged
// into one reserved output vector. Candidates:
//   linear      reference: linear_merge_events (min scan over all sources).
//   tree        reference: tourney_tree merge.
//   queue       reference: priority_queue merge.
//   sorted      keep the three heads totally ordered; re-insert the one head
//               that advanced. 1 comparison when the winner stays, 2 otherwise
//               (5/3 mean vs 2 for a plain min-of-3, log2 3 for the lower bound).
//   min3        plain min-of-3 selection, side-effect-free so the selection
//               compiles to selects; the winner's pointer is bumped by index.
//   key_sorted  as sorted, but every comparison is one unsigned compare over an
//               order-preserving 128-bit image of (time, target, weight).
//   key_min3    as min3 with the packed key.
//   pairwise    two binary merges via std::merge through a scratch buffer.
//
// All candidates must reproduce std::sort's output byte for byte; see verify_all.
// ---------------------------------------------------------------------------

namespace {

using arb::spike_event;
using arb::event_span;
using arb::pse_vector;

// Order-preserving integer image of an IEEE-754 value: negatives inverted,
// non-negatives biased, which is monotone over all finite reals. Signed zeros
// are canonicalised to +0 because they compare equal under spike_event's
// operator<=> but would otherwise get different images.
template <typename R>
inline auto key_image(R v) {
    static_assert(std::is_same_v<R, float> || std::is_same_v<R, double>, "key_image: float or double only");
    using U = std::conditional_t<std::is_same_v<R, float>, std::uint32_t, std::uint64_t>;
    constexpr int nbits = 8 * int(sizeof(U));
    U b;
    std::memcpy(&b, &v, sizeof b);
    if (v == R(0)) b = U(0);
    return U(b ^ ((U(1) << (nbits - 1)) | (U(0) - (b >> (nbits - 1)))));
}

#if defined(__SIZEOF_INT128__)
using key128 = unsigned __int128;
constexpr bool have_key128 = true;

// Concatenation of the three images reproduces the lexicographic (time, target,
// weight) order exactly, so one unsigned compare decides the whole key.
inline key128 ev_key(const spike_event& e) {
    return (key128(key_image(e.time)) << 64) | (key128(e.target) << 32) | key128(key_image(e.weight));
}
#else
constexpr bool have_key128 = false;
using key128 = std::uint64_t; // unused; keeps the signatures well formed.
#endif

// Binary merge over two live spans, then bulk-copy whichever tail is left. The
// three-way candidates all hand their last two streams to this, so the phase-A
// comparison strategy is the only difference between them.
inline void two_way(const spike_event* a, const spike_event* ae,
                    const spike_event* b, const spike_event* be,
                    pse_vector& out) {
    while (a != ae && b != be) out.push_back(*a < *b ? *a++ : *b++);
    out.insert(out.end(), a, ae);
    out.insert(out.end(), b, be);
}

// Drop empty sources, returning how many are live. On fewer than three live
// sources the three-way bodies do not apply, so handle those here.
inline unsigned compact_live(std::vector<event_span>& sources) {
    unsigned n = 0;
    for (auto& s : sources) {
        if (!s.empty()) sources[n++] = s;
    }
    sources.resize(n);
    return n;
}

// sorted: heads kept in value order; each head travels with the span it came
// from, so slot 0 always owns the stream that is advanced next.
inline void merge3_sorted(std::vector<event_span>& sources, pse_vector& out) {
    auto n = compact_live(sources);
    if (n == 0) return;
    if (n == 1) { out.insert(out.end(), sources[0].begin(), sources[0].end()); return; }
    if (n == 2) { two_way(sources[0].begin(), sources[0].end(), sources[1].begin(), sources[1].end(), out); return; }

    auto p0 = sources[0].left, e0 = sources[0].right;
    auto p1 = sources[1].left, e1 = sources[1].right;
    auto p2 = sources[2].left, e2 = sources[2].right;
    spike_event v0 = *p0, v1 = *p1, v2 = *p2; // invariant: v_i == *p_i, unemitted

    if (v1 < v0) { std::swap(v0, v1); std::swap(p0, p1); std::swap(e0, e1); }
    if (v2 < v1) { std::swap(v1, v2); std::swap(p1, p2); std::swap(e1, e2); }
    if (v1 < v0) { std::swap(v0, v1); std::swap(p0, p1); std::swap(e0, e1); }

    for (;;) {
        out.push_back(v0);
        ++p0;
        if (p0 == e0) break;      // slot 0's stream drained: two remain, sorted
        spike_event x = *p0;      // x >= the value just emitted
        if (x < v1) { v0 = x; continue; } // x <= v1 <= v2, no rotation needed
        const auto pa = p0, ea = e0; // x's stream
        if (x < v2) {
            v0 = v1; p0 = p1; e0 = e1;
            v1 = x;  p1 = pa; e1 = ea;
        }
        else {
            v0 = v1; p0 = p1; e0 = e1;
            v1 = v2; p1 = p2; e1 = e2;
            v2 = x;  p2 = pa; e2 = ea;
        }
    }
    two_way(p1, e1, p2, e2, out);
}

// min3: plain selection among the three heads. Both selects are free of side
// effects, so the compiler can use selects instead of branches; the winner is
// recorded as an index and only that stream's pointer moves.
inline void merge3_min3(std::vector<event_span>& sources, pse_vector& out) {
    auto n = compact_live(sources);
    if (n == 0) return;
    if (n == 1) { out.insert(out.end(), sources[0].begin(), sources[0].end()); return; }
    if (n == 2) { two_way(sources[0].begin(), sources[0].end(), sources[1].begin(), sources[1].end(), out); return; }

    spike_event v[3];
    const spike_event* p[3];
    const spike_event* e[3];
    for (unsigned i = 0; i < 3; ++i) { v[i] = sources[i].front(); p[i] = sources[i].left; e[i] = sources[i].right; }

    while (n == 3) {
        // Strict < in slot order 0,1,2 makes the leftmost stream win ties,
        // which is what linear_merge_events does by scanning upward.
        spike_event m = v[0]; unsigned w = 0;
        bool c = v[1] < m; m = c ? v[1] : m; w = c ? 1u : w;
        c = v[2] < m;      m = c ? v[2] : m; w = c ? 2u : w;
        out.push_back(m);
        auto pw = p[w] + 1;
        if (pw == e[w]) { --n; p[w] = p[n]; e[w] = e[n]; v[w] = v[n]; }
        else { p[w] = pw; v[w] = *pw; }
    }
    if (n == 2) two_way(p[0], e[0], p[1], e[1], out);
    else out.insert(out.end(), p[0], e[0]);
}

#if defined(__SIZEOF_INT128__)
// key_sorted: as sorted, with the packed key doing the comparing. Values are
// carried along because the output needs them; keys are packed once per newly
// loaded head, i.e. once per emitted element.
struct keyed_head {
    key128 k;
    spike_event v;
    const spike_event* p;
    const spike_event* e;
};

inline void merge3_key_sorted(std::vector<event_span>& sources, pse_vector& out) {
    auto n = compact_live(sources);
    if (n == 0) return;
    if (n == 1) { out.insert(out.end(), sources[0].begin(), sources[0].end()); return; }
    if (n == 2) { two_way(sources[0].begin(), sources[0].end(), sources[1].begin(), sources[1].end(), out); return; }

    keyed_head s[3];
    for (unsigned i = 0; i < 3; ++i) {
        s[i].p = sources[i].left; s[i].e = sources[i].right; s[i].v = *s[i].p; s[i].k = ev_key(s[i].v);
    }
    auto swap_heads = [](keyed_head& a, keyed_head& b) { std::swap(a.k, b.k); std::swap(a.v, b.v); std::swap(a.p, b.p); std::swap(a.e, b.e); };
    if (s[1].k < s[0].k) swap_heads(s[0], s[1]);
    if (s[2].k < s[1].k) swap_heads(s[1], s[2]);
    if (s[1].k < s[0].k) swap_heads(s[0], s[1]);

    for (;;) {
        out.push_back(s[0].v);
        ++s[0].p;
        if (s[0].p == s[0].e) break;
        keyed_head x;
        x.v = *s[0].p; x.k = ev_key(x.v); x.p = s[0].p; x.e = s[0].e;
        if (x.k < s[1].k) { s[0].v = x.v; s[0].k = x.k; continue; }
        auto a = s[0]; // x's stream: pointer already advanced, end unchanged
        if (x.k < s[2].k) {
            swap_heads(s[0], s[1]);
            s[1].v = x.v; s[1].k = x.k; s[1].p = a.p; s[1].e = a.e;
        }
        else {
            swap_heads(s[0], s[1]);
            swap_heads(s[1], s[2]);
            s[2].v = x.v; s[2].k = x.k; s[2].p = a.p; s[2].e = a.e;
        }
    }
    two_way(s[1].p, s[1].e, s[2].p, s[2].e, out);
}

// key_min3: packed key plus plain selection.
inline void merge3_key_min3(std::vector<event_span>& sources, pse_vector& out) {
    auto n = compact_live(sources);
    if (n == 0) return;
    if (n == 1) { out.insert(out.end(), sources[0].begin(), sources[0].end()); return; }
    if (n == 2) { two_way(sources[0].begin(), sources[0].end(), sources[1].begin(), sources[1].end(), out); return; }

    key128 k[3];
    spike_event v[3];
    const spike_event* p[3];
    const spike_event* e[3];
    for (unsigned i = 0; i < 3; ++i) { p[i] = sources[i].left; e[i] = sources[i].right; v[i] = *p[i]; k[i] = ev_key(v[i]); }

    while (n == 3) {
        key128 m = k[0]; unsigned w = 0;
        bool c = k[1] < m; m = c ? k[1] : m; w = c ? 1u : w;
        c = k[2] < m;      m = c ? k[2] : m; w = c ? 2u : w;
        out.push_back(v[w]);
        auto pw = p[w] + 1;
        if (pw == e[w]) { --n; k[w] = k[n]; v[w] = v[n]; p[w] = p[n]; e[w] = e[n]; }
        else { p[w] = pw; v[w] = *pw; k[w] = ev_key(v[w]); }
    }
    if (n == 2) two_way(p[0], e[0], p[1], e[1], out);
    else out.insert(out.end(), p[0], e[0]);
}
#endif // __SIZEOF_INT128__

// pairwise: two binary merges, the second reading a scratch buffer.
inline void merge3_pairwise(std::vector<event_span>& sources, pse_vector& out) {
    if (compact_live(sources) == 0) return;
    if (sources.size() < 3) { arb::merge_events(sources, out); return; }
    std::vector<spike_event> scratch;
    scratch.reserve(sources[0].size() + sources[1].size());
    std::merge(sources[0].begin(), sources[0].end(), sources[1].begin(), sources[1].end(), std::back_inserter(scratch));
    std::merge(scratch.begin(), scratch.end(), sources[2].begin(), sources[2].end(), std::back_inserter(out));
}

enum merge_kind {
    kLinear = 0, kTree, kQueue, kSorted, kMin3, kKeySorted, kKeyMin3, kPairwise, kNKind
};

const char* kind_name(int kind) {
    static const char* names[] = {"linear", "tree", "queue", "sorted", "min3", "key_sorted", "key_min3", "pairwise"};
    return kind >= 0 && kind < kNKind ? names[kind] : "?";
}

bool key_kind(int kind) {
#if defined(__SIZEOF_INT128__)
    return kind == kKeySorted || kind == kKeyMin3;
#else
    return false;
#endif
}

// Merge one set of spans with one candidate. The spans are a copy of the
// payload's, because every candidate consumes them.
void run_kind(int kind, std::vector<event_span>& spans, pse_vector& out) {
    switch (kind) {
    case kLinear: arb::linear_merge_events(spans, out); break;
    case kTree:   arb::tree_merge_events(spans, out); break;
    case kQueue:  arb::pqueue_merge_events(spans, out); break;
    case kSorted: merge3_sorted(spans, out); break;
    case kMin3:   merge3_min3(spans, out); break;
#if defined(__SIZEOF_INT128__)
    case kKeySorted: merge3_key_sorted(spans, out); break;
    case kKeyMin3:   merge3_key_min3(spans, out); break;
#endif
    case kPairwise: merge3_pairwise(spans, out); break;
    }
}

} // anonymous namespace

struct payload {
    payload(std::size_t ncells, std::size_t ev_per_cell, std::vector<double> rates = {}) {
        for (auto cell = 0ull; cell < ncells; ++cell) {
            // A stream's rate scales its expected event count; clamp so that no
            // stream is built with a zero period.
            auto rate = rates.empty() || cell >= rates.size()? 1.0: rates[cell];
            auto expect = std::max<std::size_t>(1, std::size_t(rate*double(ev_per_cell)));
            auto dt_i = T/expect;
            auto gen = arb::poisson_schedule(1/dt_i, cell);
            auto times = gen.events(0, T.value_as(arb::units::ms));
            evts.emplace_back();
            auto& evt = evts.back();
            for (auto t: arb::util::make_range(times)) {
                evt.emplace_back(42, t, 0.23);
                ++size;
            }
            span.emplace_back(arb::util::make_range(evt.data(), evt.data() + evt.size()));
        }
    }

    std::vector<std::vector<arb::spike_event>> evts;
    std::vector<arb::event_span> span;
    std::size_t size = 0;
};

// Rate profiles for the k == 3 ladder: equal streams, a mild spread, and one
// dominant stream (which is what makes the tail paths matter).
const std::vector<double>& skew_rates(std::size_t skew) {
    static const std::vector<std::vector<double>> profiles = {
        {1, 1, 1}, {1, 3, 9}, {1, 1, 100}};
    return profiles[skew % profiles.size()];
}

const char* skew_name(std::size_t skew) {
    static const char* names[] = {"1:1:1", "1:3:9", "1:1:100"};
    return names[skew % 3];
}

#if defined(__SIZEOF_INT128__)
// The packed key is only sound if its integer order agrees with spike_event's
// operator<=> on every value the merge can meet. Check that directly, on the
// values that break naive bit casts: negative weights, signed zeros, subnormals,
// extreme exponents, target boundaries. NaN is excluded because it is not
// orderable, so no merge can be defined on it.
bool check_key_image() {
    const double times[] = {-1.0, 0.0, -0.0, 1e-323, 1e-300, 0.5, 1.0, 1e308,
                            std::numeric_limits<double>::max()};
    const float weights[] = {-3.4e38f, -1.5f, -0.0f, 0.0f, 1e-38f, 0.23f, 3.4e38f};
    const arb::cell_lid_type targets[] = {0, 1, 42, 0xfffffffeu, 0xffffffffu};
    std::vector<spike_event> evs;
    for (auto t: times) for (auto w: weights) for (auto g: targets) evs.emplace_back(g, t, w);
    for (auto& a: evs) for (auto& b: evs) {
        if ((a < b) != (ev_key(a) < ev_key(b))) {
            std::fprintf(stderr, "key image disagrees with spike_event's operator<=>\n");
            std::abort();
        }
    }
    return true;
}
#endif

// Every candidate must produce exactly what std::sort produces for the same
// multiset. spike_event's operator<=> is a total order on values, so equal
// values are interchangeable and a byte-for-byte match against the sorted
// reference is a complete check of the emitted sequence. Two values that
// compare equal but differ in bits (a -0.0 against a +0.0 weight) would make
// the reference itself ambiguous; this data has weight 0.23 and positive times,
// so it cannot arise, and check_key_image above covers that case separately.
void verify_all(const payload& data) {
#if defined(__SIZEOF_INT128__)
    static const bool key_ok = check_key_image();
    (void)key_ok;
#endif
    std::vector<spike_event> ref;
    ref.reserve(data.size);
    for (auto& s: data.span) ref.insert(ref.end(), s.begin(), s.end());
    std::sort(ref.begin(), ref.end());

    for (int kind = 0; kind < kNKind; ++kind) {
        if (!have_key128 && key_kind(kind)) continue;
        pse_vector out;
        out.reserve(ref.size());
        auto spans = data.span; // candidates consume their spans
        run_kind(kind, spans, out);
        if (out.size() != ref.size()) {
            std::fprintf(stderr, "merge3 check FAILED: %s produced %zu events, expected %zu\n",
                         kind_name(kind), out.size(), ref.size());
            std::abort();
        }
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (!(out[i] == ref[i])) {
                std::fprintf(stderr, "merge3 check FAILED: %s differs at %zu of %zu\n",
                             kind_name(kind), i, ref.size());
                std::abort();
            }
        }
    }
}

static void BM_tree(benchmark::State& state) {
    const std::size_t ncells = state.range(0);
    const std::size_t ev_per_cell = state.range(1);

    const payload data{ncells, ev_per_cell};

    while (state.KeepRunning()) {
        arb::pse_vector out;
        // Need to do this here, normally the wrapper does this
        out.reserve(data.size);
        auto tmp = data.span;
        arb::tree_merge_events(tmp, out);
        benchmark::ClobberMemory();
    }
}

static void BM_linear(benchmark::State& state) {
    const std::size_t ncells = state.range(0);
    const std::size_t ev_per_cell = state.range(1);

    const payload data{ncells, ev_per_cell};

    while (state.KeepRunning()) {
        arb::pse_vector out;
        // Need to do this here, normally the wrapper does this
        out.reserve(data.size);
        // Clone the input, merge clobbers it.
        auto tmp = data.span;
        arb::linear_merge_events(tmp, out);
        benchmark::ClobberMemory();
    }
}

static void BM_queue(benchmark::State& state) {
    const std::size_t ncells = state.range(0);
    const std::size_t ev_per_cell = state.range(1);

    const payload data{ncells, ev_per_cell};

    while (state.KeepRunning()) {
        arb::pse_vector out;
        // Need to do this here, normally the wrapper does this
        out.reserve(data.size);
        // Clone the input, merge clobbers it.
        auto tmp = data.span;
        arb::pqueue_merge_events(tmp, out);
        benchmark::ClobberMemory();
    }
}

static void BM_default(benchmark::State& state) {
    const std::size_t ncells = state.range(0);
    const std::size_t ev_per_cell = state.range(1);

    const payload data{ncells, ev_per_cell};

    while (state.KeepRunning()) {
        arb::pse_vector out;
        // NOTE: This wrapper _does_ do the allocation.
        // Clone the input, merge clobbers it.
        auto tmp = data.span;
        arb::merge_events(tmp, out);
        benchmark::ClobberMemory();
    }
}

void run_custom_arguments(::benchmark::Benchmark* b) {
    for (auto ncells: {5, 13, 23, 41, 53}) {
        for (auto ev_per_cell: {8, 32, 256, 1024}) {
            b->Args({ncells, ev_per_cell});
        }
    }
}

BENCHMARK(BM_tree)->Apply(run_custom_arguments);
BENCHMARK(BM_linear)->Apply(run_custom_arguments);
BENCHMARK(BM_queue)->Apply(run_custom_arguments);
BENCHMARK(BM_default)->Apply(run_custom_arguments);

// Three-way ladder: same payload, same output vector, one candidate per row.
// kLinear here is what merge_events dispatches to at k == 3 (its n_queues < 10
// branch), minus the event-count accumulation and reserve the wrapper does.
static void BM_merge3(benchmark::State& state) {
    const int kind = int(state.range(0));
    const std::size_t ev_per_cell = std::size_t(state.range(1));
    const std::size_t skew = std::size_t(state.range(2));

    if (!have_key128 && key_kind(kind)) return; // nothing to time on this compiler

    const payload data{3, ev_per_cell, skew_rates(skew)};
    verify_all(data);

    while (state.KeepRunning()) {
        pse_vector out;
        out.reserve(data.size);
        // Clone the input: every candidate consumes the spans.
        auto tmp = data.span;
        run_kind(kind, tmp, out);
        benchmark::ClobberMemory();
    }

    state.SetLabel(std::string{kind_name(kind)} + " skew=" + skew_name(skew));
    state.counters["events"] = double(data.size);
}

void run_merge3_arguments(::benchmark::Benchmark* b) {
    for (auto kind: {kLinear, kTree, kQueue, kSorted, kMin3, kKeySorted, kKeyMin3, kPairwise}) {
        for (auto ev_per_cell: {64, 1024, 16384}) {
            for (auto skew: {0, 1, 2}) {
                b->Args({kind, ev_per_cell, skew});
            }
        }
    }
}

BENCHMARK(BM_merge3)->Apply(run_merge3_arguments);

BENCHMARK_MAIN();
