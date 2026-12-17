// Regression tests for the GPU fine-grained (tree) matrix solver
// (backends/gpu/matrix_state_fine.hpp / matrix_fine.cu):
//
// * The solution of the assembled cable equation must agree with the
//   multicore solver applied to the same system. In particular this catches
//   mistakes in the child-to-parent merge of the fine solver backward pass,
//   e.g. applying a branch's merge addend to its parent more than once,
//   which corrupts every matrix with a fork while single-branch cells stay
//   deceptively plausible.
//
// * Repeated solves of identical input must be bitwise identical, which is
//   the purpose of the CSR-table (deterministic) parent merge (Arbor issue
//   #1059).

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include <arbor/fvm_types.hpp>

#include "backends/gpu/matrix_state_fine.hpp"
#include "backends/multicore/cable_solver.hpp"
#include "memory/memory.hpp"

#include "common.hpp"

using namespace arb;

namespace {

using index_type = arb_index_type;
using value_type = arb_value_type;

using gpu_solver = arb::gpu::matrix_state_fine<value_type, index_type>;
using cpu_solver = arb::multicore::cable_solver;

using vvec = std::vector<value_type>;
using ivec = std::vector<index_type>;

// Global parent indices (root is -1, parents are global CV indices),
// parents ordered before children.

ivec chain(int n) { // root, then a chain
    ivec p;
    for (int j = 0; j<n; ++j) p.push_back(j? index_type(j - 1): index_type(-1));
    return p;
}

ivec fan(int n) { // root, and n-1 children of the root
    ivec p;
    for (int j = 0; j<n; ++j) p.push_back(j? index_type(0): index_type(-1));
    return p;
}

// Level-ordered binary tree: the parent of row j is (j-1)/2, so two
// successive levels have parents with more than one contributor.
ivec binary(int n) {
    ivec p;
    for (int j = 0; j<n; ++j) p.push_back(j? index_type((j - 1)/2): index_type(-1));
    return p;
}

// Deterministic pseudo-random values, so a failure is reproducible.
struct rng {
    unsigned long long s = 88172645463325252ull;

    double next(double lo, double hi) {
        s = s*6364136223846793005ull + 1442695040888963407ull;
        auto u = double((s >> 11) & ((1ull << 53) - 1))/double(1ull << 53);
        return lo + u*(hi - lo);
    }
};

// A cell group with physically plausible random parameters.
struct group_data {
    ivec p;            // global CV parent index (-1 for cell roots)
    ivec cell_cv_divs; // CV start index per cell
    vvec cap;          // [pF]
    vvec face_cond;    // [μS] face conductance to parent, zero on cell roots
    vvec voltage0;     // [mV]
    vvec current;      // [A/m²]
    vvec conductivity; // [kS/m²]
    vvec area;         // [μm²]
};

group_data make_group(const std::vector<ivec>& trees, rng& r) {
    group_data g;
    g.cell_cv_divs.push_back(0);
    for (const auto& tree: trees) {
        const auto cv0 = (index_type)g.p.size();
        for (unsigned i = 0; i<tree.size(); ++i) {
            // tree holds cell-local parents; p is global.
            g.p.push_back(tree[i] == -1? index_type(-1): index_type(cv0 + tree[i]));
            g.cap.push_back(r.next(50, 500));
            g.face_cond.push_back(i? r.next(1, 50): 0);
            g.voltage0.push_back(r.next(-70, -50));
            g.current.push_back(r.next(-1, 1));
            g.conductivity.push_back(r.next(0.1, 5));
            g.area.push_back(r.next(100, 1000));
        }
        g.cell_cv_divs.push_back((index_type)g.p.size());
    }
    return g;
}

// Assemble and solve the cable equation for the group on the CPU and on the
// GPU; return both solutions.
std::pair<vvec, vvec> solve_cpu_gpu(const group_data& g, double dt) {
    cpu_solver cpu(g.p, g.cell_cv_divs, g.cap, g.face_cond);
    cpu_solver::array v(g.voltage0.begin(), g.voltage0.end());
    cpu_solver::array i(g.current.begin(), g.current.end());
    cpu_solver::array g_bar(g.conductivity.begin(), g.conductivity.end());
    cpu_solver::array a(g.area.begin(), g.area.end());
    cpu.solve(v, dt, i, g_bar, a);
    vvec v_cpu(v.begin(), v.end());

    gpu_solver gpu(g.p, g.cell_cv_divs, g.cap, g.face_cond);
    auto v_gpu = memory::on_gpu(g.voltage0);
    auto i_gpu = memory::on_gpu(g.current);
    auto g_gpu = memory::on_gpu(g.conductivity);
    auto a_gpu = memory::on_gpu(g.area);
    gpu.solve(v_gpu, dt, i_gpu, g_gpu, a_gpu);
    auto v_host = memory::on_host(v_gpu);
    vvec v_gpu_out(v_host.begin(), v_host.end());

    return {v_cpu, v_gpu_out};
}

} // namespace

TEST(gpu_matrix_fine, agrees_with_cpu_solver) {
    // Cell shapes that exercise the child-to-parent merge of the fine
    // solver: fans and binary trees give levels where several branches
    // merge into one parent (CSR fold path), chains give single-contributor
    // merges (direct path).
    std::vector<std::pair<std::string, std::vector<ivec>>> cases = {
        {"single cv",   {ivec{-1}}},
        {"chain",       {chain(5)}},
        {"long chain",  {chain(200)}},
        {"fan",         {fan(5)}},
        {"wide fan",    {fan(60)}},
        {"binary",      {binary(7)}},
        {"binary deep", {binary(15)}},
        {"mixed",       {chain(3), binary(7), fan(40), ivec{-1}}},
        {"two fans",    {fan(30), chain(2), fan(30)}},
    };

    const double dt = 0.025; // [ms]
    const double rtol = 1e-9; // solutions differ by merge summation order only

    rng r;
    for (auto& c: cases) {
        SCOPED_TRACE(c.first);

        auto g = make_group(c.second, r);
        auto sol = solve_cpu_gpu(g, dt);
        auto& v_cpu = sol.first;
        auto& v_gpu = sol.second;

        ASSERT_EQ(v_cpu.size(), v_gpu.size());
        for (unsigned i = 0; i<v_cpu.size(); ++i) {
            SCOPED_TRACE("CV " + std::to_string(i));
            ASSERT_TRUE(std::isfinite(v_gpu[i]));
            EXPECT_TRUE(testing::near_relative(v_cpu[i], v_gpu[i], rtol));
        }
    }
}

TEST(gpu_matrix_fine, repeated_solve_is_bitwise_identical) {
    auto run = []() {
        rng r;
        auto g = make_group({fan(30), binary(15), chain(9)}, r);
        return solve_cpu_gpu(g, 0.025).second;
    };

    auto v1 = run();
    auto v2 = run();

    ASSERT_EQ(v1.size(), v2.size());
    for (unsigned i = 0; i<v1.size(); ++i) {
        EXPECT_EQ(v1[i], v2[i]) << "CV " << i;
    }
}
