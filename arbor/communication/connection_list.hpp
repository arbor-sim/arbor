#pragma once

#include <algorithm>
#include <bit>
#include <limits>
#include <utility>
#include <vector>

#include <arbor/assert.hpp>
#include <arbor/common_types.hpp>

#include <ankerl/unordered_dense.h>

#include "util/rangeutil.hpp"
#include "connection.hpp"

namespace arb {
struct connections_list {
    size_t size_ = 0;
    std::vector<cell_size_type> idx_on_domain;
    std::vector<cell_lid_type> dests;
    std::vector<float> weights;
    std::vector<float> min_weights;
    std::vector<float> delays;
    // for each domain, map sources to ranges of connctions.
    std::vector<ankerl::unordered_dense::map<std::uint64_t, std::pair<std::size_t, std::size_t>>> first_occurence;

    // Start the connections of the next source domain.
    void start_domain() {
        first_occurence.emplace_back();
        min_weights.push_back(std::numeric_limits<float>::max());
    }

    // Append a connection to the current domain. Connections from the same
    // source must be appended one after the other.
    void push_back(const connection& con) {
        auto key = std::bit_cast<std::uint64_t>(con.source);
        const auto& [it, _ins] = first_occurence.back().try_emplace(key, std::make_pair(size_, size_));
        arb_assert(it->second.second == size_);
        it->second.second +=1;
        idx_on_domain.push_back(con.index_on_domain);
        dests.push_back(con.target);
        if (con.weight < min_weights.back()) min_weights.back() = con.weight;
        weights.push_back(con.weight);
        delays.push_back(con.delay);
        ++size_;
    }

    void make(std::vector<connection>& cons) {
        arb_assert(util::is_sorted(cons));
        start_domain();
        for (const auto& con: cons) push_back(con);
    }

    // Set the weight of connection i, which must be from domain dom. The
    // minimum weight of the domain stays a lower bound, but is no longer
    // exact once a weight is raised; rebuilding the table makes it exact.
    void set_weight(std::size_t dom, std::size_t i, float weight) {
        weights[i] = weight;
        if (weight < min_weights[dom]) min_weights[dom] = weight;
    }

    // The connection at index i, which must be from source src.
    connection at(std::size_t i, cell_member_type src) const {
        return {.source=src, .target=dests[i], .weight=weights[i], .delay=delays[i], .index_on_domain=idx_on_domain[i]};
    }

    // The sources of domain dom with the ranges of their connections, in table order.
    std::vector<std::pair<cell_member_type, std::pair<std::size_t, std::size_t>>> runs(std::size_t dom) const {
        std::vector<std::pair<cell_member_type, std::pair<std::size_t, std::size_t>>> result;
        result.reserve(first_occurence[dom].size());
        for (const auto& [key, range]: first_occurence[dom]) result.emplace_back(std::bit_cast<cell_member_type>(key), range);
        auto by_begin = [](const auto& l, const auto& r) { return l.second.first < r.second.first; };
        if (!std::is_sorted(result.begin(), result.end(), by_begin)) std::sort(result.begin(), result.end(), by_begin);
        return result;
    }

    void make(std::vector<std::vector<connection>>& conss) {
        for (auto& cons: conss) {
            make(cons);
            // NOTE: For memory capacity reasons, we destroy
            //       the sub-vectors here, once we are done.
            cons = {};
        }
    }

    void reserve(std::size_t n) {
        idx_on_domain.reserve(n);
        dests.reserve(n);
        weights.reserve(n);
        delays.reserve(n);
    }

    void clear() {
        idx_on_domain.clear();
        dests.clear();
        weights.clear();
        min_weights.clear();
        delays.clear();
        first_occurence.clear();
        size_ = 0;
    }

    float min_weight_on(cell_size_type lid) const { return min_weights[lid]; }

    size_t size() const { return size_; }
};
}
