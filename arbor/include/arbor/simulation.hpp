#pragma once

#include <memory>
#include <vector>
#include <functional>
#include <tuple>
#include <unordered_set>

#include <arbor/export.hpp>
#include <arbor/arb_types.hpp>
#include <arbor/common_types.hpp>
#include <arbor/context.hpp>
#include <arbor/domain_decomposition.hpp>
#include <arbor/load_balance.hpp>
#include <arbor/recipe.hpp>
#include <arbor/sampling.hpp>
#include <arbor/schedule.hpp>
#include <arbor/spike.hpp>
#include <arbor/spike_exchange.hpp>
#include <arbor/util/handle_set.hpp>
#include <arbor/serdes.hpp>

namespace arb {

using spike_export_function = std::function<void(const std::vector<spike>&)>;
using epoch_function = std::function<void(double time, double tfinal)>;
using balancer_function = std::function<domain_decomposition_ptr(const recipe&, context)>;

// simulation_state comprises private implementation for simulation class.
struct simulation_state;

class simulation_builder;

struct ARB_ARBOR_API simulation {
    simulation(const recipe& rec, const context& ctx,
               const domain_decomposition_ptr& decomp,
               arb_seed_type seed = 0);

    simulation(const recipe& rec,
               const context& ctx = make_context(),
               const balancer_function& balancer = [](auto& r, auto c) { return partition_load_balance(r, c); },
               arb_seed_type seed = 0):
        simulation(rec, ctx, balancer(rec, ctx)) {}

    simulation(simulation const&) = delete;
    simulation(simulation&&);

    static simulation_builder create(recipe const &);

    void update(const recipe& rec);

    // Change the network without rebuilding it from a recipe. Each entry is
    // a target gid local to the calling rank and a connection terminating on
    // it. Labels are resolved like the connections of the recipe; resolution
    // state (e.g. round_robin) starts afresh with each call.
    //
    // These calls only change the local connection table and may differ
    // between ranks. Afterwards, commit_connections must be called on all ranks
    // before the next call to run. update(recipe) discards all changes.
    void add_connections(const std::vector<std::tuple<cell_gid_type, cell_connection>>& conns);
    void add_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection>>& conns);

    // Remove one matching connection per entry; source and target cells,
    // weight, and delay must be equal. If a label refers to several items,
    // a connection on any of them matches, regardless of the selection
    // policy. Throws arb::missing_connection, without removing anything, if
    // an entry has no match.
    void remove_connections(const std::vector<std::tuple<cell_gid_type, cell_connection>>& conns);
    void remove_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection>>& conns);

    // Set the weight and delay of one matching connection per entry of
    // (target gid, connection, new weight, new delay). Connections match as
    // for remove_connections, against the network as it was before the call.
    // New weights take effect at once. If a delay changes, commit_connections
    // must be called on all ranks before the next call to run, as the minimum
    // network delay may change. Throws arb::missing_connection, without
    // changing anything, if an entry has no match.
    void modify_connections(const std::vector<std::tuple<cell_gid_type, cell_connection, float, units::quantity>>& conns);
    void modify_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection, float, units::quantity>>& conns);

    // Collective: apply the changes of add_connections, remove_connections,
    // and modify_connections to the spike exchange and update the minimum
    // network delay.
    void commit_connections();

    void reset();

    time_type run(const units::quantity& tfinal, const units::quantity& dt);

    // Minimum delay in network τ
    time_type min_delay();
    // Maximal epoch length τ/2. Note that the last epoch can be shortened if
    // the simulation length T is not an integer multiple of τ/2.
    time_type max_epoch_length() { return min_delay()*0.5; }

    // Note: sampler functions may be invoked from a different thread than that
    // which called the `run` method.

    sampler_association_handle add_sampler(cell_member_predicate probeset_ids,
                                           schedule sched,
                                           sampler_function f);

    void remove_sampler(sampler_association_handle);

    void remove_all_samplers();

    // Return probe metadata, one entry per probe associated with supplied probe id,
    // or an empty vector if no local match for probe id.
    std::vector<probe_metadata> get_probe_metadata(const cell_address_type& probeset_id) const;

    std::size_t num_spikes() const;

    // The levels of the neighbourhood spike exchange of this rank, neighbourhoods
    // first, far ranks last; empty for the default exchange. Periods are in
    // epochs of max_epoch_length().
    std::vector<spike_exchange_level> spike_exchange_levels() const;

    // Register a callback that will perform a export of the rank local
    // spike vector.
    void set_local_spike_callback(spike_export_function = spike_export_function{});

    // Register a callback that will be called at the end of each epoch, and at the
    // start of the simulation.
    void set_epoch_callback(epoch_function = epoch_function{});

    // If remote connections are present, export only the spikes for which this
    // predicate returns true.
    void set_remote_spike_filter(const spike_predicate&);

    ~simulation();

    friend void serialize(serializer&, const std::string&, const simulation&);
    friend void deserialize(serializer&, const std::string&, simulation&);

private:
    std::unique_ptr<simulation_state> impl_;
};

// Builder pattern for simulation class to help with construction.
// Simulation constructor arguments can be added through setter functions in any order or left out
// entirely, in which case a sane default is chosen. The build member function instantiates the
// simulation with the current arguments and returns it.
class ARB_ARBOR_API simulation_builder {
public:

    simulation_builder(recipe const& rec) noexcept : rec_{rec} {}

    simulation_builder(simulation_builder&&) = default;
    simulation_builder(simulation_builder const&) = default;

    simulation_builder& set_context(context ctx) noexcept {
        ctx_ = std::move(ctx);
        return *this;
    }

    simulation_builder& set_decomposition(domain_decomposition_ptr decomp) noexcept {
        balancer_ = [decomp = std::move(decomp)](const recipe&, context) {return decomp; };
        return *this;
    }

    simulation_builder& set_balancer(balancer_function balancer) noexcept {
        balancer_ = std::move(balancer);
        return *this;
    }

    simulation_builder& set_seed(arb_seed_type seed) noexcept {
        seed_ = seed;
        return *this;
    }

    operator simulation() const { return build(); }

    std::unique_ptr<simulation> make_unique() const {
        return std::make_unique<simulation>(build());
    }

private:
    simulation build() const {
        return ctx_ ?
            build(ctx_):
            build(make_context());
    }

    simulation build(const context& ctx) const {
        return balancer_ ?
            build(ctx, balancer_(rec_, ctx)):
            build(ctx, partition_load_balance(rec_, ctx));
    }

    simulation build(const context& ctx, const domain_decomposition_ptr& decomp) const {
        return simulation(rec_, ctx, decomp, seed_);
    }

private:
    const recipe& rec_;
    context ctx_;
    balancer_function balancer_;
    arb_seed_type seed_ = 0u;
};

// An epoch callback function that prints out a text progress bar.
ARB_ARBOR_API epoch_function epoch_progress_bar();

ARB_ARBOR_API void serialize(arb::serializer&, const std::string&, const arb::simulation&);
ARB_ARBOR_API void deserialize(arb::serializer&, const std::string&, arb::simulation&);

} // namespace arb
