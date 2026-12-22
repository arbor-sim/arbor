#pragma once

#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include <arbor/common_types.hpp>
#include <arbor/context.hpp>
#include <arbor/domain_decomposition.hpp>
#include <arbor/export.hpp>
#include <arbor/recipe.hpp>
#include <arbor/spike.hpp>
#include <arbor/spike_exchange.hpp>

#include "source_rank_map.hpp"
#include "communication/gathered_vector.hpp"
#include "communication/neighborhood_router.hpp"
#include "epoch.hpp"
#include "execution_context.hpp"
#include "util/partition.hpp"
#include "connection_list.hpp"

namespace arb {

// When the communicator is constructed the number of target groups and targets
// is specified, along with a mapping between local cell id and local
// target id.
//
// The user can add connections to an existing communicator object, where
// each connection is between any global cell and any local target.
//
// Once all connections have been specified, the construct() method can be used
// to build the data structures required for efficient spike communication and
// event generation.
class ARB_ARBOR_API communicator {
public:

    struct spikes {
        gathered_vector<spike> from_local;
        std::vector<spike> from_remote;
    };

    communicator() = default;

    /// Unless the context enables the neighbourhood exchange, all spikes are exchanged every epoch via a global all-to-all.
    explicit communicator(const recipe& rec,
                          const domain_decomposition_ptr& dom_dec,
                          context ctx);

    /// The range of event queues that belong to cells in group i.
    std::pair<cell_size_type, cell_size_type> group_queue_range(cell_size_type i);

    /// The minimum delay of all connections in the global network.
    time_type min_delay();

    /// Plan when spikes are exchanged, given the maximum epoch length.
    /// Must be called after update_connections.
    void schedule_exchange(time_type interval);

    /// Perform exchange of spikes.
    ///
    /// Takes as input the list of local_spikes that were generated on the calling domain
    /// in epoch epoch_id. With neighbourhood exchange, spikes may be held back for later
    /// epochs as far as connection delays permit; without an epoch all spikes are
    /// exchanged now.
    /// Returns
    /// * the spikes received, along with meta data about their partition by source domain
    /// * a list of spikes received from remote simulations
    spikes exchange(std::vector<spike>& local_spikes, std::optional<std::ptrdiff_t> epoch_id = {});

    /// The levels of the neighbourhood exchange of this rank; empty for the default exchange.
    std::vector<spike_exchange_level> exchange_levels() const;

    /// Check each global spike in turn to see it generates local events.
    /// If so, make the events and insert them into the appropriate event list.
    ///
    /// Takes reference to a vector of event lists as an argument, with one list
    /// for each local cell group. On completion, the events in each list are
    /// all events that must be delivered to targets in that cell group as a
    /// result of the global spike exchange, plus any events that were already
    /// in the list.
    void make_event_queues(spikes& spks, std::vector<pse_vector>& queues);

    /// Returns the total number of global spikes over the duration of the simulation
    std::uint64_t num_spikes() const;
    /// Returns the total number of spikes on this rank over the duration of the simulation
    std::uint64_t num_local_spikes() const;
    void set_num_spikes(std::uint64_t n);

    cell_size_type num_local_cells() const;

    void reset();

    // used for commmunicate to coupled simulations
    void remote_ctrl_send_continue(const epoch&);
    void remote_ctrl_send_done();


    void update_connections(const recipe& rec,
                            const domain_decomposition_ptr& dom_dec,
                            const label_resolution_map& source_resolution_map,
                            const label_resolution_map& target_resolution_map);

    void set_remote_spike_filter(const spike_predicate&);

    // Incremental changes to the connection table, without rebuilding it from
    // a recipe. Each entry is a target gid, which must be local to this rank,
    // and a connection terminating on it. Either all entries of a call are
    // applied or, if an exception is thrown, none of them.
    //
    // Additions and removals only change the local table. commit_connections
    // must be called collectively afterwards, before spikes are exchanged
    // again, to tell the source ranks where to send their spikes.
    void add_connections(const std::vector<std::tuple<cell_gid_type, cell_connection>>& conns,
                         const domain_decomposition_ptr dom_dec,
                         const label_resolution_map& source_resolution_map,
                         const label_resolution_map& target_resolution_map);
    void add_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection>>& conns,
                         const domain_decomposition_ptr dom_dec,
                         const label_resolution_map& target_resolution_map);

    // Remove one matching connection per entry. A connection matches if source
    // and target cells, weight, and delay are equal, and its lids are among
    // those the labels refer to. Throws missing_connection if no match is left
    // for an entry.
    void remove_connections(const std::vector<std::tuple<cell_gid_type, cell_connection>>& conns,
                            const domain_decomposition_ptr dom_dec,
                            const label_resolution_map& source_resolution_map,
                            const label_resolution_map& target_resolution_map);
    void remove_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection>>& conns,
                            const domain_decomposition_ptr dom_dec,
                            const label_resolution_map& target_resolution_map);

    // Set the weight and delay of one matching connection per entry, which
    // holds the new weight and delay after the connection; matching is as for
    // remove_connections, against the table as it was before the call. New
    // weights take effect at once. Changed delays require a commit, as they
    // may change the minimum delay.
    void modify_connections(const std::vector<std::tuple<cell_gid_type, cell_connection, float, units::quantity>>& conns,
                            const domain_decomposition_ptr dom_dec,
                            const label_resolution_map& source_resolution_map,
                            const label_resolution_map& target_resolution_map);
    void modify_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection, float, units::quantity>>& conns,
                            const domain_decomposition_ptr dom_dec,
                            const label_resolution_map& target_resolution_map);

    // Collective: make the changes of add_connections, remove_connections, and
    // modify_connections known to the ranks that own the sources.
    void commit_connections();

    // The local connection table was changed since the last commit.
    bool has_uncommitted_connections() const { return uncommitted_; }

    const connections_list& connections() const;

private:
    // Resolve connections and call f(tgt_gid, src_domain, connection) on each.
    template <typename C, typename F>
    void for_each_resolved(const std::vector<std::tuple<cell_gid_type, C>>& conns,
                           const domain_decomposition_ptr dom_dec,
                           const label_resolution_map* source_resolution_map,
                           const label_resolution_map& target_resolution_map,
                           F&& f) const;
    template <typename C>
    void add_connections_impl(const std::vector<std::tuple<cell_gid_type, C>>& conns,
                              const domain_decomposition_ptr dom_dec,
                              const label_resolution_map* source_resolution_map,
                              const label_resolution_map& target_resolution_map);
    // A connection in connections_ matched by an entry of remove_connections
    // or modify_connections.
    struct connection_match {
        cell_size_type domain; // source domain
        std::size_t index;     // in connections_
    };
    // Match each entry, whose first two elements are a target gid and a
    // connection, to a distinct connection. Throws missing_connection if an
    // entry has no match left.
    template <typename Entry>
    std::vector<connection_match> match_connections(const std::vector<Entry>& entries,
                                                    const domain_decomposition_ptr dom_dec,
                                                    const label_resolution_map* source_resolution_map,
                                                    const label_resolution_map& target_resolution_map) const;
    template <typename C>
    void remove_connections_impl(const std::vector<std::tuple<cell_gid_type, C>>& conns,
                                 const domain_decomposition_ptr dom_dec,
                                 const label_resolution_map* source_resolution_map,
                                 const label_resolution_map& target_resolution_map);
    template <typename C>
    void modify_connections_impl(const std::vector<std::tuple<cell_gid_type, C, float, units::quantity>>& conns,
                                 const domain_decomposition_ptr dom_dec,
                                 const label_resolution_map* source_resolution_map,
                                 const label_resolution_map& target_resolution_map);

    // Rebuild src_ranks_ from the connection table; collective.
    void update_source_ranks();

    gathered_vector<spike> exchange_all_to_all(const std::vector<spike>& local_spikes);
    gathered_vector<spike> exchange_neighborhoods(const std::vector<spike>& local_spikes,
                                                  std::optional<std::ptrdiff_t> epoch_id);

    cell_size_type num_total_cells_ = 0;
    cell_size_type num_local_cells_ = 0;
    cell_size_type num_local_groups_ = 0;
    cell_size_type num_domains_ = 0;
    spike_predicate remote_spike_filter_;

    std::vector<cell_size_type> index_divisions_;
    util::partition_view_type<std::vector<cell_size_type>> index_part_;

    // Arbor internal connections
    connections_list connections_;

    // sources with connections to other ranks
    sources_to_target_ranks src_ranks_;

    // neighbourhood exchange, if enabled
    std::unique_ptr<neighborhood_router> router_;
    // local spikes since the last global spike count with neighbourhood exchange
    std::uint64_t num_uncounted_spikes_ = 0u;

    // Connections from external simulators into Arbor.
    // Currently we have no partitions/indices/acceleration structures
    connections_list ext_connections_;
    std::uint64_t num_spikes_ = 0u;
    std::uint64_t num_local_spikes_ = 0u;
    bool uncommitted_ = false;
    context ctx_;
};

} // namespace arb
