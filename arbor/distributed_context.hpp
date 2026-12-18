#pragma once

#include <memory>
#include <string>
#include <cstring>
#include <vector>

#include <arbor/export.hpp>
#include <arbor/context.hpp>
#include <arbor/spike.hpp>
#include <arbor/util/pp_util.hpp>

#include "communication/gathered_vector.hpp"
#include "epoch.hpp"
#include "label_resolution.hpp"

namespace arb {

#define ARB_PUBLIC_COLLECTIVES_(T) \
    T min(T value) const { return impl_->min(value); }\
    T max(T value) const { return impl_->max(value); }\
    T sum(T value) const { return impl_->sum(value); }\
    std::vector<T> gather(T value, int root) const { return impl_->gather(value, root); }

#define ARB_INTERFACE_COLLECTIVES_(T) \
    virtual T min(T value) const = 0;\
    virtual T max(T value) const = 0;\
    virtual T sum(T value) const = 0;\
    virtual std::vector<T> gather(T value, int root) const = 0;

#define ARB_WRAP_COLLECTIVES_(T) \
    T min(T value) const override { return wrapped.min(value); }\
    T max(T value) const override { return wrapped.max(value); }\
    T sum(T value) const override { return wrapped.sum(value); }\
    std::vector<T> gather(T value, int root) const override { return wrapped.gather(value, root); }

#define ARB_COLLECTIVE_TYPES_ float, double, int, unsigned, long, unsigned long, long long, unsigned long long


// A helper struct, representing a request for data exchange.
// After calling finalize() or destruction, the data exchange is guaranteed to be finished.
struct distributed_request {
    struct distributed_request_interface {
        virtual void finalize() {};

        virtual ~distributed_request_interface() = default;
    };

    inline void finalize() {
        if (impl) {
            impl->finalize();
            impl.reset();
        }
    }

    ~distributed_request() {
        try {
            finalize();
        }
        catch (...) {
        }
    }

    std::unique_ptr<distributed_request_interface> impl;
};

// A fixed, sparse communication pattern between ranks, in which the calling
// rank receives from `sources()` and sends to `destinations()`. Creating and
// using a neighbourhood are collective operations over all ranks.
struct distributed_neighborhood {
    // Ranks we receive from; partitions of gathered results follow this order.
    virtual const std::vector<int>& sources() const = 0;
    // Ranks that receive from us.
    virtual const std::vector<int>& destinations() const = 0;
    // Send local_spikes to all destinations and receive from all sources.
    virtual gathered_vector<spike> gather_spikes(const std::vector<spike>& local_spikes) const = 0;

    virtual ~distributed_neighborhood() = default;
};

using distributed_neighborhood_ptr = std::unique_ptr<distributed_neighborhood>;

// Defines the concept/interface for a distributed communication context.
//
// Uses value-semantic type erasure to define the interface, so that
// types that implement the interface can use duck-typing, without having
// to inherit from distributed_context.
//
// For the simplest example of a distributed_context implementation,
// see local_context, which is the default context.

class distributed_context {
public:
    using spike_vector = std::vector<arb::spike>;
    using gid_vector = std::vector<cell_gid_type>;
    using gj_connection_vector = std::vector<gid_vector>;

    // default constructor uses a local context: see below.
    distributed_context();

    template <typename Impl>
    distributed_context(Impl&& impl):
        impl_(new wrap<Impl>(std::forward<Impl>(impl)))
    {}

    distributed_context(distributed_context&& other) = default;
    distributed_context& operator=(distributed_context&& other) = default;

    spike_vector remote_gather_spikes(const spike_vector& local_spikes) const {
        return impl_->remote_gather_spikes(local_spikes);
    }

    gathered_vector<spike> gather_spikes(const spike_vector& local_spikes) const {
        return impl_->gather_spikes(local_spikes);
    }
    
    gathered_vector<spike> all_to_all_spikes(const gathered_vector<spike>& local_spikes) const {
        return impl_->all_to_all_spikes(local_spikes);
    }

    gathered_vector<cell_gid_type> gather_gids(const gid_vector& local_gids) const {
        return impl_->gather_gids(local_gids);
    }

    // Collective: every rank must call this, naming the ranks it receives from.
    distributed_neighborhood_ptr make_neighborhood(const std::vector<int>& sources) const {
        return impl_->make_neighborhood(sources);
    }

    gathered_vector<cell_member_type> all_to_all_gids_domains(const std::vector<std::vector<cell_member_type>>& local_spikes) const {
        return impl_->all_to_all_gids_domains(local_spikes);
    }

    cell_label_range gather_cell_label_range(const cell_label_range& local_ranges) const {
        return impl_->gather_cell_label_range(local_ranges);
    }

    cell_labels_and_gids gather_cell_labels_and_gids(const cell_labels_and_gids& local_labels_and_gids) const {
        return impl_->gather_cell_labels_and_gids(local_labels_and_gids);
    }

    std::vector<std::string> gather(std::string value, int root) const {
        return impl_->gather(value, root);
    }

    template <typename T>
    distributed_request send_recv_nonblocking(std::size_t recv_count,
                                              T* recv_data,
                                              int source_id,
                                              std::size_t send_count,
                                              const T* send_data,
                                              int dest_id,
                                              int tag) const {
        static_assert(std::is_trivially_copyable<T>::value,
                      "send_recv_nonblocking: Type T must be trivially copyable for memcpy or MPI send / "
                      "recv using MPI_BYTE.");

        return impl_->send_recv_nonblocking(recv_count * sizeof(T),
                                            recv_data,
                                            source_id,
                                            send_count * sizeof(T),
                                            send_data,
                                            dest_id,
                                            tag);
    }

    // Collective: whether value is true on all / any ranks.
    bool all(bool value) const { return min(int(value)); }
    bool any(bool value) const { return max(int(value)); }

    int id() const { return impl_->id(); }
    int size() const { return impl_->size(); }
    void barrier() const { impl_->barrier(); }
    std::string name() const { return impl_->name(); }
    void remote_ctrl_send_continue(const epoch& e) const { return impl_->remote_ctrl_send_continue(e); }
    void remote_ctrl_send_done() const { return impl_->remote_ctrl_send_done(); }

    ARB_PP_FOREACH(ARB_PUBLIC_COLLECTIVES_, ARB_COLLECTIVE_TYPES_);

private:
    struct interface {
        virtual gathered_vector<spike>
        gather_spikes(const spike_vector& local_spikes) const = 0;
        virtual gathered_vector<spike> 
        all_to_all_spikes(const gathered_vector<spike>& local_spikes) const = 0;
        virtual spike_vector
        remote_gather_spikes(const spike_vector& local_spikes) const = 0;
        virtual gathered_vector<cell_gid_type>
        gather_gids(const gid_vector& local_gids) const = 0;
        virtual distributed_neighborhood_ptr
        make_neighborhood(const std::vector<int>& sources) const = 0;
        virtual gathered_vector<cell_member_type>
        all_to_all_gids_domains(const std::vector<std::vector<cell_member_type>>& local_spikes) const = 0;
        virtual cell_label_range
        gather_cell_label_range(const cell_label_range& local_ranges) const = 0;
        virtual cell_labels_and_gids
        gather_cell_labels_and_gids(const cell_labels_and_gids& local_labels_and_gids) const = 0;
        virtual std::vector<std::string>
        gather(std::string value, int root) const = 0;
        virtual distributed_request send_recv_nonblocking(std::size_t recv_count,
                                                          void* recv_data,
                                                          int source_id,
                                                          std::size_t send_count,
                                                          const void* send_data,
                                                          int dest_id,
                                                          int tag) const = 0;
        virtual int id() const = 0;
        virtual int size() const = 0;
        virtual void barrier() const = 0;
        virtual std::string name() const = 0;
        virtual void remote_ctrl_send_continue(const epoch&) const = 0;
        virtual void remote_ctrl_send_done() const = 0;

        ARB_PP_FOREACH(ARB_INTERFACE_COLLECTIVES_, ARB_COLLECTIVE_TYPES_)

        virtual ~interface() {}
    };

    template <typename Impl>
    struct wrap: interface {
        explicit wrap(const Impl& impl): wrapped(impl) {}
        explicit wrap(Impl&& impl): wrapped(std::move(impl)) {}

        spike_vector
        remote_gather_spikes(const spike_vector& local_spikes) const override {
            return wrapped.remote_gather_spikes(local_spikes);
        }
        gathered_vector<spike>
        gather_spikes(const spike_vector& local_spikes) const override {
            return wrapped.gather_spikes(local_spikes);
        }
        gathered_vector<spike>
        all_to_all_spikes(const gathered_vector<spike>& local_spikes) const override {
            return wrapped.all_to_all_spikes(local_spikes);
        }
        gathered_vector<cell_gid_type>
        gather_gids(const gid_vector& local_gids) const override {
            return wrapped.gather_gids(local_gids);
        }
        distributed_neighborhood_ptr
        make_neighborhood(const std::vector<int>& sources) const override {
            return wrapped.make_neighborhood(sources);
        }
        gathered_vector<cell_member_type>
        all_to_all_gids_domains(const std::vector<std::vector<cell_member_type>>& gids_domains) const override {
            return wrapped.all_to_all_gids_domains(gids_domains);
        }
        cell_label_range
        gather_cell_label_range(const cell_label_range& local_ranges) const override {
            return wrapped.gather_cell_label_range(local_ranges);
        }
        cell_labels_and_gids
        gather_cell_labels_and_gids(const cell_labels_and_gids& local_labels_and_gids) const override {
            return wrapped.gather_cell_labels_and_gids(local_labels_and_gids);
        }
        std::vector<std::string>
        gather(std::string value, int root) const override {
            return wrapped.gather(value, root);
        }
        distributed_request send_recv_nonblocking(std::size_t recv_count,
                                                  void* recv_data,
                                                  int source_id,
                                                  std::size_t send_count,
                                                  const void* send_data,
                                                  int dest_id,
                                                  int tag) const override {
            return wrapped.send_recv_nonblocking(recv_count, recv_data, source_id, send_count, send_data, dest_id, tag);
        }
        int id() const override { return wrapped.id(); }
        int size() const override { return wrapped.size(); }
        void barrier() const override { wrapped.barrier(); }
        std::string name() const override { return wrapped.name(); }

        void remote_ctrl_send_continue(const epoch& e) const override { return wrapped.remote_ctrl_send_continue(e); }
        void remote_ctrl_send_done() const override { return wrapped.remote_ctrl_send_done(); }

        ARB_PP_FOREACH(ARB_WRAP_COLLECTIVES_, ARB_COLLECTIVE_TYPES_)

        Impl wrapped;
    };

    std::unique_ptr<interface> impl_;
};

struct local_context {
    gathered_vector<spike>
    gather_spikes(const std::vector<spike>& local_spikes) const {
        using count_type = typename gathered_vector<spike>::count_type;
        return {std::vector<spike>(local_spikes),
                {0u, static_cast<count_type>(local_spikes.size())}};
    }
    gathered_vector<spike> all_to_all_spikes(const gathered_vector<spike>& local) const {
        using count_type = typename gathered_vector<spike>::count_type;
        std::vector<count_type> partition{0, local.count(0)};
        const auto& spikes = local.values();
        std::vector<spike> gathered(spikes.begin(), spikes.begin() + local.count(0));
        return {std::move(gathered), std::move(partition)};
    }
    std::vector<spike>
    remote_gather_spikes(const std::vector<spike>& local_spikes) const { return {}; }
    gathered_vector<cell_gid_type>
    gather_gids(const std::vector<cell_gid_type>& local_gids) const {
        using count_type = typename gathered_vector<cell_gid_type>::count_type;
        return {std::vector<cell_gid_type>(local_gids),
                {0u, static_cast<count_type>(local_gids.size())}};
    }
    distributed_neighborhood_ptr make_neighborhood(const std::vector<int>& sources) const {
        struct local_neighborhood: distributed_neighborhood {
            std::vector<int> ranks;
            explicit local_neighborhood(std::vector<int> r): ranks(std::move(r)) {}
            const std::vector<int>& sources() const override { return ranks; }
            const std::vector<int>& destinations() const override { return ranks; }
            gathered_vector<spike> gather_spikes(const std::vector<spike>& local_spikes) const override {
                using count_type = typename gathered_vector<spike>::count_type;
                if (ranks.empty()) return {{}, {0u}};
                return {std::vector<spike>(local_spikes), {0u, static_cast<count_type>(local_spikes.size())}};
            }
        };
        for (auto src: sources) {
            if (src != 0) throw arbor_internal_error("make_neighborhood: source rank must be 0 for local context.");
        }
        return std::make_unique<local_neighborhood>(sources.empty() ? std::vector<int>{} : std::vector<int>{0});
    }
    gathered_vector<cell_member_type> all_to_all_gids_domains(const std::vector<std::vector<cell_member_type>>& gids_domains) const {
        using count_type = typename gathered_vector<cell_member_type>::count_type;

        std::vector<cell_member_type> gathered;
        std::vector<count_type> partition;
        partition.push_back(0);

        for (const auto& v: gids_domains) gathered.insert(gathered.end(), v.begin(), v.end());

        partition.push_back(static_cast<count_type>(gathered.size()));
        return {std::move(gathered), std::move(partition)};
    }
    void remote_ctrl_send_continue(const epoch&) const {}
    void remote_ctrl_send_done() const {}
    cell_label_range gather_cell_label_range(const cell_label_range& local_ranges) const {
        return local_ranges;
    }
    cell_labels_and_gids
    gather_cell_labels_and_gids(const cell_labels_and_gids& local_labels_and_gids) const {
        return local_labels_and_gids;
    }
    template <typename T>
    std::vector<T> gather(T value, int) const {
        return {std::move(value)};
    }

    distributed_request send_recv_nonblocking(std::size_t dest_count,
                                              void* dest_data,
                                              int dest,
                                              std::size_t source_count,
                                              const void* source_data,
                                              int source,
                                              int tag) const {
        if (source != 0 || dest != 0) {
            throw arbor_internal_error("send_recv_nonblocking: source and destination id must be 0 for local context.");
        }
        if (dest_count != source_count) {
            throw arbor_internal_error("send_recv_nonblocking: dest_count not equal to source_count.");
        }
        std::memcpy(dest_data, source_data, source_count);
        return {std::make_unique<distributed_request::distributed_request_interface>()};
    }

    int id() const { return 0; }

    int size() const { return 1; }

    template <typename T>
    T min(T value) const { return value; }

    template <typename T>
    T max(T value) const { return value; }

    template <typename T>
    T sum(T value) const { return value; }

    void barrier() const {}

    std::string name() const { return "local"; }
};

inline distributed_context::distributed_context():
    distributed_context(local_context())
{}

using distributed_context_handle = std::shared_ptr<distributed_context>;

inline distributed_context_handle make_local_context() {
    return std::make_shared<distributed_context>();
}

ARB_ARBOR_API distributed_context_handle make_dry_run_context(unsigned num_ranks, unsigned num_cells_per_rank);

// MPI context creation functions only provided if built with MPI support.
template <typename MPICommType>
distributed_context_handle make_mpi_context(MPICommType, bool bind=false);

template <typename MPICommType>
distributed_context_handle make_remote_context(MPICommType, MPICommType);

} // namespace arb

