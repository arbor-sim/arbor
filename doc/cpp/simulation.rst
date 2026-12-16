.. _cppsimulation:

Simulations
===========

From recipe to simulation
-------------------------

To build a simulation the following concepts are needed:

    * An :cpp:class:`arb::recipe` that describes the cells and connections
      in the model.
    * An :cpp:class:`arb::context` used to execute the simulation.

The workflow to build a simulation is to first generate a
:cpp:class:`arb::domain_decomposition` that describes the distribution of the model
over the local and distributed hardware resources (see :ref:`cppdomdec`),
then build the simulation.

.. container:: example-code

    .. code-block:: cpp

        #include <arbor/context.hpp>
        #include <arbor/domain_decomposition.hpp>
        #include <arbor/simulation.hpp>

        // Get a communication context
        arb::context context = make_context();

        // Make a recipe of user defined type my_recipe.
        my_recipe recipe;

        // Get a description of the partition the model over the cores
        // (and gpu if available) on node.
        auto decomp = arb::partition_load_balance(recipe, context);

        // Instantiate the simulation.
        arb::simulation sim(recipe, decomp, context);

All the simulation's constructor arguments are optional, except the recipe, and assume
default values if not specified. In order to simplify the construction of a simulation, the helper class
:cpp:class:`arb::simulation_builder` can be used to better control construction arguments:

.. container:: example-code

    .. code-block:: cpp

        arb::simulation sim =                // implicit conversion to simulation
            arb::simulation::create(recipe)  // the recipe is always required
                .add_context(context)        // optionally add a context
                .add_decompostion(decomp)    // optionally add a decompostion
                .add_seed(42);               // optionally add a seed value

Class documentation
-------------------

.. cpp:namespace:: arb

.. cpp:class:: simulation

    The executable form of a model. A simulation is constructed
    from a recipe, and then used to update and monitor the model state.

    Simulations take the following inputs:

        * The **constructor** takes:

            *   an :cpp:class:`arb::recipe` that describes the model;
            *   an :cpp:class:`arb::domain_decomposition` that describes how the
                cells in the model are assigned to hardware resources;
            *   an :cpp:class:`arb::context` which is used to execute the simulation.
            *   a :cpp:class:`std::uint64_t` in order to seed the pseudo random number generator (optional)
        * **Experimental inputs** that can change between model runs, such
          as external spike trains.

    Simulations provide an interface for executing and interacting with the model:

        * **Advance model state** from one time to another and reset model
          state to its original state before the simulation was started.
        * **I/O** interface for sampling simulation state during execution
          (e.g., voltage and current) and spike output.

    **Types:**

    .. cpp:type:: spike_export_function = std::function<void(const std::vector<spike>&)>

        User-supplied callback function used as a sink for spikes generated
        during a simulation. See :cpp:func:`set_local_spike_callback`.

    **Constructor:**

    .. cpp:function:: simulation(const recipe& rec, const domain_decomposition& decomp, const context& ctx, std::uint64_t seed)

    **Static member functions:**

    .. cpp:function:: simulation_builder create(const recipe& rec)

        Returns a builder object to which the constructor arguments can be passed selectively (see
        also example above).

    **Updating Model State:**

    .. cpp:function:: void update(const recipe& rec)

        Rebuild the connection table and event generators from the recipe. This
        discards changes made with :cpp:func:`add_connections` and
        :cpp:func:`remove_connections`.

    .. cpp:function:: void add_connections(const std::vector<std::tuple<cell_gid_type, cell_connection>>& conns)
                      void add_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection>>& conns)

        Add connections without rebuilding the connection table, e.g. to model
        structural plasticity. Each entry is a target gid, which must be local
        to the calling rank, and a connection terminating on it. Labels are
        resolved like the recipe's connections, but the state of the
        ``round_robin`` policies starts afresh with each call. If any entry is
        invalid, an exception is thrown and no connection is added.

        This only changes the local connection table and may be called a
        different number of times on each rank. :cpp:func:`commit_connections`
        must be called on all ranks before the next :cpp:func:`run`.

    .. cpp:function:: void remove_connections(const std::vector<std::tuple<cell_gid_type, cell_connection>>& conns)
                      void remove_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection>>& conns)

        Remove one connection per entry with equal source and target cells,
        weight, and delay. If a label refers to several items, e.g. synapses
        connected ``round_robin``, a connection on any of them matches, and the
        selection policy plays no role; which of several matching connections
        is removed is unspecified. To remove a particular one, give its items
        labels of their own. If an entry has no match left,
        :cpp:class:`missing_connection` is thrown and no connection is removed.
        As for :cpp:func:`add_connections`, :cpp:func:`commit_connections` must
        be called afterwards.

    .. cpp:function:: void modify_connections(const std::vector<std::tuple<cell_gid_type, cell_connection, float, units::quantity>>& conns)
                      void modify_connections(const std::vector<std::tuple<cell_gid_type, raw_cell_connection, float, units::quantity>>& conns)

        Set the weight and delay of existing connections, e.g. to model
        synaptic plasticity. Each entry is a target gid, a connection, and its
        new weight and delay. The connection is matched exactly as by
        :cpp:func:`remove_connections`, against the network as it was before
        the call, so entries of one call cannot match each other's results.
        Pass the old value to keep a weight or a delay. If an entry has no
        match left, :cpp:class:`missing_connection` is thrown and nothing is
        changed.

        New weights take effect at once, without :cpp:func:`commit_connections`.
        If a delay changes, :cpp:func:`commit_connections` must be called on all
        ranks before the next :cpp:func:`run`, as the minimum network delay may
        change. Events already created from earlier spikes keep their weight
        and delay.

    .. cpp:function:: void commit_connections()

        Collective. Make added and removed connections known to the ranks that
        own their sources and update the minimum network delay, and with it the
        maximum time step. The changes take effect for spikes generated in the
        next call to :cpp:func:`run`.

    .. cpp:function:: void reset()

        Reset the state of the simulation to its initial state.

    .. cpp:function:: time_type run(time_type tfinal, time_type dt)

        Run the simulation from the current simulation time to :cpp:any:`tfinal`,
        with maximum time step size :cpp:any:`dt`.

    **I/O:**

    .. cpp:function:: sampler_association_handle add_sampler(cell_member_predicate probeset_ids,\
                                                             schedule sched,\
                                                             sampler_function f)

        Note: sampler functions may be invoked from a different thread than that
        which is called :cpp:func:`run`.

        (see the :ref:`sampling_api` documentation.)

    .. cpp:function:: std::vector<probe_metadata> get_probe_metadata(const cell_address_type& probeset_id) const

       Return probe metadata, one entry per probe associated with the supplied probe
       id, or an empty vector if there is no local match for the probe id. See the
       :ref:`sampling_api` documentation.


    .. cpp:function:: void remove_sampler(sampler_association_handle)

        Remove a sampler.
        (see the :ref:`sampling_api` documentation.)

    .. cpp:function:: void remove_all_samplers()

        Remove all samplers from probes.
        (see the :ref:`sampling_api` documentation.)

    .. cpp:function:: std::size_t num_spikes() const

        The total number of spikes generated since either construction or
        the last call to :cpp:func:`reset`.

    .. cpp:function:: void set_local_spike_callback(spike_export_function export_callback)

        Register a callback that will periodically be passed a vector with all of
        the spikes generated on the local domain (the local spike vector) since
        the last call.
        Will be called on each MPI rank/domain with a copy of the local spikes.
