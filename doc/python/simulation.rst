.. _pysimulation:

Simulations
===========

From recipe to simulation
-------------------------

To build a simulation, the following concepts are needed:

* a :py:class:`~arbor.recipe` that describes the cells and connections in the model;
* a :py:class:`~arbor.context` used to execute the simulation.

The workflow to build a simulation is to first generate a
:py:class:`~arbor.domain_decomposition` based on the :py:class:`~arbor.recipe` and
:py:class:`~arbor.context` describing the distribution of the model over the
local and distributed hardware resources (see :ref:`pydomdec`). Then, the
simulation is built using this :py:class:`~arbor.domain_decomposition`.

.. container:: example-code

    .. code-block:: python

        import arbor as A

        # Get a communication context (with 4 threads, no GPU)
        context = A.context(threads=4, gpu_id=None)

        # Initialise a recipe of user-defined type my_recipe with 100 cells.
        n_cells = 100
        recipe = my_recipe(n_cells)

        # Get a description of the partition of the model over the cores.
        decomp = A.partition_load_balance(recipe, context)

        # Instantiate the simulation.
        sim = A.simulation(recipe, decomp, context)

        # Run the simulation for 2000 ms with a time step of 0.025 ms
        tSim = 2000 * U.ms
        dt = 0.025 * U.ms
        sim.run(tSim, dt)

.. currentmodule:: arbor

.. class:: simulation

    The executable form of a model.
    A simulation is constructed from a recipe, and then used to update and monitor the model state.

    Simulations take the following inputs:

    The **constructor** takes

    * a :py:class:`~arbor.recipe` that describes the model;
    * a :py:class:`~arbor.domain_decomposition` that describes how the cells in the model are assigned to hardware resources;
    * a :py:class:`~arbor.context` which is used to execute the simulation.
    * a non-negative :py:class:`int` in order to seed the pseudo random number generator (optional)

    Simulations provide an interface for executing and interacting with the model:

    * Specify what data (spikes, probe results) to record.
    * **Advance the model state** by running the simulation up to some time point.
    * Retrieve recorded data.
    * Reset simulator state back to initial conditions.

    **Constructor:**

    .. function:: simulation(recipe, domain_decomposition, context, seed)

        Initialize the model described by a :py:class:`~arbor.recipe`, with cells and network
        distributed according to :py:class:`~arbor.domain_decomposition`, computational resources
        described by :py:class:`~arbor.context` and with a seed value for generating reproducible
        random numbers (optional, default value: `0`). Spikes are exchanged between ranks as
        set by the ``spike_exchange`` of the :py:class:`~arbor.context`.

        When constructed with a single argument, a :py:class:`~arbor.recipe`, a local context is
        automatically created with :py:func:`~arbor.env.default_allocation()`.

    **Updating Model State:**

    .. function:: update_connections(recipe)

        Rebuild the connection table as described by
        :py:func:`~arbor.recipe.connections_on` The recipe must differ **only**
        in the return value of its :py:func:`~arbor.recipe.connections_on` when compared to
        the original recipe used to construct the simulation object.

    .. function:: add_connections(connections)

        Add connections without rebuilding the connection table, e.g. to model
        structural plasticity. ``connections`` is a list of
        ``(target gid, connection)`` or ``(target gid, raw_connection)`` tuples;
        targets must be local to the calling rank. If any entry is invalid, an
        exception is raised and no connection is added. Call
        :py:func:`commit_connections` on all ranks before the next :py:func:`run`.

    .. function:: remove_connections(connections)

        Remove one connection per ``(target gid, connection)`` tuple with equal
        source and target cells, weight, and delay. If a label refers to several
        items, e.g. synapses connected ``round_robin``, a connection on any of
        them matches, and the selection policy plays no role; which of several
        matching connections is removed is unspecified. To remove a particular
        one, give its items labels of their own. If an entry has no match left,
        an exception is raised and no connection is removed. Call
        :py:func:`commit_connections` on all ranks before the next :py:func:`run`.

    .. function:: modify_connections(connections)

        Set the weight and delay of existing connections, e.g. to model
        synaptic plasticity. ``connections`` is a list of
        ``(target gid, connection, weight, delay)`` tuples, or the same with a
        ``raw_connection``; the connection is matched as by
        :py:func:`remove_connections`, against the network as it was before the
        call, and gets the new ``weight`` and ``delay``. Pass the old value to
        keep one of them. If an entry has no match left, an exception is raised
        and nothing is changed.

        New weights take effect at once. If a delay changes, call
        :py:func:`commit_connections` on all ranks before the next
        :py:func:`run`, as the minimum network delay may change. Events already
        created from earlier spikes keep their weight and delay.

        .. code-block:: python

            old = A.connection((0, "src"), "tgt", 0.5, 2 * U.ms)
            # Double the weight, keep the delay.
            sim.modify_connections([(1, old, 1.0, 2 * U.ms)])

    .. function:: commit_connections()

        Collective. Apply added, removed, and modified connections to the spike
        exchange and update the minimum network delay.
        :py:func:`update_connections` discards all such changes.

    .. function:: spike_exchange_levels()

        The levels of the neighbourhood spike exchange on this rank as a list of
        :py:class:`spike_exchange_level`, neighbourhoods first, far ranks last. Empty for the
        default exchange.

    .. function:: max_epoch_length()

        The maximum epoch length [ms], half the minimum delay of the network. This is a
        collective operation: all ranks must call it.

    .. function:: reset()

        Reset the state of the simulation to its initial state.
        Clears recorded spikes and sample data.

    .. function:: clear_samplers()

        Clears recorded spikes and sample data.

    .. function:: run(tfinal, dt)

        Run the simulation from the current simulation time to ``tfinal``,
        with maximum time step size ``dt``.

        :param tfinal: The final simulation time [ms].

        :param dt: The time step size [ms].

    **Recording spike data:**

    .. function:: record(policy)

        Disable or enable the recorder of rank-local or global spikes, as
        determined by the ``policy``.

        :param policy: Recording policy of type :py:class:`~arbor.spike_recording`.

    .. function:: spikes()

        Return a NumPy structured array of spikes recorded during the course of a simulation.
        This array has the following NumpPy ``dtype``:

        .. code-block:: python

           [('source', [('gid', '<u4'), ('index', '<u4')]), ('time', '<f8')]

        and can be iterated over as

        .. code-block:: python

            for (gid, index), time in sim.spikes():
                pass

        The fields ``gid`` and ``index`` identify the spike's source by the cell
        global index ``gid`` and by the source index on that cell ``index``, eg
        the ``n``th spike detector on a cable cell, and ``time`` is simply the
        spike time.

        The spikes are sorted in ascending order of spike time, and spikes with
        the same time are sorted according to source gid then index.

    **Sampling probes:**

    .. function:: sample(probeset_id, schedule)

        Set up a sampling schedule for the probes associated with the supplied
        probeset_id of type :py:class:`~arbor.cell_member`. The schedule is any
        schedule object, as might be used with an event generator — see
        :ref:`pyrecipe` for details.

        The method returns a :term:`handle` which can be used in turn to
        retrieve the sampled data from the simulator or to remove the
        corresponding sampling process.

    .. function:: probe_metadata(probeset_id)

        Retrieve probe metadata for the probes associated with the given probeset_id of type :py:class:`cell_member`.
        The result will be a list, with one entry per probe; the specifics of each metadata entry will depend upon
        the kind of probe in question.

    .. function:: remove_sampler(handle)

        Disable the sampling process referenced by the argument :term:`handle` and remove any associated recorded data.

    .. function:: remove_all_samplers()

        Disable all sampling processes and remove any associated recorded data.

    .. function:: samples(handle)

        Retrieve a list of sample data associated with the given :term:`handle`.
        There will be one entry in the list per probe associated with the :term:`probeset id` used when the sampling was set up. 
        Each entry is a pair ``(samples, meta)`` where ``meta`` is the probe metadata as would be returned by
        ``probe_metadata(probeset_id)``, and ``samples`` contains the recorded values.
        
        For example, if a probe was placed on a locset describing three positions, ``samples(handle)`` will
        return a list of length `3`. In each element, each corresponding to a location in the locset,
        you'll find a tuple containing ``metadata`` and ``data``, where ``metadata`` will be a string describing the location,
        and ``data`` will (usually) be a ``numpy.ndarray``.

        An empty list will be returned if no output was recorded for the cell. For simulations
        that are distributed using MPI, handles associated with non-local cells will return an
        empty list.
        It is the responsibility of the caller to gather results over the ranks.

        The format of the recorded values (``data``) will depend upon the specifics of the probe, though generally it will
        be a NumPy array, with the first column corresponding to sample time and subsequent columns holding
        the value or values that were sampled from that probe at that time.

    .. function:: progress_banner()

        Print a progress bar during simulation, with elapsed milliseconds and percentage of simulation completed.

**Types:**

.. class:: spike_recording

    Enumeration for spike recording policy.

    .. attribute:: off

        Disable spike recording.

    .. attribute:: local

        Record all generated spikes from cells on this MPI rank.

.. class:: neighborhood_spike_exchange

    How to exchange spikes between ranks: by default after every epoch, or delay-aware with
    MPI neighbourhood collectives, which is often much cheaper for spatially structured
    networks. See :ref:`modelspikeexchange` for how it works. It is set for all simulations on
    a :py:class:`context` with its ``spike_exchange`` argument. All ranks must choose the same
    kind of exchange.

    .. function:: neighborhood_spike_exchange(neighborhoods)

        The ranks this rank receives spikes from, as a list of neighbourhoods, each a list of
        ranks, innermost first. The neighbourhoods must be disjoint: no rank may be listed more
        than once. The calling rank is ignored. All ranks must pass the same number of
        neighbourhoods.

    .. staticmethod:: off()

        The default exchange after every epoch.

    .. staticmethod:: automatic()

        Let arbor choose the levels from the connection delays.

    .. attribute:: neighborhoods

        The given neighbourhoods; empty if off or automatic.

    .. attribute:: is_off

    .. attribute:: is_automatic

    .. container:: example-code

        .. code-block:: python

            import arbor as A

            A.mpi_init()
            comm = A.mpi_comm()
            default = A.context(mpi=comm)
            n, r = default.ranks, default.rank
            # Receive from the neighbouring ranks on a ring, then from the next but one.
            exchange = A.neighborhood_spike_exchange(
                [[(r - 1) % n, (r + 1) % n], [(r - 2) % n, (r + 2) % n]]
            )
            ctx = A.context(mpi=comm, spike_exchange=exchange)
            sim = A.simulation(recipe, ctx)

            # Or let arbor choose the levels from the connection delays.
            ctx = A.context(mpi=comm, spike_exchange=A.neighborhood_spike_exchange.automatic())

    The levels in use on a rank are returned by :py:func:`simulation.spike_exchange_levels`.
    A complete example with several levels, which prints them, is
    ``python/example/neighborhood_spike_exchange.py``.

.. class:: spike_exchange_level

    A level of the neighbourhood spike exchange, as seen by the calling rank.

    .. attribute:: ranks

        The ranks this rank receives spikes from in this level, in ascending order.

    .. attribute:: period

        The level is exchanged every ``period`` epochs of :py:func:`simulation.max_epoch_length`;
        0 if no connections use it.

    .. attribute:: min_delay

        The minimum delay [ms] of the connections in this level over all ranks, from which the
        period follows; infinity if there are none.

    .. attribute:: far

        Whether this is the far level, exchanged globally instead of within a neighbourhood;
        only the last level is.

Recording spikes
----------------

Spikes are generated by various sources, including detectors and spike source
cells, but by default, spikes are not recorded. Recording is enabled with the
:py:func:`simulation.record` method, which takes a single argument instructing
the simulation object to record no spikes, all locally generated spikes, or all
spikes generated by any MPI rank.

Spikes recorded during a simulation are returned as a NumPy structured datatype with two fields,
``source`` and ``time``. The ``source`` field itself is a structured datatype with two fields,
``gid`` and ``index``, identifying the threshold detector that generated the spike.

.. Note::

    The spikes returned by :py:func:`simulation.record` are sorted in ascending order of spike time.
    Spikes that have the same spike time are sorted in ascending order of gid and local index of the
    spike source.

.. container:: example-code

    .. code-block:: python

        import arbor as A

        # Instantiate the simulation.
        sim = A.simulation(recipe, decomp, context)

        # Direct the simulation to record spikes, which will record all spikes #
        on each individual MPI rank in distributed simulation.
        sim.record(A.spike_recording.local)

        # Run the simulation for 2000 ms with a time step of 0.025 ms
        tSim = 2 * U.s
        dt = 0.025 * U.ms
        sim.run(tSim, dt)

        # Print the spikes: time and source 
        for s in sim.spikes():
            print(s)

>>> ((0,0), 2.15168)
>>> ((1,0), 14.5235)
>>> ((2,0), 26.9051)
>>> ((3,0), 39.4083)
>>> ((4,0), 51.9081)
>>> ((5,0), 64.2902)
>>> ((6,0), 76.7706)
>>> ((7,0), 89.1529)
>>> ((8,0), 101.641)
>>> ((9,0), 114.125)

Recording samples
-----------------

Procedure
*********

There are three parts to the process of recording cell data over a simulation.

1. Describing what to measure.

   The recipe object must provide a method :py:func:`recipe.probes` that returns a list of
   probeset addresses for the cell with a given ``gid``. The kth element of the list corresponds
   to the :term:`probeset id` ``(gid, k)``.

   Each probeset address is an opaque object describing what to measure and where, and each cell kind
   will have its own set of functions for generating valid address specifications. Possible cable
   cell probes are described in the cable cell documentation: :ref:`pycablecell-probesample`.

2. Instructing the simulator to record data.

   Recording is set up with the method :py:func:`simulation.sample`
   as described above. It returns a :term:`handle` that is used to retrieve the recorded data after
   simulation.

3. Retrieve recorded data.

   The method :py:func:`simulation.samples` takes a :term:`handle` and returns the recorded data as a list,
   with one entry for each probe associated with the :term:`probeset id` that was used in step 2 above. Each
   entry will be a tuple ``(data, meta)`` where ``meta`` is the metadata associated with the
   probe, and ``data`` contains all the data sampled on that probe over the course of the
   simulation.

   The contents of ``data`` will depend upon the specifics of the probe, but note:

   i. The object type and structure of ``data`` are fully determined by the metadata.

   ii. All currently implemented probes return data that is a NumPy array, with one
       row per sample, the first column being sample time, and the remaining columns containing
       the corresponding data.

Example
*******

.. code-block:: python

    import arbor as A
    from arbor import units as U

    # [... define recipe, decomposition, context ... ]
    # Initialize simulation:

    sim = A.simulation(recipe, decomp, context)

    # Sample probeset id (0, 0) (first probeset id on cell 0) every 0.1 ms

    handle = sim.sample((0, 0), A.regular_schedule(0.1*U.ms))

    # Run simulation and retrieve sample data from the first probe associated with the handle.

    sim.run(tfinal=3 * U.ms, dt=0.1 * U.ms)
    data, meta = sim.samples(handle)[0]
    print(data)

>>> [[  0.         -50.        ]
>>>  [  0.1        -55.14412111]
>>>  [  0.2        -59.17057625]
>>>  [  0.3        -62.58417912]
>>>  [  0.4        -65.47040168]
>>>  [  0.5        -67.80222861]
>>>  [  0.6        -15.18191623]
>>>  [  0.7         27.21110919]
>>>  [  0.8         48.74665099]
>>>  [  0.9         48.3515727 ]
>>>  [  1.          41.08435987]
>>>  [  1.1         33.53571111]
>>>  [  1.2         26.55165892]
>>>  [  1.3         20.16421752]
>>>  [  1.4         14.37227532]
>>>  [  1.5          9.16209063]
>>>  [  1.6          4.50159342]
>>>  [  1.7          0.34809083]
>>>  [  1.8         -3.3436289 ]
>>>  [  1.9         -6.61665687]
>>>  [  2.          -9.51020525]
>>>  [  2.1        -12.05947812]
>>>  [  2.2        -14.29623969]
>>>  [  2.3        -16.24953688]
>>>  [  2.4        -17.94631322]
>>>  [  2.5        -19.41182385]
>>>  [  2.6        -52.19519009]
>>>  [  2.7        -62.53349949]
>>>  [  2.8        -69.22068995]
>>>  [  2.9        -73.41691825]]
