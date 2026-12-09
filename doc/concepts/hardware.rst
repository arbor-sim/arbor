.. _modelhardware:

Hardware context
================

An Arbor simulation requires a :ref:`modelrecipe`, a (hardware) context, and a
:ref:`modeldomdec`. The Recipe contains the neuroscientific model, the hardware
context describes the computational resources you are going to execute the
simulation on, and the domain decomposition describes how Arbor will use the
hardware. Since the context and domain decomposition may seem closely related at
first, it might be instructive to see how recipes are used by Arbor:

.. raw:: html
   :file: domdec-diag-1.html

*Local resources* are locally available computational resources, specifically
 the number of hardware threads and the number of GPUs.

An *allocation* enumerates the computational resources to be used for a
simulation, typically a subset of the resources available on a physical hardware
node. It also contains flags to enable thread and process `affinity
<https://en.wikipedia.org/wiki/Processor_affinity>`_. When asked to set affinity,
Arbor will try to maximize the use of the available resources, i.e., it will
spread out processes and threads such that each gets a maximal share of compute
units and cache. Existing affinity settings will be honoured, so setting it for processes while an external mechanism (e.g., SLURM or OpenMPI) does the same is
ill-advised. Threads can not be managed externally, thus requesting thread
binding is generally safe and may yield significant performance improvements for
CPU-only simulations and/or the model build phase. Affinity requires `hwloc
<https://www.open-mpi.org/projects/hwloc/>`_ to be found during build time.

New users can find using contexts a little verbose. The design is very
deliberate, to allow fine-grained control over which computational resources an
Arbor simulation should use. As a result, Arbor is much easier to integrate into
workflows that run multiple applications or libraries on the same node, because
Arbor has a direct API for using on-node resources (threads and GPU) and
distributed resources (MPI) that have been partitioned between
applications/libraries.

.. _modelcontext:

Execution context
-----------------

An *execution context* contains the local thread pool, and optionally the GPU
state and MPI communicator, if available. Users of the library configure
contexts, which are passed to Arbor methods and types.

Tuning a simulation
-------------------

Start with the automatic :ref:`load balancer <modeldomdec>`. Compare the default
decomposition with different cell group sizes to evaluate local CPU or GPU
performance and balance work between MPI ranks. The :ref:`Python load balancing
API <pydomdec>` accepts partition hints for each cell kind. Smaller groups give
the CPU thread pool more work to distribute, while larger groups can be more
efficient on a GPU. Use the same model and simulation time for each measurement.

For a source build, ``ARB_VECTORIZE`` enables explicit SIMD code in generated
mechanisms. Select an ``ARB_ARCH`` supported by the CPUs that will run the
simulation. When a job launcher already binds processes, leave Arbor's process
binding disabled. Thread binding can still be evaluated independently if Arbor
was built with hwloc support.

API
---

* :ref:`Python <pyhardware>`
* :ref:`C++ <cpphardware>`
