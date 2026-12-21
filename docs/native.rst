Native execution
================

The standard installation includes the Rust extension and its Python interfaces.
Rust code lives in ``mentpy/_native``; users continue to build patterns with
``MBQCircuit`` and execute them with ``PatternSimulator``. JAX remains available
for existing code and arbitrary JAX objectives, but the default simulator's
``expectation_and_grad`` does not require tracing a JAX computation.

Implemented paths
-----------------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Workload
     - Execution
     - Limits
   * - Flow
     - Causal traversal, generalized flow, algebraic Pauli flow, and packed GF(2)
       solves in Rust. Generalized flow reuses elimination within each layer.
     - Graph labels and public objects are assembled in Python.
   * - Tensor simulation and gradients
     - Rust contraction planning, complex GEMM, normalization, observable action,
       and iterative reverse-mode differentiation.
     - Postselected branches; cost depends on the contraction intermediates and
       output size. Zero-probability branches raise.
   * - Sampled trajectories
     - Rust lazy graph preparation, measurements, corrections, output sampling,
       and batched shots.
     - Adaptive Python expressions are resolved between native quantum steps.
       Trajectories currently run on CPU.
   * - Pauli expectations and gradients
     - Packed PPVM words and Clifford operations, sparse Rust propagation, and
       coefficient adjoints. Linux wheels can load cuPauliProp at runtime.
     - Causal-flow X/Y/XY patterns, at most 1024 logical wires on CPU. Exact
       propagation raises on term/tape/memory limits; it never silently truncates.
   * - Lie closure and local-Clifford equivalence
     - Packed symplectic commutators, deduplication, GF(2) reduction, and
       certificate search in Rust.
     - Lie bases can grow exponentially. LC correspondence follows node labels,
       without searching over permutations; disconnected components are solved
       independently.

Backend choice
--------------

``backend="rust"`` is the default. It contracts the fixed zero-outcome branch
when ``force0=True`` and samples corrected measurement trajectories when
``force0=False``. Controlled angles use the recorded outcomes. Output order
follows the circuit's quantum output nodes. A fixed explicit seed repeats a
call, while a constructor seed initializes an advancing random stream.

``backend="pauli"`` is useful when an observable stays sparse under backward
propagation. It offers exact or finite-shot expectations and native analytic
gradients for the fixed branch. For full states, probabilities, and joint output
shots it delegates to the Rust state simulator; those methods do not inherit
sparse-observable scaling. Generalized/Pauli-flow *solving* is native, but
lowering those broader patterns to Pauli propagation remains future work.

NumPy remains an independent reference and compatibility backend. JAX remains
useful when composing existing JAX calculations. Rust gradients differentiate
MentPy's supported expectation queries; they do not automatically differentiate
arbitrary Python functions. An optimization loop can combine returned gradients
using the chain rule.

GPU availability
----------------

Linux x86-64 and ARM64 installs include the cuPauliProp 0.5 and CUDA 13 runtime
packages. ``backend="pauli", device="cuda:0"`` loads them only when requested.
A CUDA 13-compatible NVIDIA driver is required, but a toolkit is not needed.
Small sparse problems can be faster on CPU because GPU setup and transfers cost
more than the arithmetic.

For the Rust tensor simulator, choose a device when you create the simulator.

.. code-block:: python

   sim = mp.PatternSimulator(pattern, device="metal:0")
   value, gradient = sim.expectation_and_grad(angles, "Z")
   print(sim.gpu_products)

* ``cpu`` is the default and uses double precision.
* ``metal:0`` on macOS and ``vulkan:0`` on Linux use the first available
  hardware adapter. The standard wheels include both the Rust code and the
  shader for the corresponding platform. These experimental modes use
  single-precision complex products on the GPU during contraction and
  backpropagation. Small products, normalization and observable evaluation
  stay on the CPU in double precision. For branches with very low probability,
  check the result in double precision.
* ``cuda:0`` uses Candle in double precision and requires the CUDA
  :doc:`source build <getting-started>`.

Each simulator selects one device. On a machine with multiple GPUs, use
different indices for independent simulations. A single contraction is not
split across devices. Sampled trajectories (``force0=False``) run on CPU.

``sim.gpu_products`` counts Metal or Vulkan products since the network was
built. It can stay at zero on a long wire because each product is small.
For these cases CPU execution usually avoids unnecessary transfer costs.

Validation and benchmarks
-------------------------

Tests compare tiny patterns with dense simulation and direct circuit results,
check normalized gradients against finite differences, cover all measurement
planes, and exercise impossible branches, adaptive outcomes, output ordering,
and repeated shots. Pauli derivative tests retain paths whose coefficient is
zero at Clifford angles. LC tests enumerate every pair of four-vertex graphs
and verify returned symplectic certificates.

The native wheels are built and smoke-tested on Linux x86-64/ARM64, Windows
x86-64, and macOS Intel/ARM. To run the tensor checks on hardware, set
``MENTPY_TEST_DEVICE`` to ``metal:0``, ``vulkan:0``, or ``cuda:0`` and run
``python -m pytest tests/simulators/test_rust_simulator.py``. The tests
compare states, expectation values and gradients with independent references.
For cuPauliProp tests use ``MENTPY_TEST_CUPAULI=cuda:0``.

The :ref:`benchmarks` in ``tests/benchmarks`` measure performance on your
hardware. The fastest backend depends on the graph and the observable.
For example, wider Pauli expansions can favor the GPU while tensor contraction
can outperform either Pauli engine when the expansion becomes dense.

Resource states and further work
--------------------------------

The tensor simulator starts with a qubit graph state. You can supply a joint
state for the input qubits. The other qubits start in :math:`|+\rangle`,
and each edge applies a controlled-Z gate. Tensor contraction describes how
MentPy simulates this preparation.

A spin-1 AKLT wire needs three local basis states at each site and a rule for
updating the remaining state after a measurement. Supporting those operations
on a user-supplied matrix product state is planned.
