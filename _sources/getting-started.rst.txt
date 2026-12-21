Installation
============

MentPy requires Python 3.10 or above. Install it into your environment with:

.. code-block:: bash

   uv pip install mentpy

In a uv project, use ``uv add mentpy``. With pip, use
``python -m pip install --pre mentpy`` while releases are in alpha.

The standard install includes native flow algorithms, Rust tensor-network
simulation, Pauli propagation, reverse-mode autodiff, algebra utilities,
OpenQASM/ZX compilation, and the existing
JAX interface. No ``[jax]`` or ``[compiler]`` extra is needed.

Linux x86-64 and ARM64 installations also include the cuPauliProp and CUDA 13
runtime libraries. ``backend="pauli", device="cuda:0"`` uses them through
Rust when an NVIDIA GPU and compatible driver are available. CPU use does not
load CUDA. GPU Pauli propagation needs no CUDA toolkit or source build.

Intel macOS installations use Numba 0.62, the last release providing binaries
for that platform. Its Python support ends at 3.13. Other platforms use the
current compatible dependency versions.

Integrations
------------

Install external toolkits when using their integration examples:

.. code-block:: bash

   uv pip install "mentpy[chem]"       # OpenFermion/PySCF molecular integrals
   uv pip install "mentpy[synthesis]"  # pygridsynth Clifford+T synthesis
   uv pip install "mentpy[interop]"    # Cirq, Qiskit, and OpenFermion helpers
   uv pip install "mentpy[cudaq]"      # CUDA-Q export and execution helpers

Native builds
-------------

Platform wheels contain the compiled Rust extension; using a wheel does not
require a Rust compiler. Building from source requires a Rust toolchain and a
C/C++ compiler. The native extension is required, so a failed build reports an
error instead of silently omitting native features.

.. code-block:: bash

   git clone https://github.com/mentpy/mentpy
   cd mentpy
   uv pip install -e '.[dev,chem]'

Native code lives in ``mentpy/_native``. Flow discovery uses packed GF(2)
operations and reuses one elimination for each generalized-flow layer. Tensor
contraction uses an iterative reverse-mode tape on CPU, with GEMM kernels for
larger products. The Python flow algorithms remain as independent references
for validation.

The standard wheels support mixed-precision tensor products on Apple Metal
and Linux Vulkan devices. See :doc:`native` for device selection and precision.

CUDA tensor contraction is available in source builds made with the Cargo
``cuda`` feature and a compatible CUDA toolkit. It uses Candle for tensor
operations and differentiation. The standard wheels omit this CUDA build.
For a source build, add ``features = ["cuda"]`` to the existing
``[[tool.setuptools-rust.ext-modules]]`` table in ``pyproject.toml`` before
installing. The CUDA toolkit must be on the compiler and library search paths.
Select a GPU explicitly with ``backend="rust", device="cuda:0"``; requesting
CUDA without this feature raises an error. Driver and toolkit availability are
separate from the standard Python dependencies.

Development checks
------------------

.. code-block:: bash

   python -m black --check .
   python -m pytest -q
   python -m sphinx -b html docs docs/_build/html
   cd mentpy/_native
   cargo fmt --check
   cargo clippy --locked -- -D warnings
   cargo test --locked --lib

Group tests by the package they cover. For example, run
``python -m pytest tests/simulators`` from the repository root to check the
simulation backends.

.. _benchmarks:

Benchmarks
----------

The scripts in ``tests/benchmarks`` measure performance separately from the
pytest suite. Run them from the repository root after an editable install.
Compare results on the same machine with the same inputs.

.. list-table::
   :header-rows: 1

   * - Command
     - What it measures
   * - ``python -m tests.benchmarks.flow``
     - Generalized and Pauli flow in Python and Rust
   * - ``python -m tests.benchmarks.native --jax``
     - Rust and JAX tensor gradients, including first and repeated calls
   * - ``python -m tests.benchmarks.simulators``
     - Autodiff and parameter shift, plus GF(2) right inverses
   * - ``python -m tests.benchmarks.trajectories``
     - One trajectory and a batch of 1,024 shots in NumPy and Rust
   * - ``python -m tests.benchmarks.pauli``
     - Pauli and tensor gradients, plus stabilizers on wide graphs
   * - ``python -m tests.benchmarks.cupauli``
     - Pauli expectations and gradients on CPU and NVIDIA GPU
   * - ``python -m tests.benchmarks.algebra``
     - Lie closure and local Clifford equivalence

Native dependency notices
-------------------------

Wheels and source archives include ``THIRD_PARTY_NOTICES`` for locked Cargo
dependencies, ``NOTICE`` for PPVM attribution, and ``LICENSE-RUST.html`` for
Rust's standard library. The files live in ``licenses/``. After changing Cargo
dependencies, regenerate the notices from the repository root.

.. code-block:: bash

   cargo install cargo-about --version 0.9.3 --locked --features cli
   cargo about generate --manifest-path mentpy/_native/Cargo.toml --locked --all-features --fail \
       --config mentpy/_native/about.toml mentpy/_native/about.hbs \
       -o licenses/THIRD_PARTY_NOTICES

``LICENSE-RUST.html`` contains Rust 1.99.1's distributed
``share/doc/rustc/COPYRIGHT-library.html``, with its MIT, compiler-builtins, and
libunwind license texts appended. Update it when changing the release toolchain. NVIDIA libraries remain separately installed distributions with
their own license terms; their binaries are not copied into MentPy wheels.
