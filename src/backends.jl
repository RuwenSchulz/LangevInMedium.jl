module Backends

export GPUBackend, CPUBackend

"""
    AbstractBackend

Supertype of the backend singletons that select the implementation of `simulate_ensemble_bulk`.
"""
abstract type AbstractBackend end

"""
    CPUBackend <: AbstractBackend

Run on the CPU, with single-threaded loops over the particles. All draws go through the task-local
default RNG, so a run is reproducible under `Random.seed!`.
"""
struct CPUBackend <: AbstractBackend end

"""
    GPUBackend <: AbstractBackend

Run on a CUDA device. The methods exist only after `using CUDA` (attached by a Requires.jl hook). The
device has its own RNG, which `Random.seed!` does not seed, so a GPU run agrees with a CPU run in the
ensemble and not particle by particle. Beyond the CPU path it offers freeze-out capture
(`freezeout_capture`) and the drift-midpoint momentum step (`integrator_mode = 1`).
"""
struct GPUBackend <: AbstractBackend end

end # module Backends
