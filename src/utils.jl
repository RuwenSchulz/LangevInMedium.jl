module Utils

using Interpolations, Random, Statistics, LinearAlgebra
using Distributions: Normal, Truncated, MixtureModel
using ..Constants

export sample_initial_particles_at_origin_no_position!
export sample_particles_from_FONLL
export append_thermal_pz, append_comoving_pz, append_pz, sample_pz_conditional_juttner, check_momentum_dims

"""
    _cumtrapz(y, x) -> Vector{Float64}

Cumulative trapezoid of `y` over the nodes `x`: `out[1] = 0`, `out[k] = ∫_{x₁}^{x_k} y dx`. The grid
may be non-uniform.
"""
function _cumtrapz(y::AbstractVector, x::AbstractVector)
    n = length(y)
    n == length(x) || error("_cumtrapz: length mismatch $(length(y)) vs $(length(x))")
    out = zeros(Float64, n)
    @inbounds for k in 2:n
        out[k] = out[k-1] + 0.5 * (Float64(y[k]) + Float64(y[k-1])) * (Float64(x[k]) - Float64(x[k-1]))
    end
    return out
end

"Trapezoid quadrature weights on the nodes `x`: `∫f dx ≈ Σ w[i] f[i]`. Non-uniform safe."
function _trapz_weights(x::AbstractVector)
    n = length(x)
    w = zeros(Float64, n)
    n < 2 && return w
    @inbounds for k in 1:n-1
        h = 0.5 * (Float64(x[k+1]) - Float64(x[k]))
        w[k] += h; w[k+1] += h
    end
    return w
end

"""
    _to_cdf!(c)

Normalise a cumulative array into a strictly increasing CDF on [0, 1], or return `nothing` if the
distribution is empty. Ties are broken with `nextfloat`, which is a distinct value at any magnitude.
"""
function _to_cdf!(c::Vector{Float64})
    n = length(c)
    (n >= 2 && isfinite(c[n]) && c[n] > 0) || return nothing
    c[1] = 0.0
    @inbounds for k in 2:n
        c[k] = max(c[k], nextfloat(c[k-1]))
    end
    c ./= c[n]
    c[n] = 1.0
    return c
end

"""
    sample_particles_from_FONLL(r_grid, p_grid, f, N; cartesian_spatial_sampling=false) -> (x, p)

Draw `N` particles from a tabulated initial phase-space density `f[p_index, r_index]` (an `(Nr, Np)`
table is transposed). Returns lab positions `x` `(2, N)` and transverse momenta `p` `(2, N)` with
isotropic azimuth. |p| is drawn from the conditional `P(p | r) ∝ p·f(r, p)` by inverse CDF on the
nearest tabulated `r`.

With `cartesian_spatial_sampling = true` the position is sampled by rejection, uniformly in the disc
`r ≤ r_grid[end]` against `n(r) = ∫p f dp`. This has no grid artefacts at `r → 0`, but the acceptance
is the fraction of the disc the medium fills, a few per cent for a Pb+Pb profile in a 20 fm disc. With
`false` the radius is drawn from `P(r) ∝ r·n(r)` on the grid by inverse CDF. Uses the global RNG
(`Random.seed!`).
"""
function sample_particles_from_FONLL(r_grid, p_grid, f_HQ_init_FONLL, N_samples::Int;
                                     n_cdf_points=500,
                                     cartesian_spatial_sampling::Bool=false)

    # P(r, p) ∝ r·p·f(r, p), with f indexed as f[p_index, r_index]
    Nr = length(r_grid)
    Np = length(p_grid)
    f = f_HQ_init_FONLL
    if !(size(f, 1) == Np && size(f, 2) == Nr)
        if size(f, 1) == Nr && size(f, 2) == Np
            f = permutedims(f)
        else
            error("sample_particles_from_FONLL: f_HQ_init_FONLL has size $(size(f)), expected ($Np, $Nr) (p×r) or ($Nr, $Np) (r×p).")
        end
    end

    # All quadratures are trapezoids on the actual nodes, so the grids may be non-uniform.
    r_nodes = collect(Float64, r_grid)
    p_nodes = collect(Float64, p_grid)
    wp = _trapz_weights(p_nodes)          # ∫dp weights

    # conditional CDFs P(p | r) ∝ p·f(r, p) for each r, used by both sampling modes
    P_p_given_r = @. p_grid .* f  # shape (Np, Nr), unnormalized
    inverse_cdf_p_given_r = Vector{Any}(undef, Nr)
    for i in 1:Nr
        p_pdf = P_p_given_r[:, i]
        cdf_p = _to_cdf!(_cumtrapz(p_pdf, p_nodes))
        if cdf_p === nothing
            inverse_cdf_p_given_r[i] = _ -> 0.0
        else
            inverse_cdf_p_given_r[i] = LinearInterpolation(cdf_p, p_nodes, extrapolation_bc=Flat())
        end
    end

    x_matrix = zeros(2, N_samples)
    p_matrix = zeros(2, N_samples)

    if cartesian_spatial_sampling
        # Cartesian rejection sampling: P(x, y) ∝ n(√(x² + y²))

        rmax = Float64(last(r_grid))

        # n(r) = ∫ p f(r, p) dp on the radial grid
        f_spatial = vec(P_p_given_r' * wp)               # length Nr

        r_grid_vec = r_nodes
        f_spatial_interp = LinearInterpolation(r_grid_vec, f_spatial, extrapolation_bc=0.0)

        # rejection envelope
        f_max = maximum(f_spatial) + eps()

        n_accepted = 0
        n_trials   = 0
        @info "Cartesian rejection sampling: rmax=$(rmax) fm, f_max=$(f_max)"

        while n_accepted < N_samples
            n_trials += 1
            # uniform proposal in [−rmax, rmax]²
            x = rmax * (2*rand() - 1)
            y = rmax * (2*rand() - 1)
            r = sqrt(x^2 + y^2)

            # reject outside the disc or by the density ratio
            if r > rmax
                continue
            end
            if rand() * f_max > f_spatial_interp(r)
                continue
            end

            n_accepted += 1
            x_matrix[:, n_accepted] .= (x, y)

            # p | r from the conditional CDF
            r = clamp(r, first(r_grid), last(r_grid))
            j = searchsortedlast(r_grid_vec, r)
            j = clamp(j, 1, Nr)
            p_mag = inverse_cdf_p_given_r[j](rand())
            φp = 2π * rand()
            p_matrix[:, n_accepted] .= (p_mag * cos(φp), p_mag * sin(φp))
        end

        @info "Rejection sampling done: $(n_accepted) accepted / $(n_trials) trials " *
              "(efficiency = $(round(100*n_accepted/n_trials; digits=1))%)"

    else
        # polar sampling
        P_rp = @. r_grid' .* p_grid .* f  # shape (Np, Nr)

        # marginal P(r): trapezoid over p, then a cumulative trapezoid over r
        P_r = vec(P_rp' * wp)
        cdf_r = _to_cdf!(_cumtrapz(P_r, r_nodes))
        cdf_r === nothing && error("Distribution normalization is zero.")
        inverse_cdf_r = LinearInterpolation(cdf_r, r_nodes, extrapolation_bc=Flat())

        for i in 1:N_samples
            # r, φ
            r = inverse_cdf_r(rand())
            r = clamp(r, first(r_grid), last(r_grid))
            φ = 2π * rand()
            x_matrix[:, i] .= (r * cos(φ), r * sin(φ))

            # p | r, φ_p
            j = searchsortedlast(r_grid, r)
            j = clamp(j, 1, length(r_grid))
            p_mag = inverse_cdf_p_given_r[j](rand())
            φp = 2π * rand()
            p_matrix[:, i] .= (p_mag * cos(φp), p_mag * sin(φp))
        end
    end

    return x_matrix, p_matrix
end

function sample_initial_particles_at_origin_no_position!(initial_condition,
    p0, dimensions, N_particles)

    function sample_bimodal_p_vectors(dimensions, N_particles;
        μ1=1.0, μ2=2.0, σ=0.2,
        weight1=0.5, pmin=0.1, pmax=5.0)

        # bimodal distribution of |p|
        d1 = Truncated(Normal(μ1, σ), pmin, pmax)
        d2 = Truncated(Normal(μ2, σ), pmin, pmax)
        mix = MixtureModel([d1, d2], [weight1, 1 - weight1])
        p_mags = rand(mix, N_particles)

        # random directions
        momenta = zeros(Float64, dimensions, N_particles)
        for i in 1:N_particles
        dir = randn(dimensions)
        dir ./= norm(dir)
        momenta[:, i] .= p_mags[i] * dir
        end

        return momenta
    end

    if initial_condition == "delta"
        rand_dirs = randn(Float64, dimensions, N_particles)
        # unit vectors
        norms = sqrt.(sum(rand_dirs .^ 2, dims=1))
        rand_dirs ./= norms
        momenta = zeros(Float64, dimensions, N_particles)
        momenta .= p0 .* rand_dirs
    elseif initial_condition == "bimodal"
        momenta = sample_bimodal_p_vectors(dimensions, N_particles)

    else
        error("Unknown initial condition: $initial_condition")
    end

    return momenta
end

# --- three momentum components on a two-dimensional transverse plane ---
#
# With `dimensions = 2` alone the particles carry two momentum components and relax to the 2-D
# Jüttner distribution on p dp dφ. The hydrodynamic coefficients (τ_n = D_s z K₃/K₂, κ) are those of
# the 3-D theory. The drag η_D = T/(M D_s) does not depend on the dimension, but the rate of the
# diffusion current is λ₁ η_D with
#     λ₁ = ⟨(M/E) p²⟩/⟨p²⟩  =  K₂/K₃        in 3-D,
#                              5–12 % larger   in 2-D, over z = 3.5–10.
# `momentum_dimensions = 3` adds a longitudinal component to every particle. It is invariant under the
# transverse boost and enters E* (drag, streaming, Cooper–Frye) and the isotropic kicks. Positions stay
# 2-D.
#
# Given a transverse momentum p_T, the thermal conditional at the local temperature is
# f(p_z | p_T) ∝ exp(−√(m_T² + p_z²)/T) with m_T = √(m² + p_T²). It is exact for a Jüttner initial
# state.

"""
    sample_pz_conditional_juttner(mT, T; rng) -> p_z

One draw from f(p_z) ∝ exp(−√(m_T²+p_z²)/T). With p_z = m_T sinh y the density is
cosh(y)·exp(−a cosh y), a = m_T/T. A Gaussian N(0, c/a) is a rejection envelope with acceptance
cosh(y)·exp(−a(cosh y − 1) + a y²/(2c)), which is ≤ 1 for c ≥ a/(a−1): its log-derivative is at most
tanh y − a(1−1/c) y ≤ 0 for y ≥ 0. The acceptance rate is ≈ 1/√c, about 70 % at c = 2.
For a ≤ 1.05, a bath hotter than the mass, a Laplace envelope in p_z is used instead, valid since
√(m_T²+p_z²) ≥ (m_T+|p_z|)/√2.
"""
function sample_pz_conditional_juttner(mT::Float64, T::Float64; rng::AbstractRNG = Random.default_rng())
    (T > 0.0 && mT > 0.0) || return 0.0
    a = mT / T
    if a > 1.05
        c = max(2.0, a / (a - 1.0))
        σ = sqrt(c / a)
        @inbounds for _ in 1:100_000
            y = σ * randn(rng)
            ch = cosh(y)
            acc = ch * exp(-a * (ch - 1.0) + a * y * y / (2.0 * c))
            rand(rng) <= acc && return mT * sinh(y)
        end
        return 0.0
    else
        # Laplace envelope: exp(−√(m_T²+p_z²)/T) ≤ exp(−(m_T+|p_z|)/(√2 T))
        b = sqrt(2.0) * T
        @inbounds for _ in 1:1_000_000
            pz = -b * log(rand(rng)) * (rand(rng) < 0.5 ? -1.0 : 1.0)
            acc = exp(-(sqrt(mT * mT + pz * pz) - (mT + abs(pz)) / sqrt(2.0)) / T)
            rand(rng) <= acc && return pz
        end
        return 0.0
    end
end

"""
    append_thermal_pz(momenta, positions, m, T_of_r; antithetic=false, rng) -> momenta3

Return a (3, N) copy of the (2, N) transverse `momenta` with a third row p_z drawn from the thermal
conditional at the particle's local temperature `T_of_r(r)`, r = |x_⊥|. The momenta must be rest-frame
momenta (the initial lab boost comes later). `antithetic = true` mirrors p_z across the (2i−1, 2i)
pairs the samplers build.
"""
function append_thermal_pz(momenta::AbstractMatrix, positions::AbstractMatrix, m::Real, T_of_r;
                           antithetic::Bool = false, rng::AbstractRNG = Random.default_rng(),
                           # on a 2-D background the temperature depends on (x, y);
                           # `T_of_xy(x, y)` then replaces `T_of_r`
                           T_of_xy = nothing)
    size(momenta, 1) == 2 || error("append_thermal_pz: expected 2 transverse momentum rows, got $(size(momenta, 1))")
    N = size(momenta, 2)
    out = zeros(Float64, 3, N)
    @inbounds out[1:2, :] .= momenta
    @inbounds for i in 1:N
        if antithetic && iseven(i) && i > 1
            out[3, i] = -out[3, i - 1]
            continue
        end
        r2 = 0.0
        for d in 1:size(positions, 1); r2 += Float64(positions[d, i])^2; end
        T  = T_of_xy === nothing ?
                max(Float64(T_of_r(sqrt(r2))), 0.0) :
                max(Float64(T_of_xy(Float64(positions[1, i]),
                                    size(positions, 1) >= 2 ? Float64(positions[2, i]) : 0.0)), 0.0)
        mT = sqrt(Float64(m)^2 + Float64(momenta[1, i])^2 + Float64(momenta[2, i])^2)
        out[3, i] = sample_pz_conditional_juttner(mT, T; rng = rng)
    end
    return out
end

"""
    append_comoving_pz(momenta) -> momenta3

Return a (3, N) copy of the (2, N) transverse `momenta` with a third row of zeros.

This is the production kinematics. A quark created at t = z = 0 that streams freely arrives at τ₀ with

    t = τ₀ cosh y,   z = τ₀ sinh y   ⇒   η_s = artanh(z/t) = y,

so p_z* = m_T sinh(y − η_s) = 0 at any τ₀. The production rapidity spectrum is then carried by η_s, and
dN/dy = ρ(η_s) ⊛ P(K) with the kernel from `track_eta_s` (see `kernel_accumulate_eta_s_cpu!`).
It is also the consistent choice for a non-thermal p_T spectrum. `:thermal` would take the quark to be
equilibrated in the longitudinal direction only.
"""
function append_comoving_pz(momenta::AbstractMatrix)
    size(momenta, 1) == 2 || error("append_comoving_pz: expected 2 transverse momentum rows, got $(size(momenta, 1))")
    out = zeros(Float64, 3, size(momenta, 2))
    @inbounds out[1:2, :] .= momenta
    return out
end

"""
    append_pz(mode, momenta, positions, m, T_of_r; antithetic=false, rng) -> momenta3

The p_z row at t0, selected by `mode`:

  `:thermal`   the thermal conditional at the local T(r, τ₀) (`append_thermal_pz`), the default
  `:comoving`  p_z* = 0 (`append_comoving_pz`), the free-streaming initial condition

On a Pb+Pb background the choice moves the freeze-out p_T spectrum by less than 1 %, the final dN/dy by
2 % and the rapidity kernel by 6 %. The two agree from τ ≈ 1 fm on, because the drag time is ≈ 0.10 fm
at T = 0.58 GeV. `:comoving` is the physical choice. `:thermal` is the default so that earlier outputs
reproduce.
"""
function append_pz(mode::Symbol, momenta::AbstractMatrix, positions::AbstractMatrix, m::Real, T_of_r;
                   antithetic::Bool = false, rng::AbstractRNG = Random.default_rng(),
                   T_of_xy = nothing)
    if mode === :thermal
        return append_thermal_pz(momenta, positions, m, T_of_r; antithetic = antithetic, rng = rng,
                                 T_of_xy = T_of_xy)
    elseif mode === :comoving
        return append_comoving_pz(momenta)
    else
        error("append_pz: pz_init=$(repr(mode)) is not supported (only :thermal and :comoving).")
    end
end

"""
    check_momentum_dims(dimensions, pdim, radial_mode, bjorken_redshift, initial_time)

Allowed combinations: `pdim == dimensions`, or a 2-D transverse plane with 3 momentum components. The
Bjorken redshift dp_z/dτ = −p_z/τ needs the latter and a positive initial time.
"""
function check_momentum_dims(dimensions::Int, pdim::Int, radial_mode::Bool, bjorken_redshift::Bool, initial_time::Real;
                             pz_init::Symbol = :thermal, track_eta_s::Bool = false)
    if pdim != dimensions
        (dimensions == 2 && pdim == 3 && !radial_mode) ||
            error("momentum_dimensions=$pdim with dimensions=$dimensions is not supported: " *
                  "only (dimensions=2, momentum_dimensions=3) differs from the coupled default.")
    end
    if bjorken_redshift
        (dimensions == 2 && pdim == 3) ||
            error("bjorken_redshift requires dimensions=2 and momentum_dimensions=3 (p_z is row 3).")
        initial_time > 0 || error("bjorken_redshift needs initial_time > 0 (Milne τ; dp_z/dτ = −p_z/τ).")
    end
    (pz_init === :thermal || pz_init === :comoving) ||
        error("pz_init=$(repr(pz_init)) is not supported (only :thermal and :comoving).")
    if pz_init === :comoving && pdim < 3
        error("pz_init=:comoving is a statement about the p_z row; it needs momentum_dimensions=3.")
    end
    if track_eta_s
        pdim >= 3 || error("track_eta_s needs momentum_dimensions=3 (η_s is driven by row 3).")
        initial_time > 0 || error("track_eta_s needs initial_time > 0 (dη_s/dτ = (1/τ)(p_z*/E*)).")
    end
    return nothing
end

end # module Utils
