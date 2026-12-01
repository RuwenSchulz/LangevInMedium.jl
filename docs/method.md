# Method

## One step

<p align="center"><img src="figures/step.svg" alt="One time step" width="92%"></p>

Stars mark momenta and energies in the rest frame of the fluid.

```math
p^* \to a\,p^* + \sigma\,\xi, \qquad a = e^{-\eta\,\Delta t}, \qquad \sigma^2 = \frac{\kappa}{2\eta}\,(1-a^2) = T E^*\,(1-a^2)
```

```math
\eta = \frac{m}{E^*}\,\eta_D, \qquad \eta_D = \frac{T^2}{m\,D_sT}, \qquad \kappa = 2mT\,\eta_D, \qquad \frac{dx}{dt} = \frac{p}{E}
```

$`\xi`$ is a standard normal random vector. This is the solution of the Langevin equation for a constant rate
$`\eta`$, so the step is stable for any $`\Delta t`$. The energy $`E^*`$ is taken at the start of the step, which
gives an [error of first order](validation.md#step-size) in $`\Delta t`$. With `relativistic = false` the rate
is $`\eta_D`$, the positions move with $`p/m`$ and the boosts are Galilean. The momentum step is then exact.

## Transport coefficients

$`D_sT`$ is dimensionless and the only input. The drag and the noise follow from it. So do the diffusion coefficient
$`D_s`$ and the relaxation time $`\tau_n`$ of the diffusion current,

```math
\tau_{\mathrm{drag}} = \frac{1}{\eta_D} = \frac{m\,D_sT}{T^2}, \qquad D_s = \frac{D_sT}{T}, \qquad \tau_n = \tau_{\mathrm{drag}}\,\frac{K_3(m/T)}{K_2(m/T)} .
```

In the code these times are `tau_drag(T, m, DsT)` and `tau_n_main3(T, m, DsT)`, in fm. The Langevin step uses
`tau_drag`. Using `tau_n_main3` for the drag would make $`D_s`$ too large by $`K_3/K_2`$. The relaxation-time
collisions use $`\tau_n`$.

$`1/\tau_n`$ is the rate at which a perturbation $`\delta f \propto p\,f_{\mathrm{eq}}`$ starts to decay. This is
not an eigenmode, and at late times the current decays a few per cent more slowly. For $`m/T = 5`$ the slowest
rate is $`0.614\,\eta_D`$, and $`1/\tau_n = 0.640\,\eta_D`$ ([example 01](../examples/01_uniform_bath.jl)).

$`D_sT`$ can depend on the temperature. `DsT_linear` sets $`D_sT = \mathrm{slope}\cdot\max(T, T_{\mathrm{fo}}) + \mathrm{offset}`$.
`DsT_quad` sets $`D_sT \propto T^2`$, for which the drag time does not depend on $`T`$.

## Momenta in three dimensions

`dimensions` is the number of position components and `momentum_dimensions` the number of momentum
components. A run with two momentum components relaxes to the two-dimensional Jüttner distribution, and its
current decays at a different rate. The hydrodynamic coefficients are the three-dimensional ones, so a run in
the transverse plane should use `dimensions = 2` and `momentum_dimensions = 3`.

## Moving fluid

With `proper_time_kicks = true` the drag and the noise act over the proper time of the quark in the fluid,
$`\Delta t\,E^*/E`$. The equilibrium in a moving fluid is then the boosted Jüttner distribution. With the default
`false` the time step of the lab is used, and the equilibrium is $`f_J\,E^*/E`$, which carries a spurious inward
diffusion current in a radially expanding medium.

## Longitudinal expansion

The third momentum row is $`p_z^* = m_T \sinh(y - \eta_s)`$, the longitudinal momentum relative to the Bjorken
flow at the space-time rapidity $`\eta_s`$ of the quark. `bjorken_redshift = true` applies $`dp_z/d\tau = -p_z/\tau`$.

`bjorken_frame = :lab` applies this to the lab momenta and leaves $`p_\perp`$ unchanged, as in free streaming. The
default `:lrf` applies it to the rest-frame momenta. This changes $`p_\perp`$ when the medium also flows
transversely.

`pz_init` fills the row at the start. `:thermal` draws it from the local Jüttner distribution and `:comoving` sets
it to zero, as for a quark produced at $`t = z = 0`$.

`track_eta_s = true` also returns the change $`\Delta\eta_s`$ of each quark. With $`K = \Delta\eta_s + y^*`$ and
$`y^* = \mathrm{artanh}(p_z^*/E^*)`$, the rapidity spectrum for a production profile $`\rho(\eta_s)`$ is the
convolution of $`\rho`$ with the distribution of $`K`$ ([example 04](../examples/04_pz_and_rapidity.jl)).

## Limits

| setting | momenta |
|---|---|
| `DsT` → 0⁺ | Jüttner distribution in the moving fluid |
| `DsT = 0` or `momentum_langevin = false` | $`p = m\gamma v`$ at the position of the quark, without thermal width |
| `collision_mode = :none` | constant, free streaming |

<p align="center"><img src="../examples/figures/03_four_limits.png" alt="The limits on one background" width="92%"></p>

The figure is [example 03](../examples/03_four_limits.jl). `collision_mode = :rta` replaces drag and noise by
relaxation-time collisions. In each step a quark gets a new momentum from the local Jüttner distribution with
probability $`1 - e^{-\Delta t/\tau_n}`$.

## Variable step

With `adaptive_dt = true` the step $`h`$ is built from the background before the run. It is the same for all quarks
and on both backends.

```math
h \le \frac{\epsilon_{\mathrm{drag}}}{\eta_{\mathrm{max}}}, \qquad h \le \epsilon_{\mathrm{bg}}\,\frac{\eta_{\mathrm{max}}}{\mathrm{max}\,|\partial_\tau \eta_D|}, \qquad \mathtt{dt\_min} \le h \le \mathtt{dt\_max}
```

$`\eta_{\mathrm{max}}`$ is the drag rate in the hottest cell. Both tolerances are 0.01 by default. It helps when the
drag rate changes a lot during the run. `adaptive_time_grid` returns the grid for inspection, and `time_grid`
takes a grid of your own.

## Momentum-dependent diffusion

`kappa_law = KappaLaw(gL, gT)` makes the noise depend on the momentum, with different strengths along and across it,

```math
\kappa_X = N(T)\,\frac{2T^3}{D_sT}\,g_X(p^*, T), \qquad X = L, T .
```

The drift is chosen such that the Jüttner distribution stays stationary. With `norm = :green_kubo` (default)
$`N(T)`$ is fixed such that the diffusion coefficient is still $`D_sT/T`$. With `:rest` the drag at rest is fixed
instead, and with `:none` $`N = 1`$.
