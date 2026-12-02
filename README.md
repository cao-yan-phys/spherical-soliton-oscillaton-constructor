# Spherical Soliton & Oscillaton Constructor

Solvers for spherically symmetric Newtonian solitons and relativistic oscillatons of real scalar (Klein-Gordon) and real vector (Proca) fields in Einstein gravity.

<p align="center">
  <img src="figures/proca_g00_m6e-1.gif" width="420" style="border-radius:50%;">
</p>

## Installation

```bash
git clone https://github.com/cao-yan-phys/spherical-soliton-oscillaton-constructor.git
cd spherical-soliton-oscillaton-constructor
python -m pip install -r requirements.txt
```

## Basic Usage

### Oscillaton Profiles

The solvers use polar-areal coordinates. The input `target_mass` specifies the value of $`\mu M_{\mathrm{ADM}}`$ in units $`G=c=\hbar=1`$, where $`\mu`$ is the boson mass and $`M_{\mathrm{ADM}}`$ is the ADM mass of the oscillaton. The returned `mass` estimates the value of $`\mu M_{\mathrm{ADM}}`$ from the numerical profile at large radius. The returned `omega` is $`\omega_{\mathrm{phys}}/\mu`$, where $`\omega_{\mathrm{phys}}`$ is the fundamental oscillation frequency of the oscillaton with respect to the coordinate time.

```python
from oscillaton_builders import (
    construct_kg_oscillaton,
    construct_proca_oscillaton,
)

kg = construct_kg_oscillaton(target_mass=0.2)
proca = construct_proca_oscillaton(target_mass=0.2)

print(kg.mass, kg.omega)
print(proca.mass, proca.omega)

kg_initial_data = kg.initial_data()
proca_initial_data = proca.initial_data()
```

The radial grid `x` is the dimensionless areal radius. Use `evaluate(theta)` to obtain the fields and metric at a given phase, or `initial_data()` for the radial profiles at zero phase.

### Schrödinger–Poisson (SP) Ground States

```python
from kg_oscillaton import solve_kg_sp_ground_state
from proca_oscillaton import solve_proca_sp_ground_state

kg_sp = solve_kg_sp_ground_state()
proca_sp = solve_proca_sp_ground_state()
```

### KG Outgoing Radiation

This solver uses quasi-isotropic coordinates. The returned `mass_loss_rate` is the signed rate associated with the third harmonic mode of the KG outgoing radiation field.

```python
from kg_oscillaton import solve_kg_outgoing_radiation

radiation = solve_kg_outgoing_radiation()
print(radiation.omega, radiation.mass, radiation.c3_outgoing)
print(radiation.mass_loss_rate)
```

## Examples

### Oscillatons and solitons

<p align="center"><img src="figures/kg_proca_radial_nr_same_mass_m2e-3.png" width="900"></p>


<p align="center"><img src="figures/kg_proca_radial_nr_same_mass_m2e-1.png" width="900"></p>


<p align="center"><img src="figures/kg_proca_radial_nr_same_mass_m6e-1.png" width="900"></p>

It is interesting to compare the metric of the constructed oscillaton in the weak field regime with perturbative estimates based on linear perturbation theory and the Newtonian soliton profile. The following figure compares the metric potentials in Poisson-like gauge. In the weak-field regime,  $`ds^2\approx-(1+2\Psi)dt^2+(1-2\Phi)\delta_{ij}dx^i dx^j`$, with $`\Phi\approx\Phi_0+\Phi_2 \cos(2\omega_{\mathrm{phys}} t+\Upsilon)`$ and $`\omega_{\mathrm{phys}}\approx\mu`$. The stationary component $`\Phi_0\approx \Psi_0`$ is well approximated by the Newtonian potential in the SP theory. The local approximation to $`\Phi_2`$ of  [Khmelnitsky and Rubakov](https://arxiv.org/abs/1309.5888) is also good. In the plane-wave approximation of [Aoki and Soda](https://arxiv.org/abs/1608.05933), $`\Psi_2=-\Phi_2`$, which needs to be improved to give a better estimation of $`\Psi_2`$.

<p align="center"><img src="figures/kg_poisson_potentials_vs_local_m1e-1.png" width="900"></p>

### Radiation Loss

The constructed oscillaton is not an exact solution of the coupled Einstein and matter field equations, but the outgoing matter flux computed from it provides an adiabatic estimate of the mass-loss rate. The matter harmonic with index $`j`$ can propagate in the wave zone for $`j\omega_{\mathrm{phys}}\gt \mu`$. In the examples below, the third ($`j=3`$) harmonic mode gives the leading contribution to mass loss. Note that there is no gravitational radiation because of spherical symmetry, although Birkhoff’s theorem does not apply in the wave zone because the matter field extends into it.

<p align="center"><img src="figures/kg_outgoing_radiation_benchmark_omega086.png" width="500"></p>

The horizontal dotted lines mark the standing-wave amplitude reported by [Grandclément, Fodor, and Forgács](https://arxiv.org/abs/1107.2791).

<p align="center"><img src="figures/proca_outgoing_radiation_m1.png" width="500"></p>
