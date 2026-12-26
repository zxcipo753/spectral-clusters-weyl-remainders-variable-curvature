# Spectral clusters and Weyl remainders in Riemannian billiards of variable curvature

**Peiwei Wu and Qian Peng**  
December 27, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Companion computations](verify.py)

For either Dirichlet or Neumann boundary conditions, $N_B(\lambda)$ counts the eigenvalues of $-\Delta_g$ at most $\lambda$, with multiplicity. Thus $N_B(v)-N_B(u)$ counts the eigenvalues in $(u,v]$.

## Results

**Theorem B** gives a lower bound on a single strictly convex nontrapping ball in each dimension $d\ge2$. The ambient metric is real analytic with nonconstant negative sectional curvature as close to $-1$ as prescribed. The wall is smooth and nonanalytic where it leaves the two end patches. For a fixed regular transverse action box, let $\mathcal P$ denote its region of interior unit states, with all phases and momentum signs. If the primitive length is $L$, set $R_j=2\pi(j+d(d-1)/4)/L$. For a common, finite half-width $C_*$ the two counts satisfy

$$
\liminf_{j\to\infty}
\frac{N_B(R_j^2+C_*)-N_B(R_j^2-C_*)}{R_j^{d-1}}
\ge \frac{\mu_{\mathrm L}(\mathcal P)}{L(2\pi)^{d-1}}.
$$

The width is fixed in the eigenvalue variable. It may depend on the chosen box. Other states can also contribute to these windows. Sections 8–15 give the construction and proof.

**Theorem A** compares each ordered eigenvalue on a meridional half of a rotational Zoll sphere with its round counterpart. For the cubic profile the displacement is at most $4d^2s$ at every index. For either boundary condition the limit points of the two-term Weyl remainder divided by $\lambda^{(d-1)/2}$ form the entire interval $[-1/(2(d-1)!),1/(2(d-1)!)]$. Sections 2–6 give the proof and the extension to smooth profiles.

Section 7 explains the deductions from the periodic correction of [Safarov](https://doi.org/10.1070/IM1989v033n03ABEH000856), including its application to the folded belt of [Novitskii and Safarov](https://arxiv.org/abs/math/0110134). The convex geometry and its periodic family are due to [Peng and Wu](https://doi.org/10.5281/zenodo.25661631).

## Building the paper

Run the following command from the directory containing `main.tex`. The bibliography and vector diagram are part of the source.

```sh
tectonic -X compile main.tex
```

## Running the computations

Use Python 3.9 or later with SymPy, NumPy and SciPy. In a virtual environment with these packages installed, run

```sh
python3 -I -B -W error verify.py
```

The script reads no input files, writes no output files and requires no network connection. An isolated run was checked with Python 3.13.5, SymPy 1.14.0, NumPy 2.4.6 and SciPy 1.17.1.

| Check | Scope |
| --- | --- |
| Radial comparison | Symbolic curvature, transport and Schwarzian identities, including the profile-dependent field and constants in the cubic case |
| Round counts | Exact finite parity and binomial sums, followed by high-precision evaluations in spectral gaps |
| Convex construction | Algebraic reductions of the axial curvature expressions and finite interpolation, determinant and congruence checks |
| Action volume | Comparison of the constants after inserting the phase-volume factor proved in Section 15 |
| Numerical diagnostics | Radial Rayleigh–Ritz calculations, action quadrature, reflected trajectories and eight coupled modes for the two-dimensional auxiliary rectangle |

The form-domain arguments, estimates uniform in the growing indices, spectral projection on the full trial space and passage to the limit are analytic. The computations do not certify an infinite spectrum or the transfer from the rectangle to the smooth ball.
