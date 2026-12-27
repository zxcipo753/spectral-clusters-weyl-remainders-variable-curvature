# Spectral Clusters and Weyl Remainders in Riemannian Billiards of Variable Curvature

**Peiwei Wu and Qian Peng**  
December 27, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Python checks](verify.py) · [Lean 4 companion](variable-curvature-weyl-lean4-l287.tar.xz) · [Checksums](SHA256SUMS.txt)

[Published manuscript and companion](https://doi.org/10.5281/zenodo.25667536) · [Repository](https://github.com/zxcipo753/spectral-clusters-weyl-remainders-variable-curvature)

The citation metadata identifies the published version. The present manuscript adds Proposition 15.1 to that text. Its proof is analytic and the companion Lean 4 archive is updated to the verified L287 release.

For either Dirichlet or Neumann boundary conditions, $N_B(\lambda)$ counts the eigenvalues of $-\Delta_g$ at most $\lambda$, with multiplicity. Thus $N_B(v)-N_B(u)$ counts the eigenvalues in $(u,v]$.

## Results

**Theorem B** gives a lower bound on a single strictly convex nontrapping ball in each dimension $d\ge2$. The ambient metric is real analytic with nonconstant negative sectional curvature as close to $-1$ as prescribed. The wall is smooth and nonanalytic where it leaves the two end patches. For a fixed regular transverse action box, let $\mathcal P$ denote its region of interior unit states, with all phases and momentum signs. If the primitive length is $L$, set $R_j=2\pi(j+d(d-1)/4)/L$. For a common, finite half-width $C_*$ the two counts satisfy

$$
\liminf_{j\to\infty}
\frac{N_B(R_j^2+C_*)-N_B(R_j^2-C_*)}{R_j^{d-1}}
\ge \frac{\mu_{\mathrm L}(\mathcal P)}{L(2\pi)^{d-1}}.
$$

The width is fixed in the eigenvalue variable. Other states can also contribute to these windows. Sections 8–15 give the construction and proof.

**Proposition 15.1** realizes every resonant lattice target in the action image of $0<u_i<a_0/4$ for one sufficiently small fixed rectangle, including targets with zero transverse indices. Here $u_i$ is the positive turning point. One spectral window works for all the cut-off products and their projected images are linearly independent. With the Liouville mass of this entire regular family the lower bound before normalization loses at most $O(R_j^{d-2})$.

**Theorem A** compares each ordered eigenvalue on a meridional half of a rotational Zoll sphere with its round counterpart. For the cubic profile the displacement is at most $4d^2s$ at every index. For either boundary condition the limit points of the two-term Weyl remainder divided by $\lambda^{(d-1)/2}$ form the entire interval $[-1/(2(d-1)!),1/(2(d-1)!)]$. Sections 2–6 give the proof and the extension to smooth profiles.

Section 7 explains the deductions from the periodic correction of [Safarov](https://doi.org/10.1070/IM1989v033n03ABEH000856), including its application to the folded belt of [Novitskii and Safarov](https://arxiv.org/abs/math/0110134). We constructed the convex table and its periodic family in [our earlier work](https://doi.org/10.5281/zenodo.25393941).

## What Lean proves

**The transformed potential in (13).** For the cubic profile, `flow_error` assumes $0\le s\le 1/4$, $|h|\le 1$, a path with $|t|\le 1$, the initial data, a nonvanishing Jacobian and the first three variational equations. With $p=(d-1)/2$, it proves the pointwise bound $|R_s|\le 4d^2s$ on the transformed potential. Section 5 uses a variational argument to deduce the displacement of every ordered eigenvalue. That step remains in the paper. The Lean lemma `finite_sandwich` takes a displacement bound as a hypothesis.

**Finite gaps and symbolic tests.** Lean proves algebraic and counting identities underlying the symbolic tests, in several cases for arbitrary dimension or degree. The theorem `all_gap_errors` proves the gap inequalities and the strict error bound $1/50000$ for all 110 cases at $k=10^7$ (11 dimensions, five energies per dimension and two parities). Two steps in `verify.py` remain outside the formalization. The script derives the fixed-distance constraint from the inverse coordinate and constructs the integer quotient from the selected residue. The corresponding Lean arguments use the linearized constraint and the weighted resonance equation as hypotheses.

**Numerical evidence.** Lean checks 89 comparisons of recorded values in 22 groups. The solvers, trajectories and approximation errors remain external. The geometric constructions, operator arguments and limits in both main theorems are analytic. Neither the archive nor the Python checks cover the uniform matching at coalescing turns in Proposition 15.1.

The archive contains the audited L107 bundle with 17 modules, 126 named theorems and 62 named definitions. The supplied Nanoda log records a successful check of 36,335 declarations including dependencies. After extraction, see `LEAN_BUNDLE/SCOPE.md` for individual results and `LEAN_BUNDLE/logs/statements.log` for the hypotheses. The hashes in `LEAN_BUNDLE/manuscript.json` identify the first release used for the audit. The outer manifest covers this version.

## Checking the files

Run these commands in the package directory to verify the files and inspect the companion without installing Lean.

```sh
shasum -a 256 -c SHA256SUMS.txt
tar -xJf variable-curvature-weyl-lean4-l287.tar.xz
(cd LEAN_BUNDLE && shasum -a 256 -c SHA256SUMS)
```

## Building the paper

Run the following command from the directory containing `main.tex`. The bibliography and vector diagram are part of the source.

```sh
tectonic main.tex
```

## Running the computations

Use Python 3.9 or later with SymPy, NumPy and SciPy. In a virtual environment with these packages installed, run

```sh
OMP_NUM_THREADS=1 python3 verify.py
```

The script reads no input files, writes no output files and requires no network connection. The checks passed with Python 3.13.5, SymPy 1.14.0, NumPy 2.4.6 and SciPy 1.17.1.

| Check | Scope |
| --- | --- |
| Radial comparison | Symbolic curvature, transport and Schwarzian identities, including the profile-dependent field and constants in the cubic case |
| Round counts | Exact finite parity and binomial sums, followed by high-precision evaluations in spectral gaps |
| Convex construction | Algebraic reductions of the axial curvature expressions and finite interpolation, determinant and congruence checks |
| Action volume | Comparison of the constants after inserting the phase-volume factor proved in Section 15 |
| Numerical diagnostics | Radial Rayleigh–Ritz calculations, action quadrature, reflected trajectories and eight coupled modes for the two-dimensional auxiliary rectangle |

The form-domain arguments, estimates uniform in the growing indices, spectral projection on the full trial space and passage to the limit are analytic. The computations do not certify an infinite spectrum or the transfer from the rectangle to the smooth ball.
