# Folding relation: assumptions behind the proof

Notes from 2026-12-16, written while going through the proof of
`ω_m(q) = ω̃(q + Q_m)` in `src/Chapters/Appendix/LSWT.tex` (section "Folding Relation").
Context: Asle (supervisor) suggested the folding result deserves more space and could go
into an article. Nothing in the thesis was changed as part of this analysis.

## 1. The assumption the whole proof rests on

`LSWT.tex` (around line 40): "Using the full Fourier transform, we obtain a Hamiltonian of
the form H = Σ_k α̃†_k Λ₁(k) α̃_k" with Λ₁ 2×2. A 2×2 Λ₁(k) means the Hamiltonian couples
k only to −k, which holds only if the **rotated-frame Hamiltonian is invariant under
translation by one lattice site**. Everything after this is bookkeeping with a unitary change
of basis. The proof never states this as an assumption.

Requirements on the system:

1. **Every site is equivalent.** One site per structural cell, uniform spacing a, the same
   spin length S everywhere.
2. **Uniform couplings.** J₁, J₂, D the same on every bond (no bond alternation, no
   site-dependent couplings).
3. **Single-Q planar spiral.** Every spin is rotated by the same angle θ₀ about one fixed axis
   (ŷ) relative to its neighbor.
4. **U(1) spin-rotation symmetry about that same axis.** Isotropic Heisenberg exchange plus
   D ∥ ŷ. Combined with 2, H is invariant under the screw operation
   "translate by one site + rotate by θ₀ about ŷ". The local frame R_ŷ(jθ₀) turns this screw
   into a pure translation.

What breaks it: a D component ⊥ ŷ, exchange or single-ion anisotropy, a magnetic field not
along ŷ. In the rotated frame these give site-dependent couplings ∝ e^{±2ijθ₀}, which link
k with k ± 2θ₀/a = k ± Q₂. Different m then mix, and the 2n×2n problem no longer splits into
2×2 blocks.

Choice of local frame: a convention, but the simple form needs it. All sites must use the same
R_ŷ(jθ₀), with no extra site-dependent rotation of the local x̃, ỹ axes (that would add phases
to the a_j and the Hamiltonian would no longer look uniform).

## 2. Assumptions in the individual steps

- **Periodic boundary conditions with N = nN_μ** (`LSWT.tex` ~9–18). Needed for k to be a good
  quantum number, for the spiral to close on itself, and for the linear L_p terms to telescope
  away (`HPLSWT.tex` ~152).
- **One-to-one map k ↔ (q, m)** (`LSWT.tex` ~14). The text says "for some m". Rewriting Σ_k
  as Σ_q Σ_m needs a *unique* pair (q, m) for each k, plus the count N = N_μ·n. Both hold since
  q and k are quantized in the same steps of 2π/(Na).
- **Commensurability** (`LSWT.tex` ~18). e^{−iQ_m rna} = 1 uses θ₀ = 2π/n exactly.
- **U unitary** (`LSWT.tex` ~25). Asserted, not shown. Follows from U(q) = F·D(q), with F the
  n×n discrete Fourier matrix and D(q) = diag(e^{−iqμa}). Since U is unitary and
  W = diag(U, U) commutes with I₋, W I₋ W† = I₋: W is a canonical transformation, so bosonic
  commutators survive. This is why I₋Λ = W⁻¹(I₋Λ̃)W is a similarity transformation.
- **Same Λ convention** (`LSWT.tex` ~76). Λ = W†Λ̃W holds only if both matrices are built the
  same way (Hermitian, particle–hole block structure). Otherwise only up to constants.
- **Quadratic truncation.** LSWT itself: drop cubic and higher terms; linear terms must vanish.
- **Λ positive definite** (`LSWT.tex` ~80). Eigenvalues of I₋Λ are magnon energies only when
  Λ > 0 (Colpa). The same condition makes the positive eigenvalues belong to the particle
  (positive-norm) eigenvectors. Fails at k = 0 (Goldstone point), where Λ₁(0) is only
  positive semidefinite. The eigenvalue folding still holds there (similar matrices have the
  same eigenvalues), but no Bogoliubov transformation exists at (q, m) = (0, 0), and u, v
  diverge in the eigenvector section.
- **Labeling.** The proof shows the *sets* {ω_m(q)} and {ω̃(q+Q_m)} are equal. Attaching
  label m to a branch is a choice (already said in the thesis).

## 3. Positive definiteness follows from the global-minimum proof

Not an extra assumption. With the thesis's A and B:

- A(k) + B(k) = 2Σ_p K_p(cos pka − 1) = [ε(θ₀+ka) + ε(θ₀−ka) − 2ε(θ₀)]/S²
- A(k) − B(k) = 2[Σ_p J_p cos pka − ε(θ₀)/S²]

First is ≥ 0 since θ₀ is the global minimum. Second: compare with ε(±ka), choosing the sign
that makes D sin ≥ 0, giving ε(θ₀)/S² ≤ Σ_p J_p cos pka − D|sin ka| ≤ Σ_p J_p cos pka.
Eigenvalues of Λ₁ are S(A ± B), so Λ₁(k) ≥ 0 for all k.

Since the minimum is unique (needs γ > 0), A + B vanishes only at k = 0, and A − B never
vanishes for n ≥ 3. The Goldstone point is the only problem point.

Physical reading: A + B is the in-plane stiffness (cost of changing the spiral angle), A − B
the out-of-plane stiffness (doesn't feel the DMI). Check: D = 0 gives two extra zeros at
ka = ±θ₀, the extra Goldstone modes of full SO(3), consistent with D > 0 being needed for
uniqueness.

## 4. Needed for the pairing, not for the folding

The folding works for any A(k) (Λ₁ in the appendix already allows A(−k) ≠ A(k)). The pairing
ω_m(q) = ω_{−m}(−q) additionally needs **A(k) even** (B can always be chosen even).

Holds here because at quadratic order only bond-symmetric terms survive; the L_p terms only
produce linear terms. A term like S̃ˣ_j S̃ʸ_{j+p} − S̃ʸ_j S̃ˣ_{j+p}
(= −iS(a†_j a_{j+p} − h.c.), same structure as the chirality operator) would add an odd part
to A(k), making ω̃(k) ≠ ω̃(−k): pairing breaks, folding survives. Such terms generically appear
if the spins cant out of the plane into a cone, e.g. from a field along ŷ.

## 5. Not needed

- Thermodynamic limit: folding is exact at finite N, as long as N is a multiple of n.
- Parity of n, specific values of J₁, J₂, D, how J₁ is tuned: only enter via θ₀ being the
  minimum.
- Commensurability, physically: ω̃(k) exists for any θ₀. Rational θ₀ is only needed to define
  a magnetic cell to fold into.

## 6. Small things in the text (not fixed)

- Notation clash: main text uses Λ̃(k) for the 2×2 one-magnon matrix (`HPLSWT.tex` ~233–252);
  the appendix calls it Λ₁(k) and uses Λ̃(q) for the 2n×2n matrix.
- (2,1) entry: main text B*(−k), appendix B*(k). Equal here since B is even; Hermiticity gives
  B*(k) in general.
- "for some m" should say the pair (q, m) is unique.

## 7. Ideas for the article

- The proof only uses the screw symmetry, so the result is more general than the model: any
  range of exchange with D ∥ spiral axis, incommensurate spirals, and a structural basis of
  b sites (b bands ω̃_ν, folding as ω_{m,ν}(q) = ω̃_ν(q+Q_m)).
- The screw symmetry is exact for the full spin Hamiltonian, so k in the Bravais Brillouin
  zone is conserved even with magnon interactions: the folding is a symmetry statement, not an
  artifact of LSWT.
- References: Sandratskii's generalized Bloch theorem for spin spirals (electrons, same idea);
  Toth & Lake (single-Q incommensurate LSWT, cited as Toth_2015 if it is that paper) uses the
  same rotating-frame condition.
