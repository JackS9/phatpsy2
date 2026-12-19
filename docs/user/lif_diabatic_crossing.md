# LiF Diabatic vs. Adiabatic Crossing

Lithium fluoride ($\mathrm{LiF}$) is the textbook two-state avoided crossing in quantum chemistry: near equilibrium ($R_e = 2.955\text{ Bohr}$) the ground state is ionic ($\mathrm{Li}^+\,\mathrm{F}^-$), while at dissociation ($R \to \infty$) it is covalent ($\mathrm{Li}\cdot\,\mathrm{F}\cdot$) because $\mathrm{IP}(\mathrm{Li}) > \mathrm{EA}(\mathrm{F})$.

PHATPSY 2.0 ships this example as a built-in PHATPSY Console example and fast tutorial notebook paired with two reference YAML decks, a parallel scan generator, and a validated `diabatic_series` dataset.

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **LiF Diabatic vs Adiabatic Crossing** under **Diabatic Crossing Examples** in the **1. Deck Editor** example dropdown, and click **Load Example**. The Console loads `examples/LiF_ionic_localized_vb.yaml` into the Structure Viewer alongside the interactive diabatic scrubber (both reference decks are also available individually in the dropdown).

---

## Included Files

| Role | Path |
| :--- | :--- |
| Ionic reference YAML deck | `examples/LiF_ionic_localized_vb.yaml` |
| Covalent reference YAML deck | `examples/LiF_covalent_localized_vb.yaml` |
| Scan generator script | `tools/generate_lif_diabatic_series.py` |
| Validated `diabatic_series` JSON (26 points) | `data/diagnostics/lif_diabatic_series.json` |
| Read-first tutorial notebook (13 cells, committed outputs) | `notebooks/12_LiF_Diabatic_Crossing.ipynb` · [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=12_LiF_Diabatic_Crossing.ipynb) |
| Automated regression test | `tests/test_lif_diabatic_crossing.py` |

---

## Why VB Structures Are Diabatic by Construction

If you are coming from MO-based methods (HF, DFT, CASSCF, MRCI, or CC), the four core valence-bond (VB) concepts used here map directly onto familiar ideas:

| VB / PHATPSY Concept | Plain-Language Meaning (MO/CI Comparison) |
| :--- | :--- |
| **Diabatic vs. adiabatic state** | In CASSCF or MRCI you obtain **adiabatic** eigenstates $E_0(R), E_1(R)$ directly; their character flips abruptly near an avoided crossing and the nuclear derivative coupling spikes. **Diabatic** states preserve a fixed electronic/bonding identity (here purely $\mathrm{Li}^+\,\mathrm{F}^-$ or purely $\mathrm{Li}\cdot\,\mathrm{F}\cdot$) and **cross** smoothly; mixing them recovers the exact adiabatic curves. |
| **Ionic vs. covalent structure** | Each VB **structure** assigns electrons to specific atoms before variational optimization. The ionic structure places both valence electrons on $\mathrm{F}$ ($\mathrm{Li}^+\,\mathrm{F}^-$, like a closed-shell RHF determinant built from atomic orbitals); the covalent structure places one electron on $\mathrm{Li}$ and one on $\mathrm{F}$ ($\mathrm{Li}\cdot\,\mathrm{F}\cdot$). |
| **Spin-coupling (`vb_wavefunction: pp`)** | Two unpaired electrons in non-orthogonal orbitals $\phi_{\mathrm{Li}}$ and $\phi_{\mathrm{F}}$ can form a triplet ($S=1$) or a **Heitler–London singlet** ($S=0$, perfect pairing `pp`). The singlet pairs a symmetric spatial factor $\phi_{\mathrm{Li}}(1)\phi_{\mathrm{F}}(2) + \phi_{\mathrm{F}}(1)\phi_{\mathrm{Li}}(2)$ with the antisymmetric spin factor $[\alpha(1)\beta(2) - \beta(1)\alpha(2)]/\sqrt{2}$ — a **two-determinant**, strictly spin-pure ($S=0$, zero spin contamination) wavefunction $\lvert\phi_{\mathrm{Li}}\bar{\phi}_{\mathrm{F}}\rvert + \lvert\phi_{\mathrm{F}}\bar{\phi}_{\mathrm{Li}}\rvert$ (where a bar denotes $\beta$ spin). Unlike 1-determinant RHF, it dissociates cleanly to neutral atoms without forcing 50% ionic character; unlike UHF, it has no triplet contamination. |
| **Two-state NOCI** | Because the ionic and covalent structures are optimized separately with non-orthogonal orbitals, their overlap $S_{12} = \langle \Phi_{\mathrm{ion}} \mid \Phi_{\mathrm{cov}} \rangle$ is nonzero. **Non-orthogonal configuration interaction (NOCI)** solves the generalized eigenvalue problem $\mathbf{H}\mathbf{c} = E\mathbf{S}\mathbf{c}$ in this 2-state basis (analogous to a $2 \times 2$ effective-Hamiltonian CI). |

Both reference decks enforce strictly one-center orbital domains (`domain_mode: strict_1c`) with all-electron STO-6G integrals (`integral_backend: sto_ng`, `sto_ng_primitives: 6`). Each structure is variationally optimized independently at every bond length $R$ via `LocalizedVBModel` (breathing-orbital / BOVB-L style), where `inactive` in `vb_orbital_specs` denotes a doubly occupied core/lone-pair orbital and `active` denotes a singly occupied valence orbital:

- **Ionic diabat** (`ionic_li_plus_f_minus`, tag `ionic`): closed-shell singlet $\mathrm{Li}^+(1s^2)\,\mathrm{F}^-(1s^2 2s^2 2p^6)$ — 1 doubly occupied orbital on $\mathrm{Li}$ and 5 on $\mathrm{F}$. *(The reference YAML declares `vb_wavefunction: cas` with `max_cycles: 400`, while `tools/generate_lif_diabatic_series.py` passes `ionic_method: "pp"` and `maxiter: 200`; for a closed-shell 0-active-orbital singlet `cas` and `pp` are identical single-determinant wavefunctions, and `maxiter: 200` is recorded in `provenance.solver_config.non_default_settings`.)*
- **Covalent diabat** (`covalent_li_f_hl`, tag `covalent`): Heitler–London singlet $\mathrm{Li}\cdot(1s^2 2s^1)\,\mathrm{F}\cdot(1s^2 2s^2 2p_\pi^4 2p_\sigma^1)$ — 5 doubly occupied core/lone-pair orbitals plus 1 singlet-coupled $\sigma$ pair.

Because orbitals cannot leak onto the partner atom, each structure polarizes smoothly without collapsing into the other state. At each $R$, exact two-state non-orthogonal matrix elements $(S_{12}, H_{12})$ are computed via Löwdin corresponding orbitals, transformed by exact symmetric Löwdin orthogonalization $\tilde{\mathbf{H}} = \mathbf{S}^{-1/2}\mathbf{H}\mathbf{S}^{-1/2}$, and diagonalized with LAPACK `eigh`.

---

## Basis Set & Crossing Location

`ADF-DZ` (STO-6G) is the smallest PHATPSY STO basis that binds $\mathrm{F}^-$:

| Basis | $\mathrm{IP}(\mathrm{Li})$ (eV) | $\mathrm{EA}(\mathrm{F})$ (eV) | $\mathrm{IP}-\mathrm{EA}$ (eV) | Harpoon $R_c$ (Bohr) |
| :--- | ---: | ---: | ---: | ---: |
| `SZ` | 5.301 | $-9.915$ | 15.216 | 1.79 |
| `DZ` | 5.341 | $-0.791$ | 6.132 | 4.44 |
| `ADF-DZ` | 5.310 | $+1.248$ | 4.063 | 6.70 |
| `TZP` | 5.341 | $+1.261$ | 4.080 | 6.67 |
| Experiment | 5.392 | $+3.401$ | 1.991 | 13.67 |

!!! info "Why $R_c = 6.764\text{ Bohr}$ instead of $\sim 13.7\text{ Bohr}$?"
    Uncorrelated localized VB reproduces the Hartree–Fock limit of $\mathrm{EA}(\mathrm{F}) \approx 1.25\text{ eV}$, omitting $\sim 2.1\text{ eV}$ of differential dynamic correlation in $\mathrm{F}^-$ relative to neutral $\mathrm{F}$. That doubles $\mathrm{IP}-\mathrm{EA}$ and shifts the crossing inward from $\sim 13.7\text{ Bohr}$ (experiment/FCI) to **$6.764\text{ Bohr}$** — the classic Bauschlicher–Langhoff / Hiberty result. The computed crossing is never hardcoded; it is extracted directly from the sign change of $\tilde{E}_{\mathrm{ion}}(R) - \tilde{E}_{\mathrm{cov}}(R)$.

### Headline Computed Quantities (`ADF-DZ` / STO-6G, 26/26 converged)

- **Diabatic crossing:** $R_c = 6.7641\text{ Bohr}$ (bracket $[6.75, 6.80]\text{ Bohr}$).
- **Coupling at crossing:** $|V_{12}(R_c)| \approx 0.0229\text{ Ha}$ ($0.623\text{ eV}$), giving $2|V_{12}(R_c)| = 1.246\text{ eV}$.
- **Minimum adiabatic gap:** $0.036783\text{ Ha}$ ($1.0009\text{ eV}$) at $R = 8.000\text{ Bohr}$ (shifted past $R_c$ because $|V_{12}(R)|$ decays exponentially with $R$).
- **Weight swap:** $w_{\mathrm{ion}} = 0.9950$ at $R = 2.955\text{ Bohr}$, $0.5036 \to 0.4908$ across $[6.75, 6.80]\text{ Bohr}$, and $0.0001$ at $R = 14.0\text{ Bohr}$.
- **Binding depth ($D_e$, relative to $R = 16.0\text{ Bohr}$):** $E_0(16.0) - E_0(2.955) = 0.127492\text{ Ha}$ ($3.469\text{ eV}$).

---

## Numerical Reproducibility & Tolerances

Cross-platform checks in `tests/test_lif_diabatic_crossing.py` separate algebraic linear-algebra checks from live orbital-optimization checks rather than using exact floating-point equality (`==`):

| Check | Tolerance | Numerical Mechanism |
| :--- | :--- | :--- |
| **Closed-form $2 \times 2$ Löwdin + LAPACK `eigh`** | $\max(10^{-12},\; 128\,\varepsilon\,\lvert\text{scale}\rvert)$ ($\sim 3 \times 10^{-12}\text{ Ha}$ at $\lvert E\rvert \sim 107\text{ Ha}$) | Covers 1–2 ULP rounding differences between macOS Accelerate and Linux OpenBLAS in `eigh`. |
| **Live single-point regeneration (energies)** | `1.0e-6 Ha` (`_REGEN_ENERGY_TOL_HA`) | BFGS with central finite-difference gradients (`h = 1e-6`, `gtol = 1e-6`): 1-ULP SIMD dispatch differences can shift the stopping point by $\sim 10^{-8}\text{ Ha}$ (observed `1.16e-8 Ha` on `adiabatic_eigenvalues[1]`). Matching `gtol` guards against drift while staying far below the crossing gap ($\sim 3.7 \times 10^{-2}\text{ Ha}$). |
| **Live single-point regeneration (weights / couplings)** | `1.0e-5` (`_REGEN_COUPLING_TOL`) | Propagated from the same BFGS stopping precision onto $S_{12}$, $V_{12}$, and $w_I$. |

Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` when regenerating locally (the generator script and notebook do this automatically).

---

## Quick Usage

Regenerate the full 26-point dataset (~25 s on 4 workers) from the repository root:

```bash
PYTHONPATH=. .venv/bin/python tools/generate_lif_diabatic_series.py --workers 4
```

Load, validate, and open the interactive HTML scrubber in Python:

```python
import json
from pathlib import Path
from phatpsy.diabatic_series import extract_diabatic_series
from phatpsy.visualizer import visualize_diabatic_crossing

path = Path("data/diagnostics/lif_diabatic_series.json")
series = extract_diabatic_series(json.loads(path.read_text(encoding="utf-8")))
print(series.minimum_adiabatic_gap())

visualize_diabatic_crossing(path, output_path="lif_diabatic_viewer.html", open_browser=False)
```

---

## Check Your Understanding

1. **Why is the minimum adiabatic gap at $R = 8.000\text{ Bohr}$ instead of $R_c = 6.764\text{ Bohr}$?**
   ??? note "Answer"
       For a $2 \times 2$ effective Hamiltonian, $\Delta E(R) = \sqrt{(\tilde{E}_{\mathrm{ion}} - \tilde{E}_{\mathrm{cov}})^2 + 4|V_{12}(R)|^2}$. In a constant-coupling Landau–Zener model, $\Delta E$ is minimal exactly where $\tilde{E}_{\mathrm{ion}} = \tilde{E}_{\mathrm{cov}}$ ($R_c$). Here, however, $|V_{12}(R)|$ decays exponentially as the $\mathrm{Li}\,2s$ and $\mathrm{F}\,2p_\sigma$ tails separate, so $|V_{12}|$ keeps shrinking past $R_c$ and shifts the minimum gap outward to $8.000\text{ Bohr}$ ($1.0009\text{ eV}$ vs. $1.246\text{ eV}$ at $R_c$).

2. **Why does the ionic deck pass `vb_wavefunction: cas` while the generator uses `ionic_method: "pp"`, yet both give the same energy?**
   ??? note "Answer"
       The ionic diabat $\mathrm{Li}^+\,\mathrm{F}^-$ has 6 doubly occupied `inactive` orbitals and **0** `active` orbitals. A 0-active-orbital `cas` and a 0-active-orbital `pp` wavefunction both reduce to the exact same single closed-shell Slater determinant.

3. **If you switched the basis from `ADF-DZ` to `DZ` (Clementi), what would happen to the crossing and why?**
   ??? note "Answer"
       In Clementi `DZ`, $\mathrm{F}^-$ is unbound ($\mathrm{EA}(\mathrm{F}) = -0.791\text{ eV}$), raising $\mathrm{IP} - \mathrm{EA}$ to $6.132\text{ eV}$ and pulling the harpoon crossing inward to $\sim 4.44\text{ Bohr}$ for an unphysical reason (basis inadequacy rather than correlation). `ADF-DZ` is the smallest PHATPSY STO basis that binds $\mathrm{F}^-$ ($\mathrm{EA} = +1.248\text{ eV}$).
