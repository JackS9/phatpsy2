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
| Interactive tutorial notebook | `notebooks/12_LiF_Diabatic_Crossing.ipynb` |
| Automated regression test | `tests/test_lif_diabatic_crossing.py` |

---

## Why VB Structures Are Diabatic by Construction

Both reference decks enforce strictly one-center orbital domains (`domain_mode: strict_1c`) with all-electron STO-6G integrals (`integral_backend: sto_ng`, `sto_ng_primitives: 6`). Each structure is variationally optimized independently at every bond length $R$ via `LocalizedVBModel` (breathing-orbital / BOVB-L style):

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

!!! info "Why $R_c = 6.76\text{ Bohr}$ instead of $\sim 13.7\text{ Bohr}$?"
    Uncorrelated localized VB reproduces the Hartree–Fock limit of $\mathrm{EA}(\mathrm{F}) \approx 1.25\text{ eV}$, omitting $\sim 2.1\text{ eV}$ of differential dynamic correlation in $\mathrm{F}^-$ relative to neutral $\mathrm{F}$. That doubles $\mathrm{IP}-\mathrm{EA}$ and shifts the crossing inward from $\sim 13.7\text{ Bohr}$ (experiment/FCI) to **$6.764\text{ Bohr}$** — the classic Bauschlicher–Langhoff / Hiberty result. The computed crossing is never hardcoded; it is extracted directly from the sign change of $\tilde{E}_{\mathrm{ion}}(R) - \tilde{E}_{\mathrm{cov}}(R)$.

### Headline Computed Quantities (`ADF-DZ` / STO-6G, 26/26 converged)

- **Diabatic crossing:** $R_c = 6.7641\text{ Bohr}$ (bracket $[6.75, 6.80]\text{ Bohr}$).
- **Coupling at crossing:** $|V_{12}(R_c)| \approx 0.0229\text{ Ha}$ ($0.623\text{ eV}$), giving $2|V_{12}(R_c)| = 1.246\text{ eV}$.
- **Minimum adiabatic gap:** $0.036783\text{ Ha}$ ($1.0009\text{ eV}$) at $R = 8.000\text{ Bohr}$ (shifted past $R_c$ because $|V_{12}(R)|$ decays exponentially with $R$).
- **Weight swap:** $w_{\mathrm{ion}} = 0.9950$ at $R = 2.955\text{ Bohr}$, $0.5036 \to 0.4908$ across $[6.75, 6.80]\text{ Bohr}$, and $0.0001$ at $R = 14.0\text{ Bohr}$.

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
