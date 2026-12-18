# Nitric Oxide ($\mathrm{NO}$) — Open-Shell Doublet Radical ($X\,{}^2\Pi$)

Nitric oxide ($\mathrm{NO}$, $15$ electrons, $C_{\infty v}$, experimental $R_e = 2.1747\text{ Bohr} = 1.1508\text{ \AA}$) is the **Rung 2a open-shell radical** tutorial in PHATPSY 2.0. Its single unpaired electron occupies a $\pi^*$ orbital (giving a formal bond order of $2.5$ and a $X\,{}^2\Pi$ doublet ground state, $2S = 1$, $2S + 1 = 2$). It is also the gas-phase reference for the flagship 1978 $\mathrm{NO}/\mathrm{Ni}(100)$ chemisorption study (Notebooks 07 and 10).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **NO Open-Shell Doublet Radical (X²Π)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, and click **Load Example**. The Console loads `examples/NO_localized_vb.yaml` and selects `POST /api/v1/vb` so you can run the `MaskedVB` calculation locally.

!!! note "Execution Model"
    The accompanying Jupyter notebook is **read-first** with committed outputs. Live execution runs locally through the `phatpsy` CLI, Python API, or local Web Console (`phatpsy serve`) — the Fortran 2018 computational core does not run inside the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical `MaskedVB` YAML deck (`DZP/STO-6G`) | `examples/NO_localized_vb.yaml` |
| Heritage base YAML deck (atom-label spin convention) | `examples/NO.yaml` |
| Stage 1 gas-phase benchmark dataset (`SZ`/`SZP`/`DZP` + PEC) | `data/no_ni100_dissociation/stage1_gas_benchmarks.json` |
| Interactive tutorial notebook | `notebooks/13_NO_open_shell_radical.ipynb` |
| Console registration test | `tests/test_no_console_registration.py` |

---

## Concept Anchor (for HF / DFT / CI / PT / CC Readers)

- **Why open-shell VB instead of UHF?** In unrestricted Hartree–Fock (UHF), treating an odd-electron radical like $\mathrm{NO}$ allows $\alpha$ and $\beta$ spatial orbitals to break apart, introducing **spin contamination** ($\langle S^2 \rangle > 0.75$). In PHATPSY's `MaskedVB` (`vb_wavefunction: cas`, `spin_unrestricted: false`), the solver uses a shared spin-restricted orbital set inside declared atomic-orbital domains and solves the full spin-adapted active-space CI problem (`CAS(7e, 6o)` with $n_\alpha = 4, n_\beta = 3$, $300$ determinants, $2S + 1 = 2$).
- **Two-center three-electron ($2c\text{-}3e$) $\pi$ bond:** Across $\mathrm{N}\text{–}\mathrm{O}$, the $11$ valence electrons form one $\sigma$ bond, one normal $\pi$ bond, two outward lone pairs, and one **three-electron $\pi$ bond** (resonating between $:\dot{\mathrm{N}}\text{–}\ddot{\mathrm{O}}:$ and $:\ddot{\mathrm{N}}\text{–}\dot{\mathrm{O}}:$), which places most of the unpaired spin density on the less electronegative nitrogen atom.
- **Natural orbital occupations:** Diagonalizing the spin-summed active 1-RDM gives occupations near `[1.977, 1.977, 1.930, 1.022, 0.070, 0.024]` — cleanly showing the three doubly occupied bonding orbitals, the singly occupied $\pi^*$ radical orbital (`1.022`), and the weakly occupied antibonding correlates (quantifying **static correlation**).
- **Static vs. dynamic correlation:** Bare `MaskedVB` captures static correlation within the valence active space and omits **dynamic (short-range) correlation**, which accounts for the gap between bare `DZP` $D_e = 4.87\text{ eV}$ and experimental $D_e = 6.61\text{ eV}$.

---

## Explicit Spin Framing: `net_spin` vs. `physical_net_spin`

PHATPSY tracks two related spin fields on a `CalculationDeck`:

| Deck | `net_spin` | `physical_net_spin` | Atom labels (`N1`, `O1`) | Why |
| :--- | :---: | :---: | :--- | :--- |
| `examples/NO_localized_vb.yaml` | **`1`** | **`1`** | `up`, `down` | `MaskedVB` / `LocalizedVB` uses `net_spin` directly as $2S = n_\alpha - n_\beta = 1$ (doublet, $2S + 1 = 2$). |
| `examples/NO.yaml` | `0` | **`1`** | `up`, `down` | Heritage `phatpsy_scf` convention where `net_spin` defaults to the atom-label balance $(n_\uparrow - n_\downarrow = 1 - 1 = 0)$, while `physical_net_spin: 1` records the true molecular $2S = \sum_A \text{net\_orbital\_spin}_A = (+1) + (0) = 1$. |

Always set **`net_spin: 1`** (and `physical_net_spin: 1`) when running open-shell doublet $\mathrm{NO}$ with `method: masked_vb` or `localized_vb`.

---

## Canonical Settings & Headline Numbers

The canonical deck `examples/NO_localized_vb.yaml` mirrors the Stage 1 gas-phase benchmark protocol (`tools/run_no_ni100_dissociation.py`):

- **Geometry:** `N1` at `[0.0, 0.0, 0.0]`, `O1` at `[0.0, 0.0, 2.1747]` Bohr (experimental $R_e$).
- **Method:** `masked_vb`, `vb_wavefunction: cas`, `domain_mode: bond_local`, `core_embedding: exact_backprojected`, `environment_embedding: none`, `integral_backend: sto_ng`, `sto_ng_primitives: 6`, `spin_unrestricted: false`.
- **Canonical basis:** **`DZP`** (note that `ControlConfig.localized_vb()` defaults to `ADF-TZP` when `basis` is omitted; `examples/NO_localized_vb.yaml` sets `DZP` explicitly for direct parity with `stage1_gas_benchmarks.json`).
- **Tolerances (`THREADS=1`, cross-BLAS Accelerate vs. OpenBLAS):** $\le 10^{-5}\text{ Ha}$ for total energies, $\le 10^{-4}\text{ D}$ for dipole moments, $\le 10^{-4}$ for virial ratios.

| Calculation | Basis | $R$ (Bohr) | $E_{\text{total}}$ (Ha) | $-V/T$ | $\mu$ (D) | $D_e$ (eV) | $\omega_e$ ($\text{cm}^{-1}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Canonical `MaskedVB` (single point)** | **`DZP`** | $2.1747$ | $-129.343884$ | $1.9941$ | $0.2710$ | — | — |
| Stage 1 `MaskedVB` (optimized) | `DZP` | $2.2216$ | $-129.345007$ | $1.9949$ | $0.2329$ | $4.872$ | $1842.88$ |
| Stage 1 `MaskedVB` (optimized) | `SZP` | $2.2964$ | $-128.947571$ | $2.0085$ | $0.4591$ | $4.915$ | $1769.65$ |
| Stage 1 `MaskedVB` (optimized) | `SZ` | $2.4078$ | $-128.894749$ | $2.0067$ | $0.4527$ | $3.479$ | $1632.59$ |
| Legacy `phatpsy_scf` (`examples/NO.yaml`) | `DZP` | $2.1747$ | $-129.034409$ | $1.9804$ | — | — | — |
| Experiment (NIST / Herzberg) | — | $2.1747$ | — | $2.0000$ | $0.159$ | $6.61$ | $1904.2$ |

---

## Quick Usage

Run the canonical deck from the command line:

```bash
PYTHONPATH=. python -m phatpsy vb examples/NO_localized_vb.yaml -o no_vb_results.json
```

Or run it in Python:

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb

deck = CalculationDeck.from_yaml(
    Path("examples/NO_localized_vb.yaml").read_text(encoding="utf-8")
)
state = run_localized_vb(deck, quiet=True)
print(f"E = {state['total_energy']:.6f} Ha | -V/T = {state['virial_ratio']:.4f}")
print(f"Multiplicity (2S+1) = {state['ispin']} | active NOONs = {state['active_natural_occupations']}")
```
