# Bulk FCC Nickel ($\mathrm{Ni}_{1}/\mathrm{Ni}_{12}$): Embedded Cuboctahedron Showcase

Bulk FCC nickel is modeled in PHATPSY 2.0 as a **finite embedded cuboctahedral cluster** ($\mathrm{Ni}_1$ active central atom + $12$ frozen nearest-neighbor spectator atoms, $R_{\mathrm{NN}} = 4.710\text{ Bohr}$, $a_0 = 6.661\text{ Bohr}$) using first-principles `exact_backprojected` embedding (`STO-6G`, zero heritage state files). Starting from a single science-only canonical YAML deck (`examples/Ni13_bulk_localized_vb.yaml`), the unified showcase ladder steps one variable at a time across basis (`SZ → SZP_mixed → DZP_mixed`), spin ordering (`FM` vs. `AFM` on $\mathrm{Ni}_2$ and $\mathrm{Ni}_4/\mathrm{Ni}_9$), priced localization (`strict_1c → bond_local → delocalized`), empirical cluster size ($\mathrm{Ni}_1 \to \mathrm{Ni}_2 \to \mathrm{Ni}_5 \to \mathrm{Ni}_1/\mathrm{Ni}_{12}$), and mutually exclusive dynamic correlation (`MC-PDFT` / `OO-MC-PDFT` vs. `PT2` / `OO-PT2`).

!!! warning "Finite Embedded Cluster — Not Periodic PBC"
    PHATPSY 2.0 solves **finite embedded clusters with open boundary conditions** (`exact_backprojected`), **not** periodic boundary conditions (no $k$-point sampling, Bloch functions, or Ewald summation). Finite-cluster binding energies converge slowly as $N^{-1/3}$ and are not directly equal to periodic bulk cohesive energy $E_{\mathrm{coh}}$ (`4.44 ± 0.02 eV/atom`), and localized integer-spin $3d^8 4s^2$ VB fixes $2.0\,\mu_B/\mathrm{Ni}$ in FM rather than the itinerant bulk FCC saturation moment `0.616 ± 0.002 μ_B/atom` (**TM-C2**, **TM-C6**).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **Bulk FCC Ni13 Embedded Cluster (Localized VB)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, select a preset (`l0_strict_1c` for the live `SZ` lane or inspect the pre-baked `DZP_mixed` rungs), and run on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Science-only canonical YAML deck ($\mathrm{Ni}_1/\mathrm{Ni}_{12}$, FM `net_spin: 2`, frozen baseline) | `examples/Ni13_bulk_localized_vb.yaml` |
| Companion super-cycle YAML deck (`Ni2..Ni13` `equivalent_to: Ni1`, FCC translation) | `examples/Ni13_bulk_super_cycle_localized_vb.yaml` |
| Converged Bulk Ni `SZ` embedded state export (`15a / 13b`, paired 15-slot format) | `data/showcase/states/ni_bulk_super_cycle_sz.json` |
| Companion multi-`valence_config` CI + `oh_6orb` entangled bath YAML deck | `examples/Ni13_bulk_multi_config_localized_vb.yaml` |
| Lossless v2 multi-config embedded Ni state export (with `QDPT-SOC` provenance) | `data/showcase/states/ni_bulk_multi_config_oh_bath_sz.json` |
| Unified showcase ladder dataset (10 frozen baseline + 3 super-cycle + 5 multi-config CI rungs + diagnostics) | `data/showcase/bulk_ni_showcase.json` |
| Standalone showcase dataset generator | `tools/generate_bulk_ni_showcase.py` |
| Sourced experimental benchmarks (schema 2.0) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebook (JupyterLite, no Pyodide) | `notebooks/05_Bulk_Ni13_cluster.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=05_Bulk_Ni13_cluster.ipynb) |
| Automated dataset & console regression tests | `tests/test_tm_stage_c_bulk_ni_datasets.py`, `tests/test_tm_console_registration.py` |

---

## Why Embedded Localized VB Matters Here

For chemists and materials scientists coming from periodic DFT, HF, or CASSCF, four features govern the bulk Ni showcase:

| VB / PHATPSY Concept | Plain-Language Meaning (DFT / MO Comparison) |
| :--- | :--- |
| **First-principles `exact_backprojected` embedding** | The $12$ spectator Ni atoms carry frozen atomic ROHF densities projected orthogonally against the active $\mathrm{Ni}_1$ valence space via exact multicenter `STO-6G` integrals — zero empirical fitting and zero legacy state files. |
| **Localized $3d^8 4s^2$ (`^3F`) active-atom partition** | Each active Ni atom partitions its $10$ valence electrons into $4$ doubly occupied `inactive` localized orbitals ($8e$) and $2$ singly occupied `active` frontier orbitals ($2e$, FM `net_spin: 2`, $1$ determinant on $\mathrm{Ni}_1/\mathrm{Ni}_{12}$). |
| **Explicit FM vs. AFM spin check** | On $\mathrm{Ni}_2$ (`CAS(4e,4o)`, $36$ determinants) and $\mathrm{Ni}_4/\mathrm{Ni}_9$ (`CAS(8e,8o)`, $4{,}900$ determinants), flipping `net_spin` to `0` tests antiferromagnetic singlet coupling directly against the FM reference. |
| **Mutually exclusive dynamic correlation (never summed)** | On-top pair-density functional theory (**MC-PDFT** / **OO-MC-PDFT**, `ftPBE`, **grid level 4**) and **local pair-domain PT2** / **OO-PT2** (`tier_1`) are mutually exclusive post-VB channels and are **never summed**. |

---

## See It: Pre-Baked Top Rungs vs. Sourced Experimental Benchmarks

All numbers below are read directly from `data/showcase/bulk_ni_showcase.json` and `data/validation_baselines/experimental_benchmarks.json`.

### Sourced Experimental Bulk FCC Ni Reference (`experimental_benchmarks.json`, Schema 2.0)

| Observable | Value | Uncertainty & Status | Temperature / Definition | Primary Source |
| :--- | ---: | :--- | :--- | :--- |
| Lattice constant $a_0$ (298 K) | $6.659\text{ Bohr}$ ($3.524\text{ Å}$) | $\pm 0.002\text{ Bohr}$ (**verified**) | $T = 298\text{ K}$ ($R_{\mathrm{NN}} = 4.709\text{ Bohr}$); distinct from $0\text{ K}$ static $a_0$ | CRC Handbook (97th Ed.); Kittel (8th Ed., 2005) |
| Static lattice constant $a_0$ (0 K, ZPE-removed) | $6.629\text{ Bohr}$ ($3.508\text{ Å}$) | No single uncertainty in compilation (`sourced_no_uncertainty_in_compilation`) | $T = 0\text{ K}$ static BO minimum (raw $0\text{ K}$ expt $3.516\text{ Å} = 6.644\text{ Bohr}$) | Schimka et al., *Phys. Rev. B* **87**, 214102 (2013) |
| Cohesive energy $E_{\mathrm{coh}}$ (0 K) | $4.44\text{ eV/atom}$ | $\pm 0.02\text{ eV/atom}$ (**verified**) | $T = 0\text{ K}$ periodic FCC atomization vs. $\mathrm{Ni}(3d^8 4s^2\,{}^3F_4)$ (static ZPE-removed $\approx 4.48\text{ eV/atom}$) | Kittel (2005); Schimka et al. (2013) |
| Saturation magnetic moment $\mu$ ($T \to 0$) | $0.616\,\mu_B/\mathrm{atom}$ | $\pm 0.002\,\mu_B/\mathrm{atom}$ (**verified**) | $T \to 0\text{ K}, H \to \infty$ ($\sim 0.56\,\mu_B$ spin + $\sim 0.05\,\mu_B$ orbital; itinerant $3d^{9.4}4s^{0.6}$) | Danan, Herr & Meyer, *J. Appl. Phys.* **39**, 669 (1968) |

### Full Embedded $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ Frozen Baseline Ladder (`data/showcase/bulk_ni_showcase.json`)

Every rung below is labeled **`spectator_treatment: "frozen_baseline"`** (fixed atomic ROHF spectator states, canonical cuboctahedral geometry $R_{\mathrm{NN}} = 4.710\text{ Bohr}$, $a_0 = 6.660946\text{ Bohr}$, `exact_backprojected`, `STO-6G`, FM `net_spin = 2`) and passes exact EDA sum-rule conservation (`residual = 0.0 Ha`). Note that frozen-baseline embedded $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ total energies include a constant frozen-spectator atomic offset ($\sim +2.35\text{ to }+2.57\text{ Ha/spectator}$ in `exact_backprojected`); all-active cluster binding energies are reported separately in the empirical size series below.

| Rung | Basis | Correlation Family | Status (`stop_reason`) | $E_{\mathrm{total}}$ (Ha) | $\Delta E_{\mathrm{corr}}$ (mHa) | Isolated $\mathrm{Ni}$ Ref (Ha) | Wall (s) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `l0_strict_1c_sz` | `SZ` | none | converged (`g = 0.0`) | $-19491.418567$ | $0.000$ | $-1501.716823$ | $208.2$ |
| `lvb_szp_mixed` | `SZP_mixed` | none | converged (`g = 0.0`) | $-19491.477447$ | $0.000$ | $-1501.868539$ | $233.6$ |
| `mc_pdft_szp_mixed` | `SZP_mixed` | `mc_pdft` (`ftPBE`, grid 4) | converged (`g = 0.0`) | $-19505.472263$ | $-13994.816$ | $-1503.408076$ | $291.4$ |
| `oo_mc_pdft_strict_szp_mixed` | `SZP_mixed` | `mc_pdft` (`ftPBE`, grid 4) | converged (`g = 1.95e-4`) | $-19505.517487$ | $-14040.040$ | $-1503.443116$ | $244.6$ |
| `pt2_szp_mixed` | `SZP_mixed` | `pt2` (mutually exclusive) | converged (`g = 0.0`) | $-19491.507042$ | $-29.595$ | $-1501.884791$ | $231.7$ |
| `oo_pt2_szp_mixed` | `SZP_mixed` | `pt2` (mutually exclusive) | converged (`g = 6.77e-2`) | $-19491.507043$ | $-29.596$ | $-1501.884792$ | $306.4$ |
| `lvb_dzp_mixed` | `DZP_mixed` | none | converged (`g = 0.0`) | $-19495.859214$ | $0.000$ | $-1505.849438$ | $360.7$ |
| `mc_pdft_dzp_mixed` | `DZP_mixed` | `mc_pdft` (`ftPBE`, grid 4) | converged (`g = 1.0e-8`) | $-19510.027757$ | $-14168.543$ | $-1507.519049$ | $319.1$ |
| **`oo_mc_pdft_strict_dzp_mixed`** | `DZP_mixed` | `mc_pdft` (`ftPBE`, grid 4) | **converged** (`g = 1.35e-4`) | **$-19510.028647$** | **$-14169.433$** | $-1507.832150$ | **$387.9$** |
| `pt2_dzp_mixed` | `DZP_mixed` | `pt2` (mutually exclusive) | converged (`g = 1.0e-8`) | $-19495.999860$ | $-140.647$ | $-1505.976755$ | $335.8$ |

At the top converged frozen-baseline rung (`oo_mc_pdft_strict_dzp_mixed`, `grid level 4`, `mask_hops = 0`), Becke on-top energy decomposition cleanly separates the active atom (`E_ot(active Ni1) = -63.230593 Ha`) from the 12 frozen spectators (`E_ot(spectator Ni12) = -794.635037 Ha`) with zero mask leakage (`mask_leakage = 0.0`).

### Spectator-Atom Equivalence Super-Cycle & $\Delta E_{\mathrm{super}}$ Pricing

Three additive super-cycle rungs (`examples/Ni13_bulk_super_cycle_localized_vb.yaml`, `Ni2..Ni13` `equivalent_to: Ni1` via pure FCC lattice translation, spin-resolved `15α/13β` spectator embedding) eliminate the frozen atomic ROHF ($3d^{10}$ vs. $3d^8 4s^2$) electronic mismatch on spectators while retaining the frozen baseline above unchanged.

!!! note "Non-Variational Outer Fixed-Point Iteration"
    Each inner VB solve is variational at fixed spectator orbitals and projector, whereas the outer spectator-update super-cycle is a **non-variational fixed-point iteration** (`variational_status: "non_variational_outer_fixed_point"`). Under `SZP_mixed`, opt-in SVD $S$-projection (`18 -> 15` AOs) drops the active Ni $4p$ polarization shell on `SZ` spectators (`min_projection_overlap = 0.7076 < 0.90`); matched-basis **`SZ`** (`sc_l0_strict_1c_sz`, `min_projection_overlap = 1.0`) is therefore the primary clean super-cycle reference.

| Rung | Basis | Correlation | Outer Cycles (`stop_reason`) | $E_{\mathrm{super}}$ (Ha) | $\Delta E_{\mathrm{super}}$ (Ha / eV) | $\Delta E_{\mathrm{env}}$ (Ha) | Full-Cluster $-V/T$ | Min Proj. Overlap | Wall (s) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`sc_l0_strict_1c_sz`** | `SZ` | none | `17` (`converged`) | **$-19519.656892$** | **$-28.238325$** (`-768.404`) | $-21.574711$ | `1.999847` | `1.0000` | $296.0$ |
| `sc_lvb_szp_mixed` | `SZP_mixed` | none | `15` (`converged`) | $-19519.700927$ | $-28.223480$ (`-768.000`) | $-21.632944$ | `1.999908` | `0.7076` | $428.5$ |
| `sc_mc_pdft_szp_mixed` | `SZP_mixed` | `mc_pdft` (`ftPBE`, grid 4) | `15` (`converged`) | $-19533.564261$ | $-28.091997$ (`-764.422`) | $-21.632944$ | `1.999908` | `0.7076` | $487.4$ |

- The matched-basis `sc_l0_strict_1c_sz` shift (`-28.238325 Ha` across 12 spectators, or `-2.353 Ha/spectator`) brings the full-cluster virial ratio to **`1.999847`**, and its converged `Ni1` spin-resolved state is exported to `data/showcase/states/ni_bulk_super_cycle_sz.json` (`15.000000α / 13.000000β = 28.000000e`, exact 4-element list format) to seed subsurface `Ni5` in the clean $\mathrm{Ni}(100)$ slab and $\mathrm{CO}/\mathrm{Ni}(100)$ studies.
- On `sc_mc_pdft_szp_mixed`, `MC-PDFT` (`ftPBE`, grid level 4) is evaluated **once** atop the VB-converged super-cycle state using spin-resolved spectator densities (`ΔE_corr = -13863.334 mHa`, `E_ot = -830.998283 Ha`, exact EDA sum rule `0.0 Ha`).

### Multi-`valence_config` CI Mixing, Entangled $O_h$ Bath & First-Principles `QDPT-SOC`

Five additive rungs (`mc_ni*`, `rungs[13..17]`, companion deck `examples/Ni13_bulk_multi_config_localized_vb.yaml`) layer full-valence `CAS(20e,12o)` multi-`valence_config` CI mixing, a 6-orbital $O_h$ symmetry-adapted entangled neighbor bath (`entangled_bath: oh_6orb`, `core_smooth_pauli`, SA-CI, DMET neutrality), variational spin-sector scanning (`spin_sector_scan: [0, 2, 4]`), unrelaxed spin-resolved `MC-PDFT`, and first-principles `QDPT-SOC` (`qdpt_somf`) atop the untouched 13 baseline rungs (`rungs[0..12]`).

- **Fixed experimental benchmark contract (never relabeled, zero empirical fitting):** Total saturation moment gate **`0.61 ± 0.01 μ_B/atom`**, unlocked **only** on `QDPT-SOC` rungs (`total_moment_gate_status: "evaluated"`). Components are reported separately: `3d` spin `+0.656`, orbital `+0.055`, conduction `-0.105` (the gate applies strictly to the sum). Jo & Sawatzky `d^8/d^9/d^10` weights are model-derived diagnostics only, never calibration targets.
- **Exact EDA & moment sum rules:** Every `mc_ni*` rung satisfies `sum_rule_residual_ha <= 1e-8` (actual `<= 4.55e-13 Ha`) and `μ_total = μ_spin_total + μ_orbital`.

| Rung | System & Basis | $2S_z^*$ | $E_{\mathrm{total}}$ (Ha) | $\mu_{3d}$ | $\mu_{\mathrm{cond}}$ | $\mu_L$ | $\mu_{\mathrm{total}}$ | $d^8/d^9/d^{10}$ | Gate Status | Wall (s) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | ---: |
| `mc_ni2_cas20_12_sz` | $\mathrm{Ni}_2$ `CAS(20,12)` `SZ` | `2` | $-3003.354890$ | $+1.0000$ | $+0.0000$ | $+0.0000$ | $+1.0000$ | `1.00/0.00/0.00` | `blocked_on_soc` | $7.6$ |
| `mc_ni2_cas20_12_dz_soc` | $\mathrm{Ni}_2$ `CAS(20,12)` `DZ` + `QDPT-SOC` | `0` | $-3011.956784$ | $+0.0000$ | $-0.0000$ | $-0.0044$ | $-0.0044$ | `1.00/0.00/0.00` | `evaluated` | $124.2$ |
| `mc_ni1_ni12_oh_bath_sz` | $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ `oh_6orb` `SZ` | `4` | $-19519.585198$ | $+2.0000$ | $+0.0000$ | $+0.0000$ | $+2.0000$ | `1.00/0.00/0.00` | `blocked_on_soc` | $721.3$ |
| `mc_ni1_ni12_oh_bath_mc_pdft_sz` | $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ `oh_6orb` `SZ` + `MC-PDFT` (`ftPBE`, grid 4) | `4` | $-19533.547965$ | $+2.0000$ | $+0.0000$ | $+0.0000$ | $+2.0000$ | `1.00/0.00/0.00` | `blocked_on_soc` | $211.1$ |
| `mc_ni1_ni12_oh_bath_soc_sz` | $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ `oh_6orb` `SZ` + `QDPT-SOC` | `4` | $-19519.585198$ | $+2.0000$ | $+0.0000$ | $+0.7367$ | $+2.7367$ | `1.00/0.00/0.00` | `evaluated` | $80.2$ |

- **Post-VB correlation (Contract C1):** `mc_ni1_ni12_oh_bath_mc_pdft_sz` evaluates unrelaxed spin-resolved `MC-PDFT` (`ftPBE`, grid level 4, `slab_mode: s1`) once atop the converged `oh_6orb` VB super-cycle (`ΔE_corr = -13.962767 Ha` below $E_{\mathrm{VB}} = -19519.585198\text{ Ha}$; never summed with `PT2`).
- **`QDPT-SOC` spectra (`qdpt_somf`):** `mc_ni2_cas20_12_dz_soc` yields `ΔE_SOC = -0.006402 Ha` (`0 / 582.50 / 649.92 / 906.19 / 958.77 / 1247.20 cm^-1`, `Δμ = -0.614 μ_B` vs. `0.61 ± 0.01 μ_B/atom`), and `mc_ni1_ni12_oh_bath_soc_sz` yields `ΔE_SOC = -0.000678 Ha` (`0 / 65.24 / 1828.90 / 1901.78 / 1937.68 / 1986.92 cm^-1`, `Δμ = +2.127 μ_B`). Its converged active `Ni1` state is exported as lossless schema `2.0` (`data/showcase/states/ni_bulk_multi_config_oh_bath_sz.json`, `net_spin = +2.000000`, `28.000000e`, all 11 Spectator Library admission gates passed, `tier = "standard"`).

#### Companion Provenance Diagnostics (`provenance.multi_valence_config_ci`)

| Diagnostic | Key Result |
| :--- | :--- |
| L-BOVB radial breathing leg (`ni_atom`) | `SZ`: `0.000 eV` shift (zero radial DOF; `d9s1 - d8s2 = 20.892 eV`); `DZ`: **`-1.827 eV`** shift (`3.159 → 1.332 eV`; `d9s1` `ΔE_breath = -67.134 mHa`, `Δ⟨r⟩_3d = +0.0243 Bohr`; `d10s0` `ΔE_breath = -224.518 mHa`, `Δ⟨r⟩_3d = +0.0466 Bohr`) |
| Atomic NIST Ni ${}^3F_{4,3,2}$ `QDPT-SOC` oracle | `SZ`: `0 / 822.85 / 1416.38 cm^-1` (deg `[9, 7, 5]`, Landé ratio `1.7213`); `DZ`: **`0 / 1197.60 / 2029.63 cm^-1`** (deg `[9, 7, 5]`, Landé ratio `1.6947`; NIST ref `0 / 1332.16 / 2216.55 cm^-1`) |
| $\mathrm{Ni}_4$ restricted-config guardrail (`2S_z = 0`) | Full `CAS(40e, 24o)` = `112,996,225` dets vs. `(h<=2, q<=1)` = `26,145,126` (exceeds `1,000,000` guardrail) vs. `(h<=1, q<=0)` = `54,691` |

!!! note "Honest Finite-Cluster & Minimal-Basis Gap Disclosure"
    All multi-`valence_config` CI rungs are pure first-principles predictions with zero empirical tuning toward `0.61 ± 0.01 μ_B/atom`. Open boundary conditions ($\mathrm{Ni}_1/\mathrm{Ni}_{12}$ cuboctahedron; $\mathrm{Ni}_2$ dimer), minimal `SZ` basis on the embedded `oh_6orb` super-cycle (zero $3d$ radial breathing vs. `-1.827 eV` at `DZ`), and discrete $2S_z$ quantization on small clusters leave a measurable gap relative to periodic itinerant FCC bulk nickel. Full `DZ_mixed` (`DZ` active `Ni1` / `SZ` spectators) `oh_6orb` with `QDPT-SOC` is deferred to overnight/GCP compute.

---

## Try It: Live Compromise Lane & Compromise Card

Running `oo_mc_pdft_strict_dzp_mixed` on $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ takes `387.9 s` (`~6.5 min` at `THREADS=1`), and the `SZ` embedded deck (`l0_strict_1c_sz`) takes `208.2 s`. For fast interactive verification (`< 10 s` locally), pair the canonical $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ `l0_strict_1c` deck with the all-active $\mathrm{Ni}_2$ `SZP` FM/AFM companion.

!!! warning "Compromise Card — Live Local Lane (`l0_strict_1c_sz` / $\mathrm{Ni}_2$ `SZP`) vs. Pre-Baked Best (`oo_mc_pdft_strict_dzp_mixed`)"
    - **Pre-baked best:** `oo_mc_pdft_strict_dzp_mixed` (`DZP_mixed/STO-6G`, `ftPBE`, **grid level 4**, `mask_hops=0`, `387.9 s` at `THREADS=1`).
    - **What is dropped in the live local lane:** Active Ni $4p/3d$ polarization (`SZ` vs. `DZP_mixed`) and dynamic correlation (`ftPBE` MC-PDFT, grid level 4); in the `< 10 s` $\mathrm{Ni}_2$ `SZP` companion, the 12-atom bulk cage is reduced to a 2-atom dimer.
    - **Runtime & memory:** `~4–7 s` for $\mathrm{Ni}_2$ `SZP` FM/AFM (`208 s` for embedded $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ `SZ`), `< 250 MB` RAM (`THREADS=1`).
    - **Gated cloud / overnight lane:** Full `DZ` (`390` AOs) and full `DZP` (`429` AOs) Track B `memmap` single points on $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ (`45–180 min`, `<= 4 GB` RSS).
    - **Supported claim:** Verifies the `exact_backprojected` localized $3d^8 4s^2$ electronic structure, FM vs. AFM spin ordering, and virial ratio on all-active clusters — **not** periodic bulk cohesive energy or itinerant band magnetism (**TM-C1**–**TM-C7**, approved).

Run the canonical `Ni13_bulk_localized_vb.yaml` deck with the `l0_strict_1c` preset in Python (or swap in the `< 5 s` $\mathrm{Ni}_2$ dimer builder for an interactive check):

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

deck = CalculationDeck.from_yaml(
    Path("examples/Ni13_bulk_localized_vb.yaml").read_text(encoding="utf-8")
)
applied = apply_preset(deck, "l0_strict_1c", extra_overrides={"domain_mode": "custom"})
print("Preset:", applied.preset.name, "| Basis:", applied.deck.control.default_basis)
```

---

## Interpretability: FM vs. AFM Spin Coupling, Priced Localization & Size Series

### 1. Explicit FM vs. AFM Ordering (`TM-C6`)

| System & Method | FM Energy (Ha, `1` det) | AFM Energy (Ha) | $\Delta E(\mathrm{AFM} - \mathrm{FM})$ (mHa / eV) | Preferred |
| :--- | ---: | ---: | ---: | :---: |
| $\mathrm{Ni}_2$ `SZP` bare VB (`CAS(4,4)`, `36` dets AFM) | $-3003.661706$ | $-3003.694389$ | $-32.683\text{ mHa}$ ($-0.889\text{ eV}$) | AFM |
| $\mathrm{Ni}_2$ `SZP` `MC-PDFT` (`ftPBE`, grid 4) | $-3006.769713$ | $-3006.817285$ | $-47.572\text{ mHa}$ ($-1.294\text{ eV}$) | AFM |
| $\mathrm{Ni}_2$ `SZP` `PT2` (mutually exclusive) | $-3003.697782$ | $-3003.735062$ | $-37.279\text{ mHa}$ ($-1.014\text{ eV}$) | AFM |
| $\mathrm{Ni}_4/\mathrm{Ni}_9$ `SZ` bare VB (`CAS(8,8)`, `4{,}900` dets AFM) | $-19498.727636$ | $-19498.727701$ | $-0.066\text{ mHa}$ ($-0.002\text{ eV}$) | AFM (near-degenerate) |

In the localized integer-spin $3d^8 4s^2$ model, every active Ni carries $2.0\,\mu_B$ in FM (net $0$ in AFM), whereas bulk FCC Ni is an itinerant ferromagnet ($0.616 \pm 0.002\,\mu_B/\mathrm{atom}$, Danan et al. 1968). On the embedded 4-atom plaquette, FM and AFM are nearly degenerate ($-0.066\text{ mHa}$).

### 2. Priced Localization on $\mathrm{Ni}_2$ (`SZP/STO-6G`, FM, $R_{\mathrm{NN}} = 4.710\text{ Bohr}$)

| Regime | $E_{\mathrm{VB}}$ (Ha) | VB Price vs. Delocalized (mHa) | $E_{\mathrm{MC\text{-}PDFT}}$ (Ha, grid 4) | MC-PDFT Price (mHa) |
| :--- | ---: | ---: | ---: | ---: |
| `strict_1c` | $-3003.661706$ | $+112.388$ | $-3006.769652$ | $+124.933$ |
| `bond_local` | $-3003.719580$ | $+54.514$ | $-3006.842592$ | $+51.993$ |
| `delocalized` (`OO-CAS`) | $-3003.774094$ | $0.000$ | $-3006.894585$ | $0.000$ |

### 3. Empirical Size Series (`SZ/STO-6G`, Measured Wall Time) & `STO-6G` vs. `STO-8G` Check

| Cluster | Active / Spec | `nao_full` | $E_{\mathrm{VB}}$ (Ha) | Virial $-V/T$ | Wall (s) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| $\mathrm{Ni}_1$ isolated | `1 / 0` | $15$ | $-1501.716823$ | $2.0001$ | $1.5$ |
| $\mathrm{Ni}_2$ (all-active) | `2 / 0` | $30$ | $-3003.353141$ | $2.0001$ | $1.6$ |
| $\mathrm{Ni}_5$ (all-active) | `5 / 0` | $75$ | $-7508.002740$ | $1.9999$ | $20.9$ |
| $\mathrm{Ni}_1/\mathrm{Ni}_{12}$ (embedded) | `1 / 12` | $195$ | $-19491.418567$ | $13.9800^*$ | $181.9$ |

*$^*$ All-active clusters ($\mathrm{Ni}_1$, $\mathrm{Ni}_2$, $\mathrm{Ni}_5$) satisfy $-V/T = 2.000 \pm 0.001$; in `exact_backprojected`, the embedded total energy carries the frozen spectator core/valence energy offset so raw total $-V/T$ is not a free-molecule virial ratio.*

- **`STO-6G` vs. `STO-8G` sensitivity (`TM-C7`):** On $\mathrm{Ni}_2$ `SZP`, switching from `STO-6G` to `STO-8G` shifts the binding energy by only `+0.00038 eV` (`-2.05096` vs. `-2.05058 eV`).
- **1D lattice scan (`TM-C5`):** Isotropic scaling on $\mathrm{Ni}_2$ `SZP` (`scale = 0.92..1.08`) is convex with parabolic minimum outside the bracket ($a_0 \approx 7.67\text{ Bohr}$ bare VB, $7.63\text{ Bohr}$ MC-PDFT), reflecting finite-dimer $3d^8 4s^2$ repulsion relative to periodic FCC bulk ($6.659\text{ Bohr}$).

---

## Approved Compromise Register (`TM-C1`–`TM-C7`)

| ID | Compromise | Quantitative Bound in `bulk_ni_showcase.json` |
| :--- | :--- | :--- |
| **TM-C1** | Local basis truncation (`SZ → SZP_mixed → DZP_mixed`); full `DZ`/`DZP` gated on GCP/memmap | Full `SZ → SZP_mixed → DZP_mixed` ladder recorded |
| **TM-C2** | Finite embedded cluster (open BCs, `exact_backprojected`), not periodic PBC *(updated: additive super-cycle rungs eliminate the frozen atomic ROHF spectator mismatch and price $\Delta E_{\mathrm{super}}$; open BCs remain)* | Size series $\mathrm{Ni}_1 \to \mathrm{Ni}_2 \to \mathrm{Ni}_5 \to \mathrm{Ni}_1/\mathrm{Ni}_{12}$ + 3 super-cycle rungs (`ΔE_super = -28.238 Ha` at `SZ`) |
| **TM-C3** | `2` active + `4` inactive valence orbitals/Ni (`[Ar]` core frozen) | Bare VB vs. `MC-PDFT` (`ftPBE`) vs. mutually exclusive `PT2` |
| **TM-C4** | Unrelaxed `MC-PDFT` + `OO-MC-PDFT` + mutually exclusive `PT2`/`OO-PT2` (never summed) | All 10 embedded rungs converged with exact EDA sum rule |
| **TM-C5** | Frozen FCC substrate geometry ($a_0 = 6.661\text{ Bohr}$, $R_{\mathrm{NN}} = 4.710\text{ Bohr}$) | 1D isotropic lattice scan on $\mathrm{Ni}_2$ `SZP` |
| **TM-C6** | Localized integer-spin $3d^8 4s^2$ (`2.0 μ_B/Ni`) vs. itinerant `0.616 ± 0.002 μ_B` | Explicit FM vs. AFM on $\mathrm{Ni}_2$ (`36` dets) and $\mathrm{Ni}_4/\mathrm{Ni}_9$ (`4{,}900` dets) |
| **TM-C7** | `STO-6G` expansion & non-relativistic Hamiltonian | `STO-6G` vs. `STO-8G` $\Delta E_{\mathrm{bind}} = 0.00038\text{ eV}$ on $\mathrm{Ni}_2$ `SZP` |

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/ni13.yaml` and `data/ni_bulk_embedded.json` for historical reference only) produced an unbound `-17.56 eV/atom` repulsion relative to isolated Ni and is retired from the localized-VB showcase ladder. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
