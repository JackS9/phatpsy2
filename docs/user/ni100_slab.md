# Clean $\mathrm{Ni}(100)$ Surface Plaquette ($\mathrm{Ni}_4/\mathrm{Ni}_9$): Embedded Slab Showcase

The clean $\mathrm{Ni}(100)$ surface is modeled in PHATPSY 2.0 as a **finite embedded 13-atom FCC(100) plaquette**: $4$ active surface Ni atoms (`Ni1`–`Ni4`) embedded inside $9$ frozen spectator Ni atoms ($1$ second-layer hollow atom `Ni5` + $8$ lateral first-layer border atoms `Ni6`–`Ni13`, $R_{\mathrm{NN}} = 4.710\text{ Bohr}$, interlayer spacing $d_0 = 3.330473\text{ Bohr}$). This geometry is identical to the clean reference substrate used in the $\mathrm{CO}/\mathrm{Ni}(100)$ and $\mathrm{NO}/\mathrm{Ni}(100)$ chemisorption studies, with zero heritage state files (`exact_backprojected`, `STO-6G`).

!!! warning "Finite Embedded Plaquette — Not a Periodic Slab"
    PHATPSY 2.0 solves a **finite embedded plaquette with open boundary conditions** (`exact_backprojected`), **not** a periodic slab with $k$-points or Ewald summation. Consequently:
    - Periodic surface energy $\gamma_{(100)}$ (`2.45 J/m^2` periodic DFT; `2.38 J/m^2` polycrystalline expt) **cannot** be equated directly to finite-cluster total energies without edge-atom cancellation (**TM-C2**).
    - Finite-cluster vertical ionization potential $\mathrm{IP}(N)$ (`4.341 eV` bare VB, `2.502 eV` MC-PDFT at `SZ`) is **not** equal to the periodic single-crystal work function $\Phi_{(100)} = 5.22 \pm 0.04\text{ eV}$ due to the classical $\sim e^2/(2R)$ image-charge offset (**TM-C2**).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **Clean Ni4/Ni9(100) Embedded Surface Plaquette (Localized VB)** under **Tutorial Examples** in the **1. Deck Editor** dropdown, select a preset (`l0_strict_1c` for the live `SZ` lane or inspect pre-baked `SZP_mixed`/`DZP_mixed` rungs), and run on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Science-only canonical YAML deck ($\mathrm{Ni}_4/\mathrm{Ni}_9$, FM `net_spin: 8`, frozen baseline) | `examples/Ni100_slab_localized_vb.yaml` |
| Companion super-cycle YAML deck (`Ni6..Ni13` `equivalent_to` `Ni1..Ni4`, bulk-seeded `Ni5`) | `examples/Ni100_slab_super_cycle_localized_vb.yaml` |
| Converged Clean $\mathrm{Ni}(100)$ surface `SZ` embedded state export (`15a / 13b`) | `data/showcase/states/ni100_slab_surface_super_cycle_sz.json` |
| Unified showcase ladder dataset (12 frozen baseline + 2 super-cycle rungs + diagnostics) | `data/showcase/ni100_slab_showcase.json` |
| Standalone showcase dataset generator | `tools/generate_ni100_slab_showcase.py` |
| Sourced experimental benchmarks (schema 2.0) | `data/validation_baselines/experimental_benchmarks.json` |
| Read-first Jupyter notebook (JupyterLite, no Pyodide) | `notebooks/06_Ni100_clean_slab.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=06_Ni100_clean_slab.ipynb) |
| Automated dataset & console regression tests | `tests/test_tm_stage_c_bulk_ni_datasets.py`, `tests/test_tm_console_registration.py` |

---

## See It: Pre-Baked Top Rungs vs. Sourced Experimental Benchmarks

All numbers below are read directly from `data/showcase/ni100_slab_showcase.json` and `data/validation_baselines/experimental_benchmarks.json`.

### Sourced Experimental Clean $\mathrm{Ni}(100)$ Benchmarks (`experimental_benchmarks.json`, Schema 2.0)

| Observable | Value | Uncertainty & Status | Temperature / Definition | Primary Source |
| :--- | ---: | :--- | :--- | :--- |
| Work function $\Phi_{(100)}$ | $5.22\text{ eV}$ | $\pm 0.04\text{ eV}$ (**verified**) | UHV photoelectric / Kelvin probe at $T \approx 298\text{ K}$ (distinct from finite-cluster IP) | Baker et al., *Surf. Sci.* **24**, 572 (1971); Michaelson (1977); Derry et al. (2015) |
| Interlayer relaxation $\Delta d_{12}/d_0$ | $-1.0\%$ | $\pm 1.0\%$ (**verified**) | Quantitative LEED / MEIS at $T \approx 300\text{ K}$ (bulk $d_0 = 1.762\text{ Å} = 3.330\text{ Bohr}$; slight inward contraction) | Oed et al. (1989); Frenken et al. (1983); Demuth et al. (1975) |
| Surface energy $\gamma_{(100)}$ | $2.45\text{ J/m}^2$ | No expt facet uncertainty (`sourced_no_uncertainty_in_compilation`) | Periodic DFT (FCD-LMTO, $0\text{ K}$) facet-specific oracle; polycrystalline liquid-tension expt `2.00–2.38 J/m^2` | Vitos et al., *Surf. Sci.* **411**, 186 (1998) |

### Full Embedded $\mathrm{Ni}_4/\mathrm{Ni}_9(100)$ Frozen Baseline Ladder (`data/showcase/ni100_slab_showcase.json`)

All 12 rungs below are labeled **`spectator_treatment: "frozen_baseline"`**, converge cleanly (`converged = True`), preserve the exact EDA sum rule (`residual <= 3.6e-12 Ha`), and treat **MC-PDFT** (`ftPBE`, **grid level 4**) and **pair-domain PT2** as mutually exclusive correlation channels (**never summed**).

| Rung | Basis | Domain / Method | Status (`stop_reason`) | $E_{\mathrm{total}}$ (Ha) | $\Delta E_{\mathrm{corr}}$ (mHa) | Wall (s) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `l0_strict_1c_sz` | `SZ` | `strict_1c`, bare VB | converged (`g = 0.0`) | $-19498.727636$ | $0.000$ | $211.9$ |
| `lvb_bond_local_sz` | `SZ` | `bond_local`, bare VB | converged (`g = 1.0e-8`) | $-19498.727636$ | $0.000$ | $72.8$ |
| `oo_cas_sz` | `SZ` | `delocalized` (`OO-CAS`) | converged (`g = 0.0`) | $-19498.730064$ | $0.000$ | $66.9$ |
| `mc_pdft_sz` | `SZ` | `MC-PDFT` (`ftPBE`, grid 4) | converged (`g = 0.0`) | $-19512.609728$ | $-13882.092$ | $256.2$ |
| `oo_mc_pdft_strict_sz` | `SZ` | `OO-MC-PDFT` strict (grid 4, `mask_hops=0`) | converged (`g = 7.45e-5`) | $-19512.609790$ | $-13882.154$ | $109.1$ |
| `oo_mc_pdft_1hop_sz` | `SZ` | `OO-MC-PDFT` 1-hop (grid 4, `mask_hops=1`) | converged (`g = 1.52e-4`) | $-19512.614421$ | $-13884.358$ | $128.0$ |
| `pt2_sz` | `SZ` | `PT2` (mutually exclusive) | converged (`g = 0.0`) | $-19498.729705$ | $-2.069$ | $58.0$ |
| `oo_pt2_sz` | `SZ` | `OO-PT2` (mutually exclusive) | converged (`g = 9.83e-4`) | $-19498.729707$ | $-2.071$ | $155.4$ |
| `lvb_szp_mixed` | `SZP_mixed` | `strict_1c`, bare VB | converged (`g = 1.0e-8`) | $-19499.441539$ | $0.000$ | $364.6$ |
| **`mc_pdft_szp_mixed`** | `SZP_mixed` | **`MC-PDFT` (`ftPBE`, grid 4)** | **converged** (`g = 1.0e-8`) | **$-19513.451443$** | **$-14009.905$** | **$495.6$** |
| `pt2_szp_mixed` | `SZP_mixed` | `PT2` (mutually exclusive) | converged (`g = 1.0e-8`) | $-19499.492918$ | $-51.379$ | $245.5$ |
| `lvb_dzp_mixed` | `DZP_mixed` | `strict_1c`, bare VB | converged (`g = 0.0`) | $-19515.789748$ | $0.000$ | $2945.3$ |

### Spectator-Atom Equivalence Super-Cycle & $\Delta E_{\mathrm{super}}$ Pricing

Two additive matched-basis `SZ` super-cycle rungs (`examples/Ni100_slab_super_cycle_localized_vb.yaml`) map the 8 lateral first-layer border spectators (`Ni6..Ni13`, $z = 0$) by pure surface lattice translation onto their matching active surface corners (`Ni1..Ni4`: `Ni6,Ni10 -> Ni1`, `Ni8,Ni11 -> Ni2`, `Ni9,Ni13 -> Ni3`, `Ni7,Ni12 -> Ni4`), while subsurface hollow `Ni5` ($z = -3.330473\text{ Bohr}$) is held `fixed_state: true` seeded from the converged Bulk Ni `SZ` state (`data/showcase/states/ni_bulk_super_cycle_sz.json`) rather than copying undercoordinated surface atoms.

!!! note "Non-Variational Outer Fixed-Point Iteration"
    Each inner VB solve is variational at fixed spectator orbitals and projector, whereas the outer super-cycle is a **non-variational fixed-point iteration** (`variational_status: "non_variational_outer_fixed_point"`). All four active corners retain identical Löwdin electron counts (`Ni1..Ni4 = 28.000284e` each), confirming preserved $C_{4v}$ equivalence.

| Rung | Basis | Correlation | Outer Cycles (`stop_reason`) | $E_{\mathrm{super}}$ (Ha) | $\Delta E_{\mathrm{super}}$ (Ha / eV) | $\Delta E_{\mathrm{env}}$ (Ha) | Full-Cluster $-V/T$ | Wall (s) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`sc_l0_strict_1c_sz`** | `SZ` | none | `18` (`converged`) | **$-19520.774551$** | **$-22.046915$** (`-599.927`) | $-18.824446$ | `1.999954` | $344.9$ |
| `sc_mc_pdft_sz` | `SZ` | `mc_pdft` (`ftPBE`, grid 4) | `18` (`converged`) | $-19534.566084$ | $-21.956356$ (`-597.463`) | $-18.824446$ | `1.999954` | $411.8$ |

- The converged `sc_l0_strict_1c_sz` surface state (`Ni1`: `15.000000α / 13.000000β = 28.000000e`) is exported to `data/showcase/states/ni100_slab_surface_super_cycle_sz.json` to seed the $\mathrm{CO}/\mathrm{Ni}(100)$ clean-slab-seeded frozen-spectator rungs with zero adsorbate polarization bleed.
- On `sc_mc_pdft_sz`, `MC-PDFT` (`ftPBE`, grid level 4) is evaluated **once** atop the VB-converged super-cycle state using spin-resolved spectator densities (`ΔE_corr = -13791.533 mHa`, exact EDA sum rule).

---

## Try It: Live Compromise Lane & Compromise Card

!!! warning "Compromise Card — Live Local Lane (`l0_strict_1c_sz` / $\mathrm{Ni}_2$ `SZ`) vs. Pre-Baked Best (`mc_pdft_szp_mixed`)"
    - **Pre-baked best:** `mc_pdft_szp_mixed` (`SZP_mixed/STO-6G`, `ftPBE`, **grid level 4**, `495.6 s` at `THREADS=1`), accompanied by `lvb_dzp_mixed` (`2945.3 s`).
    - **What is dropped in the live local lane:** Active Ni $4p/3d$ polarization (`SZ` vs. `SZP_mixed`/`DZP_mixed`) and dynamic correlation (`ftPBE` MC-PDFT, grid level 4); in the `< 5 s` $\mathrm{Ni}_2$ `SZ` companion, the 13-atom plaquette is reduced to a 2-atom dimer.
    - **Runtime & memory:** `< 5 s` for $\mathrm{Ni}_2$ `SZ` FM/AFM (`211.9 s` for full $\mathrm{Ni}_4/\mathrm{Ni}_9$ `SZ`), `< 250 MB` RAM (`THREADS=1`).
    - **Gated cloud / overnight lane:** Full `DZ` (`390` AOs) Track B `memmap` single point on $\mathrm{Ni}_4/\mathrm{Ni}_9(100)$ (`1.5–2.5 hr`, `<= 4 GB` RSS).
    - **Supported claim:** Verifies the clean $\mathrm{Ni}_4/\mathrm{Ni}_9(100)$ reference plaquette, priced localization, 1-hop tail budget, and FM vs. AFM coupling — **not** periodic $\gamma_{(100)}$ or $\Phi_{(100)}$ (**TM-C1**–**TM-C7**, approved).

Load the canonical deck and apply the `l0_strict_1c` preset in Python:

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

deck = CalculationDeck.from_yaml(
    Path("examples/Ni100_slab_localized_vb.yaml").read_text(encoding="utf-8")
)
applied = apply_preset(deck, "l0_strict_1c", extra_overrides={"domain_mode": "custom"})
print("Preset:", applied.preset.name, "| Basis:", applied.deck.control.default_basis)
```

---

## Interpretability: Priced Localization, 1-Hop Tails, FM vs. AFM & Surface Probes

1. **Priced localization (`SZ` on $\mathrm{Ni}_4/\mathrm{Ni}_9$):**
   - `strict_1c` / `bond_local` vs. delocalized `oo_cas_sz`: **`+2.4279 mHa`** (`-19498.727636` vs. `-19498.730064 Ha`).
   - Expanding `OO-MC-PDFT` (`ftPBE`, grid level 4) from strict (`mask_hops=0`) to 1-hop (`mask_hops=1`) lowers energy by **`-4.6317 mHa`** (`-19512.609790` → `-19512.614421 Ha`) with compact 1-hop tail weights well below the `0.15` budget: `mean_tail_weight_valence = 0.007585`, `max_tail_weight_valence = 0.045076`, `mean_tail_weight_active = 0.000043`, `max_tail_weight_active = 0.000050` (`exceeds_015_budget = False`).
   - Becke EDA separates active plaquette `E_ot(Ni4) = -255.123301 Ha` from spectators `E_ot(Ni9) = -596.354229 Ha` at `oo_mc_pdft_1hop_sz`.
2. **FM vs. AFM spin ordering (`CAS(8,8)`, `4{,}900` dets AFM on $\mathrm{Ni}_4/\mathrm{Ni}_9$ `SZ`):**
   - Bare VB: $\Delta E(\mathrm{AFM} - \mathrm{FM}) = -0.0656\text{ mHa}$ (`-0.00179 eV`).
   - `MC-PDFT` (`ftPBE`, grid level 4): $\Delta E(\mathrm{AFM} - \mathrm{FM}) = -0.1210\text{ mHa}$ (`-0.00329 eV`).
3. **Vertical cluster IP vs. periodic work function (`SZ`, `TM-C2`):**
   - $\mathrm{IP}(\mathrm{Ni}_4/\mathrm{Ni}_9) = E(\text{cation}) - E(\text{neutral}) = \mathbf{4.341\text{ eV}}$ (bare VB) and $\mathbf{2.5015\text{ eV}}$ (`MC-PDFT`), compared against periodic UHV $\Phi_{(100)} = 5.22 \pm 0.04\text{ eV}$ — illustrating the finite-cluster image-charge offset rather than equating cluster IP to $\Phi_{(100)}$.
4. **Top-layer $z$-relaxation scan (`SZ`, $\Delta d_{12}/d_0 \in [-6\%, +6\%]$, `TM-C5`):**
   - Shifting only the 4 active surface Ni atoms while holding the 8 lateral surface spectators and subsurface `Ni5` fixed gives a monotonic energy decrease toward $+6\%$ (`-19498.718514 → -19498.738034 Ha` bare VB; `-19512.601871 → -19512.618453 Ha` MC-PDFT; `minimum_in_bracket = False`), directly quantifying why frozen lateral spectators prevent an unperturbed periodic interlayer contraction (`-1.0 ± 1.0%` expt).

---

## Approved Compromise Register (`TM-C1`–`TM-C7`)

All seven compromises (**TM-C1** basis truncation `SZ → SZP_mixed → DZP_mixed`, **TM-C2** finite embedded plaquette vs. periodic slab — updated to note that additive super-cycle rungs eliminate the frozen atomic ROHF spectator mismatch and price $\Delta E_{\mathrm{super}} = -22.047\text{ Ha}$ at `SZ` while open BCs remain, **TM-C3** `2` active + `4` inactive orbitals/Ni with frozen `[Ar]` cores, **TM-C4** mutually exclusive `MC-PDFT` vs. `PT2` never summed, **TM-C5** frozen FCC bulk lattice with 1D $z$-relaxation bound, **TM-C6** localized `2.0 μ_B/Ni` FM + explicit `4{,}900`-det AFM check, and **TM-C7** `STO-6G` non-relativistic Hamiltonian) are approved and bounded directly in `data/showcase/ni100_slab_showcase.json`.

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/ni16_100.yaml`, `examples/ni_100_slab.yaml`, `examples/ni9.yaml`, `examples/ni9_100.yaml`, and `data/ni_{surf,sub}_embedded.json` for historical reference only) yielded an unphysical `5.49 eV` surface core-level shift (`0.20–0.60 eV` expt) and is retired from the localized-VB showcase ladder. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
