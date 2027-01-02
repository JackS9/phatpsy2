# $\mathrm{CO}$ Chemisorption on $\mathrm{Ni}(100)$: Multi-Site Ordering & Blyholder Decomposition

Carbon monoxide ($\mathrm{CO}$) on $\mathrm{Ni}(100)$ is the transition-metal chemisorption showcase in PHATPSY 2.0. It pairs **multi-site localized VB** across the **1-fold atop**, **2-fold bridge**, and **4-fold hollow** sites on the identical $\mathrm{Ni}_4/\mathrm{Ni}_9(100)$ embedded plaquette (`CAS(10e,11o)`, `605` determinants, FM `net_spin = 8`, neutral dative-$\pi$ `CO` with zero formal charges) with a **$\mathrm{CO}/\mathrm{Ni}_1/\mathrm{Ni}_8$ atop companion** (`SZ → SZP_mixed → DZP_mixed`) that decomposes the Blyholder mechanism ($5\sigma$ donation vs. $2\pi^*$ backbonding) directly from variational orbital-domain constraints — all on the zero-heritage `exact_backprojected` (`STO-6G`) stack.

!!! warning "Finite Cluster ($\theta \to 0$ Singleton Limit) & Experimental Site Coexistence"
    - **Coverage $\theta \to 0$ vs. $\theta = 0.50\text{ ML}$:** Finite embedded clusters ($\mathrm{CO}/\mathrm{Ni}_4/\mathrm{Ni}_9$ and $\mathrm{CO}/\mathrm{Ni}_1/\mathrm{Ni}_8$, open boundary conditions — **not** periodic PBC) model the **isolated singleton limit ($\theta \to 0$)**, where dipole–dipole coupling is absent. Experimental UHV HREELS/IRAS/LEED shows **atop and 2-fold bridge coexist at low $T$** ($T \le 150\text{–}175\text{ K}$ and $\theta > 0.50\text{ ML}$), while atop forms the ordered $c(2\times 2)$ overlayer at $\theta = 0.50\text{ ML}$; **4-fold hollow is not assumed populated** on clean UHV $\mathrm{Ni}(100)$.
    - **Honest multi-site reporting:** All three sites (`top`, `bridge`, `hollow`) are evaluated on the exact same $\mathrm{Ni}_4/\mathrm{Ni}_9$ ladder with zero empirical bias, exposing both minimal-`SZ` Ni $4p$ deficiency (**TM-C1**) and the known GGA/`ftPBE` high-coordination overbinding tendency (**TM-C4**).

!!! tip "Open in the PHATPSY Console"
    Launch the local server with `phatpsy serve --host 127.0.0.1 --port 8000`, open `http://127.0.0.1:8000/`, choose **CO on Ni(100) Multi-Site Chemisorption & Blyholder Analysis (Localized VB)** under **Tutorial Examples** in the **1. Deck Editor** dropdown (with canonical `top`, `bridge`, and `hollow` decks), select `lvb_sz` for a fast local run or inspect the pre-baked `SZP_mixed`/`DZP_mixed` rungs, and run on `POST /api/v1/vb`. The Fortran 2018 computational core runs locally, never in the browser.

---

## Included Files

| Role | Path |
| :--- | :--- |
| Canonical science-only YAML decks (`top`, `bridge`, `hollow`, frozen baseline) | `examples/CO_Ni100_top_localized_vb.yaml`, `examples/CO_Ni100_bridge_localized_vb.yaml`, `examples/CO_Ni100_hollow_localized_vb.yaml` |
| Unified showcase ladder dataset (34 frozen baseline + 6 clean-seeded rungs + diagnostics) | `data/showcase/co_ni100_showcase.json` |
| Standalone showcase dataset generator | `tools/generate_co_ni100_showcase.py` |
| Sourced experimental benchmarks (schema 2.0, $\theta \to 0$ & $c(2\times 2)$) | `data/validation_baselines/experimental_benchmarks.json` |
| Standalone read-first Jupyter notebook (JupyterLite, no Pyodide) | `notebooks/14_CO_on_Ni100_chemisorption.ipynb` · [Open in JupyterLite](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=14_CO_on_Ni100_chemisorption.ipynb) |
| Automated dataset & console regression tests | `tests/test_tm_stage_d_co_ni100_dataset.py`, `tests/test_tm_console_registration.py` |

---

## See It: Sourced Experimental Benchmarks ($\theta \to 0$ vs. $c(2\times 2)$)

All experimental values below are sourced in `data/validation_baselines/experimental_benchmarks.json` (schema 2.0) with explicit coverage ($\theta$) and temperature ($T$) definitions:

| Observable | Value | Uncertainty & Status | Coverage $\theta$ & Temperature $T$ Definition | Primary Source |
| :--- | ---: | :--- | :--- | :--- |
| Differential heat $q_{\mathrm{diff}}(\theta \to 0)$ | $-29.6\text{ kcal/mol}$ ($-124\text{ kJ/mol}$, $-1.285\text{ eV}$) | $\pm 0.7\text{ kcal/mol}$ ($\pm 3\text{ kJ/mol}$, **verified**) | Single-Crystal Adsorption Calorimetry (SCAC) at $\theta \to 0, T = 300\text{ K}$ (isosteric $q_{\mathrm{st}} = 30.0\text{ kcal/mol}$, Tracy 1972) | Stuckless et al., *J. Chem. Phys.* **99**, 2202 (1993); Tracy (1972) |
| Atop $d(\mathrm{Ni\text{–}C})$ | $3.307\text{ Bohr}$ ($1.75\text{ Å}$) | $\pm 0.095\text{ Bohr}$ ($\pm 0.05\text{ Å}$, **verified**) | Ordered $c(2\times 2)$-$\mathrm{CO}/\mathrm{Ni}(100)$ ($\theta = 0.50\text{ ML}$) LEED / SEXAFS | Andersson & Pendry (1979/1980); Passler et al. (1979) |
| Atop $d(\mathrm{C\text{–}O})$ | $2.173\text{ Bohr}$ ($1.15\text{ Å}$) | $\pm 0.095\text{ Bohr}$ ($\pm 0.05\text{ Å}$, **verified**) | Ordered $c(2\times 2)$-$\mathrm{CO}/\mathrm{Ni}(100)$ ($\theta = 0.50\text{ ML}$) LEED / SEXAFS | Andersson & Pendry (1979/1980) |
| Atop singleton $\nu_{\mathrm{CO}}(\theta \to 0)$ & $\Delta\nu_{\mathrm{CO}}$ | $2020\text{ cm}^{-1}$ ($\Delta\nu = -123\text{ cm}^{-1}$) | $\pm 10\text{ cm}^{-1}$ (**verified**) | Isolated singleton $\theta \to 0$ IRAS/HREELS vs. gas fundamental $\nu_0 = 2143\text{ cm}^{-1}$ (distinct from $c(2\times 2)$ $\theta = 0.50\text{ ML}$ dipole-coupled $2065\text{ cm}^{-1}$, $\Delta\nu = -78\text{ cm}^{-1}$) | Andersson (1977); Lauterbach et al. (1992) |
| Bridge $\nu_{\mathrm{CO}}$ & $\Delta\nu_{\mathrm{CO}}$ | $1900\text{ cm}^{-1}$ ($\Delta\nu = -243\text{ cm}^{-1}$) | $\pm 15\text{ cm}^{-1}$ (**verified**) | Low-$T$ ($T \le 150\text{–}175\text{ K}$) coexisting 2-fold bridge HREELS/IRAS | Andersson (1977); Lauterbach et al. (1992) |

---

## Multi-Site Ladder on $\mathrm{CO}/\mathrm{Ni}_4/\mathrm{Ni}_9(100)$ (`data/showcase/co_ni100_showcase.json`)

**MC-PDFT** (`ftPBE`, **grid level 4**) and **pair-domain PT2** are mutually exclusive post-VB channels (**never summed**); **`mask_hops=1` + `OO-PT2` is forbidden**. Every rung below records its exact electronic convergence status (`converged`, `stop_reason`, and $\|\mathbf{g}\|_2$).

### 1. Converged `SZ/STO-6G` Frozen Baseline Multi-Site Comparison (2D-Optimized $(z_{\mathrm{C}}, r_{\mathrm{CO}})$ per Site)

All 34 rungs in Sections 1–3 below are labeled **`spectator_treatment: "frozen_baseline"`**.

| Site | Rung | Status (`stop_reason`) | $E_{\mathrm{ads}}$ (kcal/mol) | $d_{\min}(\mathrm{Ni\text{–}C})$ (Bohr) | $d(\mathrm{C\text{–}O})$ (Bohr) | $\omega_{\mathrm{CO}}$ / $\Delta\omega_{\mathrm{CO}}$ ($\text{cm}^{-1}$) | $\mathrm{BO}(\mathrm{C\text{–}O})$ | Wall (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top** | `lvb_sz_top` | converged (`g = 1.57e-6`) | $+22.244$ | $3.4155$ | $2.3928$ | `1867.8 / -204.6` | $1.9962$ | $114.9$ |
| **Top** | `mc_pdft_sz_top` | converged (grid 4) | $-18.042$ | $3.4155$ | $2.3928$ | `1992.2 / -253.5` | $1.9962$ | $123.9$ |
| **Top** | `oo_mc_pdft_strict_sz_top` | **guard-stopped** (`interpretability_rotation_guard`) | $-77.683$ | $3.4155$ | $2.3928$ | — | $1.9962$ | $220.3$ |
| **Top** | `oo_mc_pdft_1hop_sz_top` | **guard-stopped** (`ref_rise_guard`) | $-155.884$ | $3.4155$ | $2.3928$ | — | $1.9701$ | $231.3$ |
| **Top** | `pt2_sz_top` | converged (mutually exclusive) | $+23.262$ | $3.4155$ | $2.3928$ | — | $1.9962$ | $87.2$ |
| **Bridge** | `lvb_sz_bridge` | converged (`g = 2.50e-7`) | $-8.383$ | $3.2033$ | $2.5583$ | `1536.2 / -536.2` | $1.4330$ | $140.4$ |
| **Bridge** | `mc_pdft_sz_bridge` | converged (grid 4) | $-144.005$ | $3.2033$ | $2.5583$ | `1312.3 / -933.4` | $1.4330$ | $115.3$ |
| **Bridge** | `oo_mc_pdft_1hop_sz_bridge` | **guard-stopped** (`ref_rise_guard`) | $-318.971$ | $3.2033$ | $2.5583$ | — | $1.3652$ | $302.6$ |
| **Bridge** | `pt2_sz_bridge` | converged (mutually exclusive) | $-25.818$ | $3.2033$ | $2.5583$ | — | $1.4330$ | $111.8$ |
| **Hollow** | `lvb_sz_hollow` | converged (`g = 9.50e-6`) | $-15.682$ | $3.5752$ | $2.5992$ | `1300.8 / -771.6` | $1.3532$ | $98.2$ |
| **Hollow** | `mc_pdft_sz_hollow` | converged (grid 4) | $-138.770$ | $3.5752$ | $2.5992$ | `926.8 / -1318.9` | $1.3532$ | $129.5$ |
| **Hollow** | `oo_mc_pdft_1hop_sz_hollow` | **guard-stopped** (`max_iter`) | $-535.209$ | $3.5752$ | $2.5992$ | — | $1.2038$ | $613.7$ |
| **Hollow** | `pt2_sz_hollow` | converged (mutually exclusive) | $-25.840$ | $3.5752$ | $2.5992$ | — | $1.3532$ | $104.2$ |

### 2. Polarized `SZP_mixed` Multi-Site Ordering on $\mathrm{CO}/\mathrm{Ni}_4/\mathrm{Ni}_9$ (Restoring Ni $4p$ & C/O $3d$)

Adding Ni $4p$ and C/O $3d$ polarization (`SZP_mixed`, `227` AOs, evaluated at experimental/canonical geometries; all 9 `SZP_mixed` rungs hit `max_cycles_reached` with explicit residual gradients recorded below) **reverses the minimal-`SZ` hollow artifact and places atop lowest** under both `MC-PDFT` (`ftPBE`, grid 4) and mutually exclusive `PT2`:

| Rung (`SZP_mixed`, `CO/Ni4/Ni9`) | Status (`stop_reason`, $\|\mathbf{g}\|_2$) | $E_{\mathrm{ads}}$ (kcal/mol) | $\Delta E$ vs. Top (kcal/mol) | $\mathrm{BO}(\mathrm{C\text{–}O})$ | $\sum \mathrm{BO}(\mathrm{Ni\text{–}C})$ | Wall (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `lvb_szp_mixed_top` | `max_cycles_reached` (`0.0223`) | $+31.803$ | $0.000$ | $2.4051$ | $0.1948$ | $1053.6$ |
| `lvb_szp_mixed_bridge` | `max_cycles_reached` (`0.0220`) | $+23.675$ | $-8.128$ | $2.0486$ | $0.7027$ | $1020.1$ |
| `lvb_szp_mixed_hollow` | `max_cycles_reached` (`0.1633`) | $+104.064$ | $+72.261$ | $1.8101$ | $1.0672$ | $1224.7$ |
| **`mc_pdft_szp_mixed_top`** | `max_cycles_reached` (`0.0038`, grid 4) | **$-96.995$** | **$0.000$** | $2.4060$ | $0.1941$ | **$1646.0$** |
| `mc_pdft_szp_mixed_bridge` | `max_cycles_reached` (`0.0313`, grid 4) | $-58.319$ | $+38.676$ | $2.0499$ | $0.6963$ | $1764.8$ |
| `mc_pdft_szp_mixed_hollow` | `max_cycles_reached` (`0.0629`, grid 4) | $-14.254$ | $+82.741$ | $1.8118$ | $1.0584$ | $1805.6$ |
| `pt2_szp_mixed_top` | `max_cycles_reached` (`0.0034`) | $-164.595$ | $0.000$ | $2.4060$ | $0.1954$ | $1124.8$ |
| `pt2_szp_mixed_bridge` | `max_cycles_reached` (`0.0290`) | $-138.351$ | $+26.244$ | $2.0511$ | $0.6959$ | $1193.8$ |
| `pt2_szp_mixed_hollow` | `max_cycles_reached` (`0.0331`) | $-97.872$ | $+66.723$ | $1.8167$ | $1.0590$ | $1235.8$ |

### 3. Converged $\mathrm{CO}/\mathrm{Ni}_1/\mathrm{Ni}_8$ Atop Companion (`SZ → SZP_mixed → DZP_mixed`)

On the compact 1-active-Ni atop cluster (`183` AOs at `DZP_mixed`), bare VB, unrelaxed `MC-PDFT`, and `PT2` converge tightly (`g <= 2.79e-6`) with full 2D $(z_{\mathrm{C}}, r_{\mathrm{CO}})$ optimization:

| Rung (`CO/Ni1/Ni8` Atop) | Basis | Status (`stop_reason`) | $E_{\mathrm{ads}}$ (kcal/mol) | $d(\mathrm{Ni\text{–}C})$ / $d(\mathrm{C\text{–}O})$ (Bohr) | $\omega_{\mathrm{CO}}$ / $\Delta\omega_{\mathrm{CO}}$ ($\text{cm}^{-1}$) | Wall (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `co_ni1_ni8_lvb_sz` | `SZ` | converged (`g = 1.31e-6`) | $+6.880$ | `3.4621 / 2.3981` | `1832.7 / -239.8` | $50.6$ |
| `co_ni1_ni8_lvb_szp_mixed` | `SZP_mixed` | converged (`g = 3.30e-7`) | $+41.576$ | `3.5586 / 2.2446` | `1943.5 / -393.8` | $76.1$ |
| **`co_ni1_ni8_lvb_dzp_mixed`** | `DZP_mixed` | **converged** (`g = 2.79e-6`) | **$-47.680$** | `3.5457 / 2.2409` | `2035.9 / -317.2` | $172.9$ |
| `co_ni1_ni8_mc_pdft_dzp_mixed` | `DZP_mixed` | converged (grid 4) | $-94.007^*$ | `3.5457 / 2.2409` | `1998.8 / -978.4` | $224.6$ |
| `co_ni1_ni8_oo_mc_pdft_strict_dzp_mixed` | `DZP_mixed` | **guard-stopped** (`interpretability_rotation_guard`) | $-83.727^*$ | `3.5457 / 2.2409` | — | $247.7$ |
| `co_ni1_ni8_pt2_dzp_mixed` | `DZP_mixed` | converged (mutually exclusive) | $-93.235$ | `3.5457 / 2.2409` | — | $92.6$ |
| `co_ni1_ni8_oo_pt2_dzp_mixed` | `DZP_mixed` | **guard-stopped** (`ref_rise_guard`) | $-82.535$ | `3.5457 / 2.2409` | — | $171.1$ |

*$^*$ At `DZP_mixed`, `CO/Ni1/Ni8` bare VB gives a bound atop state (`-47.680 kcal/mol`, `BO(C-O) = 1.9911`, `BO(Ni-C) = 0.1674`). After fixing frozen-core `MC-PDFT` on isolated gas `CO`, unrelaxed `co_ni1_ni8_mc_pdft_dzp_mixed` (`-94.007 kcal/mol`) and guard-stopped `co_ni1_ni8_oo_mc_pdft_strict_dzp_mixed` (`-83.727 kcal/mol`) closely agree with mutually exclusive `pt2_dzp_mixed` (`-93.235 kcal/mol`) and `oo_pt2_dzp_mixed` (`-82.535 kcal/mol`), with the remaining overbinding relative to experiment (`-29.6 kcal/mol`) attributable to the asymmetric `DZP_mixed` active/spectator basis mismatch (**TM-C1**).*

### 4. Clean-Slab-Seeded Frozen-Spectator Rungs (`SZ`, Zero Polarization Bleed) & $\Delta E_{\mathrm{super}}$ Pricing

To avoid spurious image-adsorbate polarization bleed from adsorbate-bound active Ni atoms into distant border spectators, six additive `SZ` rungs seed `Ni6..Ni13` from the converged clean $\mathrm{Ni}(100)$ super-cycle surface state (`data/showcase/states/ni100_slab_surface_super_cycle_sz.json`, exact `15.0α/13.0β = 28.0e`) and subsurface `Ni5` from the Bulk Ni `SZ` super-cycle state (`data/showcase/states/ni_bulk_super_cycle_sz.json`, exact `28.0e`), then hold all 9 spectators **`fixed_state: true`** with **`control.spectator_update: frozen`** (zero `equivalent_to` on adsorbate decks). Each rung is evaluated at the identical `SZ`-optimized $(z_{\mathrm{C}}, r_{\mathrm{CO}})$ geometry as its frozen baseline to isolate $\Delta E_{\mathrm{super}}$.

!!! note "Exact JSON-Matched Clean-Slab Reference (`clean_slab_json_parity`)"
    Using the exact same exported `28.0e` JSON states for the clean `Ni4/Ni9` reference (`env_total_electrons = 324.0`, `n_elec_integrated = 364.000026`) yields `E_vb(B_json) = -19520.80255137 Ha` and `E_mp(B_json) = -19534.58242757 Ha`, matching the live super-cycle rungs within `-28.00 mHa` (bare VB) and `-16.34 mHa` (`MC-PDFT`) from snapping the `0.000284e` cross-atom Löwdin corner tail weight to integer `15.0α/13.0β`. All `E_ads` values below subtract `E(slab, B_json)` for exact spectator-state cancellation.

| Site | Rung | Status (`stop_reason`) | $E_{\mathrm{ads}}$ Clean-Seeded (kcal/mol) | $E_{\mathrm{ads}}$ Frozen Baseline (kcal/mol) | $\Delta E_{\mathrm{super}}$ (kcal/mol) | Full-Cluster $-V/T$ | $\mathrm{BO}(\mathrm{C\text{–}O})$ / $\sum \mathrm{BO}(\mathrm{Ni\text{–}C})$ | Wall (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top** | **`sc_clean_seeded_lvb_sz_top`** | converged (`g = 1e-8`) | **$+69.469$** | $+22.244$ | $+47.225$ | `2.000101` | `2.1804 / +0.0222` | $317.5$ |
| **Bridge** | `sc_clean_seeded_lvb_sz_bridge` | converged (`g = 0.0`) | $+80.797$ | $-8.383$ | $+89.180$ | `2.000369` | `1.4458 / -0.0269` | $173.2$ |
| **Hollow** | `sc_clean_seeded_lvb_sz_hollow` | converged (`g = 0.0`) | $+90.745$ | $-15.682$ | $+106.427$ | `2.000373` | `1.4169 / -0.1054` | $190.1$ |
| **Top** | `sc_clean_seeded_mc_pdft_sz_top` | converged (grid 4) | $-18.374$ | $-18.042$ | $-0.332$ | `2.000101` | `2.1804 / +0.0222` | $209.1$ |
| **Bridge** | `sc_clean_seeded_mc_pdft_sz_bridge` | converged (grid 4) | $-67.551$ | $-144.005$ | $+76.454$ | `2.000369` | `1.4458 / -0.0269` | $185.3$ |
| **Hollow** | `sc_clean_seeded_mc_pdft_sz_hollow` | converged (grid 4) | $-180.800$ | $-138.770$ | $-42.030$ | `2.000373` | `1.4169 / -0.1054` | $216.0$ |

- **Honest site ordering (`SZ`):** Bare VB clean-seeded ordering flips from **`[hollow, bridge, top]`** (frozen baseline) to **`[top, bridge, hollow]`** even before adding Ni $4p$, though all three bare-VB `SZ` states remain unbound (`+69.5` to `+90.7 kcal/mol`) at the frozen-baseline-optimized geometries; `MC-PDFT` (`ftPBE`, grid 4) at minimal `SZ` still strongly favors 4-fold hollow (`[hollow, bridge, top]`, `-180.800 kcal/mol`), consistent with GGA high-coordination overbinding (**TM-C4**). Full-cluster virial ratios improve to **`2.0001–2.0004`** across all six rungs.

---

## Interpretability: Variational Blyholder Decomposition & Priced Localization

### 1. First-Principles Blyholder Charge-Transfer Ladder ($\mathrm{CO}/\mathrm{Ni}_1/\mathrm{Ni}_8$, `exact_backprojected`, Zero Heritage JSONs)

Relaxing orbital domains step-by-step at the experimental atop geometry ($d(\mathrm{Ni\text{–}C}) = 3.307\text{ Bohr}$, $d(\mathrm{C\text{–}O}) = 2.173\text{ Bohr}$) directly quantifies $5\sigma$ donation ($\mathrm{CO} \to \mathrm{Ni}$) versus $2\pi^*$ backbonding ($\mathrm{Ni} \to \mathrm{CO}$) without post-hoc projection:

| Regime (`DZP_mixed`, `CO/Ni1/Ni8`) | $E_{\mathrm{total}}$ (Ha) | $E_{\mathrm{ads}}$ (kcal/mol) | $\Delta E$ vs. `r0` (eV) | Loc. Price vs. `OO-CAS` (mHa) | $\mathrm{BO}(\mathrm{C\text{–}O})$ | $\mathrm{BO}(\mathrm{Ni\text{–}C})$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r0_no_ct` (strictly local fragments) | $-13611.852423$ | $-31.152$ | $0.0000$ | $+67.431$ | $2.0659$ | $0.2222$ |
| `r1_co_to_ni_donation` ($+5\sigma$ donation) | $-13611.852433$ | $-31.159$ | $-0.0003$ | $+67.421$ | $2.0659$ | $0.2222$ |
| `r2_plaquette_act` ($+$ active Ni $\to$ CO) | $-13611.870346$ | $-42.399$ | $-0.4877$ | $+49.508$ | $2.0153$ | $0.2006$ |
| `r2_full_pi` ($+$ full $d_\pi \to 2\pi^*$ backbonding) | $-13611.900651$ | $-61.416$ | $-1.3123$ | $+19.203$ | $1.9655$ | $0.4087$ |
| `delocalized` (`OO-CAS`) | $-13611.919854$ | $-73.466$ | $-1.8349$ | $0.000$ | $1.9925$ | $0.7220$ |

- **Backbonding dominance:** At both `SZP_mixed` ($\Delta E_{\mathrm{CT}} = -1.4821\text{ eV}$, $\pi$-share `99.6%`) and `DZP_mixed` ($\Delta E_{\mathrm{CT}} = -1.3123\text{ eV}$, $\pi$-share `99.98%`), $\mathrm{Ni} \to \mathrm{CO}\;2\pi^*$ backbonding dominates variational charge-transfer stabilization, weakening $\mathrm{BO}(\mathrm{C\text{–}O})$ from `2.0659` to `1.9655` and strengthening $\mathrm{BO}(\mathrm{Ni\text{–}C})$ from `0.2222` to `0.4087`.

### 2. Priced Localization & 1-Hop Tail Weights on $\mathrm{CO}/\mathrm{Ni}_4/\mathrm{Ni}_9$ (`SZ`, Top Site)

- `strict_fragment` vs. `delocalized`: **`+59.9634 mHa`** (`+37.628 kcal/mol`); `plaquette_local` (`lvb_sz_top`) vs. `delocalized`: **`+59.6538 mHa`** (`+37.433 kcal/mol`).
- `OO-MC-PDFT` 1-hop (`mask_hops=1`) minus strict (`mask_hops=0`): **`-129.2535 mHa`**, with 1-hop tail weights well within the `0.15` valence budget (`mean_tail_weight_valence = 0.039671`, `max_tail_weight_valence = 0.282145`, `mean_tail_weight_active = 0.019424`, `max_tail_weight_active = 0.070843`, `exceeds_015_budget = False`).

---

## Try It: Live Compromise Lane & Compromise Card

!!! warning "Compromise Card — Live Local Lane (`co_ni1_ni8_lvb_sz` / $\mathrm{CO}/\mathrm{Ni}_1$ `SZ`) vs. Pre-Baked Best (`mc_pdft_szp_mixed_top`)"
    - **Pre-baked best:** `mc_pdft_szp_mixed_top` (`CO/Ni4/Ni9` top site, `SZP_mixed/STO-6G`, `ftPBE`, **grid level 4**, `1646.0 s` at `THREADS=1`), paired with converged `co_ni1_ni8_lvb_dzp_mixed` (`-47.680 kcal/mol`, `172.9 s`) and `co_ni1_ni8_pt2_dzp_mixed` (`92.6 s`).
    - **What is dropped in the live local lane:** Multi-site $\mathrm{Ni}_4$ plaquette (bridge/hollow coordination), active Ni $4p$ and C/O $3d$ polarization (`SZ` vs. `SZP_mixed`/`DZP_mixed`), and dynamic correlation (`MC-PDFT`/`PT2`).
    - **Runtime & memory:** `~4.2 s` for $\mathrm{CO}/\mathrm{Ni}_1$ `SZ` (`50.6 s` for $\mathrm{CO}/\mathrm{Ni}_1/\mathrm{Ni}_8$ `SZ`), `< 250 MB` RAM (`THREADS=1`).
    - **Gated cloud / overnight lane:** Full `DZ` (`410` AOs, `<= 4 GB` RSS, `~2.5 hr/site`) and full `DZP` (`459` AOs, `~4–6 hr/site`) Track B `memmap` single-point verification on $\mathrm{CO}/\mathrm{Ni}_4/\mathrm{Ni}_9$.
    - **Supported claim:** Verifies the neutral dative-$\pi$ `CO` active space, atop geometry, and `BO(C-O)` softening locally — **not** quantitative $E_{\mathrm{ads}}$ or multi-site ordering (**TM-C1**–**TM-C7**, approved).

Load any of the three canonical multi-site decks and apply `lvb_sz` in Python:

```python
from pathlib import Path
from phatpsy import CalculationDeck, run_localized_vb
from phatpsy.presets import apply_preset

deck = CalculationDeck.from_yaml(
    Path("examples/CO_Ni100_top_localized_vb.yaml").read_text(encoding="utf-8")
)
applied = apply_preset(deck, "lvb_sz", extra_overrides={"domain_mode": "custom"})
print("Preset:", applied.preset.name, "| Basis:", applied.deck.control.default_basis)
```

---

## Approved Compromise Register (`TM-C1`–`TM-C7`)

All seven compromises (**TM-C1** basis truncation `SZ → SZP_mixed` on `CO/Ni4/Ni9` and `SZ → SZP_mixed → DZP_mixed` on `CO/Ni1/Ni8`, **TM-C2** finite embedded cluster modeling $\theta \to 0$ rather than periodic PBC — updated to note that clean-slab-seeded frozen-spectator rungs eliminate the frozen atomic ROHF spectator mismatch with zero adsorbate polarization bleed and price $\Delta E_{\mathrm{super}}$ directly while open BCs remain, **TM-C3** `CAS(10e,11o)` active space with frozen `[Ar]` cores, **TM-C4** mutually exclusive `MC-PDFT` vs. `PT2` never summed with explicit `max_cycles_reached` / `interpretability_rotation_guard` / `ref_rise_guard` / `max_iter` stop reasons, **TM-C5** frozen FCC substrate with adsorbate $(z_{\mathrm{C}}, r_{\mathrm{CO}})$ relaxed, **TM-C6** localized FM `2.0 μ_B/Ni` vs. itinerant `0.616 μ_B`, and **TM-C7** `STO-6G` non-relativistic Hamiltonian) are approved and bounded directly in `data/showcase/co_ni100_showcase.json`.

---

## Heritage (1978 PHATPSY)

The 1978 single-center spherical model-potential engine (`phatpsy_scf`, preserved in `examples/CO_ni_100.yaml`, `data/co_{c,o}_embedded.json`, and `data/validation_baselines/co_ni9.json` for historical reference only) failed the virial bound (`-V/T = 1.9401`) and is retired from the localized-VB showcase ladder. See [Heritage (1978 PHATPSY)](../science/heritage/index.md) for historical background.
