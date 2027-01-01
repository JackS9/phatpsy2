# Tutorial & Examples

!!! info "Unified Showcase Ladder (6 Small-Molecule + 3 Transition-Metal Systems)"
    The PHATPSY 2.0 showcase and tutorial ladder — **$\mathrm{N}_2$ & $\mathrm{CO}$** (closed-shell triple bonds), **$\mathrm{NO}$** (open-shell $X\,{}^2\Pi$ doublet), **$\mathrm{LiF}$** (ionic–covalent avoided crossing), **$\mathrm{H}_2\mathrm{O}$** (polyatomic 1-hop OO-MC-PDFT & priced localization), **$\mathrm{EO} \to \mathrm{AA}$** (two-step diradical isomerization), and the **transition-metal showcase** (**Bulk FCC Ni**, **Clean $\mathrm{Ni}(100)$ Plaquette**, and **$\mathrm{CO}/\mathrm{Ni}(100)$ Chemisorption**) — is driven directly from unified datasets (`data/showcase/*_showcase.json`) and sourced experimental benchmarks (`data/validation_baselines/experimental_benchmarks.json`, schema 2.0), synchronized across canonical science-only YAML decks, read-first notebooks, the Web Console, and this manual.

This section is written for **chemists and materials scientists fluent in HF, DFT, CI, PT, or CC** with valence-bond (VB) terminology introduced on first use. Every system pairs a **pre-baked top rung** (compared against sourced experimental benchmarks with explicit definitions: $D_0 \neq D_e$, $\mu_e \neq \mu(v=0)$, $\omega_i \neq \nu_i$, $\Delta E^\ddagger \neq \Delta H^\ddagger_{298} \neq E_a$) with a fast **live compromise lane** and Compromise Card.

!!! note "Read-First Browser Preview & Local Execution"
    All tutorial notebooks can be viewed directly in your browser via **[JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb)** with 100% precomputed outputs (no local install required for reading).
    **No in-browser execution:** Pyodide / browser WebAssembly cannot compile or run PHATPSY 2.0's Fortran 2018 computational core (`_phatpsy_core`). Live calculations and re-runs execute locally via the `phatpsy` CLI, Python API, or local Web Console (`phatpsy serve`).

---

## Showcase Ladder At a Glance

| System | Top Converged / Pre-Baked Headline (vs. Sourced Reference) | Live Compromise Lane | Where to Open |
| :--- | :--- | :--- | :--- |
| **$\mathrm{N}_2$ & $\mathrm{CO}$ Triple Bonds** | `mc_pdft_dzp` (`ftPBE`, grid level 4, `DZP`): $\mathrm{N}_2$ $D_0 = 9.6306\text{ eV}$ vs. ATcT $9.75429 \pm 0.00049\text{ eV}$ ($r_e = 2.0920$ vs. $2.0744\text{ Bohr}$); $\mathrm{CO}$ $D_0 = 10.8273\text{ eV}$ vs. ATcT $11.11092 \pm 0.00057\text{ eV}$, $\mu_e = 0.4398\text{ D}$ ($\mathrm{C}^-\mathrm{O}^+$ vs. $\mu_e \approx 0.123\text{ D}$, $\mu(v=0) = 0.10980(3)\text{ D}$). Loc. price `+1.07 / +1.06 mHa`. | `lvb_sz` (~1–1.5 s single point) | [$\mathrm{N}_2$ & $\mathrm{CO}$ Diatomics](../n2_co_diatomics.md) · [Notebook 01 ($\mathrm{N}_2$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=01_N2_dinitrogen.ipynb) · [Notebook 02 ($\mathrm{CO}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=02_CO_carbon_monoxide.ipynb) |
| **$\mathrm{NO}$ Open-Shell Radical ($X\,{}^2\Pi$)** | `mc_pdft_dzp` (`ftPBE`, grid level 4, `DZP`, `net_spin=1`, `CAS(7e,6o)`): $D_0 = 6.3770\text{ eV}$ vs. Mar 2026 $6.496391 \pm 0.000025\text{ eV}$ ($r_e = 2.2071$ vs. $2.1747\text{ Bohr}$), $\mu_e = 0.2436\text{ D}$ ($\mathrm{N}^-\mathrm{O}^+$ vs. $\mu(v=0) = 0.15872\text{ D}$), Löwdin spins `N1=0.6666 / O1=0.3334`, loc. price `+2.10 mHa`. | `lvb_sz` (~1.0 s single point) | [$\mathrm{NO}$ Open-Shell Radical](../no_open_shell_radical.md) · [Notebook 13 ($\mathrm{NO}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=13_NO_open_shell_radical.ipynb) |
| **$\mathrm{LiF}$ Diabatic Crossing** | `lif_mc_pdft_adf_tzp` (`ADF-TZP`, `strict_1c` + `ftPBE` grid 4 NOCI): character-swap diagnostic $R_c = 12.8923\text{ Bohr}$ vs. derived harpoon $13.67\text{ Bohr}$ ($w_{\text{ion}}: 0.997 \to 0.0002$), $r_e = 3.0625$ vs. $2.95527(6)\text{ Bohr}$, $\mu_e = 7.1043$ vs. $6.2839(10)\text{ D}$; $D_0$ explicitly `null`. | `lif_strict_1c_adf_dz` ($R_c = 6.7641\text{ Bohr}$, ~6 s single points) | [$\mathrm{LiF}$ Diabatic Crossing](../lif_diabatic_crossing.md) · [Notebook 12 ($\mathrm{LiF}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=12_LiF_Diabatic_Crossing.ipynb) |
| **$\mathrm{H}_2\mathrm{O}$ OO Dynamic Correlation** | 2D-opt `mc_pdft_dzp` (`ftPBE`, grid 4, `DZP`): $D_0 = 185.434\text{ kcal/mol}$ vs. ATcT $219.3 \pm 0.01\text{ kcal/mol}$ ($\theta_e = 100.82^\circ$ vs. $104.48^\circ$); guard-stopped 1-hop `oo_mc_pdft_1hop` (`mask_hops=1`): $D_0 = 203.963\text{ kcal/mol}$, $\theta_e = 101.60^\circ$. Priced loc.: `strict_1c` `+24.87`, `bond_local` `+14.21 mHa` vs. `oo_cas_dzp` (PySCF parity). Mutually exclusive PT2 (never summed); Console OO YAML-configured. | `lvb_dzp` (~3.1 s single point) | [$\mathrm{H}_2\mathrm{O}$ OO Correlation](../h2o_orbital_optimized_correlation.md) · [Notebook 03 ($\mathrm{H}_2\mathrm{O}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=03_H2O_water.ipynb) |
| **$\mathrm{EO} \to \mathrm{AA}$ Diradical Pathway** | `mc_pdft_dzp` (`ftPBE`, grid 4, full `DZP` geometries for `EO`/`BIRAD`/`TS2`/`AA` closing `C2b`, `TS1` two-sheet ridge & barrier approval pending): rate-determining `EO → TS2` $E_a(298\text{ K}) = 53.62\text{ kcal/mol}$ vs. expt $57.2\text{ kcal/mol}$; $\Delta_r H^\circ(298\text{ K}) = -21.36$ (`pt2_dzp`: $-26.69$) vs. ATcT TN ver. 1.228 $-27.03 \pm 0.10\text{ kcal/mol}$ (`-113.11 ± 0.40 kJ/mol`). `EO → TS1` compared to same-basis refs only; 1-hop `OO-MC-PDFT` truncated (`max_cycles_reached`). | `lvb_dz` / `lvb_sz` (~3–10 s single point) | [$\mathrm{EO} \to \mathrm{AA}$ Isomerization](../eo_to_aa.md) · [Notebook 04 ($\mathrm{EO} \to \mathrm{AA}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=04_EO_to_AA_isomerization.ipynb) · [Notebook 11 (OO Correlation)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb) |
| **Bulk FCC Ni ($\mathrm{Ni}_1/\mathrm{Ni}_{12}$)** | `oo_mc_pdft_strict_dzp_mixed` (`ftPBE`, grid 4, `DZP_mixed`, `exact_backprojected`, finite cluster — not periodic PBC): $E = -19510.028647\text{ Ha}$ (`E_ot(Ni1) = -63.230593 Ha`, zero mask leakage); explicit FM vs. AFM ($\mathrm{Ni}_2$ `SZP`: $-32.68\text{ mHa}$); localized $2.0\,\mu_B/\mathrm{Ni}$ vs. itinerant $0.616 \pm 0.002\,\mu_B$ (**TM-C1**–**TM-C7**, approved). | `l0_strict_1c` / $\mathrm{Ni}_2$ `SZP` (< 10 s local) | [Bulk FCC Ni](../bulk_ni.md) · [Notebook 05 (Bulk Ni)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=05_Bulk_Ni13_cluster.ipynb) |
| **Clean $\mathrm{Ni}(100)$ Plaquette ($\mathrm{Ni}_4/\mathrm{Ni}_9$)** | `mc_pdft_szp_mixed` (`ftPBE`, grid 4, `SZP_mixed`, `exact_backprojected`, finite plaquette — not periodic slab): $E = -19513.451443\text{ Ha}$; priced loc. `+2.43 mHa` (`SZ`); 1-hop `OO-MC-PDFT` `-4.63 mHa` (`mean_tail = 0.0076 < 0.15`); vertical cluster IP `4.341 eV` (VB) / `2.502 eV` (MC-PDFT) explicitly distinguished from periodic $\Phi_{(100)} = 5.22 \pm 0.04\text{ eV}$. | `l0_strict_1c` / $\mathrm{Ni}_2$ `SZ` (< 5 s local) | [Clean $\mathrm{Ni}(100)$ Plaquette](../ni100_slab.md) · [Notebook 06 ($\mathrm{Ni}(100)$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=06_Ni100_clean_slab.ipynb) |
| **$\mathrm{CO}/\mathrm{Ni}(100)$ Chemisorption ($\theta \to 0$)** | Multi-site `top`/`bridge`/`hollow` on $\mathrm{Ni}_4/\mathrm{Ni}_9$ (`SZP_mixed` `mc_pdft_szp_mixed_top` places atop lowest; all guard/cycle stops disclosed) + converged $\mathrm{CO}/\mathrm{Ni}_1/\mathrm{Ni}_8$ `DZP_mixed` (`E_ads = -47.680 kcal/mol` bare VB, Blyholder $2\pi^*$ share `99.98%`); clean $\theta \to 0$ singleton vs. $c(2\times 2)$ labels & SCAC $-29.6 \pm 0.7\text{ kcal/mol}$ reference. | `lvb_sz` / $\mathrm{CO}/\mathrm{Ni}_1$ `SZ` (~4 s local) | [$\mathrm{CO}/\mathrm{Ni}(100)$ Chemisorption](../co_ni100.md) · [Notebook 14 ($\mathrm{CO}/\mathrm{Ni}(100)$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=14_CO_on_Ni100_chemisorption.ipynb) |

---

## Supporting Guides

| Guide | Best For | Where to Open |
| :--- | :--- | :--- |
| **Five-Minute Tour ($\mathrm{N}_2$ Three Ways)** | Running your first localized VB calculation via YAML/CLI, XYZ builder, and Python API | [Five-Minute Tour](../getting-started/tour.md) |
| **Core Concepts** | Translating MO/CAS intuition into LVB domains, `valence_config`, and exact-integral embedding | [Core Concepts](../getting-started/concepts.md) |
| **Annotated YAML Examples** | Inspecting canonical science-only decks and named presets | [YAML Examples](../yaml/examples.md) |
| **MC-PDFT & Pair-Domain PT2** | Mutually exclusive post-VB dynamic correlation methods (never summed) | [MC-PDFT & OO-MC-PDFT](../mc_pdft.md) · [Local Pair-Domain PT2](../pair_domain_pt2.md) |
| **Jupyter Notebook Catalog (15 notebooks)** | Read-first browser previews & local re-run conventions | [Open in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb) · [`notebooks/README.md` on GitHub](https://github.com/JackS9/phatpsy2/blob/master/notebooks/README.md) |

---

## Try LiF in the Web Console Right Away

1. Start the local server:
   ```bash
   phatpsy serve --host 127.0.0.1 --port 8000
   ```
2. Open `http://127.0.0.1:8000/`.
3. In **1. Deck Editor**, pick **LiF Diabatic vs Adiabatic Crossing** under **Diabatic Crossing Examples** and click **Load Example** (or select any system under **Tutorial Examples** and choose a preset in **Calculation Level Preset** to inspect the exact YAML diff).
