# Tutorial & Examples

!!! info "Staged Tutorial Ladder (Rungs 1–4)"
    The core PHATPSY 2.0 tutorial ladder — Rung 1 ($\text{N}_2$/$\text{CO}$), Rung 2a (standalone $\text{NO}$), Rung 2b ($\text{LiF}$ diabatic crossing), Rung 3 ($\text{EO} \to \text{AA}$), and Rung 4 ($\text{H}_2\text{O}$ orbital-optimized dynamic correlation) — is synchronized across Jupyter notebooks, canonical YAML decks, the Web Console, and this manual.

This section is written for **chemists and materials scientists familiar with HF, DFT, CI, PT, or CC** who do not necessarily have prior background in valence-bond (VB) theory. PHATPSY 2.0 maps familiar ideas — active spaces, localization, orbital optimization, and embedding — onto explicit atomic-orbital domains (`strict_1c`, `bond_local`, `blyholder`, `delocalized`) and per-orbital spin/occupation declarations (`valence_config`).

!!! note "Read-First Browser Preview & Local Execution"
    All tutorial notebooks (Rungs 1–4 + $\text{LiF}$) can be viewed directly in your browser via **[JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb)** with 100% precomputed outputs (no local install required for reading; heavy embedded WebGL orbital viewers in Notebook 04 are replaced by a lightweight notice so the preview loads quickly).
    **No in-browser execution:** Pyodide / browser WebAssembly cannot compile or run PHATPSY 2.0's Fortran 2018 computational core (`_phatpsy_core`). Live calculations and re-runs execute locally via the `phatpsy` CLI, Python API, or local Web Console (`phatpsy serve`).

---

## Available Now

| Guide / Example | Best For | Where to Open |
| :--- | :--- | :--- |
| **Five-Minute Tour ($\text{N}_2$ Three Ways)** | Running your first localized VB calculation via YAML/CLI, XYZ builder, and Python API | [Five-Minute Tour](../getting-started/tour.md) |
| **Core Concepts** | Translating MO/CAS intuition into LVB domains, `valence_config`, and exact-integral embedding | [Core Concepts](../getting-started/concepts.md) |
| **$\text{N}_2$ & $\text{CO}$ Localized VB Triple Bonds** | Homonuclear $\text{N}_2$ ($R = 2.0744\text{ Bohr}$) and polar neutral dative-$\pi$ $\text{CO}$ ($R = 2.132\text{ Bohr}$, no formal charges, $\mu = 0.1271\text{ D}$ $\text{C}^{\delta-}\text{O}^{\delta+}$); `CAS(6e,6o)` in explicit `DZ` (bare CAS omits dynamic correlation: $D_e = 5.658$ vs. $9.91\text{ eV}$ for $\text{N}_2$, $8.231$ vs. $11.23\text{ eV}$ for $\text{CO}$) | [$\text{N}_2$ & $\text{CO}$ Diatomics](../n2_co_diatomics.md) · Read-first in browser: [Notebook 01 ($\text{N}_2$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=01_N2_dinitrogen.ipynb) · [Notebook 02 ($\text{CO}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=02_CO_carbon_monoxide.ipynb) · also built into the [Web Console](../api/getting-started.md#web-console) |
| **NO Open-Shell Doublet Radical ($X\,{}^2\Pi$)** | Explicit spin framing (`net_spin=1` vs. `physical_net_spin=1`), $R = 2.1747\text{ Bohr}$, $2c\text{-}3e$ $\pi$ bond, `MaskedVB` `CAS(7e,6o)` in explicit `DZP/STO-6G` ($E = -129.343884\text{ Ha}$, $\mu = 0.2710\text{ D}$ vs. expt $0.159\text{ D}$; bare CAS omits dynamic correlation: opt $D_e = 4.872$ vs. $6.61\text{ eV}$), and diabatic precursor to $\mathrm{NO}/\mathrm{Ni}(100)$ | [NO Open-Shell Radical](../no_open_shell_radical.md) · Read-first in browser: [Notebook 13 ($\text{NO}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=13_NO_open_shell_radical.ipynb) · also built into the [Web Console](../api/getting-started.md#web-console) |
| **LiF Diabatic vs. Adiabatic Crossing** | Seeing how strictly one-center VB structures (`Li+ F-` vs. `Li. F.`) give diabatic curves by construction, plus exact 2-state NOCI and interactive scrubber | [LiF Diabatic Crossing](../lif_diabatic_crossing.md) · Read-first in browser: [Notebook 12 ($\text{LiF}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=12_LiF_Diabatic_Crossing.ipynb) · also built into the [Web Console](../api/getting-started.md#web-console) |
| **EO → AA Stepwise Isomerization** | Polyatomic two-step diradical ring opening (`EO → TS1 → BIRAD → TS2 → AA`, 5 canonical `SZ/STO-6G` decks) with localized `CAS(4e,4o)` domains: `TS1` $+25.64$, `BIRAD` $+22.43$ (singlet NOONs `[1.973, 1.000, 1.000, 0.027]`), `TS2` $+55.88$ ($\Delta G^\ddagger_{298} = 49.50\text{ kcal/mol}$ vs. CCSD(T)/CBS $\sim 53.0$ & expt $\sim 52\text{–}57\text{ kcal/mol}$), `AA` $-26.89\text{ kcal/mol}$ (minimal `SZ/STO-6G` bare CAS omits dynamic correlation; `DZ`/`DZP` `OO-PT2`/`OO-MC-PDFT` shift `EO → TS1` substantially) | [EO → AA Isomerization](../eo_to_aa.md) · Read-first in browser: [Notebook 04 ($\text{EO} \to \text{AA}$)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=04_EO_to_AA_isomerization.ipynb) *(heavy 3D orbital HTML trimmed)* · [Notebook 11 (OO on EO)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb) · also built into the [Web Console](../api/getting-started.md#web-console) |
| **$\text{H}_2\text{O}$ Orbital-Optimized Dynamic Correlation** | Static vs. dynamic correlation on canonical bent water (`examples/H2O_localized_vb.yaml`, `yz`-plane, $1.810\text{ Bohr}$, $104.48^\circ$, explicit `DZ/STO-6G` vs. `ADF-TZP` API default, `CAS(4e,4o)`): bare `MaskedVB` $-75.959079\text{ Ha}$ ($-V/T = 1.9984$, $\mu = 2.166\text{ D}$ vs. expt $1.855\text{ D}$, NOONs `[1.977, 1.975, 0.024, 0.024]`, $+0.402\text{ mHa}$ loc. price), mutually exclusive alternatives (never summed): `OO-MC-PDFT` (`ftPBE`) $-76.253350\text{ Ha}$ (strict) / $-76.253345\text{ Ha}$ (1-hop, `mean_act = 0.0071`) or `OO-PT2` (`tier_1`) $-76.084186\text{ Ha}$ (`ref_rise_guard`, 6 iters); unpolarized `DZ/STO-6G` sits above exact $-76.438\text{ Ha}$ | [$\text{H}_2\text{O}$ Orbital-Optimized Correlation](../h2o_orbital_optimized_correlation.md) · Read-first in browser: [Notebook 03 ($\text{H}_2\text{O}$ §8–§11)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=03_H2O_water.ipynb) · [YAML Examples §6](../yaml/examples.md#6-exact-integral-localized-vb-mathrmh_2mathrmo-examplesh2o_localized_vbyaml) · also built into the [Web Console](../api/getting-started.md#web-console) (OO options YAML-configured) |
| **Annotated YAML Examples** | Inspecting canonical calculation decks (`N2`, `CO`, `NO`, `H2O`, and `*_localized_vb.yaml`) | [YAML Examples](../yaml/examples.md) |
| **Dynamic Correlation (MC-PDFT / OO-MC-PDFT)** | Adding opt-in on-top pair-density functional correlation to a localized VB reference | [MC-PDFT & OO-MC-PDFT](../mc_pdft.md) |
| **Dynamic Correlation (Pair-Domain PT2 / OO-PT2)** | Adding opt-in second-order perturbation correlation (mutually exclusive with MC-PDFT) | [Local Pair-Domain PT2](../pair_domain_pt2.md) |
| **Jupyter Notebook Catalog (14 notebooks)** | Read-first walkthroughs covering diatomics (LVB-first $\text{N}_2$/$\text{CO}$), standalone $\text{NO}$, $\text{EO} \to \text{AA}$, $\text{Ni}(100)$ slabs, $\text{NO}/\text{Ni}(100)$, dynamic correlation, and $\text{LiF}$ | [Open Rungs 1–4 + LiF in JupyterLite (Read-First)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb) · [`notebooks/README.md` on GitHub](https://github.com/JackS9/phatpsy2/blob/master/notebooks/README.md) |

---

## Try LiF in the Web Console Right Away

If you want an interactive entry point before writing a YAML deck:

1. Start the local server:
   ```bash
   phatpsy serve --host 127.0.0.1 --port 8000
   ```
2. Open `http://127.0.0.1:8000/`.
3. In **1. Deck Editor**, pick **LiF Diabatic vs Adiabatic Crossing** under **Diabatic Crossing Examples** and click **Load Example**.

See [LiF Diabatic vs. Adiabatic Crossing](../lif_diabatic_crossing.md) for the physics, basis-set choice (`ADF-DZ`), and why the uncorrelated crossing appears at $R_c = 6.764\text{ Bohr}$ rather than the experimental $\sim 13.7\text{ Bohr}$ (omitting $\sim 2.1\text{ eV}$ of differential dynamic correlation in $\text{F}^-$).
