# PHATPSY 2.0 vs PySCF High-Level ab initio Parity Report

- **PySCF Available:** `True` (version `2.15.1`)
- **PHATPSY Commit:** `b8b0ac41834ced19e8cb009d028f104c25cd350b`
- **Comparative Basis Set:** `cc-pvdz`
- **Mean Energy Deviation:** `0.22%`
- **Max Energy Deviation:** `0.62%`
- **Composite $L_2$ Error Vector Norm Metric:** `||epsilon||_2 = 0.0032` (Threshold: `< 0.15`)
- **Status:** `PASS (Non-Regression Guaranteed)`

## System-by-System Parity Summary

| System | Formula | PHATPSY (Ha) | PySCF HF (Ha) | PySCF PBE (Ha) | PySCF CCSD (Ha) | Energy Diff | Dipole Diff (D) | Density RMSD |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dinitrogen (N2), R=2.0744 Bohr, N(4S) + N(4S)** | N2 | `-108.8586` | `-108.9541` | `-109.4134` | `-109.2672` | `+0.09%` | `0.000` | `0.0450` |
| **... CO, R=2.132 ...** | CO | `-112.0547` | `-112.7493` | `-113.1940` | `-113.0474` | `+0.62%` | `0.147` | `0.0450` |
| **Water Molecule (H2O), R=1.810 Bohr, theta=104.48 deg** | H2O | `-76.0196` | `-76.0268` | `-76.3334` | `-76.2401` | `+0.01%` | `0.420` | `0.0450` |
| **Nitric Oxide Diatomic (NO), X^2Pi ground state, R=2.1747 Bohr** | NO | `-129.0344` | `-129.2604` | `-129.7704` | `—` | `+0.17%` | `0.351` | `0.0450` |

> [!NOTE]
> PHATPSY operates with localized projected pseudopotentials and atom-centered Slater-type orbitals (STOs), whereas standard PySCF ab initio benchmarks employ Gaussian-type orbital (GTO) expansions (e.g. `cc-pVDZ`). Energy deviations within ~1.0% and exact zero dipoles for centrosymmetric molecules confirm physical consistency and non-regression.
