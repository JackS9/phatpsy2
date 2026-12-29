# REST API Reference

<!-- Auto-generated from the live FastAPI OpenAPI schema by phatpsy/api/openapi_docs.py. -->

This reference documents all 30 `/api/v1` endpoints exposed by `phatpsy serve`.
Every response includes a `provenance` block (`engine_version`, `build_commit`,
and calculation metadata where applicable), and supports content negotiation via
`?format=json|yaml|html` or the `Accept` header.

## Standard Error Contract

All 4xx/5xx responses return JSON with the uniform error envelope:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Human-readable error description",
    "field": "offending_field_or_null"
  },
  "provenance": {
    "engine_version": "2.0.0-dev",
    "build_commit": "<git-sha>"
  },
}
```

## Endpoint Summary

| Method | Path | Summary |
| :--- | :--- | :--- |
| `POST` | `/api/v1/assemble` | Assemble a hybridized valence-bond structure into a CalculationDeck |
| `POST` | `/api/v1/build` | Build a CalculationDeck from XYZ text or inline geometry |
| `POST` | `/api/v1/calculations` | Submit a single-point calculation on the legacy phatpsy_scf driver |
| `POST` | `/api/v1/chemisorption` | Submit transition-metal chemisorption analysis |
| `POST` | `/api/v1/convert` | Convert a CalculationDeck between YAML, JSON, stdin, MOL2, CML, and ASE formats |
| `POST` | `/api/v1/cube` | Evaluate a 3D volumetric Gaussian Cube (job with deck) or serve a stored cube (sync with job_id) |
| `POST` | `/api/v1/decompose` | Submit total-energy decomposition (ASCII + TeX term table) |
| `POST` | `/api/v1/dimer` | Submit a Dimer transition-state saddle refinement |
| `GET` | `/api/v1/elements` | List available elements and basis sets |
| `GET` | `/api/v1/elements/{symbol}` | Inspect STO basis functions for an element |
| `POST` | `/api/v1/eom` | Submit Electronic, Optical & Magnetic (EOM) response properties |
| `GET` | `/api/v1/examples` | List top-level bundled example YAML decks (never backup_yaml) |
| `POST` | `/api/v1/freq` | Submit harmonic vibrational frequency and RRHO thermochemistry analysis |
| `GET` | `/api/v1/health` | Server health and Fortran core readiness |
| `POST` | `/api/v1/irc` | Submit an Intrinsic Reaction Coordinate (IRC) pathway trace |
| `GET` | `/api/v1/jobs` | List submitted calculation jobs |
| `GET` | `/api/v1/jobs/{job_id}` | Inspect job status, progress, error, and inline result |
| `DELETE` | `/api/v1/jobs/{job_id}` | Cancel a queued/running job or delete a finished job |
| `POST` | `/api/v1/jobs/{job_id}/export-spectator` | Admission-gate and register a converged job atom in the spectator-atom library |
| `POST` | `/api/v1/md` | Submit a Born-Oppenheimer Molecular Dynamics (BOMD) simulation |
| `POST` | `/api/v1/neb` | Submit a Climbing-Image NEB reaction pathway search |
| `POST` | `/api/v1/opt` | Submit a BFGS ground-state geometry optimization |
| `POST` | `/api/v1/scan` | Submit a 1D or 2D Potential Energy Surface (PES) scan |
| `GET` | `/api/v1/spectator-library` | List spectator-atom library entries (owner-scoped plus bundled curated) |
| `POST` | `/api/v1/spectator-library/match` | Match spectator-atom library entries using exact or nearest policies |
| `GET` | `/api/v1/spectator-library/{entry_id}` | Inspect a spectator-atom library entry, validity report, and optional payload |
| `DELETE` | `/api/v1/spectator-library/{entry_id}` | Delete an owner-scoped spectator-atom library entry |
| `POST` | `/api/v1/supercell` | Generate a periodic bulk supercell or surface slab with optional adsorbate |
| `POST` | `/api/v1/vb` | Submit a Localized VB / MaskedVB calculation (with optional --cube export) |
| `GET` | `/api/v1/version` | API version, engine version, and build commit |

## Endpoints

### `POST /api/v1/assemble`

Assemble a hybridized valence-bond structure into a CalculationDeck

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `root` | `string` | no | `'C'` | Root atom element symbol. |
| `hybridization` | `string` | no | `'sp3'` | Root hybridization (sp3, sp2, sp, sp3_bent, delta, etc.). |
| `cap` | `string | null` | no | `'H'` | Terminal capping element (None to leave uncapped). |
| `localized_vb` | `boolean` | no | `False` | Export closed-shell Localized VB deck via to_localized_vb_deck(). |
| `basis` | `string | null` | no | — | Optional STO basis override (defaults to to_deck()/to_localized_vb_deck() defaults). |
| `nodes` | `array[AssembleNode] | null` | no | — | Optional built-structure nodes from the interactive assembler (replayed through HybridAssembler). |
| `bonds` | `array[AssembleBond] | null` | no | — | Optional bond list [{a1, s1, a2, s2, order}] accompanying nodes. |

**Responses:** `200`, `422`

### `POST /api/v1/build`

Build a CalculationDeck from XYZ text or inline geometry

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `xyz` | `string | null` | no | — | XYZ file text. |
| `geometry` | `array[array[any]] | null` | no | — | Inline geometry list: [[element, [x, y, z]], ...]. |
| `basis` | `string` | no | `'DZP'` | STO basis set (e.g. DZP, DZ, SZ, ADF-TZP). |
| `title` | `string | null` | no | — | Calculation title. |
| `units` | `string` | no | `'angstrom'` | Coordinate units: angstrom or bohr. |
| `spins` | `string | array[string] | null` | no | — | Per-atom spins (list or comma-separated string). |
| `net_spin` | `integer | null` | no | — | Total net spin (2S). |
| `localized_vb` | `boolean` | no | `False` | Build a closed-shell Localized VB deck. |

**Responses:** `200`, `422`

### `POST /api/v1/calculations`

Submit a single-point calculation on the legacy phatpsy_scf driver

**Responses:** `202`

### `POST /api/v1/chemisorption`

Submit transition-metal chemisorption analysis

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | Slab+adsorbate CalculationDeck. |
| `input_format` | `string` | no | `'yaml'` |  |
| `mode` | `string` | no | `'energy'` | Chemisorption analysis mode (default: energy). |
| `site` | `string` | no | `'top'` | Adsorption site (CLI default: top). |
| `lattice` | `number` | no | `4.71` | Surface lattice constant in Bohr (CLI default: 4.71). |
| `atom` | `string` | no | `'Ni1'` | Target atom ID for C4v projection (CLI default: Ni1). |
| `c4v` | `boolean` | no | `False` | Include C4v d-band projection modifier. |

**Responses:** `202`, `422`

### `POST /api/v1/convert`

Convert a CalculationDeck between YAML, JSON, stdin, MOL2, CML, and ASE formats

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `target_format` | query | no | — | Override target format (yaml, json, stdin, mol2, cml, xyz, cif, poscar). |
| `format` | query | no | — | Response envelope format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/cube`

Evaluate a 3D volumetric Gaussian Cube (job with deck) or serve a stored cube (sync with job_id)

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | For job_id downloads: cube, html, json, or yaml. |

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string | null` | no | — | CalculationDeck for fresh volumetric grid evaluation (async job). |
| `job_id` | `string | null` | no | — | Completed /vb (with cube=true) or /cube job_id for sync download/HTML. |
| `input_format` | `string` | no | `'yaml'` |  |
| `mo` | `integer | null` | no | — | 1-based MO index. |
| `ao` | `integer | null` | no | — | 1-based AO index. |
| `vb_orbital` | `integer | null` | no | — | 1-based localized VB orbital index. |
| `density` | `boolean` | no | `False` | Evaluate total electron density rho(r). |
| `spin_density` | `boolean` | no | `False` | Evaluate spin density Delta rho_s(r). |
| `deformation` | `boolean` | no | `False` | Evaluate deformation density Delta rho(r). |
| `esp` | `boolean` | no | `False` | Evaluate molecular electrostatic potential (ESP). |
| `isovalue` | `number | null` | no | — | Optional isosurface contour value. |
| `spacing` | `number` | no | `0.2` | Grid voxel spacing in Bohr (CLI default: 0.2). |
| `padding` | `number` | no | `3.0` | Spatial padding in Bohr (CLI default: 3.0). |

**Responses:** `200`, `422`

### `POST /api/v1/decompose`

Submit total-energy decomposition (ASCII + TeX term table)

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string | null` | no | — | YAML/JSON CalculationDeck to decompose. |
| `system_name` | `string | null` | no | — | Named validation system: 'CO/Ni(100)' or 'NO/Ni4Ni9(100)'. |
| `input_format` | `string` | no | `'yaml'` |  |
| `method` | `string` | no | `'exact_joint_pk'` | Embedding method (default: exact_joint_pk). |
| `z_bohr` | `number | null` | no | — | Adsorbate height z in Bohr (required when system_name is given). |

**Responses:** `202`, `422`

### `POST /api/v1/dimer`

Submit a Dimer transition-state saddle refinement

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string | null` | no | — | Initial near-TS CalculationDeck. |
| `neb_job_id` | `string | null` | no | — | Completed /api/v1/neb job_id whose TS image seeds the Dimer search. |
| `input_format` | `string` | no | `'yaml'` |  |
| `dimer_dist` | `number` | no | `0.005` | Dimer separation in Bohr (CLI default: 0.005). |
| `max_cycles` | `integer` | no | `40` | Maximum Dimer cycles (CLI default: 40). |
| `force_tol` | `number` | no | `0.001` | Force tolerance (CLI default: 1e-3). |
| `rot_tol` | `number` | no | `0.001` | Rotational tolerance (CLI default: 1e-3). |

**Responses:** `202`, `422`

### `GET /api/v1/elements`

List available elements and basis sets

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `GET /api/v1/elements/{symbol}`

Inspect STO basis functions for an element

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `symbol` | path | yes | — |  |
| `basis` | query | no | — | Basis set name (e.g. DZP, DZ, SZ) |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/eom`

Submit Electronic, Optical & Magnetic (EOM) response properties

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | CalculationDeck. |
| `input_format` | `string` | no | `'yaml'` |  |
| `spacing` | `number` | no | `0.25` | Grid spacing in Bohr (CLI default: 0.25). |
| `temp` | `number` | no | `298.15` | Temperature in K (CLI default: 298.15). |
| `probe_wavelengths` | `string | array[number] | null` | no | `'589.3,632.8'` | Probe wavelengths in nm (CLI default: '589.3,632.8'). |

**Responses:** `202`, `422`

### `GET /api/v1/examples`

List top-level bundled example YAML decks (never backup_yaml)

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `name` | query | no | — | Optional example filename (e.g. 'n2.yaml') to include its full deck. |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/freq`

Submit harmonic vibrational frequency and RRHO thermochemistry analysis

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | CalculationDeck. |
| `input_format` | `string` | no | `'yaml'` |  |
| `step` | `number` | no | `0.005` | Finite-difference step in Bohr (CLI default: 0.005). |
| `method` | `string` | no | `'central'` | Differentiation method (CLI default: central). |
| `temp` | `number` | no | `298.15` | Thermochemistry temperature in K (CLI default: 298.15). |
| `pressure` | `number` | no | `1.0` | Thermochemistry pressure in atm (CLI default: 1.0). |
| `no_project` | `boolean` | no | `False` | Skip translational/rotational mode projection. |

**Responses:** `202`, `422`

### `GET /api/v1/health`

Server health and Fortran core readiness

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/irc`

Submit an Intrinsic Reaction Coordinate (IRC) pathway trace

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | Transition-state CalculationDeck. |
| `input_format` | `string` | no | `'yaml'` |  |
| `step` | `number` | no | `0.1` | IRC step size (CLI default: 0.1). |
| `max_steps` | `integer` | no | `40` | Max steps per direction (CLI default: 40). |
| `direction` | `string` | no | `'both'` | IRC trace direction (CLI default: both). |
| `grad_tol` | `number` | no | `0.001` | Gradient tolerance (CLI default: 1e-3). |
| `diff_step` | `number` | no | `0.005` | Finite-difference step (CLI default: 0.005). |

**Responses:** `202`, `422`

### `GET /api/v1/jobs`

List submitted calculation jobs

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `limit` | query | no | `100` |  |
| `offset` | query | no | `0` |  |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `GET /api/v1/jobs/{job_id}`

Inspect job status, progress, error, and inline result

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `job_id` | path | yes | — |  |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `DELETE /api/v1/jobs/{job_id}`

Cancel a queued/running job or delete a finished job

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `job_id` | path | yes | — |  |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/jobs/{job_id}/export-spectator`

Admission-gate and register a converged job atom in the spectator-atom library

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `job_id` | path | yes | — |  |
| `format` | query | no | — | Response format: json, yaml, html |

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `atom_id` | `string` | yes | — | Atom ID inside the completed job result to export (e.g. 'Ni1'). |
| `site_class` | `string` | yes | — | Site class: bulk, surface, subsurface, step_edge, defect, or molecular_fragment. |
| `basis_name` | `string | null` | no | — | Optional basis name override. |
| `crystal_structure` | `string | null` | no | — | Crystal structure descriptor (e.g. 'fcc'). |
| `facet` | `string | null` | no | — | Surface facet descriptor (e.g. '100'). |
| `layer_index` | `integer | null` | no | — | Optional slab layer index. |
| `point_group` | `string | null` | no | — | Optional local site point group. |
| `local_frame` | `object | null` | no | — | Optional local frame descriptor ({'axes': [[...]]} or {'normal': [x,y,z]}). |
| `entry_id` | `string | null` | no | — | Optional explicit immutable entry ID. |
| `tags` | `array[string]` | no | — | Optional list of user tags. |
| `allow_perturbed` | `boolean` | no | `False` | Allow soft-perturbed entries into the quarantined 'experimental' tier. |
| `canonicalize_spin` | `boolean` | no | `True` | Canonicalize stored spin sign to M_S >= 0. |
| `expected_net_charge` | `number` | no | `0.0` | Expected formal net charge for electron-conservation gate. |

**Responses:** `201`, `422`

### `POST /api/v1/md`

Submit a Born-Oppenheimer Molecular Dynamics (BOMD) simulation

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | Initial CalculationDeck. |
| `input_format` | `string` | no | `'yaml'` |  |
| `steps` | `integer` | no | `50` | Number of MD steps (CLI default: 50). |
| `dt` | `number` | no | `0.5` | Time step in fs (CLI default: 0.5). |
| `temp` | `number` | no | `300.0` | Target temperature in K (CLI default: 300). |
| `thermostat` | `string` | no | `'nve'` | Thermostat ensemble (CLI default: nve). |
| `tau` | `number` | no | `50.0` | Thermostat coupling time in fs (CLI default: 50). |
| `no_com_removal` | `boolean` | no | `False` | Disable COM drift removal. |
| `warm_restart` | `boolean` | no | `True` | Reuse converged densities. |

**Responses:** `202`, `422`

### `POST /api/v1/neb`

Submit a Climbing-Image NEB reaction pathway search

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `initial` | `object | string` | yes | — | Reactant CalculationDeck. |
| `final` | `object | string` | yes | — | Product CalculationDeck. |
| `input_format` | `string` | no | `'yaml'` |  |
| `images` | `integer` | no | `7` | Number of NEB images (CLI default: 7). |
| `spring` | `number` | no | `0.1` | Spring constant k (CLI default: 0.1). |
| `max_iter` | `integer` | no | `40` | Maximum NEB iterations (CLI default: 40). |
| `force_tol` | `number` | no | `0.003` | Force tolerance (CLI default: 0.003). |
| `climb` | `boolean` | no | `True` | Enable Climbing-Image NEB (CLI default: True). |
| `warm_restart` | `boolean` | no | `True` | Reuse converged densities (CLI default: True). |

**Responses:** `202`, `422`

### `POST /api/v1/opt`

Submit a BFGS ground-state geometry optimization

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | CalculationDeck as a dict, YAML string, or JSON string. |
| `input_format` | `string` | no | `'yaml'` |  |
| `max_steps` | `integer` | no | `20` | Maximum BFGS optimization steps. |
| `grad_tol` | `number` | no | `0.001` | Gradient norm tolerance (Ha/Bohr). |
| `energy_tol` | `number` | no | `1e-05` | Energy change tolerance (Ha). |
| `warm_restart` | `boolean` | no | `True` | Reuse converged densities between steps. |

**Responses:** `202`, `422`

### `POST /api/v1/scan`

Submit a 1D or 2D Potential Energy Surface (PES) scan

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | CalculationDeck as a dict, YAML string, or JSON string. |
| `input_format` | `string` | no | `'yaml'` |  |
| `bond` | `string | null` | no | — | Bond indices (e.g. '0,1' or '0-1'). |
| `angle` | `string | null` | no | — | Angle indices (e.g. '0,1,2'). |
| `coord` | `any | null` | no | — | Coordinate tuple/name for 1D scan. |
| `range` | `string | null` | no | — | Scan range 'start:stop:step' (mirrors CLI --range). |
| `values` | `array[number] | null` | no | — | Explicit list of coordinate values (alternative to `range`). |
| `bond2` | `string | null` | no | — | Second bond indices for 2D scan. |
| `coord2` | `any | null` | no | — | Second coordinate for 2D scan. |
| `range2` | `string | null` | no | — | Second range 'start:stop:step' for 2D scan. |
| `values2` | `array[number] | null` | no | — | Explicit list of second-coordinate values for 2D scan. |
| `warm_restart` | `boolean` | no | `True` | Reuse converged densities between scan points. |

**Responses:** `202`, `422`

### `GET /api/v1/spectator-library`

List spectator-atom library entries (owner-scoped plus bundled curated)

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `element` | query | no | — | Filter by element symbol. |
| `site_class` | query | no | — | Filter by site class. |
| `basis_name` | query | no | — | Filter by basis set name. |
| `basis_hash` | query | no | — | Filter by canonical basis hash. |
| `tier` | query | no | — | Filter by tier (curated, standard, experimental). |
| `include_bundled` | query | no | `True` | Include read-only bundled curated catalog. |
| `limit` | query | no | `200` | Maximum entries to return. |
| `offset` | query | no | `0` | Pagination offset. |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/spectator-library/match`

Match spectator-atom library entries using exact or nearest policies

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `element` | `string` | yes | — | Target element symbol (e.g. 'Ni', 'C', 'O'). |
| `site_class` | `string | null` | no | — | Site class filter/target: bulk, surface, subsurface, step_edge, defect, molecular_fragment. |
| `crystal_structure` | `string | null` | no | — | Crystal structure descriptor (e.g. 'fcc'). |
| `facet` | `string | null` | no | — | Surface facet descriptor (e.g. '100', '111'). |
| `coordination_number` | `integer | null` | no | — | Local coordination number. |
| `r_nn_bohr` | `number | null` | no | — | Nearest-neighbor distance in Bohr. |
| `r_nn_tol_bohr` | `number` | no | `0.02` | Exact-match tolerance on r_nn_bohr (Bohr). |
| `basis_name` | `string | null` | no | — | Target STO basis name (e.g. 'SZ', 'DZ', 'DZP'). |
| `basis_hash` | `string | null` | no | — | Target canonical basis SHA-256 hash. |
| `integral_backend` | `string | null` | no | `'sto_ng'` | Integral backend ('sto_ng' or 'prolate'). |
| `sto_ng_primitives` | `integer | null` | no | `6` | Gaussian primitives per STO when sto_ng. |
| `method` | `string | null` | no | — | Optional method filter (e.g. 'masked_vb'). |
| `net_spin` | `number | null` | no | — | Target net spin (n_alpha - n_beta). |
| `net_charge` | `number | null` | no | `0.0` | Target formal/net charge. |
| `local_geometry_hash` | `string | null` | no | — | Optional local geometry SHA-256 hash. |
| `role` | `string` | no | `'frozen'` | Consumer role: 'frozen' (exact default) or 'cycle0' (nearest default). |
| `match_policy` | `string | null` | no | — | Override policy: 'exact' or 'nearest'. |
| `basis_mismatch` | `string` | no | `'error'` | Basis mismatch policy: 'error' or 'project'. |
| `allow_experimental` | `boolean` | no | `False` | Include quarantined experimental-tier entries. |
| `allow_spin_flip` | `boolean` | no | `True` | Allow matching opposite-sign spin via spin_flip. |
| `include_bundled` | `boolean` | no | `True` | Include read-only bundled curated entries. |
| `top_k` | `integer` | no | `5` | Maximum number of ranked matches to return. |

**Responses:** `200`, `422`

### `GET /api/v1/spectator-library/{entry_id}`

Inspect a spectator-atom library entry, validity report, and optional payload

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `entry_id` | path | yes | — |  |
| `include_payload` | query | no | `False` | Include full lossless v2 orbital payload. |
| `include_bundled` | query | no | `True` | Include read-only bundled curated catalog. |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `DELETE /api/v1/spectator-library/{entry_id}`

Delete an owner-scoped spectator-atom library entry

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `entry_id` | path | yes | — |  |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`

### `POST /api/v1/supercell`

Generate a periodic bulk supercell or surface slab with optional adsorbate

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `element` | `string` | no | `'Ni'` | Metal/crystal element symbol. |
| `crystal` | `string` | no | `'fcc'` | Crystal structure (fcc, bcc, hcp, sc). |
| `lattice_constant` | `number | null` | no | — | Lattice constant in Bohr (defaults to library value). |
| `bulk` | `boolean` | no | `False` | Build a 3D bulk supercell instead of a slab. |
| `miller` | `string` | no | `'1,0,0'` | Miller index for slab (e.g. '1,0,0' or '111'). |
| `layers` | `integer` | no | `3` | Number of slab layers. |
| `vacuum` | `number` | no | `15.0` | Vacuum gap in Bohr. |
| `repeat` | `string | null` | no | — | Supercell repeat (e.g. '2,2' for slab or '2,2,2' for bulk). |
| `fixed_layers` | `integer` | no | `1` | Number of bottom fixed layers. |
| `virtual_perimeter` | `boolean` | no | `False` | Add virtual perimeter atoms. |
| `auto_spin` | `boolean` | no | `False` | Assign alternating spins on bulk supercell. |
| `adsorbate` | `string | null` | no | — | Optional adsorbate (e.g. 'CO', 'NO'). |
| `site` | `string` | no | `'top'` | Adsorption site (top, bridge, hollow). |
| `height` | `number` | no | `3.5` | Adsorbate height above surface in Bohr. |
| `tilt` | `number` | no | `0.0` | Adsorbate tilt angle in degrees. |
| `basis` | `string` | no | `'DZP'` | STO basis set for deck export. |
| `output_format` | `string` | no | `'yaml'` | Export format: yaml, json, stdin, poscar, cif, xyz. |

**Responses:** `200`, `422`

### `POST /api/v1/vb`

Submit a Localized VB / MaskedVB calculation (with optional --cube export)

**Request Body (`application/json`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `deck` | `object | string` | yes | — | CalculationDeck as a dict, YAML string, or JSON string. |
| `input_format` | `string` | no | `'yaml'` |  |
| `basis` | `string | null` | no | — | Override STO basis set. |
| `method` | `string | null` | no | — | Localized VB variant: localized_vb or masked_vb. |
| `wavefunction` | `string | null` | no | — | Active-space VB wavefunction model (only 'cas' on masked_vb). |
| `domain` | `string | null` | no | — | Per-orbital AO domain mode. |
| `core_embedding` | `string | null` | no | — | Core embedding treatment. |
| `environment_embedding` | `string | null` | no | — | Frozen spectator environment embedding. |
| `spectator_update` | `string | null` | no | — | Spectator equivalence update policy: 'auto', 'super_cycle', or 'frozen'. |
| `super_cycle_basis_mismatch` | `string | null` | no | — | Policy when a super-cycle spectator basis differs from its parent: 'error' or 'project'. |
| `spectator_library` | `string | null` | no | — | Spectator-atom library mode: 'off', 'auto', or local directory path. |
| `library_match_policy` | `string | null` | no | — | Override spectator library matching policy: 'exact' or 'nearest'. |
| `library_basis_mismatch` | `string | null` | no | — | Basis mismatch policy for library-resolved spectators: 'error' or 'project'. |
| `max_super_cycles` | `integer | null` | no | — | Maximum outer super-cycle iterations. |
| `super_cycle_etol` | `number | null` | no | — | Outer super-cycle energy tolerance (Ha). |
| `super_cycle_dtol` | `number | null` | no | — | Outer super-cycle pre-mixed 1-RDM tolerance. |
| `super_cycle_damping` | `number | null` | no | — | Outer super-cycle linear damping alpha. |
| `super_cycle_diis` | `boolean | null` | no | — | Enable SVD-regularized DIIS from outer cycle 3. |
| `allow_large_auto_cas` | `boolean | null` | no | — | Explicit opt-in override to bypass the auto-generated CAS determinant-count guardrail when vb_orbital_specs is omitted. |
| `max_auto_cas_determinants` | `integer | null` | no | — | Safety ceiling on Slater determinants for auto-generated CAS active spaces when vb_orbital_specs is omitted (default 1000000). |
| `compare_regimes` | `boolean` | no | `False` | Evaluate domain regime ladder. |
| `cube` | `boolean` | no | `False` | Export total electron density Gaussian Cube (.cube) under job results. |
| `mc_pdft_functional` | `string | null` | no | — | Optional post-VB MC-PDFT functional: 'tpbe' or 'ftpbe'. |
| `mc_pdft_grid_level` | `integer | null` | no | — | MC-PDFT Becke-Lebedev molecular grid level (1..5). |
| `mc_pdft_grid_prune` | `string | null` | no | — | MC-PDFT angular pruning policy: 'nwchem_prune' or 'none'. |
| `mc_pdft_radii_adjust` | `string | null` | no | — | MC-PDFT Becke atomic radii adjustment: 'treutler', 'becke', or 'none'. |
| `mc_pdft_slab_mode` | `string | null` | no | — | Embedded-slab MC-PDFT treatment: 's1', 's2', or null (report both). |
| `mask_hops` | `integer | null` | no | — | Orbital domain mask expansion hops: 0=strict, 1=1-hop bonded neighbors (default 1 for OO-MC-PDFT, 0 elsewhere; incompatible with pt2_orbital_feedback=True). |
| `mc_pdft_optimize_orbitals` | `boolean | null` | no | — | Opt-in OO-MC-PDFT iterative masked orbital relaxation (default False). |
| `mc_pdft_opt_max_iter` | `integer | null` | no | — | Max macro-iterations for OO-MC-PDFT orbital relaxation (default 60). |
| `mc_pdft_trust_radius` | `number | null` | no | — | Initial Riemannian trust-region radius in rad (default 0.10). |
| `mc_pdft_max_ref_rise_ha` | `number | null` | no | — | Anti-collapse max CAS reference energy rise guard in Ha (default 0.25). |
| `mc_pdft_max_orb_rotation_rad` | `number | null` | no | — | Interpretability max orbital rotation guard in rad (default 0.50). |
| `mc_pdft_min_ci_overlap` | `number | null` | no | — | Root-flip guard minimum active CI overlap for OO-MC-PDFT (default 0.70). |
| `mc_pdft_cache_ao_grid` | `boolean | null` | no | — | Cache fixed-geometry AO values and gradients on quadrature grid during OO-MC-PDFT (default True). |
| `mc_pdft_skip_trial_grid_on_guard` | `boolean | null` | no | — | Skip trial on-top grid evaluation when CAS ref-rise or root-flip guard triggers (default True). |
| `fci_n_threads` | `integer | null` | no | — | Opt-in OpenMP thread count for the symmetric Fortran FCI kernel (default 1, deterministic serial). |
| `eri_storage` | `string | null` | no | — | Two-electron ERI storage policy: 'memory', 'memmap', or 'auto' (default 'auto'). |
| `eri_memory_limit_mb` | `number | null` | no | — | Memory budget ceiling in MiB before eri_storage='auto' switches to memmap (default 2048.0). |
| `scratch_dir` | `string | null` | no | — | Optional scratch directory for out-of-core ERI/grid memmap files. |
| `pt2_method` | `string | null` | no | — | Optional post-VB pair-domain PT2: 'pair_domain_pt2' or 'nevpt2' (mutually exclusive with MC-PDFT per C1). |
| `pt2_domain_tier` | `string | null` | no | — | PT2 PAO virtual domain tier: 'tier_0', 'tier_1', 'tier_2', or 'tier_full'. |
| `pt2_domain_mode` | `string | null` | no | — | PT2 smooth-PES mode: 'fixed_path' or 'tapered'. |
| `pt2_integral_mode` | `string | null` | no | — | PT2 integral mode: 'exact' or 'two_center_only'. |
| `pt2_level_shift` | `number | null` | no | — | Explicit Dyall denominator level shift (Ha; default 0.0). |
| `pt2_orbital_feedback` | `boolean | null` | no | — | Opt-in iterative masked orbital feedback (OO-PT2; default False). |
| `pt2_opt_max_iter` | `integer | null` | no | — | Max macro-iterations for OO-PT2 orbital feedback (default 25). |
| `pt2_trust_radius` | `number | null` | no | — | Initial Riemannian trust-region radius in rad (default 0.10). |
| `pt2_denom_min` | `number | null` | no | — | Explicit Dyall denominator floor guard in Ha (default 0.05). |
| `pt2_max_ref_rise_ha` | `number | null` | no | — | Anti-collapse max CAS reference energy rise guard in Ha (default 0.05). |
| `pt2_max_orb_rotation_rad` | `number | null` | no | — | Interpretability max orbital rotation guard in rad (default 0.50). |
| `pt2_large_cas_fast_koopmans` | `boolean | null` | no | — | Explicit opt-in fast Koopmans approximation for large CAS (default False). |

**Responses:** `202`, `422`

### `GET /api/v1/version`

API version, engine version, and build commit

**Parameters:**

| Name | In | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `format` | query | no | — | Response format: json, yaml, html |

**Responses:** `200`, `422`
