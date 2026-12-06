# REST API Stage 5 — Phase-2 Builders (VB Builder + Chemisorption Builder)

Stage 5 of `docs/development/rest-api-implementation-plan.md` extends the
single-page console (`phatpsy/api/console/`) with the two Phase-2 builder
panels while keeping the OpenAPI schema at the exact 25 `/api/v1` operations
and leaving all engine files untouched.

## Console Serving & Auth Seam

- `GET /console/assembler?root=C&hybridization=sp3` (`include_in_schema=False`):
  instantiates `HybridAssembler(root, hybridization)` and returns the existing
  interactive Three.js HTML from `phatpsy.visualizer.visualize_assembler`
  as-is for same-origin iframe embedding.
- **Auth-seam follow-up:** both `POST /console/viewer` and
  `GET /console/assembler` carry `Depends(require_principal)` so every console
  server call goes through the same auth seam as `/api/v1/*`.

## 1. Hybridized VB Builder Panel (`#vb-builder-panel`)

- Embeds `GET /console/assembler` in `#assembler-iframe` (defaults `root="C"`,
  `hybridization="sp3"`).
- **Export Built Structure (`POST /api/v1/assemble`):** reads the live
  same-origin assembler `state` (`{nodes, bonds}`), converts Angstrom
  `position` to Bohr `xyz`, and POSTs it to `POST /api/v1/assemble`.
- **Backwards-compatible `AssembleRequest` extension (`phatpsy/api/routes.py`):**
  - Existing quick-start fields (`root`, `hybridization`, `cap`,
    `localized_vb`) work unchanged when `nodes` is omitted.
  - Optional `basis`, `nodes` (`[{id, element, xyz, position, hybridization,
    slots}]`), and `bonds` (`[{a1, s1, a2, s2, order}]`) replay the built
    structure through `HybridAssembler` (`attach` / `cap_slot` / `form_bond` /
    `set_lone_pair`) and return the validated `CalculationDeck` via
    `to_deck()` / `to_localized_vb_deck()`.
  - The returned YAML lands in `#deck-editor` and is validated via
    `POST /api/v1/convert`.
- **YAML file-import fallback:** `#deck-file-input` on the Deck Editor allows
  loading a file saved via the assembler's built-in "Export Deck (YAML)"
  button if a browser blocks same-origin iframe state access.

## 2. Chemisorption Model Builder Panel (`#slab-builder-panel`)

- **Slab picker** (mirrors `SupercellRequest` defaults): `element="Ni"`,
  `crystal="fcc"`, `miller="1,0,0"`, `layers=3`, `repeat="2,2"`,
  `vacuum=15.0`, `fixed_layers=1`, `virtual_perimeter=false`,
  `auto_spin=false`, `basis="DZP"`.
- **Adsorbate picker** (mirrors `SupercellRequest` defaults): `adsorbate`
  (default `"CO"` in UI, empty for bare slab), `site="top"`, `height=3.5`,
  `tilt=0.0`.
- **Build Slab Deck** calls `POST /api/v1/supercell` and loads the resulting
  YAML into `#deck-editor` (validated via `POST /api/v1/convert`).
- **Run Chemisorption on Built Deck** submits the built deck to
  `POST /api/v1/chemisorption` with the selected mode (`energy`, `sites`,
  `vib`, `scls`, `all`), `site`, `lattice=4.71`, `atom="Ni1"`, and `c4v`,
  handing off to the console's live job poller.
