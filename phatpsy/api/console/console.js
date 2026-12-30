/* PHATPSY 2.0 REST API Phase 1 Test Console (plain vanilla JS, no build step). */
(() => {
  "use strict";

  // All 13 async compute endpoints with 1:1 CLI-mirrored flags and defaults
  const COMPUTE_ENDPOINTS = [
    {
      path: "/api/v1/calculations",
      label: "POST /api/v1/calculations (legacy phatpsy_scf)",
      cliBase: "phatpsy deck.yaml --json-stdout",
      note: "Legacy single-center phatpsy_scf driver (labeled honestly as legacy).",
      fields: [],
    },
    {
      path: "/api/v1/vb",
      label: "POST /api/v1/vb (Localized VB / MaskedVB)",
      cliBase: "phatpsy vb deck.yaml --json-stdout",
      note: "Exact-integral Localized VB / MaskedVB (MaskedVB via POST /api/v1/vb supports 'cas' only; 'pp'/'hl' are only on the 1c diatomic LocalizedVBModel path). OO-MC-PDFT, OO-PT2, and mask_hops options are YAML-configured in the Deck Editor for now.",
      fields: [
        { name: "basis", label: "--basis", type: "text", default: "" },
        { name: "method", label: "--method", type: "select", options: ["", "localized_vb", "masked_vb"], default: "" },
        { name: "wavefunction", label: "--wavefunction", type: "select", options: ["", "cas"], default: "" },
        { name: "domain", label: "--domain", type: "text", default: "" },
        { name: "compare_regimes", label: "--compare-regimes", type: "checkbox", default: false },
        { name: "cube", label: "--cube (export density)", type: "checkbox", default: false },
      ],
    },
    {
      path: "/api/v1/scan",
      label: "POST /api/v1/scan (1D / 2D PES Scan)",
      cliBase: "phatpsy scan deck.yaml",
      note: "Automated 1D or 2D Potential Energy Surface scan.",
      fields: [
        { name: "bond", label: "--bond", type: "text", default: "0,1" },
        { name: "range", label: "--range", type: "text", default: "1.4:1.6:0.2" },
        { name: "bond2", label: "--bond2 (2D)", type: "text", default: "" },
        { name: "range2", label: "--range2 (2D)", type: "text", default: "" },
        { name: "warm_restart", label: "warm_restart", type: "checkbox", default: true },
      ],
    },
    {
      path: "/api/v1/opt",
      label: "POST /api/v1/opt (BFGS Geometry Optimization)",
      cliBase: "phatpsy opt deck.yaml",
      note: "BFGS ground-state geometry relaxation.",
      fields: [
        { name: "max_steps", label: "--max-steps", type: "number", default: 20 },
        { name: "grad_tol", label: "--grad-tol", type: "number", step: "any", default: 0.001 },
        { name: "energy_tol", label: "--energy-tol", type: "number", step: "any", default: 0.00001 },
        { name: "warm_restart", label: "warm_restart", type: "checkbox", default: true },
      ],
    },
    {
      path: "/api/v1/neb",
      label: "POST /api/v1/neb (CI-NEB Transition State)",
      cliBase: "phatpsy neb initial.yaml final.yaml",
      note: "Climbing-Image Nudged Elastic Band (provide initial deck above and final deck below).",
      fields: [
        { name: "images", label: "--images", type: "number", default: 7 },
        { name: "spring", label: "--spring", type: "number", step: "any", default: 0.1 },
        { name: "max_iter", label: "--max-iter", type: "number", default: 40 },
        { name: "force_tol", label: "--force-tol", type: "number", step: "any", default: 0.003 },
        { name: "climb", label: "climb", type: "checkbox", default: true },
        { name: "warm_restart", label: "warm_restart", type: "checkbox", default: true },
      ],
    },
    {
      path: "/api/v1/md",
      label: "POST /api/v1/md (Born-Oppenheimer MD)",
      cliBase: "phatpsy md deck.yaml",
      note: "Born-Oppenheimer Molecular Dynamics trajectory.",
      fields: [
        { name: "steps", label: "--steps", type: "number", default: 50 },
        { name: "dt", label: "--dt (fs)", type: "number", step: "any", default: 0.5 },
        { name: "temp", label: "--temp (K)", type: "number", step: "any", default: 300 },
        { name: "thermostat", label: "--thermostat", type: "select", options: ["nve", "berendsen", "rescale", "andersen"], default: "nve" },
        { name: "tau", label: "--tau (fs)", type: "number", step: "any", default: 50 },
      ],
    },
    {
      path: "/api/v1/freq",
      label: "POST /api/v1/freq (Harmonic Vibrations)",
      cliBase: "phatpsy freq deck.yaml",
      note: "Harmonic vibrational normal modes and RRHO thermochemistry.",
      fields: [
        { name: "step", label: "--step", type: "number", step: "any", default: 0.005 },
        { name: "method", label: "--method", type: "select", options: ["central", "forward"], default: "central" },
        { name: "temp", label: "--temp (K)", type: "number", step: "any", default: 298.15 },
        { name: "pressure", label: "--pressure (atm)", type: "number", step: "any", default: 1.0 },
        { name: "no_project", label: "--no-project", type: "checkbox", default: false },
      ],
    },
    {
      path: "/api/v1/irc",
      label: "POST /api/v1/irc (Intrinsic Reaction Coordinate)",
      cliBase: "phatpsy irc ts_deck.yaml",
      note: "Mass-weighted steepest-descent IRC tracing from a TS deck.",
      fields: [
        { name: "step", label: "--step", type: "number", step: "any", default: 0.1 },
        { name: "max_steps", label: "--max-steps", type: "number", default: 40 },
        { name: "direction", label: "--direction", type: "select", options: ["both", "forward", "reverse"], default: "both" },
        { name: "grad_tol", label: "--grad-tol", type: "number", step: "any", default: 0.001 },
        { name: "diff_step", label: "--diff-step", type: "number", step: "any", default: 0.005 },
      ],
    },
    {
      path: "/api/v1/dimer",
      label: "POST /api/v1/dimer (Dimer Saddle Refinement)",
      cliBase: "phatpsy dimer ts_deck.yaml",
      note: "Dimer saddle refinement from deck or a completed /neb job_id.",
      fields: [
        { name: "neb_job_id", label: "neb_job_id (optional)", type: "text", default: "" },
        { name: "dimer_dist", label: "--dimer-dist", type: "number", step: "any", default: 0.005 },
        { name: "max_cycles", label: "--max-cycles", type: "number", default: 40 },
        { name: "force_tol", label: "--force-tol", type: "number", step: "any", default: 0.001 },
        { name: "rot_tol", label: "--rot-tol", type: "number", step: "any", default: 0.001 },
      ],
    },
    {
      path: "/api/v1/eom",
      label: "POST /api/v1/eom (Electronic, Optical & Magnetic)",
      cliBase: "phatpsy eom deck.yaml",
      note: "Dipole, quadrupole, polarizability, and magnetic susceptibility (CLI spacing=0.25).",
      fields: [
        { name: "spacing", label: "--spacing", type: "number", step: "any", default: 0.25 },
        { name: "temp", label: "--temp (K)", type: "number", step: "any", default: 298.15 },
        { name: "probe_wavelengths", label: "--probe-wavelengths", type: "text", default: "589.3,632.8" },
      ],
    },
    {
      path: "/api/v1/chemisorption",
      label: "POST /api/v1/chemisorption (Surface Chemisorption)",
      cliBase: "phatpsy chemisorption slab.yaml",
      note: "Adsorption energy, C4v d-band projection, lateral PES, vibrational shift, and SCLS.",
      fields: [
        { name: "mode", label: "mode", type: "select", options: ["energy", "sites", "vib", "scls", "all"], default: "energy" },
        { name: "site", label: "--site", type: "select", options: ["top", "bridge", "hollow"], default: "top" },
        { name: "lattice", label: "--lattice", type: "number", step: "any", default: 4.71 },
        { name: "atom", label: "--atom", type: "text", default: "Ni1" },
        { name: "c4v", label: "--c4v", type: "checkbox", default: false },
      ],
    },
    {
      path: "/api/v1/cube",
      label: "POST /api/v1/cube (3D Volumetric Grid / Cube)",
      cliBase: "phatpsy cube deck.yaml --density",
      note: "Compute volumetric grid + Three.js viewer (CLI defaults spacing=0.2, padding=3.0) or load stored job_id.",
      fields: [
        { name: "job_id", label: "stored job_id (sync)", type: "text", default: "" },
        { name: "density", label: "--density", type: "checkbox", default: true },
        { name: "spin_density", label: "--spin-density", type: "checkbox", default: false },
        { name: "esp", label: "--esp", type: "checkbox", default: false },
        { name: "spacing", label: "--spacing", type: "number", step: "any", default: 0.2 },
        { name: "padding", label: "--padding", type: "number", step: "any", default: 3.0 },
      ],
    },
    {
      path: "/api/v1/decompose",
      label: "POST /api/v1/decompose (Total-Energy Decomposition)",
      cliBase: "python tools/decompose_total_energy.py",
      note: "Sum-rule-verified total-energy decomposition (ASCII + TeX labels).",
      fields: [
        { name: "method", label: "--method", type: "select", options: ["exact_joint_pk", "model_potential"], default: "exact_joint_pk" },
        { name: "system_name", label: "--system (optional)", type: "select", options: ["", "CO/Ni(100)", "NO/Ni4Ni9(100)"], default: "" },
        { name: "z_bohr", label: "--z (Bohr)", type: "number", step: "any", default: "" },
      ],
    },
  ];

  const DECK_TOOLS = {
    "/api/v1/convert": [
      { name: "target_format", label: "target_format", type: "select", options: ["yaml", "json", "stdin", "xyz", "mol2", "cml"], default: "yaml" },
    ],
    "/api/v1/build": [
      { name: "xyz", label: "XYZ text", type: "text", default: "2\\nH2\\nH 0 0 0\\nH 0 0 0.74" },
      { name: "basis", label: "--basis", type: "text", default: "DZP" },
      { name: "spins", label: "--spins", type: "text", default: "up,down" },
      { name: "net_spin", label: "--net-spin", type: "number", default: 0 },
      { name: "localized_vb", label: "--localized-vb", type: "checkbox", default: false },
    ],
    "/api/v1/supercell": [
      { name: "element", label: "--element", type: "text", default: "Ni" },
      { name: "miller", label: "--miller", type: "text", default: "1,0,0" },
      { name: "layers", label: "--layers", type: "number", default: 2 },
      { name: "repeat", label: "--repeat", type: "text", default: "2,2" },
      { name: "adsorbate", label: "--adsorbate", type: "text", default: "" },
      { name: "basis", label: "--basis", type: "text", default: "SZ" },
    ],
    "/api/v1/assemble": [
      { name: "root", label: "--root", type: "text", default: "C" },
      { name: "hybridization", label: "--hybridization", type: "text", default: "sp3" },
      { name: "cap", label: "--cap", type: "text", default: "H" },
      { name: "localized_vb", label: "--localized-vb", type: "checkbox", default: true },
    ],
  };

  let activeJobId = null;
  let activeJobResult = null;
  let pollTimer = null;
  let polledJobId = null;
  const runningJobIds = new Set();
  let busyUseGifFallback = false;
  let structurePreviewSeq = 0;
  let structureViewState = { jobId: null, deckKey: null, label: "", hasContent: false };
  let jobViewState = { jobId: null, deckKey: null, label: "", hasContent: false };

  const $ = (id) => document.getElementById(id);

  const API_KEY_STORAGE_KEY = "phatpsy_api_key";

  function getStoredApiKey() {
    try {
      return (sessionStorage.getItem(API_KEY_STORAGE_KEY) || "").trim();
    } catch (_) {
      return "";
    }
  }

  function setStoredApiKey(value) {
    try {
      const v = String(value || "").trim();
      if (v) sessionStorage.setItem(API_KEY_STORAGE_KEY, v);
      else sessionStorage.removeItem(API_KEY_STORAGE_KEY);
    } catch (_) {}
  }

  function handleAuthFailure(res) {
    if (res && (res.status === 401 || res.status === 403)) {
      const hp = $("health-pill");
      if (hp) {
        hp.textContent =
          res.status === 401
            ? "auth: 401 (sign in via IAP or enter API Key)"
            : "auth: 403 (account not allowlisted)";
        hp.classList.remove("ok");
        hp.classList.add("err");
      }
    }
  }

  async function apiFetch(url, options = {}) {
    const key = getStoredApiKey();
    const opts = { ...options };
    const headers = new Headers(options.headers || {});
    if (key && !headers.has("X-API-Key") && !headers.has("Authorization")) {
      headers.set("X-API-Key", key);
    }
    opts.headers = headers;
    const res = await fetch(url, opts);
    handleAuthFailure(res);
    return res;
  }

  function normalizeDeckKey(yamlText) {
    return String(yamlText || "").trim();
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function placeholderIframeHtml(message) {
    return (
      '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />' +
      '<style>html,body{margin:0;height:100%;background:#020617;color:#94a3b8;' +
      'font-family:system-ui,-apple-system,sans-serif;display:flex;align-items:center;' +
      'justify-content:center;text-align:center;padding:1.25rem;box-sizing:border-box;font-size:0.88rem;}</style>' +
      `</head><body><div>${escapeHtml(message)}</div></body></html>`
    );
  }

  function isReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function syncBusyIndicator() {
    const indicator = $("job-busy-indicator");
    if (!indicator) return;
    const video = $("job-busy-video");
    const gif = $("job-busy-gif");
    const label = $("job-busy-label");
    const count = runningJobIds.size;
    const busy = count > 0;

    indicator.dataset.busy = String(busy);
    indicator.classList.toggle("hidden", !busy);
    if (label) {
      label.textContent = count === 1 ? "Running job…" : `${count} jobs running`;
    }

    if (busy && !isReducedMotion()) {
      if (!busyUseGifFallback && video && typeof video.canPlayType === "function") {
        if (video.canPlayType("video/webm") === "") {
          busyUseGifFallback = true;
        }
      }
      if (busyUseGifFallback) {
        if (video) {
          video.classList.add("hidden");
          try { video.pause(); } catch (_) {}
        }
        if (gif) {
          if (!gif.getAttribute("src") && gif.dataset.src) {
            gif.setAttribute("src", gif.dataset.src);
          }
          gif.classList.remove("hidden");
        }
      } else {
        if (gif) {
          gif.classList.add("hidden");
          gif.removeAttribute("src");
        }
        if (video) {
          video.classList.remove("hidden");
          const playPromise = video.play && video.play();
          if (playPromise && typeof playPromise.catch === "function") {
            playPromise.catch(() => {});
          }
        }
      }
    } else {
      if (video) {
        try {
          video.pause();
          if (!busy) video.currentTime = 0;
        } catch (_) {}
      }
      if (gif) {
        gif.classList.add("hidden");
        if (!busy) gif.removeAttribute("src");
      }
    }
  }

  function updateSelectedJobRow() {
    const table = $("jobs-table");
    if (!table) return;
    for (const tr of table.querySelectorAll("tbody tr")) {
      tr.classList.toggle("selected-job", Boolean(activeJobId && tr.dataset.jobId === activeJobId));
    }
  }

  function syncPaneContextBadges() {
    const sBadge = $("structure-viewer-context");
    const jBadge = $("job-viewer-context");
    const editorEl = $("deck-editor");
    const editorKey = editorEl ? normalizeDeckKey(editorEl.value) : "";

    if (sBadge) {
      let sText = structureViewState.hasContent ? structureViewState.label : "No deck loaded";
      let sStale = false;
      if (structureViewState.hasContent && structureViewState.jobId === null && editorKey !== structureViewState.deckKey) {
        sText += " (editor modified)";
        sStale = true;
      }
      sBadge.textContent = sText;
      sBadge.classList.toggle("stale", sStale);
    }

    if (jBadge) {
      let jText = jobViewState.label || "No job selected";
      let jStale = false;
      const bothOpen = currentViewerMode === "stacked" || currentViewerMode === "split";
      if (bothOpen && structureViewState.hasContent && jobViewState.hasContent) {
        const sameJob = Boolean(structureViewState.jobId && structureViewState.jobId === jobViewState.jobId);
        const sameDeck = Boolean(structureViewState.deckKey && jobViewState.deckKey && structureViewState.deckKey === jobViewState.deckKey);
        if (!sameJob && !sameDeck) {
          jText += " (stale — differs from structure)";
          jStale = true;
        }
      }
      jBadge.textContent = jText;
      jBadge.classList.toggle("stale", jStale);
    }
  }

  function clearStructureOutput(reason) {
    const iframe = $("structure-viewer");
    if (iframe) {
      iframe.removeAttribute("src");
      iframe.srcdoc = placeholderIframeHtml(reason || "No deck loaded.");
    }
    structureViewState = { jobId: null, deckKey: null, label: "", hasContent: false };
    syncPaneContextBadges();
  }

  function clearJobOutput(reason, labelOverride) {
    const iframe = $("grid-viewer");
    if (iframe) {
      iframe.removeAttribute("src");
      iframe.srcdoc = placeholderIframeHtml(reason || "No job output selected.");
    }
    const link = $("job-viz-link");
    if (link) link.classList.add("hidden");
    const pes = $("pes-plot-container");
    if (pes) pes.classList.add("hidden");
    jobViewState = { jobId: null, deckKey: null, label: labelOverride || "", hasContent: false };
    syncPaneContextBadges();
  }

  async function onDeckLoadedInEditor(sourceLabel) {
    if (activeJobId !== null || jobViewState.hasContent || jobViewState.jobId !== null) {
      activeJobId = null;
      activeJobResult = null;
      $("download-json-btn").disabled = true;
      $("download-yaml-btn").disabled = true;
      $("cancel-job-btn").disabled = true;
      renderResultsTable(null);
      clearJobOutput(`Deck changed (${sourceLabel}). Run a job or select one from Job History.`, "Cleared (deck changed)");
      updateSelectedJobRow();
    }
    await previewStructure({ sourceLabel, jobId: null, preserveMode: true });
  }

  function renderFields(container, fields, prefix) {
    container.innerHTML = "";
    for (const f of fields) {
      const lbl = document.createElement("label");
      lbl.textContent = f.label;
      let inp;
      if (f.type === "select") {
        inp = document.createElement("select");
        for (const opt of f.options) {
          const o = document.createElement("option");
          o.value = opt;
          o.textContent = opt || "(default)";
          if (opt === f.default) o.selected = true;
          inp.appendChild(o);
        }
      } else {
        inp = document.createElement("input");
        inp.type = f.type;
        if (f.step) inp.step = f.step;
        if (f.type === "checkbox") {
          inp.checked = Boolean(f.default);
        } else if (f.default !== "" && f.default !== undefined) {
          inp.value = String(f.default);
        }
      }
      inp.id = `${prefix}-${f.name}`;
      inp.dataset.fieldName = f.name;
      inp.dataset.fieldType = f.type;
      lbl.appendChild(inp);
      container.appendChild(lbl);
    }
  }

  function readFields(container) {
    const out = {};
    for (const inp of container.querySelectorAll("input, select")) {
      const name = inp.dataset.fieldName;
      const type = inp.dataset.fieldType;
      if (type === "checkbox") {
        out[name] = inp.checked;
      } else if (type === "number") {
        if (inp.value !== "") out[name] = Number(inp.value);
      } else {
        if (inp.value !== "") out[name] = inp.value;
      }
    }
    return out;
  }

  function setSentRequest(method, path, body, cliCmd) {
    $("sent-request").textContent = JSON.stringify({ method, path, body }, null, 2);
    if (cliCmd) $("cli-command").textContent = cliCmd;
  }

  function renderResultsTable(obj) {
    const tbody = $("results-table").querySelector("tbody");
    tbody.innerHTML = "";
    if (!obj || typeof obj !== "object") {
      tbody.innerHTML = '<tr><td colspan="2">No scalar fields.</td></tr>';
      return;
    }
    const keys = [
      "total_energy", "virial_ratio", "converged", "cycles",
      "saddle_energy", "num_steps", "final_energy_hartree",
      "ts_energy", "num_points", "sum_rule_residual", "sum_rule_passed",
      "cube_file", "mode", "site", "num_atoms",
    ];
    let rows = 0;
    for (const k of keys) {
      if (Object.prototype.hasOwnProperty.call(obj, k) && obj[k] !== null && typeof obj[k] !== "object") {
        const tr = document.createElement("tr");
        tr.innerHTML = `<th>${k}</th><td><code>${String(obj[k])}</code></td>`;
        tbody.appendChild(tr);
        rows++;
      }
    }
    if (obj.provenance) {
      for (const [pk, pv] of Object.entries(obj.provenance)) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<th>provenance.${pk}</th><td><code>${String(pv)}</code></td>`;
        tbody.appendChild(tr);
        rows++;
      }
    }
    if (rows === 0) {
      tbody.innerHTML = '<tr><td colspan="2">Completed (see JSON/YAML download for full payload).</td></tr>';
    }
  }

  async function initChrome() {
    try {
      const [hRes, vRes, eRes, exRes, dExRes, tExRes, pRes] = await Promise.all([
        apiFetch("/api/v1/health"),
        apiFetch("/api/v1/version"),
        apiFetch("/api/v1/elements"),
        apiFetch("/api/v1/examples"),
        apiFetch("/console/diabatic-examples"),
        apiFetch("/console/tutorial-examples"),
        apiFetch("/console/presets"),
      ]);
      const h = await hRes.json();
      const v = await vRes.json();
      const hp = $("health-pill");
      if (!hRes.ok || !vRes.ok) {
        const msg = (h && h.error && h.error.message) || (v && v.error && v.error.message);
        if (hRes.status === 401 || vRes.status === 401) {
          hp.textContent = msg ? `auth: 401 (${msg})` : "auth: 401 (sign in via IAP or enter API Key)";
        } else if (hRes.status === 403 || vRes.status === 403) {
          hp.textContent = msg ? `auth: 403 (${msg})` : "auth: 403 (account not allowlisted)";
        } else {
          hp.textContent = `health: HTTP ${hRes.status}`;
        }
        hp.classList.remove("ok");
        hp.classList.add("err");
        $("version-pill").textContent = "api: unauthorized";
        return;
      }
      const el = await eRes.json();
      const ex = await exRes.json();
      const dEx = dExRes.ok ? await dExRes.json() : { examples: [] };
      const tEx = tExRes.ok ? await tExRes.json() : { examples: [] };
      const pData = pRes.ok ? await pRes.json() : { presets: [] };

      hp.textContent = `health: ${h.status} (core=${h.fortran_core_available})`;
      hp.classList.remove("err");
      hp.classList.add(h.status === "ok" ? "ok" : "err");
      $("version-pill").textContent = `api ${v.api_version} | engine ${v.engine_version} (${v.build_commit})`;

      const elSel = $("elements-select");
      elSel.innerHTML = "";
      for (const sym of Object.keys(el.elements || {})) {
        const o = document.createElement("option");
        o.value = sym;
        o.textContent = sym;
        if (sym === "N") o.selected = true;
        elSel.appendChild(o);
      }

      const exSel = $("examples-select");
      exSel.innerHTML = "";
      const tutorialItems = tEx.examples || [];
      if (tutorialItems.length > 0) {
        const tGroup = document.createElement("optgroup");
        tGroup.label = "Tutorial Examples";
        for (const item of tutorialItems) {
          const o = document.createElement("option");
          o.value = `tutorial:${item.id}`;
          o.textContent = item.title;
          tGroup.appendChild(o);
        }
        exSel.appendChild(tGroup);
      }
      const diabaticItems = dEx.examples || [];
      if (diabaticItems.length > 0) {
        const dGroup = document.createElement("optgroup");
        dGroup.label = "Diabatic Crossing Examples";
        for (const item of diabaticItems) {
          const o = document.createElement("option");
          o.value = `diabatic:${item.id}`;
          o.textContent = item.title;
          dGroup.appendChild(o);
        }
        exSel.appendChild(dGroup);
      }
      const deckContainer =
        tutorialItems.length > 0 || diabaticItems.length > 0
          ? document.createElement("optgroup")
          : exSel;
      if (deckContainer !== exSel) {
        deckContainer.label = "Example YAML Decks";
        exSel.appendChild(deckContainer);
      }
      for (const item of ex.examples || []) {
        const o = document.createElement("option");
        o.value = item.name;
        o.textContent = `${item.name} (${item.num_atoms} atoms)`;
        if (item.name === "N2_localized_vb.yaml") o.selected = true;
        deckContainer.appendChild(o);
      }

      const presetSel = $("level-preset-select");
      if (presetSel) {
        presetSel.innerHTML = "";
        for (const p of pData.presets || []) {
          const o = document.createElement("option");
          o.value = p.name;
          o.textContent = p.label || p.name;
          o.title = p.description || "";
          if (p.name === "lvb_dzp") o.selected = true;
          presetSel.appendChild(o);
        }
      }
    } catch (err) {
      $("health-pill").textContent = `health: error (${err})`;
      $("health-pill").classList.add("err");
    }
  }

  async function loadDiabaticExample(exampleId) {
    const res = await apiFetch(`/console/diabatic-examples?id=${encodeURIComponent(exampleId)}`);
    const data = await res.json();
    if (!res.ok) {
      const e = data.error || {};
      $("validate-status").textContent = `Failed to load diabatic example: ${e.message || res.status}`;
      $("validate-status").className = "msg err";
      return;
    }

    let loadedYaml = "";
    if (data.default_deck) {
      const deckRes = await apiFetch(`/api/v1/examples?name=${encodeURIComponent(data.default_deck)}`);
      const deckData = deckRes.ok ? await deckRes.json() : null;
      if (deckData && deckData.yaml) {
        loadedYaml = deckData.yaml;
        $("deck-editor").value = loadedYaml;
        await onDeckLoadedInEditor(`examples/${data.default_deck}`);
      }
    } else if (activeJobId !== null || jobViewState.hasContent || jobViewState.jobId !== null) {
      activeJobId = null;
      activeJobResult = null;
      $("download-json-btn").disabled = true;
      $("download-yaml-btn").disabled = true;
      $("cancel-job-btn").disabled = true;
      updateSelectedJobRow();
    }

    const viewerUrl = data.viewer_url || `/console/diabatic-viewer?id=${encodeURIComponent(exampleId)}`;
    const iframe = $("grid-viewer");
    const link = $("job-viz-link");
    if (iframe) {
      iframe.removeAttribute("srcdoc");
      iframe.src = viewerUrl;
    }
    if (link) {
      link.href = viewerUrl;
      link.textContent = "Open diabatic crossing viewer";
      link.classList.remove("hidden");
    }
    $("pes-plot-container").classList.add("hidden");
    jobViewState = {
      jobId: null,
      deckKey: loadedYaml ? normalizeDeckKey(loadedYaml) : null,
      label: data.title,
      hasContent: true,
    };
    setPanelCollapsed("results-panel", false);
    if (currentViewerMode === "structure") {
      setViewerMode(structureViewState.hasContent ? "split" : "job");
    }
    syncPaneContextBadges();

    const prov = {};
    prov.dataset = data.dataset;
    if (data.coordinate_label) prov.coordinate_label = data.coordinate_label;
    if (data.provenance && data.provenance.basis) prov.basis = data.provenance.basis;
    if (data.provenance && data.provenance.method) prov.method = data.provenance.method;
    if (data.diabatic_crossing_bohr && data.diabatic_crossing_bohr.r_cross_bohr !== undefined) {
      const rc = Number(data.diabatic_crossing_bohr.r_cross_bohr).toFixed(4);
      const lo = data.diabatic_crossing_bohr.bracket_low_bohr;
      const hi = data.diabatic_crossing_bohr.bracket_high_bohr;
      prov.diabatic_crossing_bohr =
        lo !== undefined && hi !== undefined ? `${rc} [${lo}, ${hi}]` : rc;
    }
    if (data.minimum_adiabatic_gap) {
      prov.min_adiabatic_gap_ha = Number(data.minimum_adiabatic_gap.gap_ha).toFixed(6);
      prov.min_adiabatic_gap_coord = data.minimum_adiabatic_gap.coordinate;
    }
    if (data.description) {
      prov.description = data.description;
    }
    if (data.reference_decks) {
      for (const [role, path] of Object.entries(data.reference_decks)) {
        prov[`reference_deck_${role}`] = path;
      }
    }
    renderResultsTable({
      mode: "diabatic_crossing",
      num_points: data.num_points,
      provenance: prov,
    });
    setSentRequest(
      "GET",
      viewerUrl,
      null,
      `python -c "from phatpsy.visualizer import visualize_diabatic_crossing; visualize_diabatic_crossing('${data.dataset}', open_browser=True)"`
    );

    const refList = data.reference_decks ? Object.values(data.reference_decks).join(", ") : "";
    $("validate-status").textContent =
      `Loaded ${data.title} (${data.num_points} points, ${data.dataset})` +
      (refList ? ` — reference decks: ${refList}.` : ".");
    $("validate-status").className = "msg ok";
  }

  async function loadTutorialExample(exampleId) {
    const res = await apiFetch(`/console/tutorial-examples?id=${encodeURIComponent(exampleId)}`);
    const data = await res.json();
    if (!res.ok) {
      const e = data.error || {};
      $("validate-status").textContent = `Failed to load tutorial example: ${e.message || res.status}`;
      $("validate-status").className = "msg err";
      return;
    }
    const deckRes = await apiFetch(`/api/v1/examples?name=${encodeURIComponent(data.default_deck)}`);
    const deckData = deckRes.ok ? await deckRes.json() : null;
    if (!deckData || !deckData.yaml) {
      $("validate-status").textContent = `Failed to load deck ${data.default_deck}.`;
      $("validate-status").className = "msg err";
      return;
    }
    $("deck-editor").value = deckData.yaml;
    await onDeckLoadedInEditor(`examples/${data.default_deck}`);
    if (data.recommended_endpoint) {
      const epSel = $("endpoint-select");
      if (epSel && Array.from(epSel.options).some((o) => o.value === data.recommended_endpoint)) {
        epSel.value = data.recommended_endpoint;
        epSel.dispatchEvent(new Event("change"));
      }
    }
    const note = data.spin_note ? ` — ${data.spin_note}` : "";
    $("validate-status").textContent =
      `Loaded ${data.title} (examples/${data.default_deck}, basis ${data.basis || "deck default"})${note}`;
    $("validate-status").className = "msg ok";
  }

  async function loadSelectedExample() {
    const name = $("examples-select").value;
    if (!name) return;
    if (name.startsWith("tutorial:")) {
      await loadTutorialExample(name.slice("tutorial:".length));
      return;
    }
    if (name.startsWith("diabatic:")) {
      await loadDiabaticExample(name.slice("diabatic:".length));
      return;
    }
    const res = await apiFetch(`/api/v1/examples?name=${encodeURIComponent(name)}`);
    const data = await res.json();
    if (res.ok && data.yaml) {
      $("deck-editor").value = data.yaml;
      $("validate-status").textContent = `Loaded examples/${name} (${data.num_atoms} atoms).`;
      $("validate-status").className = "msg ok";
      await onDeckLoadedInEditor(`examples/${name}`);
    }
  }

  async function validateDeck() {
    const yamlText = $("deck-editor").value;
    const body = { deck: yamlText, input_format: "yaml", target_format: "json" };
    setSentRequest("POST", "/api/v1/convert", body, "phatpsy convert deck.yaml -o deck.json");
    const res = await apiFetch("/api/v1/convert", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    const el = $("validate-status");
    if (res.ok) {
      el.textContent = `Valid CalculationDeck (hash=${data.provenance?.deck_hash || "ok"}).`;
      el.className = "msg ok";
    } else {
      const e = data.error || {};
      el.textContent = `Validation failed (${res.status} ${e.code || ""}${e.field ? ` on ${e.field}` : ""}): ${e.message || "Invalid deck"}`;
      el.className = "msg err";
    }
  }

  function setPanelCollapsed(panelId, collapsed) {
    const panel = $(panelId);
    if (!panel) return;
    panel.classList.toggle("is-collapsed", collapsed);
    const btn = panel.querySelector(`[data-collapse-target="${panelId}"]`);
    if (btn) {
      btn.setAttribute("aria-expanded", String(!collapsed));
      btn.textContent = collapsed ? "Expand" : "Collapse";
    }
  }

  let currentViewerMode = "structure";

  function setViewerMode(mode) {
    currentViewerMode = mode;
    const stage = $("viewer-stage");
    const structPane = $("structure-viewer-pane");
    const jobPane = $("grid-viewer-pane");
    if (!stage || !structPane || !jobPane) return;

    stage.classList.toggle("layout-split", mode === "split");
    structPane.classList.toggle("hidden", mode === "job");
    jobPane.classList.toggle("hidden", mode === "structure");

    for (const btn of document.querySelectorAll("[data-viewer-mode]")) {
      const active = btn.dataset.viewerMode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    syncPaneContextBadges();
  }

  function setViewerHeightPreset(preset) {
    const cls = `height-${preset}`;
    for (const wrap of document.querySelectorAll(".viewer-scroll-wrap")) {
      wrap.classList.remove("height-compact", "height-standard", "height-tall");
      wrap.classList.add(cls);
      wrap.style.height = "";
    }
  }

  async function previewStructure(opts) {
    const options =
      opts && typeof opts === "object" && !("target" in opts && "preventDefault" in opts)
        ? opts
        : {};
    const yamlText = typeof options.yamlOverride === "string" ? options.yamlOverride : $("deck-editor").value;
    const sourceLabel = options.sourceLabel || "Editor deck";
    const jobId = options.jobId ?? null;
    const deckKey = normalizeDeckKey(yamlText);
    if (!deckKey) {
      clearStructureOutput("No deck to preview.");
      return false;
    }
    const seq = ++structurePreviewSeq;
    const res = await apiFetch("/console/viewer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ deck: yamlText, input_format: "yaml" }),
    });
    if (seq !== structurePreviewSeq) return false;
    if (res.ok) {
      $("structure-viewer").srcdoc = await res.text();
      structureViewState = { jobId, deckKey, label: sourceLabel, hasContent: true };
      setPanelCollapsed("results-panel", false);
      if (currentViewerMode === "job") {
        setViewerMode(jobViewState.hasContent ? "split" : "structure");
      }
      syncPaneContextBadges();
      return true;
    } else {
      const err = await res.json();
      $("validate-status").textContent = `Structure preview failed: ${err.error?.message || res.status}`;
      $("validate-status").className = "msg err";
      return false;
    }
  }

  async function runDeckTool() {
    const path = $("deck-tool-select").value;
    const params = readFields($("deck-tool-fields"));
    if (path === "/api/v1/convert") {
      params.deck = $("deck-editor").value;
      params.input_format = "yaml";
    } else if (path === "/api/v1/build" && params.xyz) {
      params.xyz = params.xyz.replace(/\\n/g, "\n");
    }
    setSentRequest("POST", path, params, `phatpsy ${path.split("/").pop()}`);
    const res = await apiFetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    const data = await res.json();
    if (res.ok) {
      let updatedDeck = false;
      if (data.yaml) {
        $("deck-editor").value = data.yaml;
        updatedDeck = true;
      } else if (data.content && path === "/api/v1/supercell") {
        $("deck-editor").value = data.content;
        updatedDeck = true;
      }
      renderResultsTable(data);
      $("validate-status").textContent = `${path} succeeded.`;
      $("validate-status").className = "msg ok";
      if (updatedDeck) await onDeckLoadedInEditor(path);
    } else {
      $("validate-status").textContent = `${path} failed: ${data.error?.message || res.status}`;
      $("validate-status").className = "msg err";
    }
  }

  const ENDPOINT_VIZ_KIND = {
    "/api/v1/cube": "grid",
    "/api/v1/neb": "pathway",
    "/api/v1/md": "trajectory",
    "/api/v1/freq": "vibrations",
  };
  const MULTI_INPUT_ENDPOINTS = new Set(["/api/v1/neb", "/api/v1/dimer", "/api/v1/cube"]);

  function renderPesPlot(result) {
    const wrap = $("pes-plot-container");
    const svg = $("pes-plot-svg");
    const meta = $("pes-plot-meta");
    if (!result || !Array.isArray(result.energies) || result.energies.length === 0) {
      wrap.classList.add("hidden");
      svg.innerHTML = "";
      return;
    }

    // 1D scan: result.values + result.energies (1D list)
    if (Array.isArray(result.values) && typeof result.energies[0] === "number") {
      const xs = result.values.map(Number);
      const ys = result.energies.map(Number);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const padL = 62, padR = 20, padT = 20, padB = 34;
      const w = 640 - padL - padR;
      const h = 240 - padT - padB;
      const sx = (v) => padL + (maxX > minX ? ((v - minX) / (maxX - minX)) * w : w / 2);
      const sy = (v) => padT + h - (maxY > minY ? ((v - minY) / (maxY - minY)) * h : h / 2);
      const pts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(" ");
      const circles = xs
        .map((x, i) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(ys[i]).toFixed(1)}" r="4" fill="#38bdf8"><title>${x}: ${ys[i]} Ha</title></circle>`)
        .join("");
      svg.innerHTML =
        `<line x1="${padL}" y1="${padT + h}" x2="${padL + w}" y2="${padT + h}" stroke="#475569" />` +
        `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + h}" stroke="#475569" />` +
        `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}" />` +
        circles +
        `<text x="${padL + w / 2}" y="232" fill="#94a3b8" font-size="11" text-anchor="middle">${result.coordinate_name || "Coordinate"}</text>` +
        `<text x="12" y="${padT + h / 2}" fill="#94a3b8" font-size="11" transform="rotate(-90 12 ${padT + h / 2})" text-anchor="middle">Energy (Ha)</text>`;
      meta.textContent = `1D PES (${result.coordinate_name || "q"}): ${xs.length} points | min = ${result.min_energy} Ha at ${result.min_value}`;
      wrap.classList.remove("hidden");
      return;
    }

    // 2D scan: result.values1 + result.values2 + result.energies (2D grid)
    if (Array.isArray(result.values1) && Array.isArray(result.values2) && Array.isArray(result.energies[0])) {
      const flat = result.energies.flat().map(Number);
      const minE = Math.min(...flat);
      const maxE = Math.max(...flat);
      const nx = result.values1.length;
      const ny = result.values2.length;
      const cw = 540 / Math.max(1, nx);
      const ch = 180 / Math.max(1, ny);
      let rects = "";
      for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
          const e = Number(result.energies[i][j]);
          const t = maxE > minE ? (e - minE) / (maxE - minE) : 0.5;
          const hue = Math.round(220 - t * 200);
          rects += `<rect x="${(50 + i * cw).toFixed(1)}" y="${(20 + j * ch).toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" fill="hsl(${hue},75%,45%)"><title>(${result.values1[i]}, ${result.values2[j]}): ${e} Ha</title></rect>`;
        }
      }
      svg.innerHTML = rects;
      meta.textContent = `2D PES (${result.coord1_name || "q1"} x ${result.coord2_name || "q2"}): ${nx}x${ny} grid | min = ${result.min_energy} Ha`;
      wrap.classList.remove("hidden");
      return;
    }
    wrap.classList.add("hidden");
  }

  function attachJobVisualization(jobId, endpoint, result, deckYaml) {
    const link = $("job-viz-link");
    const iframe = $("grid-viewer");
    const kind = ENDPOINT_VIZ_KIND[endpoint];
    const deckKey = normalizeDeckKey(deckYaml);
    if (kind) {
      const vizUrl = `/console/job-viz?job_id=${encodeURIComponent(jobId)}&kind=${encodeURIComponent(kind)}`;
      iframe.removeAttribute("srcdoc");
      iframe.src = vizUrl;
      link.href = vizUrl;
      link.textContent = `Open ${kind} viewer`;
      link.classList.remove("hidden");
      jobViewState = { jobId, deckKey, label: `Job ${jobId} (${kind})`, hasContent: true };
      if (currentViewerMode === "structure") {
        setViewerMode(structureViewState.hasContent ? "split" : "job");
      }
    } else if (result && result.viewer_html) {
      iframe.removeAttribute("src");
      iframe.srcdoc = result.viewer_html;
      link.classList.add("hidden");
      jobViewState = { jobId, deckKey, label: `Job ${jobId} (${endpoint})`, hasContent: true };
      if (currentViewerMode === "structure") {
        setViewerMode(structureViewState.hasContent ? "split" : "job");
      }
    } else {
      clearJobOutput(
        `Job ${jobId} (${endpoint}) has no 3D/HTML visual output. See Key Results Table below.`,
        `Job ${jobId} (no visual output)`
      );
      jobViewState.jobId = jobId;
      jobViewState.deckKey = deckKey;
    }

    if (endpoint === "/api/v1/scan") {
      renderPesPlot(result);
    } else {
      $("pes-plot-container").classList.add("hidden");
    }
    syncPaneContextBadges();
  }

  async function startPollingJob(jobId) {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    polledJobId = jobId;
    runningJobIds.add(jobId);
    syncBusyIndicator();
    await pollJobOnce(jobId, { forceRender: true });
    if (runningJobIds.has(jobId) && polledJobId === jobId) {
      pollTimer = setInterval(() => pollJobOnce(jobId), 1000);
    }
  }

  async function selectJobForViewing(job, { loadIntoEditor }) {
    activeJobId = job.job_id;
    activeJobResult = null;
    $("download-json-btn").disabled = true;
    $("download-yaml-btn").disabled = true;
    $("cancel-job-btn").disabled = false;
    if (loadIntoEditor && job.deck_yaml) {
      $("deck-editor").value = job.deck_yaml;
    }
    updateSelectedJobRow();
    setPanelCollapsed("results-panel", false);
    if (job.deck_yaml) {
      await previewStructure({
        yamlOverride: job.deck_yaml,
        sourceLabel: `Job ${job.job_id} input`,
        jobId: job.job_id,
        preserveMode: true,
      });
    } else {
      clearStructureOutput(`No input deck stored for job ${job.job_id}.`);
    }
    if (currentViewerMode === "structure") {
      setViewerMode(job.deck_yaml ? "split" : "job");
    }
    await pollJobOnce(job.job_id, { forceRender: true });
  }

  async function rerunJob(job) {
    let payload = job.request_json;
    if (!payload) {
      if (MULTI_INPUT_ENDPOINTS.has(job.endpoint)) {
        $("job-status-line").textContent = `Cannot re-run ${job.job_id} (${job.endpoint}): predates stored request_json.`;
        $("job-status-line").className = "msg err";
        return;
      }
      payload = { deck: job.deck_yaml, input_format: "yaml" };
    }
    setSentRequest("POST", job.endpoint, payload, `# Re-run of job ${job.job_id} via POST ${job.endpoint}`);
    const res = await apiFetch(job.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.status === 202) {
      const sub = await res.json();
      activeJobId = sub.job_id;
      activeJobResult = null;
      $("download-json-btn").disabled = true;
      $("download-yaml-btn").disabled = true;
      $("cancel-job-btn").disabled = false;
      $("job-status-line").textContent = `Re-ran ${job.job_id} as ${sub.job_id} -> polling ${sub.status_url}...`;
      $("job-status-line").className = "msg";
      if (job.deck_yaml) {
        await previewStructure({
          yamlOverride: job.deck_yaml,
          sourceLabel: `Job ${sub.job_id} input`,
          jobId: sub.job_id,
          preserveMode: true,
        });
      }
      clearJobOutput(`Job ${sub.job_id} queued…`, `Job ${sub.job_id} (queued)`);
      await startPollingJob(sub.job_id);
      refreshJobs();
    } else {
      const err = await res.json();
      $("job-status-line").textContent = `Re-run failed (${res.status}): ${err.error?.message || "error"}`;
      $("job-status-line").className = "msg err";
    }
  }

  async function refreshJobs() {
    const res = await apiFetch("/api/v1/jobs");
    const data = await res.json();
    const jobs = data.jobs || [];
    runningJobIds.clear();
    for (const j of jobs) {
      if (j.status === "queued" || j.status === "running") {
        runningJobIds.add(j.job_id);
      }
    }
    syncBusyIndicator();

    $("jobs-count-label").textContent = `${data.count || 0} job(s)`;
    const tbody = $("jobs-table").querySelector("tbody");
    tbody.innerHTML = "";
    for (const j of jobs.slice().reverse()) {
      const tr = document.createElement("tr");
      tr.dataset.jobId = j.job_id;
      if (activeJobId && j.job_id === activeJobId) tr.classList.add("selected-job");
      const canRerun = Boolean(j.request_json) || !MULTI_INPUT_ENDPOINTS.has(j.endpoint);
      const rerunTitle = canRerun
        ? `Re-run ${j.endpoint} with stored request`
        : "Predates stored request_json; cannot re-run multi-deck/stored-cube job";
      tr.innerHTML =
        `<td><code>${j.job_id}</code></td>` +
        `<td>${j.endpoint}</td>` +
        `<td>${j.status}</td>` +
        `<td>${j.created_at || ""}</td>` +
        `<td style="display:flex;gap:0.3rem;">` +
        `<button type="button" class="secondary" data-action="inspect" title="Load job deck into editor and view results">Inspect</button>` +
        `<button type="button" class="secondary" data-action="show-results" title="Show job output and input structure without modifying the editor">Show results</button>` +
        `<button type="button" class="secondary" data-action="rerun" ${canRerun ? "" : "disabled"} title="${rerunTitle}">Re-run</button>` +
        `</td>`;
      tr.querySelector('[data-action="inspect"]').addEventListener("click", () => {
        selectJobForViewing(j, { loadIntoEditor: true });
      });
      tr.querySelector('[data-action="show-results"]').addEventListener("click", () => {
        selectJobForViewing(j, { loadIntoEditor: false });
      });
      tr.querySelector('[data-action="rerun"]').addEventListener("click", () => rerunJob(j));
      tbody.appendChild(tr);
    }
  }

  async function pollJobOnce(jobId, opts) {
    const forceRender = Boolean(opts && opts.forceRender);
    const res = await apiFetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) return;
    const data = await res.json();

    const isRunning = data.status === "queued" || data.status === "running";
    const isTerminal = data.status === "done" || data.status === "failed" || data.status === "cancelled";
    if (isRunning) {
      runningJobIds.add(jobId);
    } else if (isTerminal) {
      runningJobIds.delete(jobId);
    }
    syncBusyIndicator();

    if (isTerminal && polledJobId === jobId) {
      clearInterval(pollTimer);
      pollTimer = null;
      polledJobId = null;
    }

    const shouldRender = forceRender || activeJobId === jobId;
    if (shouldRender) {
      activeJobId = jobId;
      $("cancel-job-btn").disabled = false;
      const line = $("job-status-line");
      line.textContent = `Job ${jobId} (${data.endpoint}): ${data.status}`;
      line.className = data.status === "done" ? "msg ok" : (data.status === "failed" ? "msg err" : "msg");

      if (data.status === "done") {
        activeJobResult = data.result;
        renderResultsTable(data.result);
        $("download-json-btn").disabled = false;
        $("download-yaml-btn").disabled = false;
        attachJobVisualization(jobId, data.endpoint, data.result, data.deck_yaml);
      } else if (data.status === "failed" || data.status === "cancelled") {
        activeJobResult = null;
        $("download-json-btn").disabled = true;
        $("download-yaml-btn").disabled = true;
        if (data.error) {
          line.textContent += ` — ${data.error.code}: ${data.error.message}`;
        }
        clearJobOutput(
          `Job ${jobId} ${data.status}.${data.error ? ` ${data.error.code}: ${data.error.message}` : ""}`,
          `Job ${jobId} (${data.status})`
        );
        jobViewState.jobId = jobId;
        jobViewState.deckKey = normalizeDeckKey(data.deck_yaml);
        syncPaneContextBadges();
      } else if (forceRender) {
        activeJobResult = null;
        $("download-json-btn").disabled = true;
        $("download-yaml-btn").disabled = true;
        clearJobOutput(`Job ${jobId} is ${data.status}…`, `Job ${jobId} (${data.status})`);
        jobViewState.jobId = jobId;
        jobViewState.deckKey = normalizeDeckKey(data.deck_yaml);
        syncPaneContextBadges();
      }
      updateSelectedJobRow();
    }

    if (isTerminal) {
      refreshJobs();
    }
  }

  async function runComputeJob() {
    const ep = COMPUTE_ENDPOINTS.find((e) => e.path === $("endpoint-select").value);
    if (!ep) return;
    const params = readFields($("endpoint-fields"));
    const deckYaml = $("deck-editor").value;

    let payload = { ...params };
    if (ep.path === "/api/v1/neb") {
      payload.initial = deckYaml;
      payload.final = $("neb-final-editor").value || deckYaml;
    } else if (ep.path === "/api/v1/dimer" && payload.neb_job_id) {
      // Seed from completed NEB job
    } else if (ep.path === "/api/v1/cube" && payload.job_id) {
      // Sync stored cube viewer/download
    } else if (ep.path === "/api/v1/decompose" && payload.system_name) {
      // Named system decomposition
    } else {
      payload.deck = deckYaml;
    }

    const flagStr = Object.entries(params)
      .map(([k, v]) => (typeof v === "boolean" ? (v ? `--${k.replace(/_/g, "-")}` : "") : `--${k.replace(/_/g, "-")} ${v}`))
      .filter(Boolean)
      .join(" ");
    setSentRequest("POST", ep.path, payload, `${ep.cliBase}${flagStr ? " " + flagStr : ""}`);

    const res = await apiFetch(ep.path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (res.status === 202) {
      const sub = await res.json();
      activeJobId = sub.job_id;
      activeJobResult = null;
      $("download-json-btn").disabled = true;
      $("download-yaml-btn").disabled = true;
      $("cancel-job-btn").disabled = false;
      $("job-status-line").textContent = `Submitted ${sub.job_id} -> polling ${sub.status_url}...`;
      $("job-status-line").className = "msg";
      if (deckYaml && normalizeDeckKey(deckYaml)) {
        if (structureViewState.hasContent && structureViewState.deckKey === normalizeDeckKey(deckYaml)) {
          structureViewState.jobId = sub.job_id;
          structureViewState.label = `Job ${sub.job_id} input`;
          syncPaneContextBadges();
        } else {
          await previewStructure({
            yamlOverride: deckYaml,
            sourceLabel: `Job ${sub.job_id} input`,
            jobId: sub.job_id,
            preserveMode: true,
          });
        }
      }
      clearJobOutput(`Job ${sub.job_id} queued…`, `Job ${sub.job_id} (queued)`);
      await startPollingJob(sub.job_id);
      refreshJobs();
    } else if (res.ok) {
      const data = await res.json();
      renderResultsTable(data);
      $("job-status-line").textContent = `Sync ${ep.path} completed (200).`;
      $("job-status-line").className = "msg ok";
    } else {
      const err = await res.json();
      $("job-status-line").textContent = `Error (${res.status} ${err.error?.code || ""}): ${err.error?.message || "Request failed"}`;
      $("job-status-line").className = "msg err";
    }
  }

  const BOHR_PER_ANGSTROM = 1.8897261246257702;

  function seedAssemblerIframe() {
    const root = ($("vb-root").value || "C").trim();
    const hyb = $("vb-hybridization").value || "sp3";
    const url = `/console/assembler?root=${encodeURIComponent(root)}&hybridization=${encodeURIComponent(hyb)}`;
    $("assembler-iframe").src = url;
    $("vb-builder-status").textContent = `Loaded interactive assembler seeded with ${root} (${hyb}).`;
    $("vb-builder-status").className = "msg ok";
  }

  async function quickStartAssemble() {
    const root = ($("vb-root").value || "C").trim();
    const hyb = $("vb-hybridization").value || "sp3";
    const basis = ($("vb-basis").value || "").trim();
    const localizedVb = $("vb-localized").checked;
    const body = { root, hybridization: hyb, cap: "H", localized_vb: localizedVb };
    if (basis) body.basis = basis;
    const cli = `phatpsy assemble --root ${root} --hybridization ${hyb} --cap H${localizedVb ? " --localized-vb" : ""}`;
    setSentRequest("POST", "/api/v1/assemble", body, cli);
    const res = await apiFetch("/api/v1/assemble", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    const el = $("vb-builder-status");
    if (res.ok && data.yaml) {
      $("deck-editor").value = data.yaml;
      el.textContent = `Assembled ${data.num_atoms} atoms into Deck Editor (hash=${data.provenance?.deck_hash || "ok"}).`;
      el.className = "msg ok";
      renderResultsTable(data);
      await validateDeck();
      await onDeckLoadedInEditor(`Assembled ${root} (${hyb})`);
    } else {
      el.textContent = `Assemble failed (${res.status}): ${data.error?.message || "error"}`;
      el.className = "msg err";
    }
  }

  async function exportBuiltStructure() {
    const iframe = $("assembler-iframe");
    const el = $("vb-builder-status");
    let builtState = null;
    try {
      builtState = iframe.contentWindow && iframe.contentWindow.eval("state");
    } catch (err) {
      el.textContent = `Could not read iframe state (${err}). Use 'Export Deck (YAML)' inside the assembler and 'Import YAML' in the Deck Editor.`;
      el.className = "msg err";
      return;
    }
    if (!builtState || !Array.isArray(builtState.nodes) || builtState.nodes.length === 0) {
      el.textContent = "Assembler has no nodes yet. Wait for the 3D view to load, then retry.";
      el.className = "msg err";
      return;
    }

    const nodes = builtState.nodes.map((n) => ({
      id: n.id,
      element: n.element,
      xyz: Array.isArray(n.position)
        ? n.position.map((c) => Number(c) * BOHR_PER_ANGSTROM)
        : undefined,
      position: Array.isArray(n.position) ? n.position.map(Number) : undefined,
      hybridization: n.hybridization || null,
      slots: (n.slots || []).map((s) => ({
        index: Number(s.index),
        slot_type: s.slot_type || "placeholder",
        direction: Array.isArray(s.direction) ? s.direction.map(Number) : undefined,
        target_atom_id: s.target_atom_id || null,
        target_slot_index: s.target_slot_index ?? null,
        bond_order: Number(s.bond_order || 1),
        placeholder_pos: Array.isArray(s.placeholder_pos) ? s.placeholder_pos.map(Number) : null,
      })),
    }));
    const bonds = (builtState.bonds || []).map((b) => ({
      a1: b.a1,
      s1: Number(b.s1 || 0),
      a2: b.a2,
      s2: Number(b.s2 || 0),
      order: Number(b.order || 1),
    }));

    const root = ($("vb-root").value || nodes[0].element || "C").trim();
    const hyb = $("vb-hybridization").value || nodes[0].hybridization || "sp3";
    const basis = ($("vb-basis").value || "").trim();
    const localizedVb = $("vb-localized").checked;
    const body = {
      root,
      hybridization: hyb,
      cap: null,
      localized_vb: localizedVb,
      nodes,
      bonds,
    };
    if (basis) body.basis = basis;

    const cli = `phatpsy assemble --root ${root} --hybridization ${hyb} --interactive`;
    setSentRequest("POST", "/api/v1/assemble", body, cli);
    const res = await apiFetch("/api/v1/assemble", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (res.ok && data.yaml) {
      $("deck-editor").value = data.yaml;
      el.textContent = `Exported ${data.num_atoms} atoms from interactive assembler via POST /api/v1/assemble (hash=${data.provenance?.deck_hash || "ok"}).`;
      el.className = "msg ok";
      renderResultsTable(data);
      await validateDeck();
      await onDeckLoadedInEditor("Interactive assembler export");
    } else {
      el.textContent = `Export failed (${res.status}): ${data.error?.message || "error"}`;
      el.className = "msg err";
    }
  }

  async function buildSlabDeck() {
    const body = {
      element: ($("slab-element").value || "Ni").trim(),
      crystal: $("slab-crystal").value || "fcc",
      miller: ($("slab-miller").value || "1,0,0").trim(),
      layers: Number($("slab-layers").value || 3),
      vacuum: Number($("slab-vacuum").value || 15.0),
      fixed_layers: Number($("slab-fixed-layers").value || 1),
      virtual_perimeter: $("slab-virtual-perimeter").checked,
      auto_spin: $("slab-auto-spin").checked,
      site: $("slab-site").value || "top",
      height: Number($("slab-height").value || 3.5),
      tilt: Number($("slab-tilt").value || 0.0),
      basis: ($("slab-basis").value || "DZP").trim(),
      output_format: "yaml",
    };
    const rep = ($("slab-repeat").value || "").trim();
    if (rep) body.repeat = rep;
    const ads = ($("slab-adsorbate").value || "").trim();
    if (ads) body.adsorbate = ads;

    let cli = `phatpsy supercell --element ${body.element} --crystal ${body.crystal} --miller ${body.miller} --layers ${body.layers}`;
    if (body.repeat) cli += ` --repeat ${body.repeat}`;
    if (body.adsorbate) cli += ` --adsorbate ${body.adsorbate} --site ${body.site} --height ${body.height} --tilt ${body.tilt}`;
    cli += ` --basis ${body.basis}`;

    setSentRequest("POST", "/api/v1/supercell", body, cli);
    const res = await apiFetch("/api/v1/supercell", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    const el = $("slab-builder-status");
    if (res.ok && data.content) {
      $("deck-editor").value = data.content;
      el.textContent = `Built ${data.num_atoms}-atom slab deck via POST /api/v1/supercell (hash=${data.provenance?.deck_hash || "ok"}).`;
      el.className = "msg ok";
      renderResultsTable(data);
      await validateDeck();
      await onDeckLoadedInEditor(`Slab ${body.element}(${body.miller})`);
    } else {
      el.textContent = `Slab build failed (${res.status}): ${data.error?.message || "error"}`;
      el.className = "msg err";
    }
  }

  async function runChemisorptionOnBuiltDeck() {
    const deckText = $("deck-editor").value;
    const body = {
      deck: deckText,
      mode: $("slab-chem-mode").value || "energy",
      site: $("slab-site").value || "top",
      lattice: Number($("slab-chem-lattice").value || 4.71),
      atom: ($("slab-chem-atom").value || "Ni1").trim(),
      c4v: $("slab-chem-c4v").checked,
    };
    const cli = `phatpsy chemisorption slab.yaml --site ${body.site} --lattice ${body.lattice}`;
    setSentRequest("POST", "/api/v1/chemisorption", body, cli);
    const res = await apiFetch("/api/v1/chemisorption", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const el = $("slab-builder-status");
    if (res.status === 202) {
      const data = await res.json();
      activeJobId = data.job_id;
      $("cancel-job-btn").disabled = false;
      $("job-status-line").textContent = `Submitted chemisorption job ${activeJobId} (queued)...`;
      $("job-status-line").className = "msg";
      el.textContent = `Submitted POST /api/v1/chemisorption job ${activeJobId} (mode=${body.mode}). Polling live status above.`;
      el.className = "msg ok";
      if (deckText && normalizeDeckKey(deckText)) {
        if (structureViewState.hasContent && structureViewState.deckKey === normalizeDeckKey(deckText)) {
          structureViewState.jobId = activeJobId;
          structureViewState.label = `Job ${activeJobId} input`;
          syncPaneContextBadges();
        } else {
          await previewStructure({
            yamlOverride: deckText,
            sourceLabel: `Job ${activeJobId} input`,
            jobId: activeJobId,
            preserveMode: true,
          });
        }
      }
      clearJobOutput(`Job ${activeJobId} queued…`, `Job ${activeJobId} (queued)`);
      await startPollingJob(activeJobId);
      refreshJobs();
    } else {
      const err = await res.json();
      el.textContent = `Chemisorption submit failed (${res.status}): ${err.error?.message || "error"}`;
      el.className = "msg err";
    }
  }

  let spectatorLibraryEntries = [];

  function renderSpectatorEntryInfo() {
    const sel = $("speclib-entry-select");
    const pre = $("speclib-entry-info");
    if (!sel || !pre) return;
    const eid = sel.value;
    const entry = spectatorLibraryEntries.find((e) => e.entry_id === eid);
    pre.textContent = entry ? JSON.stringify(entry, null, 2) : "{}";
  }

  async function refreshSpectatorLibrary() {
    const sel = $("speclib-entry-select");
    const status = $("speclib-status");
    if (!sel || !status) return;
    const params = new URLSearchParams();
    const elem = ($("speclib-filter-element")?.value || "").trim();
    const sc = ($("speclib-filter-site-class")?.value || "").trim();
    const basis = ($("speclib-filter-basis")?.value || "").trim();
    if (elem) params.set("element", elem);
    if (sc) params.set("site_class", sc);
    if (basis) params.set("basis_name", basis);
    const qs = params.toString();
    try {
      const res = await apiFetch(`/api/v1/spectator-library${qs ? `?${qs}` : ""}`);
      if (!res.ok) {
        status.textContent = `Failed to load spectator library (${res.status}).`;
        status.className = "msg err";
        return;
      }
      const data = await res.json();
      spectatorLibraryEntries = Array.isArray(data.entries) ? data.entries : [];
      sel.innerHTML = "";
      for (const e of spectatorLibraryEntries) {
        const opt = document.createElement("option");
        opt.value = e.entry_id;
        opt.textContent = `${e.entry_id} (${e.element}/${e.site_class}, ${e.basis_name}, ${e.tier})`;
        sel.appendChild(opt);
      }
      if (!spectatorLibraryEntries.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "(no matching library entries)";
        sel.appendChild(opt);
      }
      status.textContent = `Loaded ${spectatorLibraryEntries.length} spectator library entr${spectatorLibraryEntries.length === 1 ? "y" : "ies"}.`;
      status.className = "msg ok";
      renderSpectatorEntryInfo();
    } catch (err) {
      status.textContent = `Error loading spectator library: ${err}`;
      status.className = "msg err";
    }
  }

  async function insertSpectatorRefIntoYaml() {
    const sel = $("speclib-entry-select");
    const status = $("speclib-status");
    const editor = $("deck-editor");
    if (!sel || !status || !editor) return;
    const entryId = (sel.value || "").trim();
    const atomId = ($("speclib-target-atom")?.value || "").trim();
    const mode = ($("speclib-insert-mode")?.value || "frozen").trim();
    if (!entryId) {
      status.textContent = "Select a spectator library entry first.";
      status.className = "msg err";
      return;
    }
    if (!atomId) {
      status.textContent = "Enter a target atom ID (e.g. Ni2).";
      status.className = "msg err";
      return;
    }
    let yamlText = editor.value || "";
    if (!yamlText.trim()) {
      status.textContent = "Load or paste a YAML deck in the Deck Editor first.";
      status.className = "msg err";
      return;
    }

    const lines = yamlText.split(/\r?\n/);
    const refUri = `library://${entryId}`;

    // Ensure control.spectator_library: auto is present if not already set
    if (!/^\s*spectator_library\s*:/m.test(yamlText)) {
      const ctrlIdx = lines.findIndex((l) => /^control\s*:\s*$/.test(l));
      if (ctrlIdx >= 0) {
        lines.splice(ctrlIdx + 1, 0, "  spectator_library: auto");
      } else {
        lines.unshift("control:", "  spectator_library: auto");
      }
    }

    // Locate target atom block by `id: <atomId>`
    const idRe = new RegExp(`^(\\s*)(?:-\\s*)?id\\s*:\\s*['"]?${atomId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}['"]?\\s*$`);
    const idIdx = lines.findIndex((l) => idRe.test(l));
    if (idIdx < 0) {
      status.textContent = `Atom id '${atomId}' not found in the YAML Deck Editor.`;
      status.className = "msg err";
      return;
    }

    const mIndent = lines[idIdx].match(/^(\s*)(?:-\s*)?id\s*:/);
    const propIndent = `${mIndent ? mIndent[1] : "    "}${/^\s*-/.test(lines[idIdx]) ? "  " : ""}`;
    let blockStart = idIdx;
    while (blockStart > 0 && !/^\s*-\s/.test(lines[blockStart]) && !/^geometry\s*:/.test(lines[blockStart])) {
      blockStart -= 1;
    }
    let blockEnd = idIdx + 1;
    while (blockEnd < lines.length && !/^\s*-\s/.test(lines[blockEnd]) && !/^[A-Za-z_][A-Za-z0-9_]*\s*:/.test(lines[blockEnd])) {
      blockEnd += 1;
    }

    // Update or append embedded_state and fixed_state (when frozen)
    const embIdx = lines.findIndex((l, i) => i >= blockStart && i < blockEnd && /^\s*embedded_state\s*:/.test(l));
    if (embIdx >= 0) {
      lines[embIdx] = `${propIndent}embedded_state: "${refUri}"`;
    } else {
      lines.splice(blockEnd, 0, `${propIndent}embedded_state: "${refUri}"`);
      blockEnd += 1;
    }
    if (mode === "frozen") {
      const fxIdx = lines.findIndex((l, i) => i >= blockStart && i < blockEnd && /^\s*fixed_state\s*:/.test(l));
      if (fxIdx >= 0) {
        lines[fxIdx] = `${propIndent}fixed_state: true`;
      } else {
        lines.splice(blockEnd, 0, `${propIndent}fixed_state: true`);
      }
    }

    editor.value = lines.join("\n");
    status.textContent = `Inserted ${refUri} on atom '${atomId}' (${mode}). Validating deck…`;
    status.className = "msg ok";
    await validateDeck();
  }

  async function exportActiveJobSpectator() {
    const status = $("speclib-status");
    if (!status) return;
    if (!activeJobId) {
      status.textContent = "Select a completed job from Job History before exporting a spectator state.";
      status.className = "msg err";
      return;
    }
    const atomId = ($("speclib-export-atom")?.value || "").trim();
    const siteClass = ($("speclib-export-site-class")?.value || "surface").trim();
    if (!atomId) {
      status.textContent = "Enter a source atom ID (e.g. Ni1).";
      status.className = "msg err";
      return;
    }
    try {
      const res = await apiFetch(`/api/v1/jobs/${encodeURIComponent(activeJobId)}/export-spectator`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ atom_id: atomId, site_class: siteClass }),
      });
      const data = await res.json();
      if (!res.ok) {
        status.textContent = `Export failed (${res.status}): ${data.error?.message || "error"}`;
        status.className = "msg err";
        return;
      }
      status.textContent = `Exported ${data.entry_id} (${data.content_hash}) from job ${activeJobId}.`;
      status.className = "msg ok";
      await refreshSpectatorLibrary();
    } catch (err) {
      status.textContent = `Export error: ${err}`;
      status.className = "msg err";
    }
  }

  function triggerDownload(filename, text, mime) {
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  document.addEventListener("DOMContentLoaded", () => {
    const epSel = $("endpoint-select");
    for (const ep of COMPUTE_ENDPOINTS) {
      const o = document.createElement("option");
      o.value = ep.path;
      o.textContent = ep.label;
      epSel.appendChild(o);
    }

    const syncEndpointUI = () => {
      const ep = COMPUTE_ENDPOINTS.find((e) => e.path === epSel.value) || COMPUTE_ENDPOINTS[0];
      $("endpoint-note").textContent = ep.note;
      renderFields($("endpoint-fields"), ep.fields, "ep");
      $("neb-final-wrap").classList.toggle("hidden", ep.path !== "/api/v1/neb");
    };
    epSel.addEventListener("change", syncEndpointUI);
    syncEndpointUI();

    const syncDeckToolUI = () => {
      const path = $("deck-tool-select").value;
      renderFields($("deck-tool-fields"), DECK_TOOLS[path] || [], "dt");
    };
    $("deck-tool-select").addEventListener("change", syncDeckToolUI);
    syncDeckToolUI();

    $("load-example-btn").addEventListener("click", loadSelectedExample);
    $("validate-deck-btn").addEventListener("click", validateDeck);
    $("preview-structure-btn").addEventListener("click", previewStructure);
    $("run-deck-tool-btn").addEventListener("click", runDeckTool);
    $("run-job-btn").addEventListener("click", runComputeJob);
    $("refresh-jobs-btn").addEventListener("click", refreshJobs);
    $("cancel-job-btn").addEventListener("click", async () => {
      if (!activeJobId) return;
      const res = await apiFetch(`/api/v1/jobs/${encodeURIComponent(activeJobId)}`, { method: "DELETE" });
      const data = await res.json();
      $("job-status-line").textContent = `DELETE ${activeJobId}: ${data.action || res.status}`;
      refreshJobs();
    });
    $("inspect-element-btn").addEventListener("click", async () => {
      const sym = $("elements-select").value;
      const res = await apiFetch(`/api/v1/elements/${encodeURIComponent(sym)}`);
      const data = await res.json();
      setSentRequest("GET", `/api/v1/elements/${sym}`, null, `phatpsy elements ${sym}`);
      renderResultsTable(data);
    });
    $("download-json-btn").addEventListener("click", () => {
      if (!activeJobId || !activeJobResult) return;
      triggerDownload(`${activeJobId}.json`, JSON.stringify(activeJobResult, null, 2), "application/json");
    });
    $("download-yaml-btn").addEventListener("click", async () => {
      if (!activeJobId) return;
      const res = await apiFetch(`/api/v1/jobs/${encodeURIComponent(activeJobId)}?format=yaml`);
      if (res.ok) {
        triggerDownload(`${activeJobId}.yaml`, await res.text(), "application/yaml");
      }
    });

    // Stage 5: Deck file import fallback + Hybridized VB Builder + Chemisorption Model Builder
    const fileInput = $("deck-file-input");
    if (fileInput) {
      fileInput.addEventListener("change", async (ev) => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) return;
        $("deck-editor").value = await file.text();
        await validateDeck();
        await onDeckLoadedInEditor(file.name);
      });
    }
    const applyPresetBtn = $("apply-preset-btn");
    if (applyPresetBtn) {
      applyPresetBtn.addEventListener("click", async () => {
        const presetSel = $("level-preset-select");
        const yamlText = $("deck-editor").value;
        if (!presetSel || !presetSel.value) return;
        if (!yamlText || !yamlText.trim()) {
          $("validate-status").textContent = "Load an example or paste a YAML deck before applying a preset.";
          $("validate-status").className = "msg err";
          return;
        }
        try {
          const res = await apiFetch("/console/apply-preset", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ yaml: yamlText, preset: presetSel.value }),
          });
          const data = await res.json();
          if (!res.ok) {
            const e = data.error || {};
            $("validate-status").textContent = `Preset error: ${e.message || res.status}`;
            $("validate-status").className = "msg err";
            return;
          }
          $("deck-editor").value = data.yaml;
          const diffView = $("preset-diff-view");
          if (diffView) diffView.textContent = data.yaml_diff || "(no YAML changes)";
          const notesEl = $("preset-notes");
          if (notesEl) {
            const notes = Array.isArray(data.notes) ? data.notes : [];
            const header = `Applied preset '${data.preset.name}' (deck_hash: ${(data.deck_hash || "").slice(0, 12)}).`;
            notesEl.textContent = notes.length ? `${header} ${notes.join(" ")}` : header;
            notesEl.className = "msg ok";
          }
          const diffDetails = $("preset-diff-details");
          if (diffDetails) diffDetails.open = true;
          $("validate-status").textContent = `Applied level preset '${data.preset.name}' into YAML Deck Editor.`;
          $("validate-status").className = "msg ok";
          await onDeckLoadedInEditor(`preset:${data.preset.name}`);
        } catch (err) {
          $("validate-status").textContent = `Failed to apply preset: ${err}`;
          $("validate-status").className = "msg err";
        }
      });
    }
    const deckEditor = $("deck-editor");
    if (deckEditor) {
      deckEditor.addEventListener("input", () => syncPaneContextBadges());
    }
    const busyVideoSource = document.querySelector("#job-busy-video source");
    if (busyVideoSource) {
      busyVideoSource.addEventListener("error", () => {
        busyUseGifFallback = true;
        syncBusyIndicator();
      });
    }
    if (window.matchMedia) {
      const rmQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
      if (typeof rmQuery.addEventListener === "function") {
        rmQuery.addEventListener("change", () => syncBusyIndicator());
      }
    }
    $("vb-seed-btn").addEventListener("click", seedAssemblerIframe);
    $("vb-quickstart-btn").addEventListener("click", quickStartAssemble);
    $("vb-export-btn").addEventListener("click", exportBuiltStructure);
    $("slab-build-btn").addEventListener("click", buildSlabDeck);
    $("slab-run-chemisorption-btn").addEventListener("click", runChemisorptionOnBuiltDeck);
    const speclibRefreshBtn = $("speclib-refresh-btn");
    if (speclibRefreshBtn) speclibRefreshBtn.addEventListener("click", refreshSpectatorLibrary);
    const speclibSelect = $("speclib-entry-select");
    if (speclibSelect) speclibSelect.addEventListener("change", renderSpectatorEntryInfo);
    const speclibInsertBtn = $("speclib-insert-btn");
    if (speclibInsertBtn) speclibInsertBtn.addEventListener("click", insertSpectatorRefIntoYaml);
    const speclibExportBtn = $("speclib-export-btn");
    if (speclibExportBtn) speclibExportBtn.addEventListener("click", exportActiveJobSpectator);

    // Responsive collapsible cards, viewer tabs, and height presets
    for (const btn of document.querySelectorAll("[data-collapse-target]")) {
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.collapseTarget;
        const panel = $(targetId);
        if (!panel) return;
        setPanelCollapsed(targetId, !panel.classList.contains("is-collapsed"));
      });
    }
    for (const btn of document.querySelectorAll("[data-viewer-mode]")) {
      btn.addEventListener("click", () => setViewerMode(btn.dataset.viewerMode));
    }
    const heightSel = $("viewer-height-select");
    if (heightSel) {
      heightSel.addEventListener("change", () => setViewerHeightPreset(heightSel.value));
    }
    const expandAllBtn = $("layout-expand-all-btn");
    if (expandAllBtn) {
      expandAllBtn.addEventListener("click", () => {
        for (const id of ["deck-editor-panel", "run-panel", "results-panel", "vb-builder-panel", "slab-builder-panel", "spectator-library-panel"]) {
          setPanelCollapsed(id, false);
        }
      });
    }
    const focusViewersBtn = $("layout-focus-viewers-btn");
    if (focusViewersBtn) {
      focusViewersBtn.addEventListener("click", () => {
        setPanelCollapsed("deck-editor-panel", true);
        setPanelCollapsed("run-panel", true);
        setPanelCollapsed("slab-builder-panel", true);
        setPanelCollapsed("results-panel", false);
        const meta = $("results-meta-details");
        if (meta) meta.open = false;
        const resPanel = $("results-panel");
        if (resPanel) resPanel.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
    const toggleBuildersBtn = $("layout-collapse-builders-btn");
    if (toggleBuildersBtn) {
      toggleBuildersBtn.addEventListener("click", () => {
        const vb = $("vb-builder-panel");
        const shouldCollapse = vb ? !vb.classList.contains("is-collapsed") : true;
        setPanelCollapsed("vb-builder-panel", shouldCollapse);
        setPanelCollapsed("slab-builder-panel", shouldCollapse);
      });
    }
    setViewerMode("structure");

    const apiKeyInput = $("api-key-input");
    if (apiKeyInput) {
      apiKeyInput.value = getStoredApiKey();
      apiKeyInput.addEventListener("change", () => {
        setStoredApiKey(apiKeyInput.value);
        initChrome();
        refreshJobs();
        refreshSpectatorLibrary();
      });
    }
    initChrome();
    seedAssemblerIframe();
    refreshJobs();
    refreshSpectatorLibrary();
  });
})();
