# REST API Worked Examples

Every example below uses the live `phatpsy.api.create_app` application and runs
verbatim against the FastAPI `TestClient` (or against a running `phatpsy serve`
instance at the same paths). For complete parameter tables and defaults, see
the [REST API Reference](reference.md).

## 1. Metadata, Validation, and Deck Builders (Sync Endpoints)

Inspect server health, validate an inline YAML deck via `POST /api/v1/convert`,
build a hybridized deck via `POST /api/v1/assemble`, and generate a surface
slab via `POST /api/v1/supercell`:

```python
from fastapi.testclient import TestClient
from phatpsy.api import create_app

client = TestClient(create_app())

health = client.get("/api/v1/health").json()
assert health["status"] in ("ok", "degraded")

# Quick-start hybridized VB methane deck
asm = client.post(
    "/api/v1/assemble",
    json={"root": "C", "hybridization": "sp3", "cap": "H", "localized_vb": True},
).json()
assert asm["num_atoms"] == 5

# Validate the assembled deck without running SCF/VB
conv = client.post(
    "/api/v1/convert",
    json={"deck": asm["yaml"], "input_format": "yaml", "target_format": "json"},
)
assert conv.status_code == 200

# Build a Ni(100) slab + CO adsorbate deck
slab = client.post(
    "/api/v1/supercell",
    json={
        "element": "Ni",
        "crystal": "fcc",
        "miller": "1,0,0",
        "layers": 2,
        "repeat": "1,1",
        "adsorbate": "CO",
        "site": "top",
        "basis": "SZ",
    },
).json()
assert slab["num_atoms"] > 2
```

## 2. Single-Point Calculation (`POST /api/v1/calculations`) and Localized VB (`POST /api/v1/vb`)

Compute endpoints return `202 Accepted` with `{job_id, status_url, created_at}`.
Poll `GET /api/v1/jobs/{job_id}` until `status` is `"done"`:

```python
import time
from fastapi.testclient import TestClient
from phatpsy.api import create_app
from phatpsy.builder import build_diatomic
from phatpsy.schema import ControlConfig

h2_deck = build_diatomic(
    "H", "H", 1.401, basis="SZ", control=ControlConfig.localized_vb(basis="SZ"),
    spin_unrestricted=False, net_spin=0, units="bohr", title="H2 SZ VB",
)

with TestClient(create_app()) as client:
    sub = client.post("/api/v1/vb", json={"deck": h2_deck.to_yaml()})
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]

    for _ in range(200):
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.02)

    assert status["status"] == "done"
    assert status["result"]["total_energy"] < -1.0
```

## 3. PES Scan (`POST /api/v1/scan`) and Geometry Optimization (`POST /api/v1/opt`)

Submit a 1D bond scan and inspect the energy points returned for client-side
plotting:

```python
import time
from fastapi.testclient import TestClient
from phatpsy.api import create_app
from phatpsy.builder import build_diatomic

h2 = build_diatomic(
    "H", "H", 1.401, basis="DZP", spins=["up", "down"], net_spin=0, units="bohr"
)

with TestClient(create_app()) as client:
    sub = client.post(
        "/api/v1/scan",
        json={"deck": h2.to_yaml(), "bond": "0,1", "range": "1.4:1.6:0.2"},
    )
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]

    for _ in range(200):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("done", "failed"):
            break
        time.sleep(0.02)

    assert res["status"] == "done"
    assert len(res["result"]["values"]) == 2
    assert len(res["result"]["energies"]) == 2
```

## 4. Volumetric Grid (`POST /api/v1/cube`) and Output Visualization

Compute a 3D electron density cube and retrieve its standalone Three.js
visualization through `/console/job-viz`:

```python
import time
from fastapi.testclient import TestClient
from phatpsy.api import create_app
from phatpsy.builder import build_diatomic
from phatpsy.schema import ControlConfig

h2_vb = build_diatomic(
    "H", "H", 1.401, basis="SZ", control=ControlConfig.localized_vb(basis="SZ"),
    spin_unrestricted=False, net_spin=0, units="bohr",
)

with TestClient(create_app()) as client:
    sub = client.post(
        "/api/v1/cube",
        json={"deck": h2_vb.to_yaml(), "density": True, "spacing": 0.8, "padding": 2.0},
    )
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]

    for _ in range(200):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("done", "failed"):
            break
        time.sleep(0.02)

    assert res["status"] == "done"
    viz = client.get(f"/console/job-viz?job_id={job_id}&kind=grid")
    assert viz.status_code == 200
    assert "text/html" in viz.headers["content-type"]
```

## 5. Job History and One-Click Re-Run (`GET /api/v1/jobs`)

Every compute endpoint records `request_json` alongside `deck_yaml` so past
jobs can be inspected and re-submitted verbatim:

```python
import time
from fastapi.testclient import TestClient
from phatpsy.api import create_app
from phatpsy.builder import build_diatomic

h2 = build_diatomic(
    "H", "H", 1.401, basis="DZP", spins=["up", "down"], net_spin=0, units="bohr"
)

with TestClient(create_app()) as client:
    first = client.post("/api/v1/calculations", json={"deck": h2.to_yaml()}).json()
    for _ in range(200):
        j1 = client.get(f"/api/v1/jobs/{first['job_id']}").json()
        if j1["status"] in ("done", "failed"):
            break
        time.sleep(0.02)

    # Re-run using the stored endpoint + request_json from GET /api/v1/jobs
    history = client.get("/api/v1/jobs").json()["jobs"]
    entry = next(j for j in history if j["job_id"] == first["job_id"])
    second = client.post(entry["endpoint"], json=entry["request_json"]).json()
    for _ in range(200):
        j2 = client.get(f"/api/v1/jobs/{second['job_id']}").json()
        if j2["status"] in ("done", "failed"):
            break
        time.sleep(0.02)

    assert abs(j1["result"]["total_energy"] - j2["result"]["total_energy"]) < 1e-10
```
