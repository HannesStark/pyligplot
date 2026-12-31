/* pyligplot Web Worker: Pyodide 0.29 + RDKit.js 2026.9.3 WASM + real pyligplot engine */

const PYODIDE_BASE = "https://cdn.jsdelivr.net/pyodide/v0.29.0/full/";
const RDKIT_BASE = "https://unpkg.com/@rdkit/rdkit@2026.9.3/dist/";

let pyodide = null;
let RDKit = null;
const fetchedCcdTried = new Set();

function postStatus(phase, detail) {
  self.postMessage({ type: "status", phase, detail });
}

function syncFetchCcdCif(resName) {
  const rn = String(resName || "").trim().toUpperCase();
  if (!rn || rn.length > 5 || !/^[A-Z0-9]+$/.test(rn) || fetchedCcdTried.has(rn)) {
    return null;
  }
  fetchedCcdTried.add(rn);
  try {
    const xhr = new XMLHttpRequest();
    xhr.open("GET", `https://files.rcsb.org/ligands/download/${encodeURIComponent(rn)}.cif`, false);
    xhr.send(null);
    if (xhr.status === 200 && xhr.responseText && xhr.responseText.includes("data_")) {
      return xhr.responseText;
    }
  } catch (_e) {
    // Offline or custom non-CCD ligand (e.g. LIG, ZZZ) — fall back cleanly to geometric bond inference
  }
  return null;
}

async function prefetchMissingCcds(resNames) {
  const todo = resNames
    .map((r) => String(r || "").trim().toUpperCase())
    .filter((rn) => rn && rn.length <= 5 && /^[A-Z0-9]+$/.test(rn) && !fetchedCcdTried.has(rn));
  if (!todo.length) return;
  for (const rn of todo) fetchedCcdTried.add(rn);

  const registerFn = pyodide.globals.get("_web_register_ccd_cif");
  await Promise.all(
    todo.map(async (rn) => {
      try {
        const resp = await fetch(`https://files.rcsb.org/ligands/download/${encodeURIComponent(rn)}.cif`);
        if (resp.ok) {
          const txt = await resp.text();
          if (txt && txt.includes("data_")) {
            registerFn(rn, txt);
          }
        }
      } catch (_e) {
        // Ignore network/404 errors for custom ligands
      }
    })
  );
  registerFn.destroy();
}

async function initEngine() {
  postStatus("loading", "Loading RDKit WebAssembly...");
  importScripts(`${RDKIT_BASE}RDKit_minimal.js`);
  RDKit = await self.initRDKitModule({
    locateFile: (file) => `${RDKIT_BASE}${file}`,
  });
  try {
    RDKit.disable_logging();
  } catch (_e) {}

  postStatus("loading", "Loading Python runtime (Pyodide)...");
  importScripts(`${PYODIDE_BASE}pyodide.js`);
  pyodide = await self.loadPyodide({ indexURL: PYODIDE_BASE });

  postStatus("loading", "Loading NumPy & SciPy...");
  await pyodide.loadPackage(["numpy", "scipy"]);

  postStatus("loading", "Installing pyligplot modules...");
  const [manifestResp, ccdResp, shimResp] = await Promise.all([
    fetch("py/manifest.json"),
    fetch("py/ccd_builtin.json"),
    fetch("py/pyligplot_web_shims.py"),
  ]);
  if (!manifestResp.ok || !ccdResp.ok || !shimResp.ok) {
    throw new Error("Failed to load pyligplot web assets.");
  }
  const manifest = await manifestResp.json();
  const ccdJsonText = await ccdResp.text();
  const shimCode = await shimResp.text();

  pyodide.FS.mkdirTree("/pyapp/pyligplot");
  pyodide.FS.mkdirTree("/work");
  pyodide.FS.writeFile("/pyapp/pyligplot_web_shims.py", shimCode);

  const modTexts = await Promise.all(
    manifest.modules.map(async (fname) => {
      const r = await fetch(`py/pyligplot/${fname}`);
      if (!r.ok) throw new Error(`Failed to fetch pyligplot/${fname}`);
      return [fname, await r.text()];
    })
  );
  for (const [fname, code] of modTexts) {
    pyodide.FS.writeFile(`/pyapp/pyligplot/${fname}`, code);
  }

  // Expose RDKit.js handle, built-in CCD JSON, and sync CCD fetcher to Python
  self._PYLIGPLOT_RDKIT = RDKit;
  self._PYLIGPLOT_CCD_JSON = ccdJsonText;
  self._PYLIGPLOT_SYNC_FETCH_CCD = syncFetchCcdCif;

  // Mark built-in CCD residues as already cached so we never fetch them over network
  try {
    const ccdObj = JSON.parse(ccdJsonText);
    for (const key of Object.keys(ccdObj)) {
      fetchedCcdTried.add(key.toUpperCase());
    }
  } catch (_e) {}

  await pyodide.runPythonAsync(`
import gzip, io, json, re, sys
from pathlib import Path
import js

if "/pyapp" not in sys.path:
    sys.path.insert(0, "/pyapp")

import pyligplot_web_shims as _shims
_shims.configure_web_runtime(
    rdkit_js=js._PYLIGPLOT_RDKIT,
    ccd_builtin=json.loads(str(js._PYLIGPLOT_CCD_JSON)),
    ccd_fetch_hook=lambda rn: js._PYLIGPLOT_SYNC_FETCH_CCD(rn),
)
_shims.install_shims()

from pyligplot import ContactParams, antibody, dimplot, ligplot, render_postscript, render_svg
from pyligplot.antibody import detect_antibody_antigen
from pyligplot.render import write_contacts_tsv
from pyligplot.structure import discover_ligands, load_structure

_CACHED_STRUCT = {}

def _web_register_ccd_cif(rn: str, txt: str) -> None:
    _shims.register_ccd_cif(rn, txt)

def _web_scan_resnames(path_str: str) -> list[str]:
    p = Path(path_str)
    raw = gzip.decompress(p.read_bytes()) if p.suffix.lower() == ".gz" else p.read_bytes()
    txt = raw.decode("utf-8", errors="ignore")
    names = set()
    if any(s in (".cif", ".mmcif") for s in [x.lower() for x in p.suffixes]):
        cf = _shims.CIFFile.read(io.StringIO(txt))
        if "atom_site" in cf.block:
            cat = cf.block["atom_site"]
            col = "auth_comp_id" if "auth_comp_id" in cat else ("label_comp_id" if "label_comp_id" in cat else None)
            if col:
                for rn in cat._cols[col]:
                    rnu = str(rn).strip().upper()
                    if rnu and rnu not in _shims._CCD_CACHE:
                        names.add(rnu)
    else:
        for ln in txt.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 20:
                rnu = ln[17:20].strip().upper()
                if rnu and rnu not in _shims._CCD_CACHE:
                    names.add(rnu)
    return sorted(names)

def _web_inspect(path_str: str, model: int = 1, assembly_id: str | None = None, altloc: str | None = None) -> str:
    st = load_structure(
        path_str,
        model=model,
        assembly_id=(assembly_id or None),
        altloc=(altloc or None),
        compute_sasa=False,
    )
    all_ligs = discover_ligands(st, include_buffers=True, include_metals=True)
    primary_ligs = discover_ligands(st, include_buffers=False, include_metals=True)
    primary_keys = {c.primary.short_id() for c in primary_ligs}

    ab_hint = None
    try:
        anns, ags = detect_antibody_antigen(st, scheme="kabat")
        ab_hint = {
            "antibody_chains": [{"chain": a.chain_id, "type": a.chain_type} for a in anns],
            "antigen_chains": ags,
        }
    except Exception:
        ab_hint = None

    # Suggest strongest contacting polymer chain pair for DIMPLOT default
    poly = sorted(st.polymer_chains)
    default_d1 = poly[0] if len(poly) >= 1 else ""
    default_d2 = poly[1] if len(poly) >= 2 else (poly[0] if len(poly) == 1 else "")
    if len(poly) >= 2:
        from scipy.spatial import cKDTree
        best_pair = (poly[0], poly[1])
        best_cnt = -1
        trees = {}
        for ch in poly[:12]:
            idx = st.heavy_indices(st.chain_residues(ch, polymer_only=True))
            if len(idx) > 0:
                trees[ch] = cKDTree(st.atoms.coord[idx])
        chs = list(trees.keys())
        for i in range(len(chs)):
            for j in range(i + 1, len(chs)):
                cnt = sum(len(x) for x in trees[chs[i]].query_ball_tree(trees[chs[j]], r=4.5))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_pair = (chs[i], chs[j])
        default_d1, default_d2 = best_pair

    payload = {
        "name": st.name,
        "n_atoms": int(len(st.atoms)),
        "protein_chains": sorted(st.protein_chains),
        "nucleic_chains": sorted(st.nucleic_chains),
        "polymer_chains": poly,
        "default_domain1": default_d1,
        "default_domain2": default_d2,
        "antibody_hint": ab_hint,
        "warnings": list(st.warnings),
        "ligands": [
            {
                "id": f"{c.primary.res_name}:{c.primary.chain_id}:{c.primary.res_id}",
                "res_name": c.primary.res_name,
                "chain_id": c.primary.chain_id,
                "res_id": int(c.primary.res_id),
                "display_name": c.display_name,
                "category": c.category,
                "n_heavy_atoms": int(c.n_heavy_atoms),
                "covalent": bool(c.covalent_to_polymer),
                "is_primary": c.primary.short_id() in primary_keys,
            }
            for c in all_ligs
        ],
    }
    return json.dumps(payload)

def _web_render(req_json: str) -> str:
    req = json.loads(req_json)
    mode = req["mode"]
    path_str = req["path"]
    lig_file = req.get("ligand_file") or None
    params = ContactParams(
        hb_da_max=float(req.get("hb_da_max", 3.35)),
        hb_ha_max=float(req.get("hb_ha_max", 2.70)),
        nb_max=float(req.get("nb_max", 3.90)),
        nonbonded_mode=req.get("nonbonded_mode", "hbplus"),
        include_waters=bool(req.get("include_waters", True)),
        filter_waters=bool(req.get("filter_waters", True)),
        include_salts=bool(req.get("include_salts", False)),
        use_hydride=bool(req.get("use_hydride", True)),
    )
    common = dict(
        model=int(req.get("model", 1)),
        assembly_id=(req.get("assembly_id") or None),
        altloc=(req.get("altloc") or None),
        sasa=bool(req.get("sasa", False)),
        theme=req.get("theme", "modern"),
        title=(req.get("title") or None),
        show_atom_names=bool(req.get("show_atom_names", True)),
        show_legend=bool(req.get("show_legend", True)),
        params=params,
    )

    if mode == "ligplot":
        if lig_file is not None:
            lp = Path(lig_file)
            if lp.suffix.lower() in (".cif", ".mmcif", ".pdb", ".ent"):
                chk = load_structure(lp, compute_sasa=False)
                if len(chk.atoms) > 250 or len(chk.polymer_chains) > 0:
                    raise ValueError(
                        f"{lp.name.removeprefix('lig_')} contains {len(chk.atoms)} atoms "
                        f"({len(chk.polymer_chains)} polymer chain(s)) and looks like a full macromolecular "
                        "structure. Upload it in the top Structure box instead of Separate docked ligand file."
                    )
        res = ligplot(
            path_str,
            ligand=(req.get("ligand") or None),
            chain=(req.get("chain") or None),
            res_id=(int(req["res_id"]) if req.get("res_id") not in (None, "") else None),
            ligand_file=lig_file,
            smiles=(req.get("smiles") or None),
            truncate_cofactors=bool(req.get("truncate_cofactors", True)),
            **common,
        )
    elif mode == "dimplot":
        res = dimplot(
            path_str,
            domain1=req["domain1"],
            domain2=req["domain2"],
            sequence_order=bool(req.get("sequence_order", False)),
            max_per_row=int(req.get("max_per_row", 10)),
            orientation=req.get("orientation", "landscape"),
            **common,
        )
    elif mode == "antibody":
        ag_raw = (req.get("antigen") or "").strip()
        res = antibody(
            path_str,
            heavy=(req.get("heavy") or None),
            light=(req.get("light") or None),
            antigen=(ag_raw or None),
            scheme=req.get("scheme", "kabat"),
            pre_numbered=bool(req.get("pre_numbered", False)),
            max_per_row=int(req.get("max_per_row", 10)),
            orientation=req.get("orientation", "landscape"),
            **common,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    th = req.get("theme", "modern")
    svg_txt = render_svg(res.scene, theme=th)
    ps_txt = render_postscript(res.scene, theme=th, eps=False)
    eps_txt = render_postscript(res.scene, theme=th, eps=True)
    tsv_path = Path("/work/_contacts.tsv")
    write_contacts_tsv(res.contacts, tsv_path)
    tsv_txt = tsv_path.read_text(encoding="utf-8")

    # Build structured contact rows for the browser table
    rows = []
    for rec in res.contacts.explicit_residue_bonds() + res.contacts.water_hbonds + res.contacts.hydrophobic:
        rows.append({
            "kind": rec.kind,
            "res_a": rec.residue_a.label(),
            "atom_a": rec.atom_name_a,
            "res_b": rec.residue_b.label(),
            "atom_b": rec.atom_name_b,
            "dist": round(float(rec.distance), 2),
            "h_dist": round(float(rec.h_distance), 2) if rec.h_distance is not None else None,
            "dha": round(float(rec.dha_angle), 1) if rec.dha_angle is not None else None,
            "water": rec.water_residue.label() if rec.water_residue is not None else "",
        })

    m = res.scene.metrics
    cdr_summary = []
    if res.cdr_annotations:
        for ann in res.cdr_annotations:
            cdr_summary.append({"chain": ann.chain_id, "type": ann.chain_type, "scheme": ann.scheme, "method": ann.method})

    return json.dumps({
        "mode": res.scene.mode,
        "title": res.scene.title,
        "svg": svg_txt,
        "ps": ps_txt,
        "eps": eps_txt,
        "tsv": tsv_txt,
        "warnings": list(res.scene.warnings),
        "cdr_summary": cdr_summary,
        "contacts": rows,
        "metrics": {
            "hbonds": int(m.n_hbonds),
            "salt_bridges": int(m.n_salt_bridges),
            "metal_bonds": int(m.n_metal_bonds),
            "covalent_bonds": int(m.n_covalent_bonds),
            "disulfide_bonds": int(m.n_disulfide_bonds),
            "hydrophobic_residues": int(m.n_hydrophobic_residues),
            "waters": int(m.n_waters),
            "n_rows": int(m.n_rows),
        },
    })
  `);

  postStatus("ready", "Ready");
}

function writeWorkFile(name, bytes) {
  const safe = String(name || "structure.cif").replace(/[^A-Za-z0-9._-]/g, "_");
  const full = `/work/${safe}`;
  pyodide.FS.writeFile(full, new Uint8Array(bytes));
  return full;
}

self.onmessage = async (ev) => {
  const { id, action, payload } = ev.data;
  try {
    if (action === "init") {
      await initEngine();
      self.postMessage({ id, ok: true, result: { rdkitVersion: RDKit.version() } });
      return;
    }

    if (!pyodide) {
      throw new Error("Engine is still initializing.");
    }

    if (action === "inspect") {
      postStatus("busy", "Reading structure...");
      const path = writeWorkFile(payload.filename, payload.bytes);

      const scanFn = pyodide.globals.get("_web_scan_resnames");
      const missingProxy = scanFn(path);
      const missingList = missingProxy.toJs();
      missingProxy.destroy();
      scanFn.destroy();

      if (missingList.length > 0) {
        postStatus("busy", `Fetching ${missingList.length} CCD ligand definition(s)...`);
        await prefetchMissingCcds(missingList);
      }

      postStatus("busy", "Analyzing chains & ligands...");
      const inspectFn = pyodide.globals.get("_web_inspect");
      const outJson = inspectFn(
        path,
        Number(payload.model || 1),
        payload.assembly_id || null,
        payload.altloc || null
      );
      inspectFn.destroy();
      postStatus("ready", "Ready");
      self.postMessage({ id, ok: true, result: { path, ...JSON.parse(outJson) } });
      return;
    }

    if (action === "render") {
      postStatus("busy", `Computing ${payload.mode.toUpperCase()} diagram...`);
      const req = { ...payload };
      if (payload.ligandBytes && payload.ligandFilename) {
        req.ligand_file = writeWorkFile(`lig_${payload.ligandFilename}`, payload.ligandBytes);
      }
      delete req.ligandBytes;
      delete req.ligandFilename;

      const renderFn = pyodide.globals.get("_web_render");
      const outJson = renderFn(JSON.stringify(req));
      renderFn.destroy();
      postStatus("ready", "Ready");
      self.postMessage({ id, ok: true, result: JSON.parse(outJson) });
      return;
    }

    throw new Error(`Unknown worker action: ${action}`);
  } catch (err) {
    postStatus("ready", "Ready");
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
