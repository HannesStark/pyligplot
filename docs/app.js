/* pyligplot minimalistic web client */

const state = {
  ready: false,
  busy: false,
  mode: "ligplot",
  view: "diagram",
  fileBytes: null,
  fileName: null,
  workPath: null,
  ligFileBytes: null,
  ligFileName: null,
  inspectData: null,
  lastResult: null,
  zoom: 1,
  panX: 0,
  panY: 0,
  svgW: 800,
  svgH: 600,
  nextReqId: 1,
  pending: new Map(),
};

const $ = (id) => document.getElementById(id);

const worker = new Worker("worker.js");
worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "status") {
    setEngineStatus(msg.phase, msg.detail);
    return;
  }
  const entry = state.pending.get(msg.id);
  if (!entry) return;
  state.pending.delete(msg.id);
  if (msg.ok) entry.resolve(msg.result);
  else entry.reject(new Error(msg.error || "Unknown worker error"));
};

function callWorker(action, payload = {}) {
  const id = state.nextReqId++;
  return new Promise((resolve, reject) => {
    state.pending.set(id, { resolve, reject });
    worker.postMessage({ id, action, payload });
  });
}

function setEngineStatus(phase, detail) {
  const dot = $("statusDot");
  const txt = $("statusText");
  dot.className = "status-dot" + (phase === "ready" ? " ready" : phase === "busy" || phase === "loading" ? " busy" : "");
  txt.textContent = detail;
}

function showError(msg) {
  const box = $("errorBox");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

function updateButtons() {
  const canRun = state.ready && !state.busy && Boolean(state.workPath);
  $("renderBtn").disabled = !canRun;
  const hasRes = Boolean(state.lastResult);
  for (const id of ["dlSvgBtn", "dlPsBtn", "dlEpsBtn", "dlPngBtn", "dlPdfBtn", "dlTsvBtn"]) {
    $(id).disabled = !hasRes;
  }
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $("panelLigplot").classList.toggle("hidden", mode !== "ligplot");
  $("panelDimplot").classList.toggle("hidden", mode !== "dimplot");
  $("panelAntibody").classList.toggle("hidden", mode !== "antibody");
}

function setView(view) {
  state.view = view;
  $("tabDiagramBtn").classList.toggle("active", view === "diagram");
  $("tabContactsBtn").classList.toggle("active", view === "contacts");
  $("canvasWrap").classList.toggle("hidden", view !== "diagram");
  $("contactsWrap").classList.toggle("hidden", view !== "contacts");
}

function populateLigandSelect() {
  const sel = $("ligandSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  const optAuto = document.createElement("option");
  optAuto.value = "";
  optAuto.textContent = "Auto-detect";
  sel.appendChild(optAuto);

  const info = state.inspectData;
  if (!info || !info.ligands) return;
  const showAll = $("showBuffersCheck").checked;
  const items = showAll ? info.ligands : info.ligands.filter((l) => l.is_primary);
  for (const lig of items) {
    const opt = document.createElement("option");
    opt.value = lig.id;
    const cov = lig.covalent ? " [cov]" : "";
    opt.textContent = `${lig.display_name} (${lig.category}, ${lig.n_heavy_atoms} atoms)${cov}`;
    sel.appendChild(opt);
  }
  if ([...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  } else if (items.length > 0) {
    sel.value = items[0].id;
  }
}

function populateStructureControls(info) {
  state.inspectData = info;
  populateLigandSelect();

  // DIMPLOT defaults & chain chips
  $("domain1Input").value = info.default_domain1 || "";
  $("domain2Input").value = info.default_domain2 || "";
  const chips = $("dimChainChips");
  chips.innerHTML = "";
  if (info.polymer_chains && info.polymer_chains.length) {
    const parts = [];
    if (info.protein_chains.length) parts.push(`Protein: ${info.protein_chains.join(", ")}`);
    if (info.nucleic_chains.length) parts.push(`Nucleic: ${info.nucleic_chains.join(", ")}`);
    $("dimChainsNote").textContent = parts.join(" · ");
    let nextTarget = 1;
    for (const ch of info.polymer_chains) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = ch;
      b.title = "Click to fill Domain 1 / Domain 2";
      b.addEventListener("click", () => {
        if (nextTarget === 1) {
          $("domain1Input").value = ch;
          nextTarget = 2;
        } else {
          $("domain2Input").value = ch;
          nextTarget = 1;
        }
      });
      chips.appendChild(b);
    }
  } else {
    $("dimChainsNote").textContent = "No polymer chains detected.";
  }

  // Antibody dropdowns
  const fillChainSelect = (selId) => {
    const sel = $(selId);
    sel.innerHTML = '<option value="">Auto</option>';
    for (const ch of info.polymer_chains || []) {
      const opt = document.createElement("option");
      opt.value = ch;
      opt.textContent = ch;
      sel.appendChild(opt);
    }
  };
  fillChainSelect("abHeavy");
  fillChainSelect("abLight");
  $("abAntigen").value = "";

  if (info.antibody_hint) {
    const abStr = info.antibody_hint.antibody_chains.map((x) => `${x.chain}(${x.type})`).join(" + ");
    const agStr = info.antibody_hint.antigen_chains.join(", ");
    $("abHintNote").textContent = `Detected: ${abStr} vs Ag ${agStr}`;
  } else {
    $("abHintNote").textContent = "Auto-detection found no antibody chains; specify manually if needed.";
  }
}

async function loadStructureBytes(filename, uint8Bytes, autoRunSpec = null) {
  showError("");
  // Clear any docked pose from a previous structure so it never silently overrides the new file
  state.ligFileBytes = null;
  state.ligFileName = null;
  $("ligFileInput").value = "";
  $("ligFileName").textContent = "None (.sdf, .mol, .mol2, .pdb)";
  $("clearLigFileBtn").classList.add("hidden");
  $("smilesInput").value = "";
  state.fileBytes = uint8Bytes;
  state.fileName = filename;
  $("fileLoadedName").textContent = `${filename} (${(uint8Bytes.byteLength / 1024).toFixed(1)} KB)`;
  $("fileLoadedName").classList.remove("hidden");

  if (!state.ready) {
    await initPromise;
  }

  state.busy = true;
  updateButtons();
  try {
    const info = await callWorker("inspect", {
      filename,
      bytes: uint8Bytes,
      model: Number($("modelInput").value || 1),
      assembly_id: $("assemblyInput").value.trim() || null,
      altloc: $("altlocInput").value.trim() || null,
    });
    state.workPath = info.path;
    populateStructureControls(info);

    if (autoRunSpec) {
      if (autoRunSpec.mode) setMode(autoRunSpec.mode);
      if (autoRunSpec.sasa) $("sasaCheck").checked = true;
      else $("sasaCheck").checked = false;
    } else if (info.ligands.filter((l) => l.is_primary).length === 0) {
      setMode(info.antibody_hint ? "antibody" : "dimplot");
    }
  } catch (err) {
    showError(err.message);
    state.busy = false;
    updateButtons();
    return;
  }
  state.busy = false;
  updateButtons();

  // Immediately render so the user sees a diagram in one step
  await runRender();
}

async function fetchPdbFromRcsb(pdbId, autoRunSpec = null) {
  const id = String(pdbId || "").trim().toUpperCase();
  if (!id || id.length < 4) {
    showError("Enter a valid 4-character PDB ID (for example: 1A95, 4EPE, 1BJ1).");
    return;
  }
  showError("");
  setEngineStatus("busy", `Downloading ${id}.cif from RCSB...`);
  try {
    const resp = await fetch(`https://files.rcsb.org/download/${encodeURIComponent(id)}.cif`);
    if (!resp.ok) throw new Error(`RCSB returned HTTP ${resp.status} for ${id}.cif`);
    const buf = await resp.arrayBuffer();
    await loadStructureBytes(`${id}.cif`, new Uint8Array(buf), autoRunSpec);
  } catch (err) {
    setEngineStatus(state.ready ? "ready" : "loading", state.ready ? "Ready" : "Initializing...");
    showError(`Could not fetch ${id}: ${err.message}`);
  }
}

async function runRender() {
  if (!state.ready || !state.workPath || state.busy) return;
  showError("");
  state.busy = true;
  updateButtons();

  try {
    const mode = state.mode;
    const req = {
      mode,
      path: state.workPath,
      theme: $("themeSelect").value,
      nonbonded_mode: $("nonbondedSelect").value,
      hb_da_max: Number($("hbMaxInput").value || 3.35),
      hb_ha_max: Number($("haMaxInput").value || 2.70),
      nb_max: Number($("nbMaxInput").value || 3.90),
      model: Number($("modelInput").value || 1),
      assembly_id: $("assemblyInput").value.trim() || null,
      altloc: $("altlocInput").value.trim() || null,
      title: $("titleInput").value.trim() || null,
      include_waters: $("watersCheck").checked,
      filter_waters: $("filterWatersCheck").checked,
      include_salts: $("saltsCheck").checked,
      show_atom_names: $("atomNamesCheck").checked,
      show_legend: $("legendCheck").checked,
      use_hydride: true,
    };

    if (mode === "ligplot") {
      const selVal = $("ligandSelect").value;
      if (selVal && state.inspectData && state.inspectData.ligands) {
        const chosen = state.inspectData.ligands.find((l) => l.id === selVal);
        if (chosen) {
          req.ligand = chosen.res_name;
          req.chain = chosen.chain_id;
          req.res_id = chosen.res_id;
        }
      }
      req.smiles = $("smilesInput").value.trim() || null;
      req.sasa = $("sasaCheck").checked;
      req.truncate_cofactors = $("truncateCofactorsCheck").checked;
      if (state.ligFileBytes && state.ligFileName) {
        req.ligandBytes = state.ligFileBytes;
        req.ligandFilename = state.ligFileName;
        // External docked ligand takes precedence over dropdown selection
        req.ligand = null;
        req.chain = null;
        req.res_id = null;
      }
    } else if (mode === "dimplot") {
      req.domain1 = $("domain1Input").value.trim();
      req.domain2 = $("domain2Input").value.trim();
      if (!req.domain1 || !req.domain2) {
        throw new Error("Specify both Domain 1 and Domain 2 (for example: A and C).");
      }
      req.orientation = $("dimOrientation").value;
      req.max_per_row = Number($("dimMaxRow").value || 10);
      req.sequence_order = $("seqOrderCheck").checked;
      req.sasa = $("sasaCheckDim").checked;
    } else {
      req.scheme = $("abScheme").value;
      req.orientation = $("abOrientation").value;
      req.heavy = $("abHeavy").value || null;
      req.light = $("abLight").value || null;
      req.antigen = $("abAntigen").value.trim() || null;
      req.max_per_row = Number($("abMaxRow").value || 10);
      req.pre_numbered = $("abPreNumbered").checked;
      req.sasa = $("sasaCheckAb").checked;
    }

    const res = await callWorker("render", req);
    state.lastResult = res;
    displayResult(res);
  } catch (err) {
    showError(err.message);
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function displayResult(res) {
  $("viewerTitle").textContent = res.title || "Diagram";
  const m = res.metrics;
  const parts = [];
  if (m.hbonds) parts.push(`${m.hbonds} H-bond${m.hbonds === 1 ? "" : "s"}`);
  if (m.salt_bridges) parts.push(`${m.salt_bridges} salt`);
  if (m.metal_bonds) parts.push(`${m.metal_bonds} metal`);
  if (m.covalent_bonds) parts.push(`${m.covalent_bonds} cov`);
  if (m.disulfide_bonds) parts.push(`${m.disulfide_bonds} S-S`);
  if (m.hydrophobic_residues) parts.push(`${m.hydrophobic_residues} hydrophobic`);
  if (m.waters) parts.push(`${m.waters} H2O`);
  $("viewerCounts").textContent = parts.join(" · ");

  // Render SVG into pan/zoom stage
  $("emptyState").classList.add("hidden");
  const stage = $("svgStage");
  stage.classList.remove("hidden");
  stage.innerHTML = res.svg.replace(/^<\?xml[^>]*\?>\s*/i, "");
  const svgEl = stage.querySelector("svg");
  if (svgEl) {
    const vb = svgEl.getAttribute("viewBox");
    if (vb) {
      const nums = vb.trim().split(/\s+/).map(Number);
      state.svgW = nums[2] || 800;
      state.svgH = nums[3] || 600;
    } else {
      state.svgW = parseFloat(svgEl.getAttribute("width")) || 800;
      state.svgH = parseFloat(svgEl.getAttribute("height")) || 600;
    }
    svgEl.setAttribute("width", String(state.svgW));
    svgEl.setAttribute("height", String(state.svgH));
    fitView();
  }

  // Populate Contacts table
  const tbody = $("contactsBody");
  tbody.innerHTML = "";
  for (const r of res.contacts || []) {
    const tr = document.createElement("tr");
    const cells = [
      r.kind,
      r.res_a,
      r.atom_a,
      r.res_b,
      r.atom_b,
      r.dist != null ? r.dist.toFixed(2) : "",
      r.h_dist != null ? r.h_dist.toFixed(2) : "",
      r.dha != null ? r.dha.toFixed(1) : "",
      r.water || "",
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  // Warnings
  const wBar = $("warningsBar");
  if (res.warnings && res.warnings.length) {
    wBar.textContent = res.warnings.join(" | ");
    wBar.classList.remove("hidden");
  } else {
    wBar.classList.add("hidden");
    wBar.textContent = "";
  }
}

/* Pan & Zoom */
function applyTransform() {
  $("svgStage").style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
}

function fitView() {
  const wrap = $("canvasWrap");
  const rw = wrap.clientWidth || 800;
  const rh = wrap.clientHeight || 600;
  const pad = 28;
  const scale = Math.min((rw - pad * 2) / state.svgW, (rh - pad * 2) / state.svgH, 1.5);
  state.zoom = Math.max(0.15, scale);
  state.panX = (rw - state.svgW * state.zoom) * 0.5;
  state.panY = (rh - state.svgH * state.zoom) * 0.5;
  applyTransform();
}

function zoomAt(factor, cx, cy) {
  const next = Math.min(8, Math.max(0.15, state.zoom * factor));
  const ratio = next / state.zoom;
  state.panX = cx - (cx - state.panX) * ratio;
  state.panY = cy - (cy - state.panY) * ratio;
  state.zoom = next;
  applyTransform();
}

function setupPanZoom() {
  const wrap = $("canvasWrap");
  let dragging = false;
  let lastX = 0;
  let lastY = 0;

  wrap.addEventListener("pointerdown", (e) => {
    if (!state.lastResult || e.button !== 0) return;
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    wrap.classList.add("dragging");
    wrap.setPointerCapture(e.pointerId);
  });

  wrap.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    state.panX += e.clientX - lastX;
    state.panY += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    applyTransform();
  });

  const endDrag = () => {
    dragging = false;
    wrap.classList.remove("dragging");
  };
  wrap.addEventListener("pointerup", endDrag);
  wrap.addEventListener("pointercancel", endDrag);

  wrap.addEventListener(
    "wheel",
    (e) => {
      if (!state.lastResult) return;
      e.preventDefault();
      const rect = wrap.getBoundingClientRect();
      const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
      zoomAt(factor, e.clientX - rect.left, e.clientY - rect.top);
    },
    { passive: false }
  );
}

/* Exports: SVG, PS, EPS, PNG (300 DPI), PDF (zero-dep lossless FlateDecode PDF 1.4), TSV */
function baseFilename() {
  const raw = (state.lastResult && state.lastResult.title) || state.fileName || "pyligplot";
  return raw.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 64) || "pyligplot";
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function svgToCanvas(svgText, scale = 3) {
  return new Promise((resolve, reject) => {
    const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      const w = Math.max(1, Math.round((img.naturalWidth || state.svgW) * scale));
      const h = Math.max(1, Math.round((img.naturalHeight || state.svgH) * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      resolve(canvas);
    };
    img.onerror = (e) => {
      URL.revokeObjectURL(url);
      reject(new Error("Failed to rasterize SVG"));
    };
    img.src = url;
  });
}

async function exportPng() {
  if (!state.lastResult) return;
  const canvas = await svgToCanvas(state.lastResult.svg, 3);
  canvas.toBlob((blob) => {
    if (blob) triggerDownload(blob, `${baseFilename()}.png`);
  }, "image/png");
}

async function deflateBytes(u8) {
  const cs = new CompressionStream("deflate");
  const writer = cs.writable.getWriter();
  writer.write(u8);
  writer.close();
  const buf = await new Response(cs.readable).arrayBuffer();
  return new Uint8Array(buf);
}

async function exportPdf() {
  if (!state.lastResult) return;
  const canvas = await svgToCanvas(state.lastResult.svg, 2.5);
  const w = canvas.width;
  const h = canvas.height;
  const rgba = canvas.getContext("2d").getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    rgb[j++] = rgba[i];
    rgb[j++] = rgba[i + 1];
    rgb[j++] = rgba[i + 2];
  }
  const useFlate = typeof CompressionStream !== "undefined";
  const streamBytes = useFlate ? await deflateBytes(rgb) : rgb;
  const filterSpec = useFlate ? " /Filter /FlateDecode" : "";
  // Page size in PDF points (72 pt/in) matching SVG aspect ratio cleanly
  const pw = Math.round(state.svgW * 0.75);
  const ph = Math.round(state.svgH * 0.75);

  const enc = new TextEncoder();
  const chunks = [];
  let offset = 0;
  const offsets = [0];

  const pushStr = (s) => {
    const b = enc.encode(s);
    chunks.push(b);
    offset += b.length;
  };
  const pushBytes = (b) => {
    chunks.push(b);
    offset += b.length;
  };

  pushStr("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
  const startObj = (num) => {
    offsets[num] = offset;
    pushStr(`${num} 0 obj\n`);
  };

  startObj(1);
  pushStr("<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

  startObj(2);
  pushStr("<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

  startObj(3);
  pushStr(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pw} ${ph}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n`);

  startObj(4);
  pushStr(`<< /Type /XObject /Subtype /Image /Width ${w} /Height ${h} /ColorSpace /DeviceRGB /BitsPerComponent 8${filterSpec} /Length ${streamBytes.length} >>\nstream\n`);
  pushBytes(streamBytes);
  pushStr("\nendstream\nendobj\n");

  const content = `q\n${pw} 0 0 ${ph} 0 0 cm\n/Im0 Do\nQ\n`;
  startObj(5);
  pushStr(`<< /Length ${content.length} >>\nstream\n${content}endstream\nendobj\n`);

  const xrefPos = offset;
  pushStr("xref\n0 6\n0000000000 65535 f \n");
  for (let i = 1; i <= 5; i++) {
    pushStr(`${String(offsets[i]).padStart(10, "0")} 00000 n \n`);
  }
  pushStr(`trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`);

  triggerDownload(new Blob(chunks, { type: "application/pdf" }), `${baseFilename()}.pdf`);
}

/* Wire up UI events */
function bindEvents() {
  const dropzone = $("dropzone");
  const fileInput = $("structureInput");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) {
      const buf = await file.arrayBuffer();
      loadStructureBytes(file.name, new Uint8Array(buf));
    }
  });

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) {
      const buf = await file.arrayBuffer();
      loadStructureBytes(file.name, new Uint8Array(buf));
    }
  });

  $("fetchPdbBtn").addEventListener("click", () => fetchPdbFromRcsb($("pdbIdInput").value));
  $("pdbIdInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") fetchPdbFromRcsb($("pdbIdInput").value);
  });

  document.querySelectorAll(".chip[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.example;
      $("pdbIdInput").value = id;
      state.ligFileBytes = null;
      state.ligFileName = null;
      $("ligFileInput").value = "";
      $("ligFileName").textContent = "None (.sdf, .mol, .mol2, .pdb)";
      $("clearLigFileBtn").classList.add("hidden");
      $("smilesInput").value = "";
      fetchPdbFromRcsb(id, { mode: btn.dataset.mode, sasa: btn.dataset.sasa === "1" });
    });
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  $("showBuffersCheck").addEventListener("change", populateLigandSelect);

  // Optional external docked ligand file
  $("ligFileBtn").addEventListener("click", () => $("ligFileInput").click());
  $("ligFileInput").addEventListener("change", async () => {
    const file = $("ligFileInput").files && $("ligFileInput").files[0];
    if (file) {
      state.ligFileBytes = new Uint8Array(await file.arrayBuffer());
      state.ligFileName = file.name;
      $("ligFileName").textContent = file.name;
      $("clearLigFileBtn").classList.remove("hidden");
    }
  });
  $("clearLigFileBtn").addEventListener("click", () => {
    state.ligFileBytes = null;
    state.ligFileName = null;
    $("ligFileInput").value = "";
    $("ligFileName").textContent = "None (.sdf, .mol, .mol2, .pdb)";
    $("clearLigFileBtn").classList.add("hidden");
  });

  $("renderBtn").addEventListener("click", runRender);
  $("tabDiagramBtn").addEventListener("click", () => setView("diagram"));
  $("tabContactsBtn").addEventListener("click", () => setView("contacts"));

  $("zoomFitBtn").addEventListener("click", fitView);
  $("zoomInBtn").addEventListener("click", () => {
    const r = $("canvasWrap").getBoundingClientRect();
    zoomAt(1.25, r.width * 0.5, r.height * 0.5);
  });
  $("zoomOutBtn").addEventListener("click", () => {
    const r = $("canvasWrap").getBoundingClientRect();
    zoomAt(1 / 1.25, r.width * 0.5, r.height * 0.5);
  });

  $("dlSvgBtn").addEventListener("click", () => {
    if (state.lastResult) triggerDownload(new Blob([state.lastResult.svg], { type: "image/svg+xml" }), `${baseFilename()}.svg`);
  });
  $("dlPsBtn").addEventListener("click", () => {
    if (state.lastResult) triggerDownload(new Blob([state.lastResult.ps], { type: "application/postscript" }), `${baseFilename()}.ps`);
  });
  $("dlEpsBtn").addEventListener("click", () => {
    if (state.lastResult) triggerDownload(new Blob([state.lastResult.eps], { type: "application/postscript" }), `${baseFilename()}.eps`);
  });
  $("dlTsvBtn").addEventListener("click", () => {
    if (state.lastResult) triggerDownload(new Blob([state.lastResult.tsv], { type: "text/tab-separated-values" }), `${baseFilename()}_contacts.tsv`);
  });
  $("dlPngBtn").addEventListener("click", exportPng);
  $("dlPdfBtn").addEventListener("click", exportPdf);

  window.addEventListener("resize", () => {
    if (state.lastResult && state.view === "diagram") fitView();
  });

  setupPanZoom();
}

bindEvents();

const initPromise = callWorker("init")
  .then(() => {
    state.ready = true;
    updateButtons();
  })
  .catch((err) => {
    setEngineStatus("error", "Init failed");
    showError(`Failed to initialize browser engine: ${err.message}`);
  });
