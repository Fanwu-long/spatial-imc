const state = {
  runs: [],
  pc: null,
  yaw: 0.65,
  pitch: 0.35,
  zoom: 1.0,
  dragging: false,
  lastX: 0,
  lastY: 0,
};

async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return typeof v === "number" ? v.toFixed(digits) : String(v);
}

function fmtDelta(v, digits = 0, invertGood = false) {
  if (v === null || v === undefined) return "—";
  const sign = v > 0 ? "+" : "";
  const good = invertGood ? v < 0 : v > 0;
  const cls = v === 0 ? "" : good ? "delta-pos" : "delta-neg";
  return `<span class="${cls}">${sign}${digits ? v.toFixed(digits) : v}</span>`;
}

async function loadHealth() {
  const data = await fetchJSON("/api/health");
  const rt = data.runtime || {};
  const badges = document.getElementById("runtime-badges");
  const gpuLabel = rt.cuda_available ? rt.gpu_name : "CPU Mode";
  document.getElementById("kpi-gpu").textContent = rt.cuda_available ? "RTX GPU CUDA" : "CPU";
  document.getElementById("kpi-scenes").textContent = String(data.runs_count || 0);
  badges.innerHTML = [
    `<span class="badge ${rt.cuda_available ? "ok" : ""}">${gpuLabel}</span>`,
    `<span class="badge accent">PyTorch ${rt.torch || "N/A"}</span>`,
    `<span class="badge">pycolmap ${rt.pycolmap || "N/A"}</span>`,
  ].join("");
}

async function loadAblationRuns() {
  const data = await fetchJSON("/api/ablation/runs");
  state.runs = data.runs || [];
  const grid = document.getElementById("ablation-grid");
  const sceneSelect = document.getElementById("pc-scene");
  sceneSelect.innerHTML = "";

  if (!state.runs.length) {
    grid.innerHTML = `<div class="empty-state">No ablation_summary.json found in runs directory yet. Run <code>spatial-imc ablate</code> to generate real metrics.</div>`;
    return;
  }

  document.getElementById("kpi-scenes").textContent = String(state.runs.length);
  grid.innerHTML = state.runs.map((run) => {
    const name = run.scene_name || "scene";
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = `${name} (${run.total_images || "?"} imgs)`;
    sceneSelect.appendChild(opt);

    const methods = run.methods || {};
    const base = methods.colmap_sift || {};
    const lg = methods.sift_lightglue || {};
    const cmp = run.comparison || {};
    return `
      <div class="scene-card">
        <div class="scene-title">
          <h4>Scene: ${name}</h4>
          <span class="badge">${run.total_images || 0} images</span>
        </div>
        <table class="metric-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>COLMAP SIFT</th>
              <th>SIFT + LightGlue</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Official IMC25 Score</strong></td>
              <td><strong>${fmtNum(base.maa_score, 2)}</strong></td>
              <td><strong>${fmtNum(lg.maa_score, 2)}</strong></td>
              <td>${fmtDelta(cmp.delta_maa_score, 2)}</td>
            </tr>
            <tr>
              <td>Registered Views</td>
              <td>${base.registered_images ?? "—"} / ${run.total_images ?? "?"}</td>
              <td>${lg.registered_images ?? "—"} / ${run.total_images ?? "?"}</td>
              <td>${fmtDelta(cmp.delta_registered_images, 0)}</td>
            </tr>
            <tr>
              <td>3D Points</td>
              <td>${base.num_points3d ?? "—"}</td>
              <td>${lg.num_points3d ?? "—"}</td>
              <td>${fmtDelta(cmp.delta_num_points3d, 0)}</td>
            </tr>
            <tr>
              <td>Reproj. Error (px)</td>
              <td>${fmtNum(base.mean_reprojection_error, 4)}</td>
              <td>${fmtNum(lg.mean_reprojection_error, 4)}</td>
              <td>${fmtDelta(cmp.delta_reprojection_error, 4, true)}</td>
            </tr>
            <tr>
              <td>Models</td>
              <td>${base.model_count ?? "—"}</td>
              <td>${lg.model_count ?? "—"}</td>
              <td>—</td>
            </tr>
            <tr>
              <td>Elapsed (s)</td>
              <td>${fmtNum(base.elapsed_seconds, 2)}</td>
              <td>${fmtNum(lg.elapsed_seconds, 2)}</td>
              <td>${fmtDelta(cmp.delta_elapsed_seconds, 2, true)}</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;
  }).join("");
}

function renderPointCloud() {
  const canvas = document.getElementById("pc-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#050810";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(35, 48, 77, 0.35)";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 60) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 60) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  if (!state.pc || !state.pc.points || !state.pc.points.length) {
    ctx.fillStyle = "#93a4c3";
    ctx.font = "14px monospace";
    ctx.fillText("No 3D sparse points available for this scene/method.", 24, 42);
    return;
  }

  const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
  const scale = 175 * state.zoom;

  const project = (pt) => {
    const x1 = pt[0] * cy - pt[2] * sy;
    const z1 = pt[0] * sy + pt[2] * cy;
    const y2 = pt[1] * cp - z1 * sp;
    const z2 = pt[1] * sp + z1 * cp + 3.4;
    if (z2 <= 0.15) return null;
    const f = scale / z2;
    return [w / 2 + x1 * f, h / 2 + y2 * f, z2];
  };

  const pts = state.pc.points;
  const cols = state.pc.colors || [];
  for (let i = 0; i < pts.length; i++) {
    const p = project(pts[i]);
    if (!p) continue;
    const c = cols[i] || [125, 211, 252];
    ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
    ctx.fillRect(p[0], p[1], 2.2, 2.2);
  }

  const cams = state.pc.cameras || [];
  for (const cam of cams) {
    const p = project(cam.center);
    if (!p) continue;
    ctx.beginPath();
    ctx.arc(p[0], p[1], 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#38bdf8";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }
}

async function loadPointCloud() {
  const scene = document.getElementById("pc-scene").value;
  const method = document.getElementById("pc-method").value;
  const overlay = document.getElementById("pc-meta");
  if (!scene) return;
  overlay.textContent = `Loading ${scene}/${method}…`;
  try {
    const pc = await fetchJSON(`/api/scene/${encodeURIComponent(scene)}/${encodeURIComponent(method)}/pointcloud`);
    state.pc = pc;
    overlay.textContent = `${scene} · ${method} · ${pc.num_points_total} 3D pts (${pc.num_cameras} cameras) · reproj ${fmtNum(pc.mean_reprojection_error, 3)} px`;
    renderPointCloud();
  } catch (err) {
    state.pc = null;
    overlay.textContent = `${scene}/${method}: ${err.message}`;
    renderPointCloud();
  }
}

async function loadDiagnostics() {
  const data = await fetchJSON("/api/diagnostics/graphs");
  const root = document.getElementById("graph-diag-body");
  const diag = data.diagnostics || {};
  const scenes = diag.scenes || diag.datasets || diag;
  const entries = Object.entries(scenes).filter(([, v]) => v && typeof v === "object" && (v.geometry_graph || v.raw_graph || v.two_view_geometry));

  if (!entries.length) {
    root.innerHTML = `<div class="empty-state">No topology diagnostics available.</div>`;
    return;
  }

  root.innerHTML = entries.map(([name, info]) => {
    const g = info.geometry_graph || info.two_view_geometry || {};
    return `
      <div class="diag-item">
        <h4>${name} (${info.images || "?"} images)</h4>
        <div class="diag-kv">
          <span>Verified Edges: <strong>${g.edge_count ?? g.nonempty_edges ?? "—"}</strong></span>
          <span>Bridges: <strong>${g.bridge_count ?? "—"}</strong></span>
          <span>Articulation Pts: <strong>${g.articulation_point_count ?? "—"}</strong></span>
          <span>Isolated Nodes: <strong>${g.isolated_count ?? "—"}</strong></span>
        </div>
      </div>
    `;
  }).join("");
}

async function loadPapers() {
  const data = await fetchJSON("/api/papers");
  const grid = document.getElementById("papers-grid");
  grid.innerHTML = (data.papers || []).map((p) => `
    <article class="paper-card">
      <span class="paper-venue">${p.venue} · ${p.role}</span>
      <h4>${p.title}</h4>
      <div class="paper-authors">${p.authors}</div>
      <p class="paper-summary">${p.summary}</p>
      <div class="muted">${p.metric_note}</div>
      <div class="paper-mods">${(p.modules || []).map((m) => `<code>${m}</code>`).join("")}</div>
    </article>
  `).join("");
}

function drawMatchVisualization(img0El, img1El, payload) {
  const canvas = document.getElementById("match-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#050810";
  ctx.fillRect(0, 0, w, h);

  const half = w / 2 - 8;
  const fit = (img) => {
    const r = Math.min(half / img.width, (h - 16) / img.height);
    return { dw: img.width * r, dh: img.height * r };
  };
  const f0 = fit(img0El), f1 = fit(img1El);
  const ox0 = (half - f0.dw) / 2, oy0 = (h - f0.dh) / 2;
  const ox1 = half + 16 + (half - f1.dw) / 2, oy1 = (h - f1.dh) / 2;

  ctx.drawImage(img0El, ox0, oy0, f0.dw, f0.dh);
  ctx.drawImage(img1El, ox1, oy1, f1.dw, f1.dh);

  for (const m of payload.matches || []) {
    const x0 = ox0 + m.x0 * f0.dw;
    const y0 = oy0 + m.y0 * f0.dh;
    const x1 = ox1 + m.x1 * f1.dw;
    const y1 = oy1 + m.y1 * f1.dh;
    const hue = Math.round(120 * Math.min(1, Math.max(0, m.score)));
    ctx.strokeStyle = `hsla(${hue}, 90%, 60%, 0.65)`;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
}

function fileToImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = URL.createObjectURL(file);
  });
}

function bindEvents() {
  const canvas = document.getElementById("pc-canvas");
  canvas.addEventListener("mousedown", (e) => { state.dragging = true; state.lastX = e.clientX; state.lastY = e.clientY; });
  window.addEventListener("mouseup", () => { state.dragging = false; });
  window.addEventListener("mousemove", (e) => {
    if (!state.dragging) return;
    state.yaw += (e.clientX - state.lastX) * 0.008;
    state.pitch = Math.max(-1.4, Math.min(1.4, state.pitch + (e.clientY - state.lastY) * 0.008));
    state.lastX = e.clientX; state.lastY = e.clientY;
    renderPointCloud();
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.zoom = Math.max(0.4, Math.min(3.0, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    renderPointCloud();
  });

  document.getElementById("load-pc").addEventListener("click", loadPointCloud);
  document.getElementById("refresh-runs").addEventListener("click", async () => {
    await loadAblationRuns();
    await loadPointCloud();
  });
  document.getElementById("min-score").addEventListener("input", (e) => {
    document.getElementById("score-val").textContent = Number(e.target.value).toFixed(2);
  });

  document.getElementById("match-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f0 = document.getElementById("img0").files[0];
    const f1 = document.getElementById("img1").files[0];
    if (!f0 || !f1) return;
    const btn = document.getElementById("run-match-btn");
    btn.disabled = true;
    btn.textContent = "Matching…";
    try {
      const fd = new FormData();
      fd.append("image0", f0);
      fd.append("image1", f1);
      fd.append("method", document.getElementById("match-method").value);
      fd.append("min_score", document.getElementById("min-score").value);
      const res = await fetch("/api/match/live", { method: "POST", body: fd });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.detail || res.statusText);
      const [im0, im1] = await Promise.all([fileToImage(f0), fileToImage(f1)]);
      drawMatchVisualization(im0, im1, payload);
      document.getElementById("match-stats").innerHTML = [
        `<span class="badge ok">${payload.method} (${payload.device})</span>`,
        `<span class="badge accent">${payload.total_matches} matches</span>`,
        `<span class="badge">KP: ${payload.keypoints_0} vs ${payload.keypoints_1}</span>`,
        `<span class="badge">${payload.elapsed_ms} ms</span>`,
        payload.stop_layer ? `<span class="badge">LightGlue stop layer ${payload.stop_layer}/9</span>` : "",
      ].join("");
    } catch (err) {
      document.getElementById("match-stats").innerHTML = `<span class="badge">Error: ${err.message}</span>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Live Match";
    }
  });
}

(async function init() {
  bindEvents();
  await Promise.allSettled([loadHealth(), loadAblationRuns(), loadDiagnostics(), loadPapers()]);
  if (state.runs.length) await loadPointCloud();
})();
