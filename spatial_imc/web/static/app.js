const state = {
  runs: [],
  cluster: null,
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

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return typeof v === "number" ? v.toFixed(digits) : String(v);
}

function fmtDelta(v, digits = 2, invertGood = false) {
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
  badges.innerHTML = [
    `<span class="badge ${rt.cuda_available ? "ok" : ""}">${escHtml(gpuLabel)}</span>`,
    `<span class="badge accent">PyTorch ${escHtml(rt.torch || "N/A")}</span>`,
    `<span class="badge">pycolmap ${escHtml(rt.pycolmap || "N/A")}</span>`,
    `<span class="badge">API v${escHtml(data.version || "4.8.0")}</span>`,
  ].join("");
}

async function loadFoundationBenchmark() {
  const data = await fetchJSON("/api/foundation/summary");
  const board = document.getElementById("foundation-board");
  if (!board) return;
  if (!data.ready || !data.summary) {
    board.innerHTML = `<div class="empty-state">4-generation Depth Anything 3 (ICLR 2026) benchmark is running…</div>`;
    return;
  }
  const rows = Object.values(data.summary.datasets || {});
  const sceneSelect = document.getElementById("pc-scene");
  for (const r of rows) {
    const opt = document.createElement("option");
    opt.value = `foundation:${r.dataset}`;
    opt.textContent = `[2026 DA3] ${r.dataset} (${r.total_images} imgs)`;
    sceneSelect.appendChild(opt);
  }
  board.innerHTML = `
    <div style="overflow-x:auto;">
      <table class="metric-table">
        <thead>
          <tr>
            <th>Dataset</th>
            <th>Imgs</th>
            <th>Gen 1: COLMAP'16 (IMC / RRA@5°)</th>
            <th>Gen 2: ALIKED+LG'23 (IMC / RRA@5°)</th>
            <th>Gen 3: Naive DA3'26 (Clust / RRA@5° / RRA@15°)</th>
            <th>Gen 4a: Graph-Part DA3'26 (Clust / RRA@5° / RRA@15°)</th>
            <th>Gen 4b: Hybrid BA+DA3 Dense Points</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map((r) => {
            const g1 = r.gen1_colmap_sift_2016 || {};
            const g2 = r.gen2_aliked_lightglue_2023 || {};
            const g3 = r.gen3_naive_da3_2026 || {};
            const g4 = r.gen4_graph_partitioned_da3_2026 || {};
            const g4b = r.gen4b_pose_conditioned_hybrid_2026 || {};
            const densePts = g4b.total_points3d || g4.total_points3d || 0;
            const sparsePts = g2.num_points3d || 0;
            return `
              <tr>
                <td><strong>${r.dataset}</strong></td>
                <td>${r.total_images}</td>
                <td>${fmtNum(g1.imc25_score, 1)} / ${fmtNum(g1.rra_5, 1)}%</td>
                <td>${fmtNum(g2.imc25_score, 1)} / ${fmtNum(g2.rra_5, 1)}%</td>
                <td>${fmtNum(g3.imc25_clust, 1)}% / ${fmtNum(g3.rra_5, 1)}% / ${fmtNum(g3.rra_15, 1)}%</td>
                <td><strong>${fmtNum(g4.imc25_clust, 1)}%</strong> / <strong>${fmtNum(g4.rra_5, 1)}%</strong> / <strong>${fmtNum(g4.rra_15, 1)}%</strong></td>
                <td><strong>${densePts.toLocaleString()}</strong> <span class="muted">(vs ${sparsePts.toLocaleString()} sparse)</span></td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    </div>
  `;
}

async function loadClusterBenchmark() {
  const data = await fetchJSON("/api/cluster/summary");
  const board = document.getElementById("cluster-board");
  const sceneSelect = document.getElementById("pc-scene");

  if (!data.ready || !data.summary) {
    board.innerHTML = `<div class="empty-state">13-dataset cluster benchmark is running or not yet generated. Showing local ETs/stairs GPU ablations below.</div>`;
    return;
  }

  state.cluster = data.summary;
  const macro = data.summary.macro_mean_imc25 || {};
  const lodo = data.summary.lodo_edge_pruner_cv || {};
  document.getElementById("kpi-scale").textContent = `${data.summary.n_datasets} Sets / ${data.summary.total_images} Imgs`;
  document.getElementById("kpi-auc").textContent = lodo.oof_roc_auc ? `${lodo.oof_roc_auc.toFixed(4)}` : "—";
  document.getElementById("kpi-macro").textContent = macro.colmap_sift !== undefined
    ? `${fmtNum(macro.colmap_sift, 1)} → ${fmtNum(macro.aliked_lightglue_pruned, 1)}`
    : "—";

  const rows = Object.values(data.summary.datasets || {});
  sceneSelect.innerHTML = "";
  for (const r of rows) {
    const opt = document.createElement("option");
    opt.value = `cluster:${r.dataset}`;
    opt.textContent = `[13-Set] ${r.dataset} (${r.total_images} imgs)`;
    sceneSelect.appendChild(opt);
  }

  board.innerHTML = `
    <div style="overflow-x:auto;">
      <table class="metric-table">
        <thead>
          <tr>
            <th>Dataset (Landmarks / Scenes)</th>
            <th>Imgs</th>
            <th>COLMAP SIFT</th>
            <th>ALIKED + LightGlue</th>
            <th>+ LODO Edge Pruner</th>
            <th>Gain vs SIFT</th>
            <th>Reg. Views</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map((r) => {
            const s0 = r.colmap_sift?.imc25_score;
            const s1 = r.aliked_lightglue?.imc25_score;
            const s2 = r.aliked_lightglue_pruned?.imc25_score;
            const reg = r.aliked_lightglue_pruned?.registered_images ?? r.aliked_lightglue?.registered_images ?? 0;
            return `
              <tr>
                <td><strong>${r.dataset}</strong></td>
                <td>${r.total_images}</td>
                <td>${fmtNum(s0, 2)}</td>
                <td>${fmtNum(s1, 2)}</td>
                <td><strong>${fmtNum(s2, 2)}</strong></td>
                <td>${s0 !== undefined && s2 !== undefined ? fmtDelta(s2 - s0, 2) : "—"}</td>
                <td>${reg} / ${r.total_images}</td>
              </tr>
            `;
          }).join("")}
          <tr style="border-top:2px solid #38bdf8; background:rgba(56,189,248,0.08);">
            <td><strong>13-Dataset Macro Mean</strong></td>
            <td><strong>${data.summary.total_images}</strong></td>
            <td><strong>${fmtNum(macro.colmap_sift, 2)}</strong></td>
            <td><strong>${fmtNum(macro.aliked_lightglue, 2)}</strong></td>
            <td><strong>${fmtNum(macro.aliked_lightglue_pruned, 2)}</strong></td>
            <td><strong>${fmtDelta(macro.delta_pruned_vs_sift, 2)}</strong></td>
            <td>LODO AUC ${fmtNum(lodo.oof_roc_auc, 4)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  `;
}

async function loadAblationRuns() {
  const data = await fetchJSON("/api/ablation/runs");
  state.runs = data.runs || [];
  const grid = document.getElementById("ablation-grid");
  const sceneSelect = document.getElementById("pc-scene");

  if (!state.runs.length) {
    grid.innerHTML = "";
    return;
  }

  for (const run of state.runs) {
    const opt = document.createElement("option");
    opt.value = `ablation:${run.scene_name}`;
    opt.textContent = `[SIFT-LG] ${run.scene_name} (${run.total_images || "?"} imgs)`;
    sceneSelect.appendChild(opt);
  }

  grid.innerHTML = state.runs.map((run) => {
    const methods = run.methods || {};
    const base = methods.colmap_sift || {};
    const lg = methods.sift_lightglue || {};
    const cmp = run.comparison || {};
    return `
      <div class="scene-card">
        <div class="scene-title">
          <h4>SIFT-ABI Ablation: ${run.scene_name}</h4>
          <span class="badge">${run.total_images || 0} images</span>
        </div>
        <table class="metric-table">
          <thead><tr><th>Metric</th><th>COLMAP SIFT</th><th>SIFT + LightGlue</th><th>Delta</th></tr></thead>
          <tbody>
            <tr><td><strong>Official IMC25 Score</strong></td><td><strong>${fmtNum(base.maa_score, 2)}</strong></td><td><strong>${fmtNum(lg.maa_score, 2)}</strong></td><td>${fmtDelta(cmp.delta_maa_score, 2)}</td></tr>
            <tr><td>Registered Views</td><td>${base.registered_images ?? "—"} / ${run.total_images ?? "?"}</td><td>${lg.registered_images ?? "—"} / ${run.total_images ?? "?"}</td><td>${fmtDelta(cmp.delta_registered_images, 0)}</td></tr>
            <tr><td>3D Points</td><td>${base.num_points3d ?? "—"}</td><td>${lg.num_points3d ?? "—"}</td><td>${fmtDelta(cmp.delta_num_points3d, 0)}</td></tr>
            <tr><td>Reproj. Error (px)</td><td>${fmtNum(base.mean_reprojection_error, 4)}</td><td>${fmtNum(lg.mean_reprojection_error, 4)}</td><td>${fmtDelta(cmp.delta_reprojection_error, 4, true)}</td></tr>
          </tbody>
        </table>
      </div>
    `;
  }).join("");
}

function renderPointCloud() {
  const canvas = document.getElementById("pc-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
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
  for (const cam of state.pc.cameras || []) {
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

async function loadPointCloud(customUrl = null, label = null) {
  const overlay = document.getElementById("pc-meta");
  let url = customUrl;
  let title = label;
  if (!url) {
    const rawVal = document.getElementById("pc-scene").value;
    const method = document.getElementById("pc-method").value;
    if (!rawVal) return;
    const [kind, name] = rawVal.split(":");
    url = kind === "cluster"
      ? `/api/cluster/scene/${encodeURIComponent(name)}/${encodeURIComponent(method)}/pointcloud`
      : `/api/scene/${encodeURIComponent(name)}/${encodeURIComponent(method)}/pointcloud`;
    title = `${name} · ${method}`;
  }
  overlay.textContent = `Loading ${title}…`;
  try {
    const pc = await fetchJSON(url);
    state.pc = pc;
    overlay.textContent = `${title} · ${pc.num_points_total} 3D pts (${pc.num_cameras} cameras) · reproj ${fmtNum(pc.mean_reprojection_error, 3)} px`;
    renderPointCloud();
  } catch (err) {
    state.pc = null;
    overlay.textContent = `${title}: ${err.message}`;
    renderPointCloud();
  }
}

async function refreshJobs() {
  const data = await fetchJSON("/api/jobs");
  const list = document.getElementById("jobs-list");
  const jobs = data.jobs || [];
  if (!jobs.length) return;
  list.innerHTML = jobs.map((j) => {
    const clusters = Array.isArray(j.clusters) ? j.clusters : [];
    const clusterRows = clusters.length > 1
      ? `<div class="diag-list" style="margin-top:0.55rem;">${clusters.map((c) => `
          <div class="controls-inline" style="font-size:0.82rem;opacity:0.95;">
            <span><strong>${escHtml(c.cluster)}</strong> (${escHtml(c.route || "da3")}, ${c.num_images} imgs, ${c.exported_points3d} pts)</span>
            ${c.has_pointcloud ? `<button class="btn" onclick="loadPointCloud('/api/jobs/${encodeURIComponent(j.job_id)}/clusters/${Number(c.index)}/pointcloud', 'Job ${escHtml(j.job_id)} · ${escHtml(c.cluster)}')">View 3D</button>` : ""}
            ${c.has_ply ? `<a class="btn secondary" href="/api/jobs/${encodeURIComponent(j.job_id)}/clusters/${Number(c.index)}/export.ply" download>.PLY</a>` : ""}
            ${c.has_transforms ? `<a class="btn secondary" href="/api/jobs/${encodeURIComponent(j.job_id)}/clusters/${Number(c.index)}/transforms.json" download>3DGS JSON</a>` : ""}
          </div>
        `).join("")}</div>`
      : "";
    const qa = j.capture_qa || null;
    const qaBlock = qa
      ? `<div style="margin-top:0.45rem;font-size:0.8rem;opacity:0.95;">
           <span class="badge ${qa.status === "healthy" ? "ok" : "accent"}">Capture QA: ${String(qa.status || "").toUpperCase()} · ${qa.coverage_score}%</span>
           ${(qa.recommendations || []).slice(0, 2).map((r) => `<div class="muted" style="margin-top:0.2rem;">• ${escHtml(r)}</div>`).join("")}
         </div>`
      : "";
    return `
    <div class="diag-item">
      <h4>Job ${escHtml(j.job_id)} · ${escHtml(j.method)}${j.frontend_mode ? ` (${escHtml(j.frontend_mode)})` : ""} · <span class="${j.status === "completed" ? "delta-pos" : ""}">${escHtml(String(j.status || "").toUpperCase())} (${escHtml(j.stage)})</span></h4>
      <div class="diag-kv">
        <span>Images: <strong>${j.registered_images}/${j.num_images}</strong></span>
        <span>Clusters: <strong>${j.num_clusters ?? clusters.length}</strong></span>
        <span>3D Points: <strong>${j.num_points3d}</strong></span>
        <span>Elapsed: <strong>${fmtNum(j.elapsed_seconds, 2)} s</strong></span>
      </div>
      ${qaBlock}
      ${j.error ? `<div class="delta-neg" style="margin-top:0.3rem;font-size:0.8rem;">${escHtml(j.error)}</div>` : ""}
      ${j.status === "completed" ? `
        <div class="controls-inline" style="margin-top:0.6rem;">
          ${j.has_pointcloud ? `<button class="btn" onclick="loadPointCloud('/api/jobs/${encodeURIComponent(j.job_id)}/pointcloud', 'Job ${escHtml(j.job_id)}')">View 3D</button>` : ""}
          ${j.has_bundle ? `<a class="btn primary" href="/api/jobs/${encodeURIComponent(j.job_id)}/bundle.zip" download>Download All Clusters (.ZIP)</a>` : ""}
          ${j.has_ply ? `<a class="btn secondary" href="/api/jobs/${encodeURIComponent(j.job_id)}/export.ply" download>Primary .PLY</a>` : ""}
          ${j.has_cameras ? `<a class="btn secondary" href="/api/jobs/${encodeURIComponent(j.job_id)}/cameras.json" download>cameras.json</a>` : ""}
        </div>
        ${clusterRows}
      ` : ""}
    </div>
  `;
  }).join("");

  if (jobs.some((j) => j.status === "queued" || j.status === "running")) {
    setTimeout(refreshJobs, 2000);
  }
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
  const w = canvas.width, h = canvas.height;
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
    const x0 = ox0 + m.x0 * f0.dw, y0 = oy0 + m.y0 * f0.dh;
    const x1 = ox1 + m.x1 * f1.dw, y1 = oy1 + m.y1 * f1.dh;
    const hue = Math.round(120 * Math.min(1, Math.max(0, m.score)));
    ctx.strokeStyle = `hsla(${hue}, 90%, 60%, 0.65)`;
    ctx.lineWidth = 1.25;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }
}

function fileToImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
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

  document.getElementById("load-pc").addEventListener("click", () => loadPointCloud());
  document.getElementById("refresh-runs").addEventListener("click", async () => {
    await loadFoundationBenchmark();
    await loadClusterBenchmark();
    await loadAblationRuns();
  });
  document.getElementById("min-score").addEventListener("input", (e) => {
    document.getElementById("score-val").textContent = Number(e.target.value).toFixed(2);
  });

  document.getElementById("reconstruct-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = document.getElementById("recon-files").files;
    if (!files || files.length < 3) return alert("Please select at least 3 overlapping images.");
    const btn = document.getElementById("recon-btn");
    btn.disabled = true; btn.textContent = "Submitting…";
    try {
      const fd = new FormData();
      for (const f of files) fd.append("files", f);
      fd.append("method", document.getElementById("recon-method").value);
      fd.append("min_score", "0.25");
      const fgEl = document.getElementById("recon-fold-guard");
      fd.append("fold_guard", fgEl && fgEl.checked ? "true" : "false");
      const res = await fetch("/api/reconstruct", { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
      await refreshJobs();
    } catch (err) {
      alert("Reconstruction submit error: " + err.message);
    } finally {
      btn.disabled = false; btn.textContent = "Launch 3D Job";
    }
  });

  document.getElementById("match-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f0 = document.getElementById("img0").files[0];
    const f1 = document.getElementById("img1").files[0];
    if (!f0 || !f1) return;
    const btn = document.getElementById("run-match-btn");
    btn.disabled = true; btn.textContent = "Matching…";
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
        `<span class="badge ok">${escHtml(payload.method)} (${escHtml(payload.device)})</span>`,
        `<span class="badge accent">${Number(payload.total_matches)} matches</span>`,
        `<span class="badge">KP: ${Number(payload.keypoints_0)} vs ${Number(payload.keypoints_1)}</span>`,
        `<span class="badge">${Number(payload.elapsed_ms)} ms</span>`,
      ].join("");
    } catch (err) {
      document.getElementById("match-stats").innerHTML = `<span class="badge">Error: ${escHtml(err.message)}</span>`;
    } finally {
      btn.disabled = false; btn.textContent = "Run Live Match";
    }
  });
}

(async function init() {
  bindEvents();
  await Promise.allSettled([loadHealth(), loadFoundationBenchmark(), loadClusterBenchmark(), loadAblationRuns(), loadPapers(), refreshJobs()]);
  if (document.getElementById("pc-scene").options.length) await loadPointCloud();
})();
