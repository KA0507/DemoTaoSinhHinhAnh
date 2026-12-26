(() => {
  const MODELS = ["gpvton", "catvton", "fashn"];
  const MODEL_NAMES = {
    gpvton: "GP-VTON (Scratch)",
    catvton: "CatVTON (LoRA v3)",
    fashn: "FASHN VTON v1.5",
  };

  const state = {
    category: "mens-upperwear",
    personFile: null,
    garmentFile: null,
    maskFile: null,
    hasDrawnMask: false,
    selectedSampleId: "",
    activeJobId: null,
    pollTimer: null,
    currentRun: null,
    samples: [],
    history: [],
    presentation: null,
  };

  const $ = (id) => document.getElementById(id);

  // Navigation Tabs
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Category Pills
  document.querySelectorAll(".cat-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".cat-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.category = btn.dataset.cat;
    });
  });

  function setCategory(cat) {
    state.category = cat;
    document.querySelectorAll(".cat-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.cat === cat);
    });
  }

  // Image Preview & Drag-Drop Helpers
  function bindImageUpload(kind) {
    const input = $(kind + "Input");
    const zone = $(kind + "DropZone");
    const stage = $(kind + "Stage");
    const img = $(kind + "Preview");
    const ph = $(kind + "Placeholder");

    function loadFile(file) {
      if (!file) return;
      state[kind + "File"] = file;
      state.selectedSampleId = "";
      document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
      const url = URL.createObjectURL(file);
      img.src = url;
      img.hidden = false;
      ph.hidden = true;
      stage.classList.add("has-image");
      if (kind === "person") {
        $("maskCanvas").hidden = false;
      }
    }

    input.addEventListener("change", () => loadFile(input.files[0]));
    stage.addEventListener("click", (e) => {
      if (kind === "person" && $("maskCanvas").classList.contains("drawing")) return;
      if (e.target === stage || ph.contains(e.target)) input.click();
    });

    ["dragenter", "dragover"].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.remove("dragover");
      });
    });
    zone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f && f.type.startsWith("image/")) loadFile(f);
    });
  }

  bindImageUpload("person");
  bindImageUpload("garment");

  // Manual Mask Canvas Painter
  const canvas = $("maskCanvas");
  const ctx = canvas.getContext("2d");
  let painting = false;

  function updateMaskBadge() {
    if (state.maskFile) {
      $("maskModeBadge").textContent = "Mask tải lên";
    } else if (state.hasDrawnMask) {
      $("maskModeBadge").textContent = "Mask vẽ tay";
    } else {
      $("maskModeBadge").textContent = "Tự động (SegFormer + ViTPose)";
    }
  }

  function syncCanvasDrawingMode() {
    const drawOn = $("drawMaskToggle").checked;
    const eraseOn = $("eraseMaskToggle").checked;
    canvas.classList.toggle("drawing", drawOn || eraseOn);
  }

  $("drawMaskToggle").addEventListener("change", () => {
    if ($("drawMaskToggle").checked) $("eraseMaskToggle").checked = false;
    syncCanvasDrawingMode();
  });
  $("eraseMaskToggle").addEventListener("change", () => {
    if ($("eraseMaskToggle").checked) $("drawMaskToggle").checked = false;
    syncCanvasDrawingMode();
  });
  $("clearMaskBtn").addEventListener("click", () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    state.hasDrawnMask = false;
    state.maskFile = null;
    $("maskFileInput").value = "";
    $("drawMaskToggle").checked = false;
    $("eraseMaskToggle").checked = false;
    syncCanvasDrawingMode();
    updateMaskBadge();
  });
  $("maskFileInput").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) {
      state.maskFile = f;
      state.hasDrawnMask = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      updateMaskBadge();
    }
  });

  function paintAt(e) {
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const r = Number($("brushSize").value) / 2;
    ctx.save();
    if ($("eraseMaskToggle").checked) {
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "rgba(79, 70, 229, 0.55)";
    }
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    state.hasDrawnMask = true;
    state.maskFile = null;
    updateMaskBadge();
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!canvas.classList.contains("drawing")) return;
    painting = true;
    canvas.setPointerCapture(e.pointerId);
    paintAt(e);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (painting) paintAt(e);
  });
  ["pointerup", "pointercancel"].forEach((ev) => {
    canvas.addEventListener(ev, () => {
      painting = false;
    });
  });

  function exportDrawnMaskBlob() {
    return new Promise((resolve) => {
      const tmp = document.createElement("canvas");
      tmp.width = canvas.width;
      tmp.height = canvas.height;
      const tctx = tmp.getContext("2d");
      tctx.fillStyle = "#000";
      tctx.fillRect(0, 0, tmp.width, tmp.height);
      const src = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const dst = tctx.getImageData(0, 0, tmp.width, tmp.height);
      for (let i = 0; i < src.data.length; i += 4) {
        const on = src.data[i + 3] > 10 ? 255 : 0;
        dst.data[i] = on;
        dst.data[i + 1] = on;
        dst.data[i + 2] = on;
        dst.data[i + 3] = 255;
      }
      tctx.putImageData(dst, 0, 0);
      tmp.toBlob((blob) => resolve(blob), "image/png");
    });
  }

  // Render Sample Presets
  function renderSamples(samples) {
    state.samples = samples || [];
    const bar = $("presetsBar");
    const list = $("presetsList");
    if (!state.samples.length) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    list.innerHTML = "";
    state.samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.innerHTML = `
        <div class="preset-thumbs">
          <img src="${s.person_url}" alt="Person" />
          <img src="${s.garment_url}" alt="Garment" />
        </div>
        <div class="preset-meta">
          <strong>${s.title}</strong>
          <small>${s.category_label}</small>
        </div>
      `;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        state.selectedSampleId = s.id;
        state.personFile = null;
        state.garmentFile = null;
        setCategory(s.category);
        $("personPreview").src = s.person_url;
        $("personPreview").hidden = false;
        $("personPlaceholder").hidden = true;
        $("personStage").classList.add("has-image");
        $("maskCanvas").hidden = false;

        $("garmentPreview").src = s.garment_url;
        $("garmentPreview").hidden = false;
        $("garmentPlaceholder").hidden = true;
        $("garmentStage").classList.add("has-image");
      });
      list.appendChild(btn);
    });
  }

  // Render Benchmark Tab from Presentation JSON
  function renderBenchmark(pres) {
    if (!pres) return;
    state.presentation = pres;
    $("datasetChip").textContent = pres.dataset;

    const cols = [
      { key: "ssim", dir: "max", fmt: (v) => v.toFixed(4) },
      { key: "lpips", dir: "min", fmt: (v) => v.toFixed(4) },
      { key: "lpips_crop", dir: "min", fmt: (v) => v.toFixed(4) },
      { key: "outside_l1", dir: "min", fmt: (v) => v.toFixed(5) },
      { key: "fid_paired", dir: "min", fmt: (v) => v.toFixed(2) },
      { key: "fid_unpaired", dir: "min", fmt: (v) => v.toFixed(2) },
      { key: "kid_unpaired", dir: "min", fmt: (v) => v.toFixed(5) },
      { key: "clip_i", dir: "max", fmt: (v) => v.toFixed(4) },
      { key: "speed_t4_s", dir: "min", fmt: (v) => v.toFixed(2) + " s" },
      { key: "vram_gb", dir: "min", fmt: (v) => v.toFixed(2) },
    ];

    const bestVals = {};
    cols.forEach((c) => {
      const vals = pres.models.map((m) => m.metrics[c.key]);
      bestVals[c.key] = c.dir === "max" ? Math.max(...vals) : Math.min(...vals);
    });

    const tbody = $("benchTableBody");
    tbody.innerHTML = "";
    pres.models.forEach((m) => {
      const tr = document.createElement("tr");
      let html = `<td>${m.name}</td>`;
      cols.forEach((c) => {
        const val = m.metrics[c.key];
        const isBest = Math.abs(val - bestVals[c.key]) < 1e-9;
        html += `<td class="mono ${isBest ? "best-cell" : ""}">${c.fmt(val)}</td>`;
      });
      tr.innerHTML = html;
      tbody.appendChild(tr);
    });

    const arch = $("archCards");
    arch.innerHTML = "";
    pres.models.forEach((m) => {
      const card = document.createElement("article");
      card.className = "arch-card";
      card.innerHTML = `
        <span class="rc-badge badge-${m.id}">${m.badge}</span>
        <h3>${m.name}</h3>
        <div class="arch-family">${m.family}</div>
        <div class="arch-kv"><strong>Tham số:</strong> ${m.params}</div>
        <div class="arch-kv"><strong>Huấn luyện:</strong> ${m.training}</div>
        <div class="arch-kv"><strong>Hàm mục tiêu:</strong> ${m.loss}</div>
        <div class="arch-kv"><strong>Điểm mạnh:</strong> ${m.strengths}</div>
        <div class="arch-kv"><strong>Hạn chế:</strong> ${m.limitations}</div>
      `;
      arch.appendChild(card);
    });

    const team = $("teamGrid");
    team.innerHTML = "";
    pres.members.forEach((mem) => {
      const el = document.createElement("div");
      el.className = "member-card";
      el.innerHTML = `
        <strong>${mem.name}</strong>
        <span class="mid">${mem.id}</span>
        <p>${mem.role}</p>
      `;
      team.appendChild(el);
    });
  }

  // Render History Tab
  function renderHistory(runs) {
    state.history = runs || [];
    $("historyCount").textContent = String(state.history.length);
    const grid = $("historyGrid");
    if (!state.history.length) {
      grid.innerHTML = `<div class="panel"><p class="subtitle">Chưa có phiên chạy nào được lưu. Hãy chạy thử ở tab <strong>Phòng thử đồ</strong>.</p></div>`;
      return;
    }
    grid.innerHTML = "";
    state.history.forEach((run) => {
      const card = document.createElement("article");
      card.className = "history-card";
      const thumbs = [
        run.inputs?.person,
        run.inputs?.garment,
        run.models?.gpvton?.image_url,
        run.models?.catvton?.image_url,
        run.models?.fashn?.image_url,
      ];
      card.innerHTML = `
        <div class="history-strip">
          ${thumbs.map((u) => (u ? `<img src="${u}" alt="" loading="lazy" />` : `<div style="background:#eee;border-radius:6px"></div>`)).join("")}
        </div>
        <div class="history-meta">
          <strong>${run.category_label || run.category}</strong>
          <span class="mono">${run.total_elapsed_s ? run.total_elapsed_s + "s" : ""} · ${run.created_at || ""}</span>
        </div>
      `;
      card.addEventListener("click", () => {
        applyRunToStage(run, true);
        document.querySelector('.nav-tab[data-tab="demo"]').click();
      });
      grid.appendChild(card);
    });
  }

  const MODEL_DEFAULT_DESC = {
    gpvton: "AFWM Warper + ResUNet<br /><small>125,3M tham số · Tốc độ cao</small>",
    catvton: "SD 1.5 Inpainting + CatVTON Mix<br /><small>4 LoRA chuyên biệt · Nhẹ VRAM</small>",
    fashn: "Rectified Flow Matching · No VAE<br /><small>LoRA step 37.800 · Sắc nét tối đa</small>",
  };

  let lastArtifactsSig = "";

  function setImgIfChanged(imgEl, url) {
    if (!url) return;
    if (imgEl.dataset.loadedUrl !== url) {
      imgEl.dataset.loadedUrl = url;
      imgEl.src = url;
    }
  }

  // Update Output Stage from Job / Run Data
  function applyRunToStage(data, syncCategory = false) {
    state.currentRun = data;

    if (syncCategory && data.category) {
      setCategory(data.category);
    }

    if (data.inputs?.person) {
      setImgIfChanged($("personPreview"), data.inputs.person);
      $("personPreview").hidden = false;
      $("personPlaceholder").hidden = true;
      $("personStage").classList.add("has-image");
    }
    if (data.inputs?.garment) {
      setImgIfChanged($("garmentPreview"), data.inputs.garment);
      $("garmentPreview").hidden = false;
      $("garmentPlaceholder").hidden = true;
      $("garmentStage").classList.add("has-image");
    }

    const subtitleParts = [];
    if (data.category_label) subtitleParts.push(data.category_label);
    if (data.gpu) subtitleParts.push(data.gpu);
    if (data.total_elapsed_s) subtitleParts.push(`Tổng ${data.total_elapsed_s}s`);
    if (subtitleParts.length) {
      $("runMetaSubtitle").textContent = subtitleParts.join(" · ");
    }

    // Progress bar
    const isRunning = data.status === "starting" || data.status === "running" || data.releasing_gpu;
    $("progressCard").hidden = !isRunning;
    if (isRunning) {
      const pct = Math.round((data.progress || 0) * 100);
      $("progressFill").style.width = `${pct}%`;
      $("progressPct").textContent = `${pct}%`;
      $("progressMessage").textContent = data.message || "Đang xử lý...";
    }

    // Per-model cards
    let doneCount = 0;
    MODELS.forEach((mid) => {
      const card = document.querySelector(`.result-card[data-model="${mid}"]`);
      const m = data.models?.[mid];
      const stateEl = $("state-" + mid);
      const imgEl = $("img-" + mid);
      const stageEl = $("stage-" + mid);
      const emptyEl = stageEl.querySelector(".rc-empty");
      const metricsEl = $("metrics-" + mid);
      const zoomBtn = card.querySelector(`[data-zoom="${mid}"]`);
      const dlBtn = $("dl-" + mid);

      card.classList.remove("is-running", "is-done", "is-error");
      stateEl.classList.remove("running", "done", "error");

      if (!m) {
        stateEl.textContent = "Bỏ qua";
        imgEl.hidden = true;
        emptyEl.hidden = false;
        zoomBtn.hidden = true;
        dlBtn.hidden = true;
        metricsEl.innerHTML = `<span>Tốc độ: <strong>—</strong></span><span>VRAM: <strong>—</strong></span>`;
        return;
      }

      if (m.status === "pending") {
        stateEl.textContent = "Đang chờ";
        imgEl.hidden = true;
        emptyEl.hidden = false;
        emptyEl.querySelector("p").innerHTML = MODEL_DEFAULT_DESC[mid];
        metricsEl.innerHTML = `<span>Tốc độ: <strong>—</strong></span><span>VRAM: <strong>—</strong></span>`;
        zoomBtn.hidden = true;
        dlBtn.hidden = true;
      } else if (m.status === "running") {
        card.classList.add("is-running");
        stateEl.classList.add("running");
        stateEl.textContent = `${Math.round((m.progress || 0) * 100)}%`;
        imgEl.hidden = true;
        emptyEl.hidden = false;
        emptyEl.querySelector("p").textContent = m.message || "Đang suy luận...";
        metricsEl.innerHTML = `<span>Tốc độ: <strong>Đang chạy...</strong></span><span>VRAM: <strong>—</strong></span>`;
        zoomBtn.hidden = true;
        dlBtn.hidden = true;
      } else if (m.status === "done") {
        doneCount += 1;
        card.classList.add("is-done");
        stateEl.classList.add("done");
        stateEl.textContent = "Hoàn tất";
        setImgIfChanged(imgEl, m.image_url);
        imgEl.hidden = false;
        emptyEl.hidden = true;
        metricsEl.innerHTML = `
          <span>Tốc độ: <strong>${m.elapsed_s}s</strong></span>
          <span>VRAM: <strong>${m.peak_vram_gb} GB</strong></span>
        `;
        zoomBtn.hidden = false;
        dlBtn.href = m.image_url;
        dlBtn.hidden = false;
      } else if (m.status === "error") {
        card.classList.add("is-error");
        stateEl.classList.add("error");
        stateEl.textContent = "Lỗi";
        imgEl.hidden = true;
        emptyEl.hidden = false;
        emptyEl.querySelector("p").textContent = m.error || m.message || "Lỗi không xác định";
      }
    });

    // Comparison strip & modal buttons
    if (data.comparison_url) {
      $("downloadStripBtn").href = data.comparison_url;
      $("downloadStripBtn").hidden = false;
    } else {
      $("downloadStripBtn").hidden = true;
    }
    $("compareModalBtn").hidden = doneCount === 0;

    // Artifacts (only re-render when artifact list actually changes to prevent flicker)
    const arts = Object.values(data.artifacts || {});
    if (arts.length) {
      $("artifactsDrawer").hidden = false;
      $("artifactsCount").textContent = `${arts.length} ảnh`;
      const sig = arts.map((a) => a.url).join("|");
      if (sig !== lastArtifactsSig) {
        lastArtifactsSig = sig;
        $("artifactsGrid").innerHTML = arts
          .map(
            (a) => `
          <div class="artifact-item">
            <img src="${a.url}" alt="${a.label}" loading="lazy" />
            <span>${a.label}</span>
          </div>`
          )
          .join("");
      }
    } else {
      lastArtifactsSig = "";
      $("artifactsDrawer").hidden = true;
    }
  }

  // Launch Multi-Model Run
  async function startRun() {
    $("errorBanner").hidden = true;
    const selectedModels = Array.from(document.querySelectorAll('input[name="modelSelect"]:checked')).map(
      (i) => i.value
    );
    if (!selectedModels.length) {
      showError("Vui lòng chọn ít nhất 1 mô hình để chạy.");
      return;
    }
    if (!state.personFile && !state.selectedSampleId) {
      showError("Vui lòng chọn hoặc kéo thả Ảnh người mẫu (hoặc chọn 1 mẫu demo nhanh ở phía trên).");
      return;
    }
    if (!state.garmentFile && !state.selectedSampleId) {
      showError("Vui lòng chọn hoặc kéo thả Ảnh trang phục.");
      return;
    }

    const fd = new FormData();
    fd.append("category", state.category);
    fd.append("models", selectedModels.join(","));
    fd.append("seed", $("seedInput").value || "42");
    fd.append("catvton_steps", $("catvtonSteps").value || "25");
    fd.append("catvton_guidance", $("catvtonGuidance").value || "2.5");
    fd.append("catvton_lora_scale", $("catvtonLoraScale").value);
    fd.append("catvton_quality", $("catvtonQuality").value);
    fd.append("fashn_steps", $("fashnSteps").value || "20");
    fd.append("fashn_guidance", $("fashnGuidance").value || "1.5");

    if (state.selectedSampleId) fd.append("sample_id", state.selectedSampleId);
    if (state.personFile) fd.append("person", state.personFile);
    if (state.garmentFile) fd.append("garment", state.garmentFile);

    if (state.maskFile) {
      fd.append("mask", state.maskFile);
    } else if (state.hasDrawnMask) {
      const blob = await exportDrawnMaskBlob();
      if (blob) fd.append("mask", blob, "drawn_mask.png");
    }

    setBusy(true);
    try {
      const resp = await fetch("/api/run", { method: "POST", body: fd });
      const body = await resp.json();
      if (!resp.ok) throw new Error(body.detail || "Không thể khởi chạy tác vụ.");
      state.activeJobId = body.job_id;
      pollJob(body.job_id);
    } catch (err) {
      setBusy(false);
      showError(err.message);
    }
  }

  function pollJob(jobId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    const tick = async () => {
      try {
        const resp = await fetch(`/api/jobs/${jobId}`);
        if (!resp.ok) return;
        const data = await resp.json();
        applyRunToStage(data);
        if ((data.status === "completed" && !data.releasing_gpu) || data.status === "failed") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          state.activeJobId = null;
          setBusy(false);
          if (data.status === "failed") {
            showError(data.error || data.message || "Tác vụ gặp lỗi.");
          }
          refreshHistory();
        }
      } catch (err) {
        console.error(err);
      }
    };
    tick();
    state.pollTimer = setInterval(tick, 900);
  }

  function setBusy(busy) {
    $("runBtn").disabled = busy;
    $("runBtnText").textContent = busy ? "Đang xử lý trên GPU..." : "Chạy thử đồ qua các mô hình";
  }

  function showError(msg) {
    $("errorBanner").textContent = msg;
    $("errorBanner").hidden = false;
  }

  // Interactive Comparison Slider Modal
  function openCompareModal(focusModel) {
    const run = state.currentRun;
    if (!run) return;
    const options = [];
    if (run.inputs?.person) options.push({ key: "person", label: "Ảnh người gốc", url: run.inputs.person });
    MODELS.forEach((mid) => {
      if (run.models?.[mid]?.image_url) {
        options.push({ key: mid, label: MODEL_NAMES[mid], url: run.models[mid].image_url });
      }
    });
    if (options.length < 2) return;

    const leftSel = $("cmpLeftSelect");
    const rightSel = $("cmpRightSelect");
    leftSel.innerHTML = options.map((o) => `<option value="${o.key}">${o.label}</option>`).join("");
    rightSel.innerHTML = options.map((o) => `<option value="${o.key}">${o.label}</option>`).join("");
    leftSel.value = "person";
    rightSel.value = focusModel && options.some((o) => o.key === focusModel) ? focusModel : options[options.length - 1].key;

    const map = Object.fromEntries(options.map((o) => [o.key, o]));
    function syncImages() {
      const L = map[leftSel.value];
      const R = map[rightSel.value];
      $("cmpLeftImg").src = L.url;
      $("cmpRightImg").src = R.url;
      $("cmpLeftLabel").textContent = L.label;
      $("cmpRightLabel").textContent = R.label;
    }
    leftSel.onchange = syncImages;
    rightSel.onchange = syncImages;
    syncImages();
    updateSlider(50);
    $("compareRange").value = "50";
    $("compareModal").hidden = false;
  }

  function updateSlider(val) {
    const pct = Number(val);
    $("sliderClip").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    $("sliderDivider").style.left = `${pct}%`;
  }

  $("compareRange").addEventListener("input", (e) => updateSlider(e.target.value));
  $("compareModalBtn").addEventListener("click", () => openCompareModal("fashn"));
  $("closeModalBtn").addEventListener("click", () => ($("compareModal").hidden = true));
  $("compareModal").addEventListener("click", (e) => {
    if (e.target === $("compareModal")) $("compareModal").hidden = true;
  });

  MODELS.forEach((mid) => {
    const btn = document.querySelector(`[data-zoom="${mid}"]`);
    const img = $("img-" + mid);
    btn.addEventListener("click", () => openCompareModal(mid));
    img.addEventListener("click", () => openCompareModal(mid));
  });

  $("runBtn").addEventListener("click", startRun);

  async function refreshHistory() {
    try {
      const r = await fetch("/api/history");
      if (r.ok) {
        const d = await r.json();
        renderHistory(d.runs || []);
      }
    } catch {}
  }

  async function init() {
    try {
      const resp = await fetch("/api/info");
      const info = await resp.json();
      const gpuPill = $("gpuPill");
      if (info.gpu?.available) {
        gpuPill.classList.add("ok");
        $("gpuLabel").textContent = `${info.gpu.name} · ${info.gpu.vram_gb} GB${info.gpu.bf16 ? " · BF16" : ""}`;
      } else {
        $("gpuLabel").textContent = "CPU Mode (không có CUDA)";
      }

      MODELS.forEach((mid) => {
        const dot = $("assetDot-" + mid);
        const ok = Boolean(info.assets?.models?.[mid]);
        dot.classList.toggle("ready", ok);
        dot.classList.toggle("missing", !ok);
        dot.title = ok ? "Sẵn sàng" : "Thiếu trọng số base hoặc checkpoint";
      });

      renderSamples(info.samples || []);
      renderBenchmark(info.presentation);
      renderHistory(info.history || []);

      if (info.active_job_id) {
        state.activeJobId = info.active_job_id;
        setBusy(true);
        pollJob(info.active_job_id);
      }
    } catch (err) {
      showError("Không kết nối được API server: " + err.message);
    }
  }

  init();
})();
