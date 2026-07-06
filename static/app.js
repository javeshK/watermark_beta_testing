const state = {
  lastWatermarkedImage: null,
  lastAttackImage: null,
  config: null,
};

const els = {
  embedFile: document.getElementById("embedFile"),
  embedUserId: document.getElementById("embedUserId"),
  embedButton: document.getElementById("embedButton"),
  embedStatus: document.getElementById("embedStatus"),
  embedOriginal: document.getElementById("embedOriginal"),
  embedWatermarked: document.getElementById("embedWatermarked"),
  embedMetrics: document.getElementById("embedMetrics"),
  embedCropWidth: document.getElementById("embedCropWidth"),
  embedCropHeight: document.getElementById("embedCropHeight"),
  embedResizeWidth: document.getElementById("embedResizeWidth"),
  embedResizeHeight: document.getElementById("embedResizeHeight"),
  downloadEmbedOriginal: document.getElementById("downloadEmbedOriginal"),
  downloadEmbedWatermarked: document.getElementById("downloadEmbedWatermarked"),
  attackFile: document.getElementById("attackFile"),
  attackSelect: document.getElementById("attackSelect"),
  attackButton: document.getElementById("attackButton"),
  attackStatus: document.getElementById("attackStatus"),
  attackResult: document.getElementById("attackResult"),
  attackCropWidth: document.getElementById("attackCropWidth"),
  attackCropHeight: document.getElementById("attackCropHeight"),
  attackResizeWidth: document.getElementById("attackResizeWidth"),
  attackResizeHeight: document.getElementById("attackResizeHeight"),
  downloadAttackResult: document.getElementById("downloadAttackResult"),
  extractFile: document.getElementById("extractFile"),
  extractButton: document.getElementById("extractButton"),
  cnnButton: document.getElementById("cnnButton"),
  extractStatus: document.getElementById("extractStatus"),
  extractBits: document.getElementById("extractBits"),
  extractUserId: document.getElementById("extractUserId"),
  extractCropWidth: document.getElementById("extractCropWidth"),
  extractCropHeight: document.getElementById("extractCropHeight"),
  extractResizeWidth: document.getElementById("extractResizeWidth"),
  extractResizeHeight: document.getElementById("extractResizeHeight"),
  cnnPresence: document.getElementById("cnnPresence"),
  pipelineFile: document.getElementById("pipelineFile"),
  pipelineUserId: document.getElementById("pipelineUserId"),
  pipelineAttackSelect: document.getElementById("pipelineAttackSelect"),
  pipelineButton: document.getElementById("pipelineButton"),
  pipelineStatus: document.getElementById("pipelineStatus"),
  pipelineOriginal: document.getElementById("pipelineOriginal"),
  pipelineWatermarked: document.getElementById("pipelineWatermarked"),
  pipelineAttacked: document.getElementById("pipelineAttacked"),
  pipelineCropWidth: document.getElementById("pipelineCropWidth"),
  pipelineCropHeight: document.getElementById("pipelineCropHeight"),
  pipelineResizeWidth: document.getElementById("pipelineResizeWidth"),
  pipelineResizeHeight: document.getElementById("pipelineResizeHeight"),
  downloadPipelineOriginal: document.getElementById("downloadPipelineOriginal"),
  downloadPipelineWatermarked: document.getElementById("downloadPipelineWatermarked"),
  downloadPipelineAttacked: document.getElementById("downloadPipelineAttacked"),
  pipelineOriginalMetrics: document.getElementById("pipelineOriginalMetrics"),
  pipelineWatermarkedMetrics: document.getElementById("pipelineWatermarkedMetrics"),
  pipelineAttackedMetrics: document.getElementById("pipelineAttackedMetrics"),
  evaluationStatus: document.getElementById("evaluationStatus"),
  evaluationContent: document.getElementById("evaluationContent"),
};

function setStatus(element, message, kind = "muted") {
  element.className = `status ${kind}`;
  element.textContent = message;
}

function setLoading(button, label, isLoading) {
  if (!button) return;
  button.disabled = isLoading;
  button.textContent = isLoading ? label : button.dataset.originalLabel || label;
}

function registerDropzone(dropzone, input) {
  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "dragend", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, () => dropzone.classList.remove("dragover"));
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(file);
      input.files = dataTransfer.files;
    }
  });
}

function populateUserIds() {
  const options = Array.from({ length: 10 }, (_, index) => `<option value="${index}">${index}</option>`).join("");
  els.embedUserId.innerHTML = options;
  els.pipelineUserId.innerHTML = options;
}

async function initConfig() {
  const response = await fetch("/api/config");
  if (!response.ok) {
    throw new Error("Could not load the configuration from the backend.");
  }
  state.config = await response.json();
  populateUserIds();
  const attackOptions = state.config.attack_names || [];
  els.attackSelect.innerHTML = attackOptions.map((name) => `<option value="${name}">${name}</option>`).join("");
  els.pipelineAttackSelect.innerHTML = ["random", ...attackOptions].map((name) => `<option value="${name}">${name}</option>`).join("");
  if (state.config.cnn_checkpoint_exists) {
    els.cnnButton.disabled = false;
    els.cnnButton.title = "Run the trained CNN detector on the uploaded image.";
  } else {
    els.cnnButton.disabled = true;
    els.cnnButton.title = "No CNN checkpoint is available yet. Run python main.py train first.";
  }
}

function readFile(input) {
  if (!input.files || !input.files[0]) {
    throw new Error("Please choose an image file first.");
  }
  return input.files[0];
}

function imageToDataUrl(imageBase64) {
  return `data:image/png;base64,${imageBase64}`;
}

function readNumberValue(element) {
  const value = element?.value;
  if (value === "" || value == null) {
    return null;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}

function appendPreprocessFields(form, config) {
  const cropWidth = readNumberValue(config.cropWidth);
  const cropHeight = readNumberValue(config.cropHeight);
  const resizeWidth = readNumberValue(config.resizeWidth);
  const resizeHeight = readNumberValue(config.resizeHeight);
  if (cropWidth != null) form.append("crop_width", cropWidth);
  if (cropHeight != null) form.append("crop_height", cropHeight);
  if (resizeWidth != null) form.append("resize_width", resizeWidth);
  if (resizeHeight != null) form.append("resize_height", resizeHeight);
}

function downloadImageFromElement(imageElement, filename) {
  if (!imageElement?.src) {
    return;
  }
  const link = document.createElement("a");
  link.href = imageElement.src;
  link.download = filename;
  link.click();
}

async function embedImage() {
  const file = readFile(els.embedFile);
  const form = new FormData();
  form.append("file", file);
  form.append("user_id", els.embedUserId.value);
  appendPreprocessFields(form, {
    cropWidth: els.embedCropWidth,
    cropHeight: els.embedCropHeight,
    resizeWidth: els.embedResizeWidth,
    resizeHeight: els.embedResizeHeight,
  });
  setLoading(els.embedButton, "Embedding…", true);
  setStatus(els.embedStatus, "Processing your watermark embedding…", "muted");
  try {
    const response = await fetch("/api/embed", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Embedding failed.");
    }
    els.embedOriginal.src = imageToDataUrl(payload.original_image || "");
    els.embedWatermarked.src = imageToDataUrl(payload.image);
    state.lastWatermarkedImage = payload.image;
    els.embedMetrics.innerHTML = `
      <span class="metric-pill">PSNR: ${payload.psnr?.toFixed(2) || "—"} dB</span>
      <span class="metric-pill">SSIM: ${payload.ssim?.toFixed(4) || "—"}</span>
    `;
    els.downloadEmbedOriginal.disabled = false;
    els.downloadEmbedWatermarked.disabled = false;
    els.downloadEmbedOriginal.onclick = () => downloadImageFromElement(els.embedOriginal, "original.png");
    els.downloadEmbedWatermarked.onclick = () => downloadImageFromElement(els.embedWatermarked, "watermarked.png");
    setStatus(els.embedStatus, "Embedding complete.", "success");
  } catch (error) {
    els.embedOriginal.src = "";
    els.embedWatermarked.src = "";
    setStatus(els.embedStatus, error.message, "error");
  } finally {
    setLoading(els.embedButton, "Embed watermark", false);
  }
}

async function applyAttack() {
  const file = readFile(els.attackFile) || null;
  const form = new FormData();
  if (file) {
    form.append("file", file);
  } else if (state.lastWatermarkedImage) {
    const response = await fetch(`data:image/png;base64,${state.lastWatermarkedImage}`);
    const blob = await response.blob();
    form.append("file", new File([blob], "watermarked.png", { type: "image/png" }));
  } else {
    throw new Error("Please upload an image or embed one first.");
  }
  form.append("attack_name", els.attackSelect.value);
  appendPreprocessFields(form, {
    cropWidth: els.attackCropWidth,
    cropHeight: els.attackCropHeight,
    resizeWidth: els.attackResizeWidth,
    resizeHeight: els.attackResizeHeight,
  });
  setLoading(els.attackButton, "Attacking…", true);
  setStatus(els.attackStatus, "Applying the selected attack…", "muted");
  try {
    const response = await fetch("/api/attack", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Attack failed.");
    }
    els.attackResult.src = imageToDataUrl(payload.image);
    els.downloadAttackResult.disabled = false;
    els.downloadAttackResult.onclick = () => downloadImageFromElement(els.attackResult, "attacked.png");
    state.lastAttackImage = payload.image;
    setStatus(els.attackStatus, "Attack applied.", "success");
  } catch (error) {
    els.attackResult.src = "";
    setStatus(els.attackStatus, error.message, "error");
  } finally {
    setLoading(els.attackButton, "Apply attack", false);
  }
}

async function extractPayload() {
  const file = readFile(els.extractFile);
  const form = new FormData();
  form.append("file", file);
  setLoading(els.extractButton, "Extracting…", true);
  setStatus(els.extractStatus, "Running the classical decoder…", "muted");
  try {
    const response = await fetch("/api/extract", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Extraction failed.");
    }
    els.extractBits.textContent = payload.bits?.join("") || "—";
    els.extractUserId.textContent = payload.user_id ?? "—";
    setStatus(els.extractStatus, "Extraction complete.", "success");
  } catch (error) {
    setStatus(els.extractStatus, error.message, "error");
  } finally {
    setLoading(els.extractButton, "Classical extraction", false);
  }
}

async function detectCNN() {
  const file = readFile(els.extractFile);
  const form = new FormData();
  form.append("file", file);
  setLoading(els.cnnButton, "Detecting…", true);
  setStatus(els.extractStatus, "Running CNN detection…", "muted");
  try {
    const response = await fetch("/api/detect-cnn", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "CNN detection failed.");
    }
    els.cnnPresence.textContent = `${(payload.presence_probability * 100).toFixed(1)}%`;
    setStatus(els.extractStatus, "CNN detection complete.", "success");
  } catch (error) {
    els.cnnPresence.textContent = "—";
    setStatus(els.extractStatus, error.message, "error");
  } finally {
    setLoading(els.cnnButton, "CNN detection", false);
  }
}

async function runPipeline() {
  const file = readFile(els.pipelineFile);
  const form = new FormData();
  form.append("file", file);
  form.append("user_id", els.pipelineUserId.value);
  form.append("attack_name", els.pipelineAttackSelect.value);
  appendPreprocessFields(form, {
    cropWidth: els.pipelineCropWidth,
    cropHeight: els.pipelineCropHeight,
    resizeWidth: els.pipelineResizeWidth,
    resizeHeight: els.pipelineResizeHeight,
  });
  setLoading(els.pipelineButton, "Running…", true);
  setStatus(els.pipelineStatus, "Executing the full pipeline…", "muted");
  try {
    const response = await fetch("/api/pipeline-demo", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Pipeline demo failed.");
    }
    els.pipelineOriginal.src = imageToDataUrl(payload.original_image);
    els.pipelineWatermarked.src = imageToDataUrl(payload.watermarked_image);
    els.pipelineAttacked.src = imageToDataUrl(payload.attacked_image);
    els.downloadPipelineOriginal.disabled = false;
    els.downloadPipelineWatermarked.disabled = false;
    els.downloadPipelineAttacked.disabled = false;
    els.downloadPipelineOriginal.onclick = () => downloadImageFromElement(els.pipelineOriginal, "pipeline-original.png");
    els.downloadPipelineWatermarked.onclick = () => downloadImageFromElement(els.pipelineWatermarked, "pipeline-watermarked.png");
    els.downloadPipelineAttacked.onclick = () => downloadImageFromElement(els.pipelineAttacked, "pipeline-attacked.png");
    els.pipelineOriginalMetrics.innerHTML = '<span class="metric-pill">Input image</span>';
    els.pipelineWatermarkedMetrics.innerHTML = `
      <span class="metric-pill">PSNR: ${payload.metrics?.psnr?.toFixed(2) || "—"} dB</span>
      <span class="metric-pill">SSIM: ${payload.metrics?.ssim?.toFixed(4) || "—"}</span>
    `;
    els.pipelineAttackedMetrics.innerHTML = `
      <span class="metric-pill">Bit acc: ${payload.metrics?.bit_accuracy?.toFixed(3) || "—"}</span>
      <span class="metric-pill">NC: ${payload.metrics?.normalized_correlation?.toFixed(3) || "—"}</span>
      <span class="metric-pill">User ID: ${payload.decoded_user_id ?? "—"}</span>
    `;
    if (payload.cnn) {
      els.pipelineAttackedMetrics.innerHTML += `<span class="metric-pill">CNN prob: ${(payload.cnn.presence_probability * 100).toFixed(1)}%</span>`;
    }
    setStatus(els.pipelineStatus, "Pipeline complete.", "success");
  } catch (error) {
    setStatus(els.pipelineStatus, error.message, "error");
  } finally {
    setLoading(els.pipelineButton, "Run pipeline", false);
  }
}

function renderEvaluationSummary(summary) {
  const sections = [];
  const imperceptibility = summary.imperceptibility || {};
  sections.push(`
    <div class="chart-row">
      <strong>Imperceptibility</strong>
      <div class="metric-pill">PSNR: ${imperceptibility.psnr_mean?.toFixed(2) || "—"} dB</div>
      <div class="metric-pill">SSIM: ${imperceptibility.ssim_mean?.toFixed(4) || "—"}</div>
    </div>
  `);

  const attacks = Object.keys(summary.classical_extraction || {});
  attacks.forEach((attackName) => {
    const classical = summary.classical_extraction[attackName] || {};
    const cnn = summary.cnn_detection?.[attackName] || {};
    sections.push(`
      <div class="chart-row">
        <strong>${attackName}</strong>
        <div class="chart">
          <div><small>Classical bit acc</small><div class="bar-track"><div class="bar-fill" style="width: ${(classical.bit_acc_mean || 0) * 100}%"></div></div></div>
          <div><small>Classical NC</small><div class="bar-track"><div class="bar-fill" style="width: ${(classical.nc_mean || 0) * 100}%"></div></div></div>
          <div><small>CNN presence acc</small><div class="bar-track"><div class="bar-fill" style="width: ${(cnn.presence_acc || 0)}%"></div></div></div>
        </div>
      </div>
    `);
  });

  els.evaluationContent.innerHTML = `<div class="chart">${sections.join("")}</div>`;
}

async function loadEvaluationSummary() {
  try {
    const response = await fetch("/api/evaluation-summary");
    if (!response.ok) {
      throw new Error((await response.json()).detail || "No evaluation summary found yet.");
    }
    const summary = await response.json();
    renderEvaluationSummary(summary);
    setStatus(els.evaluationStatus, "Evaluation summary loaded.", "success");
  } catch (error) {
    els.evaluationContent.innerHTML = `<div class="status muted">Run <strong>python main.py evaluate</strong> to populate this dashboard.</div>`;
    setStatus(els.evaluationStatus, error.message, "muted");
  }
}

async function boot() {
  populateUserIds();
  registerDropzone(document.getElementById("embedDropzone"), els.embedFile);
  registerDropzone(document.getElementById("attackDropzone"), els.attackFile);
  registerDropzone(document.getElementById("extractDropzone"), els.extractFile);
  registerDropzone(document.getElementById("pipelineDropzone"), els.pipelineFile);
  els.embedButton.dataset.originalLabel = "Embed watermark";
  els.attackButton.dataset.originalLabel = "Apply attack";
  els.extractButton.dataset.originalLabel = "Classical extraction";
  els.cnnButton.dataset.originalLabel = "CNN detection";
  els.pipelineButton.dataset.originalLabel = "Run pipeline";

  els.embedButton.addEventListener("click", embedImage);
  els.attackButton.addEventListener("click", applyAttack);
  els.extractButton.addEventListener("click", extractPayload);
  els.cnnButton.addEventListener("click", detectCNN);
  els.pipelineButton.addEventListener("click", runPipeline);

  try {
    await initConfig();
    await loadEvaluationSummary();
  } catch (error) {
    setStatus(els.evaluationStatus, error.message, "error");
  }
}

boot().catch((error) => {
  setStatus(els.embedStatus, error.message, "error");
});
