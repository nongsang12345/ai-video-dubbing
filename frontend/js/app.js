/**
 * AI Video Dubbing Online — Frontend Application
 * ================================================
 *
 * Handles:
 *   - File upload (drag & drop + click) and URL input
 *   - Tab switching between upload / URL modes
 *   - Form submission → POST /api/jobs
 *   - WebSocket connection for real-time progress updates
 *   - Pipeline step visualization
 *   - Segments editor (review & edit translations)
 *   - Result display (video player, download, stats)
 *   - Toast notifications
 *   - Health check
 */

(function () {
  "use strict";

  // ─── Configuration ──────────────────────────────────────────────────
  const API_BASE = ""; // same origin
  const WS_BASE = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}`;

  // ─── State ──────────────────────────────────────────────────────────
  const state = {
    currentJobId: null,
    ws: null,
    selectedFile: null,
    activeTab: "upload", // 'upload' | 'url'
    isProcessing: false,
    segments: [], // translated segments for editing
    logMessages: [],
    logVisible: false,
  };

  // ─── DOM Elements ───────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const els = {
    // Header
    btnHealth: $("#btn-health"),
    healthDot: $("#health-dot"),

    // Tabs
    tabUpload: $("#tab-upload"),
    tabUrl: $("#tab-url"),
    contentUpload: $("#content-upload"),
    contentUrl: $("#content-url"),

    // Upload
    uploadZone: $("#upload-zone"),
    fileInput: $("#file-input"),
    filePreview: $("#file-preview"),
    fileName: $("#file-name"),
    fileSize: $("#file-size"),
    btnClearFile: $("#btn-clear-file"),

    // URL
    urlInput: $("#url-input"),
    btnClearUrl: $("#btn-clear-url"),

    // Settings
    sourceLang: $("#source-lang"),
    targetLang: $("#target-lang"),
    ttsVoice: $("#tts-voice"),
    whisperModel: $("#whisper-model"),
    keepOriginalAudio: $("#keep-original-audio"),
    originalVolume: $("#original-volume"),
    originalVolumeValue: $("#original-volume-value"),

    // Submit
    btnStart: $("#btn-start"),
    submitHint: $("#submit-hint"),

    // Panels
    inputPanel: $("#input-panel"),
    settingsPanel: $("#settings-panel"),
    progressPanel: $("#progress-panel"),
    segmentsPanel: $("#segments-panel"),
    resultPanel: $("#result-panel"),
    errorPanel: $("#error-panel"),

    // Progress
    progressBar: $("#progress-bar"),
    progressPercent: $("#progress-percent"),
    progressStep: $("#progress-step"),
    progressDesc: $("#progress-desc"),
    btnToggleLog: $("#btn-toggle-log"),
    progressLog: $("#progress-log"),

    // Pipeline Steps
    stepDownload: $("#step-download"),
    stepExtract: $("#step-extract"),
    stepTranscribe: $("#step-transcribe"),
    stepTranslate: $("#step-translate"),
    stepSynthesize: $("#step-synthesize"),
    stepAlign: $("#step-align"),
    stepMerge: $("#step-merge"),

    // Segments
    segmentsList: $("#segments-list"),
    segmentsCount: $("#segments-count"),
    btnResume: $("#btn-resume"),

    // Result
    resultVideo: $("#result-video"),
    resultVideoSource: $("#result-video-source"),
    btnDownload: $("#btn-download"),
    btnDownloadSrt: $("#btn-download-srt"),
    btnNewJob: $("#btn-new-job"),
    resultDesc: $("#result-desc"),
    statElapsed: $("#stat-elapsed"),
    statSegments: $("#stat-segments"),
    statSourceLang: $("#stat-source-lang"),
    statTargetLang: $("#stat-target-lang"),

    // Error
    errorText: $("#error-text"),
    btnRetry: $("#btn-retry"),
    btnBackToInput: $("#btn-back-to-input"),

    // Toast
    toastContainer: $("#toast-container"),
  };

  // ─── Status → Pipeline Step Element Mapping ─────────────────────────
  const STATUS_STEP_MAP = {
    downloading: "step-download",
    extracting_audio: "step-extract",
    transcribing: "step-transcribe",
    translating: "step-translate",
    synthesizing: "step-synthesize",
    aligning: "step-align",
    merging: "step-merge",
  };

  // ─── Status display names (Thai) ────────────────────────────────────
  const STATUS_LABELS = {
    pending: "รอดำเนินการ",
    downloading: "กำลังดาวน์โหลด",
    extracting_audio: "กำลังแยกเสียง",
    transcribing: "กำลังถอดเสียง",
    translating: "กำลังแปลภาษา",
    synthesizing: "กำลังสร้างเสียงพากย์",
    aligning: "กำลังปรับความยาวเสียง",
    merging: "กำลังรวมเสียง+วิดีโอ",
    completed: "เสร็จสมบูรณ์!",
    failed: "เกิดข้อผิดพลาด",
    cancelled: "ถูกยกเลิก",
  };

  // Ordered list of pipeline steps for sequential highlighting
  const STEP_ORDER = [
    "downloading",
    "extracting_audio",
    "transcribing",
    "translating",
    "synthesizing",
    "aligning",
    "merging",
  ];

  // ═════════════════════════════════════════════════════════════════════
  //  INITIALIZATION
  // ═════════════════════════════════════════════════════════════════════

  function init() {
    bindTabSwitcher();
    bindUploadZone();
    bindUrlInput();
    bindSettings();
    bindSubmit();
    bindProgressLog();
    bindSegmentsEditor();
    bindResultActions();
    bindErrorActions();
    bindHealthCheck();

    // Initial health check
    checkHealth();

    // Update submit button state
    updateSubmitButton();
  }

  // ═════════════════════════════════════════════════════════════════════
  //  TAB SWITCHER
  // ═════════════════════════════════════════════════════════════════════

  function bindTabSwitcher() {
    if (els.tabUpload) {
      els.tabUpload.addEventListener("click", () => switchTab("upload"));
    }
    if (els.tabUrl) {
      els.tabUrl.addEventListener("click", () => switchTab("url"));
    }
  }

  function switchTab(tab) {
    state.activeTab = tab;

    // Update tab buttons
    $$(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
      btn.setAttribute(
        "aria-selected",
        btn.dataset.tab === tab ? "true" : "false",
      );
    });

    // Update tab content
    if (els.contentUpload) {
      els.contentUpload.classList.toggle("active", tab === "upload");
    }
    if (els.contentUrl) {
      els.contentUrl.classList.toggle("active", tab === "url");
    }

    updateSubmitButton();
  }

  // ═════════════════════════════════════════════════════════════════════
  //  UPLOAD ZONE (Drag & Drop + Click)
  // ═════════════════════════════════════════════════════════════════════

  function bindUploadZone() {
    const zone = els.uploadZone;
    const input = els.fileInput;

    if (!zone || !input) return;

    // Click to open file dialog
    zone.addEventListener("click", () => input.click());

    // File selected via dialog
    input.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        selectFile(e.target.files[0]);
      }
    });

    // Drag & Drop
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.stopPropagation();
      zone.classList.add("drag-over");
    });

    zone.addEventListener("dragleave", (e) => {
      e.preventDefault();
      e.stopPropagation();
      zone.classList.remove("drag-over");
    });

    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      zone.classList.remove("drag-over");

      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        selectFile(files[0]);
      }
    });

    // Clear file button
    if (els.btnClearFile) {
      els.btnClearFile.addEventListener("click", (e) => {
        e.stopPropagation();
        clearFile();
      });
    }
  }

  function selectFile(file) {
    // Validate extension
    const allowedExts = [
      ".mp4",
      ".avi",
      ".mkv",
      ".mov",
      ".webm",
      ".flv",
      ".wmv",
      ".m4v",
    ];
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (!allowedExts.includes(ext)) {
      showToast(`ไม่รองรับไฟล์นามสกุล "${ext}"`, "error");
      return;
    }

    // Validate size (500 MB)
    const maxSize = 500 * 1024 * 1024;
    if (file.size > maxSize) {
      showToast(
        `ไฟล์ใหญ่เกินไป (${formatFileSize(file.size)}). สูงสุด 500 MB`,
        "error",
      );
      return;
    }

    state.selectedFile = file;

    // Show preview
    if (els.filePreview) els.filePreview.classList.remove("hidden");
    if (els.uploadZone) els.uploadZone.classList.add("hidden");
    if (els.fileName) els.fileName.textContent = file.name;
    if (els.fileSize) els.fileSize.textContent = formatFileSize(file.size);

    updateSubmitButton();
  }

  function clearFile() {
    state.selectedFile = null;
    if (els.fileInput) els.fileInput.value = "";
    if (els.filePreview) els.filePreview.classList.add("hidden");
    if (els.uploadZone) els.uploadZone.classList.remove("hidden");
    updateSubmitButton();
  }

  // ═════════════════════════════════════════════════════════════════════
  //  URL INPUT
  // ═════════════════════════════════════════════════════════════════════

  function bindUrlInput() {
    if (els.urlInput) {
      els.urlInput.addEventListener("input", () => {
        const hasValue = els.urlInput.value.trim().length > 0;
        if (els.btnClearUrl) {
          els.btnClearUrl.classList.toggle("hidden", !hasValue);
        }
        updateSubmitButton();
      });

      // Paste handler
      els.urlInput.addEventListener("paste", () => {
        // Small delay to wait for the paste value
        setTimeout(() => {
          const hasValue = els.urlInput.value.trim().length > 0;
          if (els.btnClearUrl) {
            els.btnClearUrl.classList.toggle("hidden", !hasValue);
          }
          updateSubmitButton();
        }, 50);
      });
    }

    if (els.btnClearUrl) {
      els.btnClearUrl.addEventListener("click", () => {
        if (els.urlInput) els.urlInput.value = "";
        els.btnClearUrl.classList.add("hidden");
        updateSubmitButton();
      });
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  SETTINGS
  // ═════════════════════════════════════════════════════════════════════

  function bindSettings() {
    // Volume range slider
    if (els.originalVolume && els.originalVolumeValue) {
      els.originalVolume.addEventListener("input", () => {
        els.originalVolumeValue.textContent = `${els.originalVolume.value}%`;
      });
    }

    // When target language changes, try to auto-select a matching TTS voice
    if (els.targetLang && els.ttsVoice) {
      els.targetLang.addEventListener("change", () => {
        autoSelectVoice(els.targetLang.value);
      });
    }
  }

  function autoSelectVoice(langCode) {
    if (!els.ttsVoice) return;

    const options = els.ttsVoice.options;
    for (let i = 0; i < options.length; i++) {
      const voiceId = options[i].value.toLowerCase();
      if (voiceId.startsWith(langCode.toLowerCase())) {
        els.ttsVoice.selectedIndex = i;
        break;
      }
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  SUBMIT BUTTON STATE
  // ═════════════════════════════════════════════════════════════════════

  function updateSubmitButton() {
    const btn = els.btnStart;
    const hint = els.submitHint;
    if (!btn) return;

    let canSubmit = false;
    let hintText = "";

    if (state.isProcessing) {
      canSubmit = false;
      hintText = "กำลังประมวลผล…";
    } else if (state.activeTab === "upload") {
      if (state.selectedFile) {
        canSubmit = true;
        hintText = `พร้อมพากย์: ${state.selectedFile.name}`;
      } else {
        hintText = "กรุณาเลือกไฟล์วิดีโอก่อน";
      }
    } else if (state.activeTab === "url") {
      const url = els.urlInput ? els.urlInput.value.trim() : "";
      if (url && (url.startsWith("http://") || url.startsWith("https://"))) {
        canSubmit = true;
        hintText = "พร้อมพากย์จาก URL";
      } else if (url) {
        hintText = "URL ต้องขึ้นต้นด้วย http:// หรือ https://";
      } else {
        hintText = "กรุณาวาง URL ของวิดีโอ";
      }
    }

    btn.disabled = !canSubmit;
    if (hint) hint.textContent = hintText;
  }

  // ═════════════════════════════════════════════════════════════════════
  //  FORM SUBMISSION
  // ═════════════════════════════════════════════════════════════════════

  function bindSubmit() {
    if (els.btnStart) {
      els.btnStart.addEventListener("click", handleSubmit);
    }
  }

  async function handleSubmit() {
    if (state.isProcessing) return;

    state.isProcessing = true;
    updateSubmitButton();

    // Build FormData
    const formData = new FormData();

    if (state.activeTab === "upload" && state.selectedFile) {
      formData.append("video_file", state.selectedFile);
    } else if (state.activeTab === "url") {
      const url = els.urlInput ? els.urlInput.value.trim() : "";
      formData.append("video_url", url);
    }

    // Append settings
    formData.append(
      "source_lang",
      els.sourceLang ? els.sourceLang.value : "auto",
    );
    formData.append(
      "target_lang",
      els.targetLang ? els.targetLang.value : "th",
    );
    formData.append(
      "tts_voice",
      els.ttsVoice ? els.ttsVoice.value : "th-TH-PremwadeeNeural",
    );
    formData.append(
      "whisper_model",
      els.whisperModel ? els.whisperModel.value : "base",
    );
    formData.append(
      "keep_original_audio",
      els.keepOriginalAudio ? els.keepOriginalAudio.checked : true,
    );
    formData.append(
      "original_audio_volume",
      els.originalVolume
        ? (parseInt(els.originalVolume.value) / 100).toFixed(2)
        : "0.10",
    );

    try {
      // Show progress panel
      showPanel("progress");
      resetPipelineSteps();
      clearLog();

      addLogEntry("กำลังส่งข้อมูลไปยังเซิร์ฟเวอร์…");

      const response = await fetch(`${API_BASE}/api/jobs`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `Server error: ${response.status}`);
      }

      const job = await response.json();
      state.currentJobId = job.job_id;

      addLogEntry(`สร้างงานสำเร็จ: ${job.job_id}`);
      showToast("เริ่มประมวลผลวิดีโอแล้ว!", "success");

      // Connect WebSocket for real-time updates
      connectWebSocket(job.job_id);
    } catch (error) {
      console.error("Submit failed:", error);
      showError(error.message || "ไม่สามารถส่งข้อมูลได้ กรุณาลองใหม่");
      state.isProcessing = false;
      updateSubmitButton();
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  WEBSOCKET — Real-Time Progress
  // ═════════════════════════════════════════════════════════════════════

  function connectWebSocket(jobId) {
    // Close any existing connection
    if (state.ws) {
      try {
        state.ws.close();
      } catch (e) {
        /* ignore */
      }
    }

    const wsUrl = `${WS_BASE}/ws/${jobId}`;
    addLogEntry(`เชื่อมต่อ WebSocket: ${wsUrl}`);

    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.onopen = () => {
      addLogEntry("WebSocket เชื่อมต่อสำเร็จ");
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        handleProgressUpdate(data);
      } catch (e) {
        console.warn("Failed to parse WS message:", e);
      }
    };

    ws.onclose = (event) => {
      addLogEntry(`WebSocket ปิดการเชื่อมต่อ (code=${event.code})`);

      // If the job is still processing, try to reconnect after a delay
      if (state.isProcessing && state.currentJobId === jobId) {
        addLogEntry("พยายามเชื่อมต่อใหม่ใน 3 วินาที…");
        setTimeout(() => {
          if (state.isProcessing && state.currentJobId === jobId) {
            connectWebSocket(jobId);
          }
        }, 3000);
      }
    };

    ws.onerror = (error) => {
      console.error("WebSocket error:", error);
      addLogEntry("WebSocket error — จะพยายามเชื่อมต่อใหม่");
    };

    // Send a ping periodically to keep the connection alive
    const pingInterval = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: "ping" }));
        } catch (e) {
          /* ignore */
        }
      } else {
        clearInterval(pingInterval);
      }
    }, 15000);

    // Store the interval so we can clear it
    ws._pingInterval = pingInterval;
  }

  function disconnectWebSocket() {
    if (state.ws) {
      if (state.ws._pingInterval) {
        clearInterval(state.ws._pingInterval);
      }
      try {
        state.ws.close();
      } catch (e) {
        /* ignore */
      }
      state.ws = null;
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  PROGRESS UPDATE HANDLER
  // ═════════════════════════════════════════════════════════════════════

  function handleProgressUpdate(data) {
    // Ignore pings/pongs
    if (data.type === "ping" || data.type === "pong") return;

    const {
      status,
      progress,
      current_step,
      current_step_progress,
      message,
      error,
      data: extra,
    } = data;

    // Update progress bar
    if (typeof progress === "number") {
      setProgress(progress);
    }

    // Update step label
    if (current_step) {
      const label = STATUS_LABELS[status] || current_step;
      if (els.progressStep) {
        els.progressStep.textContent = message || label;
      }
    }

    // Update pipeline steps visual
    if (status && STATUS_STEP_MAP[status]) {
      updatePipelineSteps(status);
    }

    // Log the message
    if (message) {
      addLogEntry(message);
    }

    // Handle terminal states
    if (status === "completed") {
      handleCompleted(data);
    } else if (status === "failed") {
      handleFailed(error || message || "เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ");
    } else if (status === "cancelled") {
      handleCancelled();
    }
  }

  function setProgress(percent) {
    const clamped = Math.min(100, Math.max(0, percent));
    if (els.progressBar) {
      els.progressBar.style.width = `${clamped}%`;
    }
    if (els.progressPercent) {
      els.progressPercent.textContent = `${Math.round(clamped)}%`;
    }
  }

  function updatePipelineSteps(currentStatus) {
    const currentIdx = STEP_ORDER.indexOf(currentStatus);

    STEP_ORDER.forEach((stepStatus, idx) => {
      const elId = STATUS_STEP_MAP[stepStatus];
      const el = document.getElementById(elId);
      if (!el) return;

      const statusLabel = el.querySelector(".pipeline-step__status");

      // Remove all state classes
      el.classList.remove("active", "completed", "failed");

      if (idx < currentIdx) {
        // Completed steps
        el.classList.add("completed");
        if (statusLabel) statusLabel.textContent = "✓ เสร็จแล้ว";
      } else if (idx === currentIdx) {
        // Current active step
        el.classList.add("active");
        if (statusLabel)
          statusLabel.textContent =
            STATUS_LABELS[stepStatus] || "กำลังดำเนินการ…";
      } else {
        // Future steps — keep default
        if (statusLabel) statusLabel.textContent = "รอดำเนินการ";
      }
    });
  }

  function resetPipelineSteps() {
    STEP_ORDER.forEach((stepStatus) => {
      const elId = STATUS_STEP_MAP[stepStatus];
      const el = document.getElementById(elId);
      if (!el) return;

      el.classList.remove("active", "completed", "failed");
      const statusLabel = el.querySelector(".pipeline-step__status");
      if (statusLabel) statusLabel.textContent = "รอดำเนินการ";
    });

    setProgress(0);
    if (els.progressStep) els.progressStep.textContent = "เริ่มต้น…";
  }

  // ═════════════════════════════════════════════════════════════════════
  //  TERMINAL STATE HANDLERS
  // ═════════════════════════════════════════════════════════════════════

  function handleCompleted(data) {
    state.isProcessing = false;
    disconnectWebSocket();

    // Mark all steps as completed
    STEP_ORDER.forEach((stepStatus) => {
      const elId = STATUS_STEP_MAP[stepStatus];
      const el = document.getElementById(elId);
      if (el) {
        el.classList.remove("active", "failed");
        el.classList.add("completed");
        const statusLabel = el.querySelector(".pipeline-step__status");
        if (statusLabel) statusLabel.textContent = "✓ เสร็จแล้ว";
      }
    });

    setProgress(100);
    if (els.progressStep) els.progressStep.textContent = "เสร็จสมบูรณ์!";

    showToast("🎉 พากย์วิดีโอเสร็จเรียบร้อยแล้ว!", "success");

    // Fetch the final job details to get video URL and segments
    fetchJobDetails(state.currentJobId).then((job) => {
      if (job) {
        showResult(job);
      }
    });
  }

  function handleFailed(errorMessage) {
    state.isProcessing = false;
    disconnectWebSocket();
    updateSubmitButton();

    // Mark current step as failed
    STEP_ORDER.forEach((stepStatus) => {
      const elId = STATUS_STEP_MAP[stepStatus];
      const el = document.getElementById(elId);
      if (el && el.classList.contains("active")) {
        el.classList.remove("active");
        el.classList.add("failed");
        const statusLabel = el.querySelector(".pipeline-step__status");
        if (statusLabel) statusLabel.textContent = "✗ ล้มเหลว";
      }
    });

    showError(errorMessage);
    showToast(
      "เกิดข้อผิดพลาด: " + (errorMessage || "").substring(0, 100),
      "error",
    );
  }

  function handleCancelled() {
    state.isProcessing = false;
    disconnectWebSocket();
    updateSubmitButton();
    showToast("งานถูกยกเลิก", "info");
    showPanel("input");
  }

  // ═════════════════════════════════════════════════════════════════════
  //  FETCH JOB DETAILS
  // ═════════════════════════════════════════════════════════════════════

  async function fetchJobDetails(jobId) {
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${jobId}`);
      if (!response.ok) return null;
      return await response.json();
    } catch (e) {
      console.error("Failed to fetch job details:", e);
      return null;
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  RESULT DISPLAY
  // ═════════════════════════════════════════════════════════════════════

  function showResult(job) {
    // Set video source
    const videoUrl = job.output_video_url || "";
    if (els.resultVideoSource && videoUrl) {
      els.resultVideoSource.src = videoUrl;
      if (els.resultVideo) {
        els.resultVideo.load();
      }
    }

    // Set download link
    if (els.btnDownload) {
      els.btnDownload.href = `${API_BASE}/api/download/${job.job_id}`;
    }

    // Stats
    if (els.statElapsed && job.elapsed_seconds) {
      els.statElapsed.textContent = formatDuration(job.elapsed_seconds);
    }

    const segCount =
      job.translation && job.translation.segments
        ? job.translation.segments.length
        : job.transcription && job.transcription.segments
          ? job.transcription.segments.length
          : 0;

    if (els.statSegments) {
      els.statSegments.textContent = `${segCount} เซกเมนต์`;
    }

    if (els.statSourceLang && job.transcription) {
      els.statSourceLang.textContent =
        job.transcription.language || job.source_lang || "-";
    }

    if (els.statTargetLang) {
      els.statTargetLang.textContent = job.target_lang || "-";
    }

    // Populate segments editor
    if (job.translation && job.translation.segments) {
      populateSegments(job.translation.segments);
    } else if (job.transcription && job.transcription.segments) {
      populateSegments(job.transcription.segments);
    }

    // Show result panel (keep progress visible so user can review)
    showPanel("result");
  }

  // ═════════════════════════════════════════════════════════════════════
  //  SEGMENTS EDITOR
  // ═════════════════════════════════════════════════════════════════════

  function bindSegmentsEditor() {
    if (els.btnResume) {
      els.btnResume.addEventListener("click", handleResume);
    }
  }

  function populateSegments(segments) {
    state.segments = segments;

    if (!els.segmentsList) return;

    els.segmentsList.innerHTML = "";

    if (els.segmentsCount) {
      els.segmentsCount.textContent = `${segments.length} เซกเมนต์`;
    }

    segments.forEach((seg) => {
      const item = document.createElement("div");
      item.className = "segment-item";
      item.dataset.segmentId = seg.id;

      const timeStr =
        formatTimestamp(seg.start) + "\n" + formatTimestamp(seg.end);

      item.innerHTML = `
                <div class="segment-time">${formatTimestamp(seg.start)}<br>${formatTimestamp(seg.end)}</div>
                <div class="segment-original">${escapeHtml(seg.text)}</div>
                <textarea class="segment-translated" data-id="${seg.id}" rows="2">${escapeHtml(seg.translated_text || seg.text)}</textarea>
            `;

      els.segmentsList.appendChild(item);
    });

    // Enable resume button
    if (els.btnResume) {
      els.btnResume.disabled = false;
    }

    // Show segments panel
    if (els.segmentsPanel) {
      els.segmentsPanel.classList.remove("hidden");
    }
  }

  async function handleResume() {
    if (!state.currentJobId) {
      showToast("ไม่พบงานที่จะ resume", "error");
      return;
    }

    // Collect edited segments
    const textareas = els.segmentsList
      ? els.segmentsList.querySelectorAll(".segment-translated")
      : [];
    const edits = [];

    textareas.forEach((ta) => {
      const id = parseInt(ta.dataset.id, 10);
      const translatedText = ta.value.trim();
      if (!isNaN(id) && translatedText) {
        edits.push({ id, translated_text: translatedText });
      }
    });

    if (edits.length === 0) {
      showToast("ไม่มีเซกเมนต์ที่จะอัปเดต", "info");
      return;
    }

    try {
      // 1. Send edits to server
      addLogEntry(`กำลังอัปเดตคำแปล ${edits.length} เซกเมนต์…`);

      const editResponse = await fetch(
        `${API_BASE}/api/jobs/${state.currentJobId}/segments`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(edits),
        },
      );

      if (!editResponse.ok) {
        const err = await editResponse.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to update segments");
      }

      // 2. Resume the pipeline
      state.isProcessing = true;
      updateSubmitButton();
      showPanel("progress");
      resetPipelineSteps();

      // Mark steps 1-4 as already completed
      [
        "downloading",
        "extracting_audio",
        "transcribing",
        "translating",
      ].forEach((s) => {
        const elId = STATUS_STEP_MAP[s];
        const el = document.getElementById(elId);
        if (el) {
          el.classList.add("completed");
          const lbl = el.querySelector(".pipeline-step__status");
          if (lbl) lbl.textContent = "✓ เสร็จแล้ว";
        }
      });

      addLogEntry("กำลัง resume pipeline (TTS → Align → Merge)…");

      const resumeResponse = await fetch(
        `${API_BASE}/api/jobs/${state.currentJobId}/resume`,
        {
          method: "POST",
        },
      );

      if (!resumeResponse.ok) {
        const err = await resumeResponse.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to resume pipeline");
      }

      showToast("เริ่มสร้างเสียงพากย์ใหม่แล้ว!", "success");

      // Reconnect WebSocket
      connectWebSocket(state.currentJobId);
    } catch (error) {
      console.error("Resume failed:", error);
      showError(error.message || "ไม่สามารถ resume ได้");
      state.isProcessing = false;
      updateSubmitButton();
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  PANEL MANAGEMENT
  // ═════════════════════════════════════════════════════════════════════

  function showPanel(panelName) {
    // Hide all major panels first
    const allPanels = [els.progressPanel, els.resultPanel, els.errorPanel];

    allPanels.forEach((panel) => {
      if (panel) panel.classList.add("hidden");
    });

    // For input/settings panels, we keep them visible but potentially dimmed
    if (panelName === "progress") {
      if (els.inputPanel) els.inputPanel.style.opacity = "0.5";
      if (els.inputPanel) els.inputPanel.style.pointerEvents = "none";
      if (els.settingsPanel) els.settingsPanel.style.opacity = "0.5";
      if (els.settingsPanel) els.settingsPanel.style.pointerEvents = "none";
      if (els.progressPanel) els.progressPanel.classList.remove("hidden");
    } else if (panelName === "result") {
      if (els.inputPanel) els.inputPanel.style.opacity = "0.5";
      if (els.inputPanel) els.inputPanel.style.pointerEvents = "none";
      if (els.settingsPanel) els.settingsPanel.style.opacity = "0.5";
      if (els.settingsPanel) els.settingsPanel.style.pointerEvents = "none";
      if (els.progressPanel) els.progressPanel.classList.remove("hidden");
      if (els.resultPanel) els.resultPanel.classList.remove("hidden");
    } else if (panelName === "error") {
      if (els.progressPanel) els.progressPanel.classList.remove("hidden");
      if (els.errorPanel) els.errorPanel.classList.remove("hidden");
    } else if (panelName === "input") {
      if (els.inputPanel) els.inputPanel.style.opacity = "1";
      if (els.inputPanel) els.inputPanel.style.pointerEvents = "auto";
      if (els.settingsPanel) els.settingsPanel.style.opacity = "1";
      if (els.settingsPanel) els.settingsPanel.style.pointerEvents = "auto";
      if (els.segmentsPanel) els.segmentsPanel.classList.add("hidden");
    }

    // Scroll to the relevant panel
    const scrollTarget = {
      progress: els.progressPanel,
      result: els.resultPanel,
      error: els.errorPanel,
      input: els.inputPanel,
    }[panelName];

    if (scrollTarget) {
      setTimeout(() => {
        scrollTarget.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 100);
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  ERROR DISPLAY
  // ═════════════════════════════════════════════════════════════════════

  function showError(message) {
    if (els.errorText) {
      els.errorText.textContent = message || "เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ";
    }
    showPanel("error");
  }

  function bindErrorActions() {
    if (els.btnRetry) {
      els.btnRetry.addEventListener("click", () => {
        state.isProcessing = false;
        updateSubmitButton();
        showPanel("input");
        // Re-try the same submission
        handleSubmit();
      });
    }

    if (els.btnBackToInput) {
      els.btnBackToInput.addEventListener("click", () => {
        state.isProcessing = false;
        state.currentJobId = null;
        updateSubmitButton();
        showPanel("input");
      });
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  RESULT ACTIONS
  // ═════════════════════════════════════════════════════════════════════

  function bindResultActions() {
    if (els.btnNewJob) {
      els.btnNewJob.addEventListener("click", () => {
        // Reset everything
        state.isProcessing = false;
        state.currentJobId = null;
        state.selectedFile = null;
        state.segments = [];
        state.logMessages = [];

        clearFile();
        if (els.urlInput) els.urlInput.value = "";
        if (els.btnClearUrl) els.btnClearUrl.classList.add("hidden");

        resetPipelineSteps();
        clearLog();
        updateSubmitButton();
        showPanel("input");

        // Scroll to top
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    }

    if (els.btnDownloadSrt) {
      els.btnDownloadSrt.addEventListener("click", async () => {
        if (!state.currentJobId) return;

        try {
          const response = await fetch(
            `${API_BASE}/api/jobs/${state.currentJobId}/subtitles?format=srt`,
          );
          if (!response.ok) throw new Error("Failed to fetch subtitles");

          const data = await response.json();
          if (data.content) {
            downloadTextFile(data.filename || "subtitles.srt", data.content);
            showToast("ดาวน์โหลดซับไตเติลสำเร็จ", "success");
          }
        } catch (e) {
          console.error("SRT download failed:", e);
          showToast("ไม่สามารถดาวน์โหลดซับไตเติลได้", "error");
        }
      });
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  PROGRESS LOG
  // ═════════════════════════════════════════════════════════════════════

  function bindProgressLog() {
    if (els.btnToggleLog) {
      els.btnToggleLog.addEventListener("click", () => {
        state.logVisible = !state.logVisible;
        if (els.progressLog) {
          els.progressLog.classList.toggle("hidden", !state.logVisible);
        }
        els.btnToggleLog.textContent = state.logVisible
          ? "ซ่อน Log"
          : "แสดง Log";
      });
    }
  }

  function addLogEntry(message) {
    const now = new Date();
    const timeStr = now.toLocaleTimeString("th-TH", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });

    state.logMessages.push({ time: timeStr, message });

    if (els.progressLog) {
      const entry = document.createElement("div");
      entry.className = "log-entry";
      entry.innerHTML = `<span class="log-time">${timeStr}</span>${escapeHtml(message)}`;
      els.progressLog.appendChild(entry);

      // Auto-scroll to bottom
      els.progressLog.scrollTop = els.progressLog.scrollHeight;
    }
  }

  function clearLog() {
    state.logMessages = [];
    if (els.progressLog) {
      els.progressLog.innerHTML = "";
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  HEALTH CHECK
  // ═════════════════════════════════════════════════════════════════════

  function bindHealthCheck() {
    if (els.btnHealth) {
      els.btnHealth.addEventListener("click", checkHealth);
    }
  }

  async function checkHealth() {
    try {
      const response = await fetch(`${API_BASE}/health`);
      if (!response.ok) throw new Error("Health check failed");

      const data = await response.json();

      // Update health dot
      if (els.healthDot) {
        els.healthDot.classList.remove("online", "offline");
        els.healthDot.classList.add(
          data.status === "ok" ? "online" : "offline",
        );
      }

      // Check tools
      const tools = data.tools || {};
      const missingTools = Object.entries(tools)
        .filter(([name, available]) => !available)
        .map(([name]) => name);

      if (missingTools.length > 0) {
        showToast(`⚠️ เครื่องมือที่ขาด: ${missingTools.join(", ")}`, "error");
      }
    } catch (e) {
      console.error("Health check failed:", e);
      if (els.healthDot) {
        els.healthDot.classList.remove("online");
        els.healthDot.classList.add("offline");
      }
    }
  }

  // ═════════════════════════════════════════════════════════════════════
  //  TOAST NOTIFICATIONS
  // ═════════════════════════════════════════════════════════════════════

  function showToast(message, type = "info", duration = 5000) {
    if (!els.toastContainer) return;

    const icons = {
      success: "✅",
      error: "❌",
      info: "ℹ️",
      warning: "⚠️",
    };

    const toast = document.createElement("div");
    toast.className = `toast toast--${type}`;
    toast.innerHTML = `
            <span class="toast__icon">${icons[type] || icons.info}</span>
            <span class="toast__message">${escapeHtml(message)}</span>
            <button class="toast__close" title="ปิด">&times;</button>
        `;

    // Close button
    const closeBtn = toast.querySelector(".toast__close");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => removeToast(toast));
    }

    els.toastContainer.appendChild(toast);

    // Auto-remove after duration
    if (duration > 0) {
      setTimeout(() => removeToast(toast), duration);
    }
  }

  function removeToast(toast) {
    if (!toast || !toast.parentNode) return;

    toast.classList.add("fade-out");
    setTimeout(() => {
      if (toast.parentNode) {
        toast.parentNode.removeChild(toast);
      }
    }, 300);
  }

  // ═════════════════════════════════════════════════════════════════════
  //  UTILITY FUNCTIONS
  // ═════════════════════════════════════════════════════════════════════

  function formatFileSize(bytes) {
    if (bytes === 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    const size = (bytes / Math.pow(1024, i)).toFixed(i > 1 ? 2 : 0);
    return `${size} ${units[i]}`;
  }

  function formatDuration(seconds) {
    if (!seconds || seconds < 0) return "-";

    const totalSecs = Math.round(seconds);
    const mins = Math.floor(totalSecs / 60);
    const secs = totalSecs % 60;

    if (mins > 0) {
      return `${mins} นาที ${secs} วินาที`;
    }
    return `${secs} วินาที`;
  }

  function formatTimestamp(seconds) {
    if (seconds == null || seconds < 0) return "00:00";

    const totalSecs = Math.floor(seconds);
    const mins = Math.floor(totalSecs / 60);
    const secs = totalSecs % 60;
    const ms = Math.round((seconds - totalSecs) * 10);

    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${ms}`;
  }

  function escapeHtml(str) {
    if (!str) return "";
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function downloadTextFile(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  // ═════════════════════════════════════════════════════════════════════
  //  STARTUP
  // ═════════════════════════════════════════════════════════════════════

  // Wait for DOM to be ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
