// CyberEye AI dashboard client
(() => {
  const canvas = document.getElementById("view");
  const ctx = canvas.getContext("2d");
  const alertsEl = document.getElementById("alerts");
  const historyBody = document.querySelector("#history tbody");
  const camSelect = document.getElementById("cam-select");
  const fpsEl = document.getElementById("fps");
  const flashEl = document.getElementById("flash");
  const muteEl = document.getElementById("mute");
  const videoStatus = document.getElementById("ws-video-status");
  const alertsStatus = document.getElementById("ws-alerts-status");
  const placeholder = document.getElementById("placeholder");
  const enableSoundBtn = document.getElementById("enable-sound");
  const testSirenBtn = document.getElementById("test-siren");

  const sirens = {
    low: document.getElementById("siren-low"),
    medium: document.getElementById("siren-med"),
    high: document.getElementById("siren-high"),
    critical: document.getElementById("siren-high"),
  };

  // --- Audio unlock (browsers block autoplay until user gesture) ---
  let audioUnlocked = false;
  let audioCtx = null;

  function unlockAudio() {
    if (audioUnlocked) return;
    audioUnlocked = true;
    try {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") audioCtx.resume();
    } catch (e) {}
    // Prime each <audio> element by playing muted + pausing so later plays work.
    Object.values(sirens).forEach((a) => {
      if (!a) return;
      const prev = a.muted;
      a.muted = true;
      a.play().then(() => {
        a.pause();
        a.currentTime = 0;
        a.muted = prev;
      }).catch(() => { a.muted = prev; });
    });
    if (enableSoundBtn) {
      enableSoundBtn.textContent = "🔊 Sound ready";
      enableSoundBtn.disabled = true;
      enableSoundBtn.classList.add("ok");
    }
    console.log("Audio unlocked");
  }

  // Unlock on ANY user interaction.
  ["click", "keydown", "touchstart"].forEach((ev) =>
    window.addEventListener(ev, unlockAudio, { once: false, capture: true })
  );
  if (enableSoundBtn) enableSoundBtn.addEventListener("click", unlockAudio);

  function beepFallback(sev) {
    // Last-resort synth beep via Web Audio API (works whenever audioCtx is alive).
    if (!audioCtx) return;
    try {
      const freq = sev === "critical" ? 1200 : sev === "high" ? 900 : sev === "medium" ? 700 : 500;
      const dur = sev === "critical" ? 0.9 : 0.5;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "square";
      osc.frequency.value = freq;
      gain.gain.value = 0.25;
      osc.connect(gain).connect(audioCtx.destination);
      osc.start();
      // Sweep for drama on critical
      if (sev === "critical") {
        osc.frequency.linearRampToValueAtTime(400, audioCtx.currentTime + dur);
      }
      osc.stop(audioCtx.currentTime + dur);
    } catch (e) {}
  }

  const MAX_ALERTS = 40;
  let videoWs = null;
  let currentCam = null;
  let lastFrameTs = 0;
  let frameTimes = [];

  function setStatus(el, ok, label) {
    el.className = "dot " + (ok ? "ok" : "err");
    el.textContent = label;
  }

  function stopAllSirens() {
    Object.values(sirens).forEach((a) => {
      if (!a) return;
      try { a.pause(); a.currentTime = 0; a.loop = false; } catch (e) {}
    });
  }

  function playSiren(sev) {
    if (muteEl.checked) return;
    // Only one siren at a time.
    stopAllSirens();
    const a = sirens[sev];
    let played = false;
    if (a) {
      try {
        a.currentTime = 0;
        a.volume = 1.0;
        a.loop = sev === "critical";
        const p = a.play();
        if (p && typeof p.then === "function") {
          p.then(() => { played = true; }).catch(() => {
            // autoplay blocked → fall back to Web Audio beep
            beepFallback(sev);
          });
          return;
        }
        played = true;
      } catch (e) {}
    }
    if (!played) beepFallback(sev);
  }

  function flashCritical() {
    flashEl.classList.remove("on");
    // restart animation
    void flashEl.offsetWidth;
    flashEl.classList.add("on");
  }

  function fmtTime(ts) {
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString();
  }

  function addAlert(a) {
    const li = document.createElement("li");
    li.classList.add(a.severity);
    li.innerHTML = `
      <div class="meta">${fmtTime(a.ts)} · ${a.cam_id} · <span class="sev ${a.severity}">${a.severity}</span></div>
      <div class="msg">${escapeHtml(a.message)}</div>
    `;
    alertsEl.prepend(li);
    while (alertsEl.children.length > MAX_ALERTS) alertsEl.lastChild.remove();

    playSiren(a.severity);
    if (a.severity === "critical") flashCritical();

    // also prepend to history table (in-memory; full history comes from API)
    prependHistoryRow({
      id: "—", ts: a.ts, cam_id: a.cam_id, label: a.label,
      severity: a.severity, message: a.message,
    });
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  function prependHistoryRow(r) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${r.id ?? "—"}</td>
      <td>${fmtTime(r.ts)}</td>
      <td>${escapeHtml(r.cam_id)}</td>
      <td>${escapeHtml(r.label)}</td>
      <td><span class="sev ${r.severity}">${r.severity}</span></td>
      <td>${escapeHtml(r.message || "")}</td>
    `;
    historyBody.prepend(tr);
    while (historyBody.children.length > 200) historyBody.lastChild.remove();
  }

  function drawFrame(msg) {
    const img = new Image();
    img.onload = () => {
      if (canvas.width !== msg.width || canvas.height !== msg.height) {
        canvas.width = msg.width;
        canvas.height = msg.height;
      }
      ctx.drawImage(img, 0, 0);
      if (placeholder && !placeholder.classList.contains("hidden")) {
        placeholder.classList.add("hidden");
      }
    };
    img.src = "data:image/jpeg;base64," + msg.jpeg_b64;

    const now = performance.now();
    frameTimes.push(now);
    while (frameTimes.length > 30) frameTimes.shift();
    if (frameTimes.length > 1) {
      const dt = (frameTimes[frameTimes.length - 1] - frameTimes[0]) / 1000;
      const fps = (frameTimes.length - 1) / dt;
      fpsEl.textContent = fps.toFixed(1) + " fps";
    }
    lastFrameTs = msg.ts;
  }

  function openVideoWs(camId) {
    if (videoWs) { try { videoWs.close(); } catch (_) {} }
    if (placeholder) placeholder.classList.remove("hidden");
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/video/${encodeURIComponent(camId)}`;
    const ws = new WebSocket(url);
    videoWs = ws;
    setStatus(videoStatus, false, "video: connecting");
    ws.onopen = () => setStatus(videoStatus, true, "video: live");
    ws.onclose = () => {
      setStatus(videoStatus, false, "video: closed");
      setTimeout(() => { if (currentCam === camId) openVideoWs(camId); }, 1500);
    };
    ws.onerror = () => setStatus(videoStatus, false, "video: error");
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "frame") drawFrame(msg);
      } catch (e) {}
    };
  }

  function openAlertsWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/alerts`);
    setStatus(alertsStatus, false, "alerts: connecting");
    ws.onopen = () => setStatus(alertsStatus, true, "alerts: live");
    ws.onclose = () => {
      setStatus(alertsStatus, false, "alerts: closed");
      setTimeout(openAlertsWs, 1500);
    };
    ws.onerror = () => setStatus(alertsStatus, false, "alerts: error");
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "alert") addAlert(msg);
      } catch (e) {}
    };
  }

  async function init() {
    try {
      const cams = await fetch("/api/cameras").then((r) => r.json());
      camSelect.innerHTML = "";
      for (const c of cams) {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = `${c.name} (${c.id})`;
        camSelect.appendChild(opt);
      }
      if (cams.length) {
        currentCam = cams[0].id;
        camSelect.value = currentCam;
        openVideoWs(currentCam);
      }
      camSelect.addEventListener("change", () => {
        currentCam = camSelect.value;
        frameTimes = [];
        openVideoWs(currentCam);
      });
    } catch (e) {
      console.error("cameras fetch failed", e);
    }

    try {
      const rows = await fetch("/api/incidents?limit=100").then((r) => r.json());
      rows.reverse().forEach(prependHistoryRow);
    } catch (e) {}

    openAlertsWs();

    if (testSirenBtn) {
      testSirenBtn.addEventListener("click", () => {
        unlockAudio();
        playSiren("critical");
        flashCritical();
      });
    }
  }

  init();
})();
