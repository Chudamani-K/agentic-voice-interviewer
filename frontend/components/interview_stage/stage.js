/*
 * Interview stage behaviour.
 *
 * 1. Streamlit protocol (no React, no build step): we post the same messages the official
 *    component library posts: componentReady, setFrameHeight, setComponentValue,
 *    and receive "streamlit:render" with the Python arguments.
 * 2. Interviewer audio: plays the Edge TTS MP3; a Web Audio analyser measures the volume
 *    every animation frame and opens the avatar's mouth accordingly (lip sync).
 *    The <audio> element's play/pause/ended events switch the avatar state.
 * 3. Push-to-talk: click the mic to start MediaRecorder, click again to stop. A live waveform
 *    is drawn from the microphone. The recording is sent to Python as base64.
 * 4. Phases (CSS class on #app) decide what the answer panel shows:
 *    waiting -> speaking -> ready -> recording -> processing -> transcribed -> submitted
 *    plus typing (typed fallback), error and finished.
 */
(function () {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (id) => document.getElementById(id);
  const app = $("app");
  const audio = $("tts");

  function post(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data || {}), "*");
  }
  function sendEvent(event) {
    event.event_id = (crypto.randomUUID && crypto.randomUUID()) || String(Date.now()) + Math.random();
    post("streamlit:setComponentValue", { value: event, dataType: "json" });
    return event.event_id;
  }
  function fmt(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
  }

  // ------------------------------------------------------------------ state
  let started = false;             // user clicked "Start interview"
  let questionId = null;
  let phase = "waiting";
  let avatarState = "idle";
  let pendingEventId = null;       // audio event waiting for a transcription result
  let handledAnswerEventId = null;
  let whisperModel = "base";
  let finished = false;
  let interviewStart = null;

  function setPhase(newPhase) {
    // "from-*" remembers which answer box to keep visible while an answer is being submitted
    const keep = newPhase === "submitted" ? (phase === "typing" ? " from-typing" : " from-transcript") : "";
    app.className = app.className.replace(/\b(phase|from)-\S+/g, "").replace(/\s+/g, " ").trim() + " phase-" + newPhase + keep;
    phase = newPhase;
    updateSteps();
    updateStatusText();
    updateButtons();
  }
  function setAvatar(state) {
    avatarState = state;
    app.className = app.className.replace(/\bav-\S+/g, "").trim() + " av-" + state;
    $("stateText").textContent = { idle: "Ready", speaking: "Speaking", listening: "Listening", thinking: "Thinking" }[state];
  }

  function updateSteps() {
    const order = ["recording", "processing", "transcribed"];
    const current = order.indexOf(phase);
    document.querySelectorAll(".step").forEach((el) => {
      const index = order.indexOf(el.dataset.step);
      el.classList.toggle("active", index === current);
      el.classList.toggle("done", current > index || (phase === "submitted" && index <= 2));
    });
  }

  function updateStatusText() {
    const texts = {
      waiting: "Click “Start interview” to begin",
      speaking: "Ava is asking the question…",
      ready: "Your turn. Press the microphone to answer",
      recording: "Recording… press again to stop",
      processing: "Processing your answer with Whisper (" + whisperModel + ")…",
      transcribed: "Check the transcript, then submit",
      typing: "Typing your answer",
      error: "Something went wrong. Try again or type your answer",
      submitted: "Answer submitted. Preparing the next question…",
      finished: "Interview complete",
    };
    $("statusText").textContent = texts[phase] || "";
  }

  function updateButtons() {
    const micBusy = phase === "processing" || phase === "submitted" || phase === "waiting" || finished;
    $("micBtn").disabled = micBusy;
    $("micBtn").setAttribute("aria-label", phase === "recording" ? "Stop recording" : "Start recording");
    $("typeBtn").disabled = micBusy || phase === "recording";
    $("typeBtn").textContent = phase === "typing" ? "🎤 Speak" : "⌨ Type";
    $("replayBtn").disabled = !audio.src || phase === "recording" || !started;
    // Re-record and Submit stay visible at all times; they are enabled only when they can act.
    $("rerecordBtn").disabled = !(phase === "transcribed" || phase === "error");
    $("submitBtn").disabled = !(phase === "transcribed" || phase === "typing");
  }

  // ------------------------------------------------------------------ frame height
  // Fill the visible browser window so the whole interview fits on one screen.
  function fitHeight() {
    // Exactly the browser window height (the Streamlit page around the iframe has no padding).
    let height = 720;
    try { height = Math.max(320, window.parent.innerHeight); } catch (e) { /* cross-origin: keep default */ }
    document.documentElement.style.height = height + "px";
    app.style.height = height + "px";
    post("streamlit:setFrameHeight", { height: height });
  }
  try { window.parent.addEventListener("resize", fitHeight); } catch (e) { /* ignore */ }
  // Some resizes (zoom, device emulation, moving between monitors) do not reach the iframe
  // as a resize event, so also check the window height once a second.
  let lastParentHeight = 0;
  setInterval(() => {
    let current = 0;
    try { current = window.parent.innerHeight; } catch (e) { return; }
    if (current !== lastParentHeight) { lastParentHeight = current; fitHeight(); }
  }, 1000);

  // ------------------------------------------------------------------ audio + lip sync
  let audioCtx = null;
  let ttsAnalyser = null;
  let lipFrame = null;
  const mouthOpen = $("mouthOpen");
  const tongue = $("tongue");
  const lowerLip = $("lowerLip");

  function ensureAudioContext() {
    if (audioCtx) return audioCtx;
    try {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioCtx.createMediaElementSource(audio);
      ttsAnalyser = audioCtx.createAnalyser();
      ttsAnalyser.fftSize = 1024;
      source.connect(ttsAnalyser);
      ttsAnalyser.connect(audioCtx.destination);
    } catch (e) {
      audioCtx = null;
      app.classList.add("talk-fallback"); // CSS mouth animation instead of real lip sync
    }
    return audioCtx;
  }

  function setMouth(openness) { // 0 = closed smile, 1 = wide open
    const ry = 1.5 + openness * 13;
    mouthOpen.setAttribute("ry", ry.toFixed(1));
    tongue.setAttribute("ry", Math.max(0, openness * 5 - 1).toFixed(1));
    lowerLip.setAttribute("d", "M182 " + (259 + openness * 10).toFixed(1) + " Q200 " + (272 + openness * 12).toFixed(1) + " 218 " + (259 + openness * 10).toFixed(1));
  }

  function lipSyncLoop() {
    if (!ttsAnalyser) return;
    if (lipFrame) cancelAnimationFrame(lipFrame); // never run two loops at once
    const data = new Uint8Array(ttsAnalyser.fftSize);
    let smooth = 0;
    const tick = () => {
      ttsAnalyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) { const v = (data[i] - 128) / 128; sum += v * v; }
      const rms = Math.sqrt(sum / data.length);
      const target = Math.min(1, Math.max(0, (rms - 0.015) * 7));
      smooth = smooth * 0.55 + target * 0.45;   // smoothing so the mouth does not jitter
      setMouth(smooth);
      lipFrame = requestAnimationFrame(tick);
    };
    tick();
  }
  function stopLipSync() {
    if (lipFrame) cancelAnimationFrame(lipFrame);
    lipFrame = null;
    setMouth(0);
  }

  // The audio element's own events are the single source of truth for "speaking".
  audio.addEventListener("play", () => {
    setAvatar("speaking");
    if (phase === "ready" || phase === "waiting") setPhase("speaking");
    lipSyncLoop();
  });
  function onAudioStopped() {
    stopLipSync();
    if (avatarState === "speaking") setAvatar("idle");
    if (phase === "speaking") setPhase(finished ? "finished" : "ready");
  }
  audio.addEventListener("pause", onAudioStopped);
  audio.addEventListener("ended", onAudioStopped);
  audio.addEventListener("error", onAudioStopped);

  function playQuestion() {
    if (!audio.src) { setPhase(finished ? "finished" : "ready"); return; }
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
    audio.currentTime = 0;
    audio.play().catch(() => {
      // Autoplay refused (should not happen after "Start interview"): offer the replay link.
      setPhase(finished ? "finished" : "ready");
      $("statusText").textContent = "Click “Replay question” to hear the question";
    });
  }

  // ------------------------------------------------------------------ recording
  let recorder = null;
  let micStream = null;
  let chunks = [];
  let recStarted = 0;
  let recTimerId = null;
  let waveFrame = null;
  const MAX_RECORDING_SECONDS = 180;

  async function startRecording() {
    if (!audio.paused) audio.pause();
    hideError();
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      showError("Microphone not available (" + (e.name || "error") + "). Allow microphone access in the browser, or type your answer.");
      setPhase("typing");
      return;
    }
    const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"].find(
      (type) => window.MediaRecorder && MediaRecorder.isTypeSupported(type)) || "";
    try {
      recorder = new MediaRecorder(micStream, mime ? { mimeType: mime } : undefined);
    } catch (e) {
      stopStream();
      showError("Recording is not supported in this browser. Please type your answer.");
      setPhase("typing");
      return;
    }
    chunks = [];
    recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    recorder.onstop = onRecordingStopped;
    recorder.start(250);
    recStarted = performance.now();
    recTimerId = setInterval(() => {
      const elapsed = (performance.now() - recStarted) / 1000;
      $("recTimer").textContent = fmt(elapsed);
      if (elapsed >= MAX_RECORDING_SECONDS) stopRecording();
    }, 200);
    drawWaveform(micStream);
    setAvatar("listening");
    setPhase("recording");
  }

  function stopRecording() {
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }
  function stopStream() {
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }

  function onRecordingStopped() {
    clearInterval(recTimerId);
    cancelAnimationFrame(waveFrame);
    clearWave();
    stopStream();
    const seconds = (performance.now() - recStarted) / 1000;
    const blob = new Blob(chunks, { type: (recorder && recorder.mimeType) || "audio/webm" });
    if (seconds < 0.8 || blob.size < 1000) {
      setAvatar("idle");
      setPhase("ready");
      showError("That recording was too short. Press the microphone, speak, then press it again.");
      return;
    }
    setAvatar("thinking");
    $("processingText").textContent = "Transcribing " + fmt(seconds) + " of audio with Whisper (" + whisperModel + ")…";
    setPhase("processing");
    const reader = new FileReader();
    reader.onloadend = () => {
      const base64 = String(reader.result).split(",")[1] || "";
      pendingEventId = sendEvent({ type: "audio", audio_b64: base64, mime: blob.type, seconds: seconds });
    };
    reader.readAsDataURL(blob);
  }

  // live waveform from the microphone (bars mirrored around the centre line)
  const wave = $("wave");
  const waveCtx = wave.getContext("2d");
  function drawWaveform(stream) {
    const ctx = ensureAudioContext();
    if (!ctx) return;
    if (ctx.state === "suspended") ctx.resume();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    ctx.createMediaStreamSource(stream).connect(analyser); // not connected to speakers: no echo
    const data = new Uint8Array(analyser.frequencyBinCount);
    const bars = 32;
    const draw = () => {
      analyser.getByteFrequencyData(data);
      waveCtx.clearRect(0, 0, wave.width, wave.height);
      const barWidth = wave.width / bars;
      for (let i = 0; i < bars; i++) {
        const value = data[Math.floor(i * data.length / bars / 1.6)] / 255;
        const h = Math.max(3, value * wave.height);
        waveCtx.fillStyle = "rgba(244, 63, 94, " + (0.45 + value * 0.55) + ")";
        waveCtx.fillRect(i * barWidth + 1.5, (wave.height - h) / 2, barWidth - 3, h);
      }
      waveFrame = requestAnimationFrame(draw);
    };
    draw();
  }
  function clearWave() {
    waveCtx.clearRect(0, 0, wave.width, wave.height);
    waveCtx.fillStyle = "rgba(152, 161, 200, .35)";
    for (let i = 0; i < 32; i++) waveCtx.fillRect(i * wave.width / 32 + 1.5, wave.height / 2 - 1.5, wave.width / 32 - 3, 3);
  }

  // ------------------------------------------------------------------ errors
  function showError(message) { $("errorBox").textContent = message; $("errorBox").style.display = "block"; }
  function hideError() { $("errorBox").style.display = "none"; }

  // ------------------------------------------------------------------ UI events
  $("startBtn").onclick = () => {
    started = true;
    if (!interviewStart) interviewStart = Date.now();
    ensureAudioContext();                 // created inside a click, so the browser allows audio
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
    setPhase("ready");
    playQuestion();
  };
  $("micBtn").onclick = () => { phase === "recording" ? stopRecording() : startRecording(); };
  $("replayBtn").onclick = () => { if (phase !== "recording") { if (phase === "speaking") setPhase("ready"); playQuestion(); } };
  $("rerecordBtn").onclick = () => { hideError(); startRecording(); };
  $("typeBtn").onclick = () => {
    hideError();
    if (phase === "typing") { setPhase("ready"); return; }
    if (!audio.paused) audio.pause();
    setPhase("typing");
    $("typedAnswer").focus();
  };
  let phaseBeforeSubmit = null;
  $("submitBtn").onclick = () => {
    const typed = phase === "typing";
    const answer = (typed ? $("typedAnswer").value : $("transcript").value).trim();
    if (!answer) { showError("The answer is empty."); return; }
    hideError();
    phaseBeforeSubmit = phase;
    pendingEventId = sendEvent({ type: "submit", answer: answer, source: typed ? "typed" : "voice" });
    setAvatar("thinking");
    setPhase("submitted");
  };
  $("model").onchange = (e) => {
    whisperModel = e.target.value;
    sendEvent({ type: "model", model: whisperModel });
    updateStatusText();
  };
  setInterval(() => { if (interviewStart) $("timer").textContent = fmt((Date.now() - interviewStart) / 1000); }, 1000);

  // ------------------------------------------------------------------ render from Python
  function renderTags(tags) {
    const box = $("questionTags");
    box.replaceChildren();
    tags.forEach((tag) => {
      const span = document.createElement("span");
      span.className = "tag " + (tag.kind || "");
      span.textContent = tag.text;
      box.appendChild(span);
    });
  }

  function renderFeedback(feedback) {
    const box = $("lastFeedback");
    box.replaceChildren();
    if (!feedback) return;
    const strong = document.createElement("strong");
    strong.textContent = "Last answer: " + feedback.score + "/10. ";
    box.append(strong, document.createTextNode(feedback.text || ""));
  }

  function onRender(args) {
    const header = args.header || {};
    $("title").textContent = header.title || "AI Technical Interview";
    $("progress").textContent = header.progress || "";
    $("questionMeta").textContent = header.question_meta ? "· " + header.question_meta : "";
    renderTags(header.tags || []);
    $("decisionText").textContent = header.decision || "";
    renderFeedback(header.last_feedback);
    if (typeof header.elapsed_seconds === "number") interviewStart = Date.now() - header.elapsed_seconds * 1000;
    whisperModel = args.whisper_model || whisperModel;
    $("model").value = whisperModel;
    finished = Boolean(header.finished);

    // New question: reset the answer area and speak it.
    if (args.question_id !== questionId) {
      questionId = args.question_id;
      $("questionText").textContent = args.question_text || "";
      $("transcript").value = "";
      $("typedAnswer").value = "";
      $("recTimer").textContent = "00:00";
      hideError();
      pendingEventId = null;
      audio.pause();
      if (args.audio_b64) audio.src = "data:audio/mpeg;base64," + args.audio_b64;
      else audio.removeAttribute("src");
      if (started) {
        setAvatar("idle");
        setPhase(finished ? "finished" : "ready");
        playQuestion();
      }
      if (!args.audio_b64 && started) $("statusText").textContent = "Voice unavailable. Please read the question";
    }

    // Result for the recording / answer we sent (transcript, transcription error or submit error).
    const answer = args.answer_state;
    if (answer && answer.event_id && answer.event_id !== handledAnswerEventId && answer.event_id === pendingEventId) {
      handledAnswerEventId = answer.event_id;
      pendingEventId = null;
      setAvatar("idle");
      if (answer.status === "transcribed") {
        $("transcript").value = answer.transcript;
        $("transcriptMeta").textContent = "· " + answer.seconds + " s · Whisper " + answer.model;
        setPhase("transcribed");
      } else if (answer.status === "submit_failed") {
        // The answer could not be submitted (e.g. backend busy): keep it so nothing is lost.
        setPhase(phaseBeforeSubmit || "ready");
        showError(answer.message || "The answer could not be submitted. Please try again.");
      } else {
        showError(answer.message || "Transcription failed.");
        setPhase("error");
      }
    }
    updateButtons();
    fitHeight();
  }

  window.addEventListener("message", (event) => {
    if (event.data && event.data.type === "streamlit:render") onRender(event.data.args || {});
  });

  // ------------------------------------------------------------------ boot
  setAvatar("idle");
  setPhase("waiting");
  clearWave();
  post("streamlit:componentReady", { apiVersion: 1 });
  fitHeight();
})();
