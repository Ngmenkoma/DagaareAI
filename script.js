"use strict";

const API_BASE = "http://localhost:8000";

const $ = (id) => document.getElementById(id);

const inputText = $("inputText");
const outputText = $("outputText");
const statusEl = $("status");
const listenInBtn = $("listenInBtn");
const listenOutBtn = $("listenOutBtn");

let direction = "en_to_dga"; // or "dga_to_en"
let lastSource = "";
let currentAudio = null;
let debounceTimer = null;
let requestCounter = 0;

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
}

async function postJSON(path, body) {
  const res = await fetch(API_BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = "Request failed (" + res.status + ")";
    try {
      const data = await res.json();
      if (data.detail) detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch (e) { /* ignore */ }
    throw new Error(detail);
  }
  return res.json();
}

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => showTab(btn.dataset.tab));
});

function showTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  $("tab-" + name).classList.add("active");
  document.querySelector('.tab-btn[data-tab="' + name + '"]').classList.add("active");
}

/* ---------------- direction / labels ---------------- */
function applyDirection() {
  const toDagaare = direction === "en_to_dga";
  const src = toDagaare ? "English" : "Dagaare";
  const tgt = toDagaare ? "Dagaare" : "English";

  $("srcLabel").textContent = src;
  $("tgtLabel").textContent = tgt;
  $("srcSub").textContent = toDagaare ? "" : "Central";
  $("tgtSub").textContent = toDagaare ? "Central" : "";
  $("inLabel").textContent = src;
  $("outLabel").textContent = tgt;
  inputText.placeholder = "Type " + (toDagaare ? "an English" : "a Dagaare") + " word";
  inputText.lang = toDagaare ? "en" : "dga";
  outputText.lang = toDagaare ? "dga" : "en";
}

$("swapBtn").addEventListener("click", () => {
  const previousOutput = outputText.value;
  direction = direction === "en_to_dga" ? "dga_to_en" : "en_to_dga";
  inputText.value = previousOutput;
  outputText.value = "";
  lastSource = "";
  applyDirection();
  setStatus("");
  inputText.focus();
  if (inputText.value.trim()) translate();
});

/* ---------------- Dagaare keyboard ---------------- */
$("keyboard").addEventListener("mousedown", (e) => e.preventDefault()); // keep cursor in textarea
$("keyboard").addEventListener("click", (e) => {
  const key = e.target.closest(".key");
  if (!key) return;
  const ch = key.dataset.char;
  const start = inputText.selectionStart;
  const end = inputText.selectionEnd;
  inputText.value = inputText.value.slice(0, start) + ch + inputText.value.slice(end);
  const pos = start + ch.length;
  inputText.focus();
  inputText.setSelectionRange(pos, pos);
  scheduleTranslate();
});

/* ---------------- translate (auto, after you stop typing) ---------------- */
function scheduleTranslate() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(translate, 600);
}
inputText.addEventListener("input", scheduleTranslate);

async function translate() {
  const text = inputText.value.trim();
  if (!text) {
    outputText.value = "";
    lastSource = "";
    setStatus("");
    return;
  }
  const myRequest = ++requestCounter;
  setStatus("Translating...");
  try {
    const data = await postJSON("/translate", { text, direction });
    if (myRequest !== requestCounter) return; // a newer request replaced this one
    outputText.value = data.translation;
    lastSource = text;
    setStatus(data.fine_tuned ? "" : "Using the base model. Run train.py to fine-tune it for Dagaare.");
  } catch (err) {
    if (myRequest !== requestCounter) return;
    setStatus("Translation failed: " + err.message, true);
  }
}

/* ---------------- clear / copy / expand / share ---------------- */
$("clearBtn").addEventListener("click", () => {
  clearTimeout(debounceTimer);
  requestCounter++;
  inputText.value = "";
  outputText.value = "";
  lastSource = "";
  setStatus("");
  inputText.focus();
});

$("copyBtn").addEventListener("click", async () => {
  const text = outputText.value;
  if (!text) { setStatus("Nothing to copy yet.", true); return; }
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    outputText.select();
    document.execCommand("copy");
  }
  setStatus("Copied to clipboard.");
});

$("expandBtn").addEventListener("click", () => {
  if (!outputText.value) { setStatus("Nothing to show yet.", true); return; }
  $("fullText").textContent = outputText.value;
  $("fullText").lang = outputText.lang;
  $("fullModal").showModal();
});
$("fullClose").addEventListener("click", () => $("fullModal").close());

$("shareBtn").addEventListener("click", async () => {
  const text = outputText.value;
  if (!text) { setStatus("Nothing to share yet.", true); return; }
  if (navigator.share) {
    try { await navigator.share({ text }); } catch (e) { /* cancelled */ }
  } else {
    try { await navigator.clipboard.writeText(text); } catch (e) { /* ignore */ }
    setStatus("Sharing is not available here, so the text was copied instead.");
  }
});

/* ---------------- listen ---------------- */
async function speak(text, isDagaare, button) {
  text = text.trim();
  if (!text) { setStatus("Type something first, then press the speaker.", true); return; }

  if (currentAudio) { currentAudio.pause(); currentAudio = null; }
  window.speechSynthesis.cancel();

  if (isDagaare) {
    button.disabled = true;
    setStatus("Generating Dagaare audio...");
    try {
      const data = await postJSON("/speak-dagaare", { text });
      currentAudio = new Audio("data:audio/wav;base64," + data.audio_base64);
      await currentAudio.play();
      setStatus("");
    } catch (err) {
      setStatus("Audio failed: " + err.message, true);
    } finally {
      button.disabled = false;
    }
  } else {
    if (!("speechSynthesis" in window)) {
      setStatus("Your browser does not support speech synthesis.", true);
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US";
    window.speechSynthesis.speak(utterance);
    setStatus("");
  }
}

// Input speaker reads the source text; output speaker reads the translation.
listenInBtn.addEventListener("click", () => speak(inputText.value, direction === "dga_to_en", listenInBtn));
listenOutBtn.addEventListener("click", () => speak(outputText.value, direction === "en_to_dga", listenOutBtn));

/* ---------------- suggest a better translation ---------------- */
const modal = $("suggestModal");

$("suggestBtn").addEventListener("click", () => {
  if (!outputText.value.trim() || !lastSource) {
    setStatus("Translate something first, then suggest a better version.", true);
    return;
  }
  $("modalSource").value = lastSource;
  $("modalCurrent").value = outputText.value;
  $("modalSuggestion").value = "";
  modal.showModal();
  $("modalSuggestion").focus();
});

$("modalCancel").addEventListener("click", () => modal.close());

$("suggestForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const suggestion = $("modalSuggestion").value.trim();
  if (!suggestion) return;
  try {
    const data = await postJSON("/contribute", {
      direction,
      source_text: $("modalSource").value,
      model_output: $("modalCurrent").value,
      suggested_translation: suggestion,
    });
    modal.close();
    setStatus(data.message);
  } catch (err) {
    setStatus("Could not save suggestion: " + err.message, true);
  }
});

/* ---------------- voice input (English in browser, Dagaare on the server) ---------------- */
const micBtn = $("micBtn");
const voiceStatus = $("voiceStatus");
const voiceEn = $("voiceEn");
const voiceDga = $("voiceDga");
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
let voiceLang = "en"; // "en" or "dga"
let recognizer = null;   // English recognition
let recorder = null;     // Dagaare recording

function setVoiceLang(lang) {
  if (recognizer || recorder) return; // do not switch while recording
  voiceLang = lang;
  voiceEn.classList.toggle("active", lang === "en");
  voiceDga.classList.toggle("active", lang === "dga");
  voiceStatus.textContent = "Tap the microphone to start.";
}
voiceEn.addEventListener("click", () => setVoiceLang("en"));
voiceDga.addEventListener("click", () => setVoiceLang("dga"));

micBtn.addEventListener("click", () => {
  if (voiceLang === "en") startEnglishVoice();
  else toggleDagaareRecording();
});

function finishVoice(text, newDirection) {
  direction = newDirection;
  applyDirection();
  inputText.value = text;
  showTab("text");
  translate();
}

/* English: the browser's own speech recognition */
function startEnglishVoice() {
  if (!SpeechRec) {
    voiceStatus.textContent = "English voice input is not supported in this browser. Try Chrome.";
    return;
  }
  if (recognizer) { recognizer.stop(); return; }

  recognizer = new SpeechRec();
  recognizer.lang = "en-US";
  recognizer.interimResults = false;
  recognizer.maxAlternatives = 1;

  recognizer.onstart = () => {
    micBtn.classList.add("listening");
    voiceStatus.textContent = "Listening... speak in English.";
  };
  recognizer.onresult = (event) => finishVoice(event.results[0][0].transcript, "en_to_dga");
  recognizer.onerror = (event) => {
    voiceStatus.textContent = "Could not hear you (" + event.error + "). Tap the microphone to try again.";
  };
  recognizer.onend = () => {
    micBtn.classList.remove("listening");
    recognizer = null;
  };
  recognizer.start();
}

/* Dagaare: record, convert to a 16 kHz WAV, send to the server */
async function toggleDagaareRecording() {
  if (recorder) { recorder.stop(); return; }

  if (!navigator.mediaDevices || !window.MediaRecorder) {
    voiceStatus.textContent = "Recording is not supported in this browser. Try Chrome.";
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    voiceStatus.textContent = "Microphone access was blocked. Allow it in the browser and try again.";
    return;
  }

  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
  recorder.onstart = () => {
    micBtn.classList.add("listening");
    voiceStatus.textContent = "Recording... speak in Dagaare, then tap the microphone again to stop.";
  };
  recorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    micBtn.classList.remove("listening");
    recorder = null;
    voiceStatus.textContent = "Recognising your Dagaare... the first time can take a few minutes.";
    try {
      const blob = new Blob(chunks, { type: chunks[0] ? chunks[0].type : "audio/webm" });
      const wavBase64 = await blobToWav16kBase64(blob);
      const data = await postJSON("/transcribe-dagaare", { audio_base64: wavBase64 });
      if (!data.text) {
        voiceStatus.textContent = "Nothing was recognised. Speak clearly and try again.";
        return;
      }
      voiceStatus.textContent = "Heard: " + data.text;
      finishVoice(data.text, "dga_to_en");
    } catch (err) {
      voiceStatus.textContent = "Dagaare recognition failed: " + err.message;
    }
  };
  recorder.start();
}

async function blobToWav16kBase64(blob) {
  const arrayBuffer = await blob.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await ctx.decodeAudioData(arrayBuffer);
  ctx.close();

  // Resample to 16 kHz mono
  const length = Math.ceil(decoded.duration * 16000);
  const offline = new OfflineAudioContext(1, length, 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  const samples = rendered.getChannelData(0);

  // 16-bit PCM WAV
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => { for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);      // PCM
  view.setUint16(22, 1, true);      // mono
  view.setUint32(24, 16000, true);  // sample rate
  view.setUint32(28, 32000, true);  // byte rate
  view.setUint16(32, 2, true);      // block align
  view.setUint16(34, 16, true);     // bits per sample
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }

  // base64 in chunks to avoid call-stack limits
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

applyDirection();
