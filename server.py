# -*- coding: utf-8 -*-
"""English <-> Dagaare AI Translator (Hybrid: Live Contributions + Dialect-Fuzzy Dictionary + NLLB + Web Hosting)."""
import base64
import csv
import io
import math
import os
import re
import threading
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoProcessor,
    AutoTokenizer,
    VitsModel,
    Wav2Vec2ForCTC,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
BASE_MODEL = "facebook/nllb-200-distilled-600M"

# Uses local folder if present; otherwise pulls from Hugging Face Hub when hosted online
LOCAL_MODEL_DIR = os.path.join(BASE_DIR, "dagaare_nllb_model")
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", LOCAL_MODEL_DIR)

DICT_FILE = os.path.join(BASE_DIR, "dagaare_data.csv")
TTS_MODEL = "facebook/mms-tts-dga"
ASR_MODEL = "facebook/mms-1b-all"
ASR_LANG = "dga"
ASR_SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 30
CONTRIB_FILE = os.path.join(BASE_DIR, "contributions.csv")
CONTRIB_FIELDS = ["timestamp", "direction", "source_text", "model_output", "suggested_translation"]

EN_CODE = "eng_Latn"
DGA_CODE = "twi_Latn"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
file_lock = threading.Lock()
asr_lock = threading.Lock()

app = FastAPI(title="English <-> Dagaare AI Translator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

state = {
    "nllb_tokenizer": None,
    "nllb_model": None,
    "fine_tuned": False,
    "tts_tokenizer": None,
    "tts_model": None,
    "asr_processor": None,
    "asr_model": None,
    "dict_en_to_dga": {},
    "dict_dga_to_en": {},
    "contrib_en_to_dga": {},
    "contrib_dga_to_en": {},
}

VOWEL_FOLD = str.maketrans({
    "ɛ": "e", "ɔ": "o", "ɩ": "i", "ʊ": "u", "ŋ": "n",
    "ã": "a", "ẽ": "e", "ĩ": "i", "õ": "o", "ũ": "u",
})


def normalize_key(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned.strip(".,!?;:\"'()[]{}")


def fold_key(text: str) -> str:
    """Fold Dagaare special characters to ASCII equivalents so both spelling styles match."""
    return normalize_key(text).translate(VOWEL_FOLD)


def store_entry(target_map: dict, raw_key: str, value: str, overwrite: bool = False):
    exact = normalize_key(raw_key)
    folded = fold_key(raw_key)
    if exact and (overwrite or exact not in target_map):
        target_map[exact] = value
    if folded and (overwrite or folded not in target_map):
        target_map[folded] = value


def lookup_entry(target_map: dict, query: str):
    exact = normalize_key(query)
    if exact in target_map:
        return target_map[exact]
    folded = fold_key(query)
    if folded in target_map:
        return target_map[folded]
    return None


def load_dictionary_and_contributions():
    if os.path.exists(DICT_FILE):
        try:
            with open(DICT_FILE, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                count = 0
                for row in csv.DictReader(f):
                    en = (row.get("english") or row.get("English") or "").strip()
                    dga = (row.get("dagaare") or row.get("Dagaare") or "").strip()
                    if en and dga:
                        store_entry(state["dict_en_to_dga"], en, dga, overwrite=False)
                        store_entry(state["dict_dga_to_en"], dga, en, overwrite=False)
                        count += 1
            print(f"SUCCESS: Loaded {count} dictionary entries!")
        except Exception as exc:
            print(f"WARNING: Could not load dictionary ({exc})")

    if os.path.exists(CONTRIB_FILE):
        try:
            with open(CONTRIB_FILE, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                c_count = 0
                for row in csv.DictReader(f):
                    direction = (row.get("direction") or "").strip()
                    src = (row.get("source_text") or "").strip()
                    sug = (row.get("suggested_translation") or "").strip()
                    if src and sug:
                        if direction == "en_to_dga":
                            store_entry(state["contrib_en_to_dga"], src, sug, overwrite=True)
                        elif direction == "dga_to_en":
                            store_entry(state["contrib_dga_to_en"], src, sug, overwrite=True)
                        c_count += 1
            print(f"SUCCESS: Loaded {c_count} live user contributions!")
        except Exception as exc:
            print(f"WARNING: Could not load contributions ({exc})")


def get_asr():
    with asr_lock:
        if state["asr_model"] is None:
            print(f"Loading speech recognition model {ASR_MODEL} ...")
            state["asr_processor"] = AutoProcessor.from_pretrained(ASR_MODEL, target_lang=ASR_LANG)
            model = Wav2Vec2ForCTC.from_pretrained(
                ASR_MODEL, target_lang=ASR_LANG, ignore_mismatched_sizes=True
            )
            state["asr_model"] = model.to(DEVICE).eval()
        return state["asr_processor"], state["asr_model"]


def load_translation_model():
    try:
        print(f"Loading fine-tuned Dagaare model from {HF_MODEL_REPO} ...")
        tok = AutoTokenizer.from_pretrained(HF_MODEL_REPO)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(HF_MODEL_REPO)
        state["fine_tuned"] = True
        print("SUCCESS: Fine-tuned Dagaare model loaded!")
    except Exception as exc:
        print(f"WARNING loading fine-tuned model ({exc}). Falling back to base model.")
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    mdl.to(DEVICE).eval()
    state["nllb_tokenizer"], state["nllb_model"] = tok, mdl


def load_tts_model():
    try:
        print(f"Loading TTS model {TTS_MODEL} ...")
        state["tts_tokenizer"] = AutoTokenizer.from_pretrained(TTS_MODEL)
        state["tts_model"] = VitsModel.from_pretrained(TTS_MODEL).to(DEVICE).eval()
        print("SUCCESS: Dagaare TTS model loaded!")
    except Exception as exc:
        print(f"TTS model failed to load: {exc}")


@app.on_event("startup")
def startup():
    load_dictionary_and_contributions()
    load_translation_model()
    load_tts_model()
    if not os.path.exists(CONTRIB_FILE):
        with open(CONTRIB_FILE, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(CONTRIB_FIELDS)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    direction: Literal["en_to_dga", "dga_to_en"]


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1)


class ContributeRequest(BaseModel):
    direction: Literal["en_to_dga", "dga_to_en"]
    source_text: str = Field(..., min_length=1, max_length=1000)
    model_output: str = Field("", max_length=1000)
    suggested_translation: str = Field(..., min_length=1, max_length=1000)


def translate_single_segment(segment: str, direction: str) -> tuple[str, str]:
    contrib_map = state["contrib_en_to_dga"] if direction == "en_to_dga" else state["contrib_dga_to_en"]
    hit = lookup_entry(contrib_map, segment)
    if hit:
        return hit, "live_contribution"

    dict_map = state["dict_en_to_dga"] if direction == "en_to_dga" else state["dict_dga_to_en"]
    hit = lookup_entry(dict_map, segment)
    if hit:
        return hit, "dictionary"

    tok, mdl = state["nllb_tokenizer"], state["nllb_model"]
    if tok is None or mdl is None:
        raise HTTPException(status_code=503, detail="Translation model not loaded.")

    src, tgt = (EN_CODE, DGA_CODE) if direction == "en_to_dga" else (DGA_CODE, EN_CODE)
    tok.src_lang = src
    inputs = tok(segment.strip(), return_tensors="pt", truncation=True, max_length=256).to(DEVICE)

    with torch.no_grad():
        output = mdl.generate(
            **inputs,
            forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
            max_new_tokens=128,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tok.batch_decode(output, skip_special_tokens=True).pop(0), "neural_model"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "fine_tuned_model": state["fine_tuned"],
        "dictionary_entries": len(state["dict_en_to_dga"]),
        "live_contributions": len(state["contrib_en_to_dga"]) + len(state["contrib_dga_to_en"]),
        "tts_loaded": state["tts_model"] is not None,
    }


@app.post("/translate")
def translate(req: TranslateRequest):
    raw = req.text.strip()
    # Split multi-sentence inputs so each sentence benefits from dictionary + contribution overrides
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", raw) if p.strip()]
    if len(parts) <= 1:
        translation, source = translate_single_segment(raw, req.direction)
        return {
            "translation": translation,
            "direction": req.direction,
            "source": source,
            "fine_tuned": state["fine_tuned"],
        }

    translated_parts, sources = [], []
    for part in parts:
        t_part, src = translate_single_segment(part, req.direction)
        translated_parts.append(t_part)
        sources.append(src)

    return {
        "translation": " ".join(translated_parts),
        "direction": req.direction,
        "source": "+".join(dict.fromkeys(sources)),
        "fine_tuned": state["fine_tuned"],
    }


@app.post("/speak-dagaare")
def speak_dagaare(req: SpeakRequest):
    tok, mdl = state["tts_tokenizer"], state["tts_model"]
    if tok is None or mdl is None:
        raise HTTPException(status_code=503, detail="Dagaare TTS model not loaded.")

    inputs = tok(req.text.strip(), return_tensors="pt").to(DEVICE)
    if inputs["input_ids"].shape[-1] == 0:
        raise HTTPException(status_code=400, detail="Text contains no speakable characters.")

    with torch.no_grad():
        waveform = mdl(**inputs).waveform

    audio = np.clip(waveform.squeeze().cpu().numpy().astype(np.float32), -1.0, 1.0)
    pcm16 = (audio * 32767).astype(np.int16)
    buffer = io.BytesIO()
    wavfile.write(buffer, mdl.config.sampling_rate, pcm16)

    return {
        "audio_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "sampling_rate": mdl.config.sampling_rate,
        "format": "wav",
    }


@app.post("/transcribe-dagaare")
def transcribe_dagaare(req: TranscribeRequest):
    try:
        wav_bytes = base64.b64decode(req.audio_base64)
        rate, data = wavfile.read(io.BytesIO(wav_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the audio. Send a WAV file.")

    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)

    if rate != ASR_SAMPLE_RATE:
        g = math.gcd(int(rate), ASR_SAMPLE_RATE)
        data = resample_poly(data, ASR_SAMPLE_RATE // g, int(rate) // g).astype(np.float32)

    if len(data) < ASR_SAMPLE_RATE // 4:
        raise HTTPException(status_code=400, detail="The recording is too short.")

    data = data[: ASR_SAMPLE_RATE * MAX_AUDIO_SECONDS]

    try:
        processor, model = get_asr()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Speech recognition model failed to load: {exc}")

    inputs = processor(data, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    ids = torch.argmax(logits, dim=-1).squeeze(0)
    text = processor.decode(ids).strip()
    return {"text": text}


@app.post("/contribute")
def contribute(req: ContributeRequest):
    src_clean = req.source_text.strip()
    sug_clean = req.suggested_translation.strip()
    row = [
        datetime.now(timezone.utc).isoformat(),
        req.direction,
        src_clean,
        req.model_output.strip(),
        sug_clean,
    ]

    with file_lock:
        with open(CONTRIB_FILE, "a", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(row)

    if req.direction == "en_to_dga":
        store_entry(state["contrib_en_to_dga"], src_clean, sug_clean, overwrite=True)
    else:
        store_entry(state["contrib_dga_to_en"], src_clean, sug_clean, overwrite=True)

    return {
        "status": "saved",
        "message": "Saved! Your translation is now active immediately.",
    }