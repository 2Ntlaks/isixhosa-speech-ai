"""Thetha Studio: South African speech-to-text, timestamped captions (.srt/.vtt), and local API (D-0036).

  python src/studio.py

On first run, if no local model is found in data/models/, Studio automatically downloads the
775 MB CTranslate2 int8 weights for Thetha Nguni v2 (R-0044) from Hugging Face
(Ntlakanipho/thetha-nguni-medium) unless --no-download is passed.

Builds on src/live.py's ffmpeg decode, Silero VAD, CTranslate2 beam-5 decoding, and gzip loop guard:
- Timestamped segments derived directly from Silero VAD speech spans (acoustically grounded).
- One-click .srt, .vtt, and [MM:SS] .txt exports + synced audio/video studio UI (src/studio.html).
- Clean REST API: POST /api/v1/transcribe?model=...&mode=segments|fast&language=sw&format=captions|raw
- Optional Meta WhatsApp Cloud API webhook (GET/POST /webhook/whatsapp) when WHATSAPP_VERIFY_TOKEN,
  WHATSAPP_ACCESS_TOKEN, and WHATSAPP_APP_SECRET are set in environment variables.
"""
import argparse
import datetime
import hashlib
import hmac
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import formatting  # noqa: E402
import live  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDIO_PAGE = os.path.join(ROOT, "src", "studio.html")
SR = live.SR

# Public Hugging Face CTranslate2 int8 models that Studio can auto-fetch on first run.
HF_CT2_SOURCES = {
    "R-0044-int8": ("Ntlakanipho/thetha-nguni-medium", "R-0044", "ct2-int8"),
    "R-0035-int8": ("Ntlakanipho/whisper-medium-isixhosa", "main", "ct2-int8"),
    "R-0039-int8": ("Ntlakanipho/whisper-small-isixhosa", "R-0039", "ct2-int8"),
}


def ensure_model(name, models_dir=None, snapshot_fn=None):
    """Ensure a local CTranslate2 model exists, auto-downloading from Hugging Face if known.

    Copies model.bin last so an interrupted copy is never treated as complete by live.complete().
    Returns True if the model is ready on disk, False otherwise.
    """
    base = models_dir or live.MODELS
    dst = os.path.join(base, name)
    if any(os.path.isfile(os.path.join(dst, f)) for f in ("model.safetensors", "model.bin")):
        return True
    src_info = HF_CT2_SOURCES.get(name)
    if not src_info:
        return False
    repo_id, revision, subdir = src_info
    if snapshot_fn is None:
        from huggingface_hub import snapshot_download
        snapshot_fn = snapshot_download
    print(f"[studio] {name} not found locally; downloading {subdir}/ from {repo_id}@{revision} ...", flush=True)
    snap_root = snapshot_fn(repo_id=repo_id, revision=revision, allow_patterns=[f"{subdir}/*"])
    src_dir = os.path.join(snap_root, subdir)
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"expected {subdir}/ inside downloaded snapshot {snap_root}")
    os.makedirs(dst, exist_ok=True)
    entries = sorted(os.listdir(src_dir))
    # Copy tokenizer/config files first and model.bin last so partial copies never look complete.
    ordered = [f for f in entries if f != "model.bin"] + ([f for f in entries if f == "model.bin"])
    for fname in ordered:
        s_path = os.path.join(src_dir, fname)
        if os.path.isfile(s_path):
            shutil.copy2(s_path, os.path.join(dst, fname))
    print(f"[studio] {name} ready in {dst}", flush=True)
    return any(os.path.isfile(os.path.join(dst, f)) for f in ("model.safetensors", "model.bin"))


def fmt_srt_time(seconds):
    ms = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt_time(seconds):
    return fmt_srt_time(seconds).replace(",", ".")


def fmt_clock(seconds):
    total = max(0, int(round(float(seconds))))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def wrap_caption(text, width=42):
    """Wrap caption lines at whitespace boundaries (never breaking inside hyphenated Nguni words), matching studio.html."""
    words = ("" if text is None else str(text)).split()
    if not words:
        return ""
    lines = []
    cur = ""
    for word in words:
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= width:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def build_srt(segments):
    blocks = []
    idx = 1
    for seg in segments:
        txt = wrap_caption(seg.get("text", ""))
        if not txt:
            continue
        blocks.append(f"{idx}\n{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}\n{txt}")
        idx += 1
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def build_vtt(segments):
    blocks = ["WEBVTT"]
    for seg in segments:
        txt = wrap_caption(seg.get("text", ""))
        if not txt:
            continue
        blocks.append(f"{fmt_vtt_time(seg['start'])} --> {fmt_vtt_time(seg['end'])}\n{txt}")
    return "\n\n".join(blocks) + "\n"


def build_transcript_txt(segments):
    lines = []
    for seg in segments:
        txt = " ".join(str(seg.get("text", "")).split())
        if not txt:
            continue
        lines.append(f"[{fmt_clock(seg['start'])} - {fmt_clock(seg['end'])}] {txt}")
    return ("\n".join(lines) + "\n") if lines else ""


def group_vad_spans(stamps, sr=SR, max_segment_s=8.0, max_gap_s=1.2):
    """Group Silero VAD sample spans into natural caption cues (each <= max_segment_s, split on pauses > max_gap_s).

    Returns list of dicts: {"start_sample": int, "end_sample": int, "start": float, "end": float, "spans": list[dict]}.
    """
    if not stamps:
        return []
    max_len = int(max_segment_s * sr)
    max_gap = int(max_gap_s * sr)
    groups = []
    cur = [stamps[0]]
    for sp in stamps[1:]:
        gap = sp["start"] - cur[-1]["end"]
        joined_len = sp["end"] - cur[0]["start"]
        if gap > max_gap or joined_len > max_len:
            groups.append(cur)
            cur = [sp]
        else:
            cur.append(sp)
    groups.append(cur)
    out = []
    for g in groups:
        s0, s1 = int(g[0]["start"]), int(g[-1]["end"])
        if s1 <= s0:
            continue
        out.append({
            "start_sample": s0,
            "end_sample": s1,
            "start": round(s0 / sr, 3),
            "end": round(s1 / sr, 3),
            "spans": g,
        })
    return out


def timed_speech_segments(audio, mode="segments", max_segment_s=8.0):
    """Split 16 kHz audio into acoustically timestamped pieces using Silero VAD (or fixed chunks if VAD is off)."""
    if len(audio) == 0:
        return []
    cap_s = min(30.0, float(max_segment_s) if mode == "segments" else 30.0)
    if not live.VAD:
        step = int(cap_s * SR)
        out = []
        for i in range(0, len(audio), step):
            chunk = audio[i:i + step]
            if len(chunk):
                out.append({"start": round(i / SR, 3), "end": round((i + len(chunk)) / SR, 3), "audio": chunk})
        return out
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    stamps = get_speech_timestamps(audio, VadOptions(max_speech_duration_s=cap_s), sampling_rate=SR)
    if not stamps:
        return []
    groups = group_vad_spans(stamps, sr=SR, max_segment_s=cap_s, max_gap_s=1.2 if mode == "segments" else 4.0)
    out = []
    for g in groups:
        # Keep the natural audio within each cue so pauses inside a cue preserve true timing and prosody
        chunk = audio[g["start_sample"]:g["end_sample"]]
        if len(chunk):
            spans_s = [
                {"start": round(int(sp["start"]) / SR, 3), "end": round(int(sp["end"]) / SR, 3)}
                for sp in g["spans"]
            ]
            out.append({"start": g["start"], "end": g["end"], "audio": chunk, "spans": spans_s})
    return out


def decode_one_piece(proc, m, piece, language="sw"):
    """Decode a single <=30s audio piece with beam 5 + Whisper's gzip loop guard."""
    feats = proc([piece], sampling_rate=SR, return_tensors="pt").input_features
    t0 = time.perf_counter()
    if isinstance(m, live.WhisperForConditionalGeneration):
        out = m.generate(feats.to(live.dtype), language=language, task="transcribe", max_new_tokens=225)
        raw = proc.batch_decode(out, skip_special_tokens=True)[0].strip()

        def sample(temp):
            ids = m.generate(feats.to(live.dtype), language=language, task="transcribe",
                             max_new_tokens=225, do_sample=True, temperature=temp)
            return proc.batch_decode(ids, skip_special_tokens=True)[0]
    else:
        import ctranslate2
        prompt = proc.tokenizer.convert_tokens_to_ids(
            ["<|startoftranscript|>", f"<|{language}|>", "<|transcribe|>", "<|notimestamps|>"])
        res = m.generate(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats.numpy())),
                         [prompt], beam_size=5, max_length=225)
        raw = proc.batch_decode([res[0].sequences_ids[0]], skip_special_tokens=True)[0].strip()

        def sample(temp):
            r = m.generate(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats.numpy())),
                           [prompt], beam_size=1, num_hypotheses=live.GUARD_BEST_OF, sampling_topk=0,
                           sampling_temperature=temp, max_length=225)
            return proc.batch_decode([r[0].sequences_ids[0]], skip_special_tokens=True)[0]

    text, retry_temp = live.guarded(raw, sample)
    return text.strip(), time.perf_counter() - t0, retry_temp is not None


def transcribe_studio(audio, model_name, mode="segments", language="sw", max_segment_s=8.0, format_mode="captions"):
    """Transcribe audio into timestamped segments + SRT/VTT/TXT exports."""
    if len(audio) == 0:
        raise ValueError("empty audio")
    fmt_mode = formatting.normalize_format_mode(format_mode)
    with live.lock, torch.no_grad():
        proc, m = live.model(model_name)
        pieces = timed_speech_segments(audio, mode=mode, max_segment_s=max_segment_s)
        raw_segments = []
        spans_by_index = {}
        compute_s = 0.0
        fallbacks = 0
        for p in pieces:
            txt, dt, retried = decode_one_piece(proc, m, p["audio"], language=language)
            compute_s += dt
            fallbacks += int(retried)
            if txt:
                seg_idx = len(raw_segments)
                raw_segments.append({
                    "index": seg_idx + 1,
                    "start": p["start"],
                    "end": p["end"],
                    "text": txt,
                    "raw_text": txt,
                })
                if p.get("spans"):
                    spans_by_index[seg_idx] = p["spans"]
    segments = formatting.format_segments(
        raw_segments,
        language=language,
        format_mode=fmt_mode,
        spans_by_index=spans_by_index,
        segmentation_mode=mode,
    )
    format_fallbacks = sum(1 for s in segments if s.pop("format_fallback", False))
    full_text = " ".join(s["text"] for s in segments).strip()
    raw_full_text = " ".join(s["raw_text"] for s in segments).strip()
    formatted_full_text = " ".join(s["formatted_text"] for s in segments).strip()
    return {
        "id": datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        "model": model_name,
        "language": language,
        "mode": mode,
        "format": fmt_mode,
        "audio_seconds": round(len(audio) / SR, 2),
        "compute_seconds": round(compute_s, 2),
        "fallbacks": fallbacks,
        "format_fallbacks": format_fallbacks,
        "text": full_text,
        "raw_text": raw_full_text,
        "formatted_text": formatted_full_text,
        "segments": segments,
        "srt": build_srt(segments),
        "vtt": build_vtt(segments),
        "transcript_txt": build_transcript_txt(segments),
    }


def _whatsapp_fetch_media(media_id, token):
    """Fetch audio bytes for a Meta WhatsApp Cloud API media ID (requires WHATSAPP_ACCESS_TOKEN)."""
    req = urllib.request.Request(
        f"https://graph.facebook.com/v21.0/{media_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        meta = json.loads(r.read().decode("utf-8"))
    dl = urllib.request.Request(meta["url"], headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(dl, timeout=30) as r:
        return r.read()


def split_whatsapp_chunks(body_text, max_chars=4000):
    """Split a WhatsApp text reply into sequential chunks of at most `max_chars` characters.

    Preserves exact single-chunk output when `len(body_text) <= max_chars`. For longer texts,
    prefers splitting on newline, then sentence-ending punctuation (`.`, `?`, `!`), then
    whitespace, falling back to a hard split only for unbroken tokens longer than `max_chars`.
    """
    text = "" if body_text is None else str(body_text)
    if len(text) <= max_chars:
        return [text]

    chunks = []
    rem = text
    min_soft = max(1, max_chars // 2)
    while len(rem) > max_chars:
        window = rem[:max_chars]
        cut = None

        # 1. Prefer newline boundary in the back half of the window
        nl = window.rfind("\n")
        if nl >= min_soft:
            cut = nl

        # 2. Otherwise prefer a sentence boundary (`.`, `?`, `!` followed by whitespace)
        if cut is None:
            sent_cut = None
            for m in re.finditer(r"[.!?](?=\s|$)", window):
                if m.end() >= min_soft and (m.end() < len(rem) and rem[m.end()].isspace()):
                    sent_cut = m.end()
            if sent_cut is not None:
                cut = sent_cut

        # 3. Otherwise split on the last whitespace within the window (or right at max_chars if rem[max_chars] is space)
        if cut is None:
            if rem[max_chars].isspace():
                cut = max_chars
            else:
                ws = None
                for m in re.finditer(r"\s+", window):
                    ws = m.start()
                if ws is not None and ws > 0:
                    cut = ws

        if cut is None or cut <= 0:
            # Overlong unbroken token (> max_chars): hard split to guarantee forward progress without data loss
            chunks.append(rem[:max_chars])
            rem = rem[max_chars:]
        else:
            chunk = rem[:cut].rstrip()
            if chunk:
                chunks.append(chunk)
            rem = rem[cut:].lstrip()

    if rem:
        chunks.append(rem)
    return chunks or [""]


def _whatsapp_send_text(phone_number_id, token, to_number, body_text):
    """Reply to a WhatsApp user via Meta Cloud API, chunking replies > 4,000 chars cleanly."""
    chunks = split_whatsapp_chunks(body_text, max_chars=4000)
    last_status = 200
    for chunk in chunks:
        payload = json.dumps({
            "messaging_product": "whatsapp",
            "to": to_number,
            "type": "text",
            "text": {"body": chunk},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://graph.facebook.com/v21.0/{phone_number_id}/messages",
            data=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            last_status = r.status
    return last_status


class StudioHandler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            return self.send(200, open(STUDIO_PAGE, "rb").read(), "text/html; charset=utf-8")
        if url.path in ("/models", "/api/v1/models"):
            return self.send(200, live.offered)
        if url.path in ("/health", "/api/v1/health"):
            return self.send(200, {"ok": True, "models": live.offered, "vad": live.VAD})
        if url.path == "/webhook/whatsapp":
            q = parse_qs(url.query)
            expected = os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
            if expected and q.get("hub.mode") == ["subscribe"] and q.get("hub.verify_token") == [expected]:
                return self.send(200, q.get("hub.challenge", [""])[0].encode("utf-8"), "text/plain; charset=utf-8")
            return self.send(403, {"error": "invalid verify token"})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        size = int(self.headers.get("Content-Length", 0))
        if size > live.MAX_BYTES:
            return self.send(413, {"error": "file too large (100 MB max)"})
        body = self.rfile.read(size)
        try:
            if url.path in ("/api/v1/transcribe", "/transcribe"):
                q = parse_qs(url.query)
                name = q.get("model", [live.offered[0]])[0]
                if name not in live.offered:
                    return self.send(400, {"error": f"unknown model {name!r}"})
                mode = q.get("mode", ["segments"])[0]
                if mode not in ("segments", "fast"):
                    return self.send(400, {"error": "mode must be 'segments' or 'fast'"})
                lang = q.get("language", ["sw"])[0]
                if lang not in ("sw", "en"):
                    return self.send(400, {"error": "language must be 'sw' or 'en'"})
                try:
                    # Default omitted ?format= to 'raw' for API backward compatibility; Studio UI passes format explicitly.
                    fmt_mode = formatting.normalize_format_mode(q.get("format", ["raw"])[0])
                except ValueError as ve:
                    return self.send(400, {"error": str(ve)})
                max_seg = float(q.get("max_segment_s", ["8.0"])[0])
                max_seg = min(30.0, max(2.0, max_seg))
                t_req = time.perf_counter()
                audio = live.decode(body)
                if len(audio) < SR * 0.3:
                    return self.send(400, {"error": "audio too short (< 0.3 s)"})
                res = transcribe_studio(
                    audio, name, mode=mode, language=lang, max_segment_s=max_seg, format_mode=fmt_mode
                )
                res["total_seconds"] = round(time.perf_counter() - t_req, 2)
                print(f"[studio] {name} ({mode}, {fmt_mode}) {res['audio_seconds']}s -> total {res['total_seconds']}s "
                      f"(decode {res['compute_seconds']}s), {len(res['segments'])} cues", flush=True)
                return self.send(200, res)

            if url.path == "/webhook/whatsapp":
                token = os.environ.get("WHATSAPP_ACCESS_TOKEN", "")
                phone_id = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
                app_secret = os.environ.get("WHATSAPP_APP_SECRET", "")
                if not token or not phone_id or not app_secret:
                    return self.send(503, {"error": "WhatsApp credentials/app secret not configured"})
                sig = self.headers.get("X-Hub-Signature-256", "")
                expected = "sha256=" + hmac.new(app_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
                if not hmac.compare_digest(sig, expected):
                    return self.send(403, {"error": "invalid webhook signature"})
                payload = json.loads(body.decode("utf-8"))
                handled = 0
                for entry in payload.get("entry", []):
                    for change in entry.get("changes", []):
                        for msg in change.get("value", {}).get("messages", []):
                            if msg.get("type") != "audio":
                                continue
                            media_id = msg.get("audio", {}).get("id")
                            sender = msg.get("from")
                            if not media_id or not sender:
                                continue
                            raw_audio = _whatsapp_fetch_media(media_id, token)
                            audio = live.decode(raw_audio)
                            res = transcribe_studio(
                                audio, live.offered[0], mode="fast", language="sw", format_mode="captions"
                            )
                            reply = f"*Thetha Transcript ({res['audio_seconds']}s):*\n{res['text'] or '(no speech detected)'}"
                            _whatsapp_send_text(phone_id, token, sender, reply)
                            handled += 1
                return self.send(200, {"ok": True, "handled": handled})

            self.send(404, {"error": "not found"})
        except Exception as e:
            print("[studio] error:", repr(e), flush=True)
            self.send(500, {"error": str(e)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Thetha Studio: timestamped SA speech-to-text, captions, and API")
    ap.add_argument("--models", default="R-0044-int8,R-0043-int8,R-0041-int8,R-0035-int8,R-0039-int8",
                    help="comma-separated folder names in data/models/; first available is default")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--models-dir", default=live.MODELS)
    ap.add_argument("--public", action="store_true", help="listen on 0.0.0.0 instead of 127.0.0.1")
    ap.add_argument("--threads", type=live.positive_int, default=live.CPU_THREADS)
    ap.add_argument("--guard-compression-ratio", default="2.4")
    ap.add_argument("--no-vad", action="store_true")
    ap.add_argument("--no-download", action="store_true",
                    help="do not auto-download weights from Hugging Face if no local models are found")
    a = ap.parse_args()

    if not live.FFMPEG:
        sys.exit("ffmpeg not found on PATH")
    live.CPU_THREADS = a.threads
    live.GUARD_RATIO = None if a.guard_compression_ratio.lower() == "none" else float(a.guard_compression_ratio)
    torch.set_num_threads(live.CPU_THREADS)
    live.MODELS, live.PUBLIC = a.models_dir, a.public
    requested = [m.strip() for m in a.models.split(",") if m.strip()]
    live.offered[:] = [m for m in requested if live.complete(m)]
    if not live.offered and not a.no_download:
        for m in requested:
            if m in HF_CT2_SOURCES:
                ensure_model(m, models_dir=live.MODELS)
                break
        live.offered[:] = [m for m in requested if live.complete(m)]
    if not live.offered:
        sys.exit(f"none of {a.models} found in {live.MODELS}")
    live.model(live.offered[0])  # warm default model
    live.VAD = not a.no_vad
    host = "0.0.0.0" if a.public else "127.0.0.1"
    print(f"Thetha Studio ready: http://127.0.0.1:{a.port} (models: {', '.join(live.offered)}; VAD={'on' if live.VAD else 'off'})",
          flush=True)
    ThreadingHTTPServer((host, a.port), StudioHandler).serve_forever()
