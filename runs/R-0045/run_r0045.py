"""R-0045: R-0044 CPU int8 parity (FLEURS xh_za & zu_za, 100 clips seed 1) + 15-min Studio end-to-end timing rehearsal."""
import json
import os
import platform
import subprocess
import sys
import time
import wave

import jiwer
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import fleurs  # noqa: E402
import live  # noqa: E402
import scoring  # noqa: E402
import studio  # noqa: E402
import testsets  # noqa: E402


def run_eval(lang_tag, tsv, audio_dir, out_dir):
    cmd = [
        sys.executable, os.path.join(ROOT, "src", "eval_guarded.py"),
        "--model", os.path.join(ROOT, "data", "models", "R-0044-int8"),
        "--device", "cpu", "--compute-type", "int8", "--threads", "8",
        "--sample", "100", "--sample-seed", "1",
        "--fleurs-tsv", tsv, "--fleurs-audio", audio_dir,
        "--label", f"R-0044-int8 CPU (100 {lang_tag}, seed 1)",
        "--out", out_dir,
    ]
    print(f"=== Running {lang_tag}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def compare_pair(cpu_pred_path, gpu_pred_path, cpu_metrics_path):
    cpu_rows = [json.loads(line) for line in open(cpu_pred_path, encoding="utf-8")]
    gpu_by_id = {
        json.loads(line)["id"]: json.loads(line)
        for line in open(gpu_pred_path, encoding="utf-8")
    }
    refs, cpu_hyps, gpu_hyps = [], [], []
    identical = 0
    for r in cpu_rows:
        g = gpu_by_id[r["id"]]
        ref = scoring.normalise(r["text"])
        ch = scoring.normalise(r["hyp"])
        gh = scoring.normalise(g["hyp"])
        assert ref == scoring.normalise(g["text"]), f"ref mismatch on {r['id']}"
        refs.append(ref)
        cpu_hyps.append(ch)
        gpu_hyps.append(gh)
        if ch == gh:
            identical += 1
    cpu_cer = jiwer.cer(refs, cpu_hyps) * 100.0
    gpu_cer = jiwer.cer(refs, gpu_hyps) * 100.0
    cpu_wer = jiwer.wer(refs, cpu_hyps) * 100.0
    gpu_wer = jiwer.wer(refs, gpu_hyps) * 100.0
    gap_cer = cpu_cer - gpu_cer
    m = json.load(open(cpu_metrics_path, encoding="utf-8"))
    runaways = m["diagnostics"]["runaway_clips"]
    fallbacks = m["guard"]["clips_with_fallback"]
    passed = (len(cpu_rows) == 100) and (runaways == 0) and (gap_cer <= 0.30)
    return {
        "clips": len(cpu_rows),
        "cpu_cer_unrounded": round(cpu_cer, 4),
        "gpu_cer_unrounded": round(gpu_cer, 4),
        "cer_gap_unrounded": round(gap_cer, 4),
        "cpu_wer_unrounded": round(cpu_wer, 4),
        "gpu_wer_unrounded": round(gpu_wer, 4),
        "identical_outputs": identical,
        "fallbacks": fallbacks,
        "runaways": runaways,
        "seconds_total": round(m["seconds"], 2),
        "real_time_factor": m["timing"]["real_time_factor"],
        "seconds_per_clip_median": m["timing"]["seconds_per_clip_median"],
        "passed_bar_le_0_30": passed,
    }


def build_15min_wav(tsv_path, audio_dir, out_wav, target_s=900.0):
    clips = [c for c in fleurs.load_split(tsv_path, audio_dir) if c["duration"] <= 30.0]
    pause = np.zeros(int(0.6 * live.SR), dtype=np.float32)
    chunks = []
    used = []
    total = 0.0
    for c in clips:
        if total >= target_s:
            break
        pcm = testsets.read16k(c["path"])
        chunks.append(pcm)
        chunks.append(pause)
        used.append({"id": c["id"], "start_approx": round(total, 2), "duration": round(len(pcm) / live.SR, 2)})
        total += (len(pcm) + len(pause)) / live.SR
    joined = np.concatenate(chunks)
    pcm16 = np.clip(joined * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(live.SR)
        w.writeframes(pcm16.tobytes())
    return round(len(joined) / live.SR, 2), len(used)


def run_studio_rehearsal(out_dir):
    wav_path = os.path.join(ROOT, "data", "r0045_studio_15min_xh.wav")
    dur_s, n_src = build_15min_wav(
        os.path.join(ROOT, "data", "fleurs_xh_za", "test.tsv"),
        os.path.join(ROOT, "data", "fleurs_xh_za", "audio", "test"),
        wav_path,
        target_s=900.0,
    )
    print(f"=== Studio 15-min rehearsal: {dur_s}s ({n_src} FLEURS xh clips joined) ===", flush=True)
    raw_bytes = open(wav_path, "rb").read()
    live.MODELS = os.path.join(ROOT, "data", "models")
    live.CPU_THREADS = 8
    live.VAD = True
    live.model("R-0044-int8")  # warm model as Studio does at startup

    t0 = time.perf_counter()
    audio = live.decode(raw_bytes)
    t_decode = time.perf_counter() - t0
    res = studio.transcribe_studio(audio, "R-0044-int8", mode="segments", language="sw", max_segment_s=8.0)
    t_total = time.perf_counter() - t0
    res["total_seconds"] = round(t_total, 2)

    segs = res["segments"]
    valid_times = all(
        0.0 <= s["start"] < s["end"] <= dur_s + 0.5 and (i == 0 or s["start"] >= segs[i - 1]["end"] - 0.05)
        for i, s in enumerate(segs)
    )
    covered_speech = round(sum(s["end"] - s["start"] for s in segs), 2)
    summary = {
        "audio_seconds": res["audio_seconds"],
        "source_fleurs_clips": n_src,
        "ffmpeg_decode_seconds": round(t_decode, 2),
        "model_decode_seconds": res["compute_seconds"],
        "total_request_seconds": round(t_total, 2),
        "total_rtf": round(t_total / res["audio_seconds"], 4),
        "cues": len(segs),
        "covered_speech_seconds": covered_speech,
        "fallbacks": res["fallbacks"],
        "valid_monotonic_timestamps": valid_times,
        "srt_bytes": len(res["srt"].encode("utf-8")),
        "txt_bytes": len(res["transcript_txt"].encode("utf-8")),
        "passed_bar_le_900s": (t_total <= 900.0) and valid_times and (len(segs) > 0),
        "cpu": platform.processor() or platform.machine(),
        "threads": 8,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "studio_rehearsal.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "rehearsal.srt"), "w", encoding="utf-8") as f:
        f.write(res["srt"])
    print("=== Studio rehearsal summary:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    os.environ["CT2_USE_MKL"] = "0"
    os.environ["USE_TF"] = "0"
    out_root = os.path.join(ROOT, "runs", "R-0045")
    if not os.path.isfile(os.path.join(out_root, "eval_fleurs_xh", "metrics.json")):
        run_eval(
            "xh_za",
            os.path.join(ROOT, "data", "fleurs_xh_za", "test.tsv"),
            os.path.join(ROOT, "data", "fleurs_xh_za", "audio", "test"),
            os.path.join(out_root, "eval_fleurs_xh"),
        )
    if not os.path.isfile(os.path.join(out_root, "eval_fleurs_zu", "metrics.json")):
        run_eval(
            "zu_za",
            os.path.join(ROOT, "data", "fleurs_zu_za", "test.tsv"),
            os.path.join(ROOT, "data", "fleurs_zu_za", "audio", "test"),
            os.path.join(out_root, "eval_fleurs_zu"),
        )
    parity = {
        "fleurs_xh_100": compare_pair(
            os.path.join(out_root, "eval_fleurs_xh", "predictions.jsonl"),
            os.path.join(ROOT, "runs", "R-0044", "gpu_fp16_beam5", "eval_fleurs", "predictions.jsonl"),
            os.path.join(out_root, "eval_fleurs_xh", "metrics.json"),
        ),
        "fleurs_zu_100": compare_pair(
            os.path.join(out_root, "eval_fleurs_zu", "predictions.jsonl"),
            os.path.join(ROOT, "runs", "R-0044", "gpu_fp16_beam5", "eval_fleurs_zul", "predictions.jsonl"),
            os.path.join(out_root, "eval_fleurs_zu", "metrics.json"),
        ),
    }
    print("=== R-0045 Parity Summary:", json.dumps(parity, indent=2), flush=True)
    rehearsal = run_studio_rehearsal(os.path.join(out_root, "studio_rehearsal"))
    with open(os.path.join(out_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"parity": parity, "studio_rehearsal": rehearsal}, f, indent=2)
    print("=== R-0045 ALL DONE ===", flush=True)
