"""Reproducible leak-free benchmark for src/formatting.py on FLEURS dev/test, R-0044, R-0045, and R-0046.

Methodology & provenance:
- Statistical tables in `src/formatting_tables.py` are derived STRICTLY from `data/fleurs_{xh_za,zu_za}/train.tsv`
  via `src/calibrate_formatting.py` (zero consultation of `dev.tsv` or `test.tsv`).
- Rule design & hyperparameters are tuned on `dev.tsv` (zero prompt/sentence overlap with train or test).
- `test.tsv` (`FLEURS xh_za` & `zu_za`), `R-0044` ASR predictions, and `R-0045` 15-min Studio rehearsal
  serve as held-out evaluation benchmarks.
- Reports minimum character edit distance reduction (`char_edit_dist_saved_per_audio_min`) on exact
  case+punctuation strings (NOT timed human keystrokes), unique-prompt wins/ties/losses against BOTH
  `all_lowercase` and `trivial_cap_period`, punctuation/hyphen P/R/F1, `format_fallbacks`, latency,
  and strict `0.0000%` `scoring.normalise()` drift verification.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fleurs  # noqa: E402
import formatting  # noqa: E402
import scoring  # noqa: E402


def _clean_raw_ref(text: str) -> str:
    """Whitespace-only cleanup for case+punctuation-sensitive evaluation (keeps all case & punctuation)."""
    return re.sub(r"\s+", " ", str(text)).strip()


def _trivial_cap_period(text: str) -> str:
    """Trivial baseline: uppercase first alphabetic character and append a trailing period."""
    s = " ".join(str(text).split())
    if not s:
        return ""
    for i, ch in enumerate(s):
        if ch.isalpha():
            s = s[:i] + ch.upper() + s[i + 1:]
            break
    if not s.endswith((".", "?", "!")):
        s += "."
    return s


def _char_edits(refs: list[str], hyps: list[str]) -> tuple[int, int]:
    """Return `(total_char_edits, total_ref_chars)` on exact case+punctuation strings."""
    out = jiwer.process_characters(refs, hyps)
    edits = out.substitutions + out.deletions + out.insertions
    ref_chars = out.hits + out.substitutions + out.deletions
    return edits, ref_chars


def _single_edits(ref: str, hyp: str) -> int:
    out = jiwer.process_characters([ref], [hyp])
    return out.substitutions + out.deletions + out.insertions


def _punct_prf(refs: list[str], hyps: list[str]) -> dict[str, dict]:
    """Compute word-attached punctuation & intra-word hyphen precision, recall, F1, and support."""
    stats = {}
    for sym in (".", ",", "?", "-"):
        tp = fp = fn = support = 0
        for ref, hyp in zip(refs, hyps):
            if sym == "-":
                def pairs(s: str) -> list[tuple[str, str]]:
                    return [(m.group(1), m.group(2)) for m in re.finditer(r"(\w+)-(\w+)", s.lower())]

                r_bag = pairs(ref)
                h_bag = list(pairs(hyp))
                support += len(r_bag)
                for item in r_bag:
                    if item in h_bag:
                        tp += 1
                        h_bag.remove(item)
                    else:
                        fn += 1
                fp += len(h_bag)
            else:
                def marked_words(s: str) -> list[str]:
                    res = []
                    for tok in s.split():
                        if tok.endswith(sym):
                            w = scoring.normalise(tok)
                            if w:
                                res.append(w.split()[-1])
                    return res

                r_bag = marked_words(ref)
                h_bag = list(marked_words(hyp))
                support += len(r_bag)
                for item in r_bag:
                    if item in h_bag:
                        tp += 1
                        h_bag.remove(item)
                    else:
                        fn += 1
                fp += len(h_bag)

        prec = round(100.0 * tp / (tp + fp), 1) if (tp + fp) else None
        rec = round(100.0 * tp / (tp + fn), 1) if (tp + fn) else None
        f1 = round(200.0 * tp / (2 * tp + fp + fn), 1) if (2 * tp + fp + fn) else None
        stats[sym] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision_pct": prec,
            "recall_pct": rec,
            "f1_pct": f1,
        }
    return stats


def load_fleurs_raw(tsv_path: Path) -> list[dict]:
    """Load a FLEURS split via `fleurs.load_split()` preserving raw punctuated transcripts."""
    clips = fleurs.load_split(str(tsv_path), "")
    rows = []
    for c in clips:
        raw = _clean_raw_ref(c["raw_text"])
        rows.append({
            "id": c["id"],
            "sentence_id": c["sentence_id"],
            "raw": raw,
            "norm": scoring.normalise(raw),
            "tsv_norm": c["text"],
            "duration": float(c["duration"]),
        })
    return rows


def bench_fleurs(label: str, tsv_path: Path, pred_path: Path | None = None) -> dict:
    rows = load_fleurs_raw(tsv_path)
    raw_map = {r["id"]: r for r in rows}

    # 1. Oracle benchmark across ALL recordings in TSV
    oracle_refs, oracle_lower, oracle_triv, oracle_after = [], [], [], []
    oracle_dur_s = 0.0
    fallbacks_oracle = 0
    drift_oracle = 0
    t0 = time.perf_counter()
    for item in rows:
        oracle_refs.append(item["raw"])
        oracle_lower.append(item["norm"])
        oracle_triv.append(_trivial_cap_period(item["norm"]))
        fmt, used_fb = formatting._format_utterance_core(item["norm"], language="sw")
        fallbacks_oracle += int(used_fb)
        if scoring.normalise(item["norm"]) != scoring.normalise(fmt):
            drift_oracle += 1
            raise AssertionError(f"Word-integrity violation on {item['id']}: {item['norm']!r} -> {fmt!r}")
        oracle_after.append(fmt)
        oracle_dur_s += item["duration"]
    oracle_ms = (time.perf_counter() - t0) * 1000.0

    o_edits_low, o_chars = _char_edits(oracle_refs, oracle_lower)
    o_edits_triv, _ = _char_edits(oracle_refs, oracle_triv)
    o_edits_fmt, _ = _char_edits(oracle_refs, oracle_after)

    # Deduplicated unique-prompt wins / ties / losses
    seen_prompts: dict[str, str] = {}
    for item in rows:
        seen_prompts.setdefault(item["raw"], item["norm"])

    u_refs, u_fmt = [], []
    vs_lower = {"wins": 0, "ties": 0, "losses": 0}
    vs_triv = {"wins": 0, "ties": 0, "losses": 0}
    for u_raw, u_norm in seen_prompts.items():
        fmt = formatting.format_utterance(u_norm, language="sw")
        triv = _trivial_cap_period(u_norm)
        u_refs.append(u_raw)
        u_fmt.append(fmt)
        e_low = _single_edits(u_raw, u_norm)
        e_triv = _single_edits(u_raw, triv)
        e_fmt = _single_edits(u_raw, fmt)
        vs_lower["wins" if e_fmt < e_low else ("losses" if e_fmt > e_low else "ties")] += 1
        vs_triv["wins" if e_fmt < e_triv else ("losses" if e_fmt > e_triv else "ties")] += 1

    punct_stats = _punct_prf(u_refs, u_fmt)

    result: dict = {
        "dataset": label,
        "unique_prompts": len(seen_prompts),
        "oracle": {
            "recordings": len(oracle_refs),
            "unique_prompts": len(seen_prompts),
            "audio_min": round(oracle_dur_s / 60.0, 2),
            "raw_cer_lowercase": round(100.0 * o_edits_low / o_chars, 3),
            "raw_cer_trivial_cap_period": round(100.0 * o_edits_triv / o_chars, 3),
            "raw_cer_formatted": round(100.0 * o_edits_fmt / o_chars, 3),
            "raw_cer_delta_vs_lowercase": round(100.0 * (o_edits_fmt - o_edits_low) / o_chars, 3),
            "raw_cer_delta_vs_trivial": round(100.0 * (o_edits_fmt - o_edits_triv) / o_chars, 3),
            "char_edits_lowercase": o_edits_low,
            "char_edits_trivial_cap_period": o_edits_triv,
            "char_edits_formatted": o_edits_fmt,
            "char_edit_dist_saved_vs_lowercase": o_edits_low - o_edits_fmt,
            "char_edit_dist_saved_vs_trivial": o_edits_triv - o_edits_fmt,
            "char_edit_dist_saved_pct": round(100.0 * (o_edits_low - o_edits_fmt) / o_edits_low, 2),
            "char_edit_dist_saved_per_audio_min": round((o_edits_low - o_edits_fmt) / (oracle_dur_s / 60.0), 2),
            "prompt_outcomes_vs_lowercase": vs_lower,
            "prompt_outcomes_vs_trivial_cap_period": vs_triv,
            "unique_prompt_punct_prf": punct_stats,
            "format_fallbacks": fallbacks_oracle,
            "norm_drift_count": drift_oracle,
            "latency_ms": round(oracle_ms, 2),
        },
    }

    # 2. Real R-0044 ASR predictions -> raw punctuated references (when provided)
    if pred_path is not None and pred_path.is_file():
        preds = [json.loads(line) for line in open(pred_path, encoding="utf-8")]
        p_refs, p_lower, p_triv, p_after = [], [], [], []
        p_dur_s = 0.0
        fallbacks_pred = 0
        p_vs_lower = {"wins": 0, "ties": 0, "losses": 0}
        p_vs_triv = {"wins": 0, "ties": 0, "losses": 0}
        t1 = time.perf_counter()
        for p in preds:
            item = raw_map[p["id"]]
            hyp_raw = " ".join(str(p["hyp"]).split())
            hyp_fmt, used_fb = formatting._format_utterance_core(hyp_raw, language="sw")
            fallbacks_pred += int(used_fb)
            assert scoring.normalise(hyp_raw) == scoring.normalise(hyp_fmt), (
                f"Word-integrity violation on pred {p['id']}: {hyp_raw!r} -> {hyp_fmt!r}"
            )
            triv = _trivial_cap_period(hyp_raw)
            p_refs.append(item["raw"])
            p_lower.append(hyp_raw)
            p_triv.append(triv)
            p_after.append(hyp_fmt)
            p_dur_s += float(p["duration"])
            e_low = _single_edits(item["raw"], hyp_raw)
            e_triv = _single_edits(item["raw"], triv)
            e_fmt = _single_edits(item["raw"], hyp_fmt)
            p_vs_lower["wins" if e_fmt < e_low else ("losses" if e_fmt > e_low else "ties")] += 1
            p_vs_triv["wins" if e_fmt < e_triv else ("losses" if e_fmt > e_triv else "ties")] += 1
        pred_ms = (time.perf_counter() - t1) * 1000.0

        p_edits_low, p_chars = _char_edits(p_refs, p_lower)
        p_edits_triv, _ = _char_edits(p_refs, p_triv)
        p_edits_fmt, _ = _char_edits(p_refs, p_after)

        norm_refs = [p["text"] for p in preds]
        s_before = scoring.score(norm_refs, p_lower)
        s_after = scoring.score(norm_refs, p_after)
        assert s_before == s_after, f"Normalized score drifted: {s_before} vs {s_after}"

        result["r0044_asr"] = {
            "recordings": len(p_refs),
            "unique_prompts": len({raw_map[p["id"]]["raw"] for p in preds}),
            "audio_min": round(p_dur_s / 60.0, 2),
            "raw_cer_lowercase": round(100.0 * p_edits_low / p_chars, 3),
            "raw_cer_trivial_cap_period": round(100.0 * p_edits_triv / p_chars, 3),
            "raw_cer_formatted": round(100.0 * p_edits_fmt / p_chars, 3),
            "raw_cer_delta_vs_lowercase": round(100.0 * (p_edits_fmt - p_edits_low) / p_chars, 3),
            "raw_cer_delta_vs_trivial": round(100.0 * (p_edits_fmt - p_edits_triv) / p_chars, 3),
            "char_edit_dist_saved_vs_lowercase": p_edits_low - p_edits_fmt,
            "char_edit_dist_saved_vs_trivial": p_edits_triv - p_edits_fmt,
            "char_edit_dist_saved_per_audio_min": round((p_edits_low - p_edits_fmt) / (p_dur_s / 60.0), 2),
            "recording_outcomes_vs_lowercase": p_vs_lower,
            "recording_outcomes_vs_trivial_cap_period": p_vs_triv,
            "punct_prf": _punct_prf(p_refs, p_after),
            "norm_cer_before": round(s_before["cer"], 4),
            "norm_cer_after": round(s_after["cer"], 4),
            "norm_wer_before": round(s_before["wer"], 4),
            "norm_wer_after": round(s_after["wer"], 4),
            "norm_drift_pct": 0.0,
            "format_fallbacks": fallbacks_pred,
            "latency_ms": round(pred_ms, 2),
        }

    return result


def reconstruct_r0045_timeline(tsv_path: Path, target_s: float = 900.0, pause_s: float = 0.6) -> tuple[str, list[dict]]:
    """Reconstruct the exact 69-clip raw reference + speech intervals from `runs/R-0045/run_r0045.py::build_15min_wav`."""
    rows = [r for r in load_fleurs_raw(tsv_path) if r["duration"] <= 30.0]
    total = 0.0
    refs = []
    intervals = []
    for r in rows:
        if total >= target_s:
            break
        start = round(total, 3)
        end = round(total + r["duration"], 3)
        refs.append(r["raw"])
        intervals.append({"id": r["id"], "start": start, "end": end})
        total += r["duration"] + pause_s
    return " ".join(refs), intervals


def simulate_r0045_vad_spans(segs: list[dict], clip_intervals: list[dict]) -> dict[int, list[dict]]:
    """Intersect `build_15min_wav`'s exact clip speech intervals with each Studio SRT cue to simulate live VAD sub-spans."""
    spans_by_index: dict[int, list[dict]] = {}
    for idx, seg in enumerate(segs):
        s0, s1 = float(seg["start"]), float(seg["end"])
        sub = []
        for iv in clip_intervals:
            ov0 = max(s0, iv["start"])
            ov1 = min(s1, iv["end"])
            if ov1 - ov0 >= 0.25:
                sub.append({"start": round(ov0, 3), "end": round(ov1, 3)})
        if sub:
            spans_by_index[idx] = sub
    return spans_by_index


def parse_srt(path: Path) -> list[dict]:
    def to_sec(ts: str) -> float:
        h, m, rest = ts.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    blocks = [b.strip().splitlines() for b in path.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
    segs = []
    for b in blocks:
        idx = int(b[0])
        t0, t1 = [to_sec(x.strip()) for x in b[1].split("-->")]
        txt = " ".join(b[2:]).strip()
        segs.append({"index": idx, "start": round(t0, 3), "end": round(t1, 3), "text": txt})
    return segs


def _eval_r0045_variant(
    r45_segs: list[dict],
    r45_ref_raw: str,
    *,
    spans_by_index: dict[int, list[dict]] | None = None,
) -> dict:
    t0 = time.perf_counter()
    fmt = formatting.format_segments(
        r45_segs,
        language="sw",
        format_mode="captions",
        spans_by_index=spans_by_index,
        segmentation_mode="segments",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fallbacks = sum(1 for s in fmt if s.get("format_fallback"))
    for s in fmt:
        assert scoring.normalise(s["raw_text"]) == scoring.normalise(s["text"])

    hyp_raw = " ".join(s["raw_text"] for s in fmt)
    hyp_fmt = " ".join(s["text"] for s in fmt)
    edits_b, ref_chars = _char_edits([r45_ref_raw], [hyp_raw])
    edits_a, _ = _char_edits([r45_ref_raw], [hyp_fmt])
    sent_ends = sum(1 for s in fmt if s["text"].endswith((".", "?")))
    internal_breaks = sum(
        len(re.findall(r"[.?]\s+[A-Z]", s["text"]))
        for s in fmt
    )
    out = {
        "studio_cues": len(fmt),
        "audio_seconds": 903.0,
        "latency_ms": round(elapsed_ms, 3),
        "whole_transcript_raw_cer_before": round(100.0 * edits_b / ref_chars, 3),
        "whole_transcript_raw_cer_after": round(100.0 * edits_a / ref_chars, 3),
        "whole_transcript_raw_cer_delta": round(100.0 * (edits_a - edits_b) / ref_chars, 3),
        "char_edit_dist_saved": edits_b - edits_a,
        "char_edit_dist_saved_per_audio_min": round((edits_b - edits_a) / (903.0 / 60.0), 2),
        "sentence_terminating_cues": sent_ends,
        "mid_sentence_continuation_cues": len(fmt) - sent_ends,
        "internal_sentence_breaks_inserted": internal_breaks,
        "format_fallbacks": fallbacks,
        "norm_drift_pct": 0.0,
    }
    if spans_by_index is not None:
        out["cues_with_multi_spans"] = sum(1 for v in spans_by_index.values() if len(v) >= 2)
    return out


def main() -> None:
    xh_dev_tsv = ROOT / "data/fleurs_xh_za/dev.tsv"
    zu_dev_tsv = ROOT / "data/fleurs_zu_za/dev.tsv"
    xh_test_tsv = ROOT / "data/fleurs_xh_za/test.tsv"
    zu_test_tsv = ROOT / "data/fleurs_zu_za/test.tsv"

    report: dict = {
        "calibration_provenance": (
            "Statistical tables in src/formatting_tables.py are derived strictly from FLEURS xh_za + zu_za "
            "train.tsv via src/calibrate_formatting.py. Rules and thresholds are tuned only on dev.tsv "
            "(zero prompt overlap with train or test); test.tsv is held-out blind evaluation."
        ),
    }

    if xh_dev_tsv.is_file():
        report["fleurs_dev_xh"] = bench_fleurs("FLEURS xh_za dev (tuning)", xh_dev_tsv)
    if zu_dev_tsv.is_file():
        report["fleurs_dev_zu"] = bench_fleurs("FLEURS zu_za dev (tuning)", zu_dev_tsv)

    report["fleurs_test_xh"] = bench_fleurs(
        "FLEURS xh_za test (held-out)",
        xh_test_tsv,
        ROOT / "runs/R-0044/gpu_fp16_beam5/eval_fleurs/predictions.jsonl",
    )
    report["fleurs_test_zu"] = bench_fleurs(
        "FLEURS zu_za test (held-out)",
        zu_test_tsv,
        ROOT / "runs/R-0044/gpu_fp16_beam5/eval_fleurs_zul/predictions.jsonl",
    )

    # R-0045 15-min Studio rehearsal (143 cues across 69 joined FLEURS xh_za clips)
    r45_segs = parse_srt(ROOT / "runs/R-0045/studio_rehearsal/rehearsal.srt")
    r45_ref_raw, r45_clip_intervals = reconstruct_r0045_timeline(xh_test_tsv)
    r45_sim_spans = simulate_r0045_vad_spans(r45_segs, r45_clip_intervals)
    report["r0045_studio_rehearsal"] = {
        "source_clips_joined": len(r45_clip_intervals),
        "srt_only": _eval_r0045_variant(r45_segs, r45_ref_raw, spans_by_index=None),
        "with_simulated_vad_spans": _eval_r0045_variant(r45_segs, r45_ref_raw, spans_by_index=r45_sim_spans),
    }

    # R-0046 founder's uncut trilingual clip (regression fixture)
    r46 = json.loads((ROOT / "runs/R-0046/comparison.json").read_text(encoding="utf-8"))
    r46_segs = r46["thetha_r0044_int8"]["segments"]
    t0 = time.perf_counter()
    r46_fmt = formatting.format_segments(r46_segs, language="sw", format_mode="captions")
    r46_ms = (time.perf_counter() - t0) * 1000.0
    for s in r46_fmt:
        assert scoring.normalise(s["raw_text"]) == scoring.normalise(s["text"])
    report["r0046_founder_fixture"] = {
        "latency_ms": round(r46_ms, 3),
        "before": [s["raw_text"] for s in r46_fmt],
        "after": [s["text"] for s in r46_fmt],
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
