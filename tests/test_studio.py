"""Unit tests for Thetha Studio (src/studio.py): SRT/VTT/TXT formatting, VAD cue grouping, and HTTP API."""
import hashlib
import hmac
import http.client
import json
import os
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import live  # noqa: E402
import studio  # noqa: E402


class StudioFormattingTests(unittest.TestCase):
    def test_time_formatters(self):
        self.assertEqual(studio.fmt_srt_time(0.0), "00:00:00,000")
        self.assertEqual(studio.fmt_srt_time(65.432), "00:01:05,432")
        self.assertEqual(studio.fmt_srt_time(3661.5), "01:01:01,500")
        self.assertEqual(studio.fmt_vtt_time(65.432), "00:01:05.432")
        self.assertEqual(studio.fmt_clock(65.4), "01:05")
        self.assertEqual(studio.fmt_clock(3661.0), "01:01:01")

    def test_srt_vtt_txt_exports(self):
        segs = [
            {"index": 1, "start": 0.4, "end": 4.2, "text": "molo bhuti ndicela uku-check i-balance yam"},
            {"index": 2, "start": 5.0, "end": 8.5, "text": ""},
            {"index": 3, "start": 9.1, "end": 12.6, "text": "enkosi kakhulu"},
        ]
        srt = studio.build_srt(segs)
        self.assertIn("1\n00:00:00,400 --> 00:00:04,200\nmolo bhuti ndicela uku-check i-balance yam", srt)
        self.assertIn("2\n00:00:09,100 --> 00:00:12,600\nenkosi kakhulu", srt)
        vtt = studio.build_vtt(segs)
        self.assertTrue(vtt.startswith("WEBVTT\n\n"))
        self.assertIn("00:00:00.400 --> 00:00:04.200", vtt)
        txt = studio.build_transcript_txt(segs)
        self.assertIn("[00:00 - 00:04] molo bhuti ndicela uku-check i-balance yam", txt)
        self.assertIn("[00:09 - 00:13] enkosi kakhulu", txt)

    def test_wrap_caption_never_breaks_hyphenated_nguni_words(self):
        line = "Izaziso zenziwa ngenqwaba yamalwimi njenge-Spanish, isiNgesi, isi-French."
        wrapped = studio.wrap_caption(line, width=42)
        self.assertNotIn("njenge-\nSpanish", wrapped)
        self.assertIn("njenge-Spanish,", wrapped)
        for row in wrapped.splitlines():
            self.assertLessEqual(len(row), 42)

    def test_wrap_caption_edge_cases_and_exact_col42_and_overlong_token(self):
        # (a) Restored Nguni hyphens never split across lines
        hyph = "Abantu bathetha ngesiXhosa, njenge-Spanish ne-Afrika."
        self.assertNotIn("njenge-\nSpanish", studio.wrap_caption(hyph, width=42))
        # (b) Punctuation landing at EXACTLY column 42 stays on line 1; column 43 wraps whole word+punct
        exact42 = ("a" * 35) + " ekapa."  # 35 + 1 + 6 = 42
        self.assertEqual(studio.wrap_caption(exact42, width=42), exact42)
        over43 = ("a" * 36) + " ekapa."   # 36 + 1 + 6 = 43
        self.assertEqual(studio.wrap_caption(over43, width=42), ("a" * 36) + "\nekapa.")
        # (c) Overlong single token (> 42 chars) stays intact on its own line
        huge = "ngokungathandabuzekiyo-ngokugqibeleleyo-eKapa."
        self.assertGreater(len(huge), 42)
        self.assertEqual(studio.wrap_caption(f"Molo {huge} enkosi", width=42), f"Molo\n{huge}\nenkosi")

    def test_whatsapp_send_text_chunks_long_messages_cleanly(self):
        # <= 4000 chars -> single request, exact body preserved
        short_msg = "Molo eKapa." * 100
        self.assertLessEqual(len(short_msg), 4000)
        sent_bodies = []

        class FakeResp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass

        def fake_urlopen(req, timeout=20):
            sent_bodies.append(json.loads(req.data.decode("utf-8"))["text"]["body"])
            return FakeResp()

        with mock.patch.object(studio.urllib.request, "urlopen", side_effect=fake_urlopen):
            st = studio._whatsapp_send_text("pid", "tok", "27820001111", short_msg)
        self.assertEqual(st, 200)
        self.assertEqual(sent_bodies, [short_msg])

        # > 4000 chars with sentences & paragraphs -> multiple sequential <= 4000-char chunks, zero dropped text
        sent_bodies.clear()
        sentences = [f"Isivakalisi senombolo {i} eMzantsi Afrika siyacaca kakuhle." for i in range(180)]
        long_msg = "*Thetha Transcript (600s):*\n" + " ".join(sentences)
        self.assertGreater(len(long_msg), 8500)
        with mock.patch.object(studio.urllib.request, "urlopen", side_effect=fake_urlopen):
            st2 = studio._whatsapp_send_text("pid", "tok", "27820001111", long_msg)
        self.assertEqual(st2, 200)
        self.assertGreaterEqual(len(sent_bodies), 3)
        for chunk in sent_bodies:
            self.assertGreater(len(chunk), 0)
            self.assertLessEqual(len(chunk), 4000)
        # Every sentence (including the final tail sentence!) must survive intact
        rejoined = " ".join(sent_bodies)
        self.assertIn("Isivakalisi senombolo 0 eMzantsi Afrika siyacaca kakuhle.", rejoined)
        self.assertIn("Isivakalisi senombolo 179 eMzantsi Afrika siyacaca kakuhle.", rejoined)
        # Non-final chunks should end cleanly on sentence boundary '.'
        for chunk in sent_bodies[:-1]:
            self.assertTrue(chunk.endswith("."), f"expected clean sentence split, got tail: {chunk[-40:]!r}")

        # Overlong unbroken token (> 4000 chars) still splits without losing characters
        unbroken = "x" * 4500
        parts = studio.split_whatsapp_chunks(unbroken, max_chars=4000)
        self.assertEqual([len(p) for p in parts], [4000, 500])
        self.assertEqual("".join(parts), unbroken)

    def test_group_vad_spans_splits_on_gap_and_duration(self):
        sr = 16000
        stamps = [
            {"start": 0 * sr, "end": 3 * sr},
            {"start": int(3.5 * sr), "end": 6 * sr},   # gap 0.5s, joined 6s <= 8s -> same cue
            {"start": int(8.0 * sr), "end": 11 * sr},  # gap 2.0s > 1.2s -> new cue
            {"start": int(11.4 * sr), "end": 17 * sr}, # joined 9s > 8s -> new cue
        ]
        groups = studio.group_vad_spans(stamps, sr=sr, max_segment_s=8.0, max_gap_s=1.2)
        self.assertEqual(len(groups), 3)
        self.assertEqual((groups[0]["start"], groups[0]["end"]), (0.0, 6.0))
        self.assertEqual((groups[1]["start"], groups[1]["end"]), (8.0, 11.0))
        self.assertEqual((groups[2]["start"], groups[2]["end"]), (11.4, 17.0))

    def test_transcribe_studio_formats_by_default_and_supports_raw(self):
        pieces = [
            {
                "start": 0.2, "end": 4.0, "audio": np.zeros(16000, dtype=np.float32),
                "spans": [{"start": 0.2, "end": 4.0}],
            },
            {
                "start": 5.5, "end": 9.0, "audio": np.zeros(16000, dtype=np.float32),
                "spans": [{"start": 5.5, "end": 9.0}],
            },
        ]
        decoded = iter([
            ("molweni ndithetha isixhosa ekapa", 0.3, False),
            ("hello there i am testing kwi anc ngo 2026", 0.4, False),
        ])
        with mock.patch.object(live, "model", return_value=(None, None)), \
             mock.patch.object(studio, "timed_speech_segments", return_value=pieces), \
             mock.patch.object(studio, "decode_one_piece", side_effect=lambda *a, **k: next(decoded)):
            res = studio.transcribe_studio(np.zeros(16000 * 9, dtype=np.float32), "R-0044-int8")
        self.assertEqual(res["format"], "captions")
        self.assertEqual(res["segments"][0]["text"], "Molweni, ndithetha isiXhosa eKapa.")
        self.assertEqual(res["segments"][0]["raw_text"], "molweni ndithetha isixhosa ekapa")
        self.assertEqual(res["segments"][1]["text"], "Hello there, I am testing kwi-ANC ngo-2026.")
        self.assertEqual(res["segments"][1]["raw_text"], "hello there i am testing kwi anc ngo 2026")
        self.assertEqual(res["raw_text"], "molweni ndithetha isixhosa ekapa hello there i am testing kwi anc ngo 2026")
        self.assertIn("Molweni, ndithetha isiXhosa eKapa.", res["srt"])

        decoded_raw = iter([
            ("molweni ndithetha isixhosa ekapa", 0.3, False),
            ("hello there i am testing kwi anc ngo 2026", 0.4, False),
        ])
        with mock.patch.object(live, "model", return_value=(None, None)), \
             mock.patch.object(studio, "timed_speech_segments", return_value=pieces), \
             mock.patch.object(studio, "decode_one_piece", side_effect=lambda *a, **k: next(decoded_raw)):
            res_raw = studio.transcribe_studio(np.zeros(16000 * 9, dtype=np.float32), "R-0044-int8", format_mode="raw")
        self.assertEqual(res_raw["format"], "raw")
        self.assertEqual(res_raw["segments"][0]["text"], "molweni ndithetha isixhosa ekapa")
        self.assertEqual(res_raw["segments"][0]["formatted_text"], "Molweni, ndithetha isiXhosa eKapa.")
        self.assertEqual(res_raw["formatted_text"], "Molweni, ndithetha isiXhosa eKapa. Hello there, I am testing kwi-ANC ngo-2026.")
        self.assertEqual(res_raw["format_fallbacks"], 0)
        self.assertEqual(res_raw["text"], res_raw["raw_text"])


class StudioHttpTests(unittest.TestCase):
    def setUp(self):
        self.orig_offered = list(live.offered)
        live.offered[:] = ["R-0041-int8"]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), studio.StudioHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        live.offered[:] = self.orig_offered

    def test_health_models_and_whatsapp_verify(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port)
        conn.request("GET", "/health")
        r = conn.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(r.read())["models"], ["R-0041-int8"])

        with mock.patch.dict(os.environ, {"WHATSAPP_VERIFY_TOKEN": "secret-token"}):
            conn.request("GET", "/webhook/whatsapp?hub.mode=subscribe&hub.verify_token=secret-token&hub.challenge=12345")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(r.read().decode(), "12345")

            conn.request("GET", "/webhook/whatsapp?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=12345")
            r = conn.getresponse()
            self.assertEqual(r.status, 403)
            r.read()
        conn.close()

    def test_transcribe_endpoint_returns_segments_and_exports(self):
        fake_res = {
            "id": "20261208-140000-000000", "model": "R-0041-int8", "language": "sw", "mode": "segments",
            "audio_seconds": 4.0, "compute_seconds": 0.5, "fallbacks": 0,
            "text": "molo cape town",
            "segments": [{"index": 1, "start": 0.2, "end": 3.8, "text": "molo cape town"}],
            "srt": "1\n00:00:00,200 --> 00:00:03,800\nmolo cape town\n",
            "vtt": "WEBVTT\n\n00:00:00.200 --> 00:00:03.800\nmolo cape town\n",
            "transcript_txt": "[00:00 - 00:04] molo cape town\n",
        }
        with mock.patch.object(live, "decode", return_value=np.zeros(16000 * 4, dtype=np.float32)), \
             mock.patch.object(studio, "transcribe_studio", return_value=fake_res):
            conn = http.client.HTTPConnection("127.0.0.1", self.port)
            conn.request("POST", "/api/v1/transcribe?model=R-0041-int8&mode=segments&language=sw", body=b"fake")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            data = json.loads(r.read())
            self.assertEqual(data["text"], "molo cape town")
            self.assertIn("00:00:00,200 --> 00:00:03,800", data["srt"])
            self.assertTrue(data["vtt"].startswith("WEBVTT"))
            conn.close()

    def test_transcribe_endpoint_parses_and_validates_format_param(self):
        seen_calls = []

        def fake_transcribe(audio, name, **kw):
            seen_calls.append(kw)
            fmt = kw.get("format_mode", "captions")
            txt = "Molo, Cape Town." if fmt == "captions" else "molo cape town"
            return {
                "id": "1", "model": name, "language": "sw", "mode": "segments", "format": fmt,
                "audio_seconds": 2.0, "compute_seconds": 0.1, "fallbacks": 0,
                "text": txt, "raw_text": "molo cape town",
                "segments": [{"index": 1, "start": 0.0, "end": 2.0, "text": txt, "raw_text": "molo cape town"}],
                "srt": "", "vtt": "WEBVTT\n\n", "transcript_txt": "",
            }

        with mock.patch.object(live, "decode", return_value=np.zeros(16000 * 2, dtype=np.float32)), \
             mock.patch.object(studio, "transcribe_studio", side_effect=fake_transcribe):
            conn = http.client.HTTPConnection("127.0.0.1", self.port)
            # Omitted ?format= preserves pre-existing 'raw' API default for external callers
            conn.request("POST", "/api/v1/transcribe?model=R-0041-int8", body=b"x")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read())["format"], "raw")

            conn.request("POST", "/api/v1/transcribe?model=R-0041-int8&format=captions", body=b"x")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            d = json.loads(r.read())
            self.assertEqual(d["format"], "captions")
            self.assertEqual(d["text"], "Molo, Cape Town.")

            conn.request("POST", "/api/v1/transcribe?model=R-0041-int8&format=0", body=b"x")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read())["format"], "raw")

            conn.request("POST", "/api/v1/transcribe?model=R-0041-int8&format=smart", body=b"x")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read())["format"], "captions")

            conn.request("POST", "/api/v1/transcribe?model=R-0041-int8&format=invalid", body=b"x")
            r = conn.getresponse()
            self.assertEqual(r.status, 400)
            r.read()
            conn.close()
        self.assertEqual([c["format_mode"] for c in seen_calls], ["raw", "captions", "raw", "captions"])

    def test_whatsapp_audio_message_uses_formatted_captions_explicitly(self):
        env = {
            "WHATSAPP_ACCESS_TOKEN": "tok",
            "WHATSAPP_PHONE_NUMBER_ID": "123",
            "WHATSAPP_APP_SECRET": "app-secret-key",
        }
        payload = json.dumps({
            "entry": [{"changes": [{"value": {"messages": [{"type": "audio", "from": "27820001111", "audio": {"id": "m1"}}]}}]}]
        }).encode("utf-8")
        good_sig = "sha256=" + hmac.new(b"app-secret-key", payload, hashlib.sha256).hexdigest()
        seen_kw = {}
        sent_msgs = []

        def fake_transcribe(audio, name, **kw):
            seen_kw.update(kw)
            return {"audio_seconds": 3.2, "text": "Molweni, ndithetha isiXhosa."}

        with mock.patch.dict(os.environ, env), \
             mock.patch.object(studio, "_whatsapp_fetch_media", return_value=b"ogg"), \
             mock.patch.object(live, "decode", return_value=np.zeros(16000 * 3, dtype=np.float32)), \
             mock.patch.object(studio, "transcribe_studio", side_effect=fake_transcribe), \
             mock.patch.object(studio, "_whatsapp_send_text", side_effect=lambda *a: sent_msgs.append(a) or 200):
            conn = http.client.HTTPConnection("127.0.0.1", self.port)
            conn.request("POST", "/webhook/whatsapp", body=payload, headers={"X-Hub-Signature-256": good_sig})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read()), {"ok": True, "handled": 1})
            conn.close()
        self.assertEqual(seen_kw["format_mode"], "captions")
        self.assertIn("Molweni, ndithetha isiXhosa.", sent_msgs[0][3])

    def test_whatsapp_post_requires_valid_hmac_signature(self):
        env = {
            "WHATSAPP_ACCESS_TOKEN": "tok",
            "WHATSAPP_PHONE_NUMBER_ID": "123",
            "WHATSAPP_APP_SECRET": "app-secret-key",
        }
        payload = json.dumps({"entry": []}).encode("utf-8")
        good_sig = "sha256=" + hmac.new(b"app-secret-key", payload, hashlib.sha256).hexdigest()
        with mock.patch.dict(os.environ, env):
            conn = http.client.HTTPConnection("127.0.0.1", self.port)
            conn.request("POST", "/webhook/whatsapp", body=payload, headers={"X-Hub-Signature-256": "sha256=deadbeef"})
            r = conn.getresponse()
            self.assertEqual(r.status, 403)
            r.read()

            conn.request("POST", "/webhook/whatsapp", body=payload, headers={"X-Hub-Signature-256": good_sig})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read()), {"ok": True, "handled": 0})
            conn.close()


class StudioAutoDownloadTests(unittest.TestCase):
    def test_ensure_model_skips_when_already_present(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            m_dir = Path(tmp) / "R-0044-int8"
            m_dir.mkdir()
            (m_dir / "model.bin").write_bytes(b"ok")
            called = []
            ok = studio.ensure_model("R-0044-int8", models_dir=tmp, snapshot_fn=lambda **kw: called.append(kw))
            self.assertTrue(ok)
            self.assertEqual(called, [])

    def test_ensure_model_downloads_known_model_and_copies_model_bin_last(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snap"
            ct2 = snap_dir / "ct2-int8"
            ct2.mkdir(parents=True)
            (ct2 / "config.json").write_text('{"ok": true}', encoding="utf-8")
            (ct2 / "tokenizer.json").write_text("{}", encoding="utf-8")
            (ct2 / "model.bin").write_bytes(b"weights")

            models_dir = Path(tmp) / "models"
            seen = {}

            def fake_snap(**kw):
                seen.update(kw)
                return str(snap_dir)

            ok = studio.ensure_model("R-0044-int8", models_dir=str(models_dir), snapshot_fn=fake_snap)
            self.assertTrue(ok)
            self.assertEqual(seen["repo_id"], "Ntlakanipho/thetha-nguni-medium")
            self.assertEqual(seen["revision"], "R-0044")
            self.assertEqual(seen["allow_patterns"], ["ct2-int8/*"])
            self.assertTrue((models_dir / "R-0044-int8" / "model.bin").is_file())
            self.assertTrue((models_dir / "R-0044-int8" / "config.json").is_file())

    def test_ensure_model_returns_false_for_unknown_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(studio.ensure_model("R-9999-unknown", models_dir=tmp))


if __name__ == "__main__":
    unittest.main()
