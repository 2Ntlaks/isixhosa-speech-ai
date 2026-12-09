"""R-0035 recipe options in src/train.py: the pure helpers (no model, no data files).

The heavier checks were run by hand on the laptop with whisper-tiny and tests/fixture_data.py (see runs/R-0035/run.md):
old vs new train.py with default flags gave bit-identical weights and logs; the recipe options ran end to end.
"""
import argparse
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("USE_TF", "0")  # a laptop with TensorFlow/Keras 3 installed breaks transformers 4.46 otherwise
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train  # noqa: E402


def args(**kw):
    base = dict(epochs=None, max_steps=4000, batch_size=8, grad_accum=4, eval_every=1000)
    return argparse.Namespace(**{**base, **kw})


class Steps(unittest.TestCase):
    def test_default_is_max_steps(self):
        self.assertEqual(train.steps_for(args(), 98663), 4000)

    def test_epochs_round_up_to_a_whole_evaluation(self):
        # R-0029's data: 98,663 clips at 32 per step = 3,083.2 steps per epoch
        self.assertEqual(train.steps_for(args(epochs=2.5), 98663), 8000)  # 7,708 -> 8,000 (2.59 epochs)
        self.assertEqual(train.steps_for(args(epochs=2.9), 98663), 9000)  # 8,941 -> 9,000
        self.assertEqual(train.steps_for(args(epochs=0.001), 98663), 1000)


class Selection(unittest.TestCase):
    def test_auto_is_the_old_rule(self):
        self.assertEqual(train.selection_metric("auto", ["nchlt"]), ("cer", None))
        self.assertEqual(train.selection_metric("auto", ["nchlt", "fleurs"]), ("nchlt_cer", None))
        self.assertEqual(train.selection_metric("auto", ["nchlt", "fleurs", "soapies"]), ("soapies_cer", None))
        self.assertEqual(train.selection_metric("auto", ["nchlt", "fleurs", "swivuriso"]), ("nchlt_cer", None))

    def test_combined(self):
        self.assertEqual(train.selection_metric("swivuriso+fleurs", ["nchlt", "fleurs", "swivuriso"]),
                         ("combined_cer", ("swivuriso", "fleurs")))
        with self.assertRaises(SystemExit):
            train.selection_metric("swivuriso+fleurs", ["nchlt", "fleurs"])
        with self.assertRaises(SystemExit):
            train.selection_metric("soapies", ["nchlt", "fleurs"])

    def test_combined_trainer_adds_the_mean_only_on_the_all_sets_call(self):
        t = object.__new__(train.CombinedTrainer)
        t.combine = ("swivuriso", "fleurs")
        logged = []
        t.log = logged.append
        parent = {"eval_nchlt_cer": 3.0, "eval_swivuriso_cer": 4.0, "eval_fleurs_cer": 7.0}
        orig = train.Seq2SeqTrainer.evaluate
        train.Seq2SeqTrainer.evaluate = lambda self, *a, **k: dict(parent)
        try:
            self.assertEqual(t.evaluate()["eval_combined_cer"], 5.5)
            self.assertNotIn("eval_combined_cer", t.evaluate(metric_key_prefix="eval_fleurs"))
        finally:
            train.Seq2SeqTrainer.evaluate = orig
        self.assertEqual(logged, [{"eval_combined_cer": 5.5}])


class DevSample(unittest.TestCase):
    def clips(self):
        out = []
        for s, (n_free, n_read) in enumerate([(30, 30), (3, 40), (40, 2), (0, 10)]):
            out += [{"id": f"s{s}u{i}", "speaker": f"s{s}", "type": "unscripted"} for i in range(n_free)]
            out += [{"id": f"s{s}r{i}", "speaker": f"s{s}", "type": "scripted"} for i in range(n_read)]
        return out

    def test_stratified_by_speaker_and_type(self):
        got = train.swivuriso_dev_sample(self.clips(), 22, 42)
        per = {}
        for c in got:
            per.setdefault(c["speaker"], {"unscripted": 0, "scripted": 0})[c["type"]] += 1
        self.assertEqual(per["s0"], {"unscripted": 11, "scripted": 11})
        self.assertEqual(per["s1"], {"unscripted": 3, "scripted": 19})   # few unscripted: topped up with scripted
        self.assertEqual(per["s2"], {"unscripted": 20, "scripted": 2})   # few scripted: topped up with unscripted
        self.assertEqual(per["s3"], {"unscripted": 0, "scripted": 10})   # small speaker: all of it
        self.assertEqual(got, train.swivuriso_dev_sample(self.clips(), 22, 42))  # seeded
        self.assertEqual([c["id"] for c in got], sorted(c["id"] for c in got))


class CodeSwitchingHelpers(unittest.TestCase):
    def test_selection_soapies_swivuriso_fleurs(self):
        self.assertEqual(
            train.selection_metric("soapies+swivuriso+fleurs", ["nchlt", "fleurs", "swivuriso", "soapies"]),
            ("combined_cer", ("soapies", "swivuriso", "fleurs")),
        )
        with self.assertRaises(SystemExit):
            train.selection_metric("soapies+swivuriso+fleurs", ["nchlt", "fleurs", "swivuriso"])
        self.assertEqual(
            train.selection_metric("nguni", ["nchlt", "fleurs", "fleurs_zul", "swivuriso"]),
            ("combined_cer", ("fleurs_zul", "swivuriso", "fleurs")),
        )
        with self.assertRaises(SystemExit):
            train.selection_metric("nguni", ["nchlt", "fleurs", "swivuriso"])
        self.assertEqual(
            train.selection_metric("nguni_full", ["nchlt", "fleurs", "fleurs_zul", "swivuriso", "swivuriso_zul"]),
            ("combined_cer", ("swivuriso_zul", "fleurs_zul", "swivuriso", "fleurs")),
        )
        with self.assertRaises(SystemExit):
            train.selection_metric("nguni_full", ["nchlt", "fleurs", "fleurs_zul", "swivuriso"])

    def test_take_disjoint_hours(self):
        clips = [{"id": f"c{i}", "duration": 360.0} for i in range(20)]  # 0.1 h each = 2.0 h total
        a, b = train.take_disjoint_hours(clips, 0.5, 0.7, seed=42)
        self.assertEqual([c["id"] for c in a], [c["id"] for c in train.take_hours(clips, 0.5, seed=42)])
        self.assertEqual(len(a), 5)
        self.assertEqual(len(b), 7)
        self.assertFalse({c["id"] for c in a} & {c["id"] for c in b})

    def test_match_rms_and_fade_edges(self):
        import numpy as np
        quiet = np.full(1000, 0.05, dtype=np.float32)
        loud = train.match_rms(quiet, 0.2)
        self.assertAlmostEqual(float(np.sqrt(np.mean(loud * loud))), 0.2, places=3)
        # peak-limited
        hot = train.match_rms(np.full(1000, 0.5, dtype=np.float32), 2.0)
        self.assertLessEqual(float(np.max(np.abs(hot))), 0.981)
        # fade edges zeroes first/last sample and leaves middle intact
        faded = train.fade_edges(np.ones(1000, dtype=np.float32), fade_samples=160)
        self.assertAlmostEqual(float(faded[0]), 0.0, places=5)
        self.assertAlmostEqual(float(faded[-1]), 0.0, places=5)
        self.assertAlmostEqual(float(faded[500]), 1.0, places=5)

    def test_stitch_rms_match_patterns_and_limits(self):
        xho = [{"id": f"x{i}", "path": f"x{i}.wav", "duration": 3.0, "text": f"molo {i}"} for i in range(10)]
        eng = [{"id": f"e{i}", "path": f"e{i}.wav", "duration": 3.0, "text": f"hello world {i}"} for i in range(10)]
        fake_tok = lambda text, add_special_tokens=False: argparse.Namespace(input_ids=text.split())
        out = train.stitch(xho, eng, 80, seed=7, max_seconds=12.0, rms_match=True, tokenizer=fake_tok, max_tokens=10)
        self.assertEqual(len(out), 80)
        self.assertEqual({c["pattern"] for c in out}, {"xe", "ex", "xex", "exe"})
        for c in out:
            self.assertTrue(c["rms_match"])
            self.assertLessEqual(c["duration"], 12.0)
            self.assertTrue(all(0.03 <= g <= 0.20 for g in c["gaps"]))
            self.assertLessEqual(len(c["text"].split()), 10)


if __name__ == "__main__":
    unittest.main()
