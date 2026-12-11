"""Unit tests for the offline Thetha Studio caption formatter (src/formatting.py)."""
import json
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import formatting  # noqa: E402
import scoring  # noqa: E402


class FormattingRulesTests(unittest.TestCase):
    def assertFormat(self, raw, expected, *, language="sw", **kw):
        got = formatting.format_utterance(raw, language=language, **kw)
        self.assertEqual(got, expected)
        self.assertEqual(
            scoring.normalise(raw),
            scoring.normalise(got),
            f"scoring.normalise() drifted: {raw!r} -> {got!r}",
        )

    def test_format_mode_parsing(self):
        for val in ("captions", "smart", "formatted", "1", "true", True, None):
            self.assertEqual(formatting.normalize_format_mode(val), "captions")
        for val in ("raw", "0", "false", "none", False):
            self.assertEqual(formatting.normalize_format_mode(val), "raw")
        with self.assertRaises(ValueError):
            formatting.normalize_format_mode("bogus")

    def test_nguni_prefix_number_hyphenation(self):
        self.assertFormat("kwenzeka ka 2009 e afrika", "Kwenzeka ka-2009 e-Afrika.")
        self.assertFormat("ngo 2026 siya phambili", "Ngo-2026 siya phambili.")
        self.assertFormat("amalungu lama 11 ekapa", "Amalungu lama-11 eKapa.")
        self.assertFormat("emizuzwini eziyi 10", "Emizuzwini eziyi-10.")
        self.assertFormat("abantu abangu 20", "Abantu abangu-20.")
        # Pure English numbers must NOT get Nguni hyphens
        self.assertFormat("it happened in 2009 with no 5 left", "It happened in 2009 with no 5 left.")
        # Mixed-language English age/unit/time/currency phrases must NOT collide (Soapies ANDILE_12-10-26_261)
        self.assertFormat("ndibone i 15 year old boy ekapa", "Ndibone i 15 year old boy eKapa.")
        self.assertFormat("she is i 15 year old girl", "She is i 15 year old girl.")
        self.assertFormat("it cost i 100 rand at shoprite", "It cost i 100 rand at Shoprite.")
        self.assertFormat("we waited e 3 hours with no 5 bucks left", "We waited e 3 hours with no 5 bucks left.")
        self.assertFormat("kufike u 20 percent ngo 10 am", "Kufike u 20 percent ngo 10 am.")
        # Score / range between two numbers must NOT hyphenate `ku`
        self.assertFormat("isikoro sibe ngu 21 ku 20", "Isikoro sibe ngu-21 ku 20.")

    def test_nguni_internal_capitals_and_sa_proper_nouns(self):
        self.assertFormat(
            "isixhosa nesizulu zithethwa emzantsi afrika",
            "IsiXhosa nesiZulu zithethwa eMzantsi Afrika.",
        )
        self.assertFormat(
            "ndithetha isixhosa isizulu isingesi isingisi isibhulu nesisuthu",
            "Ndithetha isiXhosa isiZulu isiNgesi isiNgisi isiBhulu nesiSuthu.",
        )
        self.assertFormat(
            "sisebenza ekapa egoli ethekwini ebhayi emonti epitoli nakwa kwazulu natal",
            "Sisebenza eKapa eGoli eThekwini eBhayi eMonti ePitoli nakwa KwaZulu-Natal.",
        )
        self.assertFormat(
            "umzantsi afrika iningizimu afrika kwazulu natal cape town johannesburg bellville",
            "UMzantsi Afrika iNingizimu Afrika KwaZulu-Natal Cape Town Johannesburg Bellville.",
        )
        self.assertFormat(
            "sabc cput anc mdda sadilar pmg popia whatsapp",
            "SABC CPUT ANC MDDA SADiLaR PMG POPIA WhatsApp.",
        )
        self.assertFormat(
            "siya kwi anc ngo 2026 e kapa ngolwesithathu kujulayi",
            "Siya kwi-ANC ngo-2026 e-Kapa ngoLwesithathu kuJulayi.",
        )
        # Sentence-initial internal capitals keep BOTH first letter and stem initial uppercase
        self.assertFormat("ekapa kuyabanda", "EKapa kuyabanda.")
        self.assertFormat("i afrika iyakhula", "I-Afrika iyakhula.")
        # Train-calibrated Nguni morphology: attached internal caps vs split hyphenated prefixes & lexical hyphens
        self.assertFormat("ndithetha isingesi ne isi french", "Ndithetha isiNgesi ne isi-French.")
        self.assertFormat("ezamangesi ngesihindu e Australia", "EzamaNgesi ngesiHindu e-Australia.")
        self.assertFormat("ngakho ke kufuneka sisebenze kakuhle", "Ngakho-ke, kufuneka sisebenze kakuhle.")

    def test_i_vs_I_disambiguation(self):
        # English pronoun I & contractions
        self.assertFormat(
            "hello there i am still trying to test this model",
            "Hello there, I am still trying to test this model.",
        )
        self.assertFormat(
            "that's why i picked us a weekend away",
            "That's why I picked us a weekend away.",
        )
        self.assertFormat(
            "i'm sure i've told you i'll be in cape town",
            "I'm sure I've told you I'll be in Cape Town.",
        )
        self.assertFormat(
            "emva koba si you know i just felt used kodwa ngoku kuyacaca",
            "Emva koba si you know I just felt used, kodwa ngoku kuyacaca.",
        )
        # Nguni class-9 prefix i before proper nouns / acronyms / digits / loanwords
        self.assertFormat("ndithanda i australia ne afrika", "Ndithanda i-Australia ne-Afrika.")
        self.assertFormat("sisebenzisa i ai ne whatsapp", "Sisebenzisa i-AI ne-WhatsApp.")
        self.assertFormat("so ndibona ndifumane i study body", "So ndibona ndifumane i study body.")
        self.assertFormat("usayine i contract namhlanje", "Usayine i contract namhlanje.")
        self.assertFormat("uyeke i advice yakhe", "Uyeke i advice yakhe.")
        self.assertFormat("khange ikwazi ufumana i juice", "Khange ikwazi ufumana i juice.")
        # Prefix-only acronyms stay lowercase when standalone in English, uppercase after Nguni prefix
        self.assertFormat("we told us who came", "We told us who came.")
        self.assertFormat("ndiya e us kwi who", "Ndiya e-US kwi-WHO.")

    def test_questions_and_indirect_guards(self):
        # Direct Nguni questions
        self.assertFormat("unjani namhlanje", "Unjani namhlanje?")
        self.assertFormat("kutheni ungathethi", "Kutheni ungathethi?")
        self.assertFormat("kungani ungafiki", "Kungani ungafiki?")
        self.assertFormat("uya phi", "Uya phi?")
        self.assertFormat("ufike nini", "Ufike nini?")
        self.assertFormat("uyandiva na", "Uyandiva na?")
        self.assertFormat("ndamthanda yini", "Ndamthanda yini?")
        self.assertFormat("yintoni le", "Yintoni le?")
        self.assertFormat("ngubani lo", "Ngubani lo?")
        self.assertFormat("ukwi leave mos andithi", "Ukwi leave mos andithi?")
        self.assertFormat("awuzwakali uyanyakaza akunjalo", "Awuzwakali uyanyakaza akunjalo?")
        # Direct English & code-switched questions
        self.assertFormat("how are you doing today", "How are you doing today?")
        self.assertFormat("do you have any idea indlela ethethisa ngayo", "Do you have any idea indlela ethethisa ngayo?")
        self.assertFormat("ah uzawuzithanda iitshomi zam don't you think", "Ah uzawuzithanda iitshomi zam don't you think?")
        # Indefinite & indirect clauses MUST NOT become false questions
        self.assertFormat("ndinganyamezela nantoni na", "Ndinganyamezela nantoni na.")
        self.assertFormat("ukhululekile ukuyisebenzisa nanini na", "Ukhululekile ukuyisebenzisa nanini na.")
        self.assertFormat("ukuqinisekisa ukuba asaziphethe kakuhle na", "Ukuqinisekisa ukuba asaziphethe kakuhle na.")
        self.assertFormat("when i went to cape town it rained", "When I went to Cape Town it rained.")

    def test_high_precision_commas_and_greetings(self):
        self.assertFormat("molweni ndisathesta le model", "Molweni, ndisathesta le model.")
        self.assertFormat("molo bhuti ndicela uncedo", "Molo bhuti, ndicela uncedo.")
        self.assertFormat("okokuqala abagibeli bagqoka amabhuzi", "Okokuqala, abagibeli bagqoka amabhuzi.")
        self.assertFormat(
            "siya ekapa namhlanje kodwa sizobuya ngomso",
            "Siya eKapa namhlanje, kodwa sizobuya ngomso.",
        )
        # Never insert comma before a trailing conjunction or low-precision kwaye/futhi
        self.assertFormat("khalib bad icons be bad icons man kodwa", "Khalib bad icons be bad icons man kodwa.")
        self.assertFormat("ndiya ekapa kwaye ndiyabuya", "Ndiya eKapa kwaye ndiyabuya.")

    def test_multi_cue_vad_pauses_and_cross_cue_continuity(self):
        segs = [
            # 0.0s gap -> mid-sentence VAD split, no false full stop; next cue starts with kodwa -> trailing comma
            {"index": 1, "start": 0.2, "end": 5.0, "text": "izaziso zenziwa ngesixhosa kuphela"},
            {"index": 2, "start": 5.0, "end": 9.2, "text": "kodwa iziphazamiso zichazwa ngesingesi"},
            # 1.8s gap -> sentence ends on cue 2, new sentence starts on cue 3
            {"index": 3, "start": 11.0, "end": 14.0, "text": "kutheni le nto"},
            # 0.1s gap -> question continues across cue 3 -> cue 4
            {"index": 4, "start": 14.1, "end": 17.0, "text": "ingasebenzi ekapa"},
        ]
        fmt = formatting.format_segments(segs, language="sw", format_mode="captions")
        self.assertEqual(fmt[0]["text"], "Izaziso zenziwa ngesiXhosa kuphela,")
        self.assertEqual(fmt[1]["text"], "kodwa iziphazamiso zichazwa ngesiNgesi.")
        self.assertEqual(fmt[2]["text"], "Kutheni le nto")
        self.assertEqual(fmt[3]["text"], "ingasebenzi eKapa?")
        for orig, out in zip(segs, fmt):
            self.assertEqual(out["raw_text"], orig["text"])
            self.assertEqual(scoring.normalise(orig["text"]), scoring.normalise(out["text"]))

        # format_mode="raw" preserves lowercase raw_text as text AND still computes formatted_text on every cue
        raw_out = formatting.format_segments(segs, language="sw", format_mode="raw")
        for orig, out, fmt_seg in zip(segs, raw_out, fmt):
            self.assertEqual(out["text"], orig["text"])
            self.assertEqual(out["raw_text"], orig["text"])
            self.assertEqual(out["formatted_text"], fmt_seg["text"])

    def test_intra_cue_vad_spans_rescue_fast_mode_breaks(self):
        # 1) Statement -> Question inside a single 14s cue with a 1.8s silence gap
        segs = [
            {
                "index": 1,
                "start": 0.0,
                "end": 14.0,
                "text": "siya ekapa namhlanje kusasa kutheni ungathethi namhlanje",
            }
        ]
        spans = {
            0: [
                {"start": 0.0, "end": 6.0},
                {"start": 7.8, "end": 14.0},
            ]
        }
        fmt = formatting.format_segments(segs, language="sw", format_mode="captions", spans_by_index=spans)
        self.assertEqual(fmt[0]["text"], "Siya eKapa namhlanje kusasa. Kutheni ungathethi namhlanje?")
        self.assertEqual(scoring.normalise(segs[0]["text"]), scoring.normalise(fmt[0]["text"]))

        # 2) Question -> Statement inside a single cue resets question context after "?"
        segs2 = [
            {
                "index": 1,
                "start": 0.0,
                "end": 14.0,
                "text": "kutheni ungathethi namhlanje kodwa siya ekapa ngomso",
            }
        ]
        fmt2 = formatting.format_segments(segs2, language="sw", format_mode="captions", spans_by_index=spans)
        self.assertEqual(fmt2[0]["text"], "Kutheni ungathethi namhlanje? Kodwa siya eKapa ngomso.")
        self.assertEqual(scoring.normalise(segs2[0]["text"]), scoring.normalise(fmt2[0]["text"]))

    def test_intra_cue_vad_pauses_active_in_segments_mode_below_1_2s(self):
        # Studio's default `segments` mode groups spans with max_gap_s=1.2, so every intra-cue gap is <= 1.2s.
        # A genuine 0.60s inter-sentence silence inside a 7.45s cue must cleanly recover the sentence break.
        segs = [
            {
                "index": 1,
                "start": 8.16,
                "end": 15.61,
                "text": "abantu basekapa basebenza kakuhle namhlanje urhulumente uyanceda kakhulu ekhaya",
            }
        ]
        spans = {
            0: [
                {"start": 8.16, "end": 12.16},
                {"start": 12.76, "end": 15.61},  # 0.60s silence gap
            ]
        }
        fmt = formatting.format_segments(
            segs, language="sw", format_mode="captions", spans_by_index=spans, segmentation_mode="segments"
        )
        self.assertIn(". ", fmt[0]["text"])
        self.assertEqual(scoring.normalise(segs[0]["text"]), scoring.normalise(fmt[0]["text"]))

        # Mid-clause 0.60s pause right before a continuation conjunction (`kwaye`) must NOT insert a false period
        segs_cont = [
            {
                "index": 1,
                "start": 0.0,
                "end": 7.0,
                "text": "abantu basekapa basebenza kakuhle kwaye bafunda izinto ezintsha",
            }
        ]
        spans_cont = {
            0: [
                {"start": 0.0, "end": 3.4},
                {"start": 4.0, "end": 7.0},  # 0.60s pause aligned right before `kwaye`
            ]
        }
        fmt_cont = formatting.format_segments(
            segs_cont, language="sw", format_mode="captions", spans_by_index=spans_cont, segmentation_mode="segments"
        )
        self.assertNotIn(". Kwaye", fmt_cont[0]["text"])
        self.assertEqual(scoring.normalise(segs_cont[0]["text"]), scoring.normalise(fmt_cont[0]["text"]))

        # Fast mode (>= 0.80s pause with lexical starter) rescues sentence breaks without unanchored guessing
        segs_fast = [
            {
                "index": 1,
                "start": 0.0,
                "end": 18.0,
                "text": "siya ekapa namhlanje kusasa nokho abantu abaninzi bazobuya ngomso kusasa",
            }
        ]
        spans_fast = {
            0: [
                {"start": 0.0, "end": 7.5},
                {"start": 8.4, "end": 18.0},  # 0.90s pause before `nokho`
            ]
        }
        fmt_fast = formatting.format_segments(
            segs_fast, language="sw", format_mode="captions", spans_by_index=spans_fast, segmentation_mode="fast"
        )
        self.assertEqual(
            fmt_fast[0]["text"],
            "Siya eKapa namhlanje kusasa. Nokho abantu abaninzi bazobuya ngomso kusasa.",
        )
        self.assertEqual(scoring.normalise(segs_fast[0]["text"]), scoring.normalise(fmt_fast[0]["text"]))

    def test_astra_audit_edge_cases(self):
        # Pronouns, brand-as-verb, attached-prefix exclusion, university casing, and existing uppercase preservation
        self.assertFormat("so i google the address", "So I google the address.")
        self.assertFormat("they told me i sing well", "They told me I sing well.")
        self.assertFormat("i isixhosa", "I isiXhosa.")
        self.assertFormat("george washington university", "George Washington University.")
        self.assertFormat(
            "I visited Johannesburg. Then I met Thandi.",
            "I visited Johannesburg. Then I met Thandi.",
        )
        # English questions vs pseudo-cleft declaratives
        self.assertFormat("who called", "Who called?")
        self.assertFormat("could she come", "Could she come?")
        self.assertFormat("what is missing is the receipt", "What is missing is the receipt.")
        # Unicode length-expanding uppercase ('ß' -> 'SS') must not corrupt spelling or trigger unexpected drift
        self.assertFormat("ßeta road", "ßeta road.")

        # Fixed non-VAD zero-gap chunking (75 consecutive 3-word cues) must close sentences periodically
        no_vad_cues = [
            {"index": i + 1, "start": i * 2.0, "end": (i + 1) * 2.0, "text": "abantu basebenza kakuhle"}
            for i in range(75)
        ]
        fmt_novad = formatting.format_segments(no_vad_cues, language="sw", format_mode="captions")
        terminators = sum(1 for s in fmt_novad if s["text"].endswith((".", "?")))
        self.assertGreaterEqual(terminators, 10)
        for orig, out in zip(no_vad_cues, fmt_novad):
            self.assertEqual(scoring.normalise(orig["text"]), scoring.normalise(out["text"]))

    def test_real_r0046_founder_take_word_integrity(self):
        p = ROOT / "runs/R-0046/comparison.json"
        if not p.is_file():
            self.skipTest("R-0046 comparison.json not present")
        data = json.loads(p.read_text(encoding="utf-8"))
        segs = data["thetha_r0044_int8"]["segments"]
        out = formatting.format_segments(segs, language="sw", format_mode="captions")
        self.assertEqual(
            [s["text"] for s in out],
            [
                "Molweni, ndisathesta le model.",
                "Sandibona ndisathesta le model.",
                "Hello there, I am still trying to test this model.",
            ],
        )
        for s in out:
            self.assertEqual(scoring.normalise(s["raw_text"]), scoring.normalise(s["text"]))


if __name__ == "__main__":
    unittest.main()
