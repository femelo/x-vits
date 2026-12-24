"""Phonemizer choice (eSpeak by default, orthography2ipa on request) and per-style settings."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from piper_train.eval.phonemize import PiperPhonemizer, copy_voice_config

IDS = {s: [i] for i, s in enumerate("_^$ .abdehiklmnorstvəɦɛɪɔɑˈː")}
O2I = {"phoneme_type": "orthography2ipa", "lang_code": "nl-NL", "keep_punctuation": True, "phoneme_id_map": IDS}
HAS_O2I = all(importlib.util.find_spec(m) for m in ("orthography2ipa", "scriptconv", "text2spoken"))


def write(d, name, data):
    path = Path(d) / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


class EspeakTest(unittest.TestCase):
    def test_default_is_espeak(self):
        calls = []

        class Phonemizer:
            def phonemize(self, text, voice, keep_clause_breakers):
                calls.append((text, voice, keep_clause_breakers))
                return "ab\n"

        fake = types.SimpleNamespace(Phonemizer=Phonemizer)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"espeak_phonemizer": fake}):
            for extra, voice in (({"espeak": {"voice": "de"}}, "de"), ({}, "en-us"),
                                 ({"phoneme_type": "espeak", "espeak": {"voice": "en"}}, "en")):
                pz = PiperPhonemizer(write(d, "config.json", {"phoneme_id_map": IDS, **extra}))
                self.assertIsNone(pz.frontend)
                self.assertEqual(pz.ids("hi"), [1, 0, IDS["a"][0], 0, IDS["b"][0], 0, 2])
                self.assertEqual(calls[-1], ("hi", voice, True))


@unittest.skipUnless(HAS_O2I, "needs the o2i extra")
class O2ITest(unittest.TestCase):
    def test_own_readings_and_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, "p.json", {"exceptions": {"het": "ɦət"}, "lexicon": {"blorkels": "ˈblɔrkəls"}})
            plain = PiperPhonemizer(write(d, "a.json", O2I))
            own = PiperPhonemizer(write(d, "b.json", {**O2I, "pronunciation": "p.json"}))
            say = lambda pz, t: "".join(pz.phonemes(t))
            self.assertEqual(say(own, "het blorkels."), "ɦət ˈblɔrkəls.")
            self.assertNotEqual(say(plain, "het blorkels."), "ɦət ˈblɔrkəls.")
            self.assertEqual(say(own, "de 3 mannen"), say(own, "de drie mannen"))  # numbers are still spelled out


class ConfigTest(unittest.TestCase):
    def test_copy_takes_readings_along(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            write(a, "p.json", {"lexicon": {"x": "a"}})
            copy_voice_config(write(a, "voice.json", {**O2I, "pronunciation": "p.json"}), Path(b) / "config.json")
            self.assertEqual(sorted(p.name for p in Path(b).iterdir()), ["config.json", "p.json"])

    def test_language(self):
        from xvits.recipe import data_language

        with tempfile.TemporaryDirectory() as d:
            for cfg, lang in ((O2I, "nl"), ({"espeak": {"voice": "en-us"}}, "en"), ({"espeak": {"voice": "de"}}, "de"), ({}, "en")):
                self.assertEqual(data_language(str(write(d, "c.json", cfg))), lang)

    def test_per_style_settings(self):
        from xvits.bundle import Bundle

        get = lambda a, k: a[a.index(k) + 1]
        base = dict(name="v", config="c", voice="v", predictor="p", durations="d", styles=["happy", "sad"])
        b = Bundle(**base, defaults={"style_guidance": {"happy": "1,5,5,1"}, "style_length_scale": {"happy": 1.2}})
        self.assertEqual((get(b.synth_args("happy"), "--pp-guidance"), get(b.synth_args("happy"), "--length-scale")), ("1,5,5,1", "1.2"))
        for style in ("sad", "label", None):  # the others keep the voice's defaults
            self.assertEqual(b.synth_args(style), Bundle(**base).synth_args(style))


if __name__ == "__main__":
    unittest.main()
