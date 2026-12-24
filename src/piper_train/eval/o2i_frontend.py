"""Text -> IPA with ``orthography2ipa``, for voices whose config says
``"phoneme_type": "orthography2ipa"`` (``pip install "x-vits[o2i]"``).

This is the text frontend of phoonnx (text2spoken for numbers and dates, scriptconv for
sentences and punctuation), built without phoonnx itself.  A voice can carry its own word
readings: the config key ``pronunciation`` names a JSON file next to the config with

    stress      fields of the language's stress spec to replace
    exceptions  {word: ipa} that win over the language's own word list
    lexicon     {word: ipa} for the words that list doesn't have
"""
import dataclasses
import json
from pathlib import Path
from typing import List, Optional

_INSTALL = ('this voice reads its text with orthography2ipa, not eSpeak: '
            'pip install "x-vits[o2i] @ git+https://github.com/femelo/x-vits"')


def _spec_with(spec, readings: dict):
    changes = {}
    if readings.get("exceptions"):
        changes["word_exceptions"] = {**(spec.word_exceptions or {}), **readings["exceptions"]}
    if readings.get("stress"):
        new = {}
        for name, value in readings["stress"].items():
            old = getattr(spec.stress, name)
            new[name] = type(old)(value) if isinstance(old, (tuple, set, frozenset)) else value
        changes["stress"] = dataclasses.replace(spec.stress, **new)
    return dataclasses.replace(spec, **changes) if changes else spec


class O2IFrontend:
    def __init__(self, config: dict, model_dir: Optional[Path] = None, lang: Optional[str] = None):
        try:
            import orthography2ipa
            from scriptconv.frontend import FrontendConfig, Stages, TextFrontend
            from scriptconv.phonemizers.o2ipa import Orthography2IPAPhonemizer
            from text2spoken import normalize
        except ImportError as e:
            raise ImportError(f"{_INSTALL} ({e})") from e

        self.lang = lang or config["lang_code"]
        name = config.get("pronunciation")
        readings = json.loads((Path(model_dir or ".") / name).read_text(encoding="utf-8")) if name else {}
        code = orthography2ipa.resolve(self.lang)

        class Backend(Orthography2IPAPhonemizer):
            """The stock backend, with the voice's own readings in the engine."""

            def _engine(self, resolved_lang, lang, hooks=None):
                if resolved_lang != code or not readings:
                    return super()._engine(resolved_lang, lang, hooks)
                hooks = self.hooks(lang) if hooks is None else hooks
                key = (resolved_lang, lang) if hooks else (resolved_lang, None)
                if key not in self._cache:
                    self._cache[key] = orthography2ipa.G2P(
                        code, spec=_spec_with(orthography2ipa.get(code), readings),
                        pipeline=orthography2ipa.Pipeline(lexicon=readings.get("lexicon") or {},
                                                          expand=hooks.get("normalize"),
                                                          mark=hooks.get("diacritize")))
                return self._cache[key]

        backend = Backend()
        backend.keep_punctuation = bool(config.get("keep_punctuation", False))
        self._stages = Stages(lang=self.lang)
        self._frontend = TextFrontend(
            FrontendConfig(lang=self.lang, normalizer=normalize, keep_punctuation=backend.keep_punctuation,
                           stages=Stages()), backend=backend)

    def phonemes(self, text: str) -> List[str]:
        return list("".join(self._frontend.phonemize_flat(text, self._stages)).strip())
