"""Text -> Piper phoneme ids using ``espeak-phonemizer`` (needs libespeak-ng), or, when the
voice config says ``"phoneme_type": "orthography2ipa"``, with ``o2i_frontend`` (needs the
``o2i`` extra).

Layout follows Piper: BOS, then each phoneme followed by a pad id, then EOS.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import List, Optional

_LOGGER = logging.getLogger(__name__)


def copy_voice_config(src: Path, dst: Path) -> None:
    """Copy a voice's config.json together with the word readings it names, if any."""
    src, dst = Path(src), Path(dst)
    shutil.copy(src, dst)
    name = json.loads(src.read_text(encoding="utf-8")).get("pronunciation")
    if name:
        shutil.copy(src.parent / name, dst.parent / name)


class PiperPhonemizer:
    def __init__(self, config_json: Path, voice: Optional[str] = None):
        config = json.load(open(config_json, encoding="utf-8"))
        self.frontend = None
        if config.get("phoneme_type") == "orthography2ipa":
            from .o2i_frontend import O2IFrontend

            self.frontend = O2IFrontend(config, Path(config_json).parent, voice)
            self.voice = self.frontend.lang
            self._set_ids(config)
            return
        from espeak_phonemizer import Phonemizer

        # the eSpeak voice the checkpoint was trained with (e.g. "en" vs "en-us")
        self.voice = voice or config.get("espeak", {}).get("voice", "en-us")
        self.phonemizer = Phonemizer()
        self._set_ids(config)

    def _set_ids(self, config):
        id_map = config["phoneme_id_map"]
        self.id_map = {k: v[0] for k, v in id_map.items()}
        self.pad, self.bos, self.eos = (self.id_map[c] for c in ("_", "^", "$"))

    def phonemes(self, text: str) -> List[str]:
        if self.frontend is not None:
            return self.frontend.phonemes(text)
        out = self.phonemizer.phonemize(text, voice=self.voice, keep_clause_breakers=True)
        return list(out.replace("\n", " ").strip())

    def ids(self, text: str) -> List[int]:
        ids = [self.bos]
        for ph in self.phonemes(text):
            if ph not in self.id_map:
                _LOGGER.warning("Unknown phoneme %r dropped", ph)
                continue
            ids += [self.id_map[ph], self.pad]
        # Piper puts a pad after BOS and after every phoneme; EOS closes
        ids.insert(1, self.pad)
        ids.append(self.eos)
        return ids
