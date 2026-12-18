from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

_PUNCT = re.compile(r"[^\w\s']")


def simple_en(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'")
    t = _PUNCT.sub(" ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def get_normalizer(name: str = "auto") -> tuple[str, Callable[[str], str]]:
    """Same normaliser must be used for every run you compare; its name is stored in meta.json.

    LibriSpeech refs spell numbers out while Whisper emits digits, so the Whisper
    English normaliser (numbers, spelling variants) is preferred when available.
    """
    if name in ("auto", "whisper"):
        try:
            from whisper.normalizers import EnglishTextNormalizer

            n = EnglishTextNormalizer()
            return "whisper-en", lambda s: n(s)
        except Exception:
            if name == "whisper":
                raise
    return "simple-en", simple_en
