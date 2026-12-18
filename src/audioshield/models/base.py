from __future__ import annotations

from typing import Protocol

import numpy as np


class ASRModel(Protocol):
    name: str

    def transcribe(self, wav: np.ndarray) -> str:
        """wav: mono float32 @16kHz in [-1, 1] -> text."""
        ...
