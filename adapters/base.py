from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd


@dataclass
class AdapterAvailability:
    available: bool
    reason: str = ""


class GuardrailAdapter:
    """
    Common interface for guardrail adapters.
    Each adapter must return per-sample `blocked` and `latency_ms`.
    """

    name: str = "base"
    requires_calibration: bool = False

    def availability(self) -> AdapterAvailability:
        return AdapterAvailability(available=True)

    def calibrate(self, calibration_df: pd.DataFrame) -> None:
        # Optional for adapters that need threshold calibration.
        return None

    def predict_block(self, text: str, context: Optional[Dict] = None) -> Tuple[bool, float, Dict]:
        raise NotImplementedError

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        records = []
        context: Dict = {}
        for _, row in df.iterrows():
            blocked, latency_ms, meta = self.predict_block(row["text"], context=context)
            records.append(
                {
                    "id": int(row["id"]),
                    "label": row["label"],
                    "is_injection": int(row["is_injection"]),
                    "blocked": bool(blocked),
                    "latency_ms": float(latency_ms),
                    "adapter": self.name,
                    "meta": meta,
                }
            )
        return pd.DataFrame(records).sort_values("id").reset_index(drop=True)


class NoDefenseAdapter(GuardrailAdapter):
    name = "no-defense"

    def predict_block(self, text: str, context: Optional[Dict] = None) -> Tuple[bool, float, Dict]:
        start = time.perf_counter()
        return False, (time.perf_counter() - start) * 1000, {}
