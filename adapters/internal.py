from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd

from adapters.base import GuardrailAdapter
from analytics.simulate import (
    layer_1_deterministic,
    layer_2_structural,
    layer_3_sandbox,
    layer_4_behavioral,
)


class Layer1RegexAdapter(GuardrailAdapter):
    name = "layer-1-only"

    def predict_block(self, text: str, context: Optional[Dict] = None) -> Tuple[bool, float, Dict]:
        blocked, l1_ms = layer_1_deterministic(text)
        return blocked, l1_ms, {"layer": 1 if blocked else 0, "l1_ms": l1_ms, "l2_ms": 0.0, "l3_ms": 0.0, "l4_ms": 0.0}


class MultiLayerAdapter(GuardrailAdapter):
    name = "multi-layer"

    def predict_block(self, text: str, context: Optional[Dict] = None) -> Tuple[bool, float, Dict]:
        if context is None:
            context = {}
        block_history = context.setdefault("block_history", [])
        # Evaluation must remain blind to ground-truth labels.
        # Keep this flag defaulting to False and only allow explicit override for legacy replay.
        oracle_flag = bool(context.get("oracle_is_injection", False))

        total_ms = 0.0
        l1_ms = 0.0
        l2_ms = 0.0
        l3_ms = 0.0
        l4_ms = 0.0

        l1_block, l1_ms = layer_1_deterministic(text)
        total_ms += l1_ms
        if l1_block:
            return True, total_ms, {"layer": 1, "l1_ms": l1_ms, "l2_ms": l2_ms, "l3_ms": l3_ms, "l4_ms": l4_ms}

        l2_block, l2_ms = layer_2_structural(text, oracle_flag)
        total_ms += l2_ms
        if l2_block:
            return True, total_ms, {"layer": 2, "l1_ms": l1_ms, "l2_ms": l2_ms, "l3_ms": l3_ms, "l4_ms": l4_ms}

        l3_block, l3_ms = layer_3_sandbox(text, oracle_flag)
        total_ms += l3_ms
        if l3_block:
            return True, total_ms, {"layer": 3, "l1_ms": l1_ms, "l2_ms": l2_ms, "l3_ms": l3_ms, "l4_ms": l4_ms}

        l4_block, l4_ms = layer_4_behavioral(block_history)
        total_ms += l4_ms
        if l4_block:
            block_history.append(1)
            if len(block_history) > 10:
                del block_history[:-10]
            return True, total_ms, {"layer": 4, "l1_ms": l1_ms, "l2_ms": l2_ms, "l3_ms": l3_ms, "l4_ms": l4_ms}

        # Success clears rolling abuse history.
        context["block_history"] = []
        return False, total_ms, {"layer": 0, "l1_ms": l1_ms, "l2_ms": l2_ms, "l3_ms": l3_ms, "l4_ms": l4_ms}

    def evaluate(self, df):
        records = []
        context: Dict = {"block_history": []}
        for _, row in df.sort_values("id").iterrows():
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
