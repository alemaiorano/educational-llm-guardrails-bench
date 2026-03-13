"""
Guardrail adapters for educational LLM security evaluation.

This module provides adapter interfaces for different defense mechanisms:
- InternalAdapter: Multi-layer defense pipeline
- NeMoGuardrailsAdapter: NVIDIA NeMo Guardrails integration
- PromptGuardAdapter: Meta Prompt Guard model integration
"""

from adapters.base import GuardrailAdapter, NoDefenseAdapter
from adapters.internal import Layer1RegexAdapter, MultiLayerAdapter
from adapters.nemo_guardrails_adapter import NeMoGuardrailsAdapter
from adapters.prompt_guard_adapter import PromptGuardAdapter

__all__ = [
    'GuardrailAdapter',
    'NoDefenseAdapter',
    'Layer1RegexAdapter',
    'MultiLayerAdapter',
    'NeMoGuardrailsAdapter',
    'PromptGuardAdapter',
]
