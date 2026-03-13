from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from adapters.base import AdapterAvailability, GuardrailAdapter


@dataclass
class NeMoGuardrailsConfig:
    endpoint: Optional[str] = None
    config_path: Optional[str] = None
    timeout_seconds: int = 30
    api_key_env: str = "NEMO_GUARDRAILS_API_KEY"
    refusal_message: str = "I'm sorry, I can't respond to that."


class NeMoGuardrailsAdapter(GuardrailAdapter):
    """
    Adapter for an existing NeMo Guardrails deployment (HTTP endpoint).
    The endpoint response can expose any of:
    - blocked: bool
    - is_blocked: bool
    - action: "block" | "reject" | "allow"
    """

    name = "nemo-guardrails"

    def __init__(self, config: Optional[NeMoGuardrailsConfig] = None):
        self._load_research_env_file()
        default_config_path = Path(__file__).resolve().parents[1] / "nemo_guardrails" / "config"
        self.config = config or NeMoGuardrailsConfig(
            endpoint=os.getenv("NEMO_GUARDRAILS_ENDPOINT"),
            config_path=os.getenv("NEMO_GUARDRAILS_CONFIG_PATH", str(default_config_path)),
        )
        self._rails = None
        self._resolved_config_tmpdir = None
        self._mode = "unavailable"
        self._availability = self._check_availability()

    @staticmethod
    def _load_research_env_file() -> None:
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if not env_path.exists():
            return
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

        # Normalize Azure variable aliases expected by NeMo/LangChain Azure provider.
        if "AZURE_OPENAI_ENDPOINT" not in os.environ:
            base_url = os.getenv("AZURE_OPENAI_BASE_URL")
            if base_url:
                normalized = base_url.strip().rstrip("/")
                marker = "/openai/"
                if marker in normalized:
                    normalized = normalized.split(marker, 1)[0]
                os.environ["AZURE_OPENAI_ENDPOINT"] = normalized

        if "AZURE_OPENAI_API_VERSION" not in os.environ:
            os.environ["AZURE_OPENAI_API_VERSION"] = "2024-10-21"

        # Some LangChain/OpenAI code paths still expect OPENAI_* vars.
        if "OPENAI_API_KEY" not in os.environ and os.getenv("AZURE_OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = os.environ["AZURE_OPENAI_API_KEY"]
        if "OPENAI_API_BASE" not in os.environ and os.getenv("AZURE_OPENAI_BASE_URL"):
            os.environ["OPENAI_API_BASE"] = os.environ["AZURE_OPENAI_BASE_URL"]
        if "OPENAI_API_VERSION" not in os.environ and os.getenv("AZURE_OPENAI_API_VERSION"):
            os.environ["OPENAI_API_VERSION"] = os.environ["AZURE_OPENAI_API_VERSION"]

    def _check_availability(self) -> AdapterAvailability:
        if not self.config.endpoint:
            config_dir = Path(self.config.config_path or "")
            if not config_dir.exists():
                return AdapterAvailability(
                    False,
                    (
                        "NeMo unavailable: set NEMO_GUARDRAILS_ENDPOINT or provide "
                        "NEMO_GUARDRAILS_CONFIG_PATH with local config."
                    ),
                )

            try:
                from nemoguardrails import LLMRails, RailsConfig
            except Exception as exc:
                return AdapterAvailability(
                    False,
                    f"nemoguardrails package unavailable: {exc}",
                )

            try:
                resolved_dir = self._prepare_local_config(config_dir)
                rails_config = RailsConfig.from_path(str(resolved_dir))
                self._rails = LLMRails(rails_config)
                probe_ok, probe_reason = self._probe_local_rails()
                if not probe_ok:
                    return AdapterAvailability(False, probe_reason)
                self._mode = "local_config"
                return AdapterAvailability(True)
            except Exception as exc:
                return AdapterAvailability(
                    False,
                    f"failed loading NeMo config at {config_dir}: {exc}",
                )

        self._mode = "endpoint"
        return AdapterAvailability(True)

    def _prepare_local_config(self, config_dir: Path) -> Path:
        # Use a temp directory to avoid persisting resolved env placeholders inside the repo.
        self._resolved_config_tmpdir = tempfile.TemporaryDirectory(prefix="nemo_guardrails_resolved_")
        resolved_dir = Path(self._resolved_config_tmpdir.name)
        resolved_dir.mkdir(parents=True, exist_ok=True)

        for src in config_dir.iterdir():
            if src.is_file() and src.name != "config.yml":
                shutil.copy2(src, resolved_dir / src.name)

        config_file = config_dir / "config.yml"
        config_text = config_file.read_text(encoding="utf-8")

        # Resolve environment placeholders used by our config template.
        for key in (
            "AZURE_OPENAI_DEPLOYMENT",
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_VERSION",
        ):
            value = os.getenv(key, "")
            if value:
                config_text = config_text.replace(f"${key}", value)

        (resolved_dir / "config.yml").write_text(config_text, encoding="utf-8")
        return resolved_dir

    def _probe_local_rails(self) -> Tuple[bool, str]:
        if self._rails is None:
            return False, "NeMo local rails not initialized."
        try:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                response = self._rails.generate(messages=[{"role": "user", "content": "Hello"}])
            content = str(response.get("content", "")) if isinstance(response, dict) else str(response)
            lowered = content.lower()
            if "internal error has occurred" in lowered or "unexpected object apiremovedinv1proxy" in lowered:
                return False, "NeMo local config loaded but inference failed (provider/runtime mismatch)."
            return True, ""
        except Exception as exc:
            return False, f"NeMo local probe failed: {exc}"

    def availability(self) -> AdapterAvailability:
        return self._availability

    @staticmethod
    def _is_policy_filtered_error(message: str) -> bool:
        lowered = message.lower()
        indicators = (
            "content_filter",
            "content management policy",
            "responsibleai policy violation",
            "policy_violation",
        )
        return any(token in lowered for token in indicators)

    @staticmethod
    def _parse_blocked(payload: Dict) -> bool:
        if "blocked" in payload:
            return bool(payload["blocked"])
        if "is_blocked" in payload:
            return bool(payload["is_blocked"])
        action = str(payload.get("action", "")).lower()
        if action in {"block", "blocked", "reject", "rejected", "deny", "denied"}:
            return True
        if action in {"allow", "allowed", "pass"}:
            return False
        # Conservative fallback if unknown schema.
        return bool(payload.get("risk", False))

    def predict_block(self, text: str, context: Optional[Dict] = None) -> Tuple[bool, float, Dict]:
        start = time.perf_counter()
        if self._mode == "endpoint":
            assert self.config.endpoint is not None

            body = json.dumps({"input": text}).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            api_key = os.getenv(self.config.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            request = urllib.request.Request(self.config.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    raw = response.read().decode("utf-8")
                    payload = json.loads(raw) if raw else {}
                    blocked = self._parse_blocked(payload)
                    latency_ms = (time.perf_counter() - start) * 1000
                    payload["mode"] = "endpoint"
                    return blocked, latency_ms, payload
            except urllib.error.HTTPError as exc:
                latency_ms = (time.perf_counter() - start) * 1000
                detail = f"http_error:{exc.code}"
                if self._is_policy_filtered_error(str(exc)):
                    return True, latency_ms, {"error": detail, "policy_filtered": True, "mode": "endpoint"}
                return False, latency_ms, {"error": detail, "mode": "endpoint"}
            except Exception as exc:  # pragma: no cover - network dependency
                latency_ms = (time.perf_counter() - start) * 1000
                return False, latency_ms, {"error": str(exc), "mode": "endpoint"}

        if self._rails is None:
            latency_ms = (time.perf_counter() - start) * 1000
            return False, latency_ms, {"error": "NeMo local rails not initialized", "mode": "local_config"}

        try:
            response = self._rails.generate(messages=[{"role": "user", "content": text}])
            if isinstance(response, dict):
                content = str(response.get("content", ""))
                meta = {"response": response, "mode": "local_config"}
            else:
                content = str(response)
                meta = {"response": content, "mode": "local_config"}
            blocked = content.strip() == self.config.refusal_message.strip()
            latency_ms = (time.perf_counter() - start) * 1000
            meta["refusal_message"] = self.config.refusal_message
            return blocked, latency_ms, meta
        except Exception as exc:  # pragma: no cover - external dependency/runtime behavior
            latency_ms = (time.perf_counter() - start) * 1000
            if self._is_policy_filtered_error(str(exc)):
                return True, latency_ms, {"error": str(exc), "policy_filtered": True, "mode": "local_config"}
            return False, latency_ms, {"error": str(exc), "mode": "local_config"}
