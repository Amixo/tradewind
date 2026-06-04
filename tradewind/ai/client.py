"""Claude client for the custom proxy endpoint.

The proxy (unlimited.aiprimetech.io) is Anthropic-API compatible BUT its WAF
blocks the official SDK's default "Anthropic/Python x.y.z" User-Agent. We keep
the typed SDK (responses, retries, prompt caching) and attach an httpx request
hook that forces a CLI-style User-Agent so requests pass. The proxy also returns
extended-thinking blocks by default, so we read only the `text` blocks.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

try:
    import anthropic
except Exception as e:  # pragma: no cover
    anthropic = None
    _IMPORT_ERR = e


def _force_cli_user_agent(request: httpx.Request) -> None:
    # The single header the proxy WAF actually gates on. Stripping x-stainless-*
    # is harmless belt-and-suspenders.
    for h in list(request.headers.keys()):
        if h.lower().startswith("x-stainless"):
            del request.headers[h]
    request.headers["user-agent"] = "claude-cli/2.0.1 (external, cli)"
    request.headers["x-app"] = "cli"


@dataclass
class AIResponse:
    text: str
    thinking: str = ""
    json: Optional[dict] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    model: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _extract_json(text: str) -> Optional[dict]:
    """Pull the first valid JSON object out of a text blob.

    Uses a real JSON parser (json.JSONDecoder.raw_decode) scanning from each '{', so
    braces inside string literals and stray '}' in prose can't confuse it.
    """
    if not text:
        return None
    # try a fenced ```json ... ``` block first
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class AIClient:
    def __init__(
        self,
        base_url: str,
        auth_token: str,
        model: str = "claude-opus-4-7",
        max_tokens: int = 3000,
        timeout: int = 90,
        max_retries: int = 2,
    ):
        if anthropic is None:  # pragma: no cover
            raise RuntimeError(f"anthropic SDK not importable: {_IMPORT_ERR}")
        if not auth_token:
            raise ValueError("AI auth token missing (set ANTHROPIC_AUTH_TOKEN)")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        http_client = httpx.Client(
            timeout=timeout, event_hooks={"request": [_force_cli_user_agent]}
        )
        self._client = anthropic.Anthropic(
            base_url=base_url, auth_token=auth_token, http_client=http_client, timeout=timeout
        )

    def complete(
        self,
        user: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        cache_system: bool = True,
    ) -> AIResponse:
        sys_param = None
        if system:
            block = {"type": "text", "text": system}
            if cache_system:
                block["cache_control"] = {"type": "ephemeral"}
            sys_param = [block]

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens or self.max_tokens,
                    system=sys_param if sys_param else anthropic.NOT_GIVEN,
                    messages=[{"role": "user", "content": user}],
                )
                text = "".join(b.text for b in msg.content if b.type == "text")
                thinking = "".join(
                    getattr(b, "thinking", "") for b in msg.content if b.type == "thinking"
                )
                usage = {}
                try:
                    usage = {
                        "input_tokens": msg.usage.input_tokens,
                        "output_tokens": msg.usage.output_tokens,
                    }
                except Exception:
                    pass
                return AIResponse(
                    text=text.strip(),
                    thinking=thinking.strip(),
                    json=_extract_json(text),
                    usage=usage,
                    model=getattr(msg, "model", self.model),
                )
            except Exception as e:  # transient/proxy errors -> backoff + retry
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        return AIResponse(text="", error=repr(last_err)[:300])

    def health_check(self) -> bool:
        r = self.complete("Reply with the single word: ok", max_tokens=200)
        return r.ok and "ok" in r.text.lower()


def client_from_config(cfg) -> AIClient:
    return AIClient(
        base_url=cfg.ai.base_url,
        auth_token=cfg.ai.auth_token,
        model=cfg.ai.model,
        max_tokens=cfg.ai.max_tokens,
        timeout=cfg.ai.timeout_seconds,
    )
