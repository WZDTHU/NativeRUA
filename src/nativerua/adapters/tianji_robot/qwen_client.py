"""Qwen3.5 robot-action client. The server configures the prefix cache and speculative
decoder. Request mode controls the chat template. Measure complete tool-call latency
on the actual checkpoint and hardware for each configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Any, Literal
from urllib.parse import urlsplit
import urllib.request

from .epoch_context import TOOLS_SPEC

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.S)
ThinkingPolicy = Literal["fast", "native_thinking", "fast_reflect"]


@dataclass(frozen=True)
class ModelReply:
    mode: str  # "thinking" | "fast" | "reflect"
    plan_text: str
    code: str
    reasoning_text: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    latency_s: float
    raw_finish_reason: str
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None


class DualModeScheduler:
    """Turn-level thinking scheduler supporting `native_thinking` (paper mainline) and `fast_reflect` (v1.1)."""

    def __init__(
        self,
        *,
        thinking_policy: ThinkingPolicy = "fast_reflect",
        max_consecutive_reflects: int = 1,
    ) -> None:
        self.thinking_policy: ThinkingPolicy = thinking_policy
        self.max_consecutive_reflects = int(max_consecutive_reflects)
        self.next_mode: str = "thinking" if thinking_policy == "native_thinking" else "fast"
        self.consecutive_reflects: int = 0
        self.reflect_count_total: int = 0

    def mode_for_next_turn(self) -> str:
        return self.next_mode

    def observe_outcome(self, *, ok: bool, recoverable: bool, hold_active: bool) -> str:
        """Update next turn's mode after executing a turn; returns the chosen next mode."""
        if self.thinking_policy == "native_thinking":
            self.next_mode = "thinking"
            return self.next_mode
        if self.thinking_policy == "fast":
            self.next_mode = "fast"
            return self.next_mode
        if ok:
            self.consecutive_reflects = 0
            self.next_mode = "fast"
        elif hold_active:
            # Protective stop / unknown outcome: require immediate fast `capture()` re-anchor first
            self.consecutive_reflects = 0
            self.next_mode = "fast"
        elif recoverable and self.consecutive_reflects < self.max_consecutive_reflects:
            self.consecutive_reflects += 1
            self.reflect_count_total += 1
            self.next_mode = "reflect"
        else:
            self.consecutive_reflects = 0
            self.next_mode = "fast"
        return self.next_mode


def parse_openai_tool_reply(resp: dict[str, Any], *, mode: str, latency_s: float) -> ModelReply:
    """Parse tool call (or fenced code fallback) + cache telemetry from OpenAI-compatible vLLM JSON."""
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    finish_reason = str(choice.get("finish_reason") or "")
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    code = ""

    tool_calls = msg.get("tool_calls") or []
    complete = finish_reason in {"stop", "tool_calls"}
    if complete and len(tool_calls) == 1:
        fn = tool_calls[0].get("function") or {}
        args = fn.get("arguments")
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            parsed = None
        if fn.get("name") == "python" and isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
            code = parsed["code"]
    if complete and not tool_calls:
        m = _CODE_FENCE_RE.search(content)
        if m:
            code = m.group(1)
            content = _CODE_FENCE_RE.sub("", content).strip()

    usage = resp.get("usage") or {}
    pt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(pt_details.get("cached_tokens") or 0)
    return ModelReply(
        mode=mode,
        plan_text=content.strip(),
        code=code.strip(),
        reasoning_text=reasoning.strip(),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        cached_tokens=cached_tokens,
        completion_tokens=int(usage.get("completion_tokens") or 0),
        latency_s=float(latency_s),
        raw_finish_reason=finish_reason,
        prompt_token_ids=resp.get("prompt_token_ids"),
        completion_token_ids=choice.get("token_ids"),
    )


def parse_prometheus_prefix_cache(metrics_text: str, *, model_name: str | None = None) -> tuple[float, float] | None:
    """Extract (hits_total, queries_total) from vLLM Prometheus `/metrics` text."""
    hits = 0.0
    queries = 0.0
    found = False
    model_tag = f'model_name="{model_name}"' if model_name else None
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        if "prefix_cache_hits_total" not in line and "prefix_cache_queries_total" not in line:
            continue
        if model_tag and 'model_name="' in line and model_tag not in line:
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        try:
            val = float(parts[1])
        except ValueError:
            continue
        if "prefix_cache_hits_total" in parts[0]:
            hits += val
            found = True
        elif "prefix_cache_queries_total" in parts[0]:
            queries += val
            found = True
    return (hits, queries) if found else None


class QwenVLLMClient:
    """OpenAI-compatible vLLM client supporting Qwen3.5 `native_thinking` and `fast_reflect` modes."""

    def __init__(
        self,
        api_base: str,
        model: str,
        *,
        fast_max_tokens: int = 1024,
        reflect_max_tokens: int = 2048,
        temperature: float = 0.35,
        top_p: float = 0.9,
        timeout_s: float = 120.0,
        record_token_ids: bool = False,
        read_server_metrics: bool = True,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.fast_max_tokens = int(fast_max_tokens)
        self.reflect_max_tokens = int(reflect_max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.timeout_s = float(timeout_s)
        self.record_token_ids = record_token_ids
        self.read_server_metrics = bool(read_server_metrics)
        parsed = urlsplit(self.api_base)
        self._metrics_url = f"{parsed.scheme}://{parsed.netloc}/metrics" if parsed.scheme and parsed.netloc else ""

    def _read_prefix_cache_counters(self) -> tuple[float, float] | None:
        if not self.read_server_metrics or not self._metrics_url:
            return None
        try:
            with urllib.request.urlopen(self._metrics_url, timeout=1.5) as resp:
                txt = resp.read().decode("utf-8", errors="ignore")
            return parse_prometheus_prefix_cache(txt, model_name=self.model)
        except Exception:
            return None

    def build_request(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "fast",
        temperature: float | None = None,
    ) -> dict[str, Any]:
        enable_thinking = mode in ("reflect", "thinking")
        temp = self.temperature if temperature is None else float(temperature)
        return {
            "model": self.model,
            "messages": messages,
            "tools": TOOLS_SPEC,
            "tool_choice": "auto",
            "temperature": temp,
            "top_p": self.top_p,
            "max_tokens": self.reflect_max_tokens if enable_thinking else self.fast_max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            **({"return_token_ids": True} if self.record_token_ids else {}),
        }

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "fast",
        temperature: float | None = None,
    ) -> ModelReply:
        payload = self.build_request(messages, mode=mode, temperature=temperature)
        url = f"{self.api_base}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        m_before = self._read_prefix_cache_counters()
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        reply = parse_openai_tool_reply(body, mode=mode, latency_s=dt)
        usage = body.get("usage") or {}
        pt_details = usage.get("prompt_tokens_details")
        has_explicit_cached = isinstance(pt_details, dict) and pt_details.get("cached_tokens") is not None
        if not has_explicit_cached and reply.cached_tokens == 0 and m_before is not None and reply.prompt_tokens > 0:
            m_after = self._read_prefix_cache_counters()
            if m_after is not None:
                dh = max(0.0, m_after[0] - m_before[0])
                dq = max(0.0, m_after[1] - m_before[1])
                if dq > 0.0 and dh > 0.0:
                    if abs(dq - reply.prompt_tokens) <= 1.0:
                        est_cached = int(round(min(dh, float(reply.prompt_tokens))))
                    else:
                        est_cached = int(round(reply.prompt_tokens * min(1.0, dh / dq)))
                    reply = ModelReply(
                        mode=reply.mode,
                        plan_text=reply.plan_text,
                        code=reply.code,
                        reasoning_text=reply.reasoning_text,
                        prompt_tokens=reply.prompt_tokens,
                        cached_tokens=est_cached,
                        completion_tokens=reply.completion_tokens,
                        latency_s=reply.latency_s,
                        raw_finish_reason=reply.raw_finish_reason,
                        prompt_token_ids=reply.prompt_token_ids,
                        completion_token_ids=reply.completion_token_ids,
                    )
        return reply
