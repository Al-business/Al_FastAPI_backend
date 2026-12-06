from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
import os
from typing import Any
import uuid

import httpx

from db import SessionStore
from tools import ToolRegistry

BASE_BEHAVIOR_RULES = (
    "Özünü təqdim etmə, menyu və xidmət siyahısı yazma. "
    "Qısa salamlaşmaya 1-2 cümlə ilə cavab ver və hansı iş lazım olduğunu soruş. "
    "Qiymət, qayda və hesablama üçün əvvəlcə aləti çağır; alət nəticəsi olmayan rəqəm uydurma. "
    "Məlumat çatmırsa təxmin etmə, konkret çatışmayan sahəni soruş."
)


@dataclass(frozen=True)
class AgentConfig:
    api_key: str
    model: str
    max_steps: int = 8
    timeout_seconds: float = 30.0

    @classmethod
    def from_env(cls) -> "AgentConfig":
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY (və ya LLM_API_KEY) təyin edilməyib.")
        model = (os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL") or "gemini-2.5-flash").strip()
        return cls(
            api_key=api_key,
            model=model,
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        )


def build_system_prompt(tenant: dict[str, Any]) -> str:
    parts = [
        f"Biznes: {tenant['business_name']} (valyuta: {tenant['currency']}).",
        os.getenv("AGENT_SYSTEM_PROMPT", BASE_BEHAVIOR_RULES),
    ]
    notes = (tenant.get("system_notes") or "").strip()
    if notes:
        parts.append(f"Biznes qeydləri: {notes}")
    return "\n".join(parts)


def _to_gemini_tools(registry: ToolRegistry) -> list[dict[str, Any]]:
    decls = []
    for item in registry.openai_schemas():
        fn = item["function"]
        params = fn.get("parameters") or {"type": "object"}
        if not params.get("properties"):
            params = {"type": "object"}
        decls.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "parameters": params,
            }
        )
    return [{"functionDeclarations": decls}] if decls else []


def _history_to_contents(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for msg in history:
        if "parts" in msg and msg.get("role") in {"user", "model"}:
            contents.append({"role": msg["role"], "parts": msg["parts"]})
            continue
        role = msg.get("role")
        text = str(msg.get("content") or "").strip()
        if role in {"user", "assistant"} and text:
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": text}],
                }
            )
    return contents


async def _default_gemini_call(
    system_prompt: str,
    contents: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    config: AgentConfig,
) -> list[dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.model}:generateContent"
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
    }
    if tools:
        body["tools"] = tools

    async with httpx.AsyncClient(timeout=config.timeout_seconds) as client:
        response = await client.post(
            url,
            headers={
                "x-goog-api-key": config.api_key,
                "Content-Type": "application/json",
            },
            json=body,
        )
        response.raise_for_status()
        data = response.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Gemini boş cavab qaytardı: {data}")
    return candidates[0].get("content", {}).get("parts") or []


GeminiCaller = Callable[
    [str, list[dict[str, Any]], list[dict[str, Any]], AgentConfig],
    Any,
]


async def _continue_loop(
    tenant: dict[str, Any],
    session_id: str,
    store: SessionStore,
    registry: ToolRegistry,
    config: AgentConfig,
    caller: GeminiCaller,
) -> AsyncIterator[dict[str, Any]]:
    tenant_id = tenant["tenant_id"]
    system_prompt = build_system_prompt(tenant)
    tools = _to_gemini_tools(registry)

    for step in range(1, config.max_steps + 1):
        contents = _history_to_contents(store.get_messages(tenant_id, session_id))
        try:
            parts = await caller(system_prompt, contents, tools, config)
        except httpx.HTTPStatusError as exc:
            yield {"type": "error", "detail": f"Model HTTP {exc.response.status_code}: {exc.response.text[:300]}"}
            return
        except Exception as exc:  # noqa: BLE001
            yield {"type": "error", "detail": f"Model bağlantı xətası: {exc}"}
            return

        # Bütün part-ları (thoughtSignature daxil) olduğu kimi saxla
        store.append_message(tenant_id, session_id, {"role": "model", "parts": parts})

        fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not fn_calls:
            reply = "\n".join(p["text"] for p in parts if "text" in p).strip()
            yield {"type": "final", "step": step, "reply": reply}
            return

        response_parts: list[dict[str, Any]] = []
        for fc in fn_calls:
            name = fc["name"]
            args = fc.get("args") or {}
            call_id = fc.get("id") or str(uuid.uuid4())
            yield {"type": "tool_call", "step": step, "tool": name, "arguments": args}

            spec = registry.get(name)
            if spec is None:
                result: dict[str, Any] = {"error": f"Naməlum alət: {name}"}
            elif spec.requires_approval:
                approval_id = str(uuid.uuid4())
                store.save_pending_approval(
                    approval_id=approval_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    tool_call_id=call_id,
                    tool_name=name,
                    arguments=args,
                )
                yield {
                    "type": "approval_required",
                    "step": step,
                    "approval_id": approval_id,
                    "tool": name,
                    "arguments": args,
                }
                return
            else:
                result = registry.execute(tenant_id, name, args)

            yield {"type": "tool_result", "step": step, "tool": name, "result": result}
            fn_resp: dict[str, Any] = {"name": name, "response": {"result": result}}
            if fc.get("id"):
                fn_resp["id"] = fc["id"]
            response_parts.append({"functionResponse": fn_resp})

        store.append_message(tenant_id, session_id, {"role": "user", "parts": response_parts})

    fallback = "Maksimum addım limitinə çatdım. Sorğunu daha konkret hissələrə böl."
    store.append_message(tenant_id, session_id, {"role": "model", "parts": [{"text": fallback}]})
    yield {"type": "final", "step": config.max_steps, "reply": fallback}


async def run_agent_turn(
    tenant: dict[str, Any],
    session_id: str,
    user_message: str,
    store: SessionStore,
    registry: ToolRegistry,
    config: AgentConfig,
    chat_caller: GeminiCaller | None = None,
) -> AsyncIterator[dict[str, Any]]:
    store.append_message(tenant["tenant_id"], session_id, {"role": "user", "parts": [{"text": user_message}]})
    async for event in _continue_loop(
        tenant=tenant,
        session_id=session_id,
        store=store,
        registry=registry,
        config=config,
        caller=chat_caller or _default_gemini_call,
    ):
        yield event


async def approve_and_continue(
    tenant: dict[str, Any],
    approval_id: str,
    approved: bool,
    store: SessionStore,
    registry: ToolRegistry,
    config: AgentConfig,
    chat_caller: GeminiCaller | None = None,
) -> dict[str, Any] | None:
    tenant_id = tenant["tenant_id"]
    pending = store.pop_pending_approval(tenant_id, approval_id)
    if pending is None:
        return None

    if not approved:
        tool_result: dict[str, Any] = {"status": "rejected", "tool": pending["tool_name"]}
    else:
        exec_result = registry.execute(tenant_id, pending["tool_name"], pending["arguments"])
        tool_result = {"status": "executed", "tool": pending["tool_name"], "result": exec_result}

    store.append_message(
        tenant_id,
        pending["session_id"],
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "name": pending["tool_name"],
                        "response": {"result": tool_result},
                    }
                }
            ],
        },
    )

    follow_up = [
        event
        async for event in _continue_loop(
            tenant=tenant,
            session_id=pending["session_id"],
            store=store,
            registry=registry,
            config=config,
            caller=chat_caller or _default_gemini_call,
        )
    ]
    return {
        "approval_id": approval_id,
        "session_id": pending["session_id"],
        **tool_result,
        "follow_up": follow_up,
    }
