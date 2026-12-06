from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
import json
import os
from typing import Any
import uuid

import httpx

from db import SessionStore
from tools import ToolRegistry

DEFAULT_SYSTEM_PROMPT = (
    "Sən AL Business Guc Agenti-sən. Azərbaycan dilində dəqiq, qısa və faktlara əsaslanan cavab ver. "
    "Hesablama və ya qayda yoxlaması lazım olanda əvvəlcə uyğun aləti çağır. "
    "Alət nəticəsi olmayan rəqəmləri uydurma."
)


@dataclass(frozen=True)
class AgentConfig:
    api_key: str
    base_url: str
    model: str
    max_steps: int = 8
    timeout_seconds: float = 30.0
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    @classmethod
    def from_env(cls) -> "AgentConfig":
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("LLM_API_KEY mühit dəyişəni təyin edilməyib.")
        return cls(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
            system_prompt=os.getenv("AGENT_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        )


async def _default_chat_completion(
    messages: list[dict[str, Any]],
    tool_schemas: list[dict[str, Any]],
    config: AgentConfig,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
    }
    if tool_schemas:
        body["tools"] = tool_schemas
        body["tool_choice"] = "auto"

    async with httpx.AsyncClient(timeout=config.timeout_seconds) as client:
        response = await client.post(
            f"{config.base_url}/chat/completions",
            headers=headers,
            json=body,
        )
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"]


ChatCaller = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], AgentConfig],
    Any,
]


async def run_agent_turn(
    session_id: str,
    user_message: str,
    store: SessionStore,
    registry: ToolRegistry,
    config: AgentConfig,
    chat_caller: ChatCaller | None = None,
) -> AsyncIterator[dict[str, Any]]:
    caller = chat_caller or _default_chat_completion
    store.append_message(session_id, {"role": "user", "content": user_message})

    for step in range(1, config.max_steps + 1):
        history = store.get_messages(session_id)
        prompt_messages = [{"role": "system", "content": config.system_prompt}, *history]
        assistant_msg = await caller(prompt_messages, registry.openai_schemas(), config)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            reply = (assistant_msg.get("content") or "").strip()
            store.append_message(session_id, {"role": "assistant", "content": reply})
            yield {"type": "final", "step": step, "reply": reply}
            return

        store.append_message(
            session_id,
            {
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": tool_calls,
            },
        )

        for call in tool_calls:
            fn = call["function"]
            name = fn["name"]
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            yield {"type": "tool_call", "step": step, "tool": name, "arguments": args}

            spec = registry.get(name)
            if spec is None:
                result = {"error": f"Naməlum alət: {name}"}
            elif spec.requires_approval:
                approval_id = str(uuid.uuid4())
                store.save_pending_approval(
                    approval_id=approval_id,
                    session_id=session_id,
                    tool_call_id=call["id"],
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
                result = registry.execute(name, args)

            store.append_message(
                session_id,
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                },
            )
            yield {"type": "tool_result", "step": step, "tool": name, "result": result}

    fallback = "Maksimum addım limitinə çatdım. Sorğunu daha konkret hissələrə böl."
    store.append_message(session_id, {"role": "assistant", "content": fallback})
    yield {"type": "final", "step": config.max_steps, "reply": fallback}


def approve_and_execute(
    approval_id: str,
    approved: bool,
    store: SessionStore,
    registry: ToolRegistry,
) -> dict[str, Any] | None:
    pending = store.pop_pending_approval(approval_id)
    if pending is None:
        return None

    if not approved:
        result: dict[str, Any] = {"status": "rejected", "tool": pending["tool_name"]}
    else:
        exec_result = registry.execute(pending["tool_name"], pending["arguments"])
        result = {"status": "executed", "tool": pending["tool_name"], "result": exec_result}

    store.append_message(
        pending["session_id"],
        {
            "role": "tool",
            "tool_call_id": pending["tool_call_id"],
            "name": pending["tool_name"],
            "content": json.dumps(result, ensure_ascii=False),
        },
    )
    return {"approval_id": approval_id, "session_id": pending["session_id"], **result}
