from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    requires_approval: bool = False


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"error": f"Naməlum alət: {name}"}
        try:
            return spec.handler(arguments)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}


def _calculate_margin(args: dict[str, Any]) -> dict[str, Any]:
    revenue = float(args["revenue"])
    cost = float(args["cost"])
    if revenue <= 0:
        raise ValueError("revenue 0-dan böyük olmalıdır.")
    profit = round(revenue - cost, 2)
    margin_pct = round((profit / revenue) * 100, 2)
    return {"revenue": revenue, "cost": cost, "profit": profit, "margin_pct": margin_pct}


def _lookup_business_policy(args: dict[str, Any]) -> dict[str, Any]:
    # Öz CRM / sənəd axtarışınla əvəz et
    policies = {
        "discount": "Standart endirim həddi 10%-dir; daha çoxu menecer təsdiqi tələb edir.",
        "refund": "Ödənişdən sonrakı 14 gün ərzində istifadə olunmamış xidmət geri qaytarılır.",
        "sla": "İş günləri ərzində ilk cavab hədəfi 2 saatdır.",
    }
    topic = str(args.get("topic", "")).strip().lower()
    return {"topic": topic, "policy": policies.get(topic, "Bu mövzu üzrə qayda tapılmadı.")}


def _send_customer_message(args: dict[str, Any]) -> dict[str, Any]:
    # Təsdiqdən sonra real WhatsApp / e-poçt / CRM göndərişini bura qoş
    return {
        "queued": True,
        "recipient": str(args["recipient"]),
        "message": str(args["message"]),
    }


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="calculate_margin",
            description="Gəlir və maya dəyərinə görə mənfəət və marja faizini hesablayır.",
            parameters={
                "type": "object",
                "properties": {
                    "revenue": {"type": "number", "description": "Satış gəliri"},
                    "cost": {"type": "number", "description": "Maya dəyəri"},
                },
                "required": ["revenue", "cost"],
            },
            handler=_calculate_margin,
        )
    )
    registry.register(
        ToolSpec(
            name="lookup_business_policy",
            description="Daxili biznes qaydalarını yoxlayır (discount, refund, sla).",
            parameters={
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Qayda mövzusu"},
                },
                "required": ["topic"],
            },
            handler=_lookup_business_policy,
        )
    )
    registry.register(
        ToolSpec(
            name="send_customer_message",
            description="Müştəriyə mesaj göndərir (icradan əvvəl insan təsdiqi tələb edir).",
            parameters={
                "type": "object",
                "properties": {
                    "recipient": {"type": "string", "description": "Müştəri ünvanı və ya nömrəsi"},
                    "message": {"type": "string", "description": "Göndəriləcək mətn"},
                },
                "required": ["recipient", "message"],
            },
            handler=_send_customer_message,
            requires_approval=True,
        )
    )
    return registry
