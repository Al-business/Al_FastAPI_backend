import base64
from collections.abc import Callable
from dataclasses import dataclass
import os
from typing import Any

import httpx

from db import SessionStore


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[str, dict[str, Any]], dict[str, Any]]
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

    def execute(self, tenant_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"error": f"Naməlum alət: {name}"}
        try:
            return spec.handler(tenant_id, arguments)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}


def _check_repo(repo: str) -> str:
    clean = repo.strip().strip("/")
    if clean.count("/") != 1:
        raise ValueError("repo 'owner/name' formatında olmalıdır.")
    allowed = {
        r.strip().lower()
        for r in os.getenv("GITHUB_ALLOWED_REPOS", "").split(",")
        if r.strip()
    }
    if allowed and clean.lower() not in allowed:
        raise ValueError(f"Bu repoya icazə yoxdur: {clean}")
    return clean


def _github_headers() -> dict[str, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        raise ValueError("GITHUB_TOKEN mühit dəyişəni təyin edilməyib.")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def build_default_registry(
    store: SessionStore,
    client_factory: Callable[[], httpx.Client] | None = None,
) -> ToolRegistry:
    _ = store
    registry = ToolRegistry()
    make_client = client_factory or (lambda: httpx.Client(timeout=20.0))

    def github_read_file(tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        _ = tenant_id
        repo = _check_repo(str(args["repo"]))
        path = str(args["path"]).strip().lstrip("/")
        ref = str(args.get("ref", "main")).strip() or "main"

        with make_client() as client:
            resp = client.get(
                f"https://api.github.com/repos/{repo}/contents/{path}",
                headers=_github_headers(),
                params={"ref": ref},
            )
            if resp.status_code == 404:
                return {"error": f"Fayl tapılmadı: {repo}/{path} ({ref})"}
            resp.raise_for_status()
            data = resp.json()

        raw = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
        return {"repo": repo, "path": path, "ref": ref, "sha": data["sha"], "content": raw[:12000]}

    def github_propose_pr(tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        _ = tenant_id
        repo = _check_repo(str(args["repo"]))
        path = str(args["path"]).strip().lstrip("/")
        content = str(args["content"])
        commit_message = str(args["commit_message"]).strip()
        branch = str(args["branch"]).strip()
        base_branch = str(args.get("base_branch", "main")).strip() or "main"

        if not branch or branch == base_branch or branch in {"main", "master"}:
            return {"error": "Birbaşa əsas branch-a yazmaq olmaz; yeni branch adı ver."}

        headers = _github_headers()
        with make_client() as client:
            base_ref = client.get(
                f"https://api.github.com/repos/{repo}/git/ref/heads/{base_branch}",
                headers=headers,
            )
            base_ref.raise_for_status()
            base_sha = base_ref.json()["object"]["sha"]

            create_ref = client.post(
                f"https://api.github.com/repos/{repo}/git/refs",
                headers=headers,
                json={"ref": f"refs/heads/{branch}", "sha": base_sha},
            )
            if create_ref.status_code not in {200, 201, 422}:
                create_ref.raise_for_status()

            existing = client.get(
                f"https://api.github.com/repos/{repo}/contents/{path}",
                headers=headers,
                params={"ref": branch},
            )
            put_body: dict[str, Any] = {
                "message": commit_message,
                "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                "branch": branch,
            }
            if existing.status_code == 200:
                put_body["sha"] = existing.json()["sha"]

            put_resp = client.put(
                f"https://api.github.com/repos/{repo}/contents/{path}",
                headers=headers,
                json=put_body,
            )
            put_resp.raise_for_status()

            pr_resp = client.post(
                f"https://api.github.com/repos/{repo}/pulls",
                headers=headers,
                json={
                    "title": commit_message,
                    "head": branch,
                    "base": base_branch,
                    "body": f"Agent təklifi: `{path}` yeniləndi.",
                },
            )
            pr_resp.raise_for_status()
            pr_data = pr_resp.json()

        return {"pr_number": pr_data["number"], "pr_url": pr_data["html_url"], "branch": branch}

    def trigger_render_deploy(tenant_id: str, args: dict[str, Any]) -> dict[str, Any]:
        _ = (tenant_id, args)
        hook_url = os.getenv("RENDER_DEPLOY_HOOK_URL", "").strip()
        if not hook_url.startswith("https://api.render.com/deploy/"):
            return {"error": "RENDER_DEPLOY_HOOK_URL düzgün təyin edilməyib."}

        with make_client() as client:
            resp = client.post(hook_url)
            resp.raise_for_status()
        return {"triggered": True, "status_code": resp.status_code}

    registry.register(
        ToolSpec(
            name="github_read_file",
            description="GitHub reposundan fayl oxuyur.",
            parameters={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/name formatında repo"},
                    "path": {"type": "string", "description": "Fayl yolu"},
                    "ref": {"type": "string", "description": "Branch adı (susmaya görə main)"},
                },
                "required": ["repo", "path"],
            },
            handler=github_read_file,
        )
    )
    registry.register(
        ToolSpec(
            name="github_propose_pr",
            description="Yeni branch-da faylı yeniləyib Pull Request açır (təsdiq tələb edir).",
            parameters={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/name formatında repo"},
                    "path": {"type": "string", "description": "Fayl yolu"},
                    "content": {"type": "string", "description": "Tam yeni fayl məzmunu"},
                    "commit_message": {"type": "string", "description": "Qısa commit/PR başlığı"},
                    "branch": {"type": "string", "description": "Yeni branch adı (main olmaz)"},
                    "base_branch": {"type": "string", "description": "Hədəf branch (susmaya görə main)"},
                },
                "required": ["repo", "path", "content", "commit_message", "branch"],
            },
            handler=github_propose_pr,
            requires_approval=True,
        )
    )
    registry.register(
        ToolSpec(
            name="trigger_render_deploy",
            description="Render Deploy Hook ilə servisi yenidən deploy edir (təsdiq tələb edir).",
            parameters={"type": "object", "properties": {}},
            handler=trigger_render_deploy,
            requires_approval=True,
        )
    )
    return registry
