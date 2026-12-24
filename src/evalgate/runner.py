"""Declarative YAML contract runner for multi-tenant RBAC/IDOR, idempotency, and SSE endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import httpx
import yaml

from evalgate.sse import parse_and_validate_sse_body


def _lookup_path(obj: Any, dot_path: str) -> Any:
    curr = obj
    for part in dot_path.split("."):
        if isinstance(curr, dict):
            curr = curr[part]
        elif isinstance(curr, list):
            curr = curr[int(part)]
        else:
            raise KeyError(dot_path)
    return curr


class ContractRunner:
    """Executes declarative YAML API & streaming contract suites against any HTTP base_url or ASGI app."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", asgi_app: Any = None) -> None:
        self.base_url = base_url
        self.asgi_app = asgi_app

    def _build_client(self) -> httpx.AsyncClient:
        if self.asgi_app is not None:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.asgi_app),
                base_url=self.base_url,
                timeout=15.0,
            )
        return httpx.AsyncClient(base_url=self.base_url, timeout=15.0)

    async def run_yaml(self, yaml_path: Path) -> dict[str, Any]:
        spec = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        tokens: dict[str, str] = spec.get("tokens", {})
        case_results: list[dict[str, Any]] = []

        async with self._build_client() as client:
            for case in spec.get("cases", []):
                cid = str(case["id"])
                name = str(case["name"])
                failures: list[str] = []

                for step_idx, step in enumerate(case.get("steps", []), start=1):
                    method = str(step.get("method", "GET")).upper()
                    path = str(step["path"])
                    headers: dict[str, str] = dict(step.get("headers") or {})
                    token_alias = step.get("auth")
                    if token_alias:
                        raw_tok = tokens.get(token_alias, token_alias)
                        headers["Authorization"] = f"Bearer {raw_tok}"

                    resp = await client.request(method, path, headers=headers, json=step.get("json"))

                    expect_status = step.get("expect_status")
                    if expect_status is not None and resp.status_code != int(expect_status):
                        failures.append(
                            f"Step {step_idx} ({method} {path}): expected HTTP {expect_status}, got {resp.status_code}"
                        )
                        continue

                    if step.get("expect_sse"):
                        ctype = resp.headers.get("content-type", "")
                        if "text/event-stream" not in ctype:
                            failures.append(f"Step {step_idx}: expected text/event-stream, got {ctype!r}")
                        sse_res = parse_and_validate_sse_body(resp.text)
                        if not sse_res.passed:
                            failures.extend(f"Step {step_idx} SSE: {e}" for e in sse_res.errors)
                        if step.get("expect_degraded") is True and not sse_res.degraded:
                            failures.append(f"Step {step_idx}: expected degraded fallback SSE frame")
                        continue

                    if step.get("json_checks"):
                        body = resp.json()
                        for chk in step["json_checks"]:
                            try:
                                actual = _lookup_path(body, chk["path"])
                            except Exception:
                                failures.append(f"Step {step_idx}: missing JSON path '{chk['path']}'")
                                continue
                            if "eq" in chk and actual != chk["eq"]:
                                failures.append(
                                    f"Step {step_idx} [{chk['path']}]: expected {chk['eq']!r}, got {actual!r}"
                                )
                            if "len_eq" in chk and len(actual) != int(chk["len_eq"]):
                                failures.append(
                                    f"Step {step_idx} len({chk['path']}): expected {chk['len_eq']}, got {len(actual)}"
                                )

                case_results.append(
                    {
                        "id": cid,
                        "name": name,
                        "passed": len(failures) == 0,
                        "failures": failures,
                    }
                )

        return {
            "suite": spec.get("suite_name", yaml_path.name),
            "passed": all(c["passed"] for c in case_results),
            "total": len(case_results),
            "passed_count": sum(1 for c in case_results if c["passed"]),
            "cases": case_results,
        }
