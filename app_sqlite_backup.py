import json
import sqlite3
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DB_PATH = ROOT / "prism.db"

with (DATA / "seed_keys.json").open(encoding="utf-8") as file:
    TENANTS = {
        tenant["virtual_key"]: tenant
        for tenant in json.load(file)["tenants"]
    }

with (DATA / "model_pricing.json").open(encoding="utf-8") as file:
    PRICING = json.load(file)

# These are the sample mock-provider addresses from the supplied config.
# The mock provider credentials are not real secrets.
ALIASES = {
    "fast": [
        ("alpha", "http://127.0.0.1:9001/v1", "alpha-small"),
        ("beta", "http://127.0.0.1:9002/v1", "beta-small"),
    ],
    "smart": [
        ("alpha", "http://127.0.0.1:9001/v1", "alpha-large"),
        ("beta", "http://127.0.0.1:9002/v1", "beta-large"),
    ],
}

app = FastAPI(title="Prism starter gateway")


def initialize_database():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS request_logs (
                id TEXT PRIMARY KEY,
                virtual_key TEXT NOT NULL,
                requested_model TEXT NOT NULL,
                upstream_provider TEXT NOT NULL,
                status INTEGER NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                fallback INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
        """)


initialize_database()


def error(status: int, code: str, message: str):
    return JSONResponse(
        status_code=status,
        content={"error": {"type": code, "code": code, "message": message}},
    )


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = PRICING[model]
    input_cost = prompt_tokens * price["input_per_1m"] / 1_000_000
    output_cost = completion_tokens * price["output_per_1m"] / 1_000_000
    return input_cost + output_cost


def log_success(
    virtual_key: str,
    requested_model: str,
    provider: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    fallback: bool,
):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            INSERT INTO request_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                virtual_key,
                requested_model,
                provider,
                200,
                prompt_tokens,
                completion_tokens,
                cost_usd,
                int(fallback),
                time.time(),
            ),
        )


@app.get("/health")
def health():
    return {"status": "ok", "service": "prism-starter"}


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: dict,
    authorization: str | None = Header(default=None),
):
    # Authenticate using a Prism virtual key.
    if not authorization or not authorization.startswith("Bearer "):
        return error(401, "authentication_error", "Provide a Prism virtual key.")

    virtual_key = authorization.removeprefix("Bearer ").strip()
    tenant = TENANTS.get(virtual_key)

    if tenant is None:
        return error(401, "authentication_error", "Unknown Prism virtual key.")

    requested_model = payload.get("model")
    if not isinstance(requested_model, str):
        return error(400, "invalid_request_error", "A model alias is required.")

    # This first version supports only fast and smart.
    # Add auto routing as a separate milestone.
    if requested_model not in ALIASES:
        return error(404, "not_found_error", f"Unsupported model alias: {requested_model}")

    if requested_model not in tenant.get("model_allowlist", []):
        return error(403, "model_not_allowed", "This key is not allowed to use that model.")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return error(400, "invalid_request_error", "messages must be a non-empty list.")

    # This starter only implements non-streaming requests.
    if payload.get("stream"):
        return error(
            501,
            "not_implemented",
            "Streaming is a planned next step; this starter does not support it yet.",
        )

    last_error = "No provider responded successfully."

    # Try the primary provider, then the configured fallback.
    for index, (provider, base_url, upstream_model) in enumerate(ALIASES[requested_model]):
        upstream_payload = dict(payload)
        upstream_payload["model"] = upstream_model

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    f"{base_url}/chat/completions",
                    json=upstream_payload,
                    headers={"Authorization": f"Bearer mock-key-{provider}"},
                )

            if response.status_code >= 500 or response.status_code == 429:
                last_error = f"{provider} returned HTTP {response.status_code}."
                continue

            if response.status_code >= 400:
                return error(502, "upstream_error", f"{provider} rejected the request.")

            result = response.json()
            usage = result.get("usage", {})
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            cost = calculate_cost(upstream_model, prompt_tokens, completion_tokens)
            used_fallback = index > 0

            log_success(
                virtual_key=virtual_key,
                requested_model=requested_model,
                provider=provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                fallback=used_fallback,
            )

            return JSONResponse(
                content=result,
                headers={
                    "x-prism-provider": f"{provider}/{upstream_model}",
                    "x-prism-cache": "miss",
                    "x-prism-fallback": str(used_fallback).lower(),
                    "x-prism-cost-usd": f"{cost:.8f}",
                },
            )

        except httpx.TimeoutException:
            last_error = f"{provider} timed out."
        except httpx.RequestError as exc:
            last_error = f"{provider} could not be reached: {exc.__class__.__name__}."

    return error(502, "upstream_error", last_error)


@app.get("/admin/usage")
def usage(key: str):
    if key not in TENANTS:
        return error(404, "not_found_error", "Unknown virtual key.")

    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(SUM(prompt_tokens), 0),
                COALESCE(SUM(completion_tokens), 0),
                COALESCE(SUM(cost_usd), 0),
                COALESCE(SUM(fallback), 0)
            FROM request_logs
            WHERE virtual_key = ?
            """,
            (key,),
        ).fetchone()

    return {
        "key": key,
        "requests": row[0],
        "prompt_tokens": row[1],
        "completion_tokens": row[2],
        "cost_usd": round(row[3], 8),
        "fallbacks": row[4],
    }