import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
from fastapi import Depends, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sentence_transformers import SentenceTransformer
from sqlalchemy import Integer, func
from sqlalchemy.orm import Session

from database import SessionLocal, engine
from models import Base, CacheEntry, RateLimit, RequestLog
from providers.fallback_provider import FallbackProvider
from providers.openrouter_provider import OpenRouterProvider

bearer_scheme = HTTPBearer(auto_error=False)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}

HARD_KEYWORDS = {
    "prove", "derivation", "derive", "algorithm", "complexity", "big-o", "dynamic programming",
    "distributed", "consensus", "raft", "paxos", "sharding", "deadlock", "concurrency",
    "race condition", "optimize", "architecture", "trade-offs", "tradeoffs", "differential",
    "integral", "eigenvalue", "quantum", "cryptography", "formal proof", "debug this",
    "why does this fail", "edge cases", "sql query plan", "latency bottleneck",
}

TRIVIAL_PREFIXES = (
    "repeat after me",
    "say hello",
    "translate hi",
    "ping",
    "echo:",
)


def classify_prompt_difficulty(messages: list[dict]) -> str:
    combined = " ".join(
        str(m.get("content", "")) for m in messages if m.get("role") in ("user", "system")
    ).strip()
    lower = combined.lower()

    if not combined:
        return "fast"

    words = lower.split()
    unique_ratio = len(set(words)) / max(1, len(words))
    if len(words) > 40 and unique_ratio < 0.25:
        return "fast"
    if any(lower.startswith(p) for p in TRIVIAL_PREFIXES) and len(words) < 25:
        return "fast"

    score = 0
    if "```" in combined or "`" in combined:
        score += 2
    if any(sym in combined for sym in ("∑", "∫", "∀", "∃", "⇒", "≠", "≤", "≥", "O(", "λ")):
        score += 2

    keyword_hits = sum(1 for kw in HARD_KEYWORDS if kw in lower)
    score += min(4, keyword_hits * 2)

    if combined.count("?") >= 2:
        score += 1
    if any(phrase in lower for phrase in ("step by step", "compare and contrast", "pros and cons", "with edge cases")):
        score += 1
    if len(words) > 60 and unique_ratio >= 0.45:
        score += 1

    return "smart" if score >= 2 else "fast"


def cosine_similarity(vec_a: list, vec_b: list) -> float:
    a, b = np.array(vec_a), np.array(vec_b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else 0.0


Base.metadata.create_all(bind=engine)

with (DATA / "seed_keys.json").open(encoding="utf-8") as file:
    TENANTS = {
        tenant["virtual_key"]: tenant
        for tenant in json.load(file)["tenants"]
    }

with (DATA / "model_pricing.json").open(encoding="utf-8") as file:
    PRICING = json.load(file)

ALIASES = {
    "fast": "openai/gpt-4o-mini",
    "smart": "anthropic/claude-3.5-sonnet",
}

app = FastAPI(title="Prism starter gateway")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def error(status: int, code: str, message: str):
    return JSONResponse(
        status_code=status,
        content={"error": {"type": code, "code": code, "message": message}},
    )


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = PRICING.get(model, {"input_per_1m": 0.15, "output_per_1m": 0.60})
    input_cost = prompt_tokens * price["input_per_1m"] / 1_000_000
    output_cost = completion_tokens * price["output_per_1m"] / 1_000_000
    return input_cost + output_cost


def log_success(
    db: Session,
    virtual_key: str,
    requested_model: str,
    provider: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    fallback: bool,
):
    log_entry = RequestLog(
        id=str(uuid.uuid4()),
        virtual_key=virtual_key,
        requested_model=requested_model,
        upstream_provider=provider,
        status=200,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        fallback=fallback,
        created_at=int(time.time()),
    )
    db.add(log_entry)
    db.commit()


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _is_transient_http_error(exc: httpx.HTTPStatusError) -> bool:
    return exc.response.status_code in TRANSIENT_STATUS_CODES


async def _generate_with_retries_and_fallback(messages: list[dict], model: str) -> tuple[dict, str, bool]:
    """Retries OpenRouter with exponential backoff; falls back to FallbackProvider if needed."""
    primary = OpenRouterProvider()
    force_fail = os.getenv("PRISM_FORCE_PRIMARY_FAIL", "false").lower() == "true"
    max_retries = 2

    if primary.api_key and not force_fail:
        for attempt in range(max_retries + 1):
            try:
                result = await primary.generate(messages=messages, model=model)
                return result, "openrouter", False
            except httpx.HTTPStatusError as exc:
                if _is_transient_http_error(exc) and attempt < max_retries:
                    await asyncio.sleep(0.4 * (2 ** attempt))
                    continue
                break
            except httpx.RequestError:
                if attempt < max_retries:
                    await asyncio.sleep(0.4 * (2 ** attempt))
                    continue
                break

    fallback_provider = FallbackProvider()
    result = await fallback_provider.generate(messages=messages, model=model)
    return result, fallback_provider.name, True


@app.get("/health")
def health():
    return {"status": "ok", "service": "prism-starter"}


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: dict,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
):
    # 1. Authenticate using a Prism virtual key
    if credentials is None or not credentials.credentials:
        return error(401, "authentication_error", "Provide a Prism virtual key.")

    virtual_key = credentials.credentials.strip()
    tenant = TENANTS.get(virtual_key)
    if tenant is None:
        return error(401, "authentication_error", "Unknown Prism virtual key.")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return error(400, "invalid_request_error", "messages must be a non-empty list.")

    stream_requested = bool(payload.get("stream", False))

    # 2. Rate Limiting (sliding 60-second window)
    now = int(time.time())
    window_start = now - 60
    recent_count = (
        db.query(RateLimit)
        .filter(RateLimit.key == virtual_key, RateLimit.request_time >= window_start)
        .count()
    )
    rpm_limit = tenant.get("rate_limit", {}).get("requests_per_minute", tenant.get("rate_limit_rpm", 10))
    if recent_count >= rpm_limit:
        return error(429, "rate_limit_exceeded", "Rate limit exceeded.")

    db.add(RateLimit(key=virtual_key, request_time=now))
    db.commit()

    # 3. Monthly Budget Enforcement
    total_spent = (
        db.query(func.coalesce(func.sum(RequestLog.cost_usd), 0.0))
        .filter(RequestLog.virtual_key == virtual_key)
        .scalar()
    )
    if float(total_spent) >= float(tenant.get("monthly_budget_usd", 10.0)):
        return JSONResponse(status_code=403, content={"error": "budget_exhausted"})

    # 4. Smart Routing & Model Validation
    requested_model = payload.get("model")
    if not isinstance(requested_model, str):
        return error(400, "invalid_request_error", "A model alias is required.")

    if requested_model == "auto":
        requested_model = classify_prompt_difficulty(messages)

    if requested_model not in ALIASES:
        return error(404, "not_found_error", f"Unsupported model alias: {requested_model}")

    if requested_model not in tenant.get("model_allowlist", []):
        return error(403, "model_not_allowed", "This key is not allowed to use that model.")

    upstream_model = ALIASES[requested_model]
    user_prompt = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), ""
    )

    # 5. Streaming Pass-Through (with fallback support)
    if stream_requested:
        primary = OpenRouterProvider()
        fallback_provider = FallbackProvider()
        force_fail = os.getenv("PRISM_FORCE_PRIMARY_FAIL", "false").lower() == "true"

        used_provider = "openrouter"
        used_fallback = False
        stream_iter = None
        first_line = None

        if primary.api_key and not force_fail:
            for attempt in range(2):
                try:
                    candidate_iter = primary.stream_generate(messages=messages, model=upstream_model)
                    first_line = await anext(candidate_iter, None)
                    stream_iter = candidate_iter
                    break
                except (httpx.HTTPStatusError, httpx.RequestError):
                    if attempt == 0:
                        await asyncio.sleep(0.4)

        if stream_iter is None:
            used_provider = fallback_provider.name
            used_fallback = True
            stream_iter = fallback_provider.stream_generate(messages=messages, model=upstream_model)
            first_line = await anext(stream_iter, None)

        async def event_generator():
            collected_text: list[str] = []
            final_usage: dict | None = None
            sent_done = False

            def process_line(line: str) -> str | None:
                nonlocal final_usage
                clean = line.strip()
                if not clean.startswith("data:"):
                    return None
                data_str = clean.removeprefix("data:").strip()
                if data_str == "[DONE]":
                    return "data: [DONE]\n\n"
                try:
                    chunk = json.loads(data_str)
                    if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                        final_usage = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        if isinstance(delta, dict) and delta.get("content"):
                            collected_text.append(delta["content"])
                except json.JSONDecodeError:
                    pass
                return f"{clean}\n\n"

            try:
                if first_line is not None:
                    formatted = process_line(first_line)
                    if formatted:
                        yield formatted
                        if formatted.strip() == "data: [DONE]":
                            sent_done = True

                if not sent_done and stream_iter is not None:
                    async for line in stream_iter:
                        formatted = process_line(line)
                        if formatted:
                            yield formatted
                            if formatted.strip() == "data: [DONE]":
                                sent_done = True
                                break

                if not sent_done:
                    yield "data: [DONE]\n\n"
            finally:
                completion_str = "".join(collected_text)
                if final_usage:
                    prompt_tokens = int(final_usage.get("prompt_tokens", 0))
                    completion_tokens = int(final_usage.get("completion_tokens", 0))
                else:
                    prompt_tokens = _estimate_tokens(user_prompt)
                    completion_tokens = _estimate_tokens(completion_str)

                cost = calculate_cost(upstream_model, prompt_tokens, completion_tokens)
                log_db = SessionLocal()
                try:
                    log_success(
                        db=log_db,
                        virtual_key=virtual_key,
                        requested_model=requested_model,
                        provider=used_provider,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=cost,
                        fallback=used_fallback,
                    )
                finally:
                    log_db.close()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "x-prism-provider": f"{used_provider}/{upstream_model}",
                "x-prism-cache": "miss",
                "x-prism-fallback": "true" if used_fallback else "false",
                "x-prism-cost-usd": "0.00000000",
            },
        )

    # 6. Tenant-Scoped Semantic Cache Lookup (non-streaming)
    cache_cfg = tenant.get("semantic_cache", {})
    cache_enabled = bool(cache_cfg.get("enabled", True))
    cache_threshold = float(cache_cfg.get("similarity_threshold", 0.88))
    query_vec = embed_model.encode(user_prompt).tolist() if cache_enabled else []

    if cache_enabled:
        cached_rows = db.query(CacheEntry).filter(CacheEntry.key == virtual_key).all()
        for row in cached_rows:
            score = cosine_similarity(query_vec, json.loads(str(row.embedding)))
            if score >= cache_threshold:
                cached_result = json.loads(str(row.response))
                log_success(
                    db=db,
                    virtual_key=virtual_key,
                    requested_model=requested_model,
                    provider="cache",
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=0.0,
                    fallback=False,
                )
                return JSONResponse(
                    content=cached_result,
                    headers={
                        "x-prism-provider": f"cache/{upstream_model}",
                        "x-prism-cache": "hit",
                        "x-prism-fallback": "false",
                        "x-prism-cost-usd": "0.00000000",
                    },
                )

    # 7. Call Primary Provider with Retries + Fallback
    result, used_provider, used_fallback = await _generate_with_retries_and_fallback(
        messages=messages, model=upstream_model
    )

    if cache_enabled:
        db.add(
            CacheEntry(
                key=virtual_key,
                prompt=user_prompt,
                embedding=json.dumps(query_vec),
                response=json.dumps(result),
            )
        )
        db.commit()

    usage = result.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    cost = calculate_cost(upstream_model, prompt_tokens, completion_tokens)

    log_success(
        db=db,
        virtual_key=virtual_key,
        requested_model=requested_model,
        provider=used_provider,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
        fallback=used_fallback,
    )

    return JSONResponse(
        content=result,
        headers={
            "x-prism-provider": f"{used_provider}/{upstream_model}",
            "x-prism-cache": "miss",
            "x-prism-fallback": "true" if used_fallback else "false",
            "x-prism-cost-usd": f"{cost:.8f}",
        },
    )

@app.get("/admin/ops")
def ops_summary(limit: int = 25, db: Session = Depends(get_db)):
    """Aggregates cache hit rate, per-key usage, and recent request logs."""
    all_logs = db.query(RequestLog).order_by(RequestLog.created_at.desc()).all()

    total_requests = len(all_logs)
    cache_hits = sum(1 for row in all_logs if str(getattr(row, "upstream_provider", "")) == "cache")
    cache_hit_rate = round((cache_hits / total_requests) * 100, 2) if total_requests > 0 else 0.0
    total_cost_usd = round(
        sum(float(getattr(row, "cost_usd", None) or 0.0) for row in all_logs),
        8,
    )
    total_fallbacks = sum(1 for row in all_logs if bool(getattr(row, "fallback", False)))

    usage_by_key = []
    for virtual_key, tenant in TENANTS.items():
        key_rows = [row for row in all_logs if str(getattr(row, "virtual_key", "")) == virtual_key]
        key_hits = sum(1 for row in key_rows if str(getattr(row, "upstream_provider", "")) == "cache")
        key_count = len(key_rows)
        key_prompt_tokens = sum(int(getattr(row, "prompt_tokens", None) or 0) for row in key_rows)
        key_completion_tokens = sum(
            int(getattr(row, "completion_tokens", None) or 0) for row in key_rows
        )
        key_cost_usd = round(
            sum(float(getattr(row, "cost_usd", None) or 0.0) for row in key_rows),
            8,
        )
        key_fallbacks = sum(1 for row in key_rows if bool(getattr(row, "fallback", False)))

        usage_by_key.append(
            {
                "virtual_key": virtual_key,
                "team": str(tenant.get("team", "unknown")),
                "requests": key_count,
                "cache_hits": key_hits,
                "cache_hit_rate_pct": round((key_hits / key_count) * 100, 2) if key_count > 0 else 0.0,
                "prompt_tokens": key_prompt_tokens,
                "completion_tokens": key_completion_tokens,
                "cost_usd": key_cost_usd,
                "monthly_budget_usd": float(tenant.get("monthly_budget_usd", 0.0)),
                "fallbacks": key_fallbacks,
            }
        )

    recent_requests = [
        {
            "id": str(getattr(row, "id", "")),
            "virtual_key": str(getattr(row, "virtual_key", "")),
            "requested_model": str(getattr(row, "requested_model", "")),
            "upstream_provider": str(getattr(row, "upstream_provider", "")),
            "cache_status": "hit" if str(getattr(row, "upstream_provider", "")) == "cache" else "miss",
            "status": int(getattr(row, "status", None) or 200),
            "prompt_tokens": int(getattr(row, "prompt_tokens", None) or 0),
            "completion_tokens": int(getattr(row, "completion_tokens", None) or 0),
            "cost_usd": round(float(getattr(row, "cost_usd", None) or 0.0), 8),
            "fallback": bool(getattr(row, "fallback", False)),
            "created_at": int(getattr(row, "created_at", None) or 0),
        }
        for row in all_logs[: max(1, min(limit, 100))]
    ]

    return {
        "overall": {
            "total_requests": total_requests,
            "cache_hits": cache_hits,
            "cache_hit_rate_pct": cache_hit_rate,
            "total_cost_usd": total_cost_usd,
            "total_fallbacks": total_fallbacks,
        },
        "usage_by_key": usage_by_key,
        "recent_requests": recent_requests,
    }
@app.get("/ops", response_class=HTMLResponse)
def ops_console():
    """Lightweight HTML/JS Ops Console displaying usage by key, cache hit rate, and recent requests."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prism Gateway — Ops Console</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .sub { color: #94a3b8; margin-bottom: 20px; font-size: 14px; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }
    .card .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; }
    .card .val { font-size: 22px; font-weight: bold; margin-top: 6px; color: #38bdf8; }
    h2 { font-size: 18px; margin: 24px 0 10px; }
    table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; font-size: 13px; }
    th, td { padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; }
    th { background: #0b1120; color: #cbd5e1; }
    .hit { color: #4ade80; font-weight: bold; }
    .miss { color: #facc15; }
    .btn { background: #2563eb; color: white; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }
    .btn:hover { background: #1d4ed8; }
    .toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
  </style>
</head>
<body>
  <div class="toolbar">
    <div>
      <h1>Prism LLM Gateway — Ops Console</h1>
      <div class="sub">Multi-tenant metering, semantic cache hit rate, and request audit log</div>
    </div>
    <button class="btn" onclick="loadOps()">Refresh Now</button>
  </div>

  <div class="cards" id="summary-cards"></div>

  <h2>Usage by Key</h2>
  <table>
    <thead>
      <tr>
        <th>Team</th>
        <th>Virtual Key</th>
        <th>Requests</th>
        <th>Cache Hit %</th>
        <th>Prompt Tokens</th>
        <th>Completion Tokens</th>
        <th>Cost (USD)</th>
        <th>Budget (USD)</th>
        <th>Fallbacks</th>
      </tr>
    </thead>
    <tbody id="usage-body"></tbody>
  </table>

  <h2>Recent Requests</h2>
  <table>
    <thead>
      <tr>
        <th>Time</th>
        <th>Virtual Key</th>
        <th>Model</th>
        <th>Provider</th>
        <th>Cache</th>
        <th>Status</th>
        <th>Tokens (In/Out)</th>
        <th>Cost (USD)</th>
        <th>Fallback</th>
      </tr>
    </thead>
    <tbody id="requests-body"></tbody>
  </table>

  <script>
    async function loadOps() {
      const res = await fetch('/admin/ops?limit=25');
      const data = await res.json();
      const o = data.overall;

      document.getElementById('summary-cards').innerHTML = `
        <div class="card"><div class="label">Total Requests</div><div class="val">${o.total_requests}</div></div>
        <div class="card"><div class="label">Cache Hit Rate</div><div class="val">${o.cache_hit_rate_pct}%</div></div>
        <div class="card"><div class="label">Cache Hits</div><div class="val">${o.cache_hits}</div></div>
        <div class="card"><div class="label">Total Cost (USD)</div><div class="val">$${o.total_cost_usd}</div></div>
        <div class="card"><div class="label">Fallbacks</div><div class="val">${o.total_fallbacks}</div></div>
      `;

      document.getElementById('usage-body').innerHTML = data.usage_by_key.map(k => `
        <tr>
          <td>${k.team}</td>
          <td><code>${k.virtual_key}</code></td>
          <td>${k.requests}</td>
          <td>${k.cache_hit_rate_pct}%</td>
          <td>${k.prompt_tokens}</td>
          <td>${k.completion_tokens}</td>
          <td>$${k.cost_usd}</td>
          <td>$${k.monthly_budget_usd}</td>
          <td>${k.fallbacks}</td>
        </tr>
      `).join('');

      document.getElementById('requests-body').innerHTML = data.recent_requests.map(r => {
        const dt = r.created_at ? new Date(r.created_at * 1000).toLocaleTimeString() : '-';
        const cacheCls = r.cache_status === 'hit' ? 'hit' : 'miss';
        return `
          <tr>
            <td>${dt}</td>
            <td><code>${r.virtual_key}</code></td>
            <td>${r.requested_model}</td>
            <td>${r.upstream_provider}</td>
            <td class="${cacheCls}">${r.cache_status}</td>
            <td>${r.status}</td>
            <td>${r.prompt_tokens} / ${r.completion_tokens}</td>
            <td>$${r.cost_usd}</td>
            <td>${r.fallback ? 'true' : 'false'}</td>
          </tr>
        `;
      }).join('');
    }

    loadOps();
    setInterval(loadOps, 5000);
  </script>
</body>
</html>
"""


@app.get("/admin/usage")
def usage(key: str, db: Session = Depends(get_db)):
    if key not in TENANTS:
        return error(404, "not_found_error", "Unknown virtual key.")

    result = (
        db.query(
            func.count(RequestLog.id),
            func.sum(RequestLog.prompt_tokens),
            func.sum(RequestLog.completion_tokens),
            func.sum(RequestLog.cost_usd),
            func.sum(func.cast(RequestLog.fallback, Integer)),
        )
        .filter(RequestLog.virtual_key == key)
        .first()
    )

    requests_count = int(result[0]) if result and result[0] is not None else 0
    prompt_tokens = int(result[1]) if result and result[1] is not None else 0
    completion_tokens = int(result[2]) if result and result[2] is not None else 0
    cost_usd = float(result[3]) if result and result[3] is not None else 0.0
    fallbacks = int(result[4]) if result and result[4] is not None else 0

    return {
        "key": key,
        "requests": requests_count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 8),
        "fallbacks": fallbacks,
    }