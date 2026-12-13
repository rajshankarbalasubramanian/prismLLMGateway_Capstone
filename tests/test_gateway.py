
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import app as gateway_app
from models import Base, CacheEntry, RateLimit, RequestLog

# ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class FakeEmbedder:
    """Deterministic lightweight embedder for fast, offline unit/API tests."""

    def encode(self, text: str):
        lower = text.lower()
        # Group semantic paraphrases around shared topic buckets
        if any(k in lower for k in ("password", "reset", "dashboard", "login")):
            vec = np.array([1.0, 0.05, 0.0], dtype=np.float32)
        elif any(k in lower for k in ("capital", "japan", "tokyo", "city")):
            vec = np.array([0.0, 1.0, 0.05], dtype=np.float32)
        else:
            # Deterministic spread based on character sum
            seed = sum(ord(ch) for ch in lower) % 360
            rad = np.deg2rad(seed)
            vec = np.array([0.0, np.cos(rad), np.sin(rad)], dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


@pytest.fixture
def client(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(gateway_app, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(gateway_app, "embed_model", FakeEmbedder())
    gateway_app.app.dependency_overrides[gateway_app.get_db] = override_get_db

    with TestClient(gateway_app.app) as test_client:
        yield test_client, TestingSessionLocal

    gateway_app.app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def _mock_provider_response(content: str = "Mock answer", prompt_tokens: int = 10, completion_tokens: int = 20):
    return {
        "id": "chatcmpl-test-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "openai/gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# 1. Cost Computation
# ---------------------------------------------------------------------------
def test_calculate_cost_matches_pricing_table():
    pricing = json.loads((DATA / "model_pricing.json").read_text(encoding="utf-8"))
    model = "openai/gpt-4o-mini"
    expected_rate = pricing[model]

    cost = gateway_app.calculate_cost(model=model, prompt_tokens=500_000, completion_tokens=250_000)
    expected = (500_000 * expected_rate["input_per_1m"] / 1_000_000) + (
        250_000 * expected_rate["output_per_1m"] / 1_000_000
    )
    assert cost == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 2. Smart Routing ("auto") vs. Length-Only Baseline
# ---------------------------------------------------------------------------
def test_classify_prompt_difficulty_handles_traps_and_beats_baseline():
    short_hard = [{"role": "user", "content": "Explain Raft vs Paxos consensus trade-offs and edge cases?"}]
    long_trivial = [{"role": "user", "content": "ping " * 60}]

    assert gateway_app.classify_prompt_difficulty(short_hard) == "smart"
    assert gateway_app.classify_prompt_difficulty(long_trivial) == "fast"

    eval_path = DATA / "routing_eval.jsonl"
    if eval_path.exists():
        cases = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        smart_correct = sum(
            1
            for c in cases
            if gateway_app.classify_prompt_difficulty([{"role": "user", "content": c["prompt"]}]) == c["expected_tier"]
        )
        baseline_correct = sum(
            1
            for c in cases
            if ("fast" if len(c["prompt"]) < 150 else "smart") == c["expected_tier"]
        )
        assert smart_correct >= baseline_correct


# ---------------------------------------------------------------------------
# 3. Auth, Allowlists, Rate Limits & Budgets
# ---------------------------------------------------------------------------
def test_auth_allowlist_rate_limit_and_budget_enforcement(client):
    test_client, SessionLocal = client

    # Invalid key -> 401
    resp_invalid = test_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer invalid-key-xyz"},
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp_invalid.status_code == 401

    # Disallowed model ("smart" on free-tier key) -> 403 model_not_allowed
    free_key = "prism-sk-free-7g8h9i"
    with patch.object(
        gateway_app,
        "_generate_with_retries_and_fallback",
        new=AsyncMock(return_value=(_mock_provider_response(), "openrouter", False)),
    ):
        resp_disallowed = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {free_key}"},
            json={"model": "smart", "messages": [{"role": "user", "content": "hard question"}]},
        )
        assert resp_disallowed.status_code == 403
        assert resp_disallowed.json()["error"]["code"] == "model_not_allowed"

        # Rate limit exceeded -> 429
        rpm = gateway_app.TENANTS[free_key]["rate_limit"]["requests_per_minute"]
        statuses = []
        for i in range(rpm + 2):
            r = test_client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {free_key}"},
                json={"model": "fast", "messages": [{"role": "user", "content": f"Unique rate prompt {i}"}]},
            )
            statuses.append(r.status_code)
        assert 429 in statuses

    # Budget exhausted -> 403 budget_exhausted
    budget_key = "prism-sk-budget-demo-0j1k2l"
    budget_limit = float(gateway_app.TENANTS[budget_key]["monthly_budget_usd"])
    db = SessionLocal()
    try:
        db.add(
            RequestLog(
                id="log-budget-exhausted",
                virtual_key=budget_key,
                requested_model="fast",
                upstream_provider="openrouter",
                status=200,
                prompt_tokens=100,
                completion_tokens=100,
                cost_usd=budget_limit + 0.01,
                fallback=False,
                created_at=1700000000,
            )
        )
        db.commit()
    finally:
        db.close()

    resp_budget = test_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {budget_key}"},
        json={"model": "fast", "messages": [{"role": "user", "content": "Should fail budget"}]},
    )
    assert resp_budget.status_code == 403
    assert resp_budget.json().get("error") == "budget_exhausted"


# ---------------------------------------------------------------------------
# 4. Semantic Cache Decisions, Thresholds & Per-Tenant Scoping
# ---------------------------------------------------------------------------
def test_semantic_cache_scoping_and_thresholds(client):
    test_client, _ = client
    tenant_a = "prism-sk-free-7g8h9i"
    tenant_b = "prism-sk-research-4d5e6f"

    with patch.object(
        gateway_app,
        "_generate_with_retries_and_fallback",
        new=AsyncMock(return_value=(_mock_provider_response("Cached answer"), "openrouter", False)),
    ):
        # First call for Tenant A -> cache miss
        r1 = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {tenant_a}"},
            json={"model": "fast", "messages": [{"role": "user", "content": "How do I reset my password?"}]},
        )
        assert r1.status_code == 200
        assert r1.headers["x-prism-cache"] == "miss"

        # Paraphrased prompt for Tenant A -> cache hit
        r2 = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {tenant_a}"},
            json={"model": "fast", "messages": [{"role": "user", "content": "Reset dashboard password steps"}]},
        )
        assert r2.status_code == 200
        assert r2.headers["x-prism-cache"] == "hit"
        assert r2.headers["x-prism-cost-usd"] == "0.00000000"

        # Same prompt under Tenant B -> must NOT leak Tenant A's cache (miss)
        r3 = test_client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {tenant_b}"},
            json={"model": "fast", "messages": [{"role": "user", "content": "How do I reset my password?"}]},
        )
        assert r3.status_code == 200
        assert r3.headers["x-prism-cache"] == "miss"