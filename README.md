# Prism LLM Gateway Capstone

## Overview

Prism is a multi-tenant LLM Gateway that provides intelligent request routing, provider failover, semantic caching, budget enforcement, usage tracking, rate limiting, and operational monitoring.

The gateway exposes a unified API for accessing language models while automatically selecting providers, caching responses, enforcing usage limits, and maintaining operational visibility.

---

# Features

## Core Features

- Multi-provider LLM routing
- Provider adapter architecture
- Automatic provider failover
- Semantic caching
- Monthly budget controls
- Sliding-window rate limits
- Usage tracking
- Administrative dashboards
- Dockerized deployment

---

# Architecture

Client Applications
↓
Prism Gateway
↓
Routing Layer
↓
Provider Layer
↓
OpenRouter / Fallback Providers

## Components

### Provider Adapter Pattern

The gateway uses a provider abstraction layer:

- OpenRouterProvider
- FallbackProvider
- Mock Provider (`scripts/mock_provider.py`)

This design allows new providers to be added without changing gateway logic.

---

### Intelligent Routing

Three virtual aliases are supported:

| Alias | Description |
|---------|-------------|
| fast | Low-cost provider |
| smart | Higher-quality provider |
| auto | Difficulty-aware routing |

The Auto mode evaluates prompt complexity and selects the most appropriate provider.

---

### Failover Strategy

If a provider becomes unavailable:

1. Retry with exponential backoff
2. Attempt provider failover
3. Return response from backup provider

---

### Semantic Cache

Tenant-scoped semantic caching reduces latency and cost.

Configuration:

```json
{
  "enabled": true,
  "similarity_threshold": 0.85
}
```

Benefits:

- Reduced costs
- Faster response times
- Improved user experience

---

### Rate Limiting

Sliding-window Rate Limiting:

- Requests Per Minute (RPM)
- Tenant-specific limits
- Over-admission protection

---

### Budget Controls

Monthly tenant budgets are enforced using:

- Usage tracking
- Runtime budget validation
- Cost accounting

---

# Project Structure

```text
app.py
database.py
models.py
providers/
scripts/
tests/
data/
Dockerfile
docker-compose.yml
README.md
```

---

# Setup Instructions (Local)

## Clone Repository

```bash
git clone https://github.com/rajshankarbalasubramanian/prismLLMGateway_Capstone.git
cd prismLLMGateway_Capstone
```

## Create Virtual Environment

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### Linux / Mac

```bash
source .venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Configure Environment

Create `.env`

```env
DATABASE_URL=postgresql://...
OPENROUTER_API_KEY=...
```

## Run Application

```bash
python app.py
```

---

# Docker Deployment

## Build and Start

```bash
docker compose up --build
```

## Verify Containers

```bash
docker compose ps
```

Expected:

```text
db        healthy
gateway   running
```

---

# Mock Provider Demo

Run:

```bash
python scripts/mock_provider.py
```

The mock provider simulates external LLM behavior for testing and demonstrations.

---

# Seeded Virtual Keys

Located in:

```text
data/seed_keys.json
```

Available aliases:

- fast
- smart
- auto

---

# Response Headers

Every completion response may include:

| Header | Description |
|----------|-------------|
| x-prism-provider | Selected provider |
| x-prism-cache | cache hit/miss |
| x-prism-fallback | failover status |
| x-prism-cost-usd | request cost |

---

# API Endpoints

## Chat Completion

```http
POST /v1/chat/completions
```

---

## Health Check

```http
GET /health
```

---

## Usage Dashboard

```http
GET /admin/usage
```

---

## Operations Dashboard

```http
GET /admin/ops
```

---

## Ops Page

```http
GET /ops
```

---

# Verification Report

## Smoke Test Results

```text
Paste actual smoke_test.py output here
```

Result:

✅ Passed

---

## Load Test Results

```text
Throughput:
Average Latency:
P95 Latency:
Success Rate:
```

Paste actual values from load_test.py.

---

## Routing Evaluation

Dataset:

```text
data/routing_eval.jsonl
```

Results:

```text
Routing Accuracy:
Length-Only Baseline:
Improvement:
```

Paste your actual values.

---

## Cache Performance

```text
Total Requests:
Cache Hits:
Cache Misses:
Cache Hit Rate:
```

Paste actual values.

---

# Known Limitations

## Embedding Initialization

Semantic-search embeddings are loaded in-process which increases startup time and memory consumption.

## Sliding Window Queries

Rate-limit calculations may become more expensive under extremely high concurrency levels.

## Mock Provider

Mock provider responses do not fully represent real-world LLM behavior.

---

# Future Improvements

- Redis distributed caching
- Distributed rate limiter
- Additional providers
- Prometheus metrics
- Kubernetes deployment

---

# Demo Video

Video Link:

(Add your Loom / Drive / YouTube URL here)

---

# GitHub Repository

Repository Link:

https://github.com/rajshankarbalasubramanian/prismLLMGateway_Capstone

---

# Author

Rajshankar Balasubramanian

Prism LLM Gateway Capstone Submission
