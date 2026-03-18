# AI Alpha Engine

AI Alpha Engine is a prediction-market research and signal system. It collects news and social data, turns them into a persistent knowledge graph, produces independent probability estimates for market events, and compares those estimates against live market prices to generate signals.

The project now goes beyond plain `AI vs Polymarket` mispricing detection. It also supports:
- direct `Polymarket vs Manifold` spread/arbitrage signals
- `Polymarket vs Metaculus` crowd-divergence signals
- persistent backtesting and calibration reporting
- dashboard visibility and JSON/CSV export

## Architecture At A Glance

```text
ingest/       -> RSS, Twitter/X, and Reddit collectors
graphrag/     -> incremental GraphRAG builder and evidence retrieval
agents/       -> OASIS-style multi-agent simulation
estimator/    -> LLM + OASIS ensemble probability estimator
signals/      -> Polymarket, Manifold, Metaculus, event matcher, cross-market analyzer
backtesting/  -> outcome tracking, Brier score, calibration summaries
api/          -> FastAPI server, dashboard, and websocket feed
```

## Current Pipeline

1. Collect news and social content.
2. Re-score text in financial context.
3. Build and maintain an incremental, persistent GraphRAG state.
4. Retrieve event-specific evidence from the graph.
5. Run two independent forecasting paths:
   - direct LLM forecasting
   - OASIS-style multi-agent simulation
6. Ensemble those outputs into a final AI probability.
7. Refresh Polymarket odds and compute AI-vs-market signals.
8. Fetch Manifold and Metaculus data.
9. Match the same real-world event across platforms.
10. Generate direct arbitrage and crowd-divergence signals.
11. Track open signals until resolution and compute Brier scores.
12. Publish everything through the API, dashboard, and export endpoints.

## What Is The Relationship To OASIS And MiroFish?

This repository does not directly import or depend on an external `OASIS` repo or `MiroFish` repo. The relationship is conceptual rather than a code-level integration.

- [README.md](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/README.md) describes the system using `OASIS agent simulation` and `MiroFish GraphRAG` language.
- [agents/simulation.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/agents/simulation.py) contains a local `OASIS-style multi-agent simulation` implementation written inside this repo.
- [graphrag/builder.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/graphrag/builder.py) contains a local GraphRAG engine implemented inside this repo.

So the repo uses custom implementations inspired by those ideas, not code pulled from those repositories.

## How The OASIS-Style Simulation Works

The default OASIS budget is defined in [config.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/config.py#L52):
- `OASIS_AGENTS = 200`
- `OASIS_ROUNDS = 20`
- `OASIS_MIN_AGENTS = 48`
- `OASIS_MIN_ROUNDS = 6`

That means the system targets `200` agents and `20` rounds by default, but [agents/simulation.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/agents/simulation.py#L120) dynamically scales the budget by event type and evidence strength.

### Personas

The persona definitions live in [agents/simulation.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/agents/simulation.py#L25):
- `hawk_trader` -> aggressive momentum trader, skeptical of central banks
- `dove_economist` -> academic, model-driven economist
- `geo_analyst` -> focused on tail risk and regime shifts
- `retail_investor` -> media-driven investor prone to recency bias
- `quant_fund` -> statistically driven fund persona
- `policy_insider` -> regulation-aware institutional insider type
- `crypto_native` -> contrarian, prediction-market-savvy crypto participant
- `journalist` -> center-weighted synthesizer of expert views

### Communities

The community definitions live in [agents/simulation.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/agents/simulation.py#L46):
- `bulls`
- `bears`
- `centrists`
- `contrarians`
- `insiders`

Each agent gets:
- one persona
- one community
- an initial belief shaped by persona bias, community bias, and noise
- iterative belief updates through both reasoning and social influence

## Major Improvements Added Recently

### 1. Prior leakage was removed

The estimator and agent simulation no longer see market prior directly when forming predictions. That keeps the AI forecast from anchoring itself to the current market price.

### 2. GraphRAG now has memory

The graph is no longer rebuilt from scratch on every scan. State is persisted to disk and reloaded after restart, so entity and relation knowledge accumulates over time.

### 3. Sentiment is no longer treated as a direct probability engine

Sentiment no longer applies a naive `+/- probability` formula. GraphRAG now acts as an evidence retrieval and context organization layer rather than a fake calibration shortcut.

### 4. OASIS context is stronger

Agents now receive real article evidence and more meaningful context instead of a shallow entity list and a single sentiment number.

### 5. Cross-market analysis was added

- `Polymarket vs Manifold` direct arbitrage
- `Polymarket vs Metaculus` crowd divergence
- rule-based candidate matching plus LLM verification

Kalshi was intentionally not added.

### 6. Backtesting and calibration were added

For each tracked signal, the system now stores:
- status
- resolved outcome
- resolved_at
- ensemble Brier score
- LLM Brier score
- OASIS Brier score

### 7. The dashboard was expanded

At `http://localhost:8000`, the UI can now display:
- AI market signals
- cross-market signals
- tracked market list
- cross-market coverage
- pipeline status
- live logs
- backtest summary
- model-level Brier scores
- category-level quality summaries

## What Each Folder Does

### `ingest/`

- [ingest/collector.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/ingest/collector.py)
  Fetches RSS, Twitter/X, and Reddit sources and normalizes them into `NewsItem` objects.

### `graphrag/`

- [graphrag/builder.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/graphrag/builder.py)
  Incremental GraphRAG engine. Extracts entities and relations, canonicalizes them, persists graph state, and returns event-specific evidence.

### `agents/`

- [agents/simulation.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/agents/simulation.py)
  OASIS-style multi-agent simulation engine. Contains persona/community logic, dynamic budgeting, and social belief updates.

### `estimator/`

- [estimator/probability.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/estimator/probability.py)
  Main forecasting layer. Builds evidence summaries, runs direct LLM prediction, combines OASIS output, and computes final ensemble confidence.

### `signals/`

- [signals/polymarket.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/signals/polymarket.py)
  Polymarket fetcher, YES parsing, stale odds refresh, and AI-vs-market signal generation.

- [signals/manifold.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/signals/manifold.py)
  Manifold binary market quote fetcher.

- [signals/metaculus.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/signals/metaculus.py)
  Metaculus crowd forecast fetcher.

- [signals/event_matcher.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/signals/event_matcher.py)
  Finds the same event across platforms using rule-based candidate selection plus LLM verification.

- [signals/cross_arbitrage.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/signals/cross_arbitrage.py)
  Produces arbitrage and crowd-divergence signals after spread, fee, liquidity, and close-time checks.

### `backtesting/`

- [backtesting/tracker.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/backtesting/tracker.py)
  Stores signals, tracks resolution, computes Brier scores, builds summaries, and supports export.

### `api/`

- [api/server.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/api/server.py)
  FastAPI backend. Runs the scan pipeline, publishes websocket updates, and serves dashboard endpoints.

- [api/static/dashboard.html](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/api/static/dashboard.html)
  Single-page dashboard UI.

### Other Root Files

- [config.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/config.py)
  Shared settings, environment-based configuration, and core data models.

- [run.py](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/run.py)
  CLI entry point for demo and real scan flows.

- [README.md](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/README.md)
  Older short-form README.

- [README-TR.md](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/README-TR.md)
  Detailed Turkish documentation.

- [README-EN.md](c:/Users/zorlu/OneDrive/Desktop/ai_alpha_engine/README-EN.md)
  Detailed English documentation.

## API And Dashboard

```bash
pip install -r requirements.txt
cp .env.example .env   # fill API keys
python -m api.server
```

```text
python -m pip install fastapi uvicorn[standard] aiofiles
```

Run the app:

```bash
python -m uvicorn api.server:app --port 8000
```

Open the dashboard:

```text
http://localhost:8000
```

Demo (key olmadan):
```python run.py --demo```

Gerçek scan:
```python run.py --markets 20```

Main endpoints:
- `GET /health`
- `GET /signals`
- `GET /markets`
- `GET /cross-market/summary`
- `GET /backtest/summary`
- `GET /backtest/records`
- `GET /backtest/export?fmt=json`
- `GET /backtest/export?fmt=csv`
- `POST /scan`
- `WS /ws/signals`

## Summary

This repository now combines:
- a custom GraphRAG layer
- a custom OASIS-style multi-agent simulation layer
- Polymarket as the main market venue
- Manifold and Metaculus for cross-market analysis
- backtesting and calibration tracking
- a dashboard and API that expose the full system


