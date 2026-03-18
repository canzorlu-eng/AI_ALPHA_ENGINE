# AI Alpha Engine 

Prediction market arbitrage via MiroFish GraphRAG + OASIS agent simulation.

## Architecture
```
ingest/          → Twitter, RSS, Reddit collectors
graphrag/        → MiroFish-style graph builder (entities + relations)
agents/          → OASIS-compatible agent simulation runner
estimator/       → Probability ensemble (3 models)
signals/         → Polymarket fetcher + mispricing detector
api/             → FastAPI server + WebSocket live feed
```

## Quickstart
```bash
pip install -r requirements.txt
cp .env.example .env   # fill API keys
python -m api.server
```

## Signal output example
```
Event:        Fed Rate Cut — June FOMC
Market odds:  38%
AI predicted: 61%
Edge:         +23pp
→ BUY SIGNAL (conf: 82%)
```

python -m pip install fastapi uvicorn[standard] aiofiles
python -m uvicorn api.server:app --port 8000
# → http://localhost:8000

# Demo (key olmadan):
python run.py --demo
# Gerçek scan:
python run.py --markets 20
