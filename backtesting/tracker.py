"""
backtesting/tracker.py - Persistent backtesting and calibration tracker.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

from config import AlphaSignal, BacktestRecord, BacktestStatus, cfg

logger = logging.getLogger(__name__)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _bool_to_outcome(value: bool) -> str:
    return "YES" if value else "NO"


class BacktestTracker:
    def __init__(self):
        self.records: list[BacktestRecord] = []
        self._load()

    def _load(self) -> None:
        try:
            if not cfg.BACKTEST_STATE_PATH.exists():
                return
            raw = json.loads(cfg.BACKTEST_STATE_PATH.read_text(encoding="utf-8"))
            if raw.get("format_version") != cfg.STATE_FORMAT_VERSION:
                logger.info("Ignoring stale backtest state format version")
                return
            self.records = [BacktestRecord(**payload) for payload in raw.get("records", [])]
            logger.info("Loaded %d backtest records", len(self.records))
        except Exception as exc:
            logger.warning("Could not load backtest state: %s", exc)

    def _persist(self) -> None:
        try:
            cfg.STATE_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                "format_version": cfg.STATE_FORMAT_VERSION,
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "records": [record.model_dump(mode="json") for record in self.records],
            }
            cfg.BACKTEST_STATE_PATH.write_text(
                json.dumps(payload, ensure_ascii=True, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not persist backtest state: %s", exc)

    def record_signals(self, signals: list[AlphaSignal]) -> int:
        existing_ids = {record.signal_id for record in self.records}
        added = 0
        for signal in signals:
            if signal.id in existing_ids:
                continue
            self.records.append(
                BacktestRecord(
                    id=uuid.uuid4().hex[:12],
                    signal_id=signal.id,
                    event_id=signal.event.id,
                    event_question=signal.event.question,
                    category=signal.event.category,
                    event_type=signal.event.event_type,
                    signal_type=signal.signal_type,
                    strength=signal.strength,
                    market_snapshot_prob=signal.event.market_yes_prob,
                    ai_probability=signal.simulation.ai_probability,
                    confidence=signal.simulation.confidence,
                    edge_pp=signal.edge_pp,
                    llm_probability=signal.simulation.llm_probability,
                    llm_confidence=signal.simulation.llm_confidence,
                    oasis_probability=signal.simulation.oasis_probability,
                    oasis_confidence=signal.simulation.oasis_confidence,
                    created_at=_to_utc(signal.created_at) or datetime.now(timezone.utc),
                    market_snapshot_at=_to_utc(signal.event.market_snapshot_at),
                )
            )
            added += 1
        if added:
            self._persist()
        return added

    def unresolved_event_ids(self) -> list[str]:
        return sorted({record.event_id for record in self.records if record.status == BacktestStatus.OPEN})

    def resolve_event(self, event_id: str, outcome_yes: bool, resolved_at: Optional[datetime] = None) -> int:
        resolved_at = _to_utc(resolved_at) or datetime.now(timezone.utc)
        outcome = _bool_to_outcome(outcome_yes)
        actual = 1.0 if outcome_yes else 0.0
        updated = 0
        for record in self.records:
            if record.event_id != event_id or record.status == BacktestStatus.RESOLVED:
                continue
            record.status = BacktestStatus.RESOLVED
            record.resolved_at = resolved_at
            record.outcome = outcome
            record.outcome_yes = outcome_yes
            record.brier_score = round(((record.ai_probability / 100.0) - actual) ** 2, 6)
            record.llm_brier_score = round(((record.llm_probability / 100.0) - actual) ** 2, 6)
            record.oasis_brier_score = round(((record.oasis_probability / 100.0) - actual) ** 2, 6)
            updated += 1
        if updated:
            self._persist()
        return updated

    def sync_resolutions(self, resolution_payloads: list[dict]) -> int:
        updated = 0
        for payload in resolution_payloads:
            if not payload.get("resolved") or payload.get("outcome_yes") is None:
                continue
            updated += self.resolve_event(
                payload["event_id"],
                bool(payload["outcome_yes"]),
                payload.get("resolved_at"),
            )
        return updated

    def get_records(self, status: str | None = None, limit: int = 200) -> list[BacktestRecord]:
        records = self.records
        if status:
            status_upper = status.upper()
            records = [record for record in records if record.status.value == status_upper]
        records = sorted(records, key=lambda record: record.created_at, reverse=True)
        return records[:limit]

    def summary(self) -> dict:
        total = len(self.records)
        resolved = [record for record in self.records if record.status == BacktestStatus.RESOLVED]
        open_records = total - len(resolved)

        def avg(values: list[float]) -> Optional[float]:
            return round(sum(values) / len(values), 6) if values else None

        brier_scores = [record.brier_score for record in resolved if record.brier_score is not None]
        llm_briers = [record.llm_brier_score for record in resolved if record.llm_brier_score is not None]
        oasis_briers = [record.oasis_brier_score for record in resolved if record.oasis_brier_score is not None]

        accuracy = sum(
            1
            for record in resolved
            if ((record.ai_probability >= 50) and record.outcome_yes) or ((record.ai_probability < 50) and not record.outcome_yes)
        )
        win_rate = round(accuracy / len(resolved), 4) if resolved else None

        category_stats: dict[str, dict] = defaultdict(lambda: {"count": 0, "resolved": 0, "wins": 0, "edge_sum": 0.0, "brier_sum": 0.0})
        event_type_stats: dict[str, dict] = defaultdict(lambda: {"count": 0, "resolved": 0, "wins": 0, "edge_sum": 0.0, "brier_sum": 0.0})
        for record in self.records:
            category_key = record.category or "unknown"
            event_type_key = record.event_type or "generic"
            for bucket, key in ((category_stats, category_key), (event_type_stats, event_type_key)):
                bucket[key]["count"] += 1
                bucket[key]["edge_sum"] += abs(record.edge_pp)
                if record.status == BacktestStatus.RESOLVED and record.brier_score is not None:
                    bucket[key]["resolved"] += 1
                    bucket[key]["brier_sum"] += record.brier_score
                    if ((record.ai_probability >= 50) and record.outcome_yes) or ((record.ai_probability < 50) and not record.outcome_yes):
                        bucket[key]["wins"] += 1

        def finalize(bucket: dict[str, dict]) -> list[dict]:
            rows = []
            for key, stats in bucket.items():
                rows.append(
                    {
                        "key": key,
                        "count": stats["count"],
                        "resolved": stats["resolved"],
                        "win_rate": round(stats["wins"] / stats["resolved"], 4) if stats["resolved"] else None,
                        "avg_edge_pp": round(stats["edge_sum"] / stats["count"], 3) if stats["count"] else None,
                        "avg_brier": round(stats["brier_sum"] / stats["resolved"], 6) if stats["resolved"] else None,
                    }
                )
            return sorted(rows, key=lambda row: (row["avg_brier"] is None, row["avg_brier"] or 999, -(row["resolved"] or 0)))

        return {
            "total_signals": total,
            "open_signals": open_records,
            "resolved_signals": len(resolved),
            "ensemble_brier": avg(brier_scores),
            "ensemble_win_rate": win_rate,
            "model_stats": [
                {"model": "ensemble", "resolved": len(brier_scores), "avg_brier": avg(brier_scores)},
                {"model": "llm", "resolved": len(llm_briers), "avg_brier": avg(llm_briers)},
                {"model": "oasis", "resolved": len(oasis_briers), "avg_brier": avg(oasis_briers)},
            ],
            "category_stats": finalize(category_stats),
            "event_type_stats": finalize(event_type_stats),
            "recent_resolved": [
                record.model_dump(mode="json")
                for record in sorted(
                    [record for record in resolved if record.resolved_at is not None],
                    key=lambda record: record.resolved_at or record.created_at,
                    reverse=True,
                )[:20]
            ],
        }

    def export_json(self) -> str:
        return json.dumps(
            {
                "summary": self.summary(),
                "records": [record.model_dump(mode="json") for record in self.get_records(limit=5000)],
            },
            ensure_ascii=True,
            indent=2,
        )

    def export_csv(self) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "record_id", "signal_id", "event_id", "question", "category", "event_type",
                "signal_type", "strength", "market_snapshot_prob", "ai_probability", "confidence",
                "edge_pp", "llm_probability", "oasis_probability", "status", "resolved_at",
                "outcome", "brier_score", "llm_brier_score", "oasis_brier_score",
            ]
        )
        for record in self.get_records(limit=5000):
            writer.writerow(
                [
                    record.id,
                    record.signal_id,
                    record.event_id,
                    record.event_question,
                    record.category,
                    record.event_type,
                    record.signal_type.value,
                    record.strength.value,
                    record.market_snapshot_prob,
                    record.ai_probability,
                    record.confidence,
                    record.edge_pp,
                    record.llm_probability,
                    record.oasis_probability,
                    record.status.value,
                    record.resolved_at.isoformat() if record.resolved_at else "",
                    record.outcome or "",
                    record.brier_score if record.brier_score is not None else "",
                    record.llm_brier_score if record.llm_brier_score is not None else "",
                    record.oasis_brier_score if record.oasis_brier_score is not None else "",
                ]
            )
        return output.getvalue()
