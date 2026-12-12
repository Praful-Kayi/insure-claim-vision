"""PostgreSQL decision audit log with a tamper-evident hash chain.

Every machine decision, human override and model version is written here before
the API responds. Each row stores ``prev_hash`` and ``row_hash`` where

    row_hash = sha256(prev_hash ‖ canonical_json(payload))

so an auditor can recompute the chain and prove no entry was edited or removed.
This mirrors the hash chain the React dashboard verifies in ``/api/audit/verify``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger("icv.audit")

SCHEMA = """
CREATE TABLE IF NOT EXISTS decision_audit (
    id          BIGSERIAL PRIMARY KEY,
    claim_id    TEXT        NOT NULL,
    event       TEXT        NOT NULL,
    actor       TEXT        NOT NULL,
    model_version TEXT      NOT NULL,
    payload     JSONB       NOT NULL,
    prev_hash   TEXT        NOT NULL,
    row_hash    TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS decision_audit_claim_idx ON decision_audit (claim_id, id);
"""


def canonical(payload: dict) -> str:
    """Deterministic JSON so the same payload always hashes the same way."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def chain_hash(prev_hash: str, payload: dict) -> str:
    return hashlib.sha256(f"{prev_hash}{canonical(payload)}".encode("utf-8")).hexdigest()


def verify_chain(rows: list[dict]) -> tuple[bool, int | None]:
    """Recompute the chain; return (valid, first_broken_id)."""
    prev = "0" * 64
    for row in sorted(rows, key=lambda item: item["id"]):
        if row["prev_hash"] != prev:
            return False, row["id"]
        if chain_hash(prev, row["payload"]) != row["row_hash"]:
            return False, row["id"]
        prev = row["row_hash"]
    return True, None


class AuditLog:
    """Thin wrapper over a Postgres connection pool (psycopg 3)."""

    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or os.environ.get("DATABASE_URL")
        self._pool = None

    @property
    def enabled(self) -> bool:
        return bool(self.dsn)

    def _connection(self):
        if self._pool is None:
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(self.dsn, min_size=1, max_size=4, open=True)
        return self._pool.connection()

    def ensure_schema(self) -> None:
        if not self.enabled:
            log.warning("audit_disabled", extra={"reason": "DATABASE_URL not set"})
            return
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(SCHEMA)
            conn.commit()

    def record(self, claim_id: str, event: str, actor: str, model_version: str, payload: dict[str, Any]) -> dict:
        """Append one row inside a transaction so prev_hash cannot race."""
        entry = {
            "claim_id": claim_id,
            "event": event,
            "actor": actor,
            "model_version": model_version,
            "payload": payload,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if not self.enabled:
            # Never block a claim on an audit outage: log structured evidence and
            # let the caller surface the degradation.
            log.warning("audit_write_skipped", extra=entry)
            return {**entry, "persisted": False}

        with self._connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT row_hash FROM decision_audit ORDER BY id DESC LIMIT 1 FOR UPDATE")
            last = cur.fetchone()
            prev_hash = last[0] if last else "0" * 64
            row_hash = chain_hash(prev_hash, payload)
            cur.execute(
                """INSERT INTO decision_audit
                   (claim_id, event, actor, model_version, payload, prev_hash, row_hash)
                   VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s) RETURNING id, created_at""",
                (claim_id, event, actor, model_version, canonical(payload), prev_hash, row_hash),
            )
            row_id, created_at = cur.fetchone()
            conn.commit()

        return {**entry, "id": row_id, "createdAt": created_at.isoformat(), "rowHash": row_hash, "persisted": True}

    def verify(self, claim_id: str | None = None) -> dict:
        if not self.enabled:
            return {"ok": False, "reason": "audit store not configured"}
        query = "SELECT id, claim_id, event, payload, prev_hash, row_hash FROM decision_audit"
        params: tuple = ()
        if claim_id:
            query += " WHERE claim_id = %s"
            params = (claim_id,)
        query += " ORDER BY id"
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            rows = [
                {"id": row[0], "claim_id": row[1], "event": row[2], "payload": row[3], "prev_hash": row[4], "row_hash": row[5]}
                for row in cur.fetchall()
            ]
        valid, broken = verify_chain(rows)
        return {"ok": valid, "valid": valid, "entries": len(rows), "firstBrokenId": broken}
