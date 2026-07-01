from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


@dataclass
class SignedRecord:
    x1: float
    x2: float
    y: float
    round_id: int
    signature: str


def record_payload(x1: float, x2: float, y: float, round_id: int) -> str:
    payload = {"x1": round(float(x1), 8), "x2": round(float(x2), 8), "y": round(float(y), 8), "round_id": int(round_id)}
    return json.dumps(payload, sort_keys=True)


def sign_record(x1: float, x2: float, y: float, round_id: int, key: str = "sdl-guard-demo-key") -> SignedRecord:
    msg = record_payload(x1, x2, y, round_id) + key
    sig = hashlib.sha256(msg.encode("utf-8")).hexdigest()
    return SignedRecord(float(x1), float(x2), float(y), int(round_id), sig)


def verify_record(record: SignedRecord, key: str = "sdl-guard-demo-key") -> bool:
    expected = sign_record(record.x1, record.x2, record.y, record.round_id, key).signature
    return expected == record.signature


def tamper_records(records: list[SignedRecord], rng: np.random.Generator, fraction: float, magnitude: float) -> list[SignedRecord]:
    tampered = [SignedRecord(r.x1, r.x2, r.y, r.round_id, r.signature) for r in records]
    n = max(1, int(round(len(tampered) * fraction)))
    idx = rng.choice(len(tampered), size=n, replace=False)
    for i in idx:
        r = tampered[int(i)]
        r.y = float(r.y + rng.choice([-1, 1]) * magnitude)
    return tampered
