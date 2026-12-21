"""ANTP-Lite semantic compressor & server-side decoder (Section V-D & V-E).

- Encodes context deltas into a fixed 384-byte int8 intent vector on degraded links
  whenever len(text_bytes) > 384 (never used on CONTROL frames).
- Automatically uses `sentence-transformers` (all-MiniLM-L6-v2) if installed;
  otherwise uses a zero-dependency deterministic 384-dim semantic feature-hashing
  encoder (word + character 3-gram projections) so cosine similarity matching works
  out of the box everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import struct
from typing import List, Optional, Sequence, Tuple

from .frame import MAX_PAYLOAD_BYTES, OVERHEAD_BYTES

INTENT_DIM = 384
INTENT_WIRE_BYTES = INTENT_DIM + OVERHEAD_BYTES  # 384 + 34 = 418 B
TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+", re.IGNORECASE)


def _try_load_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


def _hash_embed_384(text: str) -> List[float]:
    """Pure-Python deterministic 384-dim semantic embedding (word + char 3-gram projection)."""
    vec = [0.0] * INTENT_DIM
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    # Project full words (higher weight) and character trigrams (morphological overlap)
    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                features.append((f"g:{padded[i:i+3]}", 0.5))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h1, h2 = struct.unpack("<II", digest)
        idx1 = h1 % INTENT_DIM
        sign1 = 1.0 if (h1 & 0x80000000) == 0 else -1.0
        idx2 = h2 % INTENT_DIM
        sign2 = 1.0 if (h2 & 0x80000000) == 0 else -1.0
        vec[idx1] += sign1 * weight
        vec[idx2] += sign2 * (weight * 0.5)

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def quantize_int8(vec: Sequence[float]) -> bytes:
    """Scale a 384-dim float vector to [-127, 127] int8 bytes (exact 384 bytes)."""
    if len(vec) != INTENT_DIM:
        raise ValueError(f"Expected {INTENT_DIM}-dim vector, got {len(vec)}")
    max_abs = max((abs(v) for v in vec), default=0.0)
    if max_abs == 0.0:
        return bytes(INTENT_DIM)
    scale = 127.0 / max_abs
    q = [max(-127, min(127, int(round(v * scale)))) for v in vec]
    return struct.pack(f"{INTENT_DIM}b", *q)


def dequantize_int8(payload: bytes) -> List[float]:
    if len(payload) != INTENT_DIM:
        raise ValueError(f"Expected {INTENT_DIM}-byte intent payload, got {len(payload)}")
    return [float(x) for x in struct.unpack(f"{INTENT_DIM}b", payload)]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class CompressionDecision:
    use_intent: bool
    raw_bytes: int
    raw_wire_bytes: int
    sent_wire_bytes: int
    saved_bytes: int
    reason: str
    intent_payload: Optional[bytes] = None


class SemanticCodec:
    """Application-layer semantic compressor and server-side nearest-neighbor decoder."""

    def __init__(self, use_pretrained: bool = False) -> None:
        # Pretrained MiniLM is optional so startup stays instant without internet downloads
        self._st_model = _try_load_sentence_transformer() if use_pretrained else None
        self.backend_name = (
            "sentence-transformers/all-MiniLM-L6-v2"
            if self._st_model is not None
            else "builtin-384d-semantic-hash"
        )
        self.memory_texts: List[str] = []
        self.memory_vecs: List[List[float]] = []

    def embed(self, text: str) -> List[float]:
        if self._st_model is not None:
            arr = self._st_model.encode(text)
            return [float(x) for x in arr]
        return _hash_embed_384(text)

    def encode_intent(self, text: str) -> bytes:
        """Encode arbitrary text into an exact 384-byte int8 intent vector."""
        return quantize_int8(self.embed(text))

    def register_memory_chunk(self, text: str) -> int:
        """Add a shared context chunk to server-side memory and return its index."""
        self.memory_texts.append(text)
        self.memory_vecs.append(self.embed(text))
        return len(self.memory_texts) - 1

    def ensure_memory_chunks(self, chunks: Sequence[str]) -> None:
        self.memory_texts = list(chunks)
        self.memory_vecs = [self.embed(c) for c in chunks]

    def decode_intent(self, payload: bytes) -> Tuple[int, float, str]:
        """Match a 384-byte int8 intent vector against shared context memory."""
        if not self.memory_vecs:
            return -1, 0.0, "<empty memory>"
        q = dequantize_int8(payload)
        best_idx = 0
        best_sim = -2.0
        for idx, mem_vec in enumerate(self.memory_vecs):
            sim = cosine_similarity(q, mem_vec)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_idx, best_sim, self.memory_texts[best_idx]

    @staticmethod
    def wire_bytes_for_text(n_bytes: int) -> int:
        frames = max(1, math.ceil(n_bytes / MAX_PAYLOAD_BYTES))
        return n_bytes + frames * OVERHEAD_BYTES

    def maybe_compress_delta(self, text: str, degraded_mode: bool) -> CompressionDecision:
        """Apply Section V-D rule: compress DELTA only on degraded link & len > 384 B."""
        raw = text.encode("utf-8")
        raw_len = len(raw)
        raw_wire = self.wire_bytes_for_text(raw_len)
        if not degraded_mode:
            return CompressionDecision(
                use_intent=False,
                raw_bytes=raw_len,
                raw_wire_bytes=raw_wire,
                sent_wire_bytes=raw_wire,
                saved_bytes=0,
                reason="Link healthy -> sending exact text DELTA",
            )
        if raw_len <= INTENT_DIM:
            return CompressionDecision(
                use_intent=False,
                raw_bytes=raw_len,
                raw_wire_bytes=raw_wire,
                sent_wire_bytes=raw_wire,
                saved_bytes=0,
                reason=f"Text ({raw_len} B) <= 384 B -> text is already smaller than 418 B INTENT frame",
            )
        payload = self.encode_intent(text)
        return CompressionDecision(
            use_intent=True,
            raw_bytes=raw_len,
            raw_wire_bytes=raw_wire,
            sent_wire_bytes=INTENT_WIRE_BYTES,
            saved_bytes=max(0, raw_wire - INTENT_WIRE_BYTES),
            reason=f"Degraded link & {raw_len} B > 384 B -> compressed to fixed 418 B INTENT frame (exact text queued as BULK)",
            intent_payload=payload,
        )
