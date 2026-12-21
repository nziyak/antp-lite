"""ANTP-Lite binary frame codec (Section VI-B, Tables VIII & IX).

Wire layout (big-endian):
  [ 1 B Ver/Class/Flags | 1 B Op | 2 B Stream ID | 4 B Seq |
    4 B Context Ver     | 4 B Timestamp ms | 2 B Length |
    0..1200 B Payload   | 16 B truncated HMAC-SHA256 tag ]
Total overhead: 18 B header + 16 B tag = 34 B.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import hmac
import struct
from typing import Optional

PROTOCOL_VERSION = 1
MAX_PAYLOAD_BYTES = 1200
HEADER_STRUCT = struct.Struct("!BBHIIIH")  # 18 bytes, big-endian
HEADER_SIZE = HEADER_STRUCT.size          # 18
TAG_SIZE = 16                             # truncated HMAC-SHA256
OVERHEAD_BYTES = HEADER_SIZE + TAG_SIZE   # 34


class TrafficClass(IntEnum):
    CONTROL = 0
    DELTA = 1
    BULK = 2


class OpCode(IntEnum):
    DATA = 1
    ACK = 2
    NACK = 3
    RESYNC = 4
    SNAPSHOT = 5
    INTENT = 6


CLASS_BY_NAME = {
    "CONTROL": TrafficClass.CONTROL,
    "DELTA": TrafficClass.DELTA,
    "BULK": TrafficClass.BULK,
}

CLASS_NAMES = {
    TrafficClass.CONTROL: "CONTROL",
    TrafficClass.DELTA: "DELTA",
    TrafficClass.BULK: "BULK",
}

OP_NAMES = {op: op.name for op in OpCode}


@dataclass(frozen=True)
class Frame:
    version: int
    traffic_class: TrafficClass
    ack_requested: bool
    compressed: bool
    op: OpCode
    stream_id: int
    seq: int
    context_ver: int
    timestamp_ms: int
    payload: bytes
    tag: bytes = b""

    @property
    def class_name(self) -> str:
        return CLASS_NAMES.get(self.traffic_class, "UNKNOWN")

    @property
    def op_name(self) -> str:
        return OP_NAMES.get(self.op, str(self.op))

    @property
    def wire_size(self) -> int:
        return OVERHEAD_BYTES + len(self.payload)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "class": self.class_name,
            "class_id": int(self.traffic_class),
            "ack_requested": self.ack_requested,
            "compressed": self.compressed,
            "op": self.op_name,
            "op_id": int(self.op),
            "stream_id": self.stream_id,
            "seq": self.seq,
            "context_ver": self.context_ver,
            "timestamp_ms": self.timestamp_ms,
            "payload_len": len(self.payload),
            "wire_size": self.wire_size,
            "tag_hex": self.tag.hex(),
        }


def compute_tag(body: bytes, key: bytes) -> bytes:
    """Compute 16-byte truncated HMAC-SHA256 over header + payload."""
    return hmac.new(key, body, hashlib.sha256).digest()[:TAG_SIZE]


def pack_frame(
    cls: TrafficClass | str,
    op: OpCode | int,
    stream_id: int,
    seq: int,
    context_ver: int,
    timestamp_ms: int,
    payload: bytes,
    key: bytes,
    ack: bool = True,
    comp: bool = False,
    version: int = PROTOCOL_VERSION,
) -> bytes:
    """Pack and authenticate a single ANTP-Lite frame into UDP datagram bytes."""
    if isinstance(cls, str):
        cls_val = CLASS_BY_NAME[cls.upper()]
    else:
        cls_val = TrafficClass(cls)
    op_val = int(op)

    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"Payload length {len(payload)} exceeds MAX_PAYLOAD_BYTES ({MAX_PAYLOAD_BYTES})"
        )

    b0 = (
        ((version & 0x0F) << 4)
        | ((int(cls_val) & 0x03) << 2)
        | (0x02 if ack else 0x00)
        | (0x01 if comp else 0x00)
    )
    header = HEADER_STRUCT.pack(
        b0,
        op_val & 0xFF,
        stream_id & 0xFFFF,
        seq & 0xFFFFFFFF,
        context_ver & 0xFFFFFFFF,
        timestamp_ms & 0xFFFFFFFF,
        len(payload) & 0xFFFF,
    )
    body = header + payload
    tag = compute_tag(body, key)
    return body + tag


def unpack_frame(datagram: bytes, key: bytes) -> Optional[Frame]:
    """Verify HMAC tag in constant time and parse a datagram into a Frame.

    Returns None if the datagram is malformed, truncated, has an invalid class/op,
    or fails HMAC authentication.
    """
    if len(datagram) < OVERHEAD_BYTES:
        return None
    body = datagram[:-TAG_SIZE]
    tag = datagram[-TAG_SIZE:]
    expected = compute_tag(body, key)
    if not hmac.compare_digest(expected, tag):
        return None

    b0, op_raw, stream_id, seq, ctx_ver, ts_ms, length = HEADER_STRUCT.unpack_from(body, 0)
    if HEADER_SIZE + length != len(body):
        return None

    version = (b0 >> 4) & 0x0F
    cls_raw = (b0 >> 2) & 0x03
    if cls_raw not in (0, 1, 2):
        return None
    try:
        op = OpCode(op_raw)
    except ValueError:
        return None

    payload = body[HEADER_SIZE : HEADER_SIZE + length]
    return Frame(
        version=version,
        traffic_class=TrafficClass(cls_raw),
        ack_requested=bool(b0 & 0x02),
        compressed=bool(b0 & 0x01),
        op=op,
        stream_id=stream_id,
        seq=seq,
        context_ver=ctx_ver,
        timestamp_ms=ts_ms,
        payload=payload,
        tag=tag,
    )


def inspect_header_unverified(datagram: bytes) -> Optional[dict]:
    """Parse header fields without verifying HMAC (for wire inspection / attack logging)."""
    if len(datagram) < OVERHEAD_BYTES:
        return None
    b0, op_raw, stream_id, seq, ctx_ver, ts_ms, length = HEADER_STRUCT.unpack_from(datagram, 0)
    cls_raw = (b0 >> 2) & 0x03
    cls_name = {0: "CONTROL", 1: "DELTA", 2: "BULK"}.get(cls_raw, f"INVALID({cls_raw})")
    op_name = OP_NAMES.get(op_raw, f"UNKNOWN({op_raw})")
    return {
        "b0_hex": f"{b0:02x}",
        "version": (b0 >> 4) & 0x0F,
        "class": cls_name,
        "ack_requested": bool(b0 & 0x02),
        "compressed": bool(b0 & 0x01),
        "op": op_name,
        "stream_id": stream_id,
        "seq": seq,
        "context_ver": ctx_ver,
        "timestamp_ms": ts_ms,
        "payload_len": length,
        "header_hex": datagram[:HEADER_SIZE].hex(" "),
        "tag_hex": datagram[-TAG_SIZE:].hex(" "),
        "wire_size": len(datagram),
    }


def chunk_payload(data: bytes, max_size: int = MAX_PAYLOAD_BYTES) -> list[bytes]:
    """Split a large payload into <= max_size byte chunks so no datagram fragments."""
    if not data:
        return [b""]
    return [data[i : i + max_size] for i in range(0, len(data), max_size)]
