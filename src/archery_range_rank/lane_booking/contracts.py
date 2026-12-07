"""Data contracts for lane booking confirmation, target-butt margin, and peak-hour reserve guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class LaneBookingError(RuntimeError):
    """Base error for lane booking confirmation failures."""

    code = "LANE_BOOKING_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        if code is not None:
            self.code = code
        super().__init__(f"{self.code}: {message}")


class LaneSlotConflictError(LaneBookingError):
    """Raised when every candidate lane is locked by an overlapping confirmed booking."""

    code = "LANE_SLOT_CONFLICT"


class NoBookableLaneError(LaneBookingError):
    """Raised when no candidate lane survives maintenance, overlap, and butt-margin checks."""

    code = "NO_BOOKABLE_LANE"


class InvalidBookingRequestError(LaneBookingError):
    """Raised when the booking payload cannot be sanitized into a confirmable request."""

    code = "INVALID_BOOKING_REQUEST"


@dataclass(frozen=True)
class BookingPolicy:
    """Policy snapshot governing high-pound reserve guard and butt-margin defaults."""

    config_hash: str
    peak_hours_utc: tuple[int, ...] = (10, 11, 12, 13, 18, 19, 20)
    high_draw_weight_lbs: float = 45.0
    peak_reserve_cores: int = 1
    scarce_pool_threshold: int = 1
    default_butt_capacity: int = 6
    high_draw_bows: tuple[str, ...] = ("compound",)
    high_draw_min_distance_m: int = 30

    def __post_init__(self) -> None:
        if self.high_draw_weight_lbs <= 0.0:
            raise ValueError("high_draw_weight_lbs must be positive")
        if self.peak_reserve_cores < 0:
            raise ValueError("peak_reserve_cores must be non-negative")
        if self.scarce_pool_threshold < 1:
            raise ValueError("scarce_pool_threshold must be >= 1")
        if self.default_butt_capacity < 1:
            raise ValueError("default_butt_capacity must be >= 1")


@dataclass(frozen=True)
class LaneCatalogEntry:
    """Static lane attributes needed for high-pound scarcity evaluation."""

    lane_id: str
    distance_m: int
    allowed_bows: tuple[str, ...]
    high_draw_capable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "allowed_bows": list(self.allowed_bows),
            "high_draw_capable": self.high_draw_capable,
        }


@dataclass(frozen=True)
class LaneButtBalance:
    """Target-butt core balance for one lane, including the system-held peak reserve."""

    lane_id: str
    distance_m: int
    initial_capacity: int
    remaining_cores: int
    reserved_cores: int
    available_cores: int
    updated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "initial_capacity": self.initial_capacity,
            "remaining_cores": self.remaining_cores,
            "reserved_cores": self.reserved_cores,
            "available_cores": self.available_cores,
            "updated_at_utc": self.updated_at_utc,
        }


@dataclass(frozen=True)
class BookingCandidate:
    """A ranked, maintenance-surviving lane evaluated for booking confirmation."""

    lane_id: str
    distance_m: int
    bow_type: str
    final_score: float
    rank_pos: int
    high_draw_capable: bool
    scarce: bool = False
    guard_reserve_cores: int = 0
    guarded_remaining_cores: int = 0
    bookable: bool = True
    block_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane_id": self.lane_id,
            "distance_m": self.distance_m,
            "bow_type": self.bow_type,
            "final_score": round(self.final_score, 8),
            "rank_pos": self.rank_pos,
            "high_draw_capable": self.high_draw_capable,
            "scarce": self.scarce,
            "guard_reserve_cores": self.guard_reserve_cores,
            "guarded_remaining_cores": self.guarded_remaining_cores,
            "bookable": self.bookable,
            "block_reason": self.block_reason,
        }


@dataclass(frozen=True)
class LaneBookingReceipt:
    """Confirmation receipt carrying the post-deduction target-butt margin."""

    order_id: str
    request_id: str
    archer_id: str
    lane_id: str
    status: str
    slot_start_utc: str
    slot_end_utc: str
    bow_type: str
    draw_weight_lbs: float
    distance_m: int
    is_peak_slot: bool
    spans_peak: bool
    is_high_draw: bool
    cores_deducted: int
    butt_remaining_cores: int
    butt_reserved_cores: int
    butt_available_cores: int
    config_hash: str
    replayed: bool = False
    candidates: tuple[BookingCandidate, ...] = field(default_factory=tuple)
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
    created_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "request_id": self.request_id,
            "archer_id": self.archer_id,
            "lane_id": self.lane_id,
            "status": self.status,
            "slot_start_utc": self.slot_start_utc,
            "slot_end_utc": self.slot_end_utc,
            "bow_type": self.bow_type,
            "draw_weight_lbs": self.draw_weight_lbs,
            "distance_m": self.distance_m,
            "is_peak_slot": self.is_peak_slot,
            "spans_peak": self.spans_peak,
            "is_high_draw": self.is_high_draw,
            "cores_deducted": self.cores_deducted,
            "butt_balance": {
                "remaining_cores": self.butt_remaining_cores,
                "reserved_cores": self.butt_reserved_cores,
                "available_cores": self.butt_available_cores,
            },
            "config_hash": self.config_hash,
            "replayed": self.replayed,
            "candidates": [c.to_dict() for c in self.candidates],
            "diagnostics": list(self.diagnostics),
            "created_at_utc": self.created_at_utc,
        }
