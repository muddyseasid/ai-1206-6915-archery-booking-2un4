"""Lane booking confirmation with target-butt margin accounting and peak-hour high-pound reserve guard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any, Mapping, Sequence

from archery_range_rank.archer_pref_prep.contracts import SanitizedArcherRequest
from archery_range_rank.target_maint_rerank.contracts import (
    MaintRerankResult,
    RerankedLaneItem,
)
from archery_range_rank.target_maint_rerank.service import overlaps_half_open, parse_utc_iso
from archery_range_rank.wal_store import WalDatabase

from .contracts import (
    BookingCandidate,
    BookingPolicy,
    InvalidBookingRequestError,
    LaneBookingReceipt,
    LaneButtBalance,
    LaneCatalogEntry,
    LaneSlotConflictError,
    NoBookableLaneError,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _order_id_for(request_id: str) -> str:
    digest = hashlib.sha256(f"booking|{request_id}".encode("utf-8")).hexdigest()[:12].upper()
    return f"BK-{digest}"


class LaneBookingService:
    """Confirms one lane per request under WAL transactions, enforcing overlap exclusivity and butt reserves."""

    def __init__(
        self,
        db: WalDatabase,
        catalog: Sequence[LaneCatalogEntry] | None = None,
        policy: BookingPolicy | None = None,
        butt_capacity_by_lane: Mapping[str, int] | None = None,
    ) -> None:
        self.db = db
        self.catalog: dict[str, LaneCatalogEntry] = {entry.lane_id: entry for entry in (catalog or ())}
        self.policy = policy or BookingPolicy(config_hash="default-v1")
        self.butt_capacity_by_lane: dict[str, int] = dict(butt_capacity_by_lane or {})
        self._seeded_lanes: set[str] = set()

    # ------------------------------------------------------------------ policy
    def apply_policy(self, policy: BookingPolicy) -> None:
        """Swap the active booking policy (reserve guard parameters) after a policy edition change."""
        self.policy = policy

    def update_catalog(self, catalog: Sequence[LaneCatalogEntry]) -> None:
        """Replace the static lane catalog used for high-pound scarcity evaluation."""
        self.catalog = {entry.lane_id: entry for entry in catalog}

    def _is_high_draw_request(self, request: SanitizedArcherRequest) -> bool:
        if request.draw_weight_lbs < self.policy.high_draw_weight_lbs:
            return False
        return (
            request.bow_type in self.policy.high_draw_bows
            and request.target_distance_m >= self.policy.high_draw_min_distance_m
        )

    def _hours_overlap_peak(
        self,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[bool, bool]:
        """Return (is_peak_slot, spans_peak) using the configured peak hour-of-day set (UTC)."""
        peak_hours = set(self.policy.peak_hours_utc)
        probe = start_utc.replace(minute=0, second=0, microsecond=0)
        peak_hits = 0
        total_hours = 0
        while probe < end_utc:
            nxt = min(probe + timedelta(hours=1), end_utc)
            if probe.hour in peak_hours:
                peak_hits += 1
            total_hours += 1
            probe = nxt
        if total_hours == 0:
            return False, False
        is_peak = start_utc.hour in peak_hours
        spans_peak = 0 < peak_hits < total_hours
        return is_peak, spans_peak

    # ------------------------------------------------------------- seeding/IO
    def seed_balances(self, lane_ids: Sequence[str] | None = None) -> None:
        """Insert initial butt-core balances for catalog lanes that do not yet have a row."""
        target_ids = list(lane_ids) if lane_ids is not None else list(self.catalog.keys())
        if not target_ids:
            return
        now = _utc_now()
        with self.db.immediate_transaction() as conn:
            for lane_id in target_ids:
                row = conn.execute(
                    "SELECT lane_id FROM lane_butt_balances WHERE lane_id = ?;",
                    (lane_id,),
                ).fetchone()
                if row is not None:
                    continue
                entry = self.catalog.get(lane_id)
                distance_m = entry.distance_m if entry is not None else 0
                capacity = int(self.butt_capacity_by_lane.get(lane_id, self.policy.default_butt_capacity))
                if capacity < 1:
                    raise InvalidBookingRequestError(
                        f"butt capacity for lane {lane_id} must be >= 1",
                        code="INVALID_BUTT_CAPACITY",
                    )
                conn.execute(
                    """
                    INSERT INTO lane_butt_balances (
                        lane_id, distance_m, initial_capacity, remaining_cores,
                        reserved_cores, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (lane_id, distance_m, capacity, capacity, 0, now),
                )
                self._seeded_lanes.add(lane_id)

    def _get_balance(self, conn: Any, lane_id: str) -> LaneButtBalance | None:
        row = conn.execute(
            "SELECT * FROM lane_butt_balances WHERE lane_id = ?;",
            (lane_id,),
        ).fetchone()
        if row is None:
            return None
        reserved = int(row["reserved_cores"])
        remaining = int(row["remaining_cores"])
        return LaneButtBalance(
            lane_id=str(row["lane_id"]),
            distance_m=int(row["distance_m"]),
            initial_capacity=int(row["initial_capacity"]),
            remaining_cores=remaining,
            reserved_cores=reserved,
            available_cores=max(0, remaining - reserved),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def list_balances(self) -> list[LaneButtBalance]:
        """Return all current target-butt balances, newest lane first by lane_id for determinism."""
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT * FROM lane_butt_balances ORDER BY lane_id ASC;"
            ).fetchall()
        balances: list[LaneButtBalance] = []
        for row in rows:
            reserved = int(row["reserved_cores"])
            remaining = int(row["remaining_cores"])
            balances.append(
                LaneButtBalance(
                    lane_id=str(row["lane_id"]),
                    distance_m=int(row["distance_m"]),
                    initial_capacity=int(row["initial_capacity"]),
                    remaining_cores=remaining,
                    reserved_cores=reserved,
                    available_cores=max(0, remaining - reserved),
                    updated_at_utc=str(row["updated_at_utc"]),
                )
            )
        return balances

    def get_receipt(self, request_id: str) -> LaneBookingReceipt | None:
        """Fetch a persisted booking receipt by request_id, or None when absent."""
        with self.db.read_session() as conn:
            row = conn.execute(
                "SELECT * FROM lane_booking_orders WHERE request_id = ?;",
                (request_id,),
            ).fetchone()
        return self._row_to_receipt(row) if row is not None else None

    def _row_to_receipt(self, row: Any) -> LaneBookingReceipt:
        diagnostics = tuple(json.loads(row["diagnostics_json"]))
        candidates_raw = json.loads(row["candidates_json"]) if "candidates_json" in row.keys() else []
        candidates = tuple(
            BookingCandidate(
                lane_id=str(c["lane_id"]),
                distance_m=int(c["distance_m"]),
                bow_type=str(c["bow_type"]),
                final_score=float(c["final_score"]),
                rank_pos=int(c["rank_pos"]),
                high_draw_capable=bool(c["high_draw_capable"]),
                scarce=bool(c.get("scarce", False)),
                guard_reserve_cores=int(c.get("guard_reserve_cores", 0)),
                guarded_remaining_cores=int(c.get("guarded_remaining_cores", 0)),
                bookable=bool(c.get("bookable", True)),
                block_reason=str(c.get("block_reason", "")),
            )
            for c in candidates_raw
        )
        return LaneBookingReceipt(
            order_id=str(row["order_id"]),
            request_id=str(row["request_id"]),
            archer_id=str(row["archer_id"]),
            lane_id=str(row["lane_id"]),
            status=str(row["status"]),
            slot_start_utc=str(row["slot_start_utc"]),
            slot_end_utc=str(row["slot_end_utc"]),
            bow_type=str(row["bow_type"]),
            draw_weight_lbs=float(row["draw_weight_lbs"]),
            distance_m=int(row["distance_m"]),
            is_peak_slot=bool(row["is_peak_slot"]),
            spans_peak=bool(row["spans_peak"]),
            is_high_draw=bool(row["is_high_draw"]) if "is_high_draw" in row.keys() else False,
            cores_deducted=int(row["cores_deducted"]),
            butt_remaining_cores=int(row["remaining_after"]),
            butt_reserved_cores=int(row["reserved_after"]) if "reserved_after" in row.keys() else 0,
            butt_available_cores=int(row["available_after"]) if "available_after" in row.keys() else 0,
            config_hash=str(row["config_hash"]),
            replayed=False,
            candidates=candidates,
            diagnostics=diagnostics,
            created_at_utc=str(row["created_at_utc"]),
        )

    # ------------------------------------------------------------- evaluation
    def _overlapping_locked_lanes(self, conn: Any, start_utc: datetime, end_utc: datetime) -> set[str]:
        rows = conn.execute(
            "SELECT lane_id, slot_start_utc, slot_end_utc FROM lane_booking_orders WHERE status = 'CONFIRMED';"
        ).fetchall()
        locked: set[str] = set()
        for row in rows:
            win_start = parse_utc_iso(str(row["slot_start_utc"]))
            win_end = parse_utc_iso(str(row["slot_end_utc"]))
            if overlaps_half_open(start_utc, end_utc, win_start, win_end):
                locked.add(str(row["lane_id"]))
        return locked

    def _evaluate_candidates(
        self,
        request: SanitizedArcherRequest,
        rerank_result: MaintRerankResult,
        locked_lanes: set[str],
        conn: Any,
    ) -> tuple[list[BookingCandidate], bool, bool, list[str]]:
        start_utc = parse_utc_iso(rerank_result.slot_start_utc)
        end_utc = parse_utc_iso(rerank_result.slot_end_utc)
        is_peak, spans_peak = self._hours_overlap_peak(start_utc, end_utc)
        is_high_draw = self._is_high_draw_request(request)

        items: tuple[RerankedLaneItem, ...] = rerank_result.available_lanes
        candidate_ids = [item.lane_id for item in items]

        # Scarcity is a property of the lanes available right now: a high-draw-capable
        # lane is "scarce" when it is the only such lane in the candidate pool, regardless
        # of who is currently asking. The guard exists to protect later high-pound archers.
        high_draw_pool = [
            lid
            for lid in candidate_ids
            if (entry := self.catalog.get(lid)) is not None and entry.high_draw_capable
        ]
        scarce_set = (
            set(high_draw_pool)
            if 0 < len(high_draw_pool) <= self.policy.scarce_pool_threshold
            else set()
        )

        diags: list[str] = []
        evaluated: list[BookingCandidate] = []
        for item in items:
            lane_id = item.lane_id
            entry = self.catalog.get(lane_id)
            high_draw_capable = entry.high_draw_capable if entry is not None else False
            scarce = lane_id in scarce_set
            balance = self._get_balance(conn, lane_id)

            block_reason = ""
            guard_reserve = 0
            guarded_remaining = balance.remaining_cores if balance is not None else 0

            if lane_id in locked_lanes:
                block_reason = "OVERLAP_LOCKED"
                diags.append(f"LANE_OVERLAP_LOCKED:{lane_id}")
            elif balance is None:
                block_reason = "BUTT_BALANCE_MISSING"
                diags.append(f"BUTT_BALANCE_MISSING:{lane_id}")
            else:
                # The system keeps a peak reserve only on scarce lanes that a later
                # high-pound archer depends on, and only while the slot touches peak.
                if scarce and not is_high_draw and is_peak:
                    guard_reserve = min(self.policy.peak_reserve_cores, balance.remaining_cores)
                    if guard_reserve > 0:
                        diags.append(f"PEAK_MARGIN_RESERVED:{lane_id}:{guard_reserve}")
                guarded_remaining = balance.remaining_cores - guard_reserve
                if balance.remaining_cores <= 0:
                    block_reason = "BUTT_MARGIN_EXHAUSTED"
                    diags.append(f"BUTT_MARGIN_EXHAUSTED:{lane_id}")
                elif guarded_remaining <= 0:
                    block_reason = "BUTT_MARGIN_GUARDED"
                    diags.append(f"PEAK_MARGIN_HELD:{lane_id}")

            evaluated.append(
                BookingCandidate(
                    lane_id=lane_id,
                    distance_m=item.distance_m,
                    bow_type=item.bow_type,
                    final_score=item.final_score,
                    rank_pos=item.final_rank,
                    high_draw_capable=high_draw_capable,
                    scarce=scarce,
                    guard_reserve_cores=guard_reserve,
                    guarded_remaining_cores=max(0, guarded_remaining),
                    bookable=(block_reason == ""),
                    block_reason=block_reason,
                )
            )

        if spans_peak and any(c.bookable for c in evaluated):
            diags.append("CROSS_PEAK_MARGIN_RERANK")
        return evaluated, is_peak, spans_peak, diags

    @staticmethod
    def _resolve_order(
        candidates: Sequence[BookingCandidate],
        spans_peak: bool,
    ) -> list[BookingCandidate]:
        """Pick the confirmation order; cross-peak slots are re-ranked by butt margin."""
        bookable = [c for c in candidates if c.bookable]
        if not bookable:
            return []
        if spans_peak:
            ordered = sorted(
                bookable,
                key=lambda c: (-c.guarded_remaining_cores, -c.final_score, c.lane_id),
            )
        else:
            ordered = sorted(bookable, key=lambda c: (c.rank_pos, c.lane_id))
        return ordered

    # ------------------------------------------------------------ public API
    def confirm_booking(
        self,
        request: SanitizedArcherRequest,
        rerank_result: MaintRerankResult,
    ) -> LaneBookingReceipt:
        """Confirm one lane for the request; idempotent retries replay the original receipt."""
        if not rerank_result.available_lanes:
            raise NoBookableLaneError(
                "ranking produced no maintenance-surviving candidate lane",
                code="EMPTY_CANDIDATE_POOL",
            )

        start_utc = parse_utc_iso(rerank_result.slot_start_utc)
        end_utc = parse_utc_iso(rerank_result.slot_end_utc)
        if not start_utc < end_utc:
            raise InvalidBookingRequestError("slot requires start_utc < end_utc")

        order_id = _order_id_for(request.request_id)
        is_high_draw = self._is_high_draw_request(request)

        with self.db.immediate_transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM lane_booking_orders WHERE request_id = ?;",
                (request.request_id,),
            ).fetchone()
            if existing is not None:
                receipt = self._row_to_receipt(existing)
                return LaneBookingReceipt(
                    order_id=receipt.order_id,
                    request_id=receipt.request_id,
                    archer_id=receipt.archer_id,
                    lane_id=receipt.lane_id,
                    status=receipt.status,
                    slot_start_utc=receipt.slot_start_utc,
                    slot_end_utc=receipt.slot_end_utc,
                    bow_type=receipt.bow_type,
                    draw_weight_lbs=receipt.draw_weight_lbs,
                    distance_m=receipt.distance_m,
                    is_peak_slot=receipt.is_peak_slot,
                    spans_peak=receipt.spans_peak,
                    is_high_draw=receipt.is_high_draw,
                    cores_deducted=receipt.cores_deducted,
                    butt_remaining_cores=receipt.butt_remaining_cores,
                    butt_reserved_cores=receipt.butt_reserved_cores,
                    butt_available_cores=receipt.butt_available_cores,
                    config_hash=receipt.config_hash,
                    replayed=True,
                    candidates=receipt.candidates,
                    diagnostics=receipt.diagnostics,
                    created_at_utc=receipt.created_at_utc,
                )

            # Ensure balances exist for every candidate before evaluation.
            missing = [
                item.lane_id
                for item in rerank_result.available_lanes
                if self._get_balance(conn, item.lane_id) is None
            ]
            if missing:
                self._seed_balances_in_tx(conn, missing)

            locked_lanes = self._overlapping_locked_lanes(conn, start_utc, end_utc)
            candidates, is_peak, spans_peak, diags = self._evaluate_candidates(
                request, rerank_result, locked_lanes, conn
            )
            ordered = self._resolve_order(candidates, spans_peak)

            if not ordered:
                all_locked = all(c.block_reason == "OVERLAP_LOCKED" for c in candidates)
                if all_locked:
                    raise LaneSlotConflictError(
                        "every candidate lane is held by an overlapping confirmed booking"
                    )
                block_reasons = {c.block_reason for c in candidates if c.block_reason}
                if block_reasons and block_reasons <= {"BUTT_MARGIN_EXHAUSTED"}:
                    raise NoBookableLaneError(
                        "candidate lane target-butt margin exhausted",
                        code="BUTT_MARGIN_EXHAUSTED",
                    )
                if block_reasons and block_reasons <= {"BUTT_MARGIN_GUARDED"}:
                    raise NoBookableLaneError(
                        "candidate lane margin is fully held by the peak reserve guard",
                        code="BUTT_MARGIN_GUARDED",
                    )
                raise NoBookableLaneError(
                    "no candidate lane passes overlap and target-butt margin checks"
                )

            chosen = ordered[0]
            balance = self._get_balance(conn, chosen.lane_id)
            assert balance is not None
            if balance.remaining_cores <= 0:
                raise NoBookableLaneError(
                    f"lane {chosen.lane_id} target-butt margin exhausted",
                    code="BUTT_MARGIN_EXHAUSTED",
                )

            remaining_after = balance.remaining_cores - 1
            # The peak reserve is a dynamic, policy-driven guard computed per request
            # rather than a permanently held column, so the persisted reserved_cores
            # stays zero and available margin is derived at evaluation time.
            reserved_after = 0
            available_after = max(0, remaining_after - reserved_after)
            now = _utc_now()

            conn.execute(
                """
                UPDATE lane_butt_balances
                SET remaining_cores = ?, reserved_cores = ?, updated_at_utc = ?
                WHERE lane_id = ?;
                """,
                (remaining_after, reserved_after, now, chosen.lane_id),
            )

            diagnostics = tuple(sorted(set(diags)))
            candidates_json = json.dumps([c.to_dict() for c in candidates], ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO lane_booking_orders (
                    order_id, request_id, archer_id, lane_id, bow_type, draw_weight_lbs,
                    distance_m, slot_start_utc, slot_end_utc, is_peak_slot, spans_peak,
                    is_high_draw, cores_deducted, remaining_after, reserved_after,
                    available_after, config_hash, status, diagnostics_json,
                    candidates_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    order_id,
                    request.request_id,
                    request.archer_id,
                    chosen.lane_id,
                    request.bow_type,
                    request.draw_weight_lbs,
                    chosen.distance_m,
                    rerank_result.slot_start_utc,
                    rerank_result.slot_end_utc,
                    1 if is_peak else 0,
                    1 if spans_peak else 0,
                    1 if is_high_draw else 0,
                    1,
                    remaining_after,
                    reserved_after,
                    available_after,
                    rerank_result.config_hash,
                    "CONFIRMED",
                    json.dumps(list(diagnostics), ensure_ascii=False),
                    candidates_json,
                    now,
                ),
            )

        return LaneBookingReceipt(
            order_id=order_id,
            request_id=request.request_id,
            archer_id=request.archer_id,
            lane_id=chosen.lane_id,
            status="CONFIRMED",
            slot_start_utc=rerank_result.slot_start_utc,
            slot_end_utc=rerank_result.slot_end_utc,
            bow_type=request.bow_type,
            draw_weight_lbs=request.draw_weight_lbs,
            distance_m=chosen.distance_m,
            is_peak_slot=is_peak,
            spans_peak=spans_peak,
            is_high_draw=is_high_draw,
            cores_deducted=1,
            butt_remaining_cores=remaining_after,
            butt_reserved_cores=reserved_after,
            butt_available_cores=available_after,
            config_hash=rerank_result.config_hash,
            replayed=False,
            candidates=tuple(candidates),
            diagnostics=diagnostics,
            created_at_utc=now,
        )

    def _seed_balances_in_tx(self, conn: Any, lane_ids: Sequence[str]) -> None:
        now = _utc_now()
        for lane_id in lane_ids:
            entry = self.catalog.get(lane_id)
            distance_m = entry.distance_m if entry is not None else 0
            capacity = int(self.butt_capacity_by_lane.get(lane_id, self.policy.default_butt_capacity))
            conn.execute(
                """
                INSERT OR IGNORE INTO lane_butt_balances (
                    lane_id, distance_m, initial_capacity, remaining_cores,
                    reserved_cores, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (lane_id, distance_m, capacity, capacity, 0, now),
            )
