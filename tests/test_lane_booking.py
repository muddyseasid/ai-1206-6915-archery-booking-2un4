"""Unit tests for lane_booking: butt margin, peak reserve guard, overlap, cross-peak, idempotency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest

from archery_range_rank.archer_pref_prep import ArcherPrefPrepService
from archery_range_rank.lane_booking import (
    BookingPolicy,
    LaneBookingService,
    LaneCatalogEntry,
    LaneSlotConflictError,
    NoBookableLaneError,
)
from archery_range_rank.target_maint_rerank import (
    MaintRerankResult,
    RerankedLaneItem,
    parse_utc_iso,
)
from archery_range_rank.wal_store import WalDatabase


PEAK_HOURS = (10, 11, 12, 13, 18, 19, 20)


def _policy(**overrides) -> BookingPolicy:
    base = dict(
        config_hash="booking-v1",
        peak_hours_utc=PEAK_HOURS,
        high_draw_weight_lbs=45.0,
        peak_reserve_cores=1,
        scarce_pool_threshold=1,
        default_butt_capacity=6,
    )
    base.update(overrides)
    return BookingPolicy(**base)


def _catalog() -> list[LaneCatalogEntry]:
    return [
        LaneCatalogEntry("L-50-D1", 50, ("compound", "recurve"), high_draw_capable=True),
        LaneCatalogEntry("L-30-C2", 30, ("compound", "recurve"), high_draw_capable=True),
        LaneCatalogEntry("L-18-B2", 18, ("recurve", "compound"), high_draw_capable=False),
    ]


def _reranked_item(rank: int, lane_id: str, dist: int, bow: str, score: float) -> RerankedLaneItem:
    return RerankedLaneItem(
        final_rank=rank,
        lane_id=lane_id,
        distance_m=dist,
        bow_type=bow,
        base_prob=score,
        freshness_factor=1.0,
        peak_boost=0.0,
        final_score=score,
    )


def _rerank_result(
    request_id: str,
    start: str,
    end: str,
    items: list[RerankedLaneItem],
    config_hash: str = "booking-v1",
) -> MaintRerankResult:
    start_dt = parse_utc_iso(start)
    return MaintRerankResult(
        request_id=request_id,
        config_hash=config_hash,
        slot_start_utc=start,
        slot_end_utc=end,
        is_peak_slot=start_dt.hour in PEAK_HOURS,
        available_lanes=tuple(items),
        blocked_lanes=(),
        window_overlaps_detected=(),
        cache_hit=False,
        diagnostics=(),
    )


def _sanitized(
    request_id: str,
    *,
    bow: str = "recurve",
    draw: float = 34.0,
    distance: int = 18,
    start: str = "2026-12-06T11:00:00Z",
    end: str = "2026-12-06T12:00:00Z",
):
    pref = ArcherPrefPrepService()
    return pref.prepare(
        {
            "request_id": request_id,
            "archer_id": f"ARCH-{request_id}",
            "bow_type": bow,
            "target_distance_m": distance,
            "draw_weight_lbs": draw,
            "preferred_slot_start": start,
            "preferred_slot_end": end,
            "top_k": 6,
        }
    )


class TestLaneBookingService(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "booking.sqlite3"
        self.db = WalDatabase(self.db_path)
        self.svc = LaneBookingService(self.db, catalog=_catalog(), policy=_policy())
        self.svc.seed_balances()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _two_lane_rerank(self, request_id: str, start: str, end: str) -> MaintRerankResult:
        # Scarce high-draw lane L-50-D1 ranks first, ordinary lane L-18-B2 second.
        return _rerank_result(
            request_id,
            start,
            end,
            [
                _reranked_item(1, "L-50-D1", 50, "compound", 0.8),
                _reranked_item(2, "L-18-B2", 18, "recurve", 0.2),
            ],
        )

    # ------------------------------------------------------- 1. basic deduction
    def test_confirm_deducts_butt_core_and_receipt_reports_margin(self) -> None:
        req = _sanitized("REQ-BASIC", start="2026-12-06T08:00:00Z", end="2026-12-06T09:00:00Z")
        rerank = _rerank_result(
            "REQ-BASIC",
            "2026-12-06T08:00:00Z",
            "2026-12-06T09:00:00Z",
            [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
        )
        receipt = self.svc.confirm_booking(req, rerank)
        self.assertEqual(receipt.status, "CONFIRMED")
        self.assertEqual(receipt.lane_id, "L-18-B2")
        self.assertEqual(receipt.cores_deducted, 1)
        self.assertEqual(receipt.butt_remaining_cores, 5)
        self.assertFalse(receipt.replayed)

        balance = next(b for b in self.svc.list_balances() if b.lane_id == "L-18-B2")
        self.assertEqual(balance.remaining_cores, 5)
        self.assertEqual(balance.initial_capacity, 6)

    def test_balance_drains_to_zero_and_then_rejects(self) -> None:
        # Six non-overlapping same-day slots each consume one core on the same lane.
        for i in range(6):
            start_hour = i  # 00:00, 01:00, ... 05:00 (all off-peak, mutually adjacent)
            start = f"2026-12-06T{start_hour:02d}:00:00Z"
            end = f"2026-12-06T{start_hour + 1:02d}:00:00Z"
            rid = f"REQ-DRAIN-{i}"
            receipt = self.svc.confirm_booking(
                _sanitized(rid, start=start, end=end),
                _rerank_result(
                    rid, start, end,
                    [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
                ),
            )
            self.assertEqual(receipt.butt_remaining_cores, 5 - i)
        with self.assertRaises(NoBookableLaneError) as ctx:
            self.svc.confirm_booking(
                _sanitized("REQ-DRAIN-X", start="2026-12-06T06:00:00Z", end="2026-12-06T07:00:00Z"),
                _rerank_result(
                    "REQ-DRAIN-X", "2026-12-06T06:00:00Z", "2026-12-06T07:00:00Z",
                    [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
                ),
            )
        self.assertEqual(ctx.exception.code, "BUTT_MARGIN_EXHAUSTED")

    # ------------------------------------------------- 2. system-held peak reserve
    def test_peak_reserve_holds_scarce_lane_for_later_high_draw_archer(self) -> None:
        # Normal archer at peak; L-50-D1 is the only high-draw-capable candidate (scarce),
        # so the system reserves its last usable core and reroutes this booking.
        rerank = self._two_lane_rerank("REQ-PEAK-NORMAL", "2026-12-06T11:00:00Z", "2026-12-06T12:00:00Z")
        # Drain the scarce lane down to the single reserved core using non-overlapping slots.
        for i in range(5):
            start_hour = i  # 00:00 .. 04:00, all off-peak and adjacent
            start = f"2026-12-06T{start_hour:02d}:00:00Z"
            end = f"2026-12-06T{start_hour + 1:02d}:00:00Z"
            rid = f"REQ-PREDRAIN-{i}"
            self.svc.confirm_booking(
                _sanitized(rid, bow="compound", draw=58.0, distance=50, start=start, end=end),
                _rerank_result(
                    rid, start, end,
                    [_reranked_item(1, "L-50-D1", 50, "compound", 0.9)],
                ),
            )

        normal_req = _sanitized("REQ-PEAK-NORMAL", draw=34.0, distance=18)
        receipt = self.svc.confirm_booking(normal_req, rerank)
        # Held off the scarce lane, confirmed on the ordinary alternative instead.
        self.assertEqual(receipt.lane_id, "L-18-B2")
        self.assertTrue(any(d.startswith("PEAK_MARGIN_RESERVED:L-50-D1") for d in receipt.diagnostics))
        scarce_candidate = next(c for c in receipt.candidates if c.lane_id == "L-50-D1")
        self.assertFalse(scarce_candidate.bookable)
        self.assertEqual(scarce_candidate.block_reason, "BUTT_MARGIN_GUARDED")
        self.assertEqual(scarce_candidate.guard_reserve_cores, 1)

        # The later high-pound archer can still claim the held core on the scarce lane.
        high_req = _sanitized("REQ-PEAK-HIGH", bow="compound", draw=58.0, distance=50)
        high_rerank = _rerank_result(
            "REQ-PEAK-HIGH",
            "2026-12-06T11:00:00Z",
            "2026-12-06T12:00:00Z",
            [_reranked_item(1, "L-50-D1", 50, "compound", 0.9)],
        )
        high_receipt = self.svc.confirm_booking(high_req, high_rerank)
        self.assertEqual(high_receipt.lane_id, "L-50-D1")
        self.assertEqual(high_receipt.butt_remaining_cores, 0)
        self.assertTrue(high_receipt.is_high_draw)

    def test_off_peak_normal_booking_can_use_scarce_lane_without_reserve(self) -> None:
        rerank = self._two_lane_rerank("REQ-OFFPEAK", "2026-12-06T08:00:00Z", "2026-12-06T09:00:00Z")
        req = _sanitized("REQ-OFFPEAK", start="2026-12-06T08:00:00Z", end="2026-12-06T09:00:00Z")
        receipt = self.svc.confirm_booking(req, rerank)
        self.assertEqual(receipt.lane_id, "L-50-D1")
        self.assertFalse(any("PEAK_MARGIN_RESERVED" in d for d in receipt.diagnostics))

    def test_scarce_pool_above_threshold_does_not_trigger_guard(self) -> None:
        # Two high-draw-capable candidates means the lane is not uniquely scarce.
        rerank = _rerank_result(
            "REQ-NOTSCARCE",
            "2026-12-06T11:00:00Z",
            "2026-12-06T12:00:00Z",
            [
                _reranked_item(1, "L-50-D1", 50, "compound", 0.9),
                _reranked_item(2, "L-30-C2", 30, "compound", 0.5),
            ],
        )
        req = _sanitized("REQ-NOTSCARCE", bow="compound", draw=58.0, distance=50)
        receipt = self.svc.confirm_booking(req, rerank)
        self.assertFalse(any(c.scarce for c in receipt.candidates))
        self.assertFalse(any("PEAK_MARGIN" in d for d in receipt.diagnostics))

    # --------------------------------------------------- 3. concurrent overlap lock
    def test_concurrent_overlapping_bookings_confirm_only_one_per_lane(self) -> None:
        def make_rerank(rid: str) -> MaintRerankResult:
            return _rerank_result(
                rid,
                "2026-12-06T11:00:00Z",
                "2026-12-06T12:00:00Z",
                [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
            )

        results: list[object] = []
        barrier = threading.Barrier(4)

        def worker(idx: int) -> None:
            rid = f"REQ-CONC-{idx}"
            barrier.wait()
            try:
                self.svc.confirm_booking(_sanitized(rid), make_rerank(rid))
                results.append("OK")
            except (LaneSlotConflictError, NoBookableLaneError):
                results.append("CONFLICT")

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))

        self.assertEqual(results.count("OK"), 1)
        self.assertEqual(results.count("CONFLICT"), 3)
        balance = next(b for b in self.svc.list_balances() if b.lane_id == "L-18-B2")
        # Exactly one core deducted despite the race.
        self.assertEqual(balance.remaining_cores, 5)

    def test_adjacent_half_open_slots_on_same_lane_both_confirm(self) -> None:
        first = _rerank_result(
            "REQ-ADJ-1", "2026-12-06T11:00:00Z", "2026-12-06T12:00:00Z",
            [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
        )
        second = _rerank_result(
            "REQ-ADJ-2", "2026-12-06T12:00:00Z", "2026-12-06T13:00:00Z",
            [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
        )
        r1 = self.svc.confirm_booking(
            _sanitized("REQ-ADJ-1"), first
        )
        r2 = self.svc.confirm_booking(
            _sanitized("REQ-ADJ-2", start="2026-12-06T12:00:00Z", end="2026-12-06T13:00:00Z"),
            second,
        )
        self.assertEqual(r1.lane_id, "L-18-B2")
        self.assertEqual(r2.lane_id, "L-18-B2")
        self.assertEqual(r2.butt_remaining_cores, 4)

    # ------------------------------------------------------- 4. cross-peak rerank
    def test_cross_peak_slot_reranks_candidates_by_butt_margin(self) -> None:
        # 09:00 (off-peak) -> 11:00 (peak): spans peak. L-50-D1 ranks higher on score
        # but we drain it so the fuller-margin ordinary lane should win.
        for i in range(4):
            start_hour = i  # 00:00 .. 03:00, adjacent off-peak slots
            start = f"2026-12-06T{start_hour:02d}:00:00Z"
            end = f"2026-12-06T{start_hour + 1:02d}:00:00Z"
            rid = f"REQ-CP-DRAIN-{i}"
            self.svc.confirm_booking(
                _sanitized(rid, bow="compound", draw=58.0, distance=50, start=start, end=end),
                _rerank_result(
                    rid, start, end,
                    [_reranked_item(1, "L-50-D1", 50, "compound", 0.9)],
                ),
            )

        rerank = _rerank_result(
            "REQ-CROSS",
            "2026-12-06T09:00:00Z",
            "2026-12-06T11:00:00Z",
            [
                _reranked_item(1, "L-50-D1", 50, "compound", 0.95),
                _reranked_item(2, "L-18-B2", 18, "recurve", 0.20),
            ],
        )
        req = _sanitized("REQ-CROSS", start="2026-12-06T09:00:00Z", end="2026-12-06T11:00:00Z")
        receipt = self.svc.confirm_booking(req, rerank)
        self.assertTrue(receipt.spans_peak)
        self.assertIn("CROSS_PEAK_MARGIN_RERANK", receipt.diagnostics)
        # L-18-B2 still has 6 cores vs L-50-D1's 2, so margin rerank flips the choice.
        self.assertEqual(receipt.lane_id, "L-18-B2")

    def test_pure_peak_slot_keeps_score_ordering(self) -> None:
        rerank = _rerank_result(
            "REQ-PUREPEAK",
            "2026-12-06T11:00:00Z",
            "2026-12-06T12:00:00Z",
            [
                _reranked_item(1, "L-50-D1", 50, "compound", 0.95),
                _reranked_item(2, "L-18-B2", 18, "recurve", 0.20),
            ],
        )
        req = _sanitized("REQ-PUREPEAK", bow="compound", draw=58.0, distance=50)
        receipt = self.svc.confirm_booking(req, rerank)
        self.assertTrue(receipt.is_peak_slot)
        self.assertFalse(receipt.spans_peak)
        self.assertNotIn("CROSS_PEAK_MARGIN_RERANK", receipt.diagnostics)
        self.assertEqual(receipt.lane_id, "L-50-D1")

    # ------------------------------------------------------- 5. idempotent retry
    def test_retry_returns_original_receipt_without_double_deduction(self) -> None:
        rerank = _rerank_result(
            "REQ-IDEM", "2026-12-06T08:00:00Z", "2026-12-06T09:00:00Z",
            [_reranked_item(1, "L-18-B2", 18, "recurve", 0.9)],
        )
        req = _sanitized("REQ-IDEM", start="2026-12-06T08:00:00Z", end="2026-12-06T09:00:00Z")
        first = self.svc.confirm_booking(req, rerank)
        second = self.svc.confirm_booking(req, rerank)
        third = self.svc.get_receipt("REQ-IDEM")

        self.assertFalse(first.replayed)
        self.assertTrue(second.replayed)
        self.assertEqual(first.order_id, second.order_id)
        self.assertEqual(first.lane_id, second.lane_id)
        self.assertEqual(second.butt_remaining_cores, first.butt_remaining_cores)
        self.assertEqual(second.cores_deducted, 1)
        assert third is not None
        self.assertEqual(third.order_id, first.order_id)

        balance = next(b for b in self.svc.list_balances() if b.lane_id == "L-18-B2")
        self.assertEqual(balance.remaining_cores, 5)  # only one deduction ever

    # ------------------------------------------------------- 6. empty candidates
    def test_empty_candidate_pool_raises_no_bookable_lane(self) -> None:
        req = _sanitized("REQ-EMPTY")
        empty = _rerank_result("REQ-EMPTY", "2026-12-06T11:00:00Z", "2026-12-06T12:00:00Z", [])
        with self.assertRaises(NoBookableLaneError) as ctx:
            self.svc.confirm_booking(req, empty)
        self.assertEqual(ctx.exception.code, "EMPTY_CANDIDATE_POOL")


class TestBookingPolicyValidation(unittest.TestCase):
    def test_invalid_policy_fields_raise(self) -> None:
        with self.assertRaises(ValueError):
            BookingPolicy(config_hash="x", peak_reserve_cores=-1)
        with self.assertRaises(ValueError):
            BookingPolicy(config_hash="x", scarce_pool_threshold=0)
        with self.assertRaises(ValueError):
            BookingPolicy(config_hash="x", high_draw_weight_lbs=0.0)


if __name__ == "__main__":
    unittest.main()
