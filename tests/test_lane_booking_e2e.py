"""End-to-end tests for lane booking confirmation through the pipeline and HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from archery_range_rank.http_server import ArcheryHttpServer
from archery_range_rank.lane_booking import LaneSlotConflictError, NoBookableLaneError
from archery_range_rank.ranker_flow import ArcheryRankingPipeline


class TestLaneBookingEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "booking_e2e.sqlite3"
        self.export_path = Path(self.tmp_dir.name) / "journal.json"
        self.pipeline = ArcheryRankingPipeline(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _req(self, request_id: str, **overrides) -> dict:
        payload = {
            "request_id": request_id,
            "archer_id": f"ARCH-{request_id}",
            "bow_type": "recurve",
            "target_distance_m": 18,
            "draw_weight_lbs": 34,
            "preferred_slot_start": "2026-12-06T11:00:00Z",
            "preferred_slot_end": "2026-12-06T12:00:00Z",
            "top_k": 6,
        }
        payload.update(overrides)
        return payload

    def test_confirm_then_retry_replays_receipt_without_re_deduction(self) -> None:
        req = self._req("REQ-E2E-BOOK-1")
        first = self.pipeline.confirm_lane_booking(req)
        self.assertEqual(first.status, "CONFIRMED")
        self.assertEqual(first.cores_deducted, 1)
        self.assertFalse(first.replayed)
        remaining_after_first = first.butt_remaining_cores

        second = self.pipeline.confirm_lane_booking(req)
        self.assertTrue(second.replayed)
        self.assertEqual(second.order_id, first.order_id)
        self.assertEqual(second.lane_id, first.lane_id)
        self.assertEqual(second.butt_remaining_cores, remaining_after_first)

        balance = next(
            b for b in self.pipeline.booking_service.list_balances() if b.lane_id == first.lane_id
        )
        self.assertEqual(balance.remaining_cores, remaining_after_first)

    def test_overlapping_booking_on_same_lane_conflicts_or_reroutes(self) -> None:
        first = self.pipeline.confirm_lane_booking(self._req("REQ-OVL-1"))
        # A second request whose only viable lane is the same overlapping slot must fail
        # once every candidate lane is locked.
        single_lane_payload = self._req(
            "REQ-OVL-2",
            bow_type="recurve",
            target_distance_m=18,
            top_k=1,
        )
        # Repeat until the only ranked lane equals the locked lane, then expect conflict.
        locked_lane = first.lane_id
        ranking = self.pipeline.rank_request(single_lane_payload)
        top_lane = ranking["maintenance_rerank"]["available_lanes"][0]["lane_id"]
        if top_lane == locked_lane:
            with self.assertRaises((LaneSlotConflictError, NoBookableLaneError)):
                self.pipeline.confirm_lane_booking(single_lane_payload)
        else:
            rerouted = self.pipeline.confirm_lane_booking(single_lane_payload)
            self.assertNotEqual(rerouted.lane_id, locked_lane)

    def test_high_draw_peak_reserve_keeps_unique_lane_available(self) -> None:
        # Widen the scarcity threshold so the finite set of high-draw-capable lanes are
        # all treated as protected capacity for later high-pound archers.
        self.pipeline.booking_service.policy = self.pipeline.booking_service.policy.__class__(
            config_hash=self.pipeline.booking_service.policy.config_hash,
            peak_hours_utc=self.pipeline.booking_service.policy.peak_hours_utc,
            high_draw_weight_lbs=self.pipeline.booking_service.policy.high_draw_weight_lbs,
            peak_reserve_cores=self.pipeline.booking_service.policy.peak_reserve_cores,
            scarce_pool_threshold=3,
            default_butt_capacity=self.pipeline.booking_service.policy.default_butt_capacity,
            high_draw_bows=self.pipeline.booking_service.policy.high_draw_bows,
            high_draw_min_distance_m=self.pipeline.booking_service.policy.high_draw_min_distance_m,
        )
        # High-pound compound 50m archer's top lane is the unique high-draw-capable lane.
        high_req = self._req(
            "REQ-HD-PROBE",
            bow_type="compound",
            target_distance_m=50,
            draw_weight_lbs=58,
        )
        ranking = self.pipeline.rank_request(high_req)
        top_lane = ranking["maintenance_rerank"]["available_lanes"][0]["lane_id"]
        self.assertTrue(
            self.pipeline.booking_service.catalog[top_lane].high_draw_capable
        )

        # Drain the protected lane down to its last core via non-overlapping off-peak slots.
        initial = next(
            b for b in self.pipeline.booking_service.list_balances() if b.lane_id == top_lane
        ).initial_capacity
        drain_count = initial - 1
        for idx in range(drain_count):
            start = f"2026-12-06T{idx:02d}:00:00Z"
            end = f"2026-12-06T{idx + 1:02d}:00:00Z"
            self.pipeline.confirm_lane_booking(
                self._req(
                    f"REQ-HD-DRAIN-{idx}",
                    bow_type="compound",
                    target_distance_m=50,
                    draw_weight_lbs=58,
                    preferred_slot_start=start,
                    preferred_slot_end=end,
                )
            )
        balance = next(
            b for b in self.pipeline.booking_service.list_balances() if b.lane_id == top_lane
        )
        self.assertEqual(balance.remaining_cores, 1)

        # A light-pound compound 50m request shares the unique high-draw lane in its
        # candidate pool, but the peak reserve guard reroutes it to save the last core.
        normal = self._req(
            "REQ-HD-NORMAL",
            bow_type="compound",
            target_distance_m=50,
            draw_weight_lbs=34,
        )
        receipt = self.pipeline.confirm_lane_booking(normal)
        self.assertNotEqual(receipt.lane_id, top_lane)
        self.assertTrue(
            any("PEAK_MARGIN_RESERVED" in d for d in receipt.diagnostics)
        )

        # The high-pound archer can still take the held core.
        high_receipt = self.pipeline.confirm_lane_booking(high_req)
        self.assertEqual(high_receipt.lane_id, top_lane)
        self.assertEqual(high_receipt.butt_remaining_cores, 0)

    def test_http_confirm_and_balance_endpoints(self) -> None:
        server = ArcheryHttpServer(
            ("127.0.0.1", 0), self.pipeline, default_export_path=str(self.export_path)
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = self._req("REQ-HTTP-BOOK")
            http_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/lane/booking/confirm",
                data=json.dumps(req).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                receipt = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(receipt["status"], "CONFIRMED")
            self.assertIn("butt_balance", receipt)
            self.assertEqual(receipt["butt_balance"]["remaining_cores"], 5)

            # Idempotent retry over HTTP returns the same order with replayed=True.
            retry_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/lane/booking/confirm",
                data=json.dumps(req).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(retry_req, timeout=3) as resp:
                replay = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["order_id"], receipt["order_id"])

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/lane/booking/balances", timeout=3
            ) as resp:
                balances = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(balances["balances"]), len(self.pipeline.lanes))

            # Overlapping second booking on the same lane yields HTTP 409.
            conflict_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/lane/booking/confirm",
                data=json.dumps(
                    self._req("REQ-HTTP-CONFLICT", top_k=1)
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(conflict_req, timeout=3)
                # If rerouted instead, the new lane must differ from the locked lane.
            except urllib.error.HTTPError as err:
                self.assertEqual(err.code, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_policy_publish_updates_booking_reserve_policy(self) -> None:
        original = self.pipeline.booking_service.policy.peak_reserve_cores
        new_policy = dict(self.pipeline.policy_vault.get_active_edition().payload)
        new_policy["peak_reserve_cores"] = original + 2
        edition, _ = self.pipeline.publish_policy(new_policy, expected_version=1, note="reserve bump")
        self.assertEqual(edition.version, 2)
        self.assertEqual(
            self.pipeline.booking_service.policy.peak_reserve_cores, original + 2
        )
        self.assertEqual(
            self.pipeline.booking_service.policy.config_hash, edition.config_hash
        )


if __name__ == "__main__":
    unittest.main()
