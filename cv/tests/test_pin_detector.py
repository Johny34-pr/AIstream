"""Unit and integration tests for Hungarian 5-pin billiards (Magyar bábus biliárd).

Tests verify:
- 5 pins arranged in a single horizontal row with values 2-3-5-3-2
- Outer 4 pins are white/light-brown, middle pin (pin_3, value 5) is red
- PinDetector auto-detection, knockdown detection, reset detection, and occlusion handling
- PinKnockdownEvent and EventDetector point value and color propagation
- StatsEngine point scoring according to 2-3-5-3-2 rules
- Real video verification on data/samples/sample.mp4
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from cv.src.pipeline.pin_detect import (
    PIN_COLOR_BY_NAME,
    PIN_COLORS,
    PIN_NAMES,
    PIN_VALUE_BY_NAME,
    PIN_VALUES,
    DetectedPin,
    PinDetector,
    PinState,
)
from cv.src.pipeline.table_detect import TableDetector
from cv.src.pipeline.detect import Detector, Detection
from cv.src.pipeline.track import Tracker, Track
from cv.src.pipeline.events import (
    CollisionEvent,
    EventDetector,
    PinKnockdownEvent,
    RED_BALL_HIT_POINTS,
)
from cv.src.pipeline.stats import StatsEngine


def _make_synthetic_table_frame(
    Standing_mask=(True, True, True, True, True),
    occlude: bool = False,
) -> np.ndarray:
    """Create a synthetic 1920x1080 RGB billiard table frame with 5 pins in a row."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Teal/green billiard cloth in bounds x=100..1544, y=614..994
    frame[614:994, 100:1544] = [30, 175, 195]

    if occlude:
        # Dark referee/player torso covering the center of the table
        frame[650:900, 680:1020] = [25, 25, 30]
        return frame

    pin_xs = [761, 803, 846, 889, 931]
    pin_y_top = 758
    pin_h = 44
    pin_w = 14

    for idx, (px, is_standing) in enumerate(zip(pin_xs, Standing_mask)):
        x1 = px - pin_w // 2
        x2 = x1 + pin_w
        if is_standing:
            if idx == 2:
                # Middle pin is red
                frame[pin_y_top : pin_y_top + pin_h, x1:x2] = [200, 55, 55]
            else:
                # Outer pins are white / light-brown
                frame[pin_y_top : pin_y_top + pin_h, x1:x2] = [225, 220, 195]
        else:
            # Knocked pin lying horizontally below the pin line
            frame[825 : 837, px - 22 : px + 22] = (
                [200, 55, 55] if idx == 2 else [225, 220, 195]
            )

    return frame


class TestHungarianPinRulesConstants:
    """Verify Hungarian 5-pin billiard rule constants (2-3-5-3-2, white/red)."""

    def test_pin_names_order(self):
        assert PIN_NAMES == ("pin_1", "pin_2", "pin_3", "pin_4", "pin_5")

    def test_pin_values_2_3_5_3_2(self):
        assert PIN_VALUES == (2, 3, 5, 3, 2)
        assert PIN_VALUE_BY_NAME == {
            "pin_1": 2,
            "pin_2": 3,
            "pin_3": 5,
            "pin_4": 3,
            "pin_5": 2,
        }
        assert sum(PIN_VALUES) == 15

    def test_pin_colors_outer_white_middle_red(self):
        assert PIN_COLORS == ("white", "white", "red", "white", "white")
        assert PIN_COLOR_BY_NAME == {
            "pin_1": "white",
            "pin_2": "white",
            "pin_3": "red",
            "pin_4": "white",
            "pin_5": "white",
        }


class TestPinDetectorSynthetic:
    """Test PinDetector auto-detection, knockdown, reset, and occlusion on synthetic frames."""

    def test_auto_detects_five_pins_in_horizontal_row(self):
        bounds = {"x_min": 100, "x_max": 1544, "y_min": 614, "y_max": 994}
        detector = PinDetector(table_bounds=bounds)
        frame = _make_synthetic_table_frame((True, True, True, True, True))

        events = detector.update(frame, frame_id=1)
        assert events == []
        assert len(detector.pins) == 5
        assert detector.standing_count == 5
        assert detector.knocked_count == 0
        assert detector.standing_points == 15
        assert detector.knocked_points == 0

        # Check left-to-right ordering, values (2-3-5-3-2), and colors
        xs = [detector.pins[name].position[0] for name in PIN_NAMES]
        assert xs == sorted(xs)
        values = [detector.pins[name].value for name in PIN_NAMES]
        assert values == [2, 3, 5, 3, 2]
        colors = [detector.pins[name].color for name in PIN_NAMES]
        assert colors == ["white", "white", "red", "white", "white"]

    def test_detects_pin_knockdown_and_reset(self):
        bounds = {"x_min": 100, "x_max": 1544, "y_min": 614, "y_max": 994}
        detector = PinDetector(table_bounds=bounds)

        # Initialize with all 5 standing
        frame_all = _make_synthetic_table_frame((True, True, True, True, True))
        detector.update(frame_all, frame_id=1)

        # Knock down pin_3 (5 pts, red) and pin_4 (3 pts, white)
        frame_knocked = _make_synthetic_table_frame((True, True, False, False, True))
        emitted_knockdowns = []
        for fid in range(2, 2 + detector.knockdown_confirm_frames + 1):
            ev = detector.update(frame_knocked, frame_id=fid)
            emitted_knockdowns.extend(ev)

        assert len(emitted_knockdowns) == 2
        by_name = {e["pin_name"]: e for e in emitted_knockdowns}
        assert set(by_name.keys()) == {"pin_3", "pin_4"}
        assert by_name["pin_3"]["pin_value"] == 5
        assert by_name["pin_3"]["pin_color"] == "red"
        assert by_name["pin_3"]["event_type"] == "pin_knockdown"
        assert by_name["pin_4"]["pin_value"] == 3
        assert by_name["pin_4"]["pin_color"] == "white"
        assert detector.standing_count == 3
        assert detector.knocked_count == 2
        assert detector.knocked_points == 8
        assert detector.standing_points == 7

        # Occlusion while pins are knocked should not emit false resets
        frame_occ = _make_synthetic_table_frame((True, True, False, False, True), occlude=True)
        for fid in range(20, 40):
            assert detector.update(frame_occ, frame_id=fid) == []

        # Reset all 5 pins
        emitted_resets = []
        for fid in range(40, 40 + detector.reset_confirm_frames + 1):
            ev = detector.update(frame_all, frame_id=fid)
            emitted_resets.extend(ev)

        assert len(emitted_resets) == 2
        reset_names = {e["pin_name"] for e in emitted_resets}
        assert reset_names == {"pin_3", "pin_4"}
        assert all(e["event_type"] == "pin_reset" for e in emitted_resets)
        assert detector.standing_count == 5
        assert detector.knocked_count == 0


class TestPinEventsAndStatsScoring:
    """Verify PinKnockdownEvent, EventDetector, and StatsEngine 2-3-5-3-2 scoring."""

    def test_pin_knockdown_event_auto_populates_value_and_color(self):
        ev1 = PinKnockdownEvent(pin_name="pin_1")
        assert ev1.pin_value == 2
        assert ev1.pin_color == "white"

        ev2 = PinKnockdownEvent(pin_name="pin_2")
        assert ev2.pin_value == 3
        assert ev2.pin_color == "white"

        ev3 = PinKnockdownEvent(pin_name="pin_3")
        assert ev3.pin_value == 5
        assert ev3.pin_color == "red"

        ev4 = PinKnockdownEvent(pin_name="pin_4")
        assert ev4.pin_value == 3
        assert ev4.pin_color == "white"

        ev5 = PinKnockdownEvent(pin_name="pin_5")
        assert ev5.pin_value == 2
        assert ev5.pin_color == "white"

    def test_stats_engine_awards_pin_values_2_3_5_3_2(self):
        engine = StatsEngine()
        engine.set_match_metadata("hun_5pin_match", "5pin")

        events = [
            PinKnockdownEvent(track_id=1, pin_name="pin_3", position=(846.0, 783.0), frame_id=2164),
            PinKnockdownEvent(track_id=1, pin_name="pin_4", position=(889.0, 783.0), frame_id=2172),
        ]
        stats = engine.update(events)

        # 5 + 3 = 8 points for player 1
        assert stats["pockets"][1] == 8
        assert stats["pin_points"][1] == 8
        assert stats["pins_knocked"][1] == 2
        assert len(engine.event_log) == 2
        assert engine.event_log[0]["pin_value"] == 5
        assert engine.event_log[0]["pin_color"] == "red"
        assert engine.event_log[1]["pin_value"] == 3
        assert engine.event_log[1]["pin_color"] == "white"


@pytest.mark.skipif(
    not Path("data/samples/sample.mp4").exists(),
    reason="Sample video data/samples/sample.mp4 not available",
)
class TestSampleVideoPinDetection:
    """Integration test on real Hungarian 5-pin billiard video (data/samples/sample.mp4)."""

    def test_sample_video_pin_knockdown_and_reset(self):
        cap = cv2.VideoCapture("data/samples/sample.mp4")
        assert cap.isOpened()

        td = TableDetector()
        pd = PinDetector()
        stats_engine = StatsEngine()

        # 1. Calibrate on frame 5
        cap.set(cv2.CAP_PROP_POS_FRAMES, 5)
        ret, frame_bgr = cap.read()
        assert ret
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tb = td.detect_table(frame_rgb)
        pd.table_bounds = tb
        pd.update(frame_rgb, frame_id=5)

        assert len(pd.pins) == 5
        xs = [pd.pins[name].position[0] for name in PIN_NAMES]
        assert xs == sorted(xs)
        # Expected pin x positions in sample.mp4: ~761, 803, 846, 889, 931
        for actual_x, expected_x in zip(xs, [761, 803, 846, 889, 931]):
            assert abs(actual_x - expected_x) <= 8

        assert [pd.pins[name].value for name in PIN_NAMES] == [2, 3, 5, 3, 2]
        assert [pd.pins[name].color for name in PIN_NAMES] == [
            "white",
            "white",
            "red",
            "white",
            "white",
        ]

        # 2. Verify passing balls around frames 85..155 do NOT cause false knockdowns
        cap.set(cv2.CAP_PROP_POS_FRAMES, 85)
        for fid in range(85, 156):
            ret, f_bgr = cap.read()
            if not ret:
                break
            f_rgb = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
            evs = pd.update(f_rgb, frame_id=fid)
            assert evs == [], f"False pin event at frame {fid}: {evs}"

        # 3. Verify real knockdown of pin_3 (5 pts, red) and pin_4 (3 pts, white) in frames 2140..2185
        cap.set(cv2.CAP_PROP_POS_FRAMES, 2140)
        knockdown_events = []
        for fid in range(2140, 2186):
            ret, f_bgr = cap.read()
            if not ret:
                break
            f_rgb = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
            evs = pd.update(f_rgb, frame_id=fid)
            for pe in evs:
                if pe["event_type"] == "pin_knockdown":
                    knockdown_events.append(pe)
                    stats_engine.update([
                        PinKnockdownEvent(
                            track_id=1,
                            pin_name=pe["pin_name"],
                            position=tuple(pe["position"]),
                            frame_id=fid,
                            pin_value=pe["pin_value"],
                            pin_color=pe["pin_color"],
                        )
                    ])

        cap.release()

        knocked_names = {e["pin_name"] for e in knockdown_events}
        assert knocked_names == {"pin_3", "pin_4"}
        assert stats_engine.stats.pin_points[1] == 8
        assert stats_engine.stats.pins_knocked[1] == 2

    def test_sample_video_restricts_detections_to_table_area(self):
        """Verify that on sample.mp4, all detected balls lie strictly within the detected table area."""
        cap = cv2.VideoCapture("data/samples/sample.mp4")
        assert cap.isOpened()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
        ret, frame_bgr = cap.read()
        cap.release()
        assert ret

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        td = TableDetector()
        tb = td.detect_table(frame_rgb)

        detector = Detector(table_bounds=tb, table_mask=td.mask)
        detections = detector.detect(frame_rgb)

        assert len(detections) >= 2
        for d in detections:
            x, y, w, h = d.bbox
            cx, cy = x + w / 2.0, y + h / 2.0
            assert tb["x_min"] <= cx <= tb["x_max"]
            assert tb["y_min"] <= cy <= tb["y_max"]
            assert td.is_inside_table(cx, cy)


class TestTableAreaRestriction:
    """Verify that Detector, Tracker, EventDetector, and StatsEngine only operate inside table_bounds."""

    def test_detector_ignores_balls_outside_table_bounds(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:] = (34, 139, 34)

        # Ball inside table_bounds (x=300..900, y=200..600)
        cv2.circle(frame, (500, 400), 22, (220, 30, 30), -1)
        # Balls outside table_bounds (e.g., background table or scoreboard)
        cv2.circle(frame, (100, 100), 22, (220, 30, 30), -1)
        cv2.circle(frame, (1150, 650), 22, (240, 240, 240), -1)

        bounds = {"x_min": 300, "x_max": 900, "y_min": 200, "y_max": 600}
        detector = Detector(table_bounds=bounds)
        detections = detector.detect(frame)

        assert len(detections) == 1
        x, y, w, h = detections[0].bbox
        cx, cy = x + w / 2.0, y + h / 2.0
        assert 300 <= cx <= 900
        assert 200 <= cy <= 600

    def test_tracker_and_events_ignore_objects_outside_table_bounds(self):
        bounds = {"x_min": 300, "x_max": 900, "y_min": 200, "y_max": 600}
        tracker = Tracker(table_bounds=bounds, restrict_to_table=True)

        det_inside = Detection(bbox=(490, 390, 20, 20), confidence=0.9, class_id=0, frame_id=1)
        det_outside = Detection(bbox=(50, 50, 20, 20), confidence=0.9, class_id=2, frame_id=1)

        tracks = tracker.update([det_inside, det_outside])
        assert len(tracks) == 1
        assert tracks[0].position == (500.0, 400.0)

    def test_table_detector_locks_constant_bounds_after_first_detection(self):
        """Once TableDetector detects the table area, it locks bounds/mask as a constant."""
        frame1 = _make_synthetic_table_frame()
        td = TableDetector()
        assert td.is_locked is False

        bounds1 = td.detect_table(frame1)
        assert td.is_locked is True
        mask1 = td.mask.copy()

        # Pass a completely different frame — TableDetector must keep the constant locked bounds
        blank_frame = np.zeros_like(frame1)
        bounds2 = td.detect_table(blank_frame)
        assert bounds2 == bounds1
        assert np.array_equal(td.get_table_mask(blank_frame), mask1)


class TestCaromRedBallHitScoring:
    """Verify Magyarbiliárd 120-as játék rule: hitting the red ball (karambol) is worth 4 points."""

    def test_collision_event_red_ball_awards_4_points(self):
        assert RED_BALL_HIT_POINTS == 4

        ev_red = CollisionEvent(
            track_id_1=1,
            track_id_2=2,
            position=(600.0, 700.0),
            frame_id=10,
            ball_1_color="white",
            ball_2_color="red",
        )
        assert ev_red.is_red_ball_hit is True
        assert ev_red.points == 4

        ev_non_red = CollisionEvent(
            track_id_1=1,
            track_id_2=3,
            position=(600.0, 700.0),
            frame_id=10,
            ball_1_color="white",
            ball_2_color="yellow",
        )
        assert ev_non_red.is_red_ball_hit is False
        assert ev_non_red.points == 0

    def test_event_detector_and_stats_score_at_most_one_carom_per_shot(self):
        table_cfg = {
            "bounds": {"x_min": 100, "x_max": 1544, "y_min": 614, "y_max": 994},
            "pins": [],
            "game_type": "5pin",
            "collision_threshold": 35.0,
        }
        ed = EventDetector(table_cfg)
        se = StatsEngine()

        t_white = Track(
            track_id=1,
            bbox=(585, 685, 30, 30),
            position=(600.0, 700.0),
            velocity=(8.0, 0.0),
            is_active=True,
            class_id=0,
            color_name="white",
        )
        t_red = Track(
            track_id=2,
            bbox=(605, 685, 30, 30),
            position=(620.0, 700.0),
            velocity=(0.0, 0.0),
            is_active=True,
            class_id=2,
            color_name="red",
        )

        # First contact at frame 100 -> scores 4 points (1 karambol)
        evs1 = ed.update([t_white, t_red], frame_id=100, timestamp=100 / 30.0)
        assert len(evs1) == 1
        assert evs1[0].is_red_ball_hit is True
        assert evs1[0].points == 4
        se.update(evs1, tracks=[t_white, t_red])

        # Second contact within the same shot at frame 130 -> 0 points (at most 1 carom per shot)
        t_yellow = Track(
            track_id=3,
            bbox=(605, 685, 30, 30),
            position=(618.0, 700.0),
            velocity=(-6.0, 0.0),
            is_active=True,
            class_id=1,
            color_name="yellow",
        )
        evs2 = ed.update([t_yellow, t_red], frame_id=130, timestamp=130 / 30.0)
        assert len(evs2) == 1
        assert evs2[0].is_red_ball_hit is False
        assert evs2[0].points == 0
        stats = se.update(evs2, tracks=[t_yellow, t_red])

        assert stats["carom_points"][1] == 4
        assert stats["red_ball_hits"][1] == 1
        assert stats["pockets"][1] == 4

    def test_striker_gets_4_points_even_when_target_ball_hits_red_ball(self):
        """When the cue stick strikes yellow (Player 2), yellow hits white, and white hits red,
        the 4 carom points must be credited to Player 2 (the striker).
        """
        table_cfg = {
            "bounds": {"x_min": 100, "x_max": 1544, "y_min": 614, "y_max": 994},
            "pins": [],
            "game_type": "5pin",
            "collision_threshold": 35.0,
        }
        ed = EventDetector(table_cfg)
        se = StatsEngine()

        # Frame 1: Cue stick hits yellow ball (Player 2); white and red are at rest
        t_yellow = Track(
            track_id=1, bbox=(385, 685, 30, 30), position=(400.0, 700.0),
            velocity=(15.0, 0.0), is_active=True, class_id=1, color_name="yellow",
        )
        t_white = Track(
            track_id=2, bbox=(585, 685, 30, 30), position=(600.0, 700.0),
            velocity=(0.0, 0.0), is_active=True, class_id=0, color_name="white",
        )
        t_red = Track(
            track_id=3, bbox=(885, 685, 30, 30), position=(900.0, 700.0),
            velocity=(0.0, 0.0), is_active=True, class_id=2, color_name="red",
        )
        ed.update([t_yellow, t_white, t_red], frame_id=1, timestamp=1 / 30.0)
        se.update([], tracks=[t_yellow, t_white, t_red])
        assert ed.shot_striker_player == 2
        assert ed.shot_cue_ball_color == "yellow"
        assert ed.shot_target_contacted is False

        # Frame 10: Yellow (cue ball) hits White (target ball) -> valid shot (target_contacted=True)
        t_yellow.position = (580.0, 700.0)
        t_yellow.velocity = (12.0, 0.0)
        evs_mid = ed.update([t_yellow, t_white, t_red], frame_id=10, timestamp=10 / 30.0)
        se.update(evs_mid, tracks=[t_yellow, t_white, t_red])
        assert ed.shot_target_contacted is True

        # Frame 25: White (the target ball!) rolls into Red -> 4 points must go to Player 2 (yellow striker)
        t_yellow.position = (620.0, 740.0)
        t_yellow.velocity = (2.0, 2.0)
        t_white.position = (880.0, 700.0)
        t_white.velocity = (10.0, 0.0)
        evs_carom = ed.update([t_yellow, t_white, t_red], frame_id=25, timestamp=25 / 30.0)
        assert len(evs_carom) == 1
        assert evs_carom[0].is_red_ball_hit is True
        assert evs_carom[0].points == 4
        assert evs_carom[0].player == 2
        assert evs_carom[0].cue_ball_color == "yellow"

        stats = se.update(evs_carom, tracks=[t_yellow, t_white, t_red])
        assert stats["carom_points"][2] == 4
        assert stats["red_ball_hits"][2] == 1
        assert stats["pockets"][2] == 4
        assert stats["pockets"][1] == 0

    def test_foul_cue_ball_hits_red_before_target_ball_awards_zero_carom_points(self):
        """If the cue ball hits the red ball FIRST before touching the target ball,
        it is an invalid shot (foul) and the striker receives 0 carom points.
        """
        table_cfg = {
            "bounds": {"x_min": 100, "x_max": 1544, "y_min": 614, "y_max": 994},
            "pins": [],
            "game_type": "5pin",
            "collision_threshold": 35.0,
        }
        ed = EventDetector(table_cfg)
        se = StatsEngine()

        # Frame 1: Cue stick hits white ball (Player 1); yellow and red are stationary
        t_white = Track(
            track_id=1, bbox=(385, 685, 30, 30), position=(400.0, 700.0),
            velocity=(14.0, 0.0), is_active=True, class_id=0, color_name="white",
        )
        t_yellow = Track(
            track_id=2, bbox=(1185, 785, 30, 30), position=(1200.0, 800.0),
            velocity=(0.0, 0.0), is_active=True, class_id=1, color_name="yellow",
        )
        t_red = Track(
            track_id=3, bbox=(585, 685, 30, 30), position=(600.0, 700.0),
            velocity=(0.0, 0.0), is_active=True, class_id=2, color_name="red",
        )
        ed.update([t_white, t_yellow, t_red], frame_id=1, timestamp=1 / 30.0)

        # Frame 10: White hits Red directly BEFORE touching Yellow -> FOUL (0 points)
        t_white.position = (580.0, 700.0)
        evs = ed.update([t_white, t_yellow, t_red], frame_id=10, timestamp=10 / 30.0)
        assert len(evs) == 1
        assert ed.shot_foul_red_first is True
        assert evs[0].is_red_ball_hit is False
        assert evs[0].points == 0

        stats = se.update(evs, tracks=[t_white, t_yellow, t_red])
        assert stats["carom_points"][1] == 0
        assert stats["pockets"][1] == 0

    @pytest.mark.skipif(
        not Path("data/samples/sample.mp4").exists(),
        reason="Sample video data/samples/sample.mp4 not available",
    )
    def test_sample_video_carom_and_pin_knockdown_12_points(self):
        """Verify full shot scoring on sample.mp4 (frames 2005..2185):
        - Frame ~2015: Cue stick strikes white ball (Player 1)
        - Frame ~2033: White ball contacts yellow target ball (valid shot)
        - Frame ~2115: White ball hits red ball -> 1 Karambol (+4 pts to Player 1)
        - Frame ~2162 & ~2170: Red ball knocks down pin_4 (+3 pts) and pin_3 (+5 pts)
        - Total = 4 + 3 + 5 = 12 points for Player 1.
        """
        cap = cv2.VideoCapture("data/samples/sample.mp4")
        assert cap.isOpened()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 2005)

        td = TableDetector()
        pd = PinDetector()
        det = Detector()
        trk = Tracker()
        ed = EventDetector({
            "bounds": {"x_min": 0, "x_max": 1920, "y_min": 0, "y_max": 1080},
            "pins": [],
            "game_type": "5pin",
            "collision_threshold": 35.0,
        })
        se = StatsEngine()

        for f_idx in range(2005, 2185):
            ret, bgr = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if not td.is_locked:
                td.detect_table(rgb)
            tb = td.bounds
            det.table_bounds = tb
            det.table_mask = td.mask
            pd.table_bounds = tb
            trk.table_bounds = tb
            trk.restrict_to_table = True
            ed.table_bounds = tb
            se.table_bounds = tb

            pe_list = pd.update(rgb, frame_id=f_idx)
            det.excluded_boxes = [
                p.bbox for p in pd.pins.values() if p.state.value == "standing"
            ]
            d_list = det.detect(rgb)
            t_list = trk.update(d_list)
            ev_list = ed.update(t_list, frame_id=f_idx, timestamp=f_idx / 30.0)
            for pe in pe_list:
                if pe["event_type"] == "pin_knockdown":
                    ev_list.append(
                        PinKnockdownEvent(
                            track_id=0,
                            pin_name=pe["pin_name"],
                            position=tuple(pe["position"]),
                            timestamp=f_idx / 30.0,
                            frame_id=f_idx,
                            pin_value=pe["pin_value"],
                            pin_color=pe["pin_color"],
                            player=ed.shot_striker_player,
                        )
                    )
            se.update(ev_list, tracks=t_list)

        cap.release()

        assert td.is_locked is True
        assert ed.shot_striker_player == 1
        assert ed.shot_cue_ball_color == "white"
        assert ed.shot_target_contacted is True
        assert ed.shot_carom_scored is True
        assert se.stats.red_ball_hits[1] == 1
        assert se.stats.carom_points[1] == 4
        assert se.stats.pin_points[1] == 8
        assert se.stats.pockets_count[1] == 12
        assert se.stats.pockets_count[2] == 0


