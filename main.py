"""HoloEscape & HoloSoccer entry point.

Launches the Pygame Gesture Game Hub where the player can choose between:
1. HoloEscape — Narration-driven Sector 4 escape room
2. HoloSoccer — Gesture-controlled 1v1 football
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import pygame

from src.board_game import HoloBoardGame
from src.camera import CameraError, WebcamCapture, bgr_to_pygame_surface
from src.game_logic import EscapeRoomGame, _is_confirm_gesture, _point_in_box
from src.gesture_recognition import DEFAULT_MODEL_PATH, DualHandGestureRecognizer, PointerSmoother
from src.hand_detection import HandTracker, draw_hand_landmarks
from src.narrator import Narrator
from src.renderer import HUB_BOARD_BOX, HUB_ESCAPE_BOX, HUB_REPORT_BOX, HUB_SOCCER_BOX, GameRenderer
from src.report_view import HoloReportScreen
from src.soccer_game import HoloSoccerGame
from src.live_evaluation import LiveEvaluation, MODEL_NAMES, cumulative_report
from src.config import GESTURE_CLASSES


WINDOW_TITLE = "HoloArcade — Gesture-Controlled Escape Room & Football"
TARGET_FPS = 30


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Run HoloArcade.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index (default: 0).")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved .joblib gesture model (default: models/best_model.joblib).",
    )
    parser.add_argument(
        "--game",
        choices=("hub", "escape", "soccer", "board", "report"),
        default="hub",
        help="Initial screen (default: hub).",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Launch the game in fullscreen mode (press F11 anytime to toggle).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit for automated smoke tests (0 = run until quit).",
    )
    return parser.parse_args(argv)


def run_game(
    camera_index: int = 0,
    model_path: Path = DEFAULT_MODEL_PATH,
    max_frames: int = 0,
    initial_mode: str = "hub",
    fullscreen: bool = False,
) -> int:
    """Launch the HoloArcade webcam + ML gesture game loop."""
    try:
        recognizer = DualHandGestureRecognizer(model_path=model_path)
        pointer_smoother = PointerSmoother(alpha=0.25, deadzone=0.004)
        escape_game = EscapeRoomGame()
        soccer_game = HoloSoccerGame()
        board_game = HoloBoardGame()
        report_screen = HoloReportScreen()
        narrator = Narrator(enabled=(max_frames == 0))
        active_mode = initial_mode
        live = None  # automatic live-testing session of the current / last game
        session_mode = None
        last_game = None
        restart_session = False
        hub_selected: str | None = None

        if active_mode == "escape":
            pending, _ = escape_game.consume_narration_events()
            if pending:
                narrator.speak(pending)

        with WebcamCapture(camera_index=camera_index) as cam, HandTracker() as tracker:
            first_frame = cam.read_frame()
            frame_height, frame_width = first_frame.shape[:2]
            # The HUD and report are authored for 960x540 (the size WebcamCapture requests). Many
            # webcams return 640x480, which clipped the UI, so the window never goes below that.
            window_size = (max(960, frame_width), max(540, frame_height))

            pygame.init()
            is_fullscreen = fullscreen
            if is_fullscreen:
                screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            else:
                screen = pygame.display.set_mode(window_size, pygame.RESIZABLE)
            pygame.display.set_caption(WINDOW_TITLE)
            renderer = GameRenderer()
            clock = pygame.time.Clock()

            frame_count = 0
            running = True
            current_frame = first_frame

            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            running = False
                        elif event.key == pygame.K_m:
                            active_mode = "hub"
                            narrator.stop()
                        elif event.key == pygame.K_1 and active_mode == "hub":
                            active_mode = "escape"
                            escape_game.restart()
                            pending, _ = escape_game.consume_narration_events()
                            if pending:
                                narrator.speak(pending)
                        elif event.key == pygame.K_2 and active_mode == "hub":
                            active_mode = "soccer"
                            soccer_game.restart()
                            narrator.stop()
                        elif event.key == pygame.K_3 and active_mode == "hub":
                            active_mode = "board"
                            board_game.restart()
                            narrator.stop()
                        elif event.key in (pygame.K_4, pygame.K_e) and active_mode == "hub":
                            active_mode = "report"
                            report_screen.refresh()
                            narrator.stop()
                        elif event.key == pygame.K_1 and active_mode == "report":
                            report_screen.state.active_tab = "overview"
                        elif event.key == pygame.K_2 and active_mode == "report":
                            report_screen.state.active_tab = "classes"
                        elif event.key == pygame.K_r:
                            restart_session = active_mode in ("escape", "soccer", "board")
                            recognizer.reset()
                            if active_mode == "escape":
                                escape_game.restart()
                            elif active_mode == "soccer":
                                soccer_game.restart()
                            elif active_mode == "board":
                                board_game.restart()
                            elif active_mode == "report":
                                report_screen.refresh()
                        elif event.key == pygame.K_F11:
                            is_fullscreen = not is_fullscreen
                            if is_fullscreen:
                                screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                            else:
                                screen = pygame.display.set_mode(window_size, pygame.RESIZABLE)
                        elif event.key == pygame.K_n and active_mode == "escape":
                            narrator.replay()

                if active_mode in ("escape", "soccer", "board") and (session_mode != active_mode or restart_session):
                    if live is not None:
                        live.close()
                    live = LiveEvaluation(asynchronous=True)  # new game / restart = new, empty session
                    session_mode = active_mode
                    print(f"[Live evaluation] Started {active_mode} session {live.session_id}")
                    last_game = active_mode
                    restart_session = False
                elif active_mode == "hub":
                    session_mode = None
                if frame_count > 0:
                    current_frame = cam.read_frame()

                tracking_start = time.perf_counter()
                detection = tracker.detect(current_frame)
                if live is not None and active_mode in ("escape", "soccer", "board"):
                    live.frame_count += 1
                    live.detected_frames += int(detection.detected)
                    live.observe(detection)
                    live.tracking_times.append((time.perf_counter() - tracking_start) * 1000)
                prediction, sec_prediction = recognizer.predict(detection)
                if live is not None and active_mode in ("escape", "soccer", "board"):
                    # Automatic testing: score finished background inference, then sample gesture events.
                    live.poll()
                    live.update(detection, active_mode, prediction, clock.get_fps())
                in_escape_panel = active_mode == "escape" and (
                    escape_game.state.safe_panel_open
                    or escape_game.state.exit_panel_open
                    or escape_game.state.npc_dialog_open
                )
                freeze_ptr = active_mode in ("hub", "escape") and (
                    prediction.status == "stabilizing"
                    or prediction.smoothed_label == "thumbs_up"
                    or (in_escape_panel and prediction.smoothed_label == "pinch")
                )
                smooth_pointer = pointer_smoother.update(detection.pointer_xy, freeze=freeze_ptr)

                display_frame = draw_hand_landmarks(current_frame, detection)
                camera_surface = bgr_to_pygame_surface(display_frame)

                if active_mode == "hub":
                    hovered = None
                    if _point_in_box(smooth_pointer, HUB_ESCAPE_BOX):
                        hovered = "escape"
                    elif _point_in_box(smooth_pointer, HUB_SOCCER_BOX):
                        hovered = "soccer"
                    elif _point_in_box(smooth_pointer, HUB_BOARD_BOX):
                        hovered = "board"
                    elif _point_in_box(smooth_pointer, HUB_REPORT_BOX):
                        hovered = "report"
                    if hovered is not None:
                        hub_selected = hovered
                    target = hovered or hub_selected
                    hub_confirm = _is_confirm_gesture(prediction.triggered_gesture) or _is_confirm_gesture(
                        sec_prediction.triggered_gesture
                    )
                    if hub_confirm and target is not None:
                        active_mode = target
                        if active_mode == "escape":
                            escape_game.restart()
                            pending, _ = escape_game.consume_narration_events()
                            if pending:
                                narrator.speak(pending)
                        elif active_mode == "soccer":
                            soccer_game.restart()
                        elif active_mode == "board":
                            board_game.restart()
                        elif active_mode == "report":
                            report_screen.refresh()
                    renderer.render_hub(
                        screen=screen,
                        camera_surface=camera_surface,
                        prediction=prediction,
                        pointer_xy=smooth_pointer,
                        hovered_card=target,
                        fps=clock.get_fps(),
                        model_name=model_path.name,
                        secondary_prediction=sec_prediction,
                    )
                elif active_mode == "escape":
                    keys = pygame.key.get_pressed()
                    mx = float(keys[pygame.K_d]) - float(keys[pygame.K_a])
                    my = float(keys[pygame.K_s] or keys[pygame.K_DOWN]) - float(keys[pygame.K_w] or keys[pygame.K_UP])
                    turn = float(keys[pygame.K_RIGHT] or keys[pygame.K_e]) - float(keys[pygame.K_LEFT] or keys[pygame.K_q])
                    interact = bool(keys[pygame.K_SPACE] or keys[pygame.K_f])
                    if keys[pygame.K_t]:
                        escape_game.state.npc_dialog_open = True
                    state = escape_game.update(
                        triggered_gesture=prediction.triggered_gesture,
                        held_gesture=prediction.smoothed_label,
                        pointer_xy=smooth_pointer,
                        gesture_status=prediction.status,
                        move_dir=(mx, my),
                        turn_dir=turn,
                        interact_trigger=interact,
                        secondary_triggered=sec_prediction.triggered_gesture,
                        secondary_held=sec_prediction.smoothed_label,
                    )
                    pending, replay = escape_game.consume_narration_events()
                    if pending:
                        narrator.speak(pending)
                    elif replay:
                        narrator.replay()
                    renderer.render(
                        screen=screen,
                        camera_surface=camera_surface,
                        state=state,
                        prediction=prediction,
                        pointer_xy=smooth_pointer,
                        fps=clock.get_fps(),
                        model_name=model_path.name,
                        secondary_prediction=sec_prediction,
                    )
                elif active_mode == "soccer":
                    keys = pygame.key.get_pressed()
                    mx = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(keys[pygame.K_a] or keys[pygame.K_LEFT])
                    my = float(keys[pygame.K_s] or keys[pygame.K_DOWN]) - float(keys[pygame.K_w] or keys[pygame.K_UP])
                    kick_trig = "shoot" if keys[pygame.K_SPACE] else ("pass" if keys[pygame.K_e] else None)
                    if kick_trig is None:
                        if sec_prediction.triggered_gesture == "fist":
                            kick_trig = "shoot"
                        elif sec_prediction.triggered_gesture == "two_fingers":
                            kick_trig = "pass"
                    s_state = soccer_game.update(
                        triggered_gesture=prediction.triggered_gesture,
                        held_gesture=prediction.smoothed_label,
                        pointer_xy=smooth_pointer,
                        gesture_status=prediction.status,
                        move_dir=(mx, my),
                        kick_trigger=kick_trig,
                    )
                    renderer.render_soccer(
                        screen=screen,
                        camera_surface=camera_surface,
                        state=s_state,
                        prediction=prediction,
                        pointer_xy=smooth_pointer,
                        fps=clock.get_fps(),
                        model_name=model_path.name,
                        secondary_prediction=sec_prediction,
                    )
                elif active_mode == "board":
                    b_state = board_game.update(
                        triggered_gesture=prediction.triggered_gesture,
                        held_gesture=prediction.smoothed_label,
                        pointer_xy=smooth_pointer,
                        gesture_status=prediction.status,
                        secondary_triggered=sec_prediction.triggered_gesture,
                        secondary_held=sec_prediction.smoothed_label,
                    )
                    speech = board_game.consume_speech()
                    if speech:
                        narrator.speak(speech)
                    renderer.render_board(
                        screen=screen,
                        camera_surface=camera_surface,
                        state=b_state,
                        prediction=prediction,
                        pointer_xy=smooth_pointer,
                        fps=clock.get_fps(),
                        model_name=model_path.name,
                        secondary_prediction=sec_prediction,
                    )
                elif active_mode == "report":
                    # Cumulative: saved compatible observations (+ the running session, if any).
                    report_screen.data.live_summary = cumulative_report(live)
                    rep_state = report_screen.update(
                        triggered_gesture=prediction.triggered_gesture,
                        held_gesture=prediction.smoothed_label,
                        pointer_xy=smooth_pointer,
                        gesture_status=prediction.status,
                        secondary_triggered=sec_prediction.triggered_gesture,
                    )
                    if rep_state.return_to_hub:
                        active_mode = "hub"
                    renderer.render_report(
                        screen=screen,
                        camera_surface=camera_surface,
                        data=report_screen.data,
                        state=rep_state,
                        prediction=prediction,
                        pointer_xy=smooth_pointer,
                        fps=clock.get_fps(),
                        model_name=model_path.name,
                        secondary_prediction=sec_prediction,
                    )

                if live is not None and active_mode in ("escape", "soccer", "board"):
                    renderer.draw_evaluation_indicator(screen, live)
                pygame.display.flip()
                clock.tick(TARGET_FPS)

                frame_count += 1
                if max_frames > 0 and frame_count >= max_frames:
                    running = False

    except (CameraError, FileNotFoundError, RuntimeError) as exc:
        print(f"[HoloEscape] Startup error: {exc}", file=sys.stderr)
        return 1
    finally:
        if "live" in locals() and live is not None:
            live.close()
        if "narrator" in locals():
            narrator.stop()
        pygame.quit()

    return 0


# Backwards-compatible alias for earlier milestone tests.
run_preview = run_game


def main() -> int:
    args = parse_args()
    return run_game(
        camera_index=args.camera,
        model_path=args.model,
        max_frames=args.max_frames,
        initial_mode=args.game,
        fullscreen=args.fullscreen,
    )


if __name__ == "__main__":
    raise SystemExit(main())
