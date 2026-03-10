import math
import os
import threading
import time
import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
import pyautogui


@dataclass
class MouseControlConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480

    # Reduce jitter: higher means smoother but more lag.
    smoothing_alpha: float = 0.25

    # Clamp usable region in the camera frame to avoid edge instability.
    frame_margin_ratio: float = 0.10

    # Pinch detection threshold in pixels (in the resized frame).
    pinch_threshold_px: float = 35.0

    # Drag starts when thumb+index pinch is held for this long.
    drag_hold_s: float = 0.4

    # Global cooldown after click/drag actions to prevent overlaps.
    global_cooldown_s: float = 0.35

    # Scroll sensitivity (bigger = faster). Units: scroll "clicks" per pixel of vertical motion.
    scroll_sensitivity: float = 1.2

    # Minimum vertical movement in pixels before applying scroll.
    scroll_deadzone_px: float = 6.0

    # Zoom (left hand only)
    zoom_threshold_px: float = 10.0
    zoom_cooldown_s: float = 0.25

    # MediaPipe settings
    max_num_hands: int = 2
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6


class VirtualMouseController:
    def __init__(self, stop_event: threading.Event, config: MouseControlConfig | None = None):
        self._stop_event = stop_event
        self._cfg = config or MouseControlConfig()

        pyautogui.FAILSAFE = False

        from mediapipe.tasks import python
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

        model_path = self._ensure_hand_landmarker_model()
        options = HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_hands=self._cfg.max_num_hands,
            min_hand_detection_confidence=self._cfg.min_detection_confidence,
            min_hand_presence_confidence=self._cfg.min_detection_confidence,
            min_tracking_confidence=self._cfg.min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

        self._screen_w, self._screen_h = pyautogui.size()

        self._smoothed_x: float | None = None
        self._smoothed_y: float | None = None

        # Right hand (cursor) state
        self._paused: bool = False
        self._cooldown_until: float = 0.0

        self._left_pinch_active: bool = False
        self._left_pinch_start_ts: float | None = None

        self._right_pinch_active: bool = False

        self._dragging: bool = False

        self._scroll_active: bool = False
        self._last_scroll_y_px: float | None = None

        # Left hand (zoom) state
        self._zoom_prev_dist_px: float | None = None
        self._zoom_cooldown_until: float = 0.0

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def _open_camera(self) -> tuple[cv2.VideoCapture, str]:
        backends: list[tuple[int, str]] = [
            (cv2.CAP_DSHOW, "CAP_DSHOW"),
            (cv2.CAP_MSMF, "CAP_MSMF"),
            (0, "DEFAULT"),
        ]

        indices: list[int] = []
        for idx in (self._cfg.camera_index, 0, 1, 2):
            if idx not in indices:
                indices.append(idx)

        tried: list[str] = []
        for idx in indices:
            for backend, backend_name in backends:
                tried.append(f"index={idx}, backend={backend_name}")
                cap = cv2.VideoCapture(idx, backend) if backend != 0 else cv2.VideoCapture(idx)
                if cap.isOpened():
                    return cap, f"index={idx}, backend={backend_name}"
                cap.release()

        raise RuntimeError(
            "Could not open webcam. "
            "Close other apps using the camera and check Windows Camera permissions. "
            f"Tried: {', '.join(tried)}"
        )

    def run(self) -> None:
        cap, _opened_with = self._open_camera()

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.frame_height)

        window_name = "AI Virtual Mouse"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._landmarker.detect(mp_image)

                left_seen = False
                right_seen = False

                if result.hand_landmarks:
                    for i, hand in enumerate(result.hand_landmarks):
                        label = self._get_handedness_label(result, i)
                        if label == "Left":
                            left_seen = True
                            self._process_left_hand_zoom(hand, frame, w, h)
                        else:
                            right_seen = True
                            self._process_right_hand(hand, frame, w, h)

                if not left_seen:
                    self._zoom_prev_dist_px = None

                if not right_seen:
                    # If we lose the right hand while dragging, release to avoid stuck mouseDown.
                    if self._dragging:
                        pyautogui.mouseUp()
                        self._dragging = False
                        self._cooldown_until = time.time() + self._cfg.global_cooldown_s
                    self._scroll_active = False
                    self._last_scroll_y_px = None

                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    self._stop_event.set()
                    break
        finally:
            cap.release()
            cv2.destroyWindow(window_name)
            self.close()

    def _process_right_hand(self, hand: list, frame: np.ndarray, w: int, h: int) -> None:
        """Right hand role: cursor movement + click/drag/scroll + pause/resume."""

        now = time.time()

        # Landmarks (MediaPipe Hands indices)
        thumb_tip = hand[4]
        index_tip = hand[8]
        middle_tip = hand[12]
        ring_tip = hand[16]
        pinky_tip = hand[20]

        index_pip = hand[6]
        middle_pip = hand[10]
        ring_pip = hand[14]
        pinky_pip = hand[18]

        ix, iy = int(index_tip.x * w), int(index_tip.y * h)
        tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
        mx, my = int(middle_tip.x * w), int(middle_tip.y * h)

        # Basic visualization (camera preview always visible)
        cv2.circle(frame, (ix, iy), 8, (0, 255, 0), -1)
        cv2.circle(frame, (tx, ty), 8, (255, 0, 0), -1)
        cv2.circle(frame, (mx, my), 8, (0, 165, 255), -1)
        cv2.line(frame, (ix, iy), (tx, ty), (0, 255, 255), 2)
        cv2.line(frame, (mx, my), (tx, ty), (255, 255, 0), 2)

        # Finger extended detection (simple and robust for typical upright hand)
        index_extended = self._is_extended(index_tip, index_pip)
        middle_extended = self._is_extended(middle_tip, middle_pip)
        ring_extended = self._is_extended(ring_tip, ring_pip)
        pinky_extended = self._is_extended(pinky_tip, pinky_pip)

        extended_count = sum([index_extended, middle_extended, ring_extended, pinky_extended])

        # Pause / Resume
        # Closed fist: all (or almost all) fingers not extended.
        fist = extended_count == 0
        # Open palm: most fingers extended.
        open_palm = extended_count >= 3

        if fist:
            self._paused = True
        elif open_palm:
            self._paused = False

        if self._paused:
            # Safety: if paused while dragging, release immediately.
            if self._dragging:
                pyautogui.mouseUp()
                self._dragging = False
                self._cooldown_until = now + self._cfg.global_cooldown_s

            self._scroll_active = False
            self._last_scroll_y_px = None

            return

        # Movement always allowed when not paused
        self._update_cursor(ix, iy, w, h)

        # Global cooldown blocks action gestures (click/drag/scroll) to prevent overlap
        in_cooldown = now < self._cooldown_until

        # Distances for pinches
        dist_thumb_index = math.hypot(ix - tx, iy - ty)
        dist_thumb_middle = math.hypot(mx - tx, my - ty)

        left_pinching = dist_thumb_index <= self._cfg.pinch_threshold_px
        right_pinching = dist_thumb_middle <= self._cfg.pinch_threshold_px

        # Scroll gesture: index + middle extended (ring/pinky preferably down)
        want_scroll = index_extended and middle_extended and (not ring_extended) and (not pinky_extended)

        if in_cooldown:
            # Still maintain drag release if it was already active.
            if self._dragging and (not left_pinching):
                pyautogui.mouseUp()
                self._dragging = False
            self._scroll_active = False
            self._last_scroll_y_px = None
            self._left_pinch_active = False
            self._right_pinch_active = False
            self._left_pinch_start_ts = None
            return

        # DRAG + LEFT CLICK (thumb + index)
        if left_pinching:
            if not self._left_pinch_active:
                self._left_pinch_active = True
                self._left_pinch_start_ts = now
        else:
            # Release
            if self._dragging:
                pyautogui.mouseUp()
                self._dragging = False
                self._cooldown_until = now + self._cfg.global_cooldown_s
            elif self._left_pinch_active and self._left_pinch_start_ts is not None:
                held = now - self._left_pinch_start_ts
                # Quick pinch -> left click; hold pinch -> drag (handled below)
                if held < self._cfg.drag_hold_s:
                    pyautogui.click(button="left")
                    self._cooldown_until = now + self._cfg.global_cooldown_s

            self._left_pinch_active = False
            self._left_pinch_start_ts = None

        # Start drag if left pinch is held long enough
        if (
            self._left_pinch_active
            and (not self._dragging)
            and (self._left_pinch_start_ts is not None)
            and ((now - self._left_pinch_start_ts) >= self._cfg.drag_hold_s)
        ):
            # Drag and drop: pinch+hold -> mouseDown, release -> mouseUp
            pyautogui.mouseDown(button="left")
            self._dragging = True

        # RIGHT CLICK (thumb + middle)
        # Quick pinch -> right click on release.
        if right_pinching and (not self._right_pinch_active):
            self._right_pinch_active = True
        elif (not right_pinching) and self._right_pinch_active:
            pyautogui.click(button="right")
            self._cooldown_until = now + self._cfg.global_cooldown_s
            self._right_pinch_active = False

        # SCROLL
        if want_scroll and (not self._dragging) and (not left_pinching) and (not right_pinching):
            if not self._scroll_active:
                self._scroll_active = True
                self._last_scroll_y_px = float(iy)
            else:
                if self._last_scroll_y_px is not None:
                    dy = float(iy) - self._last_scroll_y_px
                    if abs(dy) >= self._cfg.scroll_deadzone_px:
                        # Hand up (dy negative) => scroll up (positive)
                        amount = int((-dy) * self._cfg.scroll_sensitivity)
                        if amount != 0:
                            pyautogui.scroll(amount)
                        self._last_scroll_y_px = float(iy)
        else:
            self._scroll_active = False
            self._last_scroll_y_px = None

    def _process_left_hand_zoom(self, hand: list, frame: np.ndarray, w: int, h: int) -> None:
        """Left hand role: zoom in/out ONLY.

        Gesture:
        - Thumb + index pinch, track distance change across frames.
        - If pinch distance increases -> Zoom In (Ctrl + '+')
        - If pinch distance decreases -> Zoom Out (Ctrl + '-')
        """

        now = time.time()
        if now < self._zoom_cooldown_until:
            return

        thumb_tip = hand[4]
        index_tip = hand[8]

        tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
        ix, iy = int(index_tip.x * w), int(index_tip.y * h)

        cv2.circle(frame, (ix, iy), 6, (0, 200, 255), -1)
        cv2.circle(frame, (tx, ty), 6, (0, 200, 255), -1)
        cv2.line(frame, (ix, iy), (tx, ty), (0, 200, 255), 2)

        dist = math.hypot(ix - tx, iy - ty)
        pinching = dist <= self._cfg.pinch_threshold_px
        if not pinching:
            self._zoom_prev_dist_px = None
            return

        if self._zoom_prev_dist_px is None:
            self._zoom_prev_dist_px = dist
            return

        delta = dist - self._zoom_prev_dist_px
        if abs(delta) >= self._cfg.zoom_threshold_px:
            if delta > 0:
                # Zoom in
                pyautogui.hotkey("ctrl", "=")
            else:
                # Zoom out
                pyautogui.hotkey("ctrl", "-")

            self._zoom_cooldown_until = now + self._cfg.zoom_cooldown_s
            self._zoom_prev_dist_px = dist

    @staticmethod
    def _get_handedness_label(result, hand_index: int) -> str:
        """Returns 'Left' or 'Right'. Falls back to 'Right' if not available."""

        try:
            handedness = getattr(result, "handedness", None)
            if not handedness:
                return "Right"

            entry = handedness[hand_index]
            # Expected: list of Category objects.
            if entry and len(entry) > 0:
                cat = entry[0]
                name = getattr(cat, "category_name", None) or getattr(cat, "display_name", None)
                if isinstance(name, str) and name.lower().startswith("left"):
                    return "Left"
                if isinstance(name, str) and name.lower().startswith("right"):
                    return "Right"
        except Exception:
            return "Right"

        return "Right"

    @staticmethod
    def _is_extended(tip, pip) -> bool:
        # For an upright hand: a finger is extended if its tip is "above" its PIP joint.
        return (tip.y + 0.02) < pip.y

    def _ensure_hand_landmarker_model(self) -> str:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        model_path = os.path.join(models_dir, "hand_landmarker.task")
        if os.path.exists(model_path):
            return model_path

        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        tmp_path = model_path + ".tmp"
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, model_path)
        return model_path

    def _update_cursor(self, x_px: int, y_px: int, frame_w: int, frame_h: int) -> None:
        mx = int(frame_w * self._cfg.frame_margin_ratio)
        my = int(frame_h * self._cfg.frame_margin_ratio)

        x_px = int(np.clip(x_px, mx, frame_w - mx))
        y_px = int(np.clip(y_px, my, frame_h - my))

        norm_x = (x_px - mx) / max(1, (frame_w - 2 * mx))
        norm_y = (y_px - my) / max(1, (frame_h - 2 * my))

        target_x = norm_x * self._screen_w
        target_y = norm_y * self._screen_h

        if self._smoothed_x is None or self._smoothed_y is None:
            self._smoothed_x = target_x
            self._smoothed_y = target_y
        else:
            a = self._cfg.smoothing_alpha
            self._smoothed_x = (1 - a) * self._smoothed_x + a * target_x
            self._smoothed_y = (1 - a) * self._smoothed_y + a * target_y

        pyautogui.moveTo(self._smoothed_x, self._smoothed_y)

    # NOTE: legacy pinch click logic replaced by the gesture state machine above.
