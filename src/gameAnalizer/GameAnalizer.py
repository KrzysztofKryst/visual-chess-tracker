from pathlib import Path
import cv2
import numpy as np

from boardRecogniser.BoardRecogniser import BoardRecogniser

class GameAnalizer:
    DEFAULT_CAMERA_INDEX = 0
    DEFAULT_FRAME_STEP = 10
    QUIT_KEY = "q"
    PREVIEW_WINDOW_NAME = "GameAnalizer"
    BYTE_MASK = 0xFF
    MIN_FRAME_STEP = 1
    MIN_DIMENSION = 1
    ZERO_COORD = 0.0

    def __init__(self, video_path = None, camera_index = DEFAULT_CAMERA_INDEX, frame_step = DEFAULT_FRAME_STEP,):
        if frame_step < self.MIN_FRAME_STEP:
            raise ValueError()

        self.source = str(video_path) if video_path is not None else camera_index
        self.frame_step = frame_step
        self._capture = None

        initial_frame = self._load_initial_frame()
        self._recogniser = BoardRecogniser(initial_frame)
        
        # ======================================================================
        # TODO: Remove after implementing corner detection in BoardRecogniser
        
        def frame_corners(frame):
                height, width = frame.shape[:2]
                diff = 5
                return np.array(
                    [
                        [0, 0],
                        [width - diff, 0],
                        [width - diff, height - diff],
                        [0, height - diff],
                    ],
                    dtype=np.float32,
                )
                
        self._recogniser.corners = frame_corners(initial_frame)
        
        # ======================================================================

    def _load_initial_frame(self):
        capture = cv2.VideoCapture(self.source)
        try:
            if not capture.isOpened():
                raise RuntimeError()
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError()
            return frame
        finally:
            capture.release()
    

    def open(self):
        self.close()
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            raise RuntimeError()
        self._capture = capture

    def close(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        cv2.destroyAllWindows()

    def run(
        self,
        show_preview: bool = True,
        log_changes_only: bool = True,
        show_only_on_change: bool = True,
        wait_on_change: bool = True,
    ):
        self.open()

        results = []
        last_occupancy: np.ndarray | None = None
        last_shown_frame: np.ndarray | None = None
        frame_index = 0

        try:
            while self._capture is not None:
                ret, frame = self._capture.read()
                if not ret or frame is None:
                    break

                has_changed = False
                if frame_index % self.frame_step == 0:
                    occupancy = self._recogniser.recognise_board(frame)
                    results.append((frame_index, occupancy))

                    has_changed = last_occupancy is None or not np.array_equal(occupancy, last_occupancy)
                    if not log_changes_only or has_changed:
                        print(f"\n--- Klatka {frame_index} ---")
                        print(occupancy)
                    last_occupancy = occupancy.copy()

                    if has_changed:
                        last_shown_frame = frame.copy()

                if show_preview:
                    frame_to_show = last_shown_frame if show_only_on_change else frame
                    if frame_to_show is not None:
                        cv2.imshow(self.PREVIEW_WINDOW_NAME, frame_to_show)

                    if wait_on_change and has_changed and frame_to_show is not None:
                        key = cv2.waitKey(0) & self.BYTE_MASK
                    else:
                        key = cv2.waitKey(1) & self.BYTE_MASK

                    if key == ord(self.QUIT_KEY):
                        break

                frame_index += 1
        finally:
            self.close()

        print(f"\nPrzeanalizowano klatek: {len(results)}")
        return results