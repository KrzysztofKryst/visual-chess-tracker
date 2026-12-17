import cv2
import matplotlib.pyplot as plt
import numpy as np


class BoardRecogniser:
    BOARD_SIZE = 800
    GRID_SIZE = 8
    CENTER_RATIO = 0.75
    BLUR_KERNEL_SIZE = (5, 5)
    BLUR_SIGMA_X = 0.0
    CANNY_LOW = 40
    CANNY_HIGH = 120
    DILATE_KERNEL_SIZE = (3, 3)
    DILATE_ITERATIONS = 1
    EDGE_RATIO_THRESHOLD = 0.005

    RGB_MAX_VALUE = 255.0
    EDGE_PIXEL_ACTIVE_VALUE = 0
    PLOT_FIGSIZE = (8, 8)

    SHOW_BOARD_VIEW = True
    BOARD_WINDOW_NAME = "BoardRecogniser View"
    CORNER_SELECTION_WINDOW_NAME = "Select 4 Board Corners"
    CORNER_LABELS = (
        "lewy-gora",
        "prawy-gora",
        "prawy-dol",
        "lewy-dol",
    )
    CORNER_POINT_COLOR_BGR = (0, 0, 255)
    CORNER_TEXT_COLOR_BGR = (0, 255, 255)
    GRID_LINE_COLOR_RGB = (0, 255, 0)
    GRID_LINE_THICKNESS = 1
    BYTE_MASK = 0xFF
    QUIT_KEY = "q"

    CORNER_WINDOW_WIDTH = 960
    CORNER_WINDOW_HEIGHT = 960

    AUTO_CORNER_MIN_AREA_RATIO = 0.15
    AUTO_CORNER_CANNY_LOW = 50
    AUTO_CORNER_CANNY_HIGH = 150
    AUTO_CORNER_MORPH_KERNEL_SIZE = (5, 5)
    AUTO_CORNER_EPSILON_FACTOR = 0.02

    def __init__(self, image):
        self._validate_image(image)
        self.corners = self.find_corners(image)

    @staticmethod
    def _validate_image(image):
        if image is None or image.size == 0:
            raise ValueError("Obraz jest pusty lub niepoprawny.")

    @staticmethod
    def _order_corners(points: np.ndarray) -> np.ndarray:
        rectangle = np.zeros((4, 2), dtype=np.float32)
        s = points.sum(axis=1)
        rectangle[0] = points[np.argmin(s)]
        rectangle[2] = points[np.argmax(s)]
        diff = np.diff(points, axis=1)
        rectangle[1] = points[np.argmin(diff)]
        rectangle[3] = points[np.argmax(diff)]

        return rectangle

    def _detect_corners_auto(self, image: np.ndarray) -> np.ndarray | None:
        gray = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 and image.shape[2] == 3 else image.copy())
        img_height, img_width = gray.shape[:2]
        blurred = cv2.GaussianBlur(gray, self.BLUR_KERNEL_SIZE, sigmaX=self.BLUR_SIGMA_X)
        edges = cv2.Canny(blurred, self.AUTO_CORNER_CANNY_LOW, self.AUTO_CORNER_CANNY_HIGH)
        kernel = np.ones(self.AUTO_CORNER_MORPH_KERNEL_SIZE, dtype=np.uint8)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        lines = cv2.HoughLinesP(
            closed,
            rho = 1,
            theta = np.pi / 180,
            threshold = 100,
            minLineLength = int(min(img_height, img_width) * 0.25),
            maxLineGap = 20,
        )

        if lines is None:
            return None

        horizontal_ys: list[float] = []
        vertical_xs: list[float] = []

        for line in lines:
            x1, y1, x2, y2 = np.asarray(line).reshape(4)
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)

            if dx > dy * 5:
                horizontal_ys.append((y1 + y2) / 2.0)
            elif dy > dx * 5:
                vertical_xs.append((x1 + x2) / 2.0)

        if len(horizontal_ys) < 2 or len(vertical_xs) < 2:
            return None

        top_y = float(np.percentile(horizontal_ys, 2))
        bottom_y = float(np.percentile(horizontal_ys, 98))
        left_x = float(np.percentile(vertical_xs, 2))
        right_x = float(np.percentile(vertical_xs, 98))

        points = np.array(
            [
                [left_x, top_y],
                [right_x, top_y],
                [right_x, bottom_y],
                [left_x, bottom_y],
            ],
            dtype=np.float32,
        )

        return self._order_corners(points)

    def _center_crop(self, cell):
        h, w = cell.shape[:2]
        ch = int(h * self.CENTER_RATIO)
        cw = int(w * self.CENTER_RATIO)
        y1 = (h - ch) // 2
        x1 = (w - cw) // 2
        return cell[y1 : y1 + ch, x1 : x1 + cw]

    def _edge_mask_and_ratio(self, cell):
        self._validate_image(cell)

        cropped = self._center_crop(cell)
        img_u8 = (np.clip(cropped, 0.0, 1.0) * self.RGB_MAX_VALUE).astype(np.uint8)
        gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, self.BLUR_KERNEL_SIZE, sigmaX=self.BLUR_SIGMA_X)
        edges = cv2.Canny(blurred, self.CANNY_LOW, self.CANNY_HIGH)
        dilate_kernel = np.ones(self.DILATE_KERNEL_SIZE, dtype=np.uint8)
        dilated = cv2.dilate(edges, dilate_kernel, iterations=self.DILATE_ITERATIONS)

        edge_pixels = int(np.count_nonzero(dilated > self.EDGE_PIXEL_ACTIVE_VALUE))
        total_pixels = dilated.size
        ratio = edge_pixels / total_pixels
        return dilated, ratio

    def find_corners(self, image):
        self._validate_image(image)
        auto_corners = self._detect_corners_auto(image)

        if auto_corners is not None:
            return auto_corners

        print("Nie udało się wykryć rogów automatycznie. Zaznacz je ręcznie.")
        # Kolejnosc klikniec: [lewy-gora, prawy-gora, prawy-dol, lewy-dol]

        clicked_points: list[tuple[float, float]] = []
        base_image = (
            image.copy()
            if image.ndim == 3 and image.shape[2] == 3
            else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        )
        img_h, img_w = base_image.shape[:2]

        ui_scale = max(min(img_w, img_h) / 800.0, 0.75)
        font_scale = max(0.55, 0.7 * ui_scale)
        thickness = max(2, int(round(2 * ui_scale)))
        point_radius = max(5, int(round(6 * ui_scale)))

        def on_mouse_click(event, x, y, flags, param):
            del flags, param
            if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < len(self.CORNER_LABELS):
                clamped_x = float(np.clip(x, 0, img_w - 1))
                clamped_y = float(np.clip(y, 0, img_h - 1))
                clicked_points.append((clamped_x, clamped_y))

        window_name = self.CORNER_SELECTION_WINDOW_NAME
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.CORNER_WINDOW_WIDTH, self.CORNER_WINDOW_HEIGHT)
        cv2.setMouseCallback(window_name, on_mouse_click)

        try:
            while len(clicked_points) < len(self.CORNER_LABELS):
                canvas = base_image.copy()
                next_idx = len(clicked_points)
                prompt = f"Kliknij rog {next_idx + 1}/4: {self.CORNER_LABELS[next_idx]} (q - anuluj)"
                cv2.putText(
                    canvas,
                    prompt,
                    (int(15 * ui_scale), int(35 * ui_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    self.CORNER_TEXT_COLOR_BGR,
                    thickness,
                )

                for idx, (px, py) in enumerate(clicked_points):
                    pt = (int(round(px)), int(round(py)))
                    cv2.circle(canvas, pt, point_radius, self.CORNER_POINT_COLOR_BGR, -1)
                    cv2.putText(
                        canvas,
                        f"{idx + 1}:{self.CORNER_LABELS[idx]}",
                        (pt[0] + int(8 * ui_scale), pt[1] - int(8 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.45, 0.5 * ui_scale),
                        self.CORNER_TEXT_COLOR_BGR,
                        max(1, thickness - 1),
                    )

                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(20) & self.BYTE_MASK
                if key == ord(self.QUIT_KEY):
                    raise RuntimeError("Przerwano wybieranie rogow planszy.")
        finally:
            cv2.destroyWindow(window_name)

        return np.array(clicked_points, dtype=np.float32)

    def warp_board(self, image, size=BOARD_SIZE):
        self._validate_image(image)

        src = np.asarray(self.corners, dtype=np.float32)
        max_coord = float(size - 1)
        dst = np.array(
            [
                [0.0, 0.0],
                [max_coord, 0.0],
                [max_coord, max_coord],
                [0.0, max_coord],
            ],
            dtype=np.float32,
        )

        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(image, matrix, (size, size))

    def split_board(self, image):
        self._validate_image(image)

        height, width = image.shape[:2]
        cell_h = height // self.GRID_SIZE
        cell_w = width // self.GRID_SIZE

        cells: list[list[np.ndarray]] = []
        for row in range(self.GRID_SIZE):
            row_cells: list[np.ndarray] = []
            for col in range(self.GRID_SIZE):
                y1, y2 = row * cell_h, (row + 1) * cell_h
                x1, x2 = col * cell_w, (col + 1) * cell_w
                row_cells.append(image[y1:y2, x1:x2])
            cells.append(row_cells)

        return cells

    def recognise_board(self, image, show_board_view: bool = SHOW_BOARD_VIEW):
        self._validate_image(image)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float64) / self.RGB_MAX_VALUE
        warped = self.warp_board(image_rgb, size=self.BOARD_SIZE)
        cells = self.split_board(warped)

        occupancy = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=bool)
        ratios = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=float)
        edge_maps: list[list[np.ndarray | None]] = [
            [None for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)
        ]

        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                edges, ratio = self._edge_mask_and_ratio(cells[row][col])
                edge_maps[row][col] = edges
                ratios[row, col] = ratio
                occupancy[row, col] = ratio > self.EDGE_RATIO_THRESHOLD

        if show_board_view:
            debug_view = self._draw_board_debug_view(warped, occupancy, ratios)
            cv2.imshow(self.BOARD_WINDOW_NAME, debug_view)

        return occupancy

    def _draw_board_debug_view(
        self,
        warped_rgb: np.ndarray,
        occupancy: np.ndarray,
        ratios: np.ndarray,
    ) -> np.ndarray:
        vis_u8 = (np.clip(warped_rgb, 0.0, 1.0) * self.RGB_MAX_VALUE).astype(np.uint8)
        vis_bgr = cv2.cvtColor(vis_u8, cv2.COLOR_RGB2BGR)

        height, width = vis_bgr.shape[:2]
        cell_h = height // self.GRID_SIZE
        cell_w = width // self.GRID_SIZE

        for idx in range(1, self.GRID_SIZE):
            x_pos = idx * cell_w
            y_pos = idx * cell_h
            cv2.line(vis_bgr, (x_pos, 0), (x_pos, height), self.GRID_LINE_COLOR_RGB, self.GRID_LINE_THICKNESS)
            cv2.line(vis_bgr, (0, y_pos), (width, y_pos), self.GRID_LINE_COLOR_RGB, self.GRID_LINE_THICKNESS)

        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                if occupancy[row, col]:
                    x1, y1 = col * cell_w, row * cell_h
                    x2, y2 = (col + 1) * cell_w, (row + 1) * cell_h
                    cv2.rectangle(
                        vis_bgr,
                        (x1 + self.GRID_LINE_THICKNESS, y1 + self.GRID_LINE_THICKNESS),
                        (x2 - self.GRID_LINE_THICKNESS, y2 - self.GRID_LINE_THICKNESS),
                        self.GRID_LINE_COLOR_RGB,
                        self.GRID_LINE_THICKNESS,
                    )
                    label = f"{ratios[row, col]:.2f}"
                    cv2.putText(
                        vis_bgr,
                        label,
                        (x1 + 4, y1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        self.GRID_LINE_COLOR_RGB,
                        self.GRID_LINE_THICKNESS,
                    )

        return vis_bgr


if __name__ == "__main__":
    image_path = "chessboard.jpg"
    board_image = cv2.imread(image_path)
    recogniser = BoardRecogniser(board_image)
    recogniser.recognise_board(board_image)

    while True:
        key = cv2.waitKey(50) & BoardRecogniser.BYTE_MASK
        if key != BoardRecogniser.BYTE_MASK:
            break

    cv2.destroyAllWindows()
