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

    def __init__(self, image):
        self._validate_image(image)

    @staticmethod
    def _validate_image(image):
        if image is None or image.size == 0:
            raise ValueError("Obraz jest pusty lub niepoprawny.")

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
        # TODO: corner finding logic
        # Kolejność: [lewy-góra, prawy-góra, prawy-dół, lewy-dół]
        corners = np.array(
            [
                [190.0, 195.0],
                [890.0, 195.0],
                [895.0, 885.0],
                [180.0, 885.0],
            ],
            dtype=np.float32,
        )

        return corners

    def warp_board(self, image, size = BOARD_SIZE):
        self._validate_image(image)

        src = np.asarray(self.find_corners(image), dtype=np.float32)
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

    def recognise_board(self, image):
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

        print("Udział pikseli krawędziowych:")
        print(np.round(ratios, 4))
        print("\nWykryta zajętość:")
        print(occupancy)

        fig, axes = plt.subplots(self.GRID_SIZE, self.GRID_SIZE, figsize=self.PLOT_FIGSIZE)
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                axes[row, col].imshow(
                    edge_maps[row][col],
                    cmap="gray",
                    vmin=0,
                    vmax=int(self.RGB_MAX_VALUE),
                )
                axes[row, col].axis("off")
        plt.tight_layout()
        plt.show()

        return occupancy

    def show_image(self, image):
        self._validate_image(image)

        cv2.imshow("Image", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    image_path = "chessboard.jpg"
    board_image = cv2.imread(image_path)
    recogniser = BoardRecogniser(board_image)
    recogniser.recognise_board(board_image)