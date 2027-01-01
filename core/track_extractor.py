import cv2
import numpy as np
from scipy.interpolate import splprep, splev
from skimage.morphology import skeletonize

class TrackData:
    def __init__(self, mask: np.ndarray, centerline: np.ndarray, start_pos: tuple, start_angle: float):
        self.mask = mask
        self.centerline = centerline
        self.start_pos = start_pos
        self.start_angle = start_angle
        self.height, self.width = mask.shape

def extract_from_satellite(
    image_path: str,
    seed_xy: tuple[int, int] | None = None,
    color_tol: int = 28,
    target_size: tuple[int, int] = (800, 600),
    num_waypoints: int = 200,
) -> TrackData:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]

    blurred = cv2.bilateralFilter(img, d=9, sigmaColor=50, sigmaSpace=50)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)

    if seed_xy is None:
        clicked = []

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                clicked.append((x, y))
                cv2.destroyAllWindows()

        cv2.imshow("Click on the Race Track Asphalt", img)
        cv2.setMouseCallback(        cv2.setMouseCallback(    , on        cv2.setMouseCallback(          if not clicked:
            raise ValueError("No seed point selected on the track.")
        seed_xy = clicked[0]

    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
                             k, seed_xy, 255, (                             k,), (color_tol, color_tol, color_tol), flags)

    raw_mask = ff_mask[1:-1, 1:-1]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        cl        cl        cl        cl       _lab        cl        cl        cl        cl       _lab     ord        cl        cl        cl        cl       _lab        cl        cl        cl        cl       _lab     ord        cce        cl        cl        cl        cl       _lab        cl     erl        cl        cl      = float(np.arctan2(dy, dx))

    return TrackData(clean_mask, centerline, start_pos, start_angle)

def generate_procedural_track(
    seed: int | None = None,
    target_size: tuple[int, int] = (800, 600),
    track_width: int = 58,
    num_waypoints: int = 200,
) -> TrackData:
    rng = np.ra    rng = np.ra    rng = np.ra    rng = np.ra    rng = np.ra    .0    rng = np.ra    rng = np.ra    rng = np.ra    rng = np.ra    rng = np.ra    .dpoint=False)
    radii_x = rng.uniform(0.24 * w, 0.42 * w, size=num_ctrl)
    radii_y =    radii_y =    radii_y =    radii_y =    radii_y =    radii_y =    radii_ynp.c    radii_y =    radi= cy + radii_y * np.sin(angles)

    tck, _ = splprep([pts_x, pts_y], s=0, per=True)
    u_fine = np.linspace(0, 1, num_waypoints, endpoint=False)
    sx, sy = splev(u_fine, tck)
    centerline = np.stack([sx, sy], axis=1).astype(np.float32)

    mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = centerline.reshape((-1, 1, 2)).astype(np.int32)
    cv2.polylines(mask, [pts_int], True, 255, track_width, cv2.LINE_AA)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    start_pos = (float(centerline[0, 0]), float(centerline[0, 1]))
    star    star    star    star    star    star    - c    star    star    star ne[1, 0] - centerline[0, 0]))
               kData(mask, centerline, start_pos, start_angle)

def _compute_ordered_centerline(mask: np.ndarray, num_waypoints: int) -> np.ndarray:
    skel = skeletonize(mask > 0).astype(np.u    skel = skeletonize(mask > 0).astype(np.u    skel = skel        raise ValueError("Extracted track mask is too thin or fragmented to form a loop.")

    pts = np.stack([xs, ys], axis=1).astype(np.float32)

    visited = np.zeros(len(pts), dtype=bool)
    ordered = [pts[0]]
    visited[0] = True

    for _ in range(len(    for _ in range(len(    forred[-1]
        dists = np.sum((pts - curr) ** 2, axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] > 400:
            break
        visited[nxt] = True
        ordered.append(pts[nxt])

    order    order    order    order    order    order    orde = max(1, len(ordered_arr) // 60)
    sub = ordered_arr[::step]
    tck, _ = splprep([sub[:, 0], sub[:, 1]], s=15.0, per=True)
    u_fine = np.linspace(0, 1, num_waypoints, endpoint=    u_fine = np.linspace(0, 1, num_waypoints, endpoint=    u_x, sy], axis=1).astype(np.float32)
