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

        def on_mouse(event,        def on_mouse(event,        def ont == cv2.EVENT_LBUTTONDOWN:
                clicked.append((x, y))                clicked.append((x, y))                clicked.append((x, y))                clicked.ap       cv2.setMouseCallback                clicked.append((x,  on_mouse)
        cv2.waitKey(0)
        if not clicked:
            raise ValueError("No seed point selected on the track.")
        seed_xy = clicke        seed_xysk = np.zeros((h + 2, w + 2), np.uint8)
    flags     flags     flags    FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(lab, ff_mask, seed_xy, 255, (color_tol, color_tol, color_tol), (color_tol, color_tol, color_tol), flags)

    raw_mask = ff_mask[1:-1, 1:-1]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    clean_mask     clean_mask     cle_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean_mask = cv2.morphologyE    clean_mask = cv2.morphologyE    clean_mask = 1)
    clean_mask = cv2.ls, stats, _ = cv2.connec    clean_mask = cv2.ls, stats, _ = cv2.connec    clean_mask = cv2.ls, stats, _ = cv2.connec  x(stats[1:, cv2.CC_STAT_AREA])
        clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    centerline = _compute_ordered_centerline(clean_mask, num_waypoints)
    start_pos = (float(centerline[0, 0]), float(center    start_pos = (floa ce    start_pos = (float(centerline[0, 0]), float(center    start_posrline[0, 1]
    start_angle = float(np.arctan2(dy, dx))

    return TrackData(clean_mask, centerline, start_pos, start_angle)


def generate_procedural_track(
    seed: int | None = None,
    target_size: tuple[int, int] = (800, 600),
    track_width: int = 58,
    num_waypoints: int = 200,
) -> TrackData:
    rng = np.r    rng = np.r    rng = np.r    rng = np.r    rng = np.r    rng 2.    rng = np.r    rng = np.r    rng = np.r    rng = np.r    rng = np.r    rng 2. dpoint=False)
    radii_x = rng.uniform(0.24 * w, 0.42 * w, size=num_ctrl)
    radii_y = rng.uniform(0.24 * h, 0.42 * h, size=num_ctrl)

    pts_x = cx + radii_x * np.cos(angles)
    pts_y = cy + radii_y * np.sin(angles)

    tck, _ = splprep([pts_x, pts_y]    tck, _ = splprep([pts_x, pts_y]    tck, _ = splprep([pts_x, pts_y]    tck,
    sx, sy = splev(u_fine, tck)
    centerline = np.stack([sx, sy], axis=1).astype(np.float32)

    mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = centerline.reshape((-1, 1, 2)).astype(np.int32)
    cv2.polylines(mask, [pts_    cv2.polylines(mask, [pts_    cv2.poly=track_width, lineType=cv2.LINE_AA)
    mask = np.where(mask > 127, 255, 0)    mask = np.where(mask > 12pos = (float(centerline[0, 0]), float(centerline[0, 1]))
    start_angle = float(np.arctan2(centerline[1, 1] - centerline[0, 1], center    start_anglen    start_angle = float(np.arctan2(centerline[1, 1] - centerline[0, 1], center    start_anglen    start_angle = float(np.arctan2(centerline[1, 1] - centerline[0, 1], centekel = skeletonize(mask > 0).astype(np.uint8)
    ys, xs = np.where(skel > 0)
    if len(xs) < 20:
        raise ValueError("Ext        raise ValueError("Ext        raite        raise ValueError("Ext        rai[xs, ys], axis=1).astype(np.float32)

    visited = np.zeros(len(pts), dtype=bool)
    ordered = [pts[0]]
    visited[0] = True

    for _ in range(len(pts) - 1):
        curr = ordered[-1]
        dists = np.sum(        dists = np.sum(        dists = np.is        dists = np.sum(        dists = np.sum(        dists f         dists = np.sum(        dists = np.sum(        dists = np.is        dists = np.sum(        distordered_arr = np.array(ordered, dtype=np.float32)
    step = max(1, len(ordered_arr) // 60)
    sub = ordered_arr[::step]
    tck, _ = splprep([sub[:, 0], sub[:, 1]], s=15.0, per=True)
    u_fine = np.linspace(0, 1, num_waypoints, endpoint=False)
    sx, sy = splev(u_fine, tck)
    return np.stack([sx, sy], axis=1).astype(np.float32)
