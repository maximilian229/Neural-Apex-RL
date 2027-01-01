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
    color_tol: int = 16,
    target_size: tuple[int, int] = (800, 600),
    num_waypoints: int = 240,
) -> TrackData:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    if seed_xy is None:
        raise ValueError("seed_xy is required")

    blurred = cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=40)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)

    # Detect painted FIA/CIK blue runoff aprons, red/white curbs, and green grass as hard barriers
    blue_barrier = cv2.inRange(hsv, (95, 55, 50), (135, 255, 255))
    red_barrier1 = cv2.inRange(hsv, (0, 70, 50), (12, 255, 255))
    red_barrier2 = cv2.inRange(hsv, (165, 70, 50), (180, 255, 255))
    grass_barrier = cv2.inRange(hsv, (35, 45, 40), (85, 255, 255))

    barriers = cv2.bitwise_or(blue_barrier, cv2.bitwise_or(red_barrier1, red_barrier2))
    barriers = cv2.bitwise_or(barriers, grass_barrier)
    barriers = cv2.dilate(barriers, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    # Pre-seed floodFill mask with barriers so floodFill cannot cross blue/red curbs
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    ff_mask[1:-1, 1:-1] = np.where(barriers > 0, 1, 0).astype(np.uint8)

    sx, sy = int(np.clip(seed_xy[0], 0, w - 1)), int(np.clip(seed_xy[1], 0, h - 1))
    ff_mask[sy + 1, sx + 1] = 0

    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(lab, ff_mask, (sx, sy), 255, (color_tol, color_tol, color_tol), (color_tol, color_tol, color_tol), flags)

    raw_mask = np.where(ff_mask[1:-1, 1:-1] == 255, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    centerline = _compute_ordered_centerline(clean_mask, num_waypoints)
    start_pos = (float(centerline[0, 0]), float(centerline[0, 1]))
    dx = centerline[1, 0] - centerline[0, 0]
    dy = centerline[1, 1] - centerline[0, 1]
    start_angle = float(np.arctan2(dy, dx))
    return TrackData(clean_mask, centerline, start_pos, start_angle)

def generate_procedural_track(
    seed: int | None = None,
    target_size: tuple[int, int] = (800, 600),
    track_width: int = 38,
    num_waypoints: int = 240,
) -> TrackData:
    rng = np.random.default_rng(seed)
    w, h = target_size
    cx, cy = w / 2.0, h / 2.0
    num_ctrl = 14
    angles = np.linspace(0, 2 * np.pi, num_ctrl, endpoint=False)
    radii_x = rng.uniform(0.22 * w, 0.42 * w, size=num_ctrl)
    radii_y = rng.uniform(0.22 * h, 0.42 * h, size=num_ctrl)
    pts_x = cx + radii_x * np.cos(angles)
    pts_y = cy + radii_y * np.sin(angles)

    tck, _ = splprep([pts_x, pts_y], s=0, per=True)
    u_fine = np.linspace(0, 1, num_waypoints, endpoint=False)
    sx, sy = splev(u_fine, tck)
    centerline = np.stack([sx, sy], axis=1).astype(np.float32)

    mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = centerline.reshape((-1, 1, 2)).astype(np.int32)
    cv2.polylines(mask, [pts_int], True, 255, track_width, cv2.LINE_AA)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    start_pos = (float(centerline[0, 0]), float(centerline[0, 1]))
    start_angle = float(np.arctan2(centerline[1, 1] - centerline[0, 1], centerline[1, 0] - centerline[0, 0]))
    return TrackData(mask, centerline, start_pos, start_angle)

def _compute_ordered_centerline(mask: np.ndarray, num_waypoints: int) -> np.ndarray:
    skel = skeletonize(mask > 0).astype(np.uint8)
    ys, xs = np.where(skel > 0)
    if len(xs) < 20:
        raise ValueError("Extracted track mask is too thin or fragmented to form a loop.")
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    visited = np.zeros(len(pts), dtype=bool)
    start_idx = int(np.argmin(np.abs(pts[:, 1] - mask.shape[0] * 0.5) + pts[:, 0] * 0.5))
    ordered = [pts[start_idx]]
    visited[start_idx] = True
    for _ in range(len(pts) - 1):
        curr = ordered[-1]
        dists = np.sum((pts - curr) ** 2, axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] > 400:
            break
        visited[nxt] = True
        ordered.append(pts[nxt])
    ordered_arr = np.array(ordered, dtype=np.float32)
    step = max(1, len(ordered_arr) // 80)
    sub = ordered_arr[::step]
    tck, _ = splprep([sub[:, 0], sub[:, 1]], s=10.0, per=True)
    u_fine = np.linspace(0, 1, num_waypoints, endpoint=False)
    sx, sy = splev(u_fine, tck)
    return np.stack([sx, sy], axis=1).astype(np.float32)


def build_track_from_waypoints(
    waypoints: list[list[float]],
    track_width: int = 32,
    target_size: tuple[int, int] = (800, 600),
    num_waypoints: int = 260,
) -> TrackData:
    pts = np.array(waypoints, dtype=np.float32)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, per=True)
    u_fine = np.linspace(0, 1, num_waypoints, endpoint=False)
    sx, sy = splev(u_fine, tck)
    centerline = np.stack([sx, sy], axis=1).astype(np.float32)
    w, h = target_size
    mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = centerline.reshape((-1, 1, 2)).astype(np.int32)
    cv2.polylines(mask, [pts_int], True, 255, track_width, cv2.LINE_AA)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    start_pos = (float(centerline[0, 0]), float(centerline[0, 1]))
    start_angle = float(np.arctan2(centerline[1, 1] - centerline[0, 1], centerline[1, 0] - centerline[0, 0]))
    return TrackData(mask, centerline, start_pos, start_angle)


_sam_model = None
_sam_proc = None

def _run_sam_points(pil_img, points: list[list[int]]) -> np.ndarray:
    global _sam_model, _sam_proc
    import torch
    from transformers import SamModel, SamProcessor
    if _sam_model is None:
        _sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
        _sam_model = SamModel.from_pretrained("facebook/sam-vit-base")
    inputs = _sam_proc(pil_img, input_points=[points], return_tensors="pt")
    with torch.no_grad():
        outputs = _sam_model(**inputs)
    masks = _sam_proc.image_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
    )[0][0]
    # Pick the medium-area track mask (not tiny patch, not whole image)
    best_m, best_s = None, -1.0
    for idx in range(masks.shape[0]):
        m = (masks[idx].numpy().astype(np.uint8)) * 255
        area = cv2.countNonZero(m)
        if area < 3500 or area > 220000:
            continue
        contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = hierarchy is not None and np.any(hierarchy[0][:, 3] != -1)
        perim = sum(cv2.arcLength(c, True) for c in contours)
        score = ((perim ** 2) / (area + 1e-5)) * (3.0 if has_hole else 0.5)
        if score > best_s:
            best_s, best_m = score, m
    return best_m

def auto_extract_track(
    image_path: str,
    target_size: tuple[int, int] = (800, 600),
    num_waypoints: int = 260,
) -> TrackData:
    from PIL import Image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # Prompt SAM at 4 standard track locations (top straight, bottom straight, left, right)
    best_mask = None
    for pt in [[400, 70], [400, 520], [130, 300], [670, 300]]:
        m = _run_sam_points(pil_img, [pt])
        if m is not None:
            best_mask = m
            break
    if best_mask is None:
        raise ValueError("SAM could not isolate track loop.")

    centerline = _compute_ordered_centerline(best_mask, num_waypoints)
    clean_mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = centerline.reshape((-1, 1, 2)).astype(np.int32)
    cv2.polylines(clean_mask, [pts_int], True, 255, 30, cv2.LINE_AA)
    clean_mask = np.where(clean_mask > 127, 255, 0).astype(np.uint8)
    start_pos = (float(centerline[0, 0]), float(centerline[0, 1]))
    start_angle = float(np.arctan2(centerline[1, 1] - centerline[0, 1], centerline[1, 0] - centerline[0, 0]))
    return TrackData(clean_mask, centerline, start_pos, start_angle)
