"""
Window geometry for the curtain visualiser (NumPy + OpenCV, no network):

- clean_detections(): Roboflow predictions -> real windows (small contours, ventilation
  windows, glass panels of doors and duplicate panes removed) + detected curtains.
- front_objects() / front_mask(): furniture, plants, people standing in the room; the curtain
  is drawn behind them.
- fit_window_quad(): 4 accurate corners (TL, TR, BR, BL) of a window from its rough
  segmentation polygon: straight side lines fitted robustly, then snapped to the
  strongest image edge (the window frame), so the curtain follows the window's angle.
- curtain_homography(): unit square of the curtain area -> photo pixels, either around the
  detected window (auto) or hanging from two rod ends marked by the user.
"""

import re

import cv2
import numpy as np


# ------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------

def polygon_area(points):
    pts = np.asarray(points, np.float64)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_convex(quad):
    pts = np.asarray(quad, np.float64)
    signs = []
    for i in range(4):
        (x1, y1), (x2, y2) = pts[(i + 1) % 4] - pts[i], pts[(i + 2) % 4] - pts[(i + 1) % 4]
        signs.append(x1 * y2 - y1 * x2)
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def order_corners(points):
    """TL, TR, BR, BL of 4 points."""
    pts = np.asarray(points, np.float64).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1])]
    top, bottom = by_y[:2], by_y[2:]
    top = top[np.argsort(top[:, 0])]
    bottom = bottom[np.argsort(bottom[:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]])


def intersect(p1, d1, p2, d2):
    """Intersection of the lines p1 + t d1 and p2 + s d2 (None if parallel)."""
    matrix = np.column_stack([d1, -d2])
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    t = np.linalg.solve(matrix, p2 - p1)[0]
    return p1 + t * d1


def prediction_list(data):
    """Handles the common Roboflow workflow response shapes."""
    if isinstance(data, list):
        if len(data) == 1 and isinstance(data[0], dict) and "predictions" in data[0]:
            return prediction_list(data[0])
        return data
    if isinstance(data, dict) and isinstance(data.get("predictions"), list):
        return data["predictions"]
    return []


# ------------------------------------------------------------
# Detections -> windows / curtains
# ------------------------------------------------------------

def _polygon_of(prediction, scale_x, scale_y, width, height):
    polygon = [(float(p["x"]) * scale_x, float(p["y"]) * scale_y) for p in prediction.get("points") or []]
    if len(polygon) < 3 and all(k in prediction for k in ("x", "y", "width", "height")):
        cx, cy = float(prediction["x"]) * scale_x, float(prediction["y"]) * scale_y
        w, h = float(prediction["width"]) * scale_x, float(prediction["height"]) * scale_y
        polygon = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
                   (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    return [(min(max(x, 0.0), width - 1.0), min(max(y, 0.0), height - 1.0)) for x, y in polygon]


def _items(result_data, size):
    """Every prediction as a dict with class, confidence, polygon, bbox, area (photo pixels)."""
    width, height = size
    predictions_data = result_data.get("predictions", {})
    info = predictions_data.get("image", {}) if isinstance(predictions_data, dict) else {}
    scale_x = width / float(info.get("width") or width)
    scale_y = height / float(info.get("height") or height)
    items = []
    for prediction in prediction_list(predictions_data):
        polygon = _polygon_of(prediction, scale_x, scale_y, width, height)
        if len(polygon) < 3:
            continue
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        items.append({
            "class": str(prediction.get("class", "")).lower(),
            "confidence": float(prediction.get("confidence", 0)),
            "polygon": polygon,
            "bbox": (min(xs), min(ys), max(xs), max(ys)),
            "area": polygon_area(polygon),
        })
    return items


def _box_overlap(a, b):
    """Area shared by two boxes (x0, y0, x1, y1)."""
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _glass_in_door(win, doors):
    """A window lying inside a door and much smaller than it: the glass panel of a door."""
    x0, y0, x1, y1 = win["bbox"]
    own = max((x1 - x0) * (y1 - y0), 1e-6)
    return any(_box_overlap(win["bbox"], door["bbox"]) > 0.7 * own and win["area"] < 0.5 * door["area"]
               for door in doors)


def clean_detections(result_data, size, min_confidence=0.25, min_area=0.006, min_relative=0.15,
                     curtain_confidence=0.5, curtain_min_area=0.004, door_confidence=0.5):
    """
    Returns (windows, ignored, curtains); every item is a dict with polygon, bbox, area, confidence.
      windows : real windows, numbered left to right ("id")
      ignored : detections dropped as too small (fragments, ventilation windows) or as the glass
                panel of a door, with a "reason"
      curtains: curtains / drapes already in the photo
    min_area     : smallest window, as a part of the photo area
    min_relative : smallest window, as a part of the biggest window (ventilation windows
                   next to a real window are much smaller than it)
    Glass doors (the glass is most of the door, e.g. balcony doors) stay windows.
    """
    width, height = size
    image_area = float(width * height)

    windows, curtains, doors, ignored = [], [], [], []
    for item in _items(result_data, size):
        name, confidence = item["class"], item["confidence"]
        if "curtain" in name or "drape" in name:
            if confidence >= curtain_confidence and item["area"] >= curtain_min_area * image_area:
                curtains.append(item)
        elif "window" in name:
            if confidence >= min_confidence:
                windows.append(item)
        elif "door" in name and confidence >= door_confidence:
            doors.append(item)

    # 1) fragments and ventilation windows: too small for the photo;
    #    glass panels in doors are not windows
    kept = []
    for win in windows:
        if win["area"] < min_area * image_area:
            win["reason"] = "too small"
            ignored.append(win)
        elif _glass_in_door(win, doors):
            win["reason"] = "glass in a door"
            ignored.append(win)
        else:
            kept.append(win)

    # 2) duplicates: a pane / part lying mostly inside a bigger window
    kept.sort(key=lambda w: -w["area"])
    unique = []
    for win in kept:
        x0, y0, x1, y1 = win["bbox"]
        own = max((x1 - x0) * (y1 - y0), 1e-6)
        inside = False
        for other in unique:
            ox0, oy0, ox1, oy1 = other["bbox"]
            overlap = max(0, min(x1, ox1) - max(x0, ox0)) * max(0, min(y1, oy1) - max(y0, oy0))
            if overlap > 0.6 * own:
                inside = True
                break
        if inside:
            win["reason"] = "part of a bigger window"
        (ignored if inside else unique).append(win)

    # 3) much smaller than the main window (e.g. small ventilation windows)
    if unique:
        biggest = max(w["area"] for w in unique)
        small = [w for w in unique if w["area"] < min_relative * biggest]
        for win in small:
            win["reason"] = "small window (ventilation)"
        ignored.extend(small)
        unique = [w for w in unique if w["area"] >= min_relative * biggest]

    unique.sort(key=lambda w: w["bbox"][0])          # number the windows left to right
    for number, win in enumerate(unique, 1):
        win["id"] = number
    return unique, ignored, curtains


def curtains_near_windows(curtains, windows, size):
    """Curtains hanging at / over a window (or big ones anywhere): the photo already has curtains."""
    found = []
    width, height = size
    for curtain in curtains:
        cx0, cy0, cx1, cy1 = curtain["bbox"]
        near = curtain["area"] > 0.03 * width * height
        for win in windows:
            x0, y0, x1, y1 = win["bbox"]
            margin = 0.6 * (x1 - x0)
            vertical = min(cy1, y1) - max(cy0, y0) > 0.3 * min(cy1 - cy0, y1 - y0)
            horizontal = cx1 > x0 - margin and cx0 < x1 + margin
            near = near or (vertical and horizontal)
        if near:
            found.append(curtain)
    return found


# ------------------------------------------------------------
# Objects in front of the curtain (furniture, plants, people)
# ------------------------------------------------------------

FRONT_CLASS = re.compile(r"\b(sofa|couch|bed|chair|armchair|stool|bench|table|desk|furniture|cabinet|dresser|"
                         r"wardrobe|shel(f|ves)|plant|vase|cushion|pillow|lamp|person|people|laptop|computer|monitor)s?\b")


def front_objects(result_data, size, windows, min_confidence=0.4, min_area=0.0005, max_area=0.5):
    """
    Furniture, plants, lamps, people ... standing in the room: they are in front of the wall the
    curtain hangs on, so the curtain is drawn behind them.
    Left out: things seen through a window (trees, garden furniture): they lie almost completely
    inside a window and do not reach below it; small things on a window sill (pots, vases): they
    are in the window recess, behind the curtain. `windows`: every window detection of the photo.
    """
    width, height = size
    image_area = float(width * height)
    factor = min(1.0, 640 / max(width, height))        # overlap tests on a small raster
    shape = (max(1, round(height * factor)), max(1, round(width * factor)))

    def raster(polygon):
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(polygon) * factor).astype(np.int32)], 1)
        return mask

    window_masks = [(raster(w["polygon"]), w["bbox"]) for w in windows]
    candidates = []
    for item in _items(result_data, size):
        if not FRONT_CLASS.search(item["class"]) or item["confidence"] < min_confidence:
            continue
        if not min_area * image_area <= item["area"] <= max_area * image_area:
            continue
        mask = raster(item["polygon"])
        pixels = max(int(mask.sum()), 1)
        bottom = item["bbox"][3]
        outside = any(
            (mask & window_mask).sum() >= 0.8 * pixels and bottom <= y1 + 0.03 * (y1 - y0)
            for window_mask, (x0, y0, x1, y1) in window_masks
        )
        if not outside:
            candidates.append((item, mask))

    def stands_on_furniture(item):
        """Does the object stand on a bigger object in front (a vase on a table)?"""
        x0, y0, x1, y1 = item["bbox"]
        rows = slice(int((y1 - 0.15 * (y1 - y0)) * factor), int((y1 + 0.02 * height) * factor) + 1)
        cols = slice(int(x0 * factor), int(x1 * factor) + 1)
        return any(other["area"] >= 3 * item["area"] and mask[rows, cols].any()
                   for other, mask in candidates if other is not item)

    def on_window_sill(item):
        """Small things standing on a window sill are in the window recess: behind the curtain."""
        if re.search(r"\b(lamp|person|people)", item["class"]):
            return False
        x0, y0, x1, y1 = item["bbox"]
        for win in windows:
            wx0, wy0, wx1, wy1 = win["bbox"]
            wh = wy1 - wy0
            if (item["area"] < 0.08 * (wx1 - wx0) * wh and wx0 <= (x0 + x1) / 2 <= wx1
                    and wy0 + 0.3 * wh <= y1 <= wy1 + 0.08 * wh):
                return not stands_on_furniture(item)
        return False

    return [item for item, _ in candidates if not on_window_sill(item)]


def front_mask(objects, size, feather=1.0):
    """Soft mask (0..255, photo size) of the objects in front of the curtain."""
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    for item in objects:
        points = np.round(np.asarray(item["polygon"]) * 16).astype(np.int32)   # 1/16 px precision
        cv2.fillPoly(mask, [points], 255, lineType=cv2.LINE_AA, shift=4)
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
    return mask


# ------------------------------------------------------------
# Accurate window corners
# ------------------------------------------------------------

def _clean_mask(polygon, offset, shape, smooth, cover=(), box=None):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.int32(np.round(np.asarray(polygon) - offset))], 255)
    if cover and box is not None:
        # objects in front of the window (plant on the sill, sofa) cut notches into its mask:
        # their part inside the window's box belongs to the window
        front = np.zeros(shape, np.uint8)
        for item in cover:
            cv2.fillPoly(front, [np.int32(np.round(np.asarray(item) - offset))], 255)
        x0, y0, x1, y1 = (int(round(v)) for v in (box[0] - offset[0], box[1] - offset[1],
                                                   box[2] - offset[0], box[3] - offset[1]))
        inside = np.zeros(shape, np.uint8)
        inside[max(y0, 0):max(y1 + 1, 0), max(x0, 0):max(x1 + 1, 0)] = 255
        mask |= front & inside
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smooth, smooth))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)      # fill notches
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)       # cut thin spikes / bulges
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 2:                                               # keep the biggest piece only
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == biggest, 255, 0).astype(np.uint8)
    return mask


def _rough_quad(contour):
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for eps in np.arange(0.01, 0.12, 0.005):
        approx = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(approx) == 4:
            if cv2.contourArea(approx) > 0.9 * cv2.contourArea(hull):
                return order_corners(approx.reshape(4, 2))
            break
        if len(approx) < 4:
            break
    return order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))


def _fit_side(points, quad, side):
    """
    Straight line along one side of the window from the mask outline: the outline is split in
    8 pieces along the side, the median position of each piece is taken (a bulge, e.g. a plant
    in front of the window, only moves one or two pieces) and the slope is the median of the
    slopes between all pieces (Theil-Sen). Returns (point, direction, raggedness) or None.
    """
    a, b = quad[side], quad[(side + 1) % 4]
    length = np.linalg.norm(b - a)
    if length < 4:
        return None
    direction = (b - a) / length
    normal = np.array([direction[1], -direction[0]])            # points out of the window

    # outline points belonging to this side (nearest side, away from the corners)
    t = (points - a) @ direction
    s = (points - a) @ normal
    distances = []
    for k in range(4):
        p, q = quad[k], quad[(k + 1) % 4]
        d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        n = np.array([d[1], -d[0]])
        distances.append(np.abs((points - p) @ n))
    nearest = np.argmin(distances, axis=0)
    keep = (nearest == side) & (t > 0.1 * length) & (t < 0.9 * length)
    if keep.sum() < 16:
        return None
    t, s = t[keep], s[keep]

    edges = np.linspace(t.min(), t.max(), 9)
    centers, offsets = [], []
    for k in range(8):
        piece = (t >= edges[k]) & (t <= edges[k + 1])
        if piece.sum() >= 2:
            centers.append(np.median(t[piece]))
            offsets.append(np.median(s[piece]))
    if len(centers) < 4:
        return None
    centers, offsets = np.array(centers), np.array(offsets)
    i, j = np.triu_indices(len(centers), 1)
    slope = np.median((offsets[j] - offsets[i]) / np.maximum(centers[j] - centers[i], 1e-9))
    intercept = np.median(offsets - slope * centers)
    ragged = float(np.median(np.abs(s - (slope * t + intercept))))

    point = a + intercept * normal
    line_direction = direction + slope * normal
    return point, line_direction / np.linalg.norm(line_direction), ragged


def _limit_angle(line, vertical, max_degrees):
    """Keep a side close to vertical (left / right) or horizontal (top / bottom)."""
    point, direction, ragged = line
    axis = np.array([0.0, 1.0]) if vertical else np.array([1.0, 0.0])
    if direction @ axis < 0:
        direction = -direction
    angle = np.degrees(np.arccos(np.clip(direction @ axis, -1, 1)))
    if angle <= max_degrees:
        return point, direction, ragged
    sign = np.sign(axis[0] * direction[1] - axis[1] * direction[0]) or 1.0
    rad = np.radians(max_degrees) * sign
    rotated = np.array([axis[0] * np.cos(rad) - axis[1] * np.sin(rad), axis[0] * np.sin(rad) + axis[1] * np.cos(rad)])
    return point, rotated, ragged


def _snap_to_edge(line, gradient, search):
    """Move both ends of a side line a few pixels to the strongest image edge (the window frame)."""
    point, direction, length = line
    grad_x, grad_y = gradient
    height, width = grad_x.shape
    normal = np.array([direction[1], -direction[0]])
    a = point - 0.5 * length * direction
    b = point + 0.5 * length * direction
    t = np.linspace(0.1, 0.9, 60)[:, None]

    def score(pa, pb):
        p = pa * (1 - t) + pb * t
        xs = np.clip(np.round(p[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.round(p[:, 1]).astype(int), 0, height - 1)
        return np.median(np.abs(grad_x[ys, xs] * normal[0] + grad_y[ys, xs] * normal[1]))

    base = score(a, b)
    offsets = sorted(range(-search, search + 1), key=abs)
    best, best_a, best_b = base, a, b
    for off_a in offsets:
        for off_b in offsets:
            value = score(a + off_a * normal, b + off_b * normal)
            if value > best * 1.02:
                best, best_a, best_b = value, a + off_a * normal, b + off_b * normal
    if best < 1.15 * base or best < 8:      # no clear frame edge: keep the fitted line
        return point, direction
    d = best_b - best_a
    return (best_a + best_b) / 2, d / np.linalg.norm(d)


def fit_window_quad(polygon, gray, cover=()):
    """
    Accurate corners (TL, TR, BR, BL) of a window from its rough segmentation polygon.
    cover: polygons of objects in front of the window (they hide part of it).
    Falls back to simpler shapes when the window does not look like a 4-sided shape (arches).
    """
    pts = np.asarray(polygon, np.float64)
    height, width = gray.shape
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    w, h = x1 - x0, y1 - y0
    if len(pts) < 4 or w < 8 or h < 8:
        return box

    pad = int(0.1 * max(w, h)) + 6
    cx0, cy0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
    cx1, cy1 = min(width, int(x1) + pad + 1), min(height, int(y1) + pad + 1)
    offset = np.array([cx0, cy0], np.float64)
    smooth = max(3, int(0.06 * min(w, h)) | 1)
    mask = _clean_mask(pts, offset, (cy1 - cy0, cx1 - cx0), smooth, cover, (x0, y0, x1, y1))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return box
    contour = max(contours, key=cv2.contourArea)
    outline = contour.reshape(-1, 2).astype(np.float64)
    rough = _rough_quad(contour)

    lines = [_fit_side(outline, rough, side) for side in range(4)]    # top, right, bottom, left
    if any(line is None for line in lines):
        quad = rough
    else:
        # sides of a window in a photo: left / right nearly vertical, top / bottom at most
        # as steep as a wall seen from the side
        lines = [_limit_angle(line, vertical=(side % 2 == 1), max_degrees=10 if side % 2 else 35)
                 for side, line in enumerate(lines)]
        # a much more ragged side (mask spilled along it) takes the direction of the opposite side
        for bad, good in ((0, 2), (2, 0), (1, 3), (3, 1)):
            if lines[bad][2] > 2 * lines[good][2] + 1.5:
                lines[bad] = (lines[bad][0], lines[good][1], lines[bad][2])

        # snap every side to the window frame edge in the photo
        crop = gray[cy0:cy1, cx0:cx1].astype(np.float32)
        gradient = (cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3))
        snapped = []
        for side, (point, direction, _) in enumerate(lines):
            start, end = rough[side], rough[(side + 1) % 4]
            middle = (start + end) / 2
            middle = point + ((middle - point) @ direction) * direction    # side middle, on the line
            across = h if side % 2 == 0 else w
            search = max(2, int(0.03 * across))
            snapped.append(_snap_to_edge((middle, direction, np.linalg.norm(end - start)), gradient, search))

        corners = []
        for k in range(4):                    # corner k = side k-1 (before) x side k (after)
            p = intersect(snapped[k - 1][0], snapped[k - 1][1], snapped[k][0], snapped[k][1])
            if p is None:
                corners = None
                break
            corners.append(p)
        quad = order_corners(np.array(corners)) if corners is not None else rough

    mask_area = float(np.count_nonzero(mask))
    area = cv2.contourArea(np.float32(quad))
    if not is_convex(quad) or not 0.7 * mask_area < area < 1.4 * mask_area:
        quad = rough
        area = cv2.contourArea(np.float32(quad))
        if not is_convex(quad) or not 0.7 * mask_area < area < 1.4 * mask_area:
            return box
    return np.clip(quad + offset, [0, 0], [width - 1, height - 1])


# ------------------------------------------------------------
# Curtain area (homographies)
# ------------------------------------------------------------

def homography(src, dst):
    """3x3 matrix mapping 4 points src -> dst (row-major, H[2,2] = 1)."""
    rows, rhs = [], []
    for (u, v), (x, y) in zip(src, dst):
        rows.append([u, v, 1, 0, 0, 0, -u * x, -v * x])
        rows.append([0, 0, 0, u, v, 1, -u * y, -v * y])
        rhs.extend([x, y])
    h = np.linalg.solve(np.array(rows, np.float64), np.array(rhs, np.float64))
    return np.append(h, 1.0).reshape(3, 3)


UNIT_SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


def apply_h(matrix, point):
    x, y, w = matrix @ np.array([point[0], point[1], 1.0])
    return np.array([x / w, y / w])


def auto_area(window_h, side, top, bottom, shift_x, shift_y):
    """Curtain area around a detected window: unit square -> photo (extensions in window units)."""
    u0, u1 = -side + shift_x, 1 + side + shift_x
    v0, v1 = -top + shift_y, 1 + bottom + shift_y
    scale = np.array([[u1 - u0, 0, u0], [0, v1 - v0, v0], [0, 0, 1]], np.float64)
    return window_h @ scale


def rod_area(window_h, left, right, bottom):
    """
    Curtain hanging from a rod marked by the user (left / right end, photo pixels) down to the
    window bottom (+ `bottom` window heights). The sides follow the window's vertical lines,
    the hem follows the window's bottom edge, so the curtain keeps the window's perspective.
    """
    inverse = np.linalg.inv(window_h)
    ua, va = apply_h(inverse, left)
    ub, vb = apply_h(inverse, right)
    hem = max(1 + bottom, max(va, vb) + 0.2)
    inner = homography(UNIT_SQUARE, [(ua, va), (ub, vb), (ub, hem), (ua, hem)])
    return window_h @ inner


def free_rod_area(left, right, length_factor):
    """Curtain hanging straight down from a marked rod when no window was found."""
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    drop = np.array([0.0, max(20.0, np.linalg.norm(right - left) * length_factor)])
    return homography(UNIT_SQUARE, [left, right, right + drop, left + drop])


def nearest_window(windows, left, right):
    """The window the marked rod belongs to: the one closest to the middle of the rod."""
    middle = (np.asarray(left) + np.asarray(right)) / 2
    best, best_distance = None, np.inf
    for win in windows:
        x0, y0, x1, y1 = win["bbox"]
        dx = max(x0 - middle[0], 0, middle[0] - x1)
        dy = max(y0 - middle[1], 0, middle[1] - y1)
        distance = np.hypot(dx, dy)
        if distance < best_distance:
            best, best_distance = win, distance
    return best
