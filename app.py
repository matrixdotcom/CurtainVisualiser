"""
Curtain Visualiser

Upload a room photo -> Roboflow finds the windows -> choose a curtain 3D model
-> Apply Curtain: the 3D curtain model is rendered over the window in the browser
(three.js), in the perspective of the window.

Curtain models: put .glb / .gltf files into the folder set by GLB_FOLDER in .env
(default 3d_models/, sub folders allowed). The curtain picker shows every model as a
live 3D view (picker.js); no thumbnail images are used.
"""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import numpy as np
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ============================================================
# 1. Configuration
# ============================================================

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")


def resolve_folder(value, default):
    """Relative folders in .env are relative to this app, not to the current shell folder."""
    path = Path(value or default).expanduser()
    return (path if path.is_absolute() else APP_DIR / path).resolve()

API_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()
WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "trial-dataset")
WORKFLOW_ID = os.getenv("ROBOFLOW_WORKFLOW", "general-segmentation-api")
WINDOW_CLASSES = os.getenv("ROBOFLOW_CLASSES", "room windows")
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.25"))

GLB_FOLDER = resolve_folder(os.getenv("GLB_FOLDER"), "3d_models")
OUTPUT_FOLDER = APP_DIR / "outputs"
WORK_FOLDER = OUTPUT_FOLDER / "work"          # room photos as shown in the 3D view
EXAMPLE_FOLDER = APP_DIR / "indian_windows"

for folder in (GLB_FOLDER, WORK_FOLDER):
    folder.mkdir(parents=True, exist_ok=True)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODEL_EXTENSIONS = {".glb", ".gltf"}
MAX_IMAGE_SIDE = 2560

PAIR = "Pair (left + right)"
SINGLE = "Single panel"

_client = None


def get_client():
    global _client
    if not API_KEY:
        raise gr.Error("ROBOFLOW_API_KEY is missing. Add it to the .env file next to app.py.")
    if _client is None:
        _client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", 
                                      api_key=API_KEY)
    return _client


def file_url(path):
    """URL of a local file served by this Gradio app (relative, works behind share links too)."""
    path = Path(path)
    version = int(path.stat().st_mtime) if path.exists() else 0
    return "gradio_api/file=" + quote(path.as_posix(), safe="/:") + f"?v={version}"


# ============================================================
# 2. Curtain models (3D picker)
# ============================================================

def model_label(path):
    return Path(path).stem.replace("_", " ").replace("-", " ").strip()


def scan_models():
    """Every .glb / .gltf under GLB_FOLDER (sub folders included), sorted by name."""
    files = sorted(
        (p for p in GLB_FOLDER.rglob("*") if p.is_file() and p.suffix.lower() in MODEL_EXTENSIONS),
        key=lambda p: model_label(p).lower(),
    )
    return [{
        "id": p.relative_to(GLB_FOLDER).as_posix(),   # what the browser sends back when chosen
        "label": model_label(p),
        "url": file_url(p),
    } for p in files]


def model_path(model_id):
    """Model file for an id from the picker (only files inside GLB_FOLDER are accepted)."""
    if not model_id:
        return None
    path = (GLB_FOLDER / model_id).resolve()
    if GLB_FOLDER not in path.parents or path.suffix.lower() not in MODEL_EXTENSIONS or not path.is_file():
        return None
    return path


def picker_value(models, selected):
    ids = [m["id"] for m in models]
    if selected not in ids:
        selected = ids[0] if ids else None
    return json.dumps({"models": models, "selected": selected})


def picked_id(value):
    try:
        return json.loads(value or "{}").get("selected")
    except (TypeError, ValueError):
        return None


def selection_text(model_id):
    path = model_path(model_id)
    if path is None:
        return "**Selected curtain:** none"
    return f"**Selected curtain:** {model_label(path)}"


print(f"Curtain models folder: {GLB_FOLDER}")
STARTUP_MODELS = scan_models()
print(f"Curtain models found: {len(STARTUP_MODELS)}")
FIRST_MODEL = STARTUP_MODELS[0]["id"] if STARTUP_MODELS else None


# ============================================================
# 3. Room photo + window detection
# ============================================================

detection_cache = {}


def load_room_photo(image_path):
    """Photo upright (EXIF), RGB, at most MAX_IMAGE_SIDE px; saved once for the 3D view."""
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    if max(image.size) > MAX_IMAGE_SIDE:
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    key = hashlib.md5(image.tobytes()).hexdigest()[:16]
    work_path = WORK_FOLDER / f"room_{key}.jpg"
    if not work_path.exists():
        image.save(work_path, quality=95)
    return image, key, work_path


def prediction_list(data):
    """Handles the common Roboflow workflow response shapes."""
    if isinstance(data, list):
        if len(data) == 1 and isinstance(data[0], dict) and "predictions" in data[0]:
            return prediction_list(data[0])
        return data
    if isinstance(data, dict) and isinstance(data.get("predictions"), list):
        return data["predictions"]
    return []


def polygon_area(points):
    pts = np.asarray(points, np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_convex(quad):
    pts = np.asarray(quad, np.float64)
    signs = []
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        (x1, y1), (x2, y2) = b - a, c - b
        signs.append(x1 * y2 - y1 * x2)
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def window_quad(polygon, bbox):
    """4 corners (TL, TR, BR, BL) of the window in the photo; the box when they look wrong (e.g. arches)."""
    x0, y0, x1, y1 = bbox
    box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    pts = np.asarray(polygon, np.float64)
    if len(pts) < 4:
        return box

    s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
    quad = np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]])
    width, height = x1 - x0, y1 - y0
    sides_ok = (
        np.linalg.norm(quad[1] - quad[0]) > 0.5 * width and np.linalg.norm(quad[2] - quad[3]) > 0.5 * width
        and np.linalg.norm(quad[3] - quad[0]) > 0.5 * height and np.linalg.norm(quad[2] - quad[1]) > 0.5 * height
    )
    area_ok = polygon_area(quad) > 0.85 * polygon_area(pts)
    return quad.round(2).tolist() if (is_convex(quad) and sides_ok and area_ok) else box


def parse_windows(result_data, size):
    width, height = size
    predictions_data = result_data.get("predictions", {})
    info = predictions_data.get("image", {}) if isinstance(predictions_data, dict) else {}
    scale_x = width / float(info.get("width") or width)
    scale_y = height / float(info.get("height") or height)

    windows = []
    for prediction in prediction_list(predictions_data):
        if "window" not in str(prediction.get("class", "")).lower():
            continue
        confidence = float(prediction.get("confidence", 0))
        if confidence < MIN_CONFIDENCE:
            continue

        polygon = [(float(p["x"]) * scale_x, float(p["y"]) * scale_y) for p in prediction.get("points") or []]
        if len(polygon) < 3 and all(k in prediction for k in ("x", "y", "width", "height")):
            cx, cy = float(prediction["x"]) * scale_x, float(prediction["y"]) * scale_y
            w, h = float(prediction["width"]) * scale_x, float(prediction["height"]) * scale_y
            polygon = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
                       (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
        if len(polygon) < 3:
            continue

        polygon = [(min(max(x, 0), width - 1), min(max(y, 0), height - 1)) for x, y in polygon]
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        area = polygon_area(polygon)
        if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 8 or area < 0.0005 * width * height:
            continue
        windows.append({"confidence": confidence, "polygon": polygon, "bbox": bbox, "area": area})

    # drop a window that lies mostly inside a bigger one (duplicate detection)
    windows.sort(key=lambda w: -w["area"])
    kept = []
    for win in windows:
        x0, y0, x1, y1 = win["bbox"]
        duplicate = False
        for other in kept:
            ox0, oy0, ox1, oy1 = other["bbox"]
            overlap = max(0, min(x1, ox1) - max(x0, ox0)) * max(0, min(y1, oy1) - max(y0, oy0))
            if overlap > 0.8 * (x1 - x0) * (y1 - y0):
                duplicate = True
                break
        if not duplicate:
            kept.append(win)

    kept.sort(key=lambda w: w["bbox"][0])        # number the windows left to right
    for number, win in enumerate(kept, 1):
        win["id"] = number
        win["quad"] = window_quad(win["polygon"], win["bbox"])
        win["polygon"] = [[round(x, 2), round(y, 2)] for x, y in win["polygon"]]
        win["bbox"] = [round(v, 2) for v in win["bbox"]]
    return kept


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                  # Pillow < 10.1
        return ImageFont.load_default()


def draw_detections(image, windows):
    """Annotated photo (numbered windows) and the binary window mask."""
    annotated = image.copy()
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask = Image.new("L", image.size, 0)
    draw_overlay = ImageDraw.Draw(overlay)
    draw_mask = ImageDraw.Draw(mask)
    line = max(2, int(0.004 * max(image.size)))
    font = get_font(max(14, int(0.03 * min(image.size))))

    for win in windows:
        polygon = [tuple(p) for p in win["polygon"]]
        draw_mask.polygon(polygon, fill=255)
        draw_overlay.polygon(polygon, fill=(37, 99, 235, 70))
        draw_overlay.line(polygon + [polygon[0]], fill=(37, 99, 235, 255), width=line)
        quad = [tuple(p) for p in win["quad"]]
        draw_overlay.line(quad + [quad[0]], fill=(250, 204, 21, 255), width=max(1, line // 2))

        text = f" {win['id']}  {win['confidence']:.0%} "
        x0, y0 = win["bbox"][0], win["bbox"][1]
        box = draw_overlay.textbbox((0, 0), text, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        ty = y0 - th - 10 if y0 - th - 10 > 0 else y0 + 4
        draw_overlay.rectangle([x0, ty, x0 + tw + 6, ty + th + 8], fill=(37, 99, 235, 235))
        draw_overlay.text((x0 + 3, ty + 2), text, fill=(255, 255, 255, 255), font=font)

    annotated = Image.alpha_composite(annotated.convert("RGBA"), overlay).convert("RGB")
    return annotated, mask


def room_light(image, windows, mask):
    """
    Light on the wall around the windows (where the curtain hangs): its colour tints the
    curtain and its brightness sets the light strength, so the curtain is lit like the wall.
    """
    factor = 400 / max(image.size)
    size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
    pixels = np.asarray(image.resize(size), np.float32)
    window = np.asarray(mask.resize(size), np.uint8) > 0

    near = np.zeros_like(window)
    for win in windows:                               # wall next to / above / below each window
        x0, y0, x1, y1 = (v * factor for v in win["bbox"])
        bw, bh = x1 - x0, y1 - y0
        near[max(0, int(y0 - 0.3 * bh)):int(y1 + 0.3 * bh), max(0, int(x0 - 0.6 * bw)):int(x1 + 0.6 * bw)] = True
    for area in (near & ~window, ~window, np.ones_like(window)):
        if area.sum() > 100:
            wall = pixels[area]
            break

    luminance = wall @ np.float32([0.299, 0.587, 0.114])
    wall = wall[luminance >= np.percentile(luminance, 40)]   # the wall itself, not dark furniture / frames
    reference = float(np.percentile(luminance, 60))
    mean = wall.mean(0)

    tint = np.clip(1 + 0.35 * (mean / max(mean.mean(), 1) - 1), 0.85, 1.15)
    # a light wall (sRGB ~215) at `reference` -> linear light on it; the default lights in the
    # viewer give ~0.55 on a surface facing the camera; a little extra for the window light
    wall_light = (min(reference, 255) / 215) ** 2.2
    brightness = float(np.clip(wall_light / 0.55 * 1.25, 0.35, 1.3))
    return [round(float(v), 3) for v in tint], round(brightness, 3)


def detect(image_path):
    """Detect the windows in the photo (Roboflow is called once per photo, then cached)."""
    image, key, work_path = load_room_photo(image_path)
    if key not in detection_cache:
        result = get_client().run_workflow(
            workspace_name=WORKSPACE,
            workflow_id=WORKFLOW_ID,
            images={"image": image},
            parameters={"classes": WINDOW_CLASSES},
            use_cache=True,
        )
        result_data = result[0] if isinstance(result, list) and result else result
        if not isinstance(result_data, dict):
            raise gr.Error("Unexpected response from the Roboflow workflow.")

        windows = parse_windows(result_data, image.size)
        annotated, mask = draw_detections(image, windows)
        tint, brightness = room_light(image, windows, mask)
        detection_cache[key] = {
            "key": key,
            "work_path": str(work_path),
            "size": list(image.size),
            "windows": windows,
            "tint": tint,
            "brightness": brightness,
            "annotated": annotated,
            "mask": mask,
        }
    return detection_cache[key]


def window_choices(windows):
    choices = [(f"Window {w['id']}  ({w['confidence']:.0%})", str(w["id"])) for w in windows]
    if len(windows) > 1:
        choices.insert(0, ("All windows", "all"))
    return choices


def on_photo(image_path):
    """New photo -> detect windows, reset the 3D view."""
    if not image_path:
        return (None, None, gr.update(choices=[], value=None), None, None, "",
                "Upload a room photo to start.")
    try:
        det = detect(image_path)
    except gr.Error:
        raise
    except Exception as error:
        raise gr.Error(f"Window detection failed: {error}")

    windows = det["windows"]
    choices = window_choices(windows)
    state = {k: det[k] for k in ("key", "work_path", "size", "windows", "tint", "brightness")}
    if not windows:
        status = "No window found in this photo. Try another photo (a clear, front-facing view works best)."
    else:
        status = (f"{len(windows)} window(s) found. Choose a curtain 3D model, "
                  "then click Apply Curtain.")
    return (det["annotated"], det["mask"], gr.update(choices=choices, value=choices[0][1] if choices else None),
            state, None, "", status)


# ============================================================
# 4. Curtain placement (config for the 3D view)
# ============================================================

def unit_square_to_quad(quad):
    """Homography H (row-major 3x3) mapping the unit square (u right, v down) onto the window corners."""
    rows, rhs = [], []
    for (u, v), (x, y) in zip([(0, 0), (1, 0), (1, 1), (0, 1)], quad):
        rows.append([u, v, 1, 0, 0, 0, -u * x, -v * x])
        rows.append([0, 0, 0, u, v, 1, -u * y, -v * y])
        rhs.extend([x, y])
    h = np.linalg.solve(np.array(rows, np.float64), np.array(rhs, np.float64))
    return np.append(h, 1.0)


def curtain_panels(style, opening, side, top, bottom, shift_x, shift_y):
    """Curtain area in window units (0..1 = the window), per panel."""
    u0, u1 = -side / 100 + shift_x / 100, 1 + side / 100 + shift_x / 100
    v0, v1 = -top / 100 + shift_y / 100, 1 + bottom / 100 + shift_y / 100
    if style == PAIR:
        half = (u1 - u0) / 2
        panel = half * (1 - opening / 100)
        return [
            {"u0": u0, "u1": u0 + panel, "v0": v0, "v1": v1, "mirror": False, "depth_width": half},
            {"u0": u1 - panel, "u1": u1, "v0": v0, "v1": v1, "mirror": True, "depth_width": half},
        ]
    return [{"u0": u0, "u1": u1, "v0": v0, "v1": v1, "mirror": False, "depth_width": u1 - u0}]


def build_view(state, model_file, window_id, style, opening, side, top, bottom,
               shift_x, shift_y, perspective, opacity, brightness, shadow, rod):
    if not state:
        raise gr.Error("Upload a room photo first.")
    if not state["windows"]:
        raise gr.Error("No window was found in this photo, so the curtain cannot be placed.")
    if model_file is None or not Path(model_file).is_file():
        raise gr.Error("Choose a curtain 3D model first.")

    windows = state["windows"]
    if window_id not in (None, "", "all"):
        windows = [w for w in windows if str(w["id"]) == str(window_id)] or windows[:1]

    view_windows = []
    for win in windows:
        x0, y0, x1, y1 = win["bbox"]
        quad = win["quad"] if perspective else [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        view_windows.append({"id": win["id"], "H": [round(v, 10) for v in unit_square_to_quad(quad)]})

    label = model_label(model_file)
    where = "all windows" if len(view_windows) > 1 else f"window {view_windows[0]['id']}"
    config = {
        "image_url": file_url(state["work_path"]),
        "model_url": file_url(model_file),
        "model_name": label,
        "windows": view_windows,
        "panels": curtain_panels(style, opening, side, top, bottom, shift_x, shift_y),
        "rod": bool(rod),
        "opacity": float(opacity),
        "brightness": round(float(brightness) * state.get("brightness", 1.0), 3),
        "tint": state.get("tint", [1, 1, 1]),
        "shadow": float(shadow),
        "message": f"3D model {label} on {where}. Fine-tune it with the options; Download saves the picture.",
    }
    return json.dumps(config)


def apply_curtain(image_path, state, picker, *settings):
    """Apply Curtain button: place the chosen 3D curtain model on the detected window."""
    model_file = model_path(picked_id(picker))
    if image_path and not state:             # detection of this photo still running / failed
        det = detect(image_path)
        state = {k: det[k] for k in ("key", "work_path", "size", "windows", "tint", "brightness")}
    view = build_view(state, model_file, *settings)
    return view, str(model_file), f"Applied 3D model {model_label(model_file)}."


def adjust(state, applied_model, *settings):
    """Options changed: update the curtain that is already applied (if any)."""
    if not state or not applied_model or not state.get("windows"):
        return gr.skip()
    try:
        return build_view(state, Path(applied_model), *settings)
    except gr.Error:
        return gr.skip()


# ============================================================
# 5. Picker callbacks
# ============================================================

def on_pick(picker):
    """A 3D card was clicked."""
    return selection_text(picked_id(picker)) + " - click **Apply Curtain** to place it on the window."


def refresh_models(picker):
    models = scan_models()
    value = picker_value(models, picked_id(picker))
    message = f"{len(models)} curtain 3D model(s) in {GLB_FOLDER}"
    if not models:
        message = f"No .glb / .gltf files in {GLB_FOLDER}. Add curtain models there and click Refresh."
    return value, selection_text(picked_id(value)), message


# ============================================================
# 6. Components rendered with three.js (gr.HTML + js_on_load)
# ============================================================

PICKER_TEMPLATE = """
<div class="cp-picker">
  <div class="cp-head">
    <span class="cp-title">Curtains (3D models)</span>
    <span class="cp-hint">Hover to turn, drag to rotate, click to choose</span>
  </div>
  <div class="cp-grid"></div>
  <div class="cp-empty">No curtain 3D models (.glb / .gltf) found. Add them to the 3d_models folder and click Refresh.</div>
</div>
"""

PICKER_CSS = """
.cp-picker { display: flex; flex-direction: column; gap: 8px; }
.cp-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.cp-title { font-weight: 600; color: var(--body-text-color); }
.cp-hint { font-size: var(--text-sm, 13px); color: var(--body-text-color-subdued, #6b7280); }
.cp-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); gap: 10px;
  max-height: 520px; overflow-y: auto; padding: 2px;
}
.cp-card {
  position: relative; display: flex; flex-direction: column; border-radius: var(--radius-lg, 8px);
  border: 1px solid var(--block-border-color, #e5e7eb); cursor: grab; overflow: hidden;
  background: radial-gradient(circle at 50% 38%, #ffffff 0%, #eef0f3 75%);
  touch-action: none; user-select: none; outline: none;
}
.cp-card:hover { border-color: var(--color-accent, #f97316); }
.cp-card:focus-visible { box-shadow: 0 0 0 2px var(--color-accent, #f97316); }
.cp-card.cp-selected { border: 2px solid var(--color-accent, #f97316); box-shadow: 0 0 0 2px rgba(249, 115, 22, .18); }
.cp-canvas { display: block; width: 100%; aspect-ratio: 4 / 5; }
.cp-state {
  position: absolute; left: 0; right: 0; top: 40%; text-align: center; padding: 0 6px;
  font-size: 12px; color: #6b7280; pointer-events: none;
}
.cp-failed .cp-state { color: #dc2626; }
.cp-label {
  padding: 6px 8px; font-size: 13px; text-align: center; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; color: #111827; background: rgba(255, 255, 255, .85);
  border-top: 1px solid var(--block-border-color, #e5e7eb);
}
.cp-badge {
  position: absolute; top: 6px; right: 6px; display: none; padding: 2px 8px; border-radius: 999px;
  font-size: 11px; font-weight: 600; color: #fff; background: var(--color-accent, #f97316);
}
.cp-selected .cp-badge { display: block; }
.cp-empty { display: none; padding: 18px; text-align: center; color: var(--body-text-color-subdued, #6b7280); }
"""

VIEWER_TEMPLATE = """
<div class="cv-viewer">
  <div class="cv-toolbar">
    <span class="cv-title">Result - Curtain Applied</span>
    <span class="cv-actions">
      <button class="cv-btn cv-compare" title="Hold to see the original photo" disabled>Hold to compare</button>
      <button class="cv-btn cv-download" disabled>Download image</button>
    </span>
  </div>
  <div class="cv-stage">
    <canvas class="cv-canvas"></canvas>
    <div class="cv-empty">Upload a room photo, choose a curtain and click <b>&nbsp;Apply Curtain</b>.</div>
    <div class="cv-busy"><span class="cv-spinner"></span></div>
  </div>
  <div class="cv-status"></div>
</div>
"""

VIEWER_CSS = """
.cv-viewer { display: flex; flex-direction: column; gap: 8px; }
.cv-toolbar { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.cv-title { font-weight: 600; color: var(--body-text-color); }
.cv-actions { display: flex; gap: 8px; }
.cv-btn {
  padding: 6px 14px; border-radius: var(--button-small-radius, 6px); cursor: pointer;
  border: 1px solid var(--button-secondary-border-color, #d1d5db);
  background: var(--button-secondary-background-fill, #f3f4f6);
  color: var(--button-secondary-text-color, #111827); font-size: var(--text-sm, 14px);
  user-select: none; touch-action: none;
}
.cv-btn:hover:not(:disabled) { background: var(--button-secondary-background-fill-hover, #e5e7eb); }
.cv-btn:disabled { opacity: .5; cursor: default; }
.cv-stage {
  position: relative; min-height: 420px; border-radius: var(--radius-lg, 8px); overflow: hidden;
  border: 1px solid var(--block-border-color, #e5e7eb);
  background: var(--background-fill-secondary, #f9fafb);
  display: flex; align-items: center; justify-content: center;
}
.cv-canvas { display: none; width: 100%; height: auto; max-height: 74vh; object-fit: contain; }
.cv-empty {
  display: flex; align-items: center; justify-content: center; text-align: center;
  padding: 24px; color: var(--body-text-color-subdued, #6b7280);
}
.cv-busy {
  position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
  background: rgba(255, 255, 255, .35);
}
.cv-spinner {
  width: 34px; height: 34px; border-radius: 50%;
  border: 3px solid rgba(37, 99, 235, .25); border-top-color: #2563eb;
  animation: cv-spin .8s linear infinite;
}
@keyframes cv-spin { to { transform: rotate(360deg); } }
.cv-status { min-height: 1.2em; font-size: var(--text-sm, 14px); color: var(--body-text-color-subdued, #6b7280); }
.cv-status.cv-error { color: #dc2626; }
"""

PICKER_JS = (APP_DIR / "picker.js").read_text(encoding="utf-8")
VIEWER_JS = (APP_DIR / "viewer.js").read_text(encoding="utf-8")

APP_CSS = """
.gradio-container { max-width: 1500px !important; }
#selected-curtain p { margin: 0; }
""" + PICKER_CSS + VIEWER_CSS


# ============================================================
# 7. Gradio UI
# ============================================================

example_images = sorted(
    str(p) for p in EXAMPLE_FOLDER.glob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
) if EXAMPLE_FOLDER.is_dir() else []

with gr.Blocks(title="Curtain Visualiser") as demo:
    gr.Markdown("## Window Detection & Curtain Visualiser\n"
                "Upload a room photo, choose a curtain 3D model below, then click **Apply Curtain**.")

    detection_state = gr.State(None)       # windows of the current photo
    applied_model = gr.State(None)         # model shown in the result

    with gr.Row():
        with gr.Column(scale=5):
            input_image = gr.Image(type="filepath", label="Room Image", sources=["upload", "clipboard"], height=300)

            curtain_picker = gr.HTML(
                value=picker_value(STARTUP_MODELS, FIRST_MODEL),
                html_template=PICKER_TEMPLATE,
                js_on_load=PICKER_JS,
                padding=False,
            )
            with gr.Row(equal_height=True):
                selected_text = gr.Markdown(selection_text(FIRST_MODEL), elem_id="selected-curtain")
                refresh_button = gr.Button("Refresh curtains", size="sm", scale=0, min_width=140)

            with gr.Row():
                window_choice = gr.Dropdown(label="Window", choices=[], value=None, interactive=True)
                style_choice = gr.Radio([SINGLE, PAIR], value=SINGLE, label="Curtain style")
            with gr.Row(equal_height=True):
                opening_slider = gr.Slider(0, 80, value=0, step=5, label="Opening (pair only, % pushed to the sides)",
                                           scale=3)
                rod_check = gr.Checkbox(value=True, label="Show curtain rod", scale=1)

            with gr.Accordion("Placement and look", open=False):
                with gr.Row():
                    side_slider = gr.Slider(0, 60, value=15, step=1, label="Extra width each side (% of window)")
                    top_slider = gr.Slider(0, 60, value=10, step=1, label="Rod height above window (%)")
                with gr.Row():
                    bottom_slider = gr.Slider(-20, 200, value=15, step=1, label="Length below window (%)")
                    perspective_check = gr.Checkbox(value=True, label="Follow window perspective")
                with gr.Row():
                    shift_x_slider = gr.Slider(-50, 50, value=0, step=1, label="Move left / right (%)")
                    shift_y_slider = gr.Slider(-50, 50, value=0, step=1, label="Move up / down (%)")
                with gr.Row():
                    opacity_slider = gr.Slider(0.2, 1.0, value=1.0, step=0.05, label="Opacity")
                    brightness_slider = gr.Slider(0.4, 1.6, value=1.0, step=0.05, label="Brightness")
                    shadow_slider = gr.Slider(0, 1, value=0.5, step=0.05, label="Wall shadow")

            apply_button = gr.Button("Apply Curtain", variant="primary", size="lg")
            status_text = gr.Textbox(
                label="Status", interactive=False, lines=2,
                value=(f"{len(STARTUP_MODELS)} curtain 3D model(s) loaded. Upload a room photo to start."
                       if STARTUP_MODELS else
                       f"No .glb / .gltf files in {GLB_FOLDER}. Add curtain models there and click Refresh curtains."),
            )
            if example_images:
                gr.Examples(examples=example_images, inputs=input_image, label="Example rooms")

        with gr.Column(scale=7):
            viewer = gr.HTML(
                value="",
                html_template=VIEWER_TEMPLATE,
                js_on_load=VIEWER_JS,
                padding=False,
            )
            with gr.Row():
                annotated_image = gr.Image(label="Detected Windows", type="pil", interactive=False, height=280)
                mask_image = gr.Image(label="Window Mask", type="pil", interactive=False, height=280)

    settings = [window_choice, style_choice, opening_slider, side_slider, top_slider, bottom_slider,
                shift_x_slider, shift_y_slider, perspective_check, opacity_slider, brightness_slider,
                shadow_slider, rod_check]

    input_image.change(
        on_photo, inputs=input_image,
        outputs=[annotated_image, mask_image, window_choice, detection_state, applied_model, viewer, status_text],
    )

    curtain_picker.change(on_pick, inputs=curtain_picker, outputs=selected_text, show_progress="hidden")

    refresh_button.click(
        refresh_models, inputs=curtain_picker, outputs=[curtain_picker, selected_text, status_text],
    )

    apply_button.click(
        apply_curtain, inputs=[input_image, detection_state, curtain_picker] + settings,
        outputs=[viewer, applied_model, status_text],
    )

    for control in settings:
        control.change(
            adjust, inputs=[detection_state, applied_model] + settings, outputs=viewer,
            trigger_mode="always_last", show_progress="hidden",
        )


# ============================================================
# 8. Launch
# ============================================================

if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.getenv("SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7865")),
        share=os.getenv("GRADIO_SHARE", "").lower() in ("1", "true", "yes"),
        inbrowser=os.getenv("OPEN_BROWSER", "1") != "0",
        allowed_paths=[str(GLB_FOLDER), str(WORK_FOLDER)],
        css=APP_CSS,
    )
