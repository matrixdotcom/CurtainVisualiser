"""
Curtain Visualiser

Upload a room photo -> Roboflow finds the windows -> choose a curtain 3D model
-> Apply Curtain: the 3D curtain model is rendered over the window in the browser
(three.js), in the perspective of the window.

Photos taken from outside the building and photos that already have curtains are rejected
with a message. Glass panels of doors are not used as windows. Furniture, plants and people
in front of the window stay in front of the curtain.

Curtain models: put .glb / .gltf files into the folder set by GLB_FOLDER in .env
(default 3d_models/, sub folders allowed). The curtain picker shows every model as a
live 3D view (picker.js); no thumbnail images are used.
"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import numpy as np
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw, ImageFont, ImageOps

import window_geometry as wg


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
# one Roboflow call finds the windows, the curtains already in the photo, doors (glass panels
# in doors are not windows) and the furniture / plants / people the curtain goes behind
DEFAULT_CLASSES = ("room windows, curtains, door, sofa, bed, chair, table, furniture, potted plant, lamp, "
                   "person, laptop, cushion")
DETECT_CLASSES = [c.strip() for c in os.getenv("ROBOFLOW_CLASSES", DEFAULT_CLASSES).split(",") if c.strip()]
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.25"))
MIN_WINDOW_AREA = float(os.getenv("MIN_WINDOW_AREA", "0.006"))         # part of the photo
MIN_WINDOW_RELATIVE = float(os.getenv("MIN_WINDOW_RELATIVE", "0.15"))  # part of the biggest window
# photos of a building from outside are rejected (CLIP, 0..1; 1 = surely outside)
OUTDOOR_THRESHOLD = float(os.getenv("OUTDOOR_THRESHOLD", "0.65"))

GLB_FOLDER = resolve_folder(os.getenv("GLB_FOLDER"), "3d_models")
OUTPUT_FOLDER = APP_DIR / "outputs"
WORK_FOLDER = OUTPUT_FOLDER / "work"          # room photos as shown in the 3D view
FRONT_FOLDER = OUTPUT_FOLDER / "front"        # masks of the objects in front of the curtain
EXAMPLE_FOLDER = APP_DIR / "indian_windows"

for folder in (GLB_FOLDER, WORK_FOLDER, FRONT_FOLDER):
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


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                  # Pillow < 10.1
        return ImageFont.load_default()


def near_windows(item, windows):
    """Is a detected object where a curtain of one of the windows can hang?"""
    x0, y0, x1, y1 = item["bbox"]
    for win in windows:
        wx0, wy0, wx1, wy1 = win["bbox"]
        w, h = wx1 - wx0, wy1 - wy0
        if x1 > wx0 - 0.4 * w and x0 < wx1 + 0.4 * w and y1 > wy0 - 0.2 * h and y0 < wy1 + 0.8 * h:
            return True
    return False


def draw_detections(image, windows, ignored, curtains, front=()):
    """
    Annotated photo + binary mask of the windows used for curtains.
    Blue = window (number + corners in yellow), grey = ignored (too small / ventilation /
    glass in a door / part of a bigger window), orange = curtain already in the photo,
    green = furniture / plants in front of the curtain (only those near a window are drawn).
    """
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(overlay)
    draw_mask = ImageDraw.Draw(mask)
    line = max(2, int(0.004 * max(image.size)))
    font = get_font(max(14, int(0.03 * min(image.size))))
    small_font = get_font(max(11, int(0.02 * min(image.size))))

    def label(x, y, text, color, used_font):
        box = draw.textbbox((0, 0), text, font=used_font)
        tw, th = box[2] - box[0], box[3] - box[1]
        ty = y - th - 10 if y - th - 10 > 0 else y + 4
        draw.rectangle([x, ty, x + tw + 6, ty + th + 8], fill=color)
        draw.text((x + 3, ty + 2), text, fill=(255, 255, 255, 255), font=used_font)

    for item in front:
        if near_windows(item, windows):
            polygon = [tuple(p) for p in item["polygon"]]
            draw.line(polygon + [polygon[0]], fill=(34, 197, 94, 235), width=max(1, line // 2))

    for item in ignored:
        polygon = [tuple(p) for p in item["polygon"]]
        draw.line(polygon + [polygon[0]], fill=(156, 163, 175, 230), width=max(1, line // 2))

    for item in curtains:
        polygon = [tuple(p) for p in item["polygon"]]
        draw.polygon(polygon, fill=(249, 115, 22, 60))
        draw.line(polygon + [polygon[0]], fill=(249, 115, 22, 255), width=line)
        label(item["bbox"][0], item["bbox"][1], " curtain ", (249, 115, 22, 235), small_font)

    for win in windows:
        polygon = [tuple(p) for p in win["polygon"]]
        draw_mask.polygon(polygon, fill=255)
        draw.polygon(polygon, fill=(37, 99, 235, 60))
        draw.line(polygon + [polygon[0]], fill=(37, 99, 235, 255), width=line)
        quad = [tuple(p) for p in win["quad"]]
        draw.line(quad + [quad[0]], fill=(250, 204, 21, 255), width=max(1, line // 2))
        label(win["bbox"][0], win["bbox"][1], f" {win['id']}  {win['confidence']:.0%} ", (37, 99, 235, 235), font)

    annotated = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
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


# --- inside or outside? (CLIP on Roboflow: photo vs. room / building-exterior descriptions) ---

INDOOR_PROMPTS = [
    "a photo taken inside a room", "an interior photo of a room with a window", "a living room", "a bedroom",
    "an empty room", "a kitchen", "an office", "a corridor or hallway inside a building",
    "a window seen from inside the room", "a bathroom", "a dining room", "a room with furniture",
    "a room with large glass windows and a view outside",
]
OUTDOOR_PROMPTS = [
    "a photo of the outside of a house", "the exterior of a building", "a house facade seen from the street",
    "a window seen from outside the building", "the brick wall of a house seen from outside", "a building",
    "a house", "the front of a house", "a street with houses", "a balcony seen from outside",
    "an apartment building exterior", "a window from the outside with a wall around it", "sky and roof",
]
CLIP_CACHE = OUTPUT_FOLDER / "clip_prompts.json"    # prompt embeddings, fetched once
_clip_text = None
_pool = ThreadPoolExecutor(max_workers=4)


def clip_prompt_embeddings(refresh=False):
    global _clip_text
    prompts = INDOOR_PROMPTS + OUTDOOR_PROMPTS
    if _clip_text is None and not refresh:
        try:
            cached = json.loads(CLIP_CACHE.read_text(encoding="utf-8"))
            if cached.get("prompts") == prompts:
                _clip_text = np.asarray(cached["embeddings"], np.float32)
        except (OSError, ValueError, KeyError):
            pass
    if _clip_text is None or refresh:
        embeddings = np.asarray(get_client().get_clip_text_embeddings(text=prompts)["embeddings"], np.float32)
        _clip_text = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        CLIP_CACHE.write_text(json.dumps({"prompts": prompts, "embeddings": np.round(_clip_text, 6).tolist()}),
                              encoding="utf-8")
    return _clip_text


def outdoor_probability(image):
    """0..1: how sure CLIP is that the photo shows a building from outside. None if unknown."""
    try:
        small = image.copy()
        small.thumbnail((640, 640))
        result = get_client().get_clip_image_embeddings(inference_input=small)
        vector = np.asarray(result["embeddings"], np.float32).reshape(-1)
        vector /= np.linalg.norm(vector)
        text = clip_prompt_embeddings()
        if text.shape[1] != vector.size:                 # CLIP model changed on the server
            text = clip_prompt_embeddings(refresh=True)
        logits = 100.0 * (text @ vector)
        chances = np.exp(logits - logits.max())
        chances /= chances.sum()
        return float(chances[len(INDOOR_PROMPTS):].sum())
    except Exception as error:                            # never block a photo because of this check
        print(f"Indoor / outdoor check skipped: {error}")
        return None


def run_detection(image):
    result = get_client().run_workflow(
        workspace_name=WORKSPACE,
        workflow_id=WORKFLOW_ID,
        images={"image": image},
        parameters={"classes": DETECT_CLASSES},
        use_cache=True,
    )
    result_data = result[0] if isinstance(result, list) and result else result
    if not isinstance(result_data, dict):
        raise gr.Error("Unexpected response from the Roboflow workflow.")
    return result_data


def detect(image_path):
    """
    Check the photo is taken inside, then find windows, curtains and the objects in front of the
    curtain (Roboflow is called once per photo, then cached).
    """
    image, key, work_path = load_room_photo(image_path)
    if key not in detection_cache:
        outdoor_job = _pool.submit(outdoor_probability, image)
        detection_job = _pool.submit(run_detection, image)
        outdoor = outdoor_job.result()
        entry = {
            "key": key, "work_path": str(work_path), "size": list(image.size), "windows": [], "ignored": 0,
            "has_curtains": False, "outdoor": outdoor is not None and outdoor >= OUTDOOR_THRESHOLD,
            "front_path": None, "tint": [1.0, 1.0, 1.0], "brightness": 1.0, "annotated": None, "mask": None,
        }
        print(f"Photo {key}: outdoor probability {outdoor if outdoor is None else round(outdoor, 3)}")
        if entry["outdoor"]:          # outside view of a building: no windows, no mask, no curtain
            detection_cache[key] = entry
            return entry

        result_data = detection_job.result()
        windows, ignored, curtains = wg.clean_detections(
            result_data, image.size, MIN_CONFIDENCE, MIN_WINDOW_AREA, MIN_WINDOW_RELATIVE)
        front = wg.front_objects(result_data, image.size, windows + ignored)
        gray = np.asarray(image.convert("L"))
        hiding = [item["polygon"] for item in front]       # objects hiding part of a window
        for win in windows:
            win["quad"] = np.round(wg.fit_window_quad(win["polygon"], gray, hiding), 2).tolist()
        existing = wg.curtains_near_windows(curtains, windows, image.size)

        if front:
            front_path = FRONT_FOLDER / f"front_{key}.png"
            alpha = Image.fromarray(wg.front_mask(front, image.size))
            Image.merge("LA", [Image.new("L", image.size, 255), alpha]).save(front_path, optimize=True)
            entry["front_path"] = str(front_path)

        annotated, mask = draw_detections(image, windows, ignored, curtains, front)
        tint, brightness = room_light(image, windows, mask)
        entry.update({
            "windows": [{k: w[k] for k in ("id", "confidence", "bbox", "quad")} for w in windows],
            "ignored": len(ignored),
            "door_glass": sum(1 for item in ignored if item.get("reason") == "glass in a door"),
            "front": sum(1 for item in front if near_windows(item, windows)),
            "has_curtains": bool(existing),
            "tint": tint,
            "brightness": brightness,
            "annotated": annotated,
            "mask": mask,
        })
        detection_cache[key] = entry
    return detection_cache[key]


STATE_KEYS = ("key", "work_path", "size", "windows", "ignored", "has_curtains", "outdoor", "front_path",
              "tint", "brightness")
HAS_CURTAINS_MESSAGE = ("This photo already has curtains on the window. For a proper visualisation, "
                        "please upload a photo of a window without curtains.")
OUTDOOR_MESSAGE = ("This photo shows the window from outside the building. Curtains hang inside the room, "
                   "so please upload a photo taken inside the room, facing the window.")


def blocked_message(state):
    """Why no curtain can be placed on this photo (None if it can)."""
    if state.get("outdoor"):
        return OUTDOOR_MESSAGE
    if state.get("has_curtains"):
        return HAS_CURTAINS_MESSAGE
    return None


def window_choices(windows):
    choices = [(f"Window {w['id']}  ({w['confidence']:.0%})", str(w["id"])) for w in windows]
    if len(windows) > 1:
        choices.insert(0, ("All windows", "all"))
    return choices


def photo_view(state, rod=None, message=""):
    """3D view showing only the room photo (before Apply), with the marked rod ends if any."""
    return json.dumps({"image_url": file_url(state["work_path"]), "photo_only": True,
                       "markers": rod, "can_mark": blocked_message(state) is None, "message": message})


def on_photo(image_path, current=None):
    """New photo -> detect windows and curtains, show the photo in the 3D view."""
    if not image_path:
        return (None, None, gr.update(choices=[], value=None), None, None, None, "",
                "Upload a room photo to start.")
    try:
        # the photo box can report the same new photo twice when a photo is replaced:
        # the second report must not reset the curtain / rod that was set in the meantime
        if current and load_room_photo(image_path)[1] == current.get("key"):
            return tuple(gr.skip() for _ in range(8))
    except Exception:
        pass
    try:
        det = detect(image_path)
    except gr.Error:
        raise
    except Exception as error:
        raise gr.Error(f"Window detection failed: {error}")

    state = {k: det[k] for k in STATE_KEYS}
    windows = state["windows"]
    choices = window_choices(windows)
    blocked = blocked_message(state)
    if blocked:
        gr.Warning(blocked)
        status = blocked
    elif not windows:
        status = ("No window found in this photo. You can still place a curtain: click 'Mark rod ends' "
                  "on the photo and click both ends of the curtain rod.")
    else:
        notes = []
        door_glass = det.get("door_glass", 0)
        if state["ignored"] - door_glass:
            notes.append(f"{state['ignored'] - door_glass} small / ventilation part(s) ignored")
        if door_glass:
            notes.append(f"{door_glass} glass panel(s) of a door ignored")
        if det.get("front"):
            notes.append(f"{det['front']} object(s) in front of the window stay in front of the curtain")
        extra = f" ({'; '.join(notes)})" if notes else ""
        status = (f"{len(windows)} window(s) found{extra}. Choose a curtain 3D model, then click Apply Curtain. "
                  "Tip: 'Mark rod ends' lets you set where the rod goes.")
    view = photo_view(state, message=blocked or "")
    return (det["annotated"], det["mask"], gr.update(choices=choices, value=choices[0][1] if choices else None),
            state, None, None, view, status)


# ============================================================
# 4. Curtain placement (config for the 3D view)
# ============================================================

ROD_INSET = 0.025      # the fabric is a little narrower than the rod (rod ends stick out)


def curtain_panels(style, opening):
    """Fabric panels in curtain units (0..1 across the rod, 0..1 from the rod down to the hem)."""
    if style == PAIR:
        half = (1 - 2 * ROD_INSET) / 2
        panel = half * (1 - opening / 100)
        return [
            {"u0": ROD_INSET, "u1": ROD_INSET + panel, "v0": 0, "v1": 1, "mirror": False, "depth_width": half},
            {"u0": 1 - ROD_INSET - panel, "u1": 1 - ROD_INSET, "v0": 0, "v1": 1, "mirror": True, "depth_width": half},
        ]
    return [{"u0": ROD_INSET, "u1": 1 - ROD_INSET, "v0": 0, "v1": 1, "mirror": False, "depth_width": 1 - 2 * ROD_INSET}]


def valid_rod(rod, size):
    """Two marked points (photo pixels) -> [left, right] or None."""
    try:
        points = [[float(rod[0][0]), float(rod[0][1])], [float(rod[1][0]), float(rod[1][1])]]
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    width, height = size
    points = [[min(max(x, 0), width - 1), min(max(y, 0), height - 1)] for x, y in points]
    points.sort(key=lambda p: p[0])
    if np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) < 0.03 * max(width, height):
        return None
    return points


def build_view(state, model_file, rod, window_id, style, opening, side, top, bottom,
               shift_x, shift_y, perspective, opacity, brightness, shadow, show_rod, behind):
    if not state:
        raise gr.Error("Upload a room photo first.")
    if blocked_message(state):
        raise gr.Error(blocked_message(state))
    if model_file is None or not Path(model_file).is_file():
        raise gr.Error("Choose a curtain 3D model first.")
    rod = valid_rod(rod, state["size"]) if rod else None
    if not state["windows"] and not rod:
        raise gr.Error("No window was found in this photo. Click 'Mark rod ends' on the photo and click "
                       "both ends of the curtain rod to place the curtain yourself.")

    def window_h(win):
        x0, y0, x1, y1 = win["bbox"]
        quad = win["quad"] if perspective else [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return wg.homography(wg.UNIT_SQUARE, quad)

    windows = state["windows"]
    if window_id not in (None, "", "all"):
        windows = [w for w in windows if str(w["id"]) == str(window_id)] or windows[:1]

    areas = []
    if rod:                                    # curtain hanging from the rod the user marked
        marked = wg.nearest_window(state["windows"], rod[0], rod[1])
        if marked is not None:
            areas.append((marked["id"], wg.rod_area(window_h(marked), rod[0], rod[1], bottom / 100)))
        else:
            areas.append((0, wg.free_rod_area(rod[0], rod[1], 1 + bottom / 100)))
        if window_id == "all":                 # the other windows keep the automatic placement
            windows = [w for w in windows if marked is None or w["id"] != marked["id"]]
        else:
            windows = []
    for win in windows:
        areas.append((win["id"], wg.auto_area(window_h(win), side / 100, top / 100, bottom / 100,
                                              shift_x / 100, shift_y / 100)))

    view_windows = []
    for number, matrix in areas:
        matrix = matrix / matrix[2, 2]
        view_windows.append({"id": number, "H": [round(float(v), 10) for v in matrix.reshape(-1)]})

    label = model_label(model_file)
    if rod:
        where = "the rod you marked"
    else:
        where = "all windows" if len(view_windows) > 1 else f"window {view_windows[0]['id']}"
    config = {
        "image_url": file_url(state["work_path"]),
        "model_url": file_url(model_file),
        "model_name": label,
        "windows": view_windows,
        "panels": curtain_panels(style, opening),
        "rod": bool(show_rod),
        # furniture / plants in front of the window are drawn again over the curtain
        "front_url": file_url(state["front_path"]) if behind and state.get("front_path") else None,
        "markers": rod,
        "can_mark": True,
        "opacity": float(opacity),
        "brightness": round(float(brightness) * state.get("brightness", 1.0), 3),
        "tint": state.get("tint", [1, 1, 1]),
        "shadow": float(shadow),
        "message": f"3D model {label} on {where}. Fine-tune it with the options; Download saves the picture.",
    }
    return json.dumps(config)


def apply_curtain(image_path, state, rod, picker, *settings):
    """Apply Curtain button: place the chosen 3D curtain model on the detected window."""
    model_file = model_path(picked_id(picker))
    if image_path and not state:             # detection of this photo still running / failed
        det = detect(image_path)
        state = {k: det[k] for k in STATE_KEYS}
    view = build_view(state, model_file, rod, *settings)
    return view, str(model_file), f"Applied 3D model {model_label(model_file)}."


def adjust(state, applied_model, rod, *settings):
    """Options changed: update the curtain that is already applied (if any)."""
    if not state or not applied_model or blocked_message(state):
        return gr.skip()
    try:
        return build_view(state, Path(applied_model), rod, *settings)
    except gr.Error:
        return gr.skip()


def on_rod_marked(evt: gr.EventData, state, applied_model, *settings):
    """The user clicked both rod ends in the 3D view (or reset them)."""
    data = getattr(evt, "_data", None) or {}
    if not state:
        raise gr.Error("Upload a room photo first.")
    if blocked_message(state):
        raise gr.Error(blocked_message(state))
    rod = valid_rod(data.get("rod"), state["size"]) if data.get("rod") else None
    if data.get("rod") and rod is None:
        raise gr.Error("The two rod ends are too close together. Click 'Mark rod ends' and try again.")

    if applied_model:
        view = build_view(state, Path(applied_model), rod, *settings)
        status = "Curtain hung from the rod you marked." if rod else "Back to the automatic rod position."
    else:
        view = photo_view(state, rod)
        status = ("Rod ends marked. Choose a curtain 3D model and click Apply Curtain." if rod
                  else "Rod ends cleared.")
    return view, rod, status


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
      <button class="cv-btn cv-mark" title="Click the left and right end of the curtain rod on the photo" disabled>Mark rod ends</button>
      <button class="cv-btn cv-auto" title="Use the automatic rod position again" style="display:none">Auto rod</button>
      <button class="cv-btn cv-compare" title="Hold to see the original photo" disabled>Hold to compare</button>
      <button class="cv-btn cv-download" disabled>Download image</button>
    </span>
  </div>
  <div class="cv-stage">
    <canvas class="cv-canvas"></canvas>
    <div class="cv-empty">Upload a room photo, choose a curtain and click <b>&nbsp;Apply Curtain</b>.</div>
    <div class="cv-hint"></div>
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
.cv-canvas.cv-marking { cursor: crosshair; }
.cv-hint {
  position: absolute; top: 10px; left: 50%; transform: translateX(-50%); display: none;
  padding: 6px 14px; border-radius: 999px; font-size: 14px; font-weight: 600; pointer-events: none;
  color: #fff; background: rgba(249, 115, 22, .95); box-shadow: 0 2px 8px rgba(0, 0, 0, .25);
}
.cv-actions { flex-wrap: wrap; }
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
    rod_state = gr.State(None)             # rod ends marked by the user (photo pixels)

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
                with gr.Column(scale=2, min_width=180):
                    rod_check = gr.Checkbox(value=True, label="Show curtain rod")
                    front_check = gr.Checkbox(value=True, label="Curtain behind furniture")

            with gr.Accordion("Placement and look", open=False):
                with gr.Row():
                    side_slider = gr.Slider(0, 60, value=5, step=1, label="Rod overhang each side (% of window)")
                    top_slider = gr.Slider(0, 60, value=6, step=1, label="Rod height above window (%)")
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
                annotated_image = gr.Image(label="Detected Windows (blue = window, grey = ignored, "
                                                 "green = in front of the curtain)",
                                           type="pil", interactive=False, height=280)
                mask_image = gr.Image(label="Window Mask", type="pil", interactive=False, height=280)

    settings = [window_choice, style_choice, opening_slider, side_slider, top_slider, bottom_slider,
                shift_x_slider, shift_y_slider, perspective_check, opacity_slider, brightness_slider,
                shadow_slider, rod_check, front_check]

    input_image.change(
        on_photo, inputs=[input_image, detection_state],
        outputs=[annotated_image, mask_image, window_choice, detection_state, applied_model, rod_state,
                 viewer, status_text],
    )

    curtain_picker.change(on_pick, inputs=curtain_picker, outputs=selected_text, show_progress="hidden")

    refresh_button.click(
        refresh_models, inputs=curtain_picker, outputs=[curtain_picker, selected_text, status_text],
    )

    apply_button.click(
        apply_curtain, inputs=[input_image, detection_state, rod_state, curtain_picker] + settings,
        outputs=[viewer, applied_model, status_text],
    )

    for control in settings:
        control.change(
            adjust, inputs=[detection_state, applied_model, rod_state] + settings, outputs=viewer,
            trigger_mode="always_last", show_progress="hidden",
        )

    # rod ends clicked in the 3D view ("Mark rod ends") or reset ("Auto rod")
    viewer.submit(
        on_rod_marked, inputs=[detection_state, applied_model] + settings,
        outputs=[viewer, rod_state, status_text], show_progress="hidden",
    )


# ============================================================
# 8. Launch
# ============================================================

if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.getenv("SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7865")),
        share=True,
        inbrowser=os.getenv("OPEN_BROWSER", "1") != "0",
        allowed_paths=[str(GLB_FOLDER), str(WORK_FOLDER), str(FRONT_FOLDER)],
        css=APP_CSS,
    )
