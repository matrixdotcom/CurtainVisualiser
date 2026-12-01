"""
Create a few sample curtain models (.glb) so the visualiser can be tried without a
product catalogue. Real curtain GLBs simply go into the same 3d_models folder.

    python make_sample_curtains.py            # writes 3d_models/samples/*.glb

Every sample is one pleated fabric panel (1.4 m x 2.4 m, metres, +Y up, front
facing +Z) built with NumPy and written as a standard binary glTF 2.0 file.
"""

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


APP_DIR = Path(__file__).resolve().parent
SAMPLE_FOLDER = APP_DIR / "3d_models" / "samples"


# ------------------------------------------------------------
# Geometry: pleated panel
# ------------------------------------------------------------

def pleated_panel(width=1.4, height=2.4, pleats=9, depth=0.05, columns=16, rows=48, seed=0):
    """Grid mesh of a hanging curtain: deep folds, tighter heading at the top, wavy hem."""
    rng = np.random.default_rng(seed)
    nx, ny = pleats * columns + 1, rows + 1
    s = np.linspace(0, 1, nx)              # across
    t = np.linspace(0, 1, ny)              # top -> bottom
    S, T = np.meshgrid(s, t)

    # real fabric: folds of uneven width and depth, tight pleats at the heading (top),
    # fuller, rounder folds lower down
    knots = np.linspace(0, 1, pleats * 2 + 1)
    width_noise = np.interp(S, knots, rng.normal(0, 0.035, len(knots)))
    depth_noise = np.interp(S, knots, rng.uniform(0.7, 1.3, len(knots)))
    phase = 2 * np.pi * pleats * (S + width_noise * (0.35 + 0.65 * T))
    folds = np.sin(phase) + 0.18 * np.sin(2 * phase + rng.uniform(0, 2 * np.pi))
    heading = np.clip(T / 0.1, 0, 1)
    amplitude = depth * depth_noise * (0.45 + 0.55 * heading) * (0.85 + 0.35 * T)
    Z = amplitude * folds
    X = (S - 0.5) * width * (0.97 + 0.03 * T)          # hangs slightly wider at the hem
    Y = (1 - T) * height
    Y += np.where(T > 0.9, 0.012 * np.sin(2 * np.pi * pleats * S + 0.6) * (T - 0.9) / 0.1, 0)

    positions = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([S, T], -1).reshape(-1, 2).astype(np.float32)

    i = np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]
    a, b, c, d = i, i + 1, i + nx, i + nx + 1
    triangles = np.stack([np.stack([a, c, b], -1), np.stack([b, c, d], -1)], 2).reshape(-1, 3)

    # smooth normals (front side = +Z)
    p = positions.astype(np.float64)
    face = np.cross(p[triangles[:, 1]] - p[triangles[:, 0]], p[triangles[:, 2]] - p[triangles[:, 0]])
    normals = np.zeros_like(p)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    if normals[:, 2].mean() < 0:
        normals = -normals
        triangles = triangles[:, ::-1]

    return positions, normals.astype(np.float32), uvs, triangles.astype(np.uint32)


# ------------------------------------------------------------
# Fabric textures
# ------------------------------------------------------------

def weave_texture(color, size=512, seed=1, strength=18):
    """Linen-like weave: fine horizontal + vertical threads with slub noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    threads = 0.5 * np.sin(xx * np.pi / 2.0) + 0.5 * np.sin(yy * np.pi / 2.0)
    slub = rng.normal(0, 1, (size // 8, size // 8))
    slub = np.array(Image.fromarray(((slub + 3) * 40).clip(0, 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 40.0 - 3
    variation = strength * (0.45 * threads + 0.35 * slub + 0.2 * rng.normal(0, 1, (size, size)))
    rgb = np.clip(np.float32(color)[None, None] + variation[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def stripe_texture(base, stripe, size=512, stripes=6):
    image = weave_texture(base, size, seed=2, strength=10)
    draw = ImageDraw.Draw(image)
    step = size / stripes
    for k in range(stripes):
        x = k * step + step * 0.35
        draw.rectangle([x, 0, x + step * 0.18, size], fill=tuple(stripe))
        draw.rectangle([x + step * 0.24, 0, x + step * 0.27, size], fill=tuple(stripe))
    return image


def diamond_texture(base, line, size=512, cells=4):
    image = weave_texture(base, size, seed=3, strength=10)
    draw = ImageDraw.Draw(image)
    step = size / cells
    for i in range(cells + 1):
        for j in range(cells + 1):
            cx, cy = i * step, j * step
            r = step * 0.42
            draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], outline=tuple(line), width=5)
            draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=tuple(line))
    return image


# ------------------------------------------------------------
# GLB writer
# ------------------------------------------------------------

def srgb_to_linear(rgb):
    c = np.float64(rgb) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).tolist()


def write_glb(path, positions, normals, uvs, triangles, color=(255, 255, 255), alpha=1.0,
              texture=None, uv_repeat=(1.0, 1.0), roughness=0.9, name="Curtain", sheen=None):
    uvs = uvs * np.float32(uv_repeat)
    blobs, views = [], []

    def add_view(data, target=None):
        offset = sum(len(b) for b in blobs)
        blobs.append(data + b"\0" * (-len(data) % 4))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    accessors = [
        {"bufferView": add_view(positions.tobytes(), 34962), "componentType": 5126,
         "count": len(positions), "type": "VEC3",
         "min": positions.min(0).tolist(), "max": positions.max(0).tolist()},
        {"bufferView": add_view(normals.tobytes(), 34962), "componentType": 5126,
         "count": len(normals), "type": "VEC3"},
        {"bufferView": add_view(uvs.astype(np.float32).tobytes(), 34962), "componentType": 5126,
         "count": len(uvs), "type": "VEC2"},
        {"bufferView": add_view(triangles.reshape(-1).tobytes(), 34963), "componentType": 5125,
         "count": int(triangles.size), "type": "SCALAR"},
    ]

    material = {
        "name": name + " fabric",
        "doubleSided": True,
        "pbrMetallicRoughness": {
            "baseColorFactor": srgb_to_linear(color) + [float(alpha)],
            "metallicFactor": 0.0,
            "roughnessFactor": roughness,
        },
    }
    if alpha < 1.0:
        material["alphaMode"] = "BLEND"
    if sheen is not None:                  # soft fabric highlight (KHR_materials_sheen)
        sheen_color, sheen_roughness = sheen
        material["extensions"] = {"KHR_materials_sheen": {
            "sheenColorFactor": srgb_to_linear(sheen_color),
            "sheenRoughnessFactor": sheen_roughness,
        }}

    gltf = {
        "asset": {"version": "2.0", "generator": "CurtainVisualiser sample generator"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0,
        }]}],
        "materials": [material],
        "accessors": accessors,
        "bufferViews": views,
    }
    if sheen is not None:
        gltf["extensionsUsed"] = ["KHR_materials_sheen"]

    if texture is not None:
        png = io.BytesIO()
        texture.save(png, format="PNG", optimize=True)
        image_view = add_view(png.getvalue())
        gltf["images"] = [{"bufferView": image_view, "mimeType": "image/png"}]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        gltf["textures"] = [{"sampler": 0, "source": 0}]
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        material["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, float(alpha)]

    binary = b"".join(blobs)
    gltf["buffers"] = [{"byteLength": len(binary)}]

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)

    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(binary), 0x004E4942))
        f.write(binary)


# ------------------------------------------------------------
# Samples
# ------------------------------------------------------------

SAMPLES = [
    # file name,       pleats, depth, alpha, texture factory,                                          uv repeat, sheen (colour, roughness)
    ("Ivory_Sheer",      12, 0.045, 0.55, lambda: weave_texture((246, 241, 228), seed=5, strength=7),     (5, 8), ((255, 255, 255), 0.6)),
    ("Navy_Velvet",       8, 0.070, 1.00, lambda: weave_texture((31, 45, 84), seed=6, strength=6),        (6, 9), ((120, 140, 200), 0.35)),
    ("Terracotta_Linen",  9, 0.060, 1.00, lambda: weave_texture((178, 92, 62), seed=4),                   (4, 6), ((240, 190, 160), 0.7)),
    ("Sage_Stripe",       9, 0.060, 1.00, lambda: stripe_texture((222, 226, 205), (128, 150, 112)),       (2, 1), ((240, 245, 230), 0.7)),
    ("Mustard_Blackout",  8, 0.065, 1.00, lambda: weave_texture((204, 150, 45), seed=7, strength=9),      (5, 8), ((255, 220, 150), 0.5)),
    ("Grey_Diamond",      9, 0.060, 1.00, lambda: diamond_texture((205, 205, 200), (120, 122, 128)),      (3, 5), ((235, 235, 235), 0.7)),
]


def main():
    SAMPLE_FOLDER.mkdir(parents=True, exist_ok=True)
    for k, (name, pleats, depth, alpha, make_texture, repeat, sheen) in enumerate(SAMPLES):
        positions, normals, uvs, triangles = pleated_panel(pleats=pleats, depth=depth, seed=k)
        path = SAMPLE_FOLDER / f"{name}.glb"
        write_glb(path, positions, normals, uvs, triangles, alpha=alpha,
                  texture=make_texture(), uv_repeat=repeat, roughness=0.8 if "Velvet" in name else 0.92,
                  name=name.replace("_", " "), sheen=sheen)
        print(f"wrote {path.relative_to(APP_DIR)}  ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
