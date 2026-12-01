// Curtain viewer, run by gr.HTML(js_on_load=...) in app.py.
// Gradio passes: element (this component), props (props.value = JSON config from Python),
// watch (re-run when Python sends a new value), trigger, server, upload.
//
// The curtain GLB is rendered with three.js straight into the perspective of the detected
// window: a homography (unit window square -> 4 window corners in the photo) is built
// into the camera projection, so the 3D curtain lines up with the window like a photo.

const THREE_BASE = "https://cdn.jsdelivr.net/npm/three@0.160.0";
const MAX_RENDER_SIDE = 4096;

const ui = {
  stage: element.querySelector(".cv-stage"),
  canvas: element.querySelector(".cv-canvas"),
  empty: element.querySelector(".cv-empty"),
  busy: element.querySelector(".cv-busy"),
  status: element.querySelector(".cv-status"),
  download: element.querySelector(".cv-download"),
  compare: element.querySelector(".cv-compare"),
};

const state = {
  token: 0,
  libs: null,
  gl: null,
  models: new Map(),   // url -> Promise<prepared model>
  images: new Map(),   // url -> Promise<HTMLImageElement>
  photo: null,         // last room photo (for "Hold to compare")
  result: null,        // last composite (offscreen canvas)
  name: "curtain",
};

function setStatus(text, isError = false) {
  ui.status.textContent = text || "";
  ui.status.classList.toggle("cv-error", !!isError);
}

function setBusy(on) {
  ui.busy.style.display = on ? "flex" : "none";
}

function showEmpty(on) {
  ui.empty.style.display = on ? "flex" : "none";
  ui.canvas.style.display = on ? "none" : "block";
  ui.download.disabled = on;
  ui.compare.disabled = on;
}

// ------------------------------------------------------------------ loading

function loadLibs() {
  if (!state.libs) {
    state.libs = Promise.all([
      import(`${THREE_BASE}/+esm`),
      import(`${THREE_BASE}/examples/jsm/loaders/GLTFLoader.js/+esm`),
      import(`${THREE_BASE}/examples/jsm/loaders/DRACOLoader.js/+esm`),
      import(`${THREE_BASE}/examples/jsm/libs/meshopt_decoder.module.js/+esm`),
    ]).then(([THREE, gltfModule, dracoModule, meshoptModule]) => {
      const loader = new gltfModule.GLTFLoader();
      const draco = new dracoModule.DRACOLoader();
      draco.setDecoderPath(`${THREE_BASE}/examples/jsm/libs/draco/gltf/`);
      loader.setDRACOLoader(draco);
      loader.setMeshoptDecoder(meshoptModule.MeshoptDecoder);
      return { THREE, loader };
    }).catch((error) => {
      state.libs = null;
      throw new Error("Could not load three.js from the CDN (internet needed): " + error.message);
    });
  }
  return state.libs;
}

function remember(map, key, promise, limit) {
  map.set(key, promise);
  while (map.size > limit) map.delete(map.keys().next().value);
  return promise;
}

function loadPhoto(url) {
  if (state.images.has(url)) return state.images.get(url);
  const promise = new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => {
      state.images.delete(url);
      reject(new Error("Could not load the room photo from the server."));
    };
    image.src = url;
  });
  return remember(state.images, url, promise, 4);
}

function loadModel(libs, url) {
  if (state.models.has(url)) return state.models.get(url);
  const { THREE, loader } = libs;
  const promise = loader.loadAsync(url).then((gltf) => {
    const root = gltf.scene || (gltf.scenes && gltf.scenes[0]);
    if (!root) throw new Error("The GLB file has no scene.");
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    if (box.isEmpty()) throw new Error("The GLB file has no visible mesh.");

    root.traverse((object) => {
      if (!object.isMesh) return;
      object.frustumCulled = false;
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      for (const material of materials) {
        material.side = THREE.DoubleSide;           // thin fabric: both sides visible
        material.userData.baseOpacity = material.opacity;
        material.userData.baseTransparent = material.transparent;
        material.needsUpdate = true;
      }
    });
    return {
      root,
      box,
      size: box.getSize(new THREE.Vector3()),
      center: box.getCenter(new THREE.Vector3()),
    };
  }).catch((error) => {
    state.models.delete(url);
    throw new Error("Could not load the curtain model: " + (error.message || error));
  });
  return remember(state.models, url, promise, 12);
}

// ------------------------------------------------------------------ rendering

function getGL(THREE) {
  if (state.gl) return state.gl;
  const canvas = document.createElement("canvas");
  const renderer = new THREE.WebGLRenderer({
    canvas, alpha: true, antialias: true, preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(1);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.autoClear = false;
  canvas.addEventListener("webglcontextlost", () => { state.gl = null; });

  const scene = new THREE.Scene();
  const content = new THREE.Group();
  scene.add(content);

  // room light: soft fill from the front plus a key light from the upper side, so every
  // fold has a lit and a shaded side (this is what makes the fabric read as 3D)
  const hemi = new THREE.HemisphereLight(0xffffff, 0x8f877c, 0.8);
  const key = new THREE.DirectionalLight(0xffffff, 2.3);
  key.position.set(-0.85, 0.65, 0.85);
  const fill = new THREE.DirectionalLight(0xffffff, 0.45);
  fill.position.set(0.85, 0.1, 0.65);
  scene.add(hemi, key, fill);

  // curtain rod: a metal pole with round ends (unit sizes, scaled per window)
  const rodMaterial = new THREE.MeshStandardMaterial({ color: 0x3a3632, metalness: 0.35, roughness: 0.4 });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 24).rotateZ(Math.PI / 2), rodMaterial);
  const endLeft = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), rodMaterial);
  const endRight = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), rodMaterial);
  const rod = new THREE.Group();
  rod.add(pole, endLeft, endRight);
  for (const mesh of [pole, endLeft, endRight]) mesh.frustumCulled = false;
  scene.add(rod);

  state.gl = {
    THREE, renderer, canvas, scene, content, camera: new THREE.Camera(), hemi, key, fill,
    rod, pole, endLeft, endRight,
  };
  return state.gl;
}

// pixels per window unit across (u) and down (v) at a point of the window, from the homography
function pixelScale(H, u, v) {
  const at = (a, b) => {
    const w = H[6] * a + H[7] * b + H[8];
    return [(H[0] * a + H[1] * b + H[2]) / w, (H[3] * a + H[4] * b + H[5]) / w];
  };
  const p = at(u, v);
  const pu = at(u + 0.01, v);
  const pv = at(u, v + 0.01);
  return [Math.hypot(pu[0] - p[0], pu[1] - p[1]) / 0.01, Math.hypot(pv[0] - p[0], pv[1] - p[1]) / 0.01];
}

// rod across the top of the curtain; its thickness is set in pixels-per-unit of this window,
// so it stays round in the photo (window units across and down have different pixel sizes)
function placeRod(gl, cfg, H) {
  const panels = cfg.panels;
  const u0 = Math.min(...panels.map((p) => p.u0));
  const u1 = Math.max(...panels.map((p) => p.u1));
  const v0 = Math.min(...panels.map((p) => p.v0));
  const [pxU, pxV] = pixelScale(H, (u0 + u1) / 2, v0);
  const radiusU = 0.011 * (u1 - u0);                 // thickness relative to the curtain width
  const radiusV = radiusU * pxU / Math.max(pxV, 1e-6);
  const overhang = 0.035 * (u1 - u0);
  const length = (u1 - u0) + 2 * overhang;
  const y = -(v0 - 0.4 * radiusV);                   // curtain top hangs just under the rod
  const z = 0.5 * radiusU;

  gl.pole.scale.set(length, radiusV, radiusU);
  gl.pole.position.set((u0 + u1) / 2, y, z);
  for (const [end, x] of [[gl.endLeft, u0 - overhang], [gl.endRight, u1 + overhang]]) {
    end.scale.set(1.7 * radiusU, 1.7 * radiusV, 1.7 * radiusU);
    end.position.set(x, y, z);
  }
  gl.rod.updateMatrixWorld(true);
  return 2.4 * radiusU;                              // furthest rod point from the curtain plane
}

// unit window coordinates (u right, v down) -> photo pixels: (H0 u + H1 v + H2) / (H6 u + H7 v + H8)
// world coordinates are x = u, y = -v (y up). Returns the clip-space projection for that window.
function windowProjection(THREE, H, width, height, corners, zMax, cameraPosition) {
  let wMin = Infinity;
  for (const [u, v] of corners) wMin = Math.min(wMin, H[6] * u + H[7] * v + H[8]);
  if (!(wMin > 1e-6)) return null;   // curtain would reach behind the camera (extreme perspective)

  const k = (0.5 * wMin) / Math.max(zMax, 1e-6);   // keeps depth inside the clip range
  const projection = new THREE.Matrix4().set(
    2 * H[0] / width - H[6], -(2 * H[1] / width - H[7]), 0, 2 * H[2] / width - H[8],
    H[6] - 2 * H[3] / height, -(H[7] - 2 * H[4] / height), 0, H[8] - 2 * H[5] / height,
    0, 0, -k, 0,
    H[6], -H[7], 0, H[8],
  );
  // the camera sits in front of the curtain (correct view direction for shading),
  // the projection takes view coordinates: P_view = P_world * T(camera)
  return projection.multiply(new THREE.Matrix4().makeTranslation(
    cameraPosition.x, cameraPosition.y, cameraPosition.z));
}

function applyLook(gl, model, cfg) {
  const { THREE } = gl;
  const brightness = cfg.brightness ?? 1;
  const tint = cfg.tint || [1, 1, 1];
  gl.hemi.intensity = 1.0 * brightness;
  gl.key.intensity = 1.5 * brightness;
  gl.fill.intensity = 0.55 * brightness;
  gl.key.color.setRGB(tint[0], tint[1], tint[2], THREE.SRGBColorSpace);
  gl.hemi.color.setRGB(tint[0], tint[1], tint[2], THREE.SRGBColorSpace);

  model.root.traverse((object) => {
    if (!object.isMesh) return;
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    for (const material of materials) {
      const opacity = (material.userData.baseOpacity ?? 1) * (cfg.opacity ?? 1);
      const transparent = material.userData.baseTransparent || opacity < 0.999;
      if (material.transparent !== transparent) material.needsUpdate = true;
      material.opacity = opacity;
      material.transparent = transparent;
    }
  });
}

function buildCurtains(gl, model, panels) {
  const { THREE, content } = gl;
  content.clear();
  const { box, size, center } = model;
  let zMax = 1e-6;

  for (const panel of panels) {
    const inner = model.root.clone(true);            // shares geometry + materials
    const offset = new THREE.Group();
    offset.position.set(-box.min.x, -box.min.y, -center.z);
    offset.add(inner);

    const sx = (panel.u1 - panel.u0) / Math.max(size.x, 1e-9);
    const sy = (panel.v1 - panel.v0) / Math.max(size.y, 1e-9);
    const sz = panel.depth_width / Math.max(size.x, 1e-9);
    const wrap = new THREE.Group();
    wrap.scale.set(panel.mirror ? -sx : sx, sy, sz);
    wrap.position.set(panel.mirror ? panel.u1 : panel.u0, -panel.v1, 0);
    wrap.add(offset);
    content.add(wrap);
    zMax = Math.max(zMax, 0.5 * size.z * sz * 1.05);
  }
  gl.scene.updateMatrixWorld(true);
  return zMax;
}

function render(libs, cfg, photo, model) {
  const { THREE } = libs;
  const width = photo.naturalWidth;
  const height = photo.naturalHeight;
  const scale = Math.min(1, MAX_RENDER_SIDE / Math.max(width, height));
  const gl = getGL(THREE);
  gl.renderer.setSize(Math.round(width * scale), Math.round(height * scale), false);

  applyLook(gl, model, cfg);
  const curtainDepth = buildCurtains(gl, model, cfg.panels);
  gl.rod.visible = cfg.rod !== false;

  const corners = [];
  let cx = 0, cy = 0;
  for (const p of cfg.panels) {
    corners.push([p.u0, p.v0], [p.u1, p.v0], [p.u1, p.v1], [p.u0, p.v1]);
    cx += (p.u0 + p.u1) / 2 / cfg.panels.length;
    cy += -(p.v0 + p.v1) / 2 / cfg.panels.length;
  }
  gl.camera.position.set(cx, cy, 20);
  gl.camera.updateMatrixWorld(true);

  gl.renderer.setRenderTarget(null);
  gl.renderer.clear(true, true, true);
  let drawn = 0;
  for (const win of cfg.windows) {
    let zMax = curtainDepth;
    if (gl.rod.visible) zMax = Math.max(zMax, placeRod(gl, cfg, win.H));
    const projection = windowProjection(THREE, win.H, width, height, corners, zMax, gl.camera.position);
    if (!projection) continue;
    gl.camera.projectionMatrix.copy(projection);
    gl.camera.projectionMatrixInverse.copy(projection).invert();
    gl.renderer.clearDepth();
    gl.renderer.render(gl.scene, gl.camera);
    drawn += 1;
  }

  // photo + curtain with a soft shadow on the wall behind it
  const result = document.createElement("canvas");
  result.width = width;
  result.height = height;
  const ctx = result.getContext("2d");
  ctx.drawImage(photo, 0, 0, width, height);
  const unit = Math.min(width, height);
  const shadow = cfg.shadow ?? 0.5;
  if (shadow > 0) {
    ctx.save();
    ctx.shadowColor = `rgba(25, 20, 15, ${Math.min(0.9, 0.6 * shadow)})`;
    ctx.shadowBlur = 0.025 * unit;
    ctx.shadowOffsetX = 0.004 * unit;
    ctx.shadowOffsetY = 0.01 * unit;
    ctx.drawImage(gl.canvas, 0, 0, width, height);
    ctx.restore();
  } else {
    ctx.drawImage(gl.canvas, 0, 0, width, height);
  }
  return { result, drawn };
}

function show(source) {
  if (!source) return;
  const w = source.naturalWidth || source.width;
  const h = source.naturalHeight || source.height;
  if (ui.canvas.width !== w || ui.canvas.height !== h) {
    ui.canvas.width = w;
    ui.canvas.height = h;
  }
  ui.canvas.getContext("2d").drawImage(source, 0, 0, w, h);
}

// ------------------------------------------------------------------ update loop

async function update() {
  const raw = props.value;
  let cfg = null;
  if (raw) {
    try { cfg = typeof raw === "string" ? JSON.parse(raw) : raw; } catch (e) { cfg = null; }
  }
  const token = ++state.token;

  if (!cfg || !cfg.model_url || !cfg.image_url) {
    state.result = null;
    state.photo = null;
    showEmpty(true);
    setBusy(false);
    setStatus("");
    return;
  }

  setBusy(true);
  setStatus("Rendering " + (cfg.model_name || "curtain") + " ...");
  try {
    const libs = await loadLibs();
    const [photo, model] = await Promise.all([loadPhoto(cfg.image_url), loadModel(libs, cfg.model_url)]);
    if (token !== state.token) return;            // a newer request is already running

    const { result, drawn } = render(libs, cfg, photo, model);
    state.photo = photo;
    state.result = result;
    state.name = (cfg.model_name || "curtain").replace(/[^a-z0-9]+/gi, "_").toLowerCase();
    showEmpty(false);
    show(result);
    if (drawn === 0) {
      setStatus("The curtain is outside the photo with these settings. Reduce the size or move it back.", true);
    } else {
      setStatus(cfg.message || "");
    }
  } catch (error) {
    if (token !== state.token) return;
    console.error(error);
    setStatus(error.message || String(error), true);
  } finally {
    if (token === state.token) setBusy(false);
  }
}

// ------------------------------------------------------------------ buttons

ui.download.addEventListener("click", () => {
  if (!state.result) return;
  state.result.toBlob((blob) => {
    if (!blob) return setStatus("Could not create the image file.", true);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `room_with_${state.name}.jpg`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }, "image/jpeg", 0.93);
});

const showBefore = (event) => { event.preventDefault(); if (state.photo) show(state.photo); };
const showAfter = () => { if (state.result) show(state.result); };
ui.compare.addEventListener("pointerdown", showBefore);
ui.compare.addEventListener("pointerup", showAfter);
ui.compare.addEventListener("pointerleave", showAfter);
ui.compare.addEventListener("pointercancel", showAfter);

showEmpty(true);
setBusy(false);
watch("value", update);
update();
// load three.js early so the first "Apply Curtain" is quick
loadLibs().catch((error) => setStatus(error.message, true));
