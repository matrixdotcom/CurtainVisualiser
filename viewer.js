// Curtain viewer, run by gr.HTML(js_on_load=...) in app.py.
// Gradio passes: element (this component), props (props.value = JSON config from Python),
// watch (re-run when Python sends a new value), trigger, server, upload.
//
// The curtain GLB is rendered with three.js straight into the perspective of the window:
// for every curtain a homography (unit curtain area -> 4 corners in the photo) is built into
// the camera projection, so the 3D curtain lines up with the window like a photo.
// Curtain units: u 0..1 = along the rod (left -> right), v 0..1 = from the rod down to the hem.
//
// Objects in front of the window (furniture, plants, people) come as a mask (cfg.front_url):
// after the curtain is drawn, the photo is drawn again inside that mask, so the curtain hangs
// behind the sofa / bed / table instead of over it.
//
// "Mark rod ends": the user clicks the left and right end of the rod on the photo; the points
// (photo pixels) go to Python with trigger("submit", {rod}) and come back as a new config.

const THREE_BASE = "https://cdn.jsdelivr.net/npm/three@0.160.0";
const MAX_RENDER_SIDE = 4096;
const ROD_RADIUS = 0.011;            // rod thickness, part of the rod length

const ui = {
  stage: element.querySelector(".cv-stage"),
  canvas: element.querySelector(".cv-canvas"),
  empty: element.querySelector(".cv-empty"),
  busy: element.querySelector(".cv-busy"),
  hint: element.querySelector(".cv-hint"),
  status: element.querySelector(".cv-status"),
  download: element.querySelector(".cv-download"),
  compare: element.querySelector(".cv-compare"),
  mark: element.querySelector(".cv-mark"),
  auto: element.querySelector(".cv-auto"),
};

const state = {
  token: 0,
  libs: null,
  gl: null,
  models: new Map(),   // url -> Promise<prepared model>
  images: new Map(),   // url -> Promise<HTMLImageElement>
  cfg: null,           // last config from Python
  photo: null,         // room photo shown now
  result: null,        // last composite (offscreen canvas), null when only the photo is shown
  name: "curtain",
  marking: false,      // "Mark rod ends" active
  clicks: [],          // rod ends clicked so far (photo pixels)
  pointer: null,       // mouse position while marking (photo pixels)
};

function setStatus(text, isError = false) {
  ui.status.textContent = text || "";
  ui.status.classList.toggle("cv-error", !!isError);
}

function setBusy(on) {
  ui.busy.style.display = on ? "flex" : "none";
}

function setHint(text) {
  ui.hint.textContent = text || "";
  ui.hint.style.display = text ? "block" : "none";
}

function updateButtons() {
  const hasPhoto = !!state.photo;
  ui.empty.style.display = hasPhoto ? "none" : "flex";
  ui.canvas.style.display = hasPhoto ? "block" : "none";
  ui.download.disabled = !state.result || state.marking;
  ui.compare.disabled = !state.result || state.marking;
  ui.mark.disabled = !hasPhoto || !(state.cfg && state.cfg.can_mark);
  ui.mark.textContent = state.marking ? "Cancel marking" : "Mark rod ends";
  ui.auto.style.display = state.cfg && state.cfg.markers && !state.marking ? "inline-block" : "none";
  ui.canvas.classList.toggle("cv-marking", state.marking);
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

function loadPhoto(url, what = "the room photo") {
  if (state.images.has(url)) return state.images.get(url);
  const promise = new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => {
      state.images.delete(url);
      reject(new Error(`Could not load ${what} from the server.`));
    };
    image.src = url;
  });
  return remember(state.images, url, promise, 8);
}

// mask of the objects in front of the curtain (optional: without it the curtain is on top)
function loadFront(url) {
  if (!url) return Promise.resolve(null);
  return loadPhoto(url, "the furniture mask").catch((error) => {
    console.warn(error);
    return null;
  });
}

// Does the model come with its own rod / rail? (a thin, wide part across the top, or parts
// named like a rod). Then no extra rod is drawn and the model is placed as one piece.
function findOwnRod(THREE, root, box) {
  const size = box.getSize(new THREE.Vector3());
  const rodName = /(^|[^a-z])(rods?|poles?|rails?|track|finials?|brackets?|rings?|tringle|barre)([^a-z]|$)/i;
  let found = false;
  root.traverse((object) => {
    if (found || !object.isMesh) return;
    const part = new THREE.Box3().setFromObject(object);
    if (part.isEmpty()) return;
    const s = part.getSize(new THREE.Vector3());
    const atTop = part.min.y > box.max.y - 0.2 * size.y;
    const wideAndThin = s.x > 0.5 * size.x && s.y < 0.12 * size.y;
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    const names = [object.name, object.parent && object.parent.name, ...materials.map((m) => m && m.name)]
      .filter(Boolean).join(" ");
    if (atTop && (wideAndThin || rodName.test(names))) found = true;
  });
  return found;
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
      hasRod: findOwnRod(THREE, root, box),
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

// pixels per curtain unit along the rod (u) and down (v) at a point, from the homography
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

// unit curtain area (u right, v down) -> photo pixels: (H0 u + H1 v + H2) / (H6 u + H7 v + H8)
// world coordinates are x = u, y = -v (y up). Returns the clip-space projection.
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

// rod along the top of the curtain area (u 0..1 at v = 0: exactly between the marked ends);
// its thickness is set in pixels of this window, so it stays round in the photo.
// Returns the drop of the fabric (it hangs just under the rod) and the rod depth.
function placeRod(gl, H) {
  const [pxU, pxV] = pixelScale(H, 0.5, 0);
  const radiusU = ROD_RADIUS;
  const radiusV = radiusU * pxU / Math.max(pxV, 1e-6);
  const z = 0.5 * radiusU;
  gl.pole.scale.set(1, radiusV, radiusU);
  gl.pole.position.set(0.5, 0, z);
  for (const [end, x] of [[gl.endLeft, 0], [gl.endRight, 1]]) {
    end.scale.set(1.7 * radiusU, 1.7 * radiusV, 1.7 * radiusU);
    end.position.set(x, 0, z);
  }
  gl.rod.updateMatrixWorld(true);
  return { drop: 0.6 * radiusV, depth: 2.4 * radiusU };
}

function applyLook(gl, model, cfg) {
  const { THREE } = gl;
  const brightness = cfg.brightness ?? 1;
  const tint = cfg.tint || [1, 1, 1];
  gl.hemi.intensity = 0.8 * brightness;
  gl.key.intensity = 2.3 * brightness;
  gl.fill.intensity = 0.45 * brightness;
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
  return zMax;
}

function render(libs, cfg, photo, model, front) {
  const { THREE } = libs;
  const width = photo.naturalWidth;
  const height = photo.naturalHeight;
  const scale = Math.min(1, MAX_RENDER_SIDE / Math.max(width, height));
  const gl = getGL(THREE);
  gl.renderer.setSize(Math.round(width * scale), Math.round(height * scale), false);

  // a model with its own rod is placed as one piece across the whole rod area
  const panels = model.hasRod
    ? [{ u0: 0, u1: 1, v0: 0, v1: 1, mirror: false, depth_width: 1 }]
    : cfg.panels;
  applyLook(gl, model, cfg);
  const curtainDepth = buildCurtains(gl, model, panels);
  gl.rod.visible = cfg.rod !== false && !model.hasRod;

  const corners = [[-0.05, -0.05], [1.05, -0.05], [1.05, 1], [-0.05, 1]];
  gl.camera.position.set(0.5, -0.5, 20);
  gl.camera.updateMatrixWorld(true);

  gl.renderer.setRenderTarget(null);
  gl.renderer.clear(true, true, true);
  let drawn = 0;
  for (const win of cfg.windows) {
    let zMax = curtainDepth;
    let drop = 0;
    if (gl.rod.visible) {
      const rod = placeRod(gl, win.H);
      zMax = Math.max(zMax, rod.depth);
      drop = rod.drop;
    }
    // fabric hangs just under the rod: v 0..1 -> drop..1 (world y = -v)
    gl.content.scale.y = 1 - drop;
    gl.content.position.y = -drop;
    gl.scene.updateMatrixWorld(true);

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

  // furniture / plants / people stay in front: the photo again, cut out by their mask
  if (front) {
    const cut = document.createElement("canvas");
    cut.width = width;
    cut.height = height;
    const cutCtx = cut.getContext("2d");
    cutCtx.drawImage(front, 0, 0, width, height);
    cutCtx.globalCompositeOperation = "source-in";
    cutCtx.drawImage(photo, 0, 0, width, height);
    ctx.drawImage(cut, 0, 0);
  }
  return { result, drawn };
}

// ------------------------------------------------------------------ drawing on the visible canvas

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

function drawMarkers(points, pointer) {
  if (!points || !points.length) return;
  const ctx = ui.canvas.getContext("2d");
  const size = Math.max(ui.canvas.width, ui.canvas.height);
  const radius = Math.max(4, 0.008 * size);
  const all = pointer && points.length === 1 ? [...points, pointer] : points;
  ctx.save();
  if (all.length === 2) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = Math.max(3, 0.005 * size);
    ctx.setLineDash([2.5 * radius, 1.5 * radius]);
    ctx.beginPath();
    ctx.moveTo(all[0][0], all[0][1]);
    ctx.lineTo(all[1][0], all[1][1]);
    ctx.stroke();
    ctx.strokeStyle = "rgba(249, 115, 22, 1)";
    ctx.lineWidth = Math.max(1.5, 0.0025 * size);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const [x, y] of points) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = "rgba(249, 115, 22, 1)";
    ctx.fill();
    ctx.lineWidth = Math.max(2, 0.3 * radius);
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
  }
  ctx.restore();
}

function redraw() {
  if (state.marking) {
    show(state.photo);                         // mark on the plain photo: the real window is visible
    drawMarkers(state.clicks, state.pointer);
  } else if (state.result) {
    show(state.result);
  } else if (state.photo) {
    show(state.photo);
    drawMarkers(state.cfg && state.cfg.markers, null);
  }
}

// mouse position -> photo pixels (the canvas keeps the photo's aspect inside its box)
function toPhoto(event) {
  const rect = ui.canvas.getBoundingClientRect();
  const w = ui.canvas.width;
  const h = ui.canvas.height;
  const scale = Math.min(rect.width / w, rect.height / h);
  const x = (event.clientX - rect.left - (rect.width - w * scale) / 2) / scale;
  const y = (event.clientY - rect.top - (rect.height - h * scale) / 2) / scale;
  if (x < 0 || y < 0 || x > w || y > h) return null;
  return [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
}

// ------------------------------------------------------------------ marking the rod ends

function startMarking() {
  if (!state.photo) return;
  state.marking = true;
  state.clicks = [];
  state.pointer = null;
  setHint("Click the LEFT end of the curtain rod (where the rod should start).");
  updateButtons();
  redraw();
}

function stopMarking() {
  state.marking = false;
  state.clicks = [];
  state.pointer = null;
  setHint("");
  updateButtons();
  redraw();
}

ui.mark.addEventListener("click", () => (state.marking ? stopMarking() : startMarking()));

ui.auto.addEventListener("click", () => {
  setStatus("Back to the automatic rod position ...");
  trigger("submit", { rod: null });
});

ui.canvas.addEventListener("click", (event) => {
  if (!state.marking) return;
  const point = toPhoto(event);
  if (!point) return;
  state.clicks.push(point);
  if (state.clicks.length === 1) {
    setHint("Now click the RIGHT end of the curtain rod.");
    redraw();
    return;
  }
  const rod = state.clicks.slice(0, 2);
  state.marking = false;
  state.pointer = null;
  setHint("");
  updateButtons();
  show(state.photo);
  drawMarkers(rod, null);
  setStatus("Placing the curtain on your rod ...");
  trigger("submit", { rod });
});

ui.canvas.addEventListener("mousemove", (event) => {
  if (!state.marking || state.clicks.length !== 1) return;
  state.pointer = toPhoto(event);
  redraw();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && state.marking) stopMarking();
});

// ------------------------------------------------------------------ update loop

async function update() {
  const raw = props.value;
  let cfg = null;
  if (raw) {
    try { cfg = typeof raw === "string" ? JSON.parse(raw) : raw; } catch (e) { cfg = null; }
  }
  const token = ++state.token;
  state.marking = false;
  state.clicks = [];
  setHint("");

  if (!cfg || !cfg.image_url) {
    state.cfg = null;
    state.result = null;
    state.photo = null;
    setBusy(false);
    setStatus("");
    updateButtons();
    return;
  }
  state.cfg = cfg;

  if (cfg.photo_only || !cfg.model_url) {           // photo before "Apply Curtain"
    try {
      const photo = await loadPhoto(cfg.image_url);
      if (token !== state.token) return;
      state.photo = photo;
      state.result = null;
      updateButtons();
      redraw();
      setStatus(cfg.message || (cfg.markers ? "Rod ends marked. Choose a curtain and click Apply Curtain." : ""));
    } catch (error) {
      if (token === state.token) setStatus(error.message || String(error), true);
    }
    return;
  }

  setBusy(true);
  setStatus("Rendering " + (cfg.model_name || "curtain") + " ...");
  try {
    const libs = await loadLibs();
    const [photo, model, front] = await Promise.all([
      loadPhoto(cfg.image_url), loadModel(libs, cfg.model_url), loadFront(cfg.front_url),
    ]);
    if (token !== state.token) return;            // a newer request is already running

    const { result, drawn } = render(libs, cfg, photo, model, front);
    state.photo = photo;
    state.result = result;
    state.name = (cfg.model_name || "curtain").replace(/[^a-z0-9]+/gi, "_").toLowerCase();
    updateButtons();
    redraw();
    if (drawn === 0) {
      setStatus("The curtain is outside the photo with these settings. Reduce the size or move it back.", true);
    } else {
      let message = cfg.message || "";
      if (model.hasRod) message += " (This model has its own rod, so it is placed as one piece.)";
      setStatus(message);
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

const showBefore = (event) => {
  event.preventDefault();
  if (state.photo && state.result) show(state.photo);
};
const showAfter = () => { if (state.result && !state.marking) show(state.result); };
ui.compare.addEventListener("pointerdown", showBefore);
ui.compare.addEventListener("pointerup", showAfter);
ui.compare.addEventListener("pointerleave", showAfter);
ui.compare.addEventListener("pointercancel", showAfter);

updateButtons();
setBusy(false);
watch("value", update);
update();
// load three.js early so the first "Apply Curtain" is quick
loadLibs().catch((error) => setStatus(error.message, true));
