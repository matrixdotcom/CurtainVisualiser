// Curtain picker, run by gr.HTML(js_on_load=...) in app.py.
// Every curtain model (.glb / .gltf) is shown as a live 3D card rendered with three.js:
// hover = the curtain turns, drag = rotate it yourself, click = choose it.
// props.value (JSON from Python): {"models": [{id, label, url}], "selected": id}
// Choosing a card writes the new "selected" id back into props.value (read by Python).

const THREE_BASE = "https://cdn.jsdelivr.net/npm/three@0.160.0";
const DEFAULT_YAW = -0.5;      // three-quarter view: the folds show their depth
const DEFAULT_PITCH = 0.08;
const MAX_PARALLEL_LOADS = 3;

const grid = element.querySelector(".cp-grid");
const empty = element.querySelector(".cp-empty");

const st = {
  libs: null,
  gl: null,
  cards: new Map(),      // id -> card entry
  signature: "",
  selected: null,
  queue: [],
  loading: 0,
  raf: 0,
};

function readValue() {
  try {
    const value = props.value;
    return (typeof value === "string" ? JSON.parse(value || "{}") : value) || {};
  } catch (error) {
    return {};
  }
}

// ------------------------------------------------------------------ three.js

function loadLibs() {
  if (!st.libs) {
    st.libs = Promise.all([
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
      st.libs = null;
      throw error;
    });
  }
  return st.libs;
}

function getGL(THREE) {
  if (st.gl) return st.gl;
  const canvas = document.createElement("canvas");
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  canvas.addEventListener("webglcontextlost", () => { st.gl = null; });

  // studio light; the model turns, the lights stay -> the folds catch light and shadow
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8f877c, 0.85));
  const key = new THREE.DirectionalLight(0xffffff, 2.3);
  key.position.set(-1.4, 1.3, 2.0);
  const fill = new THREE.DirectionalLight(0xffffff, 0.55);
  fill.position.set(1.6, 0.2, 1.2);
  const rim = new THREE.DirectionalLight(0xffffff, 0.6);
  rim.position.set(0.3, 1.0, -2.0);
  scene.add(key, fill, rim);
  const pivot = new THREE.Group();
  scene.add(pivot);

  st.gl = { THREE, renderer, canvas, scene, pivot, camera: new THREE.PerspectiveCamera(28, 0.8, 0.01, 100) };
  return st.gl;
}

function prepare(THREE, gltf) {
  const root = gltf.scene || (gltf.scenes && gltf.scenes[0]);
  if (!root) throw new Error("no scene in the file");
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  if (box.isEmpty()) throw new Error("no visible mesh in the file");
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());

  root.traverse((object) => {
    if (!object.isMesh) return;
    object.frustumCulled = false;
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    for (const material of materials) {
      material.side = THREE.DoubleSide;
      material.needsUpdate = true;
    }
  });
  const holder = new THREE.Group();
  root.position.sub(center);          // model centred on the turning point
  holder.add(root);
  return { holder, size };
}

// ------------------------------------------------------------------ cards

function sizeCanvas(card) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(60, Math.round(card.canvas.clientWidth * ratio));
  const height = Math.round(width * 1.25);
  if (card.canvas.width !== width || card.canvas.height !== height) {
    card.canvas.width = width;
    card.canvas.height = height;
  }
}

function drawCard(card) {
  if (!card.model || !st.libs || !card.canvas.isConnected) return;
  const gl = st.gl;
  if (!gl) return;
  const { THREE, renderer, scene, camera, pivot } = gl;
  const width = card.canvas.width;
  const height = card.canvas.height;
  const current = renderer.getSize(new THREE.Vector2());
  if (current.x !== width || current.y !== height) renderer.setSize(width, height, false);

  // frame the whole model whatever way it is turned
  const { size } = card.model;
  const across = Math.max(size.x, size.z);
  const tanHalf = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  camera.aspect = width / height;
  const distance = 1.08 * (Math.max(size.y / 2 / tanHalf, across / 2 / (tanHalf * camera.aspect)) + across / 2);
  camera.position.set(0, size.y * 0.03, distance);
  camera.near = distance / 100;
  camera.far = distance * 10;
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();

  pivot.clear();                       // only this card's model on the turntable
  pivot.add(card.model.holder);
  pivot.rotation.set(card.pitch, card.yaw, 0);
  renderer.clear();
  renderer.render(scene, camera);

  const ctx = card.canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(gl.canvas, 0, 0, width, height);
}

function setSelectedClass() {
  for (const [id, card] of st.cards) card.el.classList.toggle("cp-selected", id === st.selected);
}

function choose(id) {
  st.selected = id;
  setSelectedClass();
  const value = readValue();
  if (value.selected === id) return;
  value.selected = id;
  // Python reads the chosen curtain from this value; setting it also fires the
  // component's "change" event (so no extra trigger() here, that would send it twice)
  props.value = JSON.stringify(value);
}

function animate() {
  st.raf = 0;
  let running = false;
  const now = performance.now() / 1000;
  for (const card of st.cards.values()) {
    if (!card.model || card.drag) continue;
    if (card.hover) {
      card.yaw = DEFAULT_YAW + 0.95 * Math.sin((now - card.hoverStart) * 1.6);
      card.pitch += (DEFAULT_PITCH - card.pitch) * 0.1;
      drawCard(card);
      running = true;
    } else {
      // glide back to the normal view after hovering / dragging
      let diff = DEFAULT_YAW - card.yaw;
      diff = Math.atan2(Math.sin(diff), Math.cos(diff));
      const pitchDiff = DEFAULT_PITCH - card.pitch;
      if (Math.abs(diff) > 0.003 || Math.abs(pitchDiff) > 0.003) {
        card.yaw += diff * 0.12;
        card.pitch += pitchDiff * 0.12;
        drawCard(card);
        running = true;
      }
    }
  }
  if (running) st.raf = requestAnimationFrame(animate);
}

function wake() {
  if (!st.raf) st.raf = requestAnimationFrame(animate);
}

function addCard(model) {
  const el = document.createElement("div");
  el.className = "cp-card";
  el.setAttribute("role", "button");
  el.tabIndex = 0;
  el.title = model.label;
  el.innerHTML = '<canvas class="cp-canvas"></canvas><span class="cp-state">Loading 3D model...</span>'
    + '<span class="cp-badge">Selected</span><span class="cp-label"></span>';
  el.querySelector(".cp-label").textContent = model.label;
  grid.appendChild(el);

  const card = {
    id: model.id, url: model.url, el,
    canvas: el.querySelector(".cp-canvas"),
    stateEl: el.querySelector(".cp-state"),
    model: null, status: "idle",
    yaw: DEFAULT_YAW, pitch: DEFAULT_PITCH,
    hover: false, hoverStart: 0, drag: null,
  };

  el.addEventListener("pointerenter", () => {
    card.hover = true;
    card.hoverStart = performance.now() / 1000 - Math.asin(Math.max(-1, Math.min(1, (card.yaw - DEFAULT_YAW) / 0.95))) / 1.6;
    wake();
  });
  el.addEventListener("pointerleave", () => { card.hover = false; wake(); });
  el.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    card.drag = { x: event.clientX, y: event.clientY, yaw: card.yaw, pitch: card.pitch, moved: false };
    el.setPointerCapture(event.pointerId);
  });
  el.addEventListener("pointermove", (event) => {
    if (!card.drag) return;
    const dx = event.clientX - card.drag.x;
    const dy = event.clientY - card.drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) card.drag.moved = true;
    card.yaw = card.drag.yaw + dx * 0.012;
    card.pitch = Math.max(-0.6, Math.min(0.7, card.drag.pitch + dy * 0.008));
    drawCard(card);
  });
  const endDrag = () => {
    if (!card.drag) return;
    const moved = card.drag.moved;
    card.drag = null;
    if (!moved) choose(card.id);
    else {
      card.hoverStart = performance.now() / 1000;
      wake();
    }
  };
  el.addEventListener("pointerup", endDrag);
  el.addEventListener("pointercancel", () => { card.drag = null; wake(); });
  el.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      choose(card.id);
    }
  });

  st.cards.set(model.id, card);
  observer.observe(el);
}

// ------------------------------------------------------------------ loading (only cards in view)

function pump() {
  while (st.loading < MAX_PARALLEL_LOADS && st.queue.length) {
    const card = st.queue.shift();
    if (card.status === "queued" && card.el.isConnected) loadCard(card);
  }
}

async function loadCard(card) {
  card.status = "loading";
  st.loading += 1;
  try {
    const libs = await loadLibs();
    getGL(libs.THREE);
    const gltf = await libs.loader.loadAsync(card.url);
    card.model = prepare(libs.THREE, gltf);
    card.status = "ready";
    card.stateEl.textContent = "";
    card.el.classList.add("cp-ready");
    sizeCanvas(card);
    drawCard(card);
  } catch (error) {
    console.error("Curtain model failed to load:", card.url, error);
    card.status = "error";
    card.stateEl.textContent = "Could not load this 3D model";
    card.el.classList.add("cp-failed");
  } finally {
    st.loading -= 1;
    pump();
  }
}

const observer = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const card = [...st.cards.values()].find((c) => c.el === entry.target);
    if (card && card.status === "idle") {
      card.status = "queued";
      st.queue.push(card);
    }
  }
  pump();
}, { rootMargin: "300px" });

new ResizeObserver(() => {
  for (const card of st.cards.values()) {
    if (!card.model) continue;
    sizeCanvas(card);
    drawCard(card);
  }
}).observe(grid);

// ------------------------------------------------------------------ sync with Python

function sync() {
  const value = readValue();
  const models = Array.isArray(value.models) ? value.models : [];
  const signature = models.map((m) => `${m.id}|${m.url}`).join("\n");
  if (signature !== st.signature) {
    st.signature = signature;
    observer.disconnect();
    st.queue = [];
    st.cards.clear();
    grid.innerHTML = "";
    models.forEach(addCard);
  }
  st.selected = value.selected || null;
  setSelectedClass();
  empty.style.display = models.length ? "none" : "block";
}

watch("value", sync);
sync();
loadLibs().catch((error) => {
  empty.style.display = "block";
  empty.textContent = "Could not load three.js from the CDN (internet needed): " + error.message;
});
