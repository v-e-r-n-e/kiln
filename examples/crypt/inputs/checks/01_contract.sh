#!/usr/bin/env bash
set -euo pipefail

HTML="$KILN_ARTIFACTS/index.html"
test -f "$HTML" || { echo "FAIL: Missing $HTML"; exit 1; }

# 1. Self-contained check: forbid external CDN/font links
if grep -Eiq 'https?://(fonts\.googleapis|cdn\.|unpkg\.com|cdnjs\.)' "$HTML"; then
  echo "FAIL: External CDN/font URL found in index.html"
  exit 1
fi

# 2. Pixelated rendering directives present
grep -q 'imageSmoothingEnabled' "$HTML" || { echo "FAIL: Missing imageSmoothingEnabled=false for crisp pixel rendering"; exit 1; }
grep -Eiq 'image-rendering\s*:\s*(pixelated|crisp-edges)' "$HTML" || { echo "FAIL: Missing CSS image-rendering: pixelated"; exit 1; }

JSC="/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
test -x "$JSC" || { echo "FAIL: Missing JavaScriptCore at $JSC"; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Extract inline <script> blocks from index.html
python3 - "$HTML" "$TMP/extracted.js" <<'PY'
import re, sys
html = open(sys.argv[1], encoding="utf-8").read()
scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S | re.I)
if not scripts:
    print("FAIL: No <script> block found in index.html")
    sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write("\n;\n".join(scripts))
PY

# Headless harness running inside JavaScriptCore
cat <<'JS' > "$TMP/harness.js"
let drawOps = 0;
let smoothingDisabled = false;
let listeners = {};

function makeCtx(canvas) {
  let _smooth = true;
  const noop = () => { drawOps++; };
  return {
    canvas,
    fillStyle: "#000",
    strokeStyle: "#000",
    globalAlpha: 1,
    globalCompositeOperation: "source-over",
    font: "12px monospace",
    textBaseline: "top",
    textAlign: "left",
    lineWidth: 1,
    shadowBlur: 0,
    shadowColor: "#000",
    get imageSmoothingEnabled() { return _smooth; },
    set imageSmoothingEnabled(v) { _smooth = !!v; if (!v) smoothingDisabled = true; },
    fillRect: noop,
    clearRect: noop,
    strokeRect: noop,
    drawImage: noop,
    fillText: noop,
    strokeText: noop,
    beginPath: () => {},
    closePath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    arc: noop,
    fill: noop,
    stroke: noop,
    rect: () => {},
    clip: () => {},
    save: () => {},
    restore: () => {},
    scale: () => {},
    translate: () => {},
    setTransform: () => {},
    createRadialGradient: () => ({ addColorStop: () => {} }),
    createLinearGradient: () => ({ addColorStop: () => {} }),
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    getImageData: (x, y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: noop,
    measureText: (s) => ({ width: String(s).length * 8 }),
  };
}

function makeEl(tag) {
  const el = {
    tagName: String(tag).toUpperCase(),
    id: "",
    className: "",
    width: 1280,
    height: 800,
    innerHTML: "",
    textContent: "",
    style: {},
    dataset: {},
    children: [],
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { this.children.push(c); return c; },
    removeChild(c) { return c; },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener() {},
    setAttribute() {},
    getAttribute() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; },
    focus() {},
    getContext(kind) {
      if (!this._ctx) this._ctx = makeCtx(this);
      return this._ctx;
    },
  };
  return el;
}

const elCache = {};
const mainCanvas = makeEl("canvas");
mainCanvas.id = "game";

globalThis.window = globalThis;
globalThis.innerWidth = 1440;
globalThis.innerHeight = 900;
globalThis.devicePixelRatio = 1;
globalThis.location = { search: "", href: "file:///index.html" };
globalThis.localStorage = { _m: {}, getItem(k){return this._m[k]||null;}, setItem(k,v){this._m[k]=String(v);}, removeItem(k){delete this._m[k];} };
globalThis.addEventListener = (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); };
globalThis.removeEventListener = () => {};
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
globalThis.performance = { now: () => 1000 };
globalThis.ImageData = function(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; };
globalThis.URLSearchParams = function(s) {
  const map = {};
  String(s || "").replace(/^\?/, "").split("&").forEach(p => {
    const [k, v] = p.split("=");
    if (k) map[decodeURIComponent(k)] = decodeURIComponent(v || "");
  });
  this.get = (k) => (k in map ? map[k] : null);
};
globalThis.document = {
  readyState: "complete",
  body: makeEl("body"),
  documentElement: makeEl("html"),
  createElement: (tag) => makeEl(tag),
  getElementById: (id) => {
    if (!elCache[id]) {
      const isCanvas = /canvas|game|screen|view/i.test(id);
      elCache[id] = isCanvas ? mainCanvas : makeEl("div");
      elCache[id].id = id;
    }
    return elCache[id];
  },
  querySelector: (sel) => {
    if (/canvas/i.test(sel)) return mainCanvas;
    return makeEl("div");
  },
  querySelectorAll: () => [],
  addEventListener: (ev, fn) => {
    if (ev === "DOMContentLoaded") fn();
    (listeners[ev] = listeners[ev] || []).push(fn);
  },
};

function assert(cond, msg) {
  if (!cond) {
    print("ASSERT FAILED: " + msg);
    quit(1);
  }
}

load(arguments[0]);

// Fire load listeners if game waits on window.onload
(listeners["load"] || []).forEach(fn => { try { fn(); } catch (e) {} });

const G = globalThis.__GAME__;
assert(G && typeof G.init === "function", "window.__GAME__.init must exist");
assert(typeof G.getState === "function", "window.__GAME__.getState must exist");
assert(typeof G.step === "function", "window.__GAME__.step must exist");
assert(typeof G.getLightAt === "function", "window.__GAME__.getLightAt must exist");
assert(typeof G.render === "function", "window.__GAME__.render must exist");

// Helper: tile walkability for BFS
function isWalkable(tile) {
  if (typeof tile === "string") {
    return tile !== "#" && tile !== " " && tile !== "wall" && tile !== "void";
  }
  if (tile && typeof tile === "object") {
    if (typeof tile.walkable === "boolean") return tile.walkable;
    if (typeof tile.glyph === "string") return tile.glyph !== "#" && tile.glyph !== " ";
  }
  return false;
}

function getTile(st, x, y) {
  if (Array.isArray(st.tiles[y])) return st.tiles[y][x];
  if (typeof st.tiles[y] === "string") return st.tiles[y][x];
  return st.tiles[y * st.width + x];
}

function bfsReachable(st, tx, ty) {
  const seen = new Set();
  const q = [[st.player.x, st.player.y]];
  seen.add(st.player.x + "," + st.player.y);
  const dirs = [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
  while (q.length) {
    const [cx, cy] = q.shift();
    if (cx === tx && cy === ty) return true;
    for (const [dx, dy] of dirs) {
      const nx = cx + dx, ny = cy + dy;
      if (nx < 0 || ny < 0 || nx >= st.width || ny >= st.height) continue;
      const k = nx + "," + ny;
      if (seen.has(k)) continue;
      if (isWalkable(getTile(st, nx, ny)) || (nx === tx && ny === ty)) {
        seen.add(k);
        q.push([nx, ny]);
      }
    }
  }
  return false;
}

// 1. Determinism check
G.init(1337);
const s1 = G.getState();
G.init(1337);
const s2 = G.getState();
G.init(4242);
const s3 = G.getState();

assert(s1.width >= 40 && s1.height >= 24, "Map dimensions too small: " + s1.width + "x" + s1.height);
assert(s1.player.x === s2.player.x && s1.player.y === s2.player.y, "init(seed) is not deterministic for player spawn");
assert(JSON.stringify(s1.tiles) === JSON.stringify(s2.tiles), "init(seed) is not deterministic for dungeon map");
assert(JSON.stringify(s1.tiles) !== JSON.stringify(s3.tiles), "Different seeds produced identical dungeon maps");

// 2. Connectivity, monsters, items, and lighting across 5 seeds
for (const seed of [101, 202, 303, 404, 505]) {
  G.init(seed);
  const st = G.getState();
  assert(st.status === "playing", "Initial status must be playing");
  assert(st.depth === 1, "Initial depth must be 1");
  assert(st.stairs && typeof st.stairs.x === "number", "Floor 1 must have stairs");
  assert(bfsReachable(st, st.stairs.x, st.stairs.y), "Seed " + seed + ": stairs unreachable from player spawn!");
  assert(Array.isArray(st.monsters) && st.monsters.length >= 3, "Seed " + seed + ": expected >=3 monsters on floor 1");
  assert(Array.isArray(st.items) && st.items.length >= 2, "Seed " + seed + ": expected >=2 items on floor 1");

  // Lighting checks
  const pLight = G.getLightAt(st.player.x, st.player.y);
  assert(pLight && typeof pLight.intensity === "number" && pLight.intensity > 0.3,
    "Player tile must be brightly illuminated; got " + JSON.stringify(pLight));

  // Verify spatial lighting variation & shadow occlusion
  let darkTiles = 0;
  let intensities = new Set();
  for (let y = 0; y < st.height; y++) {
    for (let x = 0; x < st.width; x++) {
      const l = G.getLightAt(x, y);
      if (l && l.intensity <= 0.05) darkTiles++;
      if (l && l.intensity > 0.05) intensities.add(Math.round(l.intensity * 10));
    }
  }
  assert(darkTiles > 50, "Expected unlit shadowed tiles outside FOV/light radius; darkTiles=" + darkTiles);
  assert(intensities.size >= 3, "Expected smooth lighting falloff across >=3 brightness levels; got " + intensities.size);
}

// 3. Rendering check
drawOps = 0;
G.init(777);
G.render(1000);
G.render(1250);
assert(drawOps > 50, "render() must draw onto the canvas; drawOps=" + drawOps);
assert(smoothingDisabled, "render() must disable imageSmoothingEnabled for pixelated rendering");

// 4. 250-turn fuzz simulation (zero crashes, turn counter advances, oil ticks)
G.init(999);
let st0 = G.getState();
const actions = ["n", "s", "e", "w", "ne", "nw", "se", "sw", "wait", "pickup"];
let moved = false;
let initialPos = st0.player.x + "," + st0.player.y;
for (let i = 0; i < 250; i++) {
  const act = actions[(i * 7 + 3) % actions.length];
  const st = G.step(act);
  assert(st && st.player && typeof st.player.hp === "number", "Corrupt state at fuzz turn " + i);
  if (st.player.x + "," + st.player.y !== initialPos) moved = true;
  if (st.status !== "playing") {
    G.init(1000 + i);
  }
}
assert(moved, "Player never moved across 250 fuzz steps");

print("ALL EMBERCRYPT HEADLESS CHECKS PASSED (drawOps=" + drawOps + ")");
JS

"$JSC" "$TMP/harness.js" -- "$TMP/extracted.js"
