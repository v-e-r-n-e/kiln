# Specification: EMBERCRYPT — Traditional Coffee-Break Roguelike

Build a single, self-contained, zero-dependency HTML5 Canvas game at `artifacts/index.html` (no external CDN URLs, no external web fonts, no external images or audio files).

The game is **EMBERCRYPT**: an extremely traditional, tightly balanced **5-floor coffee-break roguelike** (5–10 minute run) inspired by *Rogue*, *Brogue*, and *NetHack*, rendered in a **crisp, slightly pixelated classic bitmap font** with **gorgeous Brogue-style atmospheric dynamic lighting**.

## 1. Visual Craft & Classic Pixelated Presentation (Critical)
- **Classic Bitmap Font (pixelated, zero blur):**
  - **Pre-built 8×12 classic bitmap font provided:** Read `$KILN_INPUTS/font_8x12.js` (`FONT_W = 8`, `FONT_H = 12`, `FONT_HEX` for ASCII 32–126, plus `getGlyphRows(ch)`) and embed it **directly** inside `artifacts/index.html` (do NOT spend turns regenerating a font from scratch).
  - Render glyphs onto an offscreen canvas/ImageData atlas and blit with `imageSmoothingEnabled = false` and CSS `image-rendering: pixelated; image-rendering: crisp-edges`.
  - Render at an integer pixel scale (e.g., 2× on a crisp native pixel grid) on a full-viewport centered dark slate/obsidian backdrop so every glyph feels like an authentic, slightly pixelated classic DOS/Brogue terminal—never blurry browser sans-serif.
- **Gorgeous Dynamic Lighting & Atmosphere:**
  - **Symmetric shadowcasting Field of View (FOV):** Walls (`#`) and closed doors (`+`) cleanly block sight and light without ray-marching wall leaks.
  - **Multi-source colored lighting:**
    - Player carries a warm golden-amber flickering **Lantern** whose radius scales smoothly with Lantern Oil and gently flickers over real time (subtle harmonic/noise flicker—never strobing).
    - Environmental light sources placed naturally in the dungeon: warm orange **wall braziers** (`^` or `&`), cool eerie cyan **bioluminescent crystal/fungi** (`*`), glowing crimson **lava/magma pools** (`~` on deeper floors), and a radiant golden aura around the **Amulet** (`"`).
    - **Smooth inverse-square / radial light falloff** blended additively per tile onto both tile foreground glyphs AND subtle floor/wall background shading (so stone walls catch warm light on their visible faces and fall into deep shadow behind them).
    - **Explored memory fog of war:** Previously seen tiles outside current FOV dim into a rich, cool nocturnal slate-blue tint so dungeon geometry remains readable while preserving tension.
    - **Atmospheric polish:** Subtle soft radial light halo/bloom pass on the canvas, gentle drifting warm dust motes/embers in lit rooms, subtle edge vignette, brief crisp melee bump/hit flash & floating damage numbers, and subtle animated shimmer on water/lava/braziers.
- **Traditional ASCII Symbology & Rich Palette:**
  - `@` Player (warm ivory/gold)
  - `#` Stone wall (shaded warm-ochre near fire, cool slate in memory), `.` Floor (subtle micro-variation in tone so rooms feel tactile), `+` Closed door, `'` Open door, `>` Stairs down, `~` Shallow water or glowing chasm/lava
  - Monsters: `r` Crypt Rat, `g` Goblin Skirmisher, `s` Skeleton, `o` Orc Brute, `w` Shade/Wraith, `D` Crypt Warden (Depth 5 boss)
  - Items: `!` Potion, `?` Scroll, `)` Weapon, `[` Armor, `$` Gold, `"` Amulet of Embers (Depth 5)

## 2. Extremely Traditional Roguelike Gameplay (5 Floors, Coffee-Break Pacing)
- **Procedural Dungeon Generation (Deterministic via Seed):**
  - Grid size around `60×34` (or `56×32` — crisp, classic proportions fitting comfortably with a classic HUD on 1280×800 and 1440×900 viewports).
  - Rooms (rectangular + occasional pillared/alcoved halls) connected by winding corridors and doors (`+`), with decorative braziers, water/lava pools, and guaranteed **100% BFS walkability** from player spawn to stairs (`>`) on floors 1–4 and to the Amulet (`"`) on floor 5.
  - Deterministic PRNG (e.g., Mulberry32/xoshiro) seeded by `?seed=<int>` URL param or `window.__GAME__.init(seed)`.
- **Controls (Pure Turn-Based, Responsive):**
  - Movement & bump-to-attack: Arrow keys, `hjkl` + `yubn` (vi keys), WASD, and numpad.
  - `.` or `Space`: wait 1 turn (rest/regain HP slowly when safe).
  - `g` or `,`: pick up item (also allow walking onto gold `$` for auto-pickup).
  - `>` or `Enter` on stairs: descend to next depth.
  - `1`–`9`: use/equip inventory slot directly.
  - `?`: toggle clean in-canvas/overlay help legend.
  - `r`: start a new run (fresh seed) on death/victory (or anytime with confirm).
  - Mouse hover over any visible/explored tile shows a clean 1-line classic inspect tooltip (tile name, monster HP/intent, light level).
- **Tactical Mechanics & Roster:**
  - **6 distinct monsters** scaling smoothly across depths 1–5:
    - `r` Rat (Depth 1–2): fast/low HP pack pest
    - `g` Goblin (Depth 1–3): skirmisher that retreats when injured
    - `s` Skeleton (Depth 2–4): disciplined melee fighter
    - `o` Orc Brute (Depth 3–5): high HP/ATK, telegraphs a heavy blow
    - `w` Wraith (Depth 3–5): drains lantern oil on hit and moves eerily
    - `D` Crypt Warden (Depth 5): formidable boss guarding the Amulet `"`
  - **Tactical items** (meaningful choices, not filler):
    - Potions (`!`): Healing, Liquid Fire (ignites nearby tiles/foes + emits bright light!), Lantern Oil (restores oil & boosts light radius), Frost (chills/slows nearby enemies)
    - Scrolls (`?`): Blink (tactical short teleport), Chain Lightning (arcs through adjacent foes), Magic Mapping (reveals floor layout), Enchant (upgrades equipped weapon or armor +1)
    - Gear: Weapons `)` (Dagger, Arming Sword, Spear, Runeblade) and Armor `[` (Leather, Chainmail, Plate)
  - **Lantern Oil & HP Regen:** Gentle forward pressure—oil slowly ticks down each turn (narrowing vision if neglected, never instant-killing, refillable via Oil Flasks and braziers), while HP regenerates slowly during quiet turns.
  - **Win / Loss:** Pick up the Amulet `"` on Depth 5 (after defeating or outsmarting the Warden) for a crisp **Victory screen** with score/seed/turns/kills; dropping to `<= 0 HP` shows a classic **Tombstone / Death screen** with cause of death, score, seed, and `r` to dive again.
- **Classic HUD Layout:**
  - Clean, understated traditional sidebar or top/bottom framing using the exact same pixelated monospace aesthetic:
    - Title (`EMBERCRYPT`), Depth (`D:1/5`), HP bar, Lantern Oil bar, ATK / DEF, Equipped Weapon & Armor, Gold, Turns, Seed
    - Numbered inventory list (`1–9`) with item glyphs & colors
    - Rolling 5–7 line color-coded combat/event message log
    - Hover inspect bar + compact keybind legend

## 3. Deterministic Headless Test Hook (`window.__GAME__`)
Expose a clean `window.__GAME__` object so automated checks can run the game headlessly (including under JavaScriptCore without a real browser) and verify mechanics & rendering:
- `window.__GAME__.init(seed)` — initializes/resets a deterministic run with integer `seed` and renders frame 0.
- `window.__GAME__.getState()` — returns plain object:
  - `{ seed, depth, maxDepth, turn, status, width, height, player: { x, y, hp, maxHp, oil, maxOil, atk, def, gold, inventory }, stairs: { x, y } | null, amulet: { x, y } | null, monsters: [{ x, y, glyph, name, hp, maxHp }], items: [{ x, y, glyph, name }], tiles: string[][] (or 1D/2D walkable/glyph grid), visible: boolean[][], explored: boolean[][] }`
  - `status` must be `"playing"`, `"won"`, or `"dead"`.
- `window.__GAME__.step(action)` — executes one deterministic turn (`"n"|"s"|"e"|"w"|"ne"|"nw"|"se"|"sw"|"wait"|"pickup"|"descend"|"use:1"..|"restart"`) and returns updated state.
- `window.__GAME__.getLightAt(x, y)` — returns `{ r, g, b, intensity }` (numbers, `intensity >= 0`) at tile `(x, y)` after lighting calculation.
- `window.__GAME__.render(timeMs)` — renders a frame at `timeMs` onto the main `<canvas>` (must work cleanly with standard Canvas 2D context methods).
- Ensure script initialization degrades gracefully when executed inside a headless JS engine with minimal mocked `window`/`document`/`canvas` (e.g., guard `requestAnimationFrame` if absent).
