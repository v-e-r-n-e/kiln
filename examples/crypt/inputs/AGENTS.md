# AGENTS.md — EMBERCRYPT Craftsmanship & Toy Ban

- **Aesthetic anchor:** Brogue (colored dynamic lighting, warm flickering torches, cool blue memory fog, crisp ASCII legibility) + classic DOS/VGA roguelike restraint.
- **TOY BAN:**
  - NO external URLs, Google Fonts, CDN scripts, or external image files. Must be 100% self-contained in `artifacts/index.html`.
  - NO blurry system sans-serif rendering on the dungeon map. Embed `$KILN_INPUTS/font_8x12.js` directly into `artifacts/index.html` (do NOT waste turns rasterizing a new font from scratch) and draw with `imageSmoothingEnabled = false` and CSS `image-rendering: pixelated`.
  - Build incrementally and write `artifacts/index.html` early (aim for a crisp ~700–1,100 lines total—do not over-split into 10 tiny files), then run `$KILN_INPUTS/checks/01_contract.sh` early to lock in a working build before polishing lighting and gameplay.
  - NO flat unlit `#fff` on `#000` ASCII. Every visible tile must receive calculated colored lighting with smooth distance falloff, shadows behind walls, and cool-tinted explored memory fog.
  - NO broken raycasting that leaks through diagonal wall corners or leaves blind spots in open rooms. Use clean symmetric shadowcasting.
  - NO unreachable stairs, empty floors, stuck game states, or unhandled exceptions on any seed.
  - NO stubbed mechanics or fake `getLightAt` returning hardcoded constants. Lighting must genuinely be computed from real light sources + FOV occlusion.
- Keep the code modular, clean, and well-structured inside `artifacts/index.html` (clear separation between PRNG, BitmapFont, DungeonGen, FOV/Lighting, GameEngine, Renderer, Input/HUD).
