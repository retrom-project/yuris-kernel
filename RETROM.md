# Retrom browser integration

`master` mirrors upstream `NotFaceGUI/yuris-kernel`. Retrom maintains `retrom/g21c5d1c24c4e`,
based on upstream commit `21c5d1c24c4eab018eb09b5f094a6b35b3be6a2c` (`v0.5.6+`).
Use `feat/*`, `fix/*`, `build/*`, or `sync/upstream-*` branches for changes.
The authoritative baseline, ABI, and immutable release names are in `retrom-fork.json`.

## Architecture

- `crates/yu-platform/host-retrom` compiles `yu-engine`, `yu-backend-wgpu` (WebGL2 via `wgpu`),
  and `yu-backend-soft` (automatic fallback) to `wasm32-unknown-unknown` with `wasm-bindgen 0.2.130`.
- Game files arrive on demand over Retrom Public Content I/O via a dedicated Web Worker
  using `SharedArrayBuffer` + `Atomics.wait` (`yurisReadAt`) with bounded range/small-file caching
  and foreground-prioritized concurrent range prefetching. Large `.ypf` packs are never buffered
  wholesale into WASM memory.
- Native `.sd` saves run through `yu-save::SaveFs` overlaid over read-only game `save/` files
  and synchronized to the Worker `SaveStore`.
- Audio is mixed in pure Rust (`yu-sound`) and streamed to an AudioWorklet (`audio-worklet.mjs`).
- Text rendering uses an injected pinned OFL CJK font (`font.ttf`) alongside native v555 bitmap glyphs.

## Build candidate

```sh
.github/rpg-runtime/build-candidate.sh /absolute/empty/output
```
