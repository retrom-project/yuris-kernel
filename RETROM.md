# Retrom browser integration

`master` mirrors upstream `NotFaceGUI/yuris-kernel`. Retrom maintains `retrom/v0.5.9`,
based on upstream commit `da50d4837839de0980cebd4ec13c6c35f5756b21` (`v0.5.9`).
Use `feat/*`, `fix/*`, `build/*`, or `sync/upstream-*` branches for changes.
The authoritative baseline, ABI, and immutable release names are in `retrom-fork.json`.

## Architecture

- `crates/yu-platform/host-retrom` compiles `yu-engine`, `yu-backend-wgpu` (WebGL2 via `wgpu`),
  and `yu-backend-soft` (automatic fallback) to `wasm32-unknown-unknown` with `wasm-bindgen 0.2.130`.
- Game files arrive on demand over Retrom Public Content I/O via direct `SYNC_WORKER` channels
  (`createSyncGroupContentReader`, falling back to `SharedArrayBuffer` + `Atomics.wait` over
  `yurisReadAt`), paired with bounded range/small-file caching and Content I/O adaptive windowing.
  Large `.ypf` packs are never buffered wholesale into WASM memory.
- Native `.sd` saves run through `yu-save::SaveFs` overlaid over read-only game `save/` files
  and synchronized to the Worker `SaveStore`.
- Audio is mixed in pure Rust (`yu-sound`) and streamed to an AudioWorklet (`audio-worklet.mjs`).
- Text rendering uses an injected pinned OFL CJK font (`font.ttf`) alongside native v555 bitmap glyphs.

## Build candidate

```sh
.github/rpg-runtime/build-candidate.sh /absolute/empty/output
```
