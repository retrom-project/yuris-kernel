# Retrom browser integration

`master` mirrors upstream `NotFaceGUI/yuris-kernel`. Retrom maintains `retrom/g464f6a6bf6bd`,
based on upstream commit `464f6a6bf6bd1c535df07ca3265dec40a32ccbf6` (`v0.5.5`).
Use `feat/*`, `fix/*`, `build/*`, or `sync/upstream-*` branches for changes.
The authoritative baseline, ABI, and immutable release names are in `retrom-fork.json`.

## Architecture

- `crates/yu-platform/host-retrom` compiles `yu-engine` (without `wgpu`) and `yu-backend-soft`
  to `wasm32-unknown-unknown` with `wasm-bindgen 0.2.130`.
- Game files arrive on demand over Retrom Public Content I/O via a dedicated Web Worker
  using `SharedArrayBuffer` + `Atomics.wait` (`yurisReadAt`). Large `.ypf` packs are never
  buffered wholesale into WASM memory.
- Native `.sd` saves run through `yu-save::SaveFs` overlaid over read-only game `save/` files
  and synchronized to the Worker `SaveStore`.
- Audio is mixed in pure Rust (`yu-sound`) and streamed to an AudioWorklet (`audio-worklet.mjs`).
- Text rendering uses an injected pinned OFL CJK font (`font.ttf`) alongside native v555 bitmap glyphs.

## Build candidate

```sh
.github/rpg-runtime/build-candidate.sh /absolute/empty/output
```
