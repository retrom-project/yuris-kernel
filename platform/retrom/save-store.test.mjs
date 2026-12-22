import test from "node:test";
import assert from "node:assert/strict";
import {SaveStore, savePath} from "./save-store.mjs";

test("savePath normalizes lowercase and rejects traversal", () => {
  assert.equal(savePath("SAVE00001.SD"), "save00001.sd");
  assert.equal(savePath("sub/Save00002.sd"), "sub/save00002.sd");
  assert.throws(() => savePath("../escape.sd"), /YURIS_SAVE_PATH_INVALID/);
  assert.throws(() => savePath("a\\b.sd"), /YURIS_SAVE_PATH_INVALID/);
  assert.throws(() => savePath(""), /YURIS_SAVE_PATH_INVALID/);
});

test("SaveStore distinguishes system files from player progress saves and round-trips", () => {
  const store = new SaveStore("digest-1");
  store.write("config.sd", new Uint8Array(256).fill(1));
  store.write("global.sd", new Uint8Array(256).fill(2));
  assert.equal(store.status().progress, false);
  assert.throws(() => store.export(), /YURIS_NO_SAVE/);

  const slotBytes = new Uint8Array(128).fill(7);
  store.write("save00001.sd", slotBytes);
  const st = store.status();
  assert.equal(st.progress, true);
  assert.equal(st.changed, true);

  const exported = store.export();
  store.acknowledge(exported.revision);
  assert.equal(store.status().changed, false);

  const restored = new SaveStore("digest-1", exported.snapshot);
  assert.equal(restored.status().progress, true);
  assert.deepEqual([...restored.files.get("save00001.sd")], [...slotBytes]);
});

test("SaveStore recognizes schs and qsave progress slots", () => {
  for (const name of ["qsave00001.sd", "asave00001.sd", "schs50001.sd"]) {
    const store = new SaveStore("digest-2");
    store.write(name, new Uint8Array(128).fill(3));
    assert.equal(store.status().progress, true, `expected progress for ${name}`);
  }
});

test("SaveStore marks screenshot UNCHANGED when only system files change", () => {
  const store = new SaveStore("digest-3");
  store.write("save00001.sd", new Uint8Array(128).fill(5));
  const first = store.export();
  assert.equal(first.screenshot, undefined);
  store.acknowledge(first.revision);

  // Restored launch or system write without new player progress slot
  store.write("global.sd", new Uint8Array(128).fill(9));
  assert.equal(store.status(Date.now(), false).changed, false);
  assert.equal(store.status(Date.now(), true).changed, true);
  assert.equal(store.status(Date.now() + 31_000, false).changed, true);
  const sysOnly = store.export();
  assert.equal(sysOnly.screenshot, "UNCHANGED");
  store.acknowledge(sysOnly.revision);

  // New player progress save advances savePoint and requests a fresh screenshot
  store.write("save00002.sd", new Uint8Array(128).fill(6));
  assert.equal(store.status(Date.now(), false).changed, true);
  const next = store.export();
  assert.equal(next.screenshot, undefined);
});

test("SaveStore updates cached base64 on write/remove and matches JSON size", () => {
  const store = new SaveStore("digest-4");
  const a = new Uint8Array(100).fill(1);
  const b = new Uint8Array(100).fill(2);
  store.write("save00001.sd", a);
  store.write("sys.sd", b);
  const first = store.export();
  assert.equal(first.snapshot.files.length, 2);

  // Overwrite one file: cached base64 must invalidate and reflect new bytes.
  const b2 = new Uint8Array(100).fill(9);
  store.write("sys.sd", b2);
  const second = store.export();
  const restored = new SaveStore("digest-4", second.snapshot);
  assert.deepEqual([...restored.files.get("save00001.sd")], [...a]);
  assert.deepEqual([...restored.files.get("sys.sd")], [...b2]);

  // Remove file: must be absent from exported snapshot.
  store.remove("sys.sd");
  const third = store.export();
  assert.deepEqual(third.snapshot.files.map(f => f.path), ["save00001.sd"]);
});

test("SaveStore immediate flush on exit captures post-save system state (e.g. SUSPEND gsd.sd)", () => {
  const store = new SaveStore("digest-suspend");
  const t0 = 1_000_000;
  // 1. Game writes suspend slot save10001.sd; host exports and acknowledges immediately.
  store.write("save10001.sd", new Uint8Array(256).fill(1));
  assert.equal(store.status(t0, false).changed, true);
  const first = store.export();
  store.acknowledge(first.revision);
  assert.equal(store.status(t0 + 100, false).changed, false);

  // 2. Game updates gsd.sd with suspend-resume flag and exits 500ms later (well below 30s delay).
  store.write("gsd.sd", new Uint8Array(256).fill(2));
  assert.equal(store.status(t0 + 600, false).changed, false);
  const onExitStatus = store.status(t0 + 600, true);
  assert.equal(onExitStatus.progress, true);
  assert.equal(onExitStatus.changed, true);

  const finalExport = store.export();
  assert.equal(finalExport.screenshot, "UNCHANGED");
  const restored = new SaveStore("digest-suspend", finalExport.snapshot);
  assert.deepEqual([...restored.files.get("gsd.sd")], [...new Uint8Array(256).fill(2)]);
});
