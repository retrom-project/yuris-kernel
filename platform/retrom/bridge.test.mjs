import {test} from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import * as bridge from "./bridge.mjs";
import {MAX_DIRECT_READ_BYTES, readDirectChunked} from "./direct-read.mjs";

function setupEnv(t, extraOptions = {}) {
  const saved = new Map();
  const set = (key, value) => {
    saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    Object.defineProperty(globalThis, key, {value, writable: true, configurable: true});
  };
  t.after(() => {
    for (const [key, descriptor] of saved) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });

  class Port {
    closed = false;
    postMessage() {}
    close() {
      this.closed = true;
    }
  }
  class AudioNode {
    port = new Port();
    connect() {}
    disconnect() {}
  }
  class AudioContext {
    sampleRate = 48000;
    destination = {};
    audioWorklet = {addModule: async () => {}};
    createGain() {
      return Object.assign(new AudioNode(), {gain: {value: 1}});
    }
    async close() {}
    async resume() {}
    async suspend() {}
  }

  let workerSpawnCount = 0;
  class Worker {
    static instance = null;
    constructor() {
      workerSpawnCount += 1;
      Worker.instance = this;
      this.terminated = false;
      this.messages = [];
      this.transfers = [];
    }
    postMessage(message, transfer) {
      this.messages.push(message);
      this.transfers.push(transfer);
      if (message.type === "start") {
        this.shared = message.shared;
        queueMicrotask(() =>
          this.onmessage({
            data: {type: "started", frames: 1, progress: false, revision: "0", changed: false},
          }),
        );
      }
    }
    terminate() {
      this.terminated = true;
    }
  }

  set("crossOriginIsolated", true);
  set("window", new EventTarget());
  set("Worker", Worker);
  set("AudioContext", AudioContext);
  set("AudioWorkletNode", AudioNode);
  set("fetch", async () => new Response(new Uint8Array([0x00, 0x01, 0x00, 0x00])));

  const canvas = Object.assign(new EventTarget(), {
    style: {},
    focus() {},
    getBoundingClientRect: () => ({left: 0, top: 0, width: 1280, height: 720}),
    transferControlToOffscreen() {
      return {};
    },
  });
  const failures = [];
  return {
    options: {
      canvas,
      files: [{path: "data.ypf", sizeBytes: 16}],
      readFile: async () => new Uint8Array(4),
      identity: "yuris-test",
      restore: null,
      fontURL: "blob:font",
      workerURL: "blob:worker",
      wasmURL: "blob:wasm",
      audioWorkletURL: "blob:audio",
      onFailure: err => failures.push(err),
      ...extraOptions,
    },
    worker: () => Worker.instance,
    workerSpawnCount: () => workerSpawnCount,
    failures,
  };
}

test("registers retromYuris ABI on globalThis", () => {
  assert.equal(globalThis.retromYuris?.abi, "yuris-host-v1");
  assert.equal(globalThis.retromYuris?.create, bridge.create);
});

test("forwards null for absent, null, or empty textHook payloads", async t => {
  for (const textHook of [undefined, null, new Uint8Array(0), new ArrayBuffer(0)]) {
    const env = setupEnv(t, {textHook});
    const session = await bridge.create(env.options);
    const startMsg = env.worker().messages.find(m => m.type === "start");
    assert.equal(startMsg.textHook, null);
    assert.equal(env.worker().transfers[0].length, 3);
    await session.close();
  }
});

test("clones and transfers Uint8Array subarray and ArrayBuffer textHook without neutering caller", async t => {
  const backing = new Uint8Array([0xaa, 0xbb, 0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31, 0xcc]);
  const subarray = backing.subarray(2, 10);
  const env1 = setupEnv(t, {textHook: subarray});
  const s1 = await bridge.create(env1.options);
  const msg1 = env1.worker().messages.find(m => m.type === "start");
  assert.ok(msg1.textHook instanceof ArrayBuffer);
  assert.notEqual(msg1.textHook, backing.buffer);
  assert.deepEqual(
    [...new Uint8Array(msg1.textHook)],
    [0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31],
  );
  assert.ok(env1.worker().transfers[0].includes(msg1.textHook));
  assert.equal(subarray.byteLength, 8);
  assert.equal(backing.buffer.byteLength, 11);
  await s1.close();

  const rawBuf = new Uint8Array([1, 2, 3, 4]).buffer;
  const env2 = setupEnv(t, {textHook: rawBuf});
  const s2 = await bridge.create(env2.options);
  const msg2 = env2.worker().messages.find(m => m.type === "start");
  assert.ok(msg2.textHook instanceof ArrayBuffer);
  assert.notEqual(msg2.textHook, rawBuf);
  assert.deepEqual([...new Uint8Array(msg2.textHook)], [1, 2, 3, 4]);
  assert.ok(env2.worker().transfers[0].includes(msg2.textHook));
  assert.equal(rawBuf.byteLength, 4);
  await s2.close();
});

test("accepts cross-realm Uint8Array, DataView, and ArrayBuffer textHook payloads", async t => {
  const foreignU8 = vm.runInNewContext(
    "new Uint8Array([0, 0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31, 9]).subarray(1, 9)",
  );
  assert.equal(foreignU8 instanceof Uint8Array, false);
  const env1 = setupEnv(t, {textHook: foreignU8});
  const s1 = await bridge.create(env1.options);
  const msg1 = env1.worker().messages.find(m => m.type === "start");
  assert.ok(msg1.textHook instanceof ArrayBuffer);
  assert.deepEqual(
    [...new Uint8Array(msg1.textHook)],
    [0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31],
  );
  assert.ok(env1.worker().transfers[0].includes(msg1.textHook));
  await s1.close();

  const foreignBuf = vm.runInNewContext("new Uint8Array([9, 8, 7, 6]).buffer");
  assert.equal(foreignBuf instanceof ArrayBuffer, false);
  const env2 = setupEnv(t, {textHook: foreignBuf});
  const s2 = await bridge.create(env2.options);
  const msg2 = env2.worker().messages.find(m => m.type === "start");
  assert.ok(msg2.textHook instanceof ArrayBuffer);
  assert.deepEqual([...new Uint8Array(msg2.textHook)], [9, 8, 7, 6]);
  assert.ok(env2.worker().transfers[0].includes(msg2.textHook));
  await s2.close();

  const foreignView = vm.runInNewContext("new DataView(new Uint8Array([10, 20, 30, 40]).buffer, 1, 2)");
  const env3 = setupEnv(t, {textHook: foreignView});
  const s3 = await bridge.create(env3.options);
  const msg3 = env3.worker().messages.find(m => m.type === "start");
  assert.ok(msg3.textHook instanceof ArrayBuffer);
  assert.deepEqual([...new Uint8Array(msg3.textHook)], [20, 30]);
  await s3.close();
});

test("rejects invalid textHook option types with YURIS_TEXT_HOOK_INVALID before spawning Worker", async t => {
  for (const invalid of ["RTXTTHK1", 123, {}, [1, 2, 3], true]) {
    const env = setupEnv(t, {textHook: invalid});
    await assert.rejects(() => bridge.create(env.options), /YURIS_TEXT_HOOK_INVALID/);
    assert.equal(env.workerSpawnCount(), 0, "Worker must not be spawned on invalid textHook");
  }
});

test("surfaces early worker failure reason cleanly when create rejects", async t => {
  const env = setupEnv(t);
  class OnlyFailWorker {
    constructor() {
      this.messages = [];
      this.transfers = [];
      this.terminated = false;
    }
    postMessage(message, transfer) {
      this.messages.push(message);
      this.transfers.push(transfer);
      if (message.type === "start") {
        queueMicrotask(() =>
          this.onmessage({
            data: {type: "failure", error: "YURIS_TEXT_HOOK_INVALID: bad magic"},
          }),
        );
      }
    }
    terminate() {
      this.terminated = true;
    }
  }
  Object.defineProperty(globalThis, "Worker", {value: OnlyFailWorker, writable: true, configurable: true});
  await assert.rejects(() => bridge.create(env.options), /YURIS_TEXT_HOOK_INVALID: bad magic/);
  assert.equal(env.failures.length, 1);
});

test("forwards prioritized SYNC_WORKER groups, filters inactive .retrom metadata, and transfers ports", async t => {
  const opened = [];
  const ports = [];
  const env = setupEnv(t, {
    files: [
      {path: "readme.txt", sizeBytes: 100},
      {path: "pac/bn.ypf", sizeBytes: 1000},
      {path: "pac/cg.ypf", sizeBytes: 50000},
      {path: "pac/fx.ymv", sizeBytes: 20000},
      {path: "game.exe", sizeBytes: 4000},
      {path: ".retrom/launches/cn.json", sizeBytes: 200},
      {path: ".retrom/patches/inactive/patch.ypf", sizeBytes: 9000},
      {path: ".retrom/patches/cn/patch.ypf", sizeBytes: 3000},
      {path: ".retrom/patches/cn/font.ttf", sizeBytes: 8000},
    ],
    overlayRoots: [".retrom/patches/cn"],
    syncClientURL: "blob:sync-client",
    openSyncGroup: async paths => {
      opened.push(paths);
      const port = {closed: false, close() { this.closed = true; }};
      ports.push(port);
      return {port, files: paths.map(path => ({path}))};
    },
  });
  const session = await bridge.create(env.options);
  assert.equal(opened.length, 1);
  assert.deepEqual(opened[0], [
    ".retrom/patches/cn/patch.ypf",
    "pac/cg.ypf",
    "pac/bn.ypf",
    ".retrom/patches/cn/font.ttf",
    "pac/fx.ymv",
    "game.exe",
    "readme.txt",
  ]);
  const startMsg = env.worker().messages.find(m => m.type === "start");
  assert.equal(startMsg.syncClientURL, "blob:sync-client");
  assert.equal(startMsg.syncGroups.length, 1);
  assert.ok(env.worker().transfers[0].includes(ports[0]));
  await session.close();
});

test("closes untransferred SYNC_WORKER ports if startup fails before worker handoff", async t => {
  const ports = [];
  const env = setupEnv(t, {
    files: [{path: "pac/cg.ypf", sizeBytes: 1024}],
    syncClientURL: "blob:sync-client",
    openSyncGroup: async paths => {
      const port = {closed: false, close() { this.closed = true; }};
      ports.push(port);
      return {port, files: paths.map(path => ({path}))};
    },
  });
  Object.defineProperty(globalThis, "fetch", {
    value: async () => new Response(null, {status: 500}),
    writable: true,
    configurable: true,
  });
  await assert.rejects(() => bridge.create(env.options), /YURIS_FONT_LOAD_FAILED/);
  assert.equal(ports.length, 1);
  assert.equal(ports[0].closed, true);
});

test("ignores legacy prefetch messages and never issues 1-byte strided readFile probes", async t => {
  const reads = [];
  const env = setupEnv(t, {
    files: [{path: "pac/svo.ypf", sizeBytes: 8 * 1024 * 1024}],
    readFile: async (path, offset, length) => {
      reads.push({path, offset, length});
      return new Uint8Array(length);
    },
  });
  const session = await bridge.create(env.options);
  await env.worker().onmessage({
    data: {type: "prefetch", ranges: [{file: 0, offset: 2 * 1024 * 1024, length: 4 * 1024 * 1024}]},
  });
  assert.equal(reads.length, 0);
  await session.close();
});

test("readDirectChunked splits >8 MiB direct sync reads into bounded contiguous chunks", () => {
  const calls = [];
  const total = 20 * 1024 * 1024 + 123;
  const reader = {
    readInto(fileId, offset, dest) {
      assert.equal(fileId, "file-0");
      assert.ok(dest.length <= MAX_DIRECT_READ_BYTES);
      calls.push({offset, length: dest.length});
      dest[0] = (offset >> 16) & 0xff;
      dest[dest.length - 1] = (offset + dest.length - 1) & 0xff;
      return dest.length;
    },
  };
  const out = new Uint8Array(total);
  const read = readDirectChunked(reader, "file-0", 1024, out);
  assert.equal(read, total);
  assert.deepEqual(calls, [
    {offset: 1024, length: 8 * 1024 * 1024},
    {offset: 1024 + 8 * 1024 * 1024, length: 8 * 1024 * 1024},
    {offset: 1024 + 16 * 1024 * 1024, length: 4 * 1024 * 1024 + 123},
  ]);
  assert.equal(out[0], (1024 >> 16) & 0xff);
  assert.equal(out[total - 1], (1024 + total - 1) & 0xff);
});
