// Retrom additions: GPL-3.0-or-later. Host owns persistence and user isolation.
export const maximum = 128 * 1024 * 1024;
export const progressPattern = /(?:^|\/)(?:save|qsave|asave|schs)\d+\.sd$/u;
export const systemSyncDelayMs = 30_000;

export function savePath(path) {
  if (typeof path !== "string" || !path || path.length > 4096 || /[\\:\x00-\x1f]/.test(path) ||
      path.split("/").some(part => !part || part === "." || part === "..")) {
    throw new Error("YURIS_SAVE_PATH_INVALID");
  }
  return path.toLowerCase();
}

function base64(bytes) {
  let value = "";
  for (let offset = 0; offset < bytes.length; offset += 8192) {
    value += String.fromCharCode(...bytes.subarray(offset, offset + 8192));
  }
  return btoa(value);
}

export class SaveStore {
  constructor(scope, snapshot = null) {
    this.scope = scope;
    this.files = new Map();
    this.encoded = new Map();
    this.revision = 0;
    this.acknowledged = 0;
    this.savePoint = 0;
    this.acknowledgedSavePoint = 0;
    this.capturedSavePoint = 0;
    this.changedAt = 0;
    if (!snapshot) return;
    if (snapshot.format !== "yuris-save-files" || snapshot.version !== 1 || snapshot.scope !== scope ||
        !Array.isArray(snapshot.files) || JSON.stringify(snapshot).length > maximum) {
      throw new Error("YURIS_SAVE_INVALID");
    }
    for (const entry of snapshot.files) {
      const path = savePath(entry.path);
      if (this.files.has(path) || typeof entry.data !== "string") {
        throw new Error("YURIS_SAVE_INVALID");
      }
      const bytes = Uint8Array.from(atob(entry.data), char => char.charCodeAt(0));
      if (base64(bytes) !== entry.data) {
        throw new Error("YURIS_SAVE_INVALID");
      }
      this.files.set(path, bytes);
      this.encoded.set(path, entry.data);
    }
    this.check();
  }

  check() {
    let bytes = 0;
    for (const data of this.files.values()) bytes += data.length;
    if (this.files.size > 10000 || bytes > 64 * 1024 * 1024) {
      throw new Error("YURIS_SAVE_LIMIT");
    }
  }

  write(path, bytes) {
    path = savePath(path);
    const previous = this.files.get(path);
    const copy = bytes.slice();
    if (previous?.length === copy.length && previous.every((byte, index) => byte === copy[index])) {
      return;
    }
    this.files.set(path, copy);
    try {
      this.check();
    } catch (error) {
      if (previous) this.files.set(path, previous);
      else this.files.delete(path);
      throw error;
    }
    this.encoded.delete(path);
    this.revision += 1;
    if (!this.changedAt) {
      this.changedAt = Date.now();
    }
    if (progressPattern.test(path) && copy.length > 64) {
      this.savePoint += 1;
    }
  }

  remove(path) {
    const normalized = savePath(path);
    if (this.files.delete(normalized)) {
      this.encoded.delete(normalized);
      this.revision += 1;
      if (!this.changedAt) {
        this.changedAt = Date.now();
      }
    }
  }

  status(now = Date.now(), immediate = false) {
    const progress = [...this.files].some(([path, bytes]) => progressPattern.test(path) && bytes.length > 64);
    const dirty = this.revision !== this.acknowledged;
    const hasNewSavePoint = this.savePoint !== this.acknowledgedSavePoint;
    const systemReady = this.changedAt > 0 && now - this.changedAt >= systemSyncDelayMs;
    return {
      progress,
      revision: String(this.revision),
      changed: dirty && (immediate || hasNewSavePoint || systemReady),
    };
  }

  acknowledge(revision) {
    if (String(this.revision) === revision) {
      this.acknowledged = this.revision;
      this.acknowledgedSavePoint = this.savePoint;
      this.changedAt = 0;
    }
  }

  export() {
    if (!this.status().progress) throw new Error("YURIS_NO_SAVE");
    const files = [...this.files]
      .sort(([a], [b]) => (a < b ? -1 : 1))
      .map(([path, bytes]) => {
        let data = this.encoded.get(path);
        if (data === undefined) {
          data = base64(bytes);
          this.encoded.set(path, data);
        }
        return {path, data};
      });
    // Exact JSON byte length check without allocating a multi-MB stringified copy.
    let jsonLen = JSON.stringify({
      format: "yuris-save-files",
      version: 1,
      scope: this.scope,
      files: [],
    }).length;
    for (let i = 0; i < files.length; i++) {
      if (i > 0) jsonLen += 1;
      jsonLen += 19 + JSON.stringify(files[i].path).length + files[i].data.length;
    }
    if (jsonLen > maximum) throw new Error("YURIS_SAVE_LIMIT");
    const snapshot = {
      format: "yuris-save-files",
      version: 1,
      scope: this.scope,
      files,
    };
    const unchanged = this.savePoint === this.capturedSavePoint;
    this.capturedSavePoint = this.savePoint;
    return {
      snapshot,
      revision: String(this.revision),
      ...(unchanged ? {screenshot: "UNCHANGED"} : {}),
    };
  }
}
