// Retrom additions: GPL-3.0-or-later. Range transport only; no downloader or resource cache.
// Keep each Content I/O sync-group read safely below retrom-runtime's 16 MiB MAX_READ_BYTES cap.
export const MAX_DIRECT_READ_BYTES = 8 * 1024 * 1024;

export function tryReadDirectChunked(reader, fileId, offset, out, maxChunkBytes = MAX_DIRECT_READ_BYTES) {
  if (typeof reader?.tryReadInto !== "function") return null;
  if (out.length === 0) return 0;
  let copied = 0;
  while (copied < out.length) {
    const length = Math.min(out.length - copied, maxChunkBytes);
    const read = reader.tryReadInto(fileId, offset + copied, out.subarray(copied, copied + length));
    if (read === null) return null;
    copied += read;
    if (read < length) break;
  }
  return copied;
}

export function readDirectChunked(reader, fileId, offset, out, maxChunkBytes = MAX_DIRECT_READ_BYTES) {
  let copied = 0;
  while (copied < out.length) {
    const length = Math.min(out.length - copied, maxChunkBytes);
    const read = reader.readInto(fileId, offset + copied, out.subarray(copied, copied + length));
    copied += read;
    if (read < length) break;
  }
  return copied;
}
