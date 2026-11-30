//! Retrom browser WASM host for `yuris-kernel`.
//!
//! Runs inside a dedicated Web Worker with:
//! - Synchronous bounded range reads via `yurisReadAt(fileId, offset, out)` over SharedArrayBuffer
//! - Native `.sd` save overlay via `SaveFs` bridged to JS `SaveStore`
//! - Pure-Rust software compositor (`yu-backend-soft`) outputting RGBA8 frames
//! - Pure-Rust audio mixer (`yu-sound`) bridged to an AudioWorklet via stereo f32 PCM

#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use js_sys::{Array, Uint8Array};
use wasm_bindgen::prelude::*;
use yu_engine::engine::{AudioOut, Backend, Engine, EngineOptions, FontChoice};
use yu_engine::host_paths::HostPathOverrides;
use yu_engine::host_ui::{self, HostDialog};
use yu_engine::patch::PatchSelection;
use yu_engine::project::{Project, RemoteFileEntry, RemoteProjectFs};
use yu_render_core::Surface;
use yu_save::{FsEntry, SaveFs, SaveFsHandle};
use yu_sound::SoundState;
use yu_vfs::ReadSeek;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = yurisReadAt, catch)]
    fn js_read_at(file_id: u32, offset: f64, out: &mut [u8]) -> Result<u32, JsValue>;

    #[wasm_bindgen(js_name = yurisPrefetchRanges)]
    fn js_prefetch_ranges(file_ids: &[u32], offsets: &[f64], lengths: &[u32]);

    #[wasm_bindgen(js_name = yurisSaveWrite)]
    fn js_save_write(path: &str, bytes: &[u8]);

    #[wasm_bindgen(js_name = yurisSaveRemove)]
    fn js_save_remove(path: &str);

    #[wasm_bindgen(js_name = yurisNowMs)]
    fn js_now_ms() -> f64;
}

#[cfg(target_arch = "wasm32")]
fn wasm_live_clock_us() -> u64 {
    let ms = js_now_ms();
    if ms.is_finite() && ms > 0.0 {
        (ms * 1000.0) as u64
    } else {
        0
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn js_read_at(_file_id: u32, _offset: f64, _out: &mut [u8]) -> Result<u32, JsValue> {
    Err(JsValue::from_str("yurisReadAt is only available on wasm32"))
}

#[cfg(not(target_arch = "wasm32"))]
fn js_prefetch_ranges(_file_ids: &[u32], _offsets: &[f64], _lengths: &[u32]) {}

#[cfg(not(target_arch = "wasm32"))]
fn js_save_write(_path: &str, _bytes: &[u8]) {}

#[cfg(not(target_arch = "wasm32"))]
fn js_save_remove(_path: &str) {}

const MAX_RANGE_CHUNK: usize = 4 * 1024 * 1024;
const READER_BUF_SIZE: usize = 64 * 1024;
const PREFETCH_WINDOW_BYTES: u64 = 2 * 1024 * 1024;
const PREFETCH_LOOKAHEAD_WINDOWS: u64 = 3;

fn read_remote_exact(file_id: u32, offset: u64, out: &mut [u8]) -> Result<(), String> {
    let total_end = offset.saturating_add(out.len() as u64);
    let mut prefetched_until = if out.len() as u64 > PREFETCH_WINDOW_BYTES {
        (offset / PREFETCH_WINDOW_BYTES + 1) * PREFETCH_WINDOW_BYTES
    } else {
        total_end
    };
    let mut done = 0usize;
    while done < out.len() {
        let cur_off = offset + done as u64;
        // For multi-window reads (> 2 MB, e.g. large CGs), keep up to 3 subsequent
        // 2 MB windows warming concurrently in content-io while reading the current chunk.
        let target_end = total_end.min(
            ((cur_off / PREFETCH_WINDOW_BYTES) + 1 + PREFETCH_LOOKAHEAD_WINDOWS)
                * PREFETCH_WINDOW_BYTES,
        );
        if prefetched_until < target_end {
            let mut ids = Vec::new();
            let mut offs = Vec::new();
            let mut lens = Vec::new();
            while prefetched_until < target_end {
                let rem = (total_end - prefetched_until).min(PREFETCH_WINDOW_BYTES) as u32;
                if rem > 0 {
                    ids.push(file_id);
                    offs.push(prefetched_until as f64);
                    lens.push(rem);
                }
                prefetched_until += PREFETCH_WINDOW_BYTES;
            }
            if !ids.is_empty() {
                js_prefetch_ranges(&ids, &offs, &lens);
            }
        }
        let step = (out.len() - done).min(MAX_RANGE_CHUNK);
        let read = js_read_at(
            file_id,
            cur_off as f64,
            &mut out[done..done + step],
        )
        .map_err(|e| format!("{e:?}"))? as usize;
        if read != step {
            return Err(format!("short range read: expected {step}, got {read}"));
        }
        done += read;
    }
    Ok(())
}

/// Buffered `Read + Seek` adapter backed by synchronous Worker range reads.
struct RemoteRangeReader {
    file_id: u32,
    size: u64,
    pos: u64,
    buf_start: u64,
    buf: Vec<u8>,
}

impl RemoteRangeReader {
    fn new(file_id: u32, size: u64) -> Self {
        Self {
            file_id,
            size,
            pos: 0,
            buf_start: 0,
            buf: Vec::new(),
        }
    }
}

impl Read for RemoteRangeReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.size || out.is_empty() {
            return Ok(0);
        }
        let avail = (self.size - self.pos) as usize;
        let want = out.len().min(avail);

        // Large read: bypass small buffer to avoid double copy.
        if want >= READER_BUF_SIZE {
            read_remote_exact(self.file_id, self.pos, &mut out[..want])
                .map_err(io::Error::other)?;
            self.pos += want as u64;
            return Ok(want);
        }

        // Serve from read-ahead buffer if covered.
        let buf_end = self.buf_start + self.buf.len() as u64;
        if self.pos < self.buf_start || self.pos >= buf_end {
            let fetch = avail.min(READER_BUF_SIZE);
            self.buf.resize(fetch, 0);
            read_remote_exact(self.file_id, self.pos, &mut self.buf)
                .map_err(io::Error::other)?;
            self.buf_start = self.pos;
        }

        let off = (self.pos - self.buf_start) as usize;
        let copy = want.min(self.buf.len() - off);
        out[..copy].copy_from_slice(&self.buf[off..off + copy]);
        self.pos += copy as u64;
        Ok(copy)
    }
}

impl Seek for RemoteRangeReader {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let next = match style {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(n) => self.size as i128 + n as i128,
            SeekFrom::Current(n) => self.pos as i128 + n as i128,
        };
        if next < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek to negative position",
            ));
        }
        self.pos = next as u64;
        Ok(self.pos)
    }
}

struct RemoteRangeFs {
    by_path: HashMap<String, (u32, u64)>,
    by_lower: HashMap<String, (u32, u64)>,
}

impl RemoteRangeFs {
    fn new(files: &[(String, u64)]) -> Self {
        let mut by_path = HashMap::with_capacity(files.len());
        let mut by_lower = HashMap::with_capacity(files.len());
        for (idx, (path, size)) in files.iter().enumerate() {
            let norm = path.replace('\\', "/").trim_start_matches('/').to_string();
            by_path.insert(norm.clone(), (idx as u32, *size));
            by_lower.insert(norm.to_ascii_lowercase(), (idx as u32, *size));
        }
        Self { by_path, by_lower }
    }

    fn resolve(&self, rel_path: &str) -> Result<(u32, u64), String> {
        let owned = rel_path.replace('\\', "/");
        let norm = owned.trim_start_matches('/');
        if let Some(entry) = self.by_path.get(norm) {
            return Ok(*entry);
        }
        if let Some(entry) = self.by_lower.get(&norm.to_ascii_lowercase()) {
            return Ok(*entry);
        }
        Err(format!("remote file not found: {rel_path}"))
    }
}

impl RemoteProjectFs for RemoteRangeFs {
    fn open_reader(&self, rel_path: &str, _size: u64) -> Result<Box<dyn ReadSeek>, String> {
        let (id, size) = self.resolve(rel_path)?;
        Ok(Box::new(RemoteRangeReader::new(id, size)))
    }

    fn read_range(&self, rel_path: &str, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        let (id, size) = self.resolve(rel_path)?;
        if offset > size || offset.saturating_add(len as u64) > size {
            return Err(format!(
                "remote range out of bounds: {rel_path} offset={offset} len={len} size={size}"
            ));
        }
        let mut out = vec![0u8; len];
        read_remote_exact(id, offset, &mut out)?;
        Ok(out)
    }

    fn prefetch_ranges(&self, ranges: &[(&str, u64, usize)]) {
        if ranges.is_empty() {
            return;
        }
        let mut ids = Vec::with_capacity(ranges.len());
        let mut offs = Vec::with_capacity(ranges.len());
        let mut lens = Vec::with_capacity(ranges.len());
        for &(rel_path, offset, len) in ranges.iter().take(32) {
            if len == 0 {
                continue;
            }
            let Ok((id, size)) = self.resolve(rel_path) else {
                continue;
            };
            if offset >= size {
                continue;
            }
            let clamped = (size - offset).min(len as u64).min(MAX_RANGE_CHUNK as u64) as u32;
            if clamped > 0 {
                ids.push(id);
                offs.push(offset as f64);
                lens.push(clamped);
            }
        }
        if !ids.is_empty() {
            js_prefetch_ranges(&ids, &offs, &lens);
        }
    }
}

/// Virtual SaveFs overlaying user saves (`SaveStore`) over read-only game `save/` files.
struct WebSaveInner {
    user_files: BTreeMap<String, Vec<u8>>,
    deleted: BTreeSet<String>,
    base_files: BTreeMap<String, (u32, u64)>,
    base_cache: BTreeMap<String, Vec<u8>>,
}

struct WebSaveFs {
    root_prefix: String,
    game_dirs: BTreeSet<String>,
    inner: Mutex<WebSaveInner>,
}

impl WebSaveFs {
    fn new(
        save_root: &str,
        restore_files: Vec<(String, Vec<u8>)>,
        game_files: &[(String, u64)],
    ) -> Self {
        let mut user_files = BTreeMap::new();
        for (path, bytes) in restore_files {
            if let Some(key) = normalize_save_rel(&path) {
                user_files.insert(key, bytes);
            }
        }
        let mut base_files = BTreeMap::new();
        let mut game_dirs = BTreeSet::new();
        for (idx, (path, size)) in game_files.iter().enumerate() {
            let norm = path.replace('\\', "/").trim_start_matches('/').to_string();
            let lower = norm.to_ascii_lowercase();
            let mut cur = lower.as_str();
            while let Some((parent, _)) = cur.rsplit_once('/') {
                if parent.is_empty() {
                    break;
                }
                game_dirs.insert(parent.to_string());
                cur = parent;
            }
            let rel = lower
                .strip_prefix("save/")
                .or_else(|| lower.strip_prefix("data/save/"));
            if let Some(rel) = rel {
                if let Some(key) = normalize_save_rel(rel) {
                    base_files.insert(key, (idx as u32, *size));
                }
            }
        }
        let root_prefix = save_root.replace('\\', "/").trim_end_matches('/').to_string();
        Self {
            root_prefix,
            game_dirs,
            inner: Mutex::new(WebSaveInner {
                user_files,
                deleted: BTreeSet::new(),
                base_files,
                base_cache: BTreeMap::new(),
            }),
        }
    }

    fn key_for(&self, path: &Path) -> Option<String> {
        let norm = path.to_string_lossy().replace('\\', "/");
        let lower = norm.to_ascii_lowercase();
        let prefix = self.root_prefix.to_ascii_lowercase();
        let rest = if lower == prefix {
            ""
        } else if let Some(stripped) = lower.strip_prefix(&format!("{prefix}/")) {
            stripped
        } else if let Some(stripped) = lower.strip_prefix("/game/save/") {
            stripped
        } else if let Some(stripped) = lower.strip_prefix("save/") {
            stripped
        } else {
            lower.trim_start_matches('/')
        };
        normalize_save_rel(rest)
    }

    fn is_root_dir(&self, path: &Path) -> bool {
        let norm = path
            .to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase();
        let prefix = self.root_prefix.to_ascii_lowercase();
        norm == prefix || norm == "/game/save" || norm == "save" || norm.is_empty()
    }
}

fn normalize_save_rel(raw: &str) -> Option<String> {
    let norm = raw.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }
    if parts.iter().any(|p| *p == "." || *p == "..") {
        return None;
    }
    Some(parts.join("/").to_ascii_lowercase())
}

impl SaveFs for WebSaveFs {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let key = self
            .key_for(path)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "invalid save path"))?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("save fs lock poisoned"))?;
        if let Some(bytes) = inner.user_files.get(&key) {
            return Ok(bytes.clone());
        }
        if inner.deleted.contains(&key) {
            return Err(io::Error::new(io::ErrorKind::NotFound, "deleted"));
        }
        if let Some(cached) = inner.base_cache.get(&key) {
            return Ok(cached.clone());
        }
        let Some(&(file_id, size)) = inner.base_files.get(&key) else {
            return Err(io::Error::new(io::ErrorKind::NotFound, "missing"));
        };
        let len = usize::try_from(size).map_err(|_| io::Error::other("save file too large"))?;
        let mut bytes = vec![0u8; len];
        read_remote_exact(file_id, 0, &mut bytes).map_err(io::Error::other)?;
        inner.base_cache.insert(key, bytes.clone());
        Ok(bytes)
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let key = self
            .key_for(path)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid save path"))?;
        {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| io::Error::other("save fs lock poisoned"))?;
            inner.deleted.remove(&key);
            inner.user_files.insert(key.clone(), bytes.to_vec());
        }
        js_save_write(&key, bytes);
        Ok(())
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<FsEntry>> {
        let prefix = if self.is_root_dir(dir) {
            String::new()
        } else {
            match self.key_for(dir) {
                Some(k) => format!("{k}/"),
                None => return Err(io::Error::new(io::ErrorKind::NotFound, "missing dir")),
            }
        };
        let inner = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("save fs lock poisoned"))?;
        let mut entries: BTreeMap<String, FsEntry> = BTreeMap::new();
        for (k, &(_, size)) in &inner.base_files {
            if inner.deleted.contains(k) || inner.user_files.contains_key(k) {
                continue;
            }
            add_list_entry(&mut entries, &prefix, k, size);
        }
        for (k, data) in &inner.user_files {
            add_list_entry(&mut entries, &prefix, k, data.len() as u64);
        }
        Ok(entries.into_values().collect())
    }

    fn copy(&self, from: &Path, to: &Path) -> io::Result<u64> {
        let bytes = self.read(from)?;
        self.write(to, &bytes)?;
        Ok(bytes.len() as u64)
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        let key = self
            .key_for(path)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "invalid save path"))?;
        let existed = {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| io::Error::other("save fs lock poisoned"))?;
            let in_user = inner.user_files.remove(&key).is_some();
            let in_base = inner.base_files.contains_key(&key) && !inner.deleted.contains(&key);
            if in_base {
                inner.deleted.insert(key.clone());
            }
            in_user || in_base
        };
        if !existed {
            return Err(io::Error::new(io::ErrorKind::NotFound, "missing"));
        }
        js_save_remove(&key);
        Ok(())
    }

    fn remove_dir(&self, _path: &Path) -> io::Result<()> {
        Ok(())
    }

    fn create_dir_all(&self, _path: &Path) -> io::Result<()> {
        Ok(())
    }

    fn exists(&self, path: &Path) -> bool {
        if self.is_root_dir(path) {
            return true;
        }
        let Some(key) = self.key_for(path) else {
            return false;
        };
        let Ok(inner) = self.inner.lock() else {
            return false;
        };
        if inner.user_files.contains_key(&key) {
            return true;
        }
        if inner.deleted.contains(&key) {
            return false;
        }
        if inner.base_files.contains_key(&key) {
            return true;
        }
        let dir_prefix = format!("{key}/");
        inner.user_files.keys().any(|k| k.starts_with(&dir_prefix))
            || inner
                .base_files
                .keys()
                .any(|k| k.starts_with(&dir_prefix) && !inner.deleted.contains(k))
    }

    fn file_size(&self, path: &Path) -> Option<u64> {
        let key = self.key_for(path)?;
        let inner = self.inner.lock().ok()?;
        if let Some(bytes) = inner.user_files.get(&key) {
            return Some(bytes.len() as u64);
        }
        if inner.deleted.contains(&key) {
            return None;
        }
        inner.base_files.get(&key).map(|&(_, size)| size)
    }

    fn is_dir(&self, path: &Path) -> bool {
        if self.is_root_dir(path) {
            return true;
        }
        let norm = path
            .to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if norm == "/game" {
            return true;
        }
        if let Some(rel) = norm.strip_prefix("/game/") {
            if rel == "save" || self.game_dirs.contains(rel) {
                return true;
            }
        }
        let Some(key) = self.key_for(path) else {
            return false;
        };
        let Ok(inner) = self.inner.lock() else {
            return false;
        };
        let dir_prefix = format!("{key}/");
        inner.user_files.keys().any(|k| k.starts_with(&dir_prefix))
            || inner
                .base_files
                .keys()
                .any(|k| k.starts_with(&dir_prefix) && !inner.deleted.contains(k))
    }

    fn canonicalize(&self, _path: &Path) -> Option<PathBuf> {
        None
    }
}

fn add_list_entry(out: &mut BTreeMap<String, FsEntry>, prefix: &str, key: &str, size: u64) {
    let rest = if prefix.is_empty() {
        key
    } else if let Some(r) = key.strip_prefix(prefix) {
        r
    } else {
        return;
    };
    if rest.is_empty() {
        return;
    }
    if let Some((dir_name, _)) = rest.split_once('/') {
        out.entry(dir_name.to_string()).or_insert_with(|| FsEntry {
            name: dir_name.to_string(),
            size: 0,
            is_dir: true,
        });
    } else {
        out.insert(
            rest.to_string(),
            FsEntry {
                name: rest.to_string(),
                size,
                is_dir: false,
            },
        );
    }
}

type SoundSlot = Arc<Mutex<Option<Arc<Mutex<SoundState>>>>>;

struct WebAudioOut {
    slot: SoundSlot,
}

impl AudioOut for WebAudioOut {
    fn attach(&mut self, state: Arc<Mutex<SoundState>>) {
        if let Ok(mut s) = state.lock() {
            // Start with frame-clock advancement until AudioWorklet actually pulls PCM;
            // prevents deadlocking SND_WAIT scripts while AudioContext is suspended.
            s.set_external_clock(false);
        }
        if let Ok(mut slot) = self.slot.lock() {
            *slot = Some(state);
        }
    }

    fn detach(&mut self) {
        if let Ok(mut slot) = self.slot.lock() {
            *slot = None;
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn browser_local_time() -> Option<yu_rt::HostLocalTime> {
    let now = js_sys::Date::new_0();
    yu_rt::HostLocalTime::new(
        i64::from(now.get_full_year()),
        i64::from(now.get_month()) + 1,
        i64::from(now.get_date()),
        i64::from(now.get_hours()),
        i64::from(now.get_minutes()),
        i64::from(now.get_seconds()),
        i64::from(now.get_milliseconds()),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn browser_local_time() -> Option<yu_rt::HostLocalTime> {
    None
}

#[wasm_bindgen]
pub struct WebEngine {
    engine: Engine,
    sound_slot: SoundSlot,
    sample_rate: u32,
    paused: bool,
    last_audio_pull_ms: std::sync::atomic::AtomicU64,
    last_surface: Option<Arc<Surface>>,
    last_visible_surface: Option<Arc<Surface>>,
    frame_seq: u32,
}

fn is_surface_visible(surface: &Surface) -> bool {
    let w = surface.width as usize;
    let h = surface.height as usize;
    if w == 0 || h == 0 || surface.rgba.len() < w * h * 4 {
        return false;
    }
    let step_x = (w / 16).max(1);
    let step_y = (h / 16).max(1);
    for y in (step_y / 2..h).step_by(step_y) {
        let row = y * w * 4;
        for x in (step_x / 2..w).step_by(step_x) {
            let i = row + x * 4;
            if (surface.rgba[i] | surface.rgba[i + 1] | surface.rgba[i + 2]) != 0 {
                return true;
            }
        }
    }
    false
}

#[wasm_bindgen]
impl WebEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(
        files_js: JsValue,
        restore_js: JsValue,
        font_bytes: &[u8],
        patch_kind: &str,
        sample_rate: u32,
    ) -> Result<WebEngine, JsValue> {
        #[cfg(target_arch = "wasm32")]
        yu_log::clock::set_live_clock_us(wasm_live_clock_us);
        yu_log::clock::set_now_ms(0.0);

        let files_arr = Array::from(&files_js);
        let mut game_files: Vec<(String, u64)> = Vec::with_capacity(files_arr.length() as usize);
        let mut remote_entries: Vec<RemoteFileEntry> = Vec::with_capacity(files_arr.length() as usize);
        for item in files_arr.iter() {
            let pair = Array::from(&item);
            let path = pair
                .get(0)
                .as_string()
                .ok_or_else(|| JsValue::from_str("YURIS_FILES_INVALID"))?;
            let size = pair
                .get(1)
                .as_f64()
                .ok_or_else(|| JsValue::from_str("YURIS_FILES_INVALID"))? as u64;
            game_files.push((path.clone(), size));
            remote_entries.push(RemoteFileEntry { path, size });
        }

        let restore_arr = Array::from(&restore_js);
        let mut restore_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(restore_arr.length() as usize);
        for item in restore_arr.iter() {
            let pair = Array::from(&item);
            let path = pair
                .get(0)
                .as_string()
                .ok_or_else(|| JsValue::from_str("YURIS_RESTORE_INVALID"))?;
            let bytes = Uint8Array::new(&pair.get(1)).to_vec();
            restore_files.push((path, bytes));
        }

        let remote_fs = Arc::new(RemoteRangeFs::new(&game_files));
        let project = Project::from_remote(remote_entries, remote_fs)
            .map_err(|e| JsValue::from_str(&format!("YURIS_PROJECT_FAILED: {e}")))?;

        let save_fs = WebSaveFs::new("/save", restore_files, &game_files);
        let patch = PatchSelection::parse(patch_kind)
            .map_err(|e| JsValue::from_str(&format!("YURIS_PATCH_INVALID: {e}")))?;

        let mut opts = EngineOptions {
            backend: Backend::Soft,
            local_time: browser_local_time(),
            save_root: Some(PathBuf::from("/save")),
            save_fs: Some(SaveFsHandle::new(save_fs)),
            path_overrides: HostPathOverrides {
                system_path: Some(PathBuf::from("/game")),
                appdata_path: Some(PathBuf::from("/save")),
                personal_path: Some(PathBuf::from("/save")),
                project_path: None,
            },
            patch,
            os_sound: true,
            ..EngineOptions::default()
        };
        opts.tuning.prefetch = false;
        opts.tuning.font_fallback = true;
        if !font_bytes.is_empty() {
            opts.font_bytes = vec![font_bytes.to_vec()];
            opts.font = FontChoice::HostFont(0);
        }

        let mut engine = Engine::new(project, opts)
            .map_err(|e| JsValue::from_str(&format!("YURIS_BOOT_FAILED: {e}")))?;

        let sound_slot: SoundSlot = Arc::new(Mutex::new(None));
        engine.attach_audio(Box::new(WebAudioOut {
            slot: Arc::clone(&sound_slot),
        }));

        Ok(Self {
            engine,
            sound_slot,
            sample_rate: sample_rate.max(8000),
            paused: false,
            last_audio_pull_ms: std::sync::atomic::AtomicU64::new(0),
            last_surface: None,
            last_visible_surface: None,
            frame_seq: 0,
        })
    }

    pub fn width(&self) -> u32 {
        self.engine.viewport().width
    }

    pub fn height(&self) -> u32 {
        self.engine.viewport().height
    }

    pub fn step(&mut self, now_ms: f64) -> Result<i32, JsValue> {
        yu_log::clock::set_now_ms(now_ms);
        if self.paused {
            return Ok(self.engine.lifecycle().host_code());
        }
        // Keep external audio clock active only while AudioWorklet is actively pulling PCM.
        let last_pull = self
            .last_audio_pull_ms
            .load(std::sync::atomic::Ordering::Relaxed);
        let now_u64 = now_ms.max(0.0) as u64;
        let active_audio = last_pull > 0 && now_u64.saturating_sub(last_pull) < 500;
        if let Some(state) = self.sound_slot.lock().ok().and_then(|s| s.clone()) {
            if let Ok(mut sound) = state.lock() {
                if sound.external_clock() != active_audio {
                    sound.set_external_clock(active_audio);
                }
            }
        }
        let rendered = self
            .engine
            .tick_realtime()
            .map_err(|e| JsValue::from_str(&format!("YURIS_TICK_FAILED: {e}")))?;
        let changed = self
            .last_surface
            .as_ref()
            .is_none_or(|prev| !Arc::ptr_eq(prev, &rendered.surface));
        if changed {
            if is_surface_visible(&rendered.surface) {
                self.last_visible_surface = Some(Arc::clone(&rendered.surface));
            }
            self.last_surface = Some(rendered.surface);
            self.frame_seq = self.frame_seq.wrapping_add(1);
        }
        Ok(self.engine.lifecycle().host_code())
    }

    pub fn frame_seq(&self) -> u32 {
        self.frame_seq
    }

    pub fn frame_width(&self) -> u32 {
        self.last_surface
            .as_ref()
            .map(|s| s.width)
            .unwrap_or_else(|| self.width())
    }

    pub fn frame_height(&self) -> u32 {
        self.last_surface
            .as_ref()
            .map(|s| s.height)
            .unwrap_or_else(|| self.height())
    }

    pub fn frame_ptr(&self) -> *const u8 {
        self.last_surface
            .as_ref()
            .map(|s| s.rgba.as_ptr())
            .unwrap_or(std::ptr::null())
    }

    pub fn frame_len(&self) -> usize {
        self.last_surface.as_ref().map(|s| s.rgba.len()).unwrap_or(0)
    }

    fn screenshot_surface(&self) -> Option<&Surface> {
        self.last_visible_surface
            .as_deref()
            .or(self.last_surface.as_deref())
    }

    pub fn screenshot_width(&self) -> u32 {
        self.screenshot_surface()
            .map(|s| s.width)
            .unwrap_or_else(|| self.width())
    }

    pub fn screenshot_height(&self) -> u32 {
        self.screenshot_surface()
            .map(|s| s.height)
            .unwrap_or_else(|| self.height())
    }

    pub fn screenshot_ptr(&self) -> *const u8 {
        self.screenshot_surface()
            .map(|s| s.rgba.as_ptr())
            .unwrap_or(std::ptr::null())
    }

    pub fn screenshot_len(&self) -> usize {
        self.screenshot_surface().map(|s| s.rgba.len()).unwrap_or(0)
    }

    pub fn set_cursor(&mut self, x: i32, y: i32) {
        self.engine.set_cursor(i64::from(x), i64::from(y));
    }

    pub fn set_pointer_button(&mut self, button_index: i32, pressed: bool) {
        if let Some(btn) = yu_platform_input::PointerButton::from_index(i64::from(button_index)) {
            if let Some(name) = btn.name() {
                self.engine.set_input(name, pressed);
            }
        }
    }

    pub fn wheel(&mut self, delta_y: f64) {
        if let Some(name) = yu_platform_input::wheel_button(delta_y) {
            self.engine.pulse_input(name);
        }
    }

    pub fn set_key(&mut self, physical_code: &str, pressed: bool) {
        if let Some(name) = yu_platform_input::key_button(physical_code) {
            self.engine.set_input(&name, pressed);
        }
    }

    pub fn release_all_inputs(&mut self) {
        self.engine.release_all_inputs();
    }

    pub fn pause(&mut self) {
        if !self.paused {
            self.paused = true;
            self.engine.release_all_inputs();
            self.engine.suspend();
        }
    }

    pub fn resume(&mut self) {
        if self.paused {
            self.paused = false;
            self.engine.resume();
        }
    }

    pub fn render_audio(&self, out: &mut [f32]) {
        if self.paused || out.is_empty() {
            out.fill(0.0);
            return;
        }
        let now_ms = yu_log::clock::now_ms().max(1);
        self.last_audio_pull_ms
            .store(now_ms, std::sync::atomic::Ordering::Relaxed);
        let state = self.sound_slot.lock().ok().and_then(|s| s.clone());
        if let Some(state) = state {
            if let Ok(mut sound) = state.lock() {
                if !sound.external_clock() {
                    sound.set_external_clock(true);
                }
                sound.render_and_advance(out, self.sample_rate, 2);
                return;
            }
        }
        out.fill(0.0);
    }

    pub fn pending_dialogs_json(&self) -> String {
        let reqs = self.engine.pending_dialogs();
        if reqs.is_empty() {
            return String::new();
        }
        let dialogs: Vec<HostDialog> = reqs.iter().map(HostDialog::from_request).collect();
        host_ui::dialogs_json(&dialogs)
    }

    pub fn answer_dialog(&mut self, id: u64, button: i32, text: Option<String>) {
        let _ = self.engine.answer_dialog(
            id,
            button.max(1) as u8,
            text.as_deref().map(str::as_bytes),
        );
    }

    pub fn diagnostics(&mut self) -> String {
        let rep = self.engine.last_report().clone();
        let ph = self.engine.render_phases().unwrap_or_default();
        let (preload_assets, preload_errors) = self.engine.preload_counts();
        let summary = self.engine.frame_op_summary(3);
        let (img_ops, copy_ops, layer_ops, trans_ops, actions_str) = match summary {
            Some(s) => {
                let acts = s
                    .image_actions
                    .iter()
                    .take(4)
                    .map(|(k, v)| format!("{k}:{v}"))
                    .collect::<Vec<_>>()
                    .join(",");
                (s.image_ops, s.copy_ops, s.layer_ops, s.transition_ops, acts)
            }
            None => (0, 0, 0, 0, String::new()),
        };
        format!(
            "{{\"frame\":{},\"tick_ms\":{:.1},\"vm_ms\":{:.1},\"snd_ms\":{:.1},\"snd_stream_ms\":{:.1},\"snd_dec\":{},\"snd_frames\":{},\"preload_ms\":{:.1},\"preload_n\":{},\"preload_err\":{},\"text_ms\":{:.1},\"build_ms\":{:.1},\"render_ms\":{:.1},\"cap_ms\":{:.1},\"img_ms\":{:.1},\"ipaint_ms\":{:.1},\"isize_ms\":{:.1},\"icomp_ms\":{:.1},\"ipix_ms\":{:.1},\"copy_ms\":{:.1},\"off_ms\":{:.1},\"scr_ms\":{:.1},\"rdec_ms\":{:.1},\"cmds\":{},\"ops\":{},\"exec\":{},\"passes\":{},\"layers\":{},\"vis\":{},\"iops\":{},\"cops\":{},\"lops\":{},\"tops\":{},\"acts\":\"{}\"}}",
            self.engine.frame(),
            rep.tick_ms,
            self.engine.vm_ms(),
            rep.sound_decode_ms,
            rep.sound_stream_ms,
            rep.sound_decodes,
            rep.sound_stream_frames,
            self.engine.preload_ms(),
            preload_assets,
            preload_errors,
            self.engine.text_ms(),
            self.engine.frame_build_ms(),
            rep.render_ms,
            self.engine.capture_ms(),
            ph.image_us as f64 / 1000.0,
            ph.image_paint_us as f64 / 1000.0,
            ph.plan_us as f64 / 1000.0,
            ph.image_composite_us as f64 / 1000.0,
            ph.image_pixel_us as f64 / 1000.0,
            ph.snap_us as f64 / 1000.0,
            ph.rest_us as f64 / 1000.0,
            ph.encode_us as f64 / 1000.0,
            ph.decode_us as f64 / 1000.0,
            rep.commands,
            rep.ops,
            rep.executed,
            rep.passes,
            rep.layers,
            rep.visible,
            img_ops,
            copy_ops,
            layer_ops,
            trans_ops,
            actions_str,
        )
    }
}
