//! 工程数据入口(官方挂载规则,`AGENTS.md` §2)。
//!
//! 引擎的封包发现(`FUN_0045eda0` / `FUN_0045e3b8`,见 `docs/formats/ypf.md` §4):
//! 在工程目录下扫 `*.ypf`,子目录**只递归 `pac/`**;`update1..9.ypf` 登记为
//! 增量层,其余 `.ypf` 是基础包。工程目录有两种形态:
//!
//! - 开发工程:`<project>/data/`(SDK 布局;包在 `data/*.ypf` 与 `data/pac/*.ypf`);
//! - 发行版:`<project>/`(包在 `<project>/*.ypf` 与 `<project>/pac/*.ypf`,
//!   例如商业包的 `pac/bn.ypf`、`pac/cg.ypf` 这种按内容命名的多包)。
//!
//! 旧约定保留:`data.ypf` 只是“根目录只有一个基础包”的特例;`data/` 同时存在
//! 时作为散盘叠层(覆写包内容)。`save/data` 不是入口,不识别。
//!
//! 扫描到的非 YPF 文件跳过并计数,不是错误:实测商业包 `pac/ed01..04.ypf`
//! 就是 MPEG-PS 影片,只靠扩展名分不出来。
//!
//! 读取与执行都在本进程(native):浏览器不接触包字节。

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use yu_log::{code, Boundary, Diag};
use yu_vfs::{
    ChecksumPolicy, Codec, DataSource, DirSource, Entry, EntryKind, LookupKey, Mount, ReadSeek,
    YpfSource,
};

use crate::{Failure, EXIT_MISSING};

/// Remote project file descriptor for non-POSIX/browser hosts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteFileEntry {
    pub path: String,
    pub size: u64,
}

/// Host-provided range-read backend for remote game trees (e.g. Retrom Content I/O).
pub trait RemoteProjectFs: Send + Sync {
    fn open_reader(&self, rel_path: &str, size: u64) -> Result<Box<dyn ReadSeek>, String>;
    fn read_range(&self, rel_path: &str, offset: u64, len: usize) -> Result<Vec<u8>, String>;
    /// Advisory hint to warm remote byte ranges concurrently before sequential reads.
    fn prefetch_ranges(&self, _ranges: &[(&str, u64, usize)]) {}
}

#[derive(Clone, Debug)]
struct RemoteOverlayLayer {
    /// Normalized prefix with trailing `/` (e.g. `.retrom/patches/cn/`).
    prefix: String,
    /// Optional `<prefix>data/` prefix when the overlay mirrors SDK `data/` layout.
    data_prefix: Option<String>,
    /// YPF packs discovered inside `<prefix>` (and `<prefix>pac/`, `<prefix>data/`).
    packs: PackSet,
    /// Whether non-pack loose files exist under `<prefix>`.
    has_loose: bool,
}

#[derive(Clone)]
struct RemoteProject {
    /// All remote files (including `.retrom/` overlays) for overlay lookup & size queries.
    files: Vec<RemoteFileEntry>,
    /// Base game files strictly excluding any `.retrom/` path segment.
    base_files: Vec<RemoteFileEntry>,
    sizes: HashMap<String, u64>,
    fs: Arc<dyn RemoteProjectFs>,
    /// Data-root prefix inside the archive (`""` or `"data/"`).
    data_prefix: String,
    /// Active resource overlay roots in priority order (later overrides earlier).
    overlays: Vec<RemoteOverlayLayer>,
}

impl std::fmt::Debug for RemoteProject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteProject")
            .field("files", &self.files.len())
            .field("base_files", &self.base_files.len())
            .field("data_prefix", &self.data_prefix)
            .field("overlays", &self.overlays.len())
            .finish()
    }
}

fn is_retrom_path(trimmed: &str) -> bool {
    trimmed
        .split('/')
        .any(|seg| seg.eq_ignore_ascii_case(".retrom"))
}

fn normalize_overlay_root(raw: &str) -> Option<String> {
    let norm = raw.replace('\\', "/");
    let parts: Vec<&str> = norm
        .split('/')
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty()
        || parts
            .iter()
            .any(|part| *part == "." || *part == ".." || part.contains(':'))
    {
        return None;
    }
    Some(format!("{}/", parts.join("/")))
}

fn strip_prefix_ascii_ci<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    if path.len() < prefix.len() {
        return None;
    }
    if path
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
    {
        Some(&path[prefix.len()..])
    } else {
        None
    }
}

/// Read-only `DataSource` backed by `RemoteProjectFs` for loose files under a prefix.
struct RemoteDirSource {
    name: String,
    fs: Arc<dyn RemoteProjectFs>,
    lookup: HashMap<LookupKey, (String, u64)>,
    lookup_ci: HashMap<Vec<u8>, Option<(String, u64)>>,
    children: BTreeMap<LookupKey, BTreeMap<Vec<u8>, Entry>>,
    dirs: std::collections::BTreeSet<LookupKey>,
    files: std::collections::BTreeSet<LookupKey>,
}

impl RemoteDirSource {
    fn new(
        name: String,
        prefix: &str,
        entries: &[RemoteFileEntry],
        fs: Arc<dyn RemoteProjectFs>,
        codec: Codec,
    ) -> Self {
        let mut lookup = HashMap::new();
        let mut lookup_ci: HashMap<Vec<u8>, Option<(String, u64)>> = HashMap::new();
        let mut children: BTreeMap<LookupKey, BTreeMap<Vec<u8>, Entry>> = BTreeMap::new();
        let mut dirs = std::collections::BTreeSet::new();
        let mut files = std::collections::BTreeSet::new();
        dirs.insert(LookupKey::root());

        for entry in entries {
            let norm = entry.path.replace('\\', "/");
            let trimmed = norm.trim_start_matches('/');
            let rel = if prefix.is_empty() {
                trimmed
            } else {
                let Some(rest) = strip_prefix_ascii_ci(trimmed, prefix) else {
                    continue;
                };
                rest
            };
            if rel.is_empty() {
                continue;
            }
            let Ok(encoded) = yu_format::Codec::Cp932.encode(rel, b"remote-dir") else {
                // Fall back to UTF-8 bytes when non-CP932 loose filenames exist.
                let Ok(key) = LookupKey::new(rel.as_bytes(), codec) else {
                    continue;
                };
                Self::insert_entry(
                    &mut lookup,
                    &mut lookup_ci,
                    &mut children,
                    &mut dirs,
                    &mut files,
                    key,
                    entry.path.clone(),
                    entry.size,
                );
                continue;
            };
            if let Ok(key) = LookupKey::new(&encoded, codec) {
                Self::insert_entry(
                    &mut lookup,
                    &mut lookup_ci,
                    &mut children,
                    &mut dirs,
                    &mut files,
                    key,
                    entry.path.clone(),
                    entry.size,
                );
            }
        }

        Self {
            name,
            fs,
            lookup,
            lookup_ci,
            children,
            dirs,
            files,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_entry(
        lookup: &mut HashMap<LookupKey, (String, u64)>,
        lookup_ci: &mut HashMap<Vec<u8>, Option<(String, u64)>>,
        children: &mut BTreeMap<LookupKey, BTreeMap<Vec<u8>, Entry>>,
        dirs: &mut std::collections::BTreeSet<LookupKey>,
        files: &mut std::collections::BTreeSet<LookupKey>,
        key: LookupKey,
        orig_path: String,
        size: u64,
    ) {
        if dirs.contains(&key) {
            return;
        }
        let parent = key.parent().unwrap_or_else(LookupKey::root);
        Self::insert_dir_chain(children, dirs, &parent);
        if let Some(name) = key.file_name() {
            let name_vec = name.to_vec();
            files.insert(key.clone());
            children.entry(parent).or_default().insert(
                name_vec.clone(),
                Entry {
                    name: name_vec,
                    kind: EntryKind::File,
                    size: Some(size),
                },
            );
            let ci = key.as_bytes().to_ascii_lowercase();
            match lookup_ci.get_mut(&ci) {
                Some(slot) => *slot = None,
                None => {
                    lookup_ci.insert(ci, Some((orig_path.clone(), size)));
                }
            }
            lookup.insert(key, (orig_path, size));
        }
    }

    fn insert_dir_chain(
        children: &mut BTreeMap<LookupKey, BTreeMap<Vec<u8>, Entry>>,
        dirs: &mut std::collections::BTreeSet<LookupKey>,
        path: &LookupKey,
    ) {
        if path.is_root() || dirs.contains(path) {
            return;
        }
        let parent = path.parent().unwrap_or_else(LookupKey::root);
        Self::insert_dir_chain(children, dirs, &parent);
        if let Some(name) = path.file_name() {
            let name_vec = name.to_vec();
            dirs.insert(path.clone());
            children.entry(parent).or_default().insert(
                name_vec.clone(),
                Entry {
                    name: name_vec,
                    kind: EntryKind::Dir,
                    size: None,
                },
            );
        }
    }

    fn resolve(&self, path: &LookupKey) -> Option<&(String, u64)> {
        self.lookup.get(path).or_else(|| {
            self.lookup_ci
                .get(&path.as_bytes().to_ascii_lowercase())
                .and_then(|opt| opt.as_ref())
        })
    }
}

impl DataSource for RemoteDirSource {
    fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag> {
        let Some((rel, size)) = self.resolve(path) else {
            return Err(Diag::recoverable(code::vfs::MISSING, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), 0)
                .with_detail(format!("{}: entry not found", self.name)));
        };
        if *size == 0 {
            return Ok(Vec::new());
        }
        let len = usize::try_from(*size).map_err(|_| {
            Diag::fatal(code::vfs::IO, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), 0)
                .with_detail("remote file size exceeds usize")
        })?;
        self.fs.read_range(rel, 0, len).map_err(|e| {
            Diag::fatal(code::vfs::IO, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), 0)
                .with_detail(format!("{}: read failed: {e}", self.name))
        })
    }

    fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
        self.open_range(path, 0, max)
    }

    fn open_range(&self, path: &LookupKey, offset: u64, len: usize) -> Result<Vec<u8>, Diag> {
        let Some((rel, size)) = self.resolve(path) else {
            return Err(Diag::recoverable(code::vfs::MISSING, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), 0)
                .with_detail(format!("{}: entry not found", self.name)));
        };
        if offset >= *size || len == 0 {
            return Ok(Vec::new());
        }
        let want = ((*size - offset) as usize).min(len);
        self.fs.read_range(rel, offset, want).map_err(|e| {
            Diag::fatal(code::vfs::IO, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), offset)
                .with_detail(format!("{}: range read failed: {e}", self.name))
        })
    }

    fn file_len(&self, path: &LookupKey) -> Option<u64> {
        self.resolve(path).map(|&(_, size)| size)
    }

    fn prefetch_keys(&self, keys: &[LookupKey]) {
        let mut ranges: Vec<(&str, u64, usize)> = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some((rel, size)) = self.resolve(key) {
                if *size > 0 {
                    if let Ok(len) = usize::try_from(*size) {
                        ranges.push((rel.as_str(), 0, len));
                    }
                }
            }
        }
        if !ranges.is_empty() {
            self.fs.prefetch_ranges(&ranges);
        }
    }

    fn exists(&self, path: &LookupKey) -> bool {
        self.resolve(path).is_some()
    }

    fn list(&self, path: &LookupKey) -> Result<Vec<Entry>, Diag> {
        if self.files.contains(path) {
            return Err(Diag::recoverable(code::vfs::NOT_DIR, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), 0)
                .with_detail(format!("{}: path is a file", self.name)));
        }
        if !self.dirs.contains(path) {
            return Err(Diag::recoverable(code::vfs::MISSING, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), 0)
                .with_detail(format!("{}: entry not found", self.name)));
        }
        Ok(self
            .children
            .get(path)
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default())
    }

    fn source_name(&self) -> &str {
        &self.name
    }
}

/// 语料编码(与全仓一致)。
pub const CODEC: Codec = Codec::Cp932;

/// YPF 魔数(`docs/formats/ypf.md` §1)。
const YPF_MAGIC: [u8; 4] = *b"YPF\0";

/// 散盘数据根的识别标记:任一子目录存在即视为数据目录。
///
/// 用于区分“真散盘工程”与“只有几个包的空目录”,避免把发行版根目录
/// (含 exe、存档、备份)整体当资产树索引。
const CONTENT_MARKERS: &[&str] = &[
    "ysbin",
    "cg",
    "cgsys",
    "se",
    "bgm",
    "voice",
    "voicefast",
    "config",
    "save",
    "pac",
];

/// 封包层(一个工程下扫描到的全部 YPF)。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackSet {
    /// 基础包(按文件名排序,确定性;后挂覆盖先挂)。
    pub base: Vec<PathBuf>,
    /// 增量层 `update1..9.ypf`(按序号升序)。
    pub updates: Vec<PathBuf>,
    /// 扫描到但魔数不是 `YPF\0` 的文件(如伪装成 `.ypf` 的影片)。
    pub skipped: Vec<PathBuf>,
}

impl PackSet {
    /// 是否一个包都没有(纯散盘工程)。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.base.is_empty() && self.updates.is_empty()
    }
}

/// 数据入口形态(主形态;散盘叠层另见 [`Project::loose`])。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataEntry {
    /// 封包层(基础包 + 增量层)。
    Packed(PackSet),
    /// 散盘目录(内容直接位于其下:`ysbin/`、`cg/` …)。
    Loose(PathBuf),
}

impl DataEntry {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            DataEntry::Packed(_) => "packed",
            DataEntry::Loose(_) => "loose",
        }
    }

    /// 主入口路径:第一个基础包(没有则第一个增量包),散盘则是目录。
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            DataEntry::Packed(packs) => packs
                .base
                .first()
                .or_else(|| packs.updates.first())
                .map_or_else(|| Path::new(""), PathBuf::as_path),
            DataEntry::Loose(dir) => dir,
        }
    }
}

/// 官方脚本源顺序(`FUN_0045177d` 的 `DAT_0080288c` 分支)。
///
/// 模式 0(PE 初值/常规) = `[0,1,3,2]`:散盘在包之前;
/// 模式 1(`YS_RES`/`YSER` 检查置位) = `[0,1,2,3]`:包在散盘之前。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceOrder {
    /// 官方 `DAT_0080288c=0`:散盘优先(默认)。
    #[default]
    LooseFirst,
    /// 官方 `DAT_0080288c=1`:封包优先。
    PackFirst,
}

impl SourceOrder {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            SourceOrder::LooseFirst => "loose-first",
            SourceOrder::PackFirst => "pack-first",
        }
    }
}

/// 已解析的工程根。
#[derive(Clone, Debug)]
pub struct Project {
    root: PathBuf,
    aux_root: PathBuf,
    /// 数据根:散盘回退与包扫描的共同根(开发工程 = `<root>/data`,发行版 = `<root>`)。
    data_root: PathBuf,
    /// 封包层。
    packs: PackSet,
    /// 散盘叠层(存在时参与官方四源顺序;发行版根目录/开发工程 `data/`)。
    loose: Option<PathBuf>,
    /// 官方脚本源顺序(默认模式 0:loose-first)。
    source_order: SourceOrder,
    /// 封包负载校验策略(兼容模式在 VFS 层的落点)。
    ///
    /// 缺省 [`ChecksumPolicy::Strict`](旧行为);`Engine::new` 在 boot 前
    /// 按 [`crate::engine::EngineOptions::compat`] 设置,所有
    /// `open_source()`/`mount()`/`ysc_version()` 等出口自动继承。
    checksum_policy: ChecksumPolicy,
    /// 运行时合成资产叠层(挂载栈最高优先;`LOAD[ID]` 缩略图)。
    ///
    /// 内容哈希命名 ⇒ 重复写入幂等;所有 `open_source()`/`mount()` 出来的
    /// 数据源共享同一份,渲染器纹理解析与 VM 资产解析看到相同字节。
    overlay: yu_vfs::SharedMem,
    /// Optional remote range-read backend for non-POSIX/browser hosts.
    remote: Option<RemoteProject>,
}

/// `/api/status` 用的数据入口摘要。
#[derive(Clone, Debug)]
pub struct DatasetInfo {
    pub kind: &'static str,
    pub path: PathBuf,
    pub bytes: u64,
    /// 基础包数。
    pub packs: usize,
    /// 增量层数。
    pub updates: usize,
    /// 非 YPF 跳过数。
    pub skipped: usize,
}

impl DatasetInfo {
    /// 单行摘要(CLI / 宿主 / 服务端日志统一口径)。
    pub fn summary(&self) -> String {
        format!(
            "{}:{} ({} bytes, packs={} updates={} skipped={})",
            self.kind,
            self.path.display(),
            self.bytes,
            self.packs,
            self.updates,
            self.skipped
        )
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"kind\":\"{}\",\"path\":\"{}\",\"bytes\":{},\"packs\":{},\"updates\":{},\"skipped\":{}}}",
            self.kind,
            json_escape(&self.path.to_string_lossy()),
            self.bytes,
            self.packs,
            self.updates,
            self.skipped
        )
    }
}

impl Project {
    /// 按官方挂载规则发现数据入口。`--data` 覆盖时按覆盖路径的形态判定。
    pub fn discover(root: &Path, data_override: Option<&Path>) -> Result<Self, Failure> {
        let overlay = yu_vfs::SharedMem::new(CODEC);

        if let Some(data) = data_override {
            if data.is_file() {
                // 显式包:只挂这一个基础包,增量层从包所在目录扫。
                let dir = parent_dir(data);
                return Self::assemble(root, &dir, false, Some(data), overlay);
            }
            if data.is_dir() {
                return Self::assemble(root, data, false, None, overlay);
            }
            return Err(Failure::new(
                EXIT_MISSING,
                format!("--data 指向的路径不存在:{}", data.display()),
            ));
        }

        if root.is_file() {
            let dir = parent_dir(root);
            return Self::assemble(&dir, &dir, false, Some(root), overlay);
        }
        if !root.is_dir() {
            return Err(Failure::new(
                EXIT_MISSING,
                format!(
                    "工程根不存在:{};期望 <project>/data.ypf、<project>/data/ 或 <project>/pac/*.ypf",
                    root.display()
                ),
            ));
        }

        // 开发工程(SDK 布局)把数据放在 `<root>/data/`;发行版直接用 `<root>`。
        let dev = root.join("data");
        let data_root = if dev.is_dir() {
            dev
        } else {
            root.to_path_buf()
        };
        Self::assemble(root, &data_root, true, None, overlay)
    }

    /// 扫描并装配一个数据根。
    ///
    /// 扫描范围 = 数据根 + 数据根 `/pac`;`scan_project_root` 为真时再并入
    /// 工程根一层(引擎的发现规则是"根 + pac",开发工程的包可能放在工程根)。
    /// 按魔数分流基础包/增量层/跳过。
    fn assemble(
        root: &Path,
        data_root: &Path,
        scan_project_root: bool,
        preferred: Option<&Path>,
        overlay: yu_vfs::SharedMem,
    ) -> Result<Self, Failure> {
        let mut packs = PackSet::default();
        let mut updates: Vec<(u32, PathBuf)> = Vec::new();
        let mut seen: Vec<PathBuf> = Vec::new();

        let mut roots: Vec<&Path> = vec![data_root];
        if scan_project_root && root != data_root {
            roots.push(root);
        }
        for dir in scan_dirs(&roots) {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut files: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_file() && is_ypf_name(p))
                .collect();
            // 文件名排序:与文件系统枚举顺序无关,保证挂载顺序可复现。
            files.sort();
            for path in files {
                let identity = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                if seen.contains(&identity) {
                    continue;
                }
                seen.push(identity);
                if !has_ypf_magic(&path) {
                    packs.skipped.push(path);
                } else if let Some(n) = update_number(&path) {
                    updates.push((n, path));
                } else {
                    packs.base.push(path);
                }
            }
        }

        packs.base.sort();
        if let Some(preferred) = preferred {
            // `--data <pack>` / 位置参数直接给包文件:显式覆盖 = 只挂这一个基础包,
            // 同目录的增量层照常叠加(与旧行为一致)。
            if !has_ypf_magic(preferred) {
                return Err(Failure::new(
                    EXIT_MISSING,
                    format!("指定的数据包不是 YPF(魔数不符):{}", preferred.display()),
                ));
            }
            packs.base = vec![preferred.to_path_buf()];
        }
        updates.sort_by_key(|(n, _)| *n);
        packs.updates = updates.into_iter().map(|(_, path)| path).collect();

        let loose = looks_like_data_root(data_root).then(|| data_root.to_path_buf());
        if packs.is_empty() && loose.is_none() {
            return Err(Failure::new(
                EXIT_MISSING,
                format!(
                    "找不到数据入口:{} 下没有 YPF 包,也没有散盘数据目录(ysbin/cg/config/save/pac 等)",
                    data_root.display()
                ),
            ));
        }

        Ok(Self {
            root: root.to_path_buf(),
            // 辅助源(编译器表)在工程根;工程根不存在时退回数据根。
            aux_root: if root.is_dir() {
                root.to_path_buf()
            } else {
                data_root.to_path_buf()
            },
            data_root: data_root.to_path_buf(),
            packs,
            loose,
            source_order: SourceOrder::default(),
            // 缺省严格:直接使用 `Project` 的工具/测试维持旧行为;
            // 引擎启动路径由 `EngineOptions.compat` 显式改写。
            checksum_policy: ChecksumPolicy::Strict,
            overlay,
            remote: None,
        })
    }

    /// Construct a `Project` over a remote range-read file tree (e.g., browser Content I/O).
    pub fn from_remote(
        files: Vec<RemoteFileEntry>,
        fs: Arc<dyn RemoteProjectFs>,
    ) -> Result<Self, Failure> {
        Self::from_remote_with_overlays(files, fs, &[])
    }

    /// Construct a remote `Project` with optional ordered `.retrom/` resource overlay roots.
    ///
    /// When `overlay_roots` is empty, all `.retrom/` entries are completely invisible.
    /// When non-empty, overlays mount in order (later overrides earlier) with priority:
    /// active overlay loose > active overlay `.ypf` packs > base sources.
    pub fn from_remote_with_overlays(
        files: Vec<RemoteFileEntry>,
        fs: Arc<dyn RemoteProjectFs>,
        overlay_roots: &[String],
    ) -> Result<Self, Failure> {
        let overlay = yu_vfs::SharedMem::new(CODEC);
        let mut sizes = HashMap::with_capacity(files.len());
        let mut base_files = Vec::with_capacity(files.len());
        let mut has_data_dir = false;
        for entry in &files {
            let norm = entry.path.replace('\\', "/");
            let trimmed = norm.trim_start_matches('/');
            sizes.insert(trimmed.to_string(), entry.size);
            if !is_retrom_path(trimmed) {
                if trimmed
                    .get(..5)
                    .is_some_and(|head| head.eq_ignore_ascii_case("data/"))
                {
                    has_data_dir = true;
                }
                base_files.push(entry.clone());
            }
        }
        let data_prefix = if has_data_dir {
            "data/".to_string()
        } else {
            String::new()
        };

        let scan_remote_packs = |entries: &[RemoteFileEntry],
                                 root_prefix: &str,
                                 include_data_sub: bool|
         -> PackSet {
            let mut out = PackSet::default();
            let mut updates: Vec<(u32, PathBuf)> = Vec::new();
            let mut candidates: Vec<(String, u64)> = Vec::new();
            for entry in entries {
                let norm = entry.path.replace('\\', "/");
                let trimmed = norm.trim_start_matches('/');
                let rel = if root_prefix.is_empty() {
                    trimmed
                } else {
                    let Some(rest) = strip_prefix_ascii_ci(trimmed, root_prefix) else {
                        continue;
                    };
                    rest
                };
                let lower = rel.to_ascii_lowercase();
                if !lower.ends_with(".ypf") {
                    continue;
                }
                let in_scope = if !include_data_sub {
                    !lower.contains('/')
                        || (lower.starts_with("pac/") && !lower["pac/".len()..].contains('/'))
                } else {
                    !lower.contains('/')
                        || (lower.starts_with("pac/") && !lower["pac/".len()..].contains('/'))
                        || (lower.starts_with("data/") && !lower["data/".len()..].contains('/'))
                        || (lower.starts_with("data/pac/")
                            && !lower["data/pac/".len()..].contains('/'))
                };
                if in_scope {
                    candidates.push((trimmed.to_string(), entry.size));
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0));

            for (rel, size) in candidates {
                let path = PathBuf::from(&rel);
                let is_ypf = size >= 4
                    && fs
                        .read_range(&rel, 0, 4)
                        .map(|b| b.as_slice() == YPF_MAGIC)
                        .unwrap_or(false);
                if !is_ypf {
                    out.skipped.push(path);
                } else if let Some(n) = update_number(&path) {
                    updates.push((n, path));
                } else {
                    out.base.push(path);
                }
            }
            out.base.sort();
            updates.sort_by_key(|(n, _)| *n);
            out.updates = updates.into_iter().map(|(_, path)| path).collect();
            out
        };

        let packs = scan_remote_packs(&base_files, "", !data_prefix.is_empty());

        let has_loose_marker = base_files.iter().any(|entry| {
            let norm = entry.path.replace('\\', "/");
            let trimmed = norm.trim_start_matches('/').to_ascii_lowercase();
            let rest = if data_prefix.is_empty() {
                trimmed.as_str()
            } else {
                match trimmed.strip_prefix("data/") {
                    Some(r) => r,
                    None => return false,
                }
            };
            CONTENT_MARKERS
                .iter()
                .any(|m| rest.starts_with(&format!("{m}/")))
        });

        let mut overlays = Vec::new();
        for raw_root in overlay_roots {
            let Some(prefix) = normalize_overlay_root(raw_root) else {
                continue;
            };
            let mut has_overlay_data_dir = false;
            let mut has_loose = false;
            for entry in &files {
                let norm = entry.path.replace('\\', "/");
                let trimmed = norm.trim_start_matches('/');
                let Some(rel) = strip_prefix_ascii_ci(trimmed, &prefix) else {
                    continue;
                };
                if rel.is_empty() {
                    continue;
                }
                let lower = rel.to_ascii_lowercase();
                if lower.starts_with("data/") {
                    let sub = &lower["data/".len()..];
                    if CONTENT_MARKERS
                        .iter()
                        .any(|m| sub.starts_with(&format!("{m}/")))
                    {
                        has_overlay_data_dir = true;
                    }
                }
                let is_root_ypf = lower.ends_with(".ypf")
                    && (!lower.contains('/')
                        || (lower.starts_with("pac/") && !lower["pac/".len()..].contains('/'))
                        || (lower.starts_with("data/") && !lower["data/".len()..].contains('/'))
                        || (lower.starts_with("data/pac/")
                            && !lower["data/pac/".len()..].contains('/')));
                if !is_root_ypf {
                    has_loose = true;
                }
            }
            let overlay_packs = scan_remote_packs(&files, &prefix, has_overlay_data_dir || !data_prefix.is_empty());
            if !overlay_packs.is_empty() || has_loose {
                let overlay_data_prefix =
                    has_overlay_data_dir.then(|| format!("{prefix}data/"));
                overlays.push(RemoteOverlayLayer {
                    prefix,
                    data_prefix: overlay_data_prefix,
                    packs: overlay_packs,
                    has_loose,
                });
            }
        }

        let root = PathBuf::from("/game");
        let data_root = if data_prefix.is_empty() {
            root.clone()
        } else {
            root.join("data")
        };
        let loose = has_loose_marker.then(|| data_root.clone());
        if packs.is_empty()
            && loose.is_none()
            && overlays.iter().all(|o| o.packs.is_empty() && !o.has_loose)
        {
            return Err(Failure::new(
                EXIT_MISSING,
                "remote game has no YPF packs and no loose YU-RIS data directories",
            ));
        }

        Ok(Self {
            root: root.clone(),
            aux_root: root,
            data_root,
            packs,
            loose,
            source_order: SourceOrder::default(),
            checksum_policy: ChecksumPolicy::Strict,
            overlay,
            remote: Some(RemoteProject {
                files,
                base_files,
                sizes,
                fs,
                data_prefix,
                overlays,
            }),
        })
    }

    /// Read a root-level file by ASCII case-insensitive filename (works for both local & remote).
    pub fn read_root_file_ci(&self, name: &str) -> Option<Vec<u8>> {
        let target = name.to_ascii_lowercase();
        if let Some(remote) = &self.remote {
            // Check active overlays in reverse order (highest priority first).
            for layer in remote.overlays.iter().rev() {
                for entry in &remote.files {
                    let norm = entry.path.replace('\\', "/");
                    let trimmed = norm.trim_start_matches('/');
                    if let Some(rel) = strip_prefix_ascii_ci(trimmed, &layer.prefix) {
                        if !rel.contains('/') && rel.to_ascii_lowercase() == target {
                            let len = usize::try_from(entry.size).ok()?;
                            return remote.fs.read_range(trimmed, 0, len).ok();
                        }
                    }
                }
            }
            for entry in &remote.base_files {
                let norm = entry.path.replace('\\', "/");
                let trimmed = norm.trim_start_matches('/');
                if !trimmed.contains('/') && trimmed.to_ascii_lowercase() == target {
                    let len = usize::try_from(entry.size).ok()?;
                    return remote.fs.read_range(trimmed, 0, len).ok();
                }
            }
            if !remote.data_prefix.is_empty() {
                for entry in &remote.base_files {
                    let norm = entry.path.replace('\\', "/");
                    let trimmed = norm.trim_start_matches('/');
                    if let Some(rest) = strip_prefix_ascii_ci(trimmed, "data/") {
                        if !rest.contains('/') && rest.to_ascii_lowercase() == target {
                            let len = usize::try_from(entry.size).ok()?;
                            return remote.fs.read_range(trimmed, 0, len).ok();
                        }
                    }
                }
            }
            return None;
        }
        for dir in [self.root(), self.aux_root(), self.data_root()] {
            let direct = dir.join(name);
            if direct.is_file() {
                if let Ok(bytes) = std::fs::read(&direct) {
                    return Some(bytes);
                }
            }
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.filter_map(Result::ok) {
                    let p = entry.path();
                    if p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase() == target)
                    {
                        if let Ok(bytes) = std::fs::read(&p) {
                            return Some(bytes);
                        }
                    }
                }
            }
        }
        None
    }

    /// Check if a root-level file exists (ASCII case-insensitive).
    pub fn has_root_file_ci(&self, name: &str) -> bool {
        let target = name.to_ascii_lowercase();
        if let Some(remote) = &self.remote {
            for layer in remote.overlays.iter().rev() {
                if remote.files.iter().any(|entry| {
                    let norm = entry.path.replace('\\', "/");
                    let trimmed = norm.trim_start_matches('/');
                    strip_prefix_ascii_ci(trimmed, &layer.prefix)
                        .is_some_and(|rel| !rel.contains('/') && rel.to_ascii_lowercase() == target)
                }) {
                    return true;
                }
            }
            return remote.base_files.iter().any(|entry| {
                let norm = entry.path.replace('\\', "/");
                let trimmed = norm.trim_start_matches('/');
                !trimmed.contains('/') && trimmed.to_ascii_lowercase() == target
            });
        }
        if self.root().join(name).is_file() {
            return true;
        }
        if let Ok(entries) = std::fs::read_dir(self.root()) {
            for entry in entries.filter_map(Result::ok) {
                let p = entry.path();
                if p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase() == target)
                {
                    return true;
                }
            }
        }
        false
    }

    /// List root `.exe` files (excluding helpers when requested) sorted by descending size.
    pub fn list_root_exes(&self, max_bytes: u64) -> Vec<(u64, PathBuf)> {
        let mut exes: Vec<(u64, PathBuf)> = Vec::new();
        if let Some(remote) = &self.remote {
            for entry in &remote.base_files {
                let norm = entry.path.replace('\\', "/");
                let trimmed = norm.trim_start_matches('/');
                let in_root = !trimmed.contains('/')
                    || (!remote.data_prefix.is_empty()
                        && trimmed
                            .to_ascii_lowercase()
                            .strip_prefix("data/")
                            .is_some_and(|r| !r.contains('/')));
                if in_root
                    && trimmed.to_ascii_lowercase().ends_with(".exe")
                    && entry.size > 0
                    && entry.size <= max_bytes
                {
                    exes.push((entry.size, PathBuf::from(trimmed)));
                }
            }
            exes.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            return exes;
        }
        for dir in [self.root(), self.data_root()] {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok) {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .is_some_and(|ext| ext.to_string_lossy().eq_ignore_ascii_case("exe"))
                {
                    if let Ok(meta) = p.metadata() {
                        let len = meta.len();
                        if len > 0 && len <= max_bytes && !exes.iter().any(|(_, e)| e == &p) {
                            exes.push((len, p));
                        }
                    }
                }
            }
        }
        exes.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        exes
    }

    /// Read a file referenced by `list_root_exes` (local path or remote relative path).
    pub fn read_listed_file(&self, path: &Path) -> Option<Vec<u8>> {
        if let Some(remote) = &self.remote {
            let rel = path.to_string_lossy().replace('\\', "/");
            let size = *remote.sizes.get(rel.as_str())?;
            let len = usize::try_from(size).ok()?;
            return remote.fs.read_range(&rel, 0, len).ok();
        }
        std::fs::read(path).ok()
    }

    /// Load game-bundled scalable fonts from `fonts/` (and `data/fonts/`),
    /// supporting both local and remote projects.
    ///
    /// Only direct `.ttf`/`.otf`/`.ttc`/`.otc` files within `1..=64 MiB` are
    /// read; inactive `.retrom/` directories are strictly excluded on remote
    /// projects. Active overlays precede base game fonts so overlay fonts win
    /// family-name ties deterministically.
    pub fn load_bundled_fonts(&self) -> Vec<Vec<u8>> {
        const MAX_BUNDLED_FONT_BYTES: u64 = 64 * 1024 * 1024;
        fn is_font_name(name: &str) -> bool {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".ttf")
                || lower.ends_with(".otf")
                || lower.ends_with(".ttc")
                || lower.ends_with(".otc")
        }
        fn is_direct_font_under(rel: &str, dir_prefix: &str) -> bool {
            let Some(rest) = strip_prefix_ascii_ci(rel, dir_prefix) else {
                return false;
            };
            !rest.is_empty() && !rest.contains('/') && is_font_name(rest)
        }

        if let Some(remote) = &self.remote {
            let mut ordered: Vec<(String, u64)> = Vec::new();
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            // Active overlays highest priority first (reverse order), then base project fonts.
            for layer in remote.overlays.iter().rev() {
                let mut layer_fonts: Vec<(String, u64)> = Vec::new();
                for entry in &remote.files {
                    if entry.size == 0 || entry.size > MAX_BUNDLED_FONT_BYTES {
                        continue;
                    }
                    let norm = entry.path.replace('\\', "/");
                    let trimmed = norm.trim_start_matches('/');
                    let Some(rel) = strip_prefix_ascii_ci(trimmed, &layer.prefix) else {
                        continue;
                    };
                    let matched = is_direct_font_under(rel, "fonts/")
                        || is_direct_font_under(rel, "data/fonts/");
                    if matched && seen.insert(trimmed.to_ascii_lowercase()) {
                        layer_fonts.push((trimmed.to_string(), entry.size));
                    }
                }
                layer_fonts.sort_by(|a, b| a.0.cmp(&b.0));
                ordered.extend(layer_fonts);
            }
            let mut base_fonts: Vec<(String, u64)> = Vec::new();
            for entry in &remote.base_files {
                if entry.size == 0 || entry.size > MAX_BUNDLED_FONT_BYTES {
                    continue;
                }
                let norm = entry.path.replace('\\', "/");
                let trimmed = norm.trim_start_matches('/');
                let matched = is_direct_font_under(trimmed, "fonts/")
                    || is_direct_font_under(trimmed, "data/fonts/");
                if matched && seen.insert(trimmed.to_ascii_lowercase()) {
                    base_fonts.push((trimmed.to_string(), entry.size));
                }
            }
            base_fonts.sort_by(|a, b| a.0.cmp(&b.0));
            ordered.extend(base_fonts);

            let mut out = Vec::with_capacity(ordered.len());
            for (rel, size) in ordered {
                let Ok(len) = usize::try_from(size) else {
                    continue;
                };
                match remote.fs.read_range(&rel, 0, len) {
                    Ok(bytes) if !bytes.is_empty() => out.push(bytes),
                    Ok(_) => {}
                    Err(err) => log::warn!(
                        target: "yu-font",
                        "[font] failed to read bundled remote font {rel}: {err}"
                    ),
                }
            }
            return out;
        }

        let mut dirs: Vec<PathBuf> = Vec::new();
        for base in [self.root(), self.data_root()] {
            let Ok(entries) = std::fs::read_dir(base) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok) {
                let p = entry.path();
                if p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case("fonts"))
                {
                    let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                    if !dirs.iter().any(|existing| existing == &canon) {
                        dirs.push(canon);
                    }
                }
            }
        }
        let mut paths: Vec<PathBuf> = Vec::new();
        for dir in dirs {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok) {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !is_font_name(name) {
                    continue;
                }
                let Ok(meta) = p.metadata() else {
                    continue;
                };
                if meta.len() == 0 || meta.len() > MAX_BUNDLED_FONT_BYTES {
                    continue;
                }
                paths.push(p);
            }
        }
        paths.sort();
        paths.dedup();
        let mut out = Vec::with_capacity(paths.len());
        for path in paths {
            match std::fs::read(&path) {
                Ok(bytes) if !bytes.is_empty() => out.push(bytes),
                Ok(_) => {}
                Err(err) => log::warn!(
                    target: "yu-font",
                    "[font] failed to read bundled font {}: {err}",
                    path.display()
                ),
            }
        }
        out
    }

    /// 当前封包负载校验策略。
    pub fn checksum_policy(&self) -> ChecksumPolicy {
        self.checksum_policy
    }

    /// 改写封包负载校验策略(引擎启动前按兼容模式设置)。
    pub fn set_checksum_policy(&mut self, policy: ChecksumPolicy) {
        self.checksum_policy = policy;
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 只读 `ysbin/ysc.ybn` 头版本(`+0x04`,LE u32);不解析命令表。
    ///
    /// 补丁编码解析发生在 `Vm::boot` 之前,但 v555 的静态 lead 表只能
    /// 按版本门控;这里先取 8 字节头做一次轻量判定。
    #[must_use]
    pub fn ysc_version(&self) -> Option<u32> {
        let source = self.open_source().ok()?;
        let key = yu_vfs::LookupKey::new(b"ysbin/ysc.ybn", CODEC).ok()?;
        let bytes = source.open(&key).ok()?;
        if bytes.len() < 8 || &bytes[..4] != b"YSCM" {
            return None;
        }
        Some(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
    }

    pub fn aux_root(&self) -> &Path {
        &self.aux_root
    }

    /// 数据根(散盘回退与包扫描的共同根)。
    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    /// 封包层(基础包 / 增量层 / 跳过的非 YPF)。
    pub fn packs(&self) -> &PackSet {
        &self.packs
    }

    /// 散盘叠层目录(不存在则为 `None`)。
    pub fn loose(&self) -> Option<&Path> {
        self.loose.as_deref()
    }

    /// 主入口形态摘要。
    pub fn entry(&self) -> DataEntry {
        if self.packs.is_empty() {
            DataEntry::Loose(self.loose.clone().unwrap_or_else(|| self.data_root.clone()))
        } else {
            DataEntry::Packed(self.packs.clone())
        }
    }

    /// 引擎增量包:`update1.ypf`…`update9.ypf`,按序号递增返回(后挂覆盖先挂)。
    ///
    /// REA:目录扫描按 `.ypf` 后缀命中 `update1..9.ypf` 并按序号登记
    /// (`FUN_0045eda0` / `FUN_0045e3b8`,side notes `format-ypf.md`),
    /// 随后在基础数据之后依序挂载;序号域就是 1..9,`update10.ypf` 不在内
    /// (它是基础包)。
    pub fn update_packs(&self) -> Vec<PathBuf> {
        self.packs.updates.clone()
    }

    /// 当前官方脚本源顺序。
    pub fn source_order(&self) -> SourceOrder {
        self.source_order
    }

    /// 显式覆盖源顺序(CLI/测试;默认按官方模式 0)。
    pub fn set_source_order(&mut self, order: SourceOrder) {
        self.source_order = order;
    }

    /// 把基础包、增量层、散盘按官方顺序压入挂载栈。
    ///
    /// `Mount` 后挂覆盖:
    /// - `LooseFirst`(模式 0):pack → loose,散盘最终在上;
    /// - `PackFirst`(模式 1):loose → pack,包最终在上。
    fn push_sources(&self, mount: &mut Mount) -> Result<(), Failure> {
        match self.source_order {
            SourceOrder::LooseFirst => {
                self.push_packs(mount)?;
                self.push_loose(mount)?;
            }
            SourceOrder::PackFirst => {
                self.push_loose(mount)?;
                self.push_packs(mount)?;
            }
        }
        // Active `.retrom/` resource overlays layer above base sources (later wins):
        // within each overlay, `.ypf` packs mount first and loose files mount above packs.
        self.push_remote_overlays(mount)?;
        // 合成资产叠层始终置顶(`LOAD[ID]` 缩略图)。
        mount.push(Box::new(self.overlay.clone()));
        Ok(())
    }

    fn push_remote_pack_set(&self, remote: &RemoteProject, packs: &PackSet, mount: &mut Mount) -> Result<(), Failure> {
        for path in packs.base.iter().chain(packs.updates.iter()) {
            let rel = path.to_string_lossy().replace('\\', "/");
            let size = *remote
                .sizes
                .get(rel.as_str())
                .ok_or_else(|| Failure::runtime(format!("missing remote pack size for {rel}")))?;
            let reader = remote
                .fs
                .open_reader(&rel, size)
                .map_err(|e| Failure::runtime(format!("打开 {rel} 失败: {e}")))?;
            let mut source = YpfSource::open_reader_with_policy(
                path,
                reader,
                size,
                CODEC,
                self.checksum_policy,
            )
            .map_err(|d| Failure::runtime(format!("打开 {rel} 失败: {d}")))?;
            let fs = Arc::clone(&remote.fs);
            let pack_rel = rel.clone();
            source.set_prefetch_ranges(Box::new(move |ranges| {
                let mapped: Vec<(&str, u64, usize)> = ranges
                    .iter()
                    .map(|&(off, len)| (pack_rel.as_str(), off, len))
                    .collect();
                fs.prefetch_ranges(&mapped);
            }));
            mount.push(Box::new(source));
        }
        Ok(())
    }

    fn push_remote_overlays(&self, mount: &mut Mount) -> Result<(), Failure> {
        let Some(remote) = &self.remote else {
            return Ok(());
        };
        for layer in &remote.overlays {
            self.push_remote_pack_set(remote, &layer.packs, mount)?;
            if layer.has_loose {
                mount.push(Box::new(RemoteDirSource::new(
                    format!("remote-overlay:{}", layer.prefix),
                    &layer.prefix,
                    &remote.files,
                    Arc::clone(&remote.fs),
                    CODEC,
                )));
                if let Some(data_prefix) = &layer.data_prefix {
                    mount.push(Box::new(RemoteDirSource::new(
                        format!("remote-overlay-data:{data_prefix}"),
                        data_prefix,
                        &remote.files,
                        Arc::clone(&remote.fs),
                        CODEC,
                    )));
                }
            }
        }
        Ok(())
    }

    fn push_packs(&self, mount: &mut Mount) -> Result<(), Failure> {
        if let Some(remote) = &self.remote {
            return self.push_remote_pack_set(remote, &self.packs, mount);
        }
        for path in &self.packs.base {
            mount.push(Box::new(open_ypf(path, self.checksum_policy)?));
        }
        for path in &self.packs.updates {
            mount.push(Box::new(open_ypf(path, self.checksum_policy)?));
        }
        Ok(())
    }

    fn push_loose(&self, mount: &mut Mount) -> Result<(), Failure> {
        if let Some(remote) = &self.remote {
            if self.loose.is_some() {
                mount.push(Box::new(RemoteDirSource::new(
                    "remote-loose".to_string(),
                    &remote.data_prefix,
                    &remote.base_files,
                    Arc::clone(&remote.fs),
                    CODEC,
                )));
            }
            return Ok(());
        }
        if let Some(dir) = &self.loose {
            if dir.is_dir() {
                mount.push(Box::new(DirSource::open(dir, CODEC).map_err(|d| {
                    Failure::runtime(format!("打开 {} 失败: {d}", dir.display()))
                })?));
            }
        }
        Ok(())
    }

    /// 打开主数据源(每次 boot 独立打开;文件句柄不复用)。
    pub fn open_source(&self) -> Result<Box<dyn DataSource>, Failure> {
        let mut mount = Mount::new(CODEC);
        self.push_sources(&mut mount)?;
        Ok(Box::new(mount))
    }

    /// 运行时合成资产叠层(`LOAD[ID]` 缩略图写入点;所有数据源共享)。
    pub fn overlay(&self) -> &yu_vfs::SharedMem {
        &self.overlay
    }

    /// 辅助源:工程根(`system/YSCom/YSCom.ycd` 可能在这里;缺失不是错误)。
    pub fn open_aux(&self) -> Result<Box<dyn DataSource>, Failure> {
        if let Some(remote) = &self.remote {
            return Ok(Box::new(RemoteDirSource::new(
                "remote-aux".to_string(),
                "",
                &remote.base_files,
                Arc::clone(&remote.fs),
                CODEC,
            )));
        }
        Ok(Box::new(DirSource::open(&self.aux_root, CODEC).map_err(
            |d| Failure::runtime(format!("打开 {} 失败: {d}", self.aux_root.display())),
        )?))
    }

    /// 纹理挂载栈:与 [`Project::open_source`] 共用官方源顺序。
    pub fn mount(&self) -> Result<Mount, Failure> {
        let mut mount = Mount::new(CODEC);
        self.push_sources(&mut mount)?;
        Ok(mount)
    }

    pub fn describe(&self) -> DatasetInfo {
        let kind = if self.packs.is_empty() {
            "loose"
        } else {
            "packed"
        };
        let path = self
            .packs
            .base
            .first()
            .or_else(|| self.packs.updates.first())
            .cloned()
            .unwrap_or_else(|| self.data_root.clone());
        let bytes = if let Some(remote) = &self.remote {
            self.packs
                .base
                .iter()
                .chain(self.packs.updates.iter())
                .filter_map(|p| {
                    remote
                        .sizes
                        .get(p.to_string_lossy().replace('\\', "/").as_str())
                })
                .copied()
                .sum()
        } else {
            self.packs
                .base
                .iter()
                .chain(self.packs.updates.iter())
                .filter_map(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
                .sum()
        };
        DatasetInfo {
            kind,
            path,
            bytes,
            packs: self.packs.base.len(),
            updates: self.packs.updates.len(),
            skipped: self.packs.skipped.len(),
        }
    }
}

fn parent_dir(path: &Path) -> PathBuf {
    path.parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// 包扫描目录:每个给定根一层,外加其 `pac/` 子目录(去重)。
fn scan_dirs(roots: &[&Path]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(roots.len() * 2);
    for base in roots {
        for candidate in [base.to_path_buf(), base.join("pac")] {
            if !dirs.iter().any(|d| d == &candidate) {
                dirs.push(candidate);
            }
        }
    }
    dirs
}

fn is_ypf_name(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ypf"))
}

/// `update1..9.ypf` → 序号;其余(含 `update10.ypf`)是基础包。
///
/// 引擎序号域只有 1..9(`docs/formats/ypf.md` §4);比较不区分大小写,
/// 因为 Windows 文件名本身不区分。
fn update_number(path: &Path) -> Option<u32> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let digits = name.strip_prefix("update")?.strip_suffix(".ypf")?;
    if digits.len() != 1 {
        return None;
    }
    let n = digits.parse::<u32>().ok()?;
    (1..=9).contains(&n).then_some(n)
}

fn has_ypf_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && magic == YPF_MAGIC
}

fn looks_like_data_root(dir: &Path) -> bool {
    dir.is_dir()
        && CONTENT_MARKERS
            .iter()
            .any(|marker| dir.join(marker).is_dir())
}

fn open_ypf(path: &Path, checksum_policy: ChecksumPolicy) -> Result<YpfSource, Failure> {
    YpfSource::open_with_policy(path, CODEC, checksum_policy)
        .map_err(|d| Failure::runtime(format!("打开 {} 失败: {d}", path.display())))
}

pub fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use yu_log::code::vfs;
    use yu_vfs::{
        ypf::{murmur2, name_len_code},
        LookupKey,
    };

    fn temp_root(tag: &str) -> PathBuf {
        // 缺省落在**仓库内** `target/test-tmp`(本仓既有约定):受限环境
        // (Codex 沙箱等)只允许写工作区,系统 TEMP 会 `PermissionDenied`。
        // `YURIS_TEST_TMP` 仍可覆盖。
        let base = std::env::var_os("YURIS_TEST_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp")
            });
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = base.join(format!("yu-cli-{tag}-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir)
            .unwrap_or_else(|e| panic!("create_dir_all({}) 失败: {e}", dir.display()));
        dir
    }

    /// 最小 v495 包写入器(仅测试;原样存储,布局同 yu-vfs 测试支持)。
    fn write_pack(path: &Path, entries: &[(&[u8], &[u8])]) {
        write_pack_ex(path, entries, false);
    }

    /// 同 [`write_pack`],`stale_hash = true` 时索引保留 0 哈希
    /// (模拟第三方补丁包:负载已替换、索引没重算)。
    fn write_pack_ex(path: &Path, entries: &[(&[u8], &[u8])], stale_hash: bool) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut index = Vec::new();
        let mut record_starts = Vec::with_capacity(entries.len());
        for (name, _) in entries {
            record_starts.push(index.len());
            index.extend_from_slice(&murmur2(name, 0).to_le_bytes());
            index.push(name_len_code(name.len() as u8, 495));
            index.extend(name.iter().map(|b| !*b));
            index.push(0); // type
            index.push(0); // compressed
            index.extend_from_slice(&0u32.to_le_bytes()); // usize
            index.extend_from_slice(&0u32.to_le_bytes()); // csize
            index.extend_from_slice(&0u32.to_le_bytes()); // dataOffset low
            index.extend_from_slice(&0u32.to_le_bytes()); // dataOffset high
            index.extend_from_slice(&0u32.to_le_bytes()); // payloadHash
        }
        let data_start = 0x20 + index.len();
        let mut data = Vec::new();
        let mut offset = data_start as u64;
        for (i, (name, bytes)) in entries.iter().enumerate() {
            let meta = record_starts[i] + 4 + 1 + name.len();
            index[meta + 2..meta + 6].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            index[meta + 6..meta + 10].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            index[meta + 10..meta + 14].copy_from_slice(&(offset as u32).to_le_bytes());
            let hash = if stale_hash { 0 } else { murmur2(bytes, 0) };
            index[meta + 18..meta + 22].copy_from_slice(&hash.to_le_bytes());
            data.extend_from_slice(bytes);
            offset += bytes.len() as u64;
        }
        let mut out = Vec::with_capacity(data_start + data.len());
        out.extend_from_slice(b"YPF\0");
        out.extend_from_slice(&495u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data_start as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&index);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    fn lookup(source: &dyn DataSource, raw: &[u8]) -> Vec<u8> {
        source
            .open(&LookupKey::new(raw, CODEC).unwrap())
            .unwrap_or_else(|d| panic!("open {:?} failed: {d}", String::from_utf8_lossy(raw)))
    }

    struct RemotePack(Vec<u8>);

    impl RemoteProjectFs for RemotePack {
        fn open_reader(&self, _: &str, _: u64) -> Result<Box<dyn ReadSeek>, String> {
            Ok(Box::new(std::io::Cursor::new(self.0.clone())))
        }

        fn read_range(&self, _: &str, offset: u64, len: usize) -> Result<Vec<u8>, String> {
            self.0
                .get(offset as usize..offset as usize + len)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| "invalid range".into())
        }
    }

    #[test]
    fn remote_project_checksum_policy_reaches_random_access_archives() {
        let root = temp_root("remote-checksum-policy");
        let path = root.join("data.ypf");
        write_pack_ex(&path, &[(b"a.txt".as_slice(), b"patched")], true);
        let bytes = std::fs::read(path).unwrap();
        let mut project = Project::from_remote(
            vec![RemoteFileEntry {
                path: "data.ypf".into(),
                size: bytes.len() as u64,
            }],
            Arc::new(RemotePack(bytes)),
        )
        .unwrap();
        let key = LookupKey::new(b"a.txt", CODEC).unwrap();
        assert_eq!(
            project.open_source().unwrap().open(&key).unwrap_err().code,
            vfs::YPF_CHECKSUM
        );
        project.set_checksum_policy(ChecksumPolicy::Loose);
        assert_eq!(
            project.open_source().unwrap().open(&key).unwrap(),
            b"patched"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn update_packs_enumerate_in_numeric_order() {
        let root = temp_root("upd-order");
        write_pack(&root.join("data.ypf"), &[(b"a.txt".as_slice(), b"base")]);
        write_pack(&root.join("update3.ypf"), &[(b"a.txt", b"u3")]);
        write_pack(&root.join("update1.ypf"), &[(b"a.txt", b"u1")]);
        // 引擎序号域只有 1..9;update10 不入增量层(按基础包处理)。
        write_pack(&root.join("update10.ypf"), &[(b"b.txt", b"u10")]);
        let project = Project::discover(&root, None).unwrap();
        let names: Vec<String> = project
            .update_packs()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["update1.ypf", "update3.ypf"]);
        assert_eq!(
            project.describe().packs,
            2,
            "data.ypf + update10.ypf 都是基础包"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn open_source_layers_updates_over_base_pack() {
        let root = temp_root("upd-open");
        write_pack(
            &root.join("data.ypf"),
            &[(b"a.txt".as_slice(), b"base"), (b"shared.txt", b"base")],
        );
        write_pack(
            &root.join("update1.ypf"),
            &[(b"shared.txt", b"u1"), (b"only1.txt", b"one")],
        );
        write_pack(&root.join("update2.ypf"), &[(b"shared.txt", b"u2")]);

        let project = Project::discover(&root, None).unwrap();
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"a.txt"), b"base");
        // update2 > update1 > 基础包(引擎实测顺序: 基础包 + update1..9)。
        assert_eq!(lookup(source.as_ref(), b"shared.txt"), b"u2");
        assert_eq!(lookup(source.as_ref(), b"only1.txt"), b"one");
        let diag = source
            .open(&LookupKey::new(b"nope.txt", CODEC).unwrap())
            .unwrap_err();
        assert_eq!(diag.code, vfs::MISSING);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn open_source_defaults_to_official_loose_first() {
        let root = temp_root("loose-first");
        write_pack(
            &root.join("data.ypf"),
            &[
                (b"shared.txt".as_slice(), b"pack"),
                (b"pack-only.txt", b"pack"),
            ],
        );
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/shared.txt"), b"loose").unwrap();
        std::fs::write(root.join("data/ysbin/a.ybn"), b"script").unwrap();

        let project = Project::discover(&root, None).unwrap();
        assert_eq!(project.source_order(), SourceOrder::LooseFirst);
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"shared.txt"), b"loose");
        assert_eq!(lookup(source.as_ref(), b"pack-only.txt"), b"pack");
        assert_eq!(lookup(source.as_ref(), b"ysbin/a.ybn"), b"script");
        std::fs::remove_dir_all(&root).ok();
    }

    /// 兼容模式在工程层的接线:同一包,严格失败、宽松读取补丁后的字节。
    #[test]
    fn project_checksum_policy_flows_into_open_source() {
        let root = temp_root("checksum-policy");
        write_pack_ex(
            &root.join("data.ypf"),
            &[(b"a.txt".as_slice(), b"patched")],
            true,
        );

        let mut project = Project::discover(&root, None).unwrap();
        // 默认严格:失配 = 旧行为(Unimplemented)。
        assert_eq!(project.checksum_policy(), ChecksumPolicy::Strict);
        let source = project.open_source().unwrap();
        let diag = source
            .open(&LookupKey::new(b"a.txt", CODEC).unwrap())
            .unwrap_err();
        assert_eq!(diag.code, vfs::YPF_CHECKSUM);

        // 宽松:同一包读出补丁后的真实字节。
        project.set_checksum_policy(ChecksumPolicy::Loose);
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"a.txt"), b"patched");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn pack_first_source_order_puts_pack_above_loose() {
        let root = temp_root("pack-first");
        write_pack(
            &root.join("data.ypf"),
            &[
                (b"shared.txt".as_slice(), b"pack"),
                (b"pack-only.txt", b"pack"),
            ],
        );
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/shared.txt"), b"loose").unwrap();
        std::fs::write(root.join("data/ysbin/a.ybn"), b"script").unwrap();

        let mut project = Project::discover(&root, None).unwrap();
        project.set_source_order(SourceOrder::PackFirst);
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"shared.txt"), b"pack");
        assert_eq!(lookup(source.as_ref(), b"pack-only.txt"), b"pack");
        assert_eq!(lookup(source.as_ref(), b"ysbin/a.ybn"), b"script");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn mount_puts_updates_above_base_and_below_loose() {
        let root = temp_root("upd-mount");
        write_pack(
            &root.join("data.ypf"),
            &[(b"a.txt".as_slice(), b"base"), (b"shared.txt", b"base")],
        );
        write_pack(
            &root.join("update1.ypf"),
            &[(b"shared.txt", b"u1"), (b"only1.txt", b"one")],
        );
        std::fs::create_dir_all(root.join("data/cg")).unwrap();
        std::fs::write(root.join("data/shared.txt"), b"loose").unwrap();
        std::fs::write(root.join("data/cg/x.png"), b"png").unwrap();

        let project = Project::discover(&root, None).unwrap();
        let mount = project.mount().unwrap();
        // 散盘覆写通道在最上,能压过官方增量内容。
        assert_eq!(mount.open_path(b"shared.txt").unwrap(), b"loose");
        assert_eq!(mount.open_path(b"a.txt").unwrap(), b"base");
        assert_eq!(mount.open_path(b"only1.txt").unwrap(), b"one");
        assert_eq!(mount.open_path(b"cg/x.png").unwrap(), b"png");
        std::fs::remove_dir_all(&root).ok();
    }

    /// 商业发行版的真实布局:`pac/` 下按内容命名的多包 + 增量层 + 伪装成
    /// `.ypf` 的影片(实测 0.481 商业包: `pac/bn.ypf` … `pac/ed01.ypf`)。
    #[test]
    fn pac_directory_multipack_is_discovered_and_non_ypf_is_skipped() {
        let root = temp_root("pac-multi");
        write_pack(&root.join("pac/bn.ypf"), &[(b"ysbin/a.ybn", b"script")]);
        write_pack(&root.join("pac/cg.ypf"), &[(b"cg/b.png", b"png")]);
        write_pack(&root.join("pac/update1.ypf"), &[(b"cg/b.png", b"png-u1")]);
        // MPEG-PS 影片伪装成 .ypf:魔数 00 00 01 BA。
        std::fs::write(root.join("pac/ed01.ypf"), [0x00, 0x00, 0x01, 0xBA, 0x21]).unwrap();

        let project = Project::discover(&root, None).unwrap();
        let packs = project.packs();
        let names: Vec<String> = packs
            .base
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["bn.ypf", "cg.ypf"], "基础包按文件名确定性排序");
        assert_eq!(packs.updates.len(), 1);
        assert_eq!(packs.skipped.len(), 1, "ed01.ypf 非 YPF,跳过并计数");

        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"ysbin/a.ybn"), b"script");
        // update1 覆盖同名资产。
        assert_eq!(lookup(source.as_ref(), b"cg/b.png"), b"png-u1");

        let info = project.describe();
        assert_eq!(info.kind, "packed");
        assert_eq!((info.packs, info.updates, info.skipped), (2, 1, 1));
        std::fs::remove_dir_all(&root).ok();
    }

    /// 根目录与 `pac/` 两处的包都要扫到(引擎的扫描范围是根 + pac)。
    #[test]
    fn root_and_pac_packs_are_both_scanned() {
        let root = temp_root("root-pac");
        write_pack(&root.join("data.ypf"), &[(b"a.txt".as_slice(), b"root")]);
        write_pack(&root.join("pac/extra.ypf"), &[(b"b.txt", b"pac")]);

        let project = Project::discover(&root, None).unwrap();
        assert_eq!(project.describe().packs, 2);
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"a.txt"), b"root");
        assert_eq!(lookup(source.as_ref(), b"b.txt"), b"pac");
        std::fs::remove_dir_all(&root).ok();
    }

    /// 纯散盘工程(SDK 布局):`data/` 下没有包,只有目录树。
    #[test]
    fn loose_only_project_uses_data_directory() {
        let root = temp_root("loose-only");
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/ysbin/yst00000.ybn"), b"loose").unwrap();

        let project = Project::discover(&root, None).unwrap();
        assert_eq!(project.describe().kind, "loose");
        assert_eq!(project.data_root(), root.join("data"));
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"ysbin/yst00000.ybn"), b"loose");
        std::fs::remove_dir_all(&root).ok();
    }

    /// `--data <pack>`:显式覆盖只挂指定的基础包,同目录的增量层照常叠加。
    #[test]
    fn preferred_pack_overrides_base_and_updates_still_layer() {
        let root = temp_root("preferred");
        write_pack(&root.join("aaa.ypf"), &[(b"x.txt".as_slice(), b"aaa")]);
        write_pack(&root.join("zzz.ypf"), &[(b"x.txt", b"zzz")]);
        write_pack(&root.join("update1.ypf"), &[(b"y.txt", b"u1")]);

        let project = Project::discover(&root, Some(&root.join("zzz.ypf"))).unwrap();
        assert_eq!(
            project
                .describe()
                .path
                .file_name()
                .unwrap()
                .to_string_lossy(),
            "zzz.ypf"
        );
        assert_eq!(project.describe().packs, 1, "覆盖时只挂指定的基础包");
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"x.txt"), b"zzz");
        assert_eq!(lookup(source.as_ref(), b"y.txt"), b"u1");
        std::fs::remove_dir_all(&root).ok();
    }

    struct MemRemoteFs(BTreeMap<String, Vec<u8>>);

    impl RemoteProjectFs for MemRemoteFs {
        fn open_reader(&self, rel_path: &str, _: u64) -> Result<Box<dyn ReadSeek>, String> {
            let bytes = self
                .0
                .get(rel_path)
                .ok_or_else(|| format!("missing {rel_path}"))?;
            Ok(Box::new(std::io::Cursor::new(bytes.clone())))
        }

        fn read_range(&self, rel_path: &str, offset: u64, len: usize) -> Result<Vec<u8>, String> {
            let bytes = self
                .0
                .get(rel_path)
                .ok_or_else(|| format!("missing {rel_path}"))?;
            let start = offset as usize;
            let end = start.saturating_add(len);
            bytes
                .get(start..end)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| format!("range {start}..{end} out of bounds for {rel_path}"))
        }
    }

    fn build_pack_bytes(tag: &str, entries: &[(&[u8], &[u8])]) -> Vec<u8> {
        let root = temp_root(tag);
        let path = root.join("pack.ypf");
        write_pack(&path, entries);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_dir_all(&root).ok();
        bytes
    }

    #[test]
    fn remote_overlays_hide_retrom_when_empty_and_layer_with_priority_when_active() {
        let base_pack = build_pack_bytes(
            "ov-base",
            &[
                (b"ysbin/yst00000.ybn", b"base-pack-script"),
                (b"cg/bg01.png", b"base-pack-cg"),
                (b"cg/only_base.png", b"only-base"),
            ],
        );
        let ov1_pack = build_pack_bytes(
            "ov-1",
            &[
                (b"ysbin/yst00000.ybn", b"ov1-pack-script"),
                (b"cg/bg01.png", b"ov1-pack-cg"),
            ],
        );
        let mut files_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        files_map.insert("pac/bn.ypf".into(), base_pack);
        files_map.insert("ysbin/loose_only.ybn".into(), b"base-loose".to_vec());
        files_map.insert("game.exe".into(), b"MZbase".to_vec());
        files_map.insert("codecs.json".into(), br#"{"script":"cp932"}"#.to_vec());
        // Overlay 1: pack + loose file + root codecs.json
        files_map.insert(".retrom/patches/cn1/update2.ypf".into(), ov1_pack);
        files_map.insert(
            ".retrom/patches/cn1/ysbin/yst00000.ybn".into(),
            b"ov1-loose-script".to_vec(),
        );
        files_map.insert(
            ".retrom/patches/cn1/codecs.json".into(),
            br#"{"script":"gbk"}"#.to_vec(),
        );
        files_map.insert(".retrom/patches/cn1/patch.exe".into(), b"MZpatch".to_vec());
        // Overlay 2: higher-priority loose override
        files_map.insert(
            ".retrom/patches/cn2/cg/bg01.png".into(),
            b"ov2-loose-cg".to_vec(),
        );
        files_map.insert(
            ".retrom/patches/cn2/sjis_ext.bin".into(),
            b"tunnel-bytes".to_vec(),
        );

        let entries: Vec<RemoteFileEntry> = files_map
            .iter()
            .map(|(path, bytes)| RemoteFileEntry {
                path: path.clone(),
                size: bytes.len() as u64,
            })
            .collect();
        let fs = Arc::new(MemRemoteFs(files_map));

        // 1. Empty overlay_roots: strict zero-.retrom/ visibility.
        let base_only = Project::from_remote_with_overlays(entries.clone(), fs.clone(), &[]).unwrap();
        let base_src = base_only.open_source().unwrap();
        assert_eq!(lookup(base_src.as_ref(), b"ysbin/yst00000.ybn"), b"base-pack-script");
        assert_eq!(lookup(base_src.as_ref(), b"cg/bg01.png"), b"base-pack-cg");
        assert_eq!(lookup(base_src.as_ref(), b"ysbin/loose_only.ybn"), b"base-loose");
        assert!(!base_only.has_root_file_ci("sjis_ext.bin"));
        assert_eq!(
            base_only.read_root_file_ci("codecs.json").as_deref(),
            Some(br#"{"script":"cp932"}"#.as_slice())
        );
        assert_eq!(base_only.list_root_exes(1024).len(), 1);
        assert!(!base_src.exists(&LookupKey::new(b".retrom/patches/cn1/update2.ypf", CODEC).unwrap()));
        let aux = base_only.open_aux().unwrap();
        assert!(!aux.exists(&LookupKey::new(b".retrom/patches/cn1/codecs.json", CODEC).unwrap()));

        // 2. Single overlay active: overlay loose > overlay pack > base.
        let with_ov1 = Project::from_remote_with_overlays(
            entries.clone(),
            fs.clone(),
            &[".retrom/patches/cn1".to_string()],
        )
        .unwrap();
        let ov1_src = with_ov1.open_source().unwrap();
        assert_eq!(lookup(ov1_src.as_ref(), b"ysbin/yst00000.ybn"), b"ov1-loose-script");
        assert_eq!(lookup(ov1_src.as_ref(), b"cg/bg01.png"), b"ov1-pack-cg");
        assert_eq!(lookup(ov1_src.as_ref(), b"cg/only_base.png"), b"only-base");
        assert_eq!(
            with_ov1.read_root_file_ci("codecs.json").as_deref(),
            Some(br#"{"script":"gbk"}"#.as_slice())
        );
        assert!(!with_ov1.has_root_file_ci("sjis_ext.bin"));

        // 3. Multi-overlay active: cn2 overrides cn1, while cn1 still overrides base.
        let with_both = Project::from_remote_with_overlays(
            entries,
            fs,
            &[
                ".retrom/patches/cn1".to_string(),
                ".retrom/patches/cn2".to_string(),
            ],
        )
        .unwrap();
        let both_src = with_both.open_source().unwrap();
        assert_eq!(lookup(both_src.as_ref(), b"ysbin/yst00000.ybn"), b"ov1-loose-script");
        assert_eq!(lookup(both_src.as_ref(), b"cg/bg01.png"), b"ov2-loose-cg");
        assert!(with_both.has_root_file_ci("sjis_ext.bin"));
        assert_eq!(
            with_both.read_root_file_ci("sjis_ext.bin").as_deref(),
            Some(b"tunnel-bytes".as_slice())
        );
    }

    #[test]
    fn load_bundled_fonts_reads_local_and_remote_fonts_with_overlay_isolation() {
        // Local project: loads root/fonts/*.ttf|otf, ignores non-fonts and empty files.
        let root = temp_root("bundled-fonts-local");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::create_dir_all(root.join("fonts")).unwrap();
        std::fs::write(root.join("fonts/b.otf"), b"font-b").unwrap();
        std::fs::write(root.join("fonts/a.ttf"), b"font-a").unwrap();
        std::fs::write(root.join("fonts/empty.ttf"), b"").unwrap();
        std::fs::write(root.join("fonts/readme.txt"), b"ignore").unwrap();

        let local = Project::discover(&root, None).unwrap();
        assert_eq!(
            local.load_bundled_fonts(),
            vec![b"font-a".to_vec(), b"font-b".to_vec()]
        );
        let _ = std::fs::remove_dir_all(&root);

        // Remote project: hides .retrom/ fonts when overlays inactive; layers active overlay first.
        let mut files_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        files_map.insert("ysbin/yst00000.ybn".to_string(), b"script".to_vec());
        files_map.insert("fonts/base.otf".to_string(), b"base-font".to_vec());
        files_map.insert(
            ".retrom/patches/cn/fonts/patch.ttf".to_string(),
            b"overlay-font".to_vec(),
        );
        files_map.insert("fonts/note.txt".to_string(), b"ignore".to_vec());
        let entries: Vec<RemoteFileEntry> = files_map
            .iter()
            .map(|(path, bytes)| RemoteFileEntry {
                path: path.clone(),
                size: bytes.len() as u64,
            })
            .collect();
        let fs = Arc::new(MemRemoteFs(files_map));

        let base_remote = Project::from_remote_with_overlays(entries.clone(), fs.clone(), &[]).unwrap();
        assert_eq!(base_remote.load_bundled_fonts(), vec![b"base-font".to_vec()]);

        let ov_remote = Project::from_remote_with_overlays(
            entries,
            fs,
            &[".retrom/patches/cn".to_string()],
        )
        .unwrap();
        assert_eq!(
            ov_remote.load_bundled_fonts(),
            vec![b"overlay-font".to_vec(), b"base-font".to_vec()]
        );
    }
}
