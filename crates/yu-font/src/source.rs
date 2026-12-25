//! Font discovery and face selection.
//!
//! Evidence: the 0.495 engine bundles no font (`data.ypf` has zero
//! `.ttf/.otf/.ttc/.fnt` entries), enumerates installed fonts with
//! `EnumFontFamiliesExA(SHIFTJIS_CHARSET)` and tries a fixed fallback list:
//! "ＭＳ ゴシック", "標準ゴシック", "ＭＳ Ｐゴシック", "ＭＳ 明朝",
//! "標準明朝" (REA `FUN_00403afc` @ 0x403afc, strings @ 0x807008..0x807044).
//!
//! `FaceId` is source-local: it indexes the face table of one [`FontSource`].
//! A cache must therefore never mix faces from two sources.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use yu_log::{Boundary, Diag};

use crate::code;
use crate::style::Italic;

/// Font file behind a fontdb face (`None` for caller-supplied bytes).
///
/// `Source::File` exists only with fontdb's `fs` feature, which
/// `Cargo.toml` enables for every non-wasm target and nowhere else; the
/// inner `cfg` mirrors that. wasm enumerates nothing, so the fallback arm
/// is the only one it can reach.
fn source_path_of(source: &fontdb::Source) -> Option<PathBuf> {
    let _ = source;
    #[cfg(not(target_arch = "wasm32"))]
    {
        match source {
            fontdb::Source::File(path) => return Some(path.clone()),
            _ => {}
        }
    }
    None
}

/// Engine fallback list, in the exact order `FUN_00403afc` tries it.
pub const ENGINE_DEFAULT_FAMILIES: &[&str] = &[
    "ＭＳ ゴシック",
    "標準ゴシック",
    "ＭＳ Ｐゴシック",
    "ＭＳ 明朝",
    "標準明朝",
];

/// Canonical 24-character Simplified Chinese coverage probe.
///
/// Combines 20 high-frequency simplified characters with 4 uncommon GB2312/GBK
/// characters (`鲷`, `邋`, `遢`, `骤`) so Japanese-only, Latin-only, and
/// heavily subsetted Chinese fonts are reliably rejected when deciding whether
/// a game-bundled font can safely serve as primary under `font_priority`.
pub const SC_COVERAGE_PROBE: &[char] = &[
    '这', '们', '说', '没', '对', '让', '还', '进',
    '给', '过', '会', '来', '着', '里', '么', '为',
    '种', '样', '点', '头', '鲷', '邋', '遢', '骤',
];

/// Returns `true` when the face at `index` inside `bytes` maps every character
/// in [`SC_COVERAGE_PROBE`] to a non-`.notdef` glyph id.
#[must_use]
pub fn font_bytes_face_supports_sc(bytes: &[u8], index: u32) -> bool {
    let Some(font) = swash::FontRef::from_index(bytes, index as usize) else {
        return false;
    };
    let charmap = font.charmap();
    SC_COVERAGE_PROBE.iter().all(|&ch| charmap.map(ch) != 0)
}

/// Returns `true` when at least one face in `bytes` (TTF/OTF or TTC/OTC)
/// covers every character in [`SC_COVERAGE_PROBE`].
#[must_use]
pub fn font_bytes_supports_sc(bytes: &[u8]) -> bool {
    let count = ttf_parser::fonts_in_collection(bytes).unwrap_or(1).max(1);
    for index in 0..count {
        let Some(font) = swash::FontRef::from_index(bytes, index as usize) else {
            break;
        };
        let charmap = font.charmap();
        if SC_COVERAGE_PROBE.iter().all(|&ch| charmap.map(ch) != 0) {
            return true;
        }
    }
    false
}

/// Android 系统字体目录(与桌面「枚举已装字体」同能力,不是内置兜底)。
///
/// `fontdb` 上游没有 android 分支,`load_system_fonts()` 在该目标上是空
/// 操作;AOSP 与主流 ROM 的系统字体落在这两处(后者为 OEM 追加目录)。
#[cfg(target_os = "android")]
pub const ANDROID_FONT_DIRS: &[&str] = &["/system/fonts", "/product/fonts"];

/// Where a face came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceOrigin {
    /// Bytes supplied by the caller (self-contained game fonts).
    Embedded,
    /// Enumerated from the host system.
    System,
}

/// One entry of the deterministic family catalogue.
///
/// `name` is the primary family name (or PostScript name when the font
/// declares no family); `face` is the representative face: normal style,
/// weight 400, lowest face index, host-injected faces first. The list is
/// sorted by `name` and deduplicated. `FontSource::face_by_no` indexes this
/// table; the renderer's `FONT[NO]` uses the CP932-filtered `FONTINFO`
/// projection (same order minus names CP932 cannot encode).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyEntry {
    pub name: String,
    pub face: FaceId,
    pub origin: FaceOrigin,
}

/// Basic style of a face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceStyle {
    Normal,
    Italic,
    Oblique,
}

/// Public, source-local face identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FaceId(pub(crate) u32);

impl FaceId {
    #[cfg(test)]
    pub(crate) const fn synthetic_for_tests(id: u32) -> Self {
        Self(id)
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Description of one face.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaceInfo {
    pub id: FaceId,
    /// Every localized family name, in font order.
    pub families: Vec<String>,
    pub post_script_name: String,
    pub weight: u16,
    pub style: FaceStyle,
    /// Face index inside its font file (TTC index).
    pub index: u32,
    pub origin: FaceOrigin,
    /// Font file the face was enumerated from. `None` for caller-supplied
    /// bytes([`FontSource::from_bytes`]), where no path exists.
    pub source_path: Option<PathBuf>,
}

#[derive(Clone, Debug)]
struct FaceRecord {
    db_id: fontdb::ID,
    families: Vec<String>,
    family_key: String,
    post_script_name: String,
    weight: u16,
    style: FaceStyle,
    index: u32,
    origin: FaceOrigin,
    source_path: Option<PathBuf>,
}

/// Result of resolving bold/italic for a face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedFace {
    pub face: FaceId,
    /// No bold member existed; the rasterizer must synthesize weight.
    pub synthetic_bold: bool,
    /// No italic member existed; the rasterizer must shear.
    pub synthetic_italic: bool,
}

/// A source-local face table.
pub struct FontSource {
    db: fontdb::Database,
    faces: Vec<FaceRecord>,
    by_db: HashMap<fontdb::ID, FaceId>,
    origin: FaceOrigin,
    /// 一次构建的 family 目录:`family_names()`、`face_by_no()` 共用,
    /// 不再每次调用都全表扫描/排序。
    catalog: Vec<FamilyEntry>,
    /// `normalize(别名) → (代表 face, 打分)`(family / 本地化名 / PostScript 名)。
    /// 打分按 (normal, weight 400, 更早 face) 比较,与历史全表扫描一致。
    family_index: HashMap<String, (FaceId, (u8, u8, u32))>,
    /// 同上,只收宿主注入(`Embedded`)的 face;同名时优先于系统字体。
    embedded_family_index: HashMap<String, (FaceId, (u8, u8, u32))>,
    /// 引擎默认 family 实际命中的 name 与 face(启动期多次查询,缓存)。
    default_hit: Option<&'static str>,
    default_face_id: Option<FaceId>,
    /// 文件面字节缓存:`路径 → 字节`。fontdb(只开 `fs`、无 `memmap`)的
    /// `Source::File` 分支在每次 `with_face_data` 时 `std::fs::read` **整个
    /// 字体文件**(日文系统字体 TTC 可达 20MB+),导致每个字形缓存 miss、
    /// 甚至每次 ascent/advance 查询都是一次整文件读(实测单次 ~1.5ms,
    /// 一句话一帧 ~50ms 尖峰)。按需读入一次后常驻共享;只缓存实际用到的
    /// 文件,不做全库预热。
    data_cache: Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>,
    /// `FaceId → 字体自身是否声明 Bold`(OS/2 fsSelection / head macStyle)。
    ///
    /// 只在该 family 首次需要判定时读字体字节;不是 weight 阈值猜测。
    bold_cache: Mutex<HashMap<FaceId, bool>>,
    /// `FaceId → 是否覆盖全部 24 个简中探测码位 (SC_COVERAGE_PROBE)`。
    ///
    /// 每个 face 首次判定后缓存,避免重复解析 cmap。
    sc_coverage_cache: Mutex<HashMap<FaceId, bool>>,
}

impl std::fmt::Debug for FontSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontSource")
            .field("faces", &self.faces.len())
            .field("origin", &self.origin)
            .finish()
    }
}

/// 从字体字节中提取 family 名(供 `--font <path>` 强制该字体)。
///
/// 返回字体表里的全部 family 名(含本地化名),保持 face 顺序;空 = 没有
/// 可用 face。调用方通常取第一个作为 `force_font`。
#[must_use]
pub fn families_from_bytes(bytes: &[u8]) -> Vec<String> {
    let mut db = fontdb::Database::new();
    db.load_font_data(bytes.to_vec());
    let mut out = Vec::new();
    for info in db.faces() {
        for (name, _) in &info.families {
            if !out.iter().any(|seen: &String| seen == name) {
                out.push(name.clone());
            }
        }
    }
    out
}

impl FontSource {
    /// Build the immutable catalogue and name indexes once, after `faces` is
    /// complete.
    ///
    /// Scores match the historical `find_family` scan exactly: prefer normal
    /// style, then weight 400, then the earliest face. Keeping the score in
    /// the index means duplicate family names (localized aliases, host and
    /// system copies) resolve identically without rescanning.
    fn finish(mut self) -> Self {
        let mut best_by_name: HashMap<String, (FaceId, (u8, u8, u8, u32))> = HashMap::new();
        let mut family_index: HashMap<String, (FaceId, (u8, u8, u32))> = HashMap::new();
        let mut embedded_family_index: HashMap<String, (FaceId, (u8, u8, u32))> = HashMap::new();
        for (idx, f) in self.faces.iter().enumerate() {
            let id = FaceId(idx as u32);
            let score = (
                (f.style == FaceStyle::Normal) as u8,
                (f.weight == 400) as u8,
                u32::MAX - idx as u32,
            );
            // 目录代表 face:宿主注入的同名字体优先(用户显式换字体);
            // 其余判分与 `find_family` 相同。
            let catalog_score = (
                (f.origin == FaceOrigin::Embedded) as u8,
                score.0,
                score.1,
                score.2,
            );
            let primary = f
                .families
                .first()
                .cloned()
                .unwrap_or_else(|| f.post_script_name.clone());
            match best_by_name.get(&primary) {
                Some(&(_, seen)) if seen >= catalog_score => {}
                _ => {
                    best_by_name.insert(primary.clone(), (id, catalog_score));
                }
            }
            let mut aliases = Vec::with_capacity(f.families.len() + 2);
            aliases.push(f.family_key.as_str());
            for family in &f.families {
                aliases.push(family);
            }
            aliases.push(f.post_script_name.as_str());
            for alias in aliases {
                let key = normalize_name(alias);
                if key.is_empty() {
                    continue;
                }
                match family_index.get(&key) {
                    Some(&(_, seen)) if seen >= score => {}
                    _ => {
                        family_index.insert(key.clone(), (id, score));
                    }
                }
                if f.origin == FaceOrigin::Embedded {
                    match embedded_family_index.get(&key) {
                        Some(&(_, seen)) if seen >= score => {}
                        _ => {
                            embedded_family_index.insert(key, (id, score));
                        }
                    }
                }
            }
        }
        self.catalog = best_by_name
            .into_iter()
            .map(|(name, (face, _))| FamilyEntry {
                origin: self.faces[face.0 as usize].origin,
                name,
                face,
            })
            .collect();
        self.catalog.sort_by(|a, b| a.name.cmp(&b.name));
        self.default_hit = ENGINE_DEFAULT_FAMILIES
            .iter()
            .copied()
            .find(|name| family_index.contains_key(&normalize_name(name)));
        self.default_face_id = self.default_hit.and_then(|name| {
            family_index
                .get(&normalize_name(name))
                .map(|(face, _)| *face)
        });
        self.family_index = family_index;
        self.embedded_family_index = embedded_family_index;
        self
    }

    /// Load font bytes (TrueType/OpenType/TTC). A self-contained game font is
    /// preferred over system fonts by the caller.
    pub fn from_bytes(bytes: Vec<u8>, origin: FaceOrigin) -> Result<Self, Diag> {
        Self::from_bytes_list(&[bytes], origin)
    }

    /// Load multiple font byte buffers (TrueType/OpenType/TTC) into a single
    /// source without enumerating host system fonts.
    pub fn from_bytes_list(fonts: &[Vec<u8>], origin: FaceOrigin) -> Result<Self, Diag> {
        let mut db = fontdb::Database::new();
        for bytes in fonts {
            db.load_font_data(bytes.clone());
        }
        if db.is_empty() {
            return Err(Diag::fatal(code::font::BAD_FACE, Boundary::Data)
                .with_detail("font bytes contain no sfnt/TTC face"));
        }
        let ids: Vec<fontdb::ID> = db.faces().map(|f| f.id).collect();
        let mut faces = Vec::new();
        let mut by_db = HashMap::new();
        for id in ids {
            let Some(info) = db.face(id) else { continue };
            let families: Vec<String> = info.families.iter().map(|(n, _)| n.clone()).collect();
            let family_key = families
                .first()
                .map(|n| normalize_name(n))
                .unwrap_or_default();
            let record = FaceRecord {
                db_id: id,
                families,
                family_key,
                post_script_name: info.post_script_name.clone(),
                weight: info.weight.0,
                style: match info.style {
                    fontdb::Style::Normal => FaceStyle::Normal,
                    fontdb::Style::Italic => FaceStyle::Italic,
                    fontdb::Style::Oblique => FaceStyle::Oblique,
                },
                index: info.index,
                origin,
                source_path: source_path_of(&info.source),
            };
            by_db.insert(id, FaceId(faces.len() as u32));
            faces.push(record);
        }
        if faces.is_empty() {
            return Err(Diag::fatal(code::font::BAD_FACE, Boundary::Data)
                .with_detail("fontdb exposed no usable face"));
        }
        Ok(Self {
            db,
            faces,
            by_db,
            origin,
            catalog: Vec::new(),
            family_index: HashMap::new(),
            embedded_family_index: HashMap::new(),
            default_hit: None,
            default_face_id: None,
            data_cache: Mutex::new(HashMap::new()),
            bold_cache: Mutex::new(HashMap::new()),
            sc_coverage_cache: Mutex::new(HashMap::new()),
        }
        .finish())
    }

    /// Load one font file from disk (desktop/Android only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, Diag> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| {
            Diag::fatal(code::font::IO, Boundary::Platform)
                .with_detail(format!("cannot read font {}: {e}", path.display()))
        })?;
        Self::from_bytes(bytes, FaceOrigin::Embedded)
    }

    /// 系统字体 + 宿主附加字节(跨平台字体注入口)。
    ///
    /// 字体能力是**宿主能力**:桌面枚举系统字体;Android 除系统目录外还可
    /// 从 APK assets 补字体;无系统字体的目标(浏览器)只靠宿主供字节。
    /// 这是「同一入口、能力等价」的实现点,不是内置兜底 —— 空输入在
    /// 无系统字体的目标上仍显式失败。
    ///
    /// - 有系统枚举的目标(桌面/Android):系统字体 ∪ `extra`;`extra` 用于
    ///   补齐游戏指定的 family。
    /// - wasm:仅 `extra`(浏览器无系统字体)。
    pub fn load_with_extra_bytes(extra: &[Vec<u8>]) -> Result<Self, Diag> {
        let mut db = fontdb::Database::new();
        #[cfg(not(target_arch = "wasm32"))]
        {
            db.load_system_fonts();
            #[cfg(target_os = "android")]
            for dir in ANDROID_FONT_DIRS {
                if std::path::Path::new(dir).is_dir() {
                    db.load_fonts_dir(dir);
                }
            }
        }
        for bytes in extra {
            db.load_font_data(bytes.clone());
        }
        if db.is_empty() {
            return Err(Self::empty_source_error());
        }
        let mut faces = Vec::new();
        let mut by_db = HashMap::new();
        for info in db.faces() {
            let families: Vec<String> = info.families.iter().map(|(n, _)| n.clone()).collect();
            let family_key = families
                .first()
                .map(|n| normalize_name(n))
                .unwrap_or_default();
            by_db.insert(info.id, FaceId(faces.len() as u32));
            faces.push(FaceRecord {
                db_id: info.id,
                families,
                family_key,
                post_script_name: info.post_script_name.clone(),
                weight: info.weight.0,
                style: match info.style {
                    fontdb::Style::Normal => FaceStyle::Normal,
                    fontdb::Style::Italic => FaceStyle::Italic,
                    fontdb::Style::Oblique => FaceStyle::Oblique,
                },
                index: info.index,
                // 逐 face 标来源:系统枚举出来的有文件路径,宿主注入的是字节。
                #[cfg(not(target_arch = "wasm32"))]
                origin: if matches!(info.source, fontdb::Source::File(_)) {
                    FaceOrigin::System
                } else {
                    FaceOrigin::Embedded
                },
                #[cfg(target_arch = "wasm32")]
                origin: FaceOrigin::Embedded,
                source_path: source_path_of(&info.source),
            });
        }
        if faces.is_empty() {
            return Err(Diag::fatal(code::font::BAD_FACE, Boundary::Data)
                .with_detail("fontdb exposed no usable face"));
        }
        Ok(Self {
            db,
            faces,
            by_db,
            origin: FaceOrigin::System,
            catalog: Vec::new(),
            family_index: HashMap::new(),
            embedded_family_index: HashMap::new(),
            default_hit: None,
            default_face_id: None,
            data_cache: Mutex::new(HashMap::new()),
            bold_cache: Mutex::new(HashMap::new()),
            sc_coverage_cache: Mutex::new(HashMap::new()),
        }
        .finish())
    }

    #[cfg(target_arch = "wasm32")]
    fn empty_source_error() -> Diag {
        Diag::fatal(code::font::SYSTEM_UNAVAILABLE, Boundary::Platform)
            .with_detail("no host-supplied font bytes on wasm32")
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn empty_source_error() -> Diag {
        Diag::fatal(code::font::MISSING, Boundary::Platform)
            .with_detail("system font enumeration returned zero faces")
    }

    /// Enumerate system fonts. Explicitly unavailable on wasm; never silently
    /// falls back to a bundled face.
    ///
    /// **Android**: `fontdb::Database::load_system_fonts()` is a no-op there
    /// (upstream has no android branch), which would yield zero faces and a
    /// blank screen. Scan the system font directories instead — same
    /// capability as desktop, still "fonts the system actually ships", never
    /// a bundled fallback.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_system_fonts() -> Result<Self, Diag> {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        #[cfg(target_os = "android")]
        for dir in ANDROID_FONT_DIRS {
            if std::path::Path::new(dir).is_dir() {
                db.load_fonts_dir(dir);
            }
        }
        if db.is_empty() {
            return Err(Diag::fatal(code::font::MISSING, Boundary::Platform)
                .with_detail("system font enumeration returned zero faces"));
        }
        let mut faces = Vec::new();
        let mut by_db = HashMap::new();
        for info in db.faces() {
            let families: Vec<String> = info.families.iter().map(|(n, _)| n.clone()).collect();
            let family_key = families
                .first()
                .map(|n| normalize_name(n))
                .unwrap_or_default();
            by_db.insert(info.id, FaceId(faces.len() as u32));
            faces.push(FaceRecord {
                db_id: info.id,
                families,
                family_key,
                post_script_name: info.post_script_name.clone(),
                weight: info.weight.0,
                style: match info.style {
                    fontdb::Style::Normal => FaceStyle::Normal,
                    fontdb::Style::Italic => FaceStyle::Italic,
                    fontdb::Style::Oblique => FaceStyle::Oblique,
                },
                index: info.index,
                origin: FaceOrigin::System,
                source_path: source_path_of(&info.source),
            });
        }
        Ok(Self {
            db,
            faces,
            by_db,
            origin: FaceOrigin::System,
            catalog: Vec::new(),
            family_index: HashMap::new(),
            embedded_family_index: HashMap::new(),
            default_hit: None,
            default_face_id: None,
            data_cache: Mutex::new(HashMap::new()),
            bold_cache: Mutex::new(HashMap::new()),
            sc_coverage_cache: Mutex::new(HashMap::new()),
        }
        .finish())
    }

    #[cfg(target_arch = "wasm32")]
    pub fn load_system_fonts() -> Result<Self, Diag> {
        Err(
            Diag::fatal(code::font::SYSTEM_UNAVAILABLE, Boundary::Platform)
                .with_detail("system font enumeration is unavailable on wasm32; supply font bytes"),
        )
    }

    /// Origin of all faces in this source.
    #[must_use]
    pub fn origin(&self) -> FaceOrigin {
        self.origin
    }

    /// Number of faces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.faces.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }

    /// Description of one face.
    pub fn face_info(&self, face: FaceId) -> Result<FaceInfo, Diag> {
        let r = self.record(face)?;
        Ok(FaceInfo {
            id: face,
            families: r.families.clone(),
            post_script_name: r.post_script_name.clone(),
            weight: r.weight,
            style: r.style,
            index: r.index,
            origin: r.origin,
            source_path: r.source_path.clone(),
        })
    }

    /// One-line description of a face for diagnostics: family, PostScript
    /// name, weight/style, TTC index and the font file behind it.
    ///
    /// Kept as a `String` (not a log call) so the font crate stays free of
    /// the `log` facade; callers decide level and sink.
    #[must_use]
    pub fn describe_face(&self, face: FaceId) -> String {
        let Ok(info) = self.face_info(face) else {
            return format!("<unknown face {}>", face.index());
        };
        let families = info.families.join(" / ");
        let file = match &info.source_path {
            Some(path) => path.display().to_string(),
            None => "<caller-supplied bytes>".to_string(),
        };
        format!(
            "family=\"{families}\" postscript=\"{}\" weight={} style={:?} ttc_index={} origin={:?} file=\"{file}\"",
            info.post_script_name, info.weight, info.style, info.index, info.origin
        )
    }

    /// Engine default family that [`FontSource::default_face`] actually picks.
    ///
    /// `None` when no candidate is installed, or when the first installed
    /// candidate is not the one `find_family` resolved (cannot happen with
    /// the current scoring, but this stays honest instead of guessing).
    #[must_use]
    pub fn default_family_hit(&self) -> Option<&'static str> {
        self.default_hit
    }

    /// 每个字符宽是否恰好等于字号(`SX`)。
    ///
    /// 脚本自己算居中(`es_Select.yst:546`/`es_Text.yst:2687`「中央揃え」):
    /// `X = 框宽/2 - 字符数 * SX/2`,**假定每个字符宽恰好 `SX`**。
    /// 全角等宽字体(`MS Gothic`:任何字符都是 `SX`)满足该假定,居中精确;
    /// 比例字体(`MS UI Gothic`:ッ=12.1、フ=14.2、ｔ=7.1 @SX=21)不满足,
    /// 文本整体偏移 —— 脚本硬编码假设与字体度量冲突,不是渲染缺陷。
    ///
    /// 用 `--font` 换字体前查这个,就知道换上去会不会歪。
    #[must_use]
    pub fn fullwidth_is_monospace(&self, face: FaceId) -> bool {
        // 覆盖假名/汉字/全角数字/全角字母/全角符号(脚本实际会画的类别)。
        const SAMPLE: [char; 8] = ['あ', 'ア', '機', '４', 'Ｅ', '－', 'ｍ', 'ッ'];
        let mut first: Option<f32> = None;
        for ch in SAMPLE {
            let Ok(Some(gid)) = self.glyph_index(face, ch) else {
                return false;
            };
            let Ok(px) = self.advance_px(face, gid, 100, 100) else {
                return false;
            };
            match first {
                None => first = Some(px),
                // 100 号下容许 0.5px 的取整噪声。
                Some(v) if (v - px).abs() > 0.5 => return false,
                _ => {}
            }
        }
        first.is_some()
    }

    /// Deterministic family catalogue: primary family name, sorted,
    /// deduplicated, each with its representative face.
    /// This is **not** the Windows `EnumFontFamiliesExA` order; `NO` indices
    /// documented as a divergence.
    #[must_use]
    pub fn catalog(&self) -> &[FamilyEntry] {
        &self.catalog
    }

    /// Deterministic family list: primary family name, sorted, deduplicated.
    /// This is **not** the Windows `EnumFontFamiliesExA` order; `NO` indices
    /// documented as a divergence.
    #[must_use]
    pub fn family_names(&self) -> Vec<String> {
        self.catalog.iter().map(|e| e.name.clone()).collect()
    }

    /// Resolve a family by name, localized name or PostScript name.
    /// Fullwidth ASCII, spaces and hyphens are folded, so "ＭＳ ゴシック"
    /// matches "MS Gothic".
    #[must_use]
    pub fn find_family(&self, name: &str) -> Option<FaceId> {
        let want = normalize_name(name);
        self.family_index.get(&want).map(|(face, _)| *face)
    }

    /// Same as [`Self::find_family`], but prefers faces from the requested
    /// origin when the same family name exists in both system and injected
    /// bytes (host default font must win over a system font of the same name).
    #[must_use]
    pub fn find_family_prefer(&self, name: &str, prefer: FaceOrigin) -> Option<FaceId> {
        let want = normalize_name(name);
        match prefer {
            FaceOrigin::Embedded => self
                .embedded_family_index
                .get(&want)
                .or_else(|| self.family_index.get(&want))
                .map(|(face, _)| *face),
            FaceOrigin::System => self.family_index.get(&want).map(|(face, _)| *face),
        }
    }

    /// Whether `name` resolves to one of the engine's built-in default
    /// families (`ＭＳ ゴシック` and its localized aliases such as
    /// `MS Gothic`).
    ///
    /// Identity is the font family, not the spelling: fontdb reports the
    /// primary family as `MS Gothic` while scripts use the Japanese alias
    /// `ＭＳ ゴシック`, and both must be recognized as the engine default.
    #[must_use]
    pub fn is_engine_default_family(&self, name: &str) -> bool {
        let Some(face) = self.find_family(name) else {
            return false;
        };
        let key = &self.faces[face.0 as usize].family_key;
        ENGINE_DEFAULT_FAMILIES
            .iter()
            .filter_map(|candidate| self.find_family(candidate))
            .any(|engine| &self.faces[engine.0 as usize].family_key == key)
    }

    /// Engine default: try [`ENGINE_DEFAULT_FAMILIES`] in order. No silent
    /// fallback to a generic family.
    pub fn default_face(&self) -> Result<FaceId, Diag> {
        self.default_face_id
            .ok_or_else(|| {
                Diag::fatal(code::font::MISSING, Boundary::Platform).with_detail(format!(
                    "none of the engine default families is installed: {}",
                    ENGINE_DEFAULT_FAMILIES.join(", ")
                ))
            })
    }

    /// Family lookup by catalogue index (deterministic family order).
    ///
    /// The representative face is normal weight 400. `FONTINFO[NAME NO=n]`
    /// projects this catalogue through CP932 (unencodable names dropped), so
    /// `FONT[NO]` resolution in the render core uses that filtered order, not
    /// this raw index, to stay aligned with the injected list. Divergence: the
    /// engine's `NO` indexes the GDI enumeration order, which is not
    /// portable. Callers that need parity should use `NAME`.
    #[must_use]
    pub fn face_by_no(&self, no: usize) -> Option<FaceId> {
        self.catalog.get(no).map(|e| e.face)
    }

    /// 字体自身是否声明 Bold(`OS/2 fsSelection` 或 `head.macStyle`)。
    ///
    /// 不按 `usWeightClass` 猜:600 是 SemiBold,GDI 的 `FW_BOLD` 是 700,
    /// 用阈值会把“半粗”误当粗体。真实依据是字体文件里的 Bold 标志。
    fn face_declared_bold(&self, face: FaceId) -> bool {
        if let Some(&hit) = self
            .bold_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&face)
        {
            return hit;
        }
        let declared = self
            .with_face_data(face, |bytes, index| {
                ttf_parser::Face::parse(bytes, index)
                    .map(|f| f.is_bold())
                    .unwrap_or(false)
            })
            .unwrap_or(false);
        self.bold_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(face, declared);
        declared
    }

    /// 该 face 所属 family 里是否存在**字体自己声明的粗体面**。
    ///
    /// 用途:决定 `FONT[BOLD=1]` 能否按真粗体绘制;没有声明就保持原 face,
    /// 不做合成加粗(用户明确要求与官方字体一致,不自行加粗)。
    #[must_use]
    pub fn family_has_bold(&self, face: FaceId) -> bool {
        let Ok(base) = self.record(face) else {
            return false;
        };
        self.faces.iter().any(|f| {
            f.family_key == base.family_key
                && (f.weight >= 550
                    || self
                        .by_db
                        .get(&f.db_id)
                        .is_some_and(|&fid| self.face_declared_bold(fid)))
        })
    }

    /// Resolve bold/italic to an actual face, reporting synthetic fallbacks.
    pub fn resolve_style(
        &self,
        face: FaceId,
        bold: bool,
        italic: Italic,
    ) -> Result<ResolvedFace, Diag> {
        let base = self.record(face)?;
        let want_italic = matches!(italic, Italic::Face);
        let want_style = if want_italic {
            fontdb::Style::Italic
        } else {
            fontdb::Style::Normal
        };
        let want_weight = if bold { 700 } else { 400 };
        let mut chosen: Option<&FaceRecord> = None;
        'outer: for family in &base.families {
            let query = fontdb::Query {
                families: &[fontdb::Family::Name(family)],
                weight: fontdb::Weight(want_weight),
                stretch: fontdb::Stretch::Normal,
                style: want_style,
            };
            if let Some(id) = self.db.query(&query) {
                if let Some(&fid) = self.by_db.get(&id) {
                    let rec = &self.faces[fid.0 as usize];
                    if rec.family_key == base.family_key {
                        chosen = Some(rec);
                        break 'outer;
                    }
                }
            }
        }
        let rec = chosen.unwrap_or(base);
        // GDI/Wine 的 faux bold 判定:请求 >550、face 未声明 BOLD、且
        // face 自身 weight <550。face weight ≥550 视为已有粗体(不再合成)。
        let face_declared = self
            .by_db
            .get(&rec.db_id)
            .is_some_and(|&fid| self.face_declared_bold(fid));
        let synthetic_bold = bold && rec.weight < 550 && !face_declared;
        let synthetic_italic = match italic {
            Italic::None => false,
            Italic::Synthetic { .. } => true,
            Italic::Face => rec.style == FaceStyle::Normal,
        };
        let index = self
            .faces
            .iter()
            .position(|f| f.db_id == rec.db_id)
            .ok_or_else(|| {
                Diag::fatal(code::font::BAD_FACE, Boundary::Data)
                    .with_detail("resolved face is missing from the source table")
            })?;
        Ok(ResolvedFace {
            face: FaceId(index as u32),
            synthetic_bold,
            synthetic_italic,
        })
    }

    /// Run `f` with the raw bytes and TTC face index of `face`.
    ///
    /// 文件面走 [`Self::data_cache`]:fontdb 的 `Source::File` 分支每次调用
    /// 都从磁盘整读字体文件,这里改为每路径一次。`from_bytes` 面没有路径,
    /// fontdb 的 `Source::Binary` 分支本来就是零拷贝,原样委托。
    pub fn with_face_data<T>(
        &self,
        face: FaceId,
        f: impl FnOnce(&[u8], u32) -> T,
    ) -> Result<T, Diag> {
        let r = self.record(face)?;
        if let Some(path) = &r.source_path {
            let cached = self
                .data_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(path)
                .cloned();
            let bytes = match cached {
                Some(bytes) => bytes,
                None => {
                    let bytes = Arc::new(std::fs::read(path).map_err(|e| {
                        Diag::fatal(code::font::IO, Boundary::Platform).with_detail(format!(
                            "cannot read font {}: {e}",
                            path.display()
                        ))
                    })?);
                    self.data_cache
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(path.clone(), Arc::clone(&bytes));
                    bytes
                }
            };
            return Ok(f(&bytes, r.index));
        }
        self.db.with_face_data(r.db_id, f).ok_or_else(|| {
            Diag::fatal(code::font::BAD_FACE, Boundary::Data)
                .with_detail("fontdb could not expose face bytes")
        })
    }

    /// Glyph id for `ch`, or `None` when the face has no glyph.
    pub fn glyph_index(&self, face: FaceId, ch: char) -> Result<Option<u16>, Diag> {
        self.with_face_data(face, |bytes, index| {
            let font = swash::FontRef::from_index(bytes, index as usize)?;
            let gid = font.charmap().map(ch);
            if gid == 0 && ch != '\0' {
                None
            } else {
                Some(gid)
            }
        })
    }

    /// Whether `face` has a glyph for `ch`, **without** retaining the font
    /// bytes in [`Self::data_cache`].
    ///
    /// 逐字形缺字回退要扫描几十上百个候选 face;若都走 `with_face_data`,
    /// 命中前读过的每个字体文件都会永久留在内存里(Android 的 Noto CJK
    /// 单个就 ~20MB)。探测路径只读当前文件、解析 charmap、立即丢弃;
    /// 真正命中的 face 到栅格化时才走 `with_face_data` 缓存。
    ///
    /// 读取/解析失败按「没有该字形」处理(与可选回退的语义一致,不把
    /// 候选字体的坏文件升级成主路径错误)。
    #[must_use]
    pub fn face_has_char(&self, face: FaceId, ch: char) -> bool {
        let Ok(record) = self.record(face) else {
            return false;
        };
        if let Some(path) = &record.source_path {
            let Ok(bytes) = std::fs::read(path) else {
                return false;
            };
            let Some(font) = swash::FontRef::from_index(&bytes, record.index as usize) else {
                return false;
            };
            let gid = font.charmap().map(ch);
            return gid != 0 || ch == '\0';
        }
        matches!(self.glyph_index(face, ch), Ok(Some(gid)) if gid != 0)
    }

    /// Whether `face` covers every character in [`SC_COVERAGE_PROBE`].
    ///
    /// Cached per [`FaceId`] so each face's charmap is probed at most once.
    /// For file-backed faces not yet in `data_cache`, reads the font file
    /// transiently (matching [`Self::face_has_char`]) so rejected faces do not
    /// stay resident in memory.
    #[must_use]
    pub fn face_supports_sc(&self, face: FaceId) -> bool {
        if let Some(&hit) = self
            .sc_coverage_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&face)
        {
            return hit;
        }
        let supported = self.probe_face_supports_sc(face);
        self.sc_coverage_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(face, supported);
        supported
    }

    fn probe_face_supports_sc(&self, face: FaceId) -> bool {
        let Ok(record) = self.record(face) else {
            return false;
        };
        if let Some(path) = &record.source_path {
            if let Some(cached) = self
                .data_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(path)
                .cloned()
            {
                return font_bytes_face_supports_sc(&cached, record.index);
            }
            let Ok(bytes) = std::fs::read(path) else {
                return false;
            };
            return font_bytes_face_supports_sc(&bytes, record.index);
        }
        self.db
            .with_face_data(record.db_id, font_bytes_face_supports_sc)
            .unwrap_or(false)
    }

    /// Horizontal advance in pixels for an explicit glyph id.
    pub fn advance_px(&self, face: FaceId, gid: u16, sx: u16, sy: u16) -> Result<f32, Diag> {
        if sy == 0 {
            return Ok(0.0);
        }
        self.with_face_data(face, |bytes, index| {
            let Some(font) = swash::FontRef::from_index(bytes, index as usize) else {
                return 0.0;
            };
            let scale = f32::from(sy);
            let x_scale = f32::from(sx) / scale;
            font.glyph_metrics(&[]).scale(scale).advance_width(gid) * x_scale
        })
    }

    /// Font design units per em (0 when the face is unusable).
    pub fn units_per_em(&self, face: FaceId) -> Result<u16, Diag> {
        self.with_face_data(face, |bytes, index| {
            swash::FontRef::from_index(bytes, index as usize)
                .map(|f| f.metrics(&[]).units_per_em)
                .unwrap_or(0)
        })
    }

    /// Baseline distance from the cell top at size `sy` (pixels, y-down).
    ///
    /// GDI `TextOutA` draws into a bitmap whose top row is the font cell top
    /// (`lfHeight` = cell height), while `Rasterizer::rasterize` scales glyph
    /// outlines by `units_per_em -> sy`. Prefer `OS/2` typographic metrics
    /// (`sTypoAscender` / `sTypoDescender`) over raw `hhea` / `usWinAscent` so
    /// fonts with inflated diacritic headroom (e.g. Noto Sans CJK's
    /// `hhea.ascent = 1160` vs `sTypoAscender = 880` at `upem = 1000`) keep
    /// their baseline inside the `sy` cell rather than shifting text downward
    /// and clipping single-line nameplates; see `docs/font-contract.md` §8.
    pub fn ascent_px(&self, face: FaceId, sy: u16) -> Result<f32, Diag> {
        if sy == 0 {
            return Ok(0.0);
        }
        self.with_face_data(face, |bytes, index| em_cell_ascent_px(bytes, index, sy))
    }

    /// Legacy TrueType `kern` table, format 0, horizontal pairs.
    /// Returns the kerning value in font units.
    pub fn kerning_units(&self, face: FaceId, left: u16, right: u16) -> Result<i16, Diag> {
        self.with_face_data(face, |bytes, index| {
            let Some(font) = swash::FontRef::from_index(bytes, index as usize) else {
                return 0;
            };
            let Some(table) = font.table(swash::tag_from_bytes(b"kern")) else {
                return 0;
            };
            parse_kern_format0(table, left, right).unwrap_or(0)
        })
    }

    fn record(&self, face: FaceId) -> Result<&FaceRecord, Diag> {
        self.faces.get(face.0 as usize).ok_or_else(|| {
            Diag::fatal(code::font::MISSING, Boundary::Data)
                .with_detail(format!("face index {} is not in this source", face.0))
        })
    }
}

/// Scale an ascender/descender pair into a `sy`-pixel em cell.
///
/// When `asc + desc <= upem`, the glyph design cell fits inside `sy` pixels so
/// `asc / upem * sy` places the baseline identically to `MS Gothic` (`220/256`).
/// When `asc + desc > upem`, normalize by `asc + desc` so `ascent + descent == sy`
/// (matching GDI cell-height framing) instead of placing the baseline below `sy`.
fn scale_cell_ascent(asc: i16, desc: i16, upem: u16, sy: u16) -> Option<f32> {
    if asc <= 0 || upem == 0 {
        return None;
    }
    let asc_f = f32::from(asc);
    let desc_f = f32::from(desc.min(0)).abs();
    let denom = (asc_f + desc_f).max(f32::from(upem));
    Some(f32::from(sy) * (asc_f / denom))
}

fn em_cell_ascent_px(bytes: &[u8], index: u32, sy: u16) -> f32 {
    if let Ok(face) = ttf_parser::Face::parse(bytes, index) {
        let upem = face.units_per_em();
        if let (Some(typo_asc), Some(typo_desc)) =
            (face.typographic_ascender(), face.typographic_descender())
        {
            if let Some(px) = scale_cell_ascent(typo_asc, typo_desc, upem, sy) {
                return px;
            }
        }
        if let Some(px) = scale_cell_ascent(face.ascender(), face.descender(), upem, sy) {
            return px;
        }
    }
    swash::FontRef::from_index(bytes, index as usize)
        .map(|f| f.metrics(&[]).scale(f32::from(sy)).ascent)
        .unwrap_or(0.0)
}

/// Parse the first matching pair in a format-0 `kern` subtable.
fn parse_kern_format0(table: &[u8], left: u16, right: u16) -> Option<i16> {
    let u16_at = |at: usize| -> Option<u16> {
        table
            .get(at..at + 2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
    };
    let n_tables = u16_at(2)?;
    let mut at = 4usize;
    for _ in 0..n_tables {
        let length = u16_at(at + 2)? as usize;
        let coverage = u16_at(at + 4)?;
        let format = (coverage >> 8) as u8;
        if format == 0 && length >= 14 {
            let n_pairs = u16_at(at + 6)? as usize;
            let mut p = at + 14;
            for _ in 0..n_pairs {
                let l = u16_at(p)?;
                let r = u16_at(p + 2)?;
                let v = u16_at(p + 4)? as i16;
                if l == left && r == right {
                    return Some(v);
                }
                p += 6;
            }
        }
        at = at.checked_add(length)?;
        if at > table.len() {
            return None;
        }
    }
    None
}

/// Fold fullwidth ASCII, case, spaces and hyphens for name matching.
#[must_use]
pub fn normalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        let c = match ch {
            '\u{ff01}'..='\u{ff5e}' => char::from_u32(ch as u32 - 0xfee0).unwrap_or(ch),
            _ => ch,
        };
        if c.is_whitespace() || c == '-' || c == '_' {
            continue;
        }
        for l in c.to_lowercase() {
            out.push(l);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_font_name_folds_fullwidth_ascii() {
        // The engine fallback string matches fontdb's Japanese family name for
        // MS Gothic; ASCII "MS Gothic" is a separate localized alias.
        assert_eq!(
            normalize_name("ＭＳ ゴシック"),
            normalize_name("ＭＳ　ゴシック")
        );
        assert_eq!(normalize_name("ＭＳ Ｐゴシック"), "mspゴシック");
        assert_ne!(normalize_name("ＭＳ 明朝"), normalize_name("ＭＳ ゴシック"));
    }


    #[test]
    fn kern_format0_parser_reads_a_pair() {
        // header(version=0, nTables=1) + subtable(format 0, 1 pair)
        let mut t = Vec::new();
        t.extend_from_slice(&0u16.to_be_bytes()); // version
        t.extend_from_slice(&1u16.to_be_bytes()); // nTables
        t.extend_from_slice(&0u16.to_be_bytes()); // subtable version
        t.extend_from_slice(&20u16.to_be_bytes()); // length
        t.extend_from_slice(&0x0001u16.to_be_bytes()); // coverage: format 0, horizontal
        t.extend_from_slice(&1u16.to_be_bytes()); // nPairs
        t.extend_from_slice(&0u16.to_be_bytes()); // searchRange
        t.extend_from_slice(&0u16.to_be_bytes()); // entrySelector
        t.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
        t.extend_from_slice(&1u16.to_be_bytes()); // left
        t.extend_from_slice(&2u16.to_be_bytes()); // right
        t.extend_from_slice(&(-50i16).to_be_bytes()); // value
        assert_eq!(parse_kern_format0(&t, 1, 2), Some(-50));
        assert_eq!(parse_kern_format0(&t, 1, 3), None);
    }

    #[test]
    fn bad_font_bytes_are_a_diag_not_a_panic() {
        let err = FontSource::from_bytes(vec![0u8; 32], FaceOrigin::Embedded).unwrap_err();
        assert_eq!(err.code, code::font::BAD_FACE);
    }

    #[test]
    fn scale_cell_ascent_preserves_em_cells_and_normalizes_inflated_spans() {
        // MS Gothic: upem=256, asc=220, desc=-36 (span == upem) -> 220/256 * sy.
        let ms = scale_cell_ascent(220, -36, 256, 32).unwrap();
        assert!((ms - 27.5).abs() < 1e-4, "ms={ms}");

        // Noto Sans CJK OS/2 typo: upem=1000, asc=880, desc=-120 -> 0.88 * sy.
        let noto_typo = scale_cell_ascent(880, -120, 1000, 40).unwrap();
        assert!((noto_typo - 35.2).abs() < 1e-4, "noto_typo={noto_typo}");

        // Inflated hhea fallback without OS/2: upem=1000, asc=1160, desc=-288
        // must normalize to 1160/(1160+288) * sy < sy, never > sy.
        let inflated = scale_cell_ascent(1160, -288, 1000, 40).unwrap();
        assert!(inflated > 0.0 && inflated < 40.0, "inflated={inflated}");
        assert!(
            (inflated - 40.0 * (1160.0 / 1448.0)).abs() < 1e-4,
            "inflated={inflated}"
        );

        // Non-positive ascender or zero upem is rejected so caller falls back.
        assert_eq!(scale_cell_ascent(0, -100, 1000, 40), None);
        assert_eq!(scale_cell_ascent(-10, -100, 1000, 40), None);
        assert_eq!(scale_cell_ascent(880, -120, 0, 40), None);
    }

    fn minimal_sfnt(
        upem: u16,
        hhea_asc: i16,
        hhea_desc: i16,
        os2_typo: Option<(i16, i16)>,
    ) -> Vec<u8> {
        let mut head = vec![0u8; 54];
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&upem.to_be_bytes());

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&hhea_asc.to_be_bytes());
        hhea[6..8].copy_from_slice(&hhea_desc.to_be_bytes());

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&1u16.to_be_bytes());

        let mut tables: Vec<([u8; 4], Vec<u8>)> = vec![
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"maxp", maxp),
        ];
        if let Some((typo_asc, typo_desc)) = os2_typo {
            let mut os2 = vec![0u8; 78];
            // version 0, fsSelection = REGULAR (USE_TYPO_METRICS clear)
            os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes());
            os2[68..70].copy_from_slice(&typo_asc.to_be_bytes());
            os2[70..72].copy_from_slice(&typo_desc.to_be_bytes());
            tables.push((*b"OS/2", os2));
        }
        tables.sort_by_key(|(tag, _)| *tag);

        let n = tables.len() as u16;
        let mut out = Vec::new();
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        out.extend_from_slice(&n.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());

        let mut offset = 12usize + tables.len() * 16;
        for (tag, data) in &tables {
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in &tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn em_cell_ascent_prefers_os2_typo_even_when_use_typo_bit_is_clear() {
        // Noto Sans CJK style metrics: hhea=1160/-288 (1.448 em), OS/2 typo=880/-120 (1.0 em),
        // USE_TYPO_METRICS bit clear. Must return 0.88 * sy rather than 1.16 * sy.
        let sfnt = minimal_sfnt(1000, 1160, -288, Some((880, -120)));
        let asc = em_cell_ascent_px(&sfnt, 0, 40);
        assert!((asc - 35.2).abs() < 1e-4, "expected 35.2, got {asc}");

        // Without OS/2 table, inflated hhea=1160/-288 must normalize into the sy cell.
        let sfnt_no_os2 = minimal_sfnt(1000, 1160, -288, None);
        let asc_hhea = em_cell_ascent_px(&sfnt_no_os2, 0, 40);
        assert!(
            (asc_hhea - 40.0 * (1160.0 / 1448.0)).abs() < 1e-4,
            "expected {}, got {asc_hhea}",
            40.0 * (1160.0 / 1448.0)
        );
    }

    #[test]
    fn face_supports_sc_caches_per_face_and_handles_out_of_range_face() {
        let fam = "CacheTest";
        let utf16: Vec<u8> = fam.encode_utf16().flat_map(u16::to_be_bytes).collect();
        let mut os2 = vec![0u8; 96];
        os2[0..2].copy_from_slice(&4u16.to_be_bytes());
        os2[4..6].copy_from_slice(&400u16.to_be_bytes());
        os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes());
        let name = {
            let recs: Vec<(u16, u16, u16, u16, Vec<u8>)> = vec![
                (1, 0, 0, 1, fam.as_bytes().to_vec()),
                (1, 0, 0, 6, fam.as_bytes().to_vec()),
                (3, 1, 0x0409, 1, utf16.clone()),
                (3, 1, 0x0409, 6, utf16),
            ];
            let count = recs.len() as u16;
            let mut n = Vec::new();
            n.extend_from_slice(&0u16.to_be_bytes());
            n.extend_from_slice(&count.to_be_bytes());
            n.extend_from_slice(&(6u16 + count * 12).to_be_bytes());
            let mut storage = Vec::new();
            for (p, e, l, id, b) in recs {
                let off = storage.len() as u16;
                storage.extend_from_slice(&b);
                n.extend_from_slice(&p.to_be_bytes());
                n.extend_from_slice(&e.to_be_bytes());
                n.extend_from_slice(&l.to_be_bytes());
                n.extend_from_slice(&id.to_be_bytes());
                n.extend_from_slice(&(b.len() as u16).to_be_bytes());
                n.extend_from_slice(&off.to_be_bytes());
            }
            n.extend_from_slice(&storage);
            n
        };
        let mut tables = vec![
            (*b"OS/2", os2),
            (*b"head", {
                let mut h = vec![0u8; 54];
                h[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
                h[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
                h[18..20].copy_from_slice(&1000u16.to_be_bytes());
                h
            }),
            (*b"hhea", {
                let mut h = vec![0u8; 36];
                h[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
                h[4..6].copy_from_slice(&880i16.to_be_bytes());
                h[6..8].copy_from_slice(&(-120i16).to_be_bytes());
                h[34..36].copy_from_slice(&1u16.to_be_bytes());
                h
            }),
            (*b"maxp", {
                let mut m = vec![0u8; 6];
                m[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
                m[4..6].copy_from_slice(&1u16.to_be_bytes());
                m
            }),
            (*b"hmtx", vec![0u8; 4]),
            (*b"name", name),
            (*b"post", {
                let mut p = vec![0u8; 32];
                p[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
                p
            }),
        ];
        tables.sort_by_key(|(tag, _)| *tag);
        let n = tables.len() as u16;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        bytes.extend_from_slice(&n.to_be_bytes());
        bytes.extend_from_slice(&[0u8; 6]);
        let mut off = 12usize + tables.len() * 16;
        for (tag, data) in &tables {
            bytes.extend_from_slice(tag);
            bytes.extend_from_slice(&0u32.to_be_bytes());
            bytes.extend_from_slice(&(off as u32).to_be_bytes());
            bytes.extend_from_slice(&(data.len() as u32).to_be_bytes());
            off += (data.len() + 3) & !3;
        }
        for (_, data) in &tables {
            bytes.extend_from_slice(data);
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
        }
        let source = FontSource::from_bytes(bytes, FaceOrigin::Embedded).expect("minimal sfnt");
        let face = source.find_family("CacheTest").expect("face");
        assert!(source.sc_coverage_cache.lock().unwrap().is_empty());
        assert!(!source.face_supports_sc(face));
        assert_eq!(source.sc_coverage_cache.lock().unwrap().get(&face), Some(&false));
        assert!(!source.face_supports_sc(face));
        // Out-of-range face returns false without panicking.
        assert!(!source.face_supports_sc(FaceId::synthetic_for_tests(999)));
    }
}
