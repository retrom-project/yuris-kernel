//! 确定性软件合成器。
//!
//! 严格按 [`CompositorFrame::passes`] 顺序执行;任何未取证/未实现的语义都
//! 跳过并写入 [`RenderReport`],不近似、不猜测。
//!
//! 像素规则(`docs/render-parity.md` §12):
//!
//! - 固定管线 alpha = `min(max(A,0),255)/255`;纹理 alpha 与层 alpha 在混合
//!   方程里相乘,纹理保持直通 alpha(不预乘);
//! - `MODE 0`: RGB `src·a + dst·(1−a)` / alpha `a² + dst·(1−a)`;
//!   `MODE 1`: RGB `src·a + dst` / alpha `a² + dst`;
//!   `MODE 2`: RGB `dst − src·a` / alpha `dst − a²`。
//!   alpha 源项是 `a²` 而不是 `a`:D3D9 未启用 `SEPARATEALPHABLENDENABLE`
//!   时 alpha 通道复用同一组因子(`SRCALPHA` 因子为 `(As,As,As,As)`)。
//!   证据:`EVID-J-01`(`docs/fidelity-ledger-j.md`)。
//! - 双纹理过渡 = 官方 effect Pass1(psC):RGB 取本层纹理;覆盖度 =
//!   `sat((YS_FadeVal - 0.5*mask/256) * TA)`(mask = 配对基图 R 通道),
//!   再乘纹理 α 与层 `A/256`;`T>=256` 时 `YS_FadeVal` 恰好让覆盖度为满。
//! - `Point` 最近邻,`Linear/Anisotropic` 双线性;缩放采样全部用整数
//!   16.16 定点,避免浮点跨平台差异;
//! - 颜色空间按存储值直接混合,不做 sRGB↔线性转换。

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use yu_gfx::{
    BlendMode, Clear, CompositorFrame, CopyId, CopyOp, CopySource, FilterMode, ImageAction,
    ImageOp, ImageTargetBase, Layer, LayerId, Op, OpStatus, PassTarget, ScreenSnapshot, TextDraw,
    TextureRef,
};

use crate::imageop::{
    apply_horizontal, apply_meido, apply_rect_paint, apply_resize, apply_reverse, apply_trim,
    apply_vertical,
};
use crate::text::{
    layer_base, layer_base_dims, text_base_key, texture_content_hash, TextComposer, TextPaintStats,
};
use crate::texture::{Texture, TextureStore};
use yu_render_core::{
    blit, AlphaMeta, ImageCacheKey, ImageOpSig, ImageSource, RenderPhases, RenderReport,
    SizeSource, SkippedOp, Surface, SOLID_BLACK_PX, SOLID_EMPTY,
};

/// `render_frame` 的输出。
///
/// `surface` 用 `Arc` 共享:软后端要把同一份屏幕像素留作下一帧的
/// `COPY ID=:/W0/` 后缓冲,引擎/宿主又要消费返回值。入 `Arc` 后
/// 每帧不再复制 800×600×4 ≈ 1.9MB 的整帧。
#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub surface: Arc<Surface>,
    pub report: RenderReport,
}

/// `CopyId -> 已捕获的快照表面`。
///
/// EVID-T-12:官方 COPY 在**命令执行时**取源层当前状态,快照在目标层存活
/// 期间保持。因此同一 `CopyId` 只捕获一次;新的 COPY 命令由 gfx 分配新 id。
pub(crate) type Snapshots = BTreeMap<CopyId, Arc<Surface>>;

/// Lazily computed `AlphaMeta` shared between `ImageCache` entries and `RenderState`.
/// Avoids scanning intermediate `ImageOp` textures that are never drawn directly to screen,
/// while caching the computed bounds/opacity across subsequent frames once a texture is drawn.
#[derive(Clone)]
struct LazyMeta(Rc<std::cell::Cell<Option<AlphaMeta>>>);

impl LazyMeta {
    fn new() -> Self {
        Self(Rc::new(std::cell::Cell::new(None)))
    }

    fn get_or_init(&self, tex: &Texture) -> AlphaMeta {
        if let Some(meta) = self.0.get() {
            return meta;
        }
        let meta = AlphaMeta::from_rgba(tex.width, tex.height, &tex.rgba);
        self.0.set(Some(meta));
        meta
    }
}

/// Bounded LRU cache for deterministic `CGACT[SIZE/SIZE2]` / `REVERSE` / `HORIZONTAL` / `VERTICAL`
/// results (both direct base-texture keys and structurally hashed derived override chains).
struct ImageCache {
    clock: u64,
    direct: BTreeMap<ImageCacheKey, (u64, Rc<Texture>, LazyMeta)>,
    direct_bytes: usize,
    derived: BTreeMap<(u128, ImageOpSig, Option<(i64, i64, i64, i64)>), (u64, Rc<Texture>, LazyMeta)>,
    derived_bytes: usize,
    by_sig: BTreeMap<u128, (u64, Rc<Texture>, LazyMeta)>,
    by_sig_bytes: usize,
}

impl ImageCache {
    const DIRECT_MAX_ENTRIES: usize = 256;
    const DIRECT_MAX_BYTES: usize = 96 * 1024 * 1024;
    const DERIVED_MAX_ENTRIES: usize = 192;
    const DERIVED_MAX_BYTES: usize = 128 * 1024 * 1024;
    const BY_SIG_MAX_ENTRIES: usize = 256;
    const BY_SIG_MAX_BYTES: usize = 160 * 1024 * 1024;

    fn new() -> Self {
        Self {
            clock: 0,
            direct: BTreeMap::new(),
            direct_bytes: 0,
            derived: BTreeMap::new(),
            derived_bytes: 0,
            by_sig: BTreeMap::new(),
            by_sig_bytes: 0,
        }
    }

    fn clear(&mut self) {
        self.direct.clear();
        self.direct_bytes = 0;
        self.derived.clear();
        self.derived_bytes = 0;
        self.by_sig.clear();
        self.by_sig_bytes = 0;
    }

    fn get_by_sig(&mut self, sig: u128) -> Option<(Rc<Texture>, LazyMeta)> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        self.by_sig.get_mut(&sig).map(|(used, tex, meta)| {
            *used = tick;
            (tex.clone(), meta.clone())
        })
    }

    fn insert_by_sig(&mut self, sig: u128, tex: Rc<Texture>, meta: LazyMeta) {
        self.clock = self.clock.wrapping_add(1);
        let bytes = tex.rgba.len();
        if let Some((_, old, _)) = self.by_sig.insert(sig, (self.clock, tex, meta)) {
            self.by_sig_bytes = self.by_sig_bytes.saturating_sub(old.rgba.len());
        }
        self.by_sig_bytes = self.by_sig_bytes.saturating_add(bytes);
    }

    fn get_direct(&mut self, key: &ImageCacheKey) -> Option<(Rc<Texture>, LazyMeta)> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        self.direct.get_mut(key).map(|(used, tex, meta)| {
            *used = tick;
            (tex.clone(), meta.clone())
        })
    }

    fn insert_direct(&mut self, key: ImageCacheKey, tex: Rc<Texture>, meta: LazyMeta) {
        self.clock = self.clock.wrapping_add(1);
        let bytes = tex.rgba.len();
        if let Some((_, old, _)) = self.direct.insert(key, (self.clock, tex, meta)) {
            self.direct_bytes = self.direct_bytes.saturating_sub(old.rgba.len());
        }
        self.direct_bytes = self.direct_bytes.saturating_add(bytes);
    }

    fn get_derived(
        &mut self,
        source_sig: u128,
        op: &ImageOpSig,
        region: Option<(i64, i64, i64, i64)>,
    ) -> Option<(Rc<Texture>, LazyMeta)> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        self.derived
            .get_mut(&(source_sig, op.clone(), region))
            .map(|(used, tex, meta)| {
                *used = tick;
                (tex.clone(), meta.clone())
            })
    }

    fn insert_derived(
        &mut self,
        source_sig: u128,
        op: ImageOpSig,
        region: Option<(i64, i64, i64, i64)>,
        tex: Rc<Texture>,
        meta: LazyMeta,
    ) {
        self.clock = self.clock.wrapping_add(1);
        let bytes = tex.rgba.len();
        if let Some((_, old, _)) = self
            .derived
            .insert((source_sig, op, region), (self.clock, tex, meta))
        {
            self.derived_bytes = self.derived_bytes.saturating_sub(old.rgba.len());
        }
        self.derived_bytes = self.derived_bytes.saturating_add(bytes);
    }

    fn prune(&mut self) {
        while self.direct.len() > Self::DIRECT_MAX_ENTRIES
            || (self.direct_bytes > Self::DIRECT_MAX_BYTES && self.direct.len() > 1)
        {
            let Some(victim) = self
                .direct
                .iter()
                .min_by_key(|(_, (used, _, _))| *used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some((_, old, _)) = self.direct.remove(&victim) {
                self.direct_bytes = self.direct_bytes.saturating_sub(old.rgba.len());
            }
        }
        while self.derived.len() > Self::DERIVED_MAX_ENTRIES
            || (self.derived_bytes > Self::DERIVED_MAX_BYTES && self.derived.len() > 1)
        {
            let Some(victim) = self
                .derived
                .iter()
                .min_by_key(|(_, (used, _, _))| *used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some((_, old, _)) = self.derived.remove(&victim) {
                self.derived_bytes = self.derived_bytes.saturating_sub(old.rgba.len());
            }
        }
        while self.by_sig.len() > Self::BY_SIG_MAX_ENTRIES
            || (self.by_sig_bytes > Self::BY_SIG_MAX_BYTES && self.by_sig.len() > 1)
        {
            let Some(victim) = self
                .by_sig
                .iter()
                .min_by_key(|(_, (used, _, _))| *used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some((_, old, _)) = self.by_sig.remove(&victim) {
                self.by_sig_bytes = self.by_sig_bytes.saturating_sub(old.rgba.len());
            }
        }
    }
}

/// 软件渲染器:持有纹理解析缓存、帧内离屏表面与持久快照。
pub struct SoftRenderer {
    textures: TextureStore,
    snapshots: Snapshots,
    snapshot_meta: BTreeMap<CopyId, AlphaMeta>,
    /// 上一帧呈现的屏幕内容(引擎 `COPY ID=:/W0/` 读的是当时后缓冲)。
    last_screen: Option<Arc<Surface>>,
    /// Second ping-pong screen buffer handle: once the host drops its ref from two frames ago,
    /// `Arc::try_unwrap` recycles the 1080p screen surface with zero heap alloc/free churn.
    prev_screen: Option<Arc<Surface>>,
    /// `CGACT[SIZE/SIZE2]`/`REVERSE`/`HORIZONTAL` 结果缓存(源身份 + 参数)。
    ///
    /// 精灵脚本每帧对所有可见层重发 SIZE;官方是 GPU StretchRect,
    /// 本后端若每帧重算 800×600 会把帧耗时推到数百 ms(EVID-J3-04)。
    image_cache: ImageCache,
    /// 文本栅格化/合成器(懒加载系统字体;无文本帧零成本)。
    text: TextComposer,
    /// `DIFFUSION` 用的 CRT `rand()` 状态(MSVC LCG,种子 1)。
    ///
    /// 官方 `_rand`(`0x46ac0c`)的状态在 CRT 线程局部区、**进程级**;
    /// 本内核一个渲染器 ≈ 一个引擎进程,所以状态挂在渲染器上:
    /// 跨帧延续、新渲染器从种子 1 重来(与 wgpu 的
    /// `LayerSurfaces::diffusion_blocks` 同口径)。
    diffusion_seed: u32,
    /// Last pure rendered frame + output for O(1) reuse on static/idle frames.
    last_frame_cache: Option<(CompositorFrame, RenderOutput)>,
    /// Pool of reusable offscreen RGBA buffers to avoid per-frame alloc/free churn.
    offscreen_pool: Vec<Vec<u8>>,
    /// Per-phase microsecond breakdown of the most recent `render_frame`.
    last_phases: RenderPhases,
    /// Structural signatures of `SizeNearest`/`SizeBilinear` ops deferred on the
    /// previous frame (2-frame admission: a repeated unchanging scale promotes into
    /// `image_cache`, while moving camera pans stay zero-alloc fused single-pass).
    prev_deferred_sigs: BTreeSet<u128>,
}

impl SoftRenderer {
    pub fn new(textures: TextureStore) -> Self {
        Self::new_with_tuning(textures, yu_render_core::RenderTuning::default())
    }

    /// 用宿主给定的运行参数构造(引擎走这条;示例/测试可用 [`Self::new`])。
    pub fn new_with_tuning(
        textures: TextureStore,
        tuning: yu_render_core::RenderTuning,
    ) -> Self {
        Self {
            textures,
            snapshots: BTreeMap::new(),
            snapshot_meta: BTreeMap::new(),
            last_screen: None,
            prev_screen: None,
            image_cache: ImageCache::new(),
            text: TextComposer::with_tuning(tuning),
            diffusion_seed: 1,
            last_frame_cache: None,
            offscreen_pool: Vec::new(),
            last_phases: RenderPhases::default(),
            prev_deferred_sigs: BTreeSet::new(),
        }
    }

    /// 最近一帧渲染阶段耗时(微秒)。
    pub fn render_phases(&self) -> RenderPhases {
        self.last_phases
    }

    /// 在命令时刻预热资产(官方 `CG[FILE]` 同步装载);soft 只需解码入
    /// `TextureStore` 缓存,渲染首用命中。
    pub fn preload_assets(&mut self, keys: &[Vec<u8>]) -> (u64, u64) {
        self.last_frame_cache = None;
        self.textures.preload_parallel(keys);
        let mut errors = 0u64;
        for key in keys {
            if let Err(diag) = self.textures.resolve(key) {
                errors += 1;
                // 官方 `CG[FILE]` 装载失败**静默**(层只是没有图片):商业包里
                // `es_Button`/`es_Config` 引用了本作没有发行的通用 cgsys
                // 资产(`btn_click_bt3`、`tip_namewindow_back`、`exp/playstyle/02`
                // 等),每次启动都会命中。缺资产的事实已由 `RenderReport`
                // (`missing assets` 计数 / `asset.missing` 跳过项)统计,
                // 这里不按 WARN 重复刷屏。
                log::debug!(
                    target: "yu-render",
                    "[asset] preload miss key={}: {} {}",
                    String::from_utf8_lossy(key),
                    diag.code,
                    diag.detail
                );
            }
        }
        (keys.len() as u64, errors)
    }

    /// 预取(默认关闭):把"可能要用"的资产交给后台解码线程。
    ///
    /// 不改变缓存/诊断/像素;未命中时 `preload_assets`/`resolve` 仍按原路径
    /// 同步解码。返回本次提交的 key 数。
    pub fn prefetch_assets(&mut self, keys: &[Vec<u8>]) -> u64 {
        self.textures.prefetch_request(keys)
    }

    /// 预取是否生效。
    pub fn prefetch_enabled(&self) -> bool {
        self.textures.prefetch_enabled()
    }

    /// 用调用方字体源构造文本合成器(测试/自带字体)。
    pub fn with_text_source(mut self, source: yu_font::FontSource) -> Self {
        self.text = TextComposer::with_source(source);
        self.last_frame_cache = None;
        self
    }

    /// 文本合成器(诊断/测试用)。
    pub fn text_composer(&mut self) -> &mut TextComposer {
        self.last_frame_cache = None;
        &mut self.text
    }

    /// 预枚举系统字体(宿主启动时;见 `TextComposer::warm`)。
    pub fn warm_text(&mut self) {
        self.last_frame_cache = None;
        let _ = self.text.warm();
    }

    /// 系统字体源摘要(预热后非空;见 `TextComposer::source_summary`)。
    #[must_use]
    pub fn font_summary(&self) -> Option<&str> {
        self.text.source_summary()
    }

    /// 当前强制字体 family(`None` = 脚本语义;补丁字体/诊断用)。
    #[must_use]
    pub fn force_font(&self) -> Option<&str> {
        self.text.force_font()
    }

    /// 当前宿主默认字体 family(`None` = 脚本语义)。
    #[must_use]
    pub fn default_font(&self) -> Option<&str> {
        self.text.default_font()
    }

    /// 当前是否启用简中覆盖率门禁(`font_priority`)。
    #[must_use]
    pub fn require_sc_coverage(&self) -> bool {
        self.text.require_sc_coverage()
    }

    /// 强制所有 `FONT` 请求使用指定 family(`None` = 恢复脚本语义)。
    pub fn set_force_font(&mut self, family: Option<String>) {
        self.text.set_force_font(family);
        self.last_frame_cache = None;
    }

    /// 丢弃跨帧状态(重启用;DIV-HOST-001)。
    ///
    /// 引擎重启 = 新设备:后缓冲、快照、图像加工缓存都属于上一轮
    /// `GfxState`。`CopyId` 在新 `GfxState` 里从 0 重新分配,若不清理,
    /// 新复制会命中同 id 的旧快照(冻结早退)而拿到重启前的像素。
    ///
    /// 纹理解析缓存(`TextureStore`)保留 —— 它只依赖游戏数据。
    pub fn reset(&mut self) {
        self.snapshots.clear();
        self.snapshot_meta.clear();
        self.last_screen = None;
        self.prev_screen = None;
        self.image_cache.clear();
        self.prev_deferred_sigs.clear();
        self.last_frame_cache = None;
        self.offscreen_pool.clear();
        // 新 GfxState 的文本修订号从 0 重新计数:旧合成/基面缓存键会撞。
        self.text.clear_text_caches();
    }

    pub fn textures(&self) -> &TextureStore {
        &self.textures
    }

    pub fn textures_mut(&mut self) -> &mut TextureStore {
        self.last_frame_cache = None;
        self.image_cache.clear();
        &mut self.textures
    }

    /// 该资产 key 是否已有缓存条目(含失败条目;引擎 tick 末 sweep 用)。
    pub fn asset_cached(&self, key: &[u8]) -> bool {
        self.textures.cached(key)
    }

    /// 注入「上一帧屏幕」(引擎 `COPY ID=:/W0/` 读的后缓冲)。
    ///
    /// 供离屏抓帧(存档缩略图)复用主渲染路径:抓帧渲染器不参与逐帧呈现,
    /// 只有把引擎已呈现的上一帧喂进来,副本语义才与主渲染器一致。
    pub fn set_last_screen(&mut self, screen: Option<std::sync::Arc<Surface>>) {
        self.last_screen = screen;
        self.prev_screen = None;
        self.last_frame_cache = None;
    }

    /// 取一帧内捕获的快照表面(`CGACT[COPY/COPY2]` 的落点)。
    ///
    /// 用于 `SAVE[ID]`:命令时刻的图层像素就是快照表面(官方读的是同一块
    /// 层表面)。未捕获/已被剪枝返回 `None`。
    pub fn snapshot_surface(&self, id: CopyId) -> Option<&Surface> {
        self.snapshots.get(&id).map(Arc::as_ref)
    }

    /// Zero-copy shared handle to a captured snapshot surface (`CGACT[COPY/COPY2]`).
    pub fn snapshot_surface_arc(&self, id: CopyId) -> Option<Arc<Surface>> {
        self.snapshots.get(&id).cloned()
    }

    /// 执行一帧。输出表面尺寸恒为 `frame.viewport`。
    pub fn render_frame(&mut self, frame: &CompositorFrame) -> RenderOutput {
        // Fast path: static/idle frames whose compositor description is identical to
        // the previous frame and that do not mutate renderer RNG or depend on an
        // uncached backbuffer snapshot produce the exact same pixels and report.
        let can_reuse = frame_is_pure_for_reuse(frame, &self.snapshots);
        if can_reuse {
            if let Some((prev_frame, prev_out)) = &self.last_frame_cache {
                if frame_render_eq(prev_frame, frame) {
                    self.textures.begin_frame_for(frame);
                    self.last_phases = RenderPhases::default();
                    let mut out = prev_out.clone();
                    out.report.frame = frame.frame;
                    out.report.skipped_text =
                        frame.text.iter().filter(|t| t.flags.is_none()).count();
                    return out;
                }
            }
        }
        let mut phases = RenderPhases::default();
        self.last_frame_cache = None;
        self.image_cache.prune();
        // 本帧仍被图层/文本引用的资产:预算回收硬保护(图层只存 key,
        // 帧间 `strong_count == 1`,不保护会被误回收后重解码)。
        self.textures.begin_frame_for(frame);
        prune_snapshots(&mut self.snapshots, &mut self.snapshot_meta, frame);
        let mut st = RenderState::new(
            frame,
            &mut self.text,
            &mut self.diffusion_seed,
            &mut self.snapshot_meta,
            &self.prev_deferred_sigs,
        );
        let mut screen: Option<Surface> = None;

        for pass in &frame.passes {
            st.report.passes += 1;
            match &pass.target {
                PassTarget::Texture(target) => {
                    for op in &pass.ops {
                        st.report.ops_total += 1;
                        match op {
                            Op::Image(image) if op.status() == OpStatus::Executable => {
                                let t0 = yu_log::clock::Instant::now();
                                match apply_image_op(
                                    &mut self.textures,
                                    &self.snapshots,
                                    frame,
                                    target,
                                    image,
                                    &mut st,
                                    &mut self.image_cache,
                                ) {
                                    Ok(()) => st.report.ops_drawn += 1,
                                    Err(reason) => st.skip_op(op, reason),
                                }
                                let dt = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                                phases.image_us = phases.image_us.saturating_add(dt);
                                match &image.action {
                                    ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3 => {
                                        phases.image_paint_us = phases.image_paint_us.saturating_add(dt);
                                    }
                                    ImageAction::SizeNearest | ImageAction::SizeBilinear => {
                                        phases.plan_us = phases.plan_us.saturating_add(dt);
                                    }
                                    ImageAction::Merge | ImageAction::Merge2 | ImageAction::Other("transition" | "transition2" | "xor" | "and") => {
                                        phases.image_composite_us = phases.image_composite_us.saturating_add(dt);
                                    }
                                    _ => {
                                        phases.image_pixel_us = phases.image_pixel_us.saturating_add(dt);
                                    }
                                }
                            }
                            Op::Copy(copy) if op.status() == OpStatus::Executable => {
                                let t0 = yu_log::clock::Instant::now();
                                match apply_copy_op(
                                    &mut self.textures,
                                    &mut self.snapshots,
                                    frame,
                                    target,
                                    copy,
                                    &mut st,
                                    self.last_screen.as_ref(),
                                ) {
                                    Ok(()) => st.report.ops_drawn += 1,
                                    Err(reason) => st.skip_op(op, reason),
                                }
                                phases.snap_us = phases.snap_us.saturating_add(
                                    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX),
                                );
                            }
                            _ => {
                                let reason = match op.status() {
                                    OpStatus::Unimplemented(why) => why.to_string(),
                                    OpStatus::Executable => "texture_pass.not_executed".to_string(),
                                };
                                st.skip_op(op, reason);
                            }
                        }
                    }
                }
                PassTarget::Offscreen(id) => {
                    let t0 = yu_log::clock::Instant::now();
                    let (width, height) = group_surface_size(frame, id);
                    if width == 0 || height == 0 {
                        for op in &pass.ops {
                            st.report.ops_total += 1;
                            st.skip_op(op, "group.size.zero");
                        }
                        continue;
                    }
                    let clear = pass.clear.unwrap_or(Clear::explicit([0, 0, 0, 0]));
                    let need_bytes = (width as usize)
                        .saturating_mul(height as usize)
                        .saturating_mul(4);
                    let mut surface = if let Some(pos) = self
                        .offscreen_pool
                        .iter()
                        .position(|b| b.len() == need_bytes)
                    {
                        let mut rgba = self.offscreen_pool.swap_remove(pos);
                        if clear.rgba == [0, 0, 0, 0] {
                            rgba.fill(0);
                        } else {
                            yu_render_core::fill_rgba_pattern(&mut rgba, clear.rgba);
                        }
                        Surface {
                            width,
                            height,
                            rgba,
                        }
                    } else {
                        Surface::new(width, height, clear.rgba)
                    };
                    for op in &pass.ops {
                        draw_op(
                            &mut self.textures,
                            &self.snapshots,
                            frame,
                            op,
                            &mut surface,
                            &mut st,
                        );
                    }
                    st.report.offscreen_passes += 1;
                    // EVID-J-08:官方子组 RT 的 alpha 不参与父级合成
                    // (K4 `A=128` 在组内先与黑底混合,组再按自身 A 合成;
                    // 最终 `(0,128,0)`,不是屏幕上再乘一次 128)。等价实现:
                    // RT 合成完后把 alpha 固定为不透明,父级只乘组 A。
                    force_opaque_alpha(&mut surface.rgba);
                    st.offscreens.insert(id.clone(), surface);
                    phases.rest_us = phases.rest_us.saturating_add(
                        u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                }
                PassTarget::Screen => {
                    let t0 = yu_log::clock::Instant::now();
                    // 契约:屏幕 pass 的清屏来自 CompositorFrame.clear
                    // (`Pass.clear` 只服务离屏目标)。
                    let clear = frame.clear;
                    let vw = frame.viewport.width;
                    let vh = frame.viewport.height;
                    let need_bytes = (vw as usize).saturating_mul(vh as usize).saturating_mul(4);
                    let mut surface = if let Some(mut recycled) = self
                        .prev_screen
                        .take()
                        .and_then(|arc| Arc::try_unwrap(arc).ok())
                        .filter(|s| s.rgba.len() == need_bytes)
                    {
                        recycled.width = vw;
                        recycled.height = vh;
                        yu_render_core::fill_rgba_pattern(&mut recycled.rgba, clear.rgba);
                        recycled
                    } else {
                        Surface::new(vw, vh, clear.rgba)
                    };
                    for op in &pass.ops {
                        draw_op(
                            &mut self.textures,
                            &self.snapshots,
                            frame,
                            op,
                            &mut surface,
                            &mut st,
                        );
                    }
                    screen = Some(surface);
                    phases.encode_us = phases.encode_us.saturating_add(
                        u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                }
            }
        }

        debug_assert_eq!(
            st.report.ops_total,
            st.report.ops_drawn + st.report.skipped_ops_total as usize,
            "每个 op 必须恰好被绘制或跳过"
        );
        st.report.missing_assets = self.textures.issues();
        let mut surface = screen.unwrap_or_else(|| {
            Surface::new(
                frame.viewport.width,
                frame.viewport.height,
                frame.clear.rgba,
            )
        });
        // 自动文本已提交到目标层表面(官方 `FUN_00404914` 直接写
        // `TEXT[ID]` 层像素);没有目标层时 gfx 不产出 layout,不做屏幕叠加。
        if let Some(layout) = frame.text_layout.as_ref() {
            if let Some(target) = &layout.target {
                if !frame.layers.iter().any(|l| &l.id == target) {
                    let why = format!("text.layout_target_missing: {}", target.display());
                    if !st.report.text_diags.contains(&why) {
                        st.report.text_diags.push(why);
                        st.report.text_diags.sort();
                    }
                }
            }
        }
        // 屏幕是 opaque 窗口:组 RT 的 alpha 只参与“组合成到屏幕”这一步,
        // 最终呈现不带逐像素 alpha(D3D9 窗口后缓冲不用于桌面混合;浏览器
        // canvas 也是 alphaMode=opaque)。不归一会在按钮抗锯齿等半透明像素上
        // 留下 <255 的屏幕 alpha,使 soft/wgpu 与浏览器读回的同帧哈希不同。
        let t_tail = yu_log::clock::Instant::now();
        force_opaque_alpha(&mut surface.rgba);
        phases.tail_us = u64::try_from(t_tail.elapsed().as_micros()).unwrap_or(u64::MAX);
        let (dec_us, dec_bytes) = self.textures.decode_stats();
        phases.decode_us = dec_us;
        phases.decode_bytes = dec_bytes;
        self.last_phases = phases;
        // Recycle offscreen RGBA buffers for subsequent frames (capped to bound memory).
        for (_, off) in std::mem::take(&mut st.offscreens) {
            if self.offscreen_pool.len() < 16 && !off.rgba.is_empty() {
                self.offscreen_pool.push(off.rgba);
            }
        }
        let next_deferred_sigs = std::mem::take(&mut st.cur_deferred_sigs);
        let surface = Arc::new(surface);
        self.prev_screen = self.last_screen.replace(Arc::clone(&surface));
        let out = RenderOutput {
            surface,
            report: st.finish(),
        };
        self.prev_deferred_sigs = next_deferred_sigs;
        if can_reuse && frame_is_pure_for_reuse(frame, &self.snapshots) {
            self.last_frame_cache = Some((frame.clone(), out.clone()));
        } else {
            self.last_frame_cache = None;
        }
        out
    }
}

/// Set the alpha byte of every RGBA pixel to 255 using SIMD128 on wasm32.
fn force_opaque_alpha(rgba: &mut [u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{u32x4, u32x4_extract_lane, u32x4_splat, v128_or};
        let mask = u32x4_splat(0xFF00_0000);
        let (chunks, rem) = rgba.as_chunks_mut::<16>();
        for c in chunks {
            let v = u32x4(
                u32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                u32::from_ne_bytes([c[8], c[9], c[10], c[11]]),
                u32::from_ne_bytes([c[12], c[13], c[14], c[15]]),
            );
            let o = v128_or(v, mask);
            c[0..4].copy_from_slice(&u32x4_extract_lane::<0>(o).to_ne_bytes());
            c[4..8].copy_from_slice(&u32x4_extract_lane::<1>(o).to_ne_bytes());
            c[8..12].copy_from_slice(&u32x4_extract_lane::<2>(o).to_ne_bytes());
            c[12..16].copy_from_slice(&u32x4_extract_lane::<3>(o).to_ne_bytes());
        }
        for px in rem.chunks_exact_mut(4) {
            px[3] = 255;
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
}

fn frame_is_pure_for_reuse(frame: &CompositorFrame, snapshots: &Snapshots) -> bool {
    for pass in &frame.passes {
        if let PassTarget::Texture(_) = &pass.target {
            for op in &pass.ops {
                match op {
                    Op::Image(img)
                        if matches!(img.action, ImageAction::Other("diffusion")) =>
                    {
                        return false;
                    }
                    Op::Copy(copy) if !snapshots.contains_key(&copy.id) => {
                        return false;
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

fn frame_render_eq(a: &CompositorFrame, b: &CompositorFrame) -> bool {
    a.viewport == b.viewport
        && a.dx_mode == b.dx_mode
        && a.clear == b.clear
        && a.color_space == b.color_space
        && a.filter == b.filter
        && a.image_probe_order == b.image_probe_order
        && a.passes == b.passes
        && a.text_layout == b.text_layout
        && a.text_revisions == b.text_revisions
        && (Arc::ptr_eq(&a.text_draws, &b.text_draws) || a.text_draws == b.text_draws)
        && a.screen_snapshots == b.screen_snapshots
        && a.layers == b.layers
}

/// 只保留本帧仍被引用的快照(`CopyId` 由目标层 `Snapshot` 或本帧复制引用)。
fn prune_snapshots(
    snapshots: &mut Snapshots,
    snapshot_meta: &mut BTreeMap<CopyId, AlphaMeta>,
    frame: &CompositorFrame,
) {
    if snapshots.is_empty() {
        snapshot_meta.clear();
        return;
    }
    let mut live = std::collections::BTreeSet::new();
    for layer in &frame.layers {
        if let TextureRef::Snapshot(id) = &layer.texture {
            live.insert(*id);
        }
    }
    for pass in &frame.passes {
        for op in &pass.ops {
            if let Op::Copy(copy) = op {
                live.insert(copy.id);
                // 中间层被删除后,后续 copy 仍以它的快照为源
                // (`source_texture`);快照必须保留到消费完。
                if let Some(TextureRef::Snapshot(id)) = &copy.source_texture {
                    live.insert(*id);
                }
            }
        }
    }
    // 命令时刻屏幕快照的图层/过渡纹理也可能是快照(按钮切片等):
    // 主窗口截屏在首帧物化前,这些生产者不能回收。集合在采集时算好。
    for snapshot in frame.screen_snapshots.values() {
        live.extend(snapshot.snapshot_textures.iter().copied());
    }
    snapshots.retain(|id, _| live.contains(id));
    snapshot_meta.retain(|id, _| live.contains(id));
}

/// Fast, deterministic 128-bit FNV-style structural hasher for `ImageOp` derivation signatures.
/// Used to cache `CGACT[SIZE/SIZE2]` / `REVERSE` / `HORIZONTAL` / `VERTICAL` results even when
/// their source comes from an upstream `st.texture_overrides` chain (e.g. `MERGE` → `SIZE2`).
struct SigHasher {
    lo: u64,
    hi: u64,
}

impl SigHasher {
    fn new(tag: u64) -> Self {
        let mut h = Self {
            lo: 0xcbf2_9ce4_8422_2325,
            hi: 0x8422_2325_cbf2_9ce4,
        };
        h.u64(tag);
        h
    }

    #[inline]
    fn byte(&mut self, b: u8) {
        self.lo ^= u64::from(b);
        self.lo = self.lo.wrapping_mul(0x100_0000_01b3);
        self.hi ^= u64::from(b).wrapping_add(0x9e);
        self.hi = self.hi.wrapping_mul(0x0000_0100_0000_01b3).rotate_left(7);
    }

    #[inline]
    fn bytes(&mut self, data: &[u8]) {
        self.u64(data.len() as u64);
        for &b in data {
            self.byte(b);
        }
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        for b in v.to_le_bytes() {
            self.byte(b);
        }
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.byte(b);
        }
    }

    #[inline]
    fn i64(&mut self, v: i64) {
        self.u64(v as u64);
    }

    #[inline]
    fn u128(&mut self, v: u128) {
        self.u64(v as u64);
        self.u64((v >> 64) as u64);
    }

    #[inline]
    fn opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(f) => {
                self.byte(1);
                self.u64(f.to_bits());
            }
            None => self.byte(0),
        }
    }

    #[inline]
    fn opt_i64(&mut self, v: Option<i64>) {
        match v {
            Some(n) => {
                self.byte(1);
                self.i64(n);
            }
            None => self.byte(0),
        }
    }

    #[inline]
    fn finish(self) -> u128 {
        (u128::from(self.hi) << 64) | u128::from(self.lo)
    }
}

fn texture_ref_sig(
    tex: &TextureRef,
    fill: Option<[u8; 4]>,
    size: Option<(u32, u32)>,
) -> Option<u128> {
    let mut h = SigHasher::new(0x5445_5852);
    match tex {
        TextureRef::Asset(key) => {
            h.byte(1);
            h.bytes(key);
        }
        TextureRef::Movie { asset, frame } => {
            h.byte(2);
            h.bytes(asset);
            h.u32(*frame);
        }
        TextureRef::SolidBlack1x1 => {
            h.byte(3);
            match fill {
                Some(px) => {
                    h.byte(1);
                    for b in px {
                        h.byte(b);
                    }
                }
                None => h.byte(0),
            }
            match size {
                Some((w, h_px)) => {
                    h.byte(1);
                    h.u32(w);
                    h.u32(h_px);
                }
                None => h.byte(0),
            }
        }
        TextureRef::Snapshot(copy_id) => {
            h.byte(4);
            h.u64(copy_id.0);
        }
        TextureRef::Offscreen(_) | TextureRef::None => return None,
    }
    Some(h.finish())
}

fn layer_source_sig(
    frame: &CompositorFrame,
    id: &LayerId,
    st: &RenderState,
    fallback: Option<&TextureRef>,
) -> Option<u128> {
    let layer = st.find_layer(frame, id);
    let replaced = matches!(
        (layer, fallback),
        (Some(layer), Some(fallback)) if layer.texture != *fallback
    );
    if !replaced || matches!(fallback, Some(TextureRef::Snapshot(_))) {
        if st.texture_overrides.contains_key(id) && !st.text_override_ids.contains(id) {
            let provenance_ok = match fallback {
                Some(fallback) => st
                    .override_bases
                    .get(id)
                    .map_or(!replaced, |base| base == fallback),
                None => true,
            };
            if provenance_ok {
                return st.override_sigs.get(id).copied();
            }
        }
    }
    let texture = match (layer, fallback) {
        (Some(layer), Some(fallback)) if layer.texture != *fallback => fallback,
        (Some(layer), _) => &layer.texture,
        (None, Some(fallback)) => fallback,
        (None, None) => return None,
    };
    texture_ref_sig(
        texture,
        layer.and_then(|l| l.fill),
        layer.and_then(|l| l.image_size()).map(|s| (s.width, s.height)),
    )
}

fn base_target_sig(
    frame: &CompositorFrame,
    st: &RenderState,
    target: &LayerId,
    fallback: Option<&TextureRef>,
    recorded: Option<&ImageTargetBase>,
    solid_size: Option<(u32, u32)>,
) -> Option<u128> {
    let layer = st.find_layer(frame, target);
    let recorded_texture = if layer.is_none() {
        recorded.map(|base| &base.texture)
    } else {
        None
    };
    let live = layer
        .map(|layer| &layer.texture)
        .filter(|texture| !matches!(texture, TextureRef::None));
    let texture = if let Some(recorded_texture) = recorded_texture {
        recorded_texture
    } else {
        match (live, fallback) {
            (Some(live), Some(fallback)) if *live != *fallback => fallback,
            (Some(live), _) => live,
            (None, Some(fallback)) => fallback,
            (None, None) => return None,
        }
    };
    let fill = if layer.is_some() {
        layer.and_then(|layer| layer.fill)
    } else {
        recorded.and_then(|base| base.fill)
    };
    let explicit_size = solid_size.or_else(|| {
        if layer.is_some() {
            layer
                .and_then(|layer| layer.image_size())
                .map(|size| (size.width, size.height))
        } else {
            recorded
                .and_then(|base| base.size)
                .map(|size| (size.width, size.height))
        }
    });
    texture_ref_sig(texture, fill, explicit_size)
}

fn hash_image_action(h: &mut SigHasher, action: &ImageAction) {
    match action {
        ImageAction::RectPaint => h.byte(1),
        ImageAction::RectPaint2 => h.byte(2),
        ImageAction::RectPaint3 => h.byte(3),
        ImageAction::Text => h.byte(4),
        ImageAction::SizeNearest => h.byte(5),
        ImageAction::SizeBilinear => h.byte(14),
        ImageAction::Reverse => h.byte(6),
        ImageAction::Horizontal => h.byte(7),
        ImageAction::Vertical => h.byte(8),
        ImageAction::Resize => h.byte(9),
        ImageAction::Trim => h.byte(10),
        ImageAction::Merge => h.byte(11),
        ImageAction::Merge2 => h.byte(12),
        ImageAction::Rotation => h.byte(13),
        ImageAction::Other(name) => {
            h.byte(99);
            h.bytes(name.as_bytes());
        }
    }
}

fn hash_op_sig(h: &mut SigHasher, op: &ImageOpSig) {
    match *op {
        ImageOpSig::Size {
            bilinear,
            width,
            height,
        } => {
            h.byte(1);
            h.byte(u8::from(bilinear));
            h.u32(width);
            h.u32(height);
        }
        ImageOpSig::Reverse => h.byte(2),
        ImageOpSig::Horizontal => h.byte(3),
        ImageOpSig::Vertical => h.byte(4),
    }
}

fn derive_scale_sig(
    src_sig: u128,
    op: &ImageOpSig,
    region: Option<(i64, i64, i64, i64)>,
) -> u128 {
    let mut h = SigHasher::new(0x5343_414c);
    h.u128(src_sig);
    hash_op_sig(&mut h, op);
    match region {
        Some((x0, y0, x1, y1)) => {
            h.byte(1);
            h.i64(x0);
            h.i64(y0);
            h.i64(x1);
            h.i64(y1);
        }
        None => h.byte(0),
    }
    h.finish()
}

fn derive_composite_sig(
    lower_sig: u128,
    upper_sig: u128,
    image: &ImageOp,
    dx: i64,
    dy: i64,
    src_alpha: u32,
    dst_alpha: u32,
) -> u128 {
    let mut h = SigHasher::new(0x434f_4d50);
    hash_image_action(&mut h, &image.action);
    h.u128(lower_sig);
    h.u128(upper_sig);
    h.i64(dx);
    h.i64(dy);
    h.u32(src_alpha);
    h.u32(dst_alpha);
    h.finish()
}

fn derive_filter_sig(
    base_sig: u128,
    image: &ImageOp,
    region: Option<(i64, i64, i64, i64)>,
) -> u128 {
    let mut h = SigHasher::new(0x4649_4c54);
    hash_image_action(&mut h, &image.action);
    h.u128(base_sig);
    h.opt_i64(image.set.as_ref().and_then(|v| v.as_int()));
    h.opt_i64(image.set2.as_ref().and_then(|v| v.as_int()));
    h.byte(u8::from(image.alpha_aware));
    match region {
        Some((x0, y0, x1, y1)) => {
            h.byte(1);
            h.i64(x0);
            h.i64(y0);
            h.i64(x1);
            h.i64(y1);
        }
        None => h.byte(0),
    }
    if matches!(image.action, ImageAction::Resize) || image.action.is_gradation() {
        h.opt_f64(image.x);
        h.opt_f64(image.y);
        h.opt_f64(image.x2);
        h.opt_f64(image.y2);
    }
    h.finish()
}

/// 执行一个可执行的 `Op::Image`。
///
/// 目标图层的基图在帧内第一次被加工时拷贝出可变副本;后续加工继续
/// 作用在同一副本上。图层绘制阶段优先使用该副本。
fn apply_image_op(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    pass_target: &LayerId,
    image: &ImageOp,
    st: &mut RenderState,
    image_cache: &mut ImageCache,
) -> Result<(), String> {
    let target = image.target.as_ref().unwrap_or(&image.source);
    if target != pass_target {
        return Err("gfx.imageop.target.mismatch".to_string());
    }
    // 原地加工(源=目标)的目标层可能已被 `CGEND` 删除。官方在命令到达时
    // 已把结果写进层表面,删除不撤销 ⇒ 重放时用命令时刻记录的基图。
    let target_fallback = if target == &image.source {
        image.source_texture.as_ref()
    } else {
        None
    };
    // 同一层 ID 在一帧内被 `CG[FILE]` 换图时(缩略图 `_TMP_OF` 逐槽复用),
    // 上一槽的加工结果属于旧基图,必须丢弃后从新基图重算;否则 hover/
    // 缩略图会显示上一张 CG。
    //
    // `target_base` 是**命令时刻**目标层基面(纹理 + fill + 尺寸);
    // 非原地加工同样要参与:目标层被换图后,旧 override 的基面身份与
    // 当前命令基面不一致,直接丢弃。
    let command_base = image
        .target_base
        .as_ref()
        .map(|base| base.texture.clone())
        .or_else(|| {
            if target == &image.source {
                image.source_texture.clone()
            } else {
                None
            }
        });
    if let Some(base) = command_base {
        if st
            .override_bases
            .get(target)
            .is_some_and(|prev| prev != &base)
        {
            st.texture_overrides.remove(target);
            st.deferred_sizes.remove(target);
            st.override_meta.remove(target);
            st.override_sigs.remove(target);
        }
        st.override_bases.insert(target.clone(), base);
    } else {
        // 非原地加工且没有记录基面:结果是“派生面”,后续原地加工应链式接上。
        st.override_bases.remove(target);
    }
    // `MERGE/MERGE2/XOR/AND`:`ID`(上层)合成到 `ID2`(下层),结果写 `ID2`。
    //
    // `X/Y` 是**落点**(上层左上角在下层表面上的坐标),不是源区域 ——
    // 必须先于区域解析处理,否则 `X=0 Y=0`(语料存读档的缩略图合成)
    // 会被误判成 `gfx.imageop.region.partial` 整条跳过。
    //
    // 证据(REA 0.495):
    // - `MERGE`  `0x43b33c` / `MERGE2` `0x43b8ec`、XOR/AND 等 4 个同族
    //   执行体,都把 `X`/`Y` 当**目标落点**:`upper.width + X` 与下层宽比
    //   (越右置剪切位 8)、`upper.height + Y` 与下层高比(位 2)、`X<0`
    //   (位 4)、`Y<0`(位 1);
    // - 共享落点/裁剪设置 `FUN_0043b518`(0x43b518):目标起点
    //   `(clamp(X,0,·), clamp(Y,0,·))`,源起点 `(-X,-Y)` 截到 0,
    //   跨度为 `min(upper, lower-X/Y)` —— 与下面的求交循环同义。
    //
    // 脚本侧:`es_SPExec.yst` 先把差分帧 `SIZE` 裁成小表面,再
    // `CGACT[ID=sp.tmp ID2=<立绘缓冲> X=<部件坐标> Y=<部件坐标> MERGE=1]`。
    // 落点被忽略时口型/眨眼差分全部贴到画布 `(0,0)`(立绘左上角出现错位
    // 碎片)。手册本族无页,见 `DIV-GFX-086`。
    if image.action.is_layer_composite() {
        let dx = image.x.map_or(0, |v| v.round() as i64);
        let dy = image.y.map_or(0, |v| v.round() as i64);
        let src_layer_alpha = u32::from(image.source_alpha.clamp(0, 256) as u16);
        let dst_layer_alpha = u32::from(image.target_alpha.clamp(0, 256) as u16);
        let upper_sig = layer_source_sig(frame, &image.source, st, image.source_texture.as_ref());
        let lower_sig = if st.texture_overrides.contains_key(target) {
            if st.text_override_ids.contains(target) {
                None
            } else {
                st.override_sigs.get(target).copied()
            }
        } else {
            base_target_sig(frame, st, target, target_fallback, image.target_base.as_ref(), None)
        };
        let out_sig = lower_sig.zip(upper_sig).map(|(ls, us)| {
            derive_composite_sig(ls, us, image, dx, dy, src_layer_alpha, dst_layer_alpha)
        });
        if let Some(sig) = out_sig {
            if let Some((hit, meta)) = image_cache.get_by_sig(sig) {
                st.texture_overrides.insert(target.clone(), hit);
                st.override_meta.insert(target.clone(), meta);
                st.override_sigs.insert(target.clone(), sig);
                return Ok(());
            }
        }
        // 先解析上层；缺资产时不能取走下层已经合成的像素。
        // Zero-copy source resolution: borrows cached `Rc<Texture>` / snapshot directly.
        let upper = layer_image_ref(
            textures,
            snapshots,
            frame,
            &image.source,
            st,
            image.source_texture.as_ref(),
        )?;
        let upper_img = upper.as_image();
        let mut lower = match st.texture_overrides.remove(target) {
            Some(t) => Rc::try_unwrap(t).unwrap_or_else(|rc| (*rc).clone()),
            None => base_texture(textures, snapshots, frame, st, target, target_fallback, image.target_base.as_ref(), None)?,
        };
        // 层不透明度(`[层+0x80]`,0..256)作为独立乘数。REA 0.495:
        // - `MERGE`  `FUN_0043b33c`:`blend(dst, src, srcLayerAlpha, span)`
        // - `MERGE2` `FUN_0043b8ec`:`blend(dst, src, dstLayerAlpha, srcLayerAlpha, span)`
        // 即 `MERGE` **不吃下层的层 alpha**,`MERGE2` 两层都吃。
        match &image.action {
            ImageAction::Merge => crate::imagefilters::apply_merge_at_layers_rgba(
                &mut lower,
                upper_img.width,
                upper_img.height,
                upper_img.rgba,
                false,
                dx,
                dy,
                src_layer_alpha,
                256, // MERGE 不使用下层的层 alpha
            ),
            ImageAction::Merge2 => crate::imagefilters::apply_merge_at_layers_rgba(
                &mut lower,
                upper_img.width,
                upper_img.height,
                upper_img.rgba,
                true,
                dx,
                dy,
                src_layer_alpha,
                dst_layer_alpha,
            ),
            ImageAction::Other("xor") => crate::imagefilters::apply_bitwise_at_rgba(
                &mut lower,
                upper_img.width,
                upper_img.height,
                upper_img.rgba,
                true,
                dx,
                dy,
            ),
            ImageAction::Other("and") => crate::imagefilters::apply_bitwise_at_rgba(
                &mut lower,
                upper_img.width,
                upper_img.height,
                upper_img.rgba,
                false,
                dx,
                dy,
            ),
            // `CG[MID]`:REA `0x42a862..0x42a88c` 要求两层宽高相等,然后
            // 逐像素 `target.a = mask.r`(RGB 不动),并置 `+0x86=1`。
            ImageAction::Other("mask_alpha") => {
                if lower.width != upper_img.width || lower.height != upper_img.height {
                    return Err("gfx.mask.size.mismatch".to_string());
                }
                for i in 0..(lower.width as usize * lower.height as usize) {
                    lower.rgba[i * 4 + 3] = upper_img.rgba[i * 4];
                }
            }
            _ => return Err("gfx.imageop.unsupported".to_string()),
        }
        let meta = LazyMeta::new();
        let shared = Rc::new(lower);
        if let Some(sig) = out_sig {
            image_cache.insert_by_sig(sig, shared.clone(), meta.clone());
            st.override_sigs.insert(target.clone(), sig);
        } else {
            st.override_sigs.remove(target);
        }
        st.texture_overrides.insert(target.clone(), shared);
        st.override_meta.insert(target.clone(), meta);
        return Ok(());
    }
    // 软后端是**整数像素**参考实现(`scale_region` 逐 texel 重采样),区域
    // 在这里显式取整。产品路径(wgpu)保留浮点并用 UV 子矩形做亚像素采样
    // —— 精灵系统的位置小数部分正是靠那条路径才不抖。
    // 过渡族的 `X/Y` 是**落点**,不是源区域;`X2/Y2` 官方也不读
    // (`0x43bad0`/`0x43bca0` 只取 X/Y),因此不参与区域解析。
    let region = if matches!(
        &image.action,
        ImageAction::Other("transition" | "transition2")
    ) {
        None
    } else {
        match (image.x, image.y, image.x2, image.y2) {
            (Some(x), Some(y), Some(x2), Some(y2)) => Some((
                x.round() as i64,
                y.round() as i64,
                x2.round() as i64,
                y2.round() as i64,
            )),
            (None, None, None, None) => None,
            _ => return Err("gfx.imageop.region.partial".to_string()),
        }
    };
    if image.action.is_scale() {
        let (Some(dw), Some(dh)) = (image.sx, image.sy) else {
            return Err("gfx.imageop.size.missing".to_string());
        };
        // 缩放尺寸是浮点(实测 `SY=825.5`);`<= 0` 才是「无尺寸」。
        if dw <= 0.0 || dh <= 0.0 {
            return Ok(());
        }
        // 纹理像素只能是整数:四舍五入(与 `yu-gfx` 写层尺寸的口径一致)。
        let (dw, dh) = (dw.round() as u32, dh.round() as u32);
        let layer = st.find_layer(frame, &image.source);
        if layer.is_none() && image.source_texture.is_none() {
            return Err("gfx.copy.source.missing".to_string());
        }
        let op_sig = ImageOpSig::Size {
            bilinear: image.action.is_bilinear_scale(),
            width: dw,
            height: dh,
        };
        let src_sig = layer_source_sig(frame, &image.source, st, image.source_texture.as_ref());
        let fallback = image.source_texture.as_ref();
        let replaced = matches!(
            (layer, fallback),
            (Some(l), Some(fb)) if l.texture != *fb
        );
        let use_override = (!replaced || matches!(fallback, Some(TextureRef::Snapshot(_))))
            && st.texture_overrides.contains_key(&image.source)
            && !st.text_override_ids.contains(&image.source)
            && match fallback {
                Some(fb) => st
                    .override_bases
                    .get(&image.source)
                    .map_or(!replaced, |base| base == fb),
                None => true,
            };
        let direct_key = if use_override {
            None
        } else {
            let eff_texture = match (layer, fallback) {
                (Some(l), Some(fb)) if l.texture != *fb => Some(fb),
                (Some(l), _) => Some(&l.texture),
                (None, Some(fb)) => Some(fb),
                (None, None) => None,
            };
            let source_key = eff_texture.and_then(|tex| match tex {
                TextureRef::Asset(key) => Some(SizeSource::Asset(key.clone())),
                TextureRef::SolidBlack1x1 if layer.is_none_or(|l| l.fill.is_none()) => {
                    Some(SizeSource::Solid)
                }
                TextureRef::Snapshot(id) => Some(SizeSource::Snapshot(id.0)),
                TextureRef::Movie { asset, frame } => Some(SizeSource::Movie {
                    asset: asset.clone(),
                    frame: *frame,
                }),
                _ => None,
            });
            source_key.map(|source| ImageCacheKey {
                source,
                op: op_sig.clone(),
                region,
            })
        };
        if let Some(key) = &direct_key {
            if let Some((hit, meta)) = image_cache.get_direct(key) {
                st.texture_overrides.insert(target.clone(), hit);
                st.override_meta.insert(target.clone(), meta);
                if let Some(ss) = src_sig {
                    st.override_sigs
                        .insert(target.clone(), derive_scale_sig(ss, &op_sig, region));
                } else {
                    st.override_sigs.remove(target);
                }
                return Ok(());
            }
        } else if let Some(ss) = src_sig {
            if let Some((hit, meta)) = image_cache.get_derived(ss, &op_sig, region) {
                st.texture_overrides.insert(target.clone(), hit);
                st.override_meta.insert(target.clone(), meta);
                st.override_sigs
                    .insert(target.clone(), derive_scale_sig(ss, &op_sig, region));
                return Ok(());
            }
        }
        // Zero-copy source resolution: avoids cloning multi-MB RGBA buffers before scaling.
        let source = layer_image_ref(
            textures,
            snapshots,
            frame,
            &image.source,
            st,
            image.source_texture.as_ref(),
        )?;
        let is_full_identity = match region {
            None => true,
            Some((x0, y0, x1, y1)) => {
                let img = source.as_image();
                x0 == 0
                    && y0 == 0
                    && x1 + 1 == i64::from(img.width)
                    && y1 + 1 == i64::from(img.height)
                    && dw == img.width
                    && dh == img.height
            }
        };
        let shared = if is_full_identity {
            // 无区域(或精确 1:1 整图区域) = 整幅源无需重采样/拷贝,
            // 直接复用源纹理(`SPLTRBUF→SPLTR` 每帧一条曾占 ~14 ms)。
            source.into_shared_texture()
        } else {
            let bilinear = image.action.is_bilinear_scale();
            let cache_sig = src_sig.map(|ss| derive_scale_sig(ss, &op_sig, region));
            if let Some(defer_mode) = st.can_defer_size(frame, target, dw, dh) {
                let img = source.as_image();
                let is_1to1_crop = match region {
                    Some((x0, y0, x1, y1)) => {
                        (x1 - x0 + 1).max(1) == i64::from(dw)
                            && (y1 - y0 + 1).max(1) == i64::from(dh)
                    }
                    None => img.width == dw && img.height == dh,
                };
                let should_defer = match defer_mode {
                    DeferMode::Always => true,
                    DeferMode::OnFirstSight => {
                        is_1to1_crop
                            || !cache_sig
                                .is_some_and(|sig| st.prev_deferred_sigs.contains(&sig))
                    }
                };
                if should_defer {
                    if matches!(defer_mode, DeferMode::OnFirstSight) && !is_1to1_crop {
                        if let Some(sig) = cache_sig {
                            st.cur_deferred_sigs.insert(sig);
                        }
                    }
                    st.texture_overrides.remove(target);
                    st.override_meta.remove(target);
                    st.override_sigs.remove(target);
                    st.deferred_sizes.insert(
                        target.clone(),
                        DeferredSize {
                            source: source.into_deferred_source(),
                            dw,
                            dh,
                            region,
                            bilinear,
                        },
                    );
                    return Ok(());
                }
            }
            let img = source.as_image();
            Rc::new(yu_render_core::scale_region_rgba(
                img.width,
                img.height,
                img.rgba,
                dw,
                dh,
                region,
                bilinear,
            ))
        };
        let meta = LazyMeta::new();
        if let Some(key) = direct_key {
            image_cache.insert_direct(key, shared.clone(), meta.clone());
        } else if let Some(ss) = src_sig {
            image_cache.insert_derived(ss, op_sig.clone(), region, shared.clone(), meta.clone());
        }
        st.texture_overrides.insert(target.clone(), shared);
        st.override_meta.insert(target.clone(), meta);
        if let Some(ss) = src_sig {
            st.override_sigs
                .insert(target.clone(), derive_scale_sig(ss, &op_sig, region));
        } else {
            st.override_sigs.remove(target);
        }
        return Ok(());
    }
    // `REVERSE`/`HORIZONTAL`:整层像素变换,同样按“源身份 + 操作”缓存。
    // 脚本每帧重发同一条(配对 mask 每帧一次),缓存后帧内零像素工作。
    if matches!(
        image.action,
        ImageAction::Reverse | ImageAction::Horizontal | ImageAction::Vertical
    ) && region.is_none()
    {
        let sig = match image.action {
            ImageAction::Reverse => ImageOpSig::Reverse,
            ImageAction::Vertical => ImageOpSig::Vertical,
            _ => ImageOpSig::Horizontal,
        };
        let src_sig = layer_source_sig(frame, &image.source, st, image.source_texture.as_ref());
        let layer = st.find_layer(frame, &image.source);
        let fallback = image.source_texture.as_ref();
        let replaced = matches!(
            (layer, fallback),
            (Some(l), Some(fb)) if l.texture != *fb
        );
        let use_override = (!replaced || matches!(fallback, Some(TextureRef::Snapshot(_))))
            && st.texture_overrides.contains_key(&image.source)
            && !st.text_override_ids.contains(&image.source)
            && match fallback {
                Some(fb) => st
                    .override_bases
                    .get(&image.source)
                    .map_or(!replaced, |base| base == fb),
                None => true,
            };
        if use_override {
            if let Some(src) = st.texture_overrides.get(&image.source).cloned() {
                if let Some(ss) = src_sig {
                    if let Some((hit, meta)) = image_cache.get_derived(ss, &sig, None) {
                        st.texture_overrides.insert(target.clone(), hit);
                        st.override_meta.insert(target.clone(), meta);
                        st.override_sigs
                            .insert(target.clone(), derive_scale_sig(ss, &sig, None));
                        return Ok(());
                    }
                }
                let mut texture = (*src).clone();
                match image.action {
                    ImageAction::Reverse => apply_reverse(&mut texture),
                    ImageAction::Vertical => apply_vertical(&mut texture),
                    _ => apply_horizontal(&mut texture),
                }
                let meta = LazyMeta::new();
                let shared = Rc::new(texture);
                if let Some(ss) = src_sig {
                    image_cache.insert_derived(ss, sig.clone(), None, shared.clone(), meta.clone());
                    st.override_sigs
                        .insert(target.clone(), derive_scale_sig(ss, &sig, None));
                } else {
                    st.override_sigs.remove(target);
                }
                st.texture_overrides.insert(target.clone(), shared);
                st.override_meta.insert(target.clone(), meta);
                return Ok(());
            }
        }
        let eff_texture = match (layer, fallback) {
            (Some(l), Some(fb)) if l.texture != *fb => Some(fb),
            (Some(l), _) => Some(&l.texture),
            (None, Some(fb)) => Some(fb),
            (None, None) => None,
        };
        if let Some(tex) = eff_texture {
            let source_id = match tex {
                TextureRef::Asset(key) => Some(ImageSource::Asset(key.clone())),
                TextureRef::SolidBlack1x1 if layer.is_none_or(|l| l.fill.is_none()) => {
                    Some(ImageSource::Solid)
                }
                TextureRef::Snapshot(id) => Some(ImageSource::Snapshot(id.0)),
                TextureRef::Movie { asset, frame } => Some(ImageSource::Movie {
                    asset: asset.clone(),
                    frame: *frame,
                }),
                _ => None,
            };
            let key = source_id.map(|source| ImageCacheKey {
                source,
                op: sig.clone(),
                region: None,
            });
            if let Some(key) = &key {
                if let Some((hit, meta)) = image_cache.get_direct(key) {
                    st.texture_overrides.insert(target.clone(), hit);
                    st.override_meta.insert(target.clone(), meta);
                    if let Some(ss) = src_sig {
                        st.override_sigs
                            .insert(target.clone(), derive_scale_sig(ss, &sig, None));
                    } else {
                        st.override_sigs.remove(target);
                    }
                    return Ok(());
                }
            }
            let mut texture = base_texture(
                textures,
                snapshots,
                frame,
                st,
                target,
                target_fallback,
                image.target_base.as_ref(),
                None,
            )?;
            match image.action {
                ImageAction::Reverse => apply_reverse(&mut texture),
                ImageAction::Vertical => apply_vertical(&mut texture),
                _ => apply_horizontal(&mut texture),
            }
            let meta = LazyMeta::new();
            let shared = Rc::new(texture);
            if let Some(key) = key {
                image_cache.insert_direct(key, shared.clone(), meta.clone());
            }
            st.texture_overrides.insert(target.clone(), shared);
            st.override_meta.insert(target.clone(), meta);
            if let Some(ss) = src_sig {
                st.override_sigs
                    .insert(target.clone(), derive_scale_sig(ss, &sig, None));
            } else {
                st.override_sigs.remove(target);
            }
            return Ok(());
        }
    }
    // `TRANSITION`:两源线性插值写成目标层。源是 `image.source` /
    // `image.source2`,与「目标层旧像素」无关,因此不走下面的 in-place 路径。
    //
    // 无 `X/Y`(语料唯一形态)= 旧路径:整层 lerp、画布取 `to` 尺寸。
    // 带 `X/Y` 或 `TRANSITION2` = 官方落点形态:只写目标层求交矩形,
    // 矩形外保留目标旧像素(REA `FUN_0043b518`)。
    if matches!(&image.action, ImageAction::Other("transition"))
        && image.x.is_none()
        && image.y.is_none()
    {
        let from_id = &image.source;
        let to_id = image
            .source2
            .as_ref()
            .ok_or_else(|| "gfx.imageop.source.missing".to_string())?;
        let blend = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
        let from_sig = layer_source_sig(frame, from_id, st, image.source_texture.as_ref());
        let to_sig = layer_source_sig(frame, to_id, st, None);
        let out_sig = from_sig.zip(to_sig).map(|(fs, ts)| {
            let mut h = SigHasher::new(0x5452_4e30);
            h.u128(fs);
            h.u128(ts);
            h.i64(blend);
            h.finish()
        });
        if let Some(sig) = out_sig {
            if let Some((hit, meta)) = image_cache.get_by_sig(sig) {
                st.texture_overrides.insert(target.clone(), hit);
                st.override_meta.insert(target.clone(), meta);
                st.override_sigs.insert(target.clone(), sig);
                return Ok(());
            }
        }
        let from = layer_image_ref(
            textures,
            snapshots,
            frame,
            from_id,
            st,
            image.source_texture.as_ref(),
        )?;
        let to = layer_image_ref(textures, snapshots, frame, to_id, st, None)?;
        let from_img = from.as_image();
        let to_img = to.as_image();
        let blended = crate::imageop::blend_transition_rgba(
            from_img.width,
            from_img.height,
            from_img.rgba,
            to_img.width,
            to_img.height,
            to_img.rgba,
            blend,
        );
        let meta = LazyMeta::new();
        let shared = Rc::new(blended);
        if let Some(sig) = out_sig {
            image_cache.insert_by_sig(sig, shared.clone(), meta.clone());
            st.override_sigs.insert(target.clone(), sig);
        } else {
            st.override_sigs.remove(target);
        }
        st.texture_overrides.insert(target.clone(), shared);
        st.override_meta.insert(target.clone(), meta);
        return Ok(());
    }
    if matches!(
        &image.action,
        ImageAction::Other("transition" | "transition2")
    ) {
        let from_id = &image.source;
        let to_id = image
            .source2
            .as_ref()
            .ok_or_else(|| "gfx.imageop.source.missing".to_string())?;
        let is_t2 = matches!(&image.action, ImageAction::Other("transition2"));
        let mask_id = if is_t2 {
            Some(
                image
                    .source3
                    .as_ref()
                    .ok_or_else(|| "gfx.imageop.source.missing".to_string())?,
            )
        } else {
            None
        };
        let dx = image.x.map_or(0, |v| v.round() as i64);
        let dy = image.y.map_or(0, |v| v.round() as i64);
        let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
        let set2 = image.set2.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
        let from_sig = layer_source_sig(frame, from_id, st, image.source_texture.as_ref());
        let to_sig = layer_source_sig(frame, to_id, st, None);
        let base_sig = if st.texture_overrides.contains_key(target) {
            if st.text_override_ids.contains(target) {
                None
            } else {
                st.override_sigs.get(target).copied()
            }
        } else {
            base_target_sig(frame, st, target, target_fallback, image.target_base.as_ref(), None)
        };
        let mask_sig = match mask_id {
            Some(mid) => layer_source_sig(frame, mid, st, None).map(Some),
            None => Some(None),
        };
        let out_sig = match (base_sig, from_sig, to_sig, mask_sig) {
            (Some(bs), Some(fs), Some(ts), Some(ms)) => {
                let mut h = SigHasher::new(0x5452_4e32);
                h.byte(u8::from(is_t2));
                h.u128(bs);
                h.u128(fs);
                h.u128(ts);
                if let Some(m) = ms {
                    h.byte(1);
                    h.u128(m);
                } else {
                    h.byte(0);
                }
                h.i64(dx);
                h.i64(dy);
                h.i64(set);
                h.i64(set2);
                Some(h.finish())
            }
            _ => None,
        };
        if let Some(sig) = out_sig {
            if let Some((hit, meta)) = image_cache.get_by_sig(sig) {
                st.texture_overrides.insert(target.clone(), hit);
                st.override_meta.insert(target.clone(), meta);
                st.override_sigs.insert(target.clone(), sig);
                return Ok(());
            }
        }
        let from = layer_image_ref(
            textures,
            snapshots,
            frame,
            from_id,
            st,
            image.source_texture.as_ref(),
        )?;
        let to = layer_image_ref(textures, snapshots, frame, to_id, st, None)?;
        let mask = match mask_id {
            // Missing/corrupt transition2 rule mask degrades cleanly to linear
            // cross-fade instead of skipping the op and freezing the target layer.
            Some(mid) => layer_image_ref(textures, snapshots, frame, mid, st, None).ok(),
            None => None,
        };
        // 目标底面:官方只写求交矩形,矩形外必须是目标旧像素。目标也是源
        // (自过渡)时不能摘掉 override,否则源读到的不是当前表面。
        let target_is_source =
            target == from_id || target == to_id || mask_id.is_some_and(|id| target == id);
        let base = if target_is_source {
            match st.texture_overrides.get(target) {
                Some(texture) => (**texture).clone(),
                None => base_texture(textures, snapshots, frame, st, target, target_fallback, image.target_base.as_ref(), None)?,
            }
        } else {
            match st.texture_overrides.remove(target) {
                Some(texture) => {
                    Rc::try_unwrap(texture).unwrap_or_else(|rc| (*rc).clone())
                }
                None => base_texture(textures, snapshots, frame, st, target, target_fallback, image.target_base.as_ref(), None)?,
            }
        };
        let from_img = from.as_image();
        let to_img = to.as_image();
        let out = if let Some(mask) = &mask {
            let mask_img = mask.as_image();
            crate::imageop::transition2_into_rgba(
                base,
                from_img.width,
                from_img.height,
                from_img.rgba,
                to_img.width,
                to_img.height,
                to_img.rgba,
                mask_img.width,
                mask_img.height,
                mask_img.rgba,
                dx,
                dy,
                set,
                set2,
            )
        } else {
            crate::imageop::transition_into_rgba(
                base,
                from_img.width,
                from_img.height,
                from_img.rgba,
                to_img.width,
                to_img.height,
                to_img.rgba,
                dx,
                dy,
                set,
            )
        };
        let meta = LazyMeta::new();
        let shared = Rc::new(out);
        if let Some(sig) = out_sig {
            image_cache.insert_by_sig(sig, shared.clone(), meta.clone());
            st.override_sigs.insert(target.clone(), sig);
        } else {
            st.override_sigs.remove(target);
        }
        st.texture_overrides.insert(target.clone(), shared);
        st.override_meta.insert(target.clone(), meta);
        return Ok(());
    }
    // (MERGE/MERGE2/XOR/AND 在函数入口已按绘制偏移处理,不会走到这里。)
    //
    // `ID2` 原地滤镜(源 != 目标):官方读**源层**像素、写目标层。旧实现
    // 一律从目标基面开始 ⇒ 0.290 标题 logo 的
    // `ROTATION ID=LOGO.BUF ID2=LOGO.1` 旋转的是空白目标,中间的漩涡丢失。
    let filter_from_source = image
        .target
        .as_ref()
        .is_some_and(|t| t != &image.source)
        && image.action.is_in_place_filter();
    let input_sig = if filter_from_source {
        if st.texture_overrides.contains_key(&image.source) {
            if st.text_override_ids.contains(&image.source) {
                None
            } else {
                st.override_sigs.get(&image.source).copied()
            }
        } else {
            base_target_sig(
                frame,
                st,
                &image.source,
                image.source_texture.as_ref(),
                None,
                image.resize_base,
            )
        }
    } else if st.texture_overrides.contains_key(target) {
        if st.text_override_ids.contains(target) {
            None
        } else {
            st.override_sigs.get(target).copied()
        }
    } else {
        base_target_sig(
            frame,
            st,
            target,
            target_fallback,
            image.target_base.as_ref(),
            image.resize_base,
        )
    };
    let is_diffusion = matches!(image.action, ImageAction::Other("diffusion"));
    let out_sig = (!is_diffusion)
        .then(|| input_sig.map(|sig| derive_filter_sig(sig, image, region)))
        .flatten();
    if let Some(sig) = out_sig {
        if let Some((hit, meta)) = image_cache.get_by_sig(sig) {
            st.texture_overrides.insert(target.clone(), hit);
            st.override_meta.insert(target.clone(), meta);
            st.override_sigs.insert(target.clone(), sig);
            return Ok(());
        }
    }
    let mut texture = if filter_from_source {
        match st.texture_overrides.get(&image.source) {
            Some(texture) => (**texture).clone(),
            None => base_texture(
                textures,
                snapshots,
                frame,
                st,
                &image.source,
                image.source_texture.as_ref(),
                None,
                image.resize_base,
            )?,
        }
    } else {
        match st.texture_overrides.remove(target) {
            Some(texture) => Rc::try_unwrap(texture).unwrap_or_else(|rc| (*rc).clone()),
            None => base_texture(
                textures,
                snapshots,
                frame,
                st,
                target,
                target_fallback,
                image.target_base.as_ref(),
                image.resize_base,
            )?,
        }
    };
    match image.action {
        ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3 => {
            let Some(set) = image.set.as_ref().and_then(|v| v.as_int()) else {
                return Err("gfx.imageop.set.missing".to_string());
            };
            apply_rect_paint(&mut texture, image.action.clone(), set, region)?;
        }
        ImageAction::Reverse => {
            if region.is_some() {
                return Err("gfx.imageop.region.unsupported".to_string());
            }
            apply_reverse(&mut texture);
        }
        ImageAction::Horizontal => {
            if region.is_some() {
                return Err("gfx.imageop.region.unsupported".to_string());
            }
            apply_horizontal(&mut texture);
        }
        ImageAction::Vertical => {
            if region.is_some() {
                return Err("gfx.imageop.region.unsupported".to_string());
            }
            apply_vertical(&mut texture);
        }
        ImageAction::Resize => {
            // RESIZE 的 X/Y/X2/Y2 是四边相对扩缩量(不是源区域),
            // 因此走专用路径:上面统一解析出的 `region` 只对区域类动作有意义。
            let (x, y, x2, y2) = (
                image.x.unwrap_or(0.0).round() as i64,
                image.y.unwrap_or(0.0).round() as i64,
                image.x2.unwrap_or(0.0).round() as i64,
                image.y2.unwrap_or(0.0).round() as i64,
            );
            apply_resize(&mut texture, x, y, x2, y2)?;
        }
        ImageAction::Trim => {
            // 官方 0.495 `FUN_0043c539` 调用点:SET 缺失时值槽为 0
            // (0x42c998..0x42c9b6),掩码 0 = 四边都不裁。缺省 0 不是错误。
            let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            apply_trim(&mut texture, set);
        }
        ImageAction::Other("meido") => {
            let Some(set) = image.set.as_ref().and_then(|v| v.as_int()) else {
                return Err("gfx.imageop.set.missing".to_string());
            };
            apply_meido(&mut texture, set);
        }
        ImageAction::Rotation => {
            let deg = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            crate::imagefilters::apply_rotation(&mut texture, deg);
        }
        ImageAction::Other(
            name @ ("saido" | "akarusa" | "mono" | "mosaic" | "blur" | "diffusion" | "whirlpool"
            | "raster" | "raster2" | "raster3" | "blur2" | "blur3" | "blur4" | "blur5"
            | "blur6" | "rotation2"),
        ) => {
            let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            let set2 = image.set2.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            match name {
                "saido" => crate::imagefilters::apply_saido(&mut texture, set),
                "akarusa" => crate::imagefilters::apply_akarusa(&mut texture, set),
                "mono" => crate::imagefilters::apply_mono(&mut texture, set),
                "mosaic" => crate::imagefilters::apply_mosaic(&mut texture, set),
                // 官方半径 = `max(1, SET)`(六个变体 prologue 一致):`SET=0`
                // 也按半径 1 模糊,不是"不模糊"。
                // `BLUR`/`BLUR4` 都是 H→V 两遍盒式(两种实现、同一像素结果);
                // `BLUR2` 只有水平遍、`BLUR3` 只有垂直遍;
                // `BLUR5` 恒为 alpha-only 遮罩(RGB 归零),`BLUR6` 按层
                // `[+0x86]`(`image.alpha_aware`)二选一 —— 这五条已逐个
                // 反编译取证(`FUN_0043265c`/`432e58`/`433718`/`434748`/
                // `434b7c`),不再是"按同族猜"。
                "blur" | "blur4" => {
                    crate::imagefilters::apply_blur(&mut texture, set.max(1), image.alpha_aware);
                }
                "blur2" => {
                    crate::imagefilters::apply_blur_h(&mut texture, set.max(1), image.alpha_aware)
                }
                "blur3" => {
                    crate::imagefilters::apply_blur_v(&mut texture, set.max(1), image.alpha_aware)
                }
                "blur5" => crate::imagefilters::apply_blur_alpha_mask(&mut texture, set.max(1)),
                "blur6" => {
                    if image.alpha_aware {
                        crate::imagefilters::apply_blur_alpha_mask(&mut texture, set.max(1))
                    } else {
                        crate::imagefilters::apply_blur(&mut texture, set.max(1), false)
                    }
                }
                "diffusion" => {
                    crate::imagefilters::apply_diffusion(&mut texture, set, st.diffusion_seed)
                }
                "whirlpool" => crate::imagefilters::apply_whirlpool(&mut texture, set),
                // `RASTER` 族:`SET` = 位移幅度、`SET2` = 相位(不是"带宽/进度")。
                // `RASTER` = 只有水平(正弦按行)、`RASTER2` = 只有垂直(余弦按列)、
                // `RASTER3` = 两者(REA `FUN_0042f809` 的 0x15/0x16 内联支 +
                // `FUN_00431658` 的 variant 1/2/3)。
                "raster" => crate::imagefilters::apply_raster(
                    &mut texture,
                    set,
                    set2,
                    crate::imagefilters::RasterAxis::Horizontal,
                ),
                "raster2" => crate::imagefilters::apply_raster(
                    &mut texture,
                    set,
                    set2,
                    crate::imagefilters::RasterAxis::Vertical,
                ),
                "raster3" => crate::imagefilters::apply_raster(
                    &mut texture,
                    set,
                    set2,
                    crate::imagefilters::RasterAxis::Both,
                ),
                // `ROTATION2` 无手册页:按 ROTATION 同族(SET 为度)。
                "rotation2" => crate::imagefilters::apply_rotation(&mut texture, set),
                _ => return Err("gfx.imageop.unsupported".to_string()),
            }
        }
        ImageAction::Other("sepia") => crate::imagefilters::apply_sepia(&mut texture),
        ImageAction::Other("gradation1") => {
            let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            let set2 = image.set2.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            crate::imagefilters::apply_gradation(
                &mut texture,
                1,
                set,
                set2,
                image.x,
                image.y,
                image.x2,
                image.y2,
            );
        }
        ImageAction::Other("gradation2") => {
            let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            let set2 = image.set2.as_ref().and_then(|v| v.as_int()).unwrap_or(0);
            crate::imagefilters::apply_gradation(
                &mut texture,
                2,
                set,
                set2,
                image.x,
                image.y,
                image.x2,
                image.y2,
            );
        }
        ImageAction::Other("gradation_noop") => {}
        _ => return Err("gfx.imageop.unsupported".to_string()),
    }
    let meta = LazyMeta::new();
    let shared = Rc::new(texture);
    if let Some(sig) = out_sig {
        image_cache.insert_by_sig(sig, shared.clone(), meta.clone());
        st.override_sigs.insert(target.clone(), sig);
    } else {
        st.override_sigs.remove(target);
    }
    st.texture_overrides.insert(target.clone(), shared);
    st.override_meta.insert(target.clone(), meta);
    Ok(())
}

/// 执行一次 COPY/COPY2。
///
/// 语义(EVID-T-11/T-12):
/// - 源 = 命令执行时的当前状态:图层取当前基图/快照,组取当前子层合成;
/// - 区域 `X/Y/X2/Y2` 是**源**纹理坐标、含端点;裁剪块写到目标 `(0,0)`;
/// - 无区域 = 整图复制;目标表面尺寸 = 目标层显式尺寸,否则取快照尺寸;
/// - 同一 `CopyId` 只捕获一次(快照在目标层存活期间冻结)。
#[allow(clippy::too_many_arguments)]
fn apply_copy_op(
    textures: &mut TextureStore,
    snapshots: &mut Snapshots,
    frame: &CompositorFrame,
    pass_target: &LayerId,
    copy: &CopyOp,
    st: &mut RenderState,
    last_screen: Option<&Arc<Surface>>,
) -> Result<(), String> {
    if &copy.dest != pass_target {
        return Err("gfx.copy.target.mismatch".to_string());
    }
    if snapshots.contains_key(&copy.id) {
        // 已捕获:快照冻结,不再从当前状态重算。
        return Ok(());
    }
    // `COPY ID=:/W0/` 读**该命令执行时**的窗口画面,不是上一呈现帧:
    // ERIS 的 `es.CGTSS`(拍旧屏)→ 隐藏 UI → `es.CGSSS`(拍隐藏后的屏)
    // 在同一帧内完成,随后 `es.SS.FADE` 让第一张淡出,形成「旧屏 → 新屏」
    // 的交叉叠化。若两次都取上一帧,淡出目标与底下那张完全相同,画面
    // 不会变化(消去/菜单无法隐藏)。gfx 在复制命令处记录了命令时刻的
    // 绘制契约(`CompositorFrame::screen_snapshots`),这里按它合成。
    //
    // **首帧没有快照/后缓冲**(DIV-GFX-051):D3D9 设备创建后后缓冲即存在,
    // 内容是初始化清屏色;主组已直绘,因此回退用 `frame.clear` 合成一张
    // 视口大小的初值——与“官方首帧截图 = 启动黑屏”一致,而不是报
    // `offscreen_missing` 跳过。
    enum CopySrc {
        Owned(Surface),
        Shared(Arc<Surface>),
    }
    impl CopySrc {
        fn as_ref(&self) -> &Surface {
            match self {
                CopySrc::Owned(s) => s,
                CopySrc::Shared(s) => s.as_ref(),
            }
        }
        fn into_arc(self) -> Arc<Surface> {
            match self {
                CopySrc::Owned(s) => Arc::new(s),
                CopySrc::Shared(s) => s,
            }
        }
    }
    let source = match &copy.source {
        // `Screen` 是**类型化**的屏幕源（gfx 在 COPY 命令处定型）：
        // 命令时刻有快照契约则合成快照，否则读上次呈现帧；首帧回退清屏色。
        CopySource::Screen(_) => {
            if let Some(snapshot) = frame.screen_snapshots.get(&copy.id) {
                CopySrc::Owned(compose_screen_snapshot(
                    textures, snapshots, frame, snapshot, st,
                )?)
            } else {
                match last_screen {
                    Some(surface) => CopySrc::Shared(Arc::clone(surface)),
                    None => CopySrc::Owned(Surface::new(
                        frame.viewport.width,
                        frame.viewport.height,
                        frame.clear.rgba,
                    )),
                }
            }
        }
        CopySource::Group(id) => CopySrc::Owned(compose_group(textures, snapshots, frame, id, st)?),
        CopySource::Layer(_) if copy.has_frozen_empty_source() => {
            CopySrc::Owned(Surface::new(1, 1, SOLID_EMPTY))
        }
        CopySource::Layer(id) => {
            if copy.texts.is_empty() {
                // Zero-copy fast path when copying directly from an existing frozen snapshot.
                let layer = st.find_layer(frame, id);
                let fallback = copy.source_texture.as_ref();
                let replaced = matches!(
                    (layer, fallback),
                    (Some(layer), Some(fallback)) if layer.texture != *fallback
                );
                let has_non_text_override = (!replaced
                    || matches!(fallback, Some(TextureRef::Snapshot(_))))
                    && st.texture_overrides.contains_key(id)
                    && !st.text_override_ids.contains(id)
                    && match fallback {
                        Some(fb) => st
                            .override_bases
                            .get(id)
                            .map_or(!replaced, |base| base == fb),
                        None => true,
                    };
                let eff_tex = match (layer, fallback) {
                    (Some(l), Some(fb)) if l.texture != *fb => Some(fb),
                    (Some(l), _) => Some(&l.texture),
                    (None, Some(fb)) => Some(fb),
                    (None, None) => None,
                };
                if !has_non_text_override {
                    if let Some(TextureRef::Snapshot(src_copy_id)) = eff_tex {
                        if let Some(shared) = snapshots.get(src_copy_id) {
                            CopySrc::Shared(Arc::clone(shared))
                        } else {
                            return Err("gfx.copy.source.snapshot_missing".to_string());
                        }
                    } else {
                        let surface = match layer_surface(
                            textures,
                            snapshots,
                            frame,
                            id,
                            st,
                            copy.source_texture.as_ref(),
                        ) {
                            Err(reason)
                                if copy.blank_if_source_missing
                                    && matches!(copy.source_texture, Some(TextureRef::Asset(_)))
                                    && reason == yu_render_core::texture::code::MISSING =>
                            {
                                Surface::new(1, 1, SOLID_EMPTY)
                            }
                            result => result?,
                        };
                        CopySrc::Owned(surface)
                    }
                } else {
                    let surface = layer_surface(
                        textures,
                        snapshots,
                        frame,
                        id,
                        st,
                        copy.source_texture.as_ref(),
                    )?;
                    CopySrc::Owned(surface)
                }
            } else {
                let mut surface = match layer_surface(
                    textures,
                    snapshots,
                    frame,
                    id,
                    st,
                    copy.source_texture.as_ref(),
                ) {
                    Err(reason)
                        if copy.blank_if_source_missing
                            && copy.texts.is_empty()
                            && matches!(copy.source_texture, Some(TextureRef::Asset(_)))
                            && reason == yu_render_core::texture::code::MISSING =>
                    {
                        Surface::new(1, 1, SOLID_EMPTY)
                    }
                    result => result?,
                };
                compose_copy_texts(textures, &mut surface, copy, st);
                CopySrc::Owned(surface)
            }
        }
    };
    let src_ref = source.as_ref();
    // 表面尺寸 = 源表面(区域只决定复制哪一块),**不看**目标层的显示尺寸。
    //
    // 证据:官方 COPY 替换目标表面(尺寸随源);`CG`/`CGACT` 的尺寸只是
    // 绘制拉伸。语料 `es_SaveLoad` 的缩略图链:COPY2 800×600 → `SIZE2`
    // 缩到 100×75;若按目标层当时的显示尺寸(100×75)裁剪,只会截到画面
    // 左上角(实测整张缩略图变黑)。
    let (x0, y0, x1, y1) = copy.region.resolve(src_ref.width, src_ref.height);
    // 局部复制(EVID-T-11 “裁剪块写到目标 (0,0),其余清空”)的**图层源**
    // 目标表面仍是源表面尺寸:区域外像素清空,而不是把区域缩放到目标层。
    // 组源(主窗口截屏)保持区域尺寸,避免改变既有截图裁剪语义。
    //
    // 反例(2026-11-05 商業包 環境設定):按钮状态层由 `CG[FILE=""]` 建立、
    // `COPY2 X=36 X2=53` 取 18×18 状态标,随后 `SIZE` 按按钮尺寸 50×18
    // 裁剪 `X=0 X2=50`。若快照只有 18×18,`SIZE` 会把状态标横向拉伸
    // ≈2.8 倍,盖住背景图里烤好的 “on/off” 标签(红框症状)。
    // 保留 54×18 源表面后,区域标落在 (0,0),`SIZE` 只是 51→50 的
    // 近似无缩放裁剪。
    let layer_source = matches!(copy.source, yu_gfx::CopySource::Layer(_));
    let (width, height) = if layer_source {
        (src_ref.width, src_ref.height)
    } else {
        let region_w = (x1 - x0 + 1).max(0) as u32;
        let region_h = (y1 - y0 + 1).max(0) as u32;
        if region_w > 0 && region_h > 0 {
            (region_w, region_h)
        } else {
            (src_ref.width, src_ref.height)
        }
    };
    let full_copy = x0 == 0
        && y0 == 0
        && x1 + 1 == i64::from(src_ref.width)
        && y1 + 1 == i64::from(src_ref.height)
        && width == src_ref.width
        && height == src_ref.height
        && src_ref.rgba.len() == (width as usize).saturating_mul(height as usize).saturating_mul(4);
    let surface = if full_copy {
        source.into_arc()
    } else {
        let mut surface = Surface::new(width, height, [0, 0, 0, 0]);
        blit(src_ref, &mut surface, x0, y0, x1, y1);
        Arc::new(surface)
    };
    st.snapshot_meta.remove(&copy.id);
    snapshots.insert(copy.id, surface);
    Ok(())
}

/// 在 COPY 源面上合成命令时刻冻结的文本(DIV-GFX-058:官方 `CGACT[TEXT]`
/// 写层表面,COPY 天然携带已画文本)。
fn compose_copy_texts(
    textures: &mut TextureStore,
    surface: &mut Surface,
    copy: &CopyOp,
    st: &mut RenderState,
) {
    let base = Texture {
        width: surface.width,
        height: surface.height,
        rgba: std::mem::take(&mut surface.rgba),
    };
    let refs: Vec<&TextDraw> = copy.texts.iter().collect();
    let images = text_images_for_draws(textures, &refs);
    let (composed, stats) = st
        .text
        .compose_layer_assets(&base, &copy.texts, None, &images);
    merge_text_stats(&mut st.report, stats);
    if let Some(texture) = composed {
        surface.width = texture.width;
        surface.height = texture.height;
        surface.rgba = texture.rgba;
    } else {
        surface.rgba = base.rgba;
    }
}

/// 把 `src` 的矩形(含端点)写到 `dst` 的 `(0,0)`;越界裁剪。
///
/// 快照 CPU 镜像的构造(wgpu 端 DIV-GFX-058)复用同一裁剪规则。

/// 组源:按当前子层状态重绘组的离屏内容(EVID-T-12 的“命令执行时当前状态”)。
/// 合成命令时刻的主窗口屏幕快照(`COPY2 ID=:/W0/`)。
///
/// 快照自带命令时刻的图层表、组离屏 pass 与屏幕 pass;这里用一份临时
/// `CompositorFrame` 走与正常帧相同的 `draw_op` 路径。组 pass 先画进临时
/// `offscreens`(不进报告),再画屏幕 pass —— 与正常帧的 pass 顺序一致。
/// 临时合成对文本/加工缓存的影响全部回滚,不改变本帧随后真实绘制的状态。
fn compose_screen_snapshot(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    snapshot: &ScreenSnapshot,
    st: &mut RenderState,
) -> Result<Surface, String> {
    let mut snap_frame = CompositorFrame::new(frame.frame, frame.viewport);
    snap_frame.dx_mode = frame.dx_mode;
    snap_frame.clear = frame.clear;
    snap_frame.color_space = frame.color_space;
    snap_frame.filter = frame.filter;
    snap_frame.image_probe_order = frame.image_probe_order.clone();
    snap_frame.layers = snapshot.layers.clone();
    snap_frame.passes = snapshot.passes.clone();
    snap_frame.text_draws = snapshot.text_draws.clone();
    snap_frame.text_revisions = snapshot.text_revisions.clone();
    snap_frame.text_layout = snapshot.text_layout.clone();

    // 临时合成的副作用隔离:真实帧随后还要按最终状态绘制。
    let saved_offscreens = std::mem::take(&mut st.offscreens);
    let saved_overrides = std::mem::take(&mut st.texture_overrides);
    let saved_deferred = std::mem::take(&mut st.deferred_sizes);
    let saved_meta = std::mem::take(&mut st.override_meta);
    let saved_bases = std::mem::take(&mut st.override_bases);
    let saved_sigs = std::mem::take(&mut st.override_sigs);
    let saved_text_ids = std::mem::take(&mut st.text_override_ids);
    let saved_composed = std::mem::take(&mut st.text_composed);
    let saved_text_targets = std::mem::replace(
        &mut st.text_targets,
        collect_text_targets(&snap_frame),
    );
    let saved_layer_index = std::mem::replace(
        &mut st.layer_index,
        build_layer_index(&snap_frame),
    );
    let saved_report = st.report.clone();
    let saved_skipped = st.skipped.clone();
    // 快照必须携带**命令时刻已经加工**的层像素(官方 COPY 读层表面
    // `+0x90`,RECTPAINT/MERGE 结果已经写入)。旧实现把 `texture_overrides`
    // 整表 take 走,快照里的加工层退回基图:soft 实测 RECTPAINT 红色层在
    // `COPY2 :/W0/` 后仍显示蓝色原图。这里只把快照层的加工结果临时放回
    // `st`(同名层已换图的结果丢弃),合成后整体还原真实帧状态。
    let keep_for_snapshot = |id: &LayerId| -> bool {
        let Some(snap_layer) = snapshot.layers.iter().find(|layer| &layer.id == id) else {
            return false;
        };
        !frame
            .layers
            .iter()
            .find(|live| &live.id == id)
            .is_some_and(|live| live.texture != snap_layer.texture)
    };
    st.texture_overrides = saved_overrides
        .iter()
        .filter(|(id, _)| keep_for_snapshot(id))
        .map(|(id, texture)| (id.clone(), texture.clone()))
        .collect();
    st.override_meta = saved_meta
        .iter()
        .filter(|(id, _)| keep_for_snapshot(id))
        .map(|(id, meta)| (id.clone(), meta.clone()))
        .collect();
    st.override_bases = saved_bases
        .iter()
        .filter(|(id, _)| keep_for_snapshot(id))
        .map(|(id, base)| (id.clone(), base.clone()))
        .collect();

    let result = (|| {
        for pass in &snap_frame.passes {
            let PassTarget::Offscreen(id) = &pass.target else {
                continue;
            };
            let (width, height) = group_surface_size(&snap_frame, id);
            if width == 0 || height == 0 {
                continue;
            }
            let clear = pass.clear.unwrap_or(Clear::explicit([0, 0, 0, 0]));
            let mut surface = Surface::new(width, height, clear.rgba);
            for op in &pass.ops {
                draw_op(textures, snapshots, &snap_frame, op, &mut surface, st);
            }
            st.offscreens.insert(id.clone(), surface);
        }
        let screen_pass = snap_frame
            .passes
            .iter()
            .find(|pass| matches!(pass.target, PassTarget::Screen))
            .ok_or_else(|| "gfx.copy.screen_snapshot.pass_missing".to_string())?;
        let mut surface = Surface::new(
            frame.viewport.width,
            frame.viewport.height,
            frame.clear.rgba,
        );
        for op in &screen_pass.ops {
            draw_op(textures, snapshots, &snap_frame, op, &mut surface, st);
        }
        Ok(surface)
    })();

    st.offscreens = saved_offscreens;
    st.texture_overrides = saved_overrides;
    st.deferred_sizes = saved_deferred;
    st.override_meta = saved_meta;
    st.override_bases = saved_bases;
    st.override_sigs = saved_sigs;
    st.text_override_ids = saved_text_ids;
    st.text_composed = saved_composed;
    st.text_targets = saved_text_targets;
    st.layer_index = saved_layer_index;
    st.report = saved_report;
    st.skipped = saved_skipped;
    result
}

fn compose_group(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    id: &LayerId,
    st: &mut RenderState,
) -> Result<Surface, String> {
    if let Some(surface) = st.offscreens.get(id) {
        return Ok(surface.clone());
    }
    let pass = frame
        .passes
        .iter()
        .find(|pass| matches!(&pass.target, PassTarget::Offscreen(target) if target == id))
        .ok_or_else(|| "gfx.copy.source.offscreen_missing".to_string())?;
    let (width, height) = group_surface_size(frame, id);
    if width == 0 || height == 0 {
        return Err("group.size.zero".to_string());
    }
    let clear = pass.clear.unwrap_or(Clear::explicit([0, 0, 0, 0]));
    let mut surface = Surface::new(width, height, clear.rgba);
    // 这是为 COPY 复用组内容而提前重绘(EVID-T-12:复制取命令执行时状态),
    // 不是 CompositorFrame 的独立 pass:该组的 offscreen pass 稍后仍会被
    // 正常绘制并计一次数。若把这次重绘也计入报告,soft 的 ops_total 会比
    // wgpu 多出组内 op 数(两端报告必须逐字段一致)。因此只保留像素/覆盖
    // 纹理副作用,报告计数与跳过聚合回滚。
    let report = st.report.clone();
    let skipped = st.skipped.clone();
    for op in &pass.ops {
        draw_op(textures, snapshots, frame, op, &mut surface, st);
    }
    st.report = report;
    st.skipped = skipped;
    Ok(surface)
}

/// `CG[FILE=""]` 符号表面作为**像素运算源**时的当前实色(`RECTPAINT*` 结果),
/// 按 `SX/SY` 铺开。
///
/// 没有 `fill` 时用**四个字节全 0** — 官方 `FILE=""` 的空串分支把 1×1
/// 新缓冲四字节全写 0(REA `0x40c5f8`),`CGACT SIZE/COPY/MERGE` 读的就是
/// 这份像素。**直接绘制**同一张 1×1 则按手册呈现为黑(`SOLID_BLACK_PX`,
/// 见 `draw_layer`),两者用途不同,不能共用一个默认值。
fn solid_fill_texture(layer: Option<&Layer>) -> Texture {
    solid_fill_texture_with(
        layer.and_then(|layer| layer.fill),
        layer
            .and_then(|layer| layer.image_size())
            .map(|size| (size.width, size.height)),
    )
}

/// 实色符号表面的最终构造:像素与尺寸都可来自命令时刻快照。
///
/// `RESIZE` 回放必须用**命令时刻**的基数(`ImageOp::resize_base`),不能用
/// 已更新后的图层矩形:1×1 符号表面若按最终矩形铺开,后端会把增量再加
/// 一遍。其余调用按目标层命令时刻的显式尺寸铺开。
fn solid_fill_texture_with(fill: Option<[u8; 4]>, size: Option<(u32, u32)>) -> Texture {
    let px = fill.unwrap_or(SOLID_EMPTY);
    match size {
        Some((width, height)) if width > 0 && height > 0 => {
            let pixels = (width as usize).saturating_mul(height as usize);
            Texture {
                width,
                height,
                rgba: yu_render_core::alloc_filled_rgba(pixels, px),
            }
        }
        _ => Texture {
            width: 1,
            height: 1,
            rgba: px.to_vec(),
        },
    }
}

/// 图层源:当前基图(帧内加工副本优先)。
///
/// 源层可能已被 `CGEND` 删除(`DIV-GFX-053`),或者同名层被后续 `CG[X]`
/// **重建**成空纹理(`_CGTMP999` 的预览链):两种情况下命令时刻的
/// `source_texture` 才是官方 COPY 真正读到的像素。活层纹理与命令时刻
/// 不一致(或被清空)时一律回退到它,否则快照会拿到 `None` 而整条
/// `COPY2 → CGEND → MERGE` 链丢图(2026-11-01 CG 预览实测)。
fn layer_surface(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    id: &LayerId,
    st: &mut RenderState,
    fallback: Option<&TextureRef>,
) -> Result<Surface, String> {
    let layer = st.find_layer(frame, id);
    // 活层被重建/换图 ⇒ 当前纹理不是命令时刻那一份,不能再用本帧加工
    // 结果(那是新层的像素),直接按命令时刻基图重放。
    let replaced = matches!(
        (layer, fallback),
        (Some(layer), Some(fallback)) if layer.texture != *fallback
    );
    // 文本覆盖纹理不作为 COPY 源(DIV-GFX-058):快照面 = 基图(+图像加工)
    // + `copy.texts` 在命令时刻冻结的文本,不带帧末实时文本。
    // 旧 COPY 快照上的加工可能刚按序重放；只接受同一快照的加工结果。
    if !replaced || matches!(fallback, Some(TextureRef::Snapshot(_))) {
        if let Some(texture) = st
            .texture_overrides
            .get(id)
            .filter(|_| !st.text_override_ids.contains(id))
        {
            let provenance_ok = match fallback {
                Some(fallback) => st.override_bases.get(id).map_or(!replaced, |base| base == fallback),
                None => true,
            };
            if provenance_ok {
                return Ok(Surface::from_texture(texture));
            }
        }
    }
    let texture = match (layer, fallback) {
        // 命令时刻纹理与活层不一致 ⇒ 用命令时刻的。
        (Some(layer), Some(fallback)) if layer.texture != *fallback => fallback,
        (Some(layer), _) => &layer.texture,
        (None, Some(fallback)) => fallback,
        (None, None) => return Err("gfx.copy.source.gone".to_string()),
    };
    match texture {
        TextureRef::Asset(key) => textures
            .resolve(key)
            .map(Surface::from_texture)
            .map_err(|diag| diag.code.to_string()),
        TextureRef::Movie { asset, frame } => textures
            .resolve_movie(asset, *frame)
            .map(Surface::from_texture)
            .map_err(|diag| diag.code.to_string()),
        TextureRef::SolidBlack1x1 => Ok(Surface::from_texture(&solid_fill_texture(
            layer.map(|l| l.as_ref()),
        ))),
        TextureRef::Snapshot(copy_id) => snapshots
            .get(copy_id)
            .map(|s| (**s).clone())
            .ok_or_else(|| "gfx.copy.source.snapshot_missing".to_string()),
        TextureRef::Offscreen(group) => compose_group(textures, snapshots, frame, group, st),
        TextureRef::None => Err("gfx.copy.source.texture_none".to_string()),
    }
}

/// Zero-copy layer source resolution for read-only consumers (`CGACT[SIZE/SIZE2]`, etc.):
/// avoids cloning multi-MB RGBA textures from `TextureStore` or `st.texture_overrides`.
fn layer_image_ref<'a>(
    textures: &mut TextureStore,
    snapshots: &'a Snapshots,
    frame: &CompositorFrame,
    id: &LayerId,
    st: &mut RenderState,
    fallback: Option<&TextureRef>,
) -> Result<ResolvedImage<'a>, String> {
    let layer = st.find_layer(frame, id);
    let replaced = matches!(
        (layer, fallback),
        (Some(layer), Some(fallback)) if layer.texture != *fallback
    );
    if !replaced || matches!(fallback, Some(TextureRef::Snapshot(_))) {
        if let Some(texture) = st
            .texture_overrides
            .get(id)
            .filter(|_| !st.text_override_ids.contains(id))
        {
            let provenance_ok = match fallback {
                Some(fallback) => st
                    .override_bases
                    .get(id)
                    .map_or(!replaced, |base| base == fallback),
                None => true,
            };
            if provenance_ok {
                return Ok(ResolvedImage::Shared(texture.clone()));
            }
        }
    }
    let texture = match (layer, fallback) {
        (Some(layer), Some(fallback)) if layer.texture != *fallback => fallback,
        (Some(layer), _) => &layer.texture,
        (None, Some(fallback)) => fallback,
        (None, None) => return Err("gfx.copy.source.gone".to_string()),
    };
    match texture {
        TextureRef::Asset(key) => textures
            .resolve_shared(key)
            .map(ResolvedImage::Shared)
            .map_err(|diag| diag.code.to_string()),
        TextureRef::Movie { asset, frame } => textures
            .resolve_movie_shared(asset, *frame)
            .map(ResolvedImage::Shared)
            .map_err(|diag| diag.code.to_string()),
        TextureRef::SolidBlack1x1 => Ok(ResolvedImage::Shared(Rc::new(solid_fill_texture(
            layer.map(|l| l.as_ref()),
        )))),
        TextureRef::Snapshot(copy_id) => snapshots
            .get(copy_id)
            .map(|s| ResolvedImage::Snapshot(Arc::clone(s)))
            .ok_or_else(|| "gfx.copy.source.snapshot_missing".to_string()),
        TextureRef::Offscreen(group) => {
            compose_group(textures, snapshots, frame, group, st).map(ResolvedImage::Owned)
        }
        TextureRef::None => Err("gfx.copy.source.texture_none".to_string()),
    }
}

/// 取目标图层的基图副本(资产/1×1 黑/快照)。
///
/// `fallback` 只在**原地加工**(源=目标)且目标层已被 `CGEND` 删除时使用:
/// 官方命令到达时已把结果写进层表面,删除不撤销;重放需要命令时刻记录的
/// 基图(`ImageOp::source_texture`)。
///
/// `recorded` 是动作**命令时刻**的目标基面。跨层动作的目标层可能在同一
/// tick 稍后被 `CGEND` 删除;官方像素运算已经完成,不能退回 1×1 符号面。
fn base_texture(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    st: &RenderState,
    target: &LayerId,
    fallback: Option<&TextureRef>,
    recorded: Option<&ImageTargetBase>,
    solid_size: Option<(u32, u32)>,
) -> Result<Texture, String> {
    let layer = st.find_layer(frame, target);
    // 目标层仍存活 ⇒ 用活层当前基面(缩略图/hover 槽位会被 `CG[FILE]`
    // 逐张复用,历史加工必须作用在当前图上)。只有目标已被 `CGEND` 删除
    // 时才用命令时刻记录,重建已消失的下层。
    let recorded_texture = if layer.is_none() {
        recorded.map(|base| &base.texture)
    } else {
        None
    };
    let live = layer
        .map(|layer| &layer.texture)
        .filter(|texture| !matches!(texture, TextureRef::None));
    let texture = if let Some(recorded_texture) = recorded_texture {
        recorded_texture
    } else {
        match (live, fallback) {
            (Some(live), Some(fallback)) if *live != *fallback => fallback,
            (Some(live), _) => live,
            (None, Some(fallback)) => fallback,
            (None, None) => {
                return Err(if layer.is_some() {
                    "gfx.imageop.texture.none"
                } else {
                    "gfx.imageop.target.unsupported"
                }
                .to_string())
            }
        }
    };
    let fill = if layer.is_some() {
        layer.and_then(|layer| layer.fill)
    } else {
        recorded.and_then(|base| base.fill)
    };
    let explicit_size = solid_size.or_else(|| {
        if layer.is_some() {
            layer
                .and_then(|layer| layer.image_size())
                .map(|size| (size.width, size.height))
        } else {
            recorded
                .and_then(|base| base.size)
                .map(|size| (size.width, size.height))
        }
    });
    match texture {
        TextureRef::Asset(key) => textures
            .resolve(key)
            .map(|texture| Texture {
                width: texture.width,
                height: texture.height,
                rgba: texture.rgba.clone(),
            })
            .map_err(|diag| diag.code.to_string()),
        TextureRef::Movie { asset, frame } => textures
            .resolve_movie(asset, *frame)
            .map(|texture| Texture {
                width: texture.width,
                height: texture.height,
                rgba: texture.rgba.clone(),
            })
            .map_err(|diag| diag.code.to_string()),
        TextureRef::SolidBlack1x1 => Ok(solid_fill_texture_with(fill, explicit_size)),
        TextureRef::Snapshot(copy_id) => snapshots
            .get(copy_id)
            .map(|surface| Texture {
                width: surface.width,
                height: surface.height,
                rgba: surface.rgba.clone(),
            })
            .ok_or_else(|| "gfx.imageop.copy_source.unsupported".to_string()),
        TextureRef::Offscreen(_) => Err("gfx.imageop.target.group".to_string()),
        TextureRef::None => Err("gfx.imageop.texture.none".to_string()),
    }
}

fn draw_op(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    op: &Op,
    dst: &mut Surface,
    st: &mut RenderState,
) {
    st.report.ops_total += 1;
    match op {
        Op::Layer(layer) => {
            if !st.text_targets.is_empty() && st.text_targets.contains(&layer.id) {
                apply_layer_text(textures, snapshots, frame, layer, st);
            }
            draw_layer(textures, snapshots, frame, op, layer, dst, st)
        }
        Op::Group(group) => {
            if !group.layer.visible {
                st.skip_op(op, "invisible");
                return;
            }
            if let Some(why) = status_reason(op) {
                st.skip_op(op, why);
                return;
            }
            let Some(mode) = supported_blend(group.layer.blend) else {
                st.skip_op(op, format!("blend.{}", group.layer.blend.name()));
                return;
            };
            let Some(surface) = st.offscreens.get(&group.offscreen) else {
                st.skip_op(op, "offscreen.missing");
                return;
            };
            let (width, height) = (surface.width, surface.height);
            if width == 0 || height == 0 {
                st.skip_op(op, "group.size.zero");
                return;
            }
            let (x, y) = (group.layer.transform.x, group.layer.transform.y);
            let alpha = layer_alpha(group.layer.alpha);
            let filter = frame.filter.mag;
            {
                let image = ImageRef::from_surface(surface);
                let (draw_w, draw_h) = scaled_dims(&group.layer, width, height);
                draw_image(dst, image, x, y, draw_w, draw_h, alpha, mode, filter, None);
            }
            st.report.ops_drawn += 1;
        }
        Op::Transition(transition) => {
            draw_transition(textures, snapshots, frame, op, transition, dst, st)
        }
        Op::Mask(_) => {
            let reason = status_reason(op).unwrap_or("mask.unsupported");
            st.skip_op(op, reason);
        }
        Op::Copy(_) => {
            let reason = status_reason(op).unwrap_or("copy.unsupported");
            st.skip_op(op, reason);
        }
        Op::Image(_) => {
            let reason = status_reason(op).unwrap_or("imageop.unsupported");
            st.skip_op(op, reason);
        }
    }
}

/// 把文本合成进图层基图的副本,供随后的常规图层绘制使用。
///
/// 化学等价性:引擎把文字写进图层像素,再按图层 `A/MODE` 合成;这里先生成
/// "基图+文本"的覆盖纹理,再走同一 `draw_image` 路径(EVID/论证见
/// `docs/divergences/gfx-text.md` DIV-GFX-055)。
fn apply_layer_text(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    layer: &Layer,
    st: &mut RenderState,
) {
    let draws: Vec<&TextDraw> = frame
        .text_draws
        .iter()
        .filter(|d| d.target == layer.id)
        .collect();
    let layout = frame
        .text_layout
        .as_ref()
        .filter(|l| l.target.as_ref() == Some(&layer.id));
    if draws.is_empty() && layout.is_none() {
        return;
    }
    if !layer.visible {
        return;
    }
    // 同一层一帧内可能被绘制多次(COPY 的按需组重绘 + 自身 pass);
    // 覆盖纹理已含文本,重复合成会在 DRAWMODE=1 下加深。
    if !st.text_composed.insert(layer.id.clone()) {
        return;
    }
    // 持久文本是烘焙语义:内容(revision)与基面都没变 ⇒ 直接复用上次合成
    // 结果,不再逐帧重烤(P8 性能;wgpu 的上传缓存随内容哈希一起命中)。
    // 新字符只增量画尾部;基图只在真正重烤时才克隆(命中路径零复制)。
    let revision = frame.text_revisions.get(&layer.id).copied().unwrap_or(0);
    let override_hash = st
        .texture_overrides
        .get(&layer.id)
        .map(|t| texture_content_hash(t))
        .or_else(|| {
            // 整层 RECTPAINT* 后的实色也是基面身份;颜色变了必须重烤。
            layer.fill.map(|px| {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for b in px {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
                h
            })
        });
    let base_key = text_base_key(&layer.texture, override_hash);
    let dims = match st.texture_overrides.get(&layer.id) {
        Some(t) => Ok((t.width, t.height)),
        None => layer_base_dims(textures, snapshots, layer),
    };
    let images = text_images_for_draws(textures, &draws);
    let composed = match dims {
        Ok(dims) => {
            let overrides = &st.texture_overrides;
            st.text.compose_layer_cached_assets(
                &layer.id,
                revision,
                base_key,
                dims,
                &draws,
                layout,
                &images,
                || match overrides.get(&layer.id) {
                    Some(t) => Ok(t.clone()),
                    None => layer_base(textures, snapshots, layer).map(Rc::new),
                },
            )
        }
        Err(reason) => Err(reason),
    };
    let composed = match composed {
        Ok((composed, stats)) => {
            merge_text_stats(&mut st.report, stats);
            composed
        }
        Err(reason) => {
            let why = format!("text.layer_base: {reason}");
            if !st.report.text_diags.contains(&why) {
                st.report.text_diags.push(why);
                st.report.text_diags.sort();
            }
            return;
        }
    };
    if let Some(composed) = composed {
        st.texture_overrides
            .insert(layer.id.clone(), composed.texture);
        st.override_meta.remove(&layer.id);
        st.override_sigs.remove(&layer.id);
        st.text_override_ids.insert(layer.id.clone());
    }
}

/// 解析文本绘制项里的图像字形资产(外字图)。缺资产时留空,合成器按
/// `text.image_missing` 诊断,不猜。
fn text_images_for_draws(
    textures: &mut TextureStore,
    draws: &[&TextDraw],
) -> std::collections::BTreeMap<Vec<u8>, std::rc::Rc<Texture>> {
    let mut images = std::collections::BTreeMap::new();
    for draw in draws {
        let Some(image) = &draw.image else {
            continue;
        };
        if images.contains_key(&image.asset) {
            continue;
        }
        // 同 wgpu:共享缓存纹理,避免每次文本变化整页 RGBA 深拷贝。
        if let Ok(texture) = textures.resolve_shared(&image.asset) {
            images.insert(image.asset.clone(), texture);
        }
    }
    images
}

fn merge_text_stats(report: &mut RenderReport, stats: TextPaintStats) {
    report.text_draws += stats.draws;
    report.text_glyphs += stats.glyphs;
    report.text_missing += stats.missing;
    for d in stats.diags {
        if !report.text_diags.contains(&d) {
            report.text_diags.push(d);
            report.text_diags.sort();
        }
    }
}

/// 双纹理过渡:RGB 取本层纹理,alpha = 纹理 α × 覆盖度 × 层 A。
///
/// 覆盖度的 mask 取自配对纹理的 G 通道(EVID-T-05);`T>=256` 为满。
fn draw_transition(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    op: &Op,
    transition: &yu_gfx::TransitionDraw,
    dst: &mut Surface,
    st: &mut RenderState,
) {
    let layer = &transition.layer;
    if !layer.visible {
        st.skip_op(op, "invisible");
        return;
    }
    if let Some(why) = status_reason(op) {
        st.skip_op(op, why);
        return;
    }
    let Some(mode) = supported_blend(layer.blend) else {
        st.skip_op(op, format!("blend.{}", layer.blend.name()));
        return;
    };
    // 配对缺失(不应到达;gfx 已在 op_for_layer 回退普通层)按单纹理绘制。
    let Some(to) = transition.to.as_ref() else {
        draw_layer(textures, snapshots, frame, op, layer, dst, st);
        return;
    };
    // 引擎取样的是图层**当前像素**(EVID-T-05):脚本可能先对配对层做
    // `CGACT[REVERSE]` 等加工,因此优先用该层的图像加工覆盖纹理。
    // 空白 1×1 没有覆盖纹理时按**图层 `fill`**(`RECTPAINT*` 实色)取色;
    // 无 `fill` 才用直接绘制口径的黑 —— 与 wgpu 的 `resolve_ref` 一致。
    let layer_fill = |id: Option<&yu_gfx::LayerId>| {
        id.and_then(|id| st.find_layer(frame, id))
            .and_then(|l| l.fill)
    };
    let from = match resolve_source_with_override(
        textures,
        snapshots,
        st,
        transition.from_layer.as_ref(),
        layer_fill(transition.from_layer.as_ref()),
        &transition.from,
    ) {
        Ok(image) => image,
        Err(reason) => {
            st.skip_op(op, reason);
            return;
        }
    };
    // 官方 `YS_Texture2` 取配对层**基图**(层 `+0x21c`),不是 `CGACT`
    // 加工表面(`+0x90`)。脚本对遮罩缓冲做的 `REVERSE` 等显示加工不进入
    // 转场,因此优先用 gfx 追溯出的 `to_base`;没有基图时才回退加工表面。
    let mask_fill = layer_fill(transition.to_layer.as_ref());
    let mask = match transition.to_base.as_ref() {
        Some(base) => {
            resolve_source_with_override(textures, snapshots, st, None, mask_fill, base)
        }
        None => resolve_source_with_override(
            textures,
            snapshots,
            st,
            transition.to_layer.as_ref(),
            mask_fill,
            to,
        ),
    };
    let mask = match mask {
        Ok(image) => image,
        // Missing/corrupt rule-mask asset degrades cleanly to direct layer draw
        // (same fallback as `transition.to == None`) instead of hiding the layer.
        Err(_) => {
            draw_layer(textures, snapshots, frame, op, layer, dst, st);
            return;
        }
    };
    let from_ref = from.as_image();
    let mask_ref = mask.as_image();
    let (width, height) = match layer.image_size() {
        Some(size) => (size.width, size.height),
        None => (from_ref.width, from_ref.height),
    };
    let filter = pick_filter(frame, from_ref.width, from_ref.height, width, height);
    let (x, y) = (layer.transform.x, layer.transform.y);
    // 官方转场 = effect Pass1(psC):配对且 `TA>=1` 即走此路径,与
    // `_DXMODE` 无关(`FUN_00414ba4` `0x414dfa` BeginPass(1))。
    // `oC0.a = tex1.a * sat((FadeVal - 0.5*mask.r) * TA) * (A/256)`。
    let alpha = ((f64::from(layer.alpha.clamp(0, 256)) * 255.0) / 256.0).round() as u8;
    let (draw_w, draw_h) = scaled_dims(layer, width, height);
    draw_image(
        dst,
        from_ref,
        x,
        y,
        draw_w,
        draw_h,
        alpha,
        mode,
        filter,
        Some(TransitionMask {
            image: mask_ref,
            fade: transition.fade,
            fade2: f64::from(transition.ta),
            transform: transition.mask_transform,
        }),
    );
    st.report.ops_drawn += 1;
}

/// Zero-copy resolved image handle for transitions and read-only image ops.
///
/// Shares cached `Rc<Texture>` handles or borrows snapshot/offscreen `Surface`s directly
/// without cloning multi-MB RGBA buffers per frame.
enum ResolvedImage<'a> {
    Shared(Rc<Texture>),
    Snapshot(Arc<Surface>),
    Borrowed(&'a Surface),
    Owned(Surface),
    Solid([u8; 4]),
}

impl<'a> ResolvedImage<'a> {
    fn as_image(&self) -> ImageRef<'_> {
        match self {
            Self::Shared(t) => ImageRef::from_texture(t),
            Self::Snapshot(s) => ImageRef::from_surface(s),
            Self::Borrowed(s) => ImageRef::from_surface(s),
            Self::Owned(s) => ImageRef::from_surface(s),
            Self::Solid(px) => ImageRef {
                width: 1,
                height: 1,
                rgba: px,
                meta: None,
            },
        }
    }

    fn into_shared_texture(self) -> Rc<Texture> {
        match self {
            Self::Shared(t) => t,
            Self::Snapshot(s) => Rc::new(Texture {
                width: s.width,
                height: s.height,
                rgba: s.rgba.clone(),
            }),
            Self::Owned(s) => Rc::new(Texture {
                width: s.width,
                height: s.height,
                rgba: s.rgba,
            }),
            Self::Borrowed(s) => Rc::new(Texture {
                width: s.width,
                height: s.height,
                rgba: s.rgba.clone(),
            }),
            Self::Solid(px) => Rc::new(Texture {
                width: 1,
                height: 1,
                rgba: px.to_vec(),
            }),
        }
    }

    fn into_deferred_source(self) -> DeferredSizeSource {
        match self {
            Self::Shared(t) => DeferredSizeSource::Texture(t),
            Self::Snapshot(s) => DeferredSizeSource::Snapshot(s),
            Self::Owned(s) => DeferredSizeSource::Owned(s),
            Self::Borrowed(s) => DeferredSizeSource::Owned(s.clone()),
            Self::Solid(px) => DeferredSizeSource::Texture(Rc::new(Texture {
                width: 1,
                height: 1,
                rgba: px.to_vec(),
            })),
        }
    }
}

enum DeferredSizeSource {
    Texture(Rc<Texture>),
    Snapshot(Arc<Surface>),
    Owned(Surface),
}

impl DeferredSizeSource {
    #[inline]
    fn dims_and_rgba(&self) -> (u32, u32, &[u8]) {
        match self {
            Self::Texture(t) => (t.width, t.height, &t.rgba),
            Self::Snapshot(s) => (s.width, s.height, &s.rgba),
            Self::Owned(s) => (s.width, s.height, &s.rgba),
        }
    }
}

/// Fused single-pass `CGACT[SIZE/SIZE2]` op deferred until `draw_layer`,
/// avoiding intermediate multi-MB RGBA allocations and `ImageCache` thrashing
/// during camera pans, zooms, 1:1 crops, and invisible target updates.
struct DeferredSize {
    source: DeferredSizeSource,
    dw: u32,
    dh: u32,
    region: Option<(i64, i64, i64, i64)>,
    bilinear: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeferMode {
    /// Target is invisible or `alpha == 0` no-op; defer unconditionally.
    Always,
    /// Target is drawn on screen; defer on first sight (or 1:1 crop) and
    /// promote repeated static scales into `ImageCache` on frame 2.
    OnFirstSight,
}

/// 把 [`TextureRef`] 解析成可采样图像(帧内加工副本优先,零拷贝共享句柄)。
///
/// 过渡取样:优先取图层加工后的覆盖纹理(EVID-J3-05),否则按 `TextureRef` 解析。
fn resolve_source_with_override<'a>(
    textures: &mut TextureStore,
    snapshots: &'a Snapshots,
    st: &'a RenderState,
    layer: Option<&LayerId>,
    fill: Option<[u8; 4]>,
    texture: &TextureRef,
) -> Result<ResolvedImage<'a>, String> {
    if let Some(id) = layer {
        if let Some(owned) = st.texture_overrides.get(id) {
            return Ok(ResolvedImage::Shared(owned.clone()));
        }
    }
    resolve_source(textures, snapshots, st, fill, texture)
}

fn resolve_source<'a>(
    textures: &mut TextureStore,
    snapshots: &'a Snapshots,
    st: &'a RenderState,
    fill: Option<[u8; 4]>,
    texture: &TextureRef,
) -> Result<ResolvedImage<'a>, String> {
    match texture {
        TextureRef::Asset(key) => textures
            .resolve_shared(key)
            .map(ResolvedImage::Shared)
            .map_err(|diag| diag.code.to_string()),
        TextureRef::Movie { asset, frame } => textures
            .resolve_movie_shared(asset, *frame)
            .map(ResolvedImage::Shared)
            .map_err(|diag| diag.code.to_string()),
        // 直接绘制/过渡取样口径:空白 1×1 呈黑;`fill`(`RECTPAINT*` 实色)
        // 优先。像素运算源的透明口径在 `solid_fill_texture`,不要混用
        // (DIV-GFX-085)。
        TextureRef::SolidBlack1x1 => Ok(ResolvedImage::Solid(fill.unwrap_or(SOLID_BLACK_PX))),
        TextureRef::Snapshot(copy_id) => snapshots
            .get(copy_id)
            .map(|s| ResolvedImage::Borrowed(s.as_ref()))
            .ok_or_else(|| "snapshot.unsupported".to_string()),
        TextureRef::Offscreen(id) => st
            .offscreens
            .get(id)
            .map(ResolvedImage::Borrowed)
            .ok_or_else(|| "offscreen.missing".to_string()),
        TextureRef::None => Err("texture.none".to_string()),
    }
}

fn draw_layer(
    textures: &mut TextureStore,
    snapshots: &Snapshots,
    frame: &CompositorFrame,
    op: &Op,
    layer: &Layer,
    dst: &mut Surface,
    st: &mut RenderState,
) {
    if !layer.visible {
        st.skip_op(op, "invisible");
        return;
    }
    if let Some(why) = status_reason(op) {
        st.skip_op(op, why);
        return;
    }
    if !layer.parts.is_empty() {
        st.skip_op(op, "gfx.parts.unsupported");
        return;
    }
    let Some(mode) = supported_blend(layer.blend) else {
        st.skip_op(op, format!("blend.{}", layer.blend.name()));
        return;
    };
    let alpha = layer_alpha(layer.alpha);
    let alpha_zero_noop = alpha == 0
        && matches!(
            mode.engine_effective(),
            BlendMode::Normal
                | BlendMode::Add
                | BlendMode::Subtract
                | BlendMode::Screen
                | BlendMode::Lighten
                | BlendMode::Exclusion
        );
    // 普通图层缩放(`FBX/FBY` ÷10000);0 维度由 draw_image 直接跳过。
    let (scale_x, scale_y) = layer.affine_scale();
    // 覆盖纹理必须属于当前活层基面:同名层被 `CG[FILE]` 换图后,
    // 上一生命周期的加工结果不能继续显示(缩略图/hover 会停在上张图)。
    let override_ok = st
        .override_bases
        .get(&layer.id)
        .is_none_or(|base| base == &layer.texture);
    if let Some(deferred) = st.deferred_sizes.get(&layer.id).filter(|_| override_ok) {
        if alpha_zero_noop {
            st.report.ops_drawn += 1;
            return;
        }
        draw_deferred_size(
            dst,
            deferred,
            layer.transform.x as i64,
            layer.transform.y as i64,
            alpha,
            mode.engine_effective(),
        );
        st.report.ops_drawn += 1;
        return;
    }
    if let Some(texture) = st.texture_overrides.get(&layer.id).filter(|_| override_ok) {
        if alpha_zero_noop {
            st.report.ops_drawn += 1;
            return;
        }
        let (width, height) = match layer.image_size() {
            Some(size) => (size.width, size.height),
            None => (texture.width, texture.height),
        };
        let filter = pick_filter(frame, texture.width, texture.height, width, height);
        let (x, y) = (layer.transform.x, layer.transform.y);
        {
            let image = match st.override_meta.get(&layer.id) {
                Some(lazy) => ImageRef::from_texture_meta(texture, lazy.get_or_init(texture)),
                None => ImageRef::from_texture(texture),
            };
            let (draw_w, draw_h) = scaled_dims(layer, width, height);
            draw_image(
                dst,
                image,
                x,
                y,
                draw_w,
                draw_h,
                alpha,
                mode,
                filter,
                None,
            );
        }
        st.report.ops_drawn += 1;
        return;
    }
    if alpha_zero_noop && matches!(&layer.texture, TextureRef::SolidBlack1x1) {
        st.report.ops_drawn += 1;
        return;
    }
    let (explicit_width, explicit_height) = match layer.image_size() {
        Some(size) => (Some(size.width), Some(size.height)),
        None => (None, None),
    };

    match &layer.texture {
        // `YMV[FRAME]`:与快照同型 —— 显式 `CGACT[SIZE]` 存在时按图层矩形
        // 缩放绘制(官方把影片表面画进图层矩形),否则按纹理自然尺寸。
        TextureRef::Movie {
            asset,
            frame: movie_frame,
        } => {
            if alpha_zero_noop {
                st.report.ops_drawn += 1;
                return;
            }
            match textures.resolve_movie_with_meta(asset, *movie_frame) {
                Ok((texture, meta)) => {
                    let (src_w, src_h) = (texture.width, texture.height);
                    let (width, height) = match layer.image_size() {
                        Some(size) => (size.width, size.height),
                        None => (src_w, src_h),
                    };
                    let filter = pick_filter(frame, src_w, src_h, width, height);
                    let (x, y) = (layer.transform.x, layer.transform.y);
                    {
                        let image = ImageRef::from_texture_meta(texture, meta);
                        draw_image(
                            dst,
                            image,
                            x,
                            y,
                            f64::from(width) * scale_x,
                            f64::from(height) * scale_y,
                            alpha,
                            mode,
                            filter,
                            None,
                        );
                    }
                    st.report.ops_drawn += 1;
                }
                Err(diag) => st.skip_op(op, diag.code.to_string()),
            }
        }
        TextureRef::Asset(key) => {
            if alpha_zero_noop && textures.resident(key) {
                st.report.ops_drawn += 1;
                return;
            }
            match textures.resolve_with_meta(key) {
                Ok((texture, meta)) => {
                    if alpha_zero_noop {
                        st.report.ops_drawn += 1;
                        return;
                    }
                    let (natural_width, natural_height) = (texture.width, texture.height);
                    // 显式目标尺寸(`CGACT[SIZE]`/`MOVIE` 投影矩形)⇒ 按矩形
                    // 缩放绘制,与 [`TextureRef::Movie`] 同型;缺省用纹理
                    // 自然尺寸。
                    let (width, height) = match layer.image_size() {
                        Some(size) => (size.width, size.height),
                        None => (natural_width, natural_height),
                    };
                    let filter = pick_filter(frame, natural_width, natural_height, width, height);
                    let (x, y) = (layer.transform.x, layer.transform.y);
                    {
                        let image = ImageRef::from_texture_meta(texture, meta);
                        draw_image(
                            dst,
                            image,
                            x,
                            y,
                            f64::from(width) * scale_x,
                            f64::from(height) * scale_y,
                            alpha,
                            mode,
                            filter,
                            None,
                        );
                    }
                    st.report.ops_drawn += 1;
                }
                Err(diag) => st.skip_op(op, diag.code.to_string()),
            }
        }
        TextureRef::SolidBlack1x1 => {
            let width = explicit_width.unwrap_or(1);
            let height = explicit_height.unwrap_or(1);
            let filter = pick_filter(frame, 1, 1, width, height);
            let (x, y) = (layer.transform.x, layer.transform.y);
            let px = layer.fill.unwrap_or(SOLID_BLACK_PX);
            {
                let image = ImageRef {
                    width: 1,
                    height: 1,
                    rgba: &px,
                    meta: None,
                };
                draw_image(
                    dst,
                    image,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    mode,
                    filter,
                    None,
                );
            }
            st.report.ops_drawn += 1;
        }
        TextureRef::Offscreen(id) => {
            let Some(surface) = st.offscreens.get(id) else {
                st.skip_op(op, "offscreen.missing");
                return;
            };
            if alpha_zero_noop {
                st.report.ops_drawn += 1;
                return;
            }
            let (width, height) = (surface.width, surface.height);
            let (x, y) = (layer.transform.x, layer.transform.y);
            {
                let image = ImageRef::from_surface_meta(
                    surface,
                    AlphaMeta::full_opaque(surface.width, surface.height),
                );
                draw_image(
                    dst,
                    image,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    mode,
                    frame.filter.mag,
                    None,
                );
            }
            st.report.ops_drawn += 1;
        }
        TextureRef::Snapshot(copy_id) => {
            let Some(surface) = snapshots.get(copy_id) else {
                st.skip_op(op, "snapshot.unsupported");
                return;
            };
            if alpha_zero_noop {
                st.report.ops_drawn += 1;
                return;
            }
            let meta = *st.snapshot_meta.entry(*copy_id).or_insert_with(|| {
                AlphaMeta::from_rgba(surface.width, surface.height, &surface.rgba)
            });
            let (width, height) = match layer.image_size() {
                Some(size) => (size.width, size.height),
                None => (surface.width, surface.height),
            };
            let filter = pick_filter(frame, surface.width, surface.height, width, height);
            let (x, y) = (layer.transform.x, layer.transform.y);
            {
                let image = ImageRef::from_surface_meta(surface, meta);
                draw_image(
                    dst,
                    image,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    mode,
                    filter,
                    None,
                );
            }
            st.report.ops_drawn += 1;
        }
        TextureRef::None => st.skip_op(op, "texture.none"),
    }
}

struct RenderState<'a> {
    offscreens: BTreeMap<LayerId, Surface>,
    /// `DIFFUSION` 的 CRT `rand()` 状态(渲染器级,跨帧延续)。
    diffusion_seed: &'a mut u32,
    /// Lazily cached alpha bounds & opacity flags for frozen `CopyId` snapshots.
    snapshot_meta: &'a mut BTreeMap<CopyId, AlphaMeta>,
    /// 帧内图像加工后的图层纹理(基图副本);只影响本帧。
    texture_overrides: BTreeMap<LayerId, Rc<Texture>>,
    /// Deferred single-use `SizeNearest`/`SizeBilinear` ops fused directly into `draw_layer`.
    deferred_sizes: BTreeMap<LayerId, DeferredSize>,
    /// Targets eligible for `DeferredSize` in this frame (never read as source/copy/transition/text).
    deferrable_size_targets: BTreeSet<LayerId>,
    /// Signatures deferred on the previous frame (2-frame cache admission).
    prev_deferred_sigs: &'a BTreeSet<u128>,
    /// Signatures deferred during this frame (carried to next frame's `prev_deferred_sigs`).
    cur_deferred_sigs: BTreeSet<u128>,
    /// Cached `AlphaMeta` for `texture_overrides` entries.
    override_meta: BTreeMap<LayerId, LazyMeta>,
    /// `texture_overrides` 每一项对应的**命令时刻基图**。同一层 ID 在一帧内
    /// 被 `CG[FILE]` 换成另一张图(缩略图 `_TMP_OF` 逐槽复用)时,旧加工结果
    /// 不能接到新基图上 —— 否则所有缩略图都会变成第一张。
    override_bases: BTreeMap<LayerId, TextureRef>,
    /// Structural 128-bit derivation signatures for deterministic `texture_overrides` entries.
    override_sigs: BTreeMap<LayerId, u128>,
    /// `texture_overrides` 中由文本合成产生的层(DIV-GFX-058):COPY 取源面
    /// 时必须跳过 —— 快照只携带命令时刻冻结的 `copy.texts`,不带帧末实时文本。
    text_override_ids: BTreeSet<LayerId>,
    /// 本帧已做过文本合成的层。同一层可能在一帧内被绘制多次(COPY 的按需
    /// 组重绘 + 它自己的离屏/屏幕 pass);文本只合成一次,避免 `DRAWMODE=1`
    /// 的重复合成加深。
    text_composed: BTreeSet<LayerId>,
    /// Precomputed set of layer IDs referenced by `frame.text_draws` or `frame.text_layout`
    /// so `draw_op` skips `apply_layer_text` in O(1) for non-text layers.
    text_targets: BTreeSet<LayerId>,
    /// O(1) layer lookup table (`LayerId -> index in frame.layers`) built once per frame,
    /// avoiding repeated O(N) linear scans across 1,500+ layers.
    layer_index: std::collections::HashMap<LayerId, usize>,
    skipped: BTreeMap<(&'static str, String, String), u32>,
    /// 本帧执行失败的图像/复制目标原始字节(回传 gfx 以保留烘焙重试)。
    failed_targets: BTreeSet<Vec<u8>>,
    report: RenderReport,
    /// 文本栅格化/合成(两条文本路径共用)。
    text: &'a mut TextComposer,
}

fn build_layer_index(frame: &CompositorFrame) -> std::collections::HashMap<LayerId, usize> {
    let mut map = std::collections::HashMap::with_capacity(frame.layers.len());
    for (idx, layer) in frame.layers.iter().enumerate() {
        map.entry(layer.id.clone()).or_insert(idx);
    }
    map
}

fn collect_text_targets(frame: &CompositorFrame) -> BTreeSet<LayerId> {
    let mut text_targets = BTreeSet::new();
    for draw in frame.text_draws.iter() {
        text_targets.insert(draw.target.clone());
    }
    if let Some(target) = frame.text_layout.as_ref().and_then(|l| l.target.as_ref()) {
        text_targets.insert(target.clone());
    }
    text_targets
}

fn collect_deferrable_size_targets(
    frame: &CompositorFrame,
    text_targets: &BTreeSet<LayerId>,
) -> BTreeSet<LayerId> {
    let mut unsafe_ids = text_targets.clone();
    for snapshot in frame.screen_snapshots.values() {
        for layer in &snapshot.layers {
            unsafe_ids.insert(layer.id.clone());
        }
    }
    let mut image_op_counts: BTreeMap<LayerId, u32> = BTreeMap::new();
    let mut size_targets: BTreeSet<LayerId> = BTreeSet::new();
    let mut layer_draw_counts: BTreeMap<LayerId, u32> = BTreeMap::new();
    let mut copied_groups: BTreeSet<LayerId> = BTreeSet::new();

    for pass in &frame.passes {
        match &pass.target {
            PassTarget::Texture(target) => {
                for op in &pass.ops {
                    match op {
                        Op::Image(img) => {
                            *image_op_counts.entry(target.clone()).or_insert(0) += 1;
                            if img.action.is_scale() {
                                size_targets.insert(target.clone());
                            } else {
                                unsafe_ids.insert(target.clone());
                            }
                            if &img.source != target {
                                unsafe_ids.insert(img.source.clone());
                            }
                            if let Some(src2) = &img.source2 {
                                unsafe_ids.insert(src2.clone());
                            }
                            if let Some(src3) = &img.source3 {
                                unsafe_ids.insert(src3.clone());
                            }
                        }
                        Op::Copy(copy) => {
                            unsafe_ids.insert(target.clone());
                            unsafe_ids.insert(copy.dest.clone());
                            match &copy.source {
                                CopySource::Layer(src) => {
                                    unsafe_ids.insert(src.clone());
                                }
                                CopySource::Group(gid) => {
                                    copied_groups.insert(gid.clone());
                                }
                                CopySource::Screen(_) => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
            PassTarget::Offscreen(_) | PassTarget::Screen => {
                for op in &pass.ops {
                    match op {
                        Op::Layer(layer) => {
                            *layer_draw_counts.entry(layer.id.clone()).or_insert(0) += 1;
                        }
                        Op::Transition(t) => {
                            unsafe_ids.insert(t.layer.id.clone());
                            if let Some(id) = &t.from_layer {
                                unsafe_ids.insert(id.clone());
                            }
                            if let Some(id) = &t.to_layer {
                                unsafe_ids.insert(id.clone());
                            }
                        }
                        Op::Mask(m) => {
                            unsafe_ids.insert(m.layer.id.clone());
                            unsafe_ids.insert(m.mask.clone());
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if !copied_groups.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            for pass in &frame.passes {
                if let PassTarget::Offscreen(gid) = &pass.target {
                    if copied_groups.contains(gid) {
                        for op in &pass.ops {
                            match op {
                                Op::Layer(layer) => {
                                    unsafe_ids.insert(layer.id.clone());
                                }
                                Op::Group(g) => {
                                    if copied_groups.insert(g.offscreen.clone()) {
                                        changed = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    size_targets
        .into_iter()
        .filter(|id| {
            !unsafe_ids.contains(id)
                && image_op_counts.get(id).copied().unwrap_or(0) == 1
                && layer_draw_counts.get(id).copied().unwrap_or(0) <= 1
        })
        .collect()
}

impl<'a> RenderState<'a> {
    #[inline]
    fn find_layer<'b>(&self, frame: &'b CompositorFrame, id: &LayerId) -> Option<&'b Arc<Layer>> {
        self.layer_index.get(id).and_then(|&idx| frame.layers.get(idx))
    }

    fn can_defer_size(
        &self,
        frame: &CompositorFrame,
        target: &LayerId,
        dw: u32,
        dh: u32,
    ) -> Option<DeferMode> {
        if !self.deferrable_size_targets.contains(target) {
            return None;
        }
        let Some(layer) = self.find_layer(frame, target) else {
            return Some(DeferMode::Always);
        };
        if !layer.visible {
            return Some(DeferMode::Always);
        }
        if !layer.parts.is_empty() {
            return None;
        }
        let eff_blend = supported_blend(layer.blend)?.engine_effective();
        let alpha = layer_alpha(layer.alpha);
        let alpha_zero_noop = alpha == 0
            && matches!(
                eff_blend,
                BlendMode::Normal
                    | BlendMode::Add
                    | BlendMode::Subtract
                    | BlendMode::Screen
                    | BlendMode::Lighten
                    | BlendMode::Exclusion
            );
        if alpha_zero_noop {
            return Some(DeferMode::Always);
        }
        if !matches!(
            eff_blend,
            BlendMode::Normal | BlendMode::Add | BlendMode::Subtract | BlendMode::Screen
        ) {
            return None;
        }
        if layer.affine_scale() != (1.0, 1.0)
            || layer.transform.x.fract() != 0.0
            || layer.transform.y.fract() != 0.0
        {
            return None;
        }
        if layer
            .image_size()
            .is_some_and(|s| s.width != dw || s.height != dh)
        {
            return None;
        }
        Some(DeferMode::OnFirstSight)
    }

    fn new(
        frame: &CompositorFrame,
        text: &'a mut TextComposer,
        diffusion_seed: &'a mut u32,
        snapshot_meta: &'a mut BTreeMap<CopyId, AlphaMeta>,
        prev_deferred_sigs: &'a BTreeSet<u128>,
    ) -> Self {
        let visible_layers = frame.layers.iter().filter(|l| l.visible).count();
        let text_targets = collect_text_targets(frame);
        let deferrable_size_targets = collect_deferrable_size_targets(frame, &text_targets);
        let layer_index = build_layer_index(frame);
        Self {
            offscreens: BTreeMap::new(),
            diffusion_seed,
            snapshot_meta,
            texture_overrides: BTreeMap::new(),
            deferred_sizes: BTreeMap::new(),
            deferrable_size_targets,
            prev_deferred_sigs,
            cur_deferred_sigs: BTreeSet::new(),
            override_meta: BTreeMap::new(),
            override_bases: BTreeMap::new(),
            override_sigs: BTreeMap::new(),
            text_override_ids: BTreeSet::new(),
            text_composed: BTreeSet::new(),
            text_targets,
            layer_index,
            skipped: BTreeMap::new(),
            failed_targets: BTreeSet::new(),
            text,
            report: RenderReport {
                frame: frame.frame,
                viewport_width: frame.viewport.width,
                viewport_height: frame.viewport.height,
                layers: frame.layers.len(),
                // soft 逐层扫描全表(不消费 `active_layers`),按实际口径上报。
                active_layers: frame.layers.len(),
                visible_layers,
                passes: 0,
                offscreen_passes: 0,
                ops_total: 0,
                ops_drawn: 0,
                skipped_ops_total: 0,
                skipped: Vec::new(),
                failed_targets: Vec::new(),
                missing_assets: Vec::new(),
                skipped_text: frame.text.iter().filter(|t| t.flags.is_none()).count(),
                text_draws: 0,
                text_glyphs: 0,
                text_missing: 0,
                text_diags: Vec::new(),
                filter_mag: frame.filter.mag.as_str(),
                filter_min: frame.filter.min.as_str(),
                filter_mip: frame.filter.mip.as_str(),
                filter_source: frame.filter.source.as_str(),
                color_space: frame.color_space.as_str(),
            },
        }
    }

    fn skip_op(&mut self, op: &Op, reason: impl Into<String>) {
        self.report.skipped_ops_total += 1;
        if let Some(target) = texture_target_bytes(op) {
            self.failed_targets.insert(target.to_vec());
        }
        let key = (op_kind(op), reason.into(), op_target(op));
        *self.skipped.entry(key).or_insert(0) += 1;
    }

    fn finish(mut self) -> RenderReport {
        self.report.skipped = self
            .skipped
            .into_iter()
            .map(|((kind, reason, target), count)| SkippedOp {
                kind,
                reason,
                target,
                count,
            })
            .collect();
        self.report.failed_targets = self.failed_targets.into_iter().collect();
        self.report
    }
}

/// 预测 `frame_has_drawable_output`:按当前后端能力判断屏幕 pass 是否至少
/// 有一个可执行绘制操作。用于 headless 循环选择“首个可绘制帧”,不做像素工作。
///
/// 文本也算可见输出:自动文本层(`text_layout`)或图层文本(`text_draws`)
/// 非空时,即使没有任何可执行图层 op,画面也不是黑屏。

fn op_predict_drawable(op: &Op, offscreens: &BTreeMap<&LayerId, bool>) -> bool {
    if !matches!(op.status(), OpStatus::Executable) {
        return false;
    }
    match op {
        Op::Layer(layer) => layer_predict_drawable(layer, offscreens),
        Op::Group(group) => {
            group.layer.visible
                && group.layer.parts.is_empty()
                && supported_blend(group.layer.blend).is_some()
                && offscreens.get(&group.offscreen).copied().unwrap_or(false)
        }
        // 过渡把本层纹理画出来;配对缺失时 gfx 已回退普通层。
        Op::Transition(transition) => {
            transition.layer.visible
                && transition.layer.parts.is_empty()
                && supported_blend(transition.layer.blend).is_some()
                && matches!(
                    transition.from,
                    TextureRef::Asset(_) | TextureRef::SolidBlack1x1 | TextureRef::Movie { .. }
                )
        }
        // Copy/Image 在 Texture pass 内执行,不直接产出屏幕像素。
        Op::Mask(_) | Op::Copy(_) | Op::Image(_) => false,
    }
}

fn layer_predict_drawable(layer: &Layer, offscreens: &BTreeMap<&LayerId, bool>) -> bool {
    if !layer.visible || !layer.parts.is_empty() || supported_blend(layer.blend).is_none() {
        return false;
    }
    match &layer.texture {
        // 影片帧与资源图同规则:显式 SX/SY 是缩放目标(手册 `cgact.html`
        // 例 3),照样可绘制;缺省按纹理自然尺寸。
        TextureRef::Asset(_) | TextureRef::Movie { .. } => true,
        TextureRef::SolidBlack1x1 => true,
        TextureRef::Offscreen(id) => offscreens.get(id).copied().unwrap_or(false),
        TextureRef::Snapshot(_) | TextureRef::None => false,
    }
}

fn group_surface_size(frame: &CompositorFrame, id: &LayerId) -> (u32, u32) {
    frame
        .layers
        .iter()
        .find(|layer| &layer.id == id)
        .and_then(|layer| layer.group_size())
        .map_or((frame.viewport.width, frame.viewport.height), |size| {
            (size.width, size.height)
        })
}

fn status_reason(op: &Op) -> Option<&'static str> {
    match op.status() {
        OpStatus::Executable => None,
        OpStatus::Unimplemented(why) => Some(why),
    }
}

fn supported_blend(mode: BlendMode) -> Option<BlendMode> {
    // 归约到官方固定管线**实际执行**的模式:分派链只比 1/2/3/5/6/7/9,
    // 4/8/10..18 没有 case(手册名仅文档)⇒ 按通常路径绘制,不丢层。
    // 见 `yu_gfx::BlendMode::engine_effective` 与 `docs/render-parity.md` §5.2。
    Some(mode.engine_effective())
}

fn layer_alpha(alpha: i16) -> u8 {
    alpha.clamp(0, 255) as u8
}

fn pick_filter(
    frame: &CompositorFrame,
    source_width: u32,
    source_height: u32,
    dest_width: u32,
    dest_height: u32,
) -> FilterMode {
    if dest_width > source_width || dest_height > source_height {
        frame.filter.mag
    } else {
        frame.filter.min
    }
}

fn op_kind(op: &Op) -> &'static str {
    match op {
        Op::Layer(_) => "layer",
        Op::Group(_) => "group",
        Op::Transition(_) => "transition",
        Op::Mask(_) => "mask",
        Op::Copy(_) => "copy",
        Op::Image(_) => "image",
    }
}

fn op_target(op: &Op) -> String {
    match op {
        Op::Layer(layer) => layer.id.display(),
        Op::Group(group) => group.layer.id.display(),
        Op::Transition(transition) => transition.layer.id.display(),
        Op::Mask(mask) => mask.layer.id.display(),
        Op::Copy(copy) => copy.dest.display(),
        Op::Image(image) => image.target.as_ref().unwrap_or(&image.source).display(),
    }
}

/// 只有图像/复制会写层表面;失败时把目标原始字节回传 gfx,撤回烘焙。
fn texture_target_bytes(op: &Op) -> Option<&[u8]> {
    match op {
        Op::Copy(copy) => Some(copy.dest.as_bytes()),
        Op::Image(image) => Some(image.target.as_ref().unwrap_or(&image.source).as_bytes()),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct ImageRef<'a> {
    width: u32,
    height: u32,
    rgba: &'a [u8],
    meta: Option<AlphaMeta>,
}

impl<'a> ImageRef<'a> {
    fn from_texture(texture: &'a Texture) -> Self {
        Self {
            width: texture.width,
            height: texture.height,
            rgba: &texture.rgba,
            meta: None,
        }
    }

    fn from_texture_meta(texture: &'a Texture, meta: AlphaMeta) -> Self {
        Self {
            width: texture.width,
            height: texture.height,
            rgba: &texture.rgba,
            meta: Some(meta),
        }
    }

    fn from_surface(surface: &'a Surface) -> Self {
        Self {
            width: surface.width,
            height: surface.height,
            rgba: &surface.rgba,
            meta: None,
        }
    }

    fn from_surface_meta(surface: &'a Surface, meta: AlphaMeta) -> Self {
        Self {
            width: surface.width,
            height: surface.height,
            rgba: &surface.rgba,
            meta: Some(meta),
        }
    }

    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y as usize) * (self.width as usize) + x as usize) * 4;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }
}

#[derive(Clone, Copy)]
struct TransitionMask<'a> {
    /// 配对纹理基图。psC 取 **R** 通道。
    image: ImageRef<'a>,
    /// `YS_FadeVal`。
    fade: f64,
    /// `YS_FadeVal2` = `TA`。
    fade2: f64,
    /// mask 采样前的显示变换(REVERSE/镜像)。
    transform: yu_gfx::MaskTransform,
}

/// 图层绘制尺寸:引擎 `FBX/FBY` 缩放 × 基础宽高。
///
/// 缩放公式见 [`Layer::affine_scale`];`0` 保持为 0(零尺寸不画)。
fn scaled_dims(layer: &Layer, width: u32, height: u32) -> (f64, f64) {
    let (sx, sy) = layer.affine_scale();
    (f64::from(width) * sx, f64::from(height) * sy)
}

/// Render one bilinear-sampled destination row from `r0_px`/`r1_px` using precomputed
/// 8-bit fixed-point X LUT entries `(x0, x1, iwx, wx)` and row weights `(iwy, wy)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blend_row_bilinear(
    d_px: &mut [[u8; 4]],
    r0_px: &[[u8; 4]],
    r1_px: &[[u8; 4]],
    x_lut: &[(u32, u32, u16, u16)],
    iwy: u16,
    wy: u16,
    alpha: u8,
    eff_blend: BlendMode,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if matches!(eff_blend, BlendMode::Normal | BlendMode::Add)
        || (eff_blend == BlendMode::Screen && alpha == 255)
    {
        use core::arch::wasm32::{
            i16x8, i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul,
            i16x8_splat, u16x8_shr, u32x4, u32x4_splat, u8x16_narrow_i16x8, v128_and,
            v128_any_true, v128_or,
        };
        let alpha_mask = u32x4_splat(0xFF00_0000);
        let c128 = i16x8_splat(128);
        let (d_chunks, d_rem) = d_px.as_chunks_mut::<4>();
        let (l_chunks, l_rem) = x_lut.as_chunks::<4>();
        if wy == 0 || wy == 256 {
            let row = if wy == 0 { r0_px } else { r1_px };
            for (d4, l4) in d_chunks.iter_mut().zip(l_chunks.iter()) {
                let (x00, x10, iw0, w0) = l4[0];
                let (x01, x11, iw1, w1) = l4[1];
                let (x02, x12, iw2, w2) = l4[2];
                let (x03, x13, iw3, w3) = l4[3];
                let v0 = u32x4(
                    u32::from_ne_bytes(row[x00 as usize]),
                    u32::from_ne_bytes(row[x01 as usize]),
                    u32::from_ne_bytes(row[x02 as usize]),
                    u32::from_ne_bytes(row[x03 as usize]),
                );
                let v1 = u32x4(
                    u32::from_ne_bytes(row[x10 as usize]),
                    u32::from_ne_bytes(row[x11 as usize]),
                    u32::from_ne_bytes(row[x12 as usize]),
                    u32::from_ne_bytes(row[x13 as usize]),
                );
                if !v128_any_true(v128_and(v128_or(v0, v1), alpha_mask)) {
                    continue;
                }
                let iw_lo = i16x8(
                    iw0 as i16, iw0 as i16, iw0 as i16, iw0 as i16, iw1 as i16, iw1 as i16,
                    iw1 as i16, iw1 as i16,
                );
                let w_lo = i16x8(
                    w0 as i16, w0 as i16, w0 as i16, w0 as i16, w1 as i16, w1 as i16, w1 as i16,
                    w1 as i16,
                );
                let iw_hi = i16x8(
                    iw2 as i16, iw2 as i16, iw2 as i16, iw2 as i16, iw3 as i16, iw3 as i16,
                    iw3 as i16, iw3 as i16,
                );
                let w_hi = i16x8(
                    w2 as i16, w2 as i16, w2 as i16, w2 as i16, w3 as i16, w3 as i16, w3 as i16,
                    w3 as i16,
                );
                let s_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(i16x8_extend_low_u8x16(v0), iw_lo),
                            i16x8_mul(i16x8_extend_low_u8x16(v1), w_lo),
                        ),
                        c128,
                    ),
                    8,
                );
                let s_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(i16x8_extend_high_u8x16(v0), iw_hi),
                            i16x8_mul(i16x8_extend_high_u8x16(v1), w_hi),
                        ),
                        c128,
                    ),
                    8,
                );
                let sv = u8x16_narrow_i16x8(s_lo, s_hi);
                let mut d_bytes = [
                    d4[0][0], d4[0][1], d4[0][2], d4[0][3], d4[1][0], d4[1][1], d4[1][2],
                    d4[1][3], d4[2][0], d4[2][1], d4[2][2], d4[2][3], d4[3][0], d4[3][1],
                    d4[3][2], d4[3][3],
                ];
                simd_blend_v128_mode(&mut d_bytes, sv, alpha, eff_blend);
                d4[0] = [d_bytes[0], d_bytes[1], d_bytes[2], d_bytes[3]];
                d4[1] = [d_bytes[4], d_bytes[5], d_bytes[6], d_bytes[7]];
                d4[2] = [d_bytes[8], d_bytes[9], d_bytes[10], d_bytes[11]];
                d4[3] = [d_bytes[12], d_bytes[13], d_bytes[14], d_bytes[15]];
            }
        } else {
            let iwy_v = i16x8_splat(iwy as i16);
            let wy_v = i16x8_splat(wy as i16);
            for (d4, l4) in d_chunks.iter_mut().zip(l_chunks.iter()) {
                let (x00, x10, iw0, w0) = l4[0];
                let (x01, x11, iw1, w1) = l4[1];
                let (x02, x12, iw2, w2) = l4[2];
                let (x03, x13, iw3, w3) = l4[3];
                let v00 = u32x4(
                    u32::from_ne_bytes(r0_px[x00 as usize]),
                    u32::from_ne_bytes(r0_px[x01 as usize]),
                    u32::from_ne_bytes(r0_px[x02 as usize]),
                    u32::from_ne_bytes(r0_px[x03 as usize]),
                );
                let v10 = u32x4(
                    u32::from_ne_bytes(r0_px[x10 as usize]),
                    u32::from_ne_bytes(r0_px[x11 as usize]),
                    u32::from_ne_bytes(r0_px[x12 as usize]),
                    u32::from_ne_bytes(r0_px[x13 as usize]),
                );
                let v01 = u32x4(
                    u32::from_ne_bytes(r1_px[x00 as usize]),
                    u32::from_ne_bytes(r1_px[x01 as usize]),
                    u32::from_ne_bytes(r1_px[x02 as usize]),
                    u32::from_ne_bytes(r1_px[x03 as usize]),
                );
                let v11 = u32x4(
                    u32::from_ne_bytes(r1_px[x10 as usize]),
                    u32::from_ne_bytes(r1_px[x11 as usize]),
                    u32::from_ne_bytes(r1_px[x12 as usize]),
                    u32::from_ne_bytes(r1_px[x13 as usize]),
                );
                let a_or = v128_and(v128_or(v128_or(v00, v10), v128_or(v01, v11)), alpha_mask);
                if !v128_any_true(a_or) {
                    continue;
                }
                let iw_lo = i16x8(
                    iw0 as i16, iw0 as i16, iw0 as i16, iw0 as i16, iw1 as i16, iw1 as i16,
                    iw1 as i16, iw1 as i16,
                );
                let w_lo = i16x8(
                    w0 as i16, w0 as i16, w0 as i16, w0 as i16, w1 as i16, w1 as i16, w1 as i16,
                    w1 as i16,
                );
                let iw_hi = i16x8(
                    iw2 as i16, iw2 as i16, iw2 as i16, iw2 as i16, iw3 as i16, iw3 as i16,
                    iw3 as i16, iw3 as i16,
                );
                let w_hi = i16x8(
                    w2 as i16, w2 as i16, w2 as i16, w2 as i16, w3 as i16, w3 as i16, w3 as i16,
                    w3 as i16,
                );
                let top_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(i16x8_extend_low_u8x16(v00), iw_lo),
                            i16x8_mul(i16x8_extend_low_u8x16(v10), w_lo),
                        ),
                        c128,
                    ),
                    8,
                );
                let bot_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(i16x8_extend_low_u8x16(v01), iw_lo),
                            i16x8_mul(i16x8_extend_low_u8x16(v11), w_lo),
                        ),
                        c128,
                    ),
                    8,
                );
                let s_lo = u16x8_shr(
                    i16x8_add(
                        i16x8_add(i16x8_mul(top_lo, iwy_v), i16x8_mul(bot_lo, wy_v)),
                        c128,
                    ),
                    8,
                );
                let top_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(i16x8_extend_high_u8x16(v00), iw_hi),
                            i16x8_mul(i16x8_extend_high_u8x16(v10), w_hi),
                        ),
                        c128,
                    ),
                    8,
                );
                let bot_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(
                            i16x8_mul(i16x8_extend_high_u8x16(v01), iw_hi),
                            i16x8_mul(i16x8_extend_high_u8x16(v11), w_hi),
                        ),
                        c128,
                    ),
                    8,
                );
                let s_hi = u16x8_shr(
                    i16x8_add(
                        i16x8_add(i16x8_mul(top_hi, iwy_v), i16x8_mul(bot_hi, wy_v)),
                        c128,
                    ),
                    8,
                );
                let sv = u8x16_narrow_i16x8(s_lo, s_hi);
                let mut d_bytes = [
                    d4[0][0], d4[0][1], d4[0][2], d4[0][3], d4[1][0], d4[1][1], d4[1][2],
                    d4[1][3], d4[2][0], d4[2][1], d4[2][2], d4[2][3], d4[3][0], d4[3][1],
                    d4[3][2], d4[3][3],
                ];
                simd_blend_v128_mode(&mut d_bytes, sv, alpha, eff_blend);
                d4[0] = [d_bytes[0], d_bytes[1], d_bytes[2], d_bytes[3]];
                d4[1] = [d_bytes[4], d_bytes[5], d_bytes[6], d_bytes[7]];
                d4[2] = [d_bytes[8], d_bytes[9], d_bytes[10], d_bytes[11]];
                d4[3] = [d_bytes[12], d_bytes[13], d_bytes[14], d_bytes[15]];
            }
        }
        for (d, &(x0, x1, iwx, wx)) in d_rem.iter_mut().zip(l_rem.iter()) {
            let p00 = r0_px[x0 as usize];
            let p10 = r0_px[x1 as usize];
            let p01 = r1_px[x0 as usize];
            let p11 = r1_px[x1 as usize];
            if (p00[3] | p10[3] | p01[3] | p11[3]) == 0 {
                continue;
            }
            let src = if wy == 0 {
                yu_render_core::lerp_px_1d(p00, p10, iwx, wx)
            } else if wy == 256 {
                yu_render_core::lerp_px_1d(p01, p11, iwx, wx)
            } else {
                yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy)
            };
            let sa = if alpha == 255 {
                src[3]
            } else {
                mul255(src[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            *d = if eff_blend == BlendMode::Normal {
                blend_normal_px(*d, src, sa)
            } else {
                blend_pixel(*d, src, alpha, sa, eff_blend)
            };
        }
        return;
    }
    if eff_blend == BlendMode::Normal {
        if alpha == 255 {
            if wy == 0 {
                for (d, &(x0, x1, iwx, wx)) in d_px.iter_mut().zip(x_lut.iter()) {
                    let p0 = r0_px[x0 as usize];
                    let p1 = r0_px[x1 as usize];
                    let a_or = p0[3] | p1[3];
                    if a_or == 0 {
                        continue;
                    }
                    let src = yu_render_core::lerp_px_1d(p0, p1, iwx, wx);
                    if (p0[3] & p1[3]) == 255 || src[3] == 255 {
                        *d = [src[0], src[1], src[2], 255];
                    } else if src[3] != 0 {
                        *d = blend_normal_px(*d, src, src[3]);
                    }
                }
            } else if wy == 256 {
                for (d, &(x0, x1, iwx, wx)) in d_px.iter_mut().zip(x_lut.iter()) {
                    let p0 = r1_px[x0 as usize];
                    let p1 = r1_px[x1 as usize];
                    let a_or = p0[3] | p1[3];
                    if a_or == 0 {
                        continue;
                    }
                    let src = yu_render_core::lerp_px_1d(p0, p1, iwx, wx);
                    if (p0[3] & p1[3]) == 255 || src[3] == 255 {
                        *d = [src[0], src[1], src[2], 255];
                    } else if src[3] != 0 {
                        *d = blend_normal_px(*d, src, src[3]);
                    }
                }
            } else {
                for (d, &(x0, x1, iwx, wx)) in d_px.iter_mut().zip(x_lut.iter()) {
                    let p00 = r0_px[x0 as usize];
                    let p10 = r0_px[x1 as usize];
                    let p01 = r1_px[x0 as usize];
                    let p11 = r1_px[x1 as usize];
                    if (p00[3] | p10[3] | p01[3] | p11[3]) == 0 {
                        continue;
                    }
                    let src = yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy);
                    if (p00[3] & p10[3] & p01[3] & p11[3]) == 255 || src[3] == 255 {
                        *d = [src[0], src[1], src[2], 255];
                    } else if src[3] != 0 {
                        *d = blend_normal_px(*d, src, src[3]);
                    }
                }
            }
        } else {
            for (d, &(x0, x1, iwx, wx)) in d_px.iter_mut().zip(x_lut.iter()) {
                let p00 = r0_px[x0 as usize];
                let p10 = r0_px[x1 as usize];
                let p01 = r1_px[x0 as usize];
                let p11 = r1_px[x1 as usize];
                if (p00[3] | p10[3] | p01[3] | p11[3]) == 0 {
                    continue;
                }
                let src = if wy == 0 {
                    yu_render_core::lerp_px_1d(p00, p10, iwx, wx)
                } else if wy == 256 {
                    yu_render_core::lerp_px_1d(p01, p11, iwx, wx)
                } else {
                    yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy)
                };
                let sa = mul255(src[3], alpha);
                if sa != 0 {
                    *d = blend_normal_px(*d, src, sa);
                }
            }
        }
        return;
    }

    let skip_zero_alpha =
        matches!(eff_blend, BlendMode::Add | BlendMode::Subtract | BlendMode::Screen);
    for (d, &(x0, x1, iwx, wx)) in d_px.iter_mut().zip(x_lut.iter()) {
        let p00 = r0_px[x0 as usize];
        let p10 = r0_px[x1 as usize];
        let p01 = r1_px[x0 as usize];
        let p11 = r1_px[x1 as usize];
        if skip_zero_alpha && (p00[3] | p10[3] | p01[3] | p11[3]) == 0 {
            continue;
        }
        let src = yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy);
        let src_alpha = if alpha == 255 {
            src[3]
        } else {
            mul255(src[3], alpha)
        };
        if skip_zero_alpha && src_alpha == 0 {
            continue;
        }
        *d = blend_pixel(*d, src, alpha, src_alpha, eff_blend);
    }
}

#[inline(always)]
fn div255_round(n: u32) -> u8 {
    let t = n + 128;
    ((t + (t >> 8)) >> 8) as u8
}

#[inline(always)]
fn blend_normal_px(dst: [u8; 4], src: [u8; 4], a: u8) -> [u8; 4] {
    if a == 0 {
        return dst;
    }
    if a == 255 {
        return [src[0], src[1], src[2], 255];
    }
    let a32 = u32::from(a);
    let inv = 255 - a32;
    [
        div255_round(u32::from(src[0]) * a32 + u32::from(dst[0]) * inv),
        div255_round(u32::from(src[1]) * a32 + u32::from(dst[1]) * inv),
        div255_round(u32::from(src[2]) * a32 + u32::from(dst[2]) * inv),
        div255_round(a32 * a32 + u32::from(dst[3]) * inv),
    ]
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_load_v128(b: &[u8; 16]) -> core::arch::wasm32::v128 {
    core::arch::wasm32::u32x4(
        u32::from_ne_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_ne_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_ne_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_ne_bytes([b[12], b[13], b[14], b[15]]),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_store_v128(dst: &mut [u8; 16], v: core::arch::wasm32::v128) {
    use core::arch::wasm32::u32x4_extract_lane;
    dst[0..4].copy_from_slice(&u32x4_extract_lane::<0>(v).to_ne_bytes());
    dst[4..8].copy_from_slice(&u32x4_extract_lane::<1>(v).to_ne_bytes());
    dst[8..12].copy_from_slice(&u32x4_extract_lane::<2>(v).to_ne_bytes());
    dst[12..16].copy_from_slice(&u32x4_extract_lane::<3>(v).to_ne_bytes());
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_div255_u16x8(n: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::{i16x8_add, i16x8_splat, u16x8_shr};
    let t = i16x8_add(n, i16x8_splat(128));
    u16x8_shr(i16x8_add(t, u16x8_shr(t, 8)), 8)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_blend_normal_v128_alpha255(dst: &mut [u8; 16], sv: core::arch::wasm32::v128) {
    use core::arch::wasm32::{
        i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat,
        i16x8_sub, i32x4_all_true, i32x4_eq, u32x4_splat, u8x16, u8x16_narrow_i16x8,
        u8x16_swizzle, v128_and, v128_any_true,
    };
    let alpha_mask = u32x4_splat(0xFF00_0000);
    let sa_bits = v128_and(sv, alpha_mask);
    if !v128_any_true(sa_bits) {
        return;
    }
    if i32x4_all_true(i32x4_eq(sa_bits, alpha_mask)) {
        simd_store_v128(dst, sv);
        return;
    }
    let dv = simd_load_v128(dst);
    let a_idx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let av = u8x16_swizzle(sv, a_idx);
    let c255 = i16x8_splat(255);

    let s_lo = i16x8_extend_low_u8x16(sv);
    let d_lo = i16x8_extend_low_u8x16(dv);
    let a_lo = i16x8_extend_low_u8x16(av);
    let inv_lo = i16x8_sub(c255, a_lo);
    let out_lo = simd_div255_u16x8(i16x8_add(i16x8_mul(s_lo, a_lo), i16x8_mul(d_lo, inv_lo)));

    let s_hi = i16x8_extend_high_u8x16(sv);
    let d_hi = i16x8_extend_high_u8x16(dv);
    let a_hi = i16x8_extend_high_u8x16(av);
    let inv_hi = i16x8_sub(c255, a_hi);
    let out_hi = simd_div255_u16x8(i16x8_add(i16x8_mul(s_hi, a_hi), i16x8_mul(d_hi, inv_hi)));

    simd_store_v128(dst, u8x16_narrow_i16x8(out_lo, out_hi));
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_blend_normal_v128_alpha(
    dst: &mut [u8; 16],
    sv: core::arch::wasm32::v128,
    layer_alpha: u8,
) {
    use core::arch::wasm32::{
        i16x8, i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat,
        i16x8_sub, u32x4_splat, u8x16, u8x16_narrow_i16x8, u8x16_swizzle, v128_and, v128_any_true,
        v128_bitselect,
    };
    let alpha_mask = u32x4_splat(0xFF00_0000);
    if !v128_any_true(v128_and(sv, alpha_mask)) {
        return;
    }
    let dv = simd_load_v128(dst);
    let a_idx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let av = u8x16_swizzle(sv, a_idx);
    let c255 = i16x8_splat(255);
    let la_v = i16x8_splat(i16::from(layer_alpha));
    let alpha_lane_sel = i16x8(0, 0, 0, -1, 0, 0, 0, -1);

    let a_lo = simd_div255_u16x8(i16x8_mul(i16x8_extend_low_u8x16(av), la_v));
    let s_lo = v128_bitselect(a_lo, i16x8_extend_low_u8x16(sv), alpha_lane_sel);
    let d_lo = i16x8_extend_low_u8x16(dv);
    let inv_lo = i16x8_sub(c255, a_lo);
    let out_lo = simd_div255_u16x8(i16x8_add(i16x8_mul(s_lo, a_lo), i16x8_mul(d_lo, inv_lo)));

    let a_hi = simd_div255_u16x8(i16x8_mul(i16x8_extend_high_u8x16(av), la_v));
    let s_hi = v128_bitselect(a_hi, i16x8_extend_high_u8x16(sv), alpha_lane_sel);
    let d_hi = i16x8_extend_high_u8x16(dv);
    let inv_hi = i16x8_sub(c255, a_hi);
    let out_hi = simd_div255_u16x8(i16x8_add(i16x8_mul(s_hi, a_hi), i16x8_mul(d_hi, inv_hi)));

    simd_store_v128(dst, u8x16_narrow_i16x8(out_lo, out_hi));
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_blend_add_v128_alpha255(dst: &mut [u8; 16], sv: core::arch::wasm32::v128) {
    use core::arch::wasm32::{
        i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i32x4_all_true, i32x4_eq,
        u32x4_splat, u8x16, u8x16_add_sat, u8x16_narrow_i16x8, u8x16_swizzle, v128_and,
        v128_any_true,
    };
    let alpha_mask = u32x4_splat(0xFF00_0000);
    let sa_bits = v128_and(sv, alpha_mask);
    if !v128_any_true(sa_bits) {
        return;
    }
    let dv = simd_load_v128(dst);
    if i32x4_all_true(i32x4_eq(sa_bits, alpha_mask)) {
        simd_store_v128(dst, u8x16_add_sat(dv, sv));
        return;
    }
    let a_idx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let av = u8x16_swizzle(sv, a_idx);
    let add_lo = simd_div255_u16x8(i16x8_mul(
        i16x8_extend_low_u8x16(sv),
        i16x8_extend_low_u8x16(av),
    ));
    let add_hi = simd_div255_u16x8(i16x8_mul(
        i16x8_extend_high_u8x16(sv),
        i16x8_extend_high_u8x16(av),
    ));
    simd_store_v128(dst, u8x16_add_sat(dv, u8x16_narrow_i16x8(add_lo, add_hi)));
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_blend_add_v128_alpha(
    dst: &mut [u8; 16],
    sv: core::arch::wasm32::v128,
    layer_alpha: u8,
) {
    use core::arch::wasm32::{
        i16x8, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat,
        u32x4_splat, u8x16, u8x16_add_sat, u8x16_narrow_i16x8, u8x16_swizzle, v128_and,
        v128_any_true, v128_bitselect,
    };
    let alpha_mask = u32x4_splat(0xFF00_0000);
    if !v128_any_true(v128_and(sv, alpha_mask)) {
        return;
    }
    let dv = simd_load_v128(dst);
    let a_idx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let av = u8x16_swizzle(sv, a_idx);
    let la_v = i16x8_splat(i16::from(layer_alpha));
    let alpha_lane_sel = i16x8(0, 0, 0, -1, 0, 0, 0, -1);

    let a_lo = simd_div255_u16x8(i16x8_mul(i16x8_extend_low_u8x16(av), la_v));
    let s_lo = v128_bitselect(a_lo, i16x8_extend_low_u8x16(sv), alpha_lane_sel);
    let add_lo = simd_div255_u16x8(i16x8_mul(s_lo, a_lo));

    let a_hi = simd_div255_u16x8(i16x8_mul(i16x8_extend_high_u8x16(av), la_v));
    let s_hi = v128_bitselect(a_hi, i16x8_extend_high_u8x16(sv), alpha_lane_sel);
    let add_hi = simd_div255_u16x8(i16x8_mul(s_hi, a_hi));

    simd_store_v128(dst, u8x16_add_sat(dv, u8x16_narrow_i16x8(add_lo, add_hi)));
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_blend_screen_v128_alpha255(dst: &mut [u8; 16], sv: core::arch::wasm32::v128) {
    use core::arch::wasm32::{
        i16x8, i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i16x8_sub,
        u32x4_splat, u8x16, u8x16_narrow_i16x8, u8x16_swizzle, v128_and, v128_any_true,
        v128_bitselect,
    };
    let alpha_mask = u32x4_splat(0xFF00_0000);
    if !v128_any_true(v128_and(sv, alpha_mask)) {
        return;
    }
    let dv = simd_load_v128(dst);
    let a_idx = u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let av = u8x16_swizzle(sv, a_idx);
    let alpha_lane_sel = i16x8(0, 0, 0, -1, 0, 0, 0, -1);

    let a_lo = i16x8_extend_low_u8x16(av);
    let se_lo = v128_bitselect(
        a_lo,
        simd_div255_u16x8(i16x8_mul(i16x8_extend_low_u8x16(sv), a_lo)),
        alpha_lane_sel,
    );
    let d_lo = i16x8_extend_low_u8x16(dv);
    let out_lo = i16x8_sub(i16x8_add(se_lo, d_lo), simd_div255_u16x8(i16x8_mul(se_lo, d_lo)));

    let a_hi = i16x8_extend_high_u8x16(av);
    let se_hi = v128_bitselect(
        a_hi,
        simd_div255_u16x8(i16x8_mul(i16x8_extend_high_u8x16(sv), a_hi)),
        alpha_lane_sel,
    );
    let d_hi = i16x8_extend_high_u8x16(dv);
    let out_hi = i16x8_sub(i16x8_add(se_hi, d_hi), simd_div255_u16x8(i16x8_mul(se_hi, d_hi)));

    simd_store_v128(dst, u8x16_narrow_i16x8(out_lo, out_hi));
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_blend_v128_mode(
    dst: &mut [u8; 16],
    sv: core::arch::wasm32::v128,
    alpha: u8,
    eff_blend: BlendMode,
) {
    match eff_blend {
        BlendMode::Normal => {
            if alpha == 255 {
                simd_blend_normal_v128_alpha255(dst, sv);
            } else {
                simd_blend_normal_v128_alpha(dst, sv, alpha);
            }
        }
        BlendMode::Add => {
            if alpha == 255 {
                simd_blend_add_v128_alpha255(dst, sv);
            } else {
                simd_blend_add_v128_alpha(dst, sv, alpha);
            }
        }
        BlendMode::Screen => {
            debug_assert_eq!(alpha, 255);
            simd_blend_screen_v128_alpha255(dst, sv);
        }
        _ => unreachable!(),
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn simd_lerp_1d_4px(
    v0: core::arch::wasm32::v128,
    v1: core::arch::wasm32::v128,
    iw_v: core::arch::wasm32::v128,
    w_v: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::{
        i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat,
        u16x8_shr, u8x16_narrow_i16x8,
    };
    let c128 = i16x8_splat(128);
    let lo = u16x8_shr(
        i16x8_add(
            i16x8_add(
                i16x8_mul(i16x8_extend_low_u8x16(v0), iw_v),
                i16x8_mul(i16x8_extend_low_u8x16(v1), w_v),
            ),
            c128,
        ),
        8,
    );
    let hi = u16x8_shr(
        i16x8_add(
            i16x8_add(
                i16x8_mul(i16x8_extend_high_u8x16(v0), iw_v),
                i16x8_mul(i16x8_extend_high_u8x16(v1), w_v),
            ),
            c128,
        ),
        8,
    );
    u8x16_narrow_i16x8(lo, hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn simd_bilinear_4px(
    v00: core::arch::wasm32::v128,
    v10: core::arch::wasm32::v128,
    v01: core::arch::wasm32::v128,
    v11: core::arch::wasm32::v128,
    iwx_v: core::arch::wasm32::v128,
    wx_v: core::arch::wasm32::v128,
    iwy_v: core::arch::wasm32::v128,
    wy_v: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::{
        i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat,
        u16x8_shr, u8x16_narrow_i16x8,
    };
    let c128 = i16x8_splat(128);
    let top_lo = u16x8_shr(
        i16x8_add(
            i16x8_add(
                i16x8_mul(i16x8_extend_low_u8x16(v00), iwx_v),
                i16x8_mul(i16x8_extend_low_u8x16(v10), wx_v),
            ),
            c128,
        ),
        8,
    );
    let bot_lo = u16x8_shr(
        i16x8_add(
            i16x8_add(
                i16x8_mul(i16x8_extend_low_u8x16(v01), iwx_v),
                i16x8_mul(i16x8_extend_low_u8x16(v11), wx_v),
            ),
            c128,
        ),
        8,
    );
    let s_lo = u16x8_shr(
        i16x8_add(
            i16x8_add(i16x8_mul(top_lo, iwy_v), i16x8_mul(bot_lo, wy_v)),
            c128,
        ),
        8,
    );

    let top_hi = u16x8_shr(
        i16x8_add(
            i16x8_add(
                i16x8_mul(i16x8_extend_high_u8x16(v00), iwx_v),
                i16x8_mul(i16x8_extend_high_u8x16(v10), wx_v),
            ),
            c128,
        ),
        8,
    );
    let bot_hi = u16x8_shr(
        i16x8_add(
            i16x8_add(
                i16x8_mul(i16x8_extend_high_u8x16(v01), iwx_v),
                i16x8_mul(i16x8_extend_high_u8x16(v11), wx_v),
            ),
            c128,
        ),
        8,
    );
    let s_hi = u16x8_shr(
        i16x8_add(
            i16x8_add(i16x8_mul(top_hi, iwy_v), i16x8_mul(bot_hi, wy_v)),
            c128,
        ),
        8,
    );
    u8x16_narrow_i16x8(s_lo, s_hi)
}

#[inline(always)]
fn blend_row_normal_direct(dst_row: &mut [u8], src_row: &[u8], alpha: u8) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (d_chunks, d_rem) = dst_row.as_chunks_mut::<16>();
        let (s_chunks, s_rem) = src_row.as_chunks::<16>();
        if alpha == 255 {
            for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                simd_blend_normal_v128_alpha255(d, simd_load_v128(s));
            }
        } else {
            for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                simd_blend_normal_v128_alpha(d, simd_load_v128(s), alpha);
            }
        }
        for (d, s) in d_rem.chunks_exact_mut(4).zip(s_rem.chunks_exact(4)) {
            let sa = if alpha == 255 {
                s[3]
            } else {
                mul255(s[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            if sa == 255 {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = 255;
            } else {
                let out = blend_normal_px([d[0], d[1], d[2], d[3]], [s[0], s[1], s[2], s[3]], sa);
                d.copy_from_slice(&out);
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        if alpha == 255 {
            for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                let sa = s[3];
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                    d[3] = 255;
                } else {
                    let a = u32::from(sa);
                    let inv = 255 - a;
                    d[0] = div255_round(u32::from(s[0]) * a + u32::from(d[0]) * inv);
                    d[1] = div255_round(u32::from(s[1]) * a + u32::from(d[1]) * inv);
                    d[2] = div255_round(u32::from(s[2]) * a + u32::from(d[2]) * inv);
                    d[3] = div255_round(a * a + u32::from(d[3]) * inv);
                }
            }
        } else {
            for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                if s[3] == 0 {
                    continue;
                }
                let sa = mul255(s[3], alpha);
                if sa == 0 {
                    continue;
                }
                let a = u32::from(sa);
                let inv = 255 - a;
                d[0] = div255_round(u32::from(s[0]) * a + u32::from(d[0]) * inv);
                d[1] = div255_round(u32::from(s[1]) * a + u32::from(d[1]) * inv);
                d[2] = div255_round(u32::from(s[2]) * a + u32::from(d[2]) * inv);
                d[3] = div255_round(a * a + u32::from(d[3]) * inv);
            }
        }
    }
}

#[inline(always)]
fn blend_row_add_direct(dst_row: &mut [u8], src_row: &[u8], alpha: u8) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (d_chunks, d_rem) = dst_row.as_chunks_mut::<16>();
        let (s_chunks, s_rem) = src_row.as_chunks::<16>();
        if alpha == 255 {
            for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                simd_blend_add_v128_alpha255(d, simd_load_v128(s));
            }
        } else {
            for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                simd_blend_add_v128_alpha(d, simd_load_v128(s), alpha);
            }
        }
        for (d, s) in d_rem.chunks_exact_mut(4).zip(s_rem.chunks_exact(4)) {
            let sa = if alpha == 255 {
                s[3]
            } else {
                mul255(s[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            let a = u32::from(sa);
            d[0] = d[0].saturating_add(div255_round(u32::from(s[0]) * a));
            d[1] = d[1].saturating_add(div255_round(u32::from(s[1]) * a));
            d[2] = d[2].saturating_add(div255_round(u32::from(s[2]) * a));
            d[3] = d[3].saturating_add(div255_round(a * a));
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
            if s[3] == 0 {
                continue;
            }
            let sa = if alpha == 255 {
                s[3]
            } else {
                mul255(s[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            let a = u32::from(sa);
            d[0] = d[0].saturating_add(div255_round(u32::from(s[0]) * a));
            d[1] = d[1].saturating_add(div255_round(u32::from(s[1]) * a));
            d[2] = d[2].saturating_add(div255_round(u32::from(s[2]) * a));
            d[3] = d[3].saturating_add(div255_round(a * a));
        }
    }
}

#[inline(always)]
fn blend_row_screen_direct_alpha255(dst_row: &mut [u8], src_row: &[u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (d_chunks, d_rem) = dst_row.as_chunks_mut::<16>();
        let (s_chunks, s_rem) = src_row.as_chunks::<16>();
        for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
            simd_blend_screen_v128_alpha255(d, simd_load_v128(s));
        }
        for (d, s) in d_rem.chunks_exact_mut(4).zip(s_rem.chunks_exact(4)) {
            if s[3] == 0 {
                continue;
            }
            let out = blend_pixel(
                [d[0], d[1], d[2], d[3]],
                [s[0], s[1], s[2], s[3]],
                255,
                s[3],
                BlendMode::Screen,
            );
            d.copy_from_slice(&out);
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
            if s[3] == 0 {
                continue;
            }
            let out = blend_pixel(
                [d[0], d[1], d[2], d[3]],
                [s[0], s[1], s[2], s[3]],
                255,
                s[3],
                BlendMode::Screen,
            );
            d.copy_from_slice(&out);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContiguousXRun {
    dst_start: usize,
    dst_end: usize,
    src_start: usize,
    iwx: u16,
    wx: u16,
}

/// Detects a contiguous 1:1 horizontal sampling run with constant fixed-point weight
/// (typical for subpixel-positioned unscaled sprites) so bilinear sampling and blending
/// can run 4 pixels at a time with SIMD128 while edge-clamped pixels use the general LUT path.
fn find_contiguous_x_run(x_lut: &[(u32, u32, u16, u16)]) -> Option<ContiguousXRun> {
    if x_lut.len() < 4 {
        return None;
    }
    for start in 0..x_lut.len().min(3) {
        let (x0, x1, iwx, wx) = x_lut[start];
        if wx == 0 {
            let mut end = start + 1;
            while end < x_lut.len() {
                let (nx0, _, niwx, nwx) = x_lut[end];
                if nx0 == x0 + (end - start) as u32 && nwx == 0 && niwx == 256 {
                    end += 1;
                } else {
                    break;
                }
            }
            if end - start >= 4 {
                return Some(ContiguousXRun {
                    dst_start: start,
                    dst_end: end,
                    src_start: x0 as usize,
                    iwx: 256,
                    wx: 0,
                });
            }
        } else if wx == 256 {
            let mut end = start + 1;
            while end < x_lut.len() {
                let (_, nx1, niwx, nwx) = x_lut[end];
                if nx1 == x1 + (end - start) as u32 && nwx == 256 && niwx == 0 {
                    end += 1;
                } else {
                    break;
                }
            }
            if end - start >= 4 {
                return Some(ContiguousXRun {
                    dst_start: start,
                    dst_end: end,
                    src_start: x1 as usize,
                    iwx: 256,
                    wx: 0,
                });
            }
        } else if x1 == x0 + 1 {
            let mut end = start + 1;
            while end < x_lut.len() {
                let (nx0, nx1, niwx, nwx) = x_lut[end];
                let expected = x0 + (end - start) as u32;
                if nx0 == expected && nx1 == expected + 1 && niwx == iwx && nwx == wx {
                    end += 1;
                } else {
                    break;
                }
            }
            if end - start >= 4 {
                return Some(ContiguousXRun {
                    dst_start: start,
                    dst_end: end,
                    src_start: x0 as usize,
                    iwx,
                    wx,
                });
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn blend_row_bilinear_contiguous(
    dst_bytes: &mut [u8],
    r0_bytes: &[u8],
    r1_bytes: &[u8],
    run: ContiguousXRun,
    iwy: u16,
    wy: u16,
    alpha: u8,
    eff_blend: BlendMode,
) {
    let len = run.dst_end - run.dst_start;
    let d_slice = &mut dst_bytes[run.dst_start * 4..run.dst_end * 4];
    let s0_off = run.src_start * 4;
    let s0_end = (run.src_start + len) * 4;

    if run.wx == 0 {
        if wy == 0 {
            let s_slice = &r0_bytes[s0_off..s0_end];
            match eff_blend {
                BlendMode::Normal => blend_row_normal_direct(d_slice, s_slice, alpha),
                BlendMode::Add => blend_row_add_direct(d_slice, s_slice, alpha),
                BlendMode::Screen => blend_row_screen_direct_alpha255(d_slice, s_slice),
                _ => unreachable!(),
            }
            return;
        }
        if wy == 256 {
            let s_slice = &r1_bytes[s0_off..s0_end];
            match eff_blend {
                BlendMode::Normal => blend_row_normal_direct(d_slice, s_slice, alpha),
                BlendMode::Add => blend_row_add_direct(d_slice, s_slice, alpha),
                BlendMode::Screen => blend_row_screen_direct_alpha255(d_slice, s_slice),
                _ => unreachable!(),
            }
            return;
        }
        // 1D vertical lerp only.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::{i16x8_splat, u32x4_splat, v128_and, v128_any_true, v128_or};
            let alpha_mask = u32x4_splat(0xFF00_0000);
            let iwy_v = i16x8_splat(iwy as i16);
            let wy_v = i16x8_splat(wy as i16);
            let (d_chunks, d_rem) = d_slice.as_chunks_mut::<16>();
            let (a_chunks, a_rem) = r0_bytes[s0_off..s0_end].as_chunks::<16>();
            let (b_chunks, b_rem) = r1_bytes[s0_off..s0_end].as_chunks::<16>();
            for ((d, a), b) in d_chunks.iter_mut().zip(a_chunks.iter()).zip(b_chunks.iter()) {
                let va = simd_load_v128(a);
                let vb = simd_load_v128(b);
                if !v128_any_true(v128_and(v128_or(va, vb), alpha_mask)) {
                    continue;
                }
                let sv = simd_lerp_1d_4px(va, vb, iwy_v, wy_v);
                simd_blend_v128_mode(d, sv, alpha, eff_blend);
            }
            for ((d, a), b) in d_rem
                .chunks_exact_mut(4)
                .zip(a_rem.chunks_exact(4))
                .zip(b_rem.chunks_exact(4))
            {
                if (a[3] | b[3]) == 0 {
                    continue;
                }
                let src = yu_render_core::lerp_px_1d(
                    [a[0], a[1], a[2], a[3]],
                    [b[0], b[1], b[2], b[3]],
                    iwy,
                    wy,
                );
                let sa = if alpha == 255 {
                    src[3]
                } else {
                    mul255(src[3], alpha)
                };
                if sa == 0 {
                    continue;
                }
                let out = if eff_blend == BlendMode::Normal {
                    blend_normal_px([d[0], d[1], d[2], d[3]], src, sa)
                } else {
                    blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, sa, eff_blend)
                };
                d.copy_from_slice(&out);
            }
            return;
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for ((d, a), b) in d_slice
                .chunks_exact_mut(4)
                .zip(r0_bytes[s0_off..s0_end].chunks_exact(4))
                .zip(r1_bytes[s0_off..s0_end].chunks_exact(4))
            {
                if (a[3] | b[3]) == 0 {
                    continue;
                }
                let src = yu_render_core::lerp_px_1d(
                    [a[0], a[1], a[2], a[3]],
                    [b[0], b[1], b[2], b[3]],
                    iwy,
                    wy,
                );
                let sa = if alpha == 255 {
                    src[3]
                } else {
                    mul255(src[3], alpha)
                };
                if sa == 0 {
                    continue;
                }
                let out = if eff_blend == BlendMode::Normal {
                    blend_normal_px([d[0], d[1], d[2], d[3]], src, sa)
                } else {
                    blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, sa, eff_blend)
                };
                d.copy_from_slice(&out);
            }
            return;
        }
    }

    let s1_off = (run.src_start + 1) * 4;
    let s1_end = (run.src_start + len + 1) * 4;

    if wy == 0 || wy == 256 {
        // 1D horizontal lerp only.
        let row = if wy == 0 { r0_bytes } else { r1_bytes };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::{i16x8_splat, u32x4_splat, v128_and, v128_any_true, v128_or};
            let alpha_mask = u32x4_splat(0xFF00_0000);
            let iwx_v = i16x8_splat(run.iwx as i16);
            let wx_v = i16x8_splat(run.wx as i16);
            let (d_chunks, d_rem) = d_slice.as_chunks_mut::<16>();
            let (a_chunks, a_rem) = row[s0_off..s0_end].as_chunks::<16>();
            let (b_chunks, b_rem) = row[s1_off..s1_end].as_chunks::<16>();
            for ((d, a), b) in d_chunks.iter_mut().zip(a_chunks.iter()).zip(b_chunks.iter()) {
                let va = simd_load_v128(a);
                let vb = simd_load_v128(b);
                if !v128_any_true(v128_and(v128_or(va, vb), alpha_mask)) {
                    continue;
                }
                let sv = simd_lerp_1d_4px(va, vb, iwx_v, wx_v);
                simd_blend_v128_mode(d, sv, alpha, eff_blend);
            }
            for ((d, a), b) in d_rem
                .chunks_exact_mut(4)
                .zip(a_rem.chunks_exact(4))
                .zip(b_rem.chunks_exact(4))
            {
                if (a[3] | b[3]) == 0 {
                    continue;
                }
                let src = yu_render_core::lerp_px_1d(
                    [a[0], a[1], a[2], a[3]],
                    [b[0], b[1], b[2], b[3]],
                    run.iwx,
                    run.wx,
                );
                let sa = if alpha == 255 {
                    src[3]
                } else {
                    mul255(src[3], alpha)
                };
                if sa == 0 {
                    continue;
                }
                let out = if eff_blend == BlendMode::Normal {
                    blend_normal_px([d[0], d[1], d[2], d[3]], src, sa)
                } else {
                    blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, sa, eff_blend)
                };
                d.copy_from_slice(&out);
            }
            return;
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for ((d, a), b) in d_slice
                .chunks_exact_mut(4)
                .zip(row[s0_off..s0_end].chunks_exact(4))
                .zip(row[s1_off..s1_end].chunks_exact(4))
            {
                if (a[3] | b[3]) == 0 {
                    continue;
                }
                let src = yu_render_core::lerp_px_1d(
                    [a[0], a[1], a[2], a[3]],
                    [b[0], b[1], b[2], b[3]],
                    run.iwx,
                    run.wx,
                );
                let sa = if alpha == 255 {
                    src[3]
                } else {
                    mul255(src[3], alpha)
                };
                if sa == 0 {
                    continue;
                }
                let out = if eff_blend == BlendMode::Normal {
                    blend_normal_px([d[0], d[1], d[2], d[3]], src, sa)
                } else {
                    blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, sa, eff_blend)
                };
                d.copy_from_slice(&out);
            }
            return;
        }
    }

    // Full 2D bilinear lerp + blend.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{i16x8_splat, u32x4_splat, v128_and, v128_any_true, v128_or};
        let alpha_mask = u32x4_splat(0xFF00_0000);
        let iwx_v = i16x8_splat(run.iwx as i16);
        let wx_v = i16x8_splat(run.wx as i16);
        let iwy_v = i16x8_splat(iwy as i16);
        let wy_v = i16x8_splat(wy as i16);
        let (d_chunks, d_rem) = d_slice.as_chunks_mut::<16>();
        let (p00_chunks, p00_rem) = r0_bytes[s0_off..s0_end].as_chunks::<16>();
        let (p10_chunks, p10_rem) = r0_bytes[s1_off..s1_end].as_chunks::<16>();
        let (p01_chunks, p01_rem) = r1_bytes[s0_off..s0_end].as_chunks::<16>();
        let (p11_chunks, p11_rem) = r1_bytes[s1_off..s1_end].as_chunks::<16>();
        for ((((d, c00), c10), c01), c11) in d_chunks
            .iter_mut()
            .zip(p00_chunks.iter())
            .zip(p10_chunks.iter())
            .zip(p01_chunks.iter())
            .zip(p11_chunks.iter())
        {
            let v00 = simd_load_v128(c00);
            let v10 = simd_load_v128(c10);
            let v01 = simd_load_v128(c01);
            let v11 = simd_load_v128(c11);
            let a_or = v128_and(v128_or(v128_or(v00, v10), v128_or(v01, v11)), alpha_mask);
            if !v128_any_true(a_or) {
                continue;
            }
            let sv = simd_bilinear_4px(v00, v10, v01, v11, iwx_v, wx_v, iwy_v, wy_v);
            simd_blend_v128_mode(d, sv, alpha, eff_blend);
        }
        for ((((d, c00), c10), c01), c11) in d_rem
            .chunks_exact_mut(4)
            .zip(p00_rem.chunks_exact(4))
            .zip(p10_rem.chunks_exact(4))
            .zip(p01_rem.chunks_exact(4))
            .zip(p11_rem.chunks_exact(4))
        {
            if (c00[3] | c10[3] | c01[3] | c11[3]) == 0 {
                continue;
            }
            let src = yu_render_core::bilinear_lerp_px(
                [c00[0], c00[1], c00[2], c00[3]],
                [c10[0], c10[1], c10[2], c10[3]],
                [c01[0], c01[1], c01[2], c01[3]],
                [c11[0], c11[1], c11[2], c11[3]],
                run.iwx,
                run.wx,
                iwy,
                wy,
            );
            let sa = if alpha == 255 {
                src[3]
            } else {
                mul255(src[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            let out = if eff_blend == BlendMode::Normal {
                blend_normal_px([d[0], d[1], d[2], d[3]], src, sa)
            } else {
                blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, sa, eff_blend)
            };
            d.copy_from_slice(&out);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((((d, c00), c10), c01), c11) in d_slice
            .chunks_exact_mut(4)
            .zip(r0_bytes[s0_off..s0_end].chunks_exact(4))
            .zip(r0_bytes[s1_off..s1_end].chunks_exact(4))
            .zip(r1_bytes[s0_off..s0_end].chunks_exact(4))
            .zip(r1_bytes[s1_off..s1_end].chunks_exact(4))
        {
            if (c00[3] | c10[3] | c01[3] | c11[3]) == 0 {
                continue;
            }
            let src = yu_render_core::bilinear_lerp_px(
                [c00[0], c00[1], c00[2], c00[3]],
                [c10[0], c10[1], c10[2], c10[3]],
                [c01[0], c01[1], c01[2], c01[3]],
                [c11[0], c11[1], c11[2], c11[3]],
                run.iwx,
                run.wx,
                iwy,
                wy,
            );
            let sa = if alpha == 255 {
                src[3]
            } else {
                mul255(src[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            let out = if eff_blend == BlendMode::Normal {
                blend_normal_px([d[0], d[1], d[2], d[3]], src, sa)
            } else {
                blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, sa, eff_blend)
            };
            d.copy_from_slice(&out);
        }
    }
}

fn blend_row_normal_solid(dst_row: &mut [u8], src: [u8; 4], sa: u8) {
    if sa == 0 {
        return;
    }
    if sa == 255 {
        yu_render_core::fill_rgba_pattern(dst_row, [src[0], src[1], src[2], 255]);
        return;
    }
    let a = u32::from(sa);
    let inv = 255 - a;
    let sr = u32::from(src[0]) * a;
    let sg = u32::from(src[1]) * a;
    let sb = u32::from(src[2]) * a;
    let sa2 = a * a;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i16x8, i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul,
            i16x8_splat, u32x4, u32x4_extract_lane, u8x16_narrow_i16x8,
        };
        let src_term = i16x8(
            sr as i16,
            sg as i16,
            sb as i16,
            sa2 as i16,
            sr as i16,
            sg as i16,
            sb as i16,
            sa2 as i16,
        );
        let inv_v = i16x8_splat(inv as i16);
        let (chunks, rem) = dst_row.as_chunks_mut::<16>();
        for d in chunks {
            let dv = u32x4(
                u32::from_ne_bytes([d[0], d[1], d[2], d[3]]),
                u32::from_ne_bytes([d[4], d[5], d[6], d[7]]),
                u32::from_ne_bytes([d[8], d[9], d[10], d[11]]),
                u32::from_ne_bytes([d[12], d[13], d[14], d[15]]),
            );
            let out_lo =
                simd_div255_u16x8(i16x8_add(src_term, i16x8_mul(i16x8_extend_low_u8x16(dv), inv_v)));
            let out_hi = simd_div255_u16x8(i16x8_add(
                src_term,
                i16x8_mul(i16x8_extend_high_u8x16(dv), inv_v),
            ));
            let res = u8x16_narrow_i16x8(out_lo, out_hi);
            d[0..4].copy_from_slice(&u32x4_extract_lane::<0>(res).to_ne_bytes());
            d[4..8].copy_from_slice(&u32x4_extract_lane::<1>(res).to_ne_bytes());
            d[8..12].copy_from_slice(&u32x4_extract_lane::<2>(res).to_ne_bytes());
            d[12..16].copy_from_slice(&u32x4_extract_lane::<3>(res).to_ne_bytes());
        }
        for d in rem.chunks_exact_mut(4) {
            d[0] = div255_round(sr + u32::from(d[0]) * inv);
            d[1] = div255_round(sg + u32::from(d[1]) * inv);
            d[2] = div255_round(sb + u32::from(d[2]) * inv);
            d[3] = div255_round(sa2 + u32::from(d[3]) * inv);
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for d in dst_row.chunks_exact_mut(4) {
        d[0] = div255_round(sr + u32::from(d[0]) * inv);
        d[1] = div255_round(sg + u32::from(d[1]) * inv);
        d[2] = div255_round(sb + u32::from(d[2]) * inv);
        d[3] = div255_round(sa2 + u32::from(d[3]) * inv);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blend_deferred_bilinear_edge(
    dst_px: &mut [[u8; 4]],
    row0: Option<&[[u8; 4]]>,
    row1: Option<&[[u8; 4]]>,
    x_lut: &[(u32, u32, u16, u16)],
    range: std::ops::Range<usize>,
    iwy: u16,
    wy: u16,
    alpha: u8,
    eff_blend: BlendMode,
) {
    for dx in range {
        let (i0, i1, iwx, wx) = x_lut[dx];
        let p00 = match (row0, i0 != u32::MAX) {
            (Some(r), true) => r[i0 as usize],
            _ => [0, 0, 0, 0],
        };
        let p10 = match (row0, i1 != u32::MAX) {
            (Some(r), true) => r[i1 as usize],
            _ => [0, 0, 0, 0],
        };
        let p01 = match (row1, i0 != u32::MAX) {
            (Some(r), true) => r[i0 as usize],
            _ => [0, 0, 0, 0],
        };
        let p11 = match (row1, i1 != u32::MAX) {
            (Some(r), true) => r[i1 as usize],
            _ => [0, 0, 0, 0],
        };
        if (p00[3] | p10[3] | p01[3] | p11[3]) == 0 {
            continue;
        }
        let src = yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy);
        let sa = if alpha == 255 {
            src[3]
        } else {
            mul255(src[3], alpha)
        };
        if sa == 0 {
            continue;
        }
        dst_px[dx] = if eff_blend == BlendMode::Normal {
            blend_normal_px(dst_px[dx], src, sa)
        } else {
            blend_pixel(dst_px[dx], src, alpha, sa, eff_blend)
        };
    }
}

#[inline(always)]
fn blend_deferred_nearest_row(
    dst_px: &mut [[u8; 4]],
    src_px: &[[u8; 4]],
    x_lut: &[u32],
    alpha: u8,
    eff_blend: BlendMode,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if matches!(eff_blend, BlendMode::Normal | BlendMode::Add)
        || (eff_blend == BlendMode::Screen && alpha == 255)
    {
        use core::arch::wasm32::u32x4;
        let (d_chunks, d_rem) = dst_px.as_chunks_mut::<4>();
        let (l_chunks, l_rem) = x_lut.as_chunks::<4>();
        for (d4, &[x0, x1, x2, x3]) in d_chunks.iter_mut().zip(l_chunks.iter()) {
            let sv = u32x4(
                u32::from_ne_bytes(src_px[x0 as usize]),
                u32::from_ne_bytes(src_px[x1 as usize]),
                u32::from_ne_bytes(src_px[x2 as usize]),
                u32::from_ne_bytes(src_px[x3 as usize]),
            );
            let mut d_bytes = [
                d4[0][0], d4[0][1], d4[0][2], d4[0][3], d4[1][0], d4[1][1], d4[1][2], d4[1][3],
                d4[2][0], d4[2][1], d4[2][2], d4[2][3], d4[3][0], d4[3][1], d4[3][2], d4[3][3],
            ];
            simd_blend_v128_mode(&mut d_bytes, sv, alpha, eff_blend);
            d4[0] = [d_bytes[0], d_bytes[1], d_bytes[2], d_bytes[3]];
            d4[1] = [d_bytes[4], d_bytes[5], d_bytes[6], d_bytes[7]];
            d4[2] = [d_bytes[8], d_bytes[9], d_bytes[10], d_bytes[11]];
            d4[3] = [d_bytes[12], d_bytes[13], d_bytes[14], d_bytes[15]];
        }
        for (d, &sx) in d_rem.iter_mut().zip(l_rem.iter()) {
            let src = src_px[sx as usize];
            let sa = if alpha == 255 {
                src[3]
            } else {
                mul255(src[3], alpha)
            };
            if sa == 0 {
                continue;
            }
            *d = if eff_blend == BlendMode::Normal {
                blend_normal_px(*d, src, sa)
            } else {
                blend_pixel(*d, src, alpha, sa, eff_blend)
            };
        }
        return;
    }
    for (d, &sx) in dst_px.iter_mut().zip(x_lut.iter()) {
        let src = src_px[sx as usize];
        let sa = if alpha == 255 {
            src[3]
        } else {
            mul255(src[3], alpha)
        };
        if sa == 0 {
            continue;
        }
        *d = if eff_blend == BlendMode::Normal {
            blend_normal_px(*d, src, sa)
        } else {
            blend_pixel(*d, src, alpha, sa, eff_blend)
        };
    }
}

/// Fused single-pass `scale_region_rgba` + `draw_image` for deferred `SizeNearest`/`SizeBilinear`.
/// Bit-exact with materializing `scale_region_rgba` and drawing it at integer `(x_i, y_i)`
/// with 1:1 scale and zero-alpha-noop blend mode (`Normal`/`Add`/`Subtract`/`Screen`).
fn draw_deferred_size(
    dst: &mut Surface,
    deferred: &DeferredSize,
    x_i: i64,
    y_i: i64,
    alpha: u8,
    eff_blend: BlendMode,
) {
    let (src_w, src_h, src_rgba) = deferred.source.dims_and_rgba();
    let (dw, dh) = (deferred.dw, deferred.dh);
    if dw == 0 || dh == 0 || src_w == 0 || src_h == 0 || dst.width == 0 || dst.height == 0 {
        return;
    }
    let clip_x0 = x_i.max(0);
    let clip_y0 = y_i.max(0);
    let clip_x1 = (x_i + i64::from(dw)).min(i64::from(dst.width));
    let clip_y1 = (y_i + i64::from(dh)).min(i64::from(dst.height));
    if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
        return;
    }
    let sw = i64::from(src_w);
    let sh = i64::from(src_h);
    let (x0, y0, x1, y1) = match deferred.region {
        Some((x, y, x2, y2)) => (x, y, x2, y2),
        None => (0, 0, sw - 1, sh - 1),
    };
    let cw = (x1 - x0 + 1).max(1);
    let ch = (y1 - y0 + 1).max(1);
    let src_stride = src_w as usize * 4;
    let dst_stride = dst.width as usize * 4;

    // Fast path 1: 1:1 crop (cw == dw && ch == dh) — direct SIMD row blend straight from source.
    if cw == i64::from(dw) && ch == i64::from(dh) {
        let vis_dst_x0 = clip_x0.max(x_i - x0);
        let vis_dst_x1 = clip_x1.min(x_i + sw - x0);
        let vis_dst_y0 = clip_y0.max(y_i - y0);
        let vis_dst_y1 = clip_y1.min(y_i + sh - y0);
        if vis_dst_x1 <= vis_dst_x0 || vis_dst_y1 <= vis_dst_y0 {
            return;
        }
        let span_bytes = (vis_dst_x1 - vis_dst_x0) as usize * 4;
        let src_x_off = (vis_dst_x0 - x_i + x0) as usize * 4;
        let dst_x_off = vis_dst_x0 as usize * 4;
        for dst_y in vis_dst_y0..vis_dst_y1 {
            let sy = (dst_y - y_i + y0) as usize;
            let dst_off = dst_y as usize * dst_stride + dst_x_off;
            let src_off = sy * src_stride + src_x_off;
            let dst_row = &mut dst.rgba[dst_off..dst_off + span_bytes];
            let src_row = &src_rgba[src_off..src_off + span_bytes];
            match eff_blend {
                BlendMode::Normal => blend_row_normal_direct(dst_row, src_row, alpha),
                BlendMode::Add => blend_row_add_direct(dst_row, src_row, alpha),
                BlendMode::Screen if alpha == 255 => {
                    blend_row_screen_direct_alpha255(dst_row, src_row)
                }
                _ => {
                    for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                        let sa = if alpha == 255 {
                            s[3]
                        } else {
                            mul255(s[3], alpha)
                        };
                        if sa == 0 {
                            continue;
                        }
                        let out = blend_pixel(
                            [d[0], d[1], d[2], d[3]],
                            [s[0], s[1], s[2], s[3]],
                            alpha,
                            sa,
                            eff_blend,
                        );
                        d.copy_from_slice(&out);
                    }
                }
            }
        }
        return;
    }

    if !deferred.bilinear {
        let rx0 = x0.clamp(0, sw) as usize;
        let rx1 = (x0 + cw).clamp(0, sw) as usize;
        let ry0 = y0.clamp(0, sh) as usize;
        let ry1 = (y0 + ch).clamp(0, sh) as usize;
        let Some((nz_x0, nz_y0, nz_x1, nz_y1)) =
            yu_render_core::nonzero_rgba_bounds_in(src_rgba, src_stride, rx0, rx1, ry0, ry1)
        else {
            return;
        };
        let x_lut: Vec<u32> = (clip_x0..clip_x1)
            .map(|dst_x| {
                let dx = dst_x - x_i;
                let sx = x0 + dx * cw / i64::from(dw);
                if sx >= 0 && sx < sw {
                    sx as u32
                } else {
                    u32::MAX
                }
            })
            .collect();
        let active_x_start = x_lut
            .iter()
            .position(|&sx| sx != u32::MAX && sx >= nz_x0 && sx < nz_x1)
            .unwrap_or(x_lut.len());
        let active_x_end = x_lut
            .iter()
            .rposition(|&sx| sx != u32::MAX && sx >= nz_x0 && sx < nz_x1)
            .map_or(active_x_start, |p| p + 1);
        if active_x_start >= active_x_end {
            return;
        }
        let active_x_lut = &x_lut[active_x_start..active_x_end];
        let dst_byte_start = (clip_x0 as usize + active_x_start) * 4;
        let dst_byte_end = (clip_x0 as usize + active_x_end) * 4;
        let nz_y0_i = i64::from(nz_y0);
        let nz_y1_i = i64::from(nz_y1);
        for dst_y in clip_y0..clip_y1 {
            let dy = dst_y - y_i;
            let sy = y0 + dy * ch / i64::from(dh);
            if sy < nz_y0_i || sy >= nz_y1_i {
                continue;
            }
            let (src_px, _) =
                src_rgba[sy as usize * src_stride..(sy as usize + 1) * src_stride].as_chunks::<4>();
            let row_off = dst_y as usize * dst_stride;
            let (dst_px, _) = dst.rgba[row_off + dst_byte_start..row_off + dst_byte_end]
                .as_chunks_mut::<4>();
            blend_deferred_nearest_row(dst_px, src_px, active_x_lut, alpha, eff_blend);
        }
        return;
    }

    // Bilinear fused scale + blend.
    let rx0 = (x0 - 1).clamp(0, sw) as usize;
    let rx1 = (x0 + cw + 1).clamp(0, sw) as usize;
    let ry0 = (y0 - 1).clamp(0, sh) as usize;
    let ry1 = (y0 + ch + 1).clamp(0, sh) as usize;
    let Some((nz_x0, nz_y0, nz_x1, nz_y1)) =
        yu_render_core::nonzero_rgba_bounds_in(src_rgba, src_stride, rx0, rx1, ry0, ry1)
    else {
        return;
    };
    let scale_x = cw as f64 / dw as f64;
    let scale_y = ch as f64 / dh as f64;
    let x0_f = x0 as f64;
    let y0_f = y0 as f64;
    let x_lut: Vec<(u32, u32, u16, u16)> = (clip_x0..clip_x1)
        .map(|dst_x| {
            let dx = dst_x - x_i;
            let u = (dx as f64 + 0.5) * scale_x - 0.5 + x0_f;
            let fx = u.floor();
            let wx = ((u - fx) * 256.0 + 0.5) as u16;
            let ix = fx as i64;
            let i0 = if ix >= 0 && ix < sw {
                ix as u32
            } else {
                u32::MAX
            };
            let ix1 = ix + 1;
            let i1 = if ix1 >= 0 && ix1 < sw {
                ix1 as u32
            } else {
                u32::MAX
            };
            (i0, i1, 256 - wx, wx)
        })
        .collect();
    let x_active = |i0: u32, i1: u32| -> bool {
        (i0 != u32::MAX && i0 >= nz_x0 && i0 < nz_x1)
            || (i1 != u32::MAX && i1 >= nz_x0 && i1 < nz_x1)
    };
    let active_x_start = x_lut
        .iter()
        .position(|&(i0, i1, _, _)| x_active(i0, i1))
        .unwrap_or(x_lut.len());
    let active_x_end = x_lut
        .iter()
        .rposition(|&(i0, i1, _, _)| x_active(i0, i1))
        .map_or(active_x_start, |p| p + 1);
    if active_x_start >= active_x_end {
        return;
    }
    let in_start = x_lut[active_x_start..active_x_end]
        .iter()
        .position(|&(i0, i1, _, _)| i0 != u32::MAX && i1 != u32::MAX)
        .map_or(active_x_end, |p| active_x_start + p);
    let in_end = x_lut[active_x_start..active_x_end]
        .iter()
        .rposition(|&(i0, i1, _, _)| i0 != u32::MAX && i1 != u32::MAX)
        .map_or(in_start, |p| active_x_start + p + 1);

    let dst_x0_bytes = clip_x0 as usize * 4;
    let dst_x1_bytes = clip_x1 as usize * 4;
    let nz_y0_i = i64::from(nz_y0);
    let nz_y1_i = i64::from(nz_y1);
    for dst_y in clip_y0..clip_y1 {
        let dy = dst_y - y_i;
        let v = (dy as f64 + 0.5) * scale_y - 0.5 + y0_f;
        let fy = v.floor();
        let wy = ((v - fy) * 256.0 + 0.5) as u16;
        let iwy = 256 - wy;
        let iy = fy as i64;
        let iy1 = iy + 1;
        if iy1 < nz_y0_i || iy >= nz_y1_i {
            continue;
        }
        let row0 = if iy >= 0 && iy < sh {
            Some(
                src_rgba[iy as usize * src_stride..(iy as usize + 1) * src_stride]
                    .as_chunks::<4>()
                    .0,
            )
        } else {
            None
        };
        let row1 = if iy1 >= 0 && iy1 < sh {
            Some(
                src_rgba[iy1 as usize * src_stride..(iy1 as usize + 1) * src_stride]
                    .as_chunks::<4>()
                    .0,
            )
        } else {
            None
        };
        if row0.is_none() && row1.is_none() {
            continue;
        }
        let row_off = dst_y as usize * dst_stride;
        let (dst_px, _) =
            dst.rgba[row_off + dst_x0_bytes..row_off + dst_x1_bytes].as_chunks_mut::<4>();
        if let (Some(r0), Some(r1)) = (row0, row1) {
            if in_start < in_end {
                blend_deferred_bilinear_edge(
                    dst_px,
                    Some(r0),
                    Some(r1),
                    &x_lut,
                    active_x_start..in_start,
                    iwy,
                    wy,
                    alpha,
                    eff_blend,
                );
                blend_row_bilinear(
                    &mut dst_px[in_start..in_end],
                    r0,
                    r1,
                    &x_lut[in_start..in_end],
                    iwy,
                    wy,
                    alpha,
                    eff_blend,
                );
                blend_deferred_bilinear_edge(
                    dst_px,
                    Some(r0),
                    Some(r1),
                    &x_lut,
                    in_end..active_x_end,
                    iwy,
                    wy,
                    alpha,
                    eff_blend,
                );
                continue;
            }
        }
        blend_deferred_bilinear_edge(
            dst_px,
            row0,
            row1,
            &x_lut,
            active_x_start..active_x_end,
            iwy,
            wy,
            alpha,
            eff_blend,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_image(
    dst: &mut Surface,
    image: ImageRef<'_>,
    x: f64,
    y: f64,
    dest_width: f64,
    dest_height: f64,
    alpha: u8,
    blend: BlendMode,
    filter: FilterMode,
    transition: Option<TransitionMask<'_>>,
) {
    if dest_width == 0.0
        || dest_height == 0.0
        || image.width == 0
        || image.height == 0
        || dst.width == 0
        || dst.height == 0
    {
        return;
    }
    let eff_blend = blend.engine_effective();
    // Layer-level no-op early-out when layer alpha == 0 (all blend modes whose
    // D3D9 fixed-pipeline equation leaves dst bit-for-bit identical at A=0).
    if alpha == 0
        && transition.is_none()
        && matches!(
            eff_blend,
            BlendMode::Normal
                | BlendMode::Add
                | BlendMode::Subtract
                | BlendMode::Screen
                | BlendMode::Lighten
                | BlendMode::Exclusion
        )
    {
        return;
    }
    // 负缩放(`FBX/FBY<0`)是镜像:官方顶点 `x1=x0+(FBX/10000)*w` 会
    // 反向,纹理 u 也反向。这里把负尺寸折成「左边界 + 正宽」并在取样
    // 时翻相位,保持与正缩放同一套光栅化。
    let flip_x = dest_width < 0.0;
    let flip_y = dest_height < 0.0;
    let (left, top) = if flip_x { (x + dest_width, y) } else { (x, y) };
    let (left, top) = if flip_y {
        (left, top + dest_height)
    } else {
        (left, top)
    };
    let width = dest_width.abs();
    let height = dest_height.abs();
    // 位置/尺寸是**亚像素**(引擎顶点为 float/16.16)。覆盖的整数像素
    // 范围取 `[left, left+width)` 向上取整;取样相位由 `left/top` 与
    // `width/height` 的小数部分共同承担。
    let mut clip_x0 = (left.floor() as i64).max(0);
    let mut clip_y0 = (top.floor() as i64).max(0);
    let mut clip_x1 = ((left + width).ceil() as i64).min(i64::from(dst.width));
    let mut clip_y1 = ((top + height).ceil() as i64).min(i64::from(dst.height));
    if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
        return;
    }
    let src_alpha_zero_noop = transition.is_none()
        && matches!(
            eff_blend,
            BlendMode::Normal | BlendMode::Add | BlendMode::Subtract | BlendMode::Screen
        );
    let all_opaque = image.meta.is_some_and(|m| m.all_opaque);
    if src_alpha_zero_noop {
        if let Some(meta) = image.meta {
            let Some([bx0, by0, bx1, by1]) = meta.bounds else {
                return;
            };
            let integral_here = left.fract() == 0.0
                && top.fract() == 0.0
                && width.fract() == 0.0
                && height.fract() == 0.0;
            if integral_here
                && !flip_x
                && !flip_y
                && width as u32 == image.width
                && height as u32 == image.height
            {
                clip_x0 = clip_x0.max(left as i64 + i64::from(bx0));
                clip_x1 = clip_x1.min(left as i64 + i64::from(bx1));
                clip_y0 = clip_y0.max(top as i64 + i64::from(by0));
                clip_y1 = clip_y1.min(top as i64 + i64::from(by1));
            } else if bx0 > 0 || by0 > 0 || bx1 < image.width || by1 < image.height {
                let sx_ratio = width / f64::from(image.width);
                let sy_ratio = height / f64::from(image.height);
                // Conservative +/-1.5 source-texel + +/-1 dest-pixel pad covers bilinear taps.
                let pad_x0 = (f64::from(bx0) - 1.5) * sx_ratio;
                let pad_x1 = (f64::from(bx1) + 1.5) * sx_ratio;
                let pad_y0 = (f64::from(by0) - 1.5) * sy_ratio;
                let pad_y1 = (f64::from(by1) + 1.5) * sy_ratio;
                let (dx0, dx1) = if flip_x {
                    (left + width - pad_x1, left + width - pad_x0)
                } else {
                    (left + pad_x0, left + pad_x1)
                };
                let (dy0, dy1) = if flip_y {
                    (top + height - pad_y1, top + height - pad_y0)
                } else {
                    (top + pad_y0, top + pad_y1)
                };
                clip_x0 = clip_x0.max((dx0.floor() as i64) - 1);
                clip_x1 = clip_x1.min((dx1.ceil() as i64) + 1);
                clip_y0 = clip_y0.max((dy0.floor() as i64) - 1);
                clip_y1 = clip_y1.min((dy1.ceil() as i64) + 1);
            }
            if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
                return;
            }
        }
    }
    let dst_stride = dst.width as usize * 4;
    let dst_x0_bytes = clip_x0 as usize * 4;
    let dst_x1_bytes = clip_x1 as usize * 4;
    let span = (clip_x1 - clip_x0) as usize;

    // Fast path 1: uniform 1x1 source (SolidBlack1x1 / solid fill) without transition.
    if image.width == 1 && image.height == 1 && transition.is_none() {
        let src = if !flip_x && !flip_y {
            image.pixel(0, 0)
        } else {
            // Preserve exact original behavior for negative subpixel scale where
            // sample_subpixel returns [0,0,0,0] when dest_width/dest_height <= 0.
            let integral = left.fract() == 0.0
                && top.fract() == 0.0
                && width.fract() == 0.0
                && height.fract() == 0.0;
            if !integral && (dest_width <= 0.0 || dest_height <= 0.0) {
                [0, 0, 0, 0]
            } else {
                image.pixel(0, 0)
            }
        };
        let src_alpha = mul255(src[3], alpha);
        if eff_blend == BlendMode::Normal {
            if src_alpha == 0 {
                return;
            }
            if clip_x0 == 0 && clip_x1 == i64::from(dst.width) && src_alpha == 255 {
                let start = clip_y0 as usize * dst_stride;
                let end = clip_y1 as usize * dst_stride;
                yu_render_core::fill_rgba_pattern(
                    &mut dst.rgba[start..end],
                    [src[0], src[1], src[2], 255],
                );
                return;
            }
            for py in clip_y0..clip_y1 {
                let row_start = py as usize * dst_stride;
                blend_row_normal_solid(
                    &mut dst.rgba[row_start + dst_x0_bytes..row_start + dst_x1_bytes],
                    src,
                    src_alpha,
                );
            }
            return;
        }
        if src_alpha == 0
            && matches!(eff_blend, BlendMode::Add | BlendMode::Subtract | BlendMode::Screen)
        {
            return;
        }
        for py in clip_y0..clip_y1 {
            let row_start = py as usize * dst_stride;
            for d in dst.rgba[row_start + dst_x0_bytes..row_start + dst_x1_bytes]
                .chunks_exact_mut(4)
            {
                let out =
                    blend_pixel([d[0], d[1], d[2], d[3]], src, alpha, src_alpha, eff_blend);
                d.copy_from_slice(&out);
            }
        }
        return;
    }

    // 整数位置 + 整数尺寸才走旧的整像素路径(逐位与旧实现相同);
    // 任一维度带小数则走 `sample_subpixel`。
    let integral =
        left.fract() == 0.0 && top.fract() == 0.0 && width.fract() == 0.0 && height.fract() == 0.0;
    let dest_w_u = width as u32;
    let dest_h_u = height as u32;
    let direct = integral && dest_w_u == image.width && dest_h_u == image.height;
    let src_stride = image.width as usize * 4;

    if transition.is_none() {
        // Fast path 2: unscaled, unflipped 1:1 blit (the hottest path in VN scenes).
        if direct && !flip_x && !flip_y {
            let src_x0_bytes = (clip_x0 - left as i64) as usize * 4;
            let src_y_base = top as i64;
            if eff_blend == BlendMode::Normal {
                if all_opaque && alpha == 255 {
                    let row_bytes = span * 4;
                    for py in clip_y0..clip_y1 {
                        let sy = (py - src_y_base) as usize;
                        let s_start = sy * src_stride + src_x0_bytes;
                        let d_start = py as usize * dst_stride + dst_x0_bytes;
                        dst.rgba[d_start..d_start + row_bytes]
                            .copy_from_slice(&image.rgba[s_start..s_start + row_bytes]);
                    }
                    return;
                }
                for py in clip_y0..clip_y1 {
                    let sy = (py - src_y_base) as usize;
                    let s_start = sy * src_stride + src_x0_bytes;
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    blend_row_normal_direct(
                        &mut dst.rgba[d_start..d_start + span * 4],
                        &image.rgba[s_start..s_start + span * 4],
                        alpha,
                    );
                }
                return;
            }
            if eff_blend == BlendMode::Add {
                for py in clip_y0..clip_y1 {
                    let sy = (py - src_y_base) as usize;
                    let s_start = sy * src_stride + src_x0_bytes;
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    blend_row_add_direct(
                        &mut dst.rgba[d_start..d_start + span * 4],
                        &image.rgba[s_start..s_start + span * 4],
                        alpha,
                    );
                }
                return;
            }
            if eff_blend == BlendMode::Screen && alpha == 255 {
                for py in clip_y0..clip_y1 {
                    let sy = (py - src_y_base) as usize;
                    let s_start = sy * src_stride + src_x0_bytes;
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    blend_row_screen_direct_alpha255(
                        &mut dst.rgba[d_start..d_start + span * 4],
                        &image.rgba[s_start..s_start + span * 4],
                    );
                }
                return;
            }
            let skip_zero_alpha =
                matches!(eff_blend, BlendMode::Add | BlendMode::Subtract | BlendMode::Screen);
            for py in clip_y0..clip_y1 {
                let sy = (py - src_y_base) as usize;
                let s_start = sy * src_stride + src_x0_bytes;
                let d_start = py as usize * dst_stride + dst_x0_bytes;
                let s_row = &image.rgba[s_start..s_start + span * 4];
                let d_row = &mut dst.rgba[d_start..d_start + span * 4];
                for (d, s) in d_row.chunks_exact_mut(4).zip(s_row.chunks_exact(4)) {
                    let src_alpha = if alpha == 255 {
                        s[3]
                    } else {
                        mul255(s[3], alpha)
                    };
                    if skip_zero_alpha && src_alpha == 0 {
                        continue;
                    }
                    let out = blend_pixel(
                        [d[0], d[1], d[2], d[3]],
                        [s[0], s[1], s[2], s[3]],
                        alpha,
                        src_alpha,
                        eff_blend,
                    );
                    d.copy_from_slice(&out);
                }
            }
            return;
        }

        // Fast path 3: integer-aligned (scaled or flipped) with precomputed X LUT.
        if integral {
            let skip_zero_alpha = matches!(
                eff_blend,
                BlendMode::Normal | BlendMode::Add | BlendMode::Subtract | BlendMode::Screen
            );
            if direct || matches!(filter, FilterMode::Point) {
                let x_lut: Vec<usize> = (clip_x0..clip_x1)
                    .map(|px| {
                        let dxf = if flip_x {
                            x - (px as f64 + 0.5)
                        } else {
                            (px as f64 + 0.5) - x
                        };
                        let sx = if direct {
                            (dxf.max(0.0) as u32).min(image.width - 1)
                        } else {
                            let dx = dxf.max(0.0) as u32;
                            let s = (i64::from(dx) * 2 + 1).saturating_mul(i64::from(image.width))
                                / (i64::from(dest_w_u) * 2);
                            (s as u32).min(image.width - 1)
                        };
                        sx as usize * 4
                    })
                    .collect();
                for py in clip_y0..clip_y1 {
                    let dyf = if flip_y {
                        y - (py as f64 + 0.5)
                    } else {
                        (py as f64 + 0.5) - y
                    };
                    let sy = if direct {
                        (dyf.max(0.0) as u32).min(image.height - 1)
                    } else {
                        let dy = dyf.max(0.0) as u32;
                        let s = (i64::from(dy) * 2 + 1).saturating_mul(i64::from(image.height))
                            / (i64::from(dest_h_u) * 2);
                        (s as u32).min(image.height - 1)
                    };
                    let s_row =
                        &image.rgba[sy as usize * src_stride..(sy as usize + 1) * src_stride];
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    let d_row = &mut dst.rgba[d_start..d_start + span * 4];
                    if eff_blend == BlendMode::Normal {
                        for (d, &sx_off) in d_row.chunks_exact_mut(4).zip(x_lut.iter()) {
                            let sa_raw = s_row[sx_off + 3];
                            if sa_raw == 0 {
                                continue;
                            }
                            let sa = if alpha == 255 {
                                sa_raw
                            } else {
                                mul255(sa_raw, alpha)
                            };
                            if sa == 0 {
                                continue;
                            }
                            if sa == 255 {
                                d[0] = s_row[sx_off];
                                d[1] = s_row[sx_off + 1];
                                d[2] = s_row[sx_off + 2];
                                d[3] = 255;
                            } else {
                                let out = blend_normal_px(
                                    [d[0], d[1], d[2], d[3]],
                                    [s_row[sx_off], s_row[sx_off + 1], s_row[sx_off + 2], sa_raw],
                                    sa,
                                );
                                d.copy_from_slice(&out);
                            }
                        }
                    } else {
                        for (d, &sx_off) in d_row.chunks_exact_mut(4).zip(x_lut.iter()) {
                            let src = [
                                s_row[sx_off],
                                s_row[sx_off + 1],
                                s_row[sx_off + 2],
                                s_row[sx_off + 3],
                            ];
                            let src_alpha = mul255(src[3], alpha);
                            if skip_zero_alpha && src_alpha == 0 {
                                continue;
                            }
                            let out = blend_pixel(
                                [d[0], d[1], d[2], d[3]],
                                src,
                                alpha,
                                src_alpha,
                                eff_blend,
                            );
                            d.copy_from_slice(&out);
                        }
                    }
                }
            } else {
                // Bilinear integral scaling: precompute compact X fixed-point LUT once.
                let x_lut: Vec<(u32, u32, u16, u16)> = (clip_x0..clip_x1)
                    .map(|px| {
                        let dxf = if flip_x {
                            x - (px as f64 + 0.5)
                        } else {
                            (px as f64 + 0.5) - x
                        };
                        let (x0, fx) = axis_sample(dxf.max(0.0) as u32, dest_w_u, image.width);
                        let x1 = (x0 + 1).min(image.width - 1);
                        let wx = ((fx + 128) >> 8) as u16;
                        (x0, x1, 256 - wx, wx)
                    })
                    .collect();
                for py in clip_y0..clip_y1 {
                    let dyf = if flip_y {
                        y - (py as f64 + 0.5)
                    } else {
                        (py as f64 + 0.5) - y
                    };
                    let (y0, fy) = axis_sample(dyf.max(0.0) as u32, dest_h_u, image.height);
                    let y1 = (y0 + 1).min(image.height - 1);
                    let (r0_px, _) = image.rgba
                        [y0 as usize * src_stride..(y0 as usize + 1) * src_stride]
                        .as_chunks::<4>();
                    let (r1_px, _) = image.rgba
                        [y1 as usize * src_stride..(y1 as usize + 1) * src_stride]
                        .as_chunks::<4>();
                    let wy = ((fy + 128) >> 8) as u16;
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    let (d_px, _) = dst.rgba[d_start..d_start + span * 4].as_chunks_mut::<4>();
                    blend_row_bilinear(d_px, r0_px, r1_px, &x_lut, 256 - wy, wy, alpha, eff_blend);
                }
            }
            return;
        }

        // Fast path 4: subpixel-positioned/scaled draw without transition.
        if dest_width > 0.0 && dest_height > 0.0 {
            let skip_zero_alpha = matches!(
                eff_blend,
                BlendMode::Normal | BlendMode::Add | BlendMode::Subtract | BlendMode::Screen
            );
            let max_x = (image.width - 1) as f64;
            let max_y = (image.height - 1) as f64;
            let scale_x = f64::from(image.width) / dest_width;
            let scale_y = f64::from(image.height) / dest_height;
            match filter {
                FilterMode::Point => {
                    let x_lut: Vec<usize> = (clip_x0..clip_x1)
                        .map(|px| {
                            let dxf = (px as f64 + 0.5) - x;
                            let sx = (dxf * scale_x - 0.5).clamp(0.0, max_x);
                            ((sx + 0.5) as u32).min(image.width - 1) as usize * 4
                        })
                        .collect();
                    for py in clip_y0..clip_y1 {
                        let dyf = (py as f64 + 0.5) - y;
                        let sy = (dyf * scale_y - 0.5).clamp(0.0, max_y);
                        let iy = ((sy + 0.5) as u32).min(image.height - 1) as usize;
                        let s_row = &image.rgba[iy * src_stride..(iy + 1) * src_stride];
                        let d_start = py as usize * dst_stride + dst_x0_bytes;
                        let d_row = &mut dst.rgba[d_start..d_start + span * 4];
                        for (d, &sx_off) in d_row.chunks_exact_mut(4).zip(x_lut.iter()) {
                            let sa_raw = s_row[sx_off + 3];
                            let src_alpha = if alpha == 255 {
                                sa_raw
                            } else {
                                mul255(sa_raw, alpha)
                            };
                            if skip_zero_alpha && src_alpha == 0 {
                                continue;
                            }
                            let src = [
                                s_row[sx_off],
                                s_row[sx_off + 1],
                                s_row[sx_off + 2],
                                sa_raw,
                            ];
                            if eff_blend == BlendMode::Normal {
                                let out =
                                    blend_normal_px([d[0], d[1], d[2], d[3]], src, src_alpha);
                                d.copy_from_slice(&out);
                            } else {
                                let out = blend_pixel(
                                    [d[0], d[1], d[2], d[3]],
                                    src,
                                    alpha,
                                    src_alpha,
                                    eff_blend,
                                );
                                d.copy_from_slice(&out);
                            }
                        }
                    }
                }
                FilterMode::Linear | FilterMode::Anisotropic => {
                    let x_lut: Vec<(u32, u32, u16, u16)> = (clip_x0..clip_x1)
                        .map(|px| {
                            let dxf = (px as f64 + 0.5) - x;
                            let xf = (dxf * scale_x - 0.5).clamp(0.0, max_x);
                            let x0f = xf.floor();
                            let wx = ((xf - x0f) * 256.0 + 0.5) as u16;
                            let x0 = x0f as u32;
                            let x1 = (x0 + 1).min(image.width - 1);
                            (x0, x1, 256 - wx, wx)
                        })
                        .collect();
                    let contig_run = if matches!(eff_blend, BlendMode::Normal | BlendMode::Add)
                        || (eff_blend == BlendMode::Screen && alpha == 255)
                    {
                        find_contiguous_x_run(&x_lut)
                    } else {
                        None
                    };
                    for py in clip_y0..clip_y1 {
                        let dyf = (py as f64 + 0.5) - y;
                        let yf = (dyf * scale_y - 0.5).clamp(0.0, max_y);
                        let y0f = yf.floor();
                        let wy = ((yf - y0f) * 256.0 + 0.5) as u16;
                        let y0 = y0f as u32;
                        let y1 = (y0 + 1).min(image.height - 1);
                        let r0_bytes =
                            &image.rgba[y0 as usize * src_stride..(y0 as usize + 1) * src_stride];
                        let r1_bytes =
                            &image.rgba[y1 as usize * src_stride..(y1 as usize + 1) * src_stride];
                        let d_start = py as usize * dst_stride + dst_x0_bytes;
                        let d_bytes = &mut dst.rgba[d_start..d_start + span * 4];
                        if let Some(run) = contig_run {
                            let (r0_px, _) = r0_bytes.as_chunks::<4>();
                            let (r1_px, _) = r1_bytes.as_chunks::<4>();
                            if run.dst_start > 0 {
                                let (d_px, _) =
                                    d_bytes[..run.dst_start * 4].as_chunks_mut::<4>();
                                blend_row_bilinear(
                                    d_px,
                                    r0_px,
                                    r1_px,
                                    &x_lut[..run.dst_start],
                                    256 - wy,
                                    wy,
                                    alpha,
                                    eff_blend,
                                );
                            }
                            blend_row_bilinear_contiguous(
                                d_bytes,
                                r0_bytes,
                                r1_bytes,
                                run,
                                256 - wy,
                                wy,
                                alpha,
                                eff_blend,
                            );
                            if run.dst_end < span {
                                let (d_px, _) =
                                    d_bytes[run.dst_end * 4..].as_chunks_mut::<4>();
                                blend_row_bilinear(
                                    d_px,
                                    r0_px,
                                    r1_px,
                                    &x_lut[run.dst_end..],
                                    256 - wy,
                                    wy,
                                    alpha,
                                    eff_blend,
                                );
                            }
                        } else {
                            let (r0_px, _) = r0_bytes.as_chunks::<4>();
                            let (r1_px, _) = r1_bytes.as_chunks::<4>();
                            let (d_px, _) = d_bytes.as_chunks_mut::<4>();
                            blend_row_bilinear(
                                d_px,
                                r0_px,
                                r1_px,
                                &x_lut,
                                256 - wy,
                                wy,
                                alpha,
                                eff_blend,
                            );
                        }
                    }
                }
            }
            return;
        }
    }

    // General path (transitions / negative subpixel scale).
    // psC/psD 由像素着色器接管源色;固定管线才做 stage0/stage1 归约。
    let shader_stage = transition.is_some();
    let skip_zero_alpha = matches!(eff_blend, BlendMode::Normal | BlendMode::Add | BlendMode::Subtract);

    // Precompute 256-entry transition coverage LUT (mask.r -> effective alpha),
    // eliminating all per-pixel f64 math in transitions.
    let cov_lut: Option<[u8; 256]> = transition.map(|mask| {
        let mut lut = [0u8; 256];
        for r in 0..256usize {
            let mr = if mask.transform.reverse { 255 - r } else { r };
            let mask_value = (mr as f64 + 1.0) / 256.0;
            let coverage = (mask.fade - 0.5 * mask_value)
                .mul_add(mask.fade2, 0.0)
                .clamp(0.0, 1.0);
            let cov_u8 = (coverage * 255.0 + 0.5) as u8;
            lut[r] = mul255(alpha, cov_u8);
        }
        lut
    });

    if let (Some(mask), Some(lut)) = (transition, cov_lut) {
        let first = lut[0];
        let uniform = lut.iter().all(|&v| v == first);
        if uniform && first == 0 && skip_zero_alpha {
            return;
        }
        if direct && !flip_x && !flip_y {
            let src_x0_bytes = (clip_x0 - left as i64) as usize * 4;
            let src_y_base = top as i64;
            // If transition coverage is uniform across all mask values, fall straight
            // into the SIMD128 direct blitter!
            if uniform && eff_blend == BlendMode::Normal {
                for py in clip_y0..clip_y1 {
                    let sy = (py - src_y_base) as usize;
                    let s_start = sy * src_stride + src_x0_bytes;
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    blend_row_normal_direct(
                        &mut dst.rgba[d_start..d_start + span * 4],
                        &image.rgba[s_start..s_start + span * 4],
                        first,
                    );
                }
                return;
            }
            // Direct 1:1 mask fast path (most rule-mask wipes).
            if mask.image.width == dest_w_u
                && mask.image.height == dest_h_u
                && !mask.transform.flip_h
                && !mask.transform.flip_v
                && eff_blend == BlendMode::Normal
            {
                let mask_stride = mask.image.width as usize * 4;
                for py in clip_y0..clip_y1 {
                    let sy = (py - src_y_base) as usize;
                    let s_start = sy * src_stride + src_x0_bytes;
                    let m_start = sy * mask_stride + src_x0_bytes;
                    let d_start = py as usize * dst_stride + dst_x0_bytes;
                    let (s_px, _) = image.rgba[s_start..s_start + span * 4].as_chunks::<4>();
                    let (m_px, _) = mask.image.rgba[m_start..m_start + span * 4].as_chunks::<4>();
                    let (d_px, _) = dst.rgba[d_start..d_start + span * 4].as_chunks_mut::<4>();
                    for ((d, &s), &m) in d_px.iter_mut().zip(s_px.iter()).zip(m_px.iter()) {
                        let ea = lut[m[0] as usize];
                        if ea == 0 || s[3] == 0 {
                            continue;
                        }
                        let sa = if s[3] == 255 { ea } else { mul255(s[3], ea) };
                        if sa == 0 {
                            continue;
                        }
                        if sa == 255 {
                            *d = [s[0], s[1], s[2], 255];
                        } else {
                            *d = blend_normal_px(*d, s, sa);
                        }
                    }
                }
                return;
            }
            // Precomputed-LUT fast path for scaled or flipped rule-mask wipes
            // (e.g. 1280x720 / 800x600 rule mask wiping a 1920x1080 scene).
            // Samples only mask.r with exact axis_sample parity, eliminating per-pixel f64 math.
            if eff_blend == BlendMode::Normal && mask.image.width > 0 && mask.image.height > 0 {
                let mask_stride = mask.image.width as usize * 4;
                let mask_direct =
                    mask.image.width == dest_w_u && mask.image.height == dest_h_u;
                if mask_direct || matches!(filter, FilterMode::Point) {
                    let mx_lut: Vec<usize> = (clip_x0..clip_x1)
                        .map(|px| {
                            let dxf = (px as f64 + 0.5) - x;
                            let mdxf = if mask.transform.flip_h {
                                f64::from(dest_w_u) - 1.0 - dxf
                            } else {
                                dxf
                            };
                            let mx = if mask_direct {
                                (mdxf.max(0.0) as u32).min(mask.image.width - 1)
                            } else {
                                let dx = mdxf.max(0.0) as u32;
                                let s = (i64::from(dx) * 2 + 1)
                                    .saturating_mul(i64::from(mask.image.width))
                                    / (i64::from(dest_w_u) * 2);
                                (s as u32).min(mask.image.width - 1)
                            };
                            mx as usize * 4
                        })
                        .collect();
                    for py in clip_y0..clip_y1 {
                        let sy = (py - src_y_base) as usize;
                        let dyf = (py as f64 + 0.5) - y;
                        let mdyf = if mask.transform.flip_v {
                            f64::from(dest_h_u) - 1.0 - dyf
                        } else {
                            dyf
                        };
                        let my = if mask_direct {
                            (mdyf.max(0.0) as u32).min(mask.image.height - 1)
                        } else {
                            let dy = mdyf.max(0.0) as u32;
                            let s = (i64::from(dy) * 2 + 1)
                                .saturating_mul(i64::from(mask.image.height))
                                / (i64::from(dest_h_u) * 2);
                            (s as u32).min(mask.image.height - 1)
                        };
                        let m_row = &mask.image.rgba
                            [my as usize * mask_stride..(my as usize + 1) * mask_stride];
                        let s_start = sy * src_stride + src_x0_bytes;
                        let d_start = py as usize * dst_stride + dst_x0_bytes;
                        let (s_px, _) = image.rgba[s_start..s_start + span * 4].as_chunks::<4>();
                        let (d_px, _) = dst.rgba[d_start..d_start + span * 4].as_chunks_mut::<4>();
                        for ((d, &s), &mx_off) in d_px.iter_mut().zip(s_px.iter()).zip(mx_lut.iter())
                        {
                            let ea = lut[m_row[mx_off] as usize];
                            if ea == 0 || s[3] == 0 {
                                continue;
                            }
                            let sa = if s[3] == 255 { ea } else { mul255(s[3], ea) };
                            if sa == 0 {
                                continue;
                            }
                            if sa == 255 {
                                *d = [s[0], s[1], s[2], 255];
                            } else {
                                *d = blend_normal_px(*d, s, sa);
                            }
                        }
                    }
                } else {
                    let mx_lut: Vec<(usize, usize, u32, u32)> = (clip_x0..clip_x1)
                        .map(|px| {
                            let dxf = (px as f64 + 0.5) - x;
                            let mdxf = if mask.transform.flip_h {
                                f64::from(dest_w_u) - 1.0 - dxf
                            } else {
                                dxf
                            };
                            let (x0, fx) =
                                axis_sample(mdxf.max(0.0) as u32, dest_w_u, mask.image.width);
                            let x1 = (x0 + 1).min(mask.image.width - 1);
                            let wx = ((fx + 128) >> 8).min(256);
                            (x0 as usize * 4, x1 as usize * 4, 256 - wx, wx)
                        })
                        .collect();
                    for py in clip_y0..clip_y1 {
                        let sy = (py - src_y_base) as usize;
                        let dyf = (py as f64 + 0.5) - y;
                        let mdyf = if mask.transform.flip_v {
                            f64::from(dest_h_u) - 1.0 - dyf
                        } else {
                            dyf
                        };
                        let (y0, fy) =
                            axis_sample(mdyf.max(0.0) as u32, dest_h_u, mask.image.height);
                        let y1 = (y0 + 1).min(mask.image.height - 1);
                        let wy = ((fy + 128) >> 8).min(256);
                        let iwy = 256 - wy;
                        let mr0 = &mask.image.rgba
                            [y0 as usize * mask_stride..(y0 as usize + 1) * mask_stride];
                        let mr1 = &mask.image.rgba
                            [y1 as usize * mask_stride..(y1 as usize + 1) * mask_stride];
                        let s_start = sy * src_stride + src_x0_bytes;
                        let d_start = py as usize * dst_stride + dst_x0_bytes;
                        let (s_px, _) = image.rgba[s_start..s_start + span * 4].as_chunks::<4>();
                        let (d_px, _) = dst.rgba[d_start..d_start + span * 4].as_chunks_mut::<4>();
                        for ((d, &s), &(x0, x1, iwx, wx)) in
                            d_px.iter_mut().zip(s_px.iter()).zip(mx_lut.iter())
                        {
                            if s[3] == 0 {
                                continue;
                            }
                            let top =
                                (u32::from(mr0[x0]) * iwx + u32::from(mr0[x1]) * wx + 128) >> 8;
                            let bot =
                                (u32::from(mr1[x0]) * iwx + u32::from(mr1[x1]) * wx + 128) >> 8;
                            let mr = ((top * iwy + bot * wy + 128) >> 8) as usize;
                            let ea = lut[mr];
                            if ea == 0 {
                                continue;
                            }
                            let sa = if s[3] == 255 { ea } else { mul255(s[3], ea) };
                            if sa == 0 {
                                continue;
                            }
                            if sa == 255 {
                                *d = [s[0], s[1], s[2], 255];
                            } else {
                                *d = blend_normal_px(*d, s, sa);
                            }
                        }
                    }
                }
                return;
            }
        }
    }

    for py in clip_y0..clip_y1 {
        let dyf = if flip_y {
            y - (py as f64 + 0.5)
        } else {
            (py as f64 + 0.5) - y
        };
        let d_start = py as usize * dst_stride + dst_x0_bytes;
        let d_row = &mut dst.rgba[d_start..d_start + span * 4];
        for (idx, px) in (clip_x0..clip_x1).enumerate() {
            let dxf = if flip_x {
                x - (px as f64 + 0.5)
            } else {
                (px as f64 + 0.5) - x
            };
            let src = if direct {
                let sx = (dxf.max(0.0) as u32).min(image.width - 1);
                let sy = (dyf.max(0.0) as u32).min(image.height - 1);
                image.pixel(sx, sy)
            } else if integral {
                sample(
                    image,
                    dxf.max(0.0) as u32,
                    dyf.max(0.0) as u32,
                    dest_w_u,
                    dest_h_u,
                    filter,
                )
            } else {
                sample_subpixel(image, dxf, dyf, dest_width, dest_height, filter)
            };
            let layer_a = alpha;
            let eff_alpha = match (transition, cov_lut) {
                (Some(mask), Some(lut)) => {
                    let (mask_dxf, mask_dyf) =
                        if mask.transform.flip_h || mask.transform.flip_v {
                            if integral {
                                (
                                    if mask.transform.flip_h {
                                        f64::from(dest_w_u) - 1.0 - dxf
                                    } else {
                                        dxf
                                    },
                                    if mask.transform.flip_v {
                                        f64::from(dest_h_u) - 1.0 - dyf
                                    } else {
                                        dyf
                                    },
                                )
                            } else {
                                (
                                    if mask.transform.flip_h {
                                        dest_width - dxf
                                    } else {
                                        dxf
                                    },
                                    if mask.transform.flip_v {
                                        dest_height - dyf
                                    } else {
                                        dyf
                                    },
                                )
                            }
                        } else {
                            (dxf, dyf)
                        };
                    let mask_px = if integral
                        && dest_w_u == mask.image.width
                        && dest_h_u == mask.image.height
                    {
                        let mx = (mask_dxf.max(0.0) as u32).min(mask.image.width - 1);
                        let my = (mask_dyf.max(0.0) as u32).min(mask.image.height - 1);
                        mask.image.pixel(mx, my)
                    } else if integral {
                        sample(
                            mask.image,
                            mask_dxf.max(0.0) as u32,
                            mask_dyf.max(0.0) as u32,
                            dest_w_u,
                            dest_h_u,
                            filter,
                        )
                    } else {
                        sample_subpixel(
                            mask.image,
                            mask_dxf,
                            mask_dyf,
                            dest_width,
                            dest_height,
                            filter,
                        )
                    };
                    lut[mask_px[0] as usize]
                }
                _ => alpha,
            };
            let src_alpha = mul255(src[3], eff_alpha);
            if skip_zero_alpha && src_alpha == 0 {
                continue;
            }
            let d = &mut d_row[idx * 4..idx * 4 + 4];
            let dst_px = [d[0], d[1], d[2], d[3]];
            let out = if shader_stage {
                blend_pixel_shader(dst_px, src, layer_a, src_alpha, eff_blend)
            } else {
                blend_pixel(dst_px, src, layer_a, src_alpha, eff_blend)
            };
            d.copy_from_slice(&out);
        }
    }
}

fn sample(
    image: ImageRef<'_>,
    dx: u32,
    dy: u32,
    dest_width: u32,
    dest_height: u32,
    filter: FilterMode,
) -> [u8; 4] {
    match filter {
        FilterMode::Point => {
            let sx = (i64::from(dx) * 2 + 1).saturating_mul(i64::from(image.width))
                / (i64::from(dest_width) * 2);
            let sy = (i64::from(dy) * 2 + 1).saturating_mul(i64::from(image.height))
                / (i64::from(dest_height) * 2);
            image.pixel(
                (sx as u32).min(image.width - 1),
                (sy as u32).min(image.height - 1),
            )
        }
        FilterMode::Linear | FilterMode::Anisotropic => {
            let (x0, fx) = axis_sample(dx, dest_width, image.width);
            let (y0, fy) = axis_sample(dy, dest_height, image.height);
            let x1 = (x0 + 1).min(image.width - 1);
            let y1 = (y0 + 1).min(image.height - 1);
            let c00 = image.pixel(x0, y0);
            let c10 = image.pixel(x1, y0);
            let c01 = image.pixel(x0, y1);
            let c11 = image.pixel(x1, y1);
            let wx = ((fx + 128) >> 8).min(256) as u16;
            let wy = ((fy + 128) >> 8).min(256) as u16;
            yu_render_core::bilinear_lerp_px(c00, c10, c01, c11, 256 - wx, wx, 256 - wy, wy)
        }
    }
}

/// 亚像素取样(D3D9 纹理坐标口径)。
///
/// `dxf/dyf` 是「目标像素中心相对层原点」的浮点偏移。映射到源纹理:
/// `sx = dxf * src_w / dst_w - 0.5`(D3D9 texel 中心在 +0.5);`Point` 取
/// 最近 texel,`Linear` 取相邻 4 texel 按小数部分加权 —— 与官方
/// `D3DTEXF_POINT`/`D3DTEXF_LINEAR` 采样状态同义。
fn sample_subpixel(
    image: ImageRef<'_>,
    dxf: f64,
    dyf: f64,
    dest_width: f64,
    dest_height: f64,
    filter: FilterMode,
) -> [u8; 4] {
    if image.width == 0 || image.height == 0 || dest_width <= 0.0 || dest_height <= 0.0 {
        return [0, 0, 0, 0];
    }
    let sx = dxf * f64::from(image.width) / dest_width - 0.5;
    let sy = dyf * f64::from(image.height) / dest_height - 0.5;
    let max_x = (image.width - 1) as f64;
    let max_y = (image.height - 1) as f64;
    match filter {
        FilterMode::Point => {
            let x = sx.round().clamp(0.0, max_x) as u32;
            let y = sy.round().clamp(0.0, max_y) as u32;
            image.pixel(x, y)
        }
        FilterMode::Linear | FilterMode::Anisotropic => {
            let xf = sx.clamp(0.0, max_x);
            let yf = sy.clamp(0.0, max_y);
            let x0f = xf.floor();
            let y0f = yf.floor();
            let fx = xf - x0f;
            let fy = yf - y0f;
            let x0 = x0f as u32;
            let y0 = y0f as u32;
            let x1 = (x0 + 1).min(image.width - 1);
            let y1 = (y0 + 1).min(image.height - 1);
            let c00 = image.pixel(x0, y0);
            let c10 = image.pixel(x1, y0);
            let c01 = image.pixel(x0, y1);
            let c11 = image.pixel(x1, y1);
            let wx = (fx * 256.0).round().clamp(0.0, 256.0) as u16;
            let wy = (fy * 256.0).round().clamp(0.0, 256.0) as u16;
            yu_render_core::bilinear_lerp_px(c00, c10, c01, c11, 256 - wx, wx, 256 - wy, wy)
        }
    }
}

/// 一维 16.16 采样:返回(左/上索引, 小数部分 0..65535)。
fn axis_sample(d: u32, dest_len: u32, source_len: u32) -> (u32, u32) {
    let t16 = (i64::from(d) * 2 + 1)
        .saturating_mul(i64::from(source_len))
        .saturating_mul(32768)
        / i64::from(dest_len)
        - 32768;
    let t16 = t16.max(0);
    let index = (t16 >> 16) as u32;
    if index >= source_len {
        (source_len - 1, 0)
    } else {
        (index, (t16 & 0xffff) as u32)
    }
}

#[inline(always)]
fn mul255(value: u8, alpha: u8) -> u8 {
    div255_round(u32::from(value) * u32::from(alpha))
}

/// 直通 alpha 的 D3D9 混合(`MODE 0/1/2/3/5/6/7/9`)。
///
/// 状态来源:官方 0.495 `yu-ris.exe`(sha256 `4f5eefa3…`)`FUN_00414ba4`
/// (`0x414ba4`,REA/Ghidra 12.1.4):MODE 0 设 SRCBLEND=5(SRCALPHA)/
/// DESTBLEND=6(INVSRCALPHA)/BLENDOP=1(ADD),MODE 1 为 5/2(ONE)/1,
/// MODE 2 为 5/2/3(REVSUBTRACT);`FUN_00462e40` 只设置
/// `D3DRS_ALPHABLENDENABLE`(0x1B);反编译全树没有
/// `D3DRS_SEPARATEALPHABLENDENABLE`(0xCE)写入,所以 alpha 通道与 RGB
/// 使用同一组因子,alpha 源项是 `a²`(不是 `a`)。
///
/// MODE 2/3/5/6/7/9 的**两阶段纹理运算**(2026-11-25 复核):
/// stage0 的 `MOD(T,D)` 使用顶点 DIFFUSE,引擎把层 alpha `A` 写进四通道
/// (`FUN_00414ba4` asm `0x414d09..0x414d21`),所以 stage0 RGB 与 alpha
/// 都是 `·A`;stage1 只有 MODE 3/5/7 用 `BLENDCURRENTALPHA`:
/// - 0/1: `T`
/// - 2/6/9: `T·A`(stage1 关闭)
/// - 5: `T·A·C.a`(stage1 arg2 = BLACKTEXBUF `DAT_00801d9c`)
/// - 3/7: `T·A·C.a + (1 − C.a)`(arg2 = 白纹理 `DAT_00801d98` / 白 TFACTOR)
///
/// 因此这里先算 stage 源色,再套 D3D9 的 blend 因子。
///
/// 证据:`EVID-J-01`(`docs/fidelity-ledger-j.md`);D3D9 头
/// `D3DBLEND_SRCALPHA=5`、`D3DTOP_BLENDCURRENTALPHA=16`、
/// `D3DRS_SEPARATEALPHABLENDENABLE=206`;`DAT_00801d98/9c` 的错误串
/// “WHITETEXBUF/BLACKTEXBUF ERROR.”(`FUN_00462e40` 行 282-310)。
fn blend_pixel(
    dst: [u8; 4],
    src: [u8; 4],
    layer_alpha: u8,
    src_alpha: u8,
    mode: BlendMode,
) -> [u8; 4] {
    blend_pixel_with_stage(dst, src, layer_alpha, src_alpha, mode, false)
}

/// 引擎 HLSL 转场(psC/psD)的混合:像素着色器已接管源色,
/// 不再套固定管线 stage0/stage1 的 `MOD(D,T)`/`BCA` 归约。
fn blend_pixel_shader(
    dst: [u8; 4],
    src: [u8; 4],
    layer_alpha: u8,
    src_alpha: u8,
    mode: BlendMode,
) -> [u8; 4] {
    blend_pixel_with_stage(dst, src, layer_alpha, src_alpha, mode, true)
}

/// 固定管线的两阶段纹理归约(render-parity §5.2):返回 0..1 的源 RGB。
///
/// - `MODE 0/1`:stage0 `SELECTARG1(T)` = `T`;
/// - `MODE 2/6/9`:stage0 `MOD(D,T)` = `T·A`(顶点 DIFFUSE 的 A 灰度);
/// - `MODE 5`:stage0 同上,stage1 `BLENDCURRENTALPHA(CURRENT, 黑纹理)`
///   再乘当前 alpha ⇒ `T·A·C.a`;
/// - `MODE 3/7`:stage1 `BLENDCURRENTALPHA` 白纹理/TFACTOR 再混一次
///   `T·A·C.a + (1 − C.a)`;
/// - `shader_stage`(psC/psD)由像素着色器直接给出源色,不再归约。
///
/// 单独成函数是因为交叉检查测试(`blend_pixel_matches_generic_d3d9_equation`)
/// 要与 `blend_pixel` 复用同一份归约,避免“第二套手写公式”。
#[cfg(test)]
fn stage_reduce(
    src: [u8; 4],
    layer: f64,
    a: f64,
    mode: BlendMode,
    shader_stage: bool,
) -> (f64, f64, f64) {
    let tex = |i: usize| f64::from(src[i]) / 255.0;
    if shader_stage {
        return (tex(0), tex(1), tex(2));
    }
    match mode.engine_effective() {
        BlendMode::Normal | BlendMode::Add => (tex(0), tex(1), tex(2)),
        BlendMode::Screen => (tex(0) * a * layer, tex(1) * a * layer, tex(2) * a * layer),
        BlendMode::Multiply | BlendMode::Darken => (
            tex(0) * layer * a + (1.0 - a),
            tex(1) * layer * a + (1.0 - a),
            tex(2) * layer * a + (1.0 - a),
        ),
        _ => (tex(0) * layer, tex(1) * layer, tex(2) * layer),
    }
}

#[inline(always)]
fn blend_pixel_with_stage(
    dst: [u8; 4],
    src: [u8; 4],
    layer_alpha: u8,
    src_alpha: u8,
    mode: BlendMode,
    shader_stage: bool,
) -> [u8; 4] {
    // Exact integer implementation of the D3D9 rgba8 unorm blend equations.
    // Because 255 and 255^2 = 65025 are odd, rational results k/255 and k/65025
    // can never land on a half-integer tie; integer half-up rounding is bit-exact
    // with the f64 reference model across all 256^3 combinations (verified by test).
    let mode = mode.engine_effective();
    let a = u32::from(src_alpha);
    match mode {
        BlendMode::Normal => blend_normal_px(dst, src, src_alpha),
        BlendMode::Add => {
            if src_alpha == 0 {
                return dst;
            }
            [
                dst[0].saturating_add(div255_round(u32::from(src[0]) * a)),
                dst[1].saturating_add(div255_round(u32::from(src[1]) * a)),
                dst[2].saturating_add(div255_round(u32::from(src[2]) * a)),
                dst[3].saturating_add(div255_round(a * a)),
            ]
        }
        BlendMode::Subtract => {
            if src_alpha == 0 {
                return dst;
            }
            let s = if shader_stage {
                [src[0], src[1], src[2]]
            } else {
                let la = u32::from(layer_alpha);
                [
                    div255_round(u32::from(src[0]) * la),
                    div255_round(u32::from(src[1]) * la),
                    div255_round(u32::from(src[2]) * la),
                ]
            };
            [
                dst[0].saturating_sub(div255_round(u32::from(s[0]) * a)),
                dst[1].saturating_sub(div255_round(u32::from(s[1]) * a)),
                dst[2].saturating_sub(div255_round(u32::from(s[2]) * a)),
                dst[3].saturating_sub(div255_round(a * a)),
            ]
        }
        BlendMode::Multiply => {
            let s = if shader_stage {
                [src[0], src[1], src[2]]
            } else {
                let la_a = u32::from(layer_alpha) * a;
                let base = 65025 * (255 - a) + 32512;
                [
                    ((u32::from(src[0]) * la_a + base) / 65025) as u8,
                    ((u32::from(src[1]) * la_a + base) / 65025) as u8,
                    ((u32::from(src[2]) * la_a + base) / 65025) as u8,
                ]
            };
            [
                div255_round(u32::from(dst[0]) * u32::from(s[0])),
                div255_round(u32::from(dst[1]) * u32::from(s[1])),
                div255_round(u32::from(dst[2]) * u32::from(s[2])),
                div255_round(u32::from(dst[3]) * a),
            ]
        }
        BlendMode::Screen => {
            if !shader_stage && src_alpha == 0 {
                return dst;
            }
            let s = if shader_stage {
                [src[0], src[1], src[2]]
            } else {
                let la_a = u32::from(layer_alpha) * a;
                [
                    ((u32::from(src[0]) * la_a + 32512) / 65025) as u8,
                    ((u32::from(src[1]) * la_a + 32512) / 65025) as u8,
                    ((u32::from(src[2]) * la_a + 32512) / 65025) as u8,
                ]
            };
            [
                (u32::from(s[0]) + u32::from(dst[0])
                    - u32::from(div255_round(u32::from(s[0]) * u32::from(dst[0]))))
                    as u8,
                (u32::from(s[1]) + u32::from(dst[1])
                    - u32::from(div255_round(u32::from(s[1]) * u32::from(dst[1]))))
                    as u8,
                (u32::from(s[2]) + u32::from(dst[2])
                    - u32::from(div255_round(u32::from(s[2]) * u32::from(dst[2]))))
                    as u8,
                dst[3] + div255_round(a * (255 - u32::from(dst[3]))),
            ]
        }
        BlendMode::Lighten => {
            let s = if shader_stage {
                [src[0], src[1], src[2]]
            } else {
                let la = u32::from(layer_alpha);
                [
                    div255_round(u32::from(src[0]) * la),
                    div255_round(u32::from(src[1]) * la),
                    div255_round(u32::from(src[2]) * la),
                ]
            };
            [
                s[0].max(dst[0]),
                s[1].max(dst[1]),
                s[2].max(dst[2]),
                src_alpha.max(dst[3]),
            ]
        }
        BlendMode::Darken => {
            let s = if shader_stage {
                [src[0], src[1], src[2]]
            } else {
                let la_a = u32::from(layer_alpha) * a;
                let base = 65025 * (255 - a) + 32512;
                [
                    ((u32::from(src[0]) * la_a + base) / 65025) as u8,
                    ((u32::from(src[1]) * la_a + base) / 65025) as u8,
                    ((u32::from(src[2]) * la_a + base) / 65025) as u8,
                ]
            };
            [
                s[0].min(dst[0]),
                s[1].min(dst[1]),
                s[2].min(dst[2]),
                src_alpha.min(dst[3]),
            ]
        }
        BlendMode::Exclusion => {
            let s = if shader_stage {
                [src[0], src[1], src[2]]
            } else {
                let la = u32::from(layer_alpha);
                [
                    div255_round(u32::from(src[0]) * la),
                    div255_round(u32::from(src[1]) * la),
                    div255_round(u32::from(src[2]) * la),
                ]
            };
            let excl = |sc: u8, dc: u8| -> u8 {
                let su = u32::from(sc);
                let du = u32::from(dc);
                let sub = (2 * su * du + 127) / 255;
                (su + du).saturating_sub(sub).min(255) as u8
            };
            let d3 = u32::from(dst[3]);
            let out_a = ((a * (255 - d3) + d3 * (255 - a) + 127) / 255) as u8;
            [
                excl(s[0], dst[0]),
                excl(s[1], dst[1]),
                excl(s[2], dst[2]),
                out_a,
            ]
        }
        _ => dst,
    }
}

pub fn frame_has_drawable_output(frame: &CompositorFrame) -> bool {
    if frame.text_layout.is_some() || !frame.text_draws.is_empty() {
        return true;
    }
    let mut offscreen_drawable: BTreeMap<&LayerId, bool> = BTreeMap::new();
    for pass in &frame.passes {
        match &pass.target {
            PassTarget::Offscreen(id) => {
                let drawable = pass
                    .ops
                    .iter()
                    .any(|op| op_predict_drawable(op, &offscreen_drawable));
                offscreen_drawable.insert(id, drawable);
            }
            PassTarget::Screen => {
                if pass
                    .ops
                    .iter()
                    .any(|op| op_predict_drawable(op, &offscreen_drawable))
                {
                    return true;
                }
            }
            PassTarget::Texture(_) => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_normal_uses_source_alpha_squared_for_alpha_channel() {
        // RGB 用 As;alpha 同因子 => As² + Ad·(1−As)。
        let out = blend_pixel(
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            128,
            128,
            BlendMode::Normal,
        );
        assert_eq!(out, [128, 128, 128, 191]);
        let over_transparent = blend_pixel(
            [0, 0, 0, 0],
            [255, 255, 255, 255],
            128,
            128,
            BlendMode::Normal,
        );
        assert_eq!(over_transparent, [128, 128, 128, 64]);
    }

    #[test]
    fn blend_add_and_subtract() {
        assert_eq!(
            blend_pixel(
                [10, 20, 30, 255],
                [100, 100, 100, 255],
                128,
                128,
                BlendMode::Add
            ),
            [60, 70, 80, 255]
        );
        assert_eq!(
            blend_pixel(
                [100, 100, 100, 255],
                [200, 200, 200, 255],
                128,
                128,
                BlendMode::Subtract
            ),
            // stage0 = MOD(D,T) = T·A;blend = dst − stage·C.a = 100 − 200·A²,
            // A=128/255 => 100 − 50.4 = 49.6 -> 50;alpha 255 − A² = 191。
            [50, 50, 50, 191]
        );
    }

    #[test]
    fn blend_multiply_screen_lighten_darken_exclusion_opaque() {
        let dst = [100, 150, 200, 255];
        let src = [200, 100, 50, 255];
        assert_eq!(
            blend_pixel(dst, src, 255, 255, BlendMode::Multiply),
            [78, 59, 39, 255]
        );
        assert_eq!(
            blend_pixel(dst, src, 255, 255, BlendMode::Screen),
            [222, 191, 211, 255]
        );
        assert_eq!(
            blend_pixel(dst, src, 255, 255, BlendMode::Lighten),
            [200, 150, 200, 255]
        );
        assert_eq!(
            blend_pixel(dst, src, 255, 255, BlendMode::Darken),
            [100, 100, 50, 255]
        );
        assert_eq!(
            blend_pixel(dst, src, 255, 255, BlendMode::Exclusion),
            // D3D9 对此模式用 INVDSTCOLOR/INVSRCCOLOR 同因子,alpha 也被
            // `1−src` 乘:源 alpha=1 => dst.a×0 = 0(状态表语义,不是笔误)。
            [143, 132, 172, 0]
        );
    }

    #[test]
    fn blend_screen_uses_stage1_current_alpha_for_source_rgb() {
        // 官方 MODE 5:stage0 = T·A,stage1 BLENDCURRENTALPHA(CURRENT,
        // BLACKTEXBUF) 再乘 C.a(= 纹理 alpha × 层 A)⇒ 源 RGB = T·A·C.a。
        // 光照/flare 素材是「RGB=白、alpha=形状」的面,不乘 C.a 会把整块
        // 白矩形刷上屏(<v500-relirium> 车窗外白块)。
        let dst = [100, 150, 200, 255];
        assert_eq!(
            blend_pixel(dst, [255, 255, 255, 0], 255, 0, BlendMode::Screen),
            dst,
            "纹理 alpha=0 的光照面不得改变屏幕"
        );
        // 层 A=255、纹理 alpha=128:源 RGB = 255·1·(128/255) = 128。
        assert_eq!(
            blend_pixel(dst, [255, 255, 255, 128], 255, 128, BlendMode::Screen),
            [178, 203, 228, 255]
        );
        // 层 A=128、纹理 alpha=255:源 RGB = 255·(128/255)·(128/255) ≈ 64,
        // 不是只乘一次 C.a 的 128。
        assert_eq!(
            blend_pixel([0, 0, 0, 0], [255, 255, 255, 255], 128, 128, BlendMode::Screen),
            [64, 64, 64, 128]
        );
    }

    #[test]
    fn blend_multiply_uses_stage1_current_alpha_for_white_mix() {
        // A=128:stage0 = T·A,stage1 = stage0·C.a + 白·(1−C.a)
        // = 200·0.502·0.502 + 0.498 ≈ 0.696;blend = dst·stage ≈ 69。
        // 少乘 C.a 会得到 0.892(旧行为,偏亮)。
        assert_eq!(
            blend_pixel(
                [100, 100, 100, 255],
                [200, 200, 200, 255],
                128,
                128,
                BlendMode::Multiply
            ),
            [69, 69, 69, 128]
        );
    }

    #[test]
    fn alpha_clamps_to_255() {
        assert_eq!(layer_alpha(256), 255);
        assert_eq!(layer_alpha(-3), 0);
        assert_eq!(layer_alpha(128), 128);
    }

    #[test]
    fn point_sample_uses_pixel_centers() {
        let tex = Texture {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 255, 0, 255],
        };
        let image = ImageRef::from_texture(&tex);
        let sampled: Vec<u8> = (0..3)
            .map(|dx| sample(image, dx, 0, 3, 1, FilterMode::Point)[1])
            .collect();
        assert_eq!(sampled, vec![0, 255, 255]);
    }

    #[test]
    fn copy_region_blit_places_crop_at_origin() {
        let src = Surface {
            width: 4,
            height: 2,
            rgba: vec![
                1, 0, 0, 255, 1, 0, 0, 255, 2, 0, 0, 255, 2, 0, 0, 255, 1, 0, 0, 255, 1, 0, 0, 255,
                2, 0, 0, 255, 2, 0, 0, 255,
            ],
        };
        let mut dst = Surface::new(4, 2, [0, 0, 0, 0]);
        blit(&src, &mut dst, 2, 0, 3, 1);
        assert_eq!(dst.pixel(0, 0), Some([2, 0, 0, 255]));
        assert_eq!(dst.pixel(1, 0), Some([2, 0, 0, 255]));
        assert_eq!(dst.pixel(2, 0), Some([0, 0, 0, 0]));
    }

    #[test]
    fn shader_transition_bypasses_fixed_stage_reduction() {
        // psC/psD 的像素着色器直接给出源色;固定管线的 MOD(D,T) 不再生效。
        // MODE 2 + A=128:固定路径 = dst − (T·A)·A = 50;
        // HLSL 路径 = dst − T·A = 0。
        assert_eq!(
            blend_pixel(
                [100, 100, 100, 255],
                [200, 200, 200, 255],
                128,
                128,
                BlendMode::Subtract
            ),
            [50, 50, 50, 191]
        );
        assert_eq!(
            blend_pixel_shader(
                [100, 100, 100, 255],
                [200, 200, 200, 255],
                128,
                128,
                BlendMode::Subtract
            ),
            [0, 0, 0, 191]
        );
    }

    /// 网格输入:(dst, src, layer A)。覆盖全 0 / 全满 / 半透明 / 奇数低位,
    /// 以及 `Multiply` 白混、`Exclusion` 同因子 alpha 等分支的敏感点。
    const BLEND_GRID: &[([u8; 4], [u8; 4], u8)] = &[
        ([0, 0, 0, 0], [0, 0, 0, 0], 0),
        ([0, 0, 0, 0], [0, 0, 0, 0], 255),
        ([255, 255, 255, 255], [255, 255, 255, 255], 255),
        ([255, 255, 255, 255], [255, 255, 255, 255], 128),
        ([0, 0, 0, 255], [255, 255, 255, 255], 128),
        ([10, 20, 30, 40], [50, 60, 70, 80], 0),
        ([10, 20, 30, 40], [50, 60, 70, 80], 128),
        ([10, 20, 30, 40], [50, 60, 70, 80], 255),
        ([100, 150, 200, 255], [200, 100, 50, 255], 128),
        ([100, 150, 200, 255], [200, 100, 50, 255], 64),
        ([37, 41, 43, 211], [13, 244, 99, 7], 192),
        ([128, 128, 128, 128], [200, 200, 200, 255], 128),
    ];

    /// 测试用的通用 D3D9 混合方程:因子/运算全部读自
    /// [`yu_gfx::FixedPipelineState`](即 `fixed_state()` 的状态表),
    /// 不含任何按模式手写的公式。源操作数 = stage 归约后的 RGB + 片元
    /// alpha(EVID-J-01:oC0.a = `纹理α × 层A`,无 SEPARATEALPHA)。
    fn d3d9_equation_from_state(
        dst: [u8; 4],
        reduced_src: [u8; 3],
        src_alpha: u8,
        state: &yu_gfx::FixedPipelineState,
    ) -> [u8; 4] {
        let q = |v: f64| v.round().clamp(0.0, 255.0) as u8;
        let s: [f64; 4] = [
            f64::from(reduced_src[0]),
            f64::from(reduced_src[1]),
            f64::from(reduced_src[2]),
            f64::from(src_alpha),
        ];
        let d: [f64; 4] = dst.map(f64::from);
        // D3D9 的因子是**绝对的**:`SRC*` 永远读源操作数(oC0)、`DEST*`
        // 永远读目标像素,与因子写在 SRCBLEND 还是 DESTBLEND 无关
        // (`d3d9types.h` `D3DBLEND` 语义;MODE 0 的 `a²` 正是 DESTBLEND=
        // INVSRCALPHA 读回同一个源 alpha 的结果)。
        let factor = |kind: yu_gfx::BlendFactor| -> [f64; 4] {
            match kind {
                yu_gfx::BlendFactor::Zero => [0.0; 4],
                yu_gfx::BlendFactor::One => [1.0; 4],
                yu_gfx::BlendFactor::SrcColor => s.map(|c| c / 255.0),
                yu_gfx::BlendFactor::InvSrcColor => s.map(|c| 1.0 - c / 255.0),
                yu_gfx::BlendFactor::SrcAlpha => [s[3] / 255.0; 4],
                yu_gfx::BlendFactor::InvSrcAlpha => [1.0 - s[3] / 255.0; 4],
                yu_gfx::BlendFactor::DestColor => d.map(|c| c / 255.0),
                yu_gfx::BlendFactor::InvDestColor => d.map(|c| 1.0 - c / 255.0),
            }
        };
        let fs = factor(state.src_blend);
        let fd = factor(state.dst_blend);
        let mut out = [0u8; 4];
        for i in 0..4 {
            let v = match state.blend_op {
                yu_gfx::BlendOp::Add => s[i] * fs[i] + d[i] * fd[i],
                yu_gfx::BlendOp::Subtract => s[i] * fs[i] - d[i] * fd[i],
                yu_gfx::BlendOp::RevSubtract => d[i] * fd[i] - s[i] * fs[i],
                yu_gfx::BlendOp::Min => s[i].min(d[i]),
                yu_gfx::BlendOp::Max => s[i].max(d[i]),
            };
            out[i] = q(v);
        }
        out
    }

    /// P2-8(backend-soft-review):手写 blend 公式必须能从 `fixed_state()`
    /// 的 D3D9 状态**机械推出**——状态表与公式任何一侧单独改动都会在此失败,
    /// 而不是漂移到像素里。stage 归约复用 [`stage_reduce`](单一事实来源),
    /// 方程因子/运算由状态表通用求值。
    #[test]
    fn blend_pixel_matches_generic_d3d9_equation_from_state_table() {
        for mode in BlendMode::ALL {
            // 可执行集 = 有状态表的集合:执行门也由状态表驱动。
            assert_eq!(
                supported_blend(mode).is_some(),
                mode.fixed_state().is_some(),
                "mode {} 的可执行集与状态表不一致",
                mode.code()
            );
            let Some(state) = mode.fixed_state() else {
                continue;
            };
            for &(dst, src, layer_alpha) in BLEND_GRID {
                let src_alpha = mul255(src[3], layer_alpha);
                let got = blend_pixel(dst, src, layer_alpha, src_alpha, mode);
                let a = f64::from(src_alpha) / 255.0;
                let layer = f64::from(layer_alpha) / 255.0;
                let q = |v: f64| v.round().clamp(0.0, 255.0) as u8;
                let (s0, s1, s2) = stage_reduce(src, layer, a, mode, false);
                let reduced = [q(s0 * 255.0), q(s1 * 255.0), q(s2 * 255.0)];
                let expected = d3d9_equation_from_state(dst, reduced, src_alpha, &state);
                assert_eq!(
                    got,
                    expected,
                    "mode {} dst={dst:?} src={src:?} A={layer_alpha}",
                    mode.code()
                );
            }
        }
    }

    #[test]
    fn div255_round_is_bit_exact_across_full_domain() {
        for n in 0u32..=65025 {
            let expected = ((n + 127) / 255) as u8;
            let expected_f64 = (f64::from(n) / 255.0).round() as u8;
            assert_eq!(div255_round(n), expected, "n={n}");
            assert_eq!(div255_round(n), expected_f64, "f64 n={n}");
        }
    }

    #[test]
    fn integer_blend_matches_f64_reference_for_all_modes_and_stages() {
        let vals = [0u8, 1, 2, 31, 64, 127, 128, 129, 191, 253, 254, 255];
        let q = |v: f64| v.round().clamp(0.0, 255.0) as u8;
        let ref_blend = |dst: [u8; 4],
                         src: [u8; 4],
                         layer_alpha: u8,
                         src_alpha: u8,
                         mode: BlendMode,
                         shader_stage: bool|
         -> [u8; 4] {
            let mode = mode.engine_effective();
            let a = f64::from(src_alpha) / 255.0;
            let inv = 1.0 - a;
            let layer = f64::from(layer_alpha) / 255.0;
            let (s0, s1, s2) = stage_reduce(src, layer, a, mode, shader_stage);
            let s = [
                f64::from(q(s0 * 255.0)),
                f64::from(q(s1 * 255.0)),
                f64::from(q(s2 * 255.0)),
            ];
            let d = |i: usize| f64::from(dst[i]);
            match mode {
                BlendMode::Normal => [
                    q(s[0] * a + d(0) * inv),
                    q(s[1] * a + d(1) * inv),
                    q(s[2] * a + d(2) * inv),
                    q(a * a * 255.0 + d(3) * inv),
                ],
                BlendMode::Add => [
                    q(s[0] * a + d(0)),
                    q(s[1] * a + d(1)),
                    q(s[2] * a + d(2)),
                    q(a * a * 255.0 + d(3)),
                ],
                BlendMode::Subtract => [
                    q(d(0) - s[0] * a),
                    q(d(1) - s[1] * a),
                    q(d(2) - s[2] * a),
                    q(d(3) - a * a * 255.0),
                ],
                BlendMode::Multiply => [
                    q(d(0) * s[0] / 255.0),
                    q(d(1) * s[1] / 255.0),
                    q(d(2) * s[2] / 255.0),
                    q(d(3) * a),
                ],
                BlendMode::Screen => [
                    q(s[0] + d(0) - s[0] * d(0) / 255.0),
                    q(s[1] + d(1) - s[1] * d(1) / 255.0),
                    q(s[2] + d(2) - s[2] * d(2) / 255.0),
                    q(a * (1.0 - d(3) / 255.0) * 255.0 + d(3)),
                ],
                BlendMode::Lighten => [
                    q(s[0].max(d(0))),
                    q(s[1].max(d(1))),
                    q(s[2].max(d(2))),
                    q((a * 255.0).max(d(3))),
                ],
                BlendMode::Darken => [
                    q(s[0].min(d(0))),
                    q(s[1].min(d(1))),
                    q(s[2].min(d(2))),
                    q((a * 255.0).min(d(3))),
                ],
                BlendMode::Exclusion => [
                    q(s[0] + d(0) - 2.0 * s[0] * d(0) / 255.0),
                    q(s[1] + d(1) - 2.0 * s[1] * d(1) / 255.0),
                    q(s[2] + d(2) - 2.0 * s[2] * d(2) / 255.0),
                    q(a * 255.0 * (1.0 - d(3) / 255.0) + d(3) * (1.0 - a)),
                ],
                _ => dst,
            }
        };
        for mode in BlendMode::ALL {
            if supported_blend(mode).is_none() {
                continue;
            }
            for shader_stage in [false, true] {
                for &sc in &vals {
                    for &dc in &vals {
                        for &la in &vals {
                            for &sa in &vals {
                                let dst = [dc, 255 - dc, sc, dc];
                                let src = [sc, dc, 255 - sc, sa];
                                let got = blend_pixel_with_stage(dst, src, la, sa, mode, shader_stage);
                                let exp = ref_blend(dst, src, la, sa, mode, shader_stage);
                                assert_eq!(
                                    got, exp,
                                    "mode={mode:?} shader={shader_stage} dst={dst:?} src={src:?} la={la} sa={sa}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn alloc_filled_rgba_and_scale_region_crop_match_reference() {
        assert!(yu_render_core::alloc_filled_rgba(0, [1, 2, 3, 4]).is_empty());
        assert_eq!(yu_render_core::alloc_filled_rgba(3, [0, 0, 0, 0]), vec![0; 12]);
        assert_eq!(
            yu_render_core::alloc_filled_rgba(3, [7, 7, 7, 7]),
            vec![7; 12]
        );
        let filled = yu_render_core::alloc_filled_rgba(17, [10, 20, 30, 255]);
        assert_eq!(filled.len(), 68);
        for px in filled.chunks_exact(4) {
            assert_eq!(px, &[10, 20, 30, 255]);
        }

        // 1:1 crop with partial out-of-bounds region
        let src = Texture {
            width: 4,
            height: 4,
            rgba: (0u8..64).collect(),
        };
        let cropped = yu_render_core::scale_region(&src, 3, 3, Some((-1, 1, 1, 3)), true);
        assert_eq!(cropped.width, 3);
        assert_eq!(cropped.height, 3);
        // Column 0 (x = -1) is out of bounds -> transparent black.
        assert_eq!(cropped.pixel(0, 0), Some([0, 0, 0, 0]));
        // (1, 0) maps to src (0, 1)
        assert_eq!(cropped.pixel(1, 0), src.pixel(0, 1));
        // (2, 2) maps to src (1, 3)
        assert_eq!(cropped.pixel(2, 2), src.pixel(1, 3));
    }

    #[test]
    fn draw_image_fast_paths_handle_solid_direct_scaled_and_alpha_zero() {
        let mut dst = Surface::new(8, 8, [10, 20, 30, 255]);
        let before = dst.clone();
        // alpha=0 Normal is an exact no-op
        let solid = [200u8, 100, 50, 255];
        draw_image(
            &mut dst,
            ImageRef {
                width: 1,
                height: 1,
                rgba: &solid,
                meta: None,
            },
            0.0,
            0.0,
            8.0,
            8.0,
            0,
            BlendMode::Normal,
            FilterMode::Point,
            None,
        );
        assert_eq!(dst, before);

        // 1x1 solid opaque fill covers clipped rect
        draw_image(
            &mut dst,
            ImageRef {
                width: 1,
                height: 1,
                rgba: &solid,
                meta: None,
            },
            2.0,
            2.0,
            4.0,
            4.0,
            255,
            BlendMode::Normal,
            FilterMode::Point,
            None,
        );
        assert_eq!(dst.pixel(1, 1), Some([10, 20, 30, 255]));
        assert_eq!(dst.pixel(2, 2), Some([200, 100, 50, 255]));
        assert_eq!(dst.pixel(5, 5), Some([200, 100, 50, 255]));
        assert_eq!(dst.pixel(6, 6), Some([10, 20, 30, 255]));

        // Direct 1:1 with mixed transparent / translucent / opaque pixels
        let src_px = [
            0, 0, 0, 0, // transparent
            100, 150, 200, 128, // translucent
            50, 60, 70, 255, // opaque
            255, 0, 0, 64, // translucent
        ];
        let mut dst2 = Surface::new(4, 1, [20, 40, 60, 255]);
        draw_image(
            &mut dst2,
            ImageRef {
                width: 4,
                height: 1,
                rgba: &src_px,
                meta: None,
            },
            0.0,
            0.0,
            4.0,
            1.0,
            255,
            BlendMode::Normal,
            FilterMode::Point,
            None,
        );
        assert_eq!(dst2.pixel(0, 0), Some([20, 40, 60, 255]));
        assert_eq!(
            dst2.pixel(1, 0),
            Some(blend_pixel([20, 40, 60, 255], [100, 150, 200, 128], 255, 128, BlendMode::Normal))
        );
        assert_eq!(dst2.pixel(2, 0), Some([50, 60, 70, 255]));
        assert_eq!(
            dst2.pixel(3, 0),
            Some(blend_pixel([20, 40, 60, 255], [255, 0, 0, 64], 255, 64, BlendMode::Normal))
        );
    }

    #[test]
    fn bilinear_lerp_fixed_point_bounds_and_parity() {
        // Extremes: all 0, all 255, and corners at wx/wy in {0, 128, 256}.
        for wx in (0u16..=256).step_by(16) {
            for wy in (0u16..=256).step_by(16) {
                assert_eq!(
                    yu_render_core::bilinear_lerp_px(
                        [255; 4], [255; 4], [255; 4], [255; 4], 256 - wx, wx, 256 - wy, wy
                    ),
                    [255; 4]
                );
                assert_eq!(
                    yu_render_core::bilinear_lerp_px(
                        [0; 4], [0; 4], [0; 4], [0; 4], 256 - wx, wx, 256 - wy, wy
                    ),
                    [0; 4]
                );
            }
        }
        let p00 = [10, 50, 200, 0];
        let p10 = [250, 100, 20, 128];
        let p01 = [30, 240, 80, 255];
        let p11 = [190, 10, 255, 64];
        assert_eq!(yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, 256, 0, 256, 0), p00);
        assert_eq!(yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, 0, 256, 256, 0), p10);
        assert_eq!(yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, 256, 0, 0, 256), p01);
        assert_eq!(yu_render_core::bilinear_lerp_px(p00, p10, p01, p11, 0, 256, 0, 256), p11);
        for wx in [0u16, 1, 64, 127, 128, 192, 255, 256] {
            for wy in [0u16, 1, 64, 127, 128, 192, 255, 256] {
                let got = yu_render_core::bilinear_lerp_px(
                    p00, p10, p01, p11, 256 - wx, wx, 256 - wy, wy,
                );
                let fx = f64::from(wx) / 256.0;
                let fy = f64::from(wy) / 256.0;
                for c in 0..4 {
                    let top = f64::from(p00[c]) * (1.0 - fx) + f64::from(p10[c]) * fx;
                    let bot = f64::from(p01[c]) * (1.0 - fx) + f64::from(p11[c]) * fx;
                    let exact = (top * (1.0 - fy) + bot * fy).round() as i32;
                    let diff = (i32::from(got[c]) - exact).abs();
                    assert!(diff <= 1, "c={c} wx={wx} wy={wy} got={} exact={exact}", got[c]);
                }
            }
        }
    }

    #[test]
    fn fill_rgba_pattern_and_alloc_cover_all_chunk_boundaries() {
        let px = [12, 34, 56, 255];
        for count in [0usize, 1, 3, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 4096, 5000] {
            let a = yu_render_core::alloc_filled_rgba(count, px);
            assert_eq!(a.len(), count * 4);
            for chunk in a.chunks_exact(4) {
                assert_eq!(chunk, &px);
            }
            let mut b = vec![99u8; count * 4];
            yu_render_core::fill_rgba_pattern(&mut b, px);
            assert_eq!(a, b);
        }
    }

    fn empty_store() -> TextureStore {
        TextureStore::new(
            Box::new(yu_vfs::MemSource::new(yu_vfs::Codec::Cp932)),
            yu_vfs::Codec::Cp932,
            Vec::new(),
        )
    }

    #[test]
    fn last_frame_cache_updates_report_frame_and_invalidates_on_mutations() {
        let mut renderer = SoftRenderer::new(empty_store());
        let vp = yu_gfx::Viewport {
            width: 4,
            height: 4,
        };
        let mut f1 = CompositorFrame::new(10, vp);
        f1.clear = Clear::explicit([10, 20, 30, 255]);
        let o1 = renderer.render_frame(&f1);
        assert_eq!(o1.report.frame, 10);
        assert_eq!(o1.surface.pixel(0, 0), Some([10, 20, 30, 255]));

        // Frame 11 has identical visual content: reuses Surface Arc AND updates report.frame.
        let mut f2 = f1.clone();
        f2.frame = 11;
        let o2 = renderer.render_frame(&f2);
        assert!(Arc::ptr_eq(&o1.surface, &o2.surface));
        assert_eq!(o2.report.frame, 11);

        // Mutable accessor invalidates cache so next frame renders freshly.
        let _ = renderer.textures_mut();
        let mut f3 = f1.clone();
        f3.frame = 12;
        let o3 = renderer.render_frame(&f3);
        assert!(!Arc::ptr_eq(&o2.surface, &o3.surface));
        assert_eq!(o3.report.frame, 12);
    }

    #[test]
    fn prev_screen_ping_pong_reuses_buffer_without_aliasing_last_screen() {
        let mut renderer = SoftRenderer::new(empty_store());
        let vp = yu_gfx::Viewport {
            width: 8,
            height: 8,
        };
        let mut ptrs = Vec::new();
        for i in 0u8..4 {
            let mut f = CompositorFrame::new(u64::from(i), vp);
            f.clear = Clear::explicit([i * 40, 10, 20, 255]);
            f.passes.push(yu_gfx::Pass {
                target: PassTarget::Screen,
                clear: None,
                ops: Vec::new(),
            });
            let out = renderer.render_frame(&f);
            assert_eq!(out.surface.pixel(0, 0), Some([i * 40, 10, 20, 255]));
            ptrs.push(out.surface.rgba.as_ptr() as usize);
            // Drop `out` as host replaces its previous frame handle.
        }
        // Frame 2 should reuse Frame 0's buffer (ping-pong), and Frame 3 should reuse Frame 1's.
        assert_eq!(ptrs[2], ptrs[0]);
        assert_eq!(ptrs[3], ptrs[1]);
        assert_ne!(ptrs[0], ptrs[1]);
    }

    #[test]
    fn derived_image_cache_and_sig_distinguish_upstream_changes_and_prune_lru() {
        let mut cache = ImageCache::new();
        let base_a = texture_ref_sig(&TextureRef::Asset(b"char/a".to_vec()), None, None).unwrap();
        let base_b = texture_ref_sig(&TextureRef::Asset(b"char/b".to_vec()), None, None).unwrap();
        assert_ne!(base_a, base_b);

        let op = ImageOpSig::Size {
            bilinear: true,
            width: 4,
            height: 4,
        };
        let tex_a = Rc::new(Texture {
            width: 2,
            height: 2,
            rgba: vec![255, 0, 0, 255].repeat(4),
        });
        let tex_b = Rc::new(Texture {
            width: 2,
            height: 2,
            rgba: vec![0, 255, 0, 255].repeat(4),
        });
        let sig_a = derive_scale_sig(base_a, &op, Some((0, 0, 3, 3)));
        let sig_b = derive_scale_sig(base_b, &op, Some((0, 0, 3, 3)));
        assert_ne!(sig_a, sig_b);

        cache.insert_derived(sig_a, op.clone(), Some((0, 0, 1, 1)), tex_a.clone(), LazyMeta::new());
        cache.insert_derived(sig_b, op.clone(), Some((0, 0, 1, 1)), tex_b.clone(), LazyMeta::new());
        assert!(Rc::ptr_eq(
            &cache.get_derived(sig_a, &op, Some((0, 0, 1, 1))).unwrap().0,
            &tex_a
        ));
        assert!(Rc::ptr_eq(
            &cache.get_derived(sig_b, &op, Some((0, 0, 1, 1))).unwrap().0,
            &tex_b
        ));
        // Region difference must not collide.
        assert!(cache.get_derived(sig_a, &op, Some((1, 0, 2, 1))).is_none());

        // Overfilling past DERIVED_MAX_ENTRIES prunes LRU without wiping hot entries.
        for i in 0..(ImageCache::DERIVED_MAX_ENTRIES as u128 + 16) {
            cache.insert_derived(
                10_000 + i,
                op.clone(),
                None,
                Rc::new(Texture {
                    width: 1,
                    height: 1,
                    rgba: vec![0, 0, 0, 255],
                }),
                LazyMeta::new(),
            );
        }
        // Touch sig_a so it is freshest before pruning.
        let _ = cache.get_derived(sig_a, &op, Some((0, 0, 1, 1)));
        cache.prune();
        assert!(cache.derived.len() <= ImageCache::DERIVED_MAX_ENTRIES);
        assert!(cache.get_derived(sig_a, &op, Some((0, 0, 1, 1))).is_some());
    }

    #[test]
    fn direct_add_and_screen_match_scalar_blend_pixel_bit_for_bit() {
        let mut src = Vec::new();
        let mut dst_init = Vec::new();
        let samples: &[u8] = &[0, 1, 63, 127, 128, 200, 254, 255];
        for (i, &sa) in samples.iter().enumerate() {
            for (j, &da) in samples.iter().enumerate() {
                src.extend_from_slice(&[
                    samples[(i * 3 + j) % samples.len()],
                    samples[(i + j * 5) % samples.len()],
                    samples[(i * 7 + j * 2) % samples.len()],
                    sa,
                ]);
                dst_init.extend_from_slice(&[
                    samples[(i * 5 + j * 3) % samples.len()],
                    samples[(i * 2 + j * 7) % samples.len()],
                    samples[(i + j) % samples.len()],
                    da,
                ]);
            }
        }
        // Add with alpha=255 and alpha=137
        for &alpha in &[255u8, 137u8, 1u8] {
            let mut fast = dst_init.clone();
            blend_row_add_direct(&mut fast, &src, alpha);
            let mut ref_out = dst_init.clone();
            for (d, s) in ref_out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                let sa = if alpha == 255 {
                    s[3]
                } else {
                    mul255(s[3], alpha)
                };
                if sa == 0 {
                    continue;
                }
                let out = blend_pixel(
                    [d[0], d[1], d[2], d[3]],
                    [s[0], s[1], s[2], s[3]],
                    alpha,
                    sa,
                    BlendMode::Add,
                );
                d.copy_from_slice(&out);
            }
            assert_eq!(fast, ref_out, "blend_row_add_direct mismatch at alpha={alpha}");
        }
        // Screen with alpha=255
        let mut fast = dst_init.clone();
        blend_row_screen_direct_alpha255(&mut fast, &src);
        let mut ref_out = dst_init.clone();
        for (d, s) in ref_out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            if s[3] == 0 {
                continue;
            }
            let out = blend_pixel(
                [d[0], d[1], d[2], d[3]],
                [s[0], s[1], s[2], s[3]],
                255,
                s[3],
                BlendMode::Screen,
            );
            d.copy_from_slice(&out);
        }
        assert_eq!(fast, ref_out, "blend_row_screen_direct_alpha255 mismatch");
    }

    #[test]
    fn contiguous_bilinear_matches_general_lut_across_subpixel_offsets_and_blends() {
        let w = 13u32;
        let h = 5u32;
        let mut src_rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let a = if (x + y) % 4 == 0 {
                    0
                } else if (x + y) % 4 == 1 {
                    255
                } else {
                    ((x * 37 + y * 91) % 256) as u8
                };
                src_rgba.extend_from_slice(&[
                    ((x * 23 + y * 53) % 256) as u8,
                    ((x * 61 + y * 17) % 256) as u8,
                    ((x * 11 + y * 83) % 256) as u8,
                    a,
                ]);
            }
        }
        let img = ImageRef {
            width: w,
            height: h,
            rgba: &src_rgba,
            meta: None,
        };
        let dst_w = 18u32;
        let dst_h = 9u32;
        let base_dst: Vec<u8> = (0..(dst_w * dst_h * 4))
            .map(|i| ((i * 29 + 13) % 256) as u8)
            .collect();

        for &(ox, oy) in &[
            (1.3, 1.7),
            (1.0, 1.5),
            (1.5, 1.0),
            (1.999, 1.001),
            (-0.4, -0.6),
            (0.001, 0.999),
        ] {
            for &(blend, alpha) in &[
                (BlendMode::Normal, 255u8),
                (BlendMode::Normal, 137u8),
                (BlendMode::Add, 255u8),
                (BlendMode::Add, 137u8),
                (BlendMode::Screen, 255u8),
            ] {
                let mut fast = Surface {
                    width: dst_w,
                    height: dst_h,
                    rgba: base_dst.clone(),
                };
                draw_image(
                    &mut fast,
                    img,
                    ox,
                    oy,
                    f64::from(w),
                    f64::from(h),
                    alpha,
                    blend,
                    FilterMode::Linear,
                    None,
                );
                // Compute exact reference directly via `blend_row_bilinear` over the same clip rect.
                let mut expected = Surface {
                    width: dst_w,
                    height: dst_h,
                    rgba: base_dst.clone(),
                };
                let clip_x0 = (ox.floor() as i64).max(0);
                let clip_y0 = (oy.floor() as i64).max(0);
                let clip_x1 = ((ox + f64::from(w)).ceil() as i64).min(i64::from(dst_w));
                let clip_y1 = ((oy + f64::from(h)).ceil() as i64).min(i64::from(dst_h));
                let max_x = (w - 1) as f64;
                let max_y = (h - 1) as f64;
                let x_lut: Vec<(u32, u32, u16, u16)> = (clip_x0..clip_x1)
                    .map(|px| {
                        let dxf = (px as f64 + 0.5) - ox;
                        let xf = (dxf - 0.5).clamp(0.0, max_x);
                        let x0f = xf.floor();
                        let wx = ((xf - x0f) * 256.0 + 0.5) as u16;
                        let x0 = x0f as u32;
                        let x1 = (x0 + 1).min(w - 1);
                        (x0, x1, 256 - wx, wx)
                    })
                    .collect();
                assert!(
                    find_contiguous_x_run(&x_lut).is_some(),
                    "expected contiguous 1:1 run for ox={ox}"
                );
                let src_stride = w as usize * 4;
                let dst_stride = dst_w as usize * 4;
                let span = (clip_x1 - clip_x0) as usize;
                for py in clip_y0..clip_y1 {
                    let dyf = (py as f64 + 0.5) - oy;
                    let yf = (dyf - 0.5).clamp(0.0, max_y);
                    let y0f = yf.floor();
                    let wy = ((yf - y0f) * 256.0 + 0.5) as u16;
                    let y0 = y0f as u32;
                    let y1 = (y0 + 1).min(h - 1);
                    let (r0_px, _) =
                        img.rgba[y0 as usize * src_stride..(y0 as usize + 1) * src_stride]
                            .as_chunks::<4>();
                    let (r1_px, _) =
                        img.rgba[y1 as usize * src_stride..(y1 as usize + 1) * src_stride]
                            .as_chunks::<4>();
                    let d_start = py as usize * dst_stride + clip_x0 as usize * 4;
                    let (d_px, _) =
                        expected.rgba[d_start..d_start + span * 4].as_chunks_mut::<4>();
                    blend_row_bilinear(
                        d_px,
                        r0_px,
                        r1_px,
                        &x_lut,
                        256 - wy,
                        wy,
                        alpha,
                        blend,
                    );
                }
                assert_eq!(
                    fast.rgba, expected.rgba,
                    "contiguous bilinear mismatch at offset=({ox},{oy}) blend={blend:?} alpha={alpha}"
                );
            }
        }
    }

    #[test]
    fn blend_transition_rgba_matches_reference_weighted_lerp() {
        let vals: &[u8] = &[0, 1, 64, 127, 128, 200, 254, 255];
        let mut from = Vec::new();
        let mut to = Vec::new();
        for (i, &fa) in vals.iter().enumerate() {
            for (j, &ta) in vals.iter().enumerate() {
                from.extend_from_slice(&[
                    vals[(i * 3 + j) % vals.len()],
                    vals[(i + j * 5) % vals.len()],
                    vals[(i * 7 + j) % vals.len()],
                    fa,
                ]);
                to.extend_from_slice(&[
                    vals[(i * 2 + j * 3) % vals.len()],
                    vals[(i * 5 + j) % vals.len()],
                    vals[(i + j * 7) % vals.len()],
                    ta,
                ]);
            }
        }
        let n = (from.len() / 4) as u32;
        for &blend in &[0i64, 1, 64, 128, 255, 256] {
            let out = crate::imageop::blend_transition_rgba(n, 1, &from, n, 1, &to, blend);
            let w_to = (blend.clamp(0, 255) as u32) + 1;
            let w_from = 256 - w_to;
            for p in 0..(n as usize) {
                let fp = &from[p * 4..p * 4 + 4];
                let tp = &to[p * 4..p * 4 + 4];
                let fa = u32::from(fp[3]);
                let ta = u32::from(tp[3]);
                let wf = fa * w_from;
                let wt = ta * w_to;
                let denom = wf + wt;
                let a = ((denom + 128) >> 8).min(255) as u8;
                let expected = if denom == 0 {
                    [0, 0, 0, 0]
                } else {
                    [
                        ((u32::from(fp[0]) * wf + u32::from(tp[0]) * wt + denom / 2) / denom)
                            .min(255) as u8,
                        ((u32::from(fp[1]) * wf + u32::from(tp[1]) * wt + denom / 2) / denom)
                            .min(255) as u8,
                        ((u32::from(fp[2]) * wf + u32::from(tp[2]) * wt + denom / 2) / denom)
                            .min(255) as u8,
                        a,
                    ]
                };
                assert_eq!(
                    &out.rgba[p * 4..p * 4 + 4],
                    &expected,
                    "blend_transition_rgba mismatch at p={p} blend={blend}"
                );
            }
        }
    }

    #[test]
    fn scaled_and_flipped_rule_mask_transition_matches_reference() {
        let dst_w = 19u32;
        let dst_h = 11u32;
        let src_w = 15u32;
        let src_h = 9u32;
        let src_rgba: Vec<u8> = (0..(src_w * src_h))
            .flat_map(|i| {
                [
                    ((i * 37 + 11) % 256) as u8,
                    ((i * 73 + 29) % 256) as u8,
                    ((i * 19 + 53) % 256) as u8,
                    if i % 5 == 0 {
                        0
                    } else if i % 5 == 1 {
                        255
                    } else {
                        ((i * 41 + 7) % 256) as u8
                    },
                ]
            })
            .collect();
        let mask_w = 7u32;
        let mask_h = 5u32;
        let mask_rgba: Vec<u8> = (0..(mask_w * mask_h))
            .flat_map(|i| {
                let r = ((i * 29 + 5) % 256) as u8;
                [r, r, r, 255]
            })
            .collect();
        let base_dst: Vec<u8> = (0..(dst_w * dst_h * 4))
            .map(|i| ((i * 17 + 3) % 256) as u8)
            .collect();
        let img = ImageRef {
            width: src_w,
            height: src_h,
            rgba: &src_rgba,
            meta: None,
        };
        let mask_img = ImageRef {
            width: mask_w,
            height: mask_h,
            rgba: &mask_rgba,
            meta: None,
        };
        for filter in [FilterMode::Point, FilterMode::Linear] {
            for flip_h in [false, true] {
                for flip_v in [false, true] {
                    for reverse in [false, true] {
                        let transform = yu_gfx::MaskTransform {
                            reverse,
                            flip_h,
                            flip_v,
                        };
                        let fade = 0.35;
                        let fade2 = 4.0;
                        let alpha = 213u8;
                        let mut fast = Surface {
                            width: dst_w,
                            height: dst_h,
                            rgba: base_dst.clone(),
                        };
                        draw_image(
                            &mut fast,
                            img,
                            2.0,
                            1.0,
                            f64::from(src_w),
                            f64::from(src_h),
                            alpha,
                            BlendMode::Normal,
                            filter,
                            Some(TransitionMask {
                                image: mask_img,
                                fade,
                                fade2,
                                transform,
                            }),
                        );
                        // Reference pixel-by-pixel evaluation using `sample` + `blend_pixel_shader`.
                        let mut expected = Surface {
                            width: dst_w,
                            height: dst_h,
                            rgba: base_dst.clone(),
                        };
                        for py in 1..1 + src_h {
                            for px in 2..2 + src_w {
                                let dxf = (px as f64 + 0.5) - 2.0;
                                let dyf = (py as f64 + 0.5) - 1.0;
                                let sx = (dxf.max(0.0) as u32).min(src_w - 1);
                                let sy = (dyf.max(0.0) as u32).min(src_h - 1);
                                let src = img.pixel(sx, sy);
                                let mdxf = if flip_h {
                                    f64::from(src_w) - 1.0 - dxf
                                } else {
                                    dxf
                                };
                                let mdyf = if flip_v {
                                    f64::from(src_h) - 1.0 - dyf
                                } else {
                                    dyf
                                };
                                let mpx = sample(
                                    mask_img,
                                    mdxf.max(0.0) as u32,
                                    mdyf.max(0.0) as u32,
                                    src_w,
                                    src_h,
                                    filter,
                                );
                                let mr = if reverse {
                                    255 - mpx[0] as usize
                                } else {
                                    mpx[0] as usize
                                };
                                let mask_value = (mr as f64 + 1.0) / 256.0;
                                let cov = (fade - 0.5 * mask_value)
                                    .mul_add(fade2, 0.0)
                                    .clamp(0.0, 1.0);
                                let ea = mul255(alpha, (cov * 255.0 + 0.5) as u8);
                                let sa = mul255(src[3], ea);
                                if sa == 0 {
                                    continue;
                                }
                                let di = ((py * dst_w + px) * 4) as usize;
                                let dst_px = [
                                    expected.rgba[di],
                                    expected.rgba[di + 1],
                                    expected.rgba[di + 2],
                                    expected.rgba[di + 3],
                                ];
                                let out = blend_pixel_shader(
                                    dst_px,
                                    src,
                                    alpha,
                                    sa,
                                    BlendMode::Normal,
                                );
                                expected.rgba[di..di + 4].copy_from_slice(&out);
                            }
                        }
                        assert_eq!(
                            fast.rgba, expected.rgba,
                            "scaled mask transition mismatch filter={filter:?} flip=({flip_h},{flip_v}) rev={reverse}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn alpha_meta_clipping_and_opaque_fast_path_match_unclipped() {
        // Test empty, sparse (with dirty RGB in alpha=0 pixels!), and fully opaque textures
        // across direct 1:1, scaled, subpixel, flipped, and multiple blend modes.
        let (sw, sh) = (17u32, 13u32);
        let empty = vec![0u8; (sw * sh * 4) as usize];
        let mut sparse = vec![0u8; (sw * sh * 4) as usize];
        // Dirty RGB with alpha=0 outside the active rect must still match unclipped draws.
        for y in 0..sh as usize {
            for x in 0..sw as usize {
                let i = (y * sw as usize + x) * 4;
                sparse[i] = ((x * 19 + y * 7) & 255) as u8;
                sparse[i + 1] = ((x * 11 + y * 23) & 255) as u8;
                sparse[i + 2] = 99;
                sparse[i + 3] = 0;
            }
        }
        for y in 4..9usize {
            for x in 5..12usize {
                let i = (y * sw as usize + x) * 4;
                sparse[i + 3] = if (x + y) % 3 == 0 { 255 } else { 140 };
            }
        }
        let mut opaque = vec![0u8; (sw * sh * 4) as usize];
        for (idx, px) in opaque.chunks_exact_mut(4).enumerate() {
            px[0] = ((idx * 17) & 255) as u8;
            px[1] = ((idx * 31) & 255) as u8;
            px[2] = ((idx * 47) & 255) as u8;
            px[3] = 255;
        }
        let meta_empty = AlphaMeta::from_rgba(sw, sh, &empty);
        assert_eq!(meta_empty, AlphaMeta::EMPTY);
        let meta_sparse = AlphaMeta::from_rgba(sw, sh, &sparse);
        assert_eq!(meta_sparse.bounds, Some([5, 4, 12, 9]));
        assert!(!meta_sparse.all_opaque);
        let meta_opaque = AlphaMeta::from_rgba(sw, sh, &opaque);
        assert_eq!(meta_opaque, AlphaMeta::full_opaque(sw, sh));

        let (dw, dh) = (32u32, 24u32);
        let mut base = vec![0u8; (dw * dh * 4) as usize];
        for (i, px) in base.chunks_exact_mut(4).enumerate() {
            px[0] = ((i * 13 + 7) & 255) as u8;
            px[1] = ((i * 29 + 3) & 255) as u8;
            px[2] = ((i * 41 + 11) & 255) as u8;
            px[3] = 200;
        }
        let cases: &[(&[u8], AlphaMeta)] = &[
            (&empty, meta_empty),
            (&sparse, meta_sparse),
            (&opaque, meta_opaque),
        ];
        let rects: &[(f64, f64, f64, f64)] = &[
            (3.0, 2.0, f64::from(sw), f64::from(sh)),
            (-4.0, -3.0, f64::from(sw), f64::from(sh)),
            (2.25, 1.75, 21.5, 17.25),
            (22.0, 18.0, -19.0, -15.0),
            (4.0, 3.0, 11.0, 9.0),
        ];
        for &(rgba, meta) in cases {
            for &(x, y, rw, rh) in rects {
                for blend in [
                    BlendMode::Normal,
                    BlendMode::Add,
                    BlendMode::Subtract,
                    BlendMode::Screen,
                    BlendMode::Lighten,
                    BlendMode::Multiply,
                ] {
                    for filter in [FilterMode::Point, FilterMode::Linear] {
                        for alpha in [0u8, 128, 255] {
                            let mut fast = Surface {
                                width: dw,
                                height: dh,
                                rgba: base.clone(),
                            };
                            let mut plain = Surface {
                                width: dw,
                                height: dh,
                                rgba: base.clone(),
                            };
                            draw_image(
                                &mut fast,
                                ImageRef {
                                    width: sw,
                                    height: sh,
                                    rgba,
                                    meta: Some(meta),
                                },
                                x,
                                y,
                                rw,
                                rh,
                                alpha,
                                blend,
                                filter,
                                None,
                            );
                            draw_image(
                                &mut plain,
                                ImageRef {
                                    width: sw,
                                    height: sh,
                                    rgba,
                                    meta: None,
                                },
                                x,
                                y,
                                rw,
                                rh,
                                alpha,
                                blend,
                                filter,
                                None,
                            );
                            assert_eq!(
                                fast.rgba, plain.rgba,
                                "AlphaMeta mismatch rect=({x},{y},{rw},{rh}) blend={blend:?} filter={filter:?} alpha={alpha}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn deferred_size_matches_materialized_scale_and_draw_bit_exact() {
        let (sw, sh) = (19u32, 15u32);
        let mut src_rgba = vec![0u8; (sw * sh * 4) as usize];
        // Leave transparent borders on top/bottom/left/right to exercise nonzero bounds & edges.
        for y in 2..13usize {
            for x in 3..16usize {
                let i = (y * sw as usize + x) * 4;
                src_rgba[i] = ((x * 23 + y * 13) & 255) as u8;
                src_rgba[i + 1] = ((x * 17 + y * 29) & 255) as u8;
                src_rgba[i + 2] = ((x * 37 + y * 7) & 255) as u8;
                src_rgba[i + 3] = if (x + y) % 4 == 0 {
                    255
                } else if (x + y) % 4 == 1 {
                    180
                } else if (x + y) % 4 == 2 {
                    75
                } else {
                    0
                };
            }
        }
        let src_tex = Rc::new(Texture {
            width: sw,
            height: sh,
            rgba: src_rgba,
        });
        let (dst_w, dst_h) = (28u32, 22u32);
        let mut base = vec![0u8; (dst_w * dst_h * 4) as usize];
        for (idx, px) in base.chunks_exact_mut(4).enumerate() {
            px[0] = ((idx * 11 + 5) & 255) as u8;
            px[1] = ((idx * 19 + 17) & 255) as u8;
            px[2] = ((idx * 29 + 3) & 255) as u8;
            px[3] = 210;
        }
        let regions: &[Option<(i64, i64, i64, i64)>] = &[
            None,
            Some((2, 1, 14, 11)),     // in-bounds crop
            Some((-3, -2, 11, 10)),   // negative out-of-bounds top-left
            Some((5, 4, 22, 18)),     // out-of-bounds bottom-right
            Some((-2, -2, 21, 17)),   // out-of-bounds on all 4 sides
            Some((0, 0, 1, 1)),       // completely empty transparent source region
        ];
        let sizes: &[(u32, u32)] = &[
            (13, 11), // matches 1:1 crop for (2,1,14,11)
            (15, 13), // matches 1:1 crop for (-3,-2,11,10)
            (24, 18), // upscale / general scale
            (9, 7),   // downscale
        ];
        let positions: &[(i64, i64)] = &[(0, 0), (5, 4), (-6, -5), (16, 12)];

        for &region in regions {
            for &(dw, dh) in sizes {
                for &bilinear in &[false, true] {
                    let materialized = yu_render_core::scale_region_rgba(
                        src_tex.width,
                        src_tex.height,
                        &src_tex.rgba,
                        dw,
                        dh,
                        region,
                        bilinear,
                    );
                    let deferred = DeferredSize {
                        source: DeferredSizeSource::Texture(src_tex.clone()),
                        dw,
                        dh,
                        region,
                        bilinear,
                    };
                    for &(x, y) in positions {
                        for blend in [
                            BlendMode::Normal,
                            BlendMode::Add,
                            BlendMode::Subtract,
                            BlendMode::Screen,
                        ] {
                            for alpha in [0u8, 128, 255] {
                                let mut got = Surface {
                                    width: dst_w,
                                    height: dst_h,
                                    rgba: base.clone(),
                                };
                                let mut expected = Surface {
                                    width: dst_w,
                                    height: dst_h,
                                    rgba: base.clone(),
                                };
                                if alpha != 0 {
                                    draw_deferred_size(&mut got, &deferred, x, y, alpha, blend);
                                }
                                draw_image(
                                    &mut expected,
                                    ImageRef::from_texture(&materialized),
                                    x as f64,
                                    y as f64,
                                    f64::from(dw),
                                    f64::from(dh),
                                    alpha,
                                    blend,
                                    FilterMode::Point,
                                    None,
                                );
                                assert_eq!(
                                    got.rgba, expected.rgba,
                                    "DeferredSize mismatch region={region:?} dst=({dw}x{dh}) pos=({x},{y}) bilinear={bilinear} blend={blend:?} alpha={alpha}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn make_test_png(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                rgba[off..off + 4].copy_from_slice(&f(x, y));
            }
        }
        let mut out = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut out);
        image::ImageEncoder::write_image(encoder, &rgba, w, h, image::ExtendedColorType::Rgba8)
            .expect("encode png");
        out
    }

    fn make_test_layer(
        id: &[u8],
        tex: TextureRef,
        visible: bool,
        w: u32,
        h: u32,
        x: f64,
        y: f64,
    ) -> Arc<Layer> {
        let params = yu_gfx::ParamTable::new(
            yu_rt::tables::YscmTable::from_format(yu_format::yscm::CommandTable {
                version: 495,
                commands: Vec::new(),
                messages: Vec::new(),
                key_table: Box::new([0u8; 256]),
            })
            .expect("empty yscm"),
        );
        let gfx = yu_gfx::GfxState::new(
            params,
            yu_gfx::GfxConfig::new(yu_gfx::Viewport::new(16, 16)),
        );
        let base_frame = gfx.frame();
        let mut layer = (*base_frame.layers[0]).clone();
        layer.id = LayerId::new(id);
        layer.kind = yu_gfx::LayerKind::Image {
            size: Some(yu_gfx::SizeU32 {
                width: w,
                height: h,
            }),
        };
        layer.texture = tex;
        layer.visible = visible;
        layer.alpha = 256;
        layer.transform.x = x;
        layer.transform.y = y;
        Arc::new(layer)
    }

    fn make_test_image_op(
        seq: u64,
        source: &[u8],
        target: Option<&[u8]>,
        action: ImageAction,
    ) -> ImageOp {
        ImageOp {
            seq,
            source: LayerId::new(source),
            source2: None,
            source3: None,
            target: target.map(LayerId::new),
            source_texture: None,
            target_base: None,
            action,
            set: None,
            set2: None,
            set_str: None,
            x: None,
            y: None,
            x2: None,
            y2: None,
            region_from_fixed: false,
            sx: None,
            sy: None,
            alpha_aware: false,
            source_alpha: 256,
            target_alpha: 256,
            resize_base: None,
            status: OpStatus::Executable,
        }
    }

    fn make_empty_frame(frame_no: u64, vw: u32, vh: u32) -> CompositorFrame {
        CompositorFrame {
            frame: frame_no,
            viewport: yu_gfx::Viewport::new(vw, vh),
            dx_mode: 0,
            clear: Clear::default_black(),
            color_space: yu_gfx::ColorSpace::GammaEncodedSrgb8,
            filter: yu_gfx::TextureFilter::unknown(),
            image_probe_order: vec![yu_gfx::ImageFormat::Png],
            windows: Vec::new(),
            layers: Vec::new(),
            active_layers: None,
            passes: Vec::new(),
            image_prefixes: BTreeMap::new(),
            text: Vec::new(),
            text_layout: None,
            text_draws: Arc::from([]),
            text_revisions: BTreeMap::new(),
            diagnostics: Vec::new(),
            screen_snapshots: BTreeMap::new(),
        }
    }

    #[test]
    fn deferred_size_excludes_transition_source2_source3_and_nested_copied_groups() {
        let id_src = LayerId::new(b"src");
        let id_b = LayerId::new(b"scaled_to");
        let id_m = LayerId::new(b"scaled_mask");
        let id_out = LayerId::new(b"out");
        let id_nested = LayerId::new(b"nested_scaled");
        let id_outer_grp = LayerId::new(b"grp_outer");
        let id_inner_grp = LayerId::new(b"grp_inner");
        let id_copy_dst = LayerId::new(b"copy_dst");

        let mut size_b = make_test_image_op(1, b"src", Some(b"scaled_to"), ImageAction::SizeNearest);
        size_b.x = Some(0.0);
        size_b.y = Some(0.0);
        size_b.x2 = Some(3.0);
        size_b.y2 = Some(3.0);
        size_b.sx = Some(8.0);
        size_b.sy = Some(8.0);

        let mut size_m = make_test_image_op(2, b"src", Some(b"scaled_mask"), ImageAction::SizeNearest);
        size_m.x = Some(0.0);
        size_m.y = Some(0.0);
        size_m.x2 = Some(3.0);
        size_m.y2 = Some(3.0);
        size_m.sx = Some(8.0);
        size_m.sy = Some(8.0);

        let mut trans2 = make_test_image_op(
            3,
            b"src",
            Some(b"out"),
            ImageAction::Other("transition2"),
        );
        trans2.source2 = Some(id_b.clone());
        trans2.source3 = Some(id_m.clone());
        trans2.set = Some(yu_gfx::EngineValue::Int(256));

        let mut size_nested =
            make_test_image_op(4, b"src", Some(b"nested_scaled"), ImageAction::SizeNearest);
        size_nested.x = Some(0.0);
        size_nested.y = Some(0.0);
        size_nested.x2 = Some(3.0);
        size_nested.y2 = Some(3.0);
        size_nested.sx = Some(8.0);
        size_nested.sy = Some(8.0);

        let mut frame = make_empty_frame(1, 8, 8);
        let l_src = make_test_layer(b"src", TextureRef::Asset(b"a".to_vec()), false, 4, 4, 0.0, 0.0);
        let l_b = make_test_layer(
            b"scaled_to",
            TextureRef::SolidBlack1x1,
            false,
            8,
            8,
            0.0,
            0.0,
        );
        let l_m = make_test_layer(
            b"scaled_mask",
            TextureRef::SolidBlack1x1,
            false,
            8,
            8,
            0.0,
            0.0,
        );
        let l_out = make_test_layer(b"out", TextureRef::SolidBlack1x1, true, 8, 8, 0.0, 0.0);
        let l_nested =
            make_test_layer(b"nested_scaled", TextureRef::SolidBlack1x1, true, 8, 8, 0.0, 0.0);
        let l_inner_grp = make_test_layer(
            b"grp_inner",
            TextureRef::Offscreen(id_inner_grp.clone()),
            true,
            8,
            8,
            0.0,
            0.0,
        );
        frame.layers = vec![
            l_src,
            l_b,
            l_m,
            l_out.clone(),
            l_nested.clone(),
            l_inner_grp.clone(),
        ];
        frame.passes = vec![
            yu_gfx::Pass {
                target: PassTarget::Texture(id_b.clone()),
                clear: None,
                ops: vec![Op::Image(size_b)],
            },
            yu_gfx::Pass {
                target: PassTarget::Texture(id_m.clone()),
                clear: None,
                ops: vec![Op::Image(size_m)],
            },
            yu_gfx::Pass {
                target: PassTarget::Texture(id_out.clone()),
                clear: None,
                ops: vec![Op::Image(trans2)],
            },
            yu_gfx::Pass {
                target: PassTarget::Texture(id_nested.clone()),
                clear: None,
                ops: vec![Op::Image(size_nested)],
            },
            yu_gfx::Pass {
                target: PassTarget::Texture(id_copy_dst.clone()),
                clear: None,
                ops: vec![Op::Copy(CopyOp {
                    seq: 5,
                    id: CopyId(1),
                    kind: yu_gfx::CopyKind::Copy2,
                    source: CopySource::Group(id_outer_grp.clone()),
                    source_texture: None,
                    dest_texture_before: None,
                    blank_if_source_missing: false,
                    texts: Vec::new(),
                    dest: id_copy_dst.clone(),
                    region: yu_gfx::CopyRegion::Full,
                    timing: yu_gfx::CopyTiming::CommandCurrent,
                    status: OpStatus::Executable,
                })],
            },
            yu_gfx::Pass {
                target: PassTarget::Offscreen(id_inner_grp.clone()),
                clear: None,
                ops: vec![Op::Layer(l_nested)],
            },
            yu_gfx::Pass {
                target: PassTarget::Offscreen(id_outer_grp),
                clear: None,
                ops: vec![Op::Group(yu_gfx::GroupDraw {
                    layer: l_inner_grp,
                    offscreen: id_inner_grp,
                })],
            },
            yu_gfx::Pass {
                target: PassTarget::Screen,
                clear: None,
                ops: vec![Op::Layer(l_out)],
            },
        ];

        let deferrable = collect_deferrable_size_targets(&frame, &BTreeSet::new());
        assert!(!deferrable.contains(&id_b), "transition source2 must not be deferred");
        assert!(!deferrable.contains(&id_m), "transition2 source3 must not be deferred");
        assert!(
            !deferrable.contains(&id_nested),
            "layer in nested copied group must not be deferred"
        );
        assert!(!deferrable.contains(&id_src));

        // End-to-end render check: source2 scaled green must reach `out` via transition2 at set=256.
        let mut mem = yu_vfs::MemSource::new(yu_vfs::Codec::Cp932);
        mem.insert(
            b"a.png",
            make_test_png(4, 4, |_, _| [20, 220, 40, 255]),
        )
        .expect("insert a.png");
        let store = TextureStore::new(
            Box::new(mem),
            yu_vfs::Codec::Cp932,
            vec![yu_gfx::ImageFormat::Png],
        );
        let mut renderer = SoftRenderer::new(store);
        let out = renderer.render_frame(&frame);
        assert_eq!(&out.surface.rgba[0..4], &[20, 220, 40, 255]);
    }

    #[test]
    fn deferred_size_promotes_to_image_cache_on_second_frame_and_clears_on_reset() {
        let mut mem = yu_vfs::MemSource::new(yu_vfs::Codec::Cp932);
        mem.insert(
            b"cg.png",
            make_test_png(8, 8, |x, y| {
                [(x * 31) as u8, (y * 29) as u8, ((x + y) * 15) as u8, 255]
            }),
        )
        .expect("insert cg.png");
        let store = TextureStore::new(
            Box::new(mem),
            yu_vfs::Codec::Cp932,
            vec![yu_gfx::ImageFormat::Png],
        );
        let mut renderer = SoftRenderer::new(store);

        let build_frame = |frame_no: u64, marker_x: f64| {
            let mut size = make_test_image_op(1, b"src", Some(b"dst"), ImageAction::SizeBilinear);
            size.x = Some(1.0);
            size.y = Some(1.0);
            size.x2 = Some(6.0);
            size.y2 = Some(6.0);
            size.sx = Some(10.0);
            size.sy = Some(10.0);
            let l_src =
                make_test_layer(b"src", TextureRef::Asset(b"cg".to_vec()), false, 8, 8, 0.0, 0.0);
            let l_dst =
                make_test_layer(b"dst", TextureRef::SolidBlack1x1, true, 10, 10, 2.0, 2.0);
            // Tiny separate marker layer shifted each frame so `frame_render_eq` does not skip render.
            let mut l_mark =
                make_test_layer(b"mark", TextureRef::SolidBlack1x1, true, 1, 1, marker_x, 0.0);
            Arc::make_mut(&mut l_mark).fill = Some([255, 0, 0, 255]);
            let mut f = make_empty_frame(frame_no, 16, 16);
            f.layers = vec![l_src, l_dst.clone(), l_mark.clone()];
            f.passes = vec![
                yu_gfx::Pass {
                    target: PassTarget::Texture(LayerId::new(b"dst")),
                    clear: None,
                    ops: vec![Op::Image(size)],
                },
                yu_gfx::Pass {
                    target: PassTarget::Screen,
                    clear: None,
                    ops: vec![Op::Layer(l_dst), Op::Layer(l_mark)],
                },
            ];
            f
        };

        // Frame 1: first sight -> deferred, zero ImageCache entries, signature recorded.
        let out1 = renderer.render_frame(&build_frame(1, 0.0));
        assert!(renderer.image_cache.direct.is_empty());
        assert_eq!(renderer.prev_deferred_sigs.len(), 1);

        // Frame 2: same Size signature seen again -> promoted into ImageCache, bit-exact dst region.
        let out2 = renderer.render_frame(&build_frame(2, 1.0));
        assert_eq!(renderer.image_cache.direct.len(), 1);
        assert!(renderer.prev_deferred_sigs.is_empty());

        // Frame 3: hits ImageCache directly, bit-exact dst region.
        let out3 = renderer.render_frame(&build_frame(3, 2.0));
        assert_eq!(renderer.image_cache.direct.len(), 1);

        // Compare rows y=2..12 (entire scaled dst area, disjoint from marker at y=0).
        let row_range = (2 * 16 * 4)..(12 * 16 * 4);
        assert_eq!(
            &out1.surface.rgba[row_range.clone()],
            &out2.surface.rgba[row_range.clone()]
        );
        assert_eq!(
            &out2.surface.rgba[row_range.clone()],
            &out3.surface.rgba[row_range]
        );

        // Reset clears prev_deferred_sigs as well as image_cache.
        let _ = renderer.render_frame(&build_frame(4, 3.0));
        renderer.prev_deferred_sigs.insert(12345);
        renderer.reset();
        assert!(renderer.prev_deferred_sigs.is_empty());
        assert!(renderer.image_cache.direct.is_empty());
    }
}
