//! `CGACT` 图像加工的确定性像素实现。
//!
//! 语义证据(`docs/fidelity-ledger-j.md` EVID-J-02..05,
//! `docs/title-motion-ledger.md` EVID-T-13):
//! - `FUN_0042f809`(0x42f809) 行 334-342 把动作 0x18/0x19/0x1a 分派到
//!   `FUN_0043185c`(0x43185c);
//! - `FUN_0043185c` 行 47-59:模式 1 `*pixel = (SET & 0xFFFFFF) - 0x1000000`
//!   (即 `0xFF000000 | (SET & 0xFFFFFF)`,alpha 强制 255);
//! - 行 60-83:模式 2 只写像素第 4 字节(`SET & 0xFF`);模式 3 写整个 32 位值;
//! - 区域循环 `x=in_stack_00000010..=in_stack_00000018`、
//!   `y=in_stack_00000014..=in_stack_0000001c`,含端点。
//! - `REVERSE`/`HORIZONTAL` 的像素结果由官方微场景 `j2-micro-rev` 定标:
//!   REVERSE = RGB 逐通道取反(alpha 不变),HORIZONTAL = 水平镜像。
//!
//! 引擎像素 DWORD 是 `0xAARRGGBB`(内存序 B,G,R,A);本模块的 [`Texture`]
//! 是 RGBA8 行优先,因此在边界处做一次通道重排,不做任何混合/近似。

use yu_gfx::ImageAction;

use crate::texture::Texture;

/// 在纹理上执行一次 RECTPAINT 族填充。
///
/// - `set` 是脚本 `SET` 原值;模式 1/3 按 32 位截断,模式 2 只取低 8 位。
/// - `region` 为 `(x, y, x2, y2)`,含端点、纹理像素坐标;`None` = 整张纹理。
///   越界部分裁剪;`x2 < x` 或 `y2 < y` 时不写像素(引擎的循环同样不执行)。
pub fn apply_rect_paint(
    texture: &mut Texture,
    action: ImageAction,
    set: i64,
    region: Option<(i64, i64, i64, i64)>,
) -> Result<(), &'static str> {
    let mode = match action {
        ImageAction::RectPaint => 1,
        ImageAction::RectPaint2 => 2,
        ImageAction::RectPaint3 => 3,
        _ => return Err("gfx.imageop.not_rectpaint"),
    };
    if texture.width == 0 || texture.height == 0 {
        return Ok(());
    }
    let (x0, y0, x1, y1) = match region {
        Some((x, y, x2, y2)) => (x, y, x2, y2),
        None => (
            0,
            0,
            i64::from(texture.width) - 1,
            i64::from(texture.height) - 1,
        ),
    };
    if x1 < x0 || y1 < y0 {
        return Ok(());
    }
    let x0 = x0.max(0) as u32;
    let y0 = y0.max(0) as u32;
    let x1 = x1.min(i64::from(texture.width) - 1);
    let y1 = y1.min(i64::from(texture.height) - 1);
    if x1 < i64::from(x0) || y1 < i64::from(y0) {
        return Ok(());
    }
    let x1 = x1 as u32;
    let y1 = y1 as u32;
    let set = set as u32;
    let stride = texture.width as usize * 4;
    let row_x0 = x0 as usize * 4;
    let row_x1 = (x1 as usize + 1) * 4;

    match mode {
        1 => {
            // (SET & 0xFFFFFF) | 0xFF000000 -> RGBA
            let px = [
                ((set >> 16) & 0xFF) as u8,
                ((set >> 8) & 0xFF) as u8,
                (set & 0xFF) as u8,
                0xFF,
            ];
            if x0 == 0 && x1 + 1 == texture.width {
                let start = y0 as usize * stride;
                let end = (y1 as usize + 1) * stride;
                yu_render_core::fill_rgba_pattern(&mut texture.rgba[start..end], px);
            } else {
                for y in y0..=y1 {
                    let row = y as usize * stride;
                    yu_render_core::fill_rgba_pattern(
                        &mut texture.rgba[row + row_x0..row + row_x1],
                        px,
                    );
                }
            }
        }
        2 => {
            // 只写 alpha;RGB 保持。
            let a = (set & 0xFF) as u8;
            for y in y0..=y1 {
                let row = y as usize * stride;
                for px in texture.rgba[row + row_x0..row + row_x1].chunks_exact_mut(4) {
                    px[3] = a;
                }
            }
        }
        _ => {
            // 整个 0xAARRGGBB -> RGBA
            let px = [
                ((set >> 16) & 0xFF) as u8,
                ((set >> 8) & 0xFF) as u8,
                (set & 0xFF) as u8,
                ((set >> 24) & 0xFF) as u8,
            ];
            if x0 == 0 && x1 + 1 == texture.width {
                let start = y0 as usize * stride;
                let end = (y1 as usize + 1) * stride;
                yu_render_core::fill_rgba_pattern(&mut texture.rgba[start..end], px);
            } else {
                for y in y0..=y1 {
                    let row = y as usize * stride;
                    yu_render_core::fill_rgba_pattern(
                        &mut texture.rgba[row + row_x0..row + row_x1],
                        px,
                    );
                }
            }
        }
    }
    Ok(())
}

/// `REVERSE=1`:RGB 逐通道取反(`255-x`),alpha 不变。
///
/// 证据:`j2-micro-rev`(官方)左半 `(32,64,96)` → `(223,191,159)`,
/// 右半 `(192,32,32)` → `(63,223,223)`;alpha 两例都保持 255。
pub fn apply_reverse(texture: &mut Texture) {
    for px in texture.rgba.chunks_exact_mut(4) {
        px[0] = 255 - px[0];
        px[1] = 255 - px[1];
        px[2] = 255 - px[2];
    }
}

/// `HORIZONTAL=1`:水平镜像(左右翻转),alpha 不变。
///
/// 证据:`j2-micro-rev` 的 D 层左右两半互换。
pub fn apply_horizontal(texture: &mut Texture) {
    let w = texture.width as usize;
    if w < 2 {
        return;
    }
    let stride = w * 4;
    for row in texture.rgba.chunks_exact_mut(stride) {
        for x in 0..(w / 2) {
            let a = x * 4;
            let b = (w - 1 - x) * 4;
            for c in 0..4 {
                row.swap(a + c, b + c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(w: u32, h: u32, px: [u8; 4]) -> Texture {
        Texture {
            width: w,
            height: h,
            rgba: px
                .iter()
                .copied()
                .cycle()
                .take((w * h * 4) as usize)
                .collect(),
        }
    }

    #[test]
    fn rectpaint_sets_rgb_and_forces_opaque_alpha() {
        let mut t = tex(1, 1, [10, 20, 30, 0]);
        apply_rect_paint(&mut t, ImageAction::RectPaint, 0x00112233, None).unwrap();
        // 0xAARRGGBB = 0x00112233 -> R=0x11, G=0x22, B=0x33;alpha 强制 0xFF。
        assert_eq!(t.pixel(0, 0), Some([0x11, 0x22, 0x33, 0xFF]));
    }

    #[test]
    fn rectpaint2_changes_only_alpha() {
        let mut t = tex(1, 1, [10, 20, 30, 255]);
        apply_rect_paint(&mut t, ImageAction::RectPaint2, 0x80, None).unwrap();
        assert_eq!(t.pixel(0, 0), Some([10, 20, 30, 0x80]));
    }

    #[test]
    fn rectpaint3_writes_argb() {
        let mut t = tex(1, 1, [0, 0, 0, 0]);
        apply_rect_paint(&mut t, ImageAction::RectPaint3, 0x8040C020, None).unwrap();
        assert_eq!(t.pixel(0, 0), Some([0x40, 0xC0, 0x20, 0x80]));
    }

    #[test]
    fn rectpaint_region_is_inclusive_and_clipped() {
        let mut t = tex(4, 4, [0, 0, 0, 255]);
        apply_rect_paint(
            &mut t,
            ImageAction::RectPaint3,
            0xFF00FF00,
            Some((1, 1, 2, 2)),
        )
        .unwrap();
        assert_eq!(t.pixel(0, 0), Some([0, 0, 0, 255]));
        assert_eq!(t.pixel(1, 1), Some([0, 255, 0, 255]));
        assert_eq!(t.pixel(2, 2), Some([0, 255, 0, 255]));
        assert_eq!(t.pixel(3, 3), Some([0, 0, 0, 255]));

        let mut t = tex(2, 2, [0, 0, 0, 255]);
        apply_rect_paint(
            &mut t,
            ImageAction::RectPaint3,
            0xFFFF0000,
            Some((-5, -5, 99, 99)),
        )
        .unwrap();
        assert_eq!(t.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(t.pixel(1, 1), Some([255, 0, 0, 255]));
    }
}

/// `CGACT[SIZE/SIZE2]`:`src` 的矩形区域缩放到 `dst_w × dst_h`。
///
/// - 区域 `(x, y, x2, y2)` 含端点、源纹理坐标;`None` = 整张纹理;
///   越界部分按透明处理(引擎 `es.CGACT_SIZE` 的「範囲外」语义)。
/// - `SIZE`(nearest)= 目标像素映射 `src = x0 + dx*sw/dw`(整数除法);
///   `SIZE2`(bilinear)= 标准 2×2 双线性,边缘夹取。

#[cfg(test)]
mod scale_tests {
    use yu_render_core::scale_region;
    use crate::texture::Texture;

    #[test]
    fn nearest_maps_with_integer_division() {
        let src = Texture {
            width: 2,
            height: 2,
            rgba: vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255],
        };
        let out = scale_region(&src, 4, 4, None, false);
        assert_eq!(out.width, 4);
        // 目标 (0,0)/(1,0) -> 源 (0,0);(2,0)/(3,0) -> 源 (1,0)。
        assert_eq!(&out.rgba[0..4], &[1, 2, 3, 255]);
        assert_eq!(&out.rgba[8..12], &[4, 5, 6, 255]);
        // 目标 (0,2) -> 源 (0,1)。
        assert_eq!(&out.rgba[32..36], &[7, 8, 9, 255]);
    }

    #[test]
    fn region_is_inclusive() {
        let src = Texture {
            width: 4,
            height: 1,
            rgba: vec![1, 0, 0, 255, 2, 0, 0, 255, 3, 0, 0, 255, 4, 0, 0, 255],
        };
        let out = scale_region(&src, 3, 1, Some((1, 0, 2, 0)), false);
        assert_eq!(&out.rgba[0..4], &[2, 0, 0, 255]);
        assert_eq!(&out.rgba[8..12], &[3, 0, 0, 255]);
    }
}

/// `CGACT[RESIZE=1 X=… Y=… X2=… Y2=…]`:改层尺寸,**像素不重采样**。
///
/// 手册 `cg/cgact.html` 例 21:
/// 「レイヤをリサイズする。(画像はそのままの大きさでレイヤサイズだけ変更する)
///  ※画像を大きくしたい場合は正の値、小さくしたい場合は負の値」
///
/// 几何来自官方执行体 `FUN_0043c971`(`0x43c971`,CGACT RESIZE 执行器):
/// ```text
/// 0x43c9b7  LEA EDX,[EDX+ESI-1]   ; EDX = Ytop + srcW - 1
/// 0x43c9ce  SUB EDX,EDI           ; EDI = -X  ⇒ EDX = srcW + X + X2 - 1
/// 0x43c9d0  LEA EDI,[EDX+1]       ; newW = srcW + X + X2
/// 0x43c9c6  LEA ESI,[ESI+EAX-1]   ; newH = srcH + Y + Y2
/// ```
/// 因此四个参数是**四边相对扩缩量**,不是源区域。
/// 扩出的部分透明(`memset(0)`),缩掉的部分裁掉;原图贴到 `(X, Y)`。
pub fn apply_resize(
    texture: &mut Texture,
    x: i64,
    y: i64,
    x2: i64,
    y2: i64,
) -> Result<(), &'static str> {
    let new_w = i64::from(texture.width) + x + x2;
    let new_h = i64::from(texture.height) + y + y2;
    // 官方 `0x43c9da..0x43c9e4`:newW<=0 || newH<=0 ⇒ 报错并返回 -1。
    if new_w < 1 || new_h < 1 {
        return Err("gfx.imageop.resize.invalid");
    }
    let (new_w, new_h) = (new_w as u32, new_h as u32);
    if new_w > 0x2000 {
        // 官方 `0x43c9f1 CMP EDI,0x2000; JG` ⇒ 宽度上限 8192。
        return Err("gfx.imageop.resize.too_large");
    }
    let mut out = vec![0u8; (new_w as usize) * (new_h as usize) * 4];
    // 原图左上角落到 (x, y);负值时按引擎的裁剪语义只拷可见部分(按行批量拷贝)。
    let src_w = i64::from(texture.width);
    let src_h = i64::from(texture.height);
    let new_w_i = i64::from(new_w);
    let new_h_i = i64::from(new_h);
    let sy_start = (-y).max(0).min(src_h);
    let sy_end = (new_h_i - y).max(0).min(src_h);
    let sx_start = (-x).max(0).min(src_w);
    let sx_end = (new_w_i - x).max(0).min(src_w);
    if sx_end > sx_start && sy_end > sy_start {
        let copy_bytes = (sx_end - sx_start) as usize * 4;
        let src_stride = texture.width as usize * 4;
        let dst_stride = new_w as usize * 4;
        let src_x_off = sx_start as usize * 4;
        let dst_x_off = (sx_start + x) as usize * 4;
        for sy in sy_start..sy_end {
            let dy = (sy + y) as usize;
            let si = sy as usize * src_stride + src_x_off;
            let di = dy * dst_stride + dst_x_off;
            out[di..di + copy_bytes].copy_from_slice(&texture.rgba[si..si + copy_bytes]);
        }
    }
    texture.width = new_w;
    texture.height = new_h;
    texture.rgba = out;
    Ok(())
}

/// `CGACT[TRIM=1 SET=mask]`:裁掉完全透明的边缘。
///
/// 手册 `cg/cgact.html` 例 22:`8=上, 4=下, 2=左, 1=右`,可相加
/// (`SET=15` = 四边全裁)。只裁「完全透明」的行/列(alpha 全 0)。
pub fn apply_trim(texture: &mut Texture, mask: i64) {
    let (w, h) = (texture.width, texture.height);
    if w == 0 || h == 0 {
        return;
    }
    let row_clear = |tex: &Texture, y: u32| -> bool {
        let row = (y as usize) * (tex.width as usize) * 4;
        (0..tex.width as usize).all(|x| tex.rgba[row + x * 4 + 3] == 0)
    };
    let col_clear = |tex: &Texture, x: u32| -> bool {
        (0..tex.height as usize).all(|y| tex.rgba[(y * (tex.width as usize) + x as usize) * 4 + 3] == 0)
    };
    let mut top = 0u32;
    let mut bottom = 0u32;
    let mut left = 0u32;
    let mut right = 0u32;
    if mask & 8 != 0 {
        while top < h && row_clear(texture, top) {
            top += 1;
        }
    }
    if mask & 4 != 0 {
        while bottom < h - top && row_clear(texture, h - 1 - bottom) {
            bottom += 1;
        }
    }
    if mask & 2 != 0 {
        while left < w && col_clear(texture, left) {
            left += 1;
        }
    }
    if mask & 1 != 0 {
        while right < w - left && col_clear(texture, w - 1 - right) {
            right += 1;
        }
    }
    let new_w = w.saturating_sub(left + right);
    let new_h = h.saturating_sub(top + bottom);
    if new_w == 0 || new_h == 0 {
        // 全透明:官方未取证「裁到 0」的行为,保守保持原样(不猜)。
        return;
    }
    let mut out = vec![0u8; (new_w as usize) * (new_h as usize) * 4];
    for y in 0..new_h as usize {
        for x in 0..new_w as usize {
            let si = ((y + top as usize) * (w as usize) + (x + left as usize)) * 4;
            let di = (y * (new_w as usize) + x) * 4;
            out[di..di + 4].copy_from_slice(&texture.rgba[si..si + 4]);
        }
    }
    texture.width = new_w;
    texture.height = new_h;
    texture.rgba = out;
}

/// `CGACT[MEIDO=1 SET=0xRRGGBB]`:逐通道明度缩放。
///
/// 手册 `cg/cgact.html` 例 7:「レイヤ「BG」の明度を赤２００％緑２００％青０％に
/// 設定する。`CGACT[ID=BG MEIDO=1 SET=0xffff00]`」
/// ⇒ 每个字节是该通道的**增益**,`0x80` = 100%(200% 写作 `0xFF`,0% 写作 `0x00`),
/// 与语料默认值 `@L.MD=0x808080`(等价于不变)一致。
/// `out = min(255, in * gain / 0x80)`。
pub fn apply_meido(texture: &mut Texture, set: i64) {
    let set = set as u32;
    let gain = [
        ((set >> 16) & 0xFF) as u32,
        ((set >> 8) & 0xFF) as u32,
        (set & 0xFF) as u32,
    ];
    for px in texture.rgba.chunks_exact_mut(4) {
        for c in 0..3 {
            let v = (u32::from(px[c]) * gain[c]) / 0x80;
            px[c] = v.min(255) as u8;
        }
    }
}

/// `CGACT[TRANSITION=1 SET=f ID=from ID2=to ID3=dst]`:两源按 `f` 线性插值。
///
/// `f` 与 `A` 同量纲(0..256):`out = from*(256-f)/256 + to*f/256`,逐通道
/// (含 alpha)。语料 `es_Sprite.yst:7978` 是唯一用法,`f` 由动画引擎在
/// 0..256 之间推进;缺失这条会让立绘/背景的动画分支输出全透明缓冲。
///
/// 尺寸取 `to` 的尺寸(新图),`from` 越界按透明;这与引擎「遷移途中画像」的
/// 用途一致(新图决定画布,旧图按同点采样)。
/// 一行里 alpha 非零的列跨度(`(usize::MAX, 0)` = 整行透明)。
///
/// `MERGE`/`MERGE2` 在 `au == 0` 时是恒等变换(见 [`apply_merge`]),整行
/// 透明就完全不用读目标行、也不用写。
pub fn alpha_span(row: &[u8], width: usize) -> (usize, usize) {
    let bytes = &row[..(width * 4).min(row.len())];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{u32x4, u32x4_splat, v128_and, v128_any_true};
        let mask = u32x4_splat(0xFF00_0000);
        let (chunks, rem) = bytes.as_chunks::<16>();
        let mut first = usize::MAX;
        let mut last = 0usize;
        for (ci, c) in chunks.iter().enumerate() {
            let v = u32x4(
                u32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                u32::from_ne_bytes([c[8], c[9], c[10], c[11]]),
                u32::from_ne_bytes([c[12], c[13], c[14], c[15]]),
            );
            if !v128_any_true(v128_and(v, mask)) {
                continue;
            }
            let base = ci * 4;
            for k in 0..4 {
                if c[k * 4 + 3] != 0 {
                    let x = base + k;
                    if first == usize::MAX {
                        first = x;
                    }
                    last = x;
                }
            }
        }
        let base = chunks.len() * 4;
        for (k, px) in rem.chunks_exact(4).enumerate() {
            if px[3] != 0 {
                let x = base + k;
                if first == usize::MAX {
                    first = x;
                }
                last = x;
            }
        }
        return (first, last);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut first = usize::MAX;
        let mut last = 0usize;
        for (x, px) in bytes.chunks_exact(4).enumerate() {
            if px[3] != 0 {
                if first == usize::MAX {
                    first = x;
                }
                last = x;
            }
        }
        (first, last)
    }
}

/// 单通道线性插值,**按 alpha 加权**(预乘语义)。
///
/// # 为什么必须加权
///
/// 立绘缓冲里存在「纯白但全透明」的像素(`(255,255,255,0)`):它们来自
/// `RECTPAINT2`——该动作**只写 alpha、保留 RGB**,作用在白色底图上就留下
/// 了白色幽灵。GPU 纹理池复用也会带出同类残留。
///
/// 逐通道直接插值会让这些像素的 RGB 参与混合:
/// `out = 255*(1-k) + 34*k` ⇒ 淡出过程中**越淡越亮**。而 alpha=0 的像素
/// 本不该贡献任何颜色。
///
/// 按 alpha 加权后:
/// `out = (from.rgb*from.a*(1-k) + to.rgb*to.a*k) / (from.a*(1-k) + to.a*k)`
///
/// **两源都不透明时退化为普通逐通道插值**,与官方 SSE 内核(`0x402d7c`)
/// 的 `a + (b-a)*k/65536` 完全一致;只在半透明/透明区域修正。
#[inline(always)]
fn lerp_weighted(from: [u8; 4], to: [u8; 4], weight: u32) -> [u8; 4] {
    let inv = 256 - weight;
    let fa = from[3];
    let ta = to[3];
    if fa == 255 && ta == 255 {
        return [
            ((u32::from(from[0]) * inv + u32::from(to[0]) * weight + 128) >> 8) as u8,
            ((u32::from(from[1]) * inv + u32::from(to[1]) * weight + 128) >> 8) as u8,
            ((u32::from(from[2]) * inv + u32::from(to[2]) * weight + 128) >> 8) as u8,
            255,
        ];
    }
    if fa == 0 {
        if ta == 0 || weight == 0 {
            return [0, 0, 0, 0];
        }
        return [
            to[0],
            to[1],
            to[2],
            ((u32::from(ta) * weight + 128) >> 8).min(255) as u8,
        ];
    }
    if ta == 0 {
        if inv == 0 {
            return [0, 0, 0, 0];
        }
        return [
            from[0],
            from[1],
            from[2],
            ((u32::from(fa) * inv + 128) >> 8).min(255) as u8,
        ];
    }
    // 权重是 16.16 定点: from 用 (256-k)/256, to 用 k/256。
    let wf = u32::from(fa) * inv;
    let wt = u32::from(ta) * weight;
    let den = wf + wt;
    if den == 0 {
        return [0, 0, 0, 0];
    }
    let half = den >> 1;
    [
        ((u32::from(from[0]) * wf + u32::from(to[0]) * wt + half) / den).min(255) as u8,
        ((u32::from(from[1]) * wf + u32::from(to[1]) * wt + half) / den).min(255) as u8,
        ((u32::from(from[2]) * wf + u32::from(to[2]) * wt + half) / den).min(255) as u8,
        ((den + 128) >> 8).min(255) as u8,
    ]
}

pub fn blend_transition(from: &Texture, to: &Texture, blend: i64) -> Texture {
    blend_transition_rgba(
        from.width,
        from.height,
        &from.rgba,
        to.width,
        to.height,
        &to.rgba,
        blend,
    )
}

/// Zero-copy slice variant of [`blend_transition`] for read-only source images.
pub fn blend_transition_rgba(
    from_w: u32,
    from_h: u32,
    from_rgba: &[u8],
    to_w: u32,
    to_h: u32,
    to_rgba: &[u8],
    blend: i64,
) -> Texture {
    let f = (blend.clamp(0, 255) as u32) + 1;
    let (w, h) = (to_w, to_h);
    if w == 0 || h == 0 {
        return Texture {
            width: w,
            height: h,
            rgba: Vec::new(),
        };
    }
    let ww = w as usize;
    let mut out = vec![0u8; ww * (h as usize) * 4];
    // Fast path: f == 256 (blend >= 255) -> output depends solely on `to_rgba`
    // (copy pixels with alpha != 0, keep [0,0,0,0] where alpha == 0).
    if f == 256 {
        let len = out.len().min(to_rgba.len());
        let (o_chunks, o_rem) = out[..len].as_chunks_mut::<16>();
        let (t_chunks, t_rem) = to_rgba[..len].as_chunks::<16>();
        for (d16, t16) in o_chunks.iter_mut().zip(t_chunks.iter()) {
            let a_or = t16[3] | t16[7] | t16[11] | t16[15];
            if a_or == 0 {
                continue;
            }
            if t16[3] != 0 && t16[7] != 0 && t16[11] != 0 && t16[15] != 0 {
                *d16 = *t16;
            } else {
                for k in 0..4 {
                    let off = k * 4;
                    if t16[off + 3] != 0 {
                        d16[off..off + 4].copy_from_slice(&t16[off..off + 4]);
                    }
                }
            }
        }
        for (d, t) in o_rem.chunks_exact_mut(4).zip(t_rem.chunks_exact(4)) {
            if t[3] != 0 {
                d.copy_from_slice(t);
            }
        }
        return Texture {
            width: w,
            height: h,
            rgba: out,
        };
    }
    let fw = from_w as usize;
    let fh = from_h as usize;
    let overlap = fw.min(ww);
    for y in 0..h as usize {
        let Some(to_row) = to_rgba.get(y * ww * 4..(y + 1) * ww * 4) else {
            break;
        };
        let from_row = if y < fh {
            from_rgba.get(y * fw * 4..y * fw * 4 + overlap * 4)
        } else {
            None
        };
        let (mut x0, mut x1) = alpha_span(to_row, ww);
        if let Some(from_row) = from_row {
            let (fx0, fx1) = alpha_span(from_row, overlap);
            x0 = x0.min(fx0);
            x1 = x1.max(fx1);
        }
        if x0 > x1 {
            continue;
        }
        let x1 = x1.min(ww - 1);
        let out_row = &mut out[y * ww * 4 + x0 * 4..y * ww * 4 + (x1 + 1) * 4];
        let to_span = &to_row[x0 * 4..(x1 + 1) * 4];
        let from_span: Option<&[u8]> = from_row.and_then(|row| {
            let start = (x0 * 4).min(row.len());
            let end = ((x1 + 1) * 4).min(row.len());
            (start < end).then(|| &row[start..end])
        });
        if let Some(f_span) = from_span {
            let common = (out_row.len().min(to_span.len()).min(f_span.len())) / 4;
            let common_bytes = common * 4;
            let (out_chunks, out_rem) = out_row[..common_bytes].as_chunks_mut::<16>();
            let (from_chunks, from_rem) = f_span[..common_bytes].as_chunks::<16>();
            let (to_chunks, to_rem) = to_span[..common_bytes].as_chunks::<16>();
            for ((d16, f16), t16) in out_chunks
                .iter_mut()
                .zip(from_chunks.iter())
                .zip(to_chunks.iter())
            {
                if (f16[3] | f16[7] | f16[11] | f16[15] | t16[3] | t16[7] | t16[11] | t16[15])
                    == 0
                {
                    continue;
                }
                if f16 == t16 && f16[3] != 0 && f16[7] != 0 && f16[11] != 0 && f16[15] != 0 {
                    *d16 = *f16;
                    continue;
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if (f16[3] & f16[7] & f16[11] & f16[15] & t16[3] & t16[7] & t16[11] & t16[15])
                    == 255
                {
                    use core::arch::wasm32::{
                        i16x8_add, i16x8_extend_high_u8x16, i16x8_extend_low_u8x16, i16x8_mul,
                        i16x8_splat, u16x8_shr, u32x4, u32x4_extract_lane, u32x4_splat,
                        u8x16_narrow_i16x8, v128_or,
                    };
                    let fv = u32x4(
                        u32::from_ne_bytes([f16[0], f16[1], f16[2], f16[3]]),
                        u32::from_ne_bytes([f16[4], f16[5], f16[6], f16[7]]),
                        u32::from_ne_bytes([f16[8], f16[9], f16[10], f16[11]]),
                        u32::from_ne_bytes([f16[12], f16[13], f16[14], f16[15]]),
                    );
                    let tv = u32x4(
                        u32::from_ne_bytes([t16[0], t16[1], t16[2], t16[3]]),
                        u32::from_ne_bytes([t16[4], t16[5], t16[6], t16[7]]),
                        u32::from_ne_bytes([t16[8], t16[9], t16[10], t16[11]]),
                        u32::from_ne_bytes([t16[12], t16[13], t16[14], t16[15]]),
                    );
                    let inv_v = i16x8_splat((256 - f) as i16);
                    let w_v = i16x8_splat(f as i16);
                    let c128 = i16x8_splat(128);
                    let lo = u16x8_shr(
                        i16x8_add(
                            i16x8_add(
                                i16x8_mul(i16x8_extend_low_u8x16(fv), inv_v),
                                i16x8_mul(i16x8_extend_low_u8x16(tv), w_v),
                            ),
                            c128,
                        ),
                        8,
                    );
                    let hi = u16x8_shr(
                        i16x8_add(
                            i16x8_add(
                                i16x8_mul(i16x8_extend_high_u8x16(fv), inv_v),
                                i16x8_mul(i16x8_extend_high_u8x16(tv), w_v),
                            ),
                            c128,
                        ),
                        8,
                    );
                    let out_v = v128_or(u8x16_narrow_i16x8(lo, hi), u32x4_splat(0xFF00_0000));
                    d16[0..4].copy_from_slice(&u32x4_extract_lane::<0>(out_v).to_ne_bytes());
                    d16[4..8].copy_from_slice(&u32x4_extract_lane::<1>(out_v).to_ne_bytes());
                    d16[8..12].copy_from_slice(&u32x4_extract_lane::<2>(out_v).to_ne_bytes());
                    d16[12..16].copy_from_slice(&u32x4_extract_lane::<3>(out_v).to_ne_bytes());
                    continue;
                }
                for k in 0..4 {
                    let off = k * 4;
                    let pf = [f16[off], f16[off + 1], f16[off + 2], f16[off + 3]];
                    let pt = [t16[off], t16[off + 1], t16[off + 2], t16[off + 3]];
                    if (pf[3] | pt[3]) == 0 {
                        continue;
                    }
                    let px = if pf == pt {
                        pf
                    } else {
                        lerp_weighted(pf, pt, f)
                    };
                    d16[off..off + 4].copy_from_slice(&px);
                }
            }
            for ((d, pf), pt) in out_rem
                .chunks_exact_mut(4)
                .zip(from_rem.chunks_exact(4))
                .zip(to_rem.chunks_exact(4))
            {
                if (pf[3] | pt[3]) == 0 {
                    continue;
                }
                let pf4 = [pf[0], pf[1], pf[2], pf[3]];
                let pt4 = [pt[0], pt[1], pt[2], pt[3]];
                let px = if pf4 == pt4 {
                    pf4
                } else {
                    lerp_weighted(pf4, pt4, f)
                };
                d.copy_from_slice(&px);
            }
            let (out_tail, _) = out_row[common_bytes..].as_chunks_mut::<4>();
            let (to_tail, _) = to_span[common_bytes..].as_chunks::<4>();
            for (d, &pt) in out_tail.iter_mut().zip(to_tail.iter()) {
                if pt[3] == 0 {
                    continue;
                }
                *d = lerp_weighted([0, 0, 0, 0], pt, f);
            }
        } else {
            let (out_px, _) = out_row.as_chunks_mut::<4>();
            let (to_px, _) = to_span.as_chunks::<4>();
            for (d, &pt) in out_px.iter_mut().zip(to_px.iter()) {
                if pt[3] == 0 {
                    continue;
                }
                *d = lerp_weighted([0, 0, 0, 0], pt, f);
            }
        }
    }
    Texture {
        width: w,
        height: h,
        rgba: out,
    }
}

/// `TRANSITION` 带落点 `(dx,dy)` 的官方形态:把两源 lerp **只写进**
/// `base` 的求交矩形,矩形外保留 `base` 旧像素。
///
/// 几何与合并族同源(`FUN_0043b518`):目标起点 `(dx,dy)`、源起点 `(0,0)`、
/// 跨度 = `from` 尺寸 ∩ `base`。`from` 尺寸决定写入区域(官方循环上界),
/// `to` 越界按透明。
pub fn transition_into(
    base: Texture,
    from: &Texture,
    to: &Texture,
    dx: i64,
    dy: i64,
    blend: i64,
) -> Texture {
    transition_into_rgba(
        base,
        from.width,
        from.height,
        &from.rgba,
        to.width,
        to.height,
        &to.rgba,
        dx,
        dy,
        blend,
    )
}

/// Zero-copy slice variant of [`transition_into`].
#[allow(clippy::too_many_arguments)]
pub fn transition_into_rgba(
    base: Texture,
    from_w: u32,
    from_h: u32,
    from_rgba: &[u8],
    to_w: u32,
    to_h: u32,
    to_rgba: &[u8],
    dx: i64,
    dy: i64,
    blend: i64,
) -> Texture {
    let dx = dx.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let dy = dy.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let mut out = base;
    let (x_start, y_start, x_end, y_end, ux0, _uy0) = transition_rect_dims(out.width, out.height, from_w, from_h, dx, dy);
    if x_start >= x_end || y_start >= y_end {
        return out;
    }
    let k = (blend.clamp(0, 255) as u32) + 1;
    let (tw, th) = (to_w as i64, to_h as i64);
    let out_stride = out.width as usize * 4;
    let from_stride = from_w as usize * 4;
    let to_stride = to_w as usize * 4;
    for ty in y_start..y_end {
        let sy = (ty - dy) as usize;
        let fx0 = ux0;
        let from_row = &from_rgba[sy * from_stride + fx0 * 4..][..(x_end - x_start) as usize * 4];
        for i in 0..(x_end - x_start) as usize {
            let sx = fx0 as i64 + i as i64;
            let mut px_to = [0u8; 4];
            if sx < tw && (sy as i64) < th {
                let ti = sy * to_stride + (sx as usize) * 4;
                px_to.copy_from_slice(&to_rgba[ti..ti + 4]);
            }
            let fi = i * 4;
            let mut px_from = [0u8; 4];
            px_from.copy_from_slice(&from_row[fi..fi + 4]);
            let px = lerp_weighted(px_from, px_to, k);
            let di = (ty as usize) * out_stride + ((x_start as usize) + i) * 4;
            out.rgba[di..di + 4].copy_from_slice(&px);
        }
    }
    out
}

/// `TRANSITION2`(官方 `0x43bca0`):三源 + 遮罩的逐像素过渡,结果只写
/// `base` 的求交矩形。
///
/// - `SET=0` → 原样拷贝源 A(`from`);`SET>=255` → 拷贝源 B(`to`);
/// - 中间值:遮罩字节(内存序 BGRA 的 **B** 通道,即 RGBA 的蓝通道)查
///   256 项权重表;`w<2` 取源 B,否则
///   `out[c] = B[c] - ((B[c]-A[c])·w >> 8)`(8 位回绕,官方 `FUN_0043c008`)。
/// - `SET2=256` 为硬阈值(遮罩 < SET 取 B,其余取 A);其余按
///   `FUN_0043c110` 的整数式生成渐变表。
#[allow(clippy::too_many_arguments)]
pub fn transition2_into(
    base: Texture,
    from: &Texture,
    to: &Texture,
    mask: &Texture,
    dx: i64,
    dy: i64,
    set: i64,
    set2: i64,
) -> Texture {
    transition2_into_rgba(
        base,
        from.width,
        from.height,
        &from.rgba,
        to.width,
        to.height,
        &to.rgba,
        mask.width,
        mask.height,
        &mask.rgba,
        dx,
        dy,
        set,
        set2,
    )
}

/// Zero-copy slice variant of [`transition2_into`].
#[allow(clippy::too_many_arguments)]
pub fn transition2_into_rgba(
    base: Texture,
    from_w: u32,
    from_h: u32,
    from_rgba: &[u8],
    to_w: u32,
    to_h: u32,
    to_rgba: &[u8],
    mask_w: u32,
    mask_h: u32,
    mask_rgba: &[u8],
    dx: i64,
    dy: i64,
    set: i64,
    set2: i64,
) -> Texture {
    let dx = dx.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let dy = dy.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let mut out = base;
    let (x_start, y_start, x_end, y_end, ux0, _uy0) =
        transition_rect_dims(out.width, out.height, from_w, from_h, dx, dy);
    if x_start >= x_end || y_start >= y_end {
        return out;
    }
    let set = set.clamp(0, 255);
    let out_stride = out.width as usize * 4;
    let from_stride = from_w as usize * 4;
    let to_stride = to_w as usize * 4;
    let mask_stride = mask_w as usize * 4;
    let table = transition2_weight_table(256 - set as i32, set2);
    let copy_from = set == 0;
    let copy_to = set >= 255;
    for ty in y_start..y_end {
        let sy = (ty - dy) as usize;
        let w = (x_end - x_start) as usize;
        let frow = &from_rgba[sy * from_stride + ux0 * 4..][..w * 4];
        // 官方按三源同尺寸读;尺寸不一致时源 B/遮罩越界按零,且必须按
        // **源坐标**判断,不能把 `ux0` 一段直接切进行缓冲(会读到下一行)。
        let trow = if sy < to_h as usize && ux0 < to_w as usize {
            let start = sy * to_stride + ux0 * 4;
            let avail = (to_w as usize - ux0) * 4;
            Some(&to_rgba[start..start + avail.min(w * 4)])
        } else {
            None
        };
        let mrow = if sy < mask_h as usize && ux0 < mask_w as usize {
            let start = sy * mask_stride + ux0 * 4;
            let avail = (mask_w as usize - ux0) * 4;
            Some(&mask_rgba[start..start + avail.min(w * 4)])
        } else {
            None
        };
        for i in 0..w {
            let fi = i * 4;
            let mut px_a = [0u8; 4];
            px_a.copy_from_slice(&frow[fi..fi + 4]);
            let mut px_b = [0u8; 4];
            if let Some(row) = trow {
                if fi + 4 <= row.len() {
                    px_b.copy_from_slice(&row[fi..fi + 4]);
                }
            }
            let px = if copy_from {
                px_a
            } else if copy_to {
                px_b
            } else {
                let mb = mrow
                    .and_then(|row| (fi + 4 <= row.len()).then(|| row[fi + 2]))
                    .unwrap_or(0);
                transition2_pixel(px_a, px_b, table[mb as usize])
            };
            let di = (ty as usize) * out_stride + ((x_start as usize) + i) * 4;
            out.rgba[di..di + 4].copy_from_slice(&px);
        }
    }
    out
}

/// 落点求交:返回目标矩形 `[x_start,x_end) × [y_start,y_end)` 与源起点。
fn transition_rect_dims(
    base_w: u32,
    base_h: u32,
    from_w: u32,
    from_h: u32,
    dx: i64,
    dy: i64,
) -> (i64, i64, i64, i64, usize, usize) {
    let x_start = dx.max(0);
    let y_start = dy.max(0);
    let x_end = dx
        .saturating_add(i64::from(from_w))
        .min(i64::from(base_w));
    let y_end = dy
        .saturating_add(i64::from(from_h))
        .min(i64::from(base_h));
    let ux0 = (x_start - dx) as usize;
    let uy0 = (y_start - dy) as usize;
    (x_start, y_start, x_end.max(x_start), y_end.max(y_start), ux0, uy0)
}

/// `FUN_0043c110`:256 项遮罩权重表,值域 1..=256。
fn transition2_weight_table(k: i32, set2: i64) -> [i32; 256] {
    let s2 = set2.clamp(0, 256) as i32;
    let mut table = [0i32; 256];
    if s2 == 256 {
        // 硬阈值:遮罩 < SET(=256-k) 取源 B(0),其余取源 A(256)。
        let set = 256 - k;
        for (j, w) in table.iter_mut().enumerate() {
            *w = if (j as i32) < set { 0 } else { 256 };
        }
        return table;
    }
    let mut acc = 0i32;
    for w in table.iter_mut() {
        let mut v = (acc >> 1) + ((s2 >> 1) * k) + (s2 * -128) + k;
        if v > 255 {
            v = 255;
        }
        *w = v + 1;
        acc = acc.wrapping_add(s2);
    }
    table
}

/// 单像素:官方 `FUN_0043c008` 的整数式(8 位回绕,不 clamp)。
fn transition2_pixel(a: [u8; 4], b: [u8; 4], w: i32) -> [u8; 4] {
    if w < 2 {
        return b;
    }
    let mut out = [0u8; 4];
    for c in 0..4 {
        let v = i32::from(b[c]) - (((i32::from(b[c]) - i32::from(a[c])) * w) >> 8);
        out[c] = v as u8;
    }
    out
}

#[cfg(test)]
mod blend_tests {
    use super::*;

    fn tex(w: u32, h: u32, px: [u8; 4]) -> Texture {
        Texture {
            width: w,
            height: h,
            rgba: px.iter().copied().cycle().take((w * h * 4) as usize).collect(),
        }
    }

    fn solid(w: u32, h: u32, px: [u8; 4]) -> Texture {
        tex(w, h, px)
    }

    /// 权重 = `SET+1`(官方 `0x43bad0` 的 `iVar6 + 1`),范围 [1, 256]。
    ///
    /// - `SET=0` ⇒ k=1:几乎全旧图,但**不是**逐位相等(1/256 偏向新图);
    /// - `SET=255` ⇒ k=256:逐位等于新图(真端点);
    /// - `SET>=256` ⇒ k=256:同 `SET=255`。
    #[test]
    fn blend_transition_endpoints_and_midpoint() {
        let from = tex(1, 1, [0, 0, 0, 255]);
        let to = tex(1, 1, [200, 100, 50, 255]);
        // SET=0 → k=1/256:200*1/256 = 0.78 → 四舍五入 1
        assert_eq!(
            blend_transition(&from, &to, 0).rgba,
            vec![1, 0, 0, 255],
            "k=1 时几乎全旧图但不为零(官方 `iVar6+1` 语义)"
        );
        assert_eq!(
            blend_transition(&from, &to, 255).rgba,
            vec![200, 100, 50, 255],
            "SET=255 → k=256 = 逐位新图"
        );
        assert_eq!(
            blend_transition(&from, &to, 400).rgba,
            vec![200, 100, 50, 255],
            "SET 超上限也钳到 k=256"
        );
        // SET=128 → k=129:200*129/256 = 100.78 → 101
        assert_eq!(
            blend_transition(&from, &to, 128).rgba,
            vec![101, 50, 25, 255],
            "中点四舍五入,不是截断"
        );
    }

    /// 画布取新图尺寸;旧图越界部分按透明(0)。
    ///
    /// `SET=0` ⇒ k=1:旧图 255 与「越界透明 0」按 1/256 混 ⇒ 254(四舍五入)。
    #[test]
    fn blend_transition_uses_to_size_and_zero_pads_from() {
        let from = tex(1, 1, [255, 255, 255, 255]);
        let to = tex(2, 1, [0, 0, 0, 0]);
        let out = blend_transition(&from, &to, 0);
        assert_eq!((out.width, out.height), (2, 1));
        assert_eq!(out.rgba.len(), 8);
        // 第 1 像素:from 不透明、to 越界按全透明加权 ⇒ **RGB 保持 255**,
        // 只有 alpha 按 255/256 略降。全透明的源不该拉低 RGB。
        assert_eq!(&out.rgba[0..4], &[255, 255, 255, 254]);
        assert_eq!(&out.rgba[4..8], &[0, 0, 0, 0]);
    }

    /// 「纯白全透明」的源不得把结果提亮。
    ///
    /// 回归:立绘缓冲里存在 `(255,255,255,0)`(`RECTPAINT2` 只写 alpha、
    /// 保留白色底图的 RGB;纹理池复用同样会带出)。逐通道直插会让这些像素
    /// 的 RGB 参与混合 ⇒ 淡出过程**越淡越亮**。按 alpha 加权后它们零贡献。
    #[test]
    fn blend_transition_ignores_white_transparent_pixels() {
        // from 是「纯白全透明」,to 是深色半透明。
        let from = tex(1, 1, [255, 255, 255, 0]);
        let to = tex(1, 1, [34, 2, 16, 26]);
        let out = blend_transition(&from, &to, 204);
        // 期望结果只由 to 决定(白像素 alpha=0,权重为 0)。
        assert_eq!(
            out.rgba,
            vec![34, 2, 16, 21],
            "全透明源的 RGB 不得参与混合(实际 {:?})",
            out.rgba
        );
        // 反向:to 全透明时,from 的 RGB 原样保留。
        let rev = blend_transition(&to, &from, 204);
        assert_eq!(rev.rgba, vec![34, 2, 16, 5], "to 全透明只降 alpha");
    }

    /// 参考实现 = **朴素全图逐像素**版(跨度优化的对照基线)。
    ///
    /// 公式必须与 [`blend_transition`] 完全一致(alpha 加权 + `SET+1` 权重),
    /// 否则这条对拍测的是两套不同语义。
    fn blend_reference(from: &Texture, to: &Texture, blend: i64) -> Texture {
        let f = (blend.clamp(0, 255) as u32) + 1;
        let (w, h) = (to.width, to.height);
        let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let d = (y * w as usize + x) * 4;
                let ti = if d + 4 <= to.rgba.len() { d } else { 0 };
                let fi = if x < from.width as usize && y < from.height as usize {
                    (y * from.width as usize + x) * 4
                } else {
                    usize::MAX
                };
                let mut px_to = [0u8; 4];
                let mut px_from = [0u8; 4];
                for c in 0..4 {
                    px_to[c] = to.rgba.get(ti + c).copied().unwrap_or(0);
                    px_from[c] = if fi == usize::MAX {
                        0
                    } else {
                        from.rgba.get(fi + c).copied().unwrap_or(0)
                    };
                }
                out[d..d + 4].copy_from_slice(&lerp_weighted(px_from, px_to, f));
            }
        }
        Texture {
            width: w,
            height: h,
            rgba: out,
        }
    }

    /// 跨度优化必须**逐位**等于旧公式:随机内容(含全零行/窄源/异尺寸)。
    #[test]
    fn blend_transition_span_optimization_is_bit_exact() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..64 {
            let tw = 1 + (next() % 37) as u32;
            let th = 1 + (next() % 29) as u32;
            let fw = 1 + (next() % 41) as u32;
            let fh = 1 + (next() % 33) as u32;
            let mut to = Texture {
                width: tw,
                height: th,
                rgba: vec![0; (tw * th * 4) as usize],
            };
            let mut from = Texture {
                width: fw,
                height: fh,
                rgba: vec![0; (fw * fh * 4) as usize],
            };
            for byte in to.rgba.iter_mut() {
                *byte = (next() % 256) as u8;
            }
            for byte in from.rgba.iter_mut() {
                *byte = (next() % 256) as u8;
            }
            // 每 3 例留一整行全零(覆盖「跳过整行」路径)。
            if case % 3 == 0 {
                let y = (next() % th as u64) as usize;
                for byte in &mut to.rgba[y * tw as usize * 4..(y + 1) * tw as usize * 4] {
                    *byte = 0;
                }
            }
            let blend = (next() % 257) as i64;
            assert_eq!(
                blend_transition(&from, &to, blend),
                blend_reference(&from, &to, blend),
                "case {case} (to {tw}x{th}, from {fw}x{fh}, blend {blend})"
            );
        }
    }

    /// `TRANSITION` 带落点:只写求交矩形,矩形外保留目标旧像素。
    #[test]
    fn transition_into_writes_only_anchored_rect() {
        let base = solid(4, 4, [10, 20, 30, 255]);
        let from = solid(2, 2, [0, 0, 0, 255]);
        let to = solid(2, 2, [200, 100, 50, 255]);
        // SET=255 ⇒ k=256,矩形内逐位等于 to。
        let out = transition_into(base.clone(), &from, &to, 1, 1, 255);
        let px = |x: usize, y: usize| {
            let i = (y * 4 + x) * 4;
            &out.rgba[i..i + 4]
        };
        assert_eq!(px(1, 1), &[200, 100, 50, 255]);
        assert_eq!(px(2, 2), &[200, 100, 50, 255]);
        assert_eq!(px(0, 0), &[10, 20, 30, 255], "矩形外保持目标旧像素");
        assert_eq!(px(3, 3), &[10, 20, 30, 255]);
        // 负落点 + 越界:只写实际交集,源从 (-dx,-dy) 起。
        let out = transition_into(base.clone(), &from, &to, -1, -1, 255);
        let px = |x: usize, y: usize| {
            let i = (y * 4 + x) * 4;
            &out.rgba[i..i + 4]
        };
        assert_eq!(px(0, 0), &[200, 100, 50, 255], "源 (1,1) 落到目标 (0,0)");
        assert_eq!(px(3, 0), &[10, 20, 30, 255], "矩形外不动");
    }

    /// `TRANSITION2` 端点:`SET=0` 拷贝源 A,`SET>=255` 拷贝源 B。
    #[test]
    fn transition2_endpoints_copy_sources() {
        let base = solid(2, 2, [1, 2, 3, 4]);
        let from = solid(2, 2, [200, 0, 0, 255]);
        let to = solid(2, 2, [0, 100, 0, 128]);
        let mask = solid(2, 2, [0, 0, 0, 255]);
        let a = transition2_into(base.clone(), &from, &to, &mask, 0, 0, 0, 256);
        assert_eq!(&a.rgba[0..4], &[200, 0, 0, 255]);
        let b = transition2_into(base.clone(), &from, &to, &mask, 0, 0, 255, 256);
        assert_eq!(&b.rgba[0..4], &[0, 100, 0, 128]);
    }

    /// `TRANSITION2` 硬阈值(`SET2=256`):遮罩蓝通道 < SET 取源 B,
    /// 否则取源 A;`SET=128` 时阈值 128。
    #[test]
    fn transition2_hard_threshold_uses_mask_blue() {
        let base = solid(2, 1, [0, 0, 0, 0]);
        let from = solid(2, 1, [200, 0, 0, 255]);
        let to = solid(2, 1, [0, 100, 0, 255]);
        // RGBA 蓝通道:0 与 255。
        let mask = Texture {
            width: 2,
            height: 1,
            rgba: vec![0, 0, 0, 255, 0, 0, 255, 255],
        };
        let out = transition2_into(base.clone(), &from, &to, &mask, 0, 0, 128, 256);
        assert_eq!(&out.rgba[0..4], &[0, 100, 0, 255], "mask=0 → 源 B");
        assert_eq!(&out.rgba[4..8], &[200, 0, 0, 255], "mask=255 → 源 A");
    }

    /// `SET2=0` 退化为均匀混合:权重 `k+1` 与遮罩无关。
    #[test]
    fn transition2_zero_contrast_is_uniform_blend() {
        let a = [200u8, 0, 0, 255];
        let b = [0u8, 100, 0, 255];
        let table = transition2_weight_table(128, 0); // SET=128 ⇒ k=128
        assert_eq!(table[0], 129);
        assert_eq!(table[255], 129);
        let out = transition2_pixel(a, b, table[0]);
        // 129/256 偏向源 A。
        assert_eq!(out[0], 101);
        assert_eq!(out[1], 50);
    }

    /// 源 B/遮罩比源 A 窄时,源坐标越界必须按零,不能读到下一行。
    #[test]
    fn transition2_pads_narrow_b_and_mask_with_zero() {
        let base = solid(2, 1, [9, 9, 9, 255]);
        let from = solid(3, 1, [100, 110, 120, 255]);
        // 宽 1、高 2:第二行是干扰行;源坐标 x=1 越界时必须取零。
        let to = Texture {
            width: 1,
            height: 2,
            rgba: vec![10, 20, 30, 255, 200, 250, 240, 255],
        };
        let mask = Texture {
            width: 1,
            height: 2,
            rgba: vec![0, 0, 255, 255, 0, 0, 255, 255],
        };
        // dx=-1 ⇒ 目标 x=0 对应源 x=1;B 宽 1 ⇒ 越界零。
        // SET=255 ⇒ 端点直拷源 B。
        let out = transition2_into(base, &from, &to, &mask, -1, 0, 255, 0);
        assert_eq!(&out.rgba[0..4], &[0, 0, 0, 0], "越界 B 取零,不能读第二行");
        assert_eq!(&out.rgba[4..8], &[0, 0, 0, 0], "源 x=2 同样越界");
    }
}

/// `VERTICAL=1`:垂直镜像(上下翻转),alpha 不变。
///
/// 与 `HORIZONTAL` 同为整层几何翻转,手册 `cg/cgact.html` 例 10/11 把两者
/// 并列(「垂直に反転」/「水平に反転」);语料 `es_Sprite.yst:8233/8240`
/// 在 `es.SP.DRAW.POST` 里成对出现(各自的 `IF[@POSTF_*]` 门控)。
pub fn apply_vertical(texture: &mut Texture) {
    let h = texture.height as usize;
    let w = texture.width as usize;
    if h < 2 || w == 0 {
        return;
    }
    let stride = w * 4;
    for y in 0..(h / 2) {
        let a = y * stride;
        let b = (h - 1 - y) * stride;
        for i in 0..stride {
            texture.rgba.swap(a + i, b + i);
        }
    }
}

#[cfg(test)]
mod flip_tests {
    use super::*;

    fn tex2x2() -> Texture {
        // 行 0: 红,绿 ; 行 1: 蓝,白
        Texture {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255, /**/ 0, 255, 0, 255, /**/ 0, 0, 255, 255, /**/ 255, 255, 255, 128,
            ],
        }
    }

    /// `VERTICAL` = 上下翻转:行 0 与行 1 互换,列不变。
    #[test]
    fn vertical_swaps_rows_only() {
        let mut t = tex2x2();
        apply_vertical(&mut t);
        assert_eq!(&t.rgba[0..4], &[0, 0, 255, 255], "新行 0 = 原行 1 左");
        assert_eq!(&t.rgba[4..8], &[255, 255, 255, 128], "新行 0 = 原行 1 右");
        assert_eq!(&t.rgba[8..12], &[255, 0, 0, 255], "新行 1 = 原行 0 左");
        assert_eq!(&t.rgba[12..16], &[0, 255, 0, 255], "新行 1 = 原行 0 右");
    }

    /// `HORIZONTAL` = 左右翻转:列互换、行不变;且两次翻转回到原图。
    #[test]
    fn horizontal_swaps_columns_only_and_roundtrips() {
        let mut t = tex2x2();
        apply_horizontal(&mut t);
        assert_eq!(&t.rgba[0..4], &[0, 255, 0, 255], "新行 0 左 = 原行 0 右");
        assert_eq!(&t.rgba[8..12], &[255, 255, 255, 128], "新行 1 左 = 原行 1 右");
        apply_horizontal(&mut t);
        assert_eq!(t.rgba, tex2x2().rgba, "两次水平翻转应还原");
    }

    /// 三次垂直翻转应等于一次(奇偶性),且 alpha 不变。
    #[test]
    fn vertical_is_involution() {
        let mut t = tex2x2();
        apply_vertical(&mut t);
        apply_vertical(&mut t);
        assert_eq!(t.rgba, tex2x2().rgba, "两次垂直翻转应还原");
    }
}

#[cfg(test)]
mod extent_tests {
    use super::*;

    fn tex(w: u32, h: u32) -> Texture {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[(x * 10) as u8, (y * 10) as u8, 7, 255]);
            }
        }
        Texture {
            width: w,
            height: h,
            rgba,
        }
    }

    fn px(t: &Texture, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * t.width + x) * 4) as usize;
        [t.rgba[i], t.rgba[i + 1], t.rgba[i + 2], t.rgba[i + 3]]
    }

    /// 手册例 21:`+10/-30`(右)、`+20/-40`(下)⇒ 宽 10+10-30=-10、
    /// 高 10+20-40=-10 ⇒ 非法(官方 `0x43c9da` 同样报错)。
    #[test]
    fn resize_follows_official_geometry() {
        let mut t = tex(10, 10);
        // newW = 10 + 5 + (-3) = 12; newH = 10 + 2 + (-1) = 11
        apply_resize(&mut t, 5, 2, -3, -1).unwrap();
        assert_eq!((t.width, t.height), (12, 11), "newW=srcW+X+X2");
        // 原图左上角贴到 (5,2):(0,0) 仍在透明补齐区
        assert_eq!(px(&t, 0, 0), [0, 0, 0, 0], "扩出的部分透明");
        assert_eq!(px(&t, 5, 2), [0, 0, 7, 255], "原图 (0,0) 落到 (X,Y)");
        assert_eq!(px(&t, 6, 3), [10, 10, 7, 255], "原图 (1,1)");
    }

    /// 负边距裁掉部分原图(左/上被切)。
    #[test]
    fn resize_negative_margin_crops() {
        let mut t = tex(10, 10);
        // newW = 10 - 4 + 0 = 6;newH = 10 - 3 + 0 = 7
        apply_resize(&mut t, -4, -3, 0, 0).unwrap();
        assert_eq!((t.width, t.height), (6, 7));
        // 原图 (4,3) 落到 (0,0)
        assert_eq!(px(&t, 0, 0), [40, 30, 7, 255]);
    }

    #[test]
    fn resize_rejects_non_positive_and_too_large() {
        let mut t = tex(10, 10);
        assert!(apply_resize(&mut t, -20, 0, 0, 0).is_err(), "newW<1 应报错");
        assert!(apply_resize(&mut t, 9000, 0, 0, 0).is_err(), "超过 0x2000 应报错");
    }

    /// 手册例 22:`SET=15` 四边全裁,只裁 alpha 全 0 的行/列。
    #[test]
    fn trim_removes_fully_transparent_edges() {
        // 4x4,只有中心 2x2 不透明
        let mut t = Texture {
            width: 4,
            height: 4,
            rgba: vec![0; 4 * 4 * 4],
        };
        for y in 1..3 {
            for x in 1..3 {
                let i = ((y * 4 + x) * 4) as usize;
                t.rgba[i] = 9;
                t.rgba[i + 3] = 255;
            }
        }
        apply_trim(&mut t, 15);
        assert_eq!((t.width, t.height), (2, 2));
        assert_eq!(px(&t, 0, 0), [9, 0, 0, 255]);
    }

    /// 只裁指定方向:`SET=8` 只裁上边。
    #[test]
    fn trim_honours_direction_mask() {
        let mut t = Texture {
            width: 2,
            height: 3,
            rgba: vec![0; 2 * 3 * 4],
        };
        // 底两行不透明,顶行透明
        for y in 1..3 {
            for x in 0..2 {
                let i = ((y * 2 + x) * 4) as usize;
                t.rgba[i + 3] = 255;
            }
        }
        apply_trim(&mut t, 8);
        assert_eq!(t.height, 2, "只裁上边");
        assert_eq!(t.width, 2, "宽度不变");
    }

    /// `SET` 缺失时官方值槽为 0(0.495 `0x42c998..0x42c9b6`):
    /// 四边都不裁,尺寸与像素保持不变。
    #[test]
    fn trim_zero_mask_is_noop() {
        let mut t = Texture {
            width: 4,
            height: 4,
            rgba: vec![0; 4 * 4 * 4],
        };
        for y in 1..3 {
            for x in 1..3 {
                let i = ((y * 4 + x) * 4) as usize;
                t.rgba[i] = 9;
                t.rgba[i + 3] = 255;
            }
        }
        let before = t.rgba.clone();
        apply_trim(&mut t, 0);
        assert_eq!((t.width, t.height), (4, 4));
        assert_eq!(t.rgba, before);
    }

    /// 手册例 7:`SET=0xffff00` ⇒ 红 200%、绿 200%、蓝 0%。
    #[test]
    fn meido_scales_channels_by_half_byte_ratio() {
        let mut t = Texture {
            width: 1,
            height: 1,
            rgba: vec![100, 100, 100, 255],
        };
        apply_meido(&mut t, 0x00ff_ff00);
        // 0xFF/0x80 ≈ 1.992 ⇒ 100*255/128 = 199
        assert_eq!(px(&t, 0, 0), [199, 199, 0, 255], "蓝色增益 0 ⇒ 0");
    }

    /// 默认值 `0x808080` 必须等价于不变(语料 `@L.MD=0x808080` 用作「无效果」)。
    #[test]
    fn meido_default_gain_is_identity() {
        let mut t = tex(2, 2);
        let before = t.rgba.clone();
        apply_meido(&mut t, 0x0080_8080);
        assert_eq!(t.rgba, before);
    }
}
