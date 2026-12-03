//! 共享区域重采样原语。
//!
//! GPU 后端只在「CPU 消费者确实需要像素」的读回路径使用它
//! (`docs/architecture/backends.md` §4 的 ⚠️ 项),不作为常规渲染路径。

use crate::texture::Texture;

/// 8-bit fixed-point (0..=256) separable bilinear interpolation for 4-channel RGBA8.
///
/// Uses safe `wasm32` SIMD128 `i16x8` arithmetic (max intermediate `255 * 256 + 128 = 65408`,
/// zero 16-bit unsigned overflow, bit-identical across wasm32 SIMD128 and scalar targets).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn bilinear_lerp_px(
    p00: [u8; 4],
    p10: [u8; 4],
    p01: [u8; 4],
    p11: [u8; 4],
    iwx: u16,
    wx: u16,
    iwy: u16,
    wy: u16,
) -> [u8; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i16x8_add, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat, i64x2_shuffle, u16x8_shr,
            u32x4, u32x4_extract_lane, u8x16_narrow_i16x8,
        };
        let v0 = u32x4(u32::from_ne_bytes(p00), u32::from_ne_bytes(p01), 0, 0);
        let v1 = u32x4(u32::from_ne_bytes(p10), u32::from_ne_bytes(p11), 0, 0);
        let p0 = i16x8_extend_low_u8x16(v0);
        let p1 = i16x8_extend_low_u8x16(v1);
        let c128 = i16x8_splat(128);
        let h = i16x8_add(
            i16x8_mul(p0, i16x8_splat(iwx as i16)),
            i16x8_mul(p1, i16x8_splat(wx as i16)),
        );
        let h_u8 = u16x8_shr(i16x8_add(h, c128), 8);
        let bot = i64x2_shuffle::<1, 1>(h_u8, h_u8);
        let v = i16x8_add(
            i16x8_mul(h_u8, i16x8_splat(iwy as i16)),
            i16x8_mul(bot, i16x8_splat(wy as i16)),
        );
        let out16 = u16x8_shr(i16x8_add(v, c128), 8);
        let out8 = u8x16_narrow_i16x8(out16, out16);
        u32x4_extract_lane::<0>(out8).to_ne_bytes()
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let iwx = u32::from(iwx);
        let wx = u32::from(wx);
        let iwy = u32::from(iwy);
        let wy = u32::from(wy);
        let mix = |a: u8, b: u8, c: u8, d: u8| -> u8 {
            let top = (u32::from(a) * iwx + u32::from(b) * wx + 128) >> 8;
            let bot = (u32::from(c) * iwx + u32::from(d) * wx + 128) >> 8;
            ((top * iwy + bot * wy + 128) >> 8) as u8
        };
        [
            mix(p00[0], p10[0], p01[0], p11[0]),
            mix(p00[1], p10[1], p01[1], p11[1]),
            mix(p00[2], p10[2], p01[2], p11[2]),
            mix(p00[3], p10[3], p01[3], p11[3]),
        ]
    }
}

/// 1D 8-bit fixed-point (0..=256) linear interpolation between two RGBA8 pixels.
#[inline(always)]
pub fn lerp_px_1d(p0: [u8; 4], p1: [u8; 4], iw: u16, w: u16) -> [u8; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i16x8_add, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat, u16x8_shr, u32x4,
            u32x4_extract_lane, u8x16_narrow_i16x8,
        };
        let a = i16x8_extend_low_u8x16(u32x4(u32::from_ne_bytes(p0), 0, 0, 0));
        let b = i16x8_extend_low_u8x16(u32x4(u32::from_ne_bytes(p1), 0, 0, 0));
        let sum = i16x8_add(
            i16x8_mul(a, i16x8_splat(iw as i16)),
            i16x8_mul(b, i16x8_splat(w as i16)),
        );
        let out16 = u16x8_shr(i16x8_add(sum, i16x8_splat(128)), 8);
        let out8 = u8x16_narrow_i16x8(out16, out16);
        u32x4_extract_lane::<0>(out8).to_ne_bytes()
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let iw = u32::from(iw);
        let w = u32::from(w);
        [
            ((u32::from(p0[0]) * iw + u32::from(p1[0]) * w + 128) >> 8) as u8,
            ((u32::from(p0[1]) * iw + u32::from(p1[1]) * w + 128) >> 8) as u8,
            ((u32::from(p0[2]) * iw + u32::from(p1[2]) * w + 128) >> 8) as u8,
            ((u32::from(p0[3]) * iw + u32::from(p1[3]) * w + 128) >> 8) as u8,
        ]
    }
}

pub fn scale_region(
    src: &Texture,
    dst_w: u32,
    dst_h: u32,
    region: Option<(i64, i64, i64, i64)>,
    bilinear: bool,
) -> Texture {
    scale_region_rgba(
        src.width,
        src.height,
        &src.rgba,
        dst_w,
        dst_h,
        region,
        bilinear,
    )
}

#[inline]
fn row_has_nonzero_rgba(row: &[u8]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{u32x4, v128_any_true, v128_or};
        let mut acc = u32x4(0, 0, 0, 0);
        let (chunks, rem) = row.as_chunks::<16>();
        for c in chunks {
            let v = u32x4(
                u32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                u32::from_ne_bytes([c[8], c[9], c[10], c[11]]),
                u32::from_ne_bytes([c[12], c[13], c[14], c[15]]),
            );
            acc = v128_or(acc, v);
        }
        if v128_any_true(acc) {
            return true;
        }
        return rem.iter().any(|&b| b != 0);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (chunks, rem) = row.as_chunks::<8>();
        for c in chunks {
            if u64::from_ne_bytes(*c) != 0 {
                return true;
            }
        }
        rem.iter().any(|&b| b != 0)
    }
}

/// Find tight `[min_x, min_y, max_x_excl, max_y_excl]` where ANY RGBA byte is non-zero
/// within source sub-rectangle `[rx0..rx1) x [ry0..ry1)`.
///
/// Finds `min_y` from the top and `max_y` from the bottom first, then expands `min_x`/`max_x`
/// with immediate early-exit once `min_x == rx0 && max_x == rx1`. For full-bleed CG/movie
/// textures this touches only 2 rows instead of scanning the full image.
pub fn nonzero_rgba_bounds_in(
    src_rgba: &[u8],
    src_stride: usize,
    rx0: usize,
    rx1: usize,
    ry0: usize,
    ry1: usize,
) -> Option<(u32, u32, u32, u32)> {
    if rx0 >= rx1 || ry0 >= ry1 {
        return None;
    }
    let row_slice = |sy: usize| &src_rgba[sy * src_stride + rx0 * 4..sy * src_stride + rx1 * 4];
    let min_y = (ry0..ry1).find(|&sy| row_has_nonzero_rgba(row_slice(sy)))?;
    let max_y = (min_y..ry1)
        .rev()
        .find(|&sy| row_has_nonzero_rgba(row_slice(sy)))
        .map_or(min_y + 1, |sy| sy + 1);

    let mut min_x = rx1;
    let mut max_x = rx0;
    let expand_row = |sy: usize, min_x: &mut usize, max_x: &mut usize| -> bool {
        let row = row_slice(sy);
        if *min_x > rx0 {
            for x in rx0..*min_x {
                let off = (x - rx0) * 4;
                if (row[off] | row[off + 1] | row[off + 2] | row[off + 3]) != 0 {
                    *min_x = x;
                    break;
                }
            }
        }
        if *max_x < rx1 {
            for x in (*max_x..rx1).rev() {
                let off = (x - rx0) * 4;
                if (row[off] | row[off + 1] | row[off + 2] | row[off + 3]) != 0 {
                    *max_x = x + 1;
                    break;
                }
            }
        }
        *min_x == rx0 && *max_x == rx1
    };

    if expand_row(min_y, &mut min_x, &mut max_x) {
        return Some((min_x as u32, min_y as u32, max_x as u32, max_y as u32));
    }
    if max_y - 1 > min_y && expand_row(max_y - 1, &mut min_x, &mut max_x) {
        return Some((min_x as u32, min_y as u32, max_x as u32, max_y as u32));
    }
    for sy in (min_y + 1)..(max_y.saturating_sub(1)) {
        let row = row_slice(sy);
        if !row_has_nonzero_rgba(row) {
            continue;
        }
        if expand_row(sy, &mut min_x, &mut max_x) {
            break;
        }
    }
    if min_x >= max_x {
        None
    } else {
        Some((min_x as u32, min_y as u32, max_x as u32, max_y as u32))
    }
}

pub fn scale_region_rgba(
    src_w: u32,
    src_h: u32,
    src_rgba: &[u8],
    dst_w: u32,
    dst_h: u32,
    region: Option<(i64, i64, i64, i64)>,
    bilinear: bool,
) -> Texture {
    if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
        return Texture {
            width: dst_w,
            height: dst_h,
            rgba: Vec::new(),
        };
    }
    let (x0, y0, x1, y1) = match region {
        Some((x, y, x2, y2)) => (x, y, x2, y2),
        None => (0, 0, i64::from(src_w) - 1, i64::from(src_h) - 1),
    };
    let cw = (x1 - x0 + 1).max(1);
    let ch = (y1 - y0 + 1).max(1);
    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    let sw = i64::from(src_w);
    let sh = i64::from(src_h);
    let src_stride = src_w as usize * 4;
    let dst_stride = dst_w as usize * 4;

    // Fast path: 1:1 crop (cw == dst_w && ch == dst_h). Both nearest and bilinear
    // map pixel centers identically with tx == 0, ty == 0, reducing to pure row memcpy.
    if cw == i64::from(dst_w) && ch == i64::from(dst_h) {
        let vis_x0 = x0.max(0);
        let vis_x1 = (x0 + cw).min(sw);
        let vis_y0 = y0.max(0);
        let vis_y1 = (y0 + ch).min(sh);
        if vis_x1 > vis_x0 && vis_y1 > vis_y0 {
            let copy_bytes = (vis_x1 - vis_x0) as usize * 4;
            let src_x_off = vis_x0 as usize * 4;
            let dst_x_off = (vis_x0 - x0) as usize * 4;
            for sy in vis_y0..vis_y1 {
                let dy = (sy - y0) as usize;
                let s_start = sy as usize * src_stride + src_x_off;
                let d_start = dy * dst_stride + dst_x_off;
                out[d_start..d_start + copy_bytes]
                    .copy_from_slice(&src_rgba[s_start..s_start + copy_bytes]);
            }
        }
        return Texture {
            width: dst_w,
            height: dst_h,
            rgba: out,
        };
    }

    if !bilinear {
        let rx0 = x0.clamp(0, sw) as usize;
        let rx1 = (x0 + cw).clamp(0, sw) as usize;
        let ry0 = y0.clamp(0, sh) as usize;
        let ry1 = (y0 + ch).clamp(0, sh) as usize;
        let Some((nz_x0, nz_y0, nz_x1, nz_y1)) =
            nonzero_rgba_bounds_in(src_rgba, src_stride, rx0, rx1, ry0, ry1)
        else {
            return Texture {
                width: dst_w,
                height: dst_h,
                rgba: out,
            };
        };
        // Precompute X source pixel indices (u32::MAX marks out-of-bounds).
        let x_lut: Vec<u32> = (0..dst_w as i64)
            .map(|dx| {
                let sx = x0 + dx * cw / i64::from(dst_w);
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
            return Texture {
                width: dst_w,
                height: dst_h,
                rgba: out,
            };
        }
        let active_x_lut = &x_lut[active_x_start..active_x_end];
        let active_byte_start = active_x_start * 4;
        let active_byte_end = active_x_end * 4;
        let nz_y0_i = i64::from(nz_y0);
        let nz_y1_i = i64::from(nz_y1);
        let mut prev_sy: i64 = -1;
        let mut prev_dy: usize = 0;
        for dy in 0..dst_h as i64 {
            let sy = y0 + dy * ch / i64::from(dst_h);
            if sy < nz_y0_i || sy >= nz_y1_i {
                continue;
            }
            let dy_u = dy as usize;
            if sy == prev_sy {
                let src_row_off = prev_dy * dst_stride;
                let dst_row_off = dy_u * dst_stride;
                out.copy_within(
                    src_row_off + active_byte_start..src_row_off + active_byte_end,
                    dst_row_off + active_byte_start,
                );
                continue;
            }
            let (src_px, _) =
                src_rgba[sy as usize * src_stride..(sy as usize + 1) * src_stride].as_chunks::<4>();
            let (dst_px, _) = out[dy_u * dst_stride + active_byte_start
                ..dy_u * dst_stride + active_byte_end]
                .as_chunks_mut::<4>();
            // Because cw >= 1 and dst_w >= 1, sx is monotonically non-decreasing in dx,
            // so every entry in active_x_lut satisfies nz_x0 <= sx < nz_x1 <= src_w.
            for (d, &sx) in dst_px.iter_mut().zip(active_x_lut.iter()) {
                *d = src_px[sx as usize];
            }
            prev_sy = sy;
            prev_dy = dy_u;
        }
    } else {
        // Precompute X pixel indices and 8-bit fixed-point (0..=256) weights once for all rows.
        let scale_x = cw as f64 / dst_w as f64;
        let scale_y = ch as f64 / dst_h as f64;
        let x0_f = x0 as f64;
        let y0_f = y0 as f64;
        let x_lut: Vec<(u32, u32, u16, u16)> = (0..dst_w as i64)
            .map(|dx| {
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
        let rx0 = (x0 - 1).clamp(0, sw) as usize;
        let rx1 = (x0 + cw + 1).clamp(0, sw) as usize;
        let ry0 = (y0 - 1).clamp(0, sh) as usize;
        let ry1 = (y0 + ch + 1).clamp(0, sh) as usize;
        let Some((nz_x0, nz_y0, nz_x1, nz_y1)) =
            nonzero_rgba_bounds_in(src_rgba, src_stride, rx0, rx1, ry0, ry1)
        else {
            return Texture {
                width: dst_w,
                height: dst_h,
                rgba: out,
            };
        };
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
            return Texture {
                width: dst_w,
                height: dst_h,
                rgba: out,
            };
        }
        let in_start = x_lut[active_x_start..active_x_end]
            .iter()
            .position(|&(i0, i1, _, _)| i0 != u32::MAX && i1 != u32::MAX)
            .map_or(active_x_end, |p| active_x_start + p);
        let in_end = x_lut[active_x_start..active_x_end]
            .iter()
            .rposition(|&(i0, i1, _, _)| i0 != u32::MAX && i1 != u32::MAX)
            .map_or(in_start, |p| active_x_start + p + 1);

        let nz_y0_i = i64::from(nz_y0);
        let nz_y1_i = i64::from(nz_y1);
        for dy in 0..dst_h as i64 {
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
            let (dst_px, _) =
                out[dy as usize * dst_stride..(dy as usize + 1) * dst_stride].as_chunks_mut::<4>();
            let blend_edge = |dst_px: &mut [[u8; 4]], range: std::ops::Range<usize>| {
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
                    dst_px[dx] = bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy);
                }
            };
            if let (Some(r0), Some(r1)) = (row0, row1) {
                if in_start < in_end {
                    blend_edge(dst_px, active_x_start..in_start);
                    let mid_dst = &mut dst_px[in_start..in_end];
                    let mid_lut = &x_lut[in_start..in_end];
                    if wy == 0 {
                        scale_row_1d_mid(mid_dst, r0, mid_lut);
                    } else if wy == 256 {
                        scale_row_1d_mid(mid_dst, r1, mid_lut);
                    } else {
                        scale_row_2d_mid(mid_dst, r0, r1, mid_lut, iwy, wy);
                    }
                    blend_edge(dst_px, in_end..active_x_end);
                    continue;
                }
            }
            blend_edge(dst_px, active_x_start..active_x_end);
        }
    }
    Texture {
        width: dst_w,
        height: dst_h,
        rgba: out,
    }
}

#[inline(always)]
fn scale_row_1d_mid(mid_dst: &mut [[u8; 4]], row: &[[u8; 4]], mid_lut: &[(u32, u32, u16, u16)]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i16x8, i16x8_add, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat, u16x8_shr, u32x4,
            u32x4_extract_lane, u8x16_narrow_i16x8,
        };
        let c128 = i16x8_splat(128);
        let (d_pairs, d_rem) = mid_dst.as_chunks_mut::<2>();
        let (l_pairs, l_rem) = mid_lut.as_chunks::<2>();
        for ([d0, d1], &[(a0, a1, aiwx, awx), (b0, b1, biwx, bwx)]) in
            d_pairs.iter_mut().zip(l_pairs.iter())
        {
            let p0a = u32::from_ne_bytes(row[a0 as usize]);
            let p1a = u32::from_ne_bytes(row[a1 as usize]);
            let p0b = u32::from_ne_bytes(row[b0 as usize]);
            let p1b = u32::from_ne_bytes(row[b1 as usize]);
            if (p0a | p1a | p0b | p1b) == 0 {
                continue;
            }
            let v0 = i16x8_extend_low_u8x16(u32x4(p0a, p0b, 0, 0));
            let v1 = i16x8_extend_low_u8x16(u32x4(p1a, p1b, 0, 0));
            let (ai, aw, bi, bw) = (aiwx as i16, awx as i16, biwx as i16, bwx as i16);
            let iwx_v = i16x8(ai, ai, ai, ai, bi, bi, bi, bi);
            let wx_v = i16x8(aw, aw, aw, aw, bw, bw, bw, bw);
            let out16 = u16x8_shr(
                i16x8_add(
                    i16x8_add(i16x8_mul(v0, iwx_v), i16x8_mul(v1, wx_v)),
                    c128,
                ),
                8,
            );
            let out8 = u8x16_narrow_i16x8(out16, out16);
            *d0 = u32x4_extract_lane::<0>(out8).to_ne_bytes();
            *d1 = u32x4_extract_lane::<1>(out8).to_ne_bytes();
        }
        for (d, &(i0, i1, iwx, wx)) in d_rem.iter_mut().zip(l_rem.iter()) {
            let p0 = row[i0 as usize];
            let p1 = row[i1 as usize];
            if (u32::from_ne_bytes(p0) | u32::from_ne_bytes(p1)) == 0 {
                continue;
            }
            *d = lerp_px_1d(p0, p1, iwx, wx);
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (d, &(i0, i1, iwx, wx)) in mid_dst.iter_mut().zip(mid_lut.iter()) {
        let p0 = row[i0 as usize];
        let p1 = row[i1 as usize];
        if (u32::from_ne_bytes(p0) | u32::from_ne_bytes(p1)) == 0 {
            continue;
        }
        *d = lerp_px_1d(p0, p1, iwx, wx);
    }
}

#[inline(always)]
fn scale_row_2d_mid(
    mid_dst: &mut [[u8; 4]],
    r0: &[[u8; 4]],
    r1: &[[u8; 4]],
    mid_lut: &[(u32, u32, u16, u16)],
    iwy: u16,
    wy: u16,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i16x8, i16x8_add, i16x8_extend_low_u8x16, i16x8_mul, i16x8_splat, u16x8_shr, u32x4,
            u32x4_extract_lane, u8x16_narrow_i16x8,
        };
        let c128 = i16x8_splat(128);
        let iwy_v = i16x8_splat(iwy as i16);
        let wy_v = i16x8_splat(wy as i16);
        let (d_pairs, d_rem) = mid_dst.as_chunks_mut::<2>();
        let (l_pairs, l_rem) = mid_lut.as_chunks::<2>();
        for ([d0, d1], &[(a0, a1, aiwx, awx), (b0, b1, biwx, bwx)]) in
            d_pairs.iter_mut().zip(l_pairs.iter())
        {
            let p00a = u32::from_ne_bytes(r0[a0 as usize]);
            let p10a = u32::from_ne_bytes(r0[a1 as usize]);
            let p01a = u32::from_ne_bytes(r1[a0 as usize]);
            let p11a = u32::from_ne_bytes(r1[a1 as usize]);
            let p00b = u32::from_ne_bytes(r0[b0 as usize]);
            let p10b = u32::from_ne_bytes(r0[b1 as usize]);
            let p01b = u32::from_ne_bytes(r1[b0 as usize]);
            let p11b = u32::from_ne_bytes(r1[b1 as usize]);
            if (p00a | p10a | p01a | p11a | p00b | p10b | p01b | p11b) == 0 {
                continue;
            }
            let v00 = i16x8_extend_low_u8x16(u32x4(p00a, p00b, 0, 0));
            let v10 = i16x8_extend_low_u8x16(u32x4(p10a, p10b, 0, 0));
            let v01 = i16x8_extend_low_u8x16(u32x4(p01a, p01b, 0, 0));
            let v11 = i16x8_extend_low_u8x16(u32x4(p11a, p11b, 0, 0));
            let (ai, aw, bi, bw) = (aiwx as i16, awx as i16, biwx as i16, bwx as i16);
            let iwx_v = i16x8(ai, ai, ai, ai, bi, bi, bi, bi);
            let wx_v = i16x8(aw, aw, aw, aw, bw, bw, bw, bw);
            let top = u16x8_shr(
                i16x8_add(
                    i16x8_add(i16x8_mul(v00, iwx_v), i16x8_mul(v10, wx_v)),
                    c128,
                ),
                8,
            );
            let bot = u16x8_shr(
                i16x8_add(
                    i16x8_add(i16x8_mul(v01, iwx_v), i16x8_mul(v11, wx_v)),
                    c128,
                ),
                8,
            );
            let out16 = u16x8_shr(
                i16x8_add(
                    i16x8_add(i16x8_mul(top, iwy_v), i16x8_mul(bot, wy_v)),
                    c128,
                ),
                8,
            );
            let out8 = u8x16_narrow_i16x8(out16, out16);
            *d0 = u32x4_extract_lane::<0>(out8).to_ne_bytes();
            *d1 = u32x4_extract_lane::<1>(out8).to_ne_bytes();
        }
        for (d, &(i0, i1, iwx, wx)) in d_rem.iter_mut().zip(l_rem.iter()) {
            let p00 = r0[i0 as usize];
            let p10 = r0[i1 as usize];
            let p01 = r1[i0 as usize];
            let p11 = r1[i1 as usize];
            if (u32::from_ne_bytes(p00)
                | u32::from_ne_bytes(p10)
                | u32::from_ne_bytes(p01)
                | u32::from_ne_bytes(p11))
                == 0
            {
                continue;
            }
            *d = bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy);
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (d, &(i0, i1, iwx, wx)) in mid_dst.iter_mut().zip(mid_lut.iter()) {
        let p00 = r0[i0 as usize];
        let p10 = r0[i1 as usize];
        let p01 = r1[i0 as usize];
        let p11 = r1[i1 as usize];
        if (u32::from_ne_bytes(p00)
            | u32::from_ne_bytes(p10)
            | u32::from_ne_bytes(p01)
            | u32::from_ne_bytes(p11))
            == 0
        {
            continue;
        }
        *d = bilinear_lerp_px(p00, p10, p01, p11, iwx, wx, iwy, wy);
    }
}
