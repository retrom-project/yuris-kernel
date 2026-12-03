//! 共享表面与整块拷贝(两个后端与文本合成共用)。

use crate::texture::Texture;

/// Tight non-zero alpha bounding box and opacity summary for an RGBA8 image.
///
/// Computed once per decoded/cached texture or snapshot so the software compositor can
/// skip fully transparent layers/margins and use raw `memcpy` on opaque 1:1 layers with
/// bit-for-bit identical output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlphaMeta {
    /// Tight non-zero alpha bounding box `[min_x, min_y, max_x_excl, max_y_excl]`.
    /// `None` when every pixel has `alpha == 0` (or the image is empty).
    pub bounds: Option<[u32; 4]>,
    /// `true` iff the image is non-empty and every pixel has `alpha == 255`.
    pub all_opaque: bool,
}

impl AlphaMeta {
    pub const EMPTY: Self = Self {
        bounds: None,
        all_opaque: false,
    };

    #[inline]
    pub const fn full_opaque(width: u32, height: u32) -> Self {
        if width == 0 || height == 0 {
            Self::EMPTY
        } else {
            Self {
                bounds: Some([0, 0, width, height]),
                all_opaque: true,
            }
        }
    }

    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Self {
        let w = width as usize;
        let h = height as usize;
        let stride = w.saturating_mul(4);
        if w == 0 || h == 0 || rgba.len() < stride.saturating_mul(h) {
            return Self::EMPTY;
        }
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut all_opaque = true;

        for y in 0..h {
            let row = &rgba[y * stride..(y + 1) * stride];
            let (row_any, row_all_opaque) = scan_row_alpha_flags(row);
            if !row_all_opaque {
                all_opaque = false;
            }
            if !row_any {
                continue;
            }
            if min_y == h {
                min_y = y;
            }
            max_y = y + 1;
            if row_all_opaque {
                min_x = 0;
                max_x = w;
                continue;
            }
            if min_x > 0 {
                for x in 0..min_x {
                    if row[x * 4 + 3] != 0 {
                        min_x = x;
                        break;
                    }
                }
            }
            if max_x < w {
                for x in (max_x..w).rev() {
                    if row[x * 4 + 3] != 0 {
                        max_x = x + 1;
                        break;
                    }
                }
            }
        }
        if min_y >= max_y || min_x >= max_x {
            Self::EMPTY
        } else {
            Self {
                bounds: Some([min_x as u32, min_y as u32, max_x as u32, max_y as u32]),
                all_opaque,
            }
        }
    }
}

#[inline]
fn scan_row_alpha_flags(row: &[u8]) -> (bool, bool) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            u32x4, u32x4_all_true, u32x4_eq, u32x4_splat, v128_and, v128_any_true, v128_or,
        };
        let mask = u32x4_splat(0xFF00_0000);
        let mut acc_or = u32x4_splat(0);
        let mut acc_and = mask;
        let (chunks, rem) = row.as_chunks::<16>();
        for c in chunks {
            let v = u32x4(
                u32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                u32::from_ne_bytes([c[8], c[9], c[10], c[11]]),
                u32::from_ne_bytes([c[12], c[13], c[14], c[15]]),
            );
            acc_or = v128_or(acc_or, v);
            acc_and = v128_and(acc_and, v);
        }
        let mut any = v128_any_true(v128_and(acc_or, mask));
        let mut all_opaque = u32x4_all_true(u32x4_eq(v128_and(acc_and, mask), mask));
        for px in rem.chunks_exact(4) {
            let a = px[3];
            any |= a != 0;
            all_opaque &= a == 255;
        }
        return (any, all_opaque);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut or_a = 0u8;
        let mut and_a = 0xFFu8;
        for px in row.chunks_exact(4) {
            let a = px[3];
            or_a |= a;
            and_a &= a;
        }
        (or_a != 0, and_a == 255)
    }
}

/// RGBA8 表面(行优先,直通 alpha)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Fill a slice whose length is a multiple of 4 with a repeating RGBA pixel pattern.
///
/// Builds an L1-cache-resident 16 KiB tile via doubling `copy_within`, then stamps
/// it across the buffer with bulk `memory.copy` (`copy_within`) so the source stays
/// hot in L1 while writing sequentially at native SIMD `memcpy` bandwidth.
pub fn fill_rgba_pattern(dst: &mut [u8], rgba: [u8; 4]) {
    let len = dst.len() & !3;
    if len == 0 {
        return;
    }
    if rgba[0] == rgba[1] && rgba[0] == rgba[2] && rgba[0] == rgba[3] {
        dst[..len].fill(rgba[0]);
        return;
    }
    const TILE_BYTES: usize = 16 * 1024;
    let tile_limit = len.min(TILE_BYTES);
    dst[..4].copy_from_slice(&rgba);
    let mut filled = 4usize;
    while filled < tile_limit {
        let step = filled.min(tile_limit - filled);
        dst.copy_within(0..step, filled);
        filled += step;
    }
    while filled < len {
        let step = tile_limit.min(len - filled);
        dst.copy_within(0..step, filled);
        filled += step;
    }
}

/// Allocate a `Vec<u8>` of `pixel_count * 4` bytes filled with `rgba`, avoiding
/// redundant zero-initialization when `rgba` is non-zero.
pub fn alloc_filled_rgba(pixel_count: usize, rgba: [u8; 4]) -> Vec<u8> {
    let byte_len = pixel_count.saturating_mul(4);
    if byte_len == 0 {
        return Vec::new();
    }
    if rgba == [0, 0, 0, 0] {
        return vec![0u8; byte_len];
    }
    if rgba[0] == rgba[1] && rgba[0] == rgba[2] && rgba[0] == rgba[3] {
        return vec![rgba[0]; byte_len];
    }
    const TILE_BYTES: usize = 16 * 1024;
    let tile_limit = byte_len.min(TILE_BYTES);
    let mut bytes = Vec::with_capacity(byte_len);
    bytes.extend_from_slice(&rgba);
    while bytes.len() < tile_limit {
        let step = bytes.len().min(tile_limit - bytes.len());
        bytes.extend_from_within(0..step);
    }
    while bytes.len() < byte_len {
        let step = tile_limit.min(byte_len - bytes.len());
        bytes.extend_from_within(0..step);
    }
    bytes
}

impl Surface {
    /// 用单一 RGBA 颜色填满。
    pub fn new(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let pixels = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            rgba: alloc_filled_rgba(pixels, rgba),
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = ((y as usize) * (self.width as usize) + x as usize) * 4;
        Some([
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ])
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, px: [u8; 4]) {
        let i = ((y as usize) * (self.width as usize) + x as usize) * 4;
        self.rgba[i..i + 4].copy_from_slice(&px);
    }

    pub fn from_texture(texture: &Texture) -> Self {
        Self {
            width: texture.width,
            height: texture.height,
            rgba: texture.rgba.clone(),
        }
    }
}

pub fn blit(src: &Surface, dst: &mut Surface, x0: i64, y0: i64, x1: i64, y1: i64) {
    blit_rgba(src.width, src.height, &src.rgba, dst, x0, y0, x1, y1);
}

/// 与 [`blit`] 同一语义,但源直接给 `(width, height, rgba)` 切片。
///
/// 快照镜像捕获用它:**不再为每次 COPY 整帧 clone 一份源**(旧实现
/// `Surface { rgba: source.rgba.clone() }` 在 1100×825/2048² 源上每帧
/// 要复制几十 MB,`snap_ms` 实测 33ms)。行内是 `copy_from_slice`
/// (memcpy),不再逐像素 `pixel()/set_pixel()`。
pub fn blit_rgba(
    src_width: u32,
    src_height: u32,
    src_rgba: &[u8],
    dst: &mut Surface,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
) {
    if x1 < x0 || y1 < y0 || src_width == 0 || src_height == 0 {
        return;
    }
    let x0 = x0.max(0);
    let y0 = y0.max(0);
    let x1 = x1.min(i64::from(src_width) - 1);
    let y1 = y1.min(i64::from(src_height) - 1);
    if x1 < x0 || y1 < y0 {
        return;
    }
    let run = ((x1 - x0 + 1) as u32).min(dst.width) as usize;
    if run == 0 {
        return;
    }
    let src_stride = src_width as usize * 4;
    let dst_stride = dst.width as usize * 4;
    for y in y0..=y1 {
        let dy = (y - y0) as u32;
        if dy >= dst.height {
            break;
        }
        let src_start = y as usize * src_stride + x0 as usize * 4;
        let dst_start = dy as usize * dst_stride;
        // 源切片可能短于名义尺寸(畸形输入):按实际长度截断,与逐像素
        // `pixel()` 的越界即停保持一致。
        let available = src_rgba.len().saturating_sub(src_start);
        let bytes = (run * 4).min(available);
        if bytes == 0 {
            break;
        }
        let Some(dst_row) = dst.rgba.get_mut(dst_start..dst_start + bytes) else {
            break;
        };
        dst_row.copy_from_slice(&src_rgba[src_start..src_start + bytes]);
    }
}
