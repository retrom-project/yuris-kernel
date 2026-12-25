//! Simplified Chinese (SC) coverage probing (`SC_COVERAGE_PROBE`), TTC face
//! isolation, preferred fallback chaining, and variable-font `wght=400`
//! rasterization for incident anomaly strings.

use std::collections::{BTreeMap, BTreeSet};

use yu_font::cache::CacheLimits;
use yu_font::{
    font_bytes_face_supports_sc, font_bytes_supports_sc, FaceOrigin, FontRenderer, FontSource,
    RasterParams, Rasterizer, StylePolicy, TextStyle, SC_COVERAGE_PROBE,
};

const INCIDENT_STRINGS: &[&str] = &[
    "鲷鱼烧",
    "邋遢",
    "【Retrom外置简中】ONScripter-Yuri",
    "『你从以前起就有一位未婚妻。』",
    "「…欢迎光临星象馆」",
];

/// Build a self-contained TrueType SFNT with real rectangular glyph outlines
/// for `chars`, optional `fvar`/`gvar` variable `wght` axis (default=100,
/// max=900) expanding horizontal stroke width along `wght`.
fn build_synthetic_ttf(
    family: &str,
    chars: &[char],
    rect_width: i16,
    advance: u16,
    thin_vf_delta_x: Option<i16>,
) -> Vec<u8> {
    let unique: Vec<char> = chars
        .iter()
        .copied()
        .filter(|&c| (c as u32) <= 0xFFFF && c != '\0')
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let num_glyphs = (unique.len() + 1) as u16;
    let first_ch = unique.first().copied().map_or(0x0020u16, |c| c as u16);
    let last_ch = unique.last().copied().map_or(0x0020u16, |c| c as u16);

    let x0: i16 = 80;
    let x1: i16 = x0 + rect_width.max(40);
    let y0: i16 = 40;
    let y1: i16 = 760;

    // head (54 bytes)
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[16..18].copy_from_slice(&0x000Bu16.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[36..38].copy_from_slice(&0i16.to_be_bytes());
    head[38..40].copy_from_slice(&(-120i16).to_be_bytes());
    head[40..42].copy_from_slice(&1000i16.to_be_bytes());
    head[42..44].copy_from_slice(&880i16.to_be_bytes());
    head[46..48].copy_from_slice(&8u16.to_be_bytes());
    head[48..50].copy_from_slice(&2i16.to_be_bytes());
    head[50..52].copy_from_slice(&1i16.to_be_bytes()); // long loca offsets

    // hhea (36 bytes)
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&880i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-120i16).to_be_bytes());
    hhea[10..12].copy_from_slice(&advance.to_be_bytes());
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

    // maxp v1.0 (32 bytes)
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    maxp[6..8].copy_from_slice(&4u16.to_be_bytes());
    maxp[8..10].copy_from_slice(&1u16.to_be_bytes());

    // OS/2 v4 (96 bytes)
    let mut os2 = vec![0u8; 96];
    os2[0..2].copy_from_slice(&4u16.to_be_bytes());
    os2[2..4].copy_from_slice(&advance.to_be_bytes());
    os2[4..6].copy_from_slice(&400u16.to_be_bytes());
    os2[6..8].copy_from_slice(&5u16.to_be_bytes());
    os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes()); // REGULAR
    os2[64..66].copy_from_slice(&first_ch.to_be_bytes());
    os2[66..68].copy_from_slice(&last_ch.to_be_bytes());
    os2[68..70].copy_from_slice(&880i16.to_be_bytes());
    os2[70..72].copy_from_slice(&(-120i16).to_be_bytes());
    os2[74..76].copy_from_slice(&880u16.to_be_bytes());
    os2[76..78].copy_from_slice(&120u16.to_be_bytes());

    // post v3.0 (32 bytes)
    let mut post = vec![0u8; 32];
    post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());

    // name (Mac + Windows UTF-16BE)
    let name = build_name_table(family);

    // cmap (format 4)
    let cmap = build_cmap_format4(&unique);

    // hmtx
    let mut hmtx = Vec::with_capacity(num_glyphs as usize * 4);
    for _ in 0..num_glyphs {
        hmtx.extend_from_slice(&advance.to_be_bytes());
        hmtx.extend_from_slice(&x0.to_be_bytes());
    }

    // glyf + loca
    let mut rect_glyph = Vec::new();
    rect_glyph.extend_from_slice(&1i16.to_be_bytes()); // 1 contour
    rect_glyph.extend_from_slice(&x0.to_be_bytes());
    rect_glyph.extend_from_slice(&y0.to_be_bytes());
    rect_glyph.extend_from_slice(&x1.to_be_bytes());
    rect_glyph.extend_from_slice(&y1.to_be_bytes());
    rect_glyph.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3
    rect_glyph.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
    rect_glyph.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]); // 4 on-curve, 16-bit dx/dy
    // X deltas: x0, 0, +(x1-x0), 0
    for dx in [x0, 0, x1 - x0, 0] {
        rect_glyph.extend_from_slice(&dx.to_be_bytes());
    }
    // Y deltas: y0, +(y1-y0), 0, -(y1-y0)
    for dy in [y0, y1 - y0, 0, -(y1 - y0)] {
        rect_glyph.extend_from_slice(&dy.to_be_bytes());
    }
    while rect_glyph.len() % 4 != 0 {
        rect_glyph.push(0);
    }

    let mut glyf = Vec::new();
    let mut loca = Vec::with_capacity((num_glyphs as usize + 1) * 4);
    // gid 0 (.notdef): empty outline
    loca.extend_from_slice(&0u32.to_be_bytes());
    for _ in 1..num_glyphs {
        loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());
        glyf.extend_from_slice(&rect_glyph);
    }
    loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());

    let mut tables: Vec<([u8; 4], Vec<u8>)> = vec![
        (*b"OS/2", os2),
        (*b"cmap", cmap),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
        (*b"name", name),
        (*b"post", post),
    ];

    if let Some(delta_x) = thin_vf_delta_x {
        tables.push((*b"fvar", build_fvar_thin_default()));
        tables.push((*b"gvar", build_gvar_rect_width(num_glyphs, delta_x)));
    }

    pack_sfnt(tables)
}

fn build_name_table(family: &str) -> Vec<u8> {
    let ps_name: String = family.chars().filter(|c| !c.is_whitespace()).collect();
    let entries: Vec<(u16, u16, u16, u16, Vec<u8>)> = vec![
        (1, 0, 0, 1, family.as_bytes().to_vec()),
        (1, 0, 0, 2, b"Regular".to_vec()),
        (1, 0, 0, 4, family.as_bytes().to_vec()),
        (1, 0, 0, 6, ps_name.as_bytes().to_vec()),
        (3, 1, 0x0409, 1, encode_utf16be(family)),
        (3, 1, 0x0409, 2, encode_utf16be("Regular")),
        (3, 1, 0x0409, 4, encode_utf16be(family)),
        (3, 1, 0x0409, 6, encode_utf16be(&ps_name)),
    ];
    let count = entries.len() as u16;
    let string_offset = 6u16 + count * 12;
    let mut table = Vec::new();
    table.extend_from_slice(&0u16.to_be_bytes());
    table.extend_from_slice(&count.to_be_bytes());
    table.extend_from_slice(&string_offset.to_be_bytes());

    let mut storage = Vec::new();
    for (plat, enc, lang, id, bytes) in entries {
        let off = storage.len() as u16;
        let len = bytes.len() as u16;
        storage.extend_from_slice(&bytes);
        table.extend_from_slice(&plat.to_be_bytes());
        table.extend_from_slice(&enc.to_be_bytes());
        table.extend_from_slice(&lang.to_be_bytes());
        table.extend_from_slice(&id.to_be_bytes());
        table.extend_from_slice(&len.to_be_bytes());
        table.extend_from_slice(&off.to_be_bytes());
    }
    table.extend_from_slice(&storage);
    table
}

fn encode_utf16be(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 2);
    for unit in s.encode_utf16() {
        out.extend_from_slice(&unit.to_be_bytes());
    }
    out
}

fn build_cmap_format4(sorted_chars: &[char]) -> Vec<u8> {
    // Group sequential codepoints into format-4 segments.
    let mut segments: Vec<(u16, u16, i16)> = Vec::new();
    let mut idx = 0usize;
    while idx < sorted_chars.len() {
        let start = sorted_chars[idx] as u16;
        let gid_start = (idx + 1) as i32;
        let mut end = start;
        while idx + 1 < sorted_chars.len() && (sorted_chars[idx + 1] as u16) == end.wrapping_add(1)
        {
            idx += 1;
            end = sorted_chars[idx] as u16;
        }
        let delta = (gid_start - i32::from(start)) as i16;
        segments.push((start, end, delta));
        idx += 1;
    }
    segments.push((0xFFFF, 0xFFFF, 1));

    let seg_count = segments.len() as u16;
    let seg_count_x2 = seg_count * 2;
    let mut search_range = 2u16;
    let mut entry_selector = 0u16;
    while search_range * 2 <= seg_count_x2 {
        search_range *= 2;
        entry_selector += 1;
    }
    let range_shift = seg_count_x2 - search_range;

    let mut sub = Vec::new();
    sub.extend_from_slice(&4u16.to_be_bytes()); // format 4
    let sub_len = 16u16 + seg_count * 8;
    sub.extend_from_slice(&sub_len.to_be_bytes());
    sub.extend_from_slice(&0u16.to_be_bytes()); // language
    sub.extend_from_slice(&seg_count_x2.to_be_bytes());
    sub.extend_from_slice(&search_range.to_be_bytes());
    sub.extend_from_slice(&entry_selector.to_be_bytes());
    sub.extend_from_slice(&range_shift.to_be_bytes());
    for &(_, end, _) in &segments {
        sub.extend_from_slice(&end.to_be_bytes());
    }
    sub.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
    for &(start, _, _) in &segments {
        sub.extend_from_slice(&start.to_be_bytes());
    }
    for &(_, _, delta) in &segments {
        sub.extend_from_slice(&delta.to_be_bytes());
    }
    for _ in &segments {
        sub.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset = 0
    }

    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap.extend_from_slice(&2u16.to_be_bytes()); // numTables (Unicode + Windows BMP)
    let sub_off = 4u32 + 2 * 8;
    // Platform 0, encoding 3 (Unicode BMP)
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&3u16.to_be_bytes());
    cmap.extend_from_slice(&sub_off.to_be_bytes());
    // Platform 3, encoding 1 (Windows Unicode BMP)
    cmap.extend_from_slice(&3u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&sub_off.to_be_bytes());
    cmap.extend_from_slice(&sub);
    cmap
}

fn build_fvar_thin_default() -> Vec<u8> {
    let mut fvar = Vec::with_capacity(36);
    fvar.extend_from_slice(&1u16.to_be_bytes()); // majorVersion
    fvar.extend_from_slice(&0u16.to_be_bytes()); // minorVersion
    fvar.extend_from_slice(&16u16.to_be_bytes()); // axesArrayOffset
    fvar.extend_from_slice(&2u16.to_be_bytes()); // reserved
    fvar.extend_from_slice(&1u16.to_be_bytes()); // axisCount
    fvar.extend_from_slice(&20u16.to_be_bytes()); // axisSize
    fvar.extend_from_slice(&0u16.to_be_bytes()); // instanceCount
    fvar.extend_from_slice(&8u16.to_be_bytes()); // instanceSize = 4 + axisCount * 4
    // wght axis: min=100, default=100 (thin!), max=900
    fvar.extend_from_slice(b"wght");
    fvar.extend_from_slice(&(100i32 << 16).to_be_bytes());
    fvar.extend_from_slice(&(100i32 << 16).to_be_bytes());
    fvar.extend_from_slice(&(900i32 << 16).to_be_bytes());
    fvar.extend_from_slice(&0u16.to_be_bytes());
    fvar.extend_from_slice(&256u16.to_be_bytes());
    fvar
}

fn build_gvar_rect_width(num_glyphs: u16, delta_x: i16) -> Vec<u8> {
    // One GlyphVariationData record shared by every mapped glyph (gid 1..num_glyphs):
    // shifts the right edge points (points 2 & 3 of the 4-point rect) by +delta_x
    // at normalized wght = +1.0 (wght = 900).
    let mut serial = Vec::new();
    // 8 points total (4 outline + 4 phantom): 16-bit signed X deltas.
    serial.push(0x40 | 7); // DELTAS_ARE_WORDS, count = 8
    for dx in [0i16, 0, delta_x, delta_x, 0, 0, 0, 0] {
        serial.extend_from_slice(&dx.to_be_bytes());
    }
    // 8 Y deltas: all zero.
    serial.push(0x80 | 7); // DELTAS_ARE_ZERO, count = 8

    let mut gvd = Vec::new();
    gvd.extend_from_slice(&(0x8000u16 | 1u16).to_be_bytes()); // SHARED_POINT_NUMBERS | count=1
    gvd.extend_from_slice(&8u16.to_be_bytes()); // dataOffset = 4 (hdr) + 4 (tuple hdr)
    gvd.extend_from_slice(&(serial.len() as u16).to_be_bytes()); // variationDataSize
    gvd.extend_from_slice(&0u16.to_be_bytes()); // tupleIndex = shared tuple 0
    gvd.push(0x00); // shared point numbers = 0 (all points: 4 outline + 4 phantom)
    gvd.extend_from_slice(&serial);
    while gvd.len() % 4 != 0 {
        gvd.push(0);
    }

    let offsets_len = (num_glyphs as usize + 1) * 4;
    let shared_tuples_offset = 20u32 + offsets_len as u32;
    let data_array_offset = (shared_tuples_offset + 2 + 3) & !3;

    let mut gvar = Vec::new();
    gvar.extend_from_slice(&1u16.to_be_bytes()); // majorVersion
    gvar.extend_from_slice(&0u16.to_be_bytes()); // minorVersion
    gvar.extend_from_slice(&1u16.to_be_bytes()); // axisCount
    gvar.extend_from_slice(&1u16.to_be_bytes()); // sharedTupleCount
    gvar.extend_from_slice(&shared_tuples_offset.to_be_bytes());
    gvar.extend_from_slice(&num_glyphs.to_be_bytes());
    gvar.extend_from_slice(&1u16.to_be_bytes()); // flags: 32-bit offsets
    gvar.extend_from_slice(&data_array_offset.to_be_bytes());

    // Offsets: gid 0 has empty [0..0], gids 1..num_glyphs each point to the same [0..gvd.len()].
    gvar.extend_from_slice(&0u32.to_be_bytes());
    gvar.extend_from_slice(&0u32.to_be_bytes());
    let gvd_end = gvd.len() as u32;
    for _ in 1..num_glyphs {
        // Point every glyph at a dedicated copy so offsets are monotonically non-decreasing.
        gvar.extend_from_slice(&gvd_end.to_be_bytes());
    }
    // Fix up offsets for >2 glyphs: write per-glyph offsets cleanly.
    gvar.truncate(20);
    gvar.extend_from_slice(&0u32.to_be_bytes()); // gid 0 start
    gvar.extend_from_slice(&0u32.to_be_bytes()); // gid 0 end / gid 1 start
    let mut cursor = 0u32;
    for _ in 1..num_glyphs {
        cursor += gvd.len() as u32;
        gvar.extend_from_slice(&cursor.to_be_bytes());
    }

    // Shared tuple 0: F2Dot14(+1.0) = 0x4000
    gvar.extend_from_slice(&0x4000u16.to_be_bytes());
    while gvar.len() < data_array_offset as usize {
        gvar.push(0);
    }
    for _ in 1..num_glyphs {
        gvar.extend_from_slice(&gvd);
    }
    gvar
}

fn pack_sfnt(mut tables: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
    tables.sort_by_key(|(tag, _)| *tag);
    let n = tables.len() as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&n.to_be_bytes());
    let mut search_range = 16u16;
    let mut entry_selector = 0u16;
    while search_range * 2 <= n * 16 {
        search_range *= 2;
        entry_selector += 1;
    }
    let range_shift = n * 16 - search_range;
    out.extend_from_slice(&search_range.to_be_bytes());
    out.extend_from_slice(&entry_selector.to_be_bytes());
    out.extend_from_slice(&range_shift.to_be_bytes());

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

fn pack_ttc(sfnts: &[Vec<u8>]) -> Vec<u8> {
    let header_len = 12 + sfnts.len() * 4;
    let mut out = Vec::new();
    out.extend_from_slice(b"ttcf");
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&(sfnts.len() as u32).to_be_bytes());

    let mut offsets = Vec::with_capacity(sfnts.len());
    let mut cur = header_len;
    for s in sfnts {
        offsets.push(cur as u32);
        cur += (s.len() + 3) & !3;
    }
    for off in &offsets {
        out.extend_from_slice(&off.to_be_bytes());
    }
    for (sfnt, &base_off) in sfnts.iter().zip(&offsets) {
        let mut adjusted = sfnt.clone();
        let num_tables = u16::from_be_bytes([adjusted[4], adjusted[5]]) as usize;
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            let old = u32::from_be_bytes([
                adjusted[rec + 8],
                adjusted[rec + 9],
                adjusted[rec + 10],
                adjusted[rec + 11],
            ]);
            adjusted[rec + 8..rec + 12].copy_from_slice(&(old + base_off).to_be_bytes());
        }
        out.extend_from_slice(&adjusted);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

fn all_incident_chars() -> Vec<char> {
    let mut chars: Vec<char> = SC_COVERAGE_PROBE.to_vec();
    for s in INCIDENT_STRINGS {
        chars.extend(s.chars());
    }
    chars
}

#[test]
fn sc_coverage_probe_has_24_distinct_canonical_chars() {
    assert_eq!(SC_COVERAGE_PROBE.len(), 24);
    let uniq: BTreeSet<char> = SC_COVERAGE_PROBE.iter().copied().collect();
    assert_eq!(uniq.len(), 24);
    for ch in ['这', '们', '鲷', '邋', '遢', '骤'] {
        assert!(SC_COVERAGE_PROBE.contains(&ch), "missing probe char {ch}");
    }
}

#[test]
fn sc_probe_accepts_full_sc_and_rejects_subsetted_jp_ascii_and_bad_bytes() {
    let full_sc = build_synthetic_ttf("FullSC", &all_incident_chars(), 500, 1000, None);
    assert!(font_bytes_supports_sc(&full_sc));
    assert!(font_bytes_face_supports_sc(&full_sc, 0));

    // Subsetted SC: covers the 20 common SC probe chars + 鱼烧 + 骤, missing 鲷 (U+9CB7) and 邋 (U+908B).
    let mut subset_chars: Vec<char> = SC_COVERAGE_PROBE
        .iter()
        .copied()
        .filter(|&c| c != '鲷' && c != '邋')
        .collect();
    subset_chars.extend(['鱼', '烧']);
    let subset_sc = build_synthetic_ttf("SubsetSC", &subset_chars, 500, 1000, None);
    assert!(!font_bytes_supports_sc(&subset_sc));
    assert!(!font_bytes_face_supports_sc(&subset_sc, 0));

    // Missing ANY single one of the 24 probe chars must fail.
    for &omit in SC_COVERAGE_PROBE {
        let partial: Vec<char> = SC_COVERAGE_PROBE
            .iter()
            .copied()
            .filter(|&c| c != omit)
            .collect();
        let bytes = build_synthetic_ttf("PartialSC", &partial, 500, 1000, None);
        assert!(
            !font_bytes_supports_sc(&bytes),
            "omitting U+{:04X} ({omit}) must fail SC coverage probe",
            omit as u32
        );
    }

    // JP-only font (kana + JIS kanji, no simplified probe chars).
    let jp_chars: Vec<char> = "あいうえおアイウエオ日本語漢字学校".chars().collect();
    let jp_only = build_synthetic_ttf("JPOnly", &jp_chars, 500, 1000, None);
    assert!(!font_bytes_supports_sc(&jp_only));

    // ASCII-only font.
    let ascii_chars: Vec<char> = (b' '..=b'~').map(char::from).collect();
    let ascii_only = build_synthetic_ttf("AsciiOnly", &ascii_chars, 500, 1000, None);
    assert!(!font_bytes_supports_sc(&ascii_only));

    // Malformed / empty bytes must return false without panicking.
    assert!(!font_bytes_supports_sc(&[]));
    assert!(!font_bytes_supports_sc(&[0u8; 64]));
    assert!(!font_bytes_face_supports_sc(&full_sc, 99));
}

#[test]
fn ttc_and_font_source_check_sc_coverage_per_face_id() {
    let jp_chars: Vec<char> = "あいうえお日本語".chars().collect();
    let jp_sfnt = build_synthetic_ttf("TtcJP", &jp_chars, 400, 1000, None);
    let sc_sfnt = build_synthetic_ttf("TtcSC", &all_incident_chars(), 600, 1000, None);
    let ttc = pack_ttc(&[jp_sfnt, sc_sfnt]);

    assert!(!font_bytes_face_supports_sc(&ttc, 0));
    assert!(font_bytes_face_supports_sc(&ttc, 1));
    assert!(font_bytes_supports_sc(&ttc));

    let source = FontSource::from_bytes(ttc, FaceOrigin::Embedded).expect("valid ttc");
    let jp_face = source.find_family("TtcJP").expect("TtcJP face");
    let sc_face = source.find_family("TtcSC").expect("TtcSC face");
    assert!(!source.face_supports_sc(jp_face));
    assert!(source.face_supports_sc(sc_face));
    // Repeat calls hit cache and produce identical results.
    assert!(!source.face_supports_sc(jp_face));
    assert!(source.face_supports_sc(sc_face));
}

#[test]
fn preferred_fallback_fills_rare_glyph_missing_from_full_sc_game_font() {
    // Primary full-SC game font covers all 24 SC probe chars (narrow 260-unit glyph),
    // but omits rare glyph '饕' (U+9955).
    let game_sc = build_synthetic_ttf("GameSC", SC_COVERAGE_PROBE, 260, 1000, None);
    // Distractor font alphabetically BEFORE HostCJK that also has '饕' with 320-unit glyph.
    let distractor = build_synthetic_ttf("AAA_Other", &['饕'], 320, 1000, None);
    // Host CJK fallback font has '饕' with wide 700-unit glyph.
    let mut host_chars = all_incident_chars();
    host_chars.push('饕');
    let host_cjk = build_synthetic_ttf("ZZZ_HostCJK", &host_chars, 700, 1000, None);

    let source = FontSource::from_bytes_list(&[host_cjk, distractor, game_sc], FaceOrigin::Embedded)
        .expect("multi-font source");
    let game_face = source.find_family("GameSC").unwrap();
    let host_face = source.find_family("ZZZ_HostCJK").unwrap();
    assert!(source.face_supports_sc(game_face));
    assert!(source.face_supports_sc(host_face));

    let mut renderer = FontRenderer::new(source, CacheLimits::default());
    renderer.set_fallback(true);
    renderer.set_preferred_fallback(Some(host_face));

    let mut style = TextStyle::engine_default(game_face);
    style.sx = 32;
    style.sy = 32;

    // Present in GameSC -> rendered with GameSC's narrow outline.
    let from_primary = renderer.render_glyph('鲷', &style, StylePolicy::Strict).unwrap();
    // Missing in GameSC -> falls back to preferred HostCJK (wide outline), NOT AAA_Other!
    let from_fallback = renderer.render_glyph('饕', &style, StylePolicy::Strict).unwrap();
    assert!(
        from_fallback.width > from_primary.width + 6,
        "expected wide HostCJK fallback glyph (got primary={} fallback={})",
        from_primary.width,
        from_fallback.width
    );
    assert!(from_primary.alpha_mass() > 0 && from_fallback.alpha_mass() > 0);
}

#[test]
fn incident_anomaly_strings_rasterize_cleanly_at_pinned_regular_wght_400() {
    let chars = all_incident_chars();
    // Static baseline at thin width (200 units, equivalent to wght=100 unpinned).
    let thin_static = build_synthetic_ttf("StaticThin", &chars, 200, 1000, None);
    // Variable font whose default wght=100 is thin (200 units) and expands +640 units
    // by wght=900, so pinning wght=400.0 expands width by +240 units -> 440 units!
    let vf_bytes = build_synthetic_ttf("HostCJKVF", &chars, 200, 1000, Some(640));

    assert!(font_bytes_supports_sc(&vf_bytes));

    let thin_src = FontSource::from_bytes(thin_static, FaceOrigin::Embedded).unwrap();
    let vf_src = FontSource::from_bytes(vf_bytes, FaceOrigin::Embedded).unwrap();
    let thin_face = thin_src.find_family("StaticThin").unwrap();
    let vf_face = vf_src.find_family("HostCJKVF").unwrap();
    assert!(vf_src.face_supports_sc(vf_face));

    let mut rasterizer = Rasterizer::new();
    let params = RasterParams::new(32, 32);
    let mut seen: BTreeMap<char, (u32, u64)> = BTreeMap::new();

    for &text in INCIDENT_STRINGS {
        for ch in text.chars() {
            let vf_bmp = rasterizer
                .rasterize(&vf_src, vf_face, ch, params)
                .unwrap_or_else(|e| panic!("failed to rasterize {ch:?} in {text:?}: {e}"));
            let thin_bmp = rasterizer
                .rasterize(&thin_src, thin_face, ch, params)
                .unwrap();

            let vf_mass: u64 = vf_bmp.coverage.iter().map(|&v| u64::from(v)).sum();
            let thin_mass: u64 = thin_bmp.coverage.iter().map(|&v| u64::from(v)).sum();

            assert!(
                vf_bmp.width > 0 && vf_bmp.height > 0 && vf_mass > 0,
                "incident char {ch:?} in {text:?} must produce non-empty bitmap"
            );
            assert!(
                vf_bmp.width > thin_bmp.width && vf_mass > thin_mass,
                "variable font char {ch:?} must be pinned to regular wght=400 (wider/heavier than thin wght=100): vf={}x{} (mass={vf_mass}) vs thin={}x{} (mass={thin_mass})",
                vf_bmp.width,
                vf_bmp.height,
                thin_bmp.width,
                thin_bmp.height
            );
            seen.insert(ch, (vf_bmp.width, vf_mass));
        }
    }
    assert!(seen.contains_key(&'鲷'));
    assert!(seen.contains_key(&'邋'));
    assert!(seen.contains_key(&'遢'));
    assert!(seen.contains_key(&'『'));
    assert!(seen.contains_key(&'【'));
}
