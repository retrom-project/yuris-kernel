//! End-to-end `yu-engine` verification of SC font coverage probing under
//! `RTXTTHK1` `font_priority`, preserving:
//! (a) Full-SC game-bundled / injected TTF/OTF fonts as primary (with `HostFont(0)` fallback)
//! (b) Rejection of subsetted SC game fonts missing `鲷` (U+9CB7) / `邋` (U+908B) -> `HostFont(0)`
//! (c) Rejection of JP-only and ASCII-only game fonts -> `HostFont(0)`
//! (d) ERIS bitmap CG font routing (`es.BT.FONT.CG.DRAW.SET` / `es.FONT.CG.DRAW.SET` -> TTF)
//! (e) Precedence of explicit `--font-lock` and `hook.ini` `apply_patch_font`
//! (f) Clean non-empty rasterization at regular weight (`wght=400.0`) for all incident strings

#[path = "../../yu-rt/tests/support/mod.rs"]
mod support;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use support::{ex, GroupSpec, ProjectBuilder};
use yu_engine::engine::{Backend, Engine, EngineOptions, FontChoice};
use yu_engine::project::Project;
use yu_font::SC_COVERAGE_PROBE;
use yu_rt::TextHook;
use yu_vfs::{DataSource, EntryKind, LookupKey, MemSource};

const INCIDENT_STRINGS: &[&str] = &[
    "鲷鱼烧",
    "邋遢",
    "【Retrom外置简中】ONScripter-Yuri",
    "『你从以前起就有一位未婚妻。』",
    "「…欢迎光临星象馆」",
];

fn op(b: &ProjectBuilder, name: &str) -> u8 {
    b.commands
        .iter()
        .position(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("missing command {name}")) as u8
}

fn enable_font_and_cgact_params(b: &mut ProjectBuilder) {
    for (name, params) in &mut b.commands {
        if *name == "FONT" {
            *params = vec![
                ("BNO", 0, 0),
                ("NO", 0, 0),
                ("NAME", 1, 0),
                ("ANTIALIASING", 0, 0),
                ("COLOR", 0, 0),
                ("COLOR2", 0, 0),
                ("GRADATION", 0, 0),
                ("ROTATION", 0, 0),
                ("DRAWMODE", 0, 0),
                ("SX", 0, 0),
                ("SY", 0, 0),
                ("BOLD", 0, 0),
            ];
        } else if *name == "CGACT" {
            *params = vec![
                ("ID", 1, 0),
                ("TEXT", 0, 0),
                ("SET", 0, 0),
                ("SETSTR", 1, 0),
                ("X", 0, 0),
                ("Y", 0, 0),
            ];
        }
    }
}

fn materialize(src: &MemSource, dir: &Path) {
    fn walk(src: &MemSource, key: &LookupKey, dir: &Path) {
        for entry in src.list(key).expect("list") {
            let mut raw = key.as_bytes().to_vec();
            if !raw.is_empty() {
                raw.push(b'/');
            }
            raw.extend_from_slice(&entry.name);
            let child_key = LookupKey::new(&raw, src.codec()).expect("child key");
            let child = dir.join(String::from_utf8_lossy(&entry.name).as_ref());
            match entry.kind {
                EntryKind::Dir => {
                    std::fs::create_dir_all(&child).expect("mkdir");
                    walk(src, &child_key, &child);
                }
                EntryKind::File => {
                    std::fs::write(&child, src.open(&child_key).expect("read")).expect("write");
                }
            }
        }
    }
    std::fs::create_dir_all(dir).expect("root");
    walk(src, &LookupKey::root(), dir);
}

fn temp_root(tag: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp/font-priority-sc")
        .join(format!("pid{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    root
}

fn build_synthetic_ttf(
    family: &str,
    chars: &[char],
    rect_width: i16,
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
    let x0: i16 = 60;
    let x1: i16 = x0 + rect_width.max(40);
    let y0: i16 = 40;
    let y1: i16 = 760;

    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[16..18].copy_from_slice(&0x000Bu16.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[40..42].copy_from_slice(&1000i16.to_be_bytes());
    head[42..44].copy_from_slice(&880i16.to_be_bytes());
    head[50..52].copy_from_slice(&1i16.to_be_bytes());

    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&880i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-120i16).to_be_bytes());
    hhea[10..12].copy_from_slice(&1000u16.to_be_bytes());
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    maxp[6..8].copy_from_slice(&4u16.to_be_bytes());
    maxp[8..10].copy_from_slice(&1u16.to_be_bytes());

    let mut os2 = vec![0u8; 96];
    os2[0..2].copy_from_slice(&4u16.to_be_bytes());
    os2[2..4].copy_from_slice(&1000u16.to_be_bytes());
    os2[4..6].copy_from_slice(&400u16.to_be_bytes());
    os2[6..8].copy_from_slice(&5u16.to_be_bytes());
    os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes());
    os2[68..70].copy_from_slice(&880i16.to_be_bytes());
    os2[70..72].copy_from_slice(&(-120i16).to_be_bytes());
    os2[74..76].copy_from_slice(&880u16.to_be_bytes());
    os2[76..78].copy_from_slice(&120u16.to_be_bytes());

    let mut post = vec![0u8; 32];
    post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());

    let utf16: Vec<u8> = family
        .encode_utf16()
        .flat_map(u16::to_be_bytes)
        .collect();
    let name = {
        let entries: Vec<(u16, u16, u16, u16, Vec<u8>)> = vec![
            (1, 0, 0, 1, family.as_bytes().to_vec()),
            (1, 0, 0, 2, b"Regular".to_vec()),
            (1, 0, 0, 4, family.as_bytes().to_vec()),
            (1, 0, 0, 6, family.as_bytes().to_vec()),
            (3, 1, 0x0409, 1, utf16.clone()),
            (3, 1, 0x0409, 2, "Regular".encode_utf16().flat_map(u16::to_be_bytes).collect()),
            (3, 1, 0x0409, 4, utf16.clone()),
            (3, 1, 0x0409, 6, utf16),
        ];
        let count = entries.len() as u16;
        let mut t = Vec::new();
        t.extend_from_slice(&0u16.to_be_bytes());
        t.extend_from_slice(&count.to_be_bytes());
        t.extend_from_slice(&(6u16 + count * 12).to_be_bytes());
        let mut storage = Vec::new();
        for (p, e, l, id, b) in entries {
            let off = storage.len() as u16;
            storage.extend_from_slice(&b);
            t.extend_from_slice(&p.to_be_bytes());
            t.extend_from_slice(&e.to_be_bytes());
            t.extend_from_slice(&l.to_be_bytes());
            t.extend_from_slice(&id.to_be_bytes());
            t.extend_from_slice(&(b.len() as u16).to_be_bytes());
            t.extend_from_slice(&off.to_be_bytes());
        }
        t.extend_from_slice(&storage);
        t
    };

    let mut segs: Vec<(u16, u16, i16)> = Vec::new();
    let mut i = 0;
    while i < unique.len() {
        let start = unique[i] as u16;
        let gid = (i + 1) as i32;
        let mut end = start;
        while i + 1 < unique.len() && (unique[i + 1] as u16) == end.wrapping_add(1) {
            i += 1;
            end = unique[i] as u16;
        }
        segs.push((start, end, (gid - i32::from(start)) as i16));
        i += 1;
    }
    segs.push((0xFFFF, 0xFFFF, 1));
    let sc = segs.len() as u16;
    let sc_x2 = sc * 2;
    let mut sr = 2u16;
    let mut es = 0u16;
    while sr * 2 <= sc_x2 {
        sr *= 2;
        es += 1;
    }
    let mut sub = Vec::new();
    sub.extend_from_slice(&4u16.to_be_bytes());
    sub.extend_from_slice(&(16u16 + sc * 8).to_be_bytes());
    sub.extend_from_slice(&0u16.to_be_bytes());
    sub.extend_from_slice(&sc_x2.to_be_bytes());
    sub.extend_from_slice(&sr.to_be_bytes());
    sub.extend_from_slice(&es.to_be_bytes());
    sub.extend_from_slice(&(sc_x2 - sr).to_be_bytes());
    for &(_, e, _) in &segs {
        sub.extend_from_slice(&e.to_be_bytes());
    }
    sub.extend_from_slice(&0u16.to_be_bytes());
    for &(s, _, _) in &segs {
        sub.extend_from_slice(&s.to_be_bytes());
    }
    for &(_, _, d) in &segs {
        sub.extend_from_slice(&d.to_be_bytes());
    }
    for _ in &segs {
        sub.extend_from_slice(&0u16.to_be_bytes());
    }
    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&3u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&12u32.to_be_bytes());
    cmap.extend_from_slice(&sub);

    let mut hmtx = Vec::new();
    for _ in 0..num_glyphs {
        hmtx.extend_from_slice(&1000u16.to_be_bytes());
        hmtx.extend_from_slice(&x0.to_be_bytes());
    }

    let mut rect = Vec::new();
    rect.extend_from_slice(&1i16.to_be_bytes());
    rect.extend_from_slice(&x0.to_be_bytes());
    rect.extend_from_slice(&y0.to_be_bytes());
    rect.extend_from_slice(&x1.to_be_bytes());
    rect.extend_from_slice(&y1.to_be_bytes());
    rect.extend_from_slice(&3u16.to_be_bytes());
    rect.extend_from_slice(&0u16.to_be_bytes());
    rect.extend_from_slice(&[0x01; 4]);
    for dx in [x0, 0, x1 - x0, 0] {
        rect.extend_from_slice(&dx.to_be_bytes());
    }
    for dy in [y0, y1 - y0, 0, -(y1 - y0)] {
        rect.extend_from_slice(&dy.to_be_bytes());
    }
    while rect.len() % 4 != 0 {
        rect.push(0);
    }
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    loca.extend_from_slice(&0u32.to_be_bytes());
    for _ in 1..num_glyphs {
        loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());
        glyf.extend_from_slice(&rect);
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
        let mut fvar = Vec::with_capacity(36);
        fvar.extend_from_slice(&1u16.to_be_bytes());
        fvar.extend_from_slice(&0u16.to_be_bytes());
        fvar.extend_from_slice(&16u16.to_be_bytes());
        fvar.extend_from_slice(&2u16.to_be_bytes());
        fvar.extend_from_slice(&1u16.to_be_bytes());
        fvar.extend_from_slice(&20u16.to_be_bytes());
        fvar.extend_from_slice(&0u16.to_be_bytes());
        fvar.extend_from_slice(&8u16.to_be_bytes());
        fvar.extend_from_slice(b"wght");
        fvar.extend_from_slice(&(100i32 << 16).to_be_bytes());
        fvar.extend_from_slice(&(100i32 << 16).to_be_bytes());
        fvar.extend_from_slice(&(900i32 << 16).to_be_bytes());
        fvar.extend_from_slice(&0u16.to_be_bytes());
        fvar.extend_from_slice(&256u16.to_be_bytes());
        tables.push((*b"fvar", fvar));

        let mut serial = Vec::new();
        serial.push(0x40 | 7);
        for dx in [0i16, 0, delta_x, delta_x, 0, 0, 0, 0] {
            serial.extend_from_slice(&dx.to_be_bytes());
        }
        serial.push(0x80 | 7);
        let mut gvd = Vec::new();
        gvd.extend_from_slice(&(0x8000u16 | 1u16).to_be_bytes());
        gvd.extend_from_slice(&8u16.to_be_bytes());
        gvd.extend_from_slice(&(serial.len() as u16).to_be_bytes());
        gvd.extend_from_slice(&0u16.to_be_bytes());
        gvd.push(0x00);
        gvd.extend_from_slice(&serial);
        while gvd.len() % 4 != 0 {
            gvd.push(0);
        }

        let offsets_len = (num_glyphs as usize + 1) * 4;
        let shared_tuples_offset = 20u32 + offsets_len as u32;
        let data_array_offset = (shared_tuples_offset + 2 + 3) & !3;
        let mut gvar = Vec::new();
        gvar.extend_from_slice(&1u16.to_be_bytes());
        gvar.extend_from_slice(&0u16.to_be_bytes());
        gvar.extend_from_slice(&1u16.to_be_bytes());
        gvar.extend_from_slice(&1u16.to_be_bytes());
        gvar.extend_from_slice(&shared_tuples_offset.to_be_bytes());
        gvar.extend_from_slice(&num_glyphs.to_be_bytes());
        gvar.extend_from_slice(&1u16.to_be_bytes());
        gvar.extend_from_slice(&data_array_offset.to_be_bytes());
        gvar.extend_from_slice(&0u32.to_be_bytes());
        gvar.extend_from_slice(&0u32.to_be_bytes());
        let mut cursor = 0u32;
        for _ in 1..num_glyphs {
            cursor += gvd.len() as u32;
            gvar.extend_from_slice(&cursor.to_be_bytes());
        }
        gvar.extend_from_slice(&0x4000u16.to_be_bytes());
        while gvar.len() < data_array_offset as usize {
            gvar.push(0);
        }
        for _ in 1..num_glyphs {
            gvar.extend_from_slice(&gvd);
        }
        tables.push((*b"gvar", gvar));
    }

    tables.sort_by_key(|(tag, _)| *tag);
    let n = tables.len() as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    let mut off = 12usize + tables.len() * 16;
    for (tag, data) in &tables {
        out.extend_from_slice(tag);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(off as u32).to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        off += (data.len() + 3) & !3;
    }
    for (_, data) in &tables {
        out.extend_from_slice(data);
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
    chars.push(' ');
    chars.push('饕'); // Extra rare glyph present only in HostFont(0) for fallback check.
    chars
}

fn count_lit_pixels(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4)
        .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        .count()
}

fn build_cgact_text_project(requested_font: &str, original_text: &str) -> ProjectBuilder {
    let mut b = ProjectBuilder::new();
    enable_font_and_cgact_params(&mut b);
    let op_cg = op(&b, "CG");
    let op_font = op(&b, "FONT");
    let op_cgact = op(&b, "CGACT");
    let op_end = op(&b, "END");

    b.labels = vec![("SYSTEM_START", 0, 0, 0)];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // Create 640x80 black canvas layer MSG.
        GroupSpec::new(op_cg)
            .window(0, ex::s("MSG"))
            .window(2, ex::s(""))
            .window(3, ex::i32_(640))
            .window(4, ex::i32_(80)),
        // FONT[NAME=requested_font SX=24 SY=24 COLOR=0xFFFFFF DRAWMODE=1]
        GroupSpec::new(op_font)
            .window(2, ex::s(requested_font))
            .window(4, ex::i32_(0x00FF_FFFF))
            .window(8, ex::i32_(1))
            .window(9, ex::i32_(24))
            .window(10, ex::i32_(24)),
        // CGACT[ID="MSG" TEXT=1 SET=0 SETSTR=original_text X=10 Y=10]
        GroupSpec::new(op_cgact)
            .window(0, ex::s("MSG"))
            .window(1, ex::i32_(1))
            .window(2, ex::i32_(0))
            .window(3, ex::s(original_text))
            .window(4, ex::i32_(10))
            .window(5, ex::i32_(10)),
        GroupSpec::new(op_end),
    ]];
    b
}

#[test]
fn font_priority_preserves_full_sc_game_font_and_rejects_subset_jp_ascii_fonts() {
    // HostFont(0): full SC + all incident chars + rare '饕', wide 720-unit glyphs (VF pinned to wght=400).
    let host_cjk = build_synthetic_ttf("HostCJKVF", &all_incident_chars(), 240, Some(1280));
    // (a) Full-SC game font: covers all 24 SC probe chars + 鱼烧 + 『你从以前起就有一位未婚妻。』 + space
    //     with narrow 220-unit glyphs so rendered ink pixel count clearly distinguishes it from HostCJKVF.
    let mut full_sc_chars: Vec<char> = SC_COVERAGE_PROBE.to_vec();
    full_sc_chars.extend(" 鱼烧『你从以前起就有一位未婚妻。』".chars());
    let game_full_sc = build_synthetic_ttf("SourceHanGameSC", &full_sc_chars, 220, None);
    // (b) Subsetted SC game font: covers 22 SC probe chars + 鱼烧, missing 鲷 (U+9CB7) and 邋 (U+908B).
    let mut subset_chars: Vec<char> = SC_COVERAGE_PROBE
        .iter()
        .copied()
        .filter(|&c| c != '鲷' && c != '邋')
        .collect();
    subset_chars.extend("鱼烧".chars());
    let game_subset_sc = build_synthetic_ttf("SubsetGameCN", &subset_chars, 220, None);
    // (c) JP-only and ASCII-only game fonts.
    let jp_chars: Vec<char> = "あいうえおアイウエオ日本語漢字".chars().collect();
    let game_jp = build_synthetic_ttf("GameJPFont", &jp_chars, 220, None);
    let ascii_chars: Vec<char> = (b' '..=b'~').map(char::from).collect();
    let game_ascii = build_synthetic_ttf("GameAsciiFont", &ascii_chars, 220, None);

    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[],
        &[],
        &[("SRC_LINE", "鲷鱼烧 邋遢 『你从以前起就有一位未婚妻。』")],
    ))
    .expect("valid hook");

    let run_case = |tag: &str, requested_font: &str, bundle_in_dir: Option<(&str, &[u8])>, extra_font_bytes: &[&[u8]]| -> (String, usize, usize, usize) {
        let root = temp_root(tag);
        let builder = build_cgact_text_project(requested_font, "SRC_LINE");
        materialize(&builder.build(), &root.join("data"));
        if let Some((filename, bytes)) = bundle_in_dir {
            std::fs::create_dir_all(root.join("fonts")).unwrap();
            std::fs::write(root.join("fonts").join(filename), bytes).unwrap();
        }
        let mut font_bytes = vec![host_cjk.clone()];
        for b in extra_font_bytes {
            font_bytes.push((*b).to_vec());
        }
        let project = Project::discover(&root, None).expect("project");
        let mut engine = Engine::new(
            project,
            EngineOptions {
                entry: "SYSTEM_START".to_string(),
                backend: Backend::Soft,
                os_sound: false,
                save_root: Some(root.join("save")),
                font_bytes,
                font: FontChoice::Script,
                font_lock: false,
                text_hook: Some(hook.clone()),
                ..EngineOptions::default()
            },
        )
        .expect("engine");
        assert_eq!(engine.forced_font(), None, "{tag}: SC priority must not hard-lock");
        assert_eq!(engine.default_font(), Some("HostCJKVF"), "{tag}");
        assert!(engine.require_sc_coverage(), "{tag}");

        let resolved = engine
            .resolved_font_family(Some(requested_font.as_bytes()))
            .expect("resolved family");
        let rendered = engine.tick().expect("tick");
        let report = engine.render_report().expect("report");
        let lit = count_lit_pixels(&rendered.surface.rgba);
        let glyphs = report.text_glyphs;
        let missing = report.text_missing;
        let _ = std::fs::remove_dir_all(&root);
        (resolved, glyphs, missing, lit)
    };

    // Baseline: requesting HostCJKVF directly (wide wght=400 glyphs).
    let (host_family, host_glyphs, host_missing, host_lit) =
        run_case("baseline-host", "HostCJKVF", None, &[]);
    assert_eq!(host_family, "HostCJKVF");
    assert_eq!(host_missing, 0);
    assert!(host_glyphs >= 18);
    assert!(host_lit > 0);

    // (a1) Full-SC game font bundled in `<project>/fonts/`: preserved as primary!
    let (sc_dir_family, sc_dir_glyphs, sc_dir_missing, sc_dir_lit) = run_case(
        "full-sc-dir",
        "SourceHanGameSC",
        Some(("SourceHanGameSC.ttf", &game_full_sc)),
        &[],
    );
    assert_eq!(sc_dir_family, "SourceHanGameSC");
    assert_eq!(sc_dir_missing, 0);
    assert_eq!(sc_dir_glyphs, host_glyphs);
    assert!(sc_dir_lit > 0);
    // Narrow 220-unit SourceHanGameSC must visibly differ in ink mass from wide HostCJKVF.
    assert!(
        sc_dir_lit < host_lit,
        "full-SC game font pixels ({sc_dir_lit}) should reflect narrow game glyphs, not HostCJKVF ({host_lit})"
    );

    // (a2) Full-SC game font injected via `opts.font_bytes[1]`: also preserved as primary!
    let (sc_inj_family, sc_inj_glyphs, sc_inj_missing, sc_inj_lit) = run_case(
        "full-sc-injected",
        "SourceHanGameSC",
        None,
        &[&game_full_sc],
    );
    assert_eq!(sc_inj_family, "SourceHanGameSC");
    assert_eq!(sc_inj_missing, 0);
    assert_eq!(sc_inj_glyphs, host_glyphs);
    assert_eq!(sc_inj_lit, sc_dir_lit);

    // (b) Subsetted SC game font (missing 鲷 / 邋): REJECTED, routed to HostFont(0)!
    let (sub_family, sub_glyphs, sub_missing, sub_lit) = run_case(
        "subset-sc",
        "SubsetGameCN",
        Some(("SubsetGameCN.ttf", &game_subset_sc)),
        &[],
    );
    assert_eq!(sub_family, "HostCJKVF");
    assert_eq!(sub_missing, 0);
    assert_eq!(sub_glyphs, host_glyphs);
    assert_eq!(sub_lit, host_lit, "subsetted font must render identically to HostFont(0)");

    // (c1) JP-only game font: REJECTED, routed to HostFont(0)!
    let (jp_family, jp_glyphs, jp_missing, jp_lit) = run_case(
        "jp-only",
        "GameJPFont",
        Some(("GameJPFont.ttf", &game_jp)),
        &[],
    );
    assert_eq!(jp_family, "HostCJKVF");
    assert_eq!(jp_missing, 0);
    assert_eq!(jp_glyphs, host_glyphs);
    assert_eq!(jp_lit, host_lit);

    // (c2) ASCII-only game font: REJECTED, routed to HostFont(0)!
    let (ascii_family, ascii_glyphs, ascii_missing, ascii_lit) = run_case(
        "ascii-only",
        "GameAsciiFont",
        Some(("GameAsciiFont.ttf", &game_ascii)),
        &[],
    );
    assert_eq!(ascii_family, "HostCJKVF");
    assert_eq!(ascii_missing, 0);
    assert_eq!(ascii_glyphs, host_glyphs);
    assert_eq!(ascii_lit, host_lit);

    // (a3) Rare missing glyph ('饕', absent from SourceHanGameSC, present in HostFont(0))
    // still renders cleanly via HostFont(0) in the fallback chain while SourceHanGameSC stays primary!
    let rare_hook = TextHook::parse(&TextHook::encode(
        true,
        &[],
        &[],
        &[("SRC_RARE", "鲷饕")],
    ))
    .unwrap();
    let root = temp_root("full-sc-rare-fallback");
    let builder = build_cgact_text_project("SourceHanGameSC", "SRC_RARE");
    materialize(&builder.build(), &root.join("data"));
    std::fs::create_dir_all(root.join("fonts")).unwrap();
    std::fs::write(root.join("fonts/SourceHanGameSC.ttf"), &game_full_sc).unwrap();
    let project = Project::discover(&root, None).unwrap();
    let mut engine = Engine::new(
        project,
        EngineOptions {
            entry: "SYSTEM_START".to_string(),
            backend: Backend::Soft,
            os_sound: false,
            save_root: Some(root.join("save")),
            font_bytes: vec![host_cjk],
            text_hook: Some(rare_hook),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        engine.resolved_font_family(Some(b"SourceHanGameSC")).as_deref(),
        Some("SourceHanGameSC")
    );
    let rendered = engine.tick().expect("tick");
    let report = engine.render_report().expect("report");
    assert_eq!(report.text_glyphs, 2);
    assert_eq!(report.text_missing, 0);
    // 1 narrow glyph from SourceHanGameSC (~114 px) + 1 wide fallback glyph from HostCJKVF (~342 px) > 350 px
    let lit = count_lit_pixels(&rendered.surface.rgba);
    assert!(
        lit > 350,
        "expected primary narrow '鲷' + HostFont(0) wide fallback '饕', got {lit} lit px"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn eris_bitmap_cg_font_still_routes_to_paired_ttf_under_font_priority() {
    let host_cjk = build_synthetic_ttf("HostCJKVF", &all_incident_chars(), 360, Some(960));
    let mut b = ProjectBuilder::new();
    enable_font_and_cgact_params(&mut b);
    let op_cg = op(&b, "CG");
    let op_font = op(&b, "FONT");
    let op_cgact = op(&b, "CGACT");
    let op_gosub = op(&b, "GOSUB");
    let op_return = op(&b, "RETURN");
    let op_end = op(&b, "END");

    b.labels = vec![
        ("SYSTEM_START", 0, 0, 0),
        ("es.BT.FONT.CG.DRAW.SET", 4, 0, 0),
        ("es.FONT.CG.DRAW.SET", 5, 0, 0),
        ("es.BT.FONT.DRAW.SET", 6, 0, 0),
        ("es.FONT.DRAW.SET", 9, 0, 0),
    ];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // 0: Create canvas layer MSG
        GroupSpec::new(op_cg)
            .window(0, ex::s("MSG"))
            .window(2, ex::s(""))
            .window(3, ex::i32_(400))
            .window(4, ex::i32_(80)),
        // 1: GOSUB es.BT.FONT.CG.DRAW.SET("MSG", 0, "SRC_BT")
        GroupSpec::new(op_gosub)
            .window(0, ex::s("es.BT.FONT.CG.DRAW.SET"))
            .window(33, ex::s("MSG"))
            .window(2, ex::i8_(0))
            .window(35, ex::s("SRC_BT")),
        // 2: GOSUB es.FONT.CG.DRAW.SET("MSG", "", "SRC_FT")
        GroupSpec::new(op_gosub)
            .window(0, ex::s("es.FONT.CG.DRAW.SET"))
            .window(33, ex::s("MSG"))
            .window(34, ex::s(""))
            .window(35, ex::s("SRC_FT")),
        // 3: END
        GroupSpec::new(op_end),
        // 4: es.BT.FONT.CG.DRAW.SET (bitmap CG path -> draws NOTHING, returns immediately)
        GroupSpec::new(op_return),
        // 5: es.FONT.CG.DRAW.SET (bitmap CG path -> draws NOTHING, returns immediately)
        GroupSpec::new(op_return),
        // 6..=8: es.BT.FONT.DRAW.SET (paired TTF path -> draws "鲷鱼烧")
        GroupSpec::new(op_font)
            .window(4, ex::i32_(0x00FF_FFFF))
            .window(8, ex::i32_(1))
            .window(9, ex::i32_(24))
            .window(10, ex::i32_(24)),
        GroupSpec::new(op_cgact)
            .window(0, ex::s("MSG"))
            .window(1, ex::i32_(1))
            .window(2, ex::i32_(0))
            .window(3, ex::s("SRC_BT"))
            .window(4, ex::i32_(10))
            .window(5, ex::i32_(10)),
        GroupSpec::new(op_return),
        // 9..=11: es.FONT.DRAW.SET (paired TTF path -> draws "邋遢")
        GroupSpec::new(op_font)
            .window(4, ex::i32_(0x00FF_FFFF))
            .window(8, ex::i32_(1))
            .window(9, ex::i32_(24))
            .window(10, ex::i32_(24)),
        GroupSpec::new(op_cgact)
            .window(0, ex::s("MSG"))
            .window(1, ex::i32_(1))
            .window(2, ex::i32_(0))
            .window(3, ex::s("SRC_FT"))
            .window(4, ex::i32_(10))
            .window(5, ex::i32_(42)),
        GroupSpec::new(op_return),
    ]];

    let root = temp_root("eris-cg-routing");
    materialize(&b.build(), &root.join("data"));
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[],
        &[],
        &[("SRC_BT", "鲷鱼烧"), ("SRC_FT", "邋遢")],
    ))
    .unwrap();
    let project = Project::discover(&root, None).unwrap();
    let mut engine = Engine::new(
        project,
        EngineOptions {
            entry: "SYSTEM_START".to_string(),
            backend: Backend::Soft,
            os_sound: false,
            save_root: Some(root.join("save")),
            font_bytes: vec![host_cjk],
            text_hook: Some(hook),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let rendered = engine.tick().expect("tick");
    let report = engine.render_report().expect("report");
    assert_eq!(
        report.text_glyphs, 5,
        "both ERIS CG bitmap calls must redirect to paired TTF routines and render all 5 chars (鲷鱼烧 + 邋遢)"
    );
    assert_eq!(report.text_missing, 0);
    assert!(count_lit_pixels(&rendered.surface.rgba) > 0);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn patch_font_and_explicit_font_lock_keep_precedence_over_text_hook_font_priority() {
    let host_cjk = build_synthetic_ttf("HostCJKVF", &all_incident_chars(), 360, Some(960));
    let full_sc = build_synthetic_ttf("GameFullSC", &all_incident_chars(), 240, None);
    let patch_ttf = build_synthetic_ttf("CarrierPatchFont", &['A', 'B', 'C'], 300, None);
    let hook = TextHook::parse(&TextHook::encode(true, &[], &[], &[])).unwrap();

    // 1. hook.ini carrier patch font must STILL win and hard-lock even with font_priority=true.
    let root = temp_root("patch-precedence");
    let builder = build_cgact_text_project("GameFullSC", "ABC");
    materialize(&builder.build(), &root.join("data"));
    std::fs::create_dir_all(root.join("fonts")).unwrap();
    std::fs::write(root.join("fonts/GameFullSC.ttf"), &full_sc).unwrap();
    std::fs::write(root.join("carrier.ttf"), &patch_ttf).unwrap();
    std::fs::write(
        root.join("hook.ini"),
        "[FONT]\nFONTNAME=CarrierPatchFont\nFONTFILENAME=carrier.ttf\n",
    )
    .unwrap();

    let project = Project::discover(&root, None).unwrap();
    let mut engine = Engine::new(
        project,
        EngineOptions {
            entry: "SYSTEM_START".to_string(),
            backend: Backend::Soft,
            os_sound: false,
            save_root: Some(root.join("save")),
            font_bytes: vec![host_cjk.clone()],
            text_hook: Some(hook.clone()),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(engine.forced_font(), Some("CarrierPatchFont"));
    assert!(!engine.require_sc_coverage());
    assert_eq!(
        engine.resolved_font_family(Some(b"GameFullSC")).as_deref(),
        Some("CarrierPatchFont")
    );
    let _ = std::fs::remove_dir_all(&root);

    // 2. Explicit --font-lock (font_lock: true) must STILL hard-lock unconditionally.
    let root2 = temp_root("explicit-lock-precedence");
    materialize(&builder.build(), &root2.join("data"));
    std::fs::create_dir_all(root2.join("fonts")).unwrap();
    std::fs::write(root2.join("fonts/GameFullSC.ttf"), &full_sc).unwrap();

    let project2 = Project::discover(&root2, None).unwrap();
    let mut engine2 = Engine::new(
        project2,
        EngineOptions {
            entry: "SYSTEM_START".to_string(),
            backend: Backend::Soft,
            os_sound: false,
            save_root: Some(root2.join("save")),
            font_bytes: vec![host_cjk],
            font: FontChoice::HostFont(0),
            font_lock: true,
            text_hook: Some(hook),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(engine2.forced_font(), Some("HostCJKVF"));
    assert!(!engine2.require_sc_coverage());
    assert_eq!(
        engine2.resolved_font_family(Some(b"GameFullSC")).as_deref(),
        Some("HostCJKVF")
    );
    let _ = std::fs::remove_dir_all(&root2);
}

#[test]
fn incident_anomaly_strings_render_cleanly_through_engine_at_regular_wght_400() {
    let chars = all_incident_chars();
    let thin_static = build_synthetic_ttf("StaticThin", &chars, 200, None);
    let host_vf = build_synthetic_ttf("HostCJKVF", &chars, 200, Some(640));

    for (idx, &target) in INCIDENT_STRINGS.iter().enumerate() {
        let hook = TextHook::parse(&TextHook::encode(
            true,
            &[],
            &[],
            &[("SRC_INCIDENT", target)],
        ))
        .unwrap();

        let render_with = |tag: &str, font_bytes: Vec<u8>| -> (usize, usize, usize) {
            let root = temp_root(tag);
            let builder = build_cgact_text_project("NonExistentJPFont", "SRC_INCIDENT");
            materialize(&builder.build(), &root.join("data"));
            let project = Project::discover(&root, None).unwrap();
            let mut engine = Engine::new(
                project,
                EngineOptions {
                    entry: "SYSTEM_START".to_string(),
                    backend: Backend::Soft,
                    os_sound: false,
                    save_root: Some(root.join("save")),
                    font_bytes: vec![font_bytes],
                    text_hook: Some(hook.clone()),
                    ..EngineOptions::default()
                },
            )
            .unwrap();
            let rendered = engine.tick().expect("tick");
            let report = engine.render_report().expect("report");
            let lit = count_lit_pixels(&rendered.surface.rgba);
            let res = (report.text_glyphs, report.text_missing, lit);
            let _ = std::fs::remove_dir_all(&root);
            res
        };

        let expected_chars = target.chars().count();
        let (vf_glyphs, vf_missing, vf_lit) =
            render_with(&format!("incident-vf-{idx}"), host_vf.clone());
        let (thin_glyphs, thin_missing, thin_lit) =
            render_with(&format!("incident-thin-{idx}"), thin_static.clone());

        assert_eq!(vf_glyphs, expected_chars, "string {target:?}");
        assert_eq!(vf_missing, 0, "string {target:?}");
        assert_eq!(thin_glyphs, expected_chars, "string {target:?}");
        assert_eq!(thin_missing, 0, "string {target:?}");
        assert!(vf_lit > 0, "string {target:?} must produce non-empty ink");
        assert!(
            vf_lit > thin_lit,
            "string {target:?} must render heavier at pinned wght=400 ({vf_lit} px) than unpinned thin ({thin_lit} px)"
        );
    }
}
