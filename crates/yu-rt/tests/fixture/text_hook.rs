//! Integration tests for Retrom external `RTXTTHK1` TextHook + CP932 TunnelTable
//! across `WORD`, `_` (`op_text_out`), `GOSUB` (0.495 & v555), v555 `TEXT[FILE]`
//! (`rewrite_scenario_lines`), `DIALOG`, and multi-char `CGACT[TEXT=1 SETSTR=...]`.

use super::common::*;
use yu_rt::text_hook::{decode_display_text, extend_display_tunnel};
use yu_rt::{Codec, DisplayConfig, TextHook};

fn cp932(s: &str) -> Vec<u8> {
    Codec::Cp932.encode(s, b"test").expect("valid CP932")
}

fn boot_with_hook(
    b: ProjectBuilder,
    files: &[(&[u8], &[u8])],
    hook: TextHook,
) -> (Vm, DisplayConfig) {
    let mut display = DisplayConfig::default();
    extend_display_tunnel(&mut display, &hook).expect("extend tunnel");
    let mut src = b.build();
    for (path, bytes) in files {
        src.insert(path, bytes.to_vec())
            .expect("insert fixture file");
    }
    let cfg = BootConfig {
        display: display.clone(),
        text_hook: Some(hook),
        ..BootConfig::default()
    };
    let vm = Vm::boot(Box::new(src), cfg).expect("boot");
    (vm, display)
}

#[test]
fn op_word_translates_by_id_by_text_and_speaker_split_with_cp932_tunnel() {
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[("優理", "优理")],
        &[("word:s0:pc0", "按坐标覆盖：我们出发！")],
        &[
            ("おはよう", "早上好，这是简体中文！"),
            ("「元気？」", "「精神还好吗？」"),
        ],
    ))
    .expect("valid hook");

    let mut b = ProjectBuilder::new();
    b.labels = vec![("SYSTEM_START", 0, 0, 0)];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // pc 0: matched by `word:s0:pc0` even though payload also matches by_text.
        GroupSpec::new(OP_WORD).window(0, cp932("おはよう")),
        // pc 1: matched by exact by_text.
        GroupSpec::new(OP_WORD).window(0, cp932("おはよう")),
        // pc 2: matched by splitting 【speaker】 + body.
        GroupSpec::new(OP_WORD).window(0, cp932("【優理】「元気？」")),
        // pc 3: untranslated passes through unchanged.
        GroupSpec::new(OP_WORD).window(0, cp932("未訳テキスト")),
        GroupSpec::new(OP_END),
    ]];

    let (mut vm, display) = boot_with_hook(b, &[], hook);
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let texts: Vec<String> = vm
        .events()
        .iter()
        .filter_map(|e| match e {
            yu_rt::VmEvent::Text { bytes, .. } => Some(decode_display_text(bytes, &display)),
            _ => None,
        })
        .collect();
    assert_eq!(
        texts,
        vec![
            "按坐标覆盖：我们出发！",
            "早上好，这是简体中文！",
            "【优理】「精神还好吗？」",
            "未訳テキスト",
        ]
    );
    // All translated bytes must also be reflected in `_TEXT`.
    assert_eq!(
        decode_display_text(&vm.text_state().bytes, &display),
        "按坐标覆盖：我们出发！早上好，这是简体中文！【优理】「精神还好吗？」未訳テキスト"
    );
}

#[test]
fn op_text_out_skips_control_whitespace_single_char_and_translates_dialogue() {
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[],
        &[],
        &[("あ", "不应该翻译单字"), ("動的テキスト", "动态文本输出！")],
    ))
    .expect("valid hook");

    let mut b = ProjectBuilder::new();
    b.labels = vec![("SYSTEM_START", 0, 0, 0)];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // Control/whitespace fragment -> skipped.
        GroupSpec::new(OP_TEXT_OUT).window(0, ex::sb(b"\x01 ")),
        // Single char -> skipped.
        GroupSpec::new(OP_TEXT_OUT).window(0, ex::sb(&cp932("あ"))),
        // Multi-char dynamic text -> translated with CP932 + tunnel.
        GroupSpec::new(OP_TEXT_OUT).window(0, ex::sb(&cp932("動的テキスト"))),
        GroupSpec::new(OP_END),
    ]];

    let (mut vm, display) = boot_with_hook(b, &[], hook);
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let texts: Vec<String> = vm
        .events()
        .iter()
        .filter_map(|e| match e {
            yu_rt::VmEvent::Text { bytes, .. } => Some(decode_display_text(bytes, &display)),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["  ", "あ", "动态文本输出！"]);
}

#[test]
fn op_gosub_translates_speakers_choices_ui_and_protects_denied_calls_and_paths() {
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[("優理", "优理")],
        &[],
        &[
            ("左へ行く", "向左走"),
            ("タイトルへ戻る", "返回标题"),
            ("cg/bg01.png", "不应翻译路径"),
            ("es.SP.CREATE", "不应翻译es前缀"),
            ("■内部", "不应翻译方块前缀"),
            ("禁止呼び出し", "不应翻译SP参数"),
            ("SEL_TARGET", "不应翻译标签"),
        ],
    ))
    .expect("valid hook");

    let mut b = ProjectBuilder::new();
    let sys = b.sysvars.len() as u16;
    // Output string variables $out0..$out5.
    for i in 0..6u16 {
        b.vars.push(VarSpec {
            kind: 1,
            group: 0,
            script_id: 0,
            var_id: sys + i,
            value_type: 3,
            dims: vec![],
            init: Init::Str(b""),
        });
    }
    let probe_src = {
        let mut p = ProjectBuilder::new();
        p.sysvars = b.sysvars.clone();
        p.build()
    };
    let tables = yu_rt::TableSet::load(&probe_src, yu_rt::tables::DEFAULT_SCRIPT_KEY).unwrap();
    let pstr = tables.boot.sysvars.id("_PSTR").expect("_PSTR in ABI");
    let read_pstr = |idx: i8| ex::cat(&[ex::r#ref(0x24, pstr), ex::i8_(idx), ex::aload()]);

    // Label pc map:
    // 0..=8: calls + END
    // 9..=11: es.CHAR.NAME -> stores PSTR1 -> out0, PSTR2 -> out1, RETURN
    // 12..=14: ES.SEL.SET -> stores PSTR1 -> out2, PSTR2 -> out3, RETURN
    // 15..=16: es.SP.SET -> stores PSTR1 -> out4, RETURN
    // 17..=18: MY_UI -> stores PSTR1 -> out5, RETURN
    // 19..=20: es.BT.KEY.SET -> stores PSTR1 -> out6, RETURN
    // 21..=22: es.DIALOG.YESNO.SET -> stores PSTR1 -> out7, RETURN
    // 23..=24: MY_FILTER -> stores PSTR1 -> out8, PSTR2 -> out9, PSTR3 -> out10, RETURN
    // 25: SEL_TARGET -> RETURN
    for i in 6..11u16 {
        b.vars.push(VarSpec {
            kind: 1,
            group: 0,
            script_id: 0,
            var_id: sys + i,
            value_type: 3,
            dims: vec![],
            init: Init::Str(b""),
        });
    }
    b.labels = vec![
        ("SYSTEM_START", 0, 0, 0),
        ("es.CHAR.NAME", 8, 0, 0),
        ("ES.SEL.SET", 11, 0, 0),
        ("es.SP.SET", 14, 0, 0),
        ("MY_UI", 16, 0, 0),
        ("es.BT.KEY.SET", 18, 0, 0),
        ("es.DIALOG.YESNO.SET", 20, 0, 0),
        ("MY_FILTER", 22, 0, 0),
        ("SEL_TARGET", 26, 0, 0),
    ];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // 0: GOSUB es.CHAR.NAME("【優理】", "優理")
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("es.CHAR.NAME"))
            .window(33, ex::sb(&cp932("【優理】")))
            .window(34, ex::sb(&cp932("優理"))),
        // 1: GOSUB ES.SEL.SET("左へ行く", "SEL_TARGET")
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("ES.SEL.SET"))
            .window(33, ex::sb(&cp932("左へ行く")))
            .window(34, ex::s("SEL_TARGET")),
        // 2: GOSUB es.SP.SET("禁止呼び出し") — denied prefix es.SP.*
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("es.SP.SET"))
            .window(33, ex::sb(&cp932("禁止呼び出し"))),
        // 3: GOSUB MY_UI("タイトルへ戻る") — general ParamTy::Str
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("MY_UI"))
            .window(33, ex::sb(&cp932("タイトルへ戻る"))),
        // 4: GOSUB es.BT.KEY.SET("左へ行く") — denied call
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("es.BT.KEY.SET"))
            .window(33, ex::sb(&cp932("左へ行く"))),
        // 5: GOSUB es.DIALOG.YESNO.SET("タイトルへ戻る") — allowed dialog text
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("es.DIALOG.YESNO.SET"))
            .window(33, ex::sb(&cp932("タイトルへ戻る"))),
        // 6: GOSUB MY_FILTER("cg/bg01.png", "es.SP.CREATE", "■内部") — non-text args protected
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("MY_FILTER"))
            .window(33, ex::s("cg/bg01.png"))
            .window(34, ex::s("es.SP.CREATE"))
            .window(35, ex::sb(&cp932("■内部"))),
        // 7: END
        GroupSpec::new(OP_END),
        // 8..=10: es.CHAR.NAME
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 1))
            .window(0, read_pstr(2)),
        GroupSpec::new(OP_RETURN),
        // 11..=13: ES.SEL.SET
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 2))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 3))
            .window(0, read_pstr(2)),
        GroupSpec::new(OP_RETURN),
        // 14..=15: es.SP.SET
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 4))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_RETURN),
        // 16..=17: MY_UI
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 5))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_RETURN),
        // 18..=19: es.BT.KEY.SET
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 6))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_RETURN),
        // 20..=21: es.DIALOG.YESNO.SET
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 7))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_RETURN),
        // 22..=25: MY_FILTER
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 8))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 9))
            .window(0, read_pstr(2)),
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 10))
            .window(0, read_pstr(3)),
        GroupSpec::new(OP_RETURN),
        // 26: SEL_TARGET
        GroupSpec::new(OP_RETURN),
    ]];

    let (mut vm, display) = boot_with_hook(b, &[], hook);
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let read_out = |vm: &Vm, offset: u16| -> String {
        match vm
            .store()
            .read(VarRef::new(VarSpace::Dollar, sys + offset), &[])
            .unwrap()
        {
            Value::Str(bytes) => decode_display_text(&bytes, &display),
            other => panic!("expected Str, got {other:?}"),
        }
    };
    assert_eq!(read_out(&vm, 0), "【优理】");
    assert_eq!(read_out(&vm, 1), "优理");
    assert_eq!(read_out(&vm, 2), "向左走");
    assert_eq!(
        read_out(&vm, 3),
        "SEL_TARGET",
        "real jump label arg must never be translated"
    );
    assert_eq!(
        read_out(&vm, 4),
        "禁止呼び出し",
        "es.SP.* args must never be translated"
    );
    assert_eq!(read_out(&vm, 5), "返回标题");
    assert_eq!(
        read_out(&vm, 6),
        "左へ行く",
        "es.BT.KEY.SET args must never be translated"
    );
    assert_eq!(read_out(&vm, 7), "返回标题");
    assert_eq!(read_out(&vm, 8), "cg/bg01.png", "asset path must never be translated");
    assert_eq!(read_out(&vm, 9), "es.SP.CREATE", "es.* arg must never be translated");
    assert_eq!(read_out(&vm, 10), "■内部", "■-prefixed arg must never be translated");
}

#[test]
fn other_v555_gosub_and_text_file_scenario_rewrite_with_cp932_tunnel() {
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[("鈴", "铃")],
        &[],
        &[
            ("おはよう", "早上好\n请多关照！"),
            ("「出発しよう」", "「我们出发吧」"),
            ("選択肢1", "选项一"),
        ],
    ))
    .expect("valid hook");

    let mut b = ProjectBuilder::new();
    b.ysc_version = 555;
    let text_cmd = &mut b
        .commands
        .iter_mut()
        .find(|(n, _)| *n == "TEXT")
        .expect("fixture TEXT")
        .1;
    *text_cmd = vec![("FILE", 1, 0), ("LET", 0, 0), ("CLEAR", 0, 3)];
    let op_text = opcode_of(&b, "TEXT");

    let sys = b.sysvars.len() as u16;
    b.vars = vec![
        // sys: $lines[8]
        VarSpec {
            kind: 1,
            group: 0,
            script_id: 0,
            var_id: sys,
            value_type: 3,
            dims: vec![8],
            init: Init::Str(b""),
        },
        // sys + 1: $speaker_out
        VarSpec {
            kind: 1,
            group: 0,
            script_id: 0,
            var_id: sys + 1,
            value_type: 3,
            dims: vec![],
            init: Init::Str(b""),
        },
        // sys + 2: $choice_out
        VarSpec {
            kind: 1,
            group: 0,
            script_id: 0,
            var_id: sys + 2,
            value_type: 3,
            dims: vec![],
            init: Init::Str(b""),
        },
    ];
    let probe_src = {
        let mut p = ProjectBuilder::new();
        p.sysvars = b.sysvars.clone();
        p.build()
    };
    let tables = yu_rt::TableSet::load(&probe_src, yu_rt::tables::DEFAULT_SCRIPT_KEY).unwrap();
    let pstr = tables.boot.sysvars.id("_PSTR").expect("_PSTR in ABI");
    let read_pstr = |idx: i8| ex::cat(&[ex::r#ref(0x24, pstr), ex::i8_(idx), ex::aload()]);

    b.labels = vec![
        ("SYSTEM_START", 0, 0, 0),
        ("es.CHAR.NAME", 4, 0, 0),
        ("ES.SEL.SET", 6, 0, 0),
    ];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // 0: TEXT[FILE="scn/s01.txt" LET=$lines]
        GroupSpec::new(op_text)
            .window(0, ex::sb(b"scn/s01.txt"))
            .window(1, ex::r#ref(0x24, sys)),
        // 1: GOSUB es.CHAR.NAME("【鈴】")
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("es.CHAR.NAME"))
            .window(33, ex::sb(&cp932("【鈴】"))),
        // 2: GOSUB ES.SEL.SET("選択肢1")
        GroupSpec::new(OP_GOSUB)
            .window(0, ex::s("ES.SEL.SET"))
            .window(33, ex::sb(&cp932("選択肢1"))),
        // 3: END
        GroupSpec::new(OP_END),
        // 4..=5: es.CHAR.NAME
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 1))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_RETURN),
        // 6..=7: ES.SEL.SET
        GroupSpec::new(OP_LET)
            .window(0, ex::r#ref(0x24, sys + 2))
            .window(0, read_pstr(1)),
        GroupSpec::new(OP_RETURN),
    ]];

    let mut scenario_bytes = Vec::new();
    scenario_bytes.extend_from_slice(b"\\LC(\"");
    scenario_bytes.extend_from_slice(&cp932("おはよう"));
    scenario_bytes.extend_from_slice(b"\")\r\n");
    scenario_bytes.extend_from_slice(b"\\VO(v001)");
    scenario_bytes.extend_from_slice(&cp932("【鈴】「出発しよう」"));
    scenario_bytes.extend_from_slice(b"\r\n");
    scenario_bytes.extend_from_slice(b"/* block\r\ncomment */\r\n");

    let (mut vm, display) = boot_with_hook(b, &[(b"scn\\s01.txt", &scenario_bytes)], hook);
    vm.install_other_runtime();
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let arr = VarRef::new(VarSpace::Dollar, sys);
    let line0 = match vm.store().read(arr, &[0]).unwrap() {
        Value::Str(bytes) => decode_display_text(&bytes, &display),
        other => panic!("expected Str, got {other:?}"),
    };
    let line1 = match vm.store().read(arr, &[1]).unwrap() {
        Value::Str(bytes) => decode_display_text(&bytes, &display),
        other => panic!("expected Str, got {other:?}"),
    };
    // Newline in translation sanitized to space so RewriteError::LineBreak never triggers.
    assert_eq!(line0, "\\LC(\"早上好 请多关照！\")\r");
    // Leading \VO(v001) preserved and 【鈴】+「出発しよう」 translated via tunnel.
    assert_eq!(line1, "\\VO(v001)【铃】「我们出发吧」\r");

    let speaker = match vm
        .store()
        .read(VarRef::new(VarSpace::Dollar, sys + 1), &[])
        .unwrap()
    {
        Value::Str(bytes) => decode_display_text(&bytes, &display),
        other => panic!("expected Str, got {other:?}"),
    };
    let choice = match vm
        .store()
        .read(VarRef::new(VarSpace::Dollar, sys + 2), &[])
        .unwrap()
    {
        Value::Str(bytes) => decode_display_text(&bytes, &display),
        other => panic!("expected Str, got {other:?}"),
    };
    assert_eq!(speaker, "【铃】");
    assert_eq!(choice, "选项一");
}

#[test]
fn op_dialog_translates_caption_and_str_and_decodes_tunnel_display() {
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[],
        &[],
        &[
            ("終了確認", "退出确认"),
            ("ゲームを終了しますか？", "确定要退出游戏吗？"),
        ],
    ))
    .expect("valid hook");

    let mut b = ProjectBuilder::new();
    let sys = b.sysvars.len() as u16;
    b.vars = vec![VarSpec {
        kind: 1,
        group: 0,
        script_id: 0,
        var_id: sys,
        value_type: 1,
        dims: vec![],
        init: Init::Int(0),
    }];
    b.labels = vec![("SYSTEM_START", 0, 0, 0)];
    b.entry(0, 0);
    b.scripts = vec![vec![
        GroupSpec::new(OP_DIALOG)
            .window(0, ex::sb(&cp932("終了確認")))
            .window(1, ex::sb(&cp932("ゲームを終了しますか？")))
            .window(14, ex::i8_(1))
            .window(11, ex::r#ref(0x40, sys)),
        GroupSpec::new(OP_END),
    ]];

    let (mut vm, _display) = boot_with_hook(b, &[], hook);
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let pending = vm.pending_dialogs();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].caption_display(), "退出确认");
    assert_eq!(pending[0].text_display(), "确定要退出游戏吗？");
}

#[test]
fn cgact_text_translates_multichar_ui_and_skips_single_char_draws() {
    let hook = TextHook::parse(&TextHook::encode(
        true,
        &[],
        &[],
        &[("あ", "单字不应翻译"), ("セーブ", "保存存档")],
    ))
    .expect("valid hook");

    let mut b = ProjectBuilder::new();
    let op_cgact = opcode_of(&b, "CGACT");
    let cgact_params = &mut b.commands[usize::from(op_cgact)].1;
    *cgact_params = vec![("ID", 1, 0), ("TEXT", 0, 3), ("SETSTR", 1, 0)];
    let id_slot = 0u8;
    let text_slot = 1u8;
    let setstr_slot = 2u8;

    b.labels = vec![("SYSTEM_START", 0, 0, 0)];
    b.entry(0, 0);
    b.scripts = vec![vec![
        // Single-char draw (e.g. es_Text char-by-char) -> untouched.
        GroupSpec::new(op_cgact)
            .window(id_slot, ex::s("BTN1"))
            .window(text_slot, ex::i8_(1))
            .window(setstr_slot, ex::sb(&cp932("あ"))),
        // Multi-char UI button draw -> translated.
        GroupSpec::new(op_cgact)
            .window(id_slot, ex::s("BTN2"))
            .window(text_slot, ex::i8_(1))
            .window(setstr_slot, ex::sb(&cp932("セーブ"))),
        GroupSpec::new(OP_END),
    ]];

    let (mut vm, display) = boot_with_hook(b, &[], hook);
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let setstrs: Vec<String> = vm
        .events()
        .iter()
        .filter_map(|e| match e {
            yu_rt::VmEvent::DomainCall { name, args, .. } if name == "CGACT" => {
                args.iter().find_map(|a| {
                    if a.slot == setstr_slot {
                        match &a.value {
                            Value::Str(bytes) => Some(decode_display_text(bytes, &display)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })
            }
            _ => None,
        })
        .collect();
    assert_eq!(setstrs, vec!["あ", "保存存档"]);
}

#[test]
fn font_priority_redirects_eris_bitmap_font_cg_gosub_to_paired_ttf_routine() {
    let build_project = |ysc_version: u32, with_ttf_labels: bool| {
        let mut b = ProjectBuilder::new();
        b.ysc_version = ysc_version;
        let sys = b.sysvars.len() as u16;
        // sys: @path_taken (1 = CG bitmap, 2 = TTF), sys+1: $drawn_bt, sys+2: $drawn_font
        b.vars = vec![
            VarSpec {
                kind: 1,
                group: 0,
                script_id: 0,
                var_id: sys,
                value_type: 1,
                dims: vec![],
                init: Init::Int(0),
            },
            VarSpec {
                kind: 1,
                group: 0,
                script_id: 0,
                var_id: sys + 1,
                value_type: 3,
                dims: vec![],
                init: Init::Str(b""),
            },
            VarSpec {
                kind: 1,
                group: 0,
                script_id: 0,
                var_id: sys + 2,
                value_type: 3,
                dims: vec![],
                init: Init::Str(b""),
            },
        ];
        let probe_src = {
            let mut p = ProjectBuilder::new();
            p.sysvars = b.sysvars.clone();
            p.build()
        };
        let tables = yu_rt::TableSet::load(&probe_src, yu_rt::tables::DEFAULT_SCRIPT_KEY).unwrap();
        let pstr = tables.boot.sysvars.id("_PSTR").expect("_PSTR in ABI");
        let read_pstr = |idx: i8| ex::cat(&[ex::r#ref(0x24, pstr), ex::i8_(idx), ex::aload()]);

        let mut labels = vec![
            ("SYSTEM_START", 0, 0, 0),
            ("es.BT.FONT.CG.DRAW.SET", 3, 0, 0),
            ("es.FONT.CG.DRAW.SET", 6, 0, 0),
        ];
        if with_ttf_labels {
            labels.push(("es.BT.FONT.DRAW.SET", 9, 0, 0));
            labels.push(("es.FONT.DRAW.SET", 12, 0, 0));
        }
        b.labels = labels;
        b.entry(0, 0);
        b.scripts = vec![vec![
            // 0: GOSUB es.BT.FONT.CG.DRAW.SET("ES.MESW.TX", 0, "A")
            GroupSpec::new(OP_GOSUB)
                .window(0, ex::s("es.BT.FONT.CG.DRAW.SET"))
                .window(33, ex::s("ES.MESW.TX"))
                .window(2, ex::i8_(0))
                .window(35, ex::s("A")),
            // 1: GOSUB es.FONT.CG.DRAW.SET("SMTX", "", "B")
            GroupSpec::new(OP_GOSUB)
                .window(0, ex::s("es.FONT.CG.DRAW.SET"))
                .window(33, ex::s("SMTX"))
                .window(34, ex::s(""))
                .window(35, ex::s("B")),
            // 2: END
            GroupSpec::new(OP_END),
            // 3..=5: es.BT.FONT.CG.DRAW.SET -> sets @path_taken=1, $drawn_bt="CG:"
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x40, sys))
                .window(1, ex::i8_(1)),
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x24, sys + 1))
                .window(1, ex::s("CG")),
            GroupSpec::new(OP_RETURN),
            // 6..=8: es.FONT.CG.DRAW.SET -> sets $drawn_font="CG"
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x40, sys))
                .window(1, ex::i8_(1)),
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x24, sys + 2))
                .window(1, ex::s("CG")),
            GroupSpec::new(OP_RETURN),
            // 9..=11: es.BT.FONT.DRAW.SET -> sets @path_taken=2, $drawn_bt=_PSTR[3]
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x40, sys))
                .window(1, ex::i8_(2)),
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x24, sys + 1))
                .window(1, read_pstr(3)),
            GroupSpec::new(OP_RETURN),
            // 12..=14: es.FONT.DRAW.SET -> sets @path_taken=2, $drawn_font=_PSTR[2]
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x40, sys))
                .window(1, ex::i8_(2)),
            GroupSpec::new(OP_LET)
                .window(0, ex::r#ref(0x24, sys + 2))
                .window(1, read_pstr(2)),
            GroupSpec::new(OP_RETURN),
        ]];
        (b, sys)
    };

    // 1. Both legacy (495) and v555 redirect CG bitmap font draws to TTF when font_priority=true.
    for ver in [495u32, 555u32] {
        let (b, sys) = build_project(ver, true);
        let hook = TextHook::parse(&TextHook::encode(true, &[], &[], &[])).expect("valid hook");
        let (mut vm, _display) = boot_with_hook(b, &[], hook);
        if ver == 555 {
            vm.install_other_runtime();
        }
        let report = vm.tick_at(0, &no_input());
        assert!(report.errors.is_empty(), "ver={ver}: {:?}", report.errors);
        assert_eq!(
            vm.store().read_int(VarRef::new(VarSpace::At, sys), &[]),
            Ok(Some(2)),
            "ver={ver}: expected TTF routine"
        );
        assert_eq!(
            vm.store()
                .read_str(VarRef::new(VarSpace::Dollar, sys + 1), &[])
                .unwrap(),
            Some(b"A".as_slice()),
            "ver={ver}: es.BT.FONT.DRAW.SET receives PSTR3 untouched"
        );
        assert_eq!(
            vm.store()
                .read_str(VarRef::new(VarSpace::Dollar, sys + 2), &[])
                .unwrap(),
            Some(b"B".as_slice()),
            "ver={ver}: es.FONT.DRAW.SET receives PSTR3 shifted to PSTR2"
        );
    }

    // 2. When font_priority=false, bitmap CG font draws stay untouched.
    let (b, sys) = build_project(555, true);
    let hook = TextHook::parse(&TextHook::encode(false, &[], &[], &[])).expect("valid hook");
    let (mut vm, _display) = boot_with_hook(b, &[], hook);
    vm.install_other_runtime();
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        vm.store().read_int(VarRef::new(VarSpace::At, sys), &[]),
        Ok(Some(1))
    );
    assert_eq!(
        vm.store()
            .read_str(VarRef::new(VarSpace::Dollar, sys + 1), &[])
            .unwrap(),
        Some(b"CG".as_slice())
    );

    // 3. When paired TTF labels are absent, falls back cleanly to original label.
    let (b, sys) = build_project(555, false);
    let hook = TextHook::parse(&TextHook::encode(true, &[], &[], &[])).expect("valid hook");
    let (mut vm, _display) = boot_with_hook(b, &[], hook);
    vm.install_other_runtime();
    let report = vm.tick_at(0, &no_input());
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        vm.store().read_int(VarRef::new(VarSpace::At, sys), &[]),
        Ok(Some(1))
    );
}
