//! WGSL 语法与 WebGL2 兼容自检:
//! 1. 所有图形着色器必须能被 naga 解析与校验(否则管线创建只会报
//!    "ShaderModule is invalid");
//! 2. 所有图形着色器的 `var<uniform>` 类型尺寸必须是 16 字节的整数倍
//!    (WebGL2 无 `DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED`,
//!    非 16 字节对齐的结构体会被 wgpu 管线创建拒绝)。

const GRAPHICS_SHADERS: &[(&str, &str)] = &[
    ("quad", include_str!("../src/shaders/quad.wgsl")),
    ("paint", include_str!("../src/shaders/paint.wgsl")),
    ("lerp", include_str!("../src/shaders/lerp.wgsl")),
    ("merge", include_str!("../src/shaders/merge.wgsl")),
    ("transform", include_str!("../src/shaders/transform.wgsl")),
    ("composite", include_str!("../src/shaders/composite.wgsl")),
    ("resample", include_str!("../src/shaders/resample.wgsl")),
    ("transition", include_str!("../src/shaders/transition.wgsl")),
    (
        "transition_psc",
        include_str!("../src/shaders/transition_psc.wgsl"),
    ),
    (
        "transition_psd",
        include_str!("../src/shaders/transition_psd.wgsl"),
    ),
    ("scale_psa", include_str!("../src/shaders/scale_psa.wgsl")),
    ("scale_psb", include_str!("../src/shaders/scale_psb.wgsl")),
];

#[test]
fn shaders_parse() {
    for &(name, source) in GRAPHICS_SHADERS {
        let module = naga::front::wgsl::parse_str(source);
        if let Err(err) = module {
            panic!("{name}.wgsl 解析失败: {err:?}");
        }
    }
}

#[test]
fn graphics_uniform_structs_are_16_byte_aligned_for_webgl2() {
    for &(name, source) in GRAPHICS_SHADERS {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("{name}.wgsl 解析失败: {err:?}"));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("{name}.wgsl 校验失败: {err:?}"));
        let mut layouter = naga::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .unwrap_or_else(|err| panic!("{name}.wgsl 布局计算失败: {err:?}"));
        for (_, var) in module.global_variables.iter() {
            if var.space != naga::AddressSpace::Uniform {
                continue;
            }
            let size = layouter[var.ty].size;
            assert_eq!(
                size % 16,
                0,
                "{name}.wgsl uniform {:?} 大小为 {size} 字节,不是 16 的倍数(WebGL2 会拒绝建管线)",
                var.name
            );
        }
    }
}
