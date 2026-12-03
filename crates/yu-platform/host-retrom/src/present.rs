//! Zero-copy OffscreenCanvas GPU presentation for `yu-host-retrom` (WebGL2 via wgpu).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub enum PresentOutcome {
    Presented,
    Skipped,
    ContextLost,
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn is_software_renderer_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("swiftshader")
        || lower.contains("llvmpipe")
        || lower.contains("softpipe")
        || lower.contains("lavapipe")
        || lower.contains("subzero")
        || lower.contains("swrast")
        || lower.contains("software rasterizer")
        || lower.contains("microsoft basic render")
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use wasm_bindgen::{JsCast, JsValue};
    use yu_backend_wgpu::GpuContext;

    use super::{is_software_renderer_name, PresentOutcome};

    const MIN_TEXTURE_DIM: u32 = 2048;

    fn create_wgpu_instance() -> wgpu::Instance {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::GL;
        // Chromium and WebKit enforce MAX_CLIENT_WAIT_TIMEOUT_WEBGL == 0, which causes
        // `gl.clientWaitSync` in `wgpu-hal` to return TIMEOUT_EXPIRED on `PollType::Wait`.
        // WebGL2 `readPixels` / `getBufferSubData` already synchronize during `queue.submit`,
        // so `AutoFinish` allows synchronous readbacks (screenshots, SAVE thumbnails, TRIM)
        // to complete immediately without extra per-frame `fenceSync`/`deleteSync` calls.
        desc.backend_options.gl.fence_behavior = wgpu::GlFenceBehavior::AutoFinish;
        wgpu::Instance::new(desc)
    }

    fn lose_webgl_context(gl: &web_sys::WebGl2RenderingContext) {
        if let Ok(Some(ext)) = gl.get_extension("WEBGL_lose_context") {
            if let Ok(lose_fn) = js_sys::Reflect::get(&ext, &JsValue::from_str("loseContext")) {
                if let Ok(func) = lose_fn.dyn_into::<js_sys::Function>() {
                    let _ = func.call0(&ext);
                }
            }
        }
    }

    /// Probe hardware-accelerated WebGL2 AND full wgpu adapter/device/surface compatibility on a
    /// throwaway 1x1 `OffscreenCanvas` before touching the display canvas, so falling back to
    /// `Backend::Soft` + 2D context never fails due to a poisoned canvas context type.
    /// Software WebGL2 rasterizers (e.g. SwiftShader) are rejected because `yu-backend-soft` is
    /// several times faster than CPU-emulated WebGL2.
    fn probe_wgpu_webgl2() -> bool {
        let Ok(probe) = web_sys::OffscreenCanvas::new(1, 1) else {
            return false;
        };
        let opts = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&opts, &JsValue::from_str("antialias"), &JsValue::FALSE);
        let _ = js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("failIfMajorPerformanceCaveat"),
            &JsValue::TRUE,
        );
        let Ok(Some(ctx_obj)) = probe.get_context_with_context_options("webgl2", &opts) else {
            return false;
        };
        let Ok(gl) = ctx_obj.dyn_into::<web_sys::WebGl2RenderingContext>() else {
            return false;
        };
        let max_tex = gl
            .get_parameter(web_sys::WebGl2RenderingContext::MAX_TEXTURE_SIZE)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as u32;
        let renderer = gl
            .get_parameter(web_sys::WebGl2RenderingContext::RENDERER)
            .ok()
            .and_then(|v| v.as_string())
            .unwrap_or_default();
        let unmasked = gl
            .get_extension("WEBGL_debug_renderer_info")
            .ok()
            .flatten()
            .and_then(|_| gl.get_parameter(0x9246).ok())
            .and_then(|v| v.as_string())
            .unwrap_or_default();

        let hw_ok = max_tex >= MIN_TEXTURE_DIM
            && !is_software_renderer_name(&renderer)
            && !is_software_renderer_name(&unmasked);

        let wgpu_ok = if hw_ok {
            // Validate wgpu adapter/limits/device/surface on the throwaway canvas before ever
            // calling `create_surface` on the display canvas.
            let instance = create_wgpu_instance();
            let result = (|| -> bool {
                let Ok(surface) =
                    instance.create_surface(wgpu::SurfaceTarget::OffscreenCanvas(probe.clone()))
                else {
                    return false;
                };
                let Ok(adapter) = pollster::block_on(instance.request_adapter(
                    &wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        force_fallback_adapter: false,
                        compatible_surface: Some(&surface),
                        apply_limit_buckets: false,
                    },
                )) else {
                    return false;
                };
                let limits =
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
                if limits.max_texture_dimension_2d < MIN_TEXTURE_DIM {
                    return false;
                }
                let Ok((_device, _queue)) = pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("yu-host-retrom webgl2 probe"),
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                        experimental_features: wgpu::ExperimentalFeatures::disabled(),
                        memory_hints: wgpu::MemoryHints::Performance,
                        trace: wgpu::Trace::Off,
                    },
                )) else {
                    return false;
                };
                let caps = surface.get_capabilities(&adapter);
                !caps.formats.is_empty()
            })();
            drop(instance);
            result
        } else {
            false
        };

        // Release the probe context immediately so we do not hold an extra WebGL context slot.
        lose_webgl_context(&gl);
        wgpu_ok
    }

    pub struct WebPresenter {
        surface: wgpu::Surface<'static>,
        canvas: web_sys::OffscreenCanvas,
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: wgpu::SurfaceConfiguration,
        pipeline: wgpu::RenderPipeline,
        layout: wgpu::BindGroupLayout,
        sampler: wgpu::Sampler,
        bind_group: Option<wgpu::BindGroup>,
        bound: Option<(u64, u32, u32)>,
        size: (u32, u32),
    }

    impl WebPresenter {
        pub fn try_init(
            canvas_js: JsValue,
            initial_width: u32,
            initial_height: u32,
        ) -> Result<Option<(GpuContext, Self)>, String> {
            if canvas_js.is_null() || canvas_js.is_undefined() {
                return Ok(None);
            }
            let Ok(canvas) = canvas_js.dyn_into::<web_sys::OffscreenCanvas>() else {
                return Ok(None);
            };
            if !probe_wgpu_webgl2() {
                return Ok(None);
            }

            let width = initial_width.max(1);
            let height = initial_height.max(1);
            canvas.set_width(width);
            canvas.set_height(height);

            let instance = create_wgpu_instance();

            let surface = instance
                .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas.clone()))
                .map_err(|e| format!("create_surface failed: {e}"))?;

            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            }))
            .map_err(|e| format!("request_adapter failed: {e}"))?;

            let limits =
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
            if limits.max_texture_dimension_2d < MIN_TEXTURE_DIM {
                return Err(format!(
                    "adapter max_texture_dimension_2d={} below {MIN_TEXTURE_DIM}",
                    limits.max_texture_dimension_2d
                ));
            }

            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("yu-host-retrom webgl2 device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                },
            ))
            .map_err(|e| format!("request_device failed: {e}"))?;

            let caps = surface.get_capabilities(&adapter);
            if caps.formats.is_empty() {
                return Err("surface reports no supported formats".to_string());
            }
            // Prefer non-sRGB formats: YU-RIS blends in gamma-encoded 8-bit storage space.
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| {
                    matches!(
                        f,
                        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
                    )
                })
                .unwrap_or(caps.formats[0]);

            let present_mode = caps
                .present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo);
            let alpha_mode = caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto);

            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width,
                height,
                present_mode,
                desired_maximum_frame_latency: 1,
                alpha_mode,
                view_formats: vec![],
            };
            surface.configure(&device, &config);

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("yu-host-retrom present"),
                source: wgpu::ShaderSource::Wgsl(include_str!("present.wgsl").into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("yu-host-retrom present bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("yu-host-retrom present layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("yu-host-retrom present pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("yu-host-retrom present sampler"),
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            });

            let gpu = GpuContext::from_parts(instance, adapter, device.clone(), queue.clone(), false);
            let presenter = Self {
                surface,
                canvas,
                device,
                queue,
                config,
                pipeline,
                layout,
                sampler,
                bind_group: None,
                bound: None,
                size: (width, height),
            };
            Ok(Some((gpu, presenter)))
        }

        pub fn resize(&mut self, width: u32, height: u32) {
            let w = width.max(1);
            let h = height.max(1);
            if self.size == (w, h) {
                return;
            }
            self.canvas.set_width(w);
            self.canvas.set_height(h);
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);
            self.size = (w, h);
        }

        pub fn is_context_lost(&self) -> bool {
            self.canvas
                .get_context("webgl2")
                .ok()
                .flatten()
                .and_then(|obj| obj.dyn_into::<web_sys::WebGl2RenderingContext>().ok())
                .is_some_and(|gl| gl.is_context_lost())
        }

        pub fn present(
            &mut self,
            texture: &wgpu::Texture,
            id: u64,
            width: u32,
            height: u32,
        ) -> Result<PresentOutcome, String> {
            if self.is_context_lost() {
                return Ok(PresentOutcome::ContextLost);
            }
            self.resize(width, height);
            let key = (id, width, height);
            if self.bound != Some(key) {
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("yu-host-retrom present bg"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                self.bind_group = Some(bg);
                self.bound = Some(key);
            }

            let output = match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame)
                | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    return Ok(PresentOutcome::Skipped);
                }
                wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                    if self.is_context_lost() {
                        return Ok(PresentOutcome::ContextLost);
                    }
                    self.surface.configure(&self.device, &self.config);
                    match self.surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                        wgpu::CurrentSurfaceTexture::Timeout
                        | wgpu::CurrentSurfaceTexture::Occluded => {
                            return Ok(PresentOutcome::Skipped);
                        }
                        other => {
                            if self.is_context_lost() {
                                return Ok(PresentOutcome::ContextLost);
                            }
                            return Err(format!(
                                "surface acquire failed after reconfigure: {other:?}"
                            ));
                        }
                    }
                }
                other => {
                    if self.is_context_lost() {
                        return Ok(PresentOutcome::ContextLost);
                    }
                    return Err(format!("surface acquire failed: {other:?}"));
                }
            };

            let target = output
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("yu-host-retrom present encoder"),
                });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("yu-host-retrom present pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.pipeline);
                if let Some(bg) = self.bind_group.as_ref() {
                    pass.set_bind_group(0, bg, &[]);
                }
                pass.draw(0..3, 0..1);
            }
            self.queue.submit(std::iter::once(encoder.finish()));
            self.queue.present(output);
            Ok(PresentOutcome::Presented)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use wasm_bindgen::JsValue;
    use yu_backend_wgpu::GpuContext;

    pub struct WebPresenter;

    impl WebPresenter {
        pub fn try_init(
            _canvas_js: JsValue,
            _initial_width: u32,
            _initial_height: u32,
        ) -> Result<Option<(GpuContext, Self)>, String> {
            Ok(None)
        }

        pub fn resize(&mut self, _width: u32, _height: u32) {}
    }
}

pub use imp::WebPresenter;
