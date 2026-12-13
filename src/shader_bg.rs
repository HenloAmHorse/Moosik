//! The backdrop as a shader (1.6.4 visual r7): a soft mesh gradient of the
//! cover's colours, its domain slowly warped while playing, with grain so
//! dark gradients do not band. Drawn by OpenGL through an egui paint
//! callback; without OpenGL 3 (wgpu in tests, GL 2 / GL ES) the backdrop is
//! drawn as before (`shell::flow_image`).
//!
//! It reads nothing but the uniforms: the same drift, energy and alpha give
//! the same pixels, so a paused song draws a still picture and asks for no
//! frames.

use eframe::glow::{self, HasContext as _};
use std::sync::Arc;

/// The program and the empty vertex array its full-screen triangle needs.
pub(crate) struct ShaderBg {
    program: glow::Program,
    vao: glow::VertexArray,
    u_tex: Option<glow::UniformLocation>,
    u_screen: Option<glow::UniformLocation>,
    u_rect: Option<glow::UniformLocation>,
    u_look: Option<glow::UniformLocation>,
    u_alpha: Option<glow::UniformLocation>,
}

/// What one layer of the backdrop is drawn with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Look {
    /// The backdrop's rectangle in points (larger than the window, drifting).
    pub rect: egui::Rect,
    /// The drift clock: still while paused.
    pub time: f32,
    /// 0–1, the music's low end (0 with animations off).
    pub energy: f32,
    /// 1 with "Flowing colours", 0 without (no warp, the colours in place).
    pub flow: f32,
    /// How strong the grain is, in 8-bit steps of the final picture.
    pub grain: f32,
    /// The layer's opacity: strength × cross-fade.
    pub alpha: f32,
}

const VERT: &str = r#"
flat out vec3 v_c0; flat out vec3 v_c1; flat out vec3 v_c2; flat out vec3 v_c3; flat out vec3 v_c4;
uniform sampler2D u_tex;
vec3 tex_gamma(vec2 uv) {
    vec3 c = texture(u_tex, uv).rgb;
#if SRGB_TEXTURES
    bvec3 low = lessThan(c, vec3(0.0031308));
    c = mix(vec3(1.055) * pow(c, vec3(1.0 / 2.4)) - vec3(0.055), c * 12.92, vec3(low));
#endif
    return c;
}
// A patch of the cover round `p`, averaged: one colour of the mesh.
vec3 patch(vec2 p) {
    float r = 0.09;
    return 0.25 * (tex_gamma(p + vec2(-r, -r)) + tex_gamma(p + vec2(r, -r))
                 + tex_gamma(p + vec2(-r, r)) + tex_gamma(p + vec2(r, r)));
}
void main() {
    // One triangle over the whole viewport.
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    // The mesh's five colours, the same for every vertex: worked out here,
    // three times a frame, not at every pixel.
    v_c0 = patch(vec2(0.22, 0.22));
    v_c1 = patch(vec2(0.78, 0.25));
    v_c2 = patch(vec2(0.50, 0.52));
    v_c3 = patch(vec2(0.24, 0.80));
    v_c4 = patch(vec2(0.78, 0.78));
}
"#;

const FRAG: &str = r#"
flat in vec3 v_c0; flat in vec3 v_c1; flat in vec3 v_c2; flat in vec3 v_c3; flat in vec3 v_c4;
uniform sampler2D u_tex;
uniform vec2 u_screen;   // the framebuffer, pixels
uniform vec4 u_rect;     // the backdrop: left, top, width, height in pixels
uniform vec4 u_look;     // time, energy, flow, grain
uniform float u_alpha;
out vec4 f_color;
vec3 tex_gamma(vec2 uv) {
    vec3 c = texture(u_tex, uv).rgb;
#if SRGB_TEXTURES
    bvec3 low = lessThan(c, vec3(0.0031308));
    c = mix(vec3(1.055) * pow(c, vec3(1.0 / 2.4)) - vec3(0.055), c * 12.92, vec3(low));
#endif
    return c;
}
float ign(vec2 n) { return fract(52.9829189 * fract(dot(n, vec2(0.06711056, 0.00583715)))); }
void main() {
    float t = u_look.x, e = u_look.y, flow = u_look.z;
    vec2 px = vec2(gl_FragCoord.x, u_screen.y - gl_FragCoord.y);
    vec2 uv = (px - u_rect.xy) / u_rect.zw;
    // Domain warp: two layers of slow waves bend the place each pixel reads.
    vec2 w = uv + flow * 0.09 * vec2(sin(3.1 * uv.y + t * 0.21), cos(2.7 * uv.x - t * 0.17));
    w += flow * 0.05 * vec2(sin(5.3 * w.y - t * 0.13 + 1.7), cos(4.4 * w.x + t * 0.19 + 0.4));
    vec3 base = tex_gamma(clamp(w, 0.0, 1.0));
    // The mesh: five soft blobs of the cover's colours, each circling its
    // home, a little larger with the music's low end.
    vec2 aspect = vec2(u_rect.z / u_rect.w, 1.0);
    float sig = 0.075 * (1.0 + 0.45 * e);
    vec3 cols[5] = vec3[5](v_c0, v_c1, v_c2, v_c3, v_c4);
    vec2 home[5] = vec2[5](vec2(0.22, 0.22), vec2(0.78, 0.25), vec2(0.50, 0.52), vec2(0.24, 0.80), vec2(0.78, 0.78));
    vec3 acc = base * 0.04;
    float sum = 0.04;
    for (int k = 0; k < 5; k++) {
        float kf = float(k);
        vec2 c = home[k] + flow * 0.16 * vec2(sin(t * (0.043 + 0.013 * kf) + kf * 2.09),
                                               cos(t * (0.034 + 0.009 * kf) + kf * 2.71));
        vec2 d = (w - c) * aspect;
        float g = exp(-dot(d, d) / sig);
        acc += cols[k] * g;
        sum += g;
    }
    vec3 mesh = acc / sum;
    vec3 col = mix(base, mesh, 0.62) * (1.0 + 0.07 * e);
    // Grain: a fixed pattern (moving with the clock, so still when paused),
    // a step or two of the final picture either way, so a dark gradient
    // under the veil does not break into bands.
    float n = ign(gl_FragCoord.xy + vec2(fract(t * 3.7) * 97.0, fract(t * 2.3) * 61.0)) - 0.5;
    col += n * u_look.w / 255.0;
    f_color = vec4(clamp(col, 0.0, 1.0) * u_alpha, u_alpha);
}
"#;

impl ShaderBg {
    /// The program, if `gl` is desktop OpenGL 3 or later (which has vertex
    /// arrays and `gl_VertexID`) and it compiles; otherwise None, and the
    /// backdrop is drawn without it. `gl` must be current.
    pub(crate) fn new(gl: &glow::Context) -> Option<Arc<Self>> {
        let v = gl.version();
        if v.is_embedded || v.major < 3 {
            return None;
        }
        // egui_glow's own test for sRGB textures, so the cover reads as it does.
        let srgb = gl.supported_extensions().iter().any(|e| e.contains("sRGB")) as i32;
        let head = format!("#version 140\n#define SRGB_TEXTURES {srgb}\n");
        unsafe {
            let compile = |kind, src: &str| -> Option<glow::Shader> {
                let s = gl.create_shader(kind).ok()?;
                gl.shader_source(s, &format!("{head}{src}"));
                gl.compile_shader(s);
                if gl.get_shader_compile_status(s) {
                    Some(s)
                } else {
                    crate::log::write_line(&format!("shader backdrop: {}", gl.get_shader_info_log(s)));
                    gl.delete_shader(s);
                    None
                }
            };
            let vs = compile(glow::VERTEX_SHADER, VERT)?;
            let Some(fs) = compile(glow::FRAGMENT_SHADER, FRAG) else {
                gl.delete_shader(vs);
                return None;
            };
            let program = gl.create_program().ok()?;
            gl.attach_shader(program, vs);
            gl.attach_shader(program, fs);
            gl.link_program(program);
            let linked = gl.get_program_link_status(program);
            for s in [vs, fs] {
                gl.detach_shader(program, s);
                gl.delete_shader(s);
            }
            if !linked {
                crate::log::write_line(&format!("shader backdrop: {}", gl.get_program_info_log(program)));
                gl.delete_program(program);
                return None;
            }
            let vao = gl.create_vertex_array().ok()?;
            let at = |n| gl.get_uniform_location(program, n);
            Some(Arc::new(Self {
                program,
                vao,
                u_tex: at("u_tex"),
                u_screen: at("u_screen"),
                u_rect: at("u_rect"),
                u_look: at("u_look"),
                u_alpha: at("u_alpha"),
            }))
        }
    }

    /// Draws one layer with the cover `tex` over the paint callback's viewport
    /// (the whole window). egui_glow puts its own state back afterwards.
    fn paint(&self, tex: egui::TextureId, look: &Look, info: &egui::PaintCallbackInfo, painter: &eframe::egui_glow::Painter) {
        let Some(t) = painter.texture(tex) else { return };
        let gl = painter.gl();
        let ppp = info.pixels_per_point;
        let r = look.rect;
        unsafe {
            gl.use_program(Some(self.program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(t));
            gl.uniform_1_i32(self.u_tex.as_ref(), 0);
            gl.uniform_2_f32(self.u_screen.as_ref(), info.screen_size_px[0] as f32, info.screen_size_px[1] as f32);
            gl.uniform_4_f32(self.u_rect.as_ref(), r.min.x * ppp, r.min.y * ppp, r.width() * ppp, r.height() * ppp);
            gl.uniform_4_f32(self.u_look.as_ref(), look.time, look.energy, look.flow, look.grain);
            gl.uniform_1_f32(self.u_alpha.as_ref(), look.alpha.clamp(0.0, 1.0));
            gl.bind_vertex_array(Some(self.vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_vertex_array(None);
        }
    }
}

/// A paint callback over `screen` that draws one backdrop layer.
pub(crate) fn callback(bg: &Arc<ShaderBg>, tex: egui::TextureId, screen: egui::Rect, look: Look) -> egui::PaintCallback {
    let bg = bg.clone();
    let f = eframe::egui_glow::CallbackFn::new(move |info, p| bg.paint(tex, &look, &info, p));
    egui::PaintCallback { rect: screen, callback: Arc::new(f) }
}

/// How strong the grain must be so that, under a veil of `veil` (the page's
/// colour laid over the backdrop at that opacity), about 1.5 steps of the
/// final picture remain.
pub(crate) fn grain_for(veil: f32) -> f32 {
    1.5 / (1.0 - veil.clamp(0.0, 0.85))
}
