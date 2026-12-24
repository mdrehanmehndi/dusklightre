#include "dusk/remaster/remaster_pass.hpp"

#include "dusk/logging.h"
#include "dusk/main.h"
#include "dusk/remaster/remaster_settings.hpp"

#include "d/d_com_inf_game.h"
#include "d/d_kankyo.h"
#include "d/d_stage.h"
#include "f_op/f_op_view.h"
#include "m_Do/m_Do_graphic.h"

#include <aurora/gfx.h>
#include <aurora/gfx.hpp>
#include <dolphin/gx/GXAurora.h>
#include <webgpu/webgpu.h>
#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace dusk::remaster {
namespace {

constexpr size_t kMaxPointLights = 16;

struct alignas(16) GpuPointLight {
    float posView[3] = {0.f, 0.f, 0.f};
    float radius = 0.f;
    float color[3] = {0.f, 0.f, 0.f};
    float intensity = 0.f;
};
static_assert(sizeof(GpuPointLight) == 32);

struct alignas(16) BloomUniforms {
    float texelSize[2] = {0.f, 0.f};
    float threshold = 0.85f;
    float knee = 0.35f;
    float radius = 2.5f;
    float isHorizontal = 1.0f;
    float _pad0 = 0.f;
    float _pad1 = 0.f;
};
static_assert(sizeof(BloomUniforms) % 16 == 0);

struct alignas(16) CompositeUniforms {
    float invProj[16] = {};
    float texelSize[2] = {0.f, 0.f};
    float effectWeight = 0.f;
    float hasNormal = 0.f;
    float exposure = 1.04f;
    float bloomIntensity = 0.28f;
    float splitToneStrength = 0.32f;
    float shadowLift = 0.035f;
    float highlightTint[3] = {1.f, 0.902f, 0.722f};
    float contrast = 1.05f;
    float shadowTint[3] = {0.149f, 0.220f, 0.329f};
    float saturation = 1.12f;
    float agxEnabled = 1.f;
    float agxPunch = 1.08f;
    float agxLookSat = 1.10f;
    float usesReversedZ = 1.f;
    float pointSpecStrength = 0.28f;
    float pointLightEnabled = 1.f;
    uint32_t pointLightCount = 0;
    float _pad0 = 0.f;
    GpuPointLight lights[kMaxPointLights]{};
};
static_assert(sizeof(CompositeUniforms) % 16 == 0);

struct BloomTaskPayload {
    WGPUTextureView sceneColor = nullptr;
    WGPUTextureView bloomA = nullptr;
    WGPUTextureView bloomB = nullptr;
    uint32_t uniformOffset = 0;
    uint32_t uniformSize = 0;
    uint32_t uniformVOffset = 0;
    uint32_t uniformVSize = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t enabled = 0;
};
static_assert(sizeof(BloomTaskPayload) <= aurora::gfx::InlineDrawPayloadSize);
static_assert(std::is_trivially_copyable_v<BloomTaskPayload>);

struct CompositeDrawPayload {
    WGPUTextureView sceneColor = nullptr;
    WGPUTextureView sceneDepth = nullptr;
    WGPUTextureView sceneNormal = nullptr;
    WGPUTextureView bloomTex = nullptr;
    uint32_t uniformOffset = 0;
    uint32_t uniformSize = 0;
};
static_assert(sizeof(CompositeDrawPayload) <= aurora::gfx::InlineDrawPayloadSize);
static_assert(std::is_trivially_copyable_v<CompositeDrawPayload>);

// Shared fullscreen vertex shader using bit-math (zero lookup arrays for Adreno 750 safety).
constexpr const char* kBloomWgsl = R"(
struct BloomUniforms {
    texel_size: vec2f,
    threshold: f32,
    knee: f32,
    radius: f32,
    is_horizontal: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: BloomUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let uv = vec2f(f32((vid << 1u) & 2u), f32(vid & 2u));
    out.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    return pow(max(c, vec3f(0.0)), vec3f(2.2));
}

fn soft_threshold(color: vec3f, threshold: f32, knee: f32) -> vec3f {
    let br = max(color.r, max(color.g, color.b));
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_term = (soft * soft) / max(4.0 * knee + 1e-4, 1e-4);
    let contrib = max(soft_term, br - threshold) / max(br, 1e-4);
    return color * max(contrib, 0.0);
}

@fragment
fn fs_extract(in: VsOut) -> @location(0) vec4f {
    // 4-tap box downsample + soft-knee bright pass (suppresses muddy midtone bloom)
    let o = u.texel_size * 0.5;
    let c0 = srgb_to_linear(textureSampleLevel(src_tex, src_samp, in.uv + vec2f(-o.x, -o.y), 0.0).rgb);
    let c1 = srgb_to_linear(textureSampleLevel(src_tex, src_samp, in.uv + vec2f( o.x, -o.y), 0.0).rgb);
    let c2 = srgb_to_linear(textureSampleLevel(src_tex, src_samp, in.uv + vec2f(-o.x,  o.y), 0.0).rgb);
    let c3 = srgb_to_linear(textureSampleLevel(src_tex, src_samp, in.uv + vec2f( o.x,  o.y), 0.0).rgb);
    let avg = (c0 + c1 + c2 + c3) * 0.25;
    // Slight firefly clamp so specular spikes stay filmic
    let bright = min(soft_threshold(avg, u.threshold, max(u.knee, 0.01)), vec3f(6.0));
    return vec4f(bright, 1.0);
}

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4f {
    let dir = select(vec2f(0.0, u.texel_size.y), vec2f(u.texel_size.x, 0.0), u.is_horizontal > 0.5) * u.radius;
    // 9-tap Gaussian via 5 bilinear samples (zero local arrays)
    var sum = textureSampleLevel(src_tex, src_samp, in.uv, 0.0).rgb * 0.22702703;
    sum += textureSampleLevel(src_tex, src_samp, in.uv + dir * 1.38461538, 0.0).rgb * 0.31621622;
    sum += textureSampleLevel(src_tex, src_samp, in.uv - dir * 1.38461538, 0.0).rgb * 0.31621622;
    sum += textureSampleLevel(src_tex, src_samp, in.uv + dir * 3.23076923, 0.0).rgb * 0.07027027;
    sum += textureSampleLevel(src_tex, src_samp, in.uv - dir * 3.23076923, 0.0).rgb * 0.07027027;
    return vec4f(sum, 1.0);
}
)";

constexpr const char* kCompositeWgsl = R"(
struct PointLight {
    pos_view: vec3f,
    radius: f32,
    color: vec3f,
    intensity: f32,
};

struct CompositeUniforms {
    inv_proj: mat4x4f,
    texel_size: vec2f,
    effect_weight: f32,
    has_normal: f32,
    exposure: f32,
    bloom_intensity: f32,
    split_tone_strength: f32,
    shadow_lift: f32,
    highlight_tint: vec3f,
    contrast: f32,
    shadow_tint: vec3f,
    saturation: f32,
    agx_enabled: f32,
    agx_punch: f32,
    agx_look_sat: f32,
    uses_reversed_z: f32,
    point_spec_strength: f32,
    point_light_enabled: f32,
    point_light_count: u32,
    _pad0: f32,
    lights: array<PointLight, 16>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(2) var scene_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_normal_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let uv = vec2f(f32((vid << 1u) & 2u), f32(vid & 2u));
    out.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    return pow(max(c, vec3f(0.0)), vec3f(2.2));
}

fn linear_to_srgb(c: vec3f) -> vec3f {
    return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2));
}

fn reconstruct_view_pos(uv: vec2f, raw_depth: f32) -> vec3f {
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, raw_depth, 1.0);
    let view = u.inv_proj * ndc;
    return view.xyz / max(abs(view.w), 1e-6) * select(1.0, -1.0, view.w < 0.0);
}

fn agx_default_contrast_approx(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
         - 40.14 * x4 * x
         + 31.96 * x4
         - 6.868 * x2 * x
         + 0.4298 * x2
         + 0.1191 * x
         - 0.00232;
}

fn apply_minimal_agx(color_in: vec3f, punch: f32, look_sat: f32) -> vec3f {
    // Troy Sobotka AgX inset matrix (column-major WGSL mat3x3f)
    let agx_mat = mat3x3f(
        vec3f(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
        vec3f(0.0784335999999992, 0.878468636469772,  0.0784336),
        vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );
    let agx_inv = mat3x3f(
        vec3f( 1.19687900512017,  -0.0528968517574562, -0.0529716355144438),
        vec3f(-0.0980208811401368, 1.15190312990417,   -0.0980434501171241),
        vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var c = max(agx_mat * max(color_in, vec3f(0.0)), vec3f(1e-6));
    c = clamp(log2(c), vec3f(min_ev), vec3f(max_ev));
    c = (c - min_ev) / (max_ev - min_ev);
    c = clamp(agx_default_contrast_approx(c), vec3f(0.0), vec3f(1.0));

    // Minimal AgX Punch look
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = pow(max(c, vec3f(0.0)), vec3f(punch));
    c = mix(vec3f(luma), c, look_sat);

    c = agx_inv * c;
    return clamp(pow(max(c, vec3f(0.0)), vec3f(2.2)) / max(pow(1.0, 2.2), 1.0), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let orig_srgb = textureSampleLevel(scene_color_tex, linear_samp, in.uv, 0.0);
    let w = clamp(u.effect_weight, 0.0, 1.0);
    if (w <= 0.001) {
        return orig_srgb;
    }

    let dims = textureDimensions(scene_depth_tex);
    let pix = vec2i(clamp(vec2i(in.uv * vec2f(dims)), vec2i(0), vec2i(dims) - vec2i(1)));
    let raw_depth: f32 = textureLoad(scene_depth_tex, pix, 0).r;
    let is_sky = select(raw_depth >= 0.99999, raw_depth <= 0.00001, u.uses_reversed_z > 0.5);

    // Compute view position and screen-space derivatives in uniform control flow (Dawn WGSL rule).
    let p_view = reconstruct_view_pos(in.uv, raw_depth);
    let dpdx_p: vec3f = dpdx(p_view);
    let dpdy_p: vec3f = dpdy(p_view);

    var color = srgb_to_linear(orig_srgb.rgb);

    // Local dynamic point-light glow (skip sky pixels)
    if (!is_sky && u.point_light_enabled > 0.5 && u.point_light_count > 0u) {
        var n_view = vec3f(0.0, 0.0, 1.0);
        if (u.has_normal > 0.5) {
            let n_smp = textureLoad(scene_normal_tex, pix, 0);
            if (n_smp.a > 0.5) {
                let n_raw = n_smp.xyz * 2.0 - 1.0;
                let n_l2 = dot(n_raw, n_raw);
                if (n_l2 > 1e-6) {
                    n_view = n_raw * inverseSqrt(n_l2);
                }
            } else {
                let cr = cross(dpdx_p, dpdy_p);
                let cl2 = dot(cr, cr);
                if (cl2 > 1e-12) {
                    n_view = cr * inverseSqrt(cl2);
                }
            }
        } else {
            let cr = cross(dpdx_p, dpdy_p);
            let cl2 = dot(cr, cr);
            if (cl2 > 1e-12) {
                n_view = cr * inverseSqrt(cl2);
            }
        }
        let v_dir = -p_view * inverseSqrt(max(dot(p_view, p_view), 1e-6));
        if (dot(n_view, v_dir) < 0.0) {
            n_view = -n_view;
        }

        var light_accum = vec3f(0.0);
        let base_albedo = max(color, vec3f(0.04));
        for (var i = 0u; i < u.point_light_count; i = i + 1u) {
            let pl = u.lights[i];
            let to_l = pl.pos_view - p_view;
            let dist2 = dot(to_l, to_l);
            let r2 = pl.radius * pl.radius;
            if (dist2 >= r2 || pl.radius <= 0.001) {
                continue;
            }
            let dist = sqrt(max(dist2, 1e-4));
            let l_dir = to_l / dist;
            // Smooth windowed falloff (kills hard edge cutoff)
            let norm_d = dist / pl.radius;
            let win = max(1.0 - norm_d * norm_d, 0.0);
            let atten = (win * win) / (1.0 + norm_d * norm_d * 4.0);
            // Warm wrapped diffuse so faces & rounded stones read smoothly
            let ndl = clamp((dot(n_view, l_dir) + 0.35) / 1.35, 0.0, 1.0);
            let h = normalize(l_dir + v_dir);
            let spec = pow(max(dot(n_view, h), 0.0), 20.0) * u.point_spec_strength;
            light_accum += pl.color * (pl.intensity * atten) * (base_albedo * ndl + vec3f(spec));
        }
        color += light_accum;
    }

    // Add controlled thresholded filmic bloom
    if (u.bloom_intensity > 0.001) {
        let bloom = textureSampleLevel(bloom_tex, linear_samp, in.uv, 0.0).rgb;
        color += bloom * u.bloom_intensity;
    }

    // Exposure
    color *= u.exposure;

    // Lifted rich blacks (kill muddy brown/black crush) + warm/cool split toning
    let luma_pre = dot(color, vec3f(0.2126, 0.7152, 0.0722));
    if (!is_sky) {
        let shadow_w = clamp(1.0 - smoothstep(0.0, 0.55, luma_pre), 0.0, 1.0);
        let highlight_w = smoothstep(0.32, 1.0, luma_pre);
        // Cool indigo-slate shadows (#263854) & warm golden-cream highlights (#FFE6B8)
        let sh_lift = u.shadow_tint * (u.shadow_lift * shadow_w);
        color = max(color + sh_lift, vec3f(0.0));
        let tint_sh = mix(vec3f(1.0), u.shadow_tint * 2.15 + vec3f(0.22), shadow_w * u.split_tone_strength);
        let tint_hi = mix(vec3f(1.0), u.highlight_tint * 1.12, highlight_w * u.split_tone_strength * 0.85);
        color *= tint_sh * tint_hi;
    }

    // Minimal AgX filmic tone map (keeps highlights creamy, zero neon clipping)
    if (u.agx_enabled > 0.5) {
        // Gentle roll-off blend for sky so cerulean blues stay vibrant
        let mapped = apply_minimal_agx(color, u.agx_punch, u.agx_look_sat);
        color = mix(color / (vec3f(1.0) + color), mapped, select(0.92, 0.65, is_sky));
    } else {
        color = color / (vec3f(1.0) + color * 0.5);
    }

    // Gentle contrast & saturation polish
    color = clamp((color - vec3f(0.5)) * u.contrast + vec3f(0.5), vec3f(0.0), vec3f(1.0));
    let luma_post = dot(color, vec3f(0.2126, 0.7152, 0.0722));
    color = clamp(mix(vec3f(luma_post), color, u.saturation), vec3f(0.0), vec3f(1.0));

    let graded_srgb = linear_to_srgb(color);
    let final_rgb = mix(orig_srgb.rgb, graded_srgb, w);
    return vec4f(clamp(final_rgb, vec3f(0.0), vec3f(1.0)), orig_srgb.a);
}
)";

// Persistent GPU state owned by remaster_pass (render worker creates lazily).
struct BloomTargets {
    uint32_t width = 0;
    uint32_t height = 0;
    wgpu::Texture texA;
    wgpu::TextureView viewA;
    wgpu::Texture texB;
    wgpu::TextureView viewB;
};

struct RetiredBloomTargets {
    BloomTargets targets;
    int framesLeft = 0;
};

struct GpuState {
    bool initialized = false;
    wgpu::Sampler linearSampler;
    wgpu::Texture dummyNormal;
    wgpu::TextureView dummyNormalView;
    wgpu::Texture dummyBloom;
    wgpu::TextureView dummyBloomView;

    wgpu::BindGroupLayout bloomBgl;
    wgpu::PipelineLayout bloomPl;
    wgpu::RenderPipeline bloomExtractPipe;
    wgpu::RenderPipeline bloomBlurPipe;

    wgpu::BindGroupLayout compositeBgl;
    wgpu::PipelineLayout compositePl;
    wgpu::RenderPipeline compositePipe;
    uint64_t compositeLayoutKey = 0;
    bool compositeLayoutValid = false;

    BloomTargets bloom;
    std::vector<RetiredBloomTargets> retired;
};

GpuState g_gpu;
aurora::gfx::EncoderTaskId g_bloomTaskId = aurora::gfx::InvalidEncoderTask;
aurora::gfx::DrawTypeId g_compositeDrawId = aurora::gfx::InvalidDrawType;

// External .wgsl hot-reload state (game thread reads files, worker rebuilds pipelines on gen bump).
std::mutex g_shaderMutex;
std::string g_bloomWgslOverride;
std::string g_compositeWgslOverride;
std::atomic<uint32_t> g_shaderGen{1};
uint32_t g_gpuBloomShaderGen = 0;
uint32_t g_gpuCompositeShaderGen = 0;

std::string try_read_wgsl_override(const char* filename, bool& outLoaded) {
    outLoaded = false;
    const std::array<std::filesystem::path, 2> candidates = {
        ConfigPath / "remaster_shaders" / filename,
        std::filesystem::path("/storage/emulated/0/Download/Dusk/remaster_shaders") / filename,
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) {
            continue;
        }
        std::ifstream in(p, std::ios::in | std::ios::binary);
        if (!in.is_open()) {
            continue;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();
        if (!content.empty()) {
            outLoaded = true;
            DuskLog.info("Remaster WGSL override loaded: {} ({} bytes)", p.string(), content.size());
            return content;
        }
    }
    return {};
}

void reload_wgsl_overrides_game_thread(bool isManual) {
    bool bloomFromFile = false;
    bool compFromFile = false;
    std::string bloomSrc = try_read_wgsl_override("bloom.wgsl", bloomFromFile);
    std::string compSrc = try_read_wgsl_override("composite.wgsl", compFromFile);
    {
        std::lock_guard lock(g_shaderMutex);
        g_bloomWgslOverride = std::move(bloomSrc);
        g_compositeWgslOverride = std::move(compSrc);
    }
    auto& diag = mutable_diagnostics();
    diag.bloomShaderFromFile = bloomFromFile;
    diag.compositeShaderFromFile = compFromFile;
    if (isManual) {
        diag.shaderReloadCount += 1;
    }
    g_shaderGen.fetch_add(1u, std::memory_order_release);
}

void build_bloom_pipelines(const wgpu::Device& device) {
    std::string srcCopy;
    {
        std::lock_guard lock(g_shaderMutex);
        srcCopy = g_bloomWgslOverride;
    }
    const char* code = srcCopy.empty() ? kBloomWgsl : srcCopy.c_str();
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = code;
    wgpu::ShaderModuleDescriptor smDesc{};
    smDesc.nextInChain = &wgsl;
    smDesc.label = "Remaster Bloom Shader";
    auto mod = device.CreateShaderModule(&smDesc);

    auto make_bloom_pipe = [&](const char* label, const char* entry) {
        wgpu::ColorTargetState target{};
        target.format = wgpu::TextureFormat::RGBA16Float;
        target.writeMask = wgpu::ColorWriteMask::All;
        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = entry;
        fs.targetCount = 1;
        fs.targets = &target;
        wgpu::RenderPipelineDescriptor pd{};
        pd.label = label;
        pd.layout = g_gpu.bloomPl;
        pd.vertex.module = mod;
        pd.vertex.entryPoint = "vs_main";
        pd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        pd.multisample.count = 1;
        pd.multisample.mask = UINT32_MAX;
        pd.fragment = &fs;
        return device.CreateRenderPipeline(&pd);
    };
    g_gpu.bloomExtractPipe = make_bloom_pipe("Remaster Bloom Extract", "fs_extract");
    g_gpu.bloomBlurPipe = make_bloom_pipe("Remaster Bloom Blur", "fs_blur");
    g_gpuBloomShaderGen = g_shaderGen.load(std::memory_order_acquire);
}

// Game-thread cached camera & state
struct FrameCache {
    bool hasCamera = false;
    Mtx viewMtx{};
    Mtx44 projMtx{};
    bool isExterior = false;
    bool isDarkWorld = false;
    bool isMono = false;
    float effectWeight = 0.0f;
    float col0Weight = 0.0f;
    bool weightInitialized = false;
    bool normalRequested = false;
};

FrameCache g_cache;

// Small 4x4 matrix inversion helper (row-major game convention -> column-major GLSL/WGSL).
bool invert_mat4(const float m[16], float invOut[16]) {
    float inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] +
             m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] -
             m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] +
             m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] -
              m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] -
             m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] +
             m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] -
             m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] +
              m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] +
             m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] -
             m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] +
              m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] -
              m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] -
             m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] +
             m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] -
              m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] +
              m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

    const float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (std::fabs(det) < 1e-12f) {
        return false;
    }
    const float invDet = 1.0f / det;
    for (int i = 0; i < 16; ++i) {
        invOut[i] = inv[i] * invDet;
    }
    return true;
}

wgpu::Texture create_1x1_texture(const wgpu::Device& device, const wgpu::Queue& queue,
    wgpu::TextureFormat fmt, const uint8_t* data, size_t dataSize, const char* label) {
    wgpu::TextureDescriptor desc{};
    desc.label = label;
    desc.size = {1, 1, 1};
    desc.format = fmt;
    desc.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
    auto tex = device.CreateTexture(&desc);
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = tex;
    wgpu::TexelCopyBufferLayout layout{};
    layout.bytesPerRow = static_cast<uint32_t>(dataSize);
    layout.rowsPerImage = 1;
    wgpu::Extent3D ext{1, 1, 1};
    queue.WriteTexture(&dst, data, dataSize, &layout, &ext);
    return tex;
}

void ensure_shared_resources(const wgpu::Device& device, const wgpu::Queue& queue) {
    if (g_gpu.initialized) {
        return;
    }

    wgpu::SamplerDescriptor sampDesc{};
    sampDesc.label = "Remaster Linear Sampler";
    sampDesc.magFilter = wgpu::FilterMode::Linear;
    sampDesc.minFilter = wgpu::FilterMode::Linear;
    sampDesc.mipmapFilter = wgpu::MipmapFilterMode::Linear;
    sampDesc.addressModeU = wgpu::AddressMode::ClampToEdge;
    sampDesc.addressModeV = wgpu::AddressMode::ClampToEdge;
    g_gpu.linearSampler = device.CreateSampler(&sampDesc);

    const uint8_t dummyNrm[4] = {128, 128, 255, 0};
    g_gpu.dummyNormal = create_1x1_texture(device, queue, wgpu::TextureFormat::RGBA8Unorm,
        dummyNrm, sizeof(dummyNrm), "Remaster Dummy Normal");
    g_gpu.dummyNormalView = g_gpu.dummyNormal.CreateView();

    const uint16_t dummyHalf[4] = {0, 0, 0, 0};
    g_gpu.dummyBloom = create_1x1_texture(device, queue, wgpu::TextureFormat::RGBA16Float,
        reinterpret_cast<const uint8_t*>(dummyHalf), sizeof(dummyHalf), "Remaster Dummy Bloom");
    g_gpu.dummyBloomView = g_gpu.dummyBloom.CreateView();

    // Bloom pipeline layout & pipelines
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> entries{};
        entries[0].binding = 0;
        entries[0].visibility = wgpu::ShaderStage::Fragment;
        entries[0].buffer.type = wgpu::BufferBindingType::Uniform;
        entries[1].binding = 1;
        entries[1].visibility = wgpu::ShaderStage::Fragment;
        entries[1].texture.sampleType = wgpu::TextureSampleType::Float;
        entries[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        entries[2].binding = 2;
        entries[2].visibility = wgpu::ShaderStage::Fragment;
        entries[2].sampler.type = wgpu::SamplerBindingType::Filtering;

        wgpu::BindGroupLayoutDescriptor bglDesc{};
        bglDesc.entryCount = entries.size();
        bglDesc.entries = entries.data();
        g_gpu.bloomBgl = device.CreateBindGroupLayout(&bglDesc);

        wgpu::PipelineLayoutDescriptor plDesc{};
        plDesc.bindGroupLayoutCount = 1;
        plDesc.bindGroupLayouts = &g_gpu.bloomBgl;
        g_gpu.bloomPl = device.CreatePipelineLayout(&plDesc);

        build_bloom_pipelines(device);
    }

    // Composite bind group layout
    {
        std::array<wgpu::BindGroupLayoutEntry, 6> entries{};
        entries[0].binding = 0;
        entries[0].visibility = wgpu::ShaderStage::Fragment;
        entries[0].buffer.type = wgpu::BufferBindingType::Uniform;
        entries[1].binding = 1;
        entries[1].visibility = wgpu::ShaderStage::Fragment;
        entries[1].texture.sampleType = wgpu::TextureSampleType::Float;
        entries[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        entries[2].binding = 2;
        entries[2].visibility = wgpu::ShaderStage::Fragment;
        entries[2].texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        entries[2].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        entries[3].binding = 3;
        entries[3].visibility = wgpu::ShaderStage::Fragment;
        entries[3].texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        entries[3].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        entries[4].binding = 4;
        entries[4].visibility = wgpu::ShaderStage::Fragment;
        entries[4].texture.sampleType = wgpu::TextureSampleType::Float;
        entries[4].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        entries[5].binding = 5;
        entries[5].visibility = wgpu::ShaderStage::Fragment;
        entries[5].sampler.type = wgpu::SamplerBindingType::Filtering;

        wgpu::BindGroupLayoutDescriptor bglDesc{};
        bglDesc.entryCount = entries.size();
        bglDesc.entries = entries.data();
        g_gpu.compositeBgl = device.CreateBindGroupLayout(&bglDesc);

        wgpu::PipelineLayoutDescriptor plDesc{};
        plDesc.bindGroupLayoutCount = 1;
        plDesc.bindGroupLayouts = &g_gpu.compositeBgl;
        g_gpu.compositePl = device.CreatePipelineLayout(&plDesc);
    }

    g_gpu.initialized = true;
}

void tick_retired_targets() {
    for (auto it = g_gpu.retired.begin(); it != g_gpu.retired.end();) {
        it->framesLeft -= 1;
        if (it->framesLeft <= 0) {
            it = g_gpu.retired.erase(it);
        } else {
            ++it;
        }
    }
}

void ensure_bloom_targets(const wgpu::Device& device, uint32_t width, uint32_t height) {
    const uint32_t bw = std::max(1u, width / 2u);
    const uint32_t bh = std::max(1u, height / 2u);
    if (g_gpu.bloom.texA && g_gpu.bloom.width == bw && g_gpu.bloom.height == bh) {
        return;
    }
    if (g_gpu.bloom.texA) {
        g_gpu.retired.push_back({std::move(g_gpu.bloom), 6});
        g_gpu.bloom = BloomTargets{};
    }
    wgpu::TextureDescriptor td{};
    td.size = {bw, bh, 1};
    td.format = wgpu::TextureFormat::RGBA16Float;
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
    td.label = "Remaster Bloom A";
    g_gpu.bloom.texA = device.CreateTexture(&td);
    g_gpu.bloom.viewA = g_gpu.bloom.texA.CreateView();
    td.label = "Remaster Bloom B";
    g_gpu.bloom.texB = device.CreateTexture(&td);
    g_gpu.bloom.viewB = g_gpu.bloom.texB.CreateView();
    g_gpu.bloom.width = bw;
    g_gpu.bloom.height = bh;
}

void ensure_composite_pipeline(const wgpu::Device& device, const aurora::gfx::RenderTargetLayout& layout) {
    const uint32_t currentGen = g_shaderGen.load(std::memory_order_acquire);
    if (g_gpu.compositePipe && g_gpu.compositeLayoutValid &&
        g_gpu.compositeLayoutKey == layout.key && g_gpuCompositeShaderGen == currentGen) {
        return;
    }
    g_gpu.compositePipe = nullptr;
    if (layout.colorAttachmentCount == 0) {
        g_gpu.compositeLayoutValid = false;
        return;
    }

    std::string srcCopy;
    {
        std::lock_guard lock(g_shaderMutex);
        srcCopy = g_compositeWgslOverride;
    }
    const char* code = srcCopy.empty() ? kCompositeWgsl : srcCopy.c_str();
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = code;
    wgpu::ShaderModuleDescriptor smDesc{};
    smDesc.nextInChain = &wgsl;
    smDesc.label = "Remaster Composite Shader";
    auto mod = device.CreateShaderModule(&smDesc);
    g_gpuCompositeShaderGen = currentGen;

    std::array<wgpu::ColorTargetState, aurora::gfx::MaxColorAttachments> targets{};
    const uint32_t count = std::min<uint32_t>(layout.colorAttachmentCount, aurora::gfx::MaxColorAttachments);
    for (uint32_t i = 0; i < count; ++i) {
        targets[i].format = layout.colorAttachments[i].format;
        // Write ONLY scene color; keep authored normal attachment intact!
        targets[i].writeMask = (i == aurora::gfx::SceneColorAttachmentIndex)
                                   ? wgpu::ColorWriteMask::All
                                   : wgpu::ColorWriteMask::None;
    }

    wgpu::FragmentState fs{};
    fs.module = mod;
    fs.entryPoint = "fs_main";
    fs.targetCount = count;
    fs.targets = targets.data();

    wgpu::DepthStencilState ds{};
    ds.format = layout.depthStencilFormat;
    ds.depthWriteEnabled = false;
    ds.depthCompare = wgpu::CompareFunction::Always;

    wgpu::RenderPipelineDescriptor pd{};
    pd.label = "Remaster Composite Pipeline";
    pd.layout = g_gpu.compositePl;
    pd.vertex.module = mod;
    pd.vertex.entryPoint = "vs_main";
    pd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    pd.multisample.count = layout.sampleCount;
    pd.multisample.mask = UINT32_MAX;
    pd.fragment = &fs;
    if (layout.depthStencilFormat != wgpu::TextureFormat::Undefined) {
        pd.depthStencil = &ds;
    }
    g_gpu.compositePipe = device.CreateRenderPipeline(&pd);
    g_gpu.compositeLayoutKey = layout.key;
    g_gpu.compositeLayoutValid = true;
}

void bloom_task_callback(const aurora::gfx::EncoderTaskContext& ctx,
    const wgpu::CommandEncoder& cmd, const void* payloadPtr, size_t payloadSize, void*) {
    if (payloadSize != sizeof(BloomTaskPayload)) {
        return;
    }
    const auto& payload = *static_cast<const BloomTaskPayload*>(payloadPtr);
    if (!payload.enabled || payload.sceneColor == nullptr) {
        return;
    }

    ensure_shared_resources(ctx.device, ctx.queue);
    if (g_gpuBloomShaderGen != g_shaderGen.load(std::memory_order_acquire)) {
        build_bloom_pipelines(ctx.device);
    }
    tick_retired_targets();
    ensure_bloom_targets(ctx.device, payload.width, payload.height);

    auto run_pass = [&](const wgpu::RenderPipeline& pipe, const wgpu::TextureView& dst,
                        const wgpu::TextureView& src, uint32_t uOffset, uint32_t uSize,
                        const char* label) {
        std::array<wgpu::BindGroupEntry, 3> bge{};
        bge[0].binding = 0;
        bge[0].buffer = ctx.uniformBuffer;
        bge[0].offset = uOffset;
        bge[0].size = uSize;
        bge[1].binding = 1;
        bge[1].textureView = src;
        bge[2].binding = 2;
        bge[2].sampler = g_gpu.linearSampler;
        wgpu::BindGroupDescriptor bgDesc{};
        bgDesc.layout = g_gpu.bloomBgl;
        bgDesc.entryCount = bge.size();
        bgDesc.entries = bge.data();
        auto bg = ctx.device.CreateBindGroup(&bgDesc);

        wgpu::RenderPassColorAttachment ca{};
        ca.view = dst;
        ca.loadOp = wgpu::LoadOp::Clear;
        ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpd{};
        rpd.label = label;
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;
        auto pass = cmd.BeginRenderPass(&rpd);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, bg);
        pass.Draw(3);
        pass.End();
    };

    auto borrow_view = [](WGPUTextureView raw) -> wgpu::TextureView {
        if (raw == nullptr) {
            return {};
        }
        wgpuTextureViewAddRef(raw);
        return wgpu::TextureView::Acquire(raw);
    };
    const wgpu::TextureView sceneView = borrow_view(payload.sceneColor);
    run_pass(g_gpu.bloomExtractPipe, g_gpu.bloom.viewA, sceneView,
        payload.uniformOffset, payload.uniformSize, "Remaster Bloom Extract");
    run_pass(g_gpu.bloomBlurPipe, g_gpu.bloom.viewB, g_gpu.bloom.viewA,
        payload.uniformOffset, payload.uniformSize, "Remaster Bloom Blur H");
    run_pass(g_gpu.bloomBlurPipe, g_gpu.bloom.viewA, g_gpu.bloom.viewB,
        payload.uniformVOffset, payload.uniformVSize, "Remaster Bloom Blur V");
}

void composite_draw_callback(const aurora::gfx::DrawContext& ctx,
    const wgpu::RenderPassEncoder& pass, const void* payloadPtr, size_t payloadSize, void*) {
    if (payloadSize != sizeof(CompositeDrawPayload)) {
        return;
    }
    const auto& payload = *static_cast<const CompositeDrawPayload*>(payloadPtr);
    if (payload.sceneColor == nullptr || payload.sceneDepth == nullptr) {
        return;
    }

    ensure_shared_resources(ctx.device, ctx.queue);
    ensure_composite_pipeline(ctx.device, ctx.layout);
    if (!g_gpu.compositePipe) {
        return;
    }

    auto borrow_view = [](WGPUTextureView raw) -> wgpu::TextureView {
        if (raw == nullptr) {
            return {};
        }
        wgpuTextureViewAddRef(raw);
        return wgpu::TextureView::Acquire(raw);
    };
    const wgpu::TextureView colorView = borrow_view(payload.sceneColor);
    const wgpu::TextureView depthView = borrow_view(payload.sceneDepth);
    const wgpu::TextureView normalView = (payload.sceneNormal != nullptr)
                                             ? borrow_view(payload.sceneNormal)
                                             : g_gpu.dummyNormalView;
    const wgpu::TextureView bloomView = g_gpu.bloom.viewA ? g_gpu.bloom.viewA : g_gpu.dummyBloomView;

    std::array<wgpu::BindGroupEntry, 6> bge{};
    bge[0].binding = 0;
    bge[0].buffer = ctx.uniformBuffer;
    bge[0].offset = payload.uniformOffset;
    bge[0].size = payload.uniformSize;
    bge[1].binding = 1;
    bge[1].textureView = colorView;
    bge[2].binding = 2;
    bge[2].textureView = depthView;
    bge[3].binding = 3;
    bge[3].textureView = normalView;
    bge[4].binding = 4;
    bge[4].textureView = bloomView;
    bge[5].binding = 5;
    bge[5].sampler = g_gpu.linearSampler;

    wgpu::BindGroupDescriptor bgDesc{};
    bgDesc.layout = g_gpu.compositeBgl;
    bgDesc.entryCount = bge.size();
    bgDesc.entries = bge.data();
    auto bg = ctx.device.CreateBindGroup(&bgDesc);

    pass.SetPipeline(g_gpu.compositePipe);
    pass.SetBindGroup(0, bg);
    pass.Draw(3);
}

void ensure_registered() {
    static bool s_loadedOverridesOnce = false;
    if (!s_loadedOverridesOnce) {
        s_loadedOverridesOnce = true;
        reload_wgsl_overrides_game_thread(false);
    }
    if (g_bloomTaskId == aurora::gfx::InvalidEncoderTask) {
        g_bloomTaskId = aurora::gfx::register_encoder_task_type({
            .label = "Remaster Bloom",
            .callback = bloom_task_callback,
        });
    }
    if (g_compositeDrawId == aurora::gfx::InvalidDrawType) {
        g_compositeDrawId = aurora::gfx::register_draw_type({
            .label = "Remaster Composite",
            .draw = composite_draw_callback,
        });
    }
}

bool evaluate_exterior_flag() {
    auto* stage = dComIfGp_getStage();
    if (stage == nullptr) {
        return false;
    }
    auto* stagInfo = stage->getStagInfo();
    if (stagInfo == nullptr) {
        return false;
    }
    return dStage_stagInfo_GetSTType(stagInfo) == ST_FIELD;
}

void disable_aurora_remaster_uniforms() {
    AuroraRemasterParams p{};
    p.world_up[1] = 1.0f;
    AuroraGXSync();
    aurora_set_remaster_params(&p);
}

void transform_point(const Mtx m, const float in[3], float out[3]) {
    out[0] = m[0][0] * in[0] + m[0][1] * in[1] + m[0][2] * in[2] + m[0][3];
    out[1] = m[1][0] * in[0] + m[1][1] * in[1] + m[1][2] * in[2] + m[1][3];
    out[2] = m[2][0] * in[0] + m[2][1] * in[1] + m[2][2] * in[2] + m[2][3];
}

void transform_dir(const Mtx m, const float in[3], float out[3]) {
    const float x = m[0][0] * in[0] + m[0][1] * in[1] + m[0][2] * in[2];
    const float y = m[1][0] * in[0] + m[1][1] * in[1] + m[1][2] * in[2];
    const float z = m[2][0] * in[0] + m[2][1] * in[1] + m[2][2] * in[2];
    const float len = std::sqrt(x * x + y * y + z * z);
    if (len > 1e-5f) {
        out[0] = x / len;
        out[1] = y / len;
        out[2] = z / len;
    } else {
        out[0] = 0.0f;
        out[1] = 1.0f;
        out[2] = 0.0f;
    }
}

uint32_t gather_point_lights(const Mtx viewMtx, const RemasterSettings& s,
    GpuPointLight outLights[kMaxPointLights]) {
    if (!s.pointLightsEnabled || s.pointLightIntensity <= 0.001f) {
        return 0;
    }

    struct Candidate {
        GpuPointLight gpu;
        float score = 0.0f;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(40);

    auto push_inf = [&](const LIGHT_INFLUENCE* inf) {
        if (inf == nullptr) {
            return;
        }
        const float powVal = inf->mPow;
        if (powVal <= 1.0f || !std::isfinite(powVal)) {
            return;
        }
        const float r = std::clamp(static_cast<float>(inf->mColor.r) / 255.0f, 0.0f, 2.0f);
        const float g = std::clamp(static_cast<float>(inf->mColor.g) / 255.0f, 0.0f, 2.0f);
        const float b = std::clamp(static_cast<float>(inf->mColor.b) / 255.0f, 0.0f, 2.0f);
        const float lum = r * 0.2126f + g * 0.7152f + b * 0.0722f;
        if (lum <= 0.02f) {
            return;
        }
        const float wp[3] = {inf->mPosition.x, inf->mPosition.y, inf->mPosition.z};
        if (!std::isfinite(wp[0]) || !std::isfinite(wp[1]) || !std::isfinite(wp[2])) {
            return;
        }
        float vp[3];
        transform_point(viewMtx, wp, vp);
        // Behind camera far check
        const float radius = std::clamp(powVal * s.pointLightRadiusScale, 40.0f, 2400.0f);
        if (vp[2] > radius) {
            return;
        }
        const float dist = std::sqrt(vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]);
        if (dist > 4500.0f + radius) {
            return;
        }
        Candidate c{};
        c.gpu.posView[0] = vp[0];
        c.gpu.posView[1] = vp[1];
        c.gpu.posView[2] = vp[2];
        c.gpu.radius = radius;
        c.gpu.color[0] = r;
        c.gpu.color[1] = g;
        c.gpu.color[2] = b;
        c.gpu.intensity = s.pointLightIntensity * std::clamp(lum * 1.4f, 0.15f, 1.8f);
        c.score = (lum * radius) / (dist + 120.0f);
        candidates.push_back(c);
    };

    for (int i = 0; i < 30; ++i) {
        push_inf(&g_env_light.mLightInfluence[i]);
    }
    for (int i = 0; i < 5; ++i) {
        push_inf(g_env_light.efplight[i]);
    }
    for (int i = 0; i < 100; ++i) {
        push_inf(g_env_light.pointlight[i]);
    }

    std::sort(candidates.begin(), candidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

    const uint32_t count = static_cast<uint32_t>(std::min(candidates.size(), kMaxPointLights));
    for (uint32_t i = 0; i < count; ++i) {
        outLights[i] = candidates[i].gpu;
    }
    return count;
}

}  // namespace

void begin_scene(const view_class* gameView, const view_port_class*) {
    auto& s = settings();
    auto& diag = mutable_diagnostics();

    if (gameView == nullptr) {
        g_cache.hasCamera = false;
        disable_aurora_remaster_uniforms();
        return;
    }

    std::memcpy(g_cache.viewMtx, gameView->viewMtx, sizeof(Mtx));
    std::memcpy(g_cache.projMtx, gameView->projMtx, sizeof(Mtx44));
    g_cache.hasCamera = true;

    const bool isExterior = evaluate_exterior_flag();
    const bool isDarkWorld = (dKy_darkworld_check() != 0);
    auto* bloom = mDoGph_gInf_c::getBloom();
    const bool isMono = (bloom != nullptr && bloom->getMonoColor() != nullptr &&
                         bloom->getMonoColor()->a != 0);

    g_cache.isExterior = isExterior;
    g_cache.isDarkWorld = isDarkWorld;
    g_cache.isMono = isMono;

    // Special-state targets
    float targetEffect = s.enabled ? 1.0f : 0.0f;
    if (s.respectDarkWorld && isDarkWorld) {
        targetEffect = 0.0f;
    }
    if (s.respectMonoFilter && isMono) {
        targetEffect = 0.0f;
    }
    float targetCol0 = targetEffect;
    if (s.respectInteriors && !isExterior) {
        targetCol0 *= std::clamp(s.interiorDemudScale, 0.0f, 1.0f);
    }

    if (!g_cache.weightInitialized) {
        g_cache.effectWeight = targetEffect;
        g_cache.col0Weight = targetCol0;
        g_cache.weightInitialized = true;
    } else {
        g_cache.effectWeight += (targetEffect - g_cache.effectWeight) * 0.14f;
        g_cache.col0Weight += (targetCol0 - g_cache.col0Weight) * 0.14f;
        if (std::fabs(g_cache.effectWeight - targetEffect) < 0.005f) {
            g_cache.effectWeight = targetEffect;
        }
        if (std::fabs(g_cache.col0Weight - targetCol0) < 0.005f) {
            g_cache.col0Weight = targetCol0;
        }
    }

    diag.isExterior = isExterior;
    diag.isDarkWorld = isDarkWorld;
    diag.isMono = isMono;
    diag.daytimeHour = g_env_light.daytime / 15.0f;
    diag.effectWeight = g_cache.effectWeight;
    diag.col0ActiveWeight = g_cache.col0Weight;

    // Upload Aurora runtime uniforms for 3D scene pass (zero shader permutation bloat).
    AuroraRemasterParams p{};
    const float upWorld[3] = {0.0f, 1.0f, 0.0f};
    float upView[3];
    transform_dir(g_cache.viewMtx, upWorld, upView);
    p.demud[0] = g_cache.col0Weight;
    p.demud[1] = std::clamp(s.col0DemudStrength, 0.0f, 1.0f);
    p.demud[2] = std::clamp(s.col0Lift, 0.0f, 0.5f);
    p.demud[3] = std::clamp(s.col0DesatOlive, 0.0f, 1.0f);
    p.hemi_sky[0] = s.hemiSkyColor[0];
    p.hemi_sky[1] = s.hemiSkyColor[1];
    p.hemi_sky[2] = s.hemiSkyColor[2];
    p.hemi_sky[3] = std::clamp(s.hemiSkyStrength, 0.0f, 1.0f);
    p.hemi_ground[0] = s.hemiGroundColor[0];
    p.hemi_ground[1] = s.hemiGroundColor[1];
    p.hemi_ground[2] = s.hemiGroundColor[2];
    p.hemi_ground[3] = std::clamp(s.hemiGroundStrength, 0.0f, 1.0f);
    p.world_up[0] = upView[0];
    p.world_up[1] = upView[1];
    p.world_up[2] = upView[2];
    p.world_up[3] = std::clamp(s.col0WarmBias, 0.0f, 1.0f);

    AuroraGXSync();
    aurora_set_remaster_params(&p);
}

bool should_suppress_vanilla_bloom() {
    const auto& s = settings();
    if (!s.enabled || !s.suppressVanillaBloom) {
        return false;
    }
    if (s.respectDarkWorld && g_cache.isDarkWorld) {
        return false;
    }
    if (s.respectMonoFilter && g_cache.isMono) {
        return false;
    }
    return s.vanillaBloomScale <= 0.001f;
}

float vanilla_bloom_scale() {
    const auto& s = settings();
    if (!s.enabled || !s.suppressVanillaBloom) {
        return 1.0f;
    }
    if ((s.respectDarkWorld && g_cache.isDarkWorld) ||
        (s.respectMonoFilter && g_cache.isMono)) {
        return 1.0f;
    }
    return std::clamp(s.vanillaBloomScale, 0.0f, 1.0f);
}

void run_pre_hud_pass() {
    // Immediately turn off 3D Col0 de-mud & hemisphere bounce so 2D HUD/minimap stay untouched.
    disable_aurora_remaster_uniforms();

    auto& s = settings();
    auto& diag = mutable_diagnostics();
    diag.passExecuted = false;

    if (!g_cache.hasCamera || g_cache.effectWeight <= 0.001f) {
        return;
    }
    if (aurora::gfx::is_offscreen()) {
        return;
    }

    ensure_registered();

    // Resolve color + depth + authored view-space normal (normal latches on frame 1).
    aurora::gfx::ResolveDesc rdesc{
        .color = true,
        .depth = true,
        .normal = true,
    };
    aurora::gfx::ResolvedTargets targets{};
    if (!aurora::gfx::resolve_pass(rdesc, targets)) {
        return;
    }
    if (!targets.color || !targets.depth || targets.width == 0 || targets.height == 0) {
        return;
    }
    const bool hasNormal = static_cast<bool>(targets.normal);
    diag.hasNormals = hasNormal;
    if (!g_cache.normalRequested) {
        g_cache.normalRequested = true;
    }

    // Filmic bloom pyramid (encoder task between passes)
    const bool doBloom = s.filmicBloomEnabled && s.bloomIntensity > 0.001f;
    if (doBloom) {
        BloomUniforms buH{};
        buH.texelSize[0] = 1.0f / static_cast<float>(targets.width);
        buH.texelSize[1] = 1.0f / static_cast<float>(targets.height);
        buH.threshold = s.bloomThreshold;
        buH.knee = s.bloomKnee;
        buH.radius = s.bloomRadius;
        buH.isHorizontal = 1.0f;

        BloomUniforms buV = buH;
        buV.texelSize[0] = 1.0f / static_cast<float>(std::max(1u, targets.width / 2u));
        buV.texelSize[1] = 1.0f / static_cast<float>(std::max(1u, targets.height / 2u));
        buV.isHorizontal = 0.0f;

        const auto rangeH = aurora::gfx::push_uniform(
            reinterpret_cast<const uint8_t*>(&buH), sizeof(buH));
        const auto rangeV = aurora::gfx::push_uniform(
            reinterpret_cast<const uint8_t*>(&buV), sizeof(buV));
        if (rangeH.size != 0 && rangeV.size != 0) {
            BloomTaskPayload tp{};
            tp.sceneColor = targets.color.Get();
            tp.uniformOffset = rangeH.offset;
            tp.uniformSize = rangeH.size;
            tp.uniformVOffset = rangeV.offset;
            tp.uniformVSize = rangeV.size;
            tp.width = targets.width;
            tp.height = targets.height;
            tp.enabled = 1u;
            aurora::gfx::push_encoder_task(g_bloomTaskId, &tp, sizeof(tp));
        }
    }

    // Build CompositeUniforms (Aurora negates proj row 2 for reversed-Z clip depth).
    const bool reversedZ = aurora::gfx::uses_reversed_z();
    float projColMajor[16];
    for (int r = 0; r < 4; ++r) {
        const float sign = (reversedZ && r == 2) ? -1.0f : 1.0f;
        for (int c = 0; c < 4; ++c) {
            projColMajor[c * 4 + r] = g_cache.projMtx[r][c] * sign;
        }
    }
    CompositeUniforms cu{};
    if (!invert_mat4(projColMajor, cu.invProj)) {
        return;
    }
    cu.texelSize[0] = 1.0f / static_cast<float>(targets.width);
    cu.texelSize[1] = 1.0f / static_cast<float>(targets.height);
    cu.effectWeight = g_cache.effectWeight;
    cu.hasNormal = hasNormal ? 1.0f : 0.0f;
    cu.exposure = s.exposure;
    cu.bloomIntensity = doBloom ? s.bloomIntensity : 0.0f;
    cu.splitToneStrength = s.splitToneStrength;
    cu.shadowLift = s.shadowLift;
    cu.highlightTint[0] = s.highlightTint[0];
    cu.highlightTint[1] = s.highlightTint[1];
    cu.highlightTint[2] = s.highlightTint[2];
    cu.contrast = s.contrast;
    cu.shadowTint[0] = s.shadowTint[0];
    cu.shadowTint[1] = s.shadowTint[1];
    cu.shadowTint[2] = s.shadowTint[2];
    cu.saturation = s.saturation;
    cu.agxEnabled = s.agxEnabled ? 1.0f : 0.0f;
    cu.agxPunch = s.agxPunch;
    cu.agxLookSat = s.agxLookSat;
    cu.usesReversedZ = aurora::gfx::uses_reversed_z() ? 1.0f : 0.0f;
    cu.pointSpecStrength = s.pointLightSpecStrength;
    cu.pointLightEnabled = s.pointLightsEnabled ? 1.0f : 0.0f;
    cu.pointLightCount = gather_point_lights(g_cache.viewMtx, s, cu.lights);
    diag.activePointLights = static_cast<int>(cu.pointLightCount);

    const auto cuRange = aurora::gfx::push_uniform(
        reinterpret_cast<const uint8_t*>(&cu), sizeof(cu));
    if (cuRange.size == 0) {
        return;
    }

    CompositeDrawPayload dp{};
    dp.sceneColor = targets.color.Get();
    dp.sceneDepth = targets.depth.Get();
    dp.sceneNormal = hasNormal ? targets.normal.Get() : nullptr;
    dp.uniformOffset = cuRange.offset;
    dp.uniformSize = cuRange.size;
    if (aurora::gfx::push_custom_draw(g_compositeDrawId, &dp, sizeof(dp))) {
        diag.passExecuted = true;
        mark_hotfix_boot_healthy();
    }
}

void request_shader_reload() {
    reload_wgsl_overrides_game_thread(true);
}

void shutdown() {
    if (g_bloomTaskId != aurora::gfx::InvalidEncoderTask) {
        aurora::gfx::unregister_encoder_task_type(g_bloomTaskId);
        g_bloomTaskId = aurora::gfx::InvalidEncoderTask;
    }
    if (g_compositeDrawId != aurora::gfx::InvalidDrawType) {
        aurora::gfx::unregister_draw_type(g_compositeDrawId);
        g_compositeDrawId = aurora::gfx::InvalidDrawType;
    }
    g_gpu = GpuState{};
}

}  // namespace dusk::remaster
