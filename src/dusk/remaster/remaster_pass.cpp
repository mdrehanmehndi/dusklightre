#include "dusk/remaster/remaster_pass.hpp"
#include "dusk/remaster/remaster_flora.hpp"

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
#include <chrono>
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
    float threshold = 0.88f;
    float knee = 0.35f;
    float radius = 2.4f;
    float isHorizontal = 1.0f;
    float _pad0 = 0.f;
    float _pad1 = 0.f;
};
static_assert(sizeof(BloomUniforms) % 16 == 0);

// Strictly 16-byte aligned mat4 + vec4 layout matching WGSL CompositeUniforms byte-for-byte.
struct alignas(16) CompositeUniforms {
    float invProj[16] = {};
    float proj[16] = {};
    float invView[16] = {};
    float camPosTime[4] = {};        // xyz = camera world pos, w = elapsed seconds
    float texelEffect[4] = {};       // xy = texelSize, z = effectWeight, w = hasNormal
    float gradeParams[4] = {};       // x = exposure, y = bloomIntensity, z = splitToneStrength, w = shadowLift
    float highlightContrast[4] = {}; // xyz = highlightTint, w = contrast
    float shadowSat[4] = {};         // xyz = shadowTint, w = saturation
    float agxFlags[4] = {};          // x = agxEnabled, y = agxPunch, z = agxLookSat, w = usesReversedZ
    float pointFlags[4] = {};        // x = pointSpecStrength, y = pointLightEnabled, z = f32(pointLightCount), w = exteriorFactor
    float sunDirElev[4] = {};        // xyz = sunDirWorld, w = sunElevation (-1..1)
    float sunScreen[4] = {};         // xy = sunScreenUV, z = sunInFront (0..1), w = daytimeHour (0..24)
    float skyZenith[4] = {};         // xyz = skyZenithDay, w = skyReplaceWeight (0..1)
    float skyHorizon[4] = {};        // xyz = skyHorizonDay, w = sunGlowStrength
    float cloudParams[4] = {};       // x = coverage, y = softness, z = detail, w = speed
    float mistParams[4] = {};        // x = mistEnabled (0/1), y = aerialHazeDensity, z = aerialHazeStart, w = aerialHazeRange
    float aerialColor[4] = {};       // xyz = aerialHazeColor, w = godRayStrength
    float valleyParams[4] = {};      // x = valleyMistDensity, y = valleyMistHeight, z = valleyMistStart, w = valleyBaseY
    float relightParams[4] = {};     // x = sunDirectBoost, y = sunShadowCoolness, z = contactShadowStrength, w = contactShadowDist
    float aoParams[4] = {};          // x = contactAoStrength, y = contactAoRadius, z = rainFactor, w = snowFactor
    float biomeParams[4] = {};       // x = underwaterFactor, y = underwaterCaustics, z = rainWetnessBoost, w = snowCoolShift
    float vanillaSkyCol[4] = {};     // xyz = vanilla vrbox sky color (0..1), w = sunDirViewX hint (unused, reserved)
    GpuPointLight lights[kMaxPointLights]{};
};
static_assert(sizeof(CompositeUniforms) == 1008);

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

fn srgb_to_lin(c: vec3f) -> vec3f {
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
    let o = u.texel_size * 0.5;
    let c0 = srgb_to_lin(textureSampleLevel(src_tex, src_samp, in.uv + vec2f(-o.x, -o.y), 0.0).rgb);
    let c1 = srgb_to_lin(textureSampleLevel(src_tex, src_samp, in.uv + vec2f( o.x, -o.y), 0.0).rgb);
    let c2 = srgb_to_lin(textureSampleLevel(src_tex, src_samp, in.uv + vec2f(-o.x,  o.y), 0.0).rgb);
    let c3 = srgb_to_lin(textureSampleLevel(src_tex, src_samp, in.uv + vec2f( o.x,  o.y), 0.0).rgb);
    let avg = (c0 + c1 + c2 + c3) * 0.25;
    let bright = min(soft_threshold(avg, u.threshold, max(u.knee, 0.01)), vec3f(6.0));
    return vec4f(bright, 1.0);
}

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4f {
    let dir = select(vec2f(0.0, u.texel_size.y), vec2f(u.texel_size.x, 0.0), u.is_horizontal > 0.5) * u.radius;
    var sum = textureSampleLevel(src_tex, src_samp, in.uv, 0.0).rgb * 0.22702703;
    sum += textureSampleLevel(src_tex, src_samp, in.uv + dir * 1.38461538, 0.0).rgb * 0.31621622;
    sum += textureSampleLevel(src_tex, src_samp, in.uv - dir * 1.38461538, 0.0).rgb * 0.31621622;
    sum += textureSampleLevel(src_tex, src_samp, in.uv + dir * 3.23076923, 0.0).rgb * 0.07027027;
    sum += textureSampleLevel(src_tex, src_samp, in.uv - dir * 3.23076923, 0.0).rgb * 0.07027027;
    return vec4f(sum, 1.0);
}
)";

// Milestone 2A Composite WGSL:
// - Full world-space cerulean/sunset/night/storm/snow sky dome + painterly sculptural cumulus clouds
// - Low-sun Mie glow & radial screen-space god-rays
// - Height-based drifting valley mist + cool sky-blue aerial cliff haze
// - Directional warm-sun vs. cool-shadow sculpting + 10-step screen-space contact shadows + 8-tap contact AO
// - Underwater depth clarity + animated sunlit caustics + rain wetness sheen
// - Dynamic point-light glow + thresholded filmic bloom + split-tone + Minimal AgX
// Zero WGSL reserved keywords, zero function-local arrays, f32 depth/derivatives in uniform control flow.
constexpr const char* kCompositeWgsl = R"(struct PointLight {
    pos_view: vec3f,
    radius: f32,
    color: vec3f,
    intensity: f32,
};

struct CompositeUniforms {
    inv_proj: mat4x4f,
    proj: mat4x4f,
    inv_view: mat4x4f,
    cam_pos_time: vec4f,
    texel_effect: vec4f,
    grade_params: vec4f,
    highlight_contrast: vec4f,
    shadow_sat: vec4f,
    agx_flags: vec4f,
    point_flags: vec4f,
    sun_dir_elev: vec4f,
    sun_screen: vec4f,
    sky_zenith: vec4f,
    sky_horizon: vec4f,
    cloud_params: vec4f,
    mist_params: vec4f,
    aerial_color: vec4f,
    valley_params: vec4f,
    relight_params: vec4f,
    ao_params: vec4f,
    biome_params: vec4f,
    vanilla_sky_col: vec4f,
    lights: array<PointLight, 16>,
};
@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(2) var scene_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_normal_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_tex: texture_2d<f32>;
@group(0) @binding(5) var lin_samp: sampler;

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

fn srgb_to_lin(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }
fn lin_to_srgb(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)); }

fn reconstruct_view_pos(uv: vec2f, raw_depth: f32) -> vec3f {
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, raw_depth, 1.0);
    let vpos = u.inv_proj * ndc;
    return vpos.xyz / max(abs(vpos.w), 1e-6) * select(1.0, -1.0, vpos.w < 0.0);
}

fn reconstruct_view_ray(uv: vec2f) -> vec3f {
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    let vpos = u.inv_proj * ndc;
    let p = vpos.xyz / max(abs(vpos.w), 1e-6) * select(1.0, -1.0, vpos.w < 0.0);
    return normalize(p);
}

fn ign_noise(pix_f: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pix_f, vec2f(0.06711056, 0.00583715))));
}

fn hash21(p_in: vec2f) -> f32 {
    var p = fract(p_in * vec2f(123.34, 456.21));
    p += vec2f(dot(p, p + vec2f(45.32)));
    return fract(p.x * p.y);
}

fn vnoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u2.x),
        mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u2.x),
        u2.y
    );
}

fn fbm5(p_in: vec2f) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.50;
    let rot = mat2x2f(vec2f(0.80, -0.60), vec2f(0.60, 0.80));
    sum += vnoise2(p) * amp; p = rot * p * 2.03 + vec2f(17.1, 31.7); amp *= 0.50;
    sum += vnoise2(p) * amp; p = rot * p * 2.05 + vec2f(11.3, 23.9); amp *= 0.50;
    sum += vnoise2(p) * amp; p = rot * p * 2.07 + vec2f(7.7, 13.3);  amp *= 0.50;
    sum += vnoise2(p) * amp; p = rot * p * 2.04 + vec2f(5.3, 19.1);  amp *= 0.50;
    sum += vnoise2(p) * amp;
    return sum;
}

fn eval_cloud_density(uv: vec2f, detail_amt: f32, coverage: f32, softness: f32) -> f32 {
    let base_n = fbm5(uv * 0.78);
    let warp_n = vnoise2(uv * 1.95 + vec2f(base_n * 1.35, -base_n * 1.05));
    let combined = mix(base_n, base_n * 0.66 + warp_n * 0.44, detail_amt);
    let thresh = clamp(0.74 - coverage * 0.42, 0.25, 0.72);
    let edge = max(0.08, softness * 0.28);
    return smoothstep(thresh, thresh + edge, combined);
}

fn eval_sky_gradient(ray_w: vec3f, sun_dir: vec3f, sun_elev: f32, rain_f: f32, snow_f: f32) -> vec3f {
    let day_f = smoothstep(-0.08, 0.24, sun_elev);
    let sunset_f = smoothstep(-0.14, 0.04, sun_elev) * (1.0 - smoothstep(0.10, 0.36, sun_elev));
    let night_f = 1.0 - day_f;

    let ry = clamp(ray_w.y, 0.0, 1.0);
    let grad_t = pow(ry, 0.55);

    var zen = srgb_to_lin(u.sky_zenith.rgb);
    var hor = mix(srgb_to_lin(u.sky_horizon.rgb), vec3f(0.46, 0.68, 0.88), 0.30);

    zen = mix(zen, vec3f(0.045, 0.10, 0.26), sunset_f * 0.82);
    hor = mix(hor, vec3f(0.86, 0.34, 0.14), sunset_f * 0.85);
    zen = mix(zen, vec3f(0.006, 0.013, 0.036), night_f * 0.94);
    hor = mix(hor, vec3f(0.018, 0.035, 0.075), night_f * 0.90);
    zen = mix(zen, vec3f(0.12, 0.30, 0.62), snow_f * 0.60);
    hor = mix(hor, vec3f(0.42, 0.58, 0.76), snow_f * 0.60);
    zen = mix(zen, vec3f(0.08, 0.11, 0.16), rain_f * 0.82);
    hor = mix(hor, vec3f(0.16, 0.20, 0.25), rain_f * 0.82);

    var sky_col = mix(hor, zen, grad_t);
    let sun_dot = max(dot(ray_w, sun_dir), 0.0);
    let clear_sun = day_f * (1.0 - rain_f * 0.82) * u.sky_horizon.w;
    let sun_tint = mix(vec3f(1.0, 0.90, 0.72), vec3f(1.0, 0.54, 0.22), sunset_f);
    sky_col += sun_tint * (pow(sun_dot, 5.0) * 0.16 + pow(sun_dot, 32.0) * 0.32) * clear_sun;
    return sky_col;
}

fn eval_sky_and_clouds(ray_w: vec3f, sun_dir: vec3f, moon_dir: vec3f, sun_elev: f32, rain_f: f32, snow_f: f32) -> vec3f {
    let day_f = smoothstep(-0.08, 0.24, sun_elev);
    let sunset_f = smoothstep(-0.14, 0.04, sun_elev) * (1.0 - smoothstep(0.10, 0.36, sun_elev));
    let night_f = 1.0 - day_f;

    var sky_col = eval_sky_gradient(ray_w, sun_dir, sun_elev, rain_f, snow_f);

    let sun_dot = max(dot(ray_w, sun_dir), 0.0);
    let clear_sun = day_f * (1.0 - rain_f * 0.85) * u.sky_horizon.w;
    let sun_tint = mix(vec3f(1.0, 0.92, 0.74), vec3f(1.0, 0.54, 0.22), sunset_f);
    sky_col += sun_tint * (smoothstep(0.9985, 0.9996, sun_dot) * 2.2) * clear_sun;

    // Night stars + crisp Moon disc and lunar halo
    if (night_f > 0.15 && rain_f < 0.65) {
        let clear_night = night_f * (1.0 - rain_f * 0.85);
        if (ray_w.y > 0.06) {
            let st_cell = floor((ray_w.xz / (ray_w.y + 0.18)) * 120.0);
            let st_h = hash21(st_cell);
            let twk = 0.75 + 0.25 * sin(u.cam_pos_time.w * 2.1 + st_h * 62.8);
            sky_col += vec3f(0.74, 0.84, 1.0) * smoothstep(0.9958, 0.9997, st_h) * clear_night * twk * 0.95;
        }
        let moon_dot = max(dot(ray_w, moon_dir), 0.0);
        let moon_halo = pow(moon_dot, 14.0) * 0.14 + pow(moon_dot, 96.0) * 0.35;
        let moon_disc = smoothstep(0.9988, 0.99945, moon_dot) * 1.45;
        sky_col += vec3f(0.76, 0.86, 1.0) * (moon_halo + moon_disc) * clear_night;
    }

    let cov = clamp(u.cloud_params.x + rain_f * 0.30 + snow_f * 0.12, 0.0, 0.95);
    if (ray_w.y > 0.01 && cov > 0.02) {
        let t_sec = u.cam_pos_time.w * u.cloud_params.w * 0.018;
        let cld_uv = (ray_w.xz / (ray_w.y + 0.20)) * 1.05 + vec2f(t_sec, t_sec * 0.34);
        let dens = eval_cloud_density(cld_uv, u.cloud_params.z, cov, u.cloud_params.y);
        if (dens > 0.002) {
            let key_dir = select(moon_dir, sun_dir, day_f > 0.35);
            let key_xz = key_dir.xz;
            let key_len = max(length(key_xz), 1e-4);
            let dens_key = eval_cloud_density(cld_uv + (key_xz / key_len) * 0.14, u.cloud_params.z * 0.75, cov, u.cloud_params.y);
            let lit_edge = clamp((dens - dens_key) * 2.4 + 0.56, 0.0, 1.0);
            var cld_top = mix(vec3f(1.08, 1.05, 0.98), vec3f(1.08, 0.62, 0.38), sunset_f);
            var cld_bot = mix(vec3f(0.28, 0.39, 0.56), vec3f(0.22, 0.18, 0.32), sunset_f);
            cld_top = mix(cld_top, vec3f(0.08, 0.12, 0.22), night_f * 0.90);
            cld_bot = mix(cld_bot, vec3f(0.02, 0.035, 0.075), night_f * 0.92);
            cld_top = mix(cld_top, vec3f(0.22, 0.26, 0.31), rain_f * 0.80);
            cld_bot = mix(cld_bot, vec3f(0.08, 0.10, 0.14), rain_f * 0.84);
            var cld_col = mix(cld_bot, cld_top, lit_edge);
            cld_col += sun_tint * pow(sun_dot, 8.0) * (1.0 - dens * 0.50) * 0.38 * clear_sun;
            let hor_fade = smoothstep(0.01, 0.16, ray_w.y);
            sky_col = mix(sky_col, cld_col, clamp(dens * hor_fade * 0.92, 0.0, 0.92));
        }
    }
    return sky_col;
}

fn ggx_spec(n_w: vec3f, v_w: vec3f, l_w: vec3f, rough: f32) -> f32 {
    let h_raw = l_w + v_w;
    let h_len = max(length(h_raw), 1e-5);
    let h = h_raw / h_len;
    let ndh = max(dot(n_w, h), 0.0);
    let ndl = max(dot(n_w, l_w), 0.0);
    let ndv = max(dot(n_w, v_w), 0.001);
    let a = max(rough * rough, 0.025);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let dist_t = a2 / max(3.14159265 * denom * denom, 1e-4);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k);
    let g_l = ndl / (ndl * (1.0 - k) + k);
    return clamp((dist_t * g_v * g_l) / max(4.0 * ndv * ndl + 0.05, 0.05), 0.0, 4.0) * ndl;
}

fn eval_underwater_caustics(pw: vec3f, t_sec: f32) -> f32 {
    let n1 = abs(vnoise2(pw.xz * 0.014 + vec2f(t_sec * 0.18, -t_sec * 0.13)) * 2.0 - 1.0);
    let n2 = abs(vnoise2(pw.xz * 0.021 + vec2f(-t_sec * 0.14, t_sec * 0.21)) * 2.0 - 1.0);
    return pow(clamp(1.0 - min(n1, n2), 0.0, 1.0), 4.0);
}

fn agx_default_contrast_approx(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn apply_minimal_agx(color_in: vec3f, punch: f32, look_sat: f32) -> vec3f {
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
    var c = max(agx_mat * max(color_in, vec3f(0.0)), vec3f(1e-6));
    c = (clamp(log2(c), vec3f(-12.47393), vec3f(4.026069)) + 12.47393) / 16.5;
    c = clamp(agx_default_contrast_approx(c), vec3f(0.0), vec3f(1.0));
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = mix(vec3f(luma), pow(max(c, vec3f(0.0)), vec3f(punch)), look_sat);
    return clamp(pow(max(agx_inv * c, vec3f(0.0)), vec3f(2.2)), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let orig_srgb = textureSampleLevel(scene_color_tex, lin_samp, in.uv, 0.0);
    let w = clamp(u.texel_effect.z, 0.0, 1.0);
    if (w <= 0.001) { return orig_srgb; }

    let dims = textureDimensions(scene_depth_tex);
    let dims_f = vec2f(dims);
    let dims_i = vec2i(dims);
    let pix = clamp(vec2i(in.uv * dims_f), vec2i(0), dims_i - vec2i(1));
    let raw_depth: f32 = textureLoad(scene_depth_tex, pix, 0).r;
    let rev_z = u.agx_flags.w > 0.5;
    let is_sky = select(raw_depth >= 0.99985, raw_depth <= 0.00015, rev_z);

    let p_view = reconstruct_view_pos(in.uv, raw_depth);
    let base_lin = srgb_to_lin(orig_srgb.rgb);
    let base_luma = dot(base_lin, vec3f(0.2126, 0.7152, 0.0722));

    // Hoist ALL screen-space derivatives in strictly uniform control flow (Adreno 750 safe)
    let dpdx_p: vec3f = dpdx(p_view);
    let dpdy_p: vec3f = dpdy(p_view);
    let dlum_dx: f32 = dpdx(base_luma);
    let dlum_dy: f32 = dpdy(base_luma);

    let ray_world = normalize((u.inv_view * vec4f(reconstruct_view_ray(in.uv), 0.0)).xyz);
    let p_world = (u.inv_view * vec4f(p_view, 1.0)).xyz;
    let view_dist = length(p_view);

    let ext_f = clamp(u.point_flags.w, 0.0, 1.0);
    let rain_f = clamp(u.ao_params.z, 0.0, 1.0);
    let snow_f = clamp(u.ao_params.w, 0.0, 1.0);
    let water_f = clamp(u.biome_params.x, 0.0, 1.0);
    let sun_dir_w = normalize(u.sun_dir_elev.xyz);
    let moon_raw = u.vanilla_sky_col.xyz;
    let moon_len = length(moon_raw);
    let moon_dir_w = select(normalize(vec3f(-sun_dir_w.x, max(0.30, -sun_dir_w.y), -sun_dir_w.z)), moon_raw / moon_len, moon_len > 0.1);
    let sun_elev = u.sun_dir_elev.w;
    let day_f = smoothstep(-0.08, 0.24, sun_elev);
    let sunset_f = smoothstep(-0.14, 0.04, sun_elev) * (1.0 - smoothstep(0.10, 0.36, sun_elev));
    let night_f = 1.0 - day_f;

    var color = base_lin;
    let ign = ign_noise(vec2f(pix));

    var n_view = vec3f(0.0, 0.0, 1.0);
    if (!is_sky) {
        if (u.texel_effect.w > 0.5) {
            let n_smp = textureLoad(scene_normal_tex, pix, 0);
            if (n_smp.a > 0.5) {
                let n_raw = n_smp.xyz * 2.0 - 1.0;
                n_view = n_raw * inverseSqrt(max(dot(n_raw, n_raw), 1e-6));
            } else {
                let cr = cross(dpdx_p, dpdy_p);
                n_view = cr * inverseSqrt(max(dot(cr, cr), 1e-12));
            }
        } else {
            let cr = cross(dpdx_p, dpdy_p);
            n_view = cr * inverseSqrt(max(dot(cr, cr), 1e-12));
        }
        let v_dir_chk = -p_view * inverseSqrt(max(dot(p_view, p_view), 1e-6));
        if (dot(n_view, v_dir_chk) < 0.0) { n_view = -n_view; }

        // Subtle micro-surface normal relief derived from luminance gradients (breaks flat cardboard look)
        let near_w = (1.0 - smoothstep(450.0, 2200.0, view_dist)) * clamp(u.vanilla_sky_col.w, 0.0, 1.0);
        let grad_clamp = clamp(vec2f(dlum_dx, dlum_dy), vec2f(-0.18), vec2f(0.18));
        let t_x = dpdx_p * inverseSqrt(max(dot(dpdx_p, dpdx_p), 1e-8));
        let t_y = dpdy_p * inverseSqrt(max(dot(dpdy_p, dpdy_p), 1e-8));
        let micro_n = n_view - (t_x * grad_clamp.x + t_y * grad_clamp.y) * (1.35 * near_w);
        n_view = micro_n * inverseSqrt(max(dot(micro_n, micro_n), 1e-6));
    }
    let n_world = normalize((u.inv_view * vec4f(n_view, 0.0)).xyz);

    // 1. Clean Dynamic Sky Dome, Clouds, Sun & Moon (all outdoor stages)
    if (is_sky && ray_world.y > -0.04 && ext_f > 0.01 && water_f < 0.5 && u.sky_zenith.w > 0.001) {
        let new_sky = eval_sky_and_clouds(ray_world, sun_dir_w, moon_dir_w, sun_elev, rain_f, snow_f);
        let sky_blend = clamp(u.sky_zenith.w * ext_f * (1.0 - water_f), 0.0, 1.0);
        color = mix(color, new_sky, sky_blend);
    }

    // 2. Geometry: Stylized PBR Material Separation, Sky IBL Bounce, Dynamic Sun/Moon Specular & Atmosphere
    if (!is_sky) {
        let v_dir = -p_view * inverseSqrt(max(dot(p_view, p_view), 1e-6));
        let v_world = normalize((u.inv_view * vec4f(v_dir, 0.0)).xyz);

        // Optional Contact AO (off by default when VBAO is active)
        let ao_str = u.ao_params.x;
        if (ao_str > 0.001 && view_dist < 4200.0) {
            let px_rad = clamp((u.ao_params.y * dims_f.y) / max(-p_view.z * 1.4, 60.0), 3.0, 20.0);
            var occ = 0.0;
            let base_ang = ign * 6.2831853;
            for (var k = 0; k < 8; k = k + 1) {
                let fk = f32(k);
                let ang = base_ang + fk * 2.3999632;
                let s_uv = in.uv + vec2f(cos(ang), sin(ang)) * (px_rad * sqrt((fk + 0.5) * 0.125)) * u.texel_effect.xy;
                if (s_uv.x > 0.002 && s_uv.x < 0.998 && s_uv.y > 0.002 && s_uv.y < 0.998) {
                    let s_pix = clamp(vec2i(s_uv * dims_f), vec2i(0), dims_i - vec2i(1));
                    let s_d = textureLoad(scene_depth_tex, s_pix, 0).r;
                    let s_sky = select(s_d >= 0.99985, s_d <= 0.00015, rev_z);
                    if (!s_sky) {
                        let diff = reconstruct_view_pos(s_uv, s_d) - p_view;
                        let d2 = dot(diff, diff);
                        let max_r = max(u.ao_params.y * 2.2, 16.0);
                        if (d2 > 1.0 && d2 < max_r * max_r) {
                            let d_len = sqrt(d2);
                            let fall = 1.0 - (d_len / max_r);
                            occ += clamp(dot(n_view, diff / d_len) - 0.14, 0.0, 1.0) * fall * fall;
                        }
                    }
                }
            }
            let ao_val = clamp((occ * 0.18) * ao_str * (1.0 - smoothstep(2400.0, 4200.0, view_dist)), 0.0, 0.34);
            color *= (1.0 - ao_val) * mix(vec3f(1.0), vec3f(0.84, 0.91, 1.0), ao_val);
        }

        // Optional SSCS (off by default when Twilit Essentials Dynamic Shadows is active)
        var contact_sh = 0.0;
        let sscs_str = u.relight_params.z * ext_f * day_f * (1.0 - rain_f * 0.65) * (1.0 - water_f);
        if (sscs_str > 0.005 && view_dist < 3500.0) {
            let sun_dir_v = normalize(vec3f(dot(u.inv_view[0].xyz, sun_dir_w), dot(u.inv_view[1].xyz, sun_dir_w), dot(u.inv_view[2].xyz, sun_dir_w)));
            let ndl_check = dot(n_world, sun_dir_w);
            if (ndl_check > 0.02) {
                let step_len = min(u.relight_params.w, view_dist * 0.35) * 0.10;
                var hit_acc = 0.0;
                for (var st = 1; st <= 10; st = st + 1) {
                    let probe_v = p_view + sun_dir_v * ((f32(st) - 0.35 + ign * 0.65) * step_len);
                    let clip = u.proj * vec4f(probe_v, 1.0);
                    if (abs(clip.w) < 1e-5) { break; }
                    let ndc_p = clip.xyz / clip.w;
                    let hit_uv = vec2f(ndc_p.x * 0.5 + 0.5, 0.5 - ndc_p.y * 0.5);
                    if (hit_uv.x < 0.01 || hit_uv.x > 0.99 || hit_uv.y < 0.01 || hit_uv.y > 0.99) { break; }
                    let hit_d = textureLoad(scene_depth_tex, clamp(vec2i(hit_uv * dims_f), vec2i(0), dims_i - vec2i(1)), 0).r;
                    let hit_sky = select(hit_d >= 0.99985, hit_d <= 0.00015, rev_z);
                    if (!hit_sky) {
                        let delta = reconstruct_view_pos(hit_uv, hit_d).z - probe_v.z;
                        let bias = 2.2 + view_dist * 0.0025;
                        let thick = 26.0 + view_dist * 0.018;
                        if (delta > bias && delta < thick) {
                            hit_acc = max(hit_acc, 1.0 - smoothstep(thick * 0.6, thick, delta));
                        }
                    }
                }
                contact_sh = hit_acc * sscs_str * smoothstep(0.02, 0.22, ndl_check) * (1.0 - smoothstep(1900.0, 3500.0, view_dist));
            }
        }

        // Stylized PBR Material Separation + Dynamic Sun/Moon Lighting + Live Sky IBL Reflections
        if (ext_f > 0.01 && water_f < 0.8 && (u.relight_params.x > 0.001 || u.relight_params.y > 0.001)) {
            let max_c = max(color.r, max(color.g, color.b));
            let min_c = min(color.r, min(color.g, color.b));
            let sat_c = (max_c - min_c) / max(max_c, 0.02);

            // Surface masks: living foliage vs metallic/smooth accents vs matte stone/wood
            let foliage_m = smoothstep(0.015, 0.11, color.g - max(color.r * 0.94, color.b * 1.04)) * smoothstep(0.04, 0.16, sat_c);
            let spec_accent_m = clamp((1.0 - foliage_m) * (smoothstep(0.45, 0.12, sat_c) * smoothstep(0.12, 0.52, base_luma) + smoothstep(0.28, 0.65, color.r - color.b) * smoothstep(0.22, 0.55, color.g) * 0.65), 0.0, 1.0);
            let up_wet = smoothstep(0.35, 0.88, n_world.y) * rain_f * clamp(u.biome_params.z, 0.0, 1.0);

            let key_dir = select(moon_dir_w, sun_dir_w, day_f > 0.25);
            let key_vis = select(night_f * 0.65, day_f, day_f > 0.25) * (1.0 - rain_f * 0.68);
            let ndl = dot(n_world, key_dir);
            let ndv = max(dot(n_world, v_world), 0.001);
            let fres = pow(clamp(1.0 - ndv, 0.0, 1.0), 4.0);

            let key_col = mix(
                vec3f(0.55, 0.72, 1.0),
                mix(vec3f(1.0, 0.92, 0.78), vec3f(1.0, 0.58, 0.28), sunset_f),
                day_f
            );
            let sky_sh_col = mix(
                vec3f(0.48, 0.62, 0.88),
                mix(vec3f(0.70, 0.84, 1.04), vec3f(0.64, 0.78, 1.04), snow_f * u.biome_params.w),
                day_f
            );

            // Warm directional key lift vs cool sky-bounce shadow fill
            let sun_lit = clamp(ndl, 0.0, 1.0) * (1.0 - contact_sh) * key_vis;
            let sh_amt = clamp(max(1.0 - smoothstep(-0.18, 0.42, ndl), contact_sh), 0.0, 1.0);
            color *= vec3f(1.0) + key_col * (sun_lit * u.relight_params.x * 0.82 * ext_f);
            color *= mix(vec3f(1.0), sky_sh_col * (1.0 - u.relight_params.y * 0.24), sh_amt * u.relight_params.y * ext_f);

            // Foliage backlit emerald-gold translucency (removes dead khaki grass look)
            let back_sun = pow(clamp(dot(-v_world, key_dir) * 0.5 + 0.5, 0.0, 1.0), 2.5) * key_vis;
            let foliage_glow = mix(vec3f(0.18, 0.52, 0.14), vec3f(0.65, 0.48, 0.12), sunset_f);
            color += foliage_glow * color * (foliage_m * (0.28 * sun_lit + 0.32 * back_sun) * u.relight_params.x * ext_f);

            // Physically-inspired GGX sun/moon specular + live Sky-Dome Fresnel reflection
            let base_rough = clamp(mix(0.76, 0.28, spec_accent_m) + foliage_m * 0.18, 0.18, 0.95);
            let eff_rough = mix(base_rough, 0.16, up_wet * 0.85);
            let f0 = mix(vec3f(0.035), mix(vec3f(0.12), color * 0.9 + vec3f(0.15), 0.65), spec_accent_m * 0.65);
            let spec_val = ggx_spec(n_world, v_world, key_dir, eff_rough) * key_vis * (1.0 - contact_sh);
            let spec_scale = u.relight_params.x * ext_f * (0.55 + up_wet * 0.75);
            color = color * (1.0 - up_wet * 0.22) + key_col * (f0 + (vec3f(1.0) - f0) * fres) * (spec_val * spec_scale);

            // Live Sky-Dome IBL reflection & subtle grazing rim separation
            let refl_w = reflect(-v_world, n_world);
            let ibl_sky = eval_sky_gradient(vec3f(refl_w.x, max(refl_w.y, 0.04), refl_w.z), sun_dir_w, sun_elev, rain_f, snow_f);
            let refl_str = (fres * (0.08 + spec_accent_m * 0.22 + up_wet * 0.45) * (1.0 - foliage_m * 0.75)) * ext_f;
            color += ibl_sky * refl_str * (0.35 + 0.65 * (1.0 - eff_rough));

            color *= (1.0 - contact_sh * 0.22);
        }

        // Underwater turquoise depth absorption + animated caustics
        if (water_f > 0.01) {
            let caust = eval_underwater_caustics(p_world, u.cam_pos_time.w);
            color += vec3f(0.28, 0.78, 0.86) * (caust * clamp(n_world.y, 0.0, 1.0) * u.biome_params.y * exp(-view_dist * 0.00050) * water_f);
            let absorb = exp(-view_dist * vec3f(0.00090, 0.00034, 0.00024));
            color = mix(color, mix(vec3f(0.02, 0.16, 0.22), color * absorb, 0.70), water_f * clamp(1.0 - exp(-view_dist * 0.00040), 0.0, 0.85));
        }

        // Local Dynamic Point Lights (lanterns, torches, fires — stronger at night/interiors)
        let pl_count = min(u32(u.point_flags.z + 0.5), 16u);
        if (u.point_flags.y > 0.5 && pl_count > 0u) {
            var light_accum = vec3f(0.0);
            let base_albedo = max(color, vec3f(0.04));
            let night_boost = 1.0 + night_f * 0.55;
            for (var i = 0u; i < pl_count; i = i + 1u) {
                let pl = u.lights[i];
                let to_l = pl.pos_view - p_view;
                let dist2 = dot(to_l, to_l);
                if (dist2 >= pl.radius * pl.radius || pl.radius <= 0.001) { continue; }
                let dist = sqrt(max(dist2, 1e-4));
                let l_dir = to_l / dist;
                let norm_d = dist / pl.radius;
                let win = max(1.0 - norm_d * norm_d, 0.0);
                let atten = (win * win) / (1.0 + norm_d * norm_d * 4.0);
                let ndl_p = clamp((dot(n_view, l_dir) + 0.30) / 1.30, 0.0, 1.0);
                let spec_p = pow(max(dot(n_view, normalize(l_dir + v_dir)), 0.0), 28.0) * u.point_flags.x;
                light_accum += pl.color * (pl.intensity * night_boost * atten) * (base_albedo * ndl_p + vec3f(spec_p));
            }
            color += light_accum;
        }

        // Fixed Atmospheric Aerial Perspective & Valley Mist (zero white-plastic washout)
        if (u.mist_params.x > 0.5 && ext_f > 0.01 && water_f < 0.6) {
            let start_d = max(u.mist_params.z, 1500.0);
            let range_d = max(u.mist_params.w * 0.72, 4200.0);
            let aerial_t = clamp((1.0 - exp(-max(view_dist - start_d, 0.0) / range_d)) * max(u.mist_params.y, 0.0) * ext_f, 0.0, 0.46);
            var haze_col = srgb_to_lin(u.aerial_color.rgb) * 0.72;
            haze_col = mix(haze_col, vec3f(0.46, 0.25, 0.18), sunset_f * 0.65);
            haze_col = mix(haze_col, vec3f(0.025, 0.045, 0.095), night_f * 0.88);
            haze_col = mix(haze_col, vec3f(0.14, 0.18, 0.23), rain_f * 0.65);
            haze_col = mix(haze_col, vec3f(0.32, 0.46, 0.62), snow_f * 0.55);
            haze_col += mix(vec3f(0.95, 0.82, 0.60), vec3f(0.98, 0.48, 0.22), sunset_f) * pow(max(dot(ray_world, sun_dir_w), 0.0), 6.0) * 0.16 * day_f * (1.0 - rain_f);
            color = mix(color, haze_col, aerial_t);

            if (u.valley_params.x > 0.001) {
                let h_above = max(p_world.y - (u.valley_params.w - 60.0), 0.0);
                let h_fall = exp(-h_above / max(u.valley_params.y * 1.4, 320.0));
                let d_ramp = smoothstep(1800.0, 10500.0, view_dist);
                let drift = vnoise2(p_world.xz * 0.00045 + vec2f(u.cam_pos_time.w * 0.012, -u.cam_pos_time.w * 0.006));
                let mist_a = clamp(h_fall * d_ramp * u.valley_params.x * 0.65 * (0.70 + 0.40 * drift) * ext_f, 0.0, 0.34);
                var mist_col = mix(vec3f(0.18, 0.28, 0.42), vec3f(0.44, 0.24, 0.16), sunset_f * 0.65);
                mist_col = mix(mist_col, vec3f(0.03, 0.055, 0.11), night_f * 0.88);
                mist_col = mix(mist_col, vec3f(0.14, 0.18, 0.22), rain_f * 0.60);
                color = mix(color, mist_col, mist_a);
            }
        }
    }

    // 3. Low-sun volumetric shafts (god-rays)
    let gr_str = u.aerial_color.w * u.sun_screen.z * ext_f * day_f * (1.0 - rain_f * 0.8) * (1.0 - water_f);
    if (gr_str > 0.005) {
        let to_sun = u.sun_screen.xy - in.uv;
        let sun_dist_uv = length(to_sun);
        if (sun_dist_uv < 1.35) {
            var ray_acc = 0.0;
            var decay = 1.0;
            let step_uv = to_sun * (0.68 / 8.0);
            for (var g = 0; g < 8; g = g + 1) {
                let g_uv = in.uv + step_uv * (f32(g) + ign);
                if (g_uv.x >= 0.0 && g_uv.x <= 1.0 && g_uv.y >= 0.0 && g_uv.y <= 1.0) {
                    let g_d = textureLoad(scene_depth_tex, clamp(vec2i(g_uv * dims_f), vec2i(0), dims_i - vec2i(1)), 0).r;
                    ray_acc += select(0.0, decay, select(g_d >= 0.99985, g_d <= 0.00015, rev_z));
                }
                decay *= 0.84;
            }
            let radial = clamp(1.0 - sun_dist_uv / 1.35, 0.0, 1.0);
            color += mix(vec3f(1.0, 0.88, 0.65), vec3f(1.0, 0.56, 0.26), sunset_f) * (ray_acc * 0.055 * radial * radial * gr_str);
        }
    }

    // 4. Filmic Bloom + Clean Split-Tone + Minimal AgX (zero forced chalky shadow lift!)
    if (u.grade_params.y > 0.001) {
        color += textureSampleLevel(bloom_tex, lin_samp, in.uv, 0.0).rgb * u.grade_params.y;
    }
    color *= u.grade_params.x;

    let luma_pre = dot(color, vec3f(0.2126, 0.7152, 0.0722));
    if (!is_sky) {
        let shadow_w = clamp(1.0 - smoothstep(0.0, 0.42, luma_pre), 0.0, 1.0);
        let highlight_w = smoothstep(0.36, 1.0, luma_pre);
        color = max(color + u.shadow_sat.rgb * (u.grade_params.w * shadow_w * 1.4), vec3f(0.0));
        let tint_sh = mix(vec3f(1.0), u.shadow_sat.rgb * 2.1 + vec3f(0.24), shadow_w * u.grade_params.z * 0.65);
        let tint_hi = mix(vec3f(1.0), u.highlight_contrast.rgb * 1.06, highlight_w * u.grade_params.z * 0.60);
        color *= tint_sh * tint_hi;
    }

    if (u.agx_flags.x > 0.5) {
        let eff_punch = mix(1.0, u.agx_flags.y, 0.65);
        let mapped = apply_minimal_agx(color, eff_punch, u.agx_flags.z);
        color = mix(color / (vec3f(1.0) + color), mapped, select(0.92, 0.70, is_sky));
    } else {
        color = color / (vec3f(1.0) + color * 0.5);
    }

    let eff_contrast = mix(1.0, u.highlight_contrast.w, 0.65);
    color = clamp((color - vec3f(0.5)) * eff_contrast + vec3f(0.5), vec3f(0.0), vec3f(1.0));
    let luma_post = dot(color, vec3f(0.2126, 0.7152, 0.0722));
    color = clamp(mix(vec3f(luma_post), color, u.shadow_sat.w), vec3f(0.0), vec3f(1.0));

    return vec4f(clamp(mix(orig_srgb.rgb, lin_to_srgb(color), w), vec3f(0.0), vec3f(1.0)), orig_srgb.a);
}
)";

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

struct FrameCache {
    bool hasCamera = false;
    Mtx viewMtx{};
    Mtx44 projMtx{};
    bool isExterior = false;
    bool isDarkWorld = false;
    bool isMono = false;
    float effectWeight = 0.0f;
    float col0Weight = 0.0f;
    float exteriorFactor = 0.0f;
    float rainFactor = 0.0f;
    float snowFactor = 0.0f;
    float underwaterFactor = 0.0f;
    bool weightInitialized = false;
    bool normalRequested = false;
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
};

FrameCache g_cache;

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
    if (dStage_stagInfo_GetSTType(stagInfo) == ST_FIELD) {
        return true;
    }
    // Fallback for outdoor towns/courtyards that render an active vrbox sky
    const int skySum =
        std::max(0, static_cast<int>(g_env_light.vrbox_sky_col.r)) +
        std::max(0, static_cast<int>(g_env_light.vrbox_sky_col.g)) +
        std::max(0, static_cast<int>(g_env_light.vrbox_sky_col.b)) +
        std::max(0, static_cast<int>(g_env_light.vrbox_kasumi_outer_col.r)) +
        std::max(0, static_cast<int>(g_env_light.vrbox_kasumi_outer_col.g)) +
        std::max(0, static_cast<int>(g_env_light.vrbox_kasumi_outer_col.b));
    return (!g_env_light.hide_vrbox && skySum > 18);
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
    const bool isUnderwater = (dKy_camera_water_in_status_check() != 0);
    const float targetRain = s.autoBiomesEnabled ? std::clamp(static_cast<float>(g_env_light.raincnt) / 160.0f, 0.0f, 1.0f) : 0.0f;
    const float targetSnow = s.autoBiomesEnabled ? std::clamp(static_cast<float>(g_env_light.mSnowCount) / 140.0f, 0.0f, 1.0f) : 0.0f;
    const float targetWater = (s.autoBiomesEnabled && isUnderwater) ? 1.0f : 0.0f;
    const float targetExt = isExterior ? 1.0f : 0.0f;

    g_cache.isExterior = isExterior;
    g_cache.isDarkWorld = isDarkWorld;
    g_cache.isMono = isMono;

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

    auto smooth_step_val = [](float& cur, float tgt, float rate) {
        cur += (tgt - cur) * rate;
        if (std::fabs(cur - tgt) < 0.004f) {
            cur = tgt;
        }
    };

    if (!g_cache.weightInitialized) {
        g_cache.effectWeight = targetEffect;
        g_cache.col0Weight = targetCol0;
        g_cache.exteriorFactor = targetExt;
        g_cache.rainFactor = targetRain;
        g_cache.snowFactor = targetSnow;
        g_cache.underwaterFactor = targetWater;
        g_cache.weightInitialized = true;
    } else {
        smooth_step_val(g_cache.effectWeight, targetEffect, 0.14f);
        smooth_step_val(g_cache.col0Weight, targetCol0, 0.14f);
        smooth_step_val(g_cache.exteriorFactor, targetExt, 0.16f);
        smooth_step_val(g_cache.rainFactor, targetRain, 0.08f);
        smooth_step_val(g_cache.snowFactor, targetSnow, 0.08f);
        smooth_step_val(g_cache.underwaterFactor, targetWater, 0.25f);
    }

    diag.isExterior = isExterior;
    diag.isDarkWorld = isDarkWorld;
    diag.isMono = isMono;
    diag.isUnderwater = isUnderwater;
    diag.isRaining = (g_env_light.raincnt > 8);
    diag.isSnowing = (g_env_light.mSnowCount > 8);
    diag.daytimeHour = g_env_light.daytime / 15.0f;
    diag.effectWeight = g_cache.effectWeight;
    diag.col0ActiveWeight = g_cache.col0Weight;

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

    const bool reversedZ = aurora::gfx::uses_reversed_z();
    float projColMajor[16];
    for (int r = 0; r < 4; ++r) {
        const float sign = (reversedZ && r == 2) ? -1.0f : 1.0f;
        for (int c = 0; c < 4; ++c) {
            projColMajor[c * 4 + r] = g_cache.projMtx[r][c] * sign;
        }
    }

    float viewColMajor[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            viewColMajor[c * 4 + r] = g_cache.viewMtx[r][c];
        }
    }

    CompositeUniforms cu{};
    if (!invert_mat4(projColMajor, cu.invProj)) {
        return;
    }
    std::memcpy(cu.proj, projColMajor, sizeof(projColMajor));
    if (!invert_mat4(viewColMajor, cu.invView)) {
        return;
    }

    const float camPosW[3] = {cu.invView[12], cu.invView[13], cu.invView[14]};
    const float elapsedSec = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - g_cache.startTime).count();

    // Compute normalized world-space sun direction from d_kankyo sun_pos (with daytime arc fallback)
    const float hour = std::fmod(std::max(0.0f, g_env_light.daytime / 15.0f), 24.0f);
    float sdx = g_env_light.sun_pos.x - camPosW[0];
    float sdy = g_env_light.sun_pos.y - camPosW[1];
    float sdz = g_env_light.sun_pos.z - camPosW[2];
    float slen = std::sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
    if (!std::isfinite(slen) || slen < 10.0f) {
        const float ang = (hour - 6.0f) * (3.14159265f / 12.0f);
        sdx = std::cos(ang) * 0.85f;
        sdy = std::sin(ang) * 0.72f;
        sdz = -0.45f;
        slen = std::sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
    }
    const float sunDirW[3] = {sdx / slen, sdy / slen, sdz / slen};
    diag.sunElevation = sunDirW[1];

    // Classify current active biome for UI diagnostics
    if (!g_cache.isExterior) {
        diag.biomeId = 6;  // Interior
    } else if (g_cache.underwaterFactor > 0.5f) {
        diag.biomeId = 5;  // Underwater
    } else if (g_cache.snowFactor > 0.25f) {
        diag.biomeId = 4;  // Snow
    } else if (g_cache.rainFactor > 0.25f) {
        diag.biomeId = 3;  // Rain
    } else if (sunDirW[1] < -0.04f) {
        diag.biomeId = 2;  // Night
    } else if (sunDirW[1] < 0.22f) {
        diag.biomeId = 1;  // Sunset/Dawn
    } else {
        diag.biomeId = 0;  // Daylight
    }

    // Project distant sun point to screen UV for radial god-rays
    const float sunFarW[3] = {
        camPosW[0] + sunDirW[0] * 5000.0f,
        camPosW[1] + sunDirW[1] * 5000.0f,
        camPosW[2] + sunDirW[2] * 5000.0f,
    };
    float sunFarV[3];
    transform_point(g_cache.viewMtx, sunFarW, sunFarV);
    float sunScreenU = 0.5f;
    float sunScreenV = 0.25f;
    float sunInFront = 0.0f;
    if (sunFarV[2] < -10.0f) {
        const float cx = projColMajor[0] * sunFarV[0] + projColMajor[4] * sunFarV[1] +
                         projColMajor[8] * sunFarV[2] + projColMajor[12];
        const float cy = projColMajor[1] * sunFarV[0] + projColMajor[5] * sunFarV[1] +
                         projColMajor[9] * sunFarV[2] + projColMajor[13];
        const float cw = projColMajor[3] * sunFarV[0] + projColMajor[7] * sunFarV[1] +
                         projColMajor[11] * sunFarV[2] + projColMajor[15];
        if (std::fabs(cw) > 1e-4f) {
            sunScreenU = (cx / cw) * 0.5f + 0.5f;
            sunScreenV = 0.5f - (cy / cw) * 0.5f;
            sunInFront = std::clamp(-sunFarV[2] / 1200.0f, 0.0f, 1.0f);
        }
    }

    cu.camPosTime[0] = camPosW[0];
    cu.camPosTime[1] = camPosW[1];
    cu.camPosTime[2] = camPosW[2];
    cu.camPosTime[3] = elapsedSec;

    cu.texelEffect[0] = 1.0f / static_cast<float>(targets.width);
    cu.texelEffect[1] = 1.0f / static_cast<float>(targets.height);
    cu.texelEffect[2] = g_cache.effectWeight;
    cu.texelEffect[3] = hasNormal ? 1.0f : 0.0f;

    cu.gradeParams[0] = s.exposure;
    cu.gradeParams[1] = doBloom ? s.bloomIntensity : 0.0f;
    cu.gradeParams[2] = s.splitToneStrength;
    cu.gradeParams[3] = s.shadowLift;

    cu.highlightContrast[0] = s.highlightTint[0];
    cu.highlightContrast[1] = s.highlightTint[1];
    cu.highlightContrast[2] = s.highlightTint[2];
    cu.highlightContrast[3] = s.contrast;

    cu.shadowSat[0] = s.shadowTint[0];
    cu.shadowSat[1] = s.shadowTint[1];
    cu.shadowSat[2] = s.shadowTint[2];
    cu.shadowSat[3] = s.saturation;

    cu.agxFlags[0] = s.agxEnabled ? 1.0f : 0.0f;
    cu.agxFlags[1] = s.agxPunch;
    cu.agxFlags[2] = s.agxLookSat;
    cu.agxFlags[3] = reversedZ ? 1.0f : 0.0f;

    const uint32_t plCount = gather_point_lights(g_cache.viewMtx, s, cu.lights);
    diag.activePointLights = static_cast<int>(plCount);
    cu.pointFlags[0] = s.pointLightSpecStrength;
    cu.pointFlags[1] = s.pointLightsEnabled ? 1.0f : 0.0f;
    cu.pointFlags[2] = static_cast<float>(plCount);
    cu.pointFlags[3] = g_cache.exteriorFactor;

    cu.sunDirElev[0] = sunDirW[0];
    cu.sunDirElev[1] = sunDirW[1];
    cu.sunDirElev[2] = sunDirW[2];
    cu.sunDirElev[3] = sunDirW[1];

    cu.sunScreen[0] = sunScreenU;
    cu.sunScreen[1] = sunScreenV;
    cu.sunScreen[2] = sunInFront;
    cu.sunScreen[3] = hour;

    cu.skyZenith[0] = s.skyZenithDay[0];
    cu.skyZenith[1] = s.skyZenithDay[1];
    cu.skyZenith[2] = s.skyZenithDay[2];
    cu.skyZenith[3] = s.skyEnabled ? s.skyReplaceStrength : 0.0f;

    cu.skyHorizon[0] = s.skyHorizonDay[0];
    cu.skyHorizon[1] = s.skyHorizonDay[1];
    cu.skyHorizon[2] = s.skyHorizonDay[2];
    cu.skyHorizon[3] = s.sunGlowStrength;

    cu.cloudParams[0] = s.cloudCoverage;
    cu.cloudParams[1] = s.cloudSoftness;
    cu.cloudParams[2] = s.cloudDetail;
    cu.cloudParams[3] = s.cloudSpeed;

    cu.mistParams[0] = s.mistEnabled ? 1.0f : 0.0f;
    cu.mistParams[1] = s.aerialHazeDensity;
    cu.mistParams[2] = s.aerialHazeStart;
    cu.mistParams[3] = s.aerialHazeRange;

    cu.aerialColor[0] = s.aerialHazeColor[0];
    cu.aerialColor[1] = s.aerialHazeColor[1];
    cu.aerialColor[2] = s.aerialHazeColor[2];
    cu.aerialColor[3] = s.skyEnabled ? s.godRayStrength : 0.0f;

    cu.valleyParams[0] = s.valleyMistDensity;
    cu.valleyParams[1] = s.valleyMistHeight;
    cu.valleyParams[2] = s.valleyMistStart;
    cu.valleyParams[3] = camPosW[1] + s.valleyMistBaseOffset;

    cu.relightParams[0] = s.sunRelightEnabled ? s.sunDirectBoost : 0.0f;
    cu.relightParams[1] = s.sunRelightEnabled ? s.sunShadowCoolness : 0.0f;
    cu.relightParams[2] = s.contactShadowEnabled ? s.contactShadowStrength : 0.0f;
    cu.relightParams[3] = s.contactShadowDistance;

    cu.aoParams[0] = s.contactAoEnabled ? s.contactAoStrength : 0.0f;
    cu.aoParams[1] = s.contactAoRadius;
    cu.aoParams[2] = g_cache.rainFactor;
    cu.aoParams[3] = g_cache.snowFactor;

    cu.biomeParams[0] = g_cache.underwaterFactor;
    cu.biomeParams[1] = s.underwaterCausticsStrength;
    cu.biomeParams[2] = s.rainWetnessBoost;
    cu.biomeParams[3] = s.snowCoolShift;

    {
        float mx = g_env_light.moon_pos.x - cu.camPosTime[0];
        float my = g_env_light.moon_pos.y - cu.camPosTime[1];
        float mz = g_env_light.moon_pos.z - cu.camPosTime[2];
        float mlen = std::sqrt(mx * mx + my * my + mz * mz);
        if (mlen > 1.0f) {
            mx /= mlen; my /= mlen; mz /= mlen;
        } else {
            mx = -cu.sunDirElev[0];
            my = std::max(0.28f, -cu.sunDirElev[1]);
            mz = -cu.sunDirElev[2];
            float fl = std::sqrt(mx * mx + my * my + mz * mz);
            if (fl > 1e-4f) { mx /= fl; my /= fl; mz /= fl; }
        }
        cu.vanillaSkyCol[0] = mx;
        cu.vanillaSkyCol[1] = my;
        cu.vanillaSkyCol[2] = mz;
        cu.vanillaSkyCol[3] = s.sunRelightEnabled ? 1.0f : 0.0f;
    }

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

bool should_suppress_vanilla_sky() {
    const auto& s = settings();
    if (!s.enabled || !s.skyEnabled || s.skyReplaceStrength < 0.35f) {
        return false;
    }
    if (s.respectDarkWorld && dKy_darkworld_check()) {
        return false;
    }
    if (dKy_camera_water_in_status_check() != 0) {
        return false;
    }
    const auto& diag = diagnostics();
    return diag.isExterior && diag.biomeId != 5 && diag.biomeId != 6;
}

void request_shader_reload() {
    reload_wgsl_overrides_game_thread(true);
}


bool get_flora_frame_context(FloraFrameContext& out) {
    if (!g_cache.hasCamera) {
        return false;
    }
    const bool reversedZ = aurora::gfx::uses_reversed_z();
    float projColMajor[16];
    for (int r = 0; r < 4; ++r) {
        const float sign = (reversedZ && r == 2) ? -1.0f : 1.0f;
        for (int c = 0; c < 4; ++c) {
            projColMajor[c * 4 + r] = g_cache.projMtx[r][c] * sign;
        }
    }

    float viewColMajor[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            viewColMajor[c * 4 + r] = g_cache.viewMtx[r][c];
        }
    }

    float invView[16] = {};
    if (!invert_mat4(viewColMajor, invView)) {
        return false;
    }

    // Column-major viewProj = projColMajor * viewColMajor
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += projColMajor[k * 4 + r] * viewColMajor[c * 4 + k];
            }
            out.viewProjCol[c * 4 + r] = sum;
        }
    }

    out.camPosW[0] = invView[12];
    out.camPosW[1] = invView[13];
    out.camPosW[2] = invView[14];
    out.elapsedSec = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - g_cache.startTime).count();

    const float hour = std::fmod(std::max(0.0f, g_env_light.daytime / 15.0f), 24.0f);
    float sdx = g_env_light.sun_pos.x - out.camPosW[0];
    float sdy = g_env_light.sun_pos.y - out.camPosW[1];
    float sdz = g_env_light.sun_pos.z - out.camPosW[2];
    float slen = std::sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
    if (!std::isfinite(slen) || slen < 10.0f) {
        const float ang = (hour - 6.0f) * (3.14159265f / 12.0f);
        sdx = std::cos(ang) * 0.85f;
        sdy = std::sin(ang) * 0.72f;
        sdz = -0.45f;
        slen = std::sqrt(sdx * sdx + sdy * sdy + sdz * sdz);
    }
    out.sunDirW[0] = sdx / slen;
    out.sunDirW[1] = sdy / slen;
    out.sunDirW[2] = sdz / slen;
    out.sunElev = out.sunDirW[1];
    out.exteriorFactor = g_cache.exteriorFactor;
    out.rainFactor = g_cache.rainFactor;
    out.snowFactor = g_cache.snowFactor;
    out.underwaterFactor = g_cache.underwaterFactor;
    out.effectWeight = g_cache.effectWeight;
    out.usesReversedZ = reversedZ;
    return true;
}

void shutdown() {
    shutdown_flora();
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
