#include "dusk/remaster/remaster_flora.hpp"

#include "dusk/logging.h"
#include "dusk/main.h"
#include "dusk/remaster/remaster_pass.hpp"
#include "dusk/remaster/remaster_settings.hpp"

#include "d/d_bg_s.h"
#include "d/d_bg_s_gnd_chk.h"
#include "d/d_com_inf_game.h"
#include "f_op/f_op_actor.h"

#include <aurora/gfx.hpp>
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
#include <unordered_map>
#include <vector>

namespace dusk::remaster {
namespace {

constexpr uint32_t kSpeciesCount = 5;  // 0=Grass, 1=Clover, 2=Fern, 3=FlowerBlue, 4=FlowerYellow
constexpr float kChunkSize = 256.0f;
constexpr int kMaxCachedChunks = 420;
constexpr int kMaxChunkBuildsPerFrame = 6;
constexpr uint32_t kMaxTotalInstances = 18000;
constexpr float kPi = 3.14159265f;

struct FloraVertex {
    float pos[3];
    float nrm[3];
    float meta[2];  // x = heightFrac (0..1), y = partId (0=leaf/stem, 1=petal, 2=center)
};
static_assert(sizeof(FloraVertex) == 32);

struct FloraInstance {
    float posScale[4];  // xyz = worldPos, w = widthScale
    float rotTint[4];   // x = yawRad, y = heightScale, z = hueJitter (-1..1), w = zoneShade
};
static_assert(sizeof(FloraInstance) == 32);

struct alignas(16) FloraUniforms {
    float viewProj[16] = {};
    float camPosTime[4] = {};    // xyz = camPosW, w = elapsedSec
    float sunDirElev[4] = {};    // xyz = sunDirW, w = sunElev
    float playerPosRad[4] = {};  // xyz = playerPos, w = pushRadius
    float floraParams[4] = {};   // x = range, y = heightScale, z = speciesId, w = unused
    float biomeFactors[4] = {};  // x = rain, y = snow, z = underwater, w = exterior
    float rootColWind[4] = {};   // rgb = rootColor(sRGB), w = windStrength
    float tipColEdge[4] = {};    // rgb = tipColor(sRGB), w = unused
    float skyTint[4] = {};       // rgb = sky tint, w = unused
};
static_assert(sizeof(FloraUniforms) == 192);

struct FloraDrawPayload {
    uint32_t uniformOffsets[kSpeciesCount] = {};
    uint32_t uniformSize = 0;
    uint32_t instanceOffset = 0;
    uint32_t instanceSize = 0;
    uint32_t meshGen = 0;
    uint32_t speciesFirst[kSpeciesCount] = {};
    uint32_t speciesCount[kSpeciesCount] = {};
    uint32_t reversedZ = 1;
};
static_assert(sizeof(FloraDrawPayload) <= aurora::gfx::InlineDrawPayloadSize);
static_assert(std::is_trivially_copyable_v<FloraDrawPayload>);

constexpr const char* kFloraWgsl = R"WGSL(
struct FloraUniforms {
    view_proj: mat4x4f,
    cam_pos_time: vec4f,
    sun_dir_elev: vec4f,
    player_pos_rad: vec4f,
    flora_params: vec4f,
    biome_factors: vec4f,
    root_col_wind: vec4f,
    tip_col_edge: vec4f,
    sky_tint: vec4f,
};

@group(0) @binding(0) var<uniform> u: FloraUniforms;

struct VsIn {
    @location(0) pos: vec3f,
    @location(1) nrm: vec3f,
    @location(2) blade_info: vec2f,
    @location(3) pos_scale: vec4f,
    @location(4) rot_tint: vec4f,
};

struct VsOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_nrm: vec3f,
    @location(1) world_pos: vec3f,
    @location(2) blade_info: vec2f,
    @location(3) tint_data: vec4f,
};

fn srgb_to_lin(c: vec3f) -> vec3f {
    return pow(max(c, vec3f(0.0)), vec3f(2.2));
}

fn lin_to_srgb(c: vec3f) -> vec3f {
    return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2));
}

@vertex
fn vs_main(inp: VsIn) -> VsOut {
    var out: VsOut;

    let base_w = inp.pos_scale.xyz;
    let base_sc = inp.pos_scale.w;
    let yaw = inp.rot_tint.x;
    let h_scale = inp.rot_tint.y;
    let hue_j = inp.rot_tint.z;
    let zone_sh = inp.rot_tint.w;

    let to_cam = base_w - u.cam_pos_time.xyz;
    let cam_dist = length(to_cam);
    let max_range = max(u.flora_params.x, 200.0);
    let dist_fade = clamp((max_range - cam_dist) / (max_range * 0.22), 0.0, 1.0);

    let eff_sc = base_sc * dist_fade;
    let eff_h = h_scale * u.flora_params.y * dist_fade;

    let lp = vec3f(inp.pos.x * eff_sc, inp.pos.y * eff_h, inp.pos.z * eff_sc);
    let cy = cos(yaw);
    let sy = sin(yaw);
    let rx = lp.x * cy - lp.z * sy;
    let rz = lp.x * sy + lp.z * cy;
    let rnx = inp.nrm.x * cy - inp.nrm.z * sy;
    let rnz = inp.nrm.x * sy + inp.nrm.z * cy;

    let h_frac = clamp(inp.blade_info.x, 0.0, 1.0);
    let bend_w = h_frac * h_frac;

    // Coherent wind gust waves
    let t_sec = u.cam_pos_time.w;
    let wind_str = u.root_col_wind.w;
    let gust_a = sin(base_w.x * 0.0072 + t_sec * 2.15) * cos(base_w.z * 0.0058 - t_sec * 1.45);
    let gust_b = sin((base_w.x + base_w.z) * 0.019 + t_sec * 3.6 + yaw) * 0.35;
    let wind_x = (gust_a + gust_b) * 11.5 * wind_str * bend_w * dist_fade;
    let wind_z = (gust_a * 0.65 - gust_b * 0.5) * 9.5 * wind_str * bend_w * dist_fade;

    // Link boot push-away
    var push_x = 0.0;
    var push_y = 0.0;
    var push_z = 0.0;
    let p_rad = u.player_pos_rad.w;
    if (p_rad > 1.0) {
        let dp_x = base_w.x - u.player_pos_rad.x;
        let dp_y = base_w.y - u.player_pos_rad.y;
        let dp_z = base_w.z - u.player_pos_rad.z;
        let d2 = dp_x * dp_x + dp_z * dp_z;
        if (d2 < p_rad * p_rad && abs(dp_y) < 130.0) {
            let d = sqrt(max(d2, 1.0));
            let f_push = (1.0 - d / p_rad);
            let push_amt = f_push * f_push * 34.0 * bend_w;
            push_x = (dp_x / d) * push_amt;
            push_z = (dp_z / d) * push_amt;
            push_y = -push_amt * 0.42;
        }
    }

    let w_pos = vec3f(
        base_w.x + rx + wind_x + push_x,
        base_w.y + lp.y + push_y - abs(wind_x + wind_z) * 0.08,
        base_w.z + rz + wind_z + push_z
    );

    out.clip_pos = u.view_proj * vec4f(w_pos, 1.0);
    out.world_nrm = normalize(vec3f(rnx, max(inp.nrm.y, 0.15), rnz));
    out.world_pos = w_pos;
    out.blade_info = inp.blade_info;
    out.tint_data = vec4f(hue_j, zone_sh, u.flora_params.z, dist_fade);
    return out;
}

@fragment
fn fs_main(inp: VsOut) -> @location(0) vec4f {
    let h_frac = clamp(inp.blade_info.x, 0.0, 1.0);
    let part_id = inp.blade_info.y;
    let hue_j = inp.tint_data.x;
    let zone_sh = inp.tint_data.y;
    let species_id = inp.tint_data.z;

    let sun_dir = normalize(u.sun_dir_elev.xyz);
    let sun_elev = u.sun_dir_elev.w;
    let day_f = smoothstep(-0.08, 0.24, sun_elev);
    let golden_f = smoothstep(-0.12, 0.04, sun_elev) * (1.0 - smoothstep(0.14, 0.38, sun_elev));
    let night_f = 1.0 - day_f;
    let rain_f = u.biome_factors.x;
    let snow_f = u.biome_factors.y;

    let root_lin = srgb_to_lin(u.root_col_wind.rgb);
    let tip_lin = srgb_to_lin(u.tip_col_edge.rgb);

    // Organic emerald <-> warm spring olive patch variation
    let patch_shift = vec3f(1.0 + hue_j * 0.14, 1.0 + hue_j * 0.04, 1.0 - hue_j * 0.16);
    var albedo = mix(root_lin, tip_lin, pow(h_frac, 0.78)) * patch_shift;

    // Slight darker lush tint for ferns (species 2) and richer emerald for clover (species 1)
    if (species_id > 0.5 && species_id < 1.5) {
        albedo *= vec3f(0.84, 1.08, 0.88);
    } else if (species_id > 1.5 && species_id < 2.5) {
        albedo *= vec3f(0.66, 0.90, 0.72);
    }

    // 3D Wildflower petals & golden stamens
    if (part_id > 1.5) {
        albedo = vec3f(0.95, 0.62, 0.06);
    } else if (part_id > 0.5) {
        if (species_id > 2.5 && species_id < 3.5) {
            let blue_a = vec3f(0.14, 0.24, 0.92);
            let blue_b = vec3f(0.42, 0.18, 0.88);
            albedo = mix(blue_a, blue_b, clamp(hue_j * 0.5 + 0.5, 0.0, 1.0));
        } else {
            let yel_a = vec3f(0.96, 0.68, 0.05);
            let yel_b = vec3f(0.96, 0.34, 0.04);
            albedo = mix(yel_a, yel_b, clamp(hue_j * 0.5 + 0.5, 0.0, 1.0));
        }
    }

    // Stylized meadow lighting: blend blade normal toward sky up for cohesive OoT/BotW shading
    let n_soft = normalize(mix(vec3f(0.0, 1.0, 0.0), inp.world_nrm, 0.38));
    let ndl = clamp(dot(n_soft, sun_dir) * 0.62 + 0.38, 0.0, 1.0);
    let view_dir = normalize(u.cam_pos_time.xyz - inp.world_pos);
    let back_lit = pow(clamp(dot(-view_dir, sun_dir) * 0.5 + 0.5, 0.0, 1.0), 3.0) * h_frac * day_f * (1.0 - rain_f * 0.7);

    // Deep root ambient occlusion grounding blades into soil
    let root_ao = mix(0.28, 1.0, pow(h_frac, 0.62)) * zone_sh;

    let sun_col = mix(vec3f(1.0, 0.95, 0.84), vec3f(1.0, 0.60, 0.28), golden_f);
    let amb_col = mix(vec3f(0.20, 0.32, 0.52), vec3f(0.06, 0.10, 0.24), night_f);
    let direct_k = sun_col * (ndl * (0.85 * day_f + 0.16 * night_f) * (1.0 - rain_f * 0.55));
    let bounce_k = amb_col * (0.58 + 0.42 * h_frac);

    var lit = albedo * (direct_k + bounce_k) * root_ao;
    lit += albedo * sun_col * (back_lit * 0.52);

    // Rain darkening + snow frost
    lit *= mix(1.0, 0.74, rain_f * 0.65);
    lit = mix(lit, vec3f(0.45, 0.56, 0.70), snow_f * 0.55 * h_frac);

    let out_srgb = clamp(lin_to_srgb(lit), vec3f(0.0), vec3f(1.0));
    return vec4f(out_srgb, 1.0);
}
)WGSL";

struct MeshSlice {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
};

struct CpuMeshBank {
    std::vector<FloraVertex> verts;
    std::vector<uint32_t> indices;
    std::array<MeshSlice, kSpeciesCount> slices{};
    uint32_t gen = 0;
    int customObjLoaded = 0;
};

struct FloraChunkKey {
    int32_t cx = 0;
    int32_t cz = 0;
    bool operator==(const FloraChunkKey& o) const { return cx == o.cx && cz == o.cz; }
};

struct FloraChunkKeyHash {
    size_t operator()(const FloraChunkKey& k) const noexcept {
        return (static_cast<size_t>(static_cast<uint32_t>(k.cx)) * 73856093u) ^
               (static_cast<size_t>(static_cast<uint32_t>(k.cz)) * 19349663u);
    }
};

struct FloraChunk {
    std::array<std::vector<FloraInstance>, kSpeciesCount> buckets;
    uint64_t lastUsedFrame = 0;
};

struct FloraGpuState {
    wgpu::Device device;
    wgpu::BindGroupLayout bgl;
    wgpu::PipelineLayout pl;
    wgpu::RenderPipeline pipe;
    uint64_t layoutKey = 0;
    bool layoutValid = false;
    bool reversedZ = true;

    wgpu::Buffer staticVbo;
    wgpu::Buffer staticIbo;
    std::array<MeshSlice, kSpeciesCount> slices{};
    uint32_t uploadedMeshGen = 0;

    void reset() {
        pipe = nullptr;
        pl = nullptr;
        bgl = nullptr;
        staticVbo = nullptr;
        staticIbo = nullptr;
        device = nullptr;
        layoutKey = 0;
        layoutValid = false;
        uploadedMeshGen = 0;
    }
};

std::mutex g_meshMutex;
CpuMeshBank g_cpuBank;
std::atomic<bool> g_meshDirty{true};
std::atomic<bool> g_chunksDirty{false};

FloraGpuState g_gpu;
aurora::gfx::DrawTypeId g_floraDrawId = aurora::gfx::InvalidDrawType;

std::unordered_map<FloraChunkKey, FloraChunk, FloraChunkKeyHash> g_chunks;
std::string g_lastStageName;
int g_lastRoomNo = -999;
uint32_t g_lastSurfaceMask = 0;
float g_lastDensity = -1.0f;
float g_lastFlowerDensity = -1.0f;
float g_lastCloverEdge = -1.0f;
float g_lastFernBank = -1.0f;
uint64_t g_frameCounter = 0;

inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float hash2f(int32_t x, int32_t z, uint32_t seed) {
    const uint32_t h = hash_u32(static_cast<uint32_t>(x) * 374761393u +
                                static_cast<uint32_t>(z) * 668265263u + seed * 1442695041u);
    return static_cast<float>(h & 0x00FFFFFFu) / 16777216.0f;
}

inline float smooth_noise2(float x, float z, uint32_t seed) {
    const int32_t ix = static_cast<int32_t>(std::floor(x));
    const int32_t iz = static_cast<int32_t>(std::floor(z));
    const float fx = x - static_cast<float>(ix);
    const float fz = z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uz = fz * fz * (3.0f - 2.0f * fz);
    const float a = hash2f(ix, iz, seed);
    const float b = hash2f(ix + 1, iz, seed);
    const float c = hash2f(ix, iz + 1, seed);
    const float d = hash2f(ix + 1, iz + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uz;
}

void add_tri(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx,
    const FloraVertex& a, const FloraVertex& b, const FloraVertex& c) {
    const uint32_t base = static_cast<uint32_t>(v.size());
    v.push_back(a);
    v.push_back(b);
    v.push_back(c);
    idx.push_back(base);
    idx.push_back(base + 1);
    idx.push_back(base + 2);
}

void add_curved_blade(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx,
    float ox, float oz, float angle, float width, float height, float bend, float partId) {
    const float ca = std::cos(angle);
    const float sa = std::sin(angle);
    const float rx = -sa;
    const float rz = ca;
    const float fx = ca;
    const float fz = sa;

    constexpr int kSegs = 3;
    float xs[kSegs + 1];
    float ys[kSegs + 1];
    float zs[kSegs + 1];
    float ws[kSegs + 1];
    for (int i = 0; i <= kSegs; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kSegs);
        const float curve = bend * t * t;
        xs[i] = ox + fx * curve;
        ys[i] = height * t * (1.0f - 0.14f * t * t);
        zs[i] = oz + fz * curve;
        ws[i] = width * (1.0f - 0.85f * t * t);
    }

    for (int i = 0; i < kSegs; ++i) {
        const float t0 = static_cast<float>(i) / static_cast<float>(kSegs);
        const float t1 = static_cast<float>(i + 1) / static_cast<float>(kSegs);
        const float nx = fx * 0.35f;
        const float ny = 0.88f;
        const float nz = fz * 0.35f;

        FloraVertex bl{{xs[i] - rx * ws[i] * 0.5f, ys[i], zs[i] - rz * ws[i] * 0.5f}, {nx, ny, nz}, {t0, partId}};
        FloraVertex br{{xs[i] + rx * ws[i] * 0.5f, ys[i], zs[i] + rz * ws[i] * 0.5f}, {nx, ny, nz}, {t0, partId}};

        if (i == kSegs - 1) {
            FloraVertex tip{{xs[i + 1], ys[i + 1], zs[i + 1]}, {nx, 0.95f, nz}, {1.0f, partId}};
            add_tri(v, idx, bl, br, tip);
        } else {
            FloraVertex tl{{xs[i + 1] - rx * ws[i + 1] * 0.5f, ys[i + 1], zs[i + 1] - rz * ws[i + 1] * 0.5f}, {nx, ny, nz}, {t1, partId}};
            FloraVertex tr{{xs[i + 1] + rx * ws[i + 1] * 0.5f, ys[i + 1], zs[i + 1] + rz * ws[i + 1] * 0.5f}, {nx, ny, nz}, {t1, partId}};
            add_tri(v, idx, bl, br, tr);
            add_tri(v, idx, bl, tr, tl);
        }
    }
}

void build_fallback_grass(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx) {
    // 5-blade stylized radial grass clump (~42 units tall, organic arching silhouette)
    const float angles[5] = {0.15f, 1.38f, 2.65f, 3.92f, 5.18f};
    const float heights[5] = {42.0f, 36.0f, 45.0f, 33.0f, 39.0f};
    const float widths[5] = {7.2f, 6.4f, 7.6f, 6.0f, 6.8f};
    const float bends[5] = {12.5f, 15.0f, 10.5f, 16.5f, 13.0f};
    const float rads[5] = {4.0f, 5.5f, 3.2f, 6.0f, 4.8f};
    for (int i = 0; i < 5; ++i) {
        add_curved_blade(v, idx,
            std::cos(angles[i]) * rads[i], std::sin(angles[i]) * rads[i],
            angles[i], widths[i], heights[i], bends[i], 0.0f);
    }
}

void build_fallback_clover(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx) {
    // Low road-edge cushion: 3 short blades + 3 tilted clover leaf pads (~15 units tall)
    for (int i = 0; i < 3; ++i) {
        const float a = static_cast<float>(i) * (2.0f * kPi / 3.0f) + 0.3f;
        add_curved_blade(v, idx, std::cos(a) * 3.0f, std::sin(a) * 3.0f, a, 5.0f, 16.0f, 7.0f, 0.0f);
        const float la = a + 1.05f;
        const float cx = std::cos(la) * 6.5f;
        const float cz = std::sin(la) * 6.5f;
        const float cy = 7.5f + static_cast<float>(i) * 1.4f;
        const float r = 5.4f;
        FloraVertex p0{{cx, cy - 1.0f, cz}, {0.f, 1.f, 0.f}, {0.45f, 0.0f}};
        FloraVertex p1{{cx + std::cos(la - 0.7f) * r, cy + 1.2f, cz + std::sin(la - 0.7f) * r}, {0.f, 1.f, 0.f}, {0.75f, 0.0f}};
        FloraVertex p2{{cx + std::cos(la) * (r * 1.35f), cy + 0.5f, cz + std::sin(la) * (r * 1.35f)}, {0.f, 1.f, 0.f}, {0.95f, 0.0f}};
        FloraVertex p3{{cx + std::cos(la + 0.7f) * r, cy + 1.2f, cz + std::sin(la + 0.7f) * r}, {0.f, 1.f, 0.f}, {0.75f, 0.0f}};
        add_tri(v, idx, p0, p1, p2);
        add_tri(v, idx, p0, p2, p3);
    }
}

void build_fallback_fern(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx) {
    // 6-frond radial woodland fern for cliff/rock/fence bases
    for (int i = 0; i < 6; ++i) {
        const float a = static_cast<float>(i) * (2.0f * kPi / 6.0f) + (i % 2 ? 0.12f : -0.08f);
        const float h = (i % 2 == 0) ? 28.0f : 22.0f;
        const float b = (i % 2 == 0) ? 24.0f : 19.0f;
        add_curved_blade(v, idx, std::cos(a) * 2.5f, std::sin(a) * 2.5f, a, 12.5f, h, b, 0.0f);
    }
}

void add_blossom_head(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx,
    float cx, float cy, float cz, float petalLen, float tiltX, float tiltZ) {
    // Cupped 5-petal 3D blossom (partId=1) + raised golden center (partId=2)
    const FloraVertex ctr{{cx, cy + 0.9f, cz}, {0.f, 1.f, 0.f}, {0.95f, 2.0f}};
    for (int i = 0; i < 5; ++i) {
        const float a0 = static_cast<float>(i) * (2.0f * kPi / 5.0f);
        const float a1 = a0 + (2.0f * kPi / 5.0f);
        const float am = 0.5f * (a0 + a1);
        const float cRad = petalLen * 0.28f;
        FloraVertex c0{{cx + std::cos(a0) * cRad, cy + 0.3f, cz + std::sin(a0) * cRad}, {0.f, 1.f, 0.f}, {0.92f, 2.0f}};
        FloraVertex c1{{cx + std::cos(a1) * cRad, cy + 0.3f, cz + std::sin(a1) * cRad}, {0.f, 1.f, 0.f}, {0.92f, 2.0f}};
        add_tri(v, idx, ctr, c0, c1);

        const float dx = std::cos(am);
        const float dz = std::sin(am);
        const float sx = -dz;
        const float sz = dx;
        const float w = petalLen * 0.44f;
        const float tipLift = petalLen * 0.24f + dx * tiltX + dz * tiltZ;
        FloraVertex pb{{cx + dx * (cRad * 0.7f), cy, cz + dz * (cRad * 0.7f)}, {0.f, 1.f, 0.f}, {0.88f, 1.0f}};
        FloraVertex pl{{cx + dx * (petalLen * 0.58f) - sx * w, cy + tipLift * 0.6f, cz + dz * (petalLen * 0.58f) - sz * w}, {dx * 0.3f, 0.95f, dz * 0.3f}, {0.96f, 1.0f}};
        FloraVertex pr{{cx + dx * (petalLen * 0.58f) + sx * w, cy + tipLift * 0.6f, cz + dz * (petalLen * 0.58f) + sz * w}, {dx * 0.3f, 0.95f, dz * 0.3f}, {0.96f, 1.0f}};
        FloraVertex pt{{cx + dx * petalLen, cy + tipLift, cz + dz * petalLen}, {dx * 0.4f, 0.9f, dz * 0.4f}, {1.0f, 1.0f}};
        add_tri(v, idx, pb, pl, pt);
        add_tri(v, idx, pb, pt, pr);
    }
}

void build_fallback_flower(std::vector<FloraVertex>& v, std::vector<uint32_t>& idx, float scaleMul) {
    // 2 basal leaves + 2 arching stems + 2 5-petal 3D blossoms
    add_curved_blade(v, idx, -2.0f, 1.0f, 0.7f, 5.5f, 19.0f * scaleMul, 8.0f, 0.0f);
    add_curved_blade(v, idx, 2.5f, -1.5f, 3.8f, 5.5f, 17.0f * scaleMul, 8.5f, 0.0f);
    add_curved_blade(v, idx, -1.5f, -1.0f, 1.9f, 2.6f, 31.0f * scaleMul, 6.0f, 0.0f);
    add_curved_blade(v, idx, 2.0f, 1.5f, 5.1f, 2.4f, 25.0f * scaleMul, 7.5f, 0.0f);
    add_blossom_head(v, idx, -1.5f + std::cos(1.9f) * 6.0f, 31.0f * scaleMul * 0.86f, -1.0f + std::sin(1.9f) * 6.0f, 6.4f * scaleMul, 0.8f, 0.4f);
    add_blossom_head(v, idx, 2.0f + std::cos(5.1f) * 7.5f, 25.0f * scaleMul * 0.86f, 1.5f + std::sin(5.1f) * 7.5f, 5.4f * scaleMul, -0.6f, 0.7f);
}

bool try_load_obj_species(const std::filesystem::path& path, float targetHeight,
    bool hasPetals, std::vector<FloraVertex>& outVerts, std::vector<uint32_t>& outIdx) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    std::ifstream in(path);
    if (!in.is_open()) {
        return false;
    }

    std::vector<std::array<float, 3>> positions;
    std::vector<std::array<float, 3>> normals;
    std::vector<std::array<int, 6>> tris;  // p0,n0, p1,n1, p2,n2
    std::string line;
    constexpr size_t kMaxTris = 1200;

    while (std::getline(in, line)) {
        if (line.size() < 2) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::array<float, 3> p{};
            if (ss >> p[0] >> p[1] >> p[2]) positions.push_back(p);
        } else if (line[0] == 'v' && line[1] == 'n' && line[2] == ' ') {
            std::istringstream ss(line.substr(3));
            std::array<float, 3> n{};
            if (ss >> n[0] >> n[1] >> n[2]) normals.push_back(n);
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::vector<std::pair<int, int>> poly;
            std::string tok;
            while (ss >> tok) {
                int pi = 0, ni = 0;
                const size_t s1 = tok.find('/');
                if (s1 == std::string::npos) {
                    pi = std::atoi(tok.c_str());
                } else {
                    pi = std::atoi(tok.substr(0, s1).c_str());
                    const size_t s2 = tok.find('/', s1 + 1);
                    if (s2 != std::string::npos && s2 + 1 < tok.size()) {
                        ni = std::atoi(tok.substr(s2 + 1).c_str());
                    }
                }
                if (pi < 0) pi = static_cast<int>(positions.size()) + pi + 1;
                if (ni < 0) ni = static_cast<int>(normals.size()) + ni + 1;
                if (pi >= 1 && pi <= static_cast<int>(positions.size())) {
                    poly.push_back({pi - 1, (ni >= 1 && ni <= static_cast<int>(normals.size())) ? (ni - 1) : -1});
                }
            }
            for (size_t k = 1; k + 1 < poly.size() && tris.size() < kMaxTris; ++k) {
                tris.push_back({poly[0].first, poly[0].second, poly[k].first, poly[k].second, poly[k + 1].first, poly[k + 1].second});
            }
        }
    }

    if (positions.empty() || tris.empty()) {
        return false;
    }

    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f, minZ = 1e9f, maxZ = -1e9f;
    for (const auto& p : positions) {
        minX = std::min(minX, p[0]); maxX = std::max(maxX, p[0]);
        minY = std::min(minY, p[1]); maxY = std::max(maxY, p[1]);
        minZ = std::min(minZ, p[2]); maxZ = std::max(maxZ, p[2]);
    }
    const float h = std::max(maxY - minY, 1e-4f);
    const float sc = targetHeight / h;
    const float cx = 0.5f * (minX + maxX);
    const float cz = 0.5f * (minZ + maxZ);

    for (const auto& t : tris) {
        FloraVertex fv[3]{};
        const auto& p0 = positions[t[0]];
        const auto& p1 = positions[t[2]];
        const auto& p2 = positions[t[4]];
        const float ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
        const float vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
        float fnx = uy * vz - uz * vy, fny = uz * vx - ux * vz, fnz = ux * vy - uy * vx;
        const float fl = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
        if (fl > 1e-5f) { fnx /= fl; fny /= fl; fnz /= fl; } else { fnx = 0.f; fny = 1.f; fnz = 0.f; }

        for (int k = 0; k < 3; ++k) {
            const auto& p = positions[t[k * 2]];
            const int ni = t[k * 2 + 1];
            const float hf = std::clamp((p[1] - minY) / h, 0.0f, 1.0f);
            fv[k].pos[0] = (p[0] - cx) * sc;
            fv[k].pos[1] = (p[1] - minY) * sc;
            fv[k].pos[2] = (p[2] - cz) * sc;
            if (ni >= 0) {
                fv[k].nrm[0] = normals[ni][0];
                fv[k].nrm[1] = normals[ni][1];
                fv[k].nrm[2] = normals[ni][2];
            } else {
                fv[k].nrm[0] = fnx;
                fv[k].nrm[1] = fny;
                fv[k].nrm[2] = fnz;
            }
            fv[k].meta[0] = hf;
            fv[k].meta[1] = (hasPetals && hf > 0.72f) ? 1.0f : 0.0f;
        }
        add_tri(outVerts, outIdx, fv[0], fv[1], fv[2]);
    }
    DuskLog.info("Remaster Flora: loaded custom OBJ {} ({} tris)", path.filename().string(), tris.size());
    return true;
}

void rebuild_cpu_mesh_bank() {
    CpuMeshBank bank{};
    bank.verts.reserve(1024);
    bank.indices.reserve(2048);

    const std::array<std::filesystem::path, 2> dirs = {
        std::filesystem::path("/storage/emulated/0/Download/Dusk/remaster_models"),
        dusk::ConfigPath / "remaster_models",
    };
    const std::array<const char*, kSpeciesCount> names = {
        "grass_clump.obj", "clover.obj", "fern.obj", "flower_blue.obj", "flower_yellow.obj"
    };
    const std::array<float, kSpeciesCount> targetHeights = {42.0f, 16.0f, 28.0f, 32.0f, 28.0f};
    const std::array<bool, kSpeciesCount> hasPetals = {false, false, false, true, true};

    for (uint32_t s = 0; s < kSpeciesCount; ++s) {
        const uint32_t firstIdx = static_cast<uint32_t>(bank.indices.size());
        bool loaded = false;
        for (const auto& d : dirs) {
            if (try_load_obj_species(d / names[s], targetHeights[s], hasPetals[s], bank.verts, bank.indices)) {
                loaded = true;
                bank.customObjLoaded++;
                break;
            }
        }
        if (!loaded) {
            switch (s) {
            case 0: build_fallback_grass(bank.verts, bank.indices); break;
            case 1: build_fallback_clover(bank.verts, bank.indices); break;
            case 2: build_fallback_fern(bank.verts, bank.indices); break;
            case 3: build_fallback_flower(bank.verts, bank.indices, 1.0f); break;
            case 4: build_fallback_flower(bank.verts, bank.indices, 0.90f); break;
            }
        }
        bank.slices[s] = {firstIdx, static_cast<uint32_t>(bank.indices.size()) - firstIdx};
    }

    std::lock_guard lock(g_meshMutex);
    bank.gen = g_cpuBank.gen + 1;
    g_cpuBank = std::move(bank);
    mutable_diagnostics().floraCustomObjCount = g_cpuBank.customObjLoaded;
    g_meshDirty.store(false, std::memory_order_release);
}

bool surface_is_grass(int att0, uint32_t mask) {
    if (att0 < 0 || att0 >= 32) {
        return false;
    }
    return (mask & (1u << static_cast<uint32_t>(att0))) != 0u;
}

struct GroundSample {
    bool valid = false;
    bool isGrass = false;
    bool isUnderwater = false;
    float y = 0.0f;
    float ny = 1.0f;
    int att0 = -1;
    int gndCode = -1;
    int sound = -1;
};

GroundSample sample_ground(float wx, float wz, float refY, uint32_t surfaceMask) {
    GroundSample out{};
    cXyz probe{};
    probe.x = wx;
    probe.y = refY + 750.0f;
    probe.z = wz;

    dBgS_ObjGndChk gndChk;
    gndChk.SetPos(&probe);
    const f32 gy = dComIfG_Bgsp().GroundCross(&gndChk);
    if (!std::isfinite(gy) || gy < -1e8f || !gndChk.ChkSetInfo()) {
        return out;
    }

    // Reject hits wildly far above/below the reference elevation
    if (std::fabs(gy - refY) > 1600.0f) {
        return out;
    }

    out.valid = true;
    out.y = gy;

    cXyz p0{}, p1{}, p2{};
    if (dComIfG_Bgsp().GetTriPnt(gndChk, &p0, &p1, &p2)) {
        const float ux = p1.x - p0.x, uy = p1.y - p0.y, uz = p1.z - p0.z;
        const float vx = p2.x - p0.x, vy = p2.y - p0.y, vz = p2.z - p0.z;
        const float nx = uy * vz - uz * vy;
        const float ny = uz * vx - ux * vz;
        const float nz = ux * vy - uy * vx;
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-4f) {
            out.ny = std::fabs(ny) / len;
        }
    }

    if (dBgW_Base* bgw = dComIfG_Bgsp().GetBgWBasePointer(gndChk)) {
        out.att0 = bgw->GetPolyAtt0(gndChk);
        out.gndCode = bgw->GetGroundCode(gndChk);
    }
    out.sound = static_cast<int>(dKy_pol_sound_get(&gndChk));
    out.isGrass = surface_is_grass(out.att0, surfaceMask) && (out.ny >= 0.62f);

    if (out.isGrass) {
        dBgS_ObjGndChk_Wtr wtrChk;
        wtrChk.SetPos(&probe);
        const f32 wy = dComIfG_Bgsp().GroundCross(&wtrChk);
        if (std::isfinite(wy) && wy > gy + 2.0f) {
            out.isUnderwater = true;
            out.isGrass = false;
        }
    }
    return out;
}

FloraChunk build_flora_chunk(int32_t cx, int32_t cz, float refY, const RemasterSettings& s) {
    FloraChunk chunk{};
    const float density = std::clamp(s.floraDensity, 0.25f, 2.0f);
    const int gridN = std::clamp(static_cast<int>(std::round(7.0f * std::sqrt(density))), 4, 10);
    const float cellStep = kChunkSize / static_cast<float>(gridN);
    const float x0 = static_cast<float>(cx) * kChunkSize;
    const float z0 = static_cast<float>(cz) * kChunkSize;

    // 1. Sample grid once + 1-ring border to detect dirt road edges & cliff banks cleanly
    const int extN = gridN + 2;
    std::vector<GroundSample> grid(static_cast<size_t>(extN * extN));
    for (int gz = -1; gz <= gridN; ++gz) {
        for (int gx = -1; gx <= gridN; ++gx) {
            const int32_t wxIdx = cx * gridN + gx;
            const int32_t wzIdx = cz * gridN + gz;
            const float jx = (hash2f(wxIdx, wzIdx, 11u) - 0.5f) * 0.72f;
            const float jz = (hash2f(wxIdx, wzIdx, 29u) - 0.5f) * 0.72f;
            const float wx = x0 + (static_cast<float>(gx) + 0.5f + jx) * cellStep;
            const float wz = z0 + (static_cast<float>(gz) + 0.5f + jz) * cellStep;
            grid[static_cast<size_t>((gz + 1) * extN + (gx + 1))] = sample_ground(wx, wz, refY, s.floraSurfaceMask);
        }
    }

    auto at = [&](int gx, int gz) -> const GroundSample& {
        return grid[static_cast<size_t>((gz + 1) * extN + (gx + 1))];
    };

    for (int gz = 0; gz < gridN; ++gz) {
        for (int gx = 0; gx < gridN; ++gx) {
            const GroundSample& gs = at(gx, gz);
            if (!gs.isGrass) {
                continue;
            }
            const int32_t wxIdx = cx * gridN + gx;
            const int32_t wzIdx = cz * gridN + gz;
            const float jx = (hash2f(wxIdx, wzIdx, 11u) - 0.5f) * 0.72f;
            const float jz = (hash2f(wxIdx, wzIdx, 29u) - 0.5f) * 0.72f;
            const float wx = x0 + (static_cast<float>(gx) + 0.5f + jx) * cellStep;
            const float wz = z0 + (static_cast<float>(gz) + 0.5f + jz) * cellStep;

            // Classify 4-zone ecosystem from immediate neighbors & slope
            int nonGrassNeighbors = 0;
            bool nearHardEdge = false;
            const int dx[4] = {-1, 1, 0, 0};
            const int dz[4] = {0, 0, -1, 1};
            for (int k = 0; k < 4; ++k) {
                const GroundSample& nb = at(gx + dx[k], gz + dz[k]);
                if (!nb.isGrass) {
                    nonGrassNeighbors++;
                    if (nb.valid && (nb.ny < 0.62f || nb.att0 == 1 || nb.att0 == 4)) {
                        nearHardEdge = true;
                    }
                }
            }

            const bool isRoadBorder = (nonGrassNeighbors > 0 && !nearHardEdge);
            const bool isBankOrRock = (gs.ny < 0.84f || nearHardEdge);

            const float macroNoise = smooth_noise2(wx * 0.0028f, wz * 0.0028f, 101u);
            const float flowerCluster = smooth_noise2(wx * 0.0042f, wz * 0.0042f, 307u);
            const float r0 = hash2f(wxIdx, wzIdx, 47u);
            const float r1 = hash2f(wxIdx, wzIdx, 73u);
            const float r2 = hash2f(wxIdx, wzIdx, 131u);
            const float yaw = r0 * (2.0f * kPi);
            const float hueJ = (macroNoise * 2.0f - 1.0f) * 0.75f + (r1 * 2.0f - 1.0f) * 0.25f;

            // Zone 1: Dirt trail border -> tapered short grass + clover cushion
            if (isRoadBorder) {
                const float taper = (nonGrassNeighbors >= 2) ? 0.42f : 0.60f;
                FloraInstance inst{};
                inst.posScale[0] = wx;
                inst.posScale[1] = gs.y - 2.0f;
                inst.posScale[2] = wz;
                inst.posScale[3] = 0.85f + r1 * 0.35f;
                inst.rotTint[0] = yaw;
                inst.rotTint[1] = taper * (0.85f + r2 * 0.30f);
                inst.rotTint[2] = hueJ;
                inst.rotTint[3] = 0.94f;
                if (r2 < 0.42f * s.floraCloverEdge) {
                    chunk.buckets[1].push_back(inst);  // Clover
                } else {
                    chunk.buckets[0].push_back(inst);  // Short tapered grass
                }
                continue;
            }

            // Zone 2: Sloped bank / rock / fence base -> woodland ferns + lush deeper grass
            if (isBankOrRock && r2 < 0.34f * s.floraFernBank) {
                FloraInstance fern{};
                fern.posScale[0] = wx;
                fern.posScale[1] = gs.y - 2.5f;
                fern.posScale[2] = wz;
                fern.posScale[3] = 0.85f + r1 * 0.45f;
                fern.rotTint[0] = yaw;
                fern.rotTint[1] = 0.85f + r0 * 0.40f;
                fern.rotTint[2] = hueJ - 0.15f;
                fern.rotTint[3] = 0.86f;
                chunk.buckets[2].push_back(fern);
                continue;
            }

            // Zone 3: Open lush meadow -> primary grass clump
            {
                FloraInstance g{};
                g.posScale[0] = wx;
                g.posScale[1] = gs.y - 2.5f;
                g.posScale[2] = wz;
                g.posScale[3] = 0.88f + r1 * 0.42f;
                g.rotTint[0] = yaw;
                g.rotTint[1] = (0.72f + macroNoise * 0.56f) * (0.88f + r2 * 0.24f);
                g.rotTint[2] = hueJ;
                g.rotTint[3] = isBankOrRock ? 0.90f : 1.04f;
                chunk.buckets[0].push_back(g);
            }

            // Clustered 3D wildflower pockets (never uniform!)
            if (!isBankOrRock && s.floraFlowerDensity > 0.01f && flowerCluster > 0.62f) {
                const float prob = (flowerCluster - 0.62f) * 1.45f * s.floraFlowerDensity;
                if (r2 < prob) {
                    const float colorPatch = smooth_noise2(wx * 0.0031f, wz * 0.0031f, 521u);
                    const uint32_t species = (colorPatch > 0.48f) ? 3u : 4u;  // 3=Blue/Violet, 4=Yellow/Orange
                    FloraInstance fl{};
                    fl.posScale[0] = wx + (r0 - 0.5f) * 10.0f;
                    fl.posScale[1] = gs.y - 1.5f;
                    fl.posScale[2] = wz + (r1 - 0.5f) * 10.0f;
                    fl.posScale[3] = 0.88f + r1 * 0.36f;
                    fl.rotTint[0] = yaw + 1.1f;
                    fl.rotTint[1] = 0.88f + r0 * 0.36f;
                    fl.rotTint[2] = (r1 * 2.0f - 1.0f);
                    fl.rotTint[3] = 1.08f;
                    chunk.buckets[species].push_back(fl);
                }
            }
        }
    }
    return chunk;
}

void ensure_gpu_resources(const aurora::gfx::DrawContext& ctx, bool reversedZ, uint32_t meshGen) {
    if (g_gpu.device.Get() != ctx.device.Get()) {
        g_gpu.reset();
        g_gpu.device = ctx.device;
    }

    if (g_gpu.uploadedMeshGen != meshGen || !g_gpu.staticVbo || !g_gpu.staticIbo) {
        std::vector<FloraVertex> vertsCopy;
        std::vector<uint32_t> idxCopy;
        std::array<MeshSlice, kSpeciesCount> slicesCopy{};
        uint32_t genCopy = 0;
        {
            std::lock_guard lock(g_meshMutex);
            vertsCopy = g_cpuBank.verts;
            idxCopy = g_cpuBank.indices;
            slicesCopy = g_cpuBank.slices;
            genCopy = g_cpuBank.gen;
        }
        if (!vertsCopy.empty() && !idxCopy.empty()) {
            wgpu::BufferDescriptor vbd{};
            vbd.label = "Remaster Flora Static VBO";
            vbd.size = (vertsCopy.size() * sizeof(FloraVertex) + 15u) & ~15u;
            vbd.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst;
            g_gpu.staticVbo = ctx.device.CreateBuffer(&vbd);
            ctx.queue.WriteBuffer(g_gpu.staticVbo, 0, vertsCopy.data(), vertsCopy.size() * sizeof(FloraVertex));

            wgpu::BufferDescriptor ibd{};
            ibd.label = "Remaster Flora Static IBO";
            ibd.size = (idxCopy.size() * sizeof(uint32_t) + 15u) & ~15u;
            ibd.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst;
            g_gpu.staticIbo = ctx.device.CreateBuffer(&ibd);
            ctx.queue.WriteBuffer(g_gpu.staticIbo, 0, idxCopy.data(), idxCopy.size() * sizeof(uint32_t));

            g_gpu.slices = slicesCopy;
            g_gpu.uploadedMeshGen = genCopy;
        }
    }

    if (!g_gpu.bgl) {
        wgpu::BindGroupLayoutEntry e{};
        e.binding = 0;
        e.visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
        e.buffer.type = wgpu::BufferBindingType::Uniform;
        e.buffer.hasDynamicOffset = false;

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.label = "Remaster Flora BGL";
        bgld.entryCount = 1;
        bgld.entries = &e;
        g_gpu.bgl = ctx.device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.label = "Remaster Flora PL";
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &g_gpu.bgl;
        g_gpu.pl = ctx.device.CreatePipelineLayout(&pld);
    }

    if (g_gpu.pipe && g_gpu.layoutValid && g_gpu.layoutKey == ctx.layout.key && g_gpu.reversedZ == reversedZ) {
        return;
    }

    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = kFloraWgsl;
    wgpu::ShaderModuleDescriptor smd{};
    smd.nextInChain = &wgsl;
    smd.label = "Remaster Flora Shader";
    auto mod = ctx.device.CreateShaderModule(&smd);

    wgpu::VertexAttribute vAttrs[3]{};
    vAttrs[0].format = wgpu::VertexFormat::Float32x3;
    vAttrs[0].offset = offsetof(FloraVertex, pos);
    vAttrs[0].shaderLocation = 0;
    vAttrs[1].format = wgpu::VertexFormat::Float32x3;
    vAttrs[1].offset = offsetof(FloraVertex, nrm);
    vAttrs[1].shaderLocation = 1;
    vAttrs[2].format = wgpu::VertexFormat::Float32x2;
    vAttrs[2].offset = offsetof(FloraVertex, meta);
    vAttrs[2].shaderLocation = 2;

    wgpu::VertexAttribute iAttrs[2]{};
    iAttrs[0].format = wgpu::VertexFormat::Float32x4;
    iAttrs[0].offset = offsetof(FloraInstance, posScale);
    iAttrs[0].shaderLocation = 3;
    iAttrs[1].format = wgpu::VertexFormat::Float32x4;
    iAttrs[1].offset = offsetof(FloraInstance, rotTint);
    iAttrs[1].shaderLocation = 4;

    wgpu::VertexBufferLayout vbls[2]{};
    vbls[0].arrayStride = sizeof(FloraVertex);
    vbls[0].stepMode = wgpu::VertexStepMode::Vertex;
    vbls[0].attributeCount = 3;
    vbls[0].attributes = vAttrs;
    vbls[1].arrayStride = sizeof(FloraInstance);
    vbls[1].stepMode = wgpu::VertexStepMode::Instance;
    vbls[1].attributeCount = 2;
    vbls[1].attributes = iAttrs;

    std::array<wgpu::ColorTargetState, aurora::gfx::MaxColorAttachments> targets{};
    const uint32_t count = std::min<uint32_t>(ctx.layout.colorAttachmentCount, aurora::gfx::MaxColorAttachments);
    for (uint32_t i = 0; i < count; ++i) {
        targets[i].format = ctx.layout.colorAttachments[i].format;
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
    ds.format = ctx.layout.depthStencilFormat;
    ds.depthWriteEnabled = true;
    ds.depthCompare = reversedZ ? wgpu::CompareFunction::GreaterEqual : wgpu::CompareFunction::LessEqual;

    wgpu::RenderPipelineDescriptor pd{};
    pd.label = "Remaster Flora Pipeline";
    pd.layout = g_gpu.pl;
    pd.vertex.module = mod;
    pd.vertex.entryPoint = "vs_main";
    pd.vertex.bufferCount = 2;
    pd.vertex.buffers = vbls;
    pd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    pd.primitive.cullMode = wgpu::CullMode::None;
    pd.primitive.frontFace = wgpu::FrontFace::CCW;
    pd.multisample.count = ctx.layout.sampleCount;
    pd.multisample.mask = UINT32_MAX;
    pd.fragment = &fs;
    if (ctx.layout.depthStencilFormat != wgpu::TextureFormat::Undefined) {
        pd.depthStencil = &ds;
    }

    g_gpu.pipe = ctx.device.CreateRenderPipeline(&pd);
    g_gpu.layoutKey = ctx.layout.key;
    g_gpu.layoutValid = true;
    g_gpu.reversedZ = reversedZ;
}

void flora_draw_callback(const aurora::gfx::DrawContext& ctx, const wgpu::RenderPassEncoder& pass,
    const void* payloadPtr, size_t payloadSize, void*) {
    if (payloadSize != sizeof(FloraDrawPayload) || !ctx.vertexBuffer || !ctx.uniformBuffer) {
        return;
    }
    const auto& p = *static_cast<const FloraDrawPayload*>(payloadPtr);
    ensure_gpu_resources(ctx, p.reversedZ != 0u, p.meshGen);
    if (!g_gpu.pipe || !g_gpu.staticVbo || !g_gpu.staticIbo) {
        return;
    }

    pass.SetPipeline(g_gpu.pipe);
    pass.SetVertexBuffer(0, g_gpu.staticVbo, 0, wgpu::kWholeSize);
    pass.SetIndexBuffer(g_gpu.staticIbo, wgpu::IndexFormat::Uint32, 0, wgpu::kWholeSize);

    for (uint32_t s = 0; s < kSpeciesCount; ++s) {
        const uint32_t instCount = p.speciesCount[s];
        const auto& sl = g_gpu.slices[s];
        if (instCount == 0u || sl.indexCount == 0u) {
            continue;
        }
        wgpu::BindGroupEntry bge{};
        bge.binding = 0;
        bge.buffer = ctx.uniformBuffer;
        bge.offset = p.uniformOffsets[s];
        bge.size = p.uniformSize;

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = g_gpu.bgl;
        bgd.entryCount = 1;
        bgd.entries = &bge;
        auto bg = ctx.device.CreateBindGroup(&bgd);
        pass.SetBindGroup(0, bg);

        const uint64_t sliceOff = static_cast<uint64_t>(p.instanceOffset) +
                                  static_cast<uint64_t>(p.speciesFirst[s]) * sizeof(FloraInstance);
        const uint64_t sliceBytes = static_cast<uint64_t>(instCount) * sizeof(FloraInstance);
        pass.SetVertexBuffer(1, ctx.vertexBuffer, sliceOff, sliceBytes);
        pass.DrawIndexed(sl.indexCount, instCount, sl.firstIndex, 0, 0);
    }
}

}  // namespace

void request_flora_mesh_reload() {
    g_meshDirty.store(true, std::memory_order_release);
}

void invalidate_flora_chunks() {
    g_chunksDirty.store(true, std::memory_order_release);
}

void shutdown_flora() {
    if (g_floraDrawId != aurora::gfx::InvalidDrawType) {
        aurora::gfx::synchronize();
        aurora::gfx::unregister_draw_type(g_floraDrawId);
        g_floraDrawId = aurora::gfx::InvalidDrawType;
    }
    g_gpu.reset();
    g_chunks.clear();
}

void run_flora_pass() {
    auto& s = settings();
    auto& diag = mutable_diagnostics();
    diag.floraVisibleCount = 0;

    if (!s.enabled || !s.floraEnabled || aurora::gfx::is_offscreen()) {
        return;
    }

    FloraFrameContext fc{};
    if (!get_flora_frame_context(fc) || fc.exteriorFactor < 0.05f || fc.underwaterFactor > 0.7f || fc.effectWeight < 0.05f) {
        return;
    }

    if (g_meshDirty.load(std::memory_order_acquire)) {
        rebuild_cpu_mesh_bank();
    }

    if (g_floraDrawId == aurora::gfx::InvalidDrawType) {
        g_floraDrawId = aurora::gfx::register_draw_type({
            .label = "Remaster Ecosystem Flora",
            .draw = flora_draw_callback,
            .userdata = nullptr,
        });
    }

    const char* stagePtr = dComIfGp_getStartStageName();
    const std::string stageName = stagePtr ? std::string(stagePtr) : std::string();
    const int roomNo = dComIfGp_roomControl_getStayNo();

    const bool paramsChanged =
        g_chunksDirty.exchange(false, std::memory_order_acq_rel) ||
        stageName != g_lastStageName ||
        roomNo != g_lastRoomNo ||
        s.floraSurfaceMask != g_lastSurfaceMask ||
        std::fabs(s.floraDensity - g_lastDensity) > 0.02f ||
        std::fabs(s.floraFlowerDensity - g_lastFlowerDensity) > 0.02f ||
        std::fabs(s.floraCloverEdge - g_lastCloverEdge) > 0.02f ||
        std::fabs(s.floraFernBank - g_lastFernBank) > 0.02f;

    if (paramsChanged) {
        g_chunks.clear();
        g_lastStageName = stageName;
        g_lastRoomNo = roomNo;
        g_lastSurfaceMask = s.floraSurfaceMask;
        g_lastDensity = s.floraDensity;
        g_lastFlowerDensity = s.floraFlowerDensity;
        g_lastCloverEdge = s.floraCloverEdge;
        g_lastFernBank = s.floraFernBank;
    }

    float focusX = fc.camPosW[0];
    float focusY = fc.camPosW[1];
    float focusZ = fc.camPosW[2];
    float playerPos[3] = {0.f, -99999.f, 0.f};
    float pushRad = 0.0f;

    if (fopAc_ac_c* player = dComIfGp_getPlayer(0)) {
        playerPos[0] = player->current.pos.x;
        playerPos[1] = player->current.pos.y;
        playerPos[2] = player->current.pos.z;
        focusX = playerPos[0];
        focusY = playerPos[1];
        focusZ = playerPos[2];
        pushRad = 78.0f;

        // Live under-Link ground diagnostic (updates every 8 frames)
        if ((g_frameCounter & 7u) == 0u) {
            const GroundSample under = sample_ground(playerPos[0], playerPos[2], playerPos[1], s.floraSurfaceMask);
            diag.floraUnderLinkAtt0 = under.att0;
            diag.floraUnderLinkGnd = under.gndCode;
            diag.floraUnderLinkSound = under.sound;
        }
    }

    g_frameCounter++;
    const float range = std::clamp(s.floraRange, 600.0f, 4500.0f);
    const int32_t centerCx = static_cast<int32_t>(std::floor(focusX / kChunkSize));
    const int32_t centerCz = static_cast<int32_t>(std::floor(focusZ / kChunkSize));
    const int32_t chunkRad = std::clamp(static_cast<int32_t>(std::ceil(range / kChunkSize)), 2, 16);

    int builtThisFrame = 0;
    std::array<std::vector<FloraInstance>, kSpeciesCount> visibleBuckets;
    const float maxDist2 = (range + kChunkSize) * (range + kChunkSize);

    for (int32_t dz = -chunkRad; dz <= chunkRad; ++dz) {
        for (int32_t dx = -chunkRad; dx <= chunkRad; ++dx) {
            const int32_t cx = centerCx + dx;
            const int32_t cz = centerCz + dz;
            const float cMidX = (static_cast<float>(cx) + 0.5f) * kChunkSize;
            const float cMidZ = (static_cast<float>(cz) + 0.5f) * kChunkSize;
            const float ddx = cMidX - fc.camPosW[0];
            const float ddz = cMidZ - fc.camPosW[2];
            if (ddx * ddx + ddz * ddz > maxDist2) {
                continue;
            }

            const FloraChunkKey key{cx, cz};
            auto it = g_chunks.find(key);
            if (it == g_chunks.end()) {
                if (builtThisFrame >= kMaxChunkBuildsPerFrame) {
                    continue;
                }
                FloraChunk ch = build_flora_chunk(cx, cz, focusY, s);
                ch.lastUsedFrame = g_frameCounter;
                it = g_chunks.emplace(key, std::move(ch)).first;
                builtThisFrame++;
            } else {
                it->second.lastUsedFrame = g_frameCounter;
            }

            for (uint32_t sp = 0; sp < kSpeciesCount; ++sp) {
                const auto& src = it->second.buckets[sp];
                if (!src.empty()) {
                    visibleBuckets[sp].insert(visibleBuckets[sp].end(), src.begin(), src.end());
                }
            }
        }
    }

    // LRU evict old chunks
    if (static_cast<int>(g_chunks.size()) > kMaxCachedChunks) {
        std::vector<std::pair<uint64_t, FloraChunkKey>> ages;
        ages.reserve(g_chunks.size());
        for (const auto& kv : g_chunks) {
            ages.push_back({kv.second.lastUsedFrame, kv.first});
        }
        std::sort(ages.begin(), ages.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t removeCount = g_chunks.size() - static_cast<size_t>(kMaxCachedChunks - 40);
        for (size_t i = 0; i < removeCount && i < ages.size(); ++i) {
            g_chunks.erase(ages[i].second);
        }
    }
    diag.floraCachedChunks = static_cast<int>(g_chunks.size());

    // Pack visible instances into one contiguous streaming slice (capped safely for Adreno 750)
    std::vector<FloraInstance> packed;
    packed.reserve(std::min<size_t>(kMaxTotalInstances,
        visibleBuckets[0].size() + visibleBuckets[1].size() + visibleBuckets[2].size() +
        visibleBuckets[3].size() + visibleBuckets[4].size()));

    FloraDrawPayload payload{};
    for (uint32_t sp = 0; sp < kSpeciesCount; ++sp) {
        payload.speciesFirst[sp] = static_cast<uint32_t>(packed.size());
        const size_t avail = (packed.size() < kMaxTotalInstances) ? (kMaxTotalInstances - packed.size()) : 0u;
        const size_t take = std::min(visibleBuckets[sp].size(), avail);
        if (take > 0) {
            packed.insert(packed.end(), visibleBuckets[sp].begin(), visibleBuckets[sp].begin() + take);
        }
        payload.speciesCount[sp] = static_cast<uint32_t>(take);
    }

    diag.floraVisibleCount = static_cast<int>(packed.size());
    if (packed.empty()) {
        return;
    }

    const auto instRange = aurora::gfx::push_verts(
        reinterpret_cast<const uint8_t*>(packed.data()),
        packed.size() * sizeof(FloraInstance),
        16);
    if (instRange.size == 0) {
        return;
    }

    FloraUniforms fu{};
    std::memcpy(fu.viewProj, fc.viewProjCol, sizeof(fu.viewProj));
    fu.camPosTime[0] = fc.camPosW[0];
    fu.camPosTime[1] = fc.camPosW[1];
    fu.camPosTime[2] = fc.camPosW[2];
    fu.camPosTime[3] = fc.elapsedSec;
    fu.sunDirElev[0] = fc.sunDirW[0];
    fu.sunDirElev[1] = fc.sunDirW[1];
    fu.sunDirElev[2] = fc.sunDirW[2];
    fu.sunDirElev[3] = fc.sunElev;
    fu.playerPosRad[0] = playerPos[0];
    fu.playerPosRad[1] = playerPos[1];
    fu.playerPosRad[2] = playerPos[2];
    fu.playerPosRad[3] = pushRad;
    fu.floraParams[0] = range;
    fu.floraParams[1] = std::clamp(s.floraHeightScale, 0.35f, 2.2f);
    fu.floraParams[3] = 0.0f;
    fu.biomeFactors[0] = fc.rainFactor;
    fu.biomeFactors[1] = fc.snowFactor;
    fu.biomeFactors[2] = fc.underwaterFactor;
    fu.biomeFactors[3] = fc.exteriorFactor;
    fu.rootColWind[0] = s.floraRootColor[0];
    fu.rootColWind[1] = s.floraRootColor[1];
    fu.rootColWind[2] = s.floraRootColor[2];
    fu.rootColWind[3] = s.floraWindStrength;
    fu.tipColEdge[0] = s.floraTipColor[0];
    fu.tipColEdge[1] = s.floraTipColor[1];
    fu.tipColEdge[2] = s.floraTipColor[2];
    fu.tipColEdge[3] = 0.0f;
    fu.skyTint[0] = s.skyHorizonDay[0];
    fu.skyTint[1] = s.skyHorizonDay[1];
    fu.skyTint[2] = s.skyHorizonDay[2];
    fu.skyTint[3] = 1.0f;

    for (uint32_t sp = 0; sp < kSpeciesCount; ++sp) {
        if (payload.speciesCount[sp] == 0u) continue;
        fu.floraParams[2] = static_cast<float>(sp);
        const auto ur = aurora::gfx::push_uniform(reinterpret_cast<const uint8_t*>(&fu), sizeof(FloraUniforms));
        if (ur.size == 0) {
            return;
        }
        payload.uniformOffsets[sp] = ur.offset;
        payload.uniformSize = ur.size;
    }

    payload.instanceOffset = instRange.offset;
    payload.instanceSize = instRange.size;
    {
        std::lock_guard lock(g_meshMutex);
        payload.meshGen = g_cpuBank.gen;
    }
    payload.reversedZ = fc.usesReversedZ ? 1u : 0u;

    aurora::gfx::push_custom_draw(g_floraDrawId, &payload, sizeof(payload));
}

}  // namespace dusk::remaster
