#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace dusk::remaster {

struct RemasterSettings {
    // Master
    bool enabled = true;

    // Bloom control (kill muddy vanilla yellow EFB bloom + thresholded filmic bloom)
    bool suppressVanillaBloom = true;
    float vanillaBloomScale = 0.0f;
    bool filmicBloomEnabled = true;
    float bloomThreshold = 0.88f;
    float bloomKnee = 0.35f;
    float bloomIntensity = 0.24f;
    float bloomRadius = 2.4f;

    // Pre-lighting Col0 olive-mud neutralization (calibrated M2 defaults: no chalky lift, no pink roofs)
    float col0DemudStrength = 0.34f;
    float col0Lift = 0.000f;
    float col0DesatOlive = 0.22f;
    float col0WarmBias = 0.00f;
    float interiorDemudScale = 0.18f;

    // Hemisphere sky/ground bounce
    std::array<float, 3> hemiSkyColor{0.54f, 0.74f, 0.96f};
    float hemiSkyStrength = 0.07f;
    std::array<float, 3> hemiGroundColor{0.48f, 0.37f, 0.25f};
    float hemiGroundStrength = 0.04f;

    // Local dynamic point-light glow (mLightInfluence / efplight / pointlight)
    bool pointLightsEnabled = true;
    float pointLightIntensity = 1.20f;
    float pointLightRadiusScale = 1.35f;
    float pointLightSpecStrength = 0.28f;

    // Split-tone palette + exposure + Minimal AgX (calibrated non-chalky stylized PBR)
    float exposure = 0.94f;
    // Warm golden-cream highlights (#FFE6B8)
    std::array<float, 3> highlightTint{1.000f, 0.902f, 0.722f};
    // Cool indigo-slate shadows (#263854)
    std::array<float, 3> shadowTint{0.149f, 0.220f, 0.329f};
    float splitToneStrength = 0.28f;
    float shadowLift = 0.000f;
    float saturation = 1.00f;
    float contrast = 1.06f;
    bool agxEnabled = true;
    float agxPunch = 1.06f;
    float agxLookSat = 1.04f;

    // Milestone 2A: Full Multi-Layer Sky Dome, Sculptural Cumulus Clouds & God-Rays
    bool skyEnabled = true;
    float skyReplaceStrength = 0.96f;
    std::array<float, 3> skyZenithDay{0.16f, 0.49f, 0.85f};
    std::array<float, 3> skyHorizonDay{0.58f, 0.82f, 0.95f};
    float cloudCoverage = 0.52f;
    float cloudSoftness = 0.42f;
    float cloudDetail = 0.65f;
    float cloudSpeed = 0.18f;
    float sunGlowStrength = 0.55f;
    float godRayStrength = 0.28f;

    // Milestone 2A: Cool-Blue Aerial Cliff Haze & World-Space Valley Mist
    bool mistEnabled = true;
    float aerialHazeDensity = 0.42f;
    float aerialHazeStart = 750.0f;
    float aerialHazeRange = 5500.0f;
    std::array<float, 3> aerialHazeColor{0.48f, 0.67f, 0.82f};
    float valleyMistDensity = 0.36f;
    float valleyMistHeight = 520.0f;
    float valleyMistStart = 850.0f;
    float valleyMistBaseOffset = -120.0f;

    // Milestone 2A: Directional Sun Sculpting, Screen-Space Contact Shadows (SSCS) & Contact AO
    bool worldShadowsEnabled = true;
    float worldShadowStrength = 0.85f;
    float volumetricFogStrength = 0.42f;
    bool previewOverrideEnabled = false;
    float previewHour = 16.5f;
    float previewRain = 0.0f;
    float previewSnow = 0.0f;
    bool sunRelightEnabled = true;
    float sunDirectBoost = 0.54f;
    float sunShadowCoolness = 0.60f;
    bool contactShadowEnabled = false;
    float contactShadowStrength = 0.42f;
    float contactShadowDistance = 120.0f;
    bool contactAoEnabled = false;
    float contactAoStrength = 0.38f;
    float contactAoRadius = 26.0f;

    // Milestone 2A: 5-Biome Automatic Adapters (Day / Sunset / Night / Rain / Snow / Underwater)
    bool autoBiomesEnabled = true;
    float underwaterCausticsStrength = 0.45f;
    float rainWetnessBoost = 0.32f;
    float snowCoolShift = 0.45f;

    // Special-state guards
    bool respectDarkWorld = true;
    bool respectMonoFilter = true;
    bool respectInteriors = true;

    // Milestone 3: Native 4-Zone 3D Ecosystem Flora (Grass, Clover, Ferns, Wildflowers)
    bool floraEnabled = true;
    float floraDensity = 1.0f;
    float floraRange = 2600.0f;
    float floraHeightScale = 1.0f;
    float floraWindStrength = 1.0f;
    float floraFlowerDensity = 0.72f;
    float floraCloverEdge = 1.0f;
    float floraFernBank = 1.0f;
    uint32_t floraSurfaceMask = (1u << 3) | (1u << 13);
    std::array<float, 3> floraRootColor{0.08f, 0.25f, 0.07f};
    std::array<float, 3> floraTipColor{0.46f, 0.68f, 0.17f};
    bool compactUi = false;
};

struct RemasterDiagnostics {
    bool isExterior = false;
    bool isDarkWorld = false;
    bool isMono = false;
    bool hasNormals = false;
    bool isUnderwater = false;
    bool isRaining = false;
    bool isSnowing = false;
    int biomeId = 0;  // 0=Day, 1=Sunset, 2=Night, 3=Rain, 4=Snow, 5=Underwater, 6=Interior
    float sunElevation = 0.45f;
    int activePointLights = 0;
    float daytimeHour = 12.0f;
    float effectWeight = 0.0f;
    float col0ActiveWeight = 0.0f;
    bool passExecuted = false;
    bool bloomShaderFromFile = false;
    bool compositeShaderFromFile = false;
    int shaderReloadCount = 0;
    int floraVisibleCount = 0;
    int floraCachedChunks = 0;
    int floraUnderLinkAtt0 = -1;
    int floraUnderLinkGnd = -1;
    int floraUnderLinkSound = -1;
    int floraCustomObjCount = 0;
};

struct HotfixStatus {
    bool supported = false;
    bool enabled = true;
    bool loadedFromHotfix = false;
    std::string folderPath;
    std::string loadedSource;
    std::string lastError;
};

RemasterSettings& settings();
const RemasterDiagnostics& diagnostics();
RemasterDiagnostics& mutable_diagnostics();

bool& show_tuning_window();

std::filesystem::path preset_path();
void reset_defaults();
bool save_preset();
bool load_preset();
void ensure_loaded();

// DuskHotfix Android bridge (safe no-ops on non-Android platforms)
HotfixStatus get_hotfix_status();
void set_hotfix_enabled(bool enabled);
void set_hotfix_folder_path(const std::string& path);
void revert_hotfix_to_bundled();
void mark_hotfix_boot_healthy();

}  // namespace dusk::remaster
