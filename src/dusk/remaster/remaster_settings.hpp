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
    float bloomThreshold = 0.85f;
    float bloomKnee = 0.35f;
    float bloomIntensity = 0.28f;
    float bloomRadius = 2.5f;

    // Pre-lighting Col0 olive-mud neutralization (runtime uniform, zero shader permutations)
    float col0DemudStrength = 0.72f;
    float col0Lift = 0.08f;
    float col0DesatOlive = 0.65f;
    float col0WarmBias = 0.35f;
    float interiorDemudScale = 0.20f;

    // Hemisphere sky/ground bounce
    std::array<float, 3> hemiSkyColor{0.56f, 0.74f, 0.96f};
    float hemiSkyStrength = 0.14f;
    std::array<float, 3> hemiGroundColor{0.46f, 0.36f, 0.26f};
    float hemiGroundStrength = 0.09f;

    // Local dynamic point-light glow (mLightInfluence / efplight / pointlight)
    bool pointLightsEnabled = true;
    float pointLightIntensity = 1.15f;
    float pointLightRadiusScale = 1.35f;
    float pointLightSpecStrength = 0.28f;

    // Split-tone palette + exposure + Minimal AgX
    float exposure = 1.04f;
    // Warm golden-cream highlights (#FFE6B8)
    std::array<float, 3> highlightTint{1.000f, 0.902f, 0.722f};
    // Cool indigo-slate shadows (#263854)
    std::array<float, 3> shadowTint{0.149f, 0.220f, 0.329f};
    float splitToneStrength = 0.32f;
    float shadowLift = 0.035f;
    float saturation = 1.12f;
    float contrast = 1.05f;
    bool agxEnabled = true;
    float agxPunch = 1.08f;
    float agxLookSat = 1.10f;

    // Special-state guards
    bool respectDarkWorld = true;
    bool respectMonoFilter = true;
    bool respectInteriors = true;
};

struct RemasterDiagnostics {
    bool isExterior = false;
    bool isDarkWorld = false;
    bool isMono = false;
    bool hasNormals = false;
    int activePointLights = 0;
    float daytimeHour = 12.0f;
    float effectWeight = 0.0f;
    float col0ActiveWeight = 0.0f;
    bool passExecuted = false;
    bool bloomShaderFromFile = false;
    bool compositeShaderFromFile = false;
    int shaderReloadCount = 0;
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
