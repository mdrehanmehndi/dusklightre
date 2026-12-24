#include "dusk/remaster/remaster_settings.hpp"

#include "dusk/logging.h"
#include "dusk/main.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>

namespace dusk::remaster {
namespace {

RemasterSettings s_settings;
RemasterDiagnostics s_diagnostics;
bool s_showTuningWindow = false;
bool s_loadedOnce = false;

template <typename T>
void read_opt(const nlohmann::json& j, const char* key, T& dst) {
    if (auto it = j.find(key); it != j.end()) {
        try {
            dst = it->get<T>();
        } catch (...) {
        }
    }
}

void read_color3(const nlohmann::json& j, const char* key, std::array<float, 3>& dst) {
    if (auto it = j.find(key); it != j.end() && it->is_array() && it->size() == 3) {
        try {
            dst[0] = std::clamp((*it)[0].get<float>(), 0.0f, 4.0f);
            dst[1] = std::clamp((*it)[1].get<float>(), 0.0f, 4.0f);
            dst[2] = std::clamp((*it)[2].get<float>(), 0.0f, 4.0f);
        } catch (...) {
        }
    }
}

}  // namespace

RemasterSettings& settings() {
    ensure_loaded();
    return s_settings;
}

const RemasterDiagnostics& diagnostics() {
    return s_diagnostics;
}

RemasterDiagnostics& mutable_diagnostics() {
    return s_diagnostics;
}

bool& show_tuning_window() {
    return s_showTuningWindow;
}

std::filesystem::path preset_path() {
    return ConfigPath / "remaster_preset.json";
}

void reset_defaults() {
    s_settings = RemasterSettings{};
}

bool save_preset() {
    const auto path = preset_path();
    const auto& s = s_settings;
    nlohmann::json j = {
        {"version", 1},
        {"enabled", s.enabled},
        {"suppressVanillaBloom", s.suppressVanillaBloom},
        {"vanillaBloomScale", s.vanillaBloomScale},
        {"filmicBloomEnabled", s.filmicBloomEnabled},
        {"bloomThreshold", s.bloomThreshold},
        {"bloomKnee", s.bloomKnee},
        {"bloomIntensity", s.bloomIntensity},
        {"bloomRadius", s.bloomRadius},
        {"col0DemudStrength", s.col0DemudStrength},
        {"col0Lift", s.col0Lift},
        {"col0DesatOlive", s.col0DesatOlive},
        {"col0WarmBias", s.col0WarmBias},
        {"interiorDemudScale", s.interiorDemudScale},
        {"hemiSkyColor", s.hemiSkyColor},
        {"hemiSkyStrength", s.hemiSkyStrength},
        {"hemiGroundColor", s.hemiGroundColor},
        {"hemiGroundStrength", s.hemiGroundStrength},
        {"pointLightsEnabled", s.pointLightsEnabled},
        {"pointLightIntensity", s.pointLightIntensity},
        {"pointLightRadiusScale", s.pointLightRadiusScale},
        {"pointLightSpecStrength", s.pointLightSpecStrength},
        {"exposure", s.exposure},
        {"highlightTint", s.highlightTint},
        {"shadowTint", s.shadowTint},
        {"splitToneStrength", s.splitToneStrength},
        {"shadowLift", s.shadowLift},
        {"saturation", s.saturation},
        {"contrast", s.contrast},
        {"agxEnabled", s.agxEnabled},
        {"agxPunch", s.agxPunch},
        {"agxLookSat", s.agxLookSat},
        {"respectDarkWorld", s.respectDarkWorld},
        {"respectMonoFilter", s.respectMonoFilter},
        {"respectInteriors", s.respectInteriors},
    };

    try {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream out(path);
        if (!out.is_open()) {
            DuskLog.warn("Remaster preset: failed to open {} for write", path.string());
            return false;
        }
        out << j.dump(2) << '\n';
        DuskLog.info("Remaster preset saved to {}", path.string());
        return true;
    } catch (const std::exception& e) {
        DuskLog.warn("Remaster preset save error: {}", e.what());
        return false;
    }
}

bool load_preset() {
    const auto path = preset_path();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }

    try {
        std::ifstream in(path);
        if (!in.is_open()) {
            return false;
        }
        nlohmann::json j;
        in >> j;
        if (!j.is_object()) {
            return false;
        }

        auto& s = s_settings;
        read_opt(j, "enabled", s.enabled);
        read_opt(j, "suppressVanillaBloom", s.suppressVanillaBloom);
        read_opt(j, "vanillaBloomScale", s.vanillaBloomScale);
        read_opt(j, "filmicBloomEnabled", s.filmicBloomEnabled);
        read_opt(j, "bloomThreshold", s.bloomThreshold);
        read_opt(j, "bloomKnee", s.bloomKnee);
        read_opt(j, "bloomIntensity", s.bloomIntensity);
        read_opt(j, "bloomRadius", s.bloomRadius);
        read_opt(j, "col0DemudStrength", s.col0DemudStrength);
        read_opt(j, "col0Lift", s.col0Lift);
        read_opt(j, "col0DesatOlive", s.col0DesatOlive);
        read_opt(j, "col0WarmBias", s.col0WarmBias);
        read_opt(j, "interiorDemudScale", s.interiorDemudScale);
        read_color3(j, "hemiSkyColor", s.hemiSkyColor);
        read_opt(j, "hemiSkyStrength", s.hemiSkyStrength);
        read_color3(j, "hemiGroundColor", s.hemiGroundColor);
        read_opt(j, "hemiGroundStrength", s.hemiGroundStrength);
        read_opt(j, "pointLightsEnabled", s.pointLightsEnabled);
        read_opt(j, "pointLightIntensity", s.pointLightIntensity);
        read_opt(j, "pointLightRadiusScale", s.pointLightRadiusScale);
        read_opt(j, "pointLightSpecStrength", s.pointLightSpecStrength);
        read_opt(j, "exposure", s.exposure);
        read_color3(j, "highlightTint", s.highlightTint);
        read_color3(j, "shadowTint", s.shadowTint);
        read_opt(j, "splitToneStrength", s.splitToneStrength);
        read_opt(j, "shadowLift", s.shadowLift);
        read_opt(j, "saturation", s.saturation);
        read_opt(j, "contrast", s.contrast);
        read_opt(j, "agxEnabled", s.agxEnabled);
        read_opt(j, "agxPunch", s.agxPunch);
        read_opt(j, "agxLookSat", s.agxLookSat);
        read_opt(j, "respectDarkWorld", s.respectDarkWorld);
        read_opt(j, "respectMonoFilter", s.respectMonoFilter);
        read_opt(j, "respectInteriors", s.respectInteriors);

        DuskLog.info("Remaster preset loaded from {}", path.string());
        return true;
    } catch (const std::exception& e) {
        DuskLog.warn("Remaster preset load error: {}", e.what());
        return false;
    }
}

void ensure_loaded() {
    if (s_loadedOnce) {
        return;
    }
    s_loadedOnce = true;
    load_preset();
}

}  // namespace dusk::remaster
