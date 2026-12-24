#include "dusk/remaster/remaster_settings.hpp"

#include "dusk/logging.h"
#include "dusk/main.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>

#if defined(__ANDROID__)
#include <jni.h>
#include <SDL3/SDL_system.h>
#endif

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
        {"version", 2},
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
        {"skyEnabled", s.skyEnabled},
        {"skyReplaceStrength", s.skyReplaceStrength},
        {"skyZenithDay", s.skyZenithDay},
        {"skyHorizonDay", s.skyHorizonDay},
        {"cloudCoverage", s.cloudCoverage},
        {"cloudSoftness", s.cloudSoftness},
        {"cloudDetail", s.cloudDetail},
        {"cloudSpeed", s.cloudSpeed},
        {"sunGlowStrength", s.sunGlowStrength},
        {"godRayStrength", s.godRayStrength},
        {"mistEnabled", s.mistEnabled},
        {"aerialHazeDensity", s.aerialHazeDensity},
        {"aerialHazeStart", s.aerialHazeStart},
        {"aerialHazeRange", s.aerialHazeRange},
        {"aerialHazeColor", s.aerialHazeColor},
        {"valleyMistDensity", s.valleyMistDensity},
        {"valleyMistHeight", s.valleyMistHeight},
        {"valleyMistStart", s.valleyMistStart},
        {"valleyMistBaseOffset", s.valleyMistBaseOffset},
        {"sunRelightEnabled", s.sunRelightEnabled},
        {"sunDirectBoost", s.sunDirectBoost},
        {"sunShadowCoolness", s.sunShadowCoolness},
        {"contactShadowEnabled", s.contactShadowEnabled},
        {"contactShadowStrength", s.contactShadowStrength},
        {"contactShadowDistance", s.contactShadowDistance},
        {"contactAoEnabled", s.contactAoEnabled},
        {"contactAoStrength", s.contactAoStrength},
        {"contactAoRadius", s.contactAoRadius},
        {"autoBiomesEnabled", s.autoBiomesEnabled},
        {"underwaterCausticsStrength", s.underwaterCausticsStrength},
        {"rainWetnessBoost", s.rainWetnessBoost},
        {"snowCoolShift", s.snowCoolShift},
        {"respectDarkWorld", s.respectDarkWorld},
        {"respectMonoFilter", s.respectMonoFilter},
        {"respectInteriors", s.respectInteriors},
        {"floraEnabled", s.floraEnabled},
        {"floraDensity", s.floraDensity},
        {"floraRange", s.floraRange},
        {"floraHeightScale", s.floraHeightScale},
        {"floraWindStrength", s.floraWindStrength},
        {"floraFlowerDensity", s.floraFlowerDensity},
        {"floraCloverEdge", s.floraCloverEdge},
        {"floraFernBank", s.floraFernBank},
        {"floraSurfaceMask", s.floraSurfaceMask},
        {"floraRootColor", s.floraRootColor},
        {"floraTipColor", s.floraTipColor},
        {"compactUi", s.compactUi},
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

        int ver = 1;
        read_opt(j, "version", ver);
        if (ver < 2) {
            DuskLog.info("Remaster preset v{} ignored so calibrated M2A defaults apply (tap Save JSON to save v2).", ver);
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
        read_opt(j, "skyEnabled", s.skyEnabled);
        read_opt(j, "skyReplaceStrength", s.skyReplaceStrength);
        read_color3(j, "skyZenithDay", s.skyZenithDay);
        read_color3(j, "skyHorizonDay", s.skyHorizonDay);
        read_opt(j, "cloudCoverage", s.cloudCoverage);
        read_opt(j, "cloudSoftness", s.cloudSoftness);
        read_opt(j, "cloudDetail", s.cloudDetail);
        read_opt(j, "cloudSpeed", s.cloudSpeed);
        read_opt(j, "sunGlowStrength", s.sunGlowStrength);
        read_opt(j, "godRayStrength", s.godRayStrength);
        read_opt(j, "mistEnabled", s.mistEnabled);
        read_opt(j, "aerialHazeDensity", s.aerialHazeDensity);
        read_opt(j, "aerialHazeStart", s.aerialHazeStart);
        read_opt(j, "aerialHazeRange", s.aerialHazeRange);
        read_color3(j, "aerialHazeColor", s.aerialHazeColor);
        read_opt(j, "valleyMistDensity", s.valleyMistDensity);
        read_opt(j, "valleyMistHeight", s.valleyMistHeight);
        read_opt(j, "valleyMistStart", s.valleyMistStart);
        read_opt(j, "valleyMistBaseOffset", s.valleyMistBaseOffset);
        read_opt(j, "sunRelightEnabled", s.sunRelightEnabled);
        read_opt(j, "sunDirectBoost", s.sunDirectBoost);
        read_opt(j, "sunShadowCoolness", s.sunShadowCoolness);
        read_opt(j, "contactShadowEnabled", s.contactShadowEnabled);
        read_opt(j, "contactShadowStrength", s.contactShadowStrength);
        read_opt(j, "contactShadowDistance", s.contactShadowDistance);
        read_opt(j, "contactAoEnabled", s.contactAoEnabled);
        read_opt(j, "contactAoStrength", s.contactAoStrength);
        read_opt(j, "contactAoRadius", s.contactAoRadius);
        read_opt(j, "autoBiomesEnabled", s.autoBiomesEnabled);
        read_opt(j, "underwaterCausticsStrength", s.underwaterCausticsStrength);
        read_opt(j, "rainWetnessBoost", s.rainWetnessBoost);
        read_opt(j, "snowCoolShift", s.snowCoolShift);
        read_opt(j, "respectDarkWorld", s.respectDarkWorld);
        read_opt(j, "respectMonoFilter", s.respectMonoFilter);
        read_opt(j, "respectInteriors", s.respectInteriors);
        read_opt(j, "floraEnabled", s.floraEnabled);
        read_opt(j, "floraDensity", s.floraDensity);
        read_opt(j, "floraRange", s.floraRange);
        read_opt(j, "floraHeightScale", s.floraHeightScale);
        read_opt(j, "floraWindStrength", s.floraWindStrength);
        read_opt(j, "floraFlowerDensity", s.floraFlowerDensity);
        read_opt(j, "floraCloverEdge", s.floraCloverEdge);
        read_opt(j, "floraFernBank", s.floraFernBank);
        read_opt(j, "floraSurfaceMask", s.floraSurfaceMask);
        read_color3(j, "floraRootColor", s.floraRootColor);
        read_color3(j, "floraTipColor", s.floraTipColor);
        read_opt(j, "compactUi", s.compactUi);

        DuskLog.info("Remaster preset v2 loaded from {}", path.string());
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

#if defined(__ANDROID__)
namespace {
jclass find_hotfix_class(JNIEnv* env) {
    if (env == nullptr) {
        return nullptr;
    }
    return env->FindClass("dev/twilitrealm/dusk/DuskHotfix");
}

std::string jstring_to_std(JNIEnv* env, jstring js) {
    if (env == nullptr || js == nullptr) {
        return {};
    }
    const char* chars = env->GetStringUTFChars(js, nullptr);
    if (chars == nullptr) {
        return {};
    }
    std::string out(chars);
    env->ReleaseStringUTFChars(js, chars);
    env->DeleteLocalRef(js);
    return out;
}

void clear_jni_exc(JNIEnv* env) {
    if (env != nullptr && env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}
}  // namespace
#endif

HotfixStatus get_hotfix_status() {
    HotfixStatus st;
#if defined(__ANDROID__)
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jclass cls = find_hotfix_class(env);
    if (cls == nullptr) {
        clear_jni_exc(env);
        return st;
    }
    st.supported = true;
    if (jmethodID m = env->GetStaticMethodID(cls, "isEnabled", "()Z")) {
        st.enabled = env->CallStaticBooleanMethod(cls, m) != JNI_FALSE;
    }
    clear_jni_exc(env);
    if (jmethodID m = env->GetStaticMethodID(cls, "isLoadedFromHotfix", "()Z")) {
        st.loadedFromHotfix = env->CallStaticBooleanMethod(cls, m) != JNI_FALSE;
    }
    clear_jni_exc(env);
    if (jmethodID m = env->GetStaticMethodID(cls, "getFolderPath", "()Ljava/lang/String;")) {
        auto* js = static_cast<jstring>(env->CallStaticObjectMethod(cls, m));
        st.folderPath = jstring_to_std(env, js);
    }
    clear_jni_exc(env);
    if (jmethodID m = env->GetStaticMethodID(cls, "getLoadedSource", "()Ljava/lang/String;")) {
        auto* js = static_cast<jstring>(env->CallStaticObjectMethod(cls, m));
        st.loadedSource = jstring_to_std(env, js);
    }
    clear_jni_exc(env);
    if (jmethodID m = env->GetStaticMethodID(cls, "getLastError", "()Ljava/lang/String;")) {
        auto* js = static_cast<jstring>(env->CallStaticObjectMethod(cls, m));
        st.lastError = jstring_to_std(env, js);
    }
    clear_jni_exc(env);
    env->DeleteLocalRef(cls);
#else
    st.supported = false;
    st.loadedSource = "Desktop build";
#endif
    return st;
}

void set_hotfix_enabled(bool enabled) {
#if defined(__ANDROID__)
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jclass cls = find_hotfix_class(env);
    if (cls != nullptr) {
        if (jmethodID m = env->GetStaticMethodID(cls, "setEnabled", "(Z)V")) {
            env->CallStaticVoidMethod(cls, m, enabled ? JNI_TRUE : JNI_FALSE);
        }
        clear_jni_exc(env);
        env->DeleteLocalRef(cls);
    } else {
        clear_jni_exc(env);
    }
#else
    (void)enabled;
#endif
}

void set_hotfix_folder_path(const std::string& path) {
#if defined(__ANDROID__)
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jclass cls = find_hotfix_class(env);
    if (cls != nullptr) {
        if (jmethodID m = env->GetStaticMethodID(cls, "setFolderPath", "(Ljava/lang/String;)V")) {
            jstring js = env->NewStringUTF(path.c_str());
            env->CallStaticVoidMethod(cls, m, js);
            env->DeleteLocalRef(js);
        }
        clear_jni_exc(env);
        env->DeleteLocalRef(cls);
    } else {
        clear_jni_exc(env);
    }
#else
    (void)path;
#endif
}

void revert_hotfix_to_bundled() {
#if defined(__ANDROID__)
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jclass cls = find_hotfix_class(env);
    if (cls != nullptr) {
        if (jmethodID m = env->GetStaticMethodID(cls, "revertToBundled", "()V")) {
            env->CallStaticVoidMethod(cls, m);
        }
        clear_jni_exc(env);
        env->DeleteLocalRef(cls);
    } else {
        clear_jni_exc(env);
    }
#endif
}

void mark_hotfix_boot_healthy() {
#if defined(__ANDROID__)
    static bool s_confirmed = false;
    if (s_confirmed) {
        return;
    }
    JNIEnv* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    jclass cls = find_hotfix_class(env);
    if (cls != nullptr) {
        if (jmethodID m = env->GetStaticMethodID(cls, "markBootHealthy", "()V")) {
            env->CallStaticVoidMethod(cls, m);
            s_confirmed = true;
        }
        clear_jni_exc(env);
        env->DeleteLocalRef(cls);
    } else {
        clear_jni_exc(env);
    }
#endif
}

}  // namespace dusk::remaster
