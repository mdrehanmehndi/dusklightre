#include "dusk/imgui/ImGuiRemasterWindow.hpp"

#include "dusk/imgui/ImGuiEngine.hpp"
#include "dusk/remaster/remaster_pass.hpp"
#include "dusk/remaster/remaster_settings.hpp"

#include <imgui.h>

#include <cstdio>
#include <cstring>
#include <string>

namespace dusk {
namespace {

std::string s_statusMessage;
float s_statusTimer = 0.0f;

void set_status(const char* msg) {
    s_statusMessage = msg;
    s_statusTimer = 3.0f;
}

}  // namespace

void DrawRemasterTuningWindow() {
    // Touch-friendly check: also render a tiny corner button on Android when panel is closed
    // so the user can reopen Remaster Tuning at any time without a hardware keyboard.
    bool& open = remaster::show_tuning_window();
    if (!open) {
        if constexpr (IsMobile) {
            ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowBgAlpha(0.45f);
            constexpr ImGuiWindowFlags kBtnFlags =
                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                ImGuiWindowFlags_NoSavedSettings;
            if (ImGui::Begin("##RemasterToggle", nullptr, kBtnFlags)) {
                if (ImGui::Button("Remaster")) {
                    open = true;
                }
            }
            ImGui::End();
        }
        return;
    }

    auto& s = remaster::settings();
    const auto& diag = remaster::diagnostics();

    if (s_statusTimer > 0.0f) {
        s_statusTimer -= ImGui::GetIO().DeltaTime;
        if (s_statusTimer <= 0.0f) {
            s_statusMessage.clear();
        }
    }

    const ImVec2 remasterVp = ImGui::GetMainViewport()->WorkSize;
    ImGui::SetNextWindowPos(ImVec2(remasterVp.x * 0.04f, remasterVp.y * 0.06f), ImGuiCond_Appearing);
    ImGui::SetNextWindowSize(ImVec2(remasterVp.x * 0.65f, remasterVp.y * 0.82f), ImGuiCond_Appearing);
    ImGui::SetNextWindowSizeConstraints(ImVec2(remasterVp.x * 0.45f, remasterVp.y * 0.50f), ImVec2(remasterVp.x * 0.96f, remasterVp.y * 0.94f));
    ImGui::SetNextWindowBgAlpha(0.88f);
    if (!ImGui::Begin("Remaster Tuning (M1)", &open)) {
        ImGui::End();
        return;
    }

    if (ImGui::Button("Close Panel")) {
        open = false;
        ImGui::End();
        return;
    }
    ImGui::SameLine();
    if (ImGui::Button("Save JSON")) {
        set_status(remaster::save_preset() ? "Saved remaster_preset.json" : "Save failed!");
    }
    ImGui::SameLine();
    if (ImGui::Button("Load JSON")) {
        set_status(remaster::load_preset() ? "Loaded remaster_preset.json" : "Preset not found");
    }
    ImGui::SameLine();
    if (ImGui::Button("Defaults")) {
        remaster::reset_defaults();
        set_status("Reset to Stylized Realism defaults");
    }
    ImGui::SameLine();
    if (ImGui::Button("Reload Shaders")) {
        remaster::request_shader_reload();
        set_status("Reloaded WGSL overrides (or built-in fallback)");
    }

    if (!s_statusMessage.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.65f, 0.92f, 0.55f, 1.0f), "%s", s_statusMessage.c_str());
        ImGui::PopTextWrapPos();
    }

    ImGui::Checkbox("Enable Stylized Realism (Master)", &s.enabled);
    ImGui::Text("Time: %02d:%02d | Ext: %s | Dark: %s | Mono: %s | Nrm: %s | Lights: %d",
        static_cast<int>(diag.daytimeHour) % 24,
        static_cast<int>((diag.daytimeHour - static_cast<int>(diag.daytimeHour)) * 60.0f) % 60,
        diag.isExterior ? "Y" : "N",
        diag.isDarkWorld ? "Y" : "N",
        diag.isMono ? "Y" : "N",
        diag.hasNormals ? "Y" : "N",
        diag.activePointLights);
    ImGui::Text("Effect W: %.2f | Col0 W: %.2f | Pass: %s",
        diag.effectWeight, diag.col0ActiveWeight, diag.passExecuted ? "OK" : "Bypass");

    ImGui::Separator();

    if (ImGui::CollapsingHeader("Bloom (Vanilla Kill + Filmic)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Suppress Vanilla Muddy Bloom", &s.suppressVanillaBloom);
        ImGui::SliderFloat("Vanilla Bloom Scale", &s.vanillaBloomScale, 0.0f, 1.0f, "%.2f");
        ImGui::Checkbox("Enable Filmic Bloom", &s.filmicBloomEnabled);
        ImGui::SliderFloat("Threshold", &s.bloomThreshold, 0.25f, 2.5f, "%.2f");
        ImGui::SliderFloat("Soft Knee", &s.bloomKnee, 0.05f, 1.0f, "%.2f");
        ImGui::SliderFloat("Intensity", &s.bloomIntensity, 0.0f, 1.5f, "%.2f");
        ImGui::SliderFloat("Blur Radius", &s.bloomRadius, 0.5f, 6.0f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Col0 De-Mud & Hemisphere Bounce", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Col0 De-Mud Strength", &s.col0DemudStrength, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Col0 Shadow Lift", &s.col0Lift, 0.0f, 0.35f, "%.3f");
        ImGui::SliderFloat("Col0 Olive Desat", &s.col0DesatOlive, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Col0 Warm Bias", &s.col0WarmBias, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Interior De-Mud Scale", &s.interiorDemudScale, 0.0f, 1.0f, "%.2f");
        ImGui::ColorEdit3("Sky Bounce Tint", s.hemiSkyColor.data());
        ImGui::SliderFloat("Sky Bounce Strength", &s.hemiSkyStrength, 0.0f, 0.6f, "%.2f");
        ImGui::ColorEdit3("Ground Bounce Tint", s.hemiGroundColor.data());
        ImGui::SliderFloat("Ground Bounce Strength", &s.hemiGroundStrength, 0.0f, 0.6f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Local Dynamic Point Lights")) {
        ImGui::Checkbox("Enable Point-Light Glow", &s.pointLightsEnabled);
        ImGui::SliderFloat("Light Intensity", &s.pointLightIntensity, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Radius Scale", &s.pointLightRadiusScale, 0.5f, 3.0f, "%.2f");
        ImGui::SliderFloat("Specular Strength", &s.pointLightSpecStrength, 0.0f, 1.5f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Split-Tone Grading & Minimal AgX", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Exposure", &s.exposure, 0.5f, 2.0f, "%.2f");
        ImGui::ColorEdit3("Highlight Tint (#FFE6B8)", s.highlightTint.data());
        ImGui::ColorEdit3("Shadow Tint (#263854)", s.shadowTint.data());
        ImGui::SliderFloat("Split-Tone Strength", &s.splitToneStrength, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("Shadow Lift (Rich Blacks)", &s.shadowLift, 0.0f, 0.15f, "%.3f");
        ImGui::SliderFloat("Contrast", &s.contrast, 0.7f, 1.4f, "%.2f");
        ImGui::SliderFloat("Saturation", &s.saturation, 0.5f, 1.6f, "%.2f");
        ImGui::Checkbox("Minimal AgX Tone Map", &s.agxEnabled);
        ImGui::SliderFloat("AgX Punch", &s.agxPunch, 0.7f, 1.5f, "%.2f");
        ImGui::SliderFloat("AgX Look Saturation", &s.agxLookSat, 0.7f, 1.5f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Special-State Guards")) {
        ImGui::Checkbox("Bypass in Dark/Twilight State", &s.respectDarkWorld);
        ImGui::Checkbox("Bypass in Wolf Senses Mono", &s.respectMonoFilter);
        ImGui::Checkbox("Attenuate in Interiors/Dungeons", &s.respectInteriors);
    }

    if (ImGui::CollapsingHeader("Hotfix & Shader Reload", ImGuiTreeNodeFlags_DefaultOpen)) {
        static bool s_hfInit = false;
        static bool s_hfEnabled = true;
        static char s_hfFolder[256] = "/storage/emulated/0/Download/DuskHotfix";
        const auto hf = remaster::get_hotfix_status();
        if (!s_hfInit && hf.supported) {
            s_hfEnabled = hf.enabled;
            if (!hf.folderPath.empty()) {
                std::strncpy(s_hfFolder, hf.folderPath.c_str(), sizeof(s_hfFolder) - 1);
                s_hfFolder[sizeof(s_hfFolder) - 1] = '\0';
            }
            s_hfInit = true;
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::Text("Loaded: %s", hf.loadedSource.c_str());
        if (!hf.lastError.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.35f, 1.0f), "Status: %s", hf.lastError.c_str());
        }
        if (hf.supported) {
            if (ImGui::Checkbox("Enable DuskHotfix (.so auto-load)", &s_hfEnabled)) {
                remaster::set_hotfix_enabled(s_hfEnabled);
                set_status(s_hfEnabled ? "Hotfix enabled (restart app)" : "Hotfix disabled (restart app)");
            }
            ImGui::InputText("Hotfix Folder", s_hfFolder, sizeof(s_hfFolder));
            if (ImGui::Button("Apply Folder")) {
                remaster::set_hotfix_folder_path(s_hfFolder);
                set_status("Updated hotfix folder (restart app)");
            }
            ImGui::SameLine();
            if (ImGui::Button("Revert to Bundled APK")) {
                remaster::revert_hotfix_to_bundled();
                s_hfEnabled = false;
                set_status("Reverted to Bundled APK (restart app)");
            }
        }
        ImGui::Separator();
        ImGui::Text("WGSL Shaders — Bloom: %s | Composite: %s | Reloads: %d",
            diag.bloomShaderFromFile ? "File" : "Built-in",
            diag.compositeShaderFromFile ? "File" : "Built-in",
            diag.shaderReloadCount);
        ImGui::TextDisabled("Override dir: /storage/emulated/0/Download/Dusk/remaster_shaders/");
        ImGui::PopTextWrapPos();
    }

    ImGui::End();
}

}  // namespace dusk
