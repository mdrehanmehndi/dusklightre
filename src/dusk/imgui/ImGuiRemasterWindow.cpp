#include "dusk/imgui/ImGuiRemasterWindow.hpp"

#include "dusk/imgui/ImGuiEngine.hpp"
#include "dusk/remaster/remaster_pass.hpp"
#include "dusk/remaster/remaster_flora.hpp"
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

const char* biome_name(int id) {
    switch (id) {
    case 0: return "Daylight";
    case 1: return "Sunset/Dawn";
    case 2: return "Night";
    case 3: return "Rain";
    case 4: return "Snow";
    case 5: return "Underwater";
    case 6: return "Interior";
    default: return "Unknown";
    }
}

}  // namespace

void DrawRemasterTuningWindow() {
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

    const ImVec2 vp = ImGui::GetMainViewport()->WorkSize;
    ImGui::SetNextWindowPos(ImVec2(vp.x * 0.04f, vp.y * 0.05f), ImGuiCond_Appearing);
    const float targetW = s.compactUi ? (vp.x * 0.36f) : (vp.x * 0.62f);
    ImGui::SetNextWindowSize(ImVec2(targetW, vp.y * 0.84f), s.compactUi ? ImGuiCond_Always : ImGuiCond_Appearing);
    ImGui::SetNextWindowSizeConstraints(ImVec2(vp.x * 0.32f, vp.y * 0.45f), ImVec2(vp.x * 0.96f, vp.y * 0.94f));
    ImGui::SetNextWindowBgAlpha(s.compactUi ? 0.78f : 0.88f);
    if (!ImGui::Begin("Remaster Tuning (M4 Shadows + Flora)", &open)) {
        ImGui::End();
        return;
    }

    if (ImGui::Button("Close")) {
        open = false;
        ImGui::End();
        return;
    }
    ImGui::SameLine();
    if (ImGui::Button("Save JSON")) {
        set_status(remaster::save_preset() ? "Saved v2 remaster_preset.json" : "Save failed!");
    }
    ImGui::SameLine();
    if (ImGui::Button("Load JSON")) {
        set_status(remaster::load_preset() ? "Loaded v2 remaster_preset.json" : "No v2 preset found");
    }
    ImGui::SameLine();
    if (ImGui::Button("Defaults")) {
        remaster::reset_defaults();
        set_status("Reset to M2A Stylized Realism defaults");
    }
    ImGui::SameLine();
    if (ImGui::Button("Reload WGSL")) {
        remaster::request_shader_reload();
        set_status("Reloaded WGSL overrides (or built-in fallback)");
    }

    if (!s_statusMessage.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.65f, 0.92f, 0.55f, 1.0f), "%s", s_statusMessage.c_str());
        ImGui::PopTextWrapPos();
    }

    ImGui::Checkbox("Enable Stylized Realism (Master)", &s.enabled);
    ImGui::SameLine();
    ImGui::Checkbox("Compact UI", &s.compactUi);
    ImGui::Text("Biome: %s | %02d:%02d | SunY: %.2f | Ext:%s Nrm:%s | Lights:%d | Pass:%s",
        biome_name(diag.biomeId),
        static_cast<int>(diag.daytimeHour) % 24,
        static_cast<int>((diag.daytimeHour - static_cast<int>(diag.daytimeHour)) * 60.0f) % 60,
        diag.sunElevation,
        diag.isExterior ? "Y" : "N",
        diag.hasNormals ? "Y" : "N",
        diag.activePointLights,
        diag.passExecuted ? "OK" : "Bypass");

    ImGui::Separator();

    if (ImGui::BeginTabBar("RemasterTabs")) {
        if (ImGui::BeginTabItem("Grass & Flora")) {
            ImGui::Checkbox("Enable 4-Zone 3D Ecosystem Flora", &s.floraEnabled);
            ImGui::Text("Visible: %d | Chunks: %d | Custom OBJ: %d/5",
                diag.floraVisibleCount, diag.floraCachedChunks, diag.floraCustomObjCount);
            ImGui::Text("Under Link -> Att0:%d | Gnd:%d | Sound:%d",
                diag.floraUnderLinkAtt0, diag.floraUnderLinkGnd, diag.floraUnderLinkSound);
            ImGui::Separator();
            ImGui::SliderFloat("Density", &s.floraDensity, 0.25f, 2.0f, "%.2f");
            ImGui::SliderFloat("Draw Range", &s.floraRange, 800.0f, 4500.0f, "%.0f");
            ImGui::SliderFloat("Height Scale", &s.floraHeightScale, 0.40f, 2.0f, "%.2f");
            ImGui::SliderFloat("Wind Strength", &s.floraWindStrength, 0.0f, 2.5f, "%.2f");
            ImGui::Separator();
            ImGui::SliderFloat("Wildflower Clusters", &s.floraFlowerDensity, 0.0f, 1.5f, "%.2f");
            ImGui::SliderFloat("Road-Edge Clover", &s.floraCloverEdge, 0.0f, 1.5f, "%.2f");
            ImGui::SliderFloat("Bank/Rock Ferns", &s.floraFernBank, 0.0f, 1.5f, "%.2f");
            ImGui::ColorEdit3("Lush Root Color", s.floraRootColor.data());
            ImGui::ColorEdit3("Sunlit Tip Color", s.floraTipColor.data());
            ImGui::Separator();
            ImGui::Text("Spawn Surfaces (PolyAtt0):");
            auto att_box = [&](const char* lbl, uint32_t bit) {
                bool on = (s.floraSurfaceMask & (1u << bit)) != 0u;
                if (ImGui::Checkbox(lbl, &on)) {
                    if (on) s.floraSurfaceMask |= (1u << bit);
                    else s.floraSurfaceMask &= ~(1u << bit);
                    remaster::invalidate_flora_chunks();
                }
            };
            att_box("Grass(3)", 3u); ImGui::SameLine();
            att_box("Moss(13)", 13u); ImGui::SameLine();
            att_box("Dirt/Soil(0)", 0u);
            att_box("Stone(1)", 1u); ImGui::SameLine();
            att_box("Sand(2)", 2u); ImGui::SameLine();
            att_box("Snow(5)", 5u);
            if (ImGui::Button("Reload Flora OBJ")) {
                remaster::request_flora_mesh_reload();
                set_status("Reloaded /Download/Dusk/remaster_models/*.obj");
            }
            ImGui::SameLine();
            if (ImGui::Button("Rebuild Chunks")) {
                remaster::invalidate_flora_chunks();
                set_status("Rebuilding nearby flora chunks...");
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Sky & Clouds")) {
            ImGui::Checkbox("Enable Procedural Sky & Painterly Clouds", &s.skyEnabled);
            ImGui::SliderFloat("Sky Replace Strength", &s.skyReplaceStrength, 0.0f, 1.0f, "%.2f");
            ImGui::ColorEdit3("Day Zenith Sky", s.skyZenithDay.data());
            ImGui::ColorEdit3("Day Horizon Sky", s.skyHorizonDay.data());
            ImGui::Separator();
            ImGui::SliderFloat("Cloud Coverage", &s.cloudCoverage, 0.0f, 0.90f, "%.2f");
            ImGui::SliderFloat("Cloud Softness", &s.cloudSoftness, 0.10f, 1.0f, "%.2f");
            ImGui::SliderFloat("Cloud Detail", &s.cloudDetail, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Cloud Drift Speed", &s.cloudSpeed, 0.0f, 1.5f, "%.2f");
            ImGui::Separator();
            ImGui::SliderFloat("Sun Glow & Halo", &s.sunGlowStrength, 0.0f, 1.5f, "%.2f");
            ImGui::SliderFloat("Sun Shafts (God-Rays)", &s.godRayStrength, 0.0f, 1.0f, "%.2f");
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Mist & Shadows")) {
            ImGui::Checkbox("Enable Valley Mist & Cliff Aerial Haze", &s.mistEnabled);
            ImGui::ColorEdit3("Aerial Cliff Haze Color", s.aerialHazeColor.data());
            ImGui::SliderFloat("Aerial Haze Density", &s.aerialHazeDensity, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Aerial Haze Start", &s.aerialHazeStart, 200.0f, 6000.0f, "%.0f");
            ImGui::SliderFloat("Aerial Haze Range", &s.aerialHazeRange, 2000.0f, 30000.0f, "%.0f");
            ImGui::Separator();
            ImGui::SliderFloat("Valley Mist Density", &s.valleyMistDensity, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Valley Mist Height", &s.valleyMistHeight, 80.0f, 1800.0f, "%.0f");
            ImGui::SliderFloat("Valley Mist Start Dist", &s.valleyMistStart, 100.0f, 4000.0f, "%.0f");
            ImGui::SliderFloat("Valley Floor Offset Y", &s.valleyMistBaseOffset, -800.0f, 400.0f, "%.0f");
            ImGui::Separator();
                            ImGui::Checkbox("World 2048px Sun/Moon Shadow Map", &s.worldShadowsEnabled);
                ImGui::SliderFloat("World Shadow Depth", &s.worldShadowStrength, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("3D Volumetric Shafts", &s.volumetricFogStrength, 0.0f, 1.2f, "%.2f");
                ImGui::Checkbox("Live Time/Weather Preview Override", &s.previewOverrideEnabled);
                if (s.previewOverrideEnabled) {
                    ImGui::SliderFloat("Preview Hour", &s.previewHour, 0.0f, 24.0f, "%.2f h");
                    ImGui::SliderFloat("Preview Rain", &s.previewRain, 0.0f, 1.0f, "%.2f");
                    ImGui::SliderFloat("Preview Snow", &s.previewSnow, 0.0f, 1.0f, "%.2f");
                }
                ImGui::Separator();
ImGui::Checkbox("Directional Sun/Shadow Sculpting", &s.sunRelightEnabled);
            ImGui::SliderFloat("Warm Sun Boost", &s.sunDirectBoost, 0.0f, 0.8f, "%.2f");
            ImGui::SliderFloat("Cool Shadow Fill", &s.sunShadowCoolness, 0.0f, 0.8f, "%.2f");
            ImGui::Checkbox("Screen-Space Contact Shadows (SSCS)", &s.contactShadowEnabled);
            ImGui::SliderFloat("Contact Shadow Strength", &s.contactShadowStrength, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Contact Shadow Distance", &s.contactShadowDistance, 25.0f, 320.0f, "%.0f");
            ImGui::Checkbox("Fast Contact AO (M2A)", &s.contactAoEnabled);
            ImGui::SliderFloat("Contact AO Strength", &s.contactAoStrength, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Contact AO Radius", &s.contactAoRadius, 8.0f, 64.0f, "%.0f");
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Grading & Bloom")) {
            if (ImGui::CollapsingHeader("Split-Tone & Minimal AgX", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::SliderFloat("Exposure", &s.exposure, 0.5f, 1.8f, "%.2f");
                ImGui::ColorEdit3("Highlight Tint", s.highlightTint.data());
                ImGui::ColorEdit3("Shadow Tint", s.shadowTint.data());
                ImGui::SliderFloat("Split-Tone Strength", &s.splitToneStrength, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Shadow Lift", &s.shadowLift, 0.0f, 0.10f, "%.3f");
                ImGui::SliderFloat("Contrast", &s.contrast, 0.7f, 1.4f, "%.2f");
                ImGui::SliderFloat("Saturation", &s.saturation, 0.5f, 1.6f, "%.2f");
                ImGui::Checkbox("Minimal AgX Tone Map", &s.agxEnabled);
                ImGui::SliderFloat("AgX Punch", &s.agxPunch, 0.7f, 1.5f, "%.2f");
                ImGui::SliderFloat("AgX Look Sat", &s.agxLookSat, 0.7f, 1.5f, "%.2f");
            }
            if (ImGui::CollapsingHeader("Col0 De-Mud & Bounce")) {
                ImGui::SliderFloat("Col0 De-Mud Strength", &s.col0DemudStrength, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Col0 Shadow Lift", &s.col0Lift, 0.0f, 0.25f, "%.3f");
                ImGui::SliderFloat("Col0 Olive Desat", &s.col0DesatOlive, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Col0 Warm Bias", &s.col0WarmBias, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Interior De-Mud Scale", &s.interiorDemudScale, 0.0f, 1.0f, "%.2f");
                ImGui::ColorEdit3("Sky Bounce Tint", s.hemiSkyColor.data());
                ImGui::SliderFloat("Sky Bounce Strength", &s.hemiSkyStrength, 0.0f, 0.4f, "%.2f");
                ImGui::ColorEdit3("Ground Bounce Tint", s.hemiGroundColor.data());
                ImGui::SliderFloat("Ground Bounce Strength", &s.hemiGroundStrength, 0.0f, 0.4f, "%.2f");
            }
            if (ImGui::CollapsingHeader("Bloom & Local Point Lights")) {
                ImGui::Checkbox("Suppress Vanilla Muddy Bloom", &s.suppressVanillaBloom);
                ImGui::SliderFloat("Vanilla Bloom Scale", &s.vanillaBloomScale, 0.0f, 1.0f, "%.2f");
                ImGui::Checkbox("Enable Filmic Bloom", &s.filmicBloomEnabled);
                ImGui::SliderFloat("Bloom Threshold", &s.bloomThreshold, 0.25f, 2.5f, "%.2f");
                ImGui::SliderFloat("Bloom Intensity", &s.bloomIntensity, 0.0f, 1.5f, "%.2f");
                ImGui::SliderFloat("Bloom Radius", &s.bloomRadius, 0.5f, 6.0f, "%.2f");
                ImGui::Separator();
                ImGui::Checkbox("Local Point-Light Glow", &s.pointLightsEnabled);
                ImGui::SliderFloat("Point-Light Intensity", &s.pointLightIntensity, 0.0f, 4.0f, "%.2f");
                ImGui::SliderFloat("Point-Light Radius Scale", &s.pointLightRadiusScale, 0.5f, 3.0f, "%.2f");
            }
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Biomes & Hotfix")) {
            ImGui::Checkbox("5-Biome Auto Adaptation", &s.autoBiomesEnabled);
            ImGui::SliderFloat("Underwater Caustics", &s.underwaterCausticsStrength, 0.0f, 1.2f, "%.2f");
            ImGui::SliderFloat("Rain Wetness Sheen", &s.rainWetnessBoost, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("Snow Ice-Blue Shift", &s.snowCoolShift, 0.0f, 1.0f, "%.2f");
            ImGui::Separator();
            ImGui::Checkbox("Bypass in Dark/Twilight State", &s.respectDarkWorld);
            ImGui::Checkbox("Bypass in Wolf Senses Mono", &s.respectMonoFilter);
            ImGui::Checkbox("Attenuate in Interiors/Dungeons", &s.respectInteriors);
            ImGui::Separator();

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
            ImGui::Text("WGSL — Bloom: %s | Composite: %s | Reloads: %d",
                diag.bloomShaderFromFile ? "File" : "Built-in",
                diag.compositeShaderFromFile ? "File" : "Built-in",
                diag.shaderReloadCount);
            ImGui::TextDisabled("Override dir: /storage/emulated/0/Download/Dusk/remaster_shaders/");
            ImGui::PopTextWrapPos();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::End();
}

}  // namespace dusk
