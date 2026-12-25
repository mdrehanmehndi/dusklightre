#pragma once

struct view_class;
struct view_port_class;

namespace dusk::remaster {

// Called at GFX_STAGE_SCENE_BEGIN (after skybox draw, before terrain/opaque world).
void begin_scene(const view_class* gameView, const view_port_class* gameViewport);

// Called at GFX_STAGE_FRAME_BEFORE_HUD (strictly before 2D HUD/minimap/menus).
// Disables Aurora's runtime 3D lighting uniforms and runs the pre-HUD post-process pass.
void run_pre_hud_pass();

// Returns true when vanilla EFB bloom should be bypassed for the current frame.
bool should_suppress_vanilla_bloom();
bool should_suppress_vanilla_sky();
void rebalance_kankyo_ambient(void* actorAmbS10, void* bgAmbS10Array4);

// Returns the multiplier to apply to vanilla EFB bloom when not fully suppressed.
float vanilla_bloom_scale();

// Reloads optional external .wgsl overrides from <data>/remaster_shaders/ on the next frame.
void request_shader_reload();

// Releases owned GPU objects (called on shutdown if needed).
void shutdown();

}  // namespace dusk::remaster
