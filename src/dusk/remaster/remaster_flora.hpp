#pragma once

#include <cstdint>

namespace dusk::remaster {

struct FloraFrameContext {
    float viewProjCol[16] = {};
    float camPosW[3] = {0.f, 0.f, 0.f};
    float sunDirW[3] = {0.3f, 0.8f, -0.5f};
    float elapsedSec = 0.0f;
    float sunElev = 0.6f;
    float exteriorFactor = 1.0f;
    float rainFactor = 0.0f;
    float snowFactor = 0.0f;
    float underwaterFactor = 0.0f;
    float effectWeight = 1.0f;
    bool usesReversedZ = true;
};

// Populated by remaster_pass.cpp using the exact Aurora projection & camera state.
bool get_flora_frame_context(FloraFrameContext& out);

// Draws hardware depth-tested 4-zone 3D ecosystem flora right after opaque geometry.
void run_flora_pass();

// Triggers reload of optional /Download/Dusk/remaster_models/*.obj overrides.
void request_flora_mesh_reload();

// Clears cached spatial terrain chunks (called when surface mask or density changes).
void invalidate_flora_chunks();

// Releases owned WebGPU buffers/pipelines and unregisters draw callback.
void shutdown_flora();

}  // namespace dusk::remaster
