// Prototype stub: replaces shadPS4's emulator settings for the standalone recompiler.
#pragma once
struct ProtoEmulatorSettings {
    // The fetch shader becomes ordinary buffer loads in the VS (shadPS4's debug path): no Vulkan vertex
    // input state, the same descriptor table as everything else.
    bool IsInlineFetchShader() const { return true; }
    bool IsDumpShaders() const { return false; }
    bool IsDirectMemoryAccessEnabled() const { return false; }
    bool IsPatchShaders() const { return false; }
    bool IsShaderCollect() const { return false; }
};
inline ProtoEmulatorSettings EmulatorSettings;
