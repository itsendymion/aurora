#ifndef AURORA_IMGUI_H
#define AURORA_IMGUI_H

#include <imgui.h>

#ifdef __cplusplus
#include <cstdint>

extern "C" {
#else
#include "stdint.h"
#endif

ImTextureID aurora_imgui_add_texture(uint32_t width, uint32_t height, const void* rgba8);
// Replaces a texture's pixels, of the size it was added with. False when there is no such texture.
bool aurora_imgui_update_texture(ImTextureID texture, const void* rgba8);

#ifdef __cplusplus
}
#endif

#endif
