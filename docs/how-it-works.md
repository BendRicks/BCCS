# How it works

The PS4 and the BC-250 both have an AMD GPU, but they are two generations apart: GCN 2 (gfx7) in the console, RDNA (gfx1013) here. Shaders have a different encoding, registers have moved and textures are laid out differently in memory. BCPS translates each of these once and then submits native work.

```
GCN shader ----> shadPS4's recompiler ----> SPIR-V ----> Mesa's ACO ----> gfx1013 code
GPU registers ----> translated by Mesa's register database ----> gfx10 command buffer
textures ----> retiled with addrlib, or used in place where the layouts agree
                                      |
                                      v
                    amdgpu kernel driver (no Vulkan, no OpenGL)
```

## A frame

1. The game writes its PS4 command buffer. shadPS4's front end reads it and tells the layer about every draw, dispatch, copy and label.
2. For a draw the layer looks up the translated shaders, works out which memory they read and builds the descriptors. Anything unchanged since an earlier frame comes from a cache.
3. It writes a gfx10 command buffer and submits it through raw amdgpu ioctls. The game's memory is mapped into the GPU at the addresses the game itself uses, so most buffers are never copied.
4. When the GPU is done, its fence wakes the game, and the picture goes to gamescope through DRI3 and Present, upscaled on the way if you asked for it.

A new shader takes a few to a few dozen milliseconds to translate. The result is kept on disk.

## Upscaling a game that never heard of it

FSR 4 needs more than a picture: depth, motion vectors and a camera that jitters by a fraction of a pixel each frame. PS4 games provide none of this. The layer watches the frame to find the main scene and its depth buffer, recognizes the camera matrix among the shader constants, jitters it, and computes the motion from depth, camera and a search in the picture.

HelixSR is a Windows DLL that speaks Vulkan. BCCS loads it without Wine and without a Vulkan driver: a small loader maps the DLL, and the Vulkan functions it calls are implemented on top of our own memory manager, compiler and command buffers. The DLL is not changed.

Frame generation works the same way with AMD's FSR 3.1 library. Interpolation tears up letters that stand still while the camera turns, so two extra passes find them and put them back.

## PS5 games

The BC-250 has the PS5's own GPU generation, so KytyPS5-Native runs a game's shaders and most of its command buffers as they are. Our patches add queue and synchronization fixes, a frame rate limit and a touch pad driven by the mouse, and replace the Vulkan presenter with the same output path the PS4 games use. They are in [BCCS/kyty](../BCCS/kyty).

## Source tree

| Folder | Contents |
|---|---|
| [`BCCS`](../BCCS) | the Decky plugin, KytyPS5-Native patches, the Mesa driver, tests |
| [`proto/shadow`](../proto/shadow) | the running renderer: caches, memory, submission |
| [`proto/shc`](../proto/shc) | GCN to SPIR-V, on shadPS4's recompiler |
| [`proto/aco`](../proto/aco), [`proto/mesa`](../proto/mesa) | SPIR-V to gfx1013, on Mesa's ACO |
| [`proto/native`](../proto/native), [`proto/run`](../proto/run) | PS4 GPU state to gfx10 commands and descriptors |
| [`proto/screen`](../proto/screen) | output to the screen, FSR 1 |
| [`proto/motion`](../proto/motion) | the gamepad's motion sensor, read next to Steam Input |
| [`proto/helix`](../proto/helix) | the HelixSR loader, frame generation |
| [`proto/capture`](../proto/capture) | changes to shadPS4 |
