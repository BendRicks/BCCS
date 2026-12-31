// SPDX-License-Identifier: GPL-2.0-or-later
// The finished picture to the screen without Vulkan or OpenGL: the game's buffer is taken over by its dma-buf, brought to the
// window's size by compute programs of our own (AMD's FSR 1 or a plain stretch) on the GPU's compute ring, and handed to the X
// server as a buffer (DRI3 + Present). A device file, address space and context of its own: independent of the layer that draws.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { BCPS_SCREEN_RGBA8, BCPS_SCREEN_BGRA8, BCPS_SCREEN_BGR10A2, BCPS_SCREEN_RGBA16F, BCPS_SCREEN_RGB10A2 }; // first in memory, lowest bits
enum { BCPS_SCREEN_SRGB, BCPS_SCREEN_SCENE, BCPS_SCREEN_PQ }; // what the numbers mean: as the screen wants them, linear light, BT.2020 with PQ
typedef struct { // the scene behind a picture, for an upscaler that puts it together from many frames (../helix)
	uint64_t uid, offset;     // its depth: 32-bit floats in rows of PITCH texels, in a buffer of bcps_screen_import
	uint32_t pitch, rows, w, h; // W x H of them are the scene, in the middle of the picture
	float    jitter[2];       // pixels it was moved by
	float    depth_scale[2];  // depth of clip space = depth * [0] + [1]
	float    reproj[16];      // rows: clip space of this frame -> of the last one
	float    near_z, far_z, fov_y;
	bool     inverted, cut;   // near is 1; nothing of the last frame is to be used
} BcpsScreenScene;
typedef struct {
	uint64_t    uid;              // of the buffer (bcps_screen_import); for BYTES: changes with what is in them
	const void* bytes;            // or a picture in the processor's memory, RGBA8, rows without gaps
	uint32_t    w, h;             // the picture, in the corner of
	uint32_t    image_w, image_h; // the whole image
	uint32_t    sw_mode, format, colour;
	float       gamma; // the game's or the user's brightness; 0 or 1: none
	uint32_t    token; // which picture, for messages
	const BcpsScreenScene* scene; // or NULL
} BcpsScreenPic;
typedef struct { // windows over it: RGBA8, colours times alpha; X, Y, W, H the part that is not empty
	const uint32_t* px;
	uint32_t        pitch, x, y, w, h;
	uint64_t        uid; // the same as the last time: nothing has changed. 0: always looked at
} BcpsScreenOver;
typedef struct {
	uint64_t shown, dropped, copied; // copied: the X server could not take the buffer itself
	double   gpu_ms, wait_ms;        // mean of the last ten seconds
	uint32_t w, h, sw_mode;
	bool     upscaled, helix;
	uint64_t made;                   // pictures between the game's
	bool     makes;                  // the last picture came with what it takes to make them, and all is ready for it
} BcpsScreenStat;

// DISPLAY NULL: $DISPLAY. 0, or -1 and ERR.
int  bcps_screen_open(const char* display, uint32_t window, char* err, size_t errlen);
void bcps_screen_close(void);
// FSR 1 where the picture is smaller than the window; SOFT: stops below the sharpest, 0 much, 2 little, below 0 no sharpening.
// Until then what BCPS_UPSCALE and BCPS_UPSCALE_SHARP say.
void bcps_screen_upscale(bool on, float soft);
// f is called whenever work has gone to the GPU, before it is waited for: the kernel makes that work wait for what else is queued with the
// same buffers, and who keeps such work open has to end it then. From the thread that shows.
void bcps_screen_on_sent(void (*f)(void));
// HelixSR (../helix) instead of FSR 1 for pictures that come with their scene; DLL NULL: no more. SERVER, LIB: bcps_aco_server and
// libps4aco.so. ROWS: height of its own picture, 0: the window's. It starts in the background: FSR 1 until then, or if it does not.
void bcps_screen_helix(const char* dll, const char* server, const char* lib, uint32_t rows);
void bcps_screen_helix_rows(uint32_t now); // its picture's height from the next frame on, at most ROWS (0): costs nothing to change
// Frame generation (../helix/fg.h; DLL NULL: none): a picture made between two of the game's, where the game left out a beat of the screen
// and both come with their scene. A beat more of delay. Starts in the background, like HelixSR.
void bcps_screen_frames(const char* dll, const char* server, const char* lib);
bool bcps_screen_has(uint64_t uid);
int  bcps_screen_import(uint64_t uid, int dmabuf); // takes DMABUF over, also after an error
// The same for a picture that lies in several buffers one after the other: N <= 8 pieces, page by page. Their dma-bufs stay the caller's.
typedef struct { int dmabuf; uint64_t offset, bytes; } BcpsScreenPiece;
int  bcps_screen_import_pieces(uint64_t uid, const BcpsScreenPiece* piece, int n);
void bcps_screen_forget(uint64_t uid); // the picture's memory means something else from now on
// The picture to the window, W x H now; PIC NULL: black. Its buffer must be complete. GRAB: W x H RGBA8 bytes of what is shown, or
// NULL. Returns when the GPU has finished: 1 shown, 0 left out (the X server still has all buffers), -1 an error.
int  bcps_screen_show(const BcpsScreenPic* pic, uint32_t w, uint32_t h, const BcpsScreenOver* over, uint8_t* grab);
// The last picture once more, with other windows: the game may be writing over its own by now.
int  bcps_screen_again(uint32_t w, uint32_t h, const BcpsScreenOver* over, uint8_t* grab);
// The picture alone, PIC->w x PIC->h RGBA8.
int  bcps_screen_read(const BcpsScreenPic* pic, uint8_t* out);
// A BC7 picture, BLOCKS as in a DDS file, brought to OUT_W x OUT_H: straight RGBA8.
int  bcps_screen_bc7(const void* blocks, uint32_t w, uint32_t h, uint32_t out_w, uint32_t out_h, uint8_t* out);
void bcps_screen_stat(BcpsScreenStat* st);
// By how many ms the next tick of the console's screen is to come later (below 0: earlier), so that its pictures reach the X server with time
// to spare before the real screen's beat. From the thread that shows, once a tick.
double bcps_screen_shift(void);
#ifdef __cplusplus
}
#endif
