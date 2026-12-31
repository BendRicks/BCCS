// SPDX-License-Identifier: GPL-2.0-or-later
// What the screen (bcps_screen.c) and the upscaler (../helix) share: a device file, an address space and a compute context of
// their own, apart from the layer that draws; memory; one list of commands at a time, run and waited for.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define KIB 1024ull
#define GPU_TILED 27 // 64 KB blocks, R_X: what the GPU writes and the display reads best
enum { GPU_GTT, GPU_GTT_WC, GPU_VRAM, GPU_LIST }; // the processor's memory, cached by it or not; the 512 MB of the display; not cached by the GPU either
typedef struct Bo { uint32_t handle; uint64_t va, size; uint8_t* cpu; const struct Bo* next; } Bo; // NEXT: what follows it in the addresses, or NULL
typedef struct { const Bo* bo; uint32_t w, h, sw, format; uint64_t at; uint32_t levels, first, last; } Img; // AT: bytes into BO; FORMAT: GpuFormat; LEVELS: 0
// for one; with more (in rows only) FIRST..LAST are those a program sees
typedef enum { G_RGBA8, G_BGRA8, G_BGR10A2, G_RGBA16F, G_RGB10A2, G_RG32F, G_R32F, G_R32UI, G_RG16F, G_R8, G_RG8, G_R16F, G_RGBA32F,
	G_R8UI, G_RG16I, G_RG16UI, G_R16UI, G_R11G11B10F, G_RGBA16, G_RG8UI, G_R16, G_RG16, G_BC7, G_BC7_A, G_FORMATS } GpuFormat; // the first five as BCPS_SCREEN_*; BC7_A: its alpha in all
typedef struct { const uint32_t* c; uint32_t bytes, rsrc[3], group[3]; bool wave32; uint64_t va; } GpuProg;

int  GpuSay(const char* f, ...) __attribute__((format(printf, 1, 2))); // to the log, -1
int  GpuOpen(void);
void GpuClose(void);
int  GpuIo(unsigned long rq, void* arg); // 0 or -errno
int  GpuMap(Bo* b);
int  GpuMapPart(const Bo* b, uint64_t offset, bool on); // SIZE bytes of it from OFFSET on, at VA; or away again
void GpuFree(Bo* b);
int  GpuMake(Bo* b, uint64_t size, uint64_t va, int where, bool cpu);
uint32_t GpuBpe(GpuFormat f);
uint64_t GpuImageSize(uint32_t w, uint32_t h, uint32_t sw, GpuFormat f);
uint64_t GpuLevelsSize(uint32_t w, uint32_t h, uint32_t levels, GpuFormat f); // in rows, the smallest level first

uint8_t* GpuTable(uint32_t bytes, uint64_t* va); // room for descriptors until the commands have run
void GpuTexture(const Img* i, uint32_t d[8]);     // descriptors; what they name is used by the commands
void GpuBuffer(uint64_t va, uint32_t bytes, uint32_t d[4]);
void GpuSampler(bool linear, bool edge, uint32_t d[4]);
void GpuUse(const Bo* b);
int  GpuProgram(GpuProg* p); // its code to the GPU, once
void GpuBegin(void);
void GpuBarrier(void); // what was written before is seen after it
void GpuCopy(uint64_t from, uint64_t to, uint32_t bytes);
void GpuFill(uint64_t to, uint32_t value, uint32_t bytes);
void GpuDispatch(const GpuProg* p, uint64_t table, uint32_t x, uint32_t y, uint32_t z);
void GpuMark(int n);              // the clock, when everything before has finished (1..7)
int  GpuEnd(void);                // runs it and waits: 0 or -1
extern void (*GpuSent)(void); // told of every list once the kernel has it, before it is waited for
double GpuMs(int from, int to);   // between marks of the last run; 0: its start, 7: its end
