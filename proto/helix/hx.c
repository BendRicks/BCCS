// SPDX-License-Identifier: GPL-2.0-or-later
// See hx.h.
#include "hx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "hv.h"
#include "hx_cs.inc"
#include "pe_host.h"
#define __declspec(x)
#include "ffx/ffx_upscale.h"

#define FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK 0x0000003u
struct ffxCreateBackendVKDesc {
	ffxCreateContextDescHeader header;
	VkDevice                   vkDevice;
	VkPhysicalDevice           vkPhysicalDevice;
	void*                      vkDeviceProcAddr;
};

enum { I_COLOUR, I_DEPTH, I_MOTION, I_SCALED, N_VK, I_LUMA = N_VK, I_LUMA2, I_BLOCKS, I_BLOCKS2, N_IMG }; // the first ones the DLL sees
static const GpuFormat kFormat[N_IMG] = {G_RGBA16F, G_R32F, G_RG16F, G_RGBA16F, G_R16F, G_R16F, G_RG16F, G_RG16F};
static const VkFormat  kVk[N_VK] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
static const uint32_t  kFfx[N_VK] = {FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT, FFX_API_SURFACE_FORMAT_R32_FLOAT, FFX_API_SURFACE_FORMAT_R16G16_FLOAT, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT};
static GpuProg kScene = {.c = kSceneCode, .bytes = sizeof kSceneCode, .rsrc = {SCENE_RSRC}, .group = {8, 8, 1}};
static GpuProg kSearch = {.c = kSearchCode, .bytes = sizeof kSearchCode, .rsrc = {SEARCH_RSRC}, .group = {8, 8, 1}};
static GpuProg kRefine = {.c = kRefineCode, .bytes = sizeof kRefineCode, .rsrc = {REFINE_RSRC}, .group = {8, 8, 1}};
static GpuProg kCompose = {.c = kComposeCode, .bytes = sizeof kComposeCode, .rsrc = {COMPOSE_RSRC}, .group = {8, 8, 1}};

struct Hx {
	HxInfo  in;
	Bo      bo[N_IMG];
	Img     img[N_IMG];
	VkImage vk[N_VK];
	void   *create, *destroy, *dispatch, *query;
	ffxContext ctx;
	bool    first;
	uint32_t turn;      // which of the two brightness pictures and block lists is this frame's
	float   jitter[2];  // the last frame's
	char    version[64];
};

// ---- what the DLL sees of Vulkan
static __attribute__((ms_abi)) void* WinGdpa(void* d, const char* n);
static __attribute__((ms_abi)) void* WinGipa(void* i, const char* n) {
	(void)i;
	if (!strcmp(n, "vkGetInstanceProcAddr")) return (void*)WinGipa;
	if (!strcmp(n, "vkGetDeviceProcAddr")) return (void*)WinGdpa;
	void* f = hv_proc(n);
	return f ? pe_thunk(f) : NULL;
}
static __attribute__((ms_abi)) void* WinGdpa(void* d, const char* n) { return WinGipa(d, n); }
static void* Resolve(void* user, const char* n) { (void)user; return WinGipa(NULL, n); }

static __attribute__((ms_abi)) void Message(uint32_t type, const wchar_t* m) {
	const uint16_t* w = (const uint16_t*)m;
	char            t[512];
	size_t          i = 0;
	for (; w && w[i] && i + 1 < sizeof t; i++) t[i] = w[i] < 128 ? (char)w[i] : '?';
	t[i] = 0;
	fprintf(stderr, "[helix] %s: %s\n", type ? "warning" : "error", t);
}
// For finding out: HX_DUMP=FOLDER keeps what 24 frames were made from, beginning when FOLDER/on is there: FOLDER/seq, played again by
// hx_test. Colour (RGBA16F, linear) and depth in rows of the pictures' pitch, before each frame its numbers.
#define DUMP_N 24
static struct { uint8_t* at; int n; size_t each, c, d; HxFrame f; bool have, on; } g_dump;
static bool Dumping(void) { const char* e = getenv("HX_DUMP"); return e && *e; }
static void Dump(Hx* h, const HxFrame* f) { // the frame before is finished: its pictures are there
	char name[300];
	snprintf(name, sizeof name, "%s/on", getenv("HX_DUMP"));
	const Img *const c = &h->img[I_COLOUR], *const d = &h->img[I_DEPTH];
	if (!g_dump.at) {
		g_dump.c = c->bo->size, g_dump.d = d->bo->size, g_dump.each = 256 + g_dump.c + g_dump.d;
		g_dump.at = malloc(g_dump.each * DUMP_N);
	}
	if (!g_dump.on && !access(name, F_OK)) g_dump.on = true, g_dump.n = 0, g_dump.have = false, unlink(name);
	if (g_dump.on && g_dump.have && g_dump.at) {
		uint8_t* o = g_dump.at + g_dump.each * (size_t)g_dump.n++;
		float    v[64] = {(float)h->in.in_w, (float)h->in.in_h};
		memcpy(v + 2, g_dump.f.reproj, 64), memcpy(v + 18, g_dump.f.depth_scale, 8), memcpy(v + 20, g_dump.f.jitter, 8);
		v[22] = g_dump.f.dt_ms, v[23] = g_dump.f.near_z, v[24] = g_dump.f.far_z, v[25] = g_dump.f.fov_y, v[26] = g_dump.f.reset, v[27] = h->in.inverted;
		memcpy(o, v, 256), memcpy(o + 256, c->bo->cpu, g_dump.c), memcpy(o + 256 + g_dump.c, d->bo->cpu, g_dump.d);
		if (g_dump.n == DUMP_N) {
			snprintf(name, sizeof name, "%s/seq", getenv("HX_DUMP"));
			FILE* w = fopen(name, "wb");
			if (w) fwrite(g_dump.at, g_dump.each, DUMP_N, w), fclose(w);
			fprintf(stderr, "[helix] %d frames in %s\n", DUMP_N, name);
			g_dump.on = false;
		}
	}
	g_dump.f = *f, g_dump.have = g_dump.on;
}
static uint32_t CallFfx(void* fn, void* a, void* b, void* c) { return (uint32_t)pe_call(fn, (uint64_t)a, (uint64_t)b, (uint64_t)c, 0); }

Hx* hx_create(const HxInfo* info, char* err, size_t errlen) {
	static PeModule* dll; // stays for the life of the process
	Hx* h = calloc(1, sizeof *h);
	if (!h) return snprintf(err, errlen, "out of memory"), NULL;
	h->in = *info, h->first = true;
	if (info->dll && hv_open(info->server, info->lib)) { snprintf(err, errlen, "%s does not start", info->server); h->in.dll = NULL; goto fail; }
	uint64_t va = 0xF00000000ull;
	for (int i = 0; i < N_IMG; i++) {
		if (i == I_SCALED && !info->dll) continue;
		const uint32_t by = i >= I_BLOCKS ? 8 : i >= I_LUMA ? 2 : 1, w = i == I_SCALED ? info->out_w : (info->in_w + by - 1) / by, H = i == I_SCALED ? info->out_h : (info->in_h + by - 1) / by;
		const bool     lin = Dumping() && i <= I_DEPTH;
		const uint32_t sw = lin ? 0 : GPU_TILED;
		if (GpuMake(&h->bo[i], GpuImageSize(w, H, sw, kFormat[i]), va, lin ? GPU_GTT : GPU_GTT_WC, lin)) { snprintf(err, errlen, "no memory for the pictures"); goto fail; }
		va += (h->bo[i].size + 0x1fffff) & ~0x1fffffull;
		h->img[i] = (Img){.bo = &h->bo[i], .w = w, .h = H, .sw = sw, .format = kFormat[i]};
		if (i < N_VK && info->dll) h->vk[i] = hv_wrap(&h->img[i], kVk[i]);
	}
	if (!info->dll) return h;
	if (!dll) dll = pe_load(info->dll, Resolve, NULL, err, errlen);
	if (!dll) goto fail;
	h->create = pe_export(dll, "ffxCreateContext"), h->destroy = pe_export(dll, "ffxDestroyContext");
	h->dispatch = pe_export(dll, "ffxDispatch"), h->query = pe_export(dll, "ffxQuery");
	if (!h->create || !h->destroy || !h->dispatch || !h->query) { snprintf(err, errlen, "%s is not an upscaler", info->dll); goto fail; }

	uint64_t    ids[8] = {0}, n = 8;
	const char* names[8] = {0};
	struct ffxQueryDescGetVersions q = {.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS, .createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, .device = HV_DEVICE, .outputCount = &n, .versionIds = ids, .versionNames = names};
	uint32_t rc = CallFfx(h->query, NULL, &q, NULL);
	if (rc || !n) { snprintf(err, errlen, "the upscaler lists no versions (%u)", rc); goto fail; }
	snprintf(h->version, sizeof h->version, "%s", names[0] ? names[0] : "?");
	struct ffxCreateBackendVKDesc be = {.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK, .vkDevice = HV_DEVICE, .vkPhysicalDevice = HV_PHYSICAL, .vkDeviceProcAddr = (void*)WinGdpa};
	struct ffxCreateContextDescUpscale cd = {.header = {FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &be.header},
		.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | (info->inverted ? FFX_UPSCALE_ENABLE_DEPTH_INVERTED : 0), .maxRenderSize = {info->in_w, info->in_h}, .maxUpscaleSize = {info->out_w, info->out_h}, .fpMessage = (ffxApiMessage)(void*)Message};
	rc = CallFfx(h->create, &h->ctx, &cd, NULL);
	if (rc || hv_failed()) { snprintf(err, errlen, "the upscaler did not start (%u)", rc); goto fail; }
	return h;
fail:
	hx_destroy(h);
	return NULL;
}
void hx_destroy(Hx* h) {
	if (!h) return;
	if (h->ctx) CallFfx(h->destroy, &h->ctx, NULL, NULL);
	for (int i = 0; i < N_IMG; i++) {
		if (i < N_VK && h->vk[i]) hv_unwrap(h->vk[i]);
		GpuFree(&h->bo[i]);
	}
	if (h->in.dll) hv_close();
	free(h);
}
static struct FfxApiResource Res(const Hx* h, int i) {
	struct FfxApiResource r;
	memset(&r, 0, sizeof r);
	r.resource = (void*)h->vk[i];
	r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D, r.description.format = kFfx[i];
	r.description.width = h->img[i].w, r.description.height = h->img[i].h, r.description.depth = r.description.mipCount = 1;
	r.description.usage = i == I_SCALED ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
	r.state = i == I_SCALED ? FFX_API_RESOURCE_STATE_UNORDERED_ACCESS : FFX_API_RESOURCE_STATE_COMPUTE_READ;
	return r;
}
void hx_pictures(Hx* h, Img* depth, Img* motion) { *depth = h->img[I_DEPTH], *motion = h->img[I_MOTION]; }
int hx_scene(Hx* h, const HxFrame* f, char* err, size_t errlen) {
	const HxInfo* const in = &h->in;
	if (Dumping()) Dump(h, f);
	uint64_t  va;
	if (GpuProgram(&kScene) || GpuProgram(&kSearch) || GpuProgram(&kRefine) || GpuProgram(&kCompose)) return snprintf(err, errlen, "no room for the programs"), -1;
	uint32_t* t = (uint32_t*)GpuTable(2048 + 128, &va);
	memset(t, 0, 2048 + 128);
	GpuTexture(&f->final, t), GpuTexture(&f->depth, t + 8), GpuTexture(&h->img[I_COLOUR], t + 16), GpuTexture(&h->img[I_DEPTH], t + 24), GpuTexture(&h->img[I_MOTION], t + 32), GpuTexture(&h->img[I_LUMA + (h->turn & 1)], t + 40);
	float* p = (float*)(t + 512);
	memcpy(p, f->reproj, 32), memcpy(p + 8, f->reproj + 12, 16), memcpy(p + 12, f->depth_scale, 8);
	t[512 + 16] = in->in_w, t[512 + 17] = in->in_h, t[512 + 18] = f->x, t[512 + 19] = f->y;
	GpuDispatch(&kScene, va, (in->in_w + 7) / 8, (in->in_h + 7) / 8, 1);
	GpuBarrier();
	{ // what does not move as the camera says
		const char* const off = getenv("HX_OWN_MOTION"); // for finding out: 0 without
		const Img *const now = &h->img[I_LUMA + (h->turn & 1)], *const last = &h->img[I_LUMA + (~h->turn & 1)], *const blocks = &h->img[I_BLOCKS + (h->turn & 1)], *const was = &h->img[I_BLOCKS + (~h->turn & 1)];
		for (int i = 0; i < 2 && !(off && *off == '0'); i++) {
			t = (uint32_t*)GpuTable(2048 + 128, &va);
			memset(t, 0, 2048 + 128);
			GpuTexture(now, t), GpuTexture(last, t + 8), GpuTexture(&h->img[I_MOTION], t + 16);
			if (i) GpuTexture(blocks, t + 24), GpuSampler(true, true, t + 32);
			else GpuTexture(was, t + 24), GpuTexture(blocks, t + 32), GpuSampler(true, true, t + 40);
			p = (float*)(t + 512);
			t[512] = in->in_w, t[513] = in->in_h, p[2] = h->jitter[0] - f->jitter[0], p[3] = h->jitter[1] - f->jitter[1], p[4] = !(f->reset || h->first);
			GpuDispatch(i ? &kRefine : &kSearch, va, (in->in_w + 7) / 8, (in->in_h + 7) / 8, 1);
			GpuBarrier();
		}
		memcpy(h->jitter, f->jitter, 8), h->turn++;
	}
	if (!in->dll) h->first = false;
	return 0;
}
int hx_record(Hx* h, const HxFrame* f, char* err, size_t errlen) {
	const HxInfo* const in = &h->in;
	const bool     part = f->out_w && f->out_h && f->out_w <= in->out_w && f->out_h <= in->out_h;
	const uint32_t ow = part ? f->out_w : in->out_w, oh = part ? f->out_h : in->out_h;
	uint64_t       va;
	if (hx_scene(h, f, err, errlen)) return -1;
	if (f->mark) GpuMark(f->mark);

	struct ffxDispatchDescUpscale u;
	memset(&u, 0, sizeof u);
	u.header.type   = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
	u.commandList   = HV_COMMANDS;
	u.color = Res(h, I_COLOUR), u.depth = Res(h, I_DEPTH), u.motionVectors = Res(h, I_MOTION), u.output = Res(h, I_SCALED);
	u.jitterOffset.x = f->jitter[0], u.jitterOffset.y = f->jitter[1];
	u.motionVectorScale.x = u.motionVectorScale.y = 1;
	u.renderSize.width = in->in_w, u.renderSize.height = in->in_h, u.upscaleSize.width = ow, u.upscaleSize.height = oh;
	u.enableSharpening = f->sharpness > 0, u.sharpness = f->sharpness;
	u.frameTimeDelta = f->dt_ms, u.preExposure = 1.0f, u.reset = f->reset || h->first;
	u.cameraNear = f->near_z, u.cameraFar = f->far_z, u.cameraFovAngleVertical = f->fov_y, u.viewSpaceToMetersFactor = 1.0f;
	const uint32_t rc = CallFfx(h->dispatch, &h->ctx, &u, NULL);
	if (rc || hv_failed()) return snprintf(err, errlen, "the upscaler refused the frame (%u)", rc), -1;
	h->first = false;
	GpuBarrier();
	if (f->mark) GpuMark(f->mark + 1);

	Img to = f->target;
	if (to.format == G_BGRA8) to.format = G_RGBA8; // the program puts blue first
	uint32_t* const t = (uint32_t*)GpuTable(2048 + 128, &va);
	memset(t, 0, 2048 + 128);
	const char* show = getenv("HX_SHOW"); // for finding out: 0 colour, 1 depth, 2 motion instead of the result
	GpuTexture(&h->img[show && *show ? *show & 3 : I_SCALED], t), GpuTexture(&f->final, t + 8), GpuTexture(&to, t + 16), GpuSampler(true, true, t + 24);
	float* const p = (float*)(t + 512);
	const float w = (float)f->pic_w, H = (float)f->pic_h;
	p[0] = (float)f->target.w, p[1] = (float)f->target.h, p[2] = w / (float)f->final.w, p[3] = H / (float)f->final.h;
	p[4] = (float)f->x / w, p[5] = (float)f->y / H, p[6] = w / (float)in->in_w, p[7] = H / (float)in->in_h;
	p[8] = (float)ow, p[9] = (float)oh, p[10] = f->gamma, p[11] = f->target.format == G_BGRA8;
	GpuDispatch(&kCompose, va, (f->target.w + 7) / 8, (f->target.h + 7) / 8, 1);
	GpuBarrier();
	return 0;
}
const char* hx_version(const Hx* h) { return h->version; }

static float Halton(uint32_t i, uint32_t b) {
	float f = 1, r = 0;
	for (; i; i /= b) f /= (float)b, r += f * (float)(i % b);
	return r;
}
void hx_jitter(uint32_t index, uint32_t in_w, uint32_t out_w, float out[2]) {
	const float    s = (float)out_w / (float)in_w;
	const uint32_t n = (uint32_t)(8.0f * s * s), i = index % (n ? n : 1) + 1;
	out[0] = Halton(i, 2) - 0.5f, out[1] = Halton(i, 3) - 0.5f;
}
