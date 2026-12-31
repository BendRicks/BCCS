// SPDX-License-Identifier: GPL-2.0-or-later
// See bcps_screen.h.
#define _GNU_SOURCE
#include "bcps_screen.h"

#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <glob.h>
#include <spawn.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <xcb/dri3.h>
#include <xcb/present.h>
#include <xcb/xcb.h>

#include "../helix/fg.h"
#include "../helix/hx.h"
#include "bcps_gpu.h"
#include "screen_cs.inc"

// The first 256 MB from 0x100000000 on are bcps_gpu.c's.
#define VA_MID 0x110000000ull  // between FSR 1's passes
#define VA_OVER 0x120000000ull // the windows' pixels
#define VA_READ 0x130000000ull // what is read back
#define VA_CPU 0x140000000ull  // pictures from the processor
#define VA_KEEP 0x150000000ull // the last picture without the windows
#define VA_SMALL 0x170000000ull // FSR 1's picture before it is enlarged
#define VA_DIM 0x160000000ull  // BCPS_SCREEN_DIM
#define VA_SCREEN 0x200000000ull
#define VA_PIC 0x400000000ull // one gigabyte each
#define VA_PIC_STEP 0x40000000ull
#define SCREENS 6 // two of them only with frame generation
#define PICS 24
#define TILED GPU_TILED

typedef struct { Bo bo; uint32_t pixmap, serial; bool busy; } Screen;
typedef struct { Bo bo, more[7]; bool pieces; uint64_t uid, use; } Pic; // PIECES: of buffers other pictures may lie in too (S.SHARED)
static struct {
	pthread_mutex_t   lock;
	bool              open;
	Bo                mid, small, over, read, cpu, keep;
	uint32_t          rows, small_w, small_h; // FSR 1's own picture has so many rows at most, 0: the window's
	uint64_t          cpu_uid, over_uid;
	Screen*           last;    // shown last
	uint32_t          under[4]; // x, y, w, h: windows lie there on it, and what is under them is kept in KEEP
	uint32_t          mid_w, mid_h;
	Pic               pic[PICS];
	uint32_t          shared[64], nshared; // handles of such buffers: the same buffer has the same handle each time, so they are closed at the end only
	xcb_connection_t* x;
	xcb_special_event_t* ev;
	uint32_t          window, serial, eid;
	uint8_t           depth;
	Screen            screen[SCREENS];
	uint32_t          screens;
	uint64_t          msc, aim;  // Xwayland's count when it last showed a picture, and the count the last one was sent for. It counts what is shown, not the
	// screen's beats: with 30 pictures a second it goes up 30 times
	double            beat;      // of the screen, ms
	double            at;        // when a picture was last shown
	double            late;      // share of the pictures that came a beat late, running over some seconds
	uint32_t          gap[5], look[5], skipped; // (LOOK: the same since the clock was last thought about) beats between two pictures, 4: more; pictures the next one overtook. Of the last ten seconds
	uint32_t          w, h, sw, pitch; // of the screen's buffers
	uint64_t          modifier, use;
	bool              upscale;
	float             sharp;
	BcpsScreenStat    st;
	double            gpu, wait, said, fg_ms;
	uint32_t          fg_n;
	uint32_t          n;
	struct { // HelixSR and frame generation
		char      dll[512], server[512], lib[512], frames[512];
		char      names[2][512]; // the DLLs it was started with; IN points here
		bool      gen;   // started with frame generation
		Fg*       fg;
		bool      idle;  // it did not get the last frame
		uint32_t  since, period; // frames since the last gap, and between the last two
		bool      reset; // nothing of the frame before was of use to the last one
		double    came;  // when the last picture with a scene came
		uint32_t  rows, now; // the height of its picture: at most, and for the next frame (0: at most)
		HxInfo    in;    // what it was started for
		pthread_t thread;
		int       state; // 0 off, 1 starting (its thread runs), 2 started, or failed when H is NULL
		Hx*       h;
		uint64_t  last;  // S.use of the last frame it had
		double    at;    // and when
		uint32_t next_w, next_h, same; // another size of scene, and for how many pictures already
		struct { // HxLoad
			pthread_t th;
			bool      on, stop, up;     // UP: the last step was one up, and not yet proved right
			uint32_t  n, busy;          // looks at the GPU, and how many found it at work
			double    from;             // this second began
			_Atomic double clock;       // the GPU's, of its highest
			uint32_t  tight;            // seconds in a row without room
			double    each;             // how long a picture takes, smoothed as LATE is
			struct { double at, late, each, hold, next; uint32_t was, wait, later; } tried; // lowered because pictures came late: when, how it was before; not again before HOLD, looked at again at NEXT
			uint32_t  shown, down, calm, wait; // pictures in it; steps below the full height; good seconds in a row, and how many it takes to go up
		} load;
	} hx;
} s = {.lock = PTHREAD_MUTEX_INITIALIZER};

static double Now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; } // ms
#define Say GpuSay

static int AtLeast(Bo* b, uint64_t size, uint64_t va, int where) { // nothing on the GPU uses it: every call waits for its work
	if (b->size >= size) return 0;
	GpuFree(b);
	return GpuMake(b, size, va, where, true);
}

// ---- programs and pictures
enum { P_SHOW, P_EASU, P_RCAS, P_OVER, P_PART, P_N };
static GpuProg prog[P_N] = {{.c = kShowCode, .bytes = sizeof kShowCode, .rsrc = {SHOW_RSRC}, .group = {8, 8, 1}}, {.c = kEasuCode, .bytes = sizeof kEasuCode, .rsrc = {EASU_RSRC}, .group = {64, 1, 1}},
	{.c = kRcasCode, .bytes = sizeof kRcasCode, .rsrc = {RCAS_RSRC}, .group = {64, 1, 1}}, {.c = kOverCode, .bytes = sizeof kOverCode, .rsrc = {OVER_RSRC}, .group = {8, 8, 1}},
	{.c = kPartCode, .bytes = sizeof kPartCode, .rsrc = {PART_RSRC}, .group = {8, 8, 1}}};
typedef struct { uint32_t c[16]; int32_t rect[4]; uint32_t size[4]; float uv[4]; } Par;
// IN and SRC may be NULL.
static void Pass(int p, const Img* in, const Img* out, const Bo* src, const Par* k, uint32_t w, uint32_t h) {
	uint64_t at;
	uint32_t* const table = (uint32_t*)GpuTable(0x200, &at);
	uint32_t t[0x200 / 4] = {0};
	if (in) GpuTexture(in, t);
	GpuSampler(true, true, t + 8);
	Img o = *out;
	if (o.format == BCPS_SCREEN_BGRA8) o.format = BCPS_SCREEN_RGBA8; // the program puts blue first
	GpuTexture(&o, t + 16);
	GpuBuffer(at + 0x100, sizeof *k, t + 24);
	if (src) GpuBuffer(src->va, (uint32_t)src->size, t + 32), GpuUse(src);
	memcpy(t + 0x100 / 4, k, sizeof *k);
	memcpy(table, t, sizeof t);
	const uint32_t step = p == P_EASU || p == P_RCAS ? 16 : 8; // texels a side for one group
	GpuBarrier();
	GpuDispatch(&prog[p], at, (w + step - 1) / step, (h + step - 1) / step, 1);
}

static Pic* Find(uint64_t uid) {
	for (int i = 0; i < PICS; i++)
		if (s.pic[i].bo.handle && s.pic[i].uid == uid) return &s.pic[i];
	return NULL;
}
// For bcps_screen_has, which must not wait: the lock is held while the GPU makes a picture for the screen, 4 to 7 ms with HelixSR,
// and the game's command thread asks in every frame. KNOWN: the pictures there are; ASKED: this one is about to be shown.
static struct { uint64_t known, asked; } g_have[PICS];
static void Have(const Pic* p, uint64_t uid) { __atomic_store_n(&g_have[p - s.pic].known, uid, __ATOMIC_SEQ_CST); }
static bool Asked(Pic* p) {
	const uint64_t a = __atomic_exchange_n(&g_have[p - s.pic].asked, 0, __ATOMIC_SEQ_CST);
	if (!a || a != p->uid) return false;
	p->use = s.use;
	return true;
}
static void DropPic(Pic* p) {
	Have(p, 0);
	if (!p->bo.handle) return;
	if (!p->pieces) GpuFree(&p->bo);
	else for (const Bo* b = &p->bo; b; b = b->next) (void)GpuMapPart(b, 0, false);
	memset(p, 0, sizeof *p);
}
static Pic* Place(void) {
	Pic* p = NULL;
	for (int i = 0; i < PICS; i++) { // what the game no longer shows is given back
		Pic* q = &s.pic[i];
		if (q->bo.handle && !Asked(q) && s.use > q->use + 240) {
			Have(q, 0);
			if (!Asked(q)) DropPic(q);
			else Have(q, q->uid);
		}
		if (!p || !q->bo.handle || (p->bo.handle && q->use < p->use)) p = q;
	}
	DropPic(p);
	return p;
}
static int ImportPieces(uint64_t uid, const BcpsScreenPiece* piece, int n) {
	if (!s.open || n < 1 || n > 8) return -1;
	if (Find(uid)) return 0;
	Pic* const p = Place();
	uint64_t va = VA_PIC + (uint64_t)(p - s.pic) * VA_PIC_STEP;
	for (int i = 0; i < n; i++) {
		struct drm_prime_handle h = {.fd = piece[i].dmabuf};
		int r = GpuIo(DRM_IOCTL_PRIME_FD_TO_HANDLE, &h);
		uint32_t k = 0;
		while (!r && k < s.nshared && s.shared[k] != h.handle) k++;
		if (!r && k == s.nshared) {
			if (k == sizeof s.shared / 4) return DropPic(p), Say("too many of the game's buffers");
			s.shared[s.nshared++] = h.handle;
		}
		Bo* const b = i ? &p->more[i - 1] : &p->bo;
		const Bo  now = {.handle = h.handle, .va = va, .size = piece[i].bytes};
		if (!r) r = GpuMapPart(&now, piece[i].offset, true);
		if (r) return DropPic(p), Say("piece %d of the game's buffer is not taken: %s", i, strerror(-r));
		*b = now, p->pieces = true, va += now.size;
		if (i) (i > 1 ? &p->more[i - 2] : &p->bo)->next = b;
	}
	p->uid = uid, p->use = s.use;
	Have(p, uid);
	return 0;
}
static int Import(uint64_t uid, int fd) {
	if (!s.open || Find(uid)) return close(fd), s.open ? 0 : -1;
	Pic* const p = Place();
	const off_t size = lseek(fd, 0, SEEK_END);
	struct drm_prime_handle h = {.fd = fd};
	const int r = size <= 0 || (uint64_t)size > VA_PIC_STEP ? -EINVAL : GpuIo(DRM_IOCTL_PRIME_FD_TO_HANDLE, &h);
	close(fd);
	if (r) return Say("the game's buffer is not taken: %s", strerror(-r));
	p->bo = (Bo){.handle = h.handle, .va = VA_PIC + (uint64_t)(p - s.pic) * VA_PIC_STEP, .size = (uint64_t)size};
	const int v = GpuMap(&p->bo);
	if (v) return GpuFree(&p->bo), Say("the game's buffer has no address: %s", strerror(-v));
	p->uid = uid, p->use = s.use;
	Have(p, uid);
	return 0;
}
static bool Source(const BcpsScreenPic* p, Img* i) {
	if (!p || !p->w || !p->h) return false;
	if (p->bytes) {
		const uint32_t pitch = (p->w + 63) & ~63u;
		if (AtLeast(&s.cpu, (uint64_t)pitch * p->h * 4, VA_CPU, GPU_GTT_WC)) return false;
		if (!p->uid || p->uid != s.cpu_uid)
			for (uint32_t y = 0; y < p->h; y++) memcpy(s.cpu.cpu + (size_t)y * pitch * 4, (const uint8_t*)p->bytes + (size_t)y * p->w * 4, (size_t)p->w * 4);
		s.cpu_uid = p->uid;
		*i = (Img){&s.cpu, pitch, p->h, 0, p->format};
		return true;
	}
	Pic* q = Find(p->uid);
	if (!q) return Say("picture %llu is not here", (unsigned long long)p->uid), false;
	q->use = s.use;
	*i = (Img){&q->bo, p->image_w, p->image_h, p->sw_mode, p->format};
	return true;
}
static uint32_t F(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static void Colours(const BcpsScreenPic* p, Par* k) {
	const bool none = p->gamma <= 0 || p->gamma == 1;
	k->size[3] = p->colour ? p->colour + 1 : none ? 0 : 1;
	k->c[8] = F(none ? 1.0f : p->gamma > 3 ? 3.0f : p->gamma);
}
static void Uv(const Img* i, uint32_t w, uint32_t h, float uv[4], float edge) {
	uv[0] = (float)w / (float)i->w, uv[1] = (float)h / (float)i->h;
	uv[2] = ((float)w - edge) / (float)i->w, uv[3] = ((float)h - edge) / (float)i->h;
}

// ---- HelixSR
static void* HxStart(void* u) {
	char err[400] = "";
	const double t0 = Now();
	(void)u;
	Hx* const h = hx_create(&s.hx.in, err, sizeof err);
	if (h && !s.hx.in.dll) fprintf(stderr, "[helix] the scene's motion, %ux%u\n", s.hx.in.in_w, s.hx.in.in_h);
	else if (h) fprintf(stderr, "[helix] %s, %ux%u to %ux%u, started in %.1f s\n", hx_version(h), s.hx.in.in_w, s.hx.in.in_h, s.hx.in.out_w, s.hx.in.out_h, (Now() - t0) / 1e3);
	else fprintf(stderr, "[helix] not started: %s\n", err);
	s.hx.h = h;
	if (h && s.hx.gen) {
		const double t1 = Now();
		const FgInfo f = {s.hx.names[1], s.hx.server, s.hx.lib, s.hx.in.in_w, s.hx.in.in_h, s.w, s.h, G_RGBA8, s.hx.in.inverted};
		s.hx.fg = fg_create(&f, err, sizeof err);
		if (s.hx.fg) fprintf(stderr, "[frames] FSR %s, %ux%u, started in %.1f s\n", fg_version(s.hx.fg), f.out_w, f.out_h, (Now() - t1) / 1e3);
		else fprintf(stderr, "[frames] not started: %s\n", err);
	}
	__atomic_store_n(&s.hx.state, 2, __ATOMIC_RELEASE);
	return NULL;
}
// The height of HelixSR's picture follows the load: where the GPU has less than an eighth of its time left at 60 pictures a second, at the
// highest clock it was seen at, or less than a third while pictures come late, it is made smaller by up to three steps, down to
// BCPS_HELIX_LEAST rows (1440; 0: never): with many late at once all the way, for each second on the way there costs pictures. Larger again,
// a step at a time, only where a third of the GPU is idle: at three quarters God of War's heavy views already come late, and a height that
// follows every view goes down in the middle of the next one. Costs nothing to change. A GPU at its limit gives uneven frames long before it gives fewer.
static double HxClock(void) { // of the highest seen; 1 where nobody tells
	static pthread_mutex_t one = PTHREAD_MUTEX_INITIALIZER;
	static double most;
	static char   at[300];
	pthread_mutex_lock(&one);
	if (!*at) {
		glob_t g;
		snprintf(at, sizeof at, "-");
		if (!glob("/sys/class/drm/renderD128/device/hwmon/hwmon*/freq1_input", 0, NULL, &g)) snprintf(at, sizeof at, "%s", g.gl_pathv[0]);
		globfree(&g);
	}
	FILE* const f = *at == '/' ? fopen(at, "r") : NULL;
	double      hz = 0;
	if (f) { if (fscanf(f, "%lf", &hz) != 1) hz = 0; fclose(f); }
	if (hz > most) most = hz;
	const double of = hz > 0 ? hz / most : 1;
	pthread_mutex_unlock(&one);
	return of;
}
static void* HxLoad(void* u) {
	(void)u;
	pthread_setname_np(pthread_self(), "BCPS:Load");
	while (!__atomic_load_n(&s.hx.load.stop, __ATOMIC_ACQUIRE)) {
		uint32_t                v = 0;
		struct drm_amdgpu_info  q = {.return_pointer = (uint64_t)(uintptr_t)&v, .return_size = 4, .query = AMDGPU_INFO_READ_MMR_REG};
		q.read_mmr_reg.dword_offset = 0x2004, q.read_mmr_reg.count = 1, q.read_mmr_reg.instance = 0xffffffff; // GRBM_STATUS
		if (GpuIo(DRM_IOCTL_AMDGPU_INFO, &q)) break;
		__atomic_fetch_add(&s.hx.load.busy, (v & 0x47704000) != 0, __ATOMIC_RELAXED); // a shader or raster block at work
		if (__atomic_fetch_add(&s.hx.load.n, 1, __ATOMIC_RELAXED) % 256 == 200) s.hx.load.clock = HxClock();
		usleep(1000);
	}
	return NULL;
}
static uint32_t HxRows(double now) { // for the next picture; 0: the full height
	static int least = -1;
	if (least < 0) least = getenv("BCPS_HELIX_LEAST") ? atoi(getenv("BCPS_HELIX_LEAST")) : 1440;
	if (s.hx.now || !least) return s.hx.now;
	const uint32_t most = s.hx.in.out_h, low = (uint32_t)least < most ? (uint32_t)least : most;
	if (low >= most) return 0; // it is no higher than that anyway (The Order: 1333)
	if (!s.hx.load.on) {
		s.hx.load.stop = false, s.hx.load.from = now, s.hx.load.wait = 10, s.hx.load.clock = 1;
		s.hx.load.on = !pthread_create(&s.hx.load.th, NULL, HxLoad, NULL);
	}
	s.hx.load.shown++;
	const double ms = now - s.hx.load.from;
	if (ms >= 1000) {
		const uint32_t n = __atomic_exchange_n(&s.hx.load.n, 0, __ATOMIC_RELAXED), busy = __atomic_exchange_n(&s.hx.load.busy, 0, __ATOMIC_RELAXED), was = s.hx.load.down;
		const double   a = ms / s.hx.load.shown, load = n ? (double)busy / n * s.hx.load.clock : 0, full = a < 16.67 ? load * a / 16.67 : load; // of the time 60 a second leave
		if (n > 100 && ms < 2000) {
			s.hx.load.each = s.hx.load.each ? s.hx.load.each * 0.75 + a * 0.25 : a;
			s.hx.load.tight = full > 0.875 || (full > 0.7 && s.late > 0.02) ? s.hx.load.tight + 1 : 0;
			const bool many = full > 0.7 && s.late > 0.04 && now >= s.hx.load.tried.hold, busy_gpu = full > 0.875;
			// Late pictures need not be the GPU's fault: in Horizon's camp a thread of ours is the limit, and 1440 rows changed
			// nothing (the full height, 1800, no faster: 21.4 ms both, 31 December). So such a step is looked at ten seconds later and taken back if it did not help.
			if (!busy_gpu && now < s.hx.load.tried.hold) s.hx.load.tight = 0;
			if (s.hx.load.down <= s.hx.load.tried.was) s.hx.load.tried.at = 0;
			if (s.hx.load.tried.at && busy_gpu) s.hx.load.tried.at = now; // now it is the GPU: judged when that is over
			if (s.hx.load.tried.at && now - s.hx.load.tried.at > 10000) {
				const bool helped = s.late < s.hx.load.tried.late * 0.8 || s.hx.load.each < s.hx.load.tried.each * 0.97;
				s.hx.load.tried.at = 0;
				if (helped) { // or the player turned round meanwhile: asked again if it stays late
					s.hx.load.tried.later = s.hx.load.tried.later && s.hx.load.tried.later < 480 ? s.hx.load.tried.later * 2 : s.hx.load.tried.later ? 480 : 30;
					s.hx.load.tried.wait = 0, s.hx.load.tried.next = now + s.hx.load.tried.later * 1000.0;
				} else {
					s.hx.load.tried.later = 0;
					s.hx.load.tried.wait = s.hx.load.tried.wait ? (s.hx.load.tried.wait < 480 ? s.hx.load.tried.wait * 2 : 480) : 60;
					s.hx.load.tried.hold = now + s.hx.load.tried.wait * 1000.0;
					fprintf(stderr, "[helix] fewer rows do not help: %.1f %% late, %.1f %% before; again in %u s\n", s.late * 100, s.hx.load.tried.late * 100, s.hx.load.tried.wait);
					s.hx.load.down = s.hx.load.tried.was, s.hx.load.tight = 0, s.hx.load.calm = 0, s.hx.load.up = false;
				}
			} else if (s.hx.load.down && !s.hx.load.tried.at && !busy_gpu && s.late > 0.02 && now >= s.hx.load.tried.next) {
				s.hx.load.down = 0, s.hx.load.tight = 0, s.hx.load.calm = 0, s.hx.load.up = false; // how is it without? 15 s, then the step again
				s.hx.load.tried.hold = now + 15000, s.hx.load.tried.next = now + 60000;
			} else if (s.hx.load.tight >= 2 || (a > 17.2 && full > 0.875) || many) {
				s.hx.load.tight = 0;
				if (busy_gpu) s.hx.load.tried.next = now + 120000; // there the GPU was the reason
				if (!busy_gpu && !s.hx.load.tried.at && s.hx.load.down < 3) s.hx.load.tried.at = now, s.hx.load.tried.late = s.late, s.hx.load.tried.each = s.hx.load.each, s.hx.load.tried.was = s.hx.load.down;
				s.hx.load.wait = !s.hx.load.up ? 10 : s.hx.load.wait < 80 ? s.hx.load.wait * 2 : s.hx.load.wait;
				s.hx.load.up = false, s.hx.load.calm = 0, s.hx.load.down = many ? 3 : s.hx.load.down + (s.hx.load.down < 3);
			} else if (full < 0.68 && s.late < 0.01) {
				if (++s.hx.load.calm >= 60) s.hx.load.up = false;
				if (s.hx.load.calm >= s.hx.load.wait && s.hx.load.down) s.hx.load.down--, s.hx.load.calm = 0, s.hx.load.up = true;
			} else s.hx.load.calm = 0;
		}
		if (was != s.hx.load.down) fprintf(stderr, "[helix] %u rows: %.1f ms a picture, the GPU at work %.0f %%, %.1f %% late\n", most - (most - low) * s.hx.load.down / 3, a, load * 100, s.late * 100);
		s.hx.load.from = now, s.hx.load.shown = 0;
	}
	return s.hx.load.down ? most - (most - low) * s.hx.load.down / 3 : 0;
}
static void HxStop(void) {
	if (s.hx.load.on) __atomic_store_n(&s.hx.load.stop, true, __ATOMIC_RELEASE), pthread_join(s.hx.load.th, NULL);
	memset(&s.hx.load, 0, sizeof s.hx.load);
	if (s.hx.state) pthread_join(s.hx.thread, NULL);
	fg_destroy(s.hx.fg), hx_destroy(s.hx.h);
	s.hx.fg = NULL, s.hx.h = NULL, s.hx.state = 0;
}
// Ready for a picture of this scene in RW x RH? Another size, or none yet: it starts again, and the answer is no until it has.
// A scene that is not as wide or as high as the picture (half size, or stretched by the game afterwards) is not what the picture shows.
// UP: its picture is to be made larger; else only frame generation wants it.
static bool HxReady(const BcpsScreenPic* p, uint32_t rw, uint32_t rh, bool up) {
	const BcpsScreenScene* const c = p->scene;
	const uint32_t rows = s.hx.rows && s.hx.rows < rh ? s.hx.rows : rh;
	HxInfo         in = {s.hx.names[0], s.hx.server, s.hx.lib, c->w, c->h, (uint32_t)((uint64_t)rw * rows * c->w / rh / p->w), (uint32_t)((uint64_t)rows * c->h / p->h), c->inverted};
	const bool     gen = *s.hx.frames;
	if (!up || !*s.hx.dll || in.out_h <= c->h) in.dll = NULL, in.out_w = in.out_h = 0;
	if (c->w > p->w || c->h > p->h || (c->w + 8 < p->w && c->h + 8 < p->h)) return false;
	if (!in.dll && !gen) return false;
	if (__atomic_load_n(&s.hx.state, __ATOMIC_ACQUIRE) == 1) return false;
	const HxInfo* const o = &s.hx.in;
	if (s.hx.state == 2 && o->in_w == in.in_w && o->in_h == in.in_h && o->out_w == in.out_w && o->out_h == in.out_h && o->inverted == in.inverted && !o->dll == !in.dll && s.hx.gen == gen) return s.hx.same = 0, s.hx.h != NULL;
	if (s.hx.state && (s.hx.same = c->w == s.hx.next_w && c->h == s.hx.next_h ? s.hx.same + 1 : 0, s.hx.next_w = c->w, s.hx.next_h = c->h, s.hx.same < 20)) return false; // half a second: not for a few frames
	HxStop();
	snprintf(s.hx.names[0], sizeof s.hx.names[0], "%s", s.hx.dll), snprintf(s.hx.names[1], sizeof s.hx.names[1], "%s", s.hx.frames);
	s.hx.in = in, s.hx.gen = gen;
	s.hx.state = 1;
	if (pthread_create(&s.hx.thread, NULL, HxStart, NULL)) s.hx.state = 0;
	return false;
}
static bool HxShow(const BcpsScreenPic* p, const Img* in, const Img* to, double now) { // the commands (TO NULL: only what frame generation needs); false: nothing usable
	const BcpsScreenScene* const c = p->scene;
	Pic* const d = Find(c->uid);
	if (!d) return false;
	d->use = s.use;
	HxFrame f = {.final = *in, .depth = {&d->bo, c->pitch, c->rows, 0, G_R32F, c->offset}, .target = to ? *to : *in, .x = (p->w - c->w) / 2, .y = (p->h - c->h) / 2, .pic_w = p->w, .pic_h = p->h,
		.dt_ms = s.hx.at && now - s.hx.at < 200 ? (float)(now - s.hx.at) : 16.7f, .near_z = c->near_z, .far_z = c->far_z, .fov_y = c->fov_y, .reset = c->cut || s.hx.last + 1 != s.use, .gamma = p->gamma <= 0 ? 1 : p->gamma > 3 ? 3 : p->gamma};
	f.target.w = s.w, f.target.h = s.h;
	const HxInfo* const o = &s.hx.in;
	const uint32_t least = c->h * 5 / 4, want = to ? HxRows(now) : 0, rows = want && want < least ? least : want;
	if (rows && rows < o->out_h) f.out_h = rows & ~1u, f.out_w = (uint32_t)((uint64_t)o->out_w * f.out_h / o->out_h) & ~1u;
	memcpy(f.reproj, c->reproj, sizeof f.reproj), memcpy(f.depth_scale, c->depth_scale, 8), memcpy(f.jitter, c->jitter, 8);
	char err[300] = "";
	GpuBarrier();
	if (to ? hx_record(s.hx.h, &f, err, sizeof err) : hx_scene(s.hx.h, &f, err, sizeof err)) return Say("HelixSR: %s", err), false;
	s.hx.last = s.use, s.hx.at = now, s.hx.reset = f.reset;
	return true;
}
// The picture half-way between the last one and COLOUR into MADE. false: nothing usable, and the commands are lost.
static bool FgMake(const BcpsScreenPic* p, const Img* colour, const Img* made, double now) {
	const BcpsScreenScene* const c = p->scene;
	FgFrame f = {.colour = *colour, .made = *made, .dt_ms = s.hx.came && now - s.hx.came < 200 ? (float)(now - s.hx.came) : 33.3f, .near_z = c->near_z, .far_z = c->far_z, .fov_y = c->fov_y, .reset = s.hx.idle || s.hx.reset || now - s.hx.came > 200};
	f.colour.format = f.made.format = G_RGBA8, f.colour.w = f.made.w = s.w, f.colour.h = f.made.h = s.h;
	f.rect[0] = (int32_t)((uint64_t)s.w * (p->w - c->w) / 2 / p->w), f.rect[1] = (int32_t)((uint64_t)s.h * (p->h - c->h) / 2 / p->h), f.rect[2] = (int32_t)s.w - 2 * f.rect[0], f.rect[3] = (int32_t)s.h - 2 * f.rect[1];
	memcpy(f.jitter, c->jitter, 8), memcpy(f.reproj, c->reproj, sizeof f.reproj), memcpy(f.depth_scale, c->depth_scale, 8);
	if (s.last && s.last->bo.va != colour->bo->va && !getenv("BCPS_FRAMES_RAW")) f.last = f.colour, f.last.bo = &s.last->bo; // RAW: for finding out
	hx_pictures(s.hx.h, &f.depth, &f.motion);
	char err[300] = "";
	GpuBarrier();
	if (fg_record(s.hx.fg, &f, err, sizeof err)) return Say("frame generation: %s", err), false;
	return true;
}
void bcps_screen_frames(const char* dll, const char* server, const char* lib) {
	pthread_mutex_lock(&s.lock);
	if (dll) snprintf(s.hx.server, sizeof s.hx.server, "%s", server), snprintf(s.hx.lib, sizeof s.hx.lib, "%s", lib), snprintf(s.hx.frames, sizeof s.hx.frames, "%s", dll);
	else *s.hx.frames = 0;
	pthread_mutex_unlock(&s.lock);
}
void bcps_screen_helix(const char* dll, const char* server, const char* lib, uint32_t rows) {
	pthread_mutex_lock(&s.lock);
	if (dll) snprintf(s.hx.server, sizeof s.hx.server, "%s", server), snprintf(s.hx.lib, sizeof s.hx.lib, "%s", lib), snprintf(s.hx.dll, sizeof s.hx.dll, "%s", dll);
	else *s.hx.dll = 0;
	s.hx.rows = rows;
	pthread_mutex_unlock(&s.lock);
}

void bcps_screen_helix_rows(uint32_t now) {
	pthread_mutex_lock(&s.lock);
	s.hx.now = now;
	pthread_mutex_unlock(&s.lock);
}

// ---- the GPU's clock
// The board's governor (cyan-skillfish-governor) lowers the clock until the GPU is at work for four fifths of the time. A game that waits
// for the GPU in the middle of its frame then misses beats of the screen with a GPU that looks idle enough. So while pictures come late,
// the governor is asked to aim lower (it lets every user do that; the highest clock stays what it is), and where that does not help, or
// is no longer needed, it gets its own aim back. BCPS_CLOCK="LO HI": its own aim (run-ps4.sh reads it, and sets it again when the game
// is gone); without it nothing is asked.
#define CLOCK_LO 0.55
#define CLOCK_HI 0.60
static struct {
	bool     said, on, up, trial, back; // BACK: a trial has just failed, and its own aim is held against it
	double   lo, hi;                   // the governor's own
	double   from, since, hold;        // of this look; of this state; no trial before
	double   late, before, tried;      // share of late pictures, running; when the trial began; in it
	double   wait, stay;               // s to the next trial, s it stays up
	uint32_t skip, n, bad;             // of the trial
	pid_t    child;
} g_clock;
static void ClockAsk(bool up, double now) {
	char lo[16], hi[16];
	snprintf(lo, sizeof lo, "%.2f", up ? CLOCK_LO : g_clock.lo), snprintf(hi, sizeof hi, "%.2f", up ? CLOCK_HI : g_clock.hi);
	char* const arg[] = {"busctl", "--system", "--timeout=2", "call", "com.cyanskillfish.Governor", "/com/cyanskillfish/Governor", "com.cyanskillfish.Governor.PerformanceMode", "SetLoadTarget", "dd", lo, hi, NULL};
	char* const env[] = {"PATH=/usr/bin:/bin", "LC_ALL=C", NULL};
	if (g_clock.child > 0) waitpid(g_clock.child, NULL, WNOHANG);
	if (posix_spawn(&g_clock.child, "/usr/bin/busctl", NULL, NULL, arg, env)) g_clock.on = false, g_clock.child = 0;
	g_clock.up = up, g_clock.since = now;
}
static void ClockLook(double now) {
	if (!g_clock.said) {
		const char* const e = getenv("BCPS_CLOCK");
		g_clock.said = true, g_clock.wait = 30, g_clock.stay = 30, g_clock.from = now;
		g_clock.on = e && sscanf(e, "%lf %lf", &g_clock.lo, &g_clock.hi) == 2 && g_clock.lo > CLOCK_LO && g_clock.hi > g_clock.lo && g_clock.hi <= 1;
	}
	if (now - g_clock.from < 2000) return;
	uint32_t k[5], usual = 1, n = 0, bad = 0;
	memcpy(k, s.look, sizeof k), memset(s.look, 0, sizeof s.look), g_clock.from = now;
	k[1] += k[0];
	for (uint32_t i = 1; i < 4; i++) n += k[i], usual = k[i] > k[usual] ? i : usual;
	for (uint32_t i = usual + 1; i < 4; i++) bad += k[i];
	const bool playing = n >= 40 && k[4] < 3; // else it loads: that says nothing
	if (playing) s.late = s.late * 0.75 + (double)bad / n * 0.25;
	if (!g_clock.on) return;
	if (g_clock.up && g_clock.trial) {
		if (g_clock.skip ? g_clock.skip-- : !playing) return;
		g_clock.n += n, g_clock.bad += bad;
		if (now - g_clock.since < 14000) return;
		const double after = g_clock.n ? (double)g_clock.bad / g_clock.n : 1;
		g_clock.trial = false;
		if (after > g_clock.before * 0.9) {
			fprintf(stderr, "[clock] a higher one does not help: %.1f %% late, %.1f %% before; again in %.0f s\n", after * 100, g_clock.before * 100, g_clock.wait);
			ClockAsk(false, now);
			g_clock.hold = now + g_clock.wait * 1000, g_clock.wait = g_clock.wait < 120 ? g_clock.wait * 2 : g_clock.wait, g_clock.late = 0;
			g_clock.back = true, g_clock.tried = after, g_clock.skip = 1, g_clock.n = g_clock.bad = 0;
		} else g_clock.wait = 30;
		return;
	}
	if (g_clock.up) {
		if (now - g_clock.since < g_clock.stay * 1000) return;
		ClockAsk(false, now), g_clock.late = 0;
		return;
	}
	if (!playing) return;
	// The player had turned to more than there was before the trial, and it was judged by that: 4.4 % late before, 17.8 % in it, and 46 % a
	// minute later with the lower clock (Horizon, 4100 draws; 24.3 ms a frame against 23.0). So the time behind it is looked at as well.
	if (g_clock.back) {
		if (g_clock.skip) { g_clock.skip--; return; }
		g_clock.n += n, g_clock.bad += bad;
		if (now - g_clock.since < 14000) return;
		const double low = g_clock.n ? (double)g_clock.bad / g_clock.n : 0;
		g_clock.back = false;
		if (low > 0.01 && g_clock.tried < low * 0.9) {
			fprintf(stderr, "[clock] it did help: %.1f %% late with it, %.1f %% without\n", g_clock.tried * 100, low * 100);
			g_clock.wait = 30, g_clock.stay = 60, g_clock.hold = 0;
			ClockAsk(true, now);
			return;
		}
	}
	g_clock.late = g_clock.late * 0.75 + (double)bad / n * 0.25;
	if (g_clock.late < 0.01 || now < g_clock.hold || HxClock() > 0.97) return;
	g_clock.stay = g_clock.since && now - g_clock.since < 40000 ? (g_clock.stay < 600 ? g_clock.stay * 2 : g_clock.stay) : 30;
	g_clock.before = g_clock.late, g_clock.trial = true, g_clock.skip = 1, g_clock.n = g_clock.bad = 0;
	fprintf(stderr, "[clock] %.1f %% of the pictures come late: the GPU is asked for a higher one\n", g_clock.late * 100);
	ClockAsk(true, now);
}

// ---- the console's beat after the screen's
// The console's own clock ticks 60 times a second, the screen's nearly so: the one slides along the other, and for minutes on end the game's
// pictures reach the X server just when it picks the next one for the screen. Then one comes too late by a hair and the next overtakes it: a
// hitch in a game that draws perfectly evenly (Bloodborne 1.3 % of its pictures, Until Dawn 3.6 %). So the ticks are moved, by a tenth of a
// millisecond at most each time, until the pictures arrive with some time to spare, and stay there.
// AHEAD: how long before the beat that shows it a picture is sent. LEAST: the shortest that was ever enough. LOW, HIGH: 5 and 95 of a
// hundred lie above. Only for screens whose beats fit into 1/60 s.
static struct {
	double   least, low, high, mid, shift; // ms
	double   sent[16], x[16];
	uint32_t n, lost, taken;
	bool     on;
} g_beat;
static double BeatFold(double x) { // the beat nearest to the usual one
	while (x - g_beat.mid > s.beat / 2) x -= s.beat;
	while (g_beat.mid - x > s.beat / 2) x += s.beat;
	return x;
}
static void BeatSent(uint32_t serial) { g_beat.sent[serial % 16] = Now(); }
static void BeatSeen(uint32_t serial, double at, bool skipped) { // AT: of the last beat that showed one
	static int off = -1;
	if (off < 0) off = getenv("BCPS_SCREEN_LOCK") && *getenv("BCPS_SCREEN_LOCK") == '0';
	const double each = 1000. / 60, k = floor(each / s.beat + 0.5);
	if (off || k < 1 || fabs(k * s.beat - each) > 0.05 || s.serial - serial >= 16 || !at || s.aim) { g_beat.shift = 0; return; } // AIM: pictures are sent for a beat of their own
	const double ahead = at - g_beat.sent[serial % 16];
	if (!skipped && (ahead < 0 || ahead > 100)) return;
	if (!g_beat.on) {
		if (skipped) return;
		g_beat.on = true, g_beat.n = 0, g_beat.least = g_beat.mid = ahead, g_beat.low = ahead - 0.5, g_beat.high = ahead + 0.5;
	}
	const double x = BeatFold(ahead);
	if (!skipped) {
		if (ahead < g_beat.least) g_beat.least = ahead;
	} else {
		g_beat.lost++;
		if (x < g_beat.mid && x > g_beat.least) g_beat.least += x - g_beat.least < 0.25 ? x - g_beat.least : 0.25; // it was not enough this time
	}
	const double v = g_beat.n < 60 ? 0.4 : 0.1; // ms, towards the one side 19 times as fast as towards the other
	g_beat.low += x < g_beat.low ? -v * 0.95 : v * 0.05, g_beat.high += x > g_beat.high ? v * 0.95 : -v * 0.05;
	if (g_beat.high < g_beat.low + 0.2) g_beat.high = g_beat.low + 0.2;
	g_beat.mid = (g_beat.low + g_beat.high) / 2;
	const double spare = s.beat * 0.15, wide = g_beat.high - g_beat.low; // 2.5 ms at 60 Hz
	if (++g_beat.n < 30 || wide > s.beat * 0.85) { g_beat.shift = 0; return; } // all over the place: a screen of another rate, or no even game
	double       much = wide + 2 * spare < s.beat ? g_beat.low - (g_beat.least + spare) : g_beat.mid - (g_beat.least + s.beat / 2);
	g_beat.shift = much > 4 ? 0.1 : much < -4 ? -0.1 : fabs(much) < 0.3 ? 0 : much / 40; // later ticks: less time ahead
}
double bcps_screen_shift(void) { // from the thread that shows
	const double by = g_beat.shift;
	if (!by) return 0;
	g_beat.shift = 0, g_beat.taken++; // once for each picture seen; what is known moves along
	g_beat.low -= by, g_beat.high -= by, g_beat.mid -= by;
	return by;
}

// ---- the X server's side
static void Drain(xcb_generic_event_t* g) {
	const xcb_present_generic_event_t* e = (const xcb_present_generic_event_t*)g;
	if (e->evtype == XCB_PRESENT_EVENT_IDLE_NOTIFY) {
		const xcb_present_idle_notify_event_t* i = (const xcb_present_idle_notify_event_t*)g;
		for (int k = 0; k < SCREENS; k++)
			if (s.screen[k].pixmap == i->pixmap && s.screen[k].serial == i->serial) s.screen[k].busy = false;
	} else if (e->evtype == XCB_PRESENT_EVENT_COMPLETE_NOTIFY) {
		const xcb_present_complete_notify_event_t* i = (const xcb_present_complete_notify_event_t*)g;
		if (i->kind == XCB_PRESENT_COMPLETE_KIND_PIXMAP) {
			const double at = (double)i->ust / 1e3;
			static int beats = -1;
			if (beats < 0) beats = getenv("BCPS_SCREEN_BEATS") != NULL;
			if (beats) fprintf(stderr, "[screen] beat %llu at %.2f, picture %u, mode %d, sent %.2f, now %.2f; ahead %.2f to %.2f, least %.2f, shift %.3f\n", (unsigned long long)i->msc, at, i->serial, i->mode, g_beat.sent[i->serial % 16], Now(), g_beat.low, g_beat.high, g_beat.least, g_beat.shift);
			if (i->mode != XCB_PRESENT_COMPLETE_MODE_SKIP && at - s.at < 1000) { // by the clock: the count does not go on by itself
				const uint32_t k = (uint32_t)((at - s.at) / (s.beat > 4 ? s.beat : 1000. / 60) + 0.5);
				s.gap[k < 4 ? k : 4]++, s.look[k < 4 ? k : 4]++;
			}
			if (i->mode != XCB_PRESENT_COMPLETE_MODE_SKIP) s.at = at; else s.skipped++;
			BeatSeen(i->serial, s.at, i->mode == XCB_PRESENT_COMPLETE_MODE_SKIP);
			s.msc = i->msc;
		}
		if (i->mode == XCB_PRESENT_COMPLETE_MODE_COPY || i->mode == XCB_PRESENT_COMPLETE_MODE_SUBOPTIMAL_COPY) s.st.copied++;
	}
	free(g);
}
static Screen* FreeScreen(const Screen* but) { // waits up to 12 ms: a window that is not shown must not hold the game up
	const double t0 = Now();
	for (;;) {
		xcb_generic_event_t* g;
		while ((g = xcb_poll_for_special_event(s.x, s.ev))) Drain(g);
		Screen* best = NULL;
		for (int i = 0; i < SCREENS; i++)
			if (s.screen[i].bo.handle && !s.screen[i].busy && &s.screen[i] != but && (!best || s.screen[i].serial < best->serial)) best = &s.screen[i];
		const double left = 12 - (Now() - t0);
		if (best || left <= 0 || xcb_connection_has_error(s.x)) return best;
		struct pollfd p = {.fd = xcb_get_file_descriptor(s.x), .events = POLLIN};
		(void)poll(&p, 1, left < 2 ? 2 : (int)left);
	}
}
// gamescope can hand our picture to the display as it is while nothing lies over it. The display reads only from its own 512 MB, a picture in one
// piece of 32 MB, and during a game there is none to be had: the tables of the game's memory lie all over the place and cannot be moved. "Failed
// to pin framebuffer with error -12", and gamescope ends, with Steam and the game: when the performance overlay went off after a minute, or, with
// our pictures safe there from the start, for one of its own that Steam's menu had pushed out meanwhile. Where it goes well, a picture in ordinary
// memory is copied there and back for every frame, 3.7 GB a second. So gamescope is asked to put the frames together itself for as long as a game
// runs, as it does under the overlay: about 2 ms of the GPU, and its own pictures stay in use and in place. The starter takes the word back when
// the game is gone: before that its last picture would go to the display after all. BCPS_SCREEN_DIRECT=1: gamescope's own choice.
static struct {
	xcb_connection_t* x;
	xcb_window_t      root;
	xcb_atom_t        atom; // 0: no gamescope
} g_compose;
static void ComposeSet(void) {
	const uint32_t on = 1;
	xcb_change_property(g_compose.x, XCB_PROP_MODE_REPLACE, g_compose.root, g_compose.atom, XCB_ATOM_CARDINAL, 32, 1, &on);
	free(xcb_get_input_focus_reply(g_compose.x, xcb_get_input_focus(g_compose.x), NULL)); // it has it before the next picture
}
static void ComposeStart(void) {
	static const char name[] = "GAMESCOPE_COMPOSITE_FORCE";
	const char *d = getenv("BCCS_ROOT_DISPLAY"), *own = getenv("BCPS_SCREEN_DIRECT");
	if (g_compose.x || (own && *own == '1')) return;
	g_compose.x = xcb_connect(d && *d ? d : ":0", NULL); // gamescope's first X server: there it listens
	if (xcb_connection_has_error(g_compose.x)) return;
	g_compose.root = xcb_setup_roots_iterator(xcb_get_setup(g_compose.x)).data->root;
	xcb_intern_atom_reply_t* a = xcb_intern_atom_reply(g_compose.x, xcb_intern_atom(g_compose.x, 1, sizeof name - 1, name), NULL);
	g_compose.atom = a ? a->atom : 0;
	free(a);
	if (!g_compose.atom) return;
	const uint32_t mask = XCB_EVENT_MASK_PROPERTY_CHANGE;
	xcb_change_window_attributes(g_compose.x, g_compose.root, XCB_CW_EVENT_MASK, &mask);
	ComposeSet();
	fprintf(stderr, "[screen] gamescope puts the frames together\n");
}
static void Compose(void) { // Steam writes the same word when its settings change
	if (!g_compose.atom || xcb_connection_has_error(g_compose.x)) return;
	bool look = false;
	for (xcb_generic_event_t* e; (e = xcb_poll_for_event(g_compose.x)); free(e))
		look |= (e->response_type & 127) == XCB_PROPERTY_NOTIFY && ((xcb_property_notify_event_t*)e)->atom == g_compose.atom;
	if (!look) return;
	xcb_get_property_reply_t* p = xcb_get_property_reply(g_compose.x, xcb_get_property(g_compose.x, 0, g_compose.root, g_compose.atom, XCB_ATOM_CARDINAL, 0, 1), NULL);
	const bool on = p && xcb_get_property_value_length(p) >= 4 && *(uint32_t*)xcb_get_property_value(p);
	free(p);
	if (!on) ComposeSet();
}
static void DropScreens(void) {
	for (int i = 0; i < SCREENS; i++) {
		if (s.screen[i].pixmap) xcb_free_pixmap(s.x, s.screen[i].pixmap);
		GpuFree(&s.screen[i].bo);
		memset(&s.screen[i], 0, sizeof s.screen[i]);
	}
	s.w = s.h = 0;
	s.last = NULL, s.under[2] = 0;
	GpuFree(&s.keep);
}
static int Screens(uint32_t w, uint32_t h) {
	if (s.w == w && s.h == h && (s.screens == SCREENS || !*s.hx.frames)) return 0;
	DropScreens();
	uint64_t mod = 0;
	const char* e = getenv("BCPS_SCREEN_LINEAR"); // 1: rows, for a comparison
	xcb_dri3_get_supported_modifiers_reply_t* m = e && *e == '1' ? NULL : xcb_dri3_get_supported_modifiers_reply(s.x, xcb_dri3_get_supported_modifiers(s.x, s.window, s.depth, 32), NULL);
	for (int k = 0; m && k < 2; k++) {
		const uint64_t* v = k ? xcb_dri3_get_supported_modifiers_screen_modifiers(m) : xcb_dri3_get_supported_modifiers_window_modifiers(m);
		const uint32_t n = k ? m->num_screen_modifiers : m->num_window_modifiers;
		for (uint32_t i = 0; i < n && !mod; i++)
			if (v[i] >> 56 == 2 && (v[i] >> 8 & 31) == TILED && !(v[i] >> 13 & 1)) mod = v[i];
	}
	free(m);
	s.sw = mod ? TILED : 0, s.modifier = mod;
	s.pitch = mod ? (w + 127) & ~127u : (w + 63) & ~63u;
	const uint64_t size = (uint64_t)s.pitch * (mod ? (h + 127) & ~127u : h) * 4;
	s.screens = *s.hx.frames ? SCREENS : 4;
	// Not in the 512 MB of the display: gamescope draws them into pictures of its own (Compose). BCPS_SCREEN_VRAM=1: there.
	const char* const where = getenv("BCPS_SCREEN_VRAM");
	const bool        vram = where && *where == '1';
	for (uint32_t i = 0; i < s.screens; i++) {
		Screen* o = &s.screen[i];
		const uint64_t va = VA_SCREEN + (uint64_t)i * 0x10000000ull;
		if ((!vram || GpuMake(&o->bo, size, va, GPU_VRAM, false)) && GpuMake(&o->bo, size, va, GPU_GTT_WC, false)) return DropScreens(), -1;
		struct drm_prime_handle p = {.handle = o->bo.handle, .flags = DRM_CLOEXEC | DRM_RDWR, .fd = -1};
		const int r = GpuIo(DRM_IOCTL_PRIME_HANDLE_TO_FD, &p);
		if (r) return DropScreens(), Say("no dma-buf: %s", strerror(-r));
		o->pixmap = xcb_generate_id(s.x);
		const int32_t fd = p.fd;
		xcb_generic_error_t* x = xcb_request_check(s.x, xcb_dri3_pixmap_from_buffers_checked(s.x, o->pixmap, s.window, 1, (uint16_t)w, (uint16_t)h, s.pitch * 4, 0, 0, 0, 0, 0, 0, 0, s.depth, 32, mod, &fd));
		if (x) {
			const int code = x->error_code;
			free(x), o->pixmap = 0;
			return DropScreens(), Say("the X server does not take a %ux%u buffer (error %d)", w, h, code);
		}
	}
	s.w = w, s.h = h;
	fprintf(stderr, "[screen] %ux%u, %u buffers, %s\n", w, h, s.screens, mod ? "tiled" : "rows");
	return 0;
}

static int OpenAll(const char* display, uint32_t window) {
	if (GpuOpen()) return -1;
	for (int i = 0; i < P_N; i++)
		if (GpuProgram(&prog[i])) return -1;
	s.x = xcb_connect(display, NULL);
	if (xcb_connection_has_error(s.x)) return Say("no X server at %s", display ? display : getenv("DISPLAY") ? getenv("DISPLAY") : "(no DISPLAY)");
	const xcb_query_extension_reply_t *d = xcb_get_extension_data(s.x, &xcb_dri3_id), *p = xcb_get_extension_data(s.x, &xcb_present_id);
	if (!d || !d->present || !p || !p->present) return Say("the X server has no DRI3 or no Present");
	xcb_dri3_query_version_reply_t* v = xcb_dri3_query_version_reply(s.x, xcb_dri3_query_version(s.x, 1, 2), NULL);
	const bool old = !v || (v->major_version == 1 && v->minor_version < 2);
	free(v);
	free(xcb_present_query_version_reply(s.x, xcb_present_query_version(s.x, 1, 2), NULL));
	if (old) return Say("the X server's DRI3 is older than 1.2");
	s.window = window;
	ComposeStart();
	xcb_get_geometry_reply_t* g = xcb_get_geometry_reply(s.x, xcb_get_geometry(s.x, window), NULL);
	if (!g) return Say("no window %#x", window);
	s.depth = g->depth;
	free(g);
	s.eid = xcb_generate_id(s.x);
	s.ev = xcb_register_for_special_xge(s.x, &xcb_present_id, s.eid, NULL);
	xcb_present_select_input(s.x, s.eid, window, XCB_PRESENT_EVENT_MASK_IDLE_NOTIFY | XCB_PRESENT_EVENT_MASK_COMPLETE_NOTIFY);
	xcb_flush(s.x);
	const char *u = getenv("BCPS_UPSCALE"), *h = getenv("BCPS_UPSCALE_SHARP"); // stops below the sharpest: 0 much, 2 little
	s.upscale = !(u && *u == '0');
	s.rows = getenv("BCPS_SCREEN_ROWS") ? (uint32_t)atoi(getenv("BCPS_SCREEN_ROWS")) : 0;
	s.beat = 1000.0 / 60;
	memset(&g_beat, 0, sizeof g_beat);
	s.sharp = exp2f(-(h && *h ? strtof(h, NULL) : 0.4f));
	return 0;
}
static void CloseAll(void) {
	HxStop();
	if (s.x && !xcb_connection_has_error(s.x)) DropScreens();
	else
		for (int i = 0; i < SCREENS; i++) GpuFree(&s.screen[i].bo);
	for (int i = 0; i < PICS; i++) DropPic(&s.pic[i]);
	for (uint32_t i = 0; i < s.nshared; i++) {
		struct drm_gem_close c = {.handle = s.shared[i]};
		(void)GpuIo(DRM_IOCTL_GEM_CLOSE, &c);
	}
	GpuFree(&s.mid), GpuFree(&s.small), GpuFree(&s.over), GpuFree(&s.read), GpuFree(&s.cpu), GpuFree(&s.keep);
	if (s.x) {
		if (s.ev) xcb_unregister_for_special_event(s.x, s.ev);
		xcb_disconnect(s.x);
	}
	if (g_compose.x) xcb_disconnect(g_compose.x);
	memset(&g_compose, 0, sizeof g_compose);
	GpuClose();
	for (int i = 0; i < P_N; i++) prog[i].va = 0;
	const pthread_mutex_t l = s.lock;
	memset(&s, 0, sizeof s);
	s.lock = l;
}
int bcps_screen_open(const char* display, uint32_t window, char* err, size_t errlen) {
	pthread_mutex_lock(&s.lock);
	int r = 0;
	if (!s.open) {
		r = OpenAll(display, window);
		if (r) CloseAll();
		else s.open = true;
	}
	if (r && err) snprintf(err, errlen, "the screen cannot be reached, see [screen] above");
	pthread_mutex_unlock(&s.lock);
	return r;
}
void bcps_screen_close(void) {
	pthread_mutex_lock(&s.lock);
	if (g_clock.up) ClockAsk(false, Now());
	CloseAll();
	pthread_mutex_unlock(&s.lock);
}
void bcps_screen_on_sent(void (*f)(void)) { GpuSent = f; }
void bcps_screen_upscale(bool on, float soft) {
	pthread_mutex_lock(&s.lock);
	s.upscale = on, s.sharp = soft < 0 ? 0 : exp2f(-soft);
	pthread_mutex_unlock(&s.lock);
}
bool bcps_screen_has(uint64_t uid) {
	for (int i = 0; uid && i < PICS; i++) {
		if (__atomic_load_n(&g_have[i].known, __ATOMIC_SEQ_CST) != uid) continue;
		__atomic_store_n(&g_have[i].asked, uid, __ATOMIC_SEQ_CST); // not given back before it is shown
		return __atomic_load_n(&g_have[i].known, __ATOMIC_SEQ_CST) == uid;
	}
	return false;
}
int bcps_screen_import(uint64_t uid, int dmabuf) {
	pthread_mutex_lock(&s.lock);
	const int r = Import(uid, dmabuf);
	pthread_mutex_unlock(&s.lock);
	return r;
}
int bcps_screen_import_pieces(uint64_t uid, const BcpsScreenPiece* piece, int n) {
	pthread_mutex_lock(&s.lock);
	const int r = ImportPieces(uid, piece, n);
	pthread_mutex_unlock(&s.lock);
	return r;
}
void bcps_screen_forget(uint64_t uid) {
	pthread_mutex_lock(&s.lock);
	Pic* const p = Find(uid);
	if (p) DropPic(p); // nothing runs on the GPU between two calls
	pthread_mutex_unlock(&s.lock);
}
void bcps_screen_stat(BcpsScreenStat* st) {
	pthread_mutex_lock(&s.lock);
	*st = s.st, st->w = s.w, st->h = s.h, st->sw_mode = s.sw;
	if (s.n) st->gpu_ms = s.gpu / s.n, st->wait_ms = s.wait / s.n; // since the last line in the log
	pthread_mutex_unlock(&s.lock);
}

// IMG, 4 bytes a texel, as rows into the buffer for reading: a pass of its own.
static int Rows(const Img* img, const BcpsScreenPic* pic, uint32_t w, uint32_t h, Img* out) {
	const uint32_t pitch = (w + 63) & ~63u;
	if (AtLeast(&s.read, (uint64_t)pitch * h * 4, VA_READ, GPU_GTT)) return -1;
	*out = (Img){&s.read, pitch, h, 0, BCPS_SCREEN_RGBA8};
	Par k = {.rect = {0, 0, (int32_t)w, (int32_t)h}, .size = {w, h, 0, 0}};
	Uv(img, w, h, k.uv, 0.5f);
	if (pic) Colours(pic, &k);
	Pass(P_SHOW, img, out, NULL, &k, w, h);
	return 0;
}
static void CopyOut(uint32_t w, uint32_t h, uint8_t* out) {
	for (uint32_t y = 0; y < h; y++) memcpy(out + (size_t)y * w * 4, s.read.cpu + (size_t)y * ((w + 63) & ~63u) * 4, (size_t)w * 4);
}
int bcps_screen_read(const BcpsScreenPic* pic, uint8_t* out) {
	pthread_mutex_lock(&s.lock);
	Img in, rows;
	int r = -1;
	if (s.open && Source(pic, &in)) {
		GpuBegin();
		if (!Rows(&in, pic, pic->w, pic->h, &rows) && !GpuEnd()) CopyOut(pic->w, pic->h, out), r = 0;
	}
	pthread_mutex_unlock(&s.lock);
	return r;
}
int bcps_screen_bc7(const void* blocks, uint32_t w, uint32_t h, uint32_t out_w, uint32_t out_h, uint8_t* out) {
	const uint32_t row = (w + 3) / 4 * 16, pitch = (row + 255) & ~255u, rows = (h + 3) / 4, op = (out_w + 63) & ~63u;
	pthread_mutex_lock(&s.lock);
	int r = !s.open || !w || !h || !out_w || !out_h || w > 8192 || h > 8192 || out_w > 8192 || out_h > 8192 || AtLeast(&s.cpu, (uint64_t)pitch * rows, VA_CPU, GPU_GTT_WC) || AtLeast(&s.read, (uint64_t)op * out_h * 4, VA_READ, GPU_GTT) ? -1 : 0;
	s.cpu_uid = 0;
	for (uint32_t y = 0; !r && y < rows; y++) memcpy(s.cpu.cpu + (size_t)y * pitch, (const uint8_t*)blocks + (size_t)y * row, row);
	for (int a = 0; !r && a < 2; a++) { // the colours, then the alpha: the program that enlarges writes no alpha
		const Img in = {&s.cpu, pitch / 4, rows * 4, 0, a ? G_BC7_A : G_BC7}, to = {&s.read, op, out_h, 0, BCPS_SCREEN_RGBA8};
		Par k = {.rect = {0, 0, (int32_t)out_w, (int32_t)out_h}, .size = {out_w, out_h, 0, 0}};
		Uv(&in, w, h, k.uv, 0.5f);
		GpuBegin();
		Pass(P_SHOW, &in, &to, NULL, &k, out_w, out_h);
		if ((r = GpuEnd())) break;
		for (uint32_t y = 0; y < out_h; y++) {
			const uint32_t* from = (const uint32_t*)s.read.cpu + (size_t)y * op;
			uint32_t*       o = (uint32_t*)out + (size_t)y * out_w;
			for (uint32_t x = 0; x < out_w; x++) o[x] = a ? (o[x] & 0xffffff) | from[x] << 24 : from[x];
		}
	}
	pthread_mutex_unlock(&s.lock);
	return r;
}

// A rectangle of one picture of the screen's size into another, texel by texel.
static void Part(const Img* from, const Img* to, const uint32_t r[4]) {
	const Par k = {.rect = {(int32_t)r[0], (int32_t)r[1], (int32_t)r[2], (int32_t)r[3]}, .size = {s.w, s.h, 1, 0}};
	Pass(P_PART, from, to, NULL, &k, r[2], r[3]);
}
static bool Keep(Img* k) { // what is under the windows; of the screen's size, but only their rectangle is ever touched
	if (!s.keep.handle && GpuMake(&s.keep, s.screen[0].bo.size, VA_KEEP, GPU_GTT_WC, false)) return false;
	*k = (Img){&s.keep, s.pitch, s.h, s.sw, BCPS_SCREEN_BGRA8};
	return true;
}
// For finding out: BCPS_SCREEN_DIM=PERCENT tells of every picture that is so much darker or brighter than those before and after it.
static Bo  g_dim;
static int DimWant(void) {
	static int want = -1;
	if (want < 0) want = getenv("BCPS_SCREEN_DIM") ? atoi(getenv("BCPS_SCREEN_DIM")) : 0;
	return want;
}
static void DimDraw(const BcpsScreenPic* pic, const Img* in) {
	if (!DimWant() || (!g_dim.handle && GpuMake(&g_dim, 64 * 36 * 4, VA_DIM, GPU_GTT, true))) return;
	const Img small = {&g_dim, 64, 36, 0, BCPS_SCREEN_RGBA8};
	Par k = {.rect = {0, 0, 64, 36}, .size = {64, 36, 1, 0}};
	Uv(in, pic->w, pic->h, k.uv, 0.5f);
	Colours(pic, &k);
	Pass(P_SHOW, in, &small, NULL, &k, 64, 36);
}
static void DimLook(const BcpsScreenPic* pic) {
	static double   v[3];
	static uint32_t token[3];
	static uint64_t n, odd;
	if (!DimWant() || !g_dim.cpu) return;
	uint64_t sum = 0;
	for (int i = 0; i < 64 * 36 * 4; i++) sum += i % 4 < 3 ? g_dim.cpu[i] : 0;
	v[0] = v[1], v[1] = v[2], v[2] = (double)sum / (64 * 36 * 3), token[0] = token[1], token[1] = token[2], token[2] = pic->token;
	const double by = v[1] * DimWant() / 100 + 0.2, a = v[1] - v[0], b = v[1] - v[2];
	if (++n > 3 && ((a > by && b > by) || (a < -by && b < -by))) fprintf(stderr, "[screen] DIM %llu of %llu: picture %u has %.1f, before %.1f, after %.1f\n", (unsigned long long)++odd, (unsigned long long)n, token[1], v[1], v[0], v[2]);
}
static void Send(Screen* o, uint64_t beat) { // to be shown at BEAT, 0: the next one
	o->busy = true, o->serial = ++s.serial;
	BeatSent(o->serial);
	xcb_present_pixmap(s.x, s.window, o->pixmap, o->serial, 0, 0, 0, 0, 0, 0, 0, XCB_PRESENT_OPTION_NONE, beat, 0, 0, 0, NULL);
}
static int Show(const BcpsScreenPic* pic, bool again, uint32_t w, uint32_t h, const BcpsScreenOver* over, uint8_t* grab) {
	if (!s.open || !w || !h || w > 8192 || h > 8192 || Screens(w, h)) return -1;
	Compose();
	s.use++;
	const double t0 = Now();
	if (again && !s.last) again = false; // nothing yet, or the window has another size: black
	Screen* const from = again ? s.last : NULL;
	Screen* o = FreeScreen(from);
	const double t1 = Now();
	if (xcb_connection_has_error(s.x)) return Say("the X server is gone");
	if (!o) return s.st.dropped++, 0;
	Img in = {0}, rows, mid, keep;
	const Img to = {&o->bo, s.pitch, h, s.sw, BCPS_SCREEN_BGRA8};
	const bool any = !again && Source(pic, &in);
	Par k = {.size = {w, h, 1, 0}};
	uint32_t rw = w, rh = h;
	if (any) { // as large as fits, its proportions kept (a difference below one texel in 200 is none)
		const uint64_t a = (uint64_t)pic->w * h, b = (uint64_t)pic->h * w;
		if (a > b + b / 200) rh = (uint32_t)(((uint64_t)w * pic->h + pic->w / 2) / pic->w);
		else if (b > a + a / 200) rw = (uint32_t)(((uint64_t)h * pic->w + pic->h / 2) / pic->h);
		k.rect[0] = (int32_t)(w - rw) / 2, k.rect[1] = (int32_t)(h - rh) / 2, k.rect[2] = (int32_t)rw, k.rect[3] = (int32_t)rh;
		Uv(&in, pic->w, pic->h, k.uv, 0.5f);
		Colours(pic, &k);
	}
	bool fsr = any && s.upscale && pic->colour == BCPS_SCREEN_SRGB && rw > pic->w && rh > pic->h;
	const bool     less = any && s.rows > pic->h && s.rows < rh; // FSR 1 makes FW x FH, a plain enlargement the rest
	const uint32_t fh = less ? s.rows : rh, fw = less ? (uint32_t)((uint64_t)rw * fh / rh) : rw, mp = (fw + 127) & ~127u, mh = (fh + 127) & ~127u;
	if (fsr && (s.mid_w != mp || s.mid_h != mh)) {
		GpuFree(&s.mid);
		s.mid_w = s.mid_h = 0;
		if (GpuMake(&s.mid, (uint64_t)mp * mh * 4, VA_MID, GPU_GTT_WC, false)) fsr = false;
		else s.mid_w = mp, s.mid_h = mh;
	}
	if (fsr && less && (s.small_w != mp || s.small_h != mh)) {
		GpuFree(&s.small);
		s.small_w = s.small_h = 0;
		if (GpuMake(&s.small, (uint64_t)mp * mh * 4, VA_SMALL, GPU_GTT_WC, false)) fsr = false;
		else s.small_w = mp, s.small_h = mh;
	}
	const bool ready = any && pic->scene && pic->colour == BCPS_SCREEN_SRGB && rw == w && rh == h && HxReady(pic, rw, rh, fsr), hx = ready && s.hx.in.dll;
	// Frame generation makes a picture out of two that follow each other, and costs as much for the first as for the second. Where the game leaves out every third or fourth beat
	// it gets only the frames before and after such a gap: the gaps come at regular distances.
	const uint32_t gap = ready && s.hx.came ? (uint32_t)((t0 - s.hx.came) / s.beat + 0.5) : 0;
	if (gap >= 2) s.hx.period = s.hx.since + 1, s.hx.since = 0;
	else s.hx.since++;
	if (ready && getenv("BCPS_SCREEN_BEATS")) { // how far the camera turned, in pixels of the middle of the picture: even per beat, or does the game move by the length of its last frame?
		const float *m = pic->scene->reproj, z = pic->scene->inverted ? 1e-6f : 1 - 1e-6f, e = m[12 + 2] * z + m[12 + 3];
		fprintf(stderr, "[frames] gap %u turned %.2f %.2f\n", gap, (m[2] * z + m[3]) / e * 0.5f * (float)pic->w, (m[4 + 2] * z + m[4 + 3]) / e * 0.5f * (float)pic->h);
	}
	const bool now = gap >= 2 && gap <= 4, next = s.hx.period && s.hx.since + 1 == s.hx.period;
	Screen*    between = ready && s.hx.fg && (now || next) ? FreeScreen(o) : NULL;
	GpuBegin();
	bool done = false;
	if (hx && !(done = HxShow(pic, &in, &to, t0))) GpuBegin(); // what was written is thrown away
	if (between && !done && !HxShow(pic, &in, NULL, t0)) between = NULL, GpuBegin();
	if (done) {
	} else if (from) {
		const Img f = {&from->bo, s.pitch, h, s.sw, BCPS_SCREEN_BGRA8};
		Part(&f, &to, (uint32_t[]){0, 0, w, h});
		if (s.under[2] && Keep(&keep)) Part(&keep, &to, s.under);
	} else if (fsr) { // what FsrEasuCon and FsrRcasCon of ffx_fsr1.h compute
		mid = (Img){&s.mid, mp, mh, TILED, BCPS_SCREEN_RGBA8};
		const float iw = 1.0f / (float)in.w, ih = 1.0f / (float)in.h, sx = (float)pic->w / (float)fw, sy = (float)pic->h / (float)fh;
		Par e = {.c = {F(sx), F(sy), F(0.5f * sx - 0.5f), F(0.5f * sy - 0.5f), F(iw), F(ih), F(iw), F(-ih), F(-iw), F(2 * ih), F(iw), F(2 * ih), 0, F(4 * ih)}, .size = {fw, fh, 0, 0}};
		Uv(&in, pic->w, pic->h, e.uv, 0.502f);
		Pass(P_EASU, &in, &mid, NULL, &e, fw, fh);
		const uint32_t fb = F(s.sharp), hb = s.sharp > 0 ? ((fb >> 13 & 0x3ff) | ((fb >> 23 & 0xff) - 112) << 10) : 0; // its half in both halves
		k.c[0] = fb, k.c[1] = hb | hb << 16;
		if (less) {
			const Img small = {&s.small, mp, mh, TILED, BCPS_SCREEN_RGBA8};
			Par       q = k, z = {.rect = {k.rect[0], k.rect[1], k.rect[2], k.rect[3]}, .size = {w, h, 1, 0}};
			q.rect[0] = q.rect[1] = 0, q.rect[2] = (int32_t)fw, q.rect[3] = (int32_t)fh, q.size[0] = fw, q.size[1] = fh, q.size[2] = 0, z.c[8] = F(1.0f);
			Pass(P_RCAS, &mid, &small, NULL, &q, fw, fh);
			Uv(&small, fw, fh, z.uv, 0.5f);
			Pass(P_SHOW, &small, &to, NULL, &z, w, h);
		} else Pass(P_RCAS, &mid, &to, NULL, &k, w, h);
	} else Pass(P_SHOW, any ? &in : &to, &to, NULL, &k, w, h);
	s.under[2] = 0;
	const bool windows = over && over->px && over->w && over->h && over->x + over->w <= w && over->y + over->h <= h;
	if (windows && Keep(&keep)) s.under[0] = over->x, s.under[1] = over->y, s.under[2] = over->w, s.under[3] = over->h, Part(&to, &keep, s.under);
	if (windows && s.over.size < (uint64_t)w * h * 4) s.over_uid = 0;
	if (windows && !AtLeast(&s.over, (uint64_t)w * h * 4, VA_OVER, GPU_GTT_WC)) {
		if (!over->uid || over->uid != s.over_uid) for (uint32_t y = 0; y < over->h; y++) memcpy(s.over.cpu + (size_t)y * over->w * 4, over->px + (size_t)(over->y + y) * over->pitch + over->x, (size_t)over->w * 4);
		s.over_uid = over->uid;
		const Par v = {.c = {over->w}, .rect = {(int32_t)over->x, (int32_t)over->y, (int32_t)over->w, (int32_t)over->h}, .size = {w, h, 1, 0}};
		Pass(P_OVER, NULL, &to, &s.over, &v, over->w, over->h);
	}
	if (any) DimDraw(pic, &in);
	if (between) {
		const Img made = {&between->bo, s.pitch, h, s.sw, G_RGBA8};
		GpuMark(3);
		if (!FgMake(pic, &to, &made, t0)) { // without it from now on; this picture's commands are gone
			fg_destroy(s.hx.fg), s.hx.fg = NULL;
			GpuBegin();
			return s.st.dropped++, 0;
		}
		GpuMark(4);
	}
	const bool read = grab && !Rows(&to, NULL, w, h, &rows);
	double ms = 0;
	if (GpuEnd()) return -1;
	ms = GpuMs(0, 7);
	if (between) s.fg_ms += GpuMs(3, 4), s.fg_n++;
	if (any) DimLook(pic);
	if (read) CopyOut(w, h, grab);
	s.last = o;
	if ((between || s.aim) && s.msc) { // the made one, and this one a count later; one picture may still be waiting, more is a delay the player feels
		xcb_generic_event_t* g;
		while ((g = xcb_poll_for_special_event(s.x, s.ev))) Drain(g);
		const uint64_t waiting = s.aim > s.msc ? s.aim - s.msc : 0, first = s.msc + waiting + 1;
		const bool     fill = between && now && !s.hx.idle && !s.hx.reset && waiting < 2;
		if (fill) Send(between, first), s.st.made++;
		static int only = -1; // BCPS_FRAMES_ONLY=1: the made ones alone, to look at them
		if (only < 0) only = getenv("BCPS_FRAMES_ONLY") != NULL;
		if (!only || !fill) Send(o, waiting || fill ? first + fill : 0);
		s.aim = waiting || fill ? first + (fill && !only) : 0;
	} else Send(o, 0);
	if (ready) s.hx.came = t0, s.hx.idle = !between;
	xcb_flush(s.x);
	s.st.shown++, s.st.upscaled = fsr, s.st.helix = done, s.st.makes = ready && s.hx.fg;
	s.gpu += ms, s.wait += t1 - t0, s.n++;
	ClockLook(t0);
	if (t0 - s.said > 10000) {
		s.st.gpu_ms = s.gpu / s.n, s.st.wait_ms = s.wait / s.n;
		if (any) fprintf(stderr, "[screen] %s, %ux%u to %ux%u%s, GPU %.2f ms, waited %.2f ms for a buffer; %llu shown, %llu left out, %llu copied\n", done ? "HelixSR" : fsr ? "FSR 1" : "plain", pic->w, pic->h, done || !fsr ? rw : fw, done || !fsr ? rh : fh, fsr && !done && less ? ", enlarged" : "", s.st.gpu_ms, s.st.wait_ms,
		                 (unsigned long long)s.st.shown, (unsigned long long)s.st.dropped, (unsigned long long)s.st.copied);
		if (any) fprintf(stderr, "[beats] from one picture to the next: 1 for %u, 2 for %u, 3 for %u, more for %u; %u overtaken; sent %.1f to %.1f ms ahead, %.1f is enough\n", s.gap[0] + s.gap[1], s.gap[2], s.gap[3], s.gap[4], s.skipped, g_beat.low, g_beat.high, g_beat.least);
		memset(s.gap, 0, sizeof s.gap), s.skipped = 0;
		if (s.fg_n) fprintf(stderr, "[frames] %llu made, GPU %.2f ms each, a beat is %.2f ms\n", (unsigned long long)s.st.made, s.fg_ms / s.fg_n, s.beat);
		s.said = t0, s.gpu = s.wait = s.fg_ms = 0, s.n = s.fg_n = 0;
	}
	return 1;
}
int bcps_screen_show(const BcpsScreenPic* pic, uint32_t w, uint32_t h, const BcpsScreenOver* over, uint8_t* grab) {
	pthread_mutex_lock(&s.lock);
	const int r = Show(pic, false, w, h, over, grab);
	pthread_mutex_unlock(&s.lock);
	return r;
}
int bcps_screen_again(uint32_t w, uint32_t h, const BcpsScreenOver* over, uint8_t* grab) {
	pthread_mutex_lock(&s.lock);
	const int r = Show(NULL, true, w, h, over, grab);
	pthread_mutex_unlock(&s.lock);
	return r;
}
