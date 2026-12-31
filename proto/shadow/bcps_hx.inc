// Part of bcps_native.c: what a temporal upscaler needs of a frame (../helix), for any game. Nothing here knows one.
//
// The scene is what most of the draws of real geometry go to: the depth buffer with the most of them over a viewport as wide
// or as high as the picture was the scene's in the last frame, and is again. (Half-size passes and shadow maps can have more.)
//
// A scene does not begin where the game shows a picture: by then the next one can be half drawn (The Order 1886). It begins
// where its depth buffer is cleared; the command thread counts that (BcpsDraw.scene) and every draw's shift, the copy of the
// depth and the search for the camera go by that number. Only a game that never clears it is counted by its pictures. Those draws are moved by a part of a pixel, another one in
// every frame, and when the game shows the picture that depth buffer is copied, before the next frame clears it.
#define HX_VA (P4G_OWN_VA + 0x2190000000ull)

static struct {
	NBo      bo;
	bool     failed;
	int      want, mode;  // 0 off, 1 the depth is copied, 2 the scene is moved as well; MODE: of the frame being drawn
	uint32_t out_w, no;   // of the scene being drawn
	bool     shown;       // a picture was made of it already
	uint32_t pic_w, pic_h; // of the last picture; the height may be rounded up to 1088
	struct { bool on; uint32_t n, w, h; uint64_t va; BcpsHxFrame f; } kept; // a finished scene whose picture has not been shown yet
	float    jitter[2];
	struct { uint64_t va; uint32_t w, h, n; float z[2]; } seen[8]; // depth buffers of this frame
	int      nseen, at;
	struct { uint64_t va; uint32_t w, h; } scene[4]; // of the last frames: games take turns with two of them
	uint32_t nscene, serial;
	BcpsHxFrame done[BCPS_HX_SLOTS];
	uint64_t n_ok, n_bad, n_shifted, n_late;
	uint32_t ndone;
} g_hx;
static pthread_mutex_t g_hx_mu = PTHREAD_MUTEX_INITIALIZER;

// The words of an IB with PA_CL_VPORT_XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET of the first viewport; false: not all there.
bool bcps_native_vport_at(const uint32_t* ib, size_t n, uint16_t at[6]) {
	int have = 0;
	for (size_t i = 0; i < n;) {
		if (ib[i] >> 30 != 3) { i++; continue; } // a filler
		const uint32_t cnt = ib[i] >> 16 & 0x3fff;
		if (cnt == 0x3fff) { i++; continue; } // one word of nothing
		if ((ib[i] >> 8 & 0xff) == 0x69) { // SET_CONTEXT_REG
			const uint32_t reg = ib[i + 1] & 0xffff;
			for (uint32_t k = 0; k < cnt; k++)
				if (reg + k >= 0x10f && reg + k < 0x115) at[reg + k - 0x10f] = (uint16_t)(i + 2 + k), have |= 1 << (reg + k - 0x10f);
		}
		i += cnt + 2;
	}
	return have == 63;
}
static float HxF(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
// A draw into the depth buffer of T, its commands at IB: counted, and moved (in the copy at TO, which is slow to read) if it is one of the scene's.
static void HxDraw(const P4gTargets* t, const uint32_t* ib, uint32_t* to, const uint16_t vp[6], uint32_t num_indices, bool indirect) {
	if (!t->have_depth || (num_indices <= 4 && !indirect)) return; // passes over the whole screen are 3 or 4 vertices
	const uint64_t va = t->depth.guest_va;
	const uint32_t w = (uint32_t)(fabsf(HxF(ib[vp[0]])) * 2 + 0.5f), h = (uint32_t)(fabsf(HxF(ib[vp[2]])) * 2 + 0.5f);
	if (g_hx.at >= g_hx.nseen || g_hx.seen[g_hx.at].va != va || g_hx.seen[g_hx.at].w != w || g_hx.seen[g_hx.at].h != h) {
		int i = 0;
		while (i < g_hx.nseen && (g_hx.seen[i].va != va || g_hx.seen[i].w != w || g_hx.seen[i].h != h)) i++;
		if (i == g_hx.nseen) {
			if (i == 8) return;
			g_hx.nseen++;
			g_hx.seen[i].va = va, g_hx.seen[i].w = w, g_hx.seen[i].h = h, g_hx.seen[i].n = 0;
		}
		g_hx.at = i;
	}
	if (!g_hx.seen[g_hx.at].n++) g_hx.seen[g_hx.at].z[0] = HxF(ib[vp[4]]), g_hx.seen[g_hx.at].z[1] = HxF(ib[vp[5]]);
	if (g_hx.mode < 2) return;
	for (int i = 0; i < 4; i++)
		if (g_hx.scene[i].va == va && g_hx.scene[i].w == w && g_hx.scene[i].h == h) {
			const float x = HxF(ib[vp[1]]) + g_hx.jitter[0], y = HxF(ib[vp[3]]) + g_hx.jitter[1];
			memcpy(to + vp[1], &x, 4), memcpy(to + vp[3], &y, 4);
			g_hx.n_shifted++;
			return;
		}
}
static float HxHalton(uint32_t i, uint32_t b) {
	float f = 1, r = 0;
	for (; i; i /= b) f /= (float)b, r += f * (float)(i % b);
	return r;
}
static bool HxCopy(BcpsHxFrame* f, uint32_t w, uint32_t h, const float z[2], uint64_t va) {
	char     err[256] = "";
	int      rc;
	NTarget* t = NULL;
	for (int i = 0; i < TARGET_MAX; i++) {
		NTarget* x = &g.targets[i];
		if (x->on && x->kind == 1 && x->guest_va == va && x->bo.handle && (!t || x->last_use > t->last_use)) t = x;
	}
	const uint32_t slot = g_hx.serial % BCPS_HX_SLOTS;
	const char*    no = !t || t->dead ? "no depth buffer" : t->bpe != 4 ? "16-bit depth" : t->width < w || t->height < h ? "smaller than its viewport" :
	                 (uint64_t)t->width * t->height * 4 > BCPS_HX_SLOT_BYTES || t->width * 4 & 255 ? "size" : NULL;
	if (!no && !g_hx.bo.handle && !g_hx.failed && (g_bo_extern = true) && BoCreate((uint64_t)BCPS_HX_SLOTS * BCPS_HX_SLOT_BYTES, 0, HX_VA, 0, &g_hx.bo, err, sizeof(err))) g_hx.failed = true;
	if (!no && g_hx.failed) no = "no memory";
	if (!no && !PartRoom(err, sizeof(err), &rc)) no = "no room in the batch";
	if (!no) {
		g_ndraw_maps = 0;
		NextCpGen();
		NextTargetGen();
		uint32_t desc[1][16];
		static const CsProg ms = {kMsblitCode, sizeof(kMsblitCode) / 4, {MSBLIT_RSRC1, MSBLIT_RSRC2, MSBLIT_RSRC3}, "msblit"};
		const uint32_t size[1][2] = {{w, h}}, lg = t->samples > 1 ? (uint32_t)__builtin_ctz(t->samples) : 0;
		bool ok = BlitDesc(t->bo.va, t->width, t->height, 1, 0, t->sw_mode, 4, desc[0]) && BlitDesc(g_hx.bo.va + slot * BCPS_HX_SLOT_BYTES, t->width, h, 1, 0, 0, 4, desc[0] + 8);
		if (lg) desc[0][3] = (desc[0][3] & 0x0fffffffu) | 14u << 28 | lg << 16, desc[0][5] |= lg << 4; // several samples a pixel: of each the first
		if (!ok || (lg ? CsQueue(&ms, desc, sizeof(desc[0]), sizeof(desc[0]), 0, size, 1) : BlitQueueDesc(desc, 1, w, h)) <= 0) no = "not copied";
	}
	memset(f, 0, sizeof(*f));
	if (!no) {
		BlitNoteTarget(t);
		BatchAddBoCat(g_hx.bo.handle, 1);
		f->width = w, f->height = h, f->off_depth = slot * BCPS_HX_SLOT_BYTES, f->depth_pitch = t->width, f->depth_rows = h, f->depth_va = va, f->scene = g_hx.no;
		memcpy(f->jitter, g_hx.jitter, 8);
		f->depth_scale[0] = z[0] ? 1 / z[0] : 1, f->depth_scale[1] = z[0] ? -z[1] / z[0] : 0;
		g_hx.serial++, g_hx.n_ok++;
	}
	if (no && g_hx.n_bad++ < 20) fprintf(stderr, "NATIVE-HX frame %llu, depth %#llx %ux%u: %s %s\n", (unsigned long long)g_frame_no, (unsigned long long)va, w, h, no, err);
	return !no;
}
static bool DispSize(uint64_t va, uint32_t* w, uint32_t* h); // of a picture the game shows
static int HxBest(void) { // of the depth buffers of this scene's number the scene's; -1: none
	const uint32_t pw = g_hx.pic_w, ph = g_hx.pic_h;
	int best = -1;
	for (int i = 0; i < g_hx.nseen; i++)
		if (g_hx.seen[i].n >= 8 && g_hx.seen[i].w >= 640 && g_hx.seen[i].h >= 360 && (!pw || (g_hx.seen[i].w <= pw && g_hx.seen[i].h <= ph && (g_hx.seen[i].w + 8 >= pw || g_hx.seen[i].h + 8 >= ph))) &&
		    (best < 0 || g_hx.seen[i].n > g_hx.seen[best].n)) best = i;
	return best;
}
// Another scene begins (native thread, before its first draw): what is left of the last one is kept.
void bcps_native_hx_scene(uint32_t no) {
	if (no == g_hx.no) return;
	const int b = g_hx.mode && !g_hx.shown ? HxBest() : -1;
	if (b >= 0 && (!g_hx.kept.on || g_hx.seen[b].n * 4 >= g_hx.kept.n)) {
		g_hx.kept.on = HxCopy(&g_hx.kept.f, g_hx.seen[b].w, g_hx.seen[b].h, g_hx.seen[b].z, g_hx.seen[b].va);
		g_hx.kept.n = g_hx.seen[b].n, g_hx.kept.w = g_hx.seen[b].w, g_hx.kept.h = g_hx.seen[b].h, g_hx.kept.va = g_hx.seen[b].va;
	}
	g_hx.no = no, g_hx.shown = false;
	g_hx.nseen = g_hx.at = 0;
	g_hx.jitter[0] = g_hx.jitter[1] = 0;
	g_hx.mode = __atomic_load_n(&g_hx.want, __ATOMIC_RELAXED);
	if (g_hx.mode > 1) {
		const uint32_t sw = g_hx.scene[(g_hx.nscene - 1) & 3].w;
		const float    s = sw && g_hx.out_w > sw ? (float)g_hx.out_w / (float)sw : 1;
		const uint32_t n = (uint32_t)(8 * s * s), i = no % n + 1;
		g_hx.jitter[0] = HxHalton(i, 2) - 0.5f, g_hx.jitter[1] = HxHalton(i, 3) - 0.5f;
	}
}
bool bcps_native_hx_is_scene(uint64_t va) { // any thread
	for (int i = 0; i < 4; i++)
		if (__atomic_load_n(&g_hx.scene[i].va, __ATOMIC_RELAXED) == va) return va != 0;
	return false;
}
// The game shows a picture (native thread, in the order of the game's commands). Its scene is the one kept, if there is one: the
// next has begun already. NO: the scene's number from here on.
void bcps_native_hx_shown(uint32_t token, uint64_t guest_va, uint32_t no) {
	DispSize(guest_va, &g_hx.pic_w, &g_hx.pic_h);
	if (g_hx.mode) {
		const int b = g_hx.shown ? -1 : HxBest();
		BcpsHxFrame f;
		uint64_t va = 0;
		uint32_t w = 0, h = 0, n = 0;
		const bool kept = g_hx.kept.on && (b < 0 || g_hx.kept.n * 4 >= g_hx.seen[b].n);
		if (kept) f = g_hx.kept.f, va = g_hx.kept.va, w = g_hx.kept.w, h = g_hx.kept.h, n = g_hx.kept.n, g_hx.n_late++;
		else if (b >= 0) {
			va = g_hx.seen[b].va, w = g_hx.seen[b].w, h = g_hx.seen[b].h, n = g_hx.seen[b].n, g_hx.shown = true;
			if (!HxCopy(&f, w, h, g_hx.seen[b].z, va)) f.width = 0;
		}
		g_hx.kept.on = false;
		if (va) {
			const uint32_t k = g_hx.nscene++ & 3;
			if (g_hx.nscene < 6 || !(g_hx.nscene & 1023)) fprintf(stderr, "NATIVE-HX the scene is %ux%u, depth %#llx, %u draws; %llu copied, %llu moved, %llu shown after the next had begun\n", w, h, (unsigned long long)va, n, (unsigned long long)g_hx.n_ok, (unsigned long long)g_hx.n_shifted, (unsigned long long)g_hx.n_late);
			__atomic_store_n(&g_hx.scene[k].va, va, __ATOMIC_RELAXED), g_hx.scene[k].w = w, g_hx.scene[k].h = h;
			if (f.width) {
				pthread_mutex_lock(&g_hx_mu);
				f.token = token, g_hx.done[g_hx.ndone++ % BCPS_HX_SLOTS] = f;
				pthread_mutex_unlock(&g_hx_mu);
			}
		}
	} else g_hx.kept.on = false;
	if (!__atomic_load_n(&g_hx.want, __ATOMIC_RELAXED)) g_hx.mode = 0;
	bcps_native_hx_scene(no);
}
void bcps_native_hx_mode(int mode, uint32_t out_w) {
	__atomic_store_n(&g_hx.out_w, out_w, __ATOMIC_RELAXED), __atomic_store_n(&g_hx.want, mode, __ATOMIC_RELAXED);
}
int bcps_native_hx_frame(uint32_t token, BcpsHxFrame* out) {
	int r = -1;
	pthread_mutex_lock(&g_hx_mu);
	for (int i = 0; i < BCPS_HX_SLOTS; i++)
		if (g_hx.done[i].token == token && token) *out = g_hx.done[i], r = 0;
	pthread_mutex_unlock(&g_hx_mu);
	return r;
}
int bcps_native_hx_buffer(int* fd, uint64_t* size) {
	if (!g_hx.bo.handle) return -1;
	struct drm_prime_handle ph = {.handle = g_hx.bo.handle, .fd = -1};
	if (Ioctl(g.fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph)) return -1;
	fcntl(ph.fd, F_SETFD, FD_CLOEXEC);
	*fd = ph.fd, *size = g_hx.bo.size;
	return 0;
}
