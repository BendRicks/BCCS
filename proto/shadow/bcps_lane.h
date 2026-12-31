// bcps_lane.h (part of bcps_native.c): the game's compute queues on the GPU's own compute ring.
//
// A PS4 game hands part of its dispatches to compute queues that run beside the graphics and waits for their results on the CPU before
// it goes on (Horizon: skinning and culling, three times a frame). In our one command stream each of them stood behind all draws queued
// before it, 11 to 15 ms instead of 2, and the game waited. BCPS_NATIVE_ASYNC_CS=0: everything in the one stream, as before.
//
// An entry of the open batch may be a piece for this ring (BatchDraw::lane, its number). Everything that belongs to the batch, slots,
// buffers, ranges, holds for it as for the others. What may run here is decided by the game's own waits:
//  - a dispatch whose queue has waited for a label of the graphics that is not written yet stays in the batch (bcps_mt.c, g_asc_seq);
//  - the graphics ring waits for this one (LaneJoin) where the game's command stream waits for a label of a compute queue, and before
//    a dispatch of such a queue that stays in the batch;
//  - dispatches that need copies made or brought back by our side, that write pictures or GDS or fetch their counts stay in the batch.
#define LANE_VA (P4G_OWN_VA + 0x21D8000000ull) // behind the frames' command buffers
#define LANE_BYTES (8ull << 20)
#define LANE_HALF (LANE_BYTES / 2)
#define LANE_FENCE_OFF (P4G_SLOT_FENCE + 0x80) // slot 0's fence page: the number of the last piece the ring has finished
static struct {
	NBo      ib;
	int      on;         // -1: not looked at
	uint64_t off, kick;  // bytes used and sent
	uint32_t n, seen;    // pieces made; finished, as last read
	uint32_t sent, jobs; // pieces the kernel has; how many submissions they took (for BCPS_NATIVE_LANE_SAY)
	uint32_t half[2];    // the last piece in each half of the buffer
	bool     took;       // the dispatch being run went here
	uint64_t ib0;        // of the batch when the dispatch began
	bool     prep, own;  // a dispatch for the ring is being prepared; the copy being queued is its own (CompImg::lane)
	uint64_t end, wait;  // the last piece: where it ends, where it waits for the shader
	uint32_t sync, side; // BcpsNativeCompute::guest_sync of it; pieces without a wait between them
	uint32_t joins, no[8];
	struct { uint32_t hash, clean; } known[256];
} g_lane = {.on = -1};
static void BatchAddBoCat(uint32_t h, int cat);
static void BatchNoteUsed(void);
static void UniAddBos(void);
static bool StepOn(void);
static uint32_t SubmitPending(void);
static void GpuTsLane(bool start);

static uint32_t LaneSeen(void) {
	if (g_lane.n && g.slots.cpu) g_lane.seen = *(volatile const uint32_t*)(g.slots.cpu + LANE_FENCE_OFF);
	return g_lane.seen;
}
static bool LaneOn(void) {
	if (g_lane.on < 0) {
		const char* e = getenv("BCPS_NATIVE_ASYNC_CS");
		char        err[256];
		g_lane.on = !(e && *e == '0') && !StepOn() && g.slots.cpu &&
		            !BoCreate(LANE_BYTES, AMDGPU_GEM_CREATE_CPU_GTT_USWC, LANE_VA, AMDGPU_VM_MTYPE_UC, &g_lane.ib, err, sizeof(err));
	}
	return g_lane.on == 1;
}
// What has been recorded for the ring goes to the kernel.
static uint32_t HeldWritten(void);
static void LaneKick(void) {
	if (g_lane.off == g_lane.kick) return;
	const uint64_t va = g.slots.va + LANE_FENCE_OFF;
	const uint32_t pk[8] = {3u << 30 | 6u << 16 | 0x49u << 8, 0x400500u | 0x14u | 0x203000u, 0x23000000u, (uint32_t)va, (uint32_t)(va >> 32), g_lane.n, 0, 0};
	memcpy(g_lane.ib.cpu + g_lane.off, pk, sizeof(pk));
	FlushCpu(g_lane.ib.cpu + g_lane.off, sizeof(pk));
	g_lane.off += sizeof(pk);
	TexWait();
	_mm_sfence();
	static SubmitJob local;
	SubmitJob*       j = SubmitThreadOn() ? SubmitReserve() : &local;
	j->nbo = 0, j->ring = AMDGPU_HW_IP_COMPUTE, j->held = HeldWritten();
	j->va = g_lane.ib.va + g_lane.kick;
	j->bytes = (uint32_t)(g_lane.off - g_lane.kick);
	for (uint32_t i = 0; i < g.batch.nbo; i++)
		if (!BoLocal(g.batch.bo[i])) j->bo[j->nbo++] = (struct drm_amdgpu_bo_list_entry){g.batch.bo[i], 0};
	g_lane.kick = g_lane.off, g_lane.sent = g_lane.n, g_lane.jobs++;
	uint64_t none;
	if (j != &local) SubmitPublish();
	else if (SubmitRun(j, &none)) g.poisoned = true;
}
// Everything given to the ring is finished. False: it never will be (GpuWorthWait).
static bool LaneWait(void) {
	if (LaneSeen() >= g_lane.n) return true;
	LaneKick();
	const double t0 = NowUs();
	while (LaneSeen() < g_lane.n) {
		if (!GpuWorthWait(t0)) return false;
		BcpsRest(2);
	}
	return true;
}
static bool LaneOnly(void) {
	for (int i = 0; i < g.batch.ndraws; i++)
		if (!g.batch.draw[i].lane) return false;
	return true;
}
// What the graphics ring does from here on comes after everything given to the compute ring.
static void LaneJoin(void) {
	if (!g_lane.n) return;
	g_acq_seq = ~0ull; // its caches may hold older lines of what was written there
	if (LaneSeen() >= g_lane.n) return;
	LaneKick();
	if (!g.batch.ndraws || (g.batch.ib_bytes & 31) || g.batch.ib_bytes + 4096 > g.ib.size) {
		(void)LaneWait();
		return;
	}
	const uint64_t va = g.slots.va + LANE_FENCE_OFF;
	const uint32_t pk[24] = {3u << 30 | 5u << 16 | 0x3Cu << 8, 5u | 1u << 4, (uint32_t)va, (uint32_t)(va >> 32), g_lane.n, 0xffffffffu, 4, // WAIT_REG_MEM >=
	                         3u << 30 | 6u << 16 | 0x58u << 8, 0x80000000u, 0xFFFFFFFFu, 0xFF, 0, 0, 0xA, 0xC3B1,                         // ACQUIRE_MEM
	                         3u << 30 | 0x42u << 8, 0,                                                                                 // PFP_SYNC_ME
	                         0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u, 0xFFFF1000u};
	memcpy(g.ib.cpu + g.batch.ib_bytes, pk, sizeof(pk));
	FlushCpu(g.ib.cpu + g.batch.ib_bytes, sizeof(pk));
	g.batch.ib_bytes += sizeof(pk);
	g_lane.ib0 += sizeof(pk);
	g_lane.joins++;
}
// Place for one more piece.
static bool LaneRoom(void) {
	if (g_lane.off + 8192 <= LANE_BYTES && (g_lane.off >= LANE_HALF || g_lane.off + 8192 <= LANE_HALF)) return true;
	LaneKick();
	const int next = g_lane.off < LANE_HALF; // the other half of the buffer
	if (g_lane.half[next] > LaneSeen()) return false;
	g_lane.off = g_lane.kick = next ? LANE_HALF : 0;
	return true;
}
static uint32_t* LaneKnown(uint32_t hash) {
	const uint32_t i = (hash ^ hash >> 9) & 255;
	if (g_lane.known[i].hash != hash) g_lane.known[i].hash = hash, g_lane.known[i].clean = 0;
	return &g_lane.known[i].clean;
}
// The program has run twice without a copy of our own before it: those would have to wait for the ring themselves.
static bool LaneLikes(uint32_t hash) { return *LaneKnown(hash) >= 2; }
// Shall this dispatch, ready but for its commands, go to the ring? PICTURES: it writes some; GDS: it uses it or ordered counts.
static bool LaneTakes(const BcpsNativeCompute* c, bool pictures, bool gds) {
	if (!c->lane || !LaneOn()) return false;
	static int      say = -1; // BCPS_NATIVE_LANE_SAY=1: every 120 frames, how much of it goes there
	static uint64_t at, n0;
	if (say < 0) say = getenv("BCPS_NATIVE_LANE_SAY") && *getenv("BCPS_NATIVE_LANE_SAY") > '0';
	if (say && g_frame_no >= at + 120) {
		fprintf(stderr, "NATIVE-LANE frame %llu: %u pieces in %u submissions, %u without a wait, %u joins; stayed: pictures %u, gds or indirect %u, copies first %u, waits for draws %u, new %u, full %u\n",
		        (unsigned long long)g_frame_no, (uint32_t)(g_lane.n - n0), g_lane.jobs, g_lane.side, g_lane.joins, g_lane.no[1], g_lane.no[2], g_lane.no[3], g_lane.no[4], g_lane.no[5], g_lane.no[6]);
		at = g_frame_no, n0 = g_lane.n, g_lane.side = g_lane.joins = g_lane.jobs = 0;
		memset(g_lane.no, 0, sizeof(g_lane.no));
	}
	uint32_t*  clean = LaneKnown((uint32_t)c->prog_hash);
	const bool liked = *clean >= 2;
	int        why = 0;
	if (pictures) why = 1;
	else if (gds || c->indirect_va) why = 2;
	else if (g.batch.ib_bytes != g_lane.ib0) why = 3;
	if (why) {
		*clean = 0, g_lane.no[why]++;
		if (say && g_lane.no[why] < 3) {
			fprintf(stderr, "NATIVE-LANE %08x stays (%d): %llu bytes of commands before it, %d pictures read, %d written, %d buffers written\n", (uint32_t)c->prog_hash, why,
			        (unsigned long long)(g.batch.ib_bytes - g_lane.ib0), c->nimages, c->nwimages, c->nbuffers);
			for (int i = 0; i < c->nimages; i++) fprintf(stderr, "   %#llx %ux%u type %u bits %u\n", (unsigned long long)c->images[i].base, c->images[i].tiling.width, c->images[i].tiling.height, c->images[i].sharp[3] >> 28, c->images[i].tiling.bits);
		}
		if (liked) (void)LaneWait(); // no join before those copies then; they are hardly on their way yet
		else LaneJoin(); // copies of its own
		return false;
	}
	++*clean;
	if (c->lane == 2 || !liked) return g_lane.no[c->lane == 2 ? 4 : 5]++, LaneJoin(), false;
	if (!LaneRoom()) return g_lane.no[6]++, LaneJoin(), false;
	return true;
}
static void LaneCommit(uint32_t slot, const uint32_t* dw, uint32_t n) { // as PartCommit
	memcpy(g_lane.ib.cpu + g_lane.off, dw, n * 4);
	FlushCpu(g_lane.ib.cpu + g_lane.off, n * 4);
	g_lane.half[g_lane.off >= LANE_HALF] = ++g_lane.n;
	g_lane.off += n * 4;
	BatchAddBoCat(g_lane.ib.handle, 0);
	BatchAddBoCat(g.slots.handle, 0);
	if (g_snap_bo.handle) BatchAddBoCat(g_snap_bo.handle, 0);
	BatchAddBoCat(g.nullimg.handle, 0);
	UniAddBos();
	BatchNoteUsed();
	g.batch.slot_used[slot] = true;
	g.batch.draw[g.batch.ndraws].op = g_op_seq;
	g.batch.draw[g.batch.ndraws].lane = g_lane.n;
	g.batch.draw[g.batch.ndraws++].slot = slot;
	g_lane.took = true;
	GpuTsLane(false);
}
// For bcps_mt.c: the last piece, sent; what the ring has finished; whether the dispatch just run went there.
uint32_t bcps_native_lane_kick(void) { return LaneKick(), g_lane.n; }
// A label of a compute queue: does what was recorded before it go to the kernel now? A game may put one behind every dispatch, 1200 in a
// frame (The Last of Us: one for each skinned mesh). A submission takes the kernel 50 us, the dispatch itself 4 of ours: one submission each
// filled the short list to the submitting thread, and a frame came to 60 ms in which nobody did anything but hand in jobs. So it goes when
// the ring has nothing left to do, or when a handful has come together; and always before anything else is done and when there is nothing
// more to do (bcps_mt.c). BCPS_NATIVE_LANE_GATHER=N: that handful, 0 or 1000000 in DIR/off: every label.
uint32_t bcps_native_lane_due(void) {
	static int many = -1;
	if (many < 0) many = getenv("BCPS_NATIVE_LANE_GATHER") && *getenv("BCPS_NATIVE_LANE_GATHER") ? atoi(getenv("BCPS_NATIVE_LANE_GATHER")) : 16;
	const uint32_t have = g_lane.n - g_lane.sent;
	if (many <= 0 || (bcps_native_live() & 0x1000000) || have >= 256 || (have && !SubmitPending() && (have >= (uint32_t)many || LaneSeen() >= g_lane.sent))) LaneKick();
	return g_lane.n;
}
bool     bcps_native_lane_likes(uint32_t hash) { return LaneLikes(hash); }
uint32_t bcps_native_lane_done(void) { return g_lane.seen < g_lane.n ? LaneSeen() : g_lane.n; }
bool     bcps_native_lane_on(void) { return g.open && LaneOn(); }
uint64_t bcps_native_ops(void) { return (uint64_t)g.batch.seq << 32 | (uint32_t)g.batch.ndraws; }
bool     bcps_native_lane_took(void) { return g_lane.took; }
void     bcps_native_lane_join(void) {
    if (g.open && !g.poisoned) LaneJoin();
}
