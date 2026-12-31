// bcps_hung.h (part of bcps_native.c): says what the GPU stands at, before the kernel resets it.
//
// The kernel gives a job five seconds (amdgpu.lockup_timeout on this system), then resets the GPU, and with this board that has taken the whole machine along (29 December 2026):
// nothing was left but the number of a ring. So a thread of its own looks ten times a second at the first operation the kernel has and the GPU
// has not finished. The same one for 0.7 s: its number, its fence, the compute ring's number and the commands around it go to the
// log, once. It only reads, without a lock, while the native thread may go on: this is a note for people. BCPS_NATIVE_HUNG=0: no thread.
static struct {
	pthread_t th;
	int       on;
	uint32_t  stop;
} g_hung;
// Whose commands: with BCPS_NATIVE_ROLL the frames take turns with two command buffers, and the other one still holds older commands with the
// same slots in them. The report of 30 December 2026 read the wrong one and named a program that did not run.
// A copy of the first 8 MB: read once, the memory is uncached.
#define HUNG_IB (8u << 20)
static const uint32_t* HungIb(int i, size_t* n) {
	static uint32_t* copy[2];
	const int  old = g_prev.on && i < g_prev.ndraws;
	const NBo* const ib = old ? &g_prev.ib : &g.ib;
	*n = 0;
	if (!ib->cpu) return NULL;
	const size_t bytes = ib->size < HUNG_IB ? ib->size : HUNG_IB;
	if (!copy[old]) {
		if (!(copy[old] = malloc(HUNG_IB))) return NULL;
		memcpy(copy[old], ib->cpu, bytes);
	}
	*n = bytes / 4;
	return copy[old];
}
// Where the fence at VA is written among the N words at IB; N: nowhere.
static size_t HungFind(const volatile uint32_t* ib, size_t n, uint64_t va) {
	for (size_t i = 0; i + 1 < n; i++)
		if (ib[i] == (uint32_t)va && ib[i + 1] == (uint32_t)(va >> 32)) return i;
	return n;
}
// The commands before word AT, and the programs they set; ALL: their words as well.
static void HungCommands(const char* what, const volatile uint32_t* ib, size_t at, size_t before, bool all) {
	const size_t from = at > before ? at - before : 0;
	if (all) {
		fprintf(stderr, "NATIVE-HUNG %s, words %zu to %zu:", what, from, at + 5);
		for (size_t k = from; k < at + 5; k++) fprintf(stderr, "%s%08x", (k - from) % 16 ? " " : "\n  ", ib[k]);
		fprintf(stderr, "\n");
	}
	for (size_t k = from; k < at; k++) { // SET_SH_REG of a program's address: which one
		if ((ib[k] & 0xff00ff00u) != 0xC0007600u) continue;
		for (uint32_t c = 0; c < g_code_cap; c++) {
			if (!g_code[c].code || (uint32_t)(g_code[c].va >> 8) != ib[k + 2]) continue;
			fprintf(stderr, "NATIVE-HUNG   word %zu register %#x: program at %#llx, %u words", k, ib[k + 1] & 0xffff, (unsigned long long)g_code[c].va, g_code[c].dw);
			// From the GPU's heap: the words this row was made from may be others by now.
			const uint64_t     off = g_code[c].va - CODE_HEAP_VA;
			const uint8_t*     cpu = off < g.heap.size ? g.heap.cpu + off : NULL;
			for (uint32_t q = 0; all && cpu && q < g_code[c].dw && q < 1500; q++) fprintf(stderr, "%s%08x", q % 16 ? " " : "\n  ", ((const volatile uint32_t*)cpu)[q]);
			fprintf(stderr, "\n");
			break;
		}
	}
}
// What the buffers of a table hold now, the first words and the last ones: a program that never ends mostly goes by a number it has read.
static void HungBuffers(const uint8_t* tb) {
	const int mem = open("/proc/self/mem", O_RDONLY | O_CLOEXEC); // the game may have taken the memory back
	for (int b = 0; b < 64; b++) {
		const volatile uint32_t* w = (const volatile uint32_t*)(tb + P4G_BIND_AT(b));
		const uint64_t va = w[0] | (uint64_t)(w[1] & 0xffff) << 32, bytes = w[2] * (uint64_t)((w[1] >> 16 & 0x3fff) ? (w[1] >> 16 & 0x3fff) : 1);
		if (w[4] | w[5] | w[6] | w[7] || !va || !w[2] || bytes > 1u << 28) continue; // a picture, a sampler, nothing
		uint32_t v[24], z[8];
		const uint64_t end = bytes > 32 ? (bytes - 32) & ~3ull : 0;
		const bool     snap = va >= BCPS_NATIVE_SNAP_VA && va - BCPS_NATIVE_SNAP_VA < g_snap_bo.size, own = va >= P4G_OWN_VA;
		const uint64_t slot = va - g.slots.va;
		const uint64_t at = snap ? (uint64_t)(uintptr_t)g_snap_bo.cpu + (va - BCPS_NATIVE_SNAP_VA) : own && slot < g.slots.size ? (uint64_t)(uintptr_t)g.slots.cpu + slot : own ? 0 : va;
		memset(v, 0xee, sizeof(v)), memset(z, 0xee, sizeof(z));
		if (at) (void)!pread(mem, v, bytes < sizeof(v) ? bytes : sizeof(v), (off_t)at), (void)!pread(mem, z, bytes < 32 ? bytes : 32, (off_t)(at + end));
		fprintf(stderr, "NATIVE-HUNG     binding %d %#llx+%#llx%s:", b, (unsigned long long)va, (unsigned long long)bytes, snap ? " copy" : own ? " own" : "");
		for (int k = 0; k < 24; k++) fprintf(stderr, " %x", v[k]);
		fprintf(stderr, " ...");
		for (int k = 0; k < 8; k++) fprintf(stderr, " %x", z[k]);
		fprintf(stderr, "\n");
	}
	if (mem >= 0) close(mem);
}
// Where each thread of ours stands: its state, the CPU it was on last, what it waits for in the kernel. A submission that does not get through the kernel
// looks from here like a GPU that hangs; twice it was a CPU that did not answer for a second ("Watchdog remote CPU 4 read timed out", 29 December).
static void HungThreads(void) {
	DIR* const d = opendir("/proc/self/task");
	if (!d) return;
	for (struct dirent* e; (e = readdir(d));) {
		char path[64], st[512], wc[64] = "", sc[24] = "";
		if (e->d_name[0] == '.' || strlen(e->d_name) > 12) continue;
		snprintf(path, sizeof(path), "/proc/self/task/%.12s/stat", e->d_name);
		FILE* f = fopen(path, "r");
		if (!f) continue;
		const size_t n = fread(st, 1, sizeof(st) - 1, f);
		fclose(f);
		st[n] = 0;
		char *name = strchr(st, '('), *q = strrchr(st, ')');
		if (!name || !q || (strncmp(name, "(BCPS:", 6) && strncmp(name, "(shadPS4:GpuComm", 16) && strncmp(name, "(Game:Main", 10))) continue;
		*q = 0;
		const char state = q[2];
		int        cpu = -1, k = 3;
		for (char* w = strtok(q + 2, " "); w; w = strtok(NULL, " "), k++)
			if (k == 39) cpu = atoi(w);
		snprintf(path, sizeof(path), "/proc/self/task/%.12s/wchan", e->d_name);
		if ((f = fopen(path, "r"))) {
			if (!fgets(wc, sizeof(wc), f)) wc[0] = 0;
			fclose(f);
		}
		snprintf(path, sizeof(path), "/proc/self/task/%.12s/syscall", e->d_name);
		if ((f = fopen(path, "r"))) {
			if (fscanf(f, "%23s", sc) != 1) sc[0] = 0;
			fclose(f);
		}
		fprintf(stderr, "NATIVE-HUNG thread %s %c on CPU %d, system call %s, waits in %s\n", name + 1, state, cpu, sc, wc);
	}
	closedir(d);
}
static void* HungMain(void* arg) {
	(void)arg;
	pthread_setname_np(pthread_self(), "BCPS:Watch");
	uint64_t op = 0, seq = 0, still = 0;
	bool     told = false;
	while (!__atomic_load_n(&g_hung.stop, __ATOMIC_ACQUIRE)) {
		usleep(100000);
		if (!g.open || !g.slots.cpu) continue;
		const int n = g_kick_draws < g.batch.ndraws ? g_kick_draws : g.batch.ndraws;
		int       i = g_prog > 0 ? g_prog : 0;
		while (i < n && DrawDone(i)) i++;
		if (i >= n) {
			still = 0;
			continue;
		}
		const BatchDraw d = g.batch.draw[i];
		if (d.op != op || g.batch.seq != seq) {
			op = d.op, seq = g.batch.seq, still = 0, told = false;
			continue;
		}
		if (++still < 7 || told) continue;
		told = true;
		const uint64_t off = (uint64_t)d.slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
		const volatile uint32_t* f = (const volatile uint32_t*)(g.slots.cpu + off);
		fprintf(stderr, "NATIVE-HUNG frame %llu batch %llu: operation %d of %d (%d sent), number %llu, slot %u, lane %u, for %llu00 ms; fence %#x, wait %#x; compute ring made %u sent %u done %u; kernel has %u to take\n",
		        (unsigned long long)g_frame_no, (unsigned long long)seq, i, g.batch.ndraws, n, (unsigned long long)op, d.slot, d.lane, (unsigned long long)still, f[0], f[8], g_lane.n, g_lane.sent, LaneSeen(), SubmitPending());
		HungThreads();
		// Dispatches the game lets run side by side do not wait for each other here either, and the fence of one says little about its end:
		// any of them, back to the last one that waited (wait 2), may be the one that does not end.
		int from = i;
		while (from > 0 && i - from < 24 && !g.batch.draw[from].lane && !((const volatile uint32_t*)(g.slots.cpu + (uint64_t)g.batch.draw[from].slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE))[8]) from--;
		for (int k = from - 2 < 0 ? 0 : from - 2; k < i + 4 && k < g.batch.ndraws; k++) {
			const BatchDraw e = g.batch.draw[k];
			const uint64_t  fo = (uint64_t)e.slot * P4G_SLOT_STRIDE + P4G_SLOT_FENCE;
			fprintf(stderr, "NATIVE-HUNG operation %d number %llu slot %u lane %u fence %#x wait %#x\n", k, (unsigned long long)e.op, e.slot, e.lane, *(volatile uint32_t*)(g.slots.cpu + fo), *(volatile uint32_t*)(g.slots.cpu + fo + 32));
			if (e.lane) continue;
			size_t n;
			const uint32_t* const w = HungIb(k, &n);
			const size_t at = HungFind(w, n, g.slots.va + fo);
			if (at < n) HungCommands("graphics ring", w, at, k == i ? 160 : 48, k == i);
			if (k <= i) HungBuffers(g.slots.cpu + (uint64_t)e.slot * P4G_SLOT_STRIDE + P4G_SLOT_TABLE);
		}
		const uint8_t* const  tb = g.slots.cpu + (uint64_t)d.slot * P4G_SLOT_STRIDE + P4G_SLOT_TABLE;
		const uint64_t* const m = SlotLines(tb);
		for (uint32_t l = 0; l < P4G_TABLE_MAX / 64; l++) { // its table; "old": a line this operation did not write
			const volatile uint32_t* w = (const volatile uint32_t*)(tb + l * 64);
			uint32_t any = 0;
			for (int k = 0; k < 16; k++) any |= w[k];
			if (!any && !(m[l / 64] >> l % 64 & 1)) continue;
			fprintf(stderr, "NATIVE-HUNG table %4u %s", l * 64, m[l / 64] >> l % 64 & 1 ? "   " : "old");
			for (int k = 0; k < 16; k++) fprintf(stderr, " %08x", w[k]);
			fprintf(stderr, "\n");
		}
		if (d.lane) {
			const volatile uint32_t* const w = (const volatile uint32_t*)g_lane.ib.cpu;
			const size_t at = HungFind(w, LANE_BYTES / 4, g.slots.va + off);
			if (at < LANE_BYTES / 4) HungCommands("compute ring", w, at, 160, true);
		}
		fflush(stderr);
		fsync(2);
	}
	return NULL;
}
static void HungStart(void) {
	const char* e = getenv("BCPS_NATIVE_HUNG");
	if (g_hung.on || (e && *e == '0')) return;
	g_hung.stop = 0;
	g_hung.on = !pthread_create(&g_hung.th, NULL, HungMain, NULL);
}
static void HungStop(void) {
	if (!g_hung.on) return;
	__atomic_store_n(&g_hung.stop, 1, __ATOMIC_RELEASE);
	pthread_join(g_hung.th, NULL);
	g_hung.on = false;
}
