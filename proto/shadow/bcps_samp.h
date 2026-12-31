// Who calls it: our threads sample themselves, several thousand times a second, and note the place and the return
// functions above it. perf shows only the place (its call graphs need rights the board does not give), and half the
// time goes into memcpy and locks whose caller is the question. BCPS_NATIVE_TIMELINE=FILE; starts when FILE.samp appears,
// two seconds, result in FILE.sout: thread letter, place, return addresses up the stack (tools: samp.py, fg.py).
// Our own code keeps frame pointers for this (shc/CMakeLists.txt). Without them the stack was searched for what looks like return
// addresses, and old ones lying there gave callers that never were.
// FILE.slow with a number of ms in it: samples on and on; the longest frame above that is what FILE.sout holds.
#pragma once
#ifdef __linux__
#include <link.h>
#include <signal.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#ifndef sigev_notify_thread_id
#define sigev_notify_thread_id _sigev_un._tid
#endif
#define SAMP_N (1u << 17)
#define SAMP_SIG (SIGRTMIN + 11)
#define SAMP_DEPTH 24
static struct { uint64_t at[SAMP_DEPTH]; char thr; } *g_samp;
static uint32_t g_samp_n;
static struct { pid_t tid; char c; timer_t t; } g_samp_thr[16];
static uint32_t g_samp_nthr;
static uint64_t g_samp_text[64][2];
static int      g_samp_ntext;
static bool     g_samp_on;
static __thread char t_samp;
static __thread uint64_t t_samp_top; // of the thread's stack
static void SampThread(char c) {
	const uint32_t i = __atomic_fetch_add(&g_samp_nthr, 1, __ATOMIC_SEQ_CST);
	if (i < 16) g_samp_thr[i].c = c, g_samp_thr[i].tid = (pid_t)syscall(SYS_gettid);
	t_samp = c;
	pthread_attr_t a;
	void* at;
	size_t n;
	if (pthread_getattr_np(pthread_self(), &a)) return;
	if (!pthread_attr_getstack(&a, &at, &n)) t_samp_top = (uint64_t)at + n;
	pthread_attr_destroy(&a);
}
static bool SampIsText(uint64_t a) {
	for (int t = 0; t < g_samp_ntext; t++)
		if (a >= g_samp_text[t][0] && a < g_samp_text[t][1]) return true;
	return false;
}
static int SampText(struct dl_phdr_info* in, size_t size, void* u) {
	(void)size, (void)u;
	const char* const nm = in->dlpi_name;
	if (*nm && !strstr(nm, "bcps_shadow") && !strstr(nm, "shadps4")) return 0;
	for (int i = 0; i < in->dlpi_phnum && g_samp_ntext < 64; i++)
		if (in->dlpi_phdr[i].p_type == PT_LOAD && (in->dlpi_phdr[i].p_flags & PF_X)) {
			g_samp_text[g_samp_ntext][0] = in->dlpi_addr + in->dlpi_phdr[i].p_vaddr;
			g_samp_text[g_samp_ntext++][1] = in->dlpi_addr + in->dlpi_phdr[i].p_vaddr + in->dlpi_phdr[i].p_memsz;
		}
	return 0;
}
static void SampHit(int sig, siginfo_t* si, void* uc) {
	(void)sig, (void)si;
	if (!g_samp_on) return;
	const uint32_t i = __atomic_fetch_add(&g_samp_n, 1, __ATOMIC_RELAXED);
	if (i >= SAMP_N) return;
	const greg_t* const r = ((ucontext_t*)uc)->uc_mcontext.gregs;
	const uint64_t* const sp = (const uint64_t*)r[REG_RSP];
	g_samp[i].thr = t_samp, g_samp[i].at[0] = (uint64_t)r[REG_RIP];
	int n = 1;
	if (!SampIsText(g_samp[i].at[0])) // libc: who called it is the first address of ours on the stack
		for (int k = 0; k < 96 && (uint64_t)(sp + k + 1) <= t_samp_top; k++)
			if (SampIsText(sp[k])) {
				g_samp[i].at[n++] = sp[k];
				break;
			}
	uint64_t fp = (uint64_t)r[REG_RBP], low = (uint64_t)sp;
	while (n < SAMP_DEPTH && fp >= low && !(fp & 7) && fp + 16 <= t_samp_top) {
		const uint64_t* const f = (const uint64_t*)fp;
		if (!SampIsText(f[1])) break;
		g_samp[i].at[n++] = f[1];
		low = fp + 16, fp = f[0];
	}
	while (n < SAMP_DEPTH) g_samp[i].at[n++] = 0;
}
static void SampFrame(const char* path) {
	static double t0, slow;
	char f[512];
	const uint32_t nt = g_samp_nthr < 16 ? g_samp_nthr : 16;
	if (g_samp_on) {
		const double now = bcps_native_now_us();
		if (slow > 0 && now - t0 < slow * 1e3) {
			t0 = now;
			__atomic_store_n(&g_samp_n, 0, __ATOMIC_RELAXED);
			return;
		}
		if (slow <= 0 && now - t0 < 2e6) return;
		if (slow > 0) fprintf(stderr, "NATIVE-SAMP a frame of %.1f ms\n", slow = (now - t0) / 1e3);
		g_samp_on = false;
		for (uint32_t i = 0; slow <= 0 && i < nt; i++) timer_delete(g_samp_thr[i].t);
		snprintf(f, sizeof(f), "%s.sout", path);
		FILE* const o = fopen(f, "w");
		for (uint32_t i = 0; o && i < g_samp_n && i < SAMP_N; i++) {
			fprintf(o, "%c", g_samp[i].thr);
			for (int k = 0; k < SAMP_DEPTH && g_samp[i].at[k]; k++) fprintf(o, " %" PRIx64, g_samp[i].at[k]);
			fputc('\n', o);
		}
		if (o) fclose(o);
		if (slow > 0) g_samp_n = 0, t0 = bcps_native_now_us(), g_samp_on = true;
		return;
	}
	snprintf(f, sizeof(f), "%s.slow", path);
	slow = 0;
	FILE* const sf = fopen(f, "r");
	if (sf) {
		if (fscanf(sf, "%lf", &slow) != 1) slow = 0;
		fclose(sf);
	}
	if (slow <= 0) snprintf(f, sizeof(f), "%s.samp", path);
	if (access(f, F_OK)) return;
	unlink(f);
	if (!g_samp) {
		g_samp = calloc(SAMP_N, sizeof(*g_samp));
		if (!g_samp) return;
		dl_iterate_phdr(SampText, NULL);
		struct sigaction sa = {0};
		sa.sa_sigaction = SampHit, sa.sa_flags = SA_SIGINFO | SA_RESTART;
		sigaction(SAMP_SIG, &sa, NULL);
	}
	g_samp_n = 0, g_samp_on = true, t0 = bcps_native_now_us();
	for (uint32_t i = 0; i < nt; i++) {
		struct sigevent ev = {0};
		ev.sigev_notify = SIGEV_THREAD_ID, ev.sigev_signo = SAMP_SIG, ev.sigev_notify_thread_id = g_samp_thr[i].tid;
		if (timer_create(CLOCK_MONOTONIC, &ev, &g_samp_thr[i].t)) continue;
		const struct itimerspec it = {{0, 170000 + (long)i * 1000}, {0, 1000 + (long)i * 20000}};
		timer_settime(g_samp_thr[i].t, 0, &it, NULL);
	}
}
#else
static void SampThread(char c) { (void)c; }
static void SampFrame(const char* path) { (void)path; }
#endif
