// SPDX-License-Identifier: GPL-2.0-or-later
//
// BCPS_PIN=1: the three threads a frame waits for (the game's main thread, the GPU command thread, the native
// runtime) each get a physical core of their own, every other thread of the process shares the remaining cores.
// A thread inherits its creator's cores, so the process is looked over once a second. Unknown processor layout
// or fewer than 8 cores: nothing is changed. BCPS_PIN=2: of the rest, only our own workers (BCPS:Build*,
// BCPS:Submit) may use the cores that do not share the game's L3 cache.
//
// A core is kept for a thread only while that thread uses it: many engines leave their main thread idle and work in a
// pool of others, and then the rest gets its core (BCPS_PIN_FREE=0: never).
//
// Such pools spin while they wait. The console's scheduler lets a thread of a higher priority go first at once; Linux
// lets a spinning one finish its slice of about 3 ms while the thread that hands in the frame stands ready. So threads
// that work little, and all of ours, get a short slice: woken, they go before the busy ones (Linux 6.12 and later;
// BCPS_PIN_SLICE_US=0: never).
//
// The builders hand their work on in order: one that stands ready behind another thread keeps all of them waiting, up to a tick of a
// millisecond each time, and the ones that wait look busy, so the system leaves them where they are. With BCPS_PIN=2 the first four have
// a processor each that nobody else of the process may use, and the submitting thread goes beside the two threads that have cores of
// their own. The Last of Us, playing: frames over 25 ms 2 of 100 -> none, p95 20.7 -> 18 ms. BCPS_PIN_OWN=0: they share, as before.

#define _GNU_SOURCE
#include "bcps_pin.h"
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define MAXT 512
static const char* const kKey[3] = {"Game:Main", "BCPS:Native", "shadPS4:GpuComm"};
typedef struct { int tid, key, role, slice; bool ours; unsigned long ticks, delta; } T; // role -1: not placed yet, else its set; slice -1: not looked at
static T         g_t[MAXT];
static int       g_nt;
enum { BUILDERS = 4, KEYS = 5 + BUILDERS + 1 }; // keys: kKey, 3 the rest, 4 our workers, 5.. a builder each, the last the submitting thread
static cpu_set_t g_set[KEYS];
static bool      g_own;
static bool      g_ready;
static cpu_set_t g_rest;        // of the rest while all three cores are taken
static bool      g_near[3];     // the core shares the cache of the rest
static int       g_idle[3];     // seconds in a row its thread did little
static bool      g_free[3];     // lent to the rest
static int       g_slice = 100; // us
static bool      g_lend = true;

// The first range of a sysfs processor list: "0-1", "0,8" or "0-7".
static bool Range(int cpu, const char* what, int* a, int* b, bool* dash) {
	char p[96], sep = 0;
	snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/%s", cpu, what);
	FILE* f = fopen(p, "r");
	if (!f) return false;
	const int n = fscanf(f, "%d%c%d", a, &sep, b);
	fclose(f);
	*dash = sep == '-';
	return n == 3 && *a >= 0 && *b >= *a && *b < CPU_SETSIZE;
}

static bool Siblings(int cpu, cpu_set_t* s) {
	int  a, b;
	bool dash;
	CPU_ZERO(s);
	if (!Range(cpu, "topology/thread_siblings_list", &a, &b, &dash) || (dash && b != a + 1)) return false;
	CPU_SET(a, s);
	CPU_SET(b, s);
	return CPU_ISSET(cpu, s);
}

static int FirstCpu(const cpu_set_t* s) {
	for (int k = 0; k < CPU_SETSIZE; k++)
		if (CPU_ISSET(k, s)) return k;
	return 0;
}

static bool Layout(const char* e) {
	static const int c[3] = {0, 8, 10}; // measured best on the BC-250: ours share one L3, the game has the other
	cpu_set_t now;
	if (sched_getaffinity(getpid(), sizeof now, &now) || CPU_COUNT(&now) < 16) return false;
	g_set[3] = now;
	for (int i = 0; i < 3; i++) {
		if (c[i] < 0 || c[i] >= CPU_SETSIZE || !CPU_ISSET(c[i], &g_set[3]) || !Siblings(c[i], &g_set[i])) return false;
		for (int k = 0; k < CPU_SETSIZE; k++)
			if (CPU_ISSET(k, &g_set[i])) CPU_CLR(k, &g_set[3]);
	}
	if (CPU_COUNT(&g_set[3]) < 8) return false;
	g_set[4] = g_set[3];
	for (int i = 0; i < 3; i++) g_near[i] = true;
	if (atoi(e) == 2) {
		int  a, b;
		bool dash;
		if (!Range(c[0], "cache/index3/shared_cpu_list", &a, &b, &dash) || !dash) return false;
		for (int k = 0; k < CPU_SETSIZE; k++)
			if (k < a || k > b) CPU_CLR(k, &g_set[3]);
		if (CPU_COUNT(&g_set[3]) < 4) return false;
		for (int i = 0; i < 3; i++) g_near[i] = c[i] >= a && c[i] <= b;
	}
	g_rest = g_set[3];
	const char* own = getenv("BCPS_PIN_OWN");
	int         nb = 0;
	for (int k = 0; k < CPU_SETSIZE && nb < BUILDERS; k++)
		if (CPU_ISSET(k, &g_set[4]) && !CPU_ISSET(k, &g_set[3])) {
			CPU_ZERO(&g_set[5 + nb]);
			CPU_SET(k, &g_set[5 + nb]);
			nb++;
		}
	g_own = nb == BUILDERS && !(own && *own == '0');
	CPU_ZERO(&g_set[KEYS - 1]);
	for (int i = 1; i < 3; i++) { // the second processor of the native runtime's core and of the command thread's
		int last = -1;
		for (int k = 0; k < CPU_SETSIZE; k++)
			if (CPU_ISSET(k, &g_set[i])) last = k;
		CPU_SET(last, &g_set[KEYS - 1]);
	}
	for (int b = 0; g_own && b < BUILDERS; b++) CPU_CLR(FirstCpu(&g_set[5 + b]), &g_set[4]); // the other workers: beside the game
	return true;
}

static bool ReadTask(int tid, int* key, unsigned long* ticks, bool* ours) {
	char p[64], b[512];
	snprintf(p, sizeof p, "/proc/self/task/%d/stat", tid);
	FILE* f = fopen(p, "r");
	if (!f) return false;
	const size_t n = fread(b, 1, sizeof b - 1, f);
	fclose(f);
	b[n] = 0;
	char *l = strchr(b, '('), *r = strrchr(b, ')');
	if (!l || !r) return false;
	*r = 0;
	*key = -1;
	for (int i = 0; i < 3; i++)
		if (!strcmp(l + 1, kKey[i])) *key = i;
	if (!strncmp(l + 1, "BCPS:Build", 10) || !strncmp(l + 1, "BCPS:Ahead", 10) || !strcmp(l + 1, "BCPS:Submit") || !strcmp(l + 1, "BCPS:Tex") || !strcmp(l + 1, "BCPS:Chunks")) *key = 4;
	if (g_own && !strcmp(l + 1, "BCPS:Submit")) *key = KEYS - 1;
	if (g_own && !strncmp(l + 1, "BCPS:Build", 10)) { // BCPS:Build, BCPS:Build2 ..
		const int b = l[11] ? l[11] - '1' : 0;
		if (b >= 0 && b < BUILDERS && (!l[11] || !l[12])) *key = 5 + b;
	}
	*ours = !strncmp(l + 1, "BCPS:", 5) || !strcmp(l + 1, "shadPS4:GpuComm");
	unsigned long ut = 0, st = 0;
	if (sscanf(r + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu", &ut, &st) != 2) return false;
	*ticks = ut + st;
	return true;
}

// Time slice of an ordinary thread in microseconds, 0: the system's own.
static bool Slice(int tid, int us) {
	struct { unsigned size, policy; unsigned long long flags; int nice; unsigned prio; unsigned long long runtime, deadline, period; } a = {.size = 48};
	if (syscall(SYS_sched_getattr, tid, &a, sizeof a, 0) || a.policy) return false; // SCHED_OTHER only
	a.runtime = (unsigned long long)us * 1000, a.flags = 0;
	return !syscall(SYS_sched_setattr, tid, &a, 0);
}

static void Pass(void) {
	static T next[MAXT];
	int      n = 0, best[KEYS];
	memset(best, -1, sizeof best);
	DIR*     d = opendir("/proc/self/task");
	if (!d) return;
	for (struct dirent* e; (e = readdir(d)) && n < MAXT;) {
		T    t = {.tid = atoi(e->d_name), .role = -1, .slice = -1};
		bool known = false;
		if (t.tid <= 0 || !ReadTask(t.tid, &t.key, &t.ticks, &t.ours)) continue;
		t.delta = t.ticks;
		for (int i = 0; i < g_nt; i++)
			if (g_t[i].tid == t.tid && g_t[i].key == t.key) {
				t.role = g_t[i].role, t.slice = g_t[i].slice, known = true;
				t.delta = t.ticks - g_t[i].ticks;
				break;
			}
		// 100 ticks are a second: at once on our threads, on the others once they have been seen for a second.
		const int want = t.key >= 5 && t.key < KEYS - 1 ? 0 : t.ours || (known && t.delta < 40) ? g_slice : known && t.delta > 60 ? 0 : t.slice;
		if (g_slice && want >= 0 && want != t.slice) Slice(t.tid, want); // a thread starts with that of its creator
		if (want >= 0) t.slice = want;
		next[n++] = t;
	}
	closedir(d);
	// The busiest thread of a name; the present holder stays until another one does twice its work.
	for (int i = 0; i < n; i++) {
		const int k = next[i].key;
		if (k < 0 || k == 3 || k == 4) continue;
		const unsigned long w = next[i].delta * (next[i].role == k ? 2 : 1);
		if (best[k] < 0 || w > next[best[k]].delta * (next[best[k]].role == k ? 2 : 1)) best[k] = i;
	}
	bool moved = false;
	for (int k = 0; g_ready && g_lend && k < 3; k++) {
		if (!g_near[k]) continue;
		const unsigned long w = best[k] >= 0 ? next[best[k]].delta : 0;
		g_idle[k] = w < 20 ? g_idle[k] + 1 : w > 35 ? 0 : g_idle[k];
		const bool lend = g_idle[k] >= 3 || (g_free[k] && g_idle[k] > 0);
		moved |= lend != g_free[k], g_free[k] = lend;
	}
	if (moved) {
		g_set[3] = g_rest;
		for (int k = 0; k < 3; k++)
			if (g_free[k]) CPU_OR(&g_set[3], &g_set[3], &g_set[k]);
	}
	for (int i = 0; g_ready && i < n; i++) {
		const int k = next[i].key, role = k == 4 ? 4 : k >= 5 ? (best[k] == i ? k : 4) : k >= 0 && best[k] == i && !g_free[k] ? k : 3;
		if (moved && role == 3) next[i].role = -1;
		if (next[i].role != role && !sched_setaffinity(next[i].tid, sizeof g_set[role], &g_set[role])) next[i].role = role;
	}
	memcpy(g_t, next, (size_t)n * sizeof *next);
	g_nt = n;
}

static void* Main(void* arg) {
	(void)arg;
	pthread_setname_np(pthread_self(), "BCPS:Pin");
	for (;;) {
		Pass();
		nanosleep(&(struct timespec){.tv_sec = 1}, NULL);
	}
	return NULL;
}

// The calling thread is one of our workers: at once on their cores, not with the next look.
void bcps_pin_ours(void) {
	if (g_ready) sched_setaffinity(0, sizeof g_set[4], &g_set[4]);
}

void bcps_pin_start(void) {
	static bool once;
	if (once) return;
	once = true;
	const char* e = getenv("BCPS_PIN");
	if (!e || (*e != '1' && *e != '2')) return;
	const char *f = getenv("BCPS_PIN_FREE"), *us = getenv("BCPS_PIN_SLICE_US");
	g_lend = !(f && *f == '0');
	if (us) g_slice = atoi(us) < 100 ? 0 : atoi(us) > 3000 ? 3000 : atoi(us); // the system takes no less than 100
	g_ready = Layout(e);
	if (!g_ready) fprintf(stderr, "[bcps] BCPS_PIN: processor layout not usable, threads stay free\n");
	if (!g_ready && !g_slice) return;
	pthread_t t;
	const int rc = pthread_create(&t, NULL, Main, NULL);
	if (!rc) pthread_detach(t);
	fprintf(stderr, "[bcps] BCPS_PIN: %s\n", rc ? strerror(rc) : e);
}
