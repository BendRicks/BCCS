// SPDX-License-Identifier: GPL-2.0-or-later
// See pe_host.h.
#define _GNU_SOURCE
#include "pe_host.h"

#include <asm/prctl.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define WIN __attribute__((ms_abi))
typedef uint16_t wch;

struct PeModule {
	uint8_t*  base;
	size_t    size;
	uint32_t  entry;
	uint32_t  exp_rva, exp_size;
	uint32_t  tls_index;
	uint8_t*  tls_raw;
	size_t    tls_raw_size, tls_size;
	void*     tls_callbacks;
	PeResolve resolve;
	void*     user;
	char      path[1024];
};
#define MODULES 4u
static PeModule* g_mods[MODULES]; // they stay
static uint32_t  g_nmod;
static uint32_t  Modules(void) { return __atomic_load_n(&g_nmod, __ATOMIC_ACQUIRE); }
static PeModule* ModAt(const void* p) { // the one with this address in it
	for (uint32_t i = 0; i < Modules(); i++) if ((const uint8_t*)p >= g_mods[i]->base && (const uint8_t*)p < g_mods[i]->base + g_mods[i]->size) return g_mods[i];
	return NULL;
}

static bool Verbose(void) {
	static int v = -1;
	if (v < 0) {
		const char* e = getenv("BCPS_HELIX_LOG");
		v             = e && *e && *e != '0';
	}
	return v;
}
#define LOGV(...) do { if (Verbose()) fprintf(stderr, "[helix] " __VA_ARGS__); } while (0)

// ---- the Windows thread block -------------------------------------------------------------------------------------
typedef struct {
	uint8_t  teb[0x1800];
	void*    tls_array[64];
	void*    fls[128];
	uint32_t last_error;
	uint32_t ready; // the first so many DLLs have their thread data
} WinThread;
static __thread WinThread* t_win;
static pthread_key_t       g_win_key;
static pthread_once_t      g_win_once = PTHREAD_ONCE_INIT;

static void WinFree(void* p) {
	WinThread* w = p;
	for (uint32_t i = 0; i < MODULES; i++) free(w->tls_array[i]);
	free(w);
}
static void WinKey(void) { pthread_key_create(&g_win_key, WinFree); }

static WinThread* Win(void) {
	WinThread* w = t_win;
	if (w) return w;
	pthread_once(&g_win_once, WinKey);
	if (posix_memalign((void**)&w, 64, sizeof *w)) abort();
	memset(w, 0, sizeof *w);
	pthread_attr_t at;
	void*          lo = NULL;
	size_t         sz = 0;
	if (!pthread_getattr_np(pthread_self(), &at)) {
		pthread_attr_getstack(&at, &lo, &sz);
		pthread_attr_destroy(&at);
	}
	*(void**)(w->teb + 0x08)    = (uint8_t*)lo + sz;
	*(void**)(w->teb + 0x10)    = lo;
	*(void**)(w->teb + 0x30)    = w->teb;
	*(uint64_t*)(w->teb + 0x40) = (uint64_t)getpid();
	*(uint64_t*)(w->teb + 0x48) = (uint64_t)syscall(SYS_gettid);
	*(void**)(w->teb + 0x58)    = w->tls_array;
	t_win                       = w;
	pthread_setspecific(g_win_key, w);
	return w;
}
static void WinTls(WinThread* w) {
	for (const uint32_t n = Modules(); w->ready < n; w->ready++) {
		const PeModule* const m = g_mods[w->ready];
		if (!m->tls_size) continue;
		uint8_t* p = NULL;
		if (posix_memalign((void**)&p, 64, m->tls_size + 64)) abort();
		memset(p, 0, m->tls_size + 64);
		memcpy(p, m->tls_raw, m->tls_raw_size);
		w->tls_array[m->tls_index] = p;
	}
}
static uint64_t GsGet(void) {
	uint64_t v = 0;
	syscall(SYS_arch_prctl, ARCH_GET_GS, &v);
	return v;
}
static void GsSet(uint64_t v) { syscall(SYS_arch_prctl, ARCH_SET_GS, v); }

typedef uint64_t (WIN* Fn4)(uint64_t, uint64_t, uint64_t, uint64_t);
uint64_t pe_call(void* fn, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
	WinThread* w = Win();
	WinTls(w);
	const uint64_t old = GsGet(), mine = (uint64_t)w->teb;
	if (old != mine) GsSet(mine);
	const uint64_t r = ((Fn4)fn)(a, b, c, d);
	if (old != mine) GsSet(old);
	return r;
}

// ---- Windows -> SysV stubs ----------------------------------------------------------------------------------------
__asm__(".text\n.p2align 4\npe_thunk_common:\n"
        "push %rbp\nmov %rsp,%rbp\npush %rdi\npush %rsi\nsub $256,%rsp\n"
        "movaps %xmm6,96(%rsp)\nmovaps %xmm7,112(%rsp)\nmovaps %xmm8,128(%rsp)\nmovaps %xmm9,144(%rsp)\n"
        "movaps %xmm10,160(%rsp)\nmovaps %xmm11,176(%rsp)\nmovaps %xmm12,192(%rsp)\nmovaps %xmm13,208(%rsp)\n"
        "movaps %xmm14,224(%rsp)\nmovaps %xmm15,240(%rsp)\n"
        "mov %rcx,%rdi\nmov %rdx,%rsi\nmov %r8,%rdx\nmov %r9,%rcx\nmov 48(%rbp),%r8\nmov 56(%rbp),%r9\n"
        "movups 64(%rbp),%xmm0\nmovaps %xmm0,(%rsp)\nmovups 80(%rbp),%xmm0\nmovaps %xmm0,16(%rsp)\n"
        "movups 96(%rbp),%xmm0\nmovaps %xmm0,32(%rsp)\nmovups 112(%rbp),%xmm0\nmovaps %xmm0,48(%rsp)\n"
        "movups 128(%rbp),%xmm0\nmovaps %xmm0,64(%rsp)\n"
        "xor %eax,%eax\ncall *%r11\n"
        "movaps 96(%rsp),%xmm6\nmovaps 112(%rsp),%xmm7\nmovaps 128(%rsp),%xmm8\nmovaps 144(%rsp),%xmm9\n"
        "movaps 160(%rsp),%xmm10\nmovaps 176(%rsp),%xmm11\nmovaps 192(%rsp),%xmm12\nmovaps 208(%rsp),%xmm13\n"
        "movaps 224(%rsp),%xmm14\nmovaps 240(%rsp),%xmm15\n"
        "add $256,%rsp\npop %rsi\npop %rdi\npop %rbp\nret\n");
extern void pe_thunk_common(void) __asm__("pe_thunk_common");

void* pe_thunk(void* host_fn) {
	static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
	static uint8_t*        page;
	static void*           fn[1024];
	static int             n;
	if (!host_fn) return NULL;
	void* r = NULL;
	pthread_mutex_lock(&mu);
	if (!page) {
		page = mmap(NULL, 32 * 1024, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (page == MAP_FAILED) page = NULL;
	}
	for (int i = 0; page && i < n && !r; i++) if (fn[i] == host_fn) r = page + 32 * i;
	if (!r && page && n < 1024) {
		uint8_t*   c = page + 32 * n;
		const void* common = (const void*)pe_thunk_common;
		c[0] = 0x49, c[1] = 0xbb, memcpy(c + 2, &host_fn, 8);  // mov r11, host_fn
		c[10] = 0x48, c[11] = 0xb8, memcpy(c + 12, &common, 8); // mov rax, common
		c[20] = 0xff, c[21] = 0xe0;                             // jmp rax
		fn[n++] = host_fn;
		r       = c;
	}
	pthread_mutex_unlock(&mu);
	return r;
}

// ---- text helpers -------------------------------------------------------------------------------------------------
static size_t WLen(const wch* s) { size_t n = 0; while (s[n]) n++; return n; }
static void Narrow(char* o, size_t n, const wch* s) {
	size_t i = 0;
	for (; s && s[i] && i + 1 < n; i++) o[i] = s[i] < 0x80 ? (char)s[i] : '?';
	if (n) o[i] = 0;
}
// printf with a Windows va_list (8-byte slots). WIDE: the format and %s are UTF-16.
static int WinFormat(char* out, size_t cap, const void* format, const uint64_t* ap, bool wide) {
	size_t len = 0;
	const char* f = format; const wch* wf = format;
#define FC(i) (wide ? (int)wf[i] : (int)(unsigned char)f[i])
#define PUT(c) do { if (len + 1 < cap) out[len] = (char)(c); len++; } while (0)
	for (size_t i = 0; FC(i);) {
		if (FC(i) != '%') { PUT(FC(i)); i++; continue; }
		if (FC(i + 1) == '%') { PUT('%'); i += 2; continue; }
		char spec[64]; int k = 0; spec[k++] = '%'; i++;
		while (FC(i) && strchr("-+ #0", FC(i)) && k < 20) spec[k++] = (char)FC(i), i++;
		for (int part = 0; part < 2; part++) {
			if (part) { if (FC(i) != '.') break; spec[k++] = '.'; i++; }
			if (FC(i) == '*') { k += snprintf(spec + k, 16, "%d", (int)*ap++); i++; }
			else while (isdigit(FC(i)) && k < 40) spec[k++] = (char)FC(i), i++;
		}
		int  size = 4; bool w = wide;
		for (;;) {
			const int c = FC(i);
			if (c == 'l') { if (FC(i + 1) == 'l') size = 8, i++; else w = true; i++; }
			else if (c == 'I' && FC(i + 1) == '6') size = 8, i += 3;
			else if (c == 'I' && FC(i + 1) == '3') i += 3;
			else if (c == 'z' || c == 'j' || c == 't' || c == 'I') size = 8, i++;
			else if (c == 'h') { size = FC(i + 1) == 'h' ? (i++, 1) : 2; w = false; i++; }
			else if (c == 'L') i++;
			else break;
		}
		const int c = FC(i); if (!c) break; i++;
		char tmp[512], *txt = tmp; char* big = NULL; int n = 0;
		if (strchr("diuxXoc", c)) {
			uint64_t v = *ap++;
			if (strchr("di", c)) v = size == 8 ? v : size == 4 ? (uint64_t)(int32_t)v : size == 2 ? (uint64_t)(int16_t)v : (uint64_t)(int8_t)v;
			else v = size == 8 ? v : size == 4 ? (uint32_t)v : size == 2 ? (uint16_t)v : (uint8_t)v;
			if (c == 'c') spec[k++] = 'c', spec[k] = 0, n = snprintf(tmp, sizeof tmp, spec, (int)(uint8_t)v);
			else spec[k++] = 'l', spec[k++] = 'l', spec[k++] = (char)c, spec[k] = 0, n = snprintf(tmp, sizeof tmp, spec, v);
		} else if (strchr("eEfFgGaA", c)) {
			double d; memcpy(&d, ap++, 8);
			spec[k++] = (char)c, spec[k] = 0, n = snprintf(tmp, sizeof tmp, spec, d);
		} else if (c == 'p') {
			n = snprintf(tmp, sizeof tmp, "%016llX", (unsigned long long)*ap++);
		} else if (c == 's' || c == 'S') {
			const void* s = (const void*)*ap++;
			if (c == 'S') w = !wide;
			char* conv = NULL;
			if (s && w) { const size_t l = WLen(s) + 1; conv = malloc(l); if (conv) Narrow(conv, l, s); s = conv; }
			spec[k++] = 's', spec[k] = 0;
			n = snprintf(NULL, 0, spec, s ? (const char*)s : "(null)");
			if (n >= (int)sizeof tmp) txt = big = malloc((size_t)n + 1);
			if (txt) snprintf(txt, (size_t)n + 1, spec, s ? (const char*)s : "(null)"); else n = 0;
			free(conv);
		} else if (c == 'n') { ap++; }
		for (int j = 0; j < n; j++) PUT(txt[j]);
		free(big);
	}
#undef PUT
#undef FC
	if (cap) out[len < cap ? len : cap - 1] = 0;
	return (int)len;
}
static char* WinFormatAlloc(const void* f, const uint64_t* ap, bool wide, int* n) {
	*n = WinFormat(NULL, 0, f, ap, wide);
	char* b = malloc((size_t)*n + 1);
	if (b) WinFormat(b, (size_t)*n + 1, f, ap, wide);
	return b;
}

// ---- C runtime ----------------------------------------------------------------------------------------------------
static FILE* WIN w_iob(unsigned i) { return i == 0 ? stdin : i == 1 ? stdout : stderr; }
static int WIN w_vfprintf(uint64_t opt, FILE* f, const char* fmt, void* loc, uint64_t* ap) {
	(void)opt, (void)loc;
	int n; char* b = WinFormatAlloc(fmt, ap, false, &n);
	if (b && f && (f != stdout || Verbose())) fwrite(b, 1, (size_t)n, f);
	free(b); return n;
}
static int WIN w_vfwprintf(uint64_t opt, FILE* f, const wch* fmt, void* loc, uint64_t* ap) {
	(void)opt, (void)loc;
	int n; char* b = WinFormatAlloc(fmt, ap, true, &n);
	if (b && f && (f != stdout || Verbose())) fwrite(b, 1, (size_t)n, f);
	free(b); return n;
}
static int WIN w_vsprintf(uint64_t opt, char* out, size_t cap, const char* fmt, void* loc, uint64_t* ap) {
	(void)loc;
	const int n = WinFormat(out, out ? cap : 0, fmt, ap, false);
	if (!out || (size_t)n < cap) return n;
	return opt & 2 ? n : -1; // 2: C99 snprintf, the length it would have had
}
static FILE* WIN w_wfopen(const wch* p, const wch* m) {
	char a[512], b[16]; Narrow(a, sizeof a, p), Narrow(b, sizeof b, m);
	LOGV("open '%s' (%s): refused\n", a, b);
	return NULL; // the upscaler needs no files; whatever it asks for is optional
}
static int    WIN w_fclose(FILE* f) { return f ? fclose(f) : 0; }
static int    WIN w_fflush(FILE* f) { return fflush(f); }
static int    WIN w_fputc(int c, FILE* f) { return fputc(c, f); }
static int    WIN w_fputs(const char* s, FILE* f) { return fputs(s, f); }
static int    WIN w_fputwc(int c, FILE* f) { return fputc(c < 128 ? c : '?', f); }
static size_t WIN w_fread(void* p, size_t s, size_t n, FILE* f) { return fread(p, s, n, f); }
static size_t WIN w_fwrite(const void* p, size_t s, size_t n, FILE* f) { return fwrite(p, s, n, f); }
static void   WIN w_lock_file(FILE* f) { flockfile(f); }
static void   WIN w_unlock_file(FILE* f) { funlockfile(f); }

static void WIN w_assert(const char* m, const char* f, unsigned l) {
	fprintf(stderr, "[helix] assertion in the upscaler: %s (%s:%u)\n", m, f, l); abort();
}
static int* WIN w_errno(void) { return &errno; }
static void WIN w_abort(void) { fprintf(stderr, "[helix] the upscaler called abort()\n"); abort(); }
static char* WIN w_strerror(int e) { return strerror(e); }
typedef void (WIN* VoidFn)(void);
typedef int (WIN* IntFn)(void);
typedef struct { VoidFn *first, *last, *end; } OnExit;
static int WIN w_onexit_init(OnExit* t) { if (t) memset(t, 0, sizeof *t); return 0; }
static int WIN w_onexit_reg(OnExit* t, VoidFn f) { (void)t, (void)f; return 0; } // the DLL stays until the process ends
static int WIN w_onexit_run(OnExit* t) { (void)t; return 0; }
static void WIN w_initterm(VoidFn* a, VoidFn* b) { for (; a < b; a++) if (*a) (*a)(); }
static int WIN w_initterm_e(IntFn* a, IntFn* b) {
	for (; a < b; a++) if (*a) { const int r = (*a)(); if (r) return r; }
	return 0;
}

static int WIN w_atoi(const char* s) { return atoi(s); }
static float WIN w_strtof(const char* s, char** e) { return strtof(s, e); }
static int32_t WIN w_strtol(const char* s, char** e, int b) {
	const long v = strtol(s, e, b); return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t)v;
}
static uint32_t WIN w_strtoul(const char* s, char** e, int b) {
	const unsigned long v = strtoul(s, e, b); return v > UINT32_MAX && s[0] != '-' ? UINT32_MAX : (uint32_t)v;
}
static int64_t WIN w_strtoll(const char* s, char** e, int b) { return strtoll(s, e, b); }
static uint64_t WIN w_strtoull(const char* s, char** e, int b) { return strtoull(s, e, b); }
#define WNUM(T, name, expr) \
	static T WIN name(const wch* s, wch** e, int b) { \
		char t[128], *x; (void)b; Narrow(t, sizeof t, s); const T v = (T)(expr); if (e) *e = (wch*)s + (x - t); return v; }
WNUM(int32_t, w_wcstol, strtol(t, &x, b))
WNUM(int64_t, w_wcstoll, strtoll(t, &x, b))
WNUM(uint32_t, w_wcstoul, strtoul(t, &x, b))
WNUM(uint64_t, w_wcstoull, strtoull(t, &x, b))
static double WIN w_wcstod(const wch* s, wch** e) {
	char t[128], *x; Narrow(t, sizeof t, s); const double v = strtod(t, &x); if (e) *e = (wch*)s + (x - t); return v;
}
static size_t WIN w_mbrtowc(wch* o, const char* s, size_t n, void* st) {
	(void)st; if (!s) return 0; if (!n) return (size_t)-2; if (o) *o = (uint8_t)*s; return *s ? 1 : 0;
}
static size_t WIN w_wcrtomb(char* o, wch c, void* st) { (void)st; if (o) *o = c < 128 ? (char)c : '?'; return 1; }
static char* WIN w_getenv(const char* n) {
	char* v = getenv(n); LOGV("getenv %s = %s\n", n, v ? v : "-"); return v;
}

static void*  WIN w_memchr(const void* p, int c, size_t n) { return (void*)memchr(p, c, n); }
static int    WIN w_memcmp(const void* a, const void* b, size_t n) { return memcmp(a, b, n); }
static void*  WIN w_memcpy(void* a, const void* b, size_t n) { return memmove(a, b, n); }
static void*  WIN w_memset(void* a, int c, size_t n) { return memset(a, c, n); }
static char*  WIN w_strstr(const char* a, const char* b) { return (char*)strstr(a, b); }
static int    WIN w_strcmp(const char* a, const char* b) { return strcmp(a, b); }
static size_t WIN w_strlen(const char* a) { return strlen(a); }
static size_t WIN w_strnlen(const char* a, size_t n) { return strnlen(a, n); }
static size_t WIN w_wcslen(const wch* a) { return WLen(a); }
static size_t WIN w_wcsnlen(const wch* a, size_t n) { size_t i = 0; while (i < n && a[i]) i++; return i; }

static void* WIN w_malloc(size_t n) { return malloc(n ? n : 1); }
static void* WIN w_calloc(size_t a, size_t b) { return calloc(a ? a : 1, b ? b : 1); }
static void* WIN w_realloc(void* p, size_t n) { return realloc(p, n ? n : 1); }
static void  WIN w_free(void* p) { free(p); }
static void* WIN w_aligned_malloc(size_t n, size_t a) {
	void* p = NULL; return posix_memalign(&p, a < 16 ? 16 : a, n ? n : 1) ? NULL : p;
}
static unsigned WIN w_codepage(void) { return 0; }
static int WIN w_mbcurmax(void) { return 1; }
static struct lconv* WIN w_localeconv(void) { // only the first field, decimal_point, has the same place on both sides
	static char dot[] = ".", none[] = ""; static char* f[24];
	for (int i = 1; i < 24; i++) f[i] = none;
	f[0] = dot; return (struct lconv*)f;
}

// ---- KERNEL32 -----------------------------------------------------------------------------------------------------
static long Futex(void* a, int op, uint32_t v, const struct timespec* t) { return syscall(SYS_futex, a, op | FUTEX_PRIVATE_FLAG, v, t, NULL, 0); }
static bool FTry(uint32_t* l) { uint32_t z = 0; return __atomic_compare_exchange_n(l, &z, 1, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED); }
static void FLock(uint32_t* l) {
	if (FTry(l)) return;
	while (__atomic_exchange_n(l, 2, __ATOMIC_ACQUIRE)) Futex(l, FUTEX_WAIT, 2, NULL);
}
static void FUnlock(uint32_t* l) { if (__atomic_exchange_n(l, 0, __ATOMIC_RELEASE) == 2) Futex(l, FUTEX_WAKE, 1, NULL); }

static void WIN k_srw_lock(uint32_t* l) { FLock(l); }
static void WIN k_srw_unlock(uint32_t* l) { FUnlock(l); }
static uint8_t WIN k_srw_try(uint32_t* l) { return FTry(l); }
static int WIN k_cv_sleep(uint32_t* cv, uint32_t* l, uint32_t ms, uint32_t flags) {
	(void)flags;
	const uint32_t seq = __atomic_load_n(cv, __ATOMIC_ACQUIRE);
	struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000};
	FUnlock(l);
	const long r = Futex(cv, FUTEX_WAIT, seq, ms == 0xffffffffu ? NULL : &ts);
	const bool late = r < 0 && errno == ETIMEDOUT;
	FLock(l);
	if (late) Win()->last_error = 1460; // ERROR_TIMEOUT
	return !late;
}
static void WIN k_cv_wake(uint32_t* cv) { __atomic_add_fetch(cv, 1, __ATOMIC_RELEASE); Futex(cv, FUTEX_WAKE, 1, NULL); }
static void WIN k_cv_wakeall(uint32_t* cv) { __atomic_add_fetch(cv, 1, __ATOMIC_RELEASE); Futex(cv, FUTEX_WAKE, INT32_MAX, NULL); }

typedef struct { uint32_t lock, owner, count, pad; uint64_t rest[3]; } Crit; // 40 bytes, as CRITICAL_SECTION
static void WIN k_cs_init(Crit* c) { memset(c, 0, sizeof *c); }
static void WIN k_cs_delete(Crit* c) { (void)c; }
static uint32_t Tid(void) { return *(uint32_t*)(Win()->teb + 0x48); }
static void WIN k_cs_enter(Crit* c) {
	const uint32_t me = Tid();
	if (__atomic_load_n(&c->owner, __ATOMIC_RELAXED) == me) { c->count++; return; }
	FLock(&c->lock); __atomic_store_n(&c->owner, me, __ATOMIC_RELAXED); c->count = 1;
}
static int WIN k_cs_try(Crit* c) {
	const uint32_t me = Tid();
	if (__atomic_load_n(&c->owner, __ATOMIC_RELAXED) == me) { c->count++; return 1; }
	if (!FTry(&c->lock)) return 0;
	__atomic_store_n(&c->owner, me, __ATOMIC_RELAXED); c->count = 1; return 1;
}
static void WIN k_cs_leave(Crit* c) {
	if (--c->count) return;
	__atomic_store_n(&c->owner, 0, __ATOMIC_RELAXED); FUnlock(&c->lock);
}
static int WIN k_once(uint64_t* once, void* fn, void* param, void** ctx) {
	static uint32_t lock; static uint32_t owner;
	if (__atomic_load_n(once, __ATOMIC_ACQUIRE) == 2) { if (ctx) *ctx = NULL; return 1; }
	const uint32_t me = Tid(); const bool nested = __atomic_load_n(&owner, __ATOMIC_RELAXED) == me;
	if (!nested) FLock(&lock), __atomic_store_n(&owner, me, __ATOMIC_RELAXED);
	int r = 1;
	if (__atomic_load_n(once, __ATOMIC_ACQUIRE) != 2) {
		r = ((int (WIN*)(void*, void*, void**))fn)(once, param, ctx);
		if (r) __atomic_store_n(once, 2, __ATOMIC_RELEASE);
	}
	if (!nested) __atomic_store_n(&owner, 0, __ATOMIC_RELAXED), FUnlock(&lock);
	return r;
}

static uint32_t g_fls_n = 1;
static uint32_t WIN k_fls_alloc(void* cb) { (void)cb; const uint32_t i = __atomic_fetch_add(&g_fls_n, 1, __ATOMIC_RELAXED); return i < 128 ? i : 0xffffffffu; }
static void* WIN k_fls_get(uint32_t i) { return i < 128 ? Win()->fls[i] : NULL; }
static int WIN k_fls_set(uint32_t i, void* v) { if (i >= 128) return 0; Win()->fls[i] = v; return 1; }

typedef struct { int kind, fd; pthread_t th; uint32_t done, tid; void* fn; void* arg; } Handle; // kind 1: thread, 2: file, 3: log, 4: event (TID 1: it stays set)
static uint32_t WIN k_tid(void) { return Tid(); }
static uint32_t WIN k_thread_id(Handle* h) { return h ? h->tid : 0; }
static void* ThreadMain(void* p) {
	Handle* h = p;
	__atomic_store_n(&h->tid, (uint32_t)syscall(SYS_gettid), __ATOMIC_RELEASE);
	WinThread* w = Win();
	WinTls(w);
	GsSet((uint64_t)w->teb);
	((unsigned (WIN*)(void*))h->fn)(h->arg);
	GsSet(0);
	__atomic_store_n(&h->done, 1, __ATOMIC_RELEASE);
	Futex(&h->done, FUTEX_WAKE, INT32_MAX, NULL);
	return NULL;
}
static uint64_t WIN w_beginthreadex(void* sec, unsigned stack, void* fn, void* arg, unsigned flags, unsigned* id) {
	(void)sec, (void)flags;
	Handle* h = calloc(1, sizeof *h);
	if (!h) return 0;
	h->kind = 1, h->fn = fn, h->arg = arg;
	pthread_attr_t at; pthread_attr_init(&at);
	pthread_attr_setstacksize(&at, stack > (4u << 20) ? stack : 4u << 20);
	pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
	const int r = pthread_create(&h->th, &at, ThreadMain, h);
	pthread_attr_destroy(&at);
	if (r) { free(h); return 0; }
	while (!__atomic_load_n(&h->tid, __ATOMIC_ACQUIRE)) sched_yield();
	if (id) *id = h->tid;
	LOGV("thread %u\n", h->tid);
	return (uint64_t)h;
}
static uint32_t WIN k_wait(Handle* h, uint32_t ms, int alert) {
	(void)alert;
	if (!h || h == (Handle*)-1 || (h->kind != 1 && h->kind != 4)) return 0xffffffffu;
	struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000};
	while (h->kind == 4 && !h->tid ? !__atomic_exchange_n(&h->done, 0, __ATOMIC_ACQUIRE) : !__atomic_load_n(&h->done, __ATOMIC_ACQUIRE)) {
		if (Futex(&h->done, FUTEX_WAIT, 0, ms == 0xffffffffu ? NULL : &ts) < 0 && errno == ETIMEDOUT) return 258;
	}
	return 0;
}
static uint32_t WIN k_wait1(Handle* h, uint32_t ms) { return k_wait(h, ms, 0); }
static void* WIN k_thread(void* sec, size_t stack, void* fn, void* arg, uint32_t flags, uint32_t* id) { return (void*)w_beginthreadex(sec, (unsigned)stack, fn, arg, flags, id); }
static void* WIN k_event(void* sec, int manual, int set, const wch* name) {
	(void)sec, (void)name;
	Handle* h = calloc(1, sizeof *h);
	if (h) h->kind = 4, h->tid = manual != 0, h->done = set != 0;
	return h;
}
static int WIN k_event_set(Handle* h) { __atomic_store_n(&h->done, 1, __ATOMIC_RELEASE); Futex(&h->done, FUTEX_WAKE, h->tid ? INT32_MAX : 1, NULL); return 1; }
// Files: the DLL may read itself (its shaders are appended to it), and what it writes to its log goes to our output.
static int WIN k_close(Handle* h) {
	if (h && h != (Handle*)-1 && h->kind == 2) { close(h->fd); free(h); } // a running thread uses its object: those stay
	return 1;
}
static void* WIN k_createfile(const wch* n, uint32_t acc, uint32_t share, void* sec, uint32_t disp, uint32_t fl, void* t) {
	(void)share, (void)sec, (void)disp, (void)fl, (void)t;
	char a[512]; Narrow(a, sizeof a, n);
	const size_t l = strlen(a);
	Handle* h = NULL;
	if (l > 4 && !strcasecmp(a + l - 4, ".dll") && !(acc & 0x40000000)) {
		const PeModule* m = NULL;
		for (uint32_t i = 0; i < Modules(); i++) if (strcasestr(g_mods[i]->path, strrchr(a, '\\') ? strrchr(a, '\\') + 1 : a)) m = g_mods[i];
		const int fd = m ? open(m->path, O_RDONLY | O_CLOEXEC) : -1;
		if (fd >= 0 && (h = calloc(1, sizeof *h))) h->kind = 2, h->fd = fd;
	} else if (l > 4 && !strcasecmp(a + l - 4, ".log") && (h = calloc(1, sizeof *h))) h->kind = 3;
	LOGV("CreateFile '%s': %s\n", a, h ? "ok" : "refused");
	if (h) return h;
	Win()->last_error = 2; return (void*)-1;
}
static int WIN k_filesize(Handle* h, int64_t* n) {
	struct stat st;
	if (h->kind != 2 || fstat(h->fd, &st)) { *n = 0; return h->kind == 3; }
	*n = st.st_size; return 1;
}
static int WIN k_readfile(Handle* h, void* p, uint32_t n, uint32_t* got, void* ov) {
	(void)ov;
	uint32_t d = 0;
	while (h->kind == 2 && d < n) { const ssize_t r = read(h->fd, (char*)p + d, n - d); if (r <= 0) break; d += (uint32_t)r; }
	if (got) *got = d;
	return h->kind == 2;
}
static int WIN k_writefile(Handle* h, const void* p, uint32_t n, uint32_t* put, void* ov) {
	(void)ov;
	if (h->kind == 3 && Verbose()) fwrite(p, 1, n, stderr);
	if (put) *put = n;
	return h->kind == 3;
}
static int WIN k_seek(Handle* h, int64_t to, int64_t* at, uint32_t how) {
	const off_t r = h->kind == 2 ? lseek(h->fd, to, how == 0 ? SEEK_SET : how == 1 ? SEEK_CUR : SEEK_END) : 0;
	if (at) *at = r;
	return r >= 0;
}
static int WIN k_deletefile(const wch* n) { (void)n; Win()->last_error = 2; return 0; }
static uint32_t WIN k_lasterror(void) { return Win()->last_error; }
static uint32_t WIN k_getenv(const char* n, char* o, uint32_t cap) {
	const char* v = getenv(n); LOGV("GetEnvironmentVariable %s = %s\n", n, v ? v : "-");
	if (!v) { Win()->last_error = 203; return 0; }
	const uint32_t l = (uint32_t)strlen(v);
	if (l >= cap) return l + 1;
	memcpy(o, v, l + 1); return l;
}
static uint32_t WIN k_modfile(void* m, wch* o, uint32_t cap) {
	char s[300] = "C:\\bcps\\vulkan-1.dll";
	const PeModule* const at = m ? ModAt(m) : Modules() ? g_mods[Modules() - 1] : NULL;
	if (at) snprintf(s, sizeof s, "C:\\bcps\\%s", strrchr(at->path, '/') ? strrchr(at->path, '/') + 1 : at->path);
	uint32_t i = 0; for (; s[i] && i + 1 < cap; i++) o[i] = (uint8_t)s[i];
	if (cap) o[i] = 0; return i;
}
static char g_vulkan_handle, g_kernel_handle; // module handles: only their addresses matter
static void* ModByName(const char* n) {
	if (!n) return Modules() ? g_mods[0]->base : NULL;
	if (strcasestr(n, "vulkan-1")) return &g_vulkan_handle;
	if (strcasestr(n, "kernel32") || strcasestr(n, "api-ms-win") || strcasestr(n, "ucrtbase")) return &g_kernel_handle;
	return NULL;
}
static void* WIN k_modA(const char* n) { void* r = ModByName(n); LOGV("module %s: %p\n", n ? n : "(self)", r); if (!r) Win()->last_error = 126; return r; }
static void* WIN k_modW(const wch* n) { char a[256]; if (!n) return k_modA(NULL); Narrow(a, sizeof a, n); return k_modA(a); }
static int WIN k_modExW(uint32_t fl, const wch* n, void** out) {
	void* r = NULL;
	if (fl & 4) { const PeModule* const at = ModAt(n); if (at) r = at->base; }
	else r = k_modW(n);
	if (out) *out = r;
	return r != NULL;
}
static void* Import(const char* n);
static void* WIN k_procaddr(void* m, const char* n) {
	void* r = NULL;
	if ((uint64_t)n < 0x10000) return NULL;
	if (m == &g_vulkan_handle) r = Modules() && g_mods[0]->resolve ? g_mods[0]->resolve(g_mods[0]->user, n) : NULL;
	else if (m == &g_kernel_handle) r = Import(n);
	else if (ModAt(m)) r = pe_export(ModAt(m), n);
	LOGV("GetProcAddress %s: %p\n", n, r);
	if (!r) Win()->last_error = 127;
	return r;
}
static void WIN k_filetime(uint64_t* t) {
	struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
	*t = (uint64_t)ts.tv_sec * 10000000ull + (uint64_t)ts.tv_nsec / 100 + 116444736000000000ull;
}
static int WIN k_qpc(int64_t* t) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); *t = ts.tv_sec * 10000000ll + ts.tv_nsec / 100; return 1; }
static int WIN k_qpf(int64_t* t) { *t = 10000000; return 1; }
static int CopyText(uint32_t n, uint32_t cap) { return cap && n > cap ? 0 : 1; }
static int WIN k_mb2wc(uint32_t cp, uint32_t fl, const char* s, int n, wch* o, int cap) {
	(void)cp, (void)fl; const int l = n < 0 ? (int)strlen(s) + 1 : n;
	if (!cap) return l;
	if (!CopyText((uint32_t)l, (uint32_t)cap)) { Win()->last_error = 122; return 0; }
	for (int i = 0; i < l; i++) o[i] = (uint8_t)s[i];
	return l;
}
static int WIN k_wc2mb(uint32_t cp, uint32_t fl, const wch* s, int n, char* o, int cap, void* def, void* used) {
	(void)cp, (void)fl, (void)def, (void)used; const int l = n < 0 ? (int)WLen(s) + 1 : n;
	if (!cap) return l;
	if (!CopyText((uint32_t)l, (uint32_t)cap)) { Win()->last_error = 122; return 0; }
	for (int i = 0; i < l; i++) o[i] = s[i] < 128 ? (char)s[i] : '?';
	return l;
}
static void WIN k_debug(const char* s) { LOGV("%s\n", s); }
static void WIN k_raise(uint32_t code, uint32_t fl, uint32_t n, const uint64_t* a) {
	(void)fl, (void)n, (void)a;
	fprintf(stderr, "[helix] exception %08x in the upscaler: not supported here\n", code); abort();
}
static void WIN k_nounwind(void) { fprintf(stderr, "[helix] the upscaler tried to unwind its stack\n"); abort(); }
static void WIN k_capture(void* ctx) { memset(ctx, 0, 1232); }
static void* WIN k_lookup(uint64_t pc, uint64_t* base, void* hist) { (void)pc, (void)hist; if (base) *base = 0; return NULL; }
static void WIN k_sleep(uint32_t ms) { if (!ms) { sched_yield(); return; } struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000}; nanosleep(&ts, NULL); }
static int WIN k_switch(void) { sched_yield(); return 1; }
static int Prot(uint32_t p) {
	switch (p & 0xff) {
	case 0x01: return PROT_NONE;
	case 0x02: return PROT_READ;
	case 0x04: case 0x08: return PROT_READ | PROT_WRITE;
	case 0x10: case 0x20: return PROT_READ | PROT_EXEC;
	default: return PROT_READ | PROT_WRITE | PROT_EXEC;
	}
}
static int WIN k_protect(void* a, size_t n, uint32_t p, uint32_t* old) {
	const uintptr_t lo = (uintptr_t)a & ~4095ull, hi = ((uintptr_t)a + n + 4095) & ~4095ull;
	if (old) *old = 0x04;
	return !mprotect((void*)lo, hi - lo, Prot(p));
}
static size_t WIN k_query(const void* a, uint64_t* o, size_t n) {
	if (n < 48) return 0;
	const uintptr_t page = (uintptr_t)a & ~4095ull;
	o[0] = page, o[1] = ModAt(a) ? (uint64_t)ModAt(a)->base : page, o[2] = 0x04, o[3] = 4096;
	((uint32_t*)o)[8] = 0x1000, ((uint32_t*)o)[9] = 0x04, ((uint32_t*)o)[10] = 0x1000000;
	return 48;
}

// ---- what Microsoft's own compiler wants, in AMD's build ------------------------------------------------------------
static void Dead(const char* what) { fprintf(stderr, "[helix] %s in a DLL\n", what); abort(); }
static void WIN x_dead(void) { Dead("an error nobody catches"); }
static int  WIN x_zero(void) { return 0; }
static int  WIN x_one(void) { return 1; }
static void* WIN x_self(void) { return (void*)-1; }
static uint32_t WIN x_pid(void) { return (uint32_t)getpid(); }
static int  WIN x_feature(uint32_t f) { return f == 6 || f == 10 || f == 13; } // SSE, SSE2, SSE3
static void WIN x_slist(void* l) { memset(l, 0, 16); }
static void WIN x_debugw(const wch* s) { char t[1024]; Narrow(t, sizeof t, s); LOGV("%s\n", t); }
static void WIN x_mtx_init(Crit* c, int type) { (void)type; k_cs_init(c); }
static int  WIN x_mtx_lock(Crit* c) { k_cs_enter(c); return 0; }
static int  WIN x_mtx_unlock(Crit* c) { k_cs_leave(c); return 0; }
typedef struct { char* what; uint8_t mine; } Exc;
static void WIN x_exc_copy(const Exc* from, Exc* to) { to->what = from->mine && from->what ? strdup(from->what) : from->what, to->mine = from->mine && from->what; }
static void WIN x_exc_free(Exc* e) { if (e->mine) free(e->what); e->what = NULL, e->mine = 0; }
static void* WIN x_current(void) { static __thread void* none[2]; return none; }
static int WIN x_vsprintf_s(uint64_t opt, char* out, size_t cap, const char* fmt, void* loc, uint64_t* ap) { return w_vsprintf(opt | 2, out, cap, fmt, loc, ap); }
static int WIN x_vswprintf(uint64_t opt, wch* out, size_t cap, const wch* fmt, void* loc, uint64_t* ap) {
	(void)opt, (void)loc;
	int   n;
	char* t = WinFormatAlloc(fmt, ap, true, &n);
	for (int i = 0; out && cap && i <= n && (size_t)i < cap; i++) out[i] = t && i < n && (size_t)i + 1 < cap ? (uint8_t)t[i] : 0;
	free(t);
	return n;
}
static int WIN x_wcscpy_s(wch* to, size_t n, const wch* from) { size_t i = 0; for (; i + 1 < n && from[i]; i++) to[i] = from[i]; if (n) to[i] = 0; return 0; }
static float  WIN x_exp2f(float x) { return exp2f(x); }
static float  WIN x_roundf(float x) { return roundf(x); }
static float  WIN x_atanf(float x) { return atanf(x); }
static float  WIN x_log2f(float x) { return log2f(x); }
static float  WIN x_sinf(float x) { return sinf(x); }
static float  WIN x_cosf(float x) { return cosf(x); }
static float  WIN x_tanf(float x) { return tanf(x); }
static double WIN x_log2(double x) { return log2(x); }

static const struct { const char* name; void* fn; } kImports[] = {
	{"CreateThread", k_thread}, {"CreateEventW", k_event}, {"SetEvent", k_event_set}, {"WaitForSingleObject", k_wait1}, {"DisableThreadLibraryCalls", x_one}, {"GetCurrentProcessId", x_pid},
	{"GetCurrentProcess", x_self}, {"TerminateProcess", x_dead}, {"IsProcessorFeaturePresent", x_feature}, {"SetUnhandledExceptionFilter", x_zero}, {"UnhandledExceptionFilter", x_dead},
	{"IsDebuggerPresent", x_zero}, {"SetThreadDescription", x_zero}, {"SetThreadPriority", x_one}, {"InitializeSListHead", x_slist}, {"OutputDebugStringW", x_debugw},
	{"?_Xlength_error@std@@YAXPEBD@Z", x_dead}, {"?_Throw_Cpp_error@std@@YAXH@Z", x_dead}, {"_Mtx_init_in_situ", x_mtx_init}, {"_Mtx_lock", x_mtx_lock}, {"_Mtx_unlock", x_mtx_unlock},
	{"__std_terminate", x_dead}, {"__std_exception_copy", x_exc_copy}, {"__std_exception_destroy", x_exc_free}, {"_CxxThrowException", x_dead}, {"__current_exception", x_current},
	{"__current_exception_context", x_current}, {"__C_specific_handler", x_dead}, {"__CxxFrameHandler4", x_dead}, {"__std_type_info_destroy_list", x_zero}, {"_callnewh", x_zero},
	{"__stdio_common_vsprintf_s", x_vsprintf_s}, {"__stdio_common_vswprintf", x_vswprintf}, {"__stdio_common_vswprintf_s", x_vswprintf}, {"wcscpy_s", x_wcscpy_s},
	{"exp2f", x_exp2f}, {"roundf", x_roundf}, {"atanf", x_atanf}, {"log2f", x_log2f}, {"sinf", x_sinf}, {"cosf", x_cosf}, {"tanf", x_tanf}, {"log2", x_log2},
	{"_invalid_parameter_noinfo_noreturn", x_dead}, {"_seh_filter_dll", x_zero}, {"_configure_narrow_argv", x_zero}, {"_initialize_narrow_environment", x_zero}, {"_crt_atexit", x_zero},
	{"_cexit", x_zero}, {"terminate", x_dead},
	{"__acrt_iob_func", w_iob}, {"__stdio_common_vfprintf", w_vfprintf}, {"__stdio_common_vfwprintf", w_vfwprintf},
	{"__stdio_common_vsprintf", w_vsprintf}, {"_wfopen", w_wfopen}, {"fclose", w_fclose}, {"fflush", w_fflush},
	{"fputc", w_fputc}, {"fputs", w_fputs}, {"fputwc", w_fputwc}, {"fread", w_fread}, {"fwrite", w_fwrite},
	{"_lock_file", w_lock_file}, {"_unlock_file", w_unlock_file}, {"_assert", w_assert},
	{"_beginthreadex", w_beginthreadex}, {"_errno", w_errno}, {"_execute_onexit_table", w_onexit_run},
	{"_initialize_onexit_table", w_onexit_init}, {"_register_onexit_function", w_onexit_reg}, {"_initterm", w_initterm},
	{"_initterm_e", w_initterm_e}, {"abort", w_abort}, {"strerror", w_strerror}, {"atoi", w_atoi},
	{"mbrtowc", w_mbrtowc}, {"strtof", w_strtof}, {"strtol", w_strtol}, {"strtoll", w_strtoll}, {"strtoul", w_strtoul},
	{"strtoull", w_strtoull}, {"wcrtomb", w_wcrtomb}, {"wcstod", w_wcstod}, {"wcstol", w_wcstol}, {"wcstoll", w_wcstoll},
	{"wcstoul", w_wcstoul}, {"wcstoull", w_wcstoull}, {"getenv", w_getenv}, {"memchr", w_memchr}, {"memcmp", w_memcmp},
	{"memcpy", w_memcpy}, {"memmove", w_memcpy}, {"strstr", w_strstr}, {"memset", w_memset}, {"strcmp", w_strcmp},
	{"strlen", w_strlen}, {"strnlen", w_strnlen}, {"wcslen", w_wcslen}, {"wcsnlen", w_wcsnlen}, {"_aligned_free", w_free},
	{"_aligned_malloc", w_aligned_malloc}, {"calloc", w_calloc}, {"free", w_free}, {"malloc", w_malloc},
	{"realloc", w_realloc}, {"___lc_codepage_func", w_codepage}, {"___mb_cur_max_func", w_mbcurmax},
	{"localeconv", w_localeconv},
	{"AcquireSRWLockExclusive", k_srw_lock}, {"ReleaseSRWLockExclusive", k_srw_unlock},
	{"TryAcquireSRWLockExclusive", k_srw_try}, {"SleepConditionVariableSRW", k_cv_sleep},
	{"WakeAllConditionVariable", k_cv_wakeall}, {"WakeConditionVariable", k_cv_wake}, {"CloseHandle", k_close},
	{"CreateFileW", k_createfile}, {"DeleteFileW", k_deletefile}, {"GetFileSizeEx", k_filesize}, {"ReadFile", k_readfile},
	{"WriteFile", k_writefile}, {"SetFilePointerEx", k_seek}, {"InitializeCriticalSection", k_cs_init},
	{"DeleteCriticalSection", k_cs_delete}, {"EnterCriticalSection", k_cs_enter}, {"TryEnterCriticalSection", k_cs_try},
	{"LeaveCriticalSection", k_cs_leave}, {"InitOnceExecuteOnce", k_once}, {"FlsAlloc", k_fls_alloc},
	{"FlsGetValue", k_fls_get}, {"FlsSetValue", k_fls_set}, {"GetCurrentThreadId", k_tid}, {"GetThreadId", k_thread_id},
	{"GetEnvironmentVariableA", k_getenv}, {"GetLastError", k_lasterror}, {"GetModuleFileNameW", k_modfile},
	{"GetModuleHandleA", k_modA}, {"GetModuleHandleW", k_modW}, {"GetModuleHandleExW", k_modExW}, {"LoadLibraryA", k_modA},
	{"GetProcAddress", k_procaddr}, {"GetSystemTimeAsFileTime", k_filetime}, {"QueryPerformanceCounter", k_qpc},
	{"QueryPerformanceFrequency", k_qpf}, {"MultiByteToWideChar", k_mb2wc}, {"WideCharToMultiByte", k_wc2mb},
	{"OutputDebugStringA", k_debug}, {"RaiseException", k_raise}, {"RtlCaptureContext", k_capture},
	{"RtlLookupFunctionEntry", k_lookup}, {"RtlRestoreContext", k_nounwind}, {"RtlUnwindEx", k_nounwind},
	{"RtlVirtualUnwind", k_nounwind}, {"Sleep", k_sleep}, {"SwitchToThread", k_switch}, {"VirtualProtect", k_protect},
	{"VirtualQuery", k_query}, {"WaitForSingleObjectEx", k_wait},
};
static void* Import(const char* n) {
	for (size_t i = 0; i < sizeof kImports / sizeof *kImports; i++) if (!strcmp(kImports[i].name, n)) return kImports[i].fn;
	return NULL;
}

// ---- the image ----------------------------------------------------------------------------------------------------
#define FAIL(...) do { snprintf(err, errlen, __VA_ARGS__); goto fail; } while (0)
static uint32_t U32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t U64(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint16_t U16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }

PeModule* pe_load(const char* path, PeResolve resolve, void* user, char* err, size_t errlen) {
	PeModule* m = NULL;
	uint8_t*  f = MAP_FAILED;
	size_t    fs = 0;
	const uint32_t slot = Modules(); // one loads at a time (hx.c, fg.c)
	if (slot == MODULES) { snprintf(err, errlen, "too many DLLs"); return NULL; }
	const int fd = open(path, O_RDONLY | O_CLOEXEC);
	struct stat st;
	if (fd < 0 || fstat(fd, &st)) { snprintf(err, errlen, "%s: %s", path, strerror(errno)); if (fd >= 0) close(fd); return NULL; }
	fs = (size_t)st.st_size;
	if (fs > 4096) f = mmap(NULL, fs, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (f == MAP_FAILED) FAIL("%s: cannot map the file", path);
	const uint32_t pe = U32(f + 0x3c);
	if (f[0] != 'M' || f[1] != 'Z' || pe > 4096 - 264 || U32(f + pe) != 0x4550 || U16(f + pe + 4) != 0x8664 || U16(f + pe + 24) != 0x20b)
		FAIL("%s is not an x64 DLL", path);
	const uint8_t* o = f + pe + 24;
	const uint32_t ns = U16(f + pe + 6), osz = U16(f + pe + 20), img = U32(o + 56), hdr = U32(o + 60);
	const uint64_t want = U64(o + 24);
	const uint8_t* s = o + osz;
	if (s + 40 * ns > f + fs || hdr > fs || img > (256u << 20)) FAIL("%s: damaged header", path);
	m = calloc(1, sizeof *m);
	if (!m) FAIL("out of memory");
	m->size = (img + 4095) & ~4095u;
	snprintf(m->path, sizeof m->path, "%s", path);
	m->base = mmap(NULL, m->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (m->base == MAP_FAILED) { m->base = NULL; FAIL("no memory for the image"); }
	uint8_t* const b = m->base;
	memcpy(b, f, hdr);
	for (uint32_t i = 0; i < ns; i++) {
		const uint32_t vs = U32(s + 40 * i + 8), va = U32(s + 40 * i + 12), rs = U32(s + 40 * i + 16), rp = U32(s + 40 * i + 20);
		const uint32_t n = rs < vs || !vs ? rs : vs;
		if ((uint64_t)va + n > m->size || (uint64_t)rp + n > fs) FAIL("%s: damaged section %u", path, i);
		memcpy(b + va, f + rp, n);
	}
#define DIR(i) U32(o + 112 + 8 * (i))
#define DIRSZ(i) U32(o + 116 + 8 * (i))
	const uint64_t delta = (uint64_t)b - want;
	for (uint32_t p = DIR(5), end = DIR(5) + DIRSZ(5); p && p + 8 <= end && end <= m->size;) {
		const uint32_t page = U32(b + p), n = U32(b + p + 4);
		if (n < 8) break;
		for (uint32_t k = 8; k + 2 <= n; k += 2) {
			const uint16_t e = U16(b + p + k);
			if (e >> 12 == 10 && page + (e & 0xfff) + 8 <= m->size) {
				const uint64_t v = U64(b + page + (e & 0xfff)) + delta;
				memcpy(b + page + (e & 0xfff), &v, 8);
			} else if (e >> 12) FAIL("%s: relocation type %u", path, e >> 12);
		}
		p += n;
	}
	for (uint32_t d = DIR(1); d && U32(b + d + 12); d += 20) {
		const bool     vk = !strcasecmp((const char*)b + U32(b + d + 12), "vulkan-1.dll");
		const uint32_t names = U32(b + d) ? U32(b + d) : U32(b + d + 16), iat = U32(b + d + 16);
		for (uint32_t k = 0; U64(b + names + 8 * k); k++) {
			const uint64_t v = U64(b + names + 8 * k);
			const char*    n = v >> 63 ? "(ordinal)" : (const char*)b + (v & 0x7fffffff) + 2;
			void*          fn = v >> 63 ? NULL : vk ? (resolve ? resolve(user, n) : NULL) : Import(n);
			if (!fn) FAIL("the DLL needs %s from %s, which is not provided", n, (const char*)b + U32(b + d + 12));
			memcpy(b + iat + 8 * k, &fn, 8);
		}
	}
	m->exp_rva = DIR(0), m->exp_size = DIRSZ(0), m->entry = U32(o + 16), m->resolve = resolve, m->user = user;
	if (DIR(9)) {
		const uint8_t* t = b + DIR(9);
		m->tls_raw       = (uint8_t*)U64(t);
		m->tls_raw_size  = U64(t + 8) - U64(t);
		m->tls_size      = m->tls_raw_size + U32(t + 32);
		m->tls_index     = slot;
		memcpy((void*)U64(t + 16), &m->tls_index, 4);
		m->tls_callbacks = (void*)U64(t + 24);
	}
	for (uint32_t i = 0; i < ns; i++) {
		const uint32_t vs = U32(s + 40 * i + 8), va = U32(s + 40 * i + 12), ch = U32(s + 40 * i + 36);
		const int      p = (ch & 0x40000000 ? PROT_READ : 0) | (ch & 0x80000000 ? PROT_WRITE : 0) | (ch & 0x20000000 ? PROT_EXEC : 0);
		if (mprotect(b + va, (vs + 4095) & ~4095u, p)) FAIL("mprotect: %s", strerror(errno));
	}
	munmap(f, fs);
	f     = MAP_FAILED;
	g_mods[slot] = m;
	__atomic_store_n(&g_nmod, slot + 1, __ATOMIC_RELEASE);
	for (void** cb = m->tls_callbacks; cb && *cb; cb++) pe_call(*cb, (uint64_t)b, 1, 0, 0);
	if (m->entry && !(uint32_t)pe_call(b + m->entry, (uint64_t)b, 1, 0, 0)) {
		snprintf(err, errlen, "%s: its DllMain refused to start", path); // it stays: this thread has its data already
		return NULL;
	}
	LOGV("%s at %p\n", path, (void*)b);
	return m;
fail:
	if (f != MAP_FAILED) munmap(f, fs);
	if (m && m->base) munmap(m->base, m->size);
	free(m);
	return NULL;
}

void* pe_export(PeModule* m, const char* name) {
	if (!m->exp_rva) return NULL;
	const uint8_t* e = m->base + m->exp_rva;
	const uint32_t n = U32(e + 24), fns = U32(e + 28), nms = U32(e + 32), ord = U32(e + 36);
	for (uint32_t i = 0; i < n; i++)
		if (!strcmp((const char*)m->base + U32(m->base + nms + 4 * i), name))
			return m->base + U32(m->base + fns + 4u * U16(m->base + ord + 2 * i));
	return NULL;
}
