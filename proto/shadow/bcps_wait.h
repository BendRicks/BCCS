// SPDX-License-Identifier: GPL-2.0-or-later
//
// Waiting for another thread without keeping a core busy: MONITORX watches the cache line, MWAITX stops the core until
// somebody writes to it or the time is up. As quick as a loop of PAUSE and next to no power (six waiting threads on the
// BC-250: +0.8 W, a PAUSE loop +6 W), and the other half of the core runs faster. BCPS_MWAIT=0: PAUSE.
// BcpsWait(p, us) must be used as: while (!done) { BcpsArm(p); if (done) break; BcpsWait(us); }
#pragma once
#include <stdint.h>
#include <stdlib.h>

#if defined(__x86_64__) && defined(__linux__)
#include <cpuid.h>
#include <x86intrin.h>
static inline uint32_t BcpsWaitTsc(void) { // TSC ticks per microsecond, 0: no MWAITX
	static uint32_t v = ~0u;
	uint32_t        r = __atomic_load_n(&v, __ATOMIC_RELAXED);
	if (r == ~0u) {
		unsigned    a = 0, b = 0, c = 0, d = 0;
		const char* e = getenv("BCPS_MWAIT");
		// Any rate near the real one will do: 3200 is at most a factor of 1.3 off on this chip.
		r = !(e && *e == '0') && __get_cpuid(0x80000001u, &a, &b, &c, &d) && (c >> 29 & 1) ? 3200 : 0;
		__atomic_store_n(&v, r, __ATOMIC_RELAXED);
	}
	return r;
}
static inline void BcpsArm(const volatile void* p) {
	if (BcpsWaitTsc()) __asm__ volatile(".byte 0x0f,0x01,0xfa" : : "a"(p), "c"(0), "d"(0) : "memory");
}
static inline void BcpsWait(uint32_t us) {
	const uint32_t t = BcpsWaitTsc();
	if (t) __asm__ volatile(".byte 0x0f,0x01,0xfb" : : "a"(0), "b"(t * us), "c"(2) : "memory");
	else __builtin_ia32_pause();
}
#else
static inline void BcpsArm(const volatile void* p) { (void)p; }
static inline void BcpsWait(uint32_t us) {
	(void)us;
#if defined(__x86_64__)
	__builtin_ia32_pause();
#else
	__asm__ volatile("yield");
#endif
}
#endif
// Waits while COND holds: COND changes with a write to the line of P.
#define BCPS_WAIT_WHILE(p, cond) while (cond) { BcpsArm(p); if (!(cond)) break; BcpsWait(50); }
// A pause of about US microseconds for conditions nobody announces (memory the GPU writes is not cached: no line to watch).
static inline void BcpsRest(uint32_t us) {
	uint64_t line = 0;
	BcpsArm(&line);
	BcpsWait(us);
}
