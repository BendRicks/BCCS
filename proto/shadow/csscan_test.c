// Runs CsScan over dumps of compute shaders (BCPS_NATIVE_CS_DUMP) with made-up descriptors, and compares its answer
// with the real thing: the same code run thread by thread is out of reach here, so the expectations are given by hand.
//   csscan_test FILE [dimx [dimy]] : slot 0..7 are 4 MB buffers at 0x100000000*(slot+1), constants are 0x100+4*index
#include <stdio.h>
#include <stdlib.h>
#include "bcps_csscan.h"
static bool rd(void* u, uint64_t va, uint32_t n, void* out) {
	(void)u;
	for (uint32_t i = 0; i < n / 4; i++) ((uint32_t*)out)[i] = 0x100 + (uint32_t)(va & 0xffff) + i * 4;
	return true;
}
int main(int c, char** v) {
	static uint32_t code[65536];
	FILE* f = fopen(v[1], "rb");
	if (!f) return 1;
	const size_t n = fread(code, 4, 65536, f);
	fclose(f);
	uint8_t table[4096] = {0};
	for (uint32_t i = 0; i < 8; i++) {
		const uint32_t d[4] = {0, i + 1, 4u << 20, 0};
		memcpy(table + 32 * i, d, 16);
	}
	for (int t = 0; t < 3; t++) { // rsrc2: TGID x, y on, 1 or 2 thread ids
		CsScanIn in = {code, n, table, 0x82000000ull, 1u << 7 | (uint32_t)!!t << 8 | (uint32_t)(t == 1) << 11, {c > 2 ? atoi(v[2]) : 100, c > 3 ? atoi(v[3]) : 1, 1}, {64, 1, 1}, rd, NULL};
		if (t == 1) in.thr[0] = 8, in.thr[1] = 8;
		CsDoes o;
		const bool ok = CsScan(&in, &o);
		printf("%s t=%d ok=%d kind=%d dst=%#llx src=%#llx size=%#llx pat=%08x %08x %08x %08x\n", v[1], t, ok, o.kind, (unsigned long long)o.dst,
		       (unsigned long long)o.src, (unsigned long long)o.size, o.pat[0], o.pat[1], o.pat[2], o.pat[3]);
	}
	return 0;
}
