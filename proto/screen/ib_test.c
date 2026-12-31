// ib_test [LISTS]: does the GPU read the list of commands the processor wrote last, or an older one from its L2? Every list has the same valid packets with other numbers in them, so
// that an old one does no harm; what arrived in memory tells. With a second word: the buffer as it was until 30 December 2026.
#include "bcps_gpu.c"
#include <stdlib.h>
enum { WORDS = 2000 };
int main(int argc, char** argv) {
	const uint32_t lists = argc > 1 ? (uint32_t)atoi(argv[1]) : 5000;
	Bo out;
	if (GpuOpen() || GpuMake(&out, WORDS * 4, 0x700000000000ull >> 4, GPU_GTT, true)) return 1;
	if (argc > 2) GpuFree(&g.list), GpuMake(&g.list, LIST_SIZE, VA_LIST, GPU_GTT, true);
	uint32_t old = 0, lost = 0, first = 0;
	const uint32_t from = (uint32_t)getpid() << 12 | 1; // no number of an earlier run
	for (uint32_t n = from; n < from + lists; n++) {
		GpuBegin();
		GpuUse(&out);
		for (uint32_t i = 0; i < WORDS; i++) {
			const uint64_t va = out.va + i * 4;
			Packet(0x40, 5, (uint32_t[]){5u | 5u << 8 | 1u << 20, n, 0, (uint32_t)va, (uint32_t)(va >> 32)}); // COPY_DATA: a number from the list to memory
		}
		if (GpuEnd()) return puts("no answer"), 1;
		uint32_t bad = 0;
		for (uint32_t i = 0; i < WORDS; i++) bad += ((volatile uint32_t*)out.cpu)[i] != n;
		if (bad && !old++) first = n - from + 1;
		lost += bad;
	}
	printf("%u lists of %u numbers: %u lists with old ones (%u numbers), the first is list %u\n", lists, WORDS, old, lost, first);
	return old != 0;
}
