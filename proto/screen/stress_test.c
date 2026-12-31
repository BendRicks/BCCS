// stress_test LISTS: FSR 1 from 720p to 4K and a copy of a part, list after list without a window; counts ends that were not written.
#define _GNU_SOURCE
#include "bcps_screen.c"
int main(int argc, char** argv) {
	const int N = argc > 1 ? atoi(argv[1]) : 1000;
	Bo in, mid, out;
	if (GpuOpen()) return 1;
	for (int i = 0; i < P_N; i++) if (GpuProgram(&prog[i])) return 1;
	if (GpuMake(&in, 1280 * 720 * 4, VA_CPU, GPU_GTT_WC, true) || GpuMake(&mid, 3840 * 2176 * 4, VA_MID, GPU_GTT_WC, false) || GpuMake(&out, 3840 * 2176 * 4, VA_KEEP, GPU_GTT_WC, false)) return 1;
	const Img a = {&in, 1280, 720, 0, BCPS_SCREEN_RGBA8}, b = {&mid, 3840, 2176, TILED, BCPS_SCREEN_RGBA8}, c = {&out, 3840, 2176, TILED, BCPS_SCREEN_RGBA8};
	double sum = 0, most = 0;
	int    bad = 0;
	for (int i = 0; i < N; i++) {
		const float iw = 1.0f / 1280, ih = 1.0f / 720, z = 1.0f / 3;
		Par e = {.c = {F(z), F(z), F(0.5f * z - 0.5f), F(0.5f * z - 0.5f), F(iw), F(ih), F(iw), F(-ih), F(-iw), F(2 * ih), F(iw), F(2 * ih), 0, F(4 * ih)}, .size = {3840, 2160, 0, 0}, .uv = {1, 1, 1, 1}};
		const Par k = {.c = {F(0.76f), 0}, .rect = {0, 0, 3840, 2160}, .size = {3840, 2160, 1, 0}, .uv = {1, 1, 1, 1}}, q = {.rect = {200, 100, 500, 200}, .size = {3840, 2160, 1, 0}};
		GpuBegin();
		Pass(P_EASU, &a, &b, NULL, &e, 3840, 2160), Pass(P_RCAS, &b, &c, NULL, &k, 3840, 2160);
		if (i & 1) Pass(P_PART, &c, &b, NULL, &q, 500, 200);
		if (GpuEnd()) return printf("list %d did not come back\n", i), 1;
		const double ms = GpuMs(0, 7);
		if (ms <= 0) bad++;
		sum += ms, most = ms > most ? ms : most;
		if (i % 7 == 0) usleep(3000);
	}
	printf("%d lists, %.3f ms each, %.3f the longest, %d without an end\n", N, sum / N, most, bad);
	return bad != 0;
}
