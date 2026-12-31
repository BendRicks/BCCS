// screen_test [SECONDS [W H]] (BCPS_SCREEN_ROWS=1440 for the way over a smaller picture): a window of its own on $DISPLAY, a moving picture of bytes through every pass, a half-transparent
// box over it; reads one picture back and compares. Exit 0: all right.
#include "bcps_screen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <xcb/xcb.h>
static double Now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }
int main(int argc, char** argv) {
	const double secs = argc > 1 ? atof(argv[1]) : 5;
	xcb_connection_t* x = xcb_connect(NULL, NULL);
	if (xcb_connection_has_error(x)) return puts("no X"), 1;
	xcb_screen_t* q = xcb_setup_roots_iterator(xcb_get_setup(x)).data;
	const uint32_t w = argc > 3 ? (uint32_t)atoi(argv[2]) : q->width_in_pixels, h = argc > 3 ? (uint32_t)atoi(argv[3]) : q->height_in_pixels;
	const uint32_t win = xcb_generate_id(x);
	xcb_create_window(x, XCB_COPY_FROM_PARENT, win, q->root, 0, 0, (uint16_t)w, (uint16_t)h, 0, XCB_WINDOW_CLASS_INPUT_OUTPUT, q->root_visual, 0, NULL);
	xcb_map_window(x, win);
	free(xcb_get_input_focus_reply(x, xcb_get_input_focus(x), NULL));
	char err[200] = "";
	if (bcps_screen_open(NULL, win, err, sizeof err)) return puts(err), 1;
	enum { W = 1280, H = 720 };
	uint32_t* px = malloc(W * H * 4);
	uint32_t* ov = calloc((size_t)w * h, 4);
	for (uint32_t y = 100; y < 300 && y < h; y++)
		for (uint32_t i = 200; i < 700 && i < w; i++) ov[y * w + i] = 0x80400000u; // half blue
	const BcpsScreenOver over = {ov, w, 200, 100, 500, 200, 0};
	uint8_t* grab = malloc((size_t)w * h * 4);
	uint8_t* once = malloc((size_t)w * h * 4);
	int      n = 0, bad = 0;
	const double t0 = Now();
	for (; Now() - t0 < secs; n++) {
		for (uint32_t y = 0; y < H; y++)
			for (uint32_t i = 0; i < W; i++) px[y * W + i] = 0xff000000u | (((i + (uint32_t)n * 4) & 255) << 0) | ((y & 255) << 8) | (i < 64 ? 255u << 16 : 0);
		const BcpsScreenPic p = {(uint64_t)n + 1, px, W, H, W, H, 0, BCPS_SCREEN_RGBA8, BCPS_SCREEN_SRGB, 0};
		const int r = bcps_screen_show(&p, w, h, n & 64 ? &over : NULL, n == 70 ? grab : NULL);
		if (r < 0) return puts("not shown"), 1;
		if (n == 70) { // the left edge is blue 255, below the box, and the box adds half of blue 0x80/2
			const uint8_t *a = grab + ((size_t)(h - 8) * w + 2) * 4, *b = grab + ((size_t)200 * w + 400) * 4;
			const uint32_t sx = 400 * W / w, sy = 200 * H / h, red = (sx + 280) & 255, green = sy & 255;
			printf("edge %u %u %u, box %u %u %u, under it about %u %u 0\n", a[0], a[1], a[2], b[0], b[1], b[2], red, green);
			if (w * H == h * W) bad = a[2] != 255 || abs((int)b[0] - (int)red / 2) > 3 || abs((int)b[1] - (int)green / 2) > 3 || abs((int)b[2] - 64) > 3;
		}
		if (n == 60 || n == 80) { // the same picture again, with and without the box: 60 was shown plain, 80 with the box
			bcps_screen_show(&p, w, h, n == 80 ? &over : NULL, grab);
			for (int k = 0; k < 6; k++) {
				const bool box = k & 1;
				if (bcps_screen_again(w, h, box ? &over : NULL, once) < 0) return puts("not shown again"), 1;
				size_t in = 0, out = 0;
				for (uint32_t y = 0; y < h; y++)
					for (uint32_t i = 0; i < w; i++) {
						const bool inside = y >= 100 && y < 300 && i >= 200 && i < 700;
						if (memcmp(grab + ((size_t)y * w + i) * 4, once + ((size_t)y * w + i) * 4, 4)) inside ? in++ : out++;
					}
				const bool ok = !out && (box == (n == 80) ? !in : in > 90000);
				printf("again %d after %d, box %d: %zu differ in it, %zu outside%s\n", k, n, box, in, out, ok ? "" : " WRONG");
				bad |= !ok;
			}
		}
		const double next = t0 + (n + 1) / 60.0;
		if (next > Now()) usleep((useconds_t)((next - Now()) * 1e6));
	}
	BcpsScreenStat st;
	bcps_screen_stat(&st);
	printf("GPU %.3f ms a picture\n", st.gpu_ms);
	printf("%d pictures in %.1f s, shown %llu, left out %llu, copied %llu, %ux%u mode %u%s\n", n, Now() - t0, (unsigned long long)st.shown, (unsigned long long)st.dropped, (unsigned long long)st.copied, st.w, st.h, st.sw_mode, bad ? ", WRONG COLOURS" : "");
	bcps_screen_close();
	return bad;
}
