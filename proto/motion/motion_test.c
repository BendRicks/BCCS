// bcps_motion.c without a pad: reports put together by hand. cc -O1 -Wall -Wextra motion_test.c bcps_motion.c -lm -lpthread
#include "bcps_motion.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int  bad, n;
static void Near(const char* what, const float* got, float x, float y, float z, float by) {
	n++;
	if (fabsf(got[0] - x) > by || fabsf(got[1] - y) > by || fabsf(got[2] - z) > by) bad++, printf("%s: %f %f %f, not %f %f %f\n", what, got[0], got[1], got[2], x, y, z);
}
static void True(const char* what, bool is) {
	n++;
	if (!is) bad++, printf("%s\n", what);
}
static void Put(uint8_t* r, int at, int a, int b, int c) {
	const int v[3] = {a, b, c};
	for (int i = 0; i < 3; i++) r[at + 2 * i] = (uint8_t)v[i], r[at + 2 * i + 1] = (uint8_t)(v[i] >> 8);
}
int main(void) {
	const float dps = 3.14159265f / 180.0f, g = 9.80665f;
	MotionPad   p;
	float       w[3], a[3];
	uint8_t     r[128];
	struct {
		uint16_t vendor, product;
		bool     bt;
		int      id, size, gyro, accel, one_g, turn; // turn: steps for 100 degrees a second
		bool     sony;
	} pads[] = {{0x054c, 0x05c4, false, 1, 64, 13, 19, 8192, 1638, true}, {0x054c, 0x09cc, true, 0x11, 78, 15, 21, 8192, 1638, true}, {0x054c, 0x0ce6, false, 1, 64, 16, 22, 8192, 1638, true},
		{0x054c, 0x0df2, true, 0x31, 78, 17, 23, 8192, 1638, true}, {0x057e, 0x2009, true, 0x30, 49, 19, 13, 4096, 1429, false}, {0x2dc8, 0x6012, false, 4, 34, 21, 15, 4096, 1638, false}};
	for (unsigned k = 0; k < sizeof pads / sizeof *pads; k++) {
		True("known", MotionPadInit(&p, pads[k].vendor, pads[k].product, pads[k].bt));
		memset(r, 0, sizeof r), r[0] = (uint8_t)pads[k].id;
		True("a sensor that is off", !MotionPadRead(&p, r, pads[k].size, 1, w, a));
		const bool sony = pads[k].sony;
		// Lies flat and is turned to the left, 100 degrees a second: y is up in both, but the others call that axis z.
		for (int s = 0; s < (k == 4 ? 3 : 1); s++) {
			Put(r, pads[k].gyro + 12 * s, 0, sony ? pads[k].turn : 0, sony ? 0 : pads[k].turn);
			Put(r, pads[k].accel + 12 * s, 0, sony ? pads[k].one_g : 0, sony ? 0 : pads[k].one_g);
		}
		True("read", MotionPadRead(&p, r, pads[k].size, 1, w, a));
		Near("turn", w, 0, 100 * dps, 0, 0.3f * dps), Near("pull", a, 0, g, 0, 0.02f);
		r[0] = 0x7f, True("another report", !MotionPadRead(&p, r, pads[k].size, 1, w, a));
		r[0] = (uint8_t)pads[k].id, True("a short one", !MotionPadRead(&p, r, 12, 1, w, a));
	}
	True("a pad without one", !MotionPadInit(&p, 0x2dc8, 0x310b, false));
	// Lying still it reports 3 degrees a second: gone after a second, and a real turn stays whole.
	MotionPadInit(&p, 0x2dc8, 0x6012, false), memset(r, 0, sizeof r), r[0] = 4, Put(r, 15, 0, 0, 4096);
	for (int i = 0; i < 1500; i++) Put(r, 21, 0, 0, 49 + i % 5), MotionPadRead(&p, r, 34, 1000000u + 1000u * (unsigned)i, w, a);
	Near("still", w, 0, 0, 0, 0.3f * dps);
	for (int i = 0; i < 1500; i++) Put(r, 21, 0, 0, 51 + 1638), MotionPadRead(&p, r, 34, 9000000u + 1000u * (unsigned)i, w, a);
	Near("a long even turn", w, 0, 100 * dps, 0, 0.3f * dps);
	// Sony's calibration, in both orders.
	for (int bt = 0; bt < 2; bt++) {
		MotionPadInit(&p, 0x054c, 0x09cc, bt), memset(r, 0, sizeof r), r[0] = bt ? 5 : 2;
		Put(r, 1, 4, -6, 2);
		const int plus[3] = {8854, 8844, 9002}, minus[3] = {-8846, -8856, -8998};
		for (int i = 0; i < 3; i++) {
			const int hi = 7 + (bt ? 2 : 4) * i, lo = bt ? 13 + 2 * i : 9 + 4 * i;
			r[hi] = (uint8_t)plus[i], r[hi + 1] = (uint8_t)(plus[i] >> 8), r[lo] = (uint8_t)minus[i], r[lo + 1] = (uint8_t)(minus[i] >> 8);
			const int up = 8192 + 100 * i, down = -8192 + 100 * i;
			r[23 + 4 * i] = (uint8_t)up, r[24 + 4 * i] = (uint8_t)(up >> 8), r[25 + 4 * i] = (uint8_t)down, r[26 + 4 * i] = (uint8_t)(down >> 8);
		}
		Put(r, 19, 540, 540, 0), r[23] = 0, r[24] = 0x20;
		MotionPadCalibrate(&p, r, bt ? 41 : 37);
		True("calibrated", p.factory);
		True("its rate", fabsf(p.gyro_scale[0] - 1080.0f / 17700 * dps) < 1e-6f && fabsf(p.gyro_scale[2] - 1080.0f / 18000 * dps) < 1e-6f);
		True("its middle", fabsf(p.accel_zero[1] - 100) < 0.01f && fabsf(p.accel_scale[1] - g / 8192) < 1e-6f);
	}
	MotionPadInit(&p, 0x054c, 0x05c4, false), memset(r, 0, sizeof r), MotionPadCalibrate(&p, r, 37);
	True("an empty calibration is left out", !p.factory && p.gyro_scale[0] > 0);
	printf("motion: %d checks, %d wrong\n", n, bad);
	return bad != 0;
}
