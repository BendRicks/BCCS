// bcps_motion.c with a made-up helper instead of Steam's. cc -O1 -Wall -Wextra motion_test.c bcps_motion.c -lm -lpthread; ./a.out
#include "bcps_motion.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int bad, n;
static void Near(const char* what, const float* got, float x, float y, float z, float by) {
	n++;
	if (fabsf(got[0] - x) > by || fabsf(got[1] - y) > by || fabsf(got[2] - z) > by) bad++, printf("%s: %f %f %f, not %f %f %f\n", what, got[0], got[1], got[2], x, y, z);
}
static void True(const char* what, bool is) {
	n++;
	if (!is) bad++, printf("%s\n", what);
}
static float        gyro[3], accel[3];
static volatile int calls;
static void         Sink(const float g[3], const float a[3], uint64_t t) {
        (void)t, memcpy(gyro, g, sizeof gyro), memcpy(accel, a, sizeof accel), calls++;
}
int main(int c, char** v) {
	if (c == 1 && getenv("FAKE")) { // the helper: three readings, then silence, then gone; every time it is started
		const float m[6] = {1, 2, 3, 4, 5, 6};
		for (int i = 0; i < 3; i++) usleep(20000), (void)!write(1, m, sizeof m);
		usleep(900000);
		return 0;
	}
	const float g = 9.80665f, dps = 3.14159265f / 180.0f;
	float       w[3], a[3];
	// Measured on 31 December 2026: an 8BitDo pad flat on the table; the same moment read from its own report is accel -0.18 9.91 1.12.
	MotionFromSteam((float[3]){0, 1, 0}, (float[3]){-240, -1875, 16531}, w, a);
	Near("on the table", a, -0.18f, 9.91f, 1.12f, 0.05f), Near("still", w, 0, 0, 0, 0.1f * dps);
	MotionFromSteam((float[3]){0, 0, 1638.4f}, (float[3]){0, 0, 16384}, w, a);
	Near("to the left, 100 degrees a second", w, 0, 100 * dps, 0, 0.01f), Near("flat", a, 0, g, 0, 0.001f);
	MotionFromSteam((float[3]){0, 1638.4f, 0}, (float[3]){16384, 0, 0}, w, a);
	Near("the left side down", w, 0, 0, 100 * dps, 0.01f), Near("on its side", a, g, 0, 0, 0.001f);
	// A sensor that believes in a turn of 1 degree a second about z: a minute of it, with and without the pull. Straight is 30 degrees up.
	for (int held = 0; held < 2; held++) {
		float       q[4] = {0, 0, 0, 1}, z;
		MotionUp    up   = {0};
		const float pull[3] = {0, g * cosf(30 * dps), g * sinf(30 * dps)};
		for (int i = 0; i < 15000; i++) {
			float r[3] = {0, 0, dps};
			if (held) MotionLevel(&up, q, pull, r);
			const float d = 0.002f, p[4] = {q[0], q[1], q[2], q[3]};
			q[0] += (p[3] * r[0] + p[1] * r[2] - p[2] * r[1]) * d, q[1] += (p[3] * r[1] + p[2] * r[0] - p[0] * r[2]) * d;
			q[2] += (p[3] * r[2] + p[0] * r[1] - p[1] * r[0]) * d, q[3] -= (p[0] * r[0] + p[1] * r[1] + p[2] * r[2]) * d;
			z = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
			for (int k = 0; k < 4; k++) q[k] /= z;
		}
		float now[3];
		MotionTurn(q, 1, (float[3]){0, cosf(30 * dps), sinf(30 * dps)}, now);
		const float off = acosf(fminf(1, now[1] * cosf(30 * dps) + now[2] * sinf(30 * dps))) / dps;
		True(held ? "the pull holds it" : "without it goes", held ? off < 1.5f : off > 30), printf("off by %.1f degrees\n", off);
	}
	setenv("FAKE", "1", 1), setenv("BCPS_MOTION_HELPER", v[0], 1);
	MotionStart(Sink), MotionStart(Sink);
	usleep(150000);
	True("three readings, once", calls == 3), Near("gyro", gyro, 1, 2, 3, 0), Near("accel", accel, 4, 5, 6, 0);
	usleep(250000);
	True("silence stops the turn", calls == 4), Near("no turn", gyro, 0, 0, 0, 0), Near("the pull stays", accel, 4, 5, 6, 0);
	usleep(800000);
	MotionWanted(false);
	usleep(100000), calls = 0;
	usleep(5500000);
	True("the game's own pad has a sensor: nothing", calls == 0);
	MotionWanted(true);
	usleep(200000);
	True("wanted again: at once", calls >= 3);
	usleep(6000000);
	True("the helper ended: started again", calls >= 7);
	MotionAsked(true), MotionAsked(false);
	usleep(50000), calls = 0;
	usleep(5500000);
	True("the game turns it off", calls == 0);
	MotionWanted(false), MotionAsked(true);
	usleep(200000);
	True("on, but the pad has its own", calls == 0);
	MotionWanted(true);
	usleep(200000);
	True("both want it", calls >= 3);
	printf("motion: %d checks, %d wrong\n", n, bad);
	return bad != 0;
}
