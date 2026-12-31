// SPDX-License-Identifier: GPL-2.0-or-later
// cc -O2 -o /tmp/cam_test cam_test.c -lm && /tmp/cam_test
#include "bcps_cam.h"
#include <stdio.h>
#include <stdlib.h>
static float R(float a) { return a * (2 * (float)rand() / (float)RAND_MAX - 1); }
static void Mul(const float* a, const float* b, float* o) { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double s = 0; for (int k = 0; k < 4; k++) s += (double)a[4 * i + k] * b[4 * k + j]; o[4 * i + j] = (float)s; } }
static void View(float* v, float* p) { // a random turn and place
	float q[4], n = 0;
	for (int i = 0; i < 4; i++) q[i] = R(1), n += q[i] * q[i];
	n = sqrtf(n);
	for (int i = 0; i < 4; i++) q[i] /= n;
	const float w = q[0], x = q[1], y = q[2], z = q[3], r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
	for (int i = 0; i < 3; i++) p[i] = R(500);
	for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) v[4 * i + j] = r[3 * i + j]; v[4 * i + 3] = -CamDot(r + 3 * i, p); }
	v[12] = v[13] = v[14] = 0, v[15] = 1;
}
int main(void) {
	int bad = 0, wrong = 0;
	for (int n = 0; n < 200000; n++) {
		float v[16], p[3], m[16], t[16];
		View(v, p);
		const float s = 1.2f + R(0.5f), nr = 0.1f, fr = 1000, sgn = n & 1 ? 1 : -1, wide = 16.0f / 9, jx = R(0.001f);
		const bool rev = n & 2, inf = n & 4;
		const float A = rev ? (inf ? 0 : nr / (nr - fr)) : inf ? 1 : fr / (fr - nr), B = rev ? (inf ? nr : -nr * fr / (nr - fr)) : inf ? -nr : -nr * fr / (fr - nr);
		const float P[16] = {s, 0, jx * sgn, 0, 0, s * wide, 0, 0, 0, 0, A * sgn, B, 0, 0, sgn, 0};
		Mul(P, v, m);
		if (n & 8) { const float k = 1 + R(0.9f); for (int i = 0; i < 4; i++) for (int j = 0; j < 3; j++) m[4 * i + j] *= k; } // a model of another size
		for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) t[4 * i + j] = n & 16 ? m[4 * j + i] : m[4 * i + j];
		BcpsCam c;
		if (!BcpsCamAt(t, wide, &c) || fabsf(c.sx / s - 1) > 1e-3f || (!(n & 8) && (fabsf(c.pos[0] - p[0]) > 0.02f || fabsf(c.jx - jx) > 1e-5f || fabsf(c.b - B) > 1e-3f * fr))) bad++;
		float x[16]; // sixteen numbers of other kinds
		for (int i = 0; i < 16; i++) x[i] = n & 1 ? R(1) : i % 5 ? 0 : R(2);
		if (BcpsCamAt(x, wide, &c) || BcpsCamAt(v, wide, &c)) wrong++;
	}
	float v0[16], v1[16], p[3], b[16], q[4] = {0}, l[4] = {0}, z[4] = {0}, w[4] = {3, 4, 5, 1};
	View(v0, p), View(v1, p), BcpsCamBack(v0, v1, b);
	for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) q[i] += v1[4 * i + j] * w[j], l[i] += v0[4 * i + j] * w[j];
	for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) z[i] += b[4 * i + j] * q[j];
	for (int i = 0; i < 4; i++) bad += fabsf(z[i] - l[i]) > 0.01f;
	printf("%d not found, %d found where there is none\n", bad, wrong);
	return bad || wrong;
}
