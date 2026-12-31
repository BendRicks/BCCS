// SPDX-License-Identifier: GPL-2.0-or-later
//
// The camera among a shader's constants, for any game: sixteen floats that take a point of the world (or of a model) to clip space
// by a perspective have a form nothing else has. With their rows as r0..r3 and w = r3 * p: r2 is along r3, r0 and r1 stand at right
// angles to r3 and to each other, and r1 is as much longer than r0 as the picture is wide.
#pragma once
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct {
	float m[16];     // rows, for columns: clip = m * p; divided by the length of r3
	float x[3], y[3], z[3], pos[3]; // the eye's axes (z: ahead) and place, in the space of p
	float sx, sy;    // 1 / tan of half the angles
	float jx, jy;    // what is added to the picture's x and y everywhere (a shift by part of a pixel), clip units
	float a, b;      // depth = a + b / w, before the viewport
	bool  columns;   // it lies in memory by columns
	bool  plain;     // the axes are 0 and 1 and the place is 0: the projection alone
} BcpsCam;

static inline float CamDot(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// F: sixteen floats. WIDE: width / height of the picture.
static inline bool BcpsCamOf(const float* f, bool columns, float wide, BcpsCam* c) {
	float m[4][4];
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++) m[i][j] = columns ? f[4 * j + i] : f[4 * i + j];
	const float n = sqrtf(CamDot(m[3], m[3]));
	if (!(n > 1e-6f && n < 1e6f)) return false;
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++) {
			m[i][j] /= n;
			if (!(fabsf(m[i][j]) < 1e9f)) return false; // no number at all, too
		}
	const float* const z = m[3];
	const float a = CamDot(m[2], z), jx = CamDot(m[0], z), jy = CamDot(m[1], z);
	float x[3], y[3], off = 0;
	for (int j = 0; j < 3; j++) off += fabsf(m[2][j] - a * z[j]), x[j] = m[0][j] - jx * z[j], y[j] = m[1][j] - jy * z[j];
	if (off > 2e-3f || fabsf(a) > 4 || fabsf(jx) > 0.05f || fabsf(jy) > 0.05f) return false;
	const float sx = sqrtf(CamDot(x, x)), sy = sqrtf(CamDot(y, y)), b = m[2][3] - a * z[3];
	if (!(sx > 0.2f && sx < 40 && fabsf(sy / sx / wide - 1) < 0.02f && fabsf(CamDot(x, y)) < 2e-3f * sx * sy) || !(fabsf(b) > 1e-7f)) return false;
	memcpy(c->m, m, sizeof m);
	const float tx = (m[0][3] - jx * z[3]) / sx, ty = (m[1][3] - jy * z[3]) / sy;
	c->plain = true;
	for (int j = 0; j < 3; j++) {
		c->x[j] = x[j] / sx, c->y[j] = y[j] / sy, c->z[j] = z[j];
		c->pos[j] = -(c->x[j] * tx + c->y[j] * ty + z[j] * z[3]);
		if (fabsf(z[j]) != (j == 2) || fabsf(c->pos[j]) > 1e-6f) c->plain = false;
	}
	c->sx = sx, c->sy = sy, c->jx = jx, c->jy = jy, c->a = a, c->b = b, c->columns = columns;
	return true;
}
static inline bool BcpsCamAt(const float* f, float wide, BcpsCam* c) {
	// The quick part, for most of what is looked at: a length of r3 that is no number, zero or huge.
	return BcpsCamOf(f, false, wide, c) || BcpsCamOf(f, true, wide, c);
}
// O: from clip space of NOW to clip space of LAST (rows). Points fixed in P's space.
static inline bool BcpsCamBack(const float* last, const float* now, float* o) {
	double m[4][8];
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 8; j++) m[i][j] = j < 4 ? now[4 * i + j] : i == j - 4;
	for (int k = 0; k < 4; k++) {
		int b = k;
		for (int i = k + 1; i < 4; i++) if (fabs(m[i][k]) > fabs(m[b][k])) b = i;
		if (!(fabs(m[b][k]) > 1e-12)) return false;
		for (int j = 0; j < 8; j++) { const double t = m[k][j]; m[k][j] = m[b][j], m[b][j] = t; }
		const double d = m[k][k];
		for (int j = 0; j < 8; j++) m[k][j] /= d;
		for (int i = 0; i < 4; i++) if (i != k) { const double q = m[i][k]; for (int j = 0; j < 8; j++) m[i][j] -= q * m[k][j]; }
	}
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++) {
			double s = 0;
			for (int k = 0; k < 4; k++) s += (double)last[4 * i + k] * m[k][j + 4];
			o[4 * i + j] = (float)s;
		}
	return true;
}
