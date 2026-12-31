// The motion sensor of the pad, beside Steam Input. Steam gives a game a pad of its own that has none.
#pragma once
#include <stdbool.h>
#include <math.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// gyro in rad/s, accel in m/s2, both as a console's pad has them: x to the right, y up, z towards the player.
typedef void (*MotionSink)(const float gyro[3], const float accel[3], uint64_t time_us);
// Starts BCPS_MOTION_HELPER (steam_motion.c) and hands on what it reads, on a thread of its own. Only the first call counts.
// BCPS_MOTION=0, or no helper: does nothing.
void MotionStart(MotionSink sink);
// off: the pad the game has brings its own.
void MotionWanted(bool on);
// The game's own word (scePadSetMotionSensorState). Until it says anything the sensor is on. off: nothing is read.
void MotionAsked(bool on);
// Into the log, with the time: what else the game asks of the sensor. The first 50 of a run.
void MotionNote(const char* what);

// Steam's numbers (16384 for 1 g, 32768 for 2000 degrees a second) as above. The pull is x to the right, y away from the player, z up; the
// turn about y is the other way round, as with the first Steam Controller (SDL reads that one the same way). Measured on 31 December 2026:
// 29 moves, the pull after each foretold from the turn to 1.2 degrees; with the sign of the pull it is 40.
static inline void MotionFromSteam(const float g[3], const float a[3], float gyro[3], float accel[3]) {
	const float w = 2000.0f / 32768.0f * 3.14159265f / 180.0f, p = 9.80665f / 16384.0f;
	gyro[0] = g[0] * w, gyro[1] = g[2] * w, gyro[2] = g[1] * w;
	accel[0] = a[0] * p, accel[1] = a[2] * p, accel[2] = -a[1] * p;
}

// Which way up the pad is, summed up from its turns, drifts: 20 degrees in ten minutes of play. The pull of the earth holds it, as on the
// console; the heading has nothing to hold it. up: where the pull came from when Q was straight; all zero after a reset. Q (x y z w): from the
// pad to there. RATE, the pad's turn, comes back with a little added towards the truth, for the sum only: the game gets the turn as it is.
typedef struct { float up[3]; } MotionUp;
static inline void MotionTurn(const float q[4], float back, const float v[3], float out[3]) {
	const float x = q[0] * back, y = q[1] * back, z = q[2] * back, w = q[3];
	const float t[3] = {2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])};
	out[0] = v[0] + w * t[0] + y * t[2] - z * t[1], out[1] = v[1] + w * t[1] + z * t[0] - x * t[2], out[2] = v[2] + w * t[2] + x * t[1] - y * t[0];
}
static inline void MotionLevel(MotionUp* m, const float q[4], const float accel[3], float rate[3]) {
	const float n = sqrtf(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]);
	if (n < 0.8f * 9.80665f || n > 1.2f * 9.80665f) return; // it is shaken: the pull is not the earth's alone
	const float a[3] = {accel[0] / n, accel[1] / n, accel[2] / n};
	if (!m->up[0] && !m->up[1] && !m->up[2]) return MotionTurn(q, 1, a, m->up);
	float p[3];
	MotionTurn(q, -1, m->up, p);
	rate[0] += a[1] * p[2] - a[2] * p[1], rate[1] += a[2] * p[0] - a[0] * p[2], rate[2] += a[0] * p[1] - a[1] * p[0];
}
#ifdef __cplusplus
}
#endif
