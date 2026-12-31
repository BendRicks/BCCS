// The motion sensor of the pad itself, beside Steam Input. Steam gives a game a pad of its own that has none.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// gyro in rad/s, accel in m/s2, both as a console's pad has them: x to the right, y up, z towards the player.
typedef void (*MotionSink)(const float gyro[3], const float accel[3], uint64_t time_us);
// Looks for a pad and follows it, on a thread of its own. Only the first call counts. BCPS_MOTION=0: does nothing.
void MotionStart(MotionSink sink);
// off: the pad the game has brings its own.
void MotionWanted(bool on);

typedef struct {
	uint16_t vendor, product;
	bool     bluetooth, factory; // factory: the pad's own calibration is known
	float    gyro_scale[3], accel_scale[3], accel_zero[3]; // rad/s and m/s2 for one step
	float    zero[3], low[3], high[3], sum[3];             // what it reports lying still
	uint32_t still;
	uint64_t still_from;
} MotionPad;
bool MotionPadInit(MotionPad* p, uint16_t vendor, uint16_t product, bool bluetooth);
void MotionPadCalibrate(MotionPad* p, const uint8_t* report, int size);
bool MotionPadRead(MotionPad* p, const uint8_t* report, int size, uint64_t time_us, float gyro[3], float accel[3]);
#ifdef __cplusplus
}
#endif
