// The motion sensor of the pad itself. Steam Input hands a game a pad without one, but the real pad's reports can be read by more than one
// program (hidraw), so this only listens: nothing is sent to the pad, its buttons are Steam's business. Which pads: those whose reports are
// known to carry the sensor and that SteamOS lets a player's programs read: DualShock 4, DualSense, Switch Pro, 8BitDo Ultimate 2 Wireless
// in its D-input mode (in its Xbox mode it reports no motion at all).
#define _GNU_SOURCE
#include "bcps_motion.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/hidraw.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#define RAD (3.14159265f / 180.0f)
#define G   9.80665f

enum { NONE, DS4, DUALSENSE, SWITCH, BITDO };
static int Kind(uint16_t vendor, uint16_t product) {
	if (vendor == 0x054c) return product == 0x05c4 || product == 0x09cc || product == 0x0ba0 ? DS4 : product == 0x0ce6 || product == 0x0df2 ? DUALSENSE : NONE;
	return vendor == 0x057e && product == 0x2009 ? SWITCH : vendor == 0x2dc8 && product == 0x6012 ? BITDO : NONE;
}
static int16_t At(const uint8_t* p) { return (int16_t)(p[0] | p[1] << 8); }

bool MotionPadInit(MotionPad* p, uint16_t vendor, uint16_t product, bool bluetooth) {
	const int kind = Kind(vendor, product);
	*p = (MotionPad){.vendor = vendor, .product = product, .bluetooth = bluetooth};
	const float gyro = kind == SWITCH ? 936.0f / 13371.0f : 2000.0f / 32767.0f, accel = kind == SWITCH || kind == BITDO ? 4096.0f : 8192.0f;
	for (int i = 0; i < 3; i++) p->gyro_scale[i] = gyro * RAD, p->accel_scale[i] = G / accel;
	return kind != NONE;
}
// Sony's pads carry their calibration: the turn rates and pulls they were tried with, and what they reported then.
void MotionPadCalibrate(MotionPad* p, const uint8_t* r, int size) {
	const int kind = Kind(p->vendor, p->product);
	if ((kind != DS4 && kind != DUALSENSE) || size < 35) return;
	const bool  apart = kind == DS4 && p->bluetooth && r[0] == 5; // all the plus values first, then all the minus ones
	const float turn  = (float)At(r + 19) + (float)At(r + 21);
	MotionPad   n     = *p;
	for (int i = 0; i < 3; i++) {
		const float zero = At(r + 1 + 2 * i), plus = At(r + (apart ? 7 + 2 * i : 7 + 4 * i)), minus = At(r + (apart ? 13 + 2 * i : 9 + 4 * i));
		const float span = (plus > zero ? plus - zero : zero - plus) + (minus > zero ? minus - zero : zero - minus);
		const float up = At(r + 23 + 4 * i), down = At(r + 25 + 4 * i), two_g = up - down;
		if (!(span > 0) || turn / span < 0.03f || turn / span > 0.12f || two_g < 8192.0f || two_g > 32000.0f) return; // a copy with rubbish in it
		n.gyro_scale[i]  = turn / span * RAD;
		n.accel_scale[i] = 2.0f * G / two_g, n.accel_zero[i] = up - two_g / 2.0f;
	}
	*p = n, p->factory = true;
}
// A sensor that lies still reports some small turn all the same; a game would drift with it. Learnt whenever nothing moves for a second.
static void Still(MotionPad* p, const float v[3], uint64_t now) {
	bool moves = false;
	for (int i = 0; i < 3; i++) {
		if (!p->still || v[i] < p->low[i]) p->low[i] = v[i];
		if (!p->still || v[i] > p->high[i]) p->high[i] = v[i];
		p->sum[i] = p->still ? p->sum[i] + v[i] : v[i];
		moves |= p->high[i] - p->low[i] > 1.5f * RAD || v[i] > 6.0f * RAD || v[i] < -6.0f * RAD;
	}
	if (!p->still++) p->still_from = now;
	if (!moves && (now - p->still_from < 1000000 || p->still < 50)) return;
	for (int i = 0; !moves && i < 3; i++) p->zero[i] = p->sum[i] / (float)p->still;
	p->still = 0;
}
bool MotionPadRead(MotionPad* p, const uint8_t* r, int size, uint64_t now, float gyro[3], float accel[3]) {
	int       at   = -1, samples = 1;
	const int kind = Kind(p->vendor, p->product);
	switch (kind) {
	case DS4: at = size >= 64 && r[0] == 0x01 ? 13 : size >= 64 && r[0] == 0x11 ? 15 : -1; break;
	case DUALSENSE: at = size >= 64 && r[0] == 0x01 ? 16 : size >= 64 && r[0] == 0x31 ? 17 : -1; break;
	case SWITCH: at = size >= 49 && r[0] == 0x30 ? 13 : -1, samples = 3; break;
	case BITDO: at = size >= 34 && (r[0] == 0x01 || r[0] == 0x03 || r[0] == 0x04) ? 15 : -1; break;
	default: break;
	}
	if (at < 0) return false;
	float g[3] = {0}, a[3] = {0};
	for (int k = 0; k < samples; k++) {
		const uint8_t* s = r + at + 12 * k;
		for (int i = 0; i < 3; i++) {
			g[i] += At(s + (kind == DS4 || kind == DUALSENSE ? 0 : 6) + 2 * i) / (float)samples;
			a[i] += At(s + (kind == DS4 || kind == DUALSENSE ? 6 : 0) + 2 * i) / (float)samples;
		}
	}
	bool silent = true; // switched off, as a Switch Pro is until Steam wants it
	for (int i = 0; i < 3; i++) silent &= g[i] == 0 && a[i] == 0;
	if (silent) return false;
	if (kind == SWITCH || kind == BITDO) { // theirs: x away from the player, y to the left
		const float gx = g[0], ax = a[0];
		g[0] = -g[1], g[1] = g[2], g[2] = -gx;
		a[0] = -a[1], a[1] = a[2], a[2] = -ax;
	}
	for (int i = 0; i < 3; i++) g[i] *= p->gyro_scale[i], accel[i] = (a[i] - p->accel_zero[i]) * p->accel_scale[i];
	Still(p, g, now);
	for (int i = 0; i < 3; i++) gyro[i] = g[i] - p->zero[i];
	return true;
}

static struct {
	MotionSink  sink;
	atomic_bool off;
} s;
typedef struct {
	int       fd;
	char      name[16];
	MotionPad pad;
} Open;
enum { PADS = 4 };

static uint64_t Now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}
static bool Identity(const char* name, unsigned* bus, unsigned* vendor, unsigned* product) {
	char path[96], line[128];
	snprintf(path, sizeof path, "/sys/class/hidraw/%.15s/device/uevent", name);
	FILE* f  = fopen(path, "re");
	bool  ok = false;
	while (f && !ok && fgets(line, sizeof line, f)) ok = sscanf(line, "HID_ID=%x:%x:%x", bus, vendor, product) == 3;
	if (f) fclose(f);
	return ok;
}
static void Look(Open* o) {
	DIR* d = opendir("/sys/class/hidraw");
	if (!d) return;
	for (struct dirent* e; (e = readdir(d));) {
		unsigned bus, vendor, product;
		int      free = -1;
		bool     have = strncmp(e->d_name, "hidraw", 6) != 0 || strlen(e->d_name) >= sizeof o->name;
		for (int i = PADS; i--;) {
			if (o[i].fd < 0) free = i;
			else have |= !strcmp(o[i].name, e->d_name);
		}
		MotionPad p;
		if (have || free < 0 || !Identity(e->d_name, &bus, &vendor, &product) || !MotionPadInit(&p, (uint16_t)vendor, (uint16_t)product, bus == 5)) continue;
		char path[32];
		snprintf(path, sizeof path, "/dev/%.15s", e->d_name);
		int fd = open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
		if (fd < 0) fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
		if (fd < 0) continue;
		if (vendor == 0x054c) {
			uint8_t   r[64] = {Kind((uint16_t)vendor, (uint16_t)product) == DS4 && bus != 5 ? 2 : 5};
			const int n     = ioctl(fd, HIDIOCGFEATURE(sizeof r), r);
			if (n > 0) MotionPadCalibrate(&p, r, n);
		}
		o[free] = (Open){.fd = fd, .pad = p};
		strcpy(o[free].name, e->d_name);
		fprintf(stderr, "[motion] pad %04x:%04x over %s%s\n", vendor, product, bus == 5 ? "Bluetooth" : "USB", p.factory ? ", calibrated" : "");
	}
	closedir(d);
}
// BCPS_MOTION_TEST=<degrees>:<seconds>: no pad; one that is turned to the left and back, so far and as often. For the way into the game.
static void Swing(const char* how) {
	float far = 30, every = 4;
	sscanf(how, "%f:%f", &far, &every);
	for (const uint64_t from = Now();; usleep(4000)) {
		const float x = 2.0f * 3.14159265f * (float)(Now() - from) * 1e-6f / every;
		s.sink((float[3]){0, far * RAD * 2.0f * 3.14159265f / every * cosf(x), 0}, (float[3]){0, G, 0}, Now());
	}
}
static void* Follow(void* unused) {
	(void)unused;
	pthread_setname_np(pthread_self(), "BCPS:Motion");
	const char* test = getenv("BCPS_MOTION_TEST");
	if (test) Swing(test);
	Open     o[PADS];
	uint64_t looked = 0, from[PADS] = {0}, said = 0;
	float    gyro[3], accel[3] = {0, G, 0};
	bool     turns = false;
	int      lead = -1; // one pad moves the game: the first that reports motion, until it is gone
	for (int i = 0; i < PADS; i++) o[i].fd = -1;
	for (;;) {
		const uint64_t now = Now();
		if (!looked || now - looked > 2000000) Look(o), looked = now;
		struct pollfd f[PADS];
		for (int i = 0; i < PADS; i++) f[i] = (struct pollfd){.fd = o[i].fd, .events = POLLIN};
		(void)poll(f, PADS, turns ? 100 : 2000);
		// Gone or silent in the middle of a turn: a game would go on turning for good.
		if (turns && (lead < 0 || Now() - from[lead] > 200000)) turns = false, s.sink((float[3]){0}, accel, Now());
		for (int i = 0; i < PADS; i++) {
			if (o[i].fd < 0 || !f[i].revents) continue;
			uint8_t r[128];
			ssize_t n;
			bool    got = false;
			while ((n = read(o[i].fd, r, sizeof r)) > 0) got |= MotionPadRead(&o[i].pad, r, (int)n, Now(), gyro, accel); // the newest counts
			if (n == 0 || (errno != EAGAIN && errno != EINTR)) {
				close(o[i].fd), o[i].fd = -1;
				if (lead == i) lead = -1;
				continue;
			}
			if (!got) continue;
			if (lead < 0) {
				lead = i;
				if (said++ < 20) fprintf(stderr, "[motion] the pad reports it\n");
			}
			// Pads report up to 1000 times a second, a console reads 250.
			if (lead == i && !atomic_load(&s.off) && Now() - from[i] >= 3500) from[i] = Now(), turns = true, s.sink(gyro, accel, from[i]);
		}
	}
	return NULL;
}
void MotionWanted(bool on) { atomic_store(&s.off, !on); }
void MotionStart(MotionSink sink) {
	static atomic_flag once = ATOMIC_FLAG_INIT;
	const char*        e    = getenv("BCPS_MOTION");
	if ((e && *e == '0') || atomic_flag_test_and_set(&once)) return;
	s.sink = sink;
	pthread_t t;
	if (!pthread_create(&t, NULL, Follow, NULL)) pthread_detach(t);
}
