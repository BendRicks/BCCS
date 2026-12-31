// bccs-motion: the motion sensor of the pad in hand, as Steam reads it. Whatever pad Steam knows: there is no list of pads here.
// Steam gives a game a pad without a sensor, but its library answers any program of the game with the raw one: ISteamInput::GetMotionData
// (https://partner.steamgames.com/doc/api/ISteamInput). Two things it wants: the sensor is off until somebody asks for it (the plugin does,
// RequestGyroActive in BCCS/plugin/pad.js), and a shortcut's number is refused, so the program gives none.
// A program of its own because Steam's library is closed and has nothing to do inside the games' process. It writes six floats for each new
// reading: gyro in rad/s, accel in m/s2, x to the right, y up, z towards the player. It ends with the game.
#define _GNU_SOURCE
#include "bcps_motion.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <signal.h>
#include <unistd.h>

typedef struct { float turned[4], accel[3], gyro[3]; } Motion; // InputMotionData_t: steps of 2 g / 32768 and 2000 degrees a second / 32768
#define CALL(object, n, type) ((type)(*(void***)(object))[n]) // the n-th function of the versions asked for below

int main(void) {
	prctl(PR_SET_PDEATHSIG, SIGKILL);
	closefrom(3); // the starter's lock among them
	unsetenv("SteamAppId"), unsetenv("LD_PRELOAD");
	char path[4096];
	snprintf(path, sizeof path, "%s/.steam/sdk64/steamclient.so", getenv("HOME") ?: "");
	void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	void* (*create)(const char*, int*) = lib ? (void* (*)(const char*, int*))dlsym(lib, "CreateInterface") : NULL;
	void*     client = create ? create("SteamClient020", NULL) : NULL;
	const int pipe   = client ? CALL(client, 0, int (*)(void*))(client) : 0;
	const int user   = pipe ? CALL(client, 2, int (*)(void*, int))(client, pipe) : 0;
	void*     input  = user ? CALL(client, 38, void* (*)(void*, int, int, const char*))(client, user, pipe, "SteamInput006") : NULL;
	bool (*alive)(int, int) = lib ? (bool (*)(int, int))dlsym(lib, "Steam_BConnected") : NULL;
	if (!input || !alive || !(CALL(input, 0, bool (*)(void*, bool))(input, true))) return 1; // no Steam: the game sees the pad itself
	Motion   last = {0};
	uint64_t pads[16];
	for (unsigned n = 1;; n++) {
		CALL(input, 3, void (*)(void*, bool))(input, true);
		const int have = CALL(input, 6, int (*)(void*, uint64_t*))(input, pads);
		bool      any  = false;
		for (int i = 0; i < have && i < 16 && !any; i++) {
			const Motion m = CALL(input, 29, Motion (*)(void*, uint64_t))(input, pads[i]);
			if (!m.accel[0] && !m.accel[1] && !m.accel[2]) continue; // without a sensor, or it is off
			any = true;
			if (!memcmp(&m, &last, sizeof m)) continue; // nothing new: asleep
			last = m;
			float out[6];
			MotionFromSteam(m.gyro, m.accel, out, out + 3);
			if (write(1, out, sizeof out) != sizeof out) return 0;
		}
		if (n % 256 == 0 && !alive(user, pipe)) return 1;
		usleep(any ? 4000 : 50000); // a console reads 250 times a second
	}
}
