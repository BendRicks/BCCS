// The motion sensor of the pad for the game: read by a program of its own (steam_motion.c), handed on here.
#define _GNU_SOURCE
#include "bcps_motion.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define RAD (3.14159265f / 180.0f)
#define G   9.80665f

extern char** environ;
static struct {
	MotionSink  sink;
	const char* helper;
	atomic_bool off, refused; // by the pad's own sensor, by the game
	int         news;         // an eventfd: one of the two is another
} s = {.news = -1};

static uint64_t Now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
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
static pid_t Start(int* from) {
	int p[2];
	if (pipe2(p, O_CLOEXEC)) return -1;
	posix_spawn_file_actions_t f;
	posix_spawnattr_t          a;
	sigset_t                   none, all;
	sigemptyset(&none), sigfillset(&all), sigdelset(&all, SIGKILL), sigdelset(&all, SIGSTOP);
	posix_spawn_file_actions_init(&f), posix_spawnattr_init(&a);
	posix_spawn_file_actions_adddup2(&f, p[1], 1);
	posix_spawn_file_actions_addopen(&f, 0, "/dev/null", O_RDONLY, 0), posix_spawn_file_actions_addopen(&f, 2, "/dev/null", O_WRONLY, 0);
	posix_spawnattr_setsigmask(&a, &none), posix_spawnattr_setsigdefault(&a, &all);
	posix_spawnattr_setflags(&a, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
	pid_t     pid;
	const int bad = posix_spawn(&pid, s.helper, &f, &a, (char*[]){(char*)s.helper, NULL}, environ);
	posix_spawn_file_actions_destroy(&f), posix_spawnattr_destroy(&a);
	close(p[1]);
	if (bad) return close(p[0]), -1;
	*from = p[0];
	return pid;
}
static bool  Wanted(void) { return !atomic_load(&s.off) && !atomic_load(&s.refused); }
static void* Follow(void* unused) {
	(void)unused;
	pthread_setname_np(pthread_self(), "BCPS:Motion");
	const char* test = getenv("BCPS_MOTION_TEST");
	if (test) Swing(test);
	float m[6], accel[3] = {0, G, 0};
	bool  turns = false, said = false;
	for (;; poll(&(struct pollfd){.fd = s.news, .events = POLLIN}, 1, 5000)) { // it ends when Steam does, and Steam may come back
		uint64_t seen;
		(void)!read(s.news, &seen, sizeof seen);
		while (!Wanted()) poll(&(struct pollfd){.fd = s.news, .events = POLLIN}, 1, -1), (void)!read(s.news, &seen, sizeof seen);
		int         from = -1;
		const pid_t pid  = Start(&from);
		if (pid < 0) return NULL;
		for (;;) {
			struct pollfd p[2] = {{.fd = from, .events = POLLIN}, {.fd = s.news, .events = POLLIN}};
			const int     r    = poll(p, 2, turns ? 200 : -1);
			if (r < 0 && errno == EINTR) continue;
			if (r > 0 && p[1].revents) {
				(void)!read(s.news, &seen, sizeof seen);
				if (!Wanted()) break;
				continue;
			}
			// Gone or silent in the middle of a turn: a game would go on turning for good.
			if (r == 0) {
				turns = false, s.sink((float[3]){0}, accel, Now());
				continue;
			}
			const ssize_t n = read(from, m, sizeof m); // whole ones: a pipe takes as many bytes at once
			if (n < 0 && errno == EINTR) continue;
			if (n != sizeof m) break;
			if (!said) said = true, fprintf(stderr, "[motion] the pad reports it\n");
			for (int i = 0; i < 3; i++) accel[i] = m[3 + i];
			turns = true, s.sink(m, accel, Now());
		}
		if (turns) turns = false, s.sink((float[3]){0}, accel, Now());
		close(from), kill(pid, SIGKILL), waitpid(pid, NULL, 0);
	}
}
static void Change(atomic_bool* what, bool to) {
	if (atomic_exchange(what, to) != to && s.news >= 0) (void)!write(s.news, &(uint64_t){1}, sizeof(uint64_t));
}
void MotionWanted(bool on) { Change(&s.off, !on); }
void MotionNote(const char* what) {
	static atomic_int n;
	if (atomic_fetch_add(&n, 1) >= 50) return;
	const time_t t = time(NULL);
	struct tm    d;
	char         at[16];
	strftime(at, sizeof at, "%T", localtime_r(&t, &d));
	fprintf(stderr, "[motion] %s the game: %s\n", at, what);
}
void MotionAsked(bool on) {
	static atomic_int said = -1;
	if (atomic_exchange(&said, on) != on) MotionNote(on ? "sensor on" : "sensor off");
	Change(&s.refused, !on);
}
void MotionStart(MotionSink sink) {
	static atomic_flag once = ATOMIC_FLAG_INIT;
	const char*        e    = getenv("BCPS_MOTION");
	s.helper                = getenv("BCPS_MOTION_HELPER");
	if ((e && *e == '0') || (!(s.helper && *s.helper) && !getenv("BCPS_MOTION_TEST")) || atomic_flag_test_and_set(&once)) return;
	s.sink = sink, s.news = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
	pthread_t t;
	if (!pthread_create(&t, NULL, Follow, NULL)) pthread_detach(t);
}
