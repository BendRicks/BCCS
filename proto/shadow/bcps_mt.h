// SPDX-License-Identifier: GPL-2.0-or-later
//
// Two-thread mode (BCPS_NATIVE_TWO_THREADS=1): the GPU command thread builds draws and queues them, a second
// thread runs the native runtime (bcps_native.c) on them. Everything the queue does not carry drains it first
// and then runs on the calling thread, so bcps_native.c still has one user at a time. See bcps_mt.c.

#pragma once
#include "bcps_native.h"

#ifdef __cplusplus
extern "C" {
#endif

extern bool g_tl_on;
void bcps_tl_thread(char c);
void bcps_tl_add(const char* name, uint64_t a, double t0_us);
void bcps_tl_frame(void);
bool bcps_mt_on(void);
void bcps_mt_set_pump(void (*fn)(void)); // called by the front thread while it waits; NULL: none
bool bcps_mt_pump(void);
// Draws built for slot 0 (P4gInput.va_slot 0); the second thread picks the real slot and moves them.
struct BcpsDrawPlan;
// FN runs inside bcps_mt_draw as soon as the draw has its place in the queue: the next builder may go on.
void bcps_mt_on_reserved(void (*fn)(void));
void bcps_mt_on_labels(void (*fn)(void)); // called by bcps_mt_compute before that: queue the labels behind the dispatch (bcps_mt_label_fits)
bool bcps_mt_label_fits(uint64_t addr, uint32_t bytes);
void bcps_mt_builder(int id, void (*take_turn)(void), void (*reads_wait)(void)); // on every builder thread, once
// The front writes guest memory while draws before the write are not built yet. OVER(base, size): 0, or which version of that range the
// builder's operation has to see (0, 0: may there be any); UNDO puts that version's bytes into a copy.
void bcps_mt_over_calls(uint64_t (*over)(uint64_t, uint64_t), void (*undo)(uint64_t, uint64_t, void*));
bool bcps_mt_read_in_place(uint64_t addr, uint32_t bytes); // something queued behind the builders reads it there
extern uint64_t bcps_mt_over_missed; // operations that read such a range in place although it has been written over
bool bcps_mt_takes_turn(void);
uint64_t bcps_mt_errors(void); // operations the native thread gave up, since the start
void bcps_mt_plan(BcpsNativeDraw* d, struct BcpsDrawPlan* scratch); // sets d->plan (BCPS_NATIVE_DELTA_STATE=1)
int  bcps_mt_draw(const BcpsNativeDraw *d, char *err, size_t errlen);
int  bcps_mt_draw_short(const BcpsNativeDraw *d, BcpsTpl *t, char *err, size_t errlen); // 1: use bcps_mt_draw, nothing was queued
// The builders' side of BcpsPark. SLOT: a place for the operation this thread is on, NULL: it waits for its turn as others do; PUT: that is filled.
void bcps_mt_parking(BcpsPark *(*slot)(void), void (*put)(BcpsPark *));
void bcps_mt_park_publish(BcpsPark *k);      // in its turn
void bcps_mt_park_noted(const BcpsPark *k);  // after that: what it reads
void bcps_mt_tpl_init(BcpsTpl *t);
uint64_t bcps_mt_done(void); // the last operation the native thread has finished with
int  bcps_mt_compute(const BcpsNativeCompute *c, char *err, size_t errlen);
// The last bcps_mt_compute ran before it returned (it may have written memory the command stream reads).
bool bcps_mt_last_compute_inline(void);
// PENDING: queued work of the GPU still writes in the ranges.
bool bcps_mt_gpu_dma_on(void);
int  bcps_mt_cp_fill(uint64_t dst, uint32_t num_bytes, uint32_t value, bool is_gds, bool pending, char *err, size_t errlen);
int  bcps_mt_cp_copy(uint64_t dst, uint64_t src, uint32_t num_bytes, bool dst_gds, bool src_gds, bool pending, char *err,
                     size_t errlen);
// An occlusion query: N counters of 8 bytes, 16 apart, at DST once the GPU has got here. VALUE: what they get if it cannot count.
int  bcps_mt_query(uint64_t dst, uint64_t value, uint32_t n, char *err, size_t errlen);
void bcps_mt_query_stats(uint64_t out[4]); // answered, changed since the one before, not written by the GPU, never given to it
int  bcps_mt_gds_op(int kind, uint64_t dst, uint64_t src, uint32_t bytes, uint32_t value, char *err, size_t errlen);
void bcps_mt_finish(void); // everything queued is done, on the GPU too; the caller owns the runtime then
// PENDING: the destination has a queued copy already. QUEUED: the NQUEUED ranges {base, bytes} the GPU will write.
#define BCPS_MT_ROWQ 64
int  bcps_mt_cp_copy_rows(uint64_t dst_base, uint64_t src_base, uint64_t ctl_base, uint32_t dim_x,
                          uint32_t stride, bool pending, uint64_t (*queued)[2], int* nqueued, char *err, size_t errlen);
bool bcps_mt_gpu_rows_on(void);
// Wait until the second thread has processed everything queued; the caller then owns the native runtime until
// its next bcps_mt_* call. No-op when the mode is off.
void bcps_mt_drain(void);
// An end-of-pipe label (kind as in bcps_shadow_label). 1: queued, WRITE is called on the second thread once the GPU
// has finished everything before it. 0: the caller writes it now (all earlier work is finished).
typedef void (*BcpsMtLabelFn)(uint64_t addr, uint64_t data, uint32_t bytes);
// BYTES of a label: how much is written (0, 4 or 8) and what else belongs to it.
#define BCPS_LABEL_SIZE 0xffu
#define BCPS_LABEL_CAS 0x100u  // store DATA only where 2 still stands
#define BCPS_LABEL_IRQ 0x200u  // then raise the interrupt whose number is in bits 16-23 (nothing needs to be written)
#define BCPS_LABEL_AHEAD 0x800u // written before its turn (bcps_mt_label_no is its number); it counts when a call with no bytes follows
#define BCPS_LABEL_CLOCK 0x400u // DATA is not known yet: the GPU's clock (or, with DATA 1, its counter) when it is written
#define BCPS_LABEL_NOTHING 0x800u // neither a value nor an interrupt: the event only empties caches, as every barrier here does
static inline bool bcps_label_queues(uint64_t addr, uint32_t bytes) {
	const uint32_t n = bytes & BCPS_LABEL_SIZE;
	return n ? addr && (n == 4 || n == 8) : (bytes & BCPS_LABEL_IRQ) != 0;
}
uint32_t bcps_mt_label_ok(int path, uint64_t addr, uint64_t data, uint32_t bytes, uint64_t seq); // before a small write: the bytes to write, 0: drop it
int  bcps_mt_label(int kind, uint64_t addr, uint64_t data, uint32_t bytes, BcpsMtLabelFn write);
// WAIT_REG_MEM on a label: 1 when a queued label will satisfy it, so the command stream may go on.
int  bcps_mt_label_wait(uint64_t addr, uint32_t ref, uint32_t mask, uint32_t func);
// The command stream is about to write guest memory itself (WRITE_DATA): finish queued readers and labels of it.
// The command thread writes there past the queue; (0, 0): it queues its next operation (BCPS_NATIVE_SNAP).
void bcps_mt_front_write(uint64_t base, uint64_t size);
void bcps_mt_before_write(uint64_t addr, uint32_t bytes);
void bcps_mt_frame_end(void); // drain + per-frame statistics line; call right before bcps_native_frame_end
// The same without waiting: bcps_native_frame_end and then AFTER run on the second thread, in order. false: not running.
bool bcps_mt_frame_async(void (*after)(void));
// WRITE(token, 1 when target UID is what GUEST_VA shows, 0) once the GPU has finished everything before it.
extern __thread uint32_t bcps_mt_asc;      // what this thread queues comes from one of the game's compute queues
extern __thread uint64_t bcps_mt_label_no; // see BCPS_LABEL_AHEAD
extern uint32_t bcps_mt_joins, bcps_mt_lane_soon; // see LaneFrame
void bcps_mt_join(void); // of the kind of queue bcps_mt_asc names: what follows comes after everything queued from the other kind
void bcps_mt_display(uint64_t guest_va, uint64_t uid, uint32_t token, BcpsMtLabelFn write);
void bcps_mt_tell(char* out, size_t size); // where the queue, its labels and the GPU are, for the log
void bcps_mt_stop(void);      // drain and join; call before bcps_native_close

#ifdef __cplusplus
}
#endif
