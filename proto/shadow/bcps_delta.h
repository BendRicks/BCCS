// Draw state as differences (BCPS_NATIVE_DELTA_STATE=1).
//
// Every draw arrives as a complete command buffer: CLEAR_STATE and about 180 registers, of which nine differ from the
// draw before. A builder thread decodes it into a vector with one fixed place ("slot") per register; the native
// thread sends only the registers that differ from what the ring holds already, then the draw packet and the fence.
// The first draw of every submission is still sent whole: other processes use the ring in between.
//
// Context registers a draw does not mention have their CLEAR_STATE value (ctx_default.inc). SH and uconfig registers it
// does not mention are not touched, as before.
#ifndef BCPS_DELTA_H
#define BCPS_DELTA_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BCPS_DELTA_MAX 640 // a multiple of 64

typedef struct BcpsDrawPlan {
	int32_t  npatch;     // words that depend on the slot (p4g_rebase_list), -1: not found
	uint32_t patch[48];  // position | kind << 24
	uint16_t pslot[48];  // register slot of that word, 0xffff: not a register
	uint32_t delta;      // the fields below are valid
	uint32_t tail, ntail; // draw packet up to the end, without padding: dwords of the command buffer
	uint32_t n;          // registers known when this was built
	uint64_t present[BCPS_DELTA_MAX / 64];
	uint32_t v[BCPS_DELTA_MAX]; // only the first n are stored in the queue
} BcpsDrawPlan;

typedef struct {
	bool     valid;
	uint32_t n;
	uint64_t known[BCPS_DELTA_MAX / 64];
	uint32_t v[BCPS_DELTA_MAX];
} BcpsDeltaState;

// Decode IB. Sets plan->delta, or clears it when the buffer holds something this cannot express.
void bcps_delta_decode(BcpsDrawPlan* plan, const uint32_t* ib, size_t nib);
// The whole command buffer was sent: S is what the ring holds afterwards.
void bcps_delta_set(BcpsDeltaState* s, const BcpsDrawPlan* plan);
// Write the registers that differ and the tail (from IB) to OUT; returns dwords, a multiple of 8, or -1 (over MAX).
int bcps_delta_emit(BcpsDeltaState* s, const BcpsDrawPlan* plan, const uint32_t* ib, uint32_t* out, size_t max);

// Test (BCPS_NATIVE_DELTA_CHECK=1): follow the registers as the GPU sees them. FULL is the complete buffer, SENT what was
// sent for it, FRESH: the first draw of a submission (nothing is known of the ring). Registers that differ, text in WHY.
void bcps_delta_between(const uint32_t* ib, size_t n); // what else is in the buffer since the last draw
int bcps_delta_check(const uint32_t* full, size_t nfull, const uint32_t* sent, size_t nsent, bool fresh, char* why, size_t len);

#ifdef __cplusplus
}
#endif
#endif
