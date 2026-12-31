// AMD's FSR 1: EASU finds edges, RCAS sharpens (MIT, the two headers come with shadPS4's sources, see gen.sh).
// PASS 0: picture -> our image; PASS 1: our image -> its rectangle on the screen, black around it.
#include "pass.glsl"
#define A_GPU 1
#define A_GLSL 1
#define A_HALF
#include "ffx_a.h"
// 16x16 texels by one wave, 8x8 of them after the other and each in Z order, as AMD's own sample does it: neighbours stay
// together in the texture cache.
layout(local_size_x = 64) in;
#if PASS == 0
#define FSR_EASU_H 1
AH4 FsrEasuRH(AF2 p) { return AH4(textureGather(sam, min(p, uv.zw), 0)); }
AH4 FsrEasuGH(AF2 p) { return AH4(textureGather(sam, min(p, uv.zw), 1)); }
AH4 FsrEasuBH(AF2 p) { return AH4(textureGather(sam, min(p, uv.zw), 2)); }
#else
#define FSR_RCAS_H 1
AH4 FsrRcasLoadH(ASW2 p) { return AH4(texelFetch(sam, clamp(ivec2(p), ivec2(0), rect.zw - 1), 0)); }
void FsrRcasInputH(inout AH1 r, inout AH1 g, inout AH1 b) {}
#endif
#include "ffx_fsr1.h"
void One(uvec2 p) {
	if (any(greaterThanEqual(p, size.xy))) return;
	AH3 c = AH3(0);
#if PASS == 0
	FsrEasuH(c, p, c0, c1, c2, c3);
#else
	const ivec2 q = ivec2(p) - rect.xy;
	if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, rect.zw))) FsrRcasH(c.r, c.g, c.b, uvec2(q), c0);
#endif
	Put(ivec2(p), vec3(c));
}
void main() {
	const uvec2 p = ARmp8x8(gl_LocalInvocationID.x) + (gl_WorkGroupID.xy << 4u);
	One(p), One(p + uvec2(8, 0)), One(p + uvec2(8, 8)), One(p + uvec2(0, 8));
}
