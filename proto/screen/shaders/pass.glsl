// What every pass of the screen has: a table of 32-byte slots, compiled with ps4_aco (../gen.sh).
layout(set = 0, binding = 0) uniform texture2D tIn;
layout(set = 0, binding = 1) uniform sampler sIn;
layout(set = 0, binding = 2) uniform image2D oImage;
layout(set = 0, binding = 3, std140) uniform P {
	uvec4 c0, c1, c2, c3; // FSR 1's constants
	ivec4 rect;           // where the picture lies in the output: x, y, width, height
	uvec4 size;           // of the output; z: 1 blue goes first in it; w: what the colours are, see Seen; the gamma is in c2.x
	vec4  uv;             // picture's size in the input image, half a texel off its far edges
};
#define sam sampler2D(tIn, sIn)
vec3 Seen(vec3 c) { // to the sRGB of the screen. 1 sRGB, 2 linear, 3 BT.2020 with PQ (100 nits white, brighter ones rolled off)
	const float g = uintBitsToFloat(c2.x);
	if (size.w == 1u) c = mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThan(c, vec3(0.04045)));
	if (size.w == 3u) {
		const vec3 v = pow(c, vec3(32.0 / 2523.0));
		c = pow(max(v - 3424.0 / 4096.0, 0) / (2413.0 / 128.0 - 2392.0 / 128.0 * v), vec3(16384.0 / 2610.0)) * 100.0;
		c = max(mat3(1.6605, -0.1246, -0.0182, -0.5876, 1.1329, -0.1006, -0.0728, -0.0083, 1.1187) * c, 0);
		c = 2.0 * c / (1.0 + c);
	}
	c = clamp(c, 0, 1);
	return mix(1.055 * pow(c, vec3(1.0 / (3.4 - g))) - 0.055, 12.92 * c / g, lessThan(c, vec3(0.0031308)));
}
void Put(ivec2 p, vec3 c) {
	if (size.w != 0u) c = Seen(c);
	imageStore(oImage, p, vec4(size.z != 0u ? c.bgr : c, 1));
}
