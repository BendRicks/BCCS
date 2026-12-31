// Guest (GCN) surface layout on the GPU: the same address rules as run/gcn_tiling.h (a port of shadPS4's tiling.comp,
// GPL-2.0-or-later). Included by untile.comp and retile.comp.
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 2, std430) readonly buffer Par {
	uint bits, micro, thick, macro, pipe, bw, bh, banks;
	uint split, aspect, swizzle, array, pitch, height, mip_off, slice;
	uint w, h, linear, mthick, bytes, pad0, pad1, pad2;
} p;
#define B(v, b) (((v) >> (b)) & 1u)
uint PixelIndex(uint x, uint y, uint z, uint thickness) {
	const uint x0 = B(x, 0), x1 = B(x, 1), x2 = B(x, 2), y0 = B(y, 0), y1 = B(y, 1), y2 = B(y, 2);
	const uint z0 = B(z, 0), z1 = B(z, 1), z2 = B(z, 2);
	if (p.micro == 0u) {
		if (p.bits == 8u) return x0 | x1 << 1 | x2 << 2 | y1 << 3 | y0 << 4 | y2 << 5;
		if (p.bits == 16u) return x0 | x1 << 1 | x2 << 2 | y0 << 3 | y1 << 4 | y2 << 5;
		if (p.bits == 32u) return x0 | x1 << 1 | y0 << 2 | x2 << 3 | y1 << 4 | y2 << 5;
		return p.bits == 64u ? x0 | y0 << 1 | x1 << 2 | x2 << 3 | y1 << 4 | y2 << 5 : x0 | y0 << 1 | x1 << 2 | y1 << 3 | x2 << 4 | y2 << 5;
	}
	if (p.micro == 1u || p.micro == 2u) return x0 | y0 << 1 | x1 << 2 | y1 << 3 | x2 << 4 | y2 << 5;
	uint n;
	if (p.bits <= 16u) n = x0 | y0 << 1 | x1 << 2 | y1 << 3 | z0 << 4 | z1 << 5;
	else if (p.bits == 32u) n = x0 | y0 << 1 | x1 << 2 | z0 << 3 | y1 << 4 | z1 << 5;
	else n = x0 | y0 << 1 | z0 << 2 | x1 << 3 | y1 << 4 | z1 << 5;
	return n | x2 << 6 | y2 << 7 | (thickness == 8u ? z2 << 8 : 0u);
}
uint Pipe(uint x, uint y, uint slice, uint np) {
	const uint tx = x / 8u, ty = y / 8u;
	const uint x3 = B(tx, 0), x4 = B(tx, 1), x5 = B(tx, 2), y3 = B(ty, 0), y4 = B(ty, 1), y5 = B(ty, 2);
	uint v = 0u;
	if (p.pipe == 0u) v = x3 ^ y3;
	else if (p.pipe == 10u) v = (x4 ^ y3 ^ x5) | (x3 ^ y4) << 1 | (x5 ^ y5) << 2;
	else if (p.pipe == 12u) v = (x3 ^ y3 ^ x4) | (x4 ^ y4) << 1 | (x5 ^ y5) << 2;
	uint swz = 0u;
	if (p.array >= 12u && p.array <= 14u) swz = max(np / 2u - 1u, 1u) * (slice / p.thick);
	return v ^ (swz & (np - 1u));
}
uint Bank(uint x, uint y, uint slice, uint ts, uint np) {
	const uint tx = x / 8u / (p.bw * np), ty = y / 8u / p.bh;
	const uint x3 = B(tx, 0), x4 = B(tx, 1), x5 = B(tx, 2), x6 = B(tx, 3), y3 = B(ty, 0), y4 = B(ty, 1), y5 = B(ty, 2), y6 = B(ty, 3);
	uint b = 0u;
	if (p.banks == 16u) b = (x3 ^ y6) | (x4 ^ y5 ^ y6) << 1 | (x5 ^ y4) << 2 | (x6 ^ y3) << 3;
	else if (p.banks == 8u) b = (x3 ^ y5) | (x4 ^ y4 ^ y5) << 1 | (x5 ^ y3) << 2;
	else if (p.banks == 4u) b = (x3 ^ y4) | (x4 ^ y3) << 1;
	else if (p.banks == 2u) b = x3 ^ y3;
	uint rot = 0u, srot = 0u;
	const uint a = p.array;
	if (a == 4u || a == 7u || a == 8u) rot = (p.banks / 2u - 1u) * (slice / p.thick);
	else if (a >= 12u && a <= 14u) rot = max(np / 2u - 1u, 1u) * (slice / p.thick) / np;
	if (a == 4u || a == 12u || a == 6u || a == 11u) srot = (p.banks / 2u + 1u) * ts;
	b ^= p.swizzle + rot;
	b ^= srot;
	return b & (p.banks - 1u);
}
uint Addr(uint x, uint y, uint z) {
	if (p.linear != 0u) return p.mip_off + ((z * p.height + y) * p.pitch + x) * (p.bits / 8u);
	if (p.macro == 0u) {
		const uint tb = 8u * p.mthick * p.bits;
		return p.mip_off + z / p.mthick * (p.pitch * p.height * p.mthick * p.bits / 8u) + ((y / 8u) * (p.pitch / 8u) + x / 8u) * tb +
		       PixelIndex(x, y, z, p.mthick) * p.bits / 8u;
	}
	const uint np = p.pipe == 0u ? 2u : 8u, pb = p.pipe == 0u ? 1u : 3u, bb = uint(findMSB(p.banks));
	uint eo = PixelIndex(x, y, z, p.thick) * p.bits / 8u, mb = 8u * p.thick * p.bits, spt = 1u, ts = 0u;
	if (mb > p.split && p.thick == 1u) {
		spt = mb / p.split;
		ts = eo / p.split;
		eo %= p.split;
		mb = p.split;
	}
	const uint mp = 8u * p.bw * np * p.aspect, mh = 8u * p.bh * p.banks / p.aspect;
	const uint mtb = mb * (mp / 8u) * (mh / 8u) / (np * p.banks), row = p.pitch / mp;
	const uint sb = row * (p.height / mh) * mtb;
	const uint total = sb * (ts + spt * (z / p.thick)) + ((y / mh) * row + x / mp) * mtb + eo +
	                   ((y / 8u) % p.bh * p.bw + (x / 8u) / np % p.bw) * mb;
	const uint a = p.array;
	if (a == 5u || a == 6u || a == 9u || a == 10u || a == 11u || a == 15u) x %= mp, y %= mh;
	return p.mip_off + ((total & 0xffu) | Pipe(x, y, z, np) << 8 | Bank(x, y, z, ts, np) << (8u + pb) | (total >> 8) << (8u + pb + bb));
}
