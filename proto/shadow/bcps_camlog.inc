// Part of bcps_shadow.cpp: BCPS_CAM_LOG=N writes, every N frames, which constants of the vertex shaders look like a camera
// (bcps_cam.h), for a look at how a game keeps it. Every draw is made the whole way meanwhile.
#include "bcps_cam.h"
struct CamLog {
    struct Key {
        u64 vs;
        u32 bind, off;
        auto operator<=>(const Key&) const = default;
    };
    struct Seen {
        BcpsCam first;
        u32 draws = 0, distinct = 0;
        std::set<u64> depth;
        std::vector<std::array<float, 16>> other;
    };
    std::mutex mu;
    std::map<u32, std::map<Key, Seen>> frames;
    u32 every = 0;
    void Draw(const BcpsDraw* d, const BcpsNativeDraw& nd) {
        const float xs = std::fabs(RegF(d, 0)), ys = std::fabs(RegF(d, 2));
        if (!d->depth_active || d->num_indices <= 4 || xs < 300 || !(ys > 0) || !nd.targets) return;
        const P4gMeta* const m = d->tess ? nd.meta_hs : nd.meta[0];
        for (int i = 0; m && i <= m->nbind; i++) {
            const bool flat = i == m->nbind; // what the shader loads by plain addresses
            static const P4gMetaBind none{};
            const P4gMetaBind& b = flat ? none : m->bind[i];
            if (!flat && (b.type != P4G_BIND_GUEST || !b.has_sharp || b.navail < 3)) continue;
            const u32 stride = b.words[1] >> 16 & 0x3fff;
            const u64 va = flat ? u64(nd.flat[0]) : b.words[0] | u64(b.words[1] & 0xfff) << 32, size = std::min<u64>(flat ? (nd.flat[0] ? nd.nflat[0] * 4 : 0) : P4gVBytes(b.words), 8192);
            if ((stride && stride != 16 && stride != 4) || size < 64 || (!flat && !Readable(nullptr, va, size))) continue;
            const float* const f = reinterpret_cast<const float*>(va);
            for (u32 at = 0; at + 64 <= size; at += flat ? 4 : 16) {
                BcpsCam c;
                if (!BcpsCamAt(f + at / 4, xs / ys, &c)) continue;
                std::lock_guard lk(mu);
                Seen& s = frames[d->frame][Key{d->vs.hash, u32(i), at}];
                if (!s.draws++) s.first = c;
                s.depth.insert(nd.targets->depth.guest_va);
                std::array<float, 16> v;
                std::memcpy(v.data(), c.m, 64);
                if (std::find(s.other.begin(), s.other.end(), v) == s.other.end()) {
                    s.distinct++;
                    if (s.other.size() < 64) s.other.push_back(v);
                }
            }
        }
        std::lock_guard lk(mu);
        while (frames.size() > 6) frames.erase(frames.begin());
        if (frames.size() < 5 || d->frame % every || said == d->frame) return;
        said = d->frame;
        auto it = frames.begin();
        const auto &last = it->second, &now = std::next(it)->second;
        std::vector<std::pair<Key, const Seen*>> v;
        for (const auto& [k, s] : now) v.emplace_back(k, &s);
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second->draws > b.second->draws; });
        std::fprintf(stderr, "CAM frame %u: %zu places\n", std::next(it)->first, v.size());
        for (size_t i = 0; i < v.size() && i < 24; i++) {
            const auto& [k, s] = v[i];
            const BcpsCam& c = s->first;
            // Whose value of the frame before is it? Its own: nothing moves; another's alone: it is the last frame's.
            const auto old = last.find(k);
            const bool still = old != last.end() && !std::memcmp(old->second.first.m, c.m, 64);
            u32 lag = 0;
            for (const auto& [k2, s2] : last)
                if (s2.distinct == 1 && !std::memcmp(s2.first.m, c.m, 64)) lag++;
            std::fprintf(stderr, "CAM  %08x b%u+%u: %u draws, %u kinds, depth %llx/%zu, %s%s%s lag %u; at %.2f %.2f %.2f ahead %.3f %.3f %.3f s %.3f %.3f shift %.6f %.6f depth %.4f %.4f\n", u32(k.vs), k.bind, k.off, s->draws, s->distinct,
                         (unsigned long long)*s->depth.begin(), s->depth.size(), c.columns ? "columns" : "rows", c.plain ? " plain" : "", still ? " still" : "", lag, c.pos[0], c.pos[1], c.pos[2], c.z[0], c.z[1], c.z[2], c.sx, c.sy, c.jx, c.jy, c.a, c.b);
        }
    }
    u32 said = ~0u;
};
CamLog* CamLogOn() {
    static CamLog* const l = [] { const char* e = std::getenv("BCPS_CAM_LOG"); CamLog* c = e && std::atoi(e) > 0 ? new CamLog : nullptr; if (c) c->every = u32(std::atoi(e)); return c; }();
    return l;
}
