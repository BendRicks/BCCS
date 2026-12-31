// SPDX-License-Identifier: GPL-2.0-or-later
//
// How the picture moved from one frame to the next, for any game, out of what its vertex shaders are given. Nothing here knows a
// game or one of its shaders.
//
// Every place in a shader's constants that looks like a camera (bcps_cam.h) is remembered and read again in the next frames. A
// place that holds the same camera for all of a frame's draws is compared with itself in the frame before; one that holds another
// matrix for each thing drawn (camera times the thing's place) is compared thing by thing. Either way LAST * inverse(NOW) takes
// this frame's picture to the last one's, whatever space the matrix starts from, and for everything that stands still in the
// world it is the same: what most of the draws agree on is the camera's movement. Things that move by themselves are outvoted.
//
// Some games move everything to the eye by themselves first; most of their draws have a camera that only turns. It says at least
// which way the eye looks: a whole camera of a few other draws, also of ones into another depth buffer, is taken if it looks there too.
#pragma once
#include "bcps_cam.h"
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace CamFind {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr u32 kFrames = 8, kPlaces = 12, kKept = 1024;

struct Found { // one matrix at one place, for one thing
    u64 place, thing, depth;
    u32 draws;
    BcpsCam c;
    bool Blind() const { return CamDot(c.pos, c.pos) < 1e-6f; }
};
struct Place { u32 bind, off; };
struct Shader {
    std::vector<Place> places;
    u32 looked = 0, looks = 0; // when all of its constants were gone through last, how often
};
struct Quick { u64 place = 0, depth = 0; u32 at = 0, frame = ~0u; float f[16]; }; // the same constants a moment ago
struct Thread {
    struct Frame { u32 no = ~0u; std::vector<Found> v; } ring[kFrames];
    std::unordered_map<u64, Shader> shaders;
    Quick quick[256];
    u32 scan_frame = ~0u, scans = 0;
};
inline std::mutex g_threads_mu;
inline std::vector<Thread*> g_threads; // never freed: a handful of builders
inline Thread& Mine() {
    static thread_local Thread* const t = [] { auto* n = new Thread; std::lock_guard lk(g_threads_mu); g_threads.push_back(n); return n; }();
    return *t;
}
inline u64 Mix(u64 a, u64 b) { a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2); return a * 0xff51afd7ed558ccdull ^ a >> 32; }

struct Draw {
    u64 vs, thing, depth; // the shader, what is drawn (its indices and their number), where its depth goes
    u32 frame;
    float wide;           // width / height of the viewport
};
inline void Note(Thread& t, const Draw& d, u32 bind, u32 off, const float* f) {
    Thread::Frame& fr = t.ring[d.frame % kFrames];
    if (fr.no != d.frame) fr.no = d.frame, fr.v.clear();
    const u64 place = Mix(d.vs, u64(bind) << 32 | off);
    Quick& q = t.quick[place & 255];
    if (q.place == place && q.frame == d.frame && q.depth == d.depth && !std::memcmp(q.f, f, 64)) {
        fr.v[q.at].draws++;
        return;
    }
    BcpsCam c;
    if (fr.v.size() >= kKept || !BcpsCamAt(f, d.wide, &c) || c.plain) return;
    q.place = place, q.depth = d.depth, q.at = u32(fr.v.size()), q.frame = d.frame, std::memcpy(q.f, f, 64);
    fr.v.push_back({place, d.thing, d.depth, 1, c});
}
// The constants of a draw's vertex shader: BUFFER(bind) gives them one by one, {address, bytes}; no address: none there. The last
// one is what the shader loads by plain addresses, put together without gaps: a matrix may begin at any word of it.
template <typename F>
void Look(const Draw& d, u32 nbind, F&& buffer) {
    Thread& t = Mine();
    Shader& s = t.shaders[d.vs];
    if (t.scan_frame != d.frame) t.scan_frame = d.frame, t.scans = 0;
    // All of it again now and then: constants that were still empty, another way through the same shader.
    const u32 every = s.places.empty() ? (s.looks < 4 ? 8u : 240u) : 960u;
    if ((!s.looks || d.frame - s.looked > every) && t.scans < 6) {
        s.looked = d.frame, s.looks++, t.scans++;
        for (u32 i = 0; i < nbind && s.places.size() < kPlaces; i++) {
            const auto [va, bytes] = buffer(i);
            for (u32 at = 0; va && at + 64 <= bytes && s.places.size() < kPlaces; at += i + 1 == nbind ? 4 : 16) {
                BcpsCam c;
                if (!BcpsCamAt(reinterpret_cast<const float*>(va + at), d.wide, &c) || c.plain) continue;
                if (std::none_of(s.places.begin(), s.places.end(), [&](const Place& p) { return p.bind == i && p.off == at; })) s.places.push_back({i, at});
                at += i + 1 == nbind ? 60 : 48;
            }
        }
    }
    u32 bind = ~0u, bytes = 0;
    u64 va = 0;
    for (const Place& p : s.places) {
        if (p.bind != bind) {
            bind = p.bind, va = 0;
            if (bind < nbind) { const auto [a, b] = buffer(bind); va = a, bytes = b; }
        }
        if (va && p.off + 64 <= bytes) Note(t, d, p.bind, p.off, reinterpret_cast<const float*>(va + p.off));
    }
}

struct Motion {
    bool  known = false, cut = false;
    float reproj[16];           // rows: clip space of this frame -> of the last one, without the game's own shifts
    float a = 0, b = 0, sy = 0; // depth in clip space = a + b / distance; 1 / tan of half the angle up and down
    float jx = 0, jy = 0;       // the game's own shift by part of a pixel
    float eye[3] = {0, 0, 0};   // the place of the eye, in the space the matrix starts from
    u32   votes = 0, all = 0, shared = 0; // draws that agree, all that were asked, of them with the frame's one camera
    u32   blind = 0;                      // draws with a camera that only turns
};
inline bool Same(const BcpsCam& a, const BcpsCam& b) {
    for (int i = 0; i < 16; i++)
        if (std::fabs(a.m[i] - b.m[i]) > 1e-5f * (1 + std::fabs(a.m[i]))) return false;
    return true;
}
class Finder {
public:
    // Of frame NO (all its draws are done; the frames in the order they are shown), the scene's depth buffer at DEPTH.
    Motion Of(u32 no, u64 depth) {
        std::vector<Found> now = Gather(no, depth);
        Motion m;
        if (have) m = Between(now); // the last one asked for is the last one shown, whatever its number
        last = std::move(now), have = true;
        return m;
    }

private:
    struct Vote { float r[16]; float p[10]; u32 draws, shared; const Found* f; };
    std::vector<Found> last;
    bool have = false;
    std::unordered_map<u64, int> late; // places that hold the last frame's camera: how sure

    static std::vector<Found> Gather(u32 no, u64 depth) {
        std::vector<Found> v;
        {
            std::lock_guard lk(g_threads_mu);
            for (Thread* t : g_threads) {
                const Thread::Frame& f = t->ring[no % kFrames];
                if (f.no != no) continue;
                for (const Found& x : f.v) v.push_back(x), v.back().depth = x.depth == depth, v.back().place ^= v.back().depth;
            }
        }
        // By place; a place with one camera for everything comes out as one entry without a thing.
        std::sort(v.begin(), v.end(), [](const Found& a, const Found& b) { return a.place != b.place ? a.place < b.place : a.thing < b.thing; });
        std::vector<Found> out;
        for (size_t i = 0; i < v.size();) {
            size_t e = i;
            bool one = true;
            u32 n = 0;
            for (; e < v.size() && v[e].place == v[i].place; e++) one &= Same(v[e].c, v[i].c), n += v[e].draws;
            if (one) {
                out.push_back(v[i]), out.back().thing = 0, out.back().draws = n;
            } else for (size_t k = i; k < e;) { // the same thing drawn at several places: which is which nobody can tell
                size_t l = k;
                bool same = true;
                u32 d = 0;
                for (; l < e && v[l].thing == v[k].thing; l++) same &= Same(v[l].c, v[k].c), d += v[l].draws;
                if (same) out.push_back(v[k]), out.back().draws = d;
                k = l;
            }
            i = e;
        }
        return out;
    }
    static void Still(const BcpsCam& c, float* o) { // without the shift by part of a pixel
        std::memcpy(o, c.m, 64);
        const float jx = std::fabs(c.jx) < 0.004f ? c.jx : 0, jy = std::fabs(c.jy) < 0.006f ? c.jy : 0;
        for (int j = 0; j < 4; j++) o[j] -= jx * o[12 + j], o[4 + j] -= jy * o[12 + j];
    }
    static void Where(const float* r, float z, float* p) { // five points of the picture, where they were
        static constexpr float at[5][2] = {{0, 0}, {-.7f, -.7f}, {.7f, -.7f}, {-.7f, .7f}, {.7f, .7f}};
        for (int i = 0; i < 5; i++) {
            const float w = r[12] * at[i][0] + r[13] * at[i][1] + r[14] * z + r[15];
            for (int k = 0; k < 2; k++) p[2 * i + k] = w > 1e-6f ? (r[4 * k] * at[i][0] + r[4 * k + 1] * at[i][1] + r[4 * k + 2] * z + r[4 * k + 3]) / w - at[i][k] : 9;
        }
    }
    Motion Between(const std::vector<Found>& now) {
        Motion m;
        const auto key = [](const Found& f) { return Mix(f.place, f.thing); };
        std::unordered_map<u64, const Found*> old;
        for (const Found& f : last) old.emplace(key(f), &f);
        // A place with what another place had in the last frame, and that one has moved on: the game's own copy of the old camera.
        for (const Found& f : now) {
            if (f.thing) continue;
            const auto own = old.find(key(f));
            if (own == old.end() || Same(own->second->c, f.c)) continue;
            bool copy = false, fresh = true;
            for (const Found& o : last) {
                if (o.thing || o.place == f.place || !Same(o.c, f.c)) continue;
                fresh = false;
                for (const Found& n : now) copy |= !n.thing && n.place == o.place && !Same(n.c, f.c);
            }
            int& l = late[f.place];
            if (copy) l = std::min(l + 1, 6);
            else if (fresh) l = std::max(l - 1, 0);
        }
        const Found* eye = nullptr; // the camera of most of the scene's draws
        for (const Found& f : now)
            if (!f.thing && f.depth && (!eye || f.draws > eye->draws) && !(late.contains(f.place) && late[f.place] >= 2)) eye = &f;
        std::vector<Vote> votes;
        for (const Found& f : now) {
            if (!f.depth && (f.thing || !eye || CamDot(f.c.z, eye->c.z) < 0.999999f || CamDot(f.c.y, eye->c.y) < 0.999999f || std::fabs(f.c.sx / eye->c.sx - 1) > 1e-3f)) continue;
            const auto o = old.find(key(f));
            if (o == old.end() || votes.size() >= 256) continue;
            if (const auto l = late.find(f.place); l != late.end() && l->second >= 2) continue;
            const BcpsCam &c = f.c, &b = o->second->c;
            if (std::fabs(b.sy / c.sy - 1) > 0.5f) continue;
            // The eye always at 0: the game moves things there by itself first, and this matrix knows only how the eye turns.
            if (f.Blind() && o->second->Blind()) { m.blind += f.draws; continue; }
            float mb[16], mc[16];
            Vote v;
            Still(b, mb), Still(c, mc);
            if (!BcpsCamBack(mb, mc, v.r)) continue;
            // The depth of something 20 near planes away, about where the floor begins.
            const float near_w = std::fabs(c.b), far_w = c.a + c.b / (near_w * 20);
            Where(v.r, far_w, v.p);
            v.draws = f.draws, v.shared = f.thing ? 0 : f.draws, v.f = &f;
            votes.push_back(v);
            m.all += f.draws;
        }
        const Vote* best = nullptr;
        for (const Vote& v : votes) {
            u32 n = 0, s = 0;
            for (const Vote& w : votes) {
                bool near_ = true;
                for (int i = 0; i < 10; i++) near_ &= std::fabs(v.p[i] - w.p[i]) < 0.001f; // a pixel of 1920
                if (near_) n += w.draws, s += w.shared;
            }
            // Of those that agree, one that is the camera alone: its numbers are the most exact.
            if (n > m.votes || (n == m.votes && best && v.shared > best->shared)) m.votes = n, m.shared = s, best = &v;
        }
        if (!best || m.votes < 4 || m.votes * 5 < m.all) return m;
        m.known = true;
        std::memcpy(m.reproj, best->r, 64);
        float far_ = 0;
        for (int i = 0; i < 10; i++) far_ = std::max(far_, std::fabs(best->p[i]));
        m.cut = far_ > 0.8f;
        const BcpsCam& c = best->f->c;
        m.a = c.a, m.b = c.b, m.sy = c.sy, m.jx = c.jx, m.jy = c.jy;
        std::memcpy(m.eye, c.pos, 12);
        return m;
    }
};
} // namespace CamFind
