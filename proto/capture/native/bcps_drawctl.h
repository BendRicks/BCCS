#pragma once
// Leaves out draws by shader in a running game, BCPS_DRAWCTL=FILE.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "shader_recompiler/info.h"
#include "video_core/amdgpu/regs.h"

namespace Native::BcpsDraws {

inline FILE* trace = nullptr;
inline int trace_left = 0;
inline u64 image = 0;
inline std::string image_file;

inline void TraceResources(const char* name, const Shader::Info* stage) {
    if (!stage) {
        return;
    }
    int n = 0;
    for (const auto& d : stage->images) {
        const auto t = d.GetSharp(*stage);
        std::fprintf(trace, "    %s image %d%s %lx %ux%u d%u fmt %u/%u tile %u type %u lv %u-%u arr %u-%u sel %u%u%u%u depth %d minlod %u pitch %u\n",
                     name, n++, d.is_written ? "w" : "", t.Address(), u32(t.width) + 1, u32(t.height) + 1, u32(t.depth),
                     u32(t.data_format), u32(t.num_format), u32(t.tiling_index), u32(t.type), u32(t.base_level),
                     u32(t.last_level), u32(t.base_array), u32(t.last_array), u32(t.dst_sel_x), u32(t.dst_sel_y),
                     u32(t.dst_sel_z), u32(t.dst_sel_w), int(d.is_depth), u32(t.min_lod), u32(t.pitch) + 1);
    }
    n = 0;
    for (const auto& d : stage->samplers) {
        const auto t = d.GetSharp(*stage);
        std::fprintf(trace, "    %s sampler %d %016lx %016lx\n", name, n++, u64(t.raw0), u64(t.raw1));
    }
    n = 0;
    for (const auto& d : stage->buffers) {
        if (d.IsSpecial()) {
            std::fprintf(trace, "    %s buffer %d special %u\n", name, n++, u32(d.buffer_type));
            continue;
        }
        const auto t = d.GetSharp(*stage);
        std::fprintf(trace, "    %s buffer %d%s %lx size %x stride %u records %u\n", name, n++, d.is_written ? "w" : "",
                     u64(t.base_address), u32(t.GetSize()), u32(t.stride), u32(t.num_records));
    }
}

inline void Trace(size_t number, char kind, u64 hash, u64 vertex, const AmdGpu::Regs& regs, const Shader::Info* a,
                  const Shader::Info* b) {
    const auto* r = regs.reg_array.data();
    std::fprintf(trace, "%zu %c %lx vs %lx", number, kind, hash, vertex);
    if (kind != 'C') {
        std::fprintf(trace, " n %u z %x r %x000 w %x000 zctl %x stencil %x bias %x %x clip %x %x scis %x %x mask %x", regs.num_indices,
                     r[0xA010], r[0xA012] >> 4, r[0xA014] >> 4, r[0xA200], r[0xA10B], r[0xA2E0], r[0xA2E1], r[0xA204], r[0xA205],
                     r[0xA094], r[0xA095], r[0xA08E]);
        for (u32 i = 0; i < 8; ++i) {
            if (const u32 base = r[0xA318 + i * 15]; base && (r[0xA08E] >> (i * 4) & 15)) {
                std::fprintf(trace, " cb%u %x00 info %x", i, base, r[0xA31C + i * 15]);
            }
        }
    }
    std::fputc('\n', trace);
    TraceResources(kind == 'C' ? "cs" : "ps", a);
    TraceResources("vs", b);
    if (--trace_left == 0) {
        std::fclose(trace);
        trace = nullptr;
    }
}

struct Seen {
    char kind;
    u64 hash, vertex;
    u64 uses;
    std::string state;
};

inline bool OffSlow(const char* file, char kind, u64 hash, u64 vertex, const AmdGpu::Regs& regs, const Shader::Info* a,
                    const Shader::Info* b) {
    static std::vector<Seen> all;
    static std::unordered_map<u64, size_t> index;
    static std::vector<bool> off;
    static std::chrono::steady_clock::time_point next{};
    static bool listed = false, want_state = false, traced = false;
    static u64 image_done = 0;
    const auto [it, fresh] = index.try_emplace(hash ^ (kind == 'C' ? 1 : 0), all.size());
    if (fresh) {
        all.push_back({kind, hash, vertex});
        off.push_back(false);
    }
    auto& seen = all[it->second];
    ++seen.uses;
    if (kind != 'C' && (want_state || fresh)) {
        const auto* r = regs.reg_array.data();
        char text[700];
        std::snprintf(text, sizeof(text),
                      "vs %016lx prim %u n %u inst %u target %x shader %x colfmt %x db_ctl %x render %x eqaa %x color_ctl %x "
                      "sh_ctl %x a2m %x aa %x stencil %x blend %08x %08x %08x cb0 %x cb1 %x cb2 %x cb3 %x cb4 %x z %x",
                      vertex, u32(regs.primitive_type), regs.num_indices, regs.num_instances.NumInstances(), r[0xA08E],
                      r[0xA08F], r[0xA1C5], r[0xA200], r[0xA000], r[0xA201], r[0xA202], r[0xA203], r[0xA2DC], r[0xA2F8],
                      r[0xA10B], r[0xA1E0], r[0xA1E1], r[0xA1E2], r[0xA31C], r[0xA32B], r[0xA33A], r[0xA349], r[0xA358],
                      r[0xA010]);
        seen.state = text;
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next) {
        next = now + std::chrono::milliseconds(250);
        std::ifstream in(file);
        std::string word;
        bool list = false, want_trace = false;
        u64 want_image = 0;
        off.assign(all.size(), false);
        while (in >> word) {
            if (word == "list") {
                list = true;
            } else if (word == "trace") {
                want_trace = true;
            } else if (word == "image") {
                in >> word;
                want_image = std::strtoull(word.c_str(), nullptr, 16);
            } else if (word.starts_with("0x")) {
                const u64 h = std::strtoull(word.c_str(), nullptr, 16);
                for (size_t i = 0; i < all.size(); ++i) {
                    off[i] = off[i] || all[i].hash == h;
                }
            } else {
                char* end;
                const u64 a = std::strtoull(word.c_str(), &end, 10);
                const u64 b = *end == '-' ? std::strtoull(end + 1, nullptr, 10) : a;
                for (u64 i = a; i <= b && i < all.size(); ++i) {
                    off[i] = true;
                }
            }
        }
        if (list && want_state) {
            if (!listed) {
                std::ofstream out(std::string(file) + ".txt");
                for (size_t i = 0; i < all.size(); ++i) {
                    char line[64];
                    std::snprintf(line, sizeof(line), "%4zu %c %016lx x%lu ", i, all[i].kind, all[i].hash, all[i].uses);
                    out << line << all[i].state << "\n";
                }
                listed = true;
            }
        } else if (list) {
            for (auto& s : all) {
                s.uses = 0;
            }
        } else {
            listed = false;
        }
        want_state = list;
        if (want_trace && !traced) {
            trace = std::fopen((std::string(file) + ".trace").c_str(), "w");
            trace_left = 9000;
        }
        traced = want_trace;
        if (want_image && want_image != image_done) {
            image = want_image;
            image_file = std::string(file) + ".img";
        }
        image_done = want_image;
    }
    if (trace) {
        Trace(it->second, kind, hash, vertex, regs, a, b);
    }
    return off[it->second];
}

inline bool Off(char kind, u64 hash, u64 vertex, const AmdGpu::Regs& regs, const Shader::Info* a = nullptr,
                const Shader::Info* b = nullptr) {
    static const char* file = std::getenv("BCPS_DRAWCTL");
    return file && OffSlow(file, kind, hash, vertex, regs, a, b);
}

} // namespace Native::BcpsDraws
