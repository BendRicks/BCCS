// What shadPS4's recompiler finds out about a program (its resources, the walk to its tables), kept from one start of a
// game to the next. The command thread does that work itself, about a millisecond per program, and the frame that opens
// a level brings hundreds of them. One file per game, BCPS_SHADER_CACHE/front.bin; another recompiler (apply.sh) starts
// it anew. BCPS_FRONT_CACHE=0: off. BCPS_FRONT_CACHE=2: does the work every time and compares.
#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include <xxhash.h>
#include "common/serdes.h"
#include "shader_recompiler/info.h"
#include "video_core/renderer_native/bcps_front_version.h"

namespace Vulkan {

class BcpsFrontCache {
    struct Record {
        u64 key;
        u32 bytes, check;
    };
    static constexpr u64 kMagic = 0x3130544e4f524642ull; // "BFRONT01"

    std::unordered_map<u64, std::vector<u8>> have;
    FILE* file{};
    int mode = -1; // -1 not asked yet, 0 off, 1 on, 2 compare

    // Everything the recompiler fills in that is plain data and that shadPS4's own cache leaves out.
    template <typename F>
    static void Rest(Shader::Info& i, F&& f) {
        const auto span = [&](void* from, void* to) { f(from, size_t(static_cast<u8*>(to) - static_cast<u8*>(from))); };
        span(&i.loads, &i.gs_copy_data);
        span(&i.uses_patches, &i.ordered_count_permutations);
        span(&i.uses_ordered_count_acquire_only, &i + 1);
    }

    static u64 Key(u64 hash, Shader::HwStage hw, Shader::SwStage sw, std::span<const u32> code) {
        const u64 k[4] = {hash, u64(hw) << 32 | u64(sw), code.size(), XXH3_64bits(code.data(), code.size_bytes())};
        return XXH3_64bits(k, sizeof(k));
    }

    void Open() {
        const char* e = std::getenv("BCPS_FRONT_CACHE");
        const char* dir = std::getenv("BCPS_SHADER_CACHE");
        mode = 0;
        if ((e && *e == '0') || !dir || !*dir) return;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string path = std::string(dir) + "/front.bin";
        const u64 head[3] = {kMagic, kBcpsFrontVersion, sizeof(Shader::Info)};
        u64 got[3]{};
        long good = 0;
        if (FILE* f = std::fopen(path.c_str(), "rb")) {
            if (std::fread(got, sizeof(got), 1, f) == 1 && !std::memcmp(got, head, sizeof(head))) {
                good = sizeof(head);
                Record r;
                while (std::fread(&r, sizeof(r), 1, f) == 1 && r.bytes && r.bytes < (16u << 20)) {
                    std::vector<u8> b(r.bytes);
                    if (std::fread(b.data(), 1, r.bytes, f) != r.bytes || u32(XXH3_64bits(b.data(), b.size())) != r.check) break;
                    have[r.key] = std::move(b);
                    good += long(sizeof(r) + r.bytes);
                }
            }
            std::fclose(f);
        }
        if (!good || truncate(path.c_str(), good)) { // another recompiler's, or none
            file = std::fopen(path.c_str(), "wb");
            if (file) std::fwrite(head, sizeof(head), 1, file);
        } else {
            file = std::fopen(path.c_str(), "ab");
        }
        mode = e && *e == '2' ? 2 : 1;
        std::fprintf(stderr, "BCPS-FRONT %zu programs known from before\n", have.size());
    }

    static std::vector<u8> Pack(const Shader::Info& info) {
        Serialization::Archive ar;
        info.Serialize(ar);
        Serialization::Writer w{ar};
        Rest(const_cast<Shader::Info&>(info), [&](void* p, size_t n) { w.Write(static_cast<u8*>(p), n); });
        return std::vector<u8>(ar.TakeOff());
    }

    static void Unpack(Shader::Info& info, const std::vector<u8>& b) {
        const auto base = info.pgm_base;
        Serialization::Archive ar{std::vector<u8>(b)};
        info.flattened_ud_buf.clear();
        info.Deserialize(ar);
        Serialization::Reader r{ar};
        Rest(info, [&](void* p, size_t n) { r.Read(static_cast<u8*>(p), n); });
        info.pgm_base = base;
        info.flattened_ud_buf.clear(); // what the walk does not fill in is zero, not the last start's
        info.RefreshFlatBuf();         // this call's user data
    }

public:
    // True: INFO is filled in as the recompiler would have.
    bool Load(Shader::Info& info, std::span<const u32> code) {
        if (mode < 0) Open();
        if (mode != 1) return false;
        const auto it = have.find(Key(info.pgm_hash, info.hw_stage, info.sw_stage, code));
        if (it == have.end()) return false;
        Unpack(info, it->second);
        have.erase(it); // a program is asked for once
        return true;
    }

    bool Has(const Shader::ShaderParams& p, Shader::HwStage hw, Shader::SwStage sw) const {
        return mode == 1 && have.contains(Key(p.hash, hw, sw, p.code));
    }

    // Gives what is left to do: the writing to the file, by any thread.
    std::function<void()> Save(const Shader::Info& info, std::span<const u32> code) {
        if (mode <= 0 || !file || info.sw_stage == Shader::SwStage::Geometry || !info.ordered_count_permutations.empty()) return {};
        const u64 key = Key(info.pgm_hash, info.hw_stage, info.sw_stage, code);
        if (const auto it = have.find(key); it != have.end()) {
            if (mode == 2) Compare(info, it->second);
            return {};
        }
        std::vector<u8> b = Pack(info);
        const Record r{key, u32(b.size()), u32(XXH3_64bits(b.data(), b.size()))};
        if (mode == 2) have[key] = b;
        return [this, r, b = std::move(b)] {
            static std::mutex one;
            std::scoped_lock lock{one};
            std::fwrite(&r, sizeof(r), 1, file);
            std::fwrite(b.data(), 1, b.size(), file);
            std::fflush(file);
        };
    }

    static void Compare(const Shader::Info& info, const std::vector<u8>& b) {
        Shader::Info o;
        o.user_data = info.user_data;
        o.pgm_base = info.pgm_base;
        Unpack(o, b);
        Same(o, info);
    }

    // O: known from before or looked at in short; INFO: from the whole translation, which has buffers of its own behind the game's.
    static void Same(const Shader::Info& o, const Shader::Info& info) {
        static std::atomic<unsigned> n, bad;
        std::string why;
        const auto bytes = [&](const char* name, const auto& x, const auto& y) {
            using T = std::remove_cvref_t<decltype(x[0])>;
            size_t have = y.size();
            if constexpr (requires { y[0].buffer_type; })
                while (have > x.size() && y[have - 1].buffer_type != Shader::BufferType::Guest) have--;
            if (x.size() != have) {
                why += std::string(" ") + name + " count " + std::to_string(x.size()) + "/" + std::to_string(have);
                if constexpr (requires { y[0].buffer_type; })
                    for (const auto* v : {&x, &y}) {
                        why += " :";
                        for (const auto& e : *v) {
                            why += " " + std::to_string(int(e.buffer_type)) + (e.is_written ? "w" : "");
                        }
                    }
            }
            for (size_t i = 0; i < std::min(x.size(), y.size()); i++) {
                size_t from = 0;
                if constexpr (requires { x[i].sharp_fetch; }) { // unused parts of it are never set
                    from = sizeof(x[i].sharp_fetch);
                    const auto p = x[i].GetSharp(o);
                    const auto q = y[i].GetSharp(info);
                    if (std::memcmp(&p, &q, sizeof(p))) why += std::string(" ") + name + "[" + std::to_string(i) + "] descriptor";
                }
                for (size_t k = from; k < sizeof(T); k++) {
                    if constexpr (requires { x[i].constant_mip_index; })
                        if (k > offsetof(T, post_op) && k < offsetof(T, post_op_dw1_mask)) continue; // padding
                    if constexpr (requires { x[i].by_at; })
                        if (k == offsetof(T, by) + 1 || k > offsetof(T, reach)) continue;
                    if constexpr (requires { x[i].post_op_tsharp_dw3_off; })
                        if (k == offsetof(T, post_op) + 1 || k > offsetof(T, is_depth)) continue;
                    if (reinterpret_cast<const u8*>(&x[i])[k] != reinterpret_cast<const u8*>(&y[i])[k]) {
                        why += std::string(" ") + name + "[" + std::to_string(i) + "] byte " + std::to_string(k) + " of " + std::to_string(sizeof(T));
                        break;
                    }
                }
            }
        };
        bytes("buffer", o.buffers, info.buffers);
        bytes("image", o.images, info.images);
        bytes("sampler", o.samplers, info.samplers);
        bytes("fmask", o.fmasks, info.fmasks);
        bytes("user data", o.flattened_ud_buf, info.flattened_ud_buf);
        if (o.has_fetch_shader != info.has_fetch_shader || o.fetch_shader_sgpr_base != info.fetch_shader_sgpr_base || o.mrt_mask != info.mrt_mask) why += " head";
        if (o.has_bitwise_xor != info.has_bitwise_xor) why += " xor";
        n++;
        if (!why.empty()) bad++;
        if (!why.empty() || n % 64 == 0)
            std::fprintf(stderr, "BCPS-FRONT compared %u, %u differ; %016llx%s\n", n.load(), bad.load(), static_cast<unsigned long long>(info.pgm_hash), why.substr(0, 200).c_str());
    }
};

} // namespace Vulkan
