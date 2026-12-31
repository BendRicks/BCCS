// gcn2spv as a library: one PS4 (gfx7) shader through shadPS4's recompiler to SPIR-V and the .meta text the
// rest of the chain reads. ps4_shc's "gcn2spv" command and the live path (shadow/) both call it, so the two
// give the same bytes.
#pragma once
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/types.h"
#include "../native/ps4gfx.h"
#include "gcn_tiling.h"

namespace AmdGpu {
struct Image;
}

namespace Ps4Proto {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Gcn2SpvParams {
    std::span<const u32> code;           // the GCN program
    u32 name = 0;                        // the hash the game's compiler gave it: names dumps only
    std::string stage = "cs";            // cs, vs, ps, ls, hs, es
    std::vector<u32> ud;                 // user data (at most 16)
    std::vector<u32> wg{64, 1, 1}, tgid{1, 0, 0} /* and TG_SIZE_EN */, binding_base{0, 0};
    u32 vgprs = 16, lds = 0, input_vgprs = 0, ps_input = 0x2, interp = 0, cb0_info = 0, col_format = 0;
    u32 z_export_format = 0, mrtz_mask = 0; // SPI_SHADER_Z_FORMAT.Z_EXPORT_FORMAT, DB_SHADER_CONTROL MRTZ enables
    std::vector<u32> cb_info, ps_input_cntl, step_rates{0, 0};
    std::optional<u32> ps_input_addr;
    u32 vs_out_cntl = 0;
    u32 front_face_all_bits = 0; // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS
    // SPI_SHADER_PGM_RSRC1 FLOAT_MODE bits 0..7 (round32, round64, denorm32, denorm64, 2 bits each) and
    // DX10_CLAMP in bit 8, as shadPS4's ShaderProgram.settings gives them; default 0x100 is the old fixed
    // dx10_clamp=1, all other modes 0 (callers that know the registers pass the real value).
    u32 fp_modes = 0x100;
    u32 depth_before_shader = 0; // DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER
    u32 num_samples = 1;         // runtime.hw.fs.num_samples
    // Tessellation pipeline runtime fields (shadPS4 BuildRuntimeInfo, HwStage::Hull / Vertex + SwStage::TessellationEval
    // and HwStage::Local). The hull/domain tessellation constant V# is read from guest memory by the
    // recompiler's TessellationPreprocess; LS needs its stride from the hull stage's parsed constants.
    u32 hs_input_cp = 0;         // VGT_LS_HS_CONFIG.hs_input_control_points (TCS num_input_control_points)
    u32 hs_output_cp = 0;        // VGT_LS_HS_CONFIG.hs_output_control_points (TCS num_threads)
    u32 oc_lds = 0;              // SPI_SHADER_PGM_RSRC2_HS.OC_LDS_EN
    u32 tess_type = 0;           // VGT_TESS_CONFIG.type (0 isoline, 1 triangle, 2 quad)
    u32 tess_topology = 0;       // VGT_TESS_CONFIG.topology (0 point, 1 line, 2 triangle cw, 3 triangle ccw)
    u32 tess_partitioning = 0;   // VGT_TESS_CONFIG.partitioning
    u32 ls_stride = 0;           // runtime.hw.ls.ls_stride (bytes per LS vertex / attribute)

    // Geometry pipelines (HwStage::Export -> SwStage::Vertex and HwStage::Geometry -> SwStage::Geometry).
    // The Export stage gets the ESGS ring item size (the raw VGT_ESGS_RING_ITEMSIZE, in dwords);
    // the Geometry stage gets the same in_vertex_data_size plus its own runtime fields and the
    // PS4 VS slot's GS copy shader (which shadPS4 parses for GS output attribute mapping).
    u32 gs_in_vertex_data_size = 0;  // vgt_esgs_ring_itemsize (dwords)
    u32 gs_out_vertex_data_size = 0; // vgt_gs_vert_itemsize[0] (dwords)
    u32 gs_output_vertices = 0;      // vgt_gs_max_vert_out
    u32 gs_in_primitive = 0;         // AmdGpu::PrimitiveType raw
    u32 gs_out_primitive_type = 0;   // vgt_gs_out_prim_type raw
    u32 gs_instance_cnt = 0;         // vgt_gs_instance_cnt raw
    u32 gs_mode = 0;                 // vgt_gs_mode raw (mode is bits 0..2)
    std::vector<u32> vs_copy;        // GS copy shader code words
    u64 vs_copy_hash = 0;
    bool vs_indirect = false;      // shadPS4 RuntimeInfo.sw.vs.is_indirect (indirect draw prologue)
    bool vs_tess_emulated_primitive = false; // VGT_PRIMITIVE_TYPE RectList/QuadList
};

struct Gcn2SpvResult {
    std::vector<u32> spv;
    std::string meta;    // from "stage" on (the CLI puts its guest_image lines first)
    std::string summary; // "<n> buffers, <n> images, <n> samplers"
    u32 failed_reads = 0; // SRT walker reads outside readable memory (they read 0)
};

// One compiled stage, kept for later draws the way shadPS4's PipelineCache keeps a Program: Rebind points it at
// another draw's user data (the SRT walk runs again) and says whether shadPS4 would reuse this module
// (StageSpecialization equal); Meta then gives that draw's .meta, as a fresh compile would.
class StageProgram {
public:
    static std::unique_ptr<StageProgram> Compile(const Gcn2SpvParams& p, const StageProgram* again = nullptr); // throws Error; AGAIN: once more, as that one, and not kept
    // Finished compiles kept in memory for all threads and under DIR for the next start (empty: off, the default).
    static void SetCache(const std::string& dir);
    // What a compile depends on beside the user data: two draws with the same key want the same program (or permutations of it).
    static std::array<u64, 2> CacheKey(const Gcn2SpvParams& p);
    // The kept result that fits this draw, or null. This and Compile may run on several threads at once.
    static std::unique_ptr<StageProgram> Cached(const Gcn2SpvParams& p, std::span<const u32> flat = {});
    std::string Difference(const StageProgram& other) const; // empty: the same result
    // FLAT: this draw's flat buffer from shadPS4, if there is one of the right size: no SRT walk then.
    bool Rebind(std::span<const u32> ud, std::span<const u32> flat = {}); // throws Error (SRT walk)
    std::string Meta() const;
    // The same content as Meta(), as a structure: the live path's way into p4g_build (no text formatting or
    // parsing per draw). False if there are more bindings than P4G_META_MAX_BIND.
    bool FillMeta(P4gMeta* m) const;
    // Update the internal structured meta cache for the current flat buffer and expose it without copying the
    // (large, 96-binding) structure into every module user-data record.
    bool UpdateMeta() const;
    const P4gMeta* MetaCache() const;
    u64 MetaLayout() const; // another number when more of the meta than the descriptors' words may have changed
    void ForgetMeta() const; // the next UpdateMeta starts over (its content was changed: CutMeta)
    const std::vector<u32>& Spv() const;
    std::string Summary() const;
    u32 FailedReads() const;
    std::span<const u32> Flat() const;          // the flat buffer of the last Compile/Rebind
    u64 FlatVer() const;                        // another number after every change of it
    // Tessellation: ls_stride parsed from the hull/TES tessellation constants (128 if none).
    u32 TessLsStride() const;
    std::pair<u32, u32> BindingEnd() const;     // binding_end: where the next stage's bindings start
    ~StageProgram();

private:
    StageProgram();
    struct Data;
    static std::unique_ptr<StageProgram> Prepare(const Gcn2SpvParams& p);
    static std::vector<uint8_t> Pack(const Data& S);
    static bool Unpack(const std::vector<uint8_t>& blob, Data& S);
    std::unique_ptr<Data> d;
};

// Throws Error with ps4_shc's message (without "ps4_shc: "). The SRT pass keeps its state in thread locals (ps4proto_srt.h).
Gcn2SpvResult Gcn2SpvCore(const Gcn2SpvParams& p);

// The tiling line of a T# (shadPS4's ImageInfo/TileManager numbers), as in the .meta.
std::string TilingDesc(const AmdGpu::Image& im);

// PS4 guest layout of a render target from its registers (width/height/bpe/tile mode), in the form the native
// runtime uses to convert a native gfx10 target back to guest bytes.
bool TargetTiling(unsigned width, unsigned height, unsigned bpe, unsigned tile_mode, GcnTiling* out);

} // namespace Ps4Proto
