// PS4 native prototype, shader side.
//
//   ps4_shc gcn2spv CODE.bin OUT --ud w0,w1,... --wg X,Y,Z [--tgid x,y,z] [--vgprs N] [--lds B]
//                   [--mem ADDR:FILE]...
//       GCN (gfx7) compute shader -> shadPS4 recompiler -> OUT.spv + OUT.meta
//   ps4_shc gcn2spv CODE.bin OUT --stage vs|ps [--ud ...] [--vgprs N] [--input-vgprs N] [--binding-base U,B]
//                   [--ps-input HEX] [--interp N] [--ps-input-cntl LIST] [--cb0-info HEX] [--cb-info LIST]
//                   [--col-format HEX] [--z-format HEX] [--mrtz-mask HEX]
//                   [--mem ADDR:FILE]...
//       the same for a hardware VS or PS. --ps-input is SPI_PS_INPUT_ENA (--ps-input-addr ADDR, default
//       the same), --interp SPI_PS_IN_CONTROL
//       NUM_INTERP, --ps-input-cntl SPI_PS_INPUT_CNTL_0.. (default: input i <- param i), --cb0-info /
//       --col-format the title's CB_COLOR0_INFO and
//       SPI_SHADER_COL_FORMAT (--cb-info: CB_COLOR0_INFO..CB_COLOR7_INFO, for MRTs). --binding-base continues the Vulkan binding numbers of an earlier stage
//       of the same pipeline, as shadPS4 does.
//   ps4_shc draw VS PS OUT [--mem ADDR:FILE]... [--size W,H] [--verts N] [--clear RGBA8]
//                [--topology list|strip|rect] [--viewport X,Y,W,H,ZMIN,ZMAX] [--scissor X,Y,W,H]
//                [--index ADDR,COUNT,BYTES] [--no-color] [--target I,VKFORMAT,MASK,HEXCLEAR]...
//                [--blend I,SRCC,DSTC,OPC,SRCA,DSTA,OPA]... [--blend-const R,G,B,A]
//                [--depth CLEAR,ZFUNC,ZWRITE[,ZENABLE[,BITS]]] [--stencil CLEAR,<front 7>,<back 7>]
//                [--depth-bounds MIN,MAX] [--cull none|front|back|both] [--front ccw|cw]
//                [--depth-bias CONST,CLAMP,SLOPE]
//       reference draw through RADV (graphics pipeline, linear colour targets: OUT.ref.cI per MRT slot, OUT.ref
//       for slot 0; OUT.ref.depth / OUT.ref.stencil per aspect): VS.spv/.meta and PS.spv/.meta
//       -> OUT.vs.bin/.txt, OUT.ps.bin/.txt (RADV_PS4PROTO_DUMP) and OUT.ref (the image). Run with
//       RADV_DEBUG=dumpibs,nongg to record the command stream the native draw is built from.
//       Buffers, images (tiled ones detiled on the CPU with run/gcn_tiling.h) and samplers come from the
//       .meta sharps and the --mem files. --viewport takes Vulkan's numbers (a negative height flips Y).
//       --mem maps FILE at guest address ADDR, so the SRT walker can follow pointers in user data
//       at compile time (as shadPS4 does in the guest's address space). Without it, those reads give 0.
//   ps4_shc spv2isa OUT
//       OUT.spv + OUT.meta -> Vulkan compute pipeline on RADV (the prototype build with the
//       RADV_PS4PROTO_DUMP patch) -> OUT.bin (gfx1013 code) + OUT.txt (registers, user SGPRs)
//
// Nothing is dispatched here. The gfx7 input is only decoded on the CPU, never sent to the GPU.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <sys/mman.h>
#include <vulkan/vulkan.h>

#include "gcn2spv.h"
#include "ps4proto_srt.h"
#include "../run/gcn_tiling.h"

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/info.h"
#include "video_core/amdgpu/pixel_format.h"
#include "video_core/amdgpu/regs_color.h"
#include "video_core/amdgpu/regs_primitive.h"
#include "video_core/amdgpu/tiling.h"
#include "video_core/texture_cache/tile.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"

namespace {

[[noreturn]] void Die(const std::string& msg) {
    fmt::print(stderr, "ps4_shc: {}\n", msg);
    std::exit(1);
}

std::vector<u8> ReadFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        Die("cannot read " + path);
    }
    return {std::istreambuf_iterator<char>(f), {}};
}

void WriteFile(const std::string& path, const void* data, size_t size) {
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), std::streamsize(size));
    if (!f) {
        Die("cannot write " + path);
    }
}

std::vector<u32> ParseList(const char* s) {
    std::vector<u32> out;
    while (*s) {
        char* end = nullptr;
        out.push_back(u32(std::strtoul(s, &end, 0)));
        s = (*end == ',') ? end + 1 : end;
        if (end == s && *s) {
            Die(std::string("bad number list: ") + s);
        }
    }
    return out;
}

// --mem ADDR:FILE: the file's bytes at guest address ADDR in this process (guest address == host
// address, as in shadPS4), readable by the SRT walker.
void MapGuest(const std::string& arg, std::string& meta) {
    const size_t colon = arg.find(':');
    if (colon == std::string::npos) {
        Die("--mem wants ADDR:FILE");
    }
    const u64 addr = std::strtoull(arg.substr(0, colon).c_str(), nullptr, 0);
    const std::string path = arg.substr(colon + 1);
    const auto bytes = ReadFile(path);
    const size_t size = (bytes.size() + 4095) & ~size_t(4095);
    // Captured titles also use guest memory below 4 GiB; MAP_FIXED_NOREPLACE refuses a clash with
    // this process instead of overwriting it.
    if (bytes.empty() || addr % 4096 != 0 || addr < (1ull << 20) || addr + size > (1ull << 47)) {
        Die("--mem: empty file or address not page-aligned in [1 MiB, 128 TiB)");
    }
    void* p = mmap(reinterpret_cast<void*>(addr), size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != reinterpret_cast<void*>(addr)) {
        Die(fmt::format("--mem: cannot map {:#x}", addr));
    }
    std::memcpy(p, bytes.data(), bytes.size());
    Ps4Proto::g_guest_ranges.push_back({addr, bytes.size()});
    meta += fmt::format("guest_image {:#x} {} {}\n", addr, bytes.size(), path);
}

int Gcn2Spv(int argc, char** argv) {
    if (argc < 4) {
        Die("usage: gcn2spv CODE.bin OUT --ud w0,w1,.. --wg X,Y,Z [--tgid x,y,z] [--vgprs N] [--lds BYTES]");
    }
    const std::string code_path = argv[2];
    const std::string out = argv[3];
    Ps4Proto::Gcn2SpvParams p;
    std::string mem_meta;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string opt = argv[i];
        if (opt == "--ud") p.ud = ParseList(argv[i + 1]);
        else if (opt == "--wg") p.wg = ParseList(argv[i + 1]);
        else if (opt == "--tgid") p.tgid = ParseList(argv[i + 1]);
        else if (opt == "--vgprs") p.vgprs = ParseList(argv[i + 1]).at(0);
        else if (opt == "--lds") p.lds = ParseList(argv[i + 1]).at(0);
        else if (opt == "--mem") MapGuest(argv[i + 1], mem_meta);
        else if (opt == "--stage") p.stage = argv[i + 1];
        else if (opt == "--input-vgprs") p.input_vgprs = ParseList(argv[i + 1]).at(0);
        else if (opt == "--binding-base") p.binding_base = ParseList(argv[i + 1]);
        else if (opt == "--ps-input") p.ps_input = ParseList(argv[i + 1]).at(0);
        else if (opt == "--interp") p.interp = ParseList(argv[i + 1]).at(0);
        else if (opt == "--cb0-info") p.cb0_info = ParseList(argv[i + 1]).at(0);
        else if (opt == "--cb-info") p.cb_info = ParseList(argv[i + 1]);
        else if (opt == "--col-format") p.col_format = ParseList(argv[i + 1]).at(0);
        else if (opt == "--z-format") p.z_export_format = ParseList(argv[i + 1]).at(0);
        else if (opt == "--mrtz-mask") p.mrtz_mask = ParseList(argv[i + 1]).at(0);
        else if (opt == "--ps-input-cntl") p.ps_input_cntl = ParseList(argv[i + 1]);
        else if (opt == "--ps-input-addr") p.ps_input_addr = ParseList(argv[i + 1]).at(0);
        else if (opt == "--vs-out-cntl") p.vs_out_cntl = ParseList(argv[i + 1]).at(0);
        else if (opt == "--step-rates") p.step_rates = ParseList(argv[i + 1]);
        else if (opt == "--front-face-all-bits") p.front_face_all_bits = ParseList(argv[i + 1]).at(0);
        else if (opt == "--fp-modes") p.fp_modes = ParseList(argv[i + 1]).at(0);
        else if (opt == "--depth-before-shader") p.depth_before_shader = ParseList(argv[i + 1]).at(0);
        else if (opt == "--num-samples") p.num_samples = ParseList(argv[i + 1]).at(0);
        else if (opt == "--hs-input-cp") p.hs_input_cp = ParseList(argv[i + 1]).at(0);
        else if (opt == "--hs-output-cp") p.hs_output_cp = ParseList(argv[i + 1]).at(0);
        else if (opt == "--oc-lds") p.oc_lds = ParseList(argv[i + 1]).at(0);
        else if (opt == "--tess-type") p.tess_type = ParseList(argv[i + 1]).at(0);
        else if (opt == "--tess-topology") p.tess_topology = ParseList(argv[i + 1]).at(0);
        else if (opt == "--tess-partitioning") p.tess_partitioning = ParseList(argv[i + 1]).at(0);
        else if (opt == "--ls-stride") p.ls_stride = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-in-itemsize") p.gs_in_vertex_data_size = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-out-itemsize") p.gs_out_vertex_data_size = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-output-vertices") p.gs_output_vertices = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-in-primitive") p.gs_in_primitive = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-out-primitive") p.gs_out_primitive_type = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-instance-cnt") p.gs_instance_cnt = ParseList(argv[i + 1]).at(0);
        else if (opt == "--gs-mode") p.gs_mode = ParseList(argv[i + 1]).at(0);
        else if (opt == "--vs-copy") {
            const auto copy_bytes = ReadFile(argv[i + 1]);
            if (copy_bytes.size() % 4 != 0 || copy_bytes.empty()) {
                Die("--vs-copy size is not a multiple of 4");
            }
            p.vs_copy.resize(copy_bytes.size() / 4);
            std::memcpy(p.vs_copy.data(), copy_bytes.data(), copy_bytes.size());
        } else if (opt == "--vs-copy-hash") p.vs_copy_hash = ParseList(argv[i + 1]).at(0);
        else if (opt == "--vs-indirect") p.vs_indirect = ParseList(argv[i + 1]).at(0) != 0;
        else if (opt == "--vs-tess-emulated") p.vs_tess_emulated_primitive = ParseList(argv[i + 1]).at(0) != 0;
        else Die("unknown option " + opt);
    }
    if (p.stage != "cs" && p.stage != "vs" && p.stage != "ps" && p.stage != "ls" && p.stage != "hs" &&
        p.stage != "es" && p.stage != "export" && p.stage != "geometry") {
        Die("--stage: cs, vs, ps, ls, hs, es, export or geometry");
    }
    const auto bytes = ReadFile(code_path);
    if (bytes.size() % 4 != 0 || bytes.empty()) {
        Die("code size is not a multiple of 4");
    }
    std::vector<u32> code(bytes.size() / 4);
    std::memcpy(code.data(), bytes.data(), bytes.size());
    p.code = code;
    Ps4Proto::Gcn2SpvResult r;
    try {
        r = Ps4Proto::Gcn2SpvCore(p);
    } catch (const Ps4Proto::Error& e) {
        Die(e.what());
    }
    WriteFile(out + ".spv", r.spv.data(), r.spv.size() * 4);
    if (r.failed_reads) {
        fmt::print(stderr, "ps4_shc: warning: {} SRT reads outside --mem memory read as 0\n", r.failed_reads);
    }
    const std::string meta = mem_meta + r.meta;
    WriteFile(out + ".meta", meta.data(), meta.size());
    fmt::print("{}.spv: {} words; {}\n{}", out, r.spv.size(), r.summary, meta);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// spv2isa: compile through RADV and let the patched driver dump the result.

#define VKCHECK(x)                                                                                 \
    do {                                                                                           \
        VkResult r_ = (x);                                                                         \
        if (r_ != VK_SUCCESS) Die(fmt::format("{} failed: {}", #x, int(r_)));                      \
    } while (0)

int Spv2Isa(int argc, char** argv) {
    if (argc < 3) {
        Die("usage: spv2isa OUT");
    }
    const std::string out = argv[2];
    const auto spv_bytes = ReadFile(out + ".spv");
    std::ifstream meta_in(out + ".meta");
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (std::string line; std::getline(meta_in, line);) {
        u32 b = 0;
        if (std::sscanf(line.c_str(), "binding %u", &b) == 1) {
            bindings.push_back({b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
    }

    const std::string dump = out;
    setenv("RADV_PS4PROTO_DUMP", dump.c_str(), 1);
    setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ps4_shc";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    VKCHECK(vkCreateInstance(&ici, nullptr, &instance));

    u32 count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> pds(count);
    vkEnumeratePhysicalDevices(instance, &count, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : pds) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(p, &props);
        if (props.vendorID == 0x1002) {
            pd = p;
            fmt::print("device: {}\n", props.deviceName);
            break;
        }
    }
    if (pd == VK_NULL_HANDLE) {
        Die("no AMD Vulkan device");
    }

    // Enable every core feature the driver reports, as the SPIR-V may need int8/16/64 or fp16/64.
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    f2.features.robustBufferAccess = VK_FALSE;

    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(count);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, qfs.data());
    u32 qf = ~0u;
    for (u32 i = 0; i < count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qf = i;
            break;
        }
    }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    VKCHECK(vkCreateDevice(pd, &dci, nullptr, &device));

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = u32(bindings.size());
    dslci.pBindings = bindings.data();
    VkDescriptorSetLayout dsl;
    VKCHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout;
    VKCHECK(vkCreatePipelineLayout(device, &plci, nullptr, &layout));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv_bytes.size();
    smci.pCode = reinterpret_cast<const u32*>(spv_bytes.data());
    VkShaderModule module;
    VKCHECK(vkCreateShaderModule(device, &smci, nullptr, &module));

    // GCN code is written for 64 lanes.
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = 64;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &rss};
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    VkPipeline pipeline;
    VKCHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));
    fmt::print("compiled; dump in {}.bin / {}.txt\n", dump, dump);

    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, module, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}


// ---------------------------------------------------------------------------------------------
// draw: the reference. The two recompiled stages as one Vulkan graphics pipeline on RADV, one draw into
// a linear RGBA8 image in host memory. Run with RADV_DEBUG=dumpibs,nongg: RADV prints every IB it
// submits (each dword, decoded), and the native draw (gfx/ib2native.py, run/ps4_draw.c) is built from
// the one with the draw in it.

struct StageMeta {
    std::vector<u32> user_data;
    std::vector<u8> flat_data; // draw.txt's flat buffer (--vs-flat / --ps-flat for the reference)
    u32 num_user_data = 0, srt_flat_dw = 0;
    struct Bind {
        u32 binding;
        std::string type;
        u32 sharp[8]; // 4 words for buffers and samplers, 8 for images
        std::string tiling; // images: ps4_shc's "tiling" line
    };
    std::vector<Bind> binds;
};

StageMeta ReadStageMeta(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        Die("cannot read " + path);
    }
    StageMeta m;
    for (std::string line; std::getline(in, line);) {
        char type[32];
        u32 b = 0, s[8] = {};
        if (std::sscanf(line.c_str(), "num_user_data %u", &b) == 1) {
            m.num_user_data = b;
        } else if (std::sscanf(line.c_str(), "srt_flat_dw %u", &b) == 1) {
            m.srt_flat_dw = b;
        } else if (line.rfind("user_data ", 0) == 0) {
            const char* q = line.c_str() + 10;
            for (char* end = nullptr;; q = end) {
                const u32 w = u32(std::strtoul(q, &end, 0));
                if (end == q) break;
                m.user_data.push_back(w);
            }
        } else if (std::sscanf(line.c_str(), "binding %u type %31s", &b, type) == 2) {
            const size_t at = line.find(" sharp ");
            const int want = std::string(type) == "image" ? 8 : 4;
            if (at == std::string::npos ||
                std::sscanf(line.c_str() + at, " sharp %x %x %x %x %x %x %x %x", &s[0], &s[1], &s[2], &s[3], &s[4],
                            &s[5], &s[6], &s[7]) < want) {
                Die("draw: binding line without its sharp: " + line);
            }
            StageMeta::Bind bd{b, type, {}, {}};
            std::memcpy(bd.sharp, s, want * 4);
            m.binds.push_back(bd);
        } else if (std::sscanf(line.c_str(), "tiling %u", &b) == 1) {
            for (auto& bd : m.binds) {
                if (bd.binding == b) bd.tiling = line;
            }
        }
    }
    return m;
}

struct GuestFile {
    u64 addr;
    std::vector<u8> bytes;
};

u32 FindMemType(VkPhysicalDevice pd, u32 bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (u32 i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    Die("no host-visible memory type");
}

// The bytes [addr, addr + n) from the --mem files, or nullptr.
const u8* GuestBytes(const std::vector<GuestFile>& mem, u64 addr, u64 n) {
    for (const auto& g : mem) {
        if (addr >= g.addr && addr + n <= g.addr + g.bytes.size()) return g.bytes.data() + (addr - g.addr);
    }
    return nullptr;
}

// PS4 T# data/number format -> Vulkan format, the ones the reference needs so far (shadPS4's
// LiverpoolToVK::SurfaceFormat for these pairs).
VkFormat RefImageFormat(u32 dfmt, u32 nfmt) {
    struct F {
        u32 d, n;
        VkFormat f;
    };
    static const F tab[] = {
        {1, 0, VK_FORMAT_R8_UNORM},           {3, 0, VK_FORMAT_R8G8_UNORM},
        {10, 0, VK_FORMAT_R8G8B8A8_UNORM},    {10, 9, VK_FORMAT_R8G8B8A8_SRGB},
        {4, 7, VK_FORMAT_R32_SFLOAT},         {5, 7, VK_FORMAT_R16G16_SFLOAT},
        {11, 7, VK_FORMAT_R32G32_SFLOAT},     {12, 7, VK_FORMAT_R16G16B16A16_SFLOAT},
        {12, 0, VK_FORMAT_R16G16B16A16_UNORM}, {14, 7, VK_FORMAT_R32G32B32A32_SFLOAT},
        {2, 7, VK_FORMAT_R16_SFLOAT},         {2, 0, VK_FORMAT_R16_UNORM},         {6, 7, VK_FORMAT_B10G11R11_UFLOAT_PACK32},
        {35, 0, VK_FORMAT_BC1_RGBA_UNORM_BLOCK}, {35, 9, VK_FORMAT_BC1_RGBA_SRGB_BLOCK},
        {36, 0, VK_FORMAT_BC2_UNORM_BLOCK},   {36, 9, VK_FORMAT_BC2_SRGB_BLOCK},
        {37, 0, VK_FORMAT_BC3_UNORM_BLOCK},   {37, 9, VK_FORMAT_BC3_SRGB_BLOCK},
        {38, 0, VK_FORMAT_BC4_UNORM_BLOCK},   {38, 1, VK_FORMAT_BC4_SNORM_BLOCK},
        {39, 0, VK_FORMAT_BC5_UNORM_BLOCK},   {39, 1, VK_FORMAT_BC5_SNORM_BLOCK},
        {40, 0, VK_FORMAT_BC6H_UFLOAT_BLOCK}, {40, 7, VK_FORMAT_BC6H_UFLOAT_BLOCK},
        {40, 1, VK_FORMAT_BC6H_SFLOAT_BLOCK}, {41, 0, VK_FORMAT_BC7_UNORM_BLOCK},
        {41, 9, VK_FORMAT_BC7_SRGB_BLOCK},
    };
    for (const auto& t : tab) {
        if (t.d == dfmt && t.n == nfmt) return t.f;
    }
    Die(fmt::format("draw: image format dfmt {} nfmt {} not in the reference's table", dfmt, nfmt));
}

VkComponentSwizzle RefSwizzle(u32 sel) {
    switch (sel) {
    case 0: return VK_COMPONENT_SWIZZLE_ZERO;
    case 1: return VK_COMPONENT_SWIZZLE_ONE;
    case 4: return VK_COMPONENT_SWIZZLE_R;
    case 5: return VK_COMPONENT_SWIZZLE_G;
    case 6: return VK_COMPONENT_SWIZZLE_B;
    case 7: return VK_COMPONENT_SWIZZLE_A;
    }
    Die(fmt::format("draw: T# dst_sel {}", sel));
}

// PS4 S# -> VkSamplerCreateInfo, refusing what a plain Vulkan sampler cannot say (field layout: shadPS4's
// AmdGpu::Sampler).
VkSamplerCreateInfo RefSampler(const u32 s[4]) {
    const u32 clamp[3] = {s[0] & 7, (s[0] >> 3) & 7, (s[0] >> 6) & 7};
    const u32 aniso = (s[0] >> 9) & 7, depth_cmp = (s[0] >> 12) & 7, unnorm = (s[0] >> 15) & 1;
    const u32 min_lod = s[1] & 0xfff, max_lod = (s[1] >> 12) & 0xfff;
    const u32 bias = s[2] & 0x3fff, mag = (s[2] >> 20) & 3, min = (s[2] >> 22) & 3, mip = (s[2] >> 26) & 3;
    const u32 border = s[3] >> 30;
    // MAX_ANISO_RATIO only matters with the anisotropic XY filters (2: aniso point, 3: aniso bilinear); with
    // point or bilinear filters the hardware ignores it. An anisotropic S# becomes maxAnisotropy 1 << ratio
    // with nearest/linear filters, which RADV turns back into the aniso filters on both min and mag; RADV
    // also derives ANISO_THRESHOLD, ANISO_BIAS, PERF_MIP and ANISO_OVERRIDE from the ratio, where the
    // title's S# has its own values (ps4_draw --radv-aniso writes RADV's for an exact comparison).
    // DEPTH_COMPARE_FUNC uses VkCompareOp's numbering; it only applies to the *_C sample instructions
    // (shadPS4 emits Dref sampling for them). Border colours 0..2: transparent black, opaque black, opaque
    // white (3: the border-colour table, not handled).
    const bool aniso_filter = mag > 1 || min > 1;
    if (aniso_filter && ((mag > 1) != (min > 1) || aniso == 0 || aniso > 4)) {
        Die(fmt::format("draw: S# {:#x} {:#x} {:#x} {:#x}: anisotropic filter on only one of min/mag, or ratio {}",
                        s[0], s[1], s[2], s[3], aniso));
    }
    // TRUNC_COORD (word0 bit 27): how point sampling picks a texel for a coordinate on a texel edge. RADV
    // sets it in every nearest/nearest sampler; Draw() turns that off (driconf radv_disable_trunc_coord) so
    // the reference keeps the PS4's 0, and a title's 1 is refused here.
    if ((s[0] >> 27) & 1) Die(fmt::format("draw: S# {:#x}: TRUNC_COORD set", s[0]));
    if (unnorm || border == 3 || bias) {
        Die(fmt::format("draw: S# {:#x} {:#x} {:#x} {:#x}: unnormalized coordinates, "
                        "LOD bias or a border colour from the table",
                        s[0], s[1], s[2], s[3]));
    }
    VkSamplerAddressMode modes[3];
    for (int i = 0; i < 3; i++) {
        switch (clamp[i]) {
        case 0: modes[i] = VK_SAMPLER_ADDRESS_MODE_REPEAT; break;
        case 1: modes[i] = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; break;
        case 2: modes[i] = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; break;
        case 3: modes[i] = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE; break;
        case 6: modes[i] = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; break;
        default: Die(fmt::format("draw: S# clamp mode {}", clamp[i]));
        }
    }
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = mag & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST; // 1 bilinear, 3 aniso bilinear
    ci.minFilter = min & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.anisotropyEnable = aniso_filter;
    ci.maxAnisotropy = aniso_filter ? float(1u << aniso) : 1.0f;
    ci.mipmapMode = mip == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = modes[0];
    ci.addressModeV = modes[1];
    ci.addressModeW = modes[2];
    ci.minLod = float(min_lod) / 256.0f; // 4.8 fixed point
    ci.maxLod = mip == 0 ? ci.minLod : float(max_lod) / 256.0f;
    if (const char* lod0 = getenv("PS4_DIAG_LOD0"); lod0 && *lod0 == '1') ci.maxLod = 0.0f; // diagnostics
    ci.borderColor = border == 2   ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                     : border == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                   : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    ci.compareEnable = depth_cmp != 0;
    ci.compareOp = VkCompareOp(depth_cmp);
    return ci;
}

std::vector<float> ParseFloats(const char* s) {
    std::vector<float> out;
    while (*s) {
        char* end = nullptr;
        out.push_back(std::strtof(s, &end));
        if (end == s) Die(std::string("bad number list: ") + s);
        s = (*end == ',') ? end + 1 : end;
    }
    return out;
}

int Draw(int argc, char** argv) {
    // Point sampling as the PS4's S# says (TRUNC_COORD 0), not RADV's default for nearest samplers.
    setenv("radv_disable_trunc_coord", "true", 1);
    const bool tess = std::strcmp(argv[1], "draw-tess") == 0;
    const int nstages = tess ? 4 : 2;
    if (argc < (tess ? 7 : 5)) {
        Die("usage: draw VS PS OUT | draw-tess LS HS ES PS OUT [--mem ADDR:FILE]... [--size W,H] [--verts N] "
            "[--clear RGBA8] [--topology list|strip|rect|patch] [--patch N] [--viewport X,Y,W,H,ZMIN,ZMAX] "
            "[--scissor X,Y,W,H] [--index ADDR,COUNT,BYTES] [--no-color] "
            "[--target I,VKFORMAT,MASK,HEXCLEAR[,W,H]]... [--blend I,SRCC,DSTC,OPC,SRCA,DSTA,OPA]... "
            "[--blend-const R,G,B,A] [--depth CLEAR,ZFUNC,ZWRITE[,ZENABLE[,BITS]]] [--depth-size W,H] "
            "[--depth-clamp] [--clip-gl] [--stencil CLEAR,FAIL,PASS,ZFAIL,FUNC,CMP,WRITE,REF,"
            "BFAIL,BPASS,BZFAIL,BFUNC,BCMP,BWRITE,BREF] [--depth-bounds MIN,MAX] "
            "[--cull none|front|back|both] [--front ccw|cw] [--depth-bias CONST,CLAMP,SLOPE]");
    }
    std::string prefixes[4];
    std::string out;
    int opt_start;
    if (tess) {
        for (int k = 0; k < 4; k++) prefixes[k] = argv[2 + k];
        out = argv[6];
        opt_start = 7;
    } else {
        prefixes[0] = argv[2];
        prefixes[1] = argv[3];
        out = argv[4];
        opt_start = 5;
    }
    auto stage_label = [&](int st) -> const char* {
        static const char* names[4] = {"ls", "hs", "es", "ps"};
        return tess ? names[st] : (st ? "ps" : "vs");
    };
    auto stage_flag = [&](int st) -> VkShaderStageFlagBits {
        static const VkShaderStageFlagBits f[4] = {VK_SHADER_STAGE_VERTEX_BIT,
                                                VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                                                VK_SHADER_STAGE_FRAGMENT_BIT};
        return tess ? f[st] : (st ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT);
    };
    std::vector<GuestFile> mem;
    std::string flat_path[4];
    std::vector<u32> size{64, 64};
    u32 verts = 3, instances = 1, clear = 0xff402010; // A B G R in memory order R G B A = 10 20 40 ff
    u32 patch_cp = 1;
    std::string topology = "list";
    std::vector<float> viewport;
    std::vector<u32> scissor;
    // Indexed draws: the index buffer from guest memory (ADDR, COUNT indices of BYTES each).
    std::vector<u64> index;
    // Depth: a D32_SFLOAT attachment cleared to CLEAR (the 32-bit float as hex), compare op ZFUNC (the PS4's
    // DB_DEPTH_CONTROL.ZFUNC: the same numbering as VkCompareOp), writes on/off; read back linear (OUT.ref.depth).
    // [,ZENABLE (default 1), BITS 32 or 16 (D32_SFLOAT / D16_UNORM)].
    std::vector<u32> depth;
    bool color = true;
    std::string cull = "none", front = "ccw";
    std::vector<float> bias, bounds, blend_const;
    // Colour targets: slot I, Vulkan format, write mask, the starting texel as hex bytes in memory order (the
    // native surface starts with the same bytes). None given: target 0 RGBA8 UNORM from --clear.
    // Attachments may be larger than the render area (--size): the PS4 binds targets and depth buffers of
    // different sizes; each gets its own size (W,H; --depth-size) and is read back whole.
    struct Target {
        u32 slot;
        VkFormat format;
        u32 mask;
        std::vector<u8> clear;
        std::vector<u32> blend; // empty: off; else VkBlendFactor/VkBlendOp: SRCC DSTC OPC SRCA DSTA OPA
        u32 w = 0, h = 0;
    };
    std::vector<u32> depth_size;
    bool depth_clamp = false; // depthClampEnable: RADV then clamps to the viewport and turns near/far clipping off
    // OpenGL clip space (z in -w..w; the PS4's PA_CL_CLIP_CNTL.DX_CLIP_SPACE_DEF 0): VK_EXT_depth_clip_control's
    // negativeOneToOne, the viewport's depth range then mapped as RADV does (scale (max-min)/2, offset (min+max)/2).
    bool clip_gl = false;
    std::vector<Target> targets;
    std::vector<std::vector<u32>> blends;
    // Stencil (needs --depth): CLEAR, then front FAIL PASS ZFAIL (VkStencilOp) FUNC (VkCompareOp) CMP WRITE REF
    // masks/reference, then the same for back faces.
    std::vector<u32> stencil;
    for (int i = opt_start; i < argc; i += 2) {
        const std::string opt = argv[i];
        if (opt == "--no-color") {
            color = false;
            i--;
            continue;
        }
        if (opt == "--depth-clamp") {
            depth_clamp = true;
            i--;
            continue;
        }
        if (opt == "--clip-gl") {
            clip_gl = true;
            i--;
            continue;
        }
        if (i + 1 >= argc) Die("option without a value: " + opt);
        if (opt == "--mem") {
            const std::string a = argv[i + 1];
            const size_t colon = a.find(':');
            if (colon == std::string::npos) Die("--mem wants ADDR:FILE");
            mem.push_back({std::strtoull(a.substr(0, colon).c_str(), nullptr, 0), ReadFile(a.substr(colon + 1))});
        } else if (opt == "--vs-flat" || opt == "--ls-flat") flat_path[0] = argv[i + 1];
        else if (opt == "--hs-flat") flat_path[1] = argv[i + 1];
        else if (opt == "--es-flat") flat_path[2] = argv[i + 1];
        else if (opt == "--ps-flat") flat_path[tess ? 3 : 1] = argv[i + 1];
        else if (opt == "--size") size = ParseList(argv[i + 1]);
        else if (opt == "--patch") patch_cp = ParseList(argv[i + 1]).at(0);
        else if (opt == "--verts") verts = ParseList(argv[i + 1]).at(0);
        else if (opt == "--instances") instances = ParseList(argv[i + 1]).at(0);
        else if (opt == "--clear") clear = ParseList(argv[i + 1]).at(0);
        else if (opt == "--topology") topology = argv[i + 1];
        else if (opt == "--viewport") viewport = ParseFloats(argv[i + 1]);
        else if (opt == "--scissor") scissor = ParseList(argv[i + 1]);
        else if (opt == "--index") {
            for (u32 v : ParseList(argv[i + 1])) index.push_back(v);
            // ParseList is 32-bit: take the address separately
            const std::string a = argv[i + 1];
            index.at(0) = std::strtoull(a.substr(0, a.find(',')).c_str(), nullptr, 0);
        } else if (opt == "--depth") depth = ParseList(argv[i + 1]);
        else if (opt == "--stencil") stencil = ParseList(argv[i + 1]);
        else if (opt == "--depth-bounds") bounds = ParseFloats(argv[i + 1]);
        else if (opt == "--blend-const") blend_const = ParseFloats(argv[i + 1]);
        else if (opt == "--blend") blends.push_back(ParseList(argv[i + 1]));
        else if (opt == "--depth-size") depth_size = ParseList(argv[i + 1]);
        else if (opt == "--target") {
            std::vector<std::string> f;
            std::string a = argv[i + 1];
            for (size_t p = 0;;) {
                const size_t c = a.find(',', p);
                f.push_back(a.substr(p, c == std::string::npos ? c : c - p));
                if (c == std::string::npos) break;
                p = c + 1;
            }
            if (f.size() != 4 && f.size() != 6) Die("--target I,VKFORMAT,MASK,HEXCLEAR[,W,H]");
            const auto n = [&](size_t k) { return u32(std::strtoul(f[k].c_str(), nullptr, 0)); };
            Target t{n(0), VkFormat(n(1)), n(2), {}, {}};
            if (f.size() == 6) t.w = n(4), t.h = n(5);
            std::string hx = f[3];
            if (hx.rfind("0x", 0) == 0) hx = hx.substr(2);
            for (size_t k = 0; k + 1 < hx.size(); k += 2) t.clear.push_back(u8(std::stoul(hx.substr(k, 2), nullptr, 16)));
            targets.push_back(t);
        }
        else if (opt == "--cull") cull = argv[i + 1];
        else if (opt == "--front") front = argv[i + 1];
        else if (opt == "--depth-bias") bias = ParseFloats(argv[i + 1]);
        else Die("unknown option " + opt);
    }
    const u32 width = size.at(0), height = size.at(1);
    if (width == 0 || height == 0 || width > 4096 || height > 4096 || verts == 0 || verts > (1u << 24) ||
        instances == 0 || instances > 65536) {
        Die("bad --size/--verts");
    }
    if ((topology != "list" && topology != "strip" && topology != "rect" && topology != "patch") ||
        (tess && topology != "patch") || (!tess && topology == "patch") ||
        patch_cp == 0 || patch_cp > 32 ||
        (!viewport.empty() && viewport.size() != 6) ||
        (!scissor.empty() && (scissor.size() != 4 || scissor[0] + scissor[2] > width ||
                              scissor[1] + scissor[3] > height))) {
        Die("bad --topology/--patch/--viewport/--scissor");
    }
    if (depth_size.empty()) depth_size = {width, height};
    if (depth_size.size() != 2 || depth_size[0] < width || depth_size[1] < height || depth_size[0] > 16384 ||
        depth_size[1] > 16384)
        Die("bad --depth-size");
    const u32 dw = depth_size[0], dh = depth_size[1];
    if (depth.size() == 3) depth.push_back(1);
    if (depth.size() == 4) depth.push_back(32);
    if (color && targets.empty()) {
        targets.push_back({0, VK_FORMAT_R8G8B8A8_UNORM, 0xf, {}, {}});
        for (int k = 0; k < 4; k++) targets[0].clear.push_back(u8(clear >> (8 * k)));
    }
    if (!color) targets.clear();
    for (auto& t : targets) {
        if (!t.w) t.w = width, t.h = height;
        if (t.slot > 7 || t.mask > 0xf || t.clear.empty() || t.clear.size() > 16 || t.w < width || t.h < height ||
            t.w > 16384 || t.h > 16384)
            Die("bad --target");
        for (size_t k = 0; k < targets.size(); k++) {
            if (&targets[k] != &t && targets[k].slot == t.slot) Die("--target: a slot twice");
        }
    }
    for (const auto& b : blends) {
        bool found = false;
        for (auto& t : targets) {
            if (b.size() == 7 && b[0] == t.slot) t.blend.assign(b.begin() + 1, b.end()), found = true;
        }
        if (!found) Die("--blend: I,SRCC,DSTC,OPC,SRCA,DSTA,OPA for a --target slot");
    }
    if ((!index.empty() && (index.size() != 3 || (index[2] != 2 && index[2] != 4) || index[1] != verts)) ||
        (!depth.empty() && (depth.size() != 5 || depth[1] > 7 || (depth[4] != 32 && depth[4] != 16))) ||
        (targets.empty() && depth.empty()) || (!stencil.empty() && (stencil.size() != 15 || depth.empty())) ||
        (!bounds.empty() && (bounds.size() != 2 || depth.empty())) ||
        (!blend_const.empty() && blend_const.size() != 4) ||
        (cull != "none" && cull != "front" && cull != "back" && cull != "both") || (front != "ccw" && front != "cw") ||
        (!bias.empty() && bias.size() != 3)) {
        Die("bad --index/--depth/--no-color/--cull/--front/--depth-bias");
    }
    StageMeta metas[4];
    std::vector<u8> spvs[4];
    for (int st = 0; st < nstages; st++) {
        metas[st] = ReadStageMeta(prefixes[st] + ".meta");
        if (!flat_path[st].empty()) {
            const auto bytes = ReadFile(flat_path[st]);
            if (bytes.size() % 4) Die("draw: --*-flat: size is not a multiple of 4");
            metas[st].flat_data = bytes;
        }
        spvs[st] = ReadFile(prefixes[st] + ".spv");
    }

    setenv("RADV_PS4PROTO_DUMP", out.c_str(), 1);
    setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ps4_shc draw";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    VKCHECK(vkCreateInstance(&ici, nullptr, &instance));
    u32 count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> pds(count);
    vkEnumeratePhysicalDevices(instance, &count, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : pds) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(p, &props);
        if (props.vendorID == 0x1002) {
            pd = p;
            fmt::print("device: {}\n", props.deviceName);
            break;
        }
    }
    if (pd == VK_NULL_HANDLE) Die("no AMD Vulkan device");
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    f2.features.robustBufferAccess = VK_FALSE;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(count);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, qfs.data());
    u32 qf = ~0u;
    for (u32 i = 0; i < count && qf == ~0u; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) qf = i;
    }
    if (qf == ~0u) Die("no graphics queue");
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceDepthClipControlFeaturesEXT fclip{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    const char* clip_ext = VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    if (clip_gl) {
        fclip.depthClipControl = VK_TRUE;
        f13.pNext = &fclip;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &clip_ext;
    }
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    VKCHECK(vkCreateDevice(pd, &dci, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, qf, 0, &queue);

    // Host-visible buffers: one per binding, filled the way shadPS4's BindBuffers fills them.
    std::vector<VkDescriptorSetLayoutBinding> layout_binds;
    struct HostBuf {
        u32 binding;
        VkBuffer buf;
        VkDeviceMemory memory;
        u64 size;
    };
    std::vector<HostBuf> bufs;
    // Images: an optimal-tiling VkImage each, filled from a host staging buffer in the draw's command
    // buffer; texels detiled on the CPU (the same detiler the native runner uses).
    struct RefImage {
        u32 binding;
        VkImage image;
        VkDeviceMemory memory;
        VkImageView view;
        HostBuf staging;
        u32 w, h, d, levels; // every mip of the T# (base_level..last_level viewed)
        std::vector<u64> level_off; // each mip's start in the staging buffer
        u64 mem_size = 0;
        u32 layers = 1; // array layers (6 per cube for a cube map)
    };
    std::vector<RefImage> images;
    struct RefSamp {
        u32 binding;
        VkSampler sampler;
    };
    std::vector<RefSamp> samplers;
    auto host_buffer = [&](u32 binding, const std::vector<u8>& data, VkBufferUsageFlags usage) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = data.size();
        bci.usage = usage;
        HostBuf h{binding, VK_NULL_HANDLE, VK_NULL_HANDLE, data.size()};
        VKCHECK(vkCreateBuffer(device, &bci, nullptr, &h.buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, h.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemType(pd, req.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VKCHECK(vkAllocateMemory(device, &mai, nullptr, &h.memory));
        VKCHECK(vkBindBufferMemory(device, h.buf, h.memory, 0));
        void* p;
        VKCHECK(vkMapMemory(device, h.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(p, data.data(), data.size());
        vkUnmapMemory(device, h.memory);
        return h;
    };
    std::string info;
    for (int st = 0; st < nstages; st++) {
        const StageMeta& m = metas[st];
        bool flatbuf = false;
        for (const auto& b : m.binds) flatbuf |= b.type == "flatbuf";
        // srt_flat_dw > 16: words the SRT walker fetched for sharps; they only matter when the flat buffer
        // (which would carry them) is bound.
        if ((flatbuf && m.srt_flat_dw > Shader::NUM_USER_DATA_REGS && m.flat_data.empty()) ||
            m.user_data.size() < m.num_user_data) {
            Die("draw: no SRT yet");
        }
        for (const auto& b : m.binds) {
            if (b.type == "image") {
                const u32* t = b.sharp;
                const u64 base = (u64(t[0]) | u64(t[1] & 0x3f) << 32) << 8;
                const u32 dfmt = (t[1] >> 20) & 0x3f, nfmt = (t[1] >> 26) & 0xf;
                const u32 w = (t[2] & 0x3fff) + 1, h = ((t[2] >> 14) & 0x3fff) + 1;
                const u32 sel = t[3] & 0xfff, tiling = (t[3] >> 20) & 0x1f, type = t[3] >> 28;
                const u32 base_lvl = (t[3] >> 12) & 0xf, last_lvl = (t[3] >> 16) & 0xf;
                if ((type != 9 && type != 10 && type != 11 && type != 12 && type != 13) || base_lvl > last_lvl) {
                    Die("draw: only 2D, 3D, 1D/2D array and cube images so far");
                }
                const u32 d = type == 10 ? (t[4] & 0x1fff) + 1 : 1;
                // A cube map: shadPS4 samples it as a 2D array of 6 faces per cube (face in the coordinates);
                // the view clamps LAST_ARRAY to the faces there are, as shadPS4's NumViewLayers does. With the
                // T#'s POW2PAD the memory holds a power of two of layers (6 -> 8): all are copied, 6 viewed.
                // A 1D array (12) is also a 2D array here: shadPS4's SPIR-V emitter maps Color1DArray to
                // Dim2D arrayed with height 1 (spirv_emit_context.cpp ImageType), and the CPU detiler already
                // packs its layers as GcnMipElems(t, mip, 0) does.
                const u32 cubes = (t[4] & 0x1fff) + 1;
                const u32 faces = type == 11 ? cubes * 6 : 1;
                const bool is_array = type == 12 || type == 13;
                const u32 base_arr = (type == 11 || is_array) ? t[5] & 0x1fff : 0;
                u32 last_arr = (type == 11 || is_array) ? (t[5] >> 13) & 0x1fff : 0;
                if (type == 11) last_arr = std::min(last_arr, faces - 1);
                GcnTiling tl;
                int tb = -1;
                const char* why = b.tiling.empty() ? "no tiling line" : GcnParseTiling(b.tiling.c_str(), &tb, &tl);
                if (why || u32(tb) != b.binding) Die(fmt::format("draw: image binding {}: {}", b.binding, why));
                if (is_array) last_arr = std::min(last_arr, tl.layers ? tl.layers - 1 : 0u);
                if (base_arr > last_arr) Die("draw: array base layer above the last");
                if (tl.samples != 1 || tl.bits % 8 || tl.width != w || tl.height != h || tl.depth != d ||
                    (type == 11 && tl.layers < faces) || (is_array && tl.layers < last_arr - base_arr + 1)) {
                    Die("draw: image layout not handled (MSAA or mismatching size)");
                }
                if (tl.levels != last_lvl + 1) Die("draw: the T# declares more mips than its size has");
                const VkFormat vf = RefImageFormat(dfmt, nfmt);
                const u8* src = GuestBytes(mem, base, tl.size);
                if (!src) Die(fmt::format("draw: no --mem covers the image at {:#x}+{}", base, tl.size));
                // Every mip packed (slice, row, element; blocks for BCn), the same gather the native runner uses.
                const u32 gd = (type == 11 || is_array) ? 0 : d; // 0: every layer of a cube/array (GcnMipElems)
                const u32 layers = (type == 11 || is_array) ? tl.layers : 1;
                std::vector<u8> texels(GcnPackedSize(&tl, gd));
                std::vector<u64> level_off;
                const bool linear = tiling == 8 || tiling == 31;
                for (u32 lv = 0, o = 0; lv < tl.levels; lv++) {
                    level_off.push_back(o);
                    if (const char* e = GcnGatherMip(&tl, linear, lv, gd, src, texels.data() + o)) {
                        Die(fmt::format("draw: image binding {} mip {}: {}", b.binding, lv, e));
                    }
                    u32 ew, eh, ed;
                    GcnMipElems(&tl, lv, gd, &ew, &eh, &ed);
                    o += ew * eh * ed * (tl.bits / 8);
                }
                RefImage ri{b.binding, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                            host_buffer(b.binding, texels, VK_BUFFER_USAGE_TRANSFER_SRC_BIT), w, h, d, tl.levels,
                            level_off, 0, layers};
                VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                ci.imageType = type == 10 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
                ci.format = vf;
                ci.extent = {w, h, d};
                ci.mipLevels = tl.levels;
                ci.arrayLayers = layers;
                ci.samples = VK_SAMPLE_COUNT_1_BIT;
                ci.tiling = VK_IMAGE_TILING_OPTIMAL;
                ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VKCHECK(vkCreateImage(device, &ci, nullptr, &ri.image));
                VkMemoryRequirements req;
                vkGetImageMemoryRequirements(device, ri.image, &req);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = req.size;
                // PS4_DIAG_DUMP_IMAGES=DIR (diagnostics): host-visible memory, dumped raw after the draw, to
                // compare RADV's own layout with the native runner's (aco/ps4_dsurf texture).
                const bool dump_img = getenv("PS4_DIAG_DUMP_IMAGES") != nullptr;
                mai.memoryTypeIndex = FindMemType(pd, req.memoryTypeBits,
                                                  dump_img ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : 0);
                VKCHECK(vkAllocateMemory(device, &mai, nullptr, &ri.memory));
                VKCHECK(vkBindImageMemory(device, ri.image, ri.memory, 0));
                ri.mem_size = req.size;
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                vci.image = ri.image;
                vci.viewType = type == 10 ? VK_IMAGE_VIEW_TYPE_3D
                               : (type == 11 || is_array) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                vci.format = vf;
                vci.components = {RefSwizzle(sel & 7), RefSwizzle((sel >> 3) & 7), RefSwizzle((sel >> 6) & 7),
                                  RefSwizzle((sel >> 9) & 7)};
                vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_lvl, last_lvl - base_lvl + 1, base_arr,
                                        last_arr - base_arr + 1};
                VKCHECK(vkCreateImageView(device, &vci, nullptr, &ri.view));
                images.push_back(ri);
                layout_binds.push_back({b.binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                                        stage_flag(st), nullptr});
                const std::string layer_info =
                    type == 11 ? fmt::format(" cube layers {}-{} of {}", base_arr, last_arr, layers)
                    : is_array ? fmt::format(" {} array layers {}-{} of {}",
                                             type == 12 ? "1D" : "2D", base_arr, last_arr, layers)
                               : "";
                info += fmt::format("binding {} stage {} type image {}x{}x{}{} format {} tiling {} mips {}-{} of {} "
                                    "from {:#x}\n",
                                    b.binding, stage_label(st), w, h, d, layer_info,
                                    int(vf), tiling, base_lvl, last_lvl, tl.levels, base);
                continue;
            }
            if (b.type == "sampler") {
                const VkSamplerCreateInfo sci = RefSampler(b.sharp);
                RefSamp rs{b.binding, VK_NULL_HANDLE};
                VKCHECK(vkCreateSampler(device, &sci, nullptr, &rs.sampler));
                samplers.push_back(rs);
                layout_binds.push_back({b.binding, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                                        stage_flag(st), nullptr});
                info += fmt::format("binding {} stage {} type sampler filter {}/{} address {} {} {}\n", b.binding,
                                    stage_label(st), int(sci.magFilter), int(sci.minFilter), int(sci.addressModeU),
                                    int(sci.addressModeV), int(sci.addressModeW));
                continue;
            }
            std::vector<u8> data;
            if (b.type == "flatbuf") {
                if (!m.flat_data.empty()) {
                    data = m.flat_data;
                    if (data.size() < 64) data.resize(64);
                } else {
                    data.resize(std::max<size_t>(16, m.num_user_data * 4));
                    std::memcpy(data.data(), m.user_data.data(), m.num_user_data * 4);
                }
            } else if (b.type == "clip_planes") {
                data.resize(256); // shadPS4's user clip planes; none enabled (PA_CL_CLIP_CNTL 0), zeros
            } else if (b.type == "guest") {
                const u64 base = b.sharp[0] | (u64(b.sharp[1] & 0xfff) << 32); // V#: 44-bit base (word 1 bits 0-11)
                const u32 stride = (b.sharp[1] >> 16) & 0x3fff, records = b.sharp[2];
                const u64 bytes = stride ? u64(stride) * records : records;
                data.resize(std::max<u64>(16, bytes));
                bool found = false;
                for (const auto& g : mem) {
                    if (base >= g.addr && base + bytes <= g.addr + g.bytes.size()) {
                        std::memcpy(data.data(), g.bytes.data() + (base - g.addr), bytes);
                        found = true;
                    }
                }
                if (!found) Die(fmt::format("draw: no --mem covers the buffer at {:#x}+{}", base, bytes));
                info += fmt::format("guest {} {:#x} {}\n", b.binding, base, bytes);
            } else {
                Die("draw: binding type " + b.type + " not handled");
            }
            bufs.push_back(host_buffer(b.binding, data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
            layout_binds.push_back({b.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                    stage_flag(st), nullptr});
            info += fmt::format("binding {} stage {} type {} size {}\n", b.binding, stage_label(st), b.type,
                                data.size());
        }
    }

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = u32(layout_binds.size());
    dslci.pBindings = layout_binds.data();
    VkDescriptorSetLayout dsl;
    VKCHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));
    VkShaderStageFlags all_flags = 0;
    for (int st = 0; st < nstages; st++) all_flags |= stage_flag(st);
    VkPushConstantRange pcr{all_flags, 0, 128};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout;
    VKCHECK(vkCreatePipelineLayout(device, &plci, nullptr, &layout));
    const VkDescriptorPoolSize dps[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, std::max<u32>(1, u32(bufs.size()))},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, std::max<u32>(1, u32(images.size()))},
        {VK_DESCRIPTOR_TYPE_SAMPLER, std::max<u32>(1, u32(samplers.size()))}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = dps;
    VkDescriptorPool pool;
    VKCHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &pool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet set;
    VKCHECK(vkAllocateDescriptorSets(device, &dsai, &set));
    std::vector<VkDescriptorBufferInfo> dbis(bufs.size());
    std::vector<VkDescriptorImageInfo> diis(images.size() + samplers.size());
    std::vector<VkWriteDescriptorSet> writes;
    for (size_t i = 0; i < bufs.size(); i++) {
        dbis[i] = {bufs[i].buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = bufs[i].binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &dbis[i];
        writes.push_back(w);
    }
    for (size_t i = 0; i < images.size() + samplers.size(); i++) {
        const bool img = i < images.size();
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        if (img) {
            diis[i] = {VK_NULL_HANDLE, images[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            w.dstBinding = images[i].binding;
        } else {
            diis[i] = {samplers[i - images.size()].sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            w.dstBinding = samplers[i - images.size()].binding;
        }
        w.dstSet = set;
        w.descriptorCount = 1;
        w.descriptorType = img ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = &diis[i];
        writes.push_back(w);
    }
    vkUpdateDescriptorSets(device, u32(writes.size()), writes.data(), 0, nullptr);

    // The index buffer, copied out of guest memory as the PS4's draw reads it.
    HostBuf ibuf{~0u, VK_NULL_HANDLE, VK_NULL_HANDLE, 0};
    if (!index.empty()) {
        const u64 bytes = index[1] * index[2];
        const u8* src = GuestBytes(mem, index[0], bytes);
        if (!src) Die(fmt::format("draw: no --mem covers the index buffer at {:#x}+{}", index[0], bytes));
        ibuf = host_buffer(~0u, std::vector<u8>(src, src + bytes), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        u32 maxi = 0;
        for (u64 k = 0; k < index[1]; k++) {
            u32 v = 0;
            std::memcpy(&v, src + k * index[2], index[2]);
            maxi = std::max(maxi, v);
        }
        info += fmt::format("index {:#x} count {} bytes {} max_index {}\n", index[0], index[1], index[2], maxi);
    }

    // Depth (and stencil): an optimal image (RADV's layout, HTILE and all), cleared by the render pass and read
    // back linear afterwards, one buffer per aspect.
    const bool has_stencil = !stencil.empty();
    const u32 dbpe = depth.empty() ? 0 : depth[4] / 8;
    const VkFormat dformat = depth.empty()      ? VK_FORMAT_UNDEFINED
                             : depth[4] == 16 ? (has_stencil ? VK_FORMAT_D16_UNORM_S8_UINT : VK_FORMAT_D16_UNORM)
                                              : (has_stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT);
    const VkImageAspectFlags daspect =
        VK_IMAGE_ASPECT_DEPTH_BIT | (has_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VkImageAspectFlags(0));
    const VkImageLayout dlayout =
        has_stencil ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    VkImage dimage = VK_NULL_HANDLE;
    VkDeviceMemory dmem = VK_NULL_HANDLE;
    VkImageView dview = VK_NULL_HANDLE;
    HostBuf dread{~0u, VK_NULL_HANDLE, VK_NULL_HANDLE, 0}, sread{~0u, VK_NULL_HANDLE, VK_NULL_HANDLE, 0};
    if (!depth.empty()) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(pd, dformat, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            Die(fmt::format("draw: depth format {} not supported as an attachment", int(dformat)));
        }
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = dformat;
        ci.extent = {dw, dh, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VKCHECK(vkCreateImage(device, &ci, nullptr, &dimage));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device, dimage, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemType(pd, req.memoryTypeBits, 0);
        VKCHECK(vkAllocateMemory(device, &mai, nullptr, &dmem));
        VKCHECK(vkBindImageMemory(device, dimage, dmem, 0));
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = dimage;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = dformat;
        vci.subresourceRange = {daspect, 0, 1, 0, 1};
        VKCHECK(vkCreateImageView(device, &vci, nullptr, &dview));
        dread = host_buffer(~0u, std::vector<u8>(size_t(dw) * dh * dbpe), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (has_stencil) {
            sread = host_buffer(~0u, std::vector<u8>(size_t(dw) * dh), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
    }

    // The colour targets: linear images in host memory, every texel the target's starting bytes (the CPU fills
    // them; the native surfaces start with the same bytes).
    struct RefTarget {
        VkImage image;
        VkDeviceMemory memory;
        VkImageView view;
        VkSubresourceLayout layout;
        u8* pixels;
        u32 bpe;
    };
    std::vector<RefTarget> rts(targets.size());
    for (size_t t = 0; t < targets.size(); t++) {
        const Target& tg = targets[t];
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(pd, tg.format, &fp);
        const VkFormatFeatureFlags want =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | (tg.blend.empty() ? 0 : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT);
        if ((fp.linearTilingFeatures & want) != want) {
            Die(fmt::format("draw: format {} cannot be a linear{} colour attachment", int(tg.format),
                            tg.blend.empty() ? "" : " blended"));
        }
        RefTarget& rt = rts[t];
        rt.bpe = u32(tg.clear.size());
        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D;
        imci.format = tg.format;
        imci.extent = {tg.w, tg.h, 1};
        imci.mipLevels = 1;
        imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT;
        imci.tiling = VK_IMAGE_TILING_LINEAR;
        imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        imci.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
        VKCHECK(vkCreateImage(device, &imci, nullptr, &rt.image));
        VkMemoryRequirements ireq;
        vkGetImageMemoryRequirements(device, rt.image, &ireq);
        VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        imai.allocationSize = ireq.size;
        imai.memoryTypeIndex = FindMemType(pd, ireq.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VKCHECK(vkAllocateMemory(device, &imai, nullptr, &rt.memory));
        VKCHECK(vkBindImageMemory(device, rt.image, rt.memory, 0));
        VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
        vkGetImageSubresourceLayout(device, rt.image, &sub, &rt.layout);
        if (rt.layout.rowPitch < u64(tg.w) * rt.bpe) Die("draw: target row pitch below width * bytes per texel");
        VKCHECK(vkMapMemory(device, rt.memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&rt.pixels)));
        for (u32 y = 0; y < tg.h; y++) {
            for (u32 x = 0; x < tg.w; x++) {
                std::memcpy(rt.pixels + rt.layout.offset + y * rt.layout.rowPitch + x * rt.bpe, tg.clear.data(),
                            rt.bpe);
            }
        }
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = rt.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = tg.format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VKCHECK(vkCreateImageView(device, &ivci, nullptr, &rt.view));
    }
    // Vulkan attachment index = PS output location = PS4 MRT slot: slots without a target get no attachment
    // (VK_FORMAT_UNDEFINED, write mask 0).
    u32 natt = 0;
    for (const auto& tg : targets) natt = std::max(natt, tg.slot + 1);

    // Pipeline: no vertex input (the VS reads its buffer itself, as the PS4 code does).
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    VkShaderModule modules[4];
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = 64; // GCN code is written for 64 lanes
    VkPipelineShaderStageCreateInfo stages[4];
    for (int st = 0; st < nstages; st++) {
        smci.codeSize = spvs[st].size();
        smci.pCode = reinterpret_cast<const u32*>(spvs[st].data());
        VKCHECK(vkCreateShaderModule(device, &smci, nullptr, &modules[st]));
        stages[st] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &rss};
        stages[st].stage = stage_flag(st);
        stages[st].module = modules[st];
        stages[st].pName = "main";
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    // RADV has no public rect-list topology; its internal VK_PRIMITIVE_TOPOLOGY_META_RECT_LIST_MESA (11)
    // is translated to DI_PT_RECTLIST in radv_graphics_state.h and gives the reference the PS4's hardware
    // rectangle expansion (3 vertices per rectangle).
    ia.topology = topology == "strip" ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                  : topology == "rect" ? static_cast<VkPrimitiveTopology>(11)
                  : topology == "patch" ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
                                       : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, float(width), float(height), 0, 1};
    if (!viewport.empty()) vp = {viewport[0], viewport[1], viewport[2], viewport[3], viewport[4], viewport[5]};
    VkRect2D sc{{0, 0}, {width, height}};
    if (!scissor.empty()) sc = {{int32_t(scissor[0]), int32_t(scissor[1])}, {scissor[2], scissor[3]}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineViewportDepthClipControlCreateInfoEXT clipc{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
    clipc.negativeOneToOne = VK_TRUE;
    if (clip_gl) vps.pNext = &clipc;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = cull == "front" ? VK_CULL_MODE_FRONT_BIT : cull == "back" ? VK_CULL_MODE_BACK_BIT
                  : cull == "both" ? VK_CULL_MODE_FRONT_AND_BACK : VK_CULL_MODE_NONE;
    rs.frontFace = front == "cw" ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.depthClampEnable = depth_clamp ? VK_TRUE : VK_FALSE;
    rs.lineWidth = 1.0f;
    if (!bias.empty()) { // RADV: PA_SU_POLY_OFFSET_*_OFFSET = constant, *_SCALE = slope * 16, CLAMP = clamp
        rs.depthBiasEnable = VK_TRUE;
        rs.depthBiasConstantFactor = bias[0];
        rs.depthBiasClamp = bias[1];
        rs.depthBiasSlopeFactor = bias[2];
    }
    VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    if (!depth.empty()) {
        dss.depthTestEnable = depth[3] ? VK_TRUE : VK_FALSE;
        dss.depthWriteEnable = depth[2] ? VK_TRUE : VK_FALSE;
        dss.depthCompareOp = VkCompareOp(depth[1]);
    }
    if (has_stencil) {
        dss.stencilTestEnable = VK_TRUE;
        for (int f = 0; f < 2; f++) {
            const u32* v = &stencil[1 + 7 * f];
            VkStencilOpState& o = f ? dss.back : dss.front;
            o = {VkStencilOp(v[0]), VkStencilOp(v[1]), VkStencilOp(v[2]), VkCompareOp(v[3]), v[4], v[5], v[6]};
        }
    }
    if (!bounds.empty()) {
        dss.depthBoundsTestEnable = VK_TRUE;
        dss.minDepthBounds = bounds[0];
        dss.maxDepthBounds = bounds[1];
    }
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    std::vector<VkPipelineColorBlendAttachmentState> cbas(natt);
    std::vector<VkFormat> att_formats(natt, VK_FORMAT_UNDEFINED);
    for (const auto& tg : targets) {
        VkPipelineColorBlendAttachmentState& a = cbas[tg.slot];
        a.colorWriteMask = tg.mask;
        if (!tg.blend.empty()) {
            a.blendEnable = VK_TRUE;
            a.srcColorBlendFactor = VkBlendFactor(tg.blend[0]);
            a.dstColorBlendFactor = VkBlendFactor(tg.blend[1]);
            a.colorBlendOp = VkBlendOp(tg.blend[2]);
            a.srcAlphaBlendFactor = VkBlendFactor(tg.blend[3]);
            a.dstAlphaBlendFactor = VkBlendFactor(tg.blend[4]);
            a.alphaBlendOp = VkBlendOp(tg.blend[5]);
        }
        att_formats[tg.slot] = tg.format;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = natt;
    cb.pAttachments = cbas.data();
    for (size_t k = 0; k < blend_const.size(); k++) cb.blendConstants[k] = blend_const[k];
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    prci.colorAttachmentCount = natt;
    prci.pColorAttachmentFormats = att_formats.data();
    prci.depthAttachmentFormat = dformat;
    prci.stencilAttachmentFormat = has_stencil ? dformat : VK_FORMAT_UNDEFINED;
    VkPipelineTessellationStateCreateInfo tess_state{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    tess_state.patchControlPoints = patch_cp;
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &prci};
    gpci.stageCount = nstages;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pTessellationState = tess ? &tess_state : nullptr;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDepthStencilState = depth.empty() ? nullptr : &dss;
    gpci.layout = layout;
    VkPipeline pipeline;
    VKCHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline));

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf;
    VkCommandPool cpool;
    VKCHECK(vkCreateCommandPool(device, &cpci, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VKCHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(cmd, &cbbi));
    for (const auto& rt : rts) {
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        imb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        imb.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        imb.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
        imb.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        imb.srcQueueFamilyIndex = imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imb.image = rt.image;
        imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &imb);
    }
    for (const auto& im : images) {
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcAccessMask = 0;
        ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = im.image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, im.levels, 0, im.layers};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &ib);
        std::vector<VkBufferImageCopy> bics(im.levels);
        for (u32 lv = 0; lv < im.levels; lv++) { // tightly packed (layer after layer); for BCn rows of whole blocks
            bics[lv] = {};
            bics[lv].bufferOffset = im.level_off[lv];
            bics[lv].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lv, 0, im.layers};
            bics[lv].imageExtent = {std::max(im.w >> lv, 1u), std::max(im.h >> lv, 1u), std::max(im.d >> lv, 1u)};
        }
        vkCmdCopyBufferToImage(cmd, im.staging.buf, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, im.levels,
                               bics.data());
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &ib);
    }
    if (!depth.empty()) {
        // The whole image cleared (a render-pass clear covers only the render area, and the depth buffer can be
        // larger than the colour targets): every texel starts as the native surface's do.
        VkImageMemoryBarrier db{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        db.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        db.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        db.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        db.srcQueueFamilyIndex = db.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        db.image = dimage;
        db.subresourceRange = {daspect, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &db);
        VkClearDepthStencilValue cv{};
        std::memcpy(&cv.depth, &depth[0], 4);
        cv.stencil = has_stencil ? stencil[0] & 0xff : 0;
        const VkImageSubresourceRange range{daspect, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, dimage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &range);
        db.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        db.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        db.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        db.newLayout = dlayout;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &db);
    }
    VkRenderingAttachmentInfo dai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    dai.imageView = dview;
    dai.imageLayout = dlayout;
    dai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    dai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    if (!depth.empty()) std::memcpy(&dai.clearValue.depthStencil.depth, &depth[0], 4);
    if (has_stencil) dai.clearValue.depthStencil.stencil = stencil[0] & 0xff;
    std::vector<VkRenderingAttachmentInfo> rais(natt, {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO});
    for (size_t t = 0; t < targets.size(); t++) {
        VkRenderingAttachmentInfo& rai = rais[targets[t].slot];
        rai.imageView = rts[t].view;
        rai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        rai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        rai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {width, height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = natt;
    ri.pColorAttachments = rais.data();
    ri.pDepthAttachment = depth.empty() ? nullptr : &dai;
    ri.pStencilAttachment = has_stencil ? &dai : nullptr;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    if (index.empty()) {
        vkCmdDraw(cmd, verts, instances, 0, 0);
    } else {
        vkCmdBindIndexBuffer(cmd, ibuf.buf, 0, index[2] == 2 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, verts, instances, 0, 0, 0);
    }
    vkCmdEndRendering(cmd);
    if (!depth.empty()) {
        VkImageMemoryBarrier db{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        db.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        db.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        db.oldLayout = dlayout;
        db.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        db.srcQueueFamilyIndex = db.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        db.image = dimage;
        db.subresourceRange = {daspect, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &db);
        for (int a = 0; a < (has_stencil ? 2 : 1); a++) {
            VkBufferImageCopy bic{};
            bic.imageSubresource = {a ? VkImageAspectFlags(VK_IMAGE_ASPECT_STENCIL_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT), 0, 0, 1};
            bic.imageExtent = {dw, dh, 1};
            vkCmdCopyImageToBuffer(cmd, dimage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, a ? sread.buf : dread.buf, 1,
                                   &bic);
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
    }
    for (const auto& rt : rts) {
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        imb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        imb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        imb.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        imb.srcQueueFamilyIndex = imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imb.image = rt.image;
        imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &imb);
    }
    VKCHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    fmt::print(stderr, "PS4PROTO-DRAW-SUBMIT\n"); // marks the draw's IB in the dumpibs output
    VKCHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VKCHECK(vkQueueWaitIdle(queue));
    fmt::print(stderr, "PS4PROTO-DRAW-DONE\n");
    if (const char* dir = getenv("PS4_DIAG_DUMP_IMAGES")) {
        for (const auto& im : images) {
            void* p;
            VKCHECK(vkMapMemory(device, im.memory, 0, VK_WHOLE_SIZE, 0, &p));
            const std::string path = fmt::format("{}/img{}.raw", dir, im.binding);
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(p, 1, im.mem_size, f);
                std::fclose(f);
            }
            vkUnmapMemory(device, im.memory);
            fmt::print("image binding {}: RADV's memory ({} bytes) -> {}\n", im.binding, im.mem_size, path);
        }
    }

    if (!depth.empty()) {
        void* p;
        VKCHECK(vkMapMemory(device, dread.memory, 0, VK_WHOLE_SIZE, 0, &p));
        const u8* z = static_cast<const u8*>(p);
        const u32 zclear = dbpe == 4 ? depth[0] : 0; // D16: the clear is a float, the texels 16-bit
        float zmin = 1e30f, zmax = -1e30f;
        u32 written = 0, first = 0;
        std::memcpy(&first, z, dbpe);
        for (size_t k = 0; k < size_t(dw) * dh; k++) {
            u32 bits = 0;
            std::memcpy(&bits, z + k * dbpe, dbpe);
            const float v = dbpe == 4 ? std::bit_cast<float>(bits) : float(bits) / 65535.0f;
            if (dbpe == 4 ? bits != zclear : bits != first) {
                written++;
                zmin = std::min(zmin, v);
                zmax = std::max(zmax, v);
            }
        }
        WriteFile(out + ".ref.depth", p, size_t(dw) * dh * dbpe);
        vkUnmapMemory(device, dread.memory);
        info += fmt::format("depth {} {}x{} clear {:#010x} zfunc {} zwrite {} ztest {} written {} z {} .. {}\n",
                            dbpe == 4 ? "D32_SFLOAT" : "D16_UNORM", dw, dh, depth[0], depth[1], depth[2], depth[3], written,
                            zmin, zmax);
        if (!bounds.empty()) info += fmt::format("depth_bounds {} {}\n", bounds[0], bounds[1]);
    }
    if (has_stencil) {
        void* p;
        VKCHECK(vkMapMemory(device, sread.memory, 0, VK_WHOLE_SIZE, 0, &p));
        const u8* st = static_cast<const u8*>(p);
        u32 written = 0;
        for (size_t k = 0; k < size_t(dw) * dh; k++) written += st[k] != (stencil[0] & 0xff);
        WriteFile(out + ".ref.stencil", p, size_t(dw) * dh);
        vkUnmapMemory(device, sread.memory);
        info += fmt::format("stencil clear {:#x} front {} {} {} {} {:#x} {:#x} {:#x} back {} {} {} {} {:#x} {:#x} {:#x} "
                            "written {}\n",
                            stencil[0], stencil[1], stencil[2], stencil[3], stencil[4], stencil[5], stencil[6],
                            stencil[7], stencil[8], stencil[9], stencil[10], stencil[11], stencil[12], stencil[13],
                            stencil[14], written);
    }
    if (depth_clamp) info += "depth_clamp on (near/far clipping off)\n";
    if (clip_gl) info += "clip_space gl (negativeOneToOne)\n";
    info += fmt::format("cull {} front {} depth_bias {}\n", cull, front,
                        bias.empty() ? std::string("off") : fmt::format("{} {} {}", bias[0], bias[1], bias[2]));
    u32 covered0 = 0;
    for (size_t t = 0; t < targets.size(); t++) {
        const Target& tg = targets[t];
        const RefTarget& rt = rts[t];
        std::vector<u8> img(size_t(tg.w) * tg.h * rt.bpe);
        for (u32 y = 0; y < tg.h; y++) {
            std::memcpy(img.data() + size_t(y) * tg.w * rt.bpe, rt.pixels + rt.layout.offset + y * rt.layout.rowPitch,
                        size_t(tg.w) * rt.bpe);
        }
        u32 changed = 0;
        for (size_t i = 0; i < img.size(); i += rt.bpe) changed += std::memcmp(&img[i], tg.clear.data(), rt.bpe) != 0;
        WriteFile(out + fmt::format(".ref.c{}", tg.slot), img.data(), img.size());
        std::string hx;
        for (u8 b : tg.clear) hx += fmt::format("{:02x}", b);
        info += fmt::format("target {} format {} size {}x{} mask {:#x} bpe {} clear {} blend {} covered {}\n", tg.slot,
                            int(tg.format), tg.w, tg.h, tg.mask, rt.bpe, hx,
                            tg.blend.empty() ? std::string("off")
                                             : fmt::format("{} {} {} {} {} {}", tg.blend[0], tg.blend[1], tg.blend[2],
                                                           tg.blend[3], tg.blend[4], tg.blend[5]),
                            changed);
        if (tg.slot == 0) {
            covered0 = changed;
            WriteFile(out + ".ref", img.data(), img.size());
            if (tg.format == VK_FORMAT_R8G8B8A8_UNORM || tg.format == VK_FORMAT_R8G8B8A8_SRGB) {
                std::string ppm = fmt::format("P6\n{} {}\n255\n", tg.w, tg.h);
                for (size_t i = 0; i < img.size(); i += 4) ppm.append(reinterpret_cast<const char*>(&img[i]), 3);
                WriteFile(out + ".ref.ppm", ppm.data(), ppm.size());
            }
        }
    }
    if (!blend_const.empty()) {
        info += fmt::format("blend_const {} {} {} {}\n", blend_const[0], blend_const[1], blend_const[2], blend_const[3]);
    }
    info += fmt::format("size {} {}\nclear {:#010x}\nverts {}\ntopology {}\n"
                        "viewport {} {} {} {} {} {}\nscissor {} {} {} {}\ncovered {}\n",
                        width, height, clear, verts, topology, vp.x, vp.y, vp.width, vp.height, vp.minDepth,
                        vp.maxDepth, sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height, covered0);
    WriteFile(out + ".draw.txt", info.data(), info.size());
    if (!targets.empty() && targets[0].slot == 0) {
        fmt::print("{}{}.ref: {} of {} pixels drawn\n", info, out, covered0, width * height);
    } else {
        fmt::print("{}{}: {} colour targets\n", info, out, targets.size());
    }

    vkDestroyCommandPool(device, cpool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, modules[0], nullptr);
    vkDestroyShaderModule(device, modules[1], nullptr);
    for (auto& rt : rts) {
        vkUnmapMemory(device, rt.memory);
        vkDestroyImageView(device, rt.view, nullptr);
        vkDestroyImage(device, rt.image, nullptr);
        vkFreeMemory(device, rt.memory, nullptr);
    }
    for (auto& h : bufs) {
        vkDestroyBuffer(device, h.buf, nullptr);
        vkFreeMemory(device, h.memory, nullptr);
    }
    for (auto& im : images) {
        vkDestroyImageView(device, im.view, nullptr);
        vkDestroyImage(device, im.image, nullptr);
        vkFreeMemory(device, im.memory, nullptr);
        vkDestroyBuffer(device, im.staging.buf, nullptr);
        vkFreeMemory(device, im.staging.memory, nullptr);
    }
    for (auto& rsm : samplers) vkDestroySampler(device, rsm.sampler, nullptr);
    for (HostBuf* hb : {&ibuf, &dread, &sread}) {
        if (hb->buf) {
            vkDestroyBuffer(device, hb->buf, nullptr);
            vkFreeMemory(device, hb->memory, nullptr);
        }
    }
    if (dimage) {
        vkDestroyImageView(device, dview, nullptr);
        vkDestroyImage(device, dimage, nullptr);
        vkFreeMemory(device, dmem, nullptr);
    }
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "gcn2spv") == 0) {
        return Gcn2Spv(argc, argv);
    }
    if (argc >= 2 && std::strcmp(argv[1], "spv2isa") == 0) {
        return Spv2Isa(argc, argv);
    }
    if (argc >= 2 && (std::strcmp(argv[1], "draw") == 0 || std::strcmp(argv[1], "draw-tess") == 0)) {
        return Draw(argc, argv);
    }
    Die("usage: ps4_shc gcn2spv|spv2isa|draw|draw-tess ...");
}
