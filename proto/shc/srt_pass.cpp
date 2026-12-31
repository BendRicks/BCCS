// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
//
// shadPS4's FlattenExtendedUserdataPass (src/shader_recompiler/ir/passes/
// flatten_extended_userdata_pass.cpp at the pinned commit) for the PS4 native prototype. The analysis
// is the same code; only the back end changed. Where shadPS4 JIT-compiles an x86 walker with Xbyak, this
// emits the walk as a program for run/srt_vm.h, which ps4_shc runs at compile time and ps4_run before
// each dispatch. Changes: codegen (VisitPointer, ComputeOffset -> EmitValue), no signal handler, no dump.

#include <cstdlib>
#include <map>
#include <queue>
#include <unordered_map>
#include <boost/container/flat_map.hpp>
#include "common/logging/log.h"
#include "ps4proto_srt.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/passes/srt.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/reg.h"
#include "shader_recompiler/ir/srt_gvn_table.h"
#include "shader_recompiler/ir/value.h"
#include "srt_vm.h"

namespace Ps4Proto {
thread_local std::vector<u32> g_srt_program;
std::vector<GuestRange> g_guest_ranges;
thread_local u32 g_srt_failed_reads = 0;
thread_local std::string g_srt_error;
GuestReader g_read_guest = nullptr;
void* g_read_guest_user = nullptr;

static bool ReadGuest(void*, uint64_t addr, uint32_t bytes, void* out) {
    if (g_read_guest) {
        return g_read_guest(g_read_guest_user, addr, bytes, out);
    }
    for (const GuestRange& r : g_guest_ranges) {
        if (addr >= r.base && addr + bytes <= r.base + r.size) {
            std::memcpy(out, reinterpret_cast<const void*>(addr), bytes);
            return true;
        }
    }
    return false;
}

static void PS4_SYSV_ABI Walker(const u32* user_data, u32* flat_dst) {
    // RefreshFlatBuf sized the buffer to flattened_bufsize_dw before calling; the pass recorded it.
    const SrtResult r = SrtRun(g_srt_program.data(), u32(g_srt_program.size()), user_data, flat_dst,
                               g_srt_flat_dw, ReadGuest, nullptr);
    g_srt_failed_reads += r.failed_reads;
    if (r.error) {
        g_srt_error = r.error;
    }
}
thread_local u32 g_srt_flat_dw = NUM_USER_DATA_REGS_PROTO;
} // namespace Ps4Proto

namespace {

using namespace Shader;

struct PassInfo {
    struct PointerListCompare {
        bool operator()(const IR::Value& a, const IR::Value& b) const {
            if (a.IsImmediate() && b.IsImmediate()) {
                return a.U32() < b.U32();
            } else if (!a.IsImmediate() && !b.IsImmediate()) {
                auto a_inst = a.Inst();
                auto b_inst = b.Inst();
                auto a_block = a_inst->GetParent();
                auto b_block = b_inst->GetParent();
                if (a_block != b_block) {
                    return a_block < b_block;
                }
                auto it = a_block->Instructions().iterator_to(*a_inst);
                auto end = a_block->Instructions().end();
                for (; it != end; ++it) {
                    if (&*it == b_inst) {
                        return true;
                    }
                }
                return false;
            } else {
                return a.IsImmediate();
            }
        }
    };

    using PtrUserList =
        boost::container::flat_map<IR::Value, Shader::IR::Inst*, PointerListCompare>;

    Optimization::SrtGvnTable gvn_table;
    std::unordered_map<IR::Inst*, PtrUserList> pointer_uses;
    boost::container::small_flat_map<IR::ScalarReg, IR::Inst*, 1> srt_roots;
    std::unordered_map<u32, IR::Inst*> vn_to_inst;
    u16 dst_off_dw;

    PtrUserList* GetUsesAsPointer(IR::Inst* inst) {
        auto it = pointer_uses.find(inst);
        if (it != pointer_uses.end()) {
            return &it->second;
        }
        return nullptr;
    }

    IR::Inst* DeduplicateInstruction(IR::Inst* inst) {
        auto it = vn_to_inst.try_emplace(gvn_table.GetValueNumber(inst), inst);
        return it.first->second;
    }
};
} // namespace

namespace Shader::Optimization {

namespace {

static inline u16 GetFlatbufOffset(const IR::Inst* inst) {
    if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
        auto inst_info = inst->Flags<IR::BufferInstInfo>();
        return inst_info.flatbuf_off_dw;
    }
    if (inst->GetOpcode() == IR::Opcode::ReadConst) {
        return inst->Flags<u16>();
    }
    UNREACHABLE_MSG("Instruction not supported");
}

static inline void SetFlatbufOffset(IR::Inst* inst, u16 offset) {
    if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
        auto inst_info = inst->Flags<IR::BufferInstInfo>();
        inst_info.flatbuf_off_dw.Assign(offset);
        inst->SetFlags(inst_info);
        return;
    }
    if (inst->GetOpcode() == IR::Opcode::ReadConst) {
        inst->SetFlags(offset);
        return;
    }
    UNREACHABLE_MSG("Instruction not supported");
}

static bool IsAllowedOffsetInstruction(const IR::Inst* inst) {
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
    case IR::Opcode::ReadConst:
    case IR::Opcode::ReadConstBuffer:
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::IMul32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::UMin32:
    case IR::Opcode::UMax32:
    case IR::Opcode::BitFieldUExtract:
        return true;
    default:
        return false;
    }
}

// ComputeOffset of the x86 walker: pushes the value of off_dw on the program's value stack.
static bool EmitValue(std::vector<u32>& p, PassInfo& pass_info, const IR::Value& v) {
    if (v.IsImmediate()) {
        p.insert(p.end(), {SRT_V_IMM, v.U32()});
        return true;
    }
    IR::Inst* inst = v.Inst();
    const auto binary = [&](u32 op) {
        if (!EmitValue(p, pass_info, inst->Arg(0)) || !EmitValue(p, pass_info, inst->Arg(1))) {
            return false;
        }
        p.push_back(op);
        return true;
    };
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
        p.insert(p.end(), {SRT_V_FLAT, static_cast<u32>(inst->Arg(0).ScalarReg())});
        return true;
    case IR::Opcode::ReadConst:
    case IR::Opcode::ReadConstBuffer:
        if (u16 offset = GetFlatbufOffset(pass_info.DeduplicateInstruction(inst)); offset != 0) {
            p.insert(p.end(), {SRT_V_FLAT, offset});
            return true;
        }
        return false;
    case IR::Opcode::IAdd32: return binary(SRT_V_ADD);
    case IR::Opcode::ISub32: return binary(SRT_V_SUB);
    case IR::Opcode::IMul32: return binary(SRT_V_MUL);
    case IR::Opcode::ShiftLeftLogical32: return binary(SRT_V_SHL);
    case IR::Opcode::ShiftRightLogical32: return binary(SRT_V_SHR);
    case IR::Opcode::BitwiseAnd32: return binary(SRT_V_AND);
    case IR::Opcode::BitwiseOr32: return binary(SRT_V_OR);
    case IR::Opcode::BitwiseXor32: return binary(SRT_V_XOR);
    case IR::Opcode::UMin32: return binary(SRT_V_UMIN);
    case IR::Opcode::UMax32: return binary(SRT_V_UMAX);
    case IR::Opcode::BitwiseNot32:
        if (!EmitValue(p, pass_info, inst->Arg(0))) {
            return false;
        }
        p.push_back(SRT_V_NOT);
        return true;
    case IR::Opcode::BitFieldUExtract:
        for (u32 i = 0; i < 3; i++) {
            if (!EmitValue(p, pass_info, inst->Arg(i))) {
                return false;
            }
        }
        p.push_back(SRT_V_BFE);
        return true;
    default:
        LOG_ERROR(Render_Recompiler, "Unexpected instruction for offset computation, {}",
                  magic_enum::enum_name(inst->GetOpcode()));
        return false;
    }
}

// The x86 walker's PushPtr / copy with an immediate or computed dword offset. On failure the
// partial instruction is dropped, as the x86 code generator skips it.
static bool EmitWithOffset(std::vector<u32>& p, PassInfo& pass_info, const IR::Value& off_dw,
                           u32 op_imm, u32 op_x, std::initializer_list<u32> leading) {
    const size_t mark = p.size();
    if (off_dw.IsImmediate()) {
        p.push_back(op_imm);
        p.insert(p.end(), leading);
        p.push_back(off_dw.U32());
        return true;
    }
    if (!EmitValue(p, pass_info, off_dw)) {
        p.resize(mark);
        return false;
    }
    p.push_back(op_x);
    p.insert(p.end(), leading);
    return true;
}

static void VisitPointer(const IR::Value& off_dw, IR::Inst* subtree, PassInfo& pass_info,
                         std::vector<u32>& p) {
    if (subtree->GetOpcode() == IR::Opcode::ReadConst && subtree->Flags<u16>() == 0 ||
        subtree->GetOpcode() == IR::Opcode::ReadConstBuffer &&
            subtree->Flags<IR::BufferInstInfo>().flatbuf_off_dw == 0) {
        return;
    }

    if (!EmitWithOffset(p, pass_info, off_dw, SRT_PUSH_PTR, SRT_PUSH_PTR_X, {})) {
        LOG_ERROR(Render_Recompiler, "Failed to compute offset for SRT walker");
        return;
    }
    PassInfo::PtrUserList* use_list = pass_info.GetUsesAsPointer(subtree);
    ASSERT(use_list);

    for (auto [src_off_dw, use] : *use_list) {
        if (!EmitWithOffset(p, pass_info, src_off_dw, SRT_COPY, SRT_COPY_X, {pass_info.dst_off_dw})) {
            LOG_ERROR(Render_Recompiler, "Failed to compute offset for SRT walker");
            continue;
        }
        SetFlatbufOffset(use, pass_info.dst_off_dw);
        pass_info.dst_off_dw++;
    }

    for (const auto [src_off_dw, use] : *use_list) {
        if (pass_info.GetUsesAsPointer(use)) {
            VisitPointer(src_off_dw, use, pass_info, p);
        }
    }

    p.push_back(SRT_POP_PTR);
}

static void GenerateSrtProgram(Info& info, PassInfo& pass_info) {
    auto& p = Ps4Proto::g_srt_program;
    p.clear();
    Ps4Proto::g_srt_flat_dw = NUM_USER_DATA_REGS;
    if (pass_info.srt_roots.empty()) {
        return;
    }
    pass_info.dst_off_dw = NUM_USER_DATA_REGS;
    ASSERT(pass_info.dst_off_dw == info.srt_info.flattened_bufsize_dw);

    for (const auto& [sgpr_base, root] : pass_info.srt_roots) {
        VisitPointer(IR::Value(static_cast<u32>(sgpr_base)), root, pass_info, p);
    }

    info.srt_info.flattened_bufsize_dw = pass_info.dst_off_dw;
    Ps4Proto::g_srt_flat_dw = pass_info.dst_off_dw;
    info.srt_info.walker_func = &Ps4Proto::Walker;
    info.srt_info.walker_func_size = p.size() * sizeof(u32);
}

static bool IsReadConstSource(const IR::Value base) {
    auto* inst = base.TryInst();
    if (!inst) {
        return false;
    }
    return inst->GetOpcode() == IR::Opcode::GetUserData ||
           inst->GetOpcode() == IR::Opcode::ReadConst ||
           inst->GetOpcode() == IR::Opcode::ReadConstBuffer;
}

void SimplifyReadConstAddressAdd(IR::Inst& inst) {
    if (inst.GetOpcode() != IR::Opcode::ReadConst) {
        return;
    }
    IR::Inst* addr = inst.Arg(0).Inst();
    IR::Inst* hi = addr->Arg(1).TryInst();
    IR::Inst* lo = addr->Arg(0).TryInst();
    if (!hi || !lo) {
        return;
    }

    if (lo->GetOpcode() != IR::Opcode::IAdd32 || hi->GetOpcode() != IR::Opcode::IAdd32) {
        return;
    }

    IR::Value add_offset;
    IR::Value base;
    if (base = lo->Arg(0); IsReadConstSource(base)) {
        add_offset = lo->Arg(1);
    } else if (base = lo->Arg(1); IsReadConstSource(base)) {
        add_offset = lo->Arg(0);
    } else {
        return;
    }

    IR::Inst* sel = hi->Arg(1).TryInst();
    if (!sel || sel->GetOpcode() != IR::Opcode::SelectU32) {
        return;
    }

    IR::Value sel_true = sel->Arg(1);
    IR::Value sel_false = sel->Arg(2);
    if (!sel_true.IsImmediate() || !sel_false.IsImmediate() || sel_true.U32() != 1 ||
        sel_false.U32() != 0) {
        return;
    }

    addr->SetArg(0, base);
    addr->SetArg(1, hi->Arg(0));
    for (auto [user, operand] : addr->Uses()) {
        ASSERT(user->GetOpcode() == IR::Opcode::ReadConst && operand == 0);
        IR::IREmitter ir{*user->GetParent(), IR::Block::InstructionList::s_iterator_to(*user)};
        IR::U32 offset = IR::U32{user->Arg(1)};
        IR::U32 dw_add_offset =
            add_offset.IsImmediate()
                ? ir.Imm32(add_offset.U32() >> 2u)
                : IR::U32{ir.ShiftRightLogical(IR::U32{add_offset}, ir.Imm32(2u))};
        if (offset.IsImmediate() && dw_add_offset.IsImmediate()) {
            user->SetArg(1, ir.Imm32(offset.U32() + dw_add_offset.U32()));
        } else {
            user->SetArg(1, ir.IAdd(offset, dw_add_offset));
        }
    }
}

} // Anonymous namespace

void FlattenExtendedUserdataPass(IR::Program& program) {
    if (const char* f = std::getenv("BCPS_IR_DUMP")) { // the program as it comes here, for reading
        size_t index = 0;
        std::map<const IR::Inst*, size_t> inst_index;
        std::map<const IR::Block*, size_t> block_index;
        for (const IR::Block* b : program.blocks) block_index.emplace(b, index++);
        if (FILE* o = std::fopen(f, "w")) {
            for (const auto& b : program.blocks) std::fprintf(o, "%s\n", IR::DumpBlock(*b, block_index, inst_index, index).c_str());
            std::fclose(o);
        }
    }
    auto& post_order = program.post_order_blocks;
    PassInfo pass_info;

    boost::container::small_vector<IR::Inst*, 32> all_readconsts, visited;
    std::queue<IR::Inst*> queue;

    for (auto it = post_order.rbegin(); it != post_order.rend(); it++) {
        IR::Block* block{*it};
        for (IR::Inst& inst : *block) {
            if (inst.GetOpcode() != IR::Opcode::ReadConst &&
                inst.GetOpcode() != IR::Opcode::ReadConstBuffer) {
                continue;
            }

            if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer) {
                auto inst_info = inst.Flags<IR::BufferInstInfo>();
                if (!inst_info.sharp_source) {
                    continue;
                }
            }

            SimplifyReadConstAddressAdd(inst);

            all_readconsts.push_back(&inst);

            auto offset = inst.Arg(1);
            if (offset.IsImmediate()) {
                continue;
            }

            queue.push(offset.Inst());
            while (!queue.empty()) {
                IR::Inst* inst{queue.front()};
                queue.pop();

                if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
                    auto buffer_inst_info = inst->Flags<IR::BufferInstInfo>();
                    if (!buffer_inst_info.sharp_source.Value()) {
                        all_readconsts.push_back(inst);
                        auto offset = inst->Arg(1);
                        if (!offset.IsImmediate()) {
                            auto arg_inst = offset.Inst();
                            if (std::ranges::find(visited, arg_inst) == visited.end()) {
                                visited.push_back(arg_inst);
                                queue.push(arg_inst);
                            }
                        }
                    }
                    continue;
                }
                if (inst->GetOpcode() == IR::Opcode::GetUserData ||
                    inst->GetOpcode() == IR::Opcode::ReadConst ||
                    !IsAllowedOffsetInstruction(inst)) {
                    continue;
                }
                for (size_t arg = inst->NumArgs(); arg--;) {
                    const IR::Value arg_value = inst->Arg(arg);
                    if (arg_value.IsImmediate()) {
                        continue;
                    }
                    IR::Inst* arg_inst = arg_value.Inst();
                    if (std::ranges::find(visited, arg_inst) == visited.end()) {
                        visited.push_back(arg_inst);
                        queue.push(arg_inst);
                    }
                }
            }
        }
    }

    for (auto inst : all_readconsts) {
        if (pass_info.DeduplicateInstruction(inst) != inst) {
            continue;
        }

        IR::Inst* base = inst->Arg(0).Inst();
        if (auto* inst = base->Arg(0).TryInst();
            inst && inst->GetOpcode() == IR::Opcode::ReadFirstLane) {
            continue;
        }
        ASSERT_MSG(IsReadConstSource(base->Arg(0)), "ReadConst base low not from constant memory");
        ASSERT_MSG(IsReadConstSource(base->Arg(1)), "ReadConst base high not from constant memory");

        IR::Inst* ptr_lo = base->Arg(0).Inst();
        ptr_lo = pass_info.DeduplicateInstruction(ptr_lo);

        auto ptr_uses_kv = pass_info.pointer_uses.try_emplace(ptr_lo, PassInfo::PtrUserList{});
        PassInfo::PtrUserList& user_list = ptr_uses_kv.first->second;

        user_list[inst->Arg(1)] = inst;

        if (ptr_lo->GetOpcode() == IR::Opcode::GetUserData) {
            IR::ScalarReg ud_reg = ptr_lo->Arg(0).ScalarReg();
            pass_info.srt_roots[ud_reg] = ptr_lo;
        }
    }

    GenerateSrtProgram(program.info, pass_info);

    for (IR::Inst* readconst : all_readconsts) {
        ASSERT(pass_info.vn_to_inst.contains(pass_info.gvn_table.GetValueNumber(readconst)));
        IR::Inst* original = pass_info.DeduplicateInstruction(readconst);
        SetFlatbufOffset(readconst, GetFlatbufOffset(original));
    }

    program.info.RefreshFlatBuf();
}

} // namespace Shader::Optimization
