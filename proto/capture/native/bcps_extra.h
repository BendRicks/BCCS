// SPDX-License-Identifier: GPL-2.0-only
// Console shader instructions the recompiler does not know. LogMissingOpcode asks here first: one unknown instruction used
// to cost the title the whole shader. Meaning of each by the public "Sea Islands Series Instruction Set Architecture".
// Included once by translate.cpp (scalar, vector), data_share.cpp (DS) and vector_memory.cpp (buffers, images), the part by
// BCPS_EXTRA_PART. Test: proto/shadow/isa_test.sh.

#if BCPS_EXTRA_PART == 1

namespace Shader::Gcn {

namespace {

struct Wide { // a 64-bit value as two halves
    IR::U32 lo, hi;
};

Wide Halves(IR::IREmitter& ir, const IR::U64& v) {
    const IR::Value u = ir.UnpackUint2x32(v);
    return {IR::U32{ir.CompositeExtract(u, 0)}, IR::U32{ir.CompositeExtract(u, 1)}};
}

IR::U64 Join(IR::IREmitter& ir, const IR::U32& lo, const IR::U32& hi) {
    return ir.PackUint2x32(ir.CompositeConstruct(lo, hi));
}

IR::U32 Field(IR::IREmitter& ir, const IR::U32& v, u32 offset, u32 bits, bool is_signed = false) {
    return ir.BitFieldExtract(v, ir.Imm32(offset), ir.Imm32(bits), is_signed);
}

// The ten classes of V_CMP_CLASS, on the bits. a: the value without its sign, inf: infinity's pattern, tiny: the smallest normal's.
IR::U1 InClass(IR::IREmitter& ir, const IR::U32& bits, const IR::U32& a, u32 inf, u32 tiny, u32 quiet, const IR::U32& mask) {
    const IR::U1 negative{ir.ILessThan(bits, ir.Imm32(0), true)};
    IR::U1 result{ir.Imm1(false)};
    const auto add = [&](u32 neg_bit, u32 pos_bit, const auto& test) {
        if (mask.IsImmediate()) {
            const bool n = mask.U32() >> neg_bit & 1, p = mask.U32() >> pos_bit & 1;
            if (n || p) {
                const IR::U1 t{test()};
                result = ir.LogicalOr(result, n && p ? t : ir.LogicalAnd(t, n ? negative : ir.LogicalNot(negative)));
            }
            return;
        }
        const IR::U32 bit{ir.Select(negative, ir.Imm32(1u << neg_bit), ir.Imm32(1u << pos_bit))};
        result = ir.LogicalOr(result, ir.LogicalAnd(IR::U1{test()}, ir.INotEqual(ir.BitwiseAnd(mask, bit), ir.Imm32(0))));
    };
    add(2, 9, [&] { return ir.IEqual(a, ir.Imm32(inf)); });
    add(3, 8, [&] { return ir.ILessThan(ir.ISub(a, ir.Imm32(tiny)), ir.Imm32(inf - tiny), false); });
    add(4, 7, [&] { return ir.ILessThan(ir.ISub(a, ir.Imm32(1)), ir.Imm32(tiny - 1), false); });
    add(5, 6, [&] { return ir.IEqual(a, ir.Imm32(0)); });
    const auto nan = [&] { return IR::U1{ir.ILessThan(ir.Imm32(inf), a, false)}; };
    if (mask.IsImmediate() && (mask.U32() & 3) == 3) {
        return ir.LogicalOr(result, nan());
    }
    if (!mask.IsImmediate() || (mask.U32() & 3)) {
        const IR::U32 bit{ir.Select(ir.INotEqual(ir.BitwiseAnd(a, ir.Imm32(quiet)), ir.Imm32(0)), ir.Imm32(2), ir.Imm32(1))};
        result = ir.LogicalOr(result, ir.LogicalAnd(nan(), ir.INotEqual(ir.BitwiseAnd(mask, bit), ir.Imm32(0))));
    }
    return result;
}

} // namespace

IR::U1 Translator::BcpsClass(const GcnInst& inst, bool wide) {
    const IR::U32 mask{GetSrc(inst.src[1])};
    if (wide) {
        const Wide v = Halves(ir, GetSrc64(inst.src[0]));
        // Any bit of the low half counts as one more bit of the mantissa.
        const IR::U32 low{ir.Select(ir.INotEqual(v.lo, ir.Imm32(0)), ir.Imm32(1), ir.Imm32(0))};
        const IR::U32 a{ir.BitwiseOr(ir.BitwiseAnd(v.hi, ir.Imm32(0x7fffffffu)), low)};
        return InClass(ir, v.hi, a, 0x7ff00000, 0x00100000, 0x00080000, mask);
    }
    const IR::F32 value{GetSrc<IR::F32>(inst.src[0])};
    if (mask.IsImmediate() && (mask.U32() & 0x3ff) == 3) {
        return ir.FPIsNan(value);
    }
    if (mask.IsImmediate() && (mask.U32() & 0x3ff) == 0x204) {
        return ir.FPIsInf(value);
    }
    const IR::U32 bits{ir.BitCast<IR::U32>(value)};
    return InClass(ir, bits, ir.BitwiseAnd(bits, ir.Imm32(0x7fffffffu)), 0x7f800000, 0x00800000, 0x00400000, mask);
}

void Translator::BcpsCompared(const GcnInst& inst, const IR::U1& result, bool set_exec) {
    if (!set_exec) {
        SetDst64(inst.dst[1], ir.Ballot(result));
        return;
    }
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    ir.SetExec(masked);
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

// All of VOPC by its number: bits 7:4 type and "writes EXEC", bits 3:0 the test.
bool Translator::BcpsCompare(const GcnInst& inst) {
    const u32 op = u32(inst.opcode) - u32(OpcodeMap::OP_MAP_VOPC);
    if (op > 255) {
        return false;
    }
    const u32 test = op & 15, group = op >> 5;
    const bool set_exec = op >> 4 & 1;
    if (op < 128) { // F32, F64, and the same with exceptions
        const bool wide = group & 1;
        const IR::F32F64 a = wide ? IR::F32F64{GetSrc64<IR::F64>(inst.src[0])} : IR::F32F64{GetSrc<IR::F32>(inst.src[0])};
        const IR::F32F64 b = wide ? IR::F32F64{GetSrc64<IR::F64>(inst.src[1])} : IR::F32F64{GetSrc<IR::F32>(inst.src[1])};
        const auto nan = [&] { return IR::U1{ir.LogicalOr(ir.FPIsNan(a), ir.FPIsNan(b))}; };
        const IR::U1 result = [&]() -> IR::U1 {
            switch (test) {
            case 0:
                return ir.Imm1(false);
            case 1:
                return ir.FPLessThan(a, b, true);
            case 2:
                return ir.FPEqual(a, b, true);
            case 3:
                return ir.FPLessThanEqual(a, b, true);
            case 4:
                return ir.FPGreaterThan(a, b, true);
            case 5:
                return ir.FPNotEqual(a, b, true);
            case 6:
                return ir.FPGreaterThanEqual(a, b, true);
            case 7:
                return ir.LogicalNot(nan());
            case 8:
                return nan();
            case 9:
                return ir.FPLessThan(a, b, false);
            case 10:
                return ir.FPEqual(a, b, false);
            case 11:
                return ir.FPLessThanEqual(a, b, false);
            case 12:
                return ir.FPGreaterThan(a, b, false);
            case 13:
                return ir.FPNotEqual(a, b, false);
            case 14:
                return ir.FPGreaterThanEqual(a, b, false);
            default:
                return ir.Imm1(true);
            }
        }();
        BcpsCompared(inst, result, set_exec);
        return true;
    }
    const bool wide = group & 1, is_signed = group < 6;
    if (test == 8 && is_signed) {
        BcpsCompared(inst, BcpsClass(inst, wide), set_exec);
        return true;
    }
    if (test > 7) {
        return false; // 16 bits: the later console only
    }
    const IR::U32U64 a = wide ? IR::U32U64{GetSrc64(inst.src[0])} : IR::U32U64{GetSrc(inst.src[0])};
    const IR::U32U64 b = wide ? IR::U32U64{GetSrc64(inst.src[1])} : IR::U32U64{GetSrc(inst.src[1])};
    const IR::U1 result = [&]() -> IR::U1 {
        switch (test) {
        case 0:
            return ir.Imm1(false);
        case 1:
            return ir.ILessThan(a, b, is_signed);
        case 2:
            return ir.IEqual(a, b);
        case 3:
            return ir.LogicalNot(ir.ILessThan(b, a, is_signed));
        case 4:
            return ir.ILessThan(b, a, is_signed);
        case 5:
            return ir.INotEqual(a, b);
        case 6:
            return ir.LogicalNot(ir.ILessThan(a, b, is_signed));
        default:
            return ir.Imm1(true);
        }
    }();
    BcpsCompared(inst, result, set_exec);
    return true;
}

bool Translator::BcpsScalar(const GcnInst& inst) {
    const auto scc32 = [&](const IR::U32& v) {
        SetDst(inst.dst[0], v);
        ir.SetScc(ir.INotEqual(v, ir.Imm32(0)));
    };
    const auto scc64 = [&](const IR::U64& v) {
        SetDst64(inst.dst[0], v);
        ir.SetScc(ir.INotEqual(v, ir.Imm64(u64{0})));
    };
    const auto s32a = [&] { return GetSrc(inst.src[0]); };
    const auto s32b = [&] { return GetSrc(inst.src[1]); };
    // One bit per quad, set when any of its four is: in the lowest bit of each group of four.
    const auto quads = [&](const IR::U32& v) {
        const IR::U32 x{ir.BitwiseOr(v, ir.ShiftRightLogical(v, ir.Imm32(1)))};
        return IR::U32{ir.BitwiseAnd(ir.BitwiseOr(x, ir.ShiftRightLogical(x, ir.Imm32(2))), ir.Imm32(0x11111111))};
    };
    const auto squeeze = [&](IR::U32 v) { // bits 0, 4, 8 .. 28 to 0 .. 7
        v = ir.BitwiseAnd(ir.BitwiseOr(v, ir.ShiftRightLogical(v, ir.Imm32(3))), ir.Imm32(0x03030303));
        v = ir.BitwiseAnd(ir.BitwiseOr(v, ir.ShiftRightLogical(v, ir.Imm32(6))), ir.Imm32(0x000f000f));
        return IR::U32{ir.BitwiseAnd(ir.BitwiseOr(v, ir.ShiftRightLogical(v, ir.Imm32(12))), ir.Imm32(0xff))};
    };
    const auto save_exec = [&](const auto& fn) {
        const IR::U64 exec{ir.Ballot(ir.GetExec())};
        const IR::U64 src{GetSrc64(inst.src[0])};
        SetDst64(inst.dst[0], exec);
        const IR::U1 result{ir.InverseBallot(IR::U64{fn(src, exec)})};
        ir.SetExec(result);
        ir.SetScc(result);
    };
    switch (inst.opcode) {
    case Opcode::S_CMOV_B32:
        SetDst(inst.dst[0], IR::U32{ir.Select(ir.GetScc(), s32a(), GetSrc(inst.dst[0]))});
        return true;
    case Opcode::S_CMOV_B64:
        SetDst64(inst.dst[0], IR::U64{ir.Select(ir.GetScc(), GetSrc64(inst.src[0]), GetSrc64(inst.dst[0]))});
        return true;
    // A scalar register by a computed number (M0 counts single registers, also for the pairs): picked by the bits of the number.
    case Opcode::S_MOVRELS_B32:
    case Opcode::S_MOVRELS_B64: {
        const u32 first = u32(inst.src[0].code), step = inst.opcode == Opcode::S_MOVRELS_B64 ? 2 : 1;
        IR::U32 out[2];
        const IR::U32 m0 = ir.GetM0();
        for (u32 half = 0; half < step; ++half) {
            std::vector<IR::U32> pick;
            for (u32 r = first + half; r < IR::NumScalarRegs; r += step) {
                pick.push_back(ir.GetScalarReg(IR::ScalarReg(r)));
            }
            for (u32 bit = step; pick.size() > 1; bit <<= 1) {
                const IR::U1 odd = ir.INotEqual(ir.BitwiseAnd(m0, ir.Imm32(bit)), ir.Imm32(0));
                size_t n = 0;
                for (size_t i = 0; i < pick.size(); i += 2) {
                    pick[n++] = i + 1 < pick.size() ? IR::U32{ir.Select(odd, pick[i + 1], pick[i])} : pick[i];
                }
                pick.resize(n);
            }
            out[half] = pick.at(0);
        }
        for (u32 half = 0; half < step; ++half) { // both halves are read before one is written
            ir.SetScalarReg(IR::ScalarReg(u32(inst.dst[0].code) + half), out[half]);
        }
        return true;
    }
    case Opcode::S_MOVRELD_B32:
    case Opcode::S_MOVRELD_B64: {
        const u32 first = u32(inst.dst[0].code), step = inst.opcode == Opcode::S_MOVRELD_B64 ? 2 : 1;
        IR::U32 out[2];
        const IR::U32 m0 = ir.GetM0();
        if (step == 2) {
            const Wide v = Halves(ir, GetSrc64(inst.src[0]));
            out[0] = v.lo, out[1] = v.hi;
        } else {
            out[0] = GetSrc(inst.src[0]);
        }
        for (u32 r = first; r + step <= IR::NumScalarRegs; r += step) {
            const IR::U1 here = ir.IEqual(m0, ir.Imm32(r - first));
            for (u32 half = 0; half < step; ++half) {
                const IR::ScalarReg reg = IR::ScalarReg(r + half);
                ir.SetScalarReg(reg, IR::U32{ir.Select(here, out[half], ir.GetScalarReg(reg))});
            }
        }
        return true;
    }
    case Opcode::S_NOR_B32:
        scc32(ir.BitwiseNot(ir.BitwiseOr(s32a(), s32b())));
        return true;
    case Opcode::S_XNOR_B32:
        scc32(ir.BitwiseNot(ir.BitwiseXor(s32a(), s32b())));
        return true;
    case Opcode::S_ORN2_B32:
        scc32(ir.BitwiseOr(s32a(), ir.BitwiseNot(s32b())));
        return true;
    case Opcode::S_SEXT_I32_I8:
        SetDst(inst.dst[0], Field(ir, s32a(), 0, 8, true));
        return true;
    case Opcode::S_SEXT_I32_I16:
        SetDst(inst.dst[0], Field(ir, s32a(), 0, 16, true));
        return true;
    case Opcode::S_BFE_U64:
    case Opcode::S_BFE_I64: {
        const bool is_signed = inst.opcode == Opcode::S_BFE_I64;
        const IR::U64 v{GetSrc64(inst.src[0])};
        const IR::U32 offset{Field(ir, s32b(), 0, 6)}, width{Field(ir, s32b(), 16, 7)};
        const IR::U64 moved{is_signed ? ir.ShiftRightArithmetic(v, offset) : ir.ShiftRightLogical(v, offset)};
        const IR::U32 rest{ir.BitwiseAnd(ir.ISub(ir.Imm32(64), width), ir.Imm32(63))};
        const IR::U64 up{ir.ShiftLeftLogical(moved, rest)};
        const IR::U64 cut{is_signed ? ir.ShiftRightArithmetic(up, rest) : ir.ShiftRightLogical(up, rest)};
        const IR::U64 all{ir.Select(ir.ILessThan(width, ir.Imm32(64), false), cut, moved)};
        scc64(IR::U64{ir.Select(ir.IEqual(width, ir.Imm32(0)), ir.Imm64(u64{0}), all)});
        return true;
    }
    case Opcode::S_WQM_B32:
        scc32(ir.IMul(quads(s32a()), ir.Imm32(15)));
        return true;
    case Opcode::S_QUADMASK_B32:
        scc32(squeeze(quads(s32a())));
        return true;
    case Opcode::S_QUADMASK_B64: {
        const Wide v = Halves(ir, GetSrc64(inst.src[0]));
        const IR::U32 q{ir.BitwiseOr(squeeze(quads(v.lo)), ir.ShiftLeftLogical(squeeze(quads(v.hi)), ir.Imm32(8)))};
        scc64(Join(ir, q, ir.Imm32(0)));
        return true;
    }
    case Opcode::S_OR_SAVEEXEC_B64:
        save_exec([&](const IR::U64& s, const IR::U64& e) { return ir.BitwiseOr(s, e); });
        return true;
    case Opcode::S_XOR_SAVEEXEC_B64:
        save_exec([&](const IR::U64& s, const IR::U64& e) { return ir.BitwiseXor(s, e); });
        return true;
    case Opcode::S_ANDN2_SAVEEXEC_B64:
        save_exec([&](const IR::U64& s, const IR::U64& e) { return ir.BitwiseAnd(s, ir.BitwiseNot(e)); });
        return true;
    case Opcode::S_NAND_SAVEEXEC_B64:
        save_exec([&](const IR::U64& s, const IR::U64& e) { return ir.BitwiseNot(ir.BitwiseAnd(s, e)); });
        return true;
    case Opcode::S_NOR_SAVEEXEC_B64:
        save_exec([&](const IR::U64& s, const IR::U64& e) { return ir.BitwiseNot(ir.BitwiseOr(s, e)); });
        return true;
    case Opcode::S_XNOR_SAVEEXEC_B64:
        save_exec([&](const IR::U64& s, const IR::U64& e) { return ir.BitwiseNot(ir.BitwiseXor(s, e)); });
        return true;
    case Opcode::S_FF0_I32_B32:
        SetDst(inst.dst[0], ir.FindILsb(ir.BitwiseNot(s32a())));
        return true;
    case Opcode::S_FF0_I32_B64:
        SetDst(inst.dst[0], ir.FindILsb(ir.BitwiseNot(GetSrc64(inst.src[0]))));
        return true;
    case Opcode::S_FLBIT_I32: {
        const IR::U32 bit{ir.FindSMsb(s32a())};
        SetDst(inst.dst[0], IR::U32{ir.Select(ir.IEqual(bit, ir.Imm32(-1)), bit, IR::U32{ir.ISub(ir.Imm32(31), bit)})});
        return true;
    }
    case Opcode::S_FLBIT_I32_I64: {
        const IR::U64 v{GetSrc64(inst.src[0])};
        const IR::U32 bit{ir.FindUMsb(ir.BitwiseXor(v, IR::U64{ir.ShiftRightArithmetic(v, ir.Imm32(63))}))};
        SetDst(inst.dst[0], IR::U32{ir.Select(ir.IEqual(bit, ir.Imm32(-1)), bit, IR::U32{ir.ISub(ir.Imm32(63), bit)})});
        return true;
    }
    case Opcode::S_BCNT0_I32_B32:
        scc32(ir.BitCount(ir.BitwiseNot(s32a())));
        return true;
    case Opcode::S_BCNT0_I32_B64:
        scc32(ir.BitCount(ir.BitwiseNot(GetSrc64(inst.src[0]))));
        return true;
    case Opcode::S_BREV_B64: {
        const Wide v = Halves(ir, GetSrc64(inst.src[0]));
        SetDst64(inst.dst[0], Join(ir, ir.BitReverse(v.hi), ir.BitReverse(v.lo)));
        return true;
    }
    // The state these set (rounding, caches, debugging) has no counterpart: the caches are kept in step by the layer.
    case Opcode::S_DCACHE_INV:
    case Opcode::S_ICACHE_INV:
    case Opcode::S_SETHALT:
    case Opcode::S_SETREG_B32:
    case Opcode::S_SETREG_IMM32_B32:
    case Opcode::S_CBRANCH_CDBGSYS:
    case Opcode::S_CBRANCH_CDBGUSER:
    case Opcode::S_CBRANCH_CDBGSYS_OR_USER:
    case Opcode::S_CBRANCH_CDBGSYS_AND_USER:
        return true;
    case Opcode::S_SENDMSGHALT:
        S_SENDMSG(inst);
        return true;
    default:
        return u32(inst.opcode) == u32(OpcodeMap::OP_MAP_SMRD) + 29; // S_DCACHE_INV_VOL, not in the list of names
    }
}

bool Translator::BcpsVector(const GcnInst& inst) {
    const auto f64 = [&](u32 i) { return GetSrc64<IR::F64>(inst.src[i]); };
    const auto f32 = [&](u32 i) { return GetSrc<IR::F32>(inst.src[i]); };
    const auto u32s = [&](u32 i) { return GetSrc(inst.src[i]); };
    const auto finite64 = [&](const IR::F64& v) { // the _CLAMP forms: infinity becomes the largest number
        const double top = std::numeric_limits<double>::max();
        return IR::F64{ir.FPMin(ir.FPMax(v, ir.Imm64(-top)), ir.Imm64(top))};
    };
    const auto distance = [&](const IR::U32& a, const IR::U32& b) { return IR::U32{ir.ISub(ir.UMax(a, b), ir.UMin(a, b))}; };
    // Sum of the distances of four bytes; masked: bytes that are zero in the second one do not count.
    const auto sad_of = [&](const IR::U32& a, const IR::U32& b, bool masked) {
        IR::U32 sum = ir.Imm32(0);
        for (u32 i = 0; i < 4; ++i) {
            const IR::U32 x = Field(ir, a, i * 8, 8), y = Field(ir, b, i * 8, 8);
            IR::U32 d = distance(x, y);
            if (masked) {
                d = IR::U32{ir.Select(ir.IEqual(y, ir.Imm32(0)), ir.Imm32(0), d)};
            }
            sum = ir.IAdd(sum, d);
        }
        return sum;
    };
    const auto sad_u8 = [&](bool masked) { return sad_of(u32s(0), u32s(1), masked); };
    switch (inst.opcode) {
    case Opcode::V_LDEXP_F64: {
        // Two factors, each a power of two that a double can hold.
        const IR::U32 e{ir.SMin(ir.SMax(u32s(1), ir.Imm32(-2000)), ir.Imm32(2000))};
        const IR::U32 half{ir.ShiftRightArithmetic(e, ir.Imm32(1))};
        const auto power = [&](const IR::U32& n) {
            const IR::U32 hi{ir.ShiftLeftLogical(ir.IAdd(n, ir.Imm32(1023)), ir.Imm32(20))};
            return IR::F64{ir.PackDouble2x32(ir.CompositeConstruct(ir.Imm32(0), hi))};
        };
        SetDst64(inst.dst[0], IR::F64{ir.FPMul(ir.FPMul(f64(0), power(half)), power(ir.ISub(e, half)))});
        return true;
    }
    case Opcode::V_SQRT_F64: {
        const IR::F64 x{f64(0)};
        const IR::Value r = ir.UnpackDouble2x32(IR::F64{ir.FPMul(x, ir.FPRecipSqrt(x))});
        const IR::Value z = ir.UnpackDouble2x32(x);
        const IR::U1 zero{ir.FPEqual(x, ir.Imm64(0.0), true)};
        const auto pick = [&](u32 i) { return ir.Select(zero, ir.CompositeExtract(z, i), ir.CompositeExtract(r, i)); };
        SetDst64(inst.dst[0], ir.PackDouble2x32(ir.CompositeConstruct(pick(0), pick(1))));
        return true;
    }
    case Opcode::V_RSQ_F64:
        SetDst64(inst.dst[0], IR::F64{ir.FPRecipSqrt(f64(0))});
        return true;
    case Opcode::V_RSQ_CLAMP_F64:
        SetDst64(inst.dst[0], finite64(IR::F64{ir.FPRecipSqrt(f64(0))}));
        return true;
    case Opcode::V_RCP_CLAMP_F64:
        SetDst64(inst.dst[0], finite64(IR::F64{ir.FPRecip(f64(0))}));
        return true;
    case Opcode::V_CEIL_F64:
        SetDst64(inst.dst[0], IR::F64{ir.FPCeil(f64(0))});
        return true;
    case Opcode::V_RNDNE_F64:
        SetDst64(inst.dst[0], IR::F64{ir.FPRoundEven(f64(0))});
        return true;
    case Opcode::V_CVT_U32_F64: {
        const IR::F64 v{ir.FPClamp(f64(0), ir.Imm64(0.0), ir.Imm64(4294967295.0))};
        const IR::F64 half{ir.Imm64(2147483648.0)}; // the conversion at hand is the signed one
        const IR::U1 big{ir.FPGreaterThanEqual(v, half, true)};
        const IR::U32 upper{ir.BitwiseXor(IR::U32{ir.ConvertFToS(32, IR::F64{ir.FPAdd(v, ir.Imm64(-2147483648.0))})}, ir.Imm32(0x80000000u))};
        SetDst(inst.dst[0], IR::U32{ir.Select(big, upper, IR::U32{ir.ConvertFToS(32, v)})});
        return true;
    }
    case Opcode::V_LOG_LEGACY_F32:
        SetDst(inst.dst[0], ir.FPLog2(f32(0)));
        return true;
    case Opcode::V_EXP_LEGACY_F32:
        SetDst(inst.dst[0], ir.FPExp2(f32(0)));
        return true;
    // A division in steps: scale both sides, refine the quotient, undo the scale and put the special cases right. Nothing is
    // scaled here, and the last step divides, which is what the steps are for.
    case Opcode::V_DIV_SCALE_F32:
        SetDst(inst.dst[0], f32(0));
        SetCarryOut(inst, ir.Imm1(false));
        return true;
    case Opcode::V_DIV_SCALE_F64:
        SetDst64(inst.dst[0], f64(0));
        SetCarryOut(inst, ir.Imm1(false));
        return true;
    case Opcode::V_DIV_FMAS_F32:
        SetDst(inst.dst[0], IR::F32{ir.FPFma(f32(0), f32(1), f32(2))});
        return true;
    case Opcode::V_DIV_FMAS_F64:
        SetDst64(inst.dst[0], IR::F64{ir.FPFma(f64(0), f64(1), f64(2))});
        return true;
    case Opcode::V_DIV_FIXUP_F32:
        SetDst(inst.dst[0], IR::F32{ir.FPDiv(f32(2), f32(1))});
        return true;
    case Opcode::V_DIV_FIXUP_F64:
        SetDst64(inst.dst[0], IR::F64{ir.FPDiv(f64(2), f64(1))});
        return true;
    case Opcode::V_MULLIT_F32: {
        const float top = std::numeric_limits<float>::max();
        const IR::F32 b{f32(1)}, c{f32(2)};
        const IR::U1 good{ir.LogicalAnd(ir.FPGreaterThan(b, ir.Imm32(-top), true), ir.FPGreaterThan(c, ir.Imm32(0.0f), true))};
        SetDst(inst.dst[0], IR::F32{ir.Select(good, LegacyMul(f32(0), b), ir.Imm32(-top))});
        return true;
    }
    case Opcode::V_SAD_U8:
        SetDst(inst.dst[0], IR::U32{ir.IAdd(sad_u8(false), u32s(2))});
        return true;
    case Opcode::V_MSAD_U8:
        SetDst(inst.dst[0], IR::U32{ir.IAdd(sad_u8(true), u32s(2))});
        return true;
    // Four sums at once, the first operand (8 bytes) one byte further for each; added to four 16 bit or 32 bit numbers.
    case Opcode::V_QSAD_PK_U16_U8:
    case Opcode::V_MQSAD_PK_U16_U8:
    case Opcode::V_MQSAD_U32_U8: {
        const Wide a = Halves(ir, GetSrc64(inst.src[0]));
        const IR::U32 b = u32s(1);
        const bool wide = inst.opcode == Opcode::V_MQSAD_U32_U8, masked = inst.opcode != Opcode::V_QSAD_PK_U16_U8;
        const auto old = [&](u32 i) {
            InstOperand part = inst.src[2];
            if (part.field == OperandField::VectorGPR || part.field == OperandField::ScalarGPR) {
                part.code += i;
            } else if (i) { // a constant: its upper words are 0
                return ir.Imm32(0);
            }
            return GetSrc(part);
        };
        IR::U32 sums[4];
        for (u32 i = 0; i < 4; ++i) {
            const IR::U32 bytes = i ? IR::U32{ir.BitwiseOr(ir.ShiftRightLogical(a.lo, ir.Imm32(8 * i)), ir.ShiftLeftLogical(a.hi, ir.Imm32(32 - 8 * i)))} : a.lo;
            sums[i] = sad_of(bytes, b, masked);
        }
        IR::U32 result[4];
        const u32 words = wide ? 4 : 2;
        for (u32 i = 0; i < words; ++i) {
            const IR::U32 c = old(i);
            if (wide) {
                result[i] = ir.IAdd(sums[i], c);
                continue;
            }
            const IR::U32 low{ir.BitwiseAnd(ir.IAdd(sums[2 * i], c), ir.Imm32(0xffff))};
            result[i] = ir.BitwiseOr(low, ir.IAdd(ir.ShiftLeftLogical(sums[2 * i + 1], ir.Imm32(16)), ir.BitwiseAnd(c, ir.Imm32(0xffff0000u))));
        }
        for (u32 i = 0; i < words; ++i) {
            ir.SetVectorReg(IR::VectorReg(inst.dst[0].code + i), result[i]);
        }
        return true;
    }
    case Opcode::V_SAD_HI_U8:
        SetDst(inst.dst[0], IR::U32{ir.IAdd(ir.ShiftLeftLogical(sad_u8(false), ir.Imm32(16)), u32s(2))});
        return true;
    case Opcode::V_SAD_U16: {
        const IR::U32 a = u32s(0), b = u32s(1);
        const IR::U32 sum{ir.IAdd(distance(Field(ir, a, 0, 16), Field(ir, b, 0, 16)), distance(Field(ir, a, 16, 16), Field(ir, b, 16, 16)))};
        SetDst(inst.dst[0], IR::U32{ir.IAdd(sum, u32s(2))});
        return true;
    }
    case Opcode::V_LERP_U8: { // per byte (a + b + round) / 2, without the carry into the next byte
        const IR::U32 a = u32s(0), b = u32s(1);
        const IR::U32 half{ir.ShiftRightLogical(ir.BitwiseAnd(ir.BitwiseXor(a, b), ir.Imm32(0xfefefefeu)), ir.Imm32(1))};
        const IR::U32 low{ir.IAdd(ir.BitwiseAnd(a, b), half)};
        const IR::U32 up{ir.BitwiseAnd(ir.BitwiseAnd(ir.BitwiseXor(a, b), u32s(2)), ir.Imm32(0x01010101))};
        SetDst(inst.dst[0], IR::U32{ir.IAdd(low, up)});
        return true;
    }
    case Opcode::V_MUL_HI_I32_I24:
        SetDst(inst.dst[0], ir.IMulHi(Field(ir, u32s(0), 0, 24, true), Field(ir, u32s(1), 0, 24, true), true));
        return true;
    case Opcode::V_MUL_HI_U32_U24:
        SetDst(inst.dst[0], ir.IMulHi(Field(ir, u32s(0), 0, 24), Field(ir, u32s(1), 0, 24), false));
        return true;
    case Opcode::V_MAD_I64_I32: {
        const IR::U32 a = u32s(0), b = u32s(1);
        const IR::U64 product{Join(ir, IR::U32{ir.IMul(a, b)}, ir.IMulHi(a, b, true))};
        const IR::U64 c{GetSrc64(inst.src[2])};
        const IR::U64 sum{ir.IAdd(product, c)};
        // Carried over the sign: both of one sign and the sum of the other.
        const IR::U64 over{ir.BitwiseAnd(ir.BitwiseXor(product, sum), ir.BitwiseXor(c, sum))};
        SetDst64(inst.dst[0], sum);
        SetDst64(inst.dst[1], ir.Ballot(ir.ILessThan(Halves(ir, over).hi, ir.Imm32(0), true)));
        return true;
    }
    case Opcode::V_CVT_PKACCUM_U8_F32: {
        const IR::F32 v{f32(0)};
        const IR::F32 clamped{ir.FPClamp(ir.FPRoundEven(v), ir.Imm32(0.0f), ir.Imm32(255.0f))};
        const IR::U32 byte{ir.ConvertFToU(32, IR::F32{ir.Select(ir.FPIsNan(v), ir.Imm32(0.0f), clamped)})};
        const IR::U32 offset{ir.ShiftLeftLogical(ir.BitwiseAnd(u32s(1), ir.Imm32(3)), ir.Imm32(3))};
        const IR::VectorReg dst{inst.dst[0].code};
        SetDst(inst.dst[0], IR::U32{ir.BitFieldInsert(ir.GetVectorReg(dst), byte, offset, ir.Imm32(8))});
        return true;
    }
    default:
        return false;
    }
}

bool Translator::BcpsExtra(const GcnInst& inst) {
    if (BcpsScalar(inst) || BcpsVector(inst) || BcpsCompare(inst) || BcpsData(inst) || BcpsMemory(inst)) {
        LOG_DEBUG(Render_Recompiler, "own {}", magic_enum::enum_name(inst.opcode));
        return true;
    }
    return false;
}

} // namespace Shader::Gcn

#elif BCPS_EXTRA_PART == 2

namespace Shader::Gcn {

bool Translator::BcpsData(const GcnInst& inst) {
    const auto& ds = inst.control.ds;
    const bool gds = ds.gds;
    const auto base = [&] { return ir.GetVectorReg(IR::VectorReg(inst.src[0].code)); };
    const auto at = [&](u32 extra = 0) { return IR::U32{ir.IAdd(base(), ir.Imm32((u32(ds.offset1) << 8) + u32(ds.offset0) + extra))}; };
    const auto word = [&](u32 src, u32 n = 0) { return ir.GetVectorReg(IR::VectorReg(inst.src[src].code) + n); };
    const auto pair = [&](u32 src) { return IR::U64{ir.PackUint2x32(ir.CompositeConstruct(word(src), word(src, 1)))}; };
    const auto put = [&](const IR::U32& v, u32 n = 0) { ir.SetVectorReg(IR::VectorReg(inst.dst[0].code) + n, v); };
    const auto put64 = [&](const IR::U64& v, u32 n = 0) {
        const IR::Value u = ir.UnpackUint2x32(v);
        put(IR::U32{ir.CompositeExtract(u, 0)}, n);
        put(IR::U32{ir.CompositeExtract(u, 1)}, n + 1);
    };
    const auto fmin_max = [&](bool max) {
        const IR::F32 v{ir.GetVectorReg<IR::F32>(IR::VectorReg(inst.src[1].code))};
        const IR::F32 old{max ? ir.SharedAtomicFMax(at(), v, gds) : ir.SharedAtomicFMin(at(), v, gds)};
        ir.SetVectorReg(IR::VectorReg(inst.dst[0].code), old);
    };
    // A narrower value inside its word; the memory is word by word for us.
    const auto read_part = [&](u32 bits, bool is_signed) {
        const IR::U32 a{at()};
        const IR::U32 v{ir.LoadShared(32, false, ir.BitwiseAnd(a, ir.Imm32(~3u)), gds)};
        const IR::U32 shift{ir.ShiftLeftLogical(ir.BitwiseAnd(a, ir.Imm32(bits == 8 ? 3 : 2)), ir.Imm32(3))};
        put(ir.BitFieldExtract(v, shift, ir.Imm32(bits), is_signed));
    };
    // (memory & ~mask) | value. Two steps; each keeps the bits of others.
    const auto mask_or = [&](const IR::U32& a, const IR::U32& mask, const IR::U32& value) {
        const IR::U32 old{ir.SharedAtomicAnd(a, IR::U32{ir.BitwiseNot(mask)}, gds)};
        ir.SharedAtomicOr(a, value, gds);
        return old;
    };
    const auto swap2 = [&](u32 step) {
        const IR::U32 a = base();
        const IR::U32 first{ir.SharedAtomicSwap(IR::U32{ir.IAdd(a, ir.Imm32(u32(ds.offset0) * step))}, word(1), gds)};
        const IR::U32 second{ir.SharedAtomicSwap(IR::U32{ir.IAdd(a, ir.Imm32(u32(ds.offset1) * step))}, word(2), gds)};
        put(first);
        put(second, 1);
    };
    switch (inst.opcode) {
    case Opcode::DS_NOP:
        return true;
    case Opcode::DS_MIN_RTN_I32:
        return DS_OP(inst, AtomicOp::Smin, true), true;
    case Opcode::DS_MAX_RTN_I32:
        return DS_OP(inst, AtomicOp::Smax, true), true;
    case Opcode::DS_INC_RTN_U32:
        return DS_OP(inst, AtomicOp::Inc, true), true;
    case Opcode::DS_DEC_RTN_U32:
        return DS_OP(inst, AtomicOp::Dec, true), true;
    case Opcode::DS_MIN_RTN_F32:
        return fmin_max(false), true;
    case Opcode::DS_MAX_RTN_F32:
        return fmin_max(true), true;
#define BCPS_DS64(NAME, OP)                                                                                                             \
    case Opcode::DS_##NAME:                                                                                                             \
        return DS_OP<IR::U64>(inst, AtomicOp::OP, false), true;
#define BCPS_DS64R(NAME, OP)                                                                                                            \
    case Opcode::DS_##NAME:                                                                                                             \
        return DS_OP<IR::U64>(inst, AtomicOp::OP, true), true;
        BCPS_DS64(SUB_U64, Sub)
        BCPS_DS64(INC_U64, Inc)
        BCPS_DS64(DEC_U64, Dec)
        BCPS_DS64(MIN_I64, Smin)
        BCPS_DS64(MAX_I64, Smax)
        BCPS_DS64(MIN_U64, Umin)
        BCPS_DS64(MAX_U64, Umax)
        BCPS_DS64(AND_B64, And)
        BCPS_DS64(OR_B64, Or)
        BCPS_DS64(XOR_B64, Xor)
        BCPS_DS64R(ADD_RTN_U64, Add)
        BCPS_DS64R(SUB_RTN_U64, Sub)
        BCPS_DS64R(INC_RTN_U64, Inc)
        BCPS_DS64R(DEC_RTN_U64, Dec)
        BCPS_DS64R(MIN_RTN_I64, Smin)
        BCPS_DS64R(MAX_RTN_I64, Smax)
        BCPS_DS64R(MIN_RTN_U64, Umin)
        BCPS_DS64R(MAX_RTN_U64, Umax)
        BCPS_DS64R(AND_RTN_B64, And)
        BCPS_DS64R(OR_RTN_B64, Or)
        BCPS_DS64R(XOR_RTN_B64, Xor)
#undef BCPS_DS64
#undef BCPS_DS64R
    case Opcode::DS_RSUB_U32:
    case Opcode::DS_RSUB_RTN_U32: { // value - memory = ~memory + value + 1
        const IR::U32 a{at()};
        const IR::U32 old{ir.SharedAtomicXor(a, ir.Imm32(~0u), gds)};
        ir.SharedAtomicIAdd(a, IR::U32{ir.IAdd(word(1), ir.Imm32(1))}, gds);
        if (inst.opcode == Opcode::DS_RSUB_RTN_U32) {
            put(old);
        }
        return true;
    }
    case Opcode::DS_MSKOR_B32:
        mask_or(at(), word(1), word(2));
        return true;
    case Opcode::DS_MSKOR_RTN_B32:
        put(mask_or(at(), word(1), word(2)));
        return true;
    case Opcode::DS_WRXCHG_RTN_B32:
        put(IR::U32{ir.SharedAtomicSwap(at(), word(1), gds)});
        return true;
    case Opcode::DS_WRXCHG_RTN_B64:
        put64(IR::U64{ir.SharedAtomicSwap(at(), pair(1), gds)});
        return true;
    case Opcode::DS_WRXCHG2_RTN_B32:
        return swap2(4), true;
    case Opcode::DS_WRXCHG2ST64_RTN_B32:
        return swap2(256), true;
    case Opcode::DS_CMPST_F32:
        return DS_CMPST(32, false, inst), true;
    case Opcode::DS_CMPST_RTN_F32:
        return DS_CMPST(32, true, inst), true;
    case Opcode::DS_CMPST_F64:
        return DS_CMPST(64, false, inst), true;
    case Opcode::DS_CMPST_RTN_F64:
        return DS_CMPST(64, true, inst), true;
    case Opcode::DS_READ_U8:
        return read_part(8, false), true;
    case Opcode::DS_READ_I8:
        return read_part(8, true), true;
    case Opcode::DS_READ_I16:
        return read_part(16, true), true;
    case Opcode::DS_WRITE_B8: {
        const IR::U32 a{at()};
        const IR::U32 shift{ir.ShiftLeftLogical(ir.BitwiseAnd(a, ir.Imm32(3)), ir.Imm32(3))};
        mask_or(IR::U32{ir.BitwiseAnd(a, ir.Imm32(~3u))}, IR::U32{ir.ShiftLeftLogical(ir.Imm32(0xff), shift)},
                IR::U32{ir.ShiftLeftLogical(ir.BitwiseAnd(word(1), ir.Imm32(0xff)), shift)});
        return true;
    }
    case Opcode::DS_WRITE_B96:
    case Opcode::DS_WRITE_B128:
        for (u32 i = 0; i < (inst.opcode == Opcode::DS_WRITE_B96 ? 3u : 4u); ++i) {
            ir.WriteShared(32, word(1, i), at(i * 4), gds);
        }
        return true;
    case Opcode::DS_READ_B96:
    case Opcode::DS_READ_B128: {
        const u32 n = inst.opcode == Opcode::DS_READ_B96 ? 3 : 4;
        std::array<IR::U32, 4> v; // all before the first is written: the address may be among the targets
        for (u32 i = 0; i < n; ++i) {
            v[i] = IR::U32{ir.LoadShared(32, false, at(i * 4), gds)};
        }
        for (u32 i = 0; i < n; ++i) {
            put(v[i], i);
        }
        return true;
    }
    default:
        return false;
    }
}

} // namespace Shader::Gcn

#elif BCPS_EXTRA_PART == 3

namespace Shader::Gcn {

bool Translator::BcpsMemory(const GcnInst& inst) {
    if (inst.category != InstCategory::VectorMemory) {
        return false;
    }
    // The modifiers of a sampling instruction are decoded from its number, for all of them alike.
    const std::string_view name = magic_enum::enum_name(inst.opcode);
    if (name.starts_with("IMAGE_SAMPLE")) {
        return IMAGE_SAMPLE(inst), true;
    }
    if (name.starts_with("IMAGE_GATHER4")) {
        return IMAGE_GATHER(inst), true;
    }
    switch (inst.opcode) {
    case Opcode::BUFFER_ATOMIC_SUB:
        return BUFFER_ATOMIC(AtomicOp::Sub, inst), true;
    case Opcode::BUFFER_ATOMIC_ADD_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Add, inst), true;
    case Opcode::BUFFER_ATOMIC_SUB_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Sub, inst), true;
    case Opcode::BUFFER_ATOMIC_SWAP_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Swap, inst), true;
    case Opcode::BUFFER_ATOMIC_CMPSWAP_X2:
    case Opcode::BUFFER_ATOMIC_FCMPSWAP_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::CmpSwap, inst), true;
    case Opcode::BUFFER_ATOMIC_AND_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::And, inst), true;
    case Opcode::BUFFER_ATOMIC_OR_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Or, inst), true;
    case Opcode::BUFFER_ATOMIC_XOR_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Xor, inst), true;
    case Opcode::IMAGE_ATOMIC_SUB:
        return IMAGE_ATOMIC(AtomicOp::Sub, inst), true;
    case Opcode::IMAGE_ATOMIC_FCMPSWAP:
        return IMAGE_ATOMIC(AtomicOp::CmpSwap, inst), true;
    default:
        return false;
    }
}

} // namespace Shader::Gcn

#endif
