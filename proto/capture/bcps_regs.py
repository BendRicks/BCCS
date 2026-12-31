#!/usr/bin/env python3
"""The thread that reads the game's commands, packet by packet.  Called by apply.sh; argument: shadPS4 folder.

In a view with 5000 draws this thread is what the frame waits for. For each packet it called two functions that had nothing to
do for nearly all of them, copied a register or two through memcpy and met each packet, program and table with a cache miss.
The packets now note which blocks of registers they wrote, for the layer (bcps_regs.h).
"""
import pathlib
import re
import shutil
import sys

src = pathlib.Path(sys.argv[1]) / "src/video_core/amdgpu"
shutil.copy(pathlib.Path(__file__).with_name("bcps_regs.h"), src / "bcps_regs.h")
path = src / "liverpool.cpp"
t = path.read_text()


def sub(old, new, count=1):
    global t
    if t.count(old) != count:
        sys.exit(f"bcps_regs: expected {count}, found {t.count(old)}: {old[:70]!r}")
    t = t.replace(old, new)


# after the last include
i = t.rindex("\n#include ")
i = t.index("\n", i + 1) + 1
t = t[:i] + '#include "video_core/amdgpu/bcps_regs.h"\n' + t[i:]

# a few words without a call
sub("std::array<u8, 48_KB> Liverpool::ConstantEngine::constants_heap;\n",
    """std::array<u8, 48_KB> Liverpool::ConstantEngine::constants_heap;

static inline void BcpsCopyWords(u32* to, const u32* from, u32 n) {
    if (n > 8) {
        std::memcpy(to, from, n * sizeof(u32));
        return;
    }
    for (u32 i = 0; i < n; i++) {
        to[i] = from[i];
        asm volatile("" : : : "memory"); // else it is memcpy again
    }
}
""")
sub("                regs.SetDefaults();\n", "                regs.SetDefaults();\n                Vulkan::BcpsRegsAll();\n")
sub("""                std::memcpy(&regs.reg_array[reg_addr], payload, (count - 1) * sizeof(u32));
""", """                BcpsCopyWords(&regs.reg_array[reg_addr], payload, count - 1);
                Vulkan::BcpsRegsWritten(reg_addr, count - 1);
""", 2)
sub("""                    std::memcpy(&regs.reg_array[Regs::ShRegWordOffset + set_data->reg_offset],
                                header + 2, set_size);
""", """                    const u32 bcps_reg = Regs::ShRegWordOffset + set_data->reg_offset;
                    const auto* bcps_words = reinterpret_cast<const u32*>(header + 2);
                    BcpsCopyWords(&regs.reg_array[bcps_reg], bcps_words, count - 1);
                    Vulkan::BcpsRegsWritten(bcps_reg, count - 1);
                    Vulkan::BcpsShaderAhead(bcps_reg, bcps_words, count - 1);
""")
sub("""                std::memcpy(&regs.reg_array[Regs::UconfigRegWordOffset + set_data->reg_offset],
                            header + 2, (count - 1) * sizeof(u32));
""", """                std::memcpy(&regs.reg_array[Regs::UconfigRegWordOffset + set_data->reg_offset],
                            header + 2, (count - 1) * sizeof(u32));
                Vulkan::BcpsRegsWritten(Regs::UconfigRegWordOffset + set_data->reg_offset, count - 1);
""")
# the compute queues
m = re.search(r"                std::memcpy\(&regs\.reg_array\[Regs::ShRegWordOffset \+ set_data->reg_offset\],\n[^;]*;\n", t)
if not m or t.count("&regs.reg_array[Regs::ShRegWordOffset + set_data->reg_offset]") != 1:
    sys.exit("bcps_regs: the compute queue's registers")
t = t[:m.end()] + "                Vulkan::BcpsRegsAll();\n" + t[m.end():]
if len(re.findall(r"memcpy\(\s*&regs\.reg_array", t)) != 2:
    sys.exit("bcps_regs: a register write that is not noted")

# the loop over the packets
sub("""    while (!dcb.empty()) {
        ProcessCommands();

        const auto* header = reinterpret_cast<const PM4Header*>(dcb.data());
""", """    while (!dcb.empty()) {
        if (num_commands) [[unlikely]] {
            ProcessCommands();
        }

        const auto* header = reinterpret_cast<const PM4Header*>(dcb.data());
        __builtin_prefetch(reinterpret_cast<const char*>(header) + 512); // another core wrote it
""")
sub("""            Vulkan::BcpsSyncNote(reinterpret_cast<const u32*>(header));
            if (opcode == PM4ItOpcode::EventWrite) {
""", """            if (opcode != PM4ItOpcode::SetContextReg && opcode != PM4ItOpcode::SetShReg && opcode != PM4ItOpcode::Nop &&
                opcode != PM4ItOpcode::DrawIndex2 && opcode != PM4ItOpcode::DrawIndexAuto) {
                Vulkan::BcpsSyncNote(reinterpret_cast<const u32*>(header));
            }
            if (opcode == PM4ItOpcode::EventWrite) {
""")
path.write_text(t)

print("bcps_regs: ok")
