#!/usr/bin/env python3
"""The command processor's rarer packets (last step of apply.sh, after bcps_cut.py; argument: shadPS4 source folder)."""
import pathlib, shutil, sys

src = pathlib.Path(sys.argv[1]) / "src"


def edit(name, *pairs):
    path = src / name
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"bcps_packets: {name}: expected once, found {text.count(old)}: {old[:90]!r}")
        text = text.replace(old, new)
    path.write_text(text)


# The command processor never ends the title. A packet or a form of one that shadPS4 stops at is done by bcps_packets.h (see
# there; test: shadow/packet_test.cpp) or passed over by its length, and a failed assert on the command thread costs that packet
# alone. A packet that a ring's end cuts in two is put together without reading past either piece.
amd = "video_core/amdgpu/"
shutil.copy(pathlib.Path(__file__).parent / "native/bcps_packets.h", src / amd / "bcps_packets.h")
edit("common/assert.cpp",
     ("""    LOG_CRITICAL(Debug, "Assertion Failed!\\n{}", msg);
""", """    static std::atomic<int> told{0}; // the same one may come with every draw
    if (!bcps_assert_throws || told++ < 200) {
        LOG_CRITICAL(Debug, "Assertion Failed!\\n{}", msg);
    }
"""),
     ('#include "common/arch.h"\n', '#include <atomic>\n#include "common/arch.h"\n'))
edit(amd + "pm4_cmds.h",
     ("        u32 value = mem_space.Value() == MemSpace::Memory ? *Address() : regs[Reg()];\n", """        if (mem_space.Value() != MemSpace::Memory) {
            // Registers that only the chip changes (busy, coherence) say here what they were set to: no wait can end by them.
            return true;
        }
        u32 value = *Address();
"""),
     # A wait for a semaphore with bit 20 leaves the value alone (without it, it takes one off). Taken off always, a game that
     # counts the signals of a label itself waits for one that never comes: Horizon stood at a loading screen, a compute queue at
     # "at least 2" with 1 in memory, and ended itself after 31 s ("Timed out waiting for VRAM eviction!").
     ("""    void Decrement() const {
        *Address<u64*>() -= 1;
    }
""", """    void Decrement() const {
        if (signal_type != SignalType::Write) {
            std::atomic_ref<u64>{*Address<u64*>()} -= 1;
        }
    }
"""),
     ("""            *ptr += 1;
            break;
        case SignalType::Write:""", """            std::atomic_ref<u64>{*ptr} += 1;
            break;
        case SignalType::Write:"""),
     ("        BitField<0, 8, u32> addr_hi;             ///< Semaphore address bits [39:32]\n",
      "        BitField<0, 16, u32> addr_hi;            ///< Semaphore address bits [47:32]\n"),
     ("""        case Function::Reserved:
            [[fallthrough]];
        default: {
            UNREACHABLE();
        }
""", """        case Function::Reserved:
            [[fallthrough]];
        default: {
            return true;
        }
"""))
DMA = ("""{0}ASSERT(dma_data->command.das == 0);
{0}if (dma_data->src_sel == DmaDataSrc::Data && dma_data->dst_sel == DmaDataDst::Gds) {{
""", """{0}if (dma_data->command.sas || dma_data->command.das || u32(dma_data->dst_sel) == 2 ||
{0}    (dma_data->src_sel == DmaDataSrc::Gds && dma_data->dst_sel == DmaDataDst::Gds)) {{
{0}    host.Run(header);
{0}    break;
{0}}}
{0}if (dma_data->src_sel == DmaDataSrc::Data && dma_data->dst_sel == DmaDataDst::Gds) {{
""")
WRITE = ("""{0}ASSERT(write_data->dst_sel.Value() == 2 || write_data->dst_sel.Value() == 5);
""", """{0}if ((write_data->dst_sel.Value() != 2 && write_data->dst_sel.Value() != 5) || write_data->wr_one_addr.Value()) {{
{0}    host.Run(header);
{0}    break;
{0}}}
""")
G, C = " " * 16, " " * 12
edit(amd + "liverpool.cpp",
     ('#include "video_core/amdgpu/pm4_cmds.h"\n', '#include "video_core/amdgpu/pm4_cmds.h"\n#include "video_core/amdgpu/bcps_packets.h"\n'),
     ('static const char* dcb_task_name{"DCB_TASK"};\n', """static void BcpsPassedOver(const char* queue, u32 header, const char* why) {
    static u32 seen[256 * 2]; // by opcode, and whether it failed or was not known
    const u32 op = header >> 30 == 3 ? header >> 8 & 0xff : 0;
    u32& n = seen[op * 2 + (*why != 0)];
    if (++n == 1 || (n & (n - 1)) == 0) {
        LOG_ERROR(Render, "{} queue: packet {:#010x} passed over ({}), {} so far", queue, header, *why ? why : "not known", n);
    }
}

// What bcps_packets.h works on: the registers and the memory of one queue.
struct BcpsHost {
    Regs& regs;
    ComputeProgram& cs;
    Native::Rasterizer* r;
    u32 irq;    // the queue's interrupt
    bool async; // a compute queue

    static constexpr u32 CsBase = Regs::ShRegWordOffset + 0x200;
    static constexpr u32 CsWords = sizeof(ComputeProgram) / 4;

    // How many of a SET packet's registers there are.
    static u32 Room(u32 first, u32 count) {
        return count < 2 || first >= Regs::NumRegs ? 0 : std::min(count - 1, Regs::NumRegs - first);
    }
    u32 Reg(u32 at) const {
        return at - CsBase < CsWords ? reinterpret_cast<const u32*>(&cs)[at - CsBase] : at < Regs::NumRegs ? regs.reg_array[at] : 0;
    }
    void Reg(u32 at, u32 value) {
        if (at - CsBase < CsWords) {
            reinterpret_cast<u32*>(&cs)[at - CsBase] = value;
        } else if (at < Regs::NumRegs) {
            regs.reg_array[at] = value;
            Native::BcpsRegsWritten(at, 1);
        }
    }
    static bool Mapped(u64 addr, u32 bytes) { // or the emulator's own flip labels, above the console's addresses
        return addr >= 0x10000000000ull || Core::Memory::Instance()->IsValidMapping(addr, bytes);
    }
    bool Read(u64 addr, u32* out, u32 n) {
        if (!Mapped(addr, n * 4)) {
            return false;
        }
        if (r) {
            r->BcpsBeforeRead(addr, n * 4);
        }
        for (u32 i = 0; i < n; ++i) {
            out[i] = reinterpret_cast<const volatile u32*>(addr)[i];
        }
        return true;
    }
    bool Write(u64 addr, const u32* words, u32 n) {
        if (!n || !Mapped(addr, n * 4)) {
            return false;
        }
        if (r) {
            r->OnFence();
        }
        if (!r || !r->BcpsShadowWriteData(addr, words, n * 4)) {
            Core::MemoryManager::BcpsStore(reinterpret_cast<void*>(addr), words, n * 4);
        }
        return true;
    }
    void Fill(u64 dst, u32 bytes, u32 value, bool gds) {
        if (r) {
            r->FillBuffer(dst, bytes, value, gds);
        }
    }
    void Copy(u64 dst, u64 src, u32 bytes, bool dst_gds, bool src_gds) {
        if (r) {
            r->CopyBuffer(dst, src, bytes, dst_gds, src_gds);
        }
    }
    u64 Clock() const {
        return GetGpuClock64();
    }
    void Stamp(u64 addr) {
        Event(addr, u32(DataSelect::GpuClock64), 0, 0);
    }
    void GdsStore(u64 addr, u32 offset, u32 dwords) {
        if (r) {
            r->OnFence();
            r->BcpsShadowGdsStore(addr, offset, dwords);
        }
    }
    void Event(u64 addr, u32 data_sel, u32 int_sel, u64 data) {
        const auto what = DataSelect(data_sel);
        const u32 bytes = BcpsLabelBytes(what, InterruptSelect(int_sel), irq);
        if (r) {
            r->OnFence();
        }
        if (!bytes || (r && r->BcpsShadowLabel(async ? 3 : int_sel ? 2 : 1, addr, BcpsLabelData(what, u32(data), data), bytes))) {
            return;
        }
        if (bytes & 0xff) {
            const u64 value = what == DataSelect::GpuClock64 ? GetGpuClock64() : what == DataSelect::PerfCounter ? GetGpuPerfCounter() : data;
            Core::Memory::Instance()->TryWriteBacking(reinterpret_cast<void*>(addr), &value, bytes & 0xff);
        }
        if (bytes & 0x200) {
            Platform::IrqC::Instance()->Signal(Platform::InterruptId(irq));
        }
    }
    // false: its condition does not hold yet, come again.
    bool Run(const PM4Header* header) {
        const u32* const w = reinterpret_cast<const u32*>(header);
        const auto did = BcpsPackets::Run(*this, w, BcpsPackets::Words(w[0], 1) - 1);
        if (did == BcpsPackets::Did::Unknown) {
            BcpsPassedOver(async ? "compute" : "graphics", w[0], "");
        }
        return did != BcpsPackets::Did::Again;
    }
};

static const char* dcb_task_name{"DCB_TASK"};
"""),
     ("    gpu_id = std::this_thread::get_id();\n", "    gpu_id = std::this_thread::get_id();\n    bcps_assert_throws = true; // caught at the packet\n"),
     # the constant engine
     ("""        if (type != 3) {
            // No other types of packets were spotted so far
            UNREACHABLE_MSG("Invalid PM4 type {}", type);
        }
""", """        if (type != 3) {
            BcpsPassedOver("constant", header->raw, "");
            ccb = NextPacket(ccb, BcpsPackets::Words(header->raw, ccb.size()));
            continue;
        }
"""),
     ("""            memcpy(cblock.constants_heap.data() + write_const->Offset(), &write_const->data,
                   write_const->Size());
            break;
        }
""", """            if (write_const->Offset() + write_const->Size() <= cblock.constants_heap.size()) {
                memcpy(cblock.constants_heap.data() + write_const->Offset(), &write_const->data,
                       write_const->Size());
            }
            break;
        }
        case PM4ItOpcode::LoadConstRam: {
            const u64 from = BcpsPackets::Address(it_body[0], it_body[1]);
            const u32 bytes = (it_body[2] & 0x7fff) * 4, to = it_body[3] & 0xffff;
            if (packet_words >= 5 && bytes && to + bytes <= cblock.constants_heap.size() && BcpsHost::Mapped(from, bytes)) {
                if (rasterizer) {
                    rasterizer->BcpsBeforeRead(from, bytes);
                }
                memcpy(cblock.constants_heap.data() + to, reinterpret_cast<const void*>(from), bytes);
            }
            break;
        }
        case PM4ItOpcode::SetBase:
        case PM4ItOpcode::ContextControl:
            break;
"""),
     ("""        default:
            const u32 count = header->type3.NumWords();
            UNREACHABLE_MSG("Unknown PM4 type 3 opcode {:#x} with count {}",
                            static_cast<u32>(opcode), count);
        }
        ccb = NextPacket(ccb, packet_words);
""", """        default:
            BcpsPassedOver("constant", header->raw, "");
        }
        ccb = NextPacket(ccb, packet_words);
"""),
     # the graphics queue
     ("    auto base_addr = reinterpret_cast<uintptr_t>(dcb.data());\n    while (!dcb.empty()) {\n",
      "    auto base_addr = reinterpret_cast<uintptr_t>(dcb.data());\n"
      "    BcpsHost host{regs, mapped_queues[GfxQueueId].cs_state, rasterizer, u32(Platform::InterruptId::GfxEop), false};\n    while (!dcb.empty()) {\n"),
     ("""            UNREACHABLE_MSG("Wrong PM4 type {}", type);
            break;
        case 0:
            UNREACHABLE_MSG("Unimplemented PM4 type 0, base reg: {}, size: {}",
                            header->type0.base.Value(), header->type0.NumWords());
            break;
""", """            BcpsPassedOver("graphics", header->raw, "");
            dcb = {};
            break;
        case 0:
            if (const u32 words = BcpsPackets::Words(header->raw, dcb.size()); words <= dcb.size()) {
                host.Run(header);
            }
            dcb = NextPacket(dcb, BcpsPackets::Words(header->raw, dcb.size()));
            break;
"""),
     ("""            switch (opcode) {
            case PM4ItOpcode::Nop: {
                const auto* nop""", """            if (count + 1 > dcb.size()) [[unlikely]] {
                dcb = NextPacket(dcb, count + 1); // cut off: nothing of it is there to be read
                break;
            }
            try {
            switch (opcode) {
            case PM4ItOpcode::Nop: {
                const auto* nop"""),
     ("""                const auto reg_addr = Regs::ConfigRegWordOffset + set_data->reg_offset;
                const auto* payload = reinterpret_cast<const u32*>(header + 2);
                BcpsCopyWords(&regs.reg_array[reg_addr], payload, count - 1);
""", """                const auto reg_addr = Regs::ConfigRegWordOffset + set_data->reg_offset;
                const auto* payload = reinterpret_cast<const u32*>(header + 2);
                BcpsCopyWords(regs.reg_array.data() + reg_addr, payload, BcpsHost::Room(reg_addr, count));
"""),
     ("""                const auto* payload = reinterpret_cast<const u32*>(header + 2);

                BcpsCopyWords(&regs.reg_array[reg_addr], payload, count - 1);
""", """                const auto* payload = reinterpret_cast<const u32*>(header + 2);
                // The size of a target comes in a NOP behind the packet, if the game used the library's own functions for it.
                const auto hint = [&](u32 at) { return at + 4 <= dcb.size() && payload[at] == 0xc0001000 ? payload[at + 1] : 0; };

                BcpsCopyWords(regs.reg_array.data() + reg_addr, payload, BcpsHost::Room(reg_addr, count));
"""),
     ("""                    if (nop_offset == 0x0e || nop_offset == 0x0d || nop_offset == 0x0b) {
                        ASSERT_MSG(payload[nop_offset] == 0xc0001000,
                                   "NOP hint is missing in CB setup sequence");
                        last_cb_extent[col_buf_id].raw = payload[nop_offset + 1];
""", """                    if (nop_offset == 0x0e || nop_offset == 0x0d || nop_offset == 0x0b) {
                        last_cb_extent[col_buf_id].raw = hint(nop_offset);
"""),
     ("""                    if (nop_offset == 0x04) {
                        ASSERT_MSG(payload[nop_offset] == 0xc0001000,
                                   "NOP hint is missing in CB setup sequence");
                        last_cb_extent[col_buf_id].raw = payload[nop_offset + 1];
                    }
""", """                    if (nop_offset == 0x04 && hint(nop_offset)) {
                        last_cb_extent[col_buf_id].raw = hint(nop_offset);
                    }
"""),
     ("""                        ASSERT_MSG(payload[20] == 0xc0001000,
                                   "NOP hint is missing in DB setup sequence");
                        last_db_extent.raw = payload[21];
""", """                        last_db_extent.raw = hint(20);
"""),
     ("""                    ASSERT(set_size <= sizeof(ComputeProgram));
                    auto* addr = reinterpret_cast<u32*>(&mapped_queues[GfxQueueId].cs_state) +
                                 (set_data->reg_offset - 0x200);
                    std::memcpy(addr, header + 2, set_size);
""", """                    if (set_data->reg_offset - 0x200 + set_size / 4 > BcpsHost::CsWords) {
                        host.Run(header);
                        break;
                    }
                    auto* addr = reinterpret_cast<u32*>(&mapped_queues[GfxQueueId].cs_state) +
                                 (set_data->reg_offset - 0x200);
                    std::memcpy(addr, header + 2, set_size);
"""),
     ("                    BcpsCopyWords(&regs.reg_array[bcps_reg], bcps_words, count - 1);\n",
      "                    BcpsCopyWords(regs.reg_array.data() + bcps_reg, bcps_words, BcpsHost::Room(bcps_reg, count));\n"),
     ("""                std::memcpy(&regs.reg_array[Regs::UconfigRegWordOffset + set_data->reg_offset],
                            header + 2, (count - 1) * sizeof(u32));
""", """                std::memcpy(regs.reg_array.data() + Regs::UconfigRegWordOffset + set_data->reg_offset, header + 2,
                            BcpsHost::Room(Regs::UconfigRegWordOffset + set_data->reg_offset, count) * sizeof(u32));
"""),
     ("""                ASSERT(set_base->base_index == PM4CmdSetBase::BaseIndex::DrawIndexIndirPatchTable);
                indirect_args_addr = set_base->Address<u64>();
""", """                if (set_base->base_index == PM4CmdSetBase::BaseIndex::DrawIndexIndirPatchTable) {
                    indirect_args_addr = set_base->Address<u64>();
                }
"""),
     ("""                const bool ordered_append_enable = (cs_program.dispatch_initiator & (1 << 3));
                if (ordered_append_enable) {
                    const bool is_per_workgroup = (cs_program.dispatch_initiator & (1 << 4));
                    ASSERT_MSG(!is_per_workgroup, "ORDERED_APPEND_MODE is per-workgroup");
                }
""", ""),
     (DMA[0].format(G), DMA[1].format(G)),
     ("""                    UNREACHABLE_MSG("WriteData src_sel = {}, dst_sel = {}", u32(dma_data->src_sel),
                                    u32(dma_data->dst_sel));
""", "                    host.Run(header);\n"),
     (WRITE[0].format(G), WRITE[1].format(G)),
     ("""                const auto* copy_data = reinterpret_cast<const PM4CmdCopyData*>(header);
                LOG_WARNING(Render,
                            "unhandled IT_COPY_DATA src_sel = {}, dst_sel = {}, "
                            "count_sel = {}, wr_confirm = {}, engine_sel = {}",
                            u32(copy_data->src_sel.Value()), u32(copy_data->dst_sel.Value()),
                            copy_data->count_sel.Value(), copy_data->wr_confirm.Value(),
                            u32(copy_data->engine_sel.Value()));
                break;
""", """                host.Run(header);
                break;
"""),
     ("""            default:
                UNREACHABLE_MSG("Unknown PM4 type 3 opcode {:#x} with count {}",
                                static_cast<u32>(opcode), count);
            }
""", """            default:
                while (!host.Run(header)) {
                    YIELD_GFX();
                }
            }
            } catch (const std::exception& e) {
                BcpsPassedOver("graphics", header->raw, e.what());
            }
"""),
     # the compute queues
     ("    while (!acb.empty()) {\n        ProcessCommands();\n\n",
      "    BcpsHost host{regs, mapped_queues[vqid + 1].cs_state, rasterizer, u32(queue.pipe_id), true};\n    while (!acb.empty()) {\n        ProcessCommands();\n\n"),
     ("""        u32 next_dw_off = header->type3.NumWords() + 1;

        // If we have a buffered packet, use it.
        if (queue.tmp_dwords > 0) [[unlikely]] {
            header = reinterpret_cast<const PM4Header*>(queue.tmp_packet.data());
            next_dw_off = header->type3.NumWords() + 1 - queue.tmp_dwords;
            std::memcpy(queue.tmp_packet.data() + queue.tmp_dwords, acb.data(),
                        next_dw_off * sizeof(u32));
            queue.tmp_dwords = 0;
        }

        // If the packet is split across ring boundary, buffer until next submission
        if (next_dw_off > acb.size()) [[unlikely]] {
            std::memcpy(queue.tmp_packet.data(), acb.data(), acb.size_bytes());
            queue.tmp_dwords = acb.size();
""", """        u32 next_dw_off = BcpsPackets::Words(header->raw, acb.size());

        // A packet cut in two by the ring's end waits in tmp_packet for its other pieces. One longer than that room (a NOP
        // over a hole) loses its middle, which nobody reads.
        const u32 held = is_indirect ? 0 : queue.tmp_dwords;
        if (held) [[unlikely]] {
            header = reinterpret_cast<const PM4Header*>(queue.tmp_packet.data());
            next_dw_off = BcpsPackets::Words(header->raw, held) - held;
        }
        if (held || (!is_indirect && next_dw_off > acb.size())) [[unlikely]] {
            const u32 piece = std::min<u32>(next_dw_off, acb.size());
            const u32 fits = held < queue.tmp_packet.size() ? std::min<u32>(piece, queue.tmp_packet.size() - held) : 0;
            std::memcpy(queue.tmp_packet.data() + std::min<u32>(held, queue.tmp_packet.size()), acb.data(), fits * sizeof(u32));
            queue.tmp_dwords = piece < next_dw_off ? held + piece : 0;
        }

        if (next_dw_off > acb.size()) [[unlikely]] {
"""),
     ("""        if (header->type == 2) {
            // Type-2 packet are used for padding purposes
            next_dw_off = 1;
            acb = NextPacket(acb, next_dw_off);
""", """        if (header->type != 3) {
            // Type 2 is padding
            if (header->type != 2) {
                host.Run(header);
            }
            acb = NextPacket(acb, next_dw_off);
"""),
     ("""        if (header->type != 3) {
            // No other types of packets were spotted so far
            UNREACHABLE_MSG("Invalid PM4 type {}", header->type.Value());
        }

""", ""),
     ("""        switch (opcode) {
        case PM4ItOpcode::Nop: {
            const auto* nop = reinterpret_cast<const PM4CmdNop*>(header);
            break;
        }
""", """        try {
        switch (opcode) {
        case PM4ItOpcode::Nop: {
            break;
        }
        case PM4ItOpcode::CondExec: {
            const auto* cond_exec = reinterpret_cast<const PM4CmdCondExec*>(header);
            u32 runs = 1;
            if (host.Read(u64(cond_exec->Address()), &runs, 1) && !runs) {
                next_dw_off = std::min<u64>(next_dw_off + cond_exec->exec_count.Value(), acb.size());
            }
            break;
        }
"""),
     (DMA[0].format(C), DMA[1].format(C)),
     ("""                UNREACHABLE_MSG("WriteData src_sel = {}, dst_sel = {}", u32(dma_data->src_sel),
                                u32(dma_data->dst_sel));
""", "                host.Run(header);\n"),
     ("""                ASSERT(set_size <= sizeof(ComputeProgram));
                auto* addr = reinterpret_cast<u32*>(&mapped_queues[vqid + 1].cs_state) +
""", """                if (set_data->reg_offset - 0x200 + set_size / 4 > BcpsHost::CsWords) {
                    host.Run(header);
                    break;
                }
                auto* addr = reinterpret_cast<u32*>(&mapped_queues[vqid + 1].cs_state) +
"""),
     ("""                std::memcpy(&regs.reg_array[Regs::ShRegWordOffset + set_data->reg_offset],
                            header + 2, set_size);
""", """                std::memcpy(regs.reg_array.data() + Regs::ShRegWordOffset + set_data->reg_offset, header + 2,
                            BcpsHost::Room(Regs::ShRegWordOffset + set_data->reg_offset, header->type3.NumWords()) * sizeof(u32));
"""),
     (WRITE[0].format(C), WRITE[1].format(C)),
     ("            ASSERT(wait_reg_mem->engine.Value() == PM4CmdWaitRegMem::Engine::Me);\n", ""),
     ("""        default:
            UNREACHABLE_MSG("Unknown PM4 type 3 opcode {:#x} with count {}",
                            static_cast<u32>(opcode), header->type3.NumWords());
        }
""", """        default:
            while (!host.Run(header)) {
                YIELD_ASC(vqid);
            }
        }
        } catch (const std::exception& e) {
            BcpsPassedOver("compute", header->raw, e.what());
        }
"""))
# BCPS_PACKET_SELFTEST=1: every 64th buffer of a running game is followed by packets no game of ours sends, some of them broken; the
# log says what came out ("packet self-test"). The game has to go on as if nothing had been.
edit(amd + "liverpool.cpp",
     ("""Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb,
                                           std""", """alignas(8) static u32 bcps_self_mem[32];
static std::vector<u32> BcpsSelfPackets(u32 turn) {
    std::vector<u32> out;
    const auto put = [&](u32 op, std::initializer_list<u32> body) {
        out.push_back(0xC0000000u | u32(body.size() - 1) << 16 | op << 8);
        out.insert(out.end(), body);
    };
    const auto lo = [](u32 i) { return u32(u64(&bcps_self_mem[i])); };
    const u32 hi = u32(u64(bcps_self_mem) >> 32);
    std::fill(std::begin(bcps_self_mem), std::end(bcps_self_mem), 0u);
    out.push_back(0);                                                         // padding by zeroes
    out.push_back(0x80000000);                                                // by type 2
    put(0xEE, {1, 2, 3});                                                     // nothing knows this one
    put(0x48, {0x62F, lo(30), hi | 7u << 29, 1});                             // an end-of-shader event with an unknown command: an assert
    put(0x37, {5u << 8 | 1u << 16, lo(0), hi, 1, 2, turn});                   // all words to one address
    put(0x1E, {15, lo(0), hi, 5, 0, 0, 0, 0});                                // + 5
    put(0x40, {6 | 5u << 8, 0, 0, lo(1), hi});                                // the value before it
    put(0x40, {5 | 5u << 8, 0x1234, 0, lo(2), hi});
    put(0x40, {0 | 5u << 8, 0xA08E, 0, lo(3), hi});                           // a register (CB_TARGET_MASK)
    put(0x21, {0xA08E, ~0u, 0});                                              // it stays as it is
    put(0x40, {0 | 5u << 8, 0xA08E, 0, lo(4), hi});
    put(0x45, {3 | 1u << 4 | 1u << 8, lo(2), hi, 0x1234, ~0u, lo(5), hi, 77}); // written if [2] is 0x1234
    put(0x50, {0, 0xA08E * 4, 0, lo(6), hi, 4 | 1u << 26});                   // register to memory by DMA
    put(0x69, {0xFFF0, 1, 2, 3, 4, 5, 6, 7, 8, 9});                           // registers that do not exist
    put(0x22, {lo(31), hi, 5});                                               // runs only if [31] is not zero: skips the next packet
    put(0x37, {5u << 8, lo(7), hi, 99});
    put(0x39, {lo(8), hi | 6u << 29});                                        // a semaphore: 1
    put(0x39, {lo(8), hi | 7u << 29 | 1u << 20});                             // waits, takes nothing
    put(0x39, {lo(8), hi | 6u << 29});                                        // 2
    put(0x39, {lo(8), hi | 7u << 29});                                        // waits, takes one: 1
    out.push_back(0xC0FF3700); // longer than what is left
    out.push_back(5u << 8);
    return out;
}
static void BcpsSelfCheck(u32 turn) {
    const u32* const m = bcps_self_mem;
    const bool ok = m[0] == turn + 5 && m[1] == turn && m[2] == 0x1234 && m[3] == m[4] && m[3] == m[6] && m[5] == 77 && m[7] == 0 && m[8] == 1 && m[9] == 0;
    static u32 good = 0, bad = 0;
    ++(ok ? good : bad);
    if (!ok || (good & (good - 1)) == 0) {
        LOG_WARNING(Render, "packet self-test {}: {} good, {} bad ({:x} {:x} {:x} {:x} {:x} {} {:x} {} {}), turn {}", ok ? "ok" : "BAD", good, bad, m[0],
                    m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], turn);
    }
}

Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb,
                                           std"""),
     ("""rasterizer, u32(Platform::InterruptId::GfxEop), false};
""", """rasterizer, u32(Platform::InterruptId::GfxEop), false};
    static const bool bcps_self = std::getenv("BCPS_PACKET_SELFTEST") != nullptr;
    static u32 bcps_turn = 0;
    if (bcps_self && ++bcps_turn % 64 == 0) {
        const u32 turn = bcps_turn++;
        auto task = ProcessGraphics({}, std::make_shared<const std::vector<u32>>(BcpsSelfPackets(turn)));
        SCOPE_EXIT {
            task.handle.destroy();
        };
        RESUME_GFX(task);
        while (!task.handle.done()) {
            YIELD_GFX();
            RESUME_GFX(task);
        }
        BcpsSelfCheck(turn);
    }
"""),
     ("""#include "video_core/amdgpu/bcps_packets.h"
""", """#include "video_core/amdgpu/bcps_packets.h"
#include <cstdlib>
"""))
path = src / amd / "liverpool.cpp"
path.write_text(path.read_text().replace("namespace AmdGpu {\n", "extern thread_local bool bcps_assert_throws;\nnamespace AmdGpu {\n", 1))
print("bcps_packets: done")
