// Prototype stub: the SRT walker's fault handler is not used (the flatten pass is stubbed).
#pragma once
#include "common/types.h"
namespace Core {
using AccessViolationHandler = bool (*)(void* context, void* fault_address);
class Signals {
public:
    static Signals* Instance() { static Signals s; return &s; }
    void RegisterAccessViolationHandler(const AccessViolationHandler&, u32) {}
};
} // namespace Core
