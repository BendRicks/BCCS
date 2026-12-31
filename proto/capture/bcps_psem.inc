// POSIX and scePthread semaphores as the console has them: 16 bytes in the game's own memory, no object of ours behind
// them. Games carry copies of parts of libkernel (static libraries of their SDK, or put in to run on older firmware)
// that fill in and count these fields themselves and then call the system's sem_wait or _umtx_op on them; the layout is
// what such a copy writes and FreeBSD's. Who waits is kept here by the address, so nothing is touched after a semaphore
// may be gone: whoever takes a posted token may destroy it before sem_post has returned.
struct PthreadSem {
    static constexpr u16 Magic = 0x736d; // "ms"
    static constexpr u16 NoId = 0xffff;
    static constexpr u32 Named = 2;
    u16 magic;
    u16 id;
    u32 has_waiters;
    s32 value;
    u32 flags;

    bool Valid() const {
        return magic == Magic;
    }
};
static_assert(sizeof(PthreadSem) == 16);

struct PthreadSemWaiters {
    std::mutex mutex;
    std::list<std::pair<const s32*, Pthread*>> list; // the semaphore's count, who waits for it
};

static PthreadSemWaiters& WaitersOf(const s32* count) {
    static std::array<PthreadSemWaiters, 256> all;
    const u64 a = reinterpret_cast<u64>(count) >> 2;
    return all[(a ^ (a >> 8) ^ (a >> 16)) & 255];
}

class ScopedPthreadCritical {
public:
    explicit ScopedPthreadCritical(Pthread* thread_) : thread{thread_} {
        if (thread != nullptr) {
            thread->critical_count.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    ~ScopedPthreadCritical() {
        if (thread == nullptr) {
            return;
        }
        const int previous = thread->critical_count.fetch_sub(1, std::memory_order_acq_rel);
        ASSERT(previous > 0);
        if (previous == 1) {
            PthreadCancelInterrupt();
        }
    }

private:
    Pthread* thread;
};

static bool PthreadSemTryAcquire(s32* count) {
    std::atomic_ref<s32> ref{*count};
    s32 value = ref.load(std::memory_order_acquire);
    while (value > 0) {
        if (ref.compare_exchange_weak(value, value - 1, std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

static void PthreadSemWake(const s32* count) {
    auto& waiters = WaitersOf(count);
    std::scoped_lock lock{waiters.mutex};
    // libkernel wakes every waiter after incrementing the value. Only waiters that win the
    // value CAS return; the rest publish themselves again and continue waiting.
    std::erase_if(waiters.list, [count](const auto& w) {
        if (w.first != count) {
            return false;
        }
        w.second->Wake();
        return true;
    });
}

// Sleeps until somebody wakes this count's waiters. With take, a token that is there is taken instead of sleeping;
// without, it is only looked at (the kernel's part alone, _umtx_op).
enum class SemSleep { Token, Woken, TimedOut };
template <typename SleepFn>
static SemSleep PthreadSemSleep(s32* count, u32* has_waiters, bool take, SleepFn&& sleep) {
    ASSERT_MSG(g_curthread != nullptr, "POSIX semaphore wait requires a guest pthread");
    PthreadTestCancel();
    Pthread* curthread = g_curthread;
    auto& waiters = WaitersOf(count);
    const std::pair<const s32*, Pthread*> me{count, curthread};

    bool cancel_before_wait = false;
    {
        ScopedPthreadCritical critical{curthread};
        std::scoped_lock lock{waiters.mutex};
        // Published before the count is looked at again: a copy of sem_post in the game reads it after counting up.
        std::atomic_ref<u32>{*has_waiters}.store(1, std::memory_order_seq_cst);
        if (take ? PthreadSemTryAcquire(count)
                 : std::atomic_ref<s32>{*count}.load(std::memory_order_seq_cst) > 0) {
            return SemSleep::Token;
        }

        // This is the host equivalent of entering a cancellation-point umtx wait. Resetting
        // the predicate and publishing the waiter are serialized with sem_post.
        curthread->CancelPoint() = true;
        curthread->ClearWake();
        if (curthread->ShouldCancel()) {
            curthread->CancelPoint() = false;
            cancel_before_wait = true;
        } else {
            waiters.list.push_back(me);
        }
    }
    if (cancel_before_wait) {
        PthreadTestCancel();
    }

    const bool woke = sleep(curthread);

    {
        ScopedPthreadCritical critical{curthread};
        std::scoped_lock lock{waiters.mutex};
        waiters.list.remove(me);
        curthread->CancelPoint() = false;
    }
    return woke ? SemSleep::Woken : SemSleep::TimedOut;
}

static s32 PthreadSemWait(PthreadSem* sem, const OrbisKernelTimespec* abstime, u64 usec = 0) {
    const bool is_reltime = abstime == THR_RELTIME;
    auto reltime_deadline = std::chrono::steady_clock::time_point{};
    bool first_sleep = true;

    for (;;) {
        // libkernel checks and decrements the value before validating a timeout.
        if (PthreadSemTryAcquire(&sem->value)) {
            return 0;
        }
        if (!is_reltime && abstime != nullptr &&
            (abstime->tv_nsec < 0 || abstime->tv_nsec >= 1'000'000'000)) {
            *__Error() = POSIX_EINVAL;
            return -1;
        }

        const SemSleep slept = PthreadSemSleep(
            &sem->value, &sem->has_waiters, true, [&](Pthread* curthread) {
                if (!is_reltime) {
                    return curthread->Sleep(abstime, 0, ClockId::Realtime);
                }
                const auto now = std::chrono::steady_clock::now();
                if (first_sleep) {
                    const auto max_relative =
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::time_point::max() - now)
                            .count();
                    reltime_deadline = usec > static_cast<u64>(max_relative)
                                           ? std::chrono::steady_clock::time_point::max()
                                           : now + std::chrono::microseconds(usec);
                    first_sleep = false;
                    return curthread->Sleep(THR_RELTIME, usec);
                }
                if (now >= reltime_deadline) {
                    return false;
                }
                const auto remaining =
                    std::chrono::ceil<std::chrono::microseconds>(reltime_deadline - now);
                return curthread->Sleep(THR_RELTIME, static_cast<u64>(remaining.count()));
            });

        // A post racing the timeout wins if its token is still available, as in libkernel's
        // value recheck after _umtx_op returns.
        if (slept == SemSleep::Token || PthreadSemTryAcquire(&sem->value)) {
            return 0;
        }
        PthreadTestCancel();
        if (slept == SemSleep::TimedOut) {
            *__Error() = POSIX_ETIMEDOUT;
            return -1;
        }
    }
}

// The kernel's side of semaphores, for games that carry the rest of them. object: {has_waiters, count, flags}.
s32 PS4_SYSV_ABI posix__umtx_op(void* object, s32 op, u64 /*val*/, void* /*uaddr*/, void* uaddr2) {
    constexpr s32 SemWaitOp = 19, SemWakeOp = 20;
    auto* const words = static_cast<u32*>(object);
    if (words != nullptr && op == SemWakeOp) {
        PthreadSemWake(reinterpret_cast<s32*>(words + 1));
        return 0;
    }
    if (words == nullptr || op != SemWaitOp) {
        LOG_ERROR(Lib_Kernel, "_umtx_op {} is not there", op);
        *__Error() = POSIX_EINVAL;
        return -1;
    }
    const auto* const timeout = static_cast<const OrbisKernelTimespec*>(uaddr2); // from now on, not a time of day
    if (timeout != nullptr && (timeout->tv_sec < 0 || timeout->tv_nsec < 0 || timeout->tv_nsec >= 1'000'000'000)) {
        *__Error() = POSIX_EINVAL;
        return -1;
    }
    const SemSleep slept = PthreadSemSleep(
        reinterpret_cast<s32*>(words + 1), words, false, [&](Pthread* curthread) {
            if (timeout == nullptr) {
                return curthread->Sleep(nullptr, 0);
            }
            const u64 seconds = std::min<u64>(timeout->tv_sec, 1'000'000'000);
            return curthread->Sleep(THR_RELTIME, seconds * 1'000'000 + (timeout->tv_nsec + 999) / 1000);
        });
    if (slept == SemSleep::TimedOut) {
        *__Error() = POSIX_ETIMEDOUT;
        return -1;
    }
    return 0;
}
