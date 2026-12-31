s32 PS4_SYSV_ABI posix_sem_init(PthreadSem* sem, s32 pshared, u32 value) {
    if (sem == nullptr || value > ORBIS_KERNEL_SEM_VALUE_MAX) {
        *__Error() = POSIX_EINVAL;
        return -1;
    }
    *sem = PthreadSem{PthreadSem::Magic, PthreadSem::NoId, 0, static_cast<s32>(value), pshared != 0};
    return 0;
}

static bool CheckSem(const PthreadSem* sem) {
    if (sem != nullptr && sem->Valid()) {
        return true;
    }
    *__Error() = POSIX_EINVAL;
    return false;
}

s32 PS4_SYSV_ABI posix_sem_destroy(PthreadSem* sem) {
    if (!CheckSem(sem)) {
        return -1;
    }
    if (sem->flags & PthreadSem::Named) {
        *__Error() = POSIX_EINVAL;
        return -1;
    }
    sem->magic = 0;
    return 0;
}

s32 PS4_SYSV_ABI posix_sem_wait(PthreadSem* sem) {
    return CheckSem(sem) ? PthreadSemWait(sem, nullptr) : -1;
}

s32 PS4_SYSV_ABI posix_sem_trywait(PthreadSem* sem) {
    if (!CheckSem(sem)) {
        return -1;
    }
    if (!PthreadSemTryAcquire(&sem->value)) {
        *__Error() = POSIX_EAGAIN;
        return -1;
    }
    return 0;
}

s32 PS4_SYSV_ABI posix_sem_timedwait(PthreadSem* sem, const OrbisKernelTimespec* t) {
    return CheckSem(sem) ? PthreadSemWait(sem, t) : -1;
}

s32 PS4_SYSV_ABI posix_sem_reltimedwait_np(PthreadSem* sem, u32 usec) {
    return CheckSem(sem) ? PthreadSemWait(sem, THR_RELTIME, usec) : -1;
}

s32 PS4_SYSV_ABI posix_sem_post(PthreadSem* sem) {
    if (!CheckSem(sem)) {
        return -1;
    }
    ScopedPthreadCritical critical{g_curthread};
    s32* const count = &sem->value;
    // Atomically check for overflow and increment in one step.
    std::atomic_ref<s32> value{*count};
    s32 current = value.load();
    do {
        if (current == ORBIS_KERNEL_SEM_VALUE_MAX) {
            *__Error() = POSIX_EOVERFLOW;
            return -1;
        }
    } while (!value.compare_exchange_weak(current, current + 1));
    // From here on the semaphore may be gone.
    PthreadSemWake(count);
    return 0;
}

s32 PS4_SYSV_ABI posix_sem_getvalue(PthreadSem* sem, s32* sval) {
    if (!CheckSem(sem)) {
        return -1;
    }
    if (sval) {
        *sval = std::atomic_ref<s32>{sem->value}.load();
    }
    return 0;
}

