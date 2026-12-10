#define _GNU_SOURCE
#include <dlfcn.h>
#include <sched.h>
#include <stdlib.h>
#include <unistd.h>

static long oc2_get_cap(void) {
    static long cap = -1;
    if (cap < 0) {
        const char *env = getenv("OC2_FAKE_NPROCS");
        long v = env ? strtol(env, NULL, 10) : 2;
        if (v < 1) v = 1;
        if (v > 64) v = 64;
        cap = v;
    }
    return cap;
}

long sysconf(int name) {
    static long (*real_sysconf)(int) = NULL;
    if (!real_sysconf) {
        real_sysconf = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    }
    if (name == _SC_NPROCESSORS_ONLN || name == _SC_NPROCESSORS_CONF) {
        return oc2_get_cap();
    }
    return real_sysconf ? real_sysconf(name) : -1;
}

int get_nprocs(void) {
    return (int)oc2_get_cap();
}

int get_nprocs_conf(void) {
    return (int)oc2_get_cap();
}

int sched_getaffinity(pid_t pid, size_t cpusetsize, cpu_set_t *mask) {
    static int (*real_getaff)(pid_t, size_t, cpu_set_t *) = NULL;
    if (!real_getaff) {
        real_getaff = (int (*)(pid_t, size_t, cpu_set_t *))dlsym(RTLD_NEXT, "sched_getaffinity");
    }
    int rc = real_getaff ? real_getaff(pid, cpusetsize, mask) : -1;
    if (rc == 0 && mask && cpusetsize > 0) {
        long cap = oc2_get_cap();
        int kept = 0;
        size_t max_bits = cpusetsize * 8;
        for (size_t i = 0; i < max_bits; i++) {
            if (CPU_ISSET_S(i, cpusetsize, mask)) {
                if (kept >= cap) {
                    CPU_CLR_S(i, cpusetsize, mask);
                } else {
                    kept++;
                }
            }
        }
    }
    return rc;
}
