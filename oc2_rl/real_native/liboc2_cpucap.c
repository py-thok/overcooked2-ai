#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static pid_t g_oc2_expected_ppid = 0;
static long g_oc2_boot_timeout_sec = 0;
static char g_oc2_ready_file[512] = {0};
static char g_oc2_kill_file[512] = {0};

static void *oc2_native_watchdog_thread(void *arg) {
    (void)arg;
    struct timespec ts_start;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);
    int boot_ok = (g_oc2_ready_file[0] == '\0' || g_oc2_boot_timeout_sec <= 0) ? 1 : 0;

    for (;;) {
        sleep(1);

        /* 1. Parent died / reparented to PID 1: self-terminate via _exit (bypasses Seccomp kill() block). */
        pid_t ppid = getppid();
        if (ppid == 1 || (g_oc2_expected_ppid > 1 && ppid != g_oc2_expected_ppid)) {
            _exit(0);
        }

        /* 2. Global emergency stop sentinel or per-worker kill flag (100% immune to Mono/Unity deadlocks). */
        if (access("/tmp/oc2_stop_all", F_OK) == 0) {
            _exit(0);
        }
        if (g_oc2_kill_file[0] != '\0' && access(g_oc2_kill_file, F_OK) == 0) {
            _exit(0);
        }

        /* 3. Pre-BepInEx boot-hang guard: if Plugin.Awake() never created ready_file within timeout, exit! */
        if (!boot_ok) {
            if (access(g_oc2_ready_file, F_OK) == 0) {
                boot_ok = 1;
            } else {
                struct timespec ts_now;
                clock_gettime(CLOCK_MONOTONIC, &ts_now);
                long elapsed = (long)(ts_now.tv_sec - ts_start.tv_sec);
                if (elapsed >= g_oc2_boot_timeout_sec) {
                    _exit(99);
                }
            }
        }
    }
    return NULL;
}

__attribute__((constructor))
static void oc2_cpucap_init(void) {
    const char *ppid_env = getenv("OC2_PARENT_PID");
    if (!ppid_env || ppid_env[0] == '\0') {
        return;
    }
    long p = strtol(ppid_env, NULL, 10);
    if (p <= 1) {
        return;
    }
    g_oc2_expected_ppid = (pid_t)p;

    const char *bt_env = getenv("OC2_BOOT_TIMEOUT_SEC");
    if (bt_env && bt_env[0] != '\0') {
        long bt = strtol(bt_env, NULL, 10);
        if (bt >= 10 && bt <= 600) {
            g_oc2_boot_timeout_sec = bt;
        }
    }
    const char *rf_env = getenv("OC2_READY_FILE");
    if (rf_env && rf_env[0] != '\0') {
        size_t n = strlen(rf_env);
        if (n < sizeof(g_oc2_ready_file)) {
            memcpy(g_oc2_ready_file, rf_env, n + 1);
        }
    }
    const char *kf_env = getenv("OC2_KILL_FILE");
    if (kf_env && kf_env[0] != '\0') {
        size_t n = strlen(kf_env);
        if (n < sizeof(g_oc2_kill_file)) {
            memcpy(g_oc2_kill_file, kf_env, n + 1);
        }
    }

    pthread_t tid;
    if (pthread_create(&tid, NULL, oc2_native_watchdog_thread, NULL) == 0) {
        pthread_detach(tid);
    }
}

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
