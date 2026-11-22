// POOT-1394 probe: HSA pools, GPU read bandwidth by memory kind, pin cost, DMA load paths.
// Build: see run.sh. Standalone C against libhsa-runtime64; no poot code involved.
#define _GNU_SOURCE
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { const char *m_ = 0; hsa_status_string(s_, &m_); fprintf(stderr, "FAIL %s:%d %s -> 0x%x %s\n", __FILE__, __LINE__, #x, s_, m_ ? m_ : ""); exit(2);} } while (0)
static const double GIB = 1073741824.0;
static hsa_agent_t gpu, cpu;
static hsa_amd_memory_pool_t gpu_coarse, cpu_fine, cpu_coarse, kernarg_pool, gpu_fine;
static int have_gpu_fine = 0;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double mem_avail_gib(void) { FILE *f = fopen("/proc/meminfo", "r"); char l[256]; double v = 0; while (fgets(l, sizeof l, f)) { unsigned long k; if (sscanf(l, "MemAvailable: %lu kB", &k) == 1) v = k / 1048576.0; } fclose(f); return v; }

static double gtt_used_gib(void) { for (int i = 0; i < 4; i++) { char p[128]; snprintf(p, sizeof p, "/sys/class/drm/card%d/device/mem_info_gtt_used", i); FILE *f = fopen(p, "r"); if (!f) continue; unsigned long v = 0; if (fscanf(f, "%lu", &v) != 1) v = 0; fclose(f); return v / 1073741824.0; } return -1; }
static hsa_status_t agent_cb(hsa_agent_t a, void *d) { (void)d; hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t); if (t == HSA_DEVICE_TYPE_GPU) gpu = a; else if (t == HSA_DEVICE_TYPE_CPU) cpu = a; return HSA_STATUS_SUCCESS; }
typedef struct { int dump; int is_gpu; } pool_ctx;
static hsa_status_t pool_cb(hsa_amd_memory_pool_t p, void *d) {
  pool_ctx *c = d; hsa_amd_segment_t seg; uint32_t fl; size_t sz; bool alloc; hsa_amd_memory_pool_access_t acc;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SIZE, &sz);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  hsa_amd_agent_memory_pool_get_info(gpu, p, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &acc);
  if (c->dump) printf("  %s pool seg=%d flags=0x%x(%s%s%s%s) size=%.1fGiB alloc=%d gpu_access=%d\n", c->is_gpu ? "GPU" : "CPU", seg, fl,
      fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT ? "KERNARG " : "", fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED ? "FINE " : "",
      fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED ? "COARSE " : "", fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED ? "EXTFINE" : "", sz / GIB, alloc, acc);
  if (seg == HSA_AMD_SEGMENT_GLOBAL && alloc) {
    if (c->is_gpu) { if (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) gpu_coarse = p; else if (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED) { gpu_fine = p; have_gpu_fine = 1; } }
    else { if (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) kernarg_pool = p; else if (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) cpu_coarse = p; else if (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) cpu_fine = p; }
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_queue_t *q; static hsa_signal_t sig; static uint64_t kobj; static uint32_t kargsz; static void *kernarg; static unsigned *outbuf;
#define GRID (1u << 18)
static void setup_kernel(const char *hsaco) {
  FILE *f = fopen(hsaco, "rb"); if (!f) { perror(hsaco); exit(2); } fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f); void *img = malloc(n); if (fread(img, 1, n, f) != (size_t)n) exit(2); fclose(f);
  hsa_code_object_reader_t rd; CK(hsa_code_object_reader_create_from_memory(img, n, &rd));
  hsa_executable_t ex; CK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &ex));
  CK(hsa_executable_load_agent_code_object(ex, gpu, rd, NULL, NULL)); CK(hsa_executable_freeze(ex, NULL));
  hsa_executable_symbol_t sym; CK(hsa_executable_get_symbol_by_name(ex, "rd.kd", &gpu, &sym));
  CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj));
  CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kargsz));
  CK(hsa_queue_create(gpu, 1024, HSA_QUEUE_TYPE_MULTI, NULL, NULL, UINT32_MAX, UINT32_MAX, &q));
  CK(hsa_signal_create(1, 0, NULL, &sig));
  CK(hsa_amd_memory_pool_allocate(cpu_fine, 4096, 0, &kernarg)); CK(hsa_amd_agents_allow_access(1, &gpu, NULL, kernarg));
  CK(hsa_amd_memory_pool_allocate(cpu_fine, GRID * 4, 0, (void **)&outbuf)); CK(hsa_amd_agents_allow_access(1, &gpu, NULL, outbuf));
}
// One dispatch over `bytes` at agent-visible `ptr`; returns seconds. Returns <0 on timeout.
static double dispatch(void *ptr, size_t bytes) {
  struct { void *p; unsigned long n; void *out; unsigned long gs; } *ka = kernarg; memset(kernarg, 0, 4096);
  ka->p = ptr; ka->n = bytes / 16; ka->out = outbuf; ka->gs = GRID;
  hsa_signal_store_relaxed(sig, 1);
  uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1); hsa_kernel_dispatch_packet_t *pk = (hsa_kernel_dispatch_packet_t *)q->base_address + (idx & (q->size - 1));
  memset((char *)pk + 4, 0, sizeof *pk - 4); pk->setup = 1; pk->workgroup_size_x = 256; pk->workgroup_size_y = 1; pk->workgroup_size_z = 1; pk->grid_size_x = GRID; pk->grid_size_y = 1; pk->grid_size_z = 1;
  pk->kernel_object = kobj; pk->kernarg_address = kernarg; pk->completion_signal = sig;
  uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
  double t0 = now(); __atomic_store_n((uint16_t *)pk, hdr, __ATOMIC_RELEASE); hsa_signal_store_relaxed(q->doorbell_signal, idx);
  if (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 30ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED) != 0) return -1;
  return now() - t0;
}
// GPU result vs a CPU fold of the same bytes (host_view is the host address of the same memory, or NULL to skip).
static void verify(const char *tag, void *ptr, const void *host_view, size_t bytes) {
  if (!host_view) return; memset(outbuf, 0, GRID * 4); dispatch(ptr, bytes); unsigned g = 0; for (unsigned i = 0; i < GRID; i++) g ^= outbuf[i];
  unsigned c = 0; const unsigned *w = host_view; for (size_t i = 0; i < bytes / 4; i++) c ^= w[i];
  printf("%-34s verify gpu=0x%08x cpu=0x%08x %s\n", tag, g, c, g == c ? "MATCH" : "MISMATCH");
}
static void bw_report(const char *tag, void *ptr, size_t bytes, int reps) {
  dispatch(ptr, bytes); double best = 1e9, sum = 0; double all[64];
  for (int i = 0; i < reps; i++) { double t = dispatch(ptr, bytes); if (t < 0) { printf("%-34s TIMEOUT\n", tag); return; } all[i] = t; if (t < best) best = t; sum += t; }
  printf("%-34s per-rep GB/s:", tag); for (int i = 0; i < reps; i++) printf(" %.0f", bytes / all[i] / 1e9); printf("\n"); printf("%-34s size=%.2fGiB best=%.1f GB/s mean=%.1f GB/s (reps=%d, best=%.1fms)\n", tag, bytes / GIB, bytes / best / 1e9, bytes / (sum / reps) / 1e9, reps, best * 1e3);
}
static void *map_file(const char *path, size_t bytes, int prot, int populate, size_t off) {
  int fd = open(path, O_RDONLY); if (fd < 0) { perror(path); exit(2); }
  void *m = mmap(NULL, bytes, prot, MAP_PRIVATE | (populate ? MAP_POPULATE : 0), fd, off); if (m == MAP_FAILED) { perror("mmap"); exit(2); } close(fd); return m;
}
static void touch(const void *p, size_t bytes) { volatile unsigned long s = 0; for (size_t i = 0; i < bytes; i += 4096) s += ((const unsigned char *)p)[i]; (void)s; }
static void evict(const char *path) { int fd = open(path, O_RDONLY); posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: probe pools | bw <hsaco> <mode> <GiB> [file] | pin <file> <GiB> | load <file> <GiB> <mode>\n"); return 1; }
  CK(hsa_init()); CK(hsa_iterate_agents(agent_cb, NULL));
  pool_ctx c = { !strcmp(argv[1], "pools"), 0 }; CK(hsa_amd_agent_iterate_memory_pools(cpu, pool_cb, &c)); c.is_gpu = 1; CK(hsa_amd_agent_iterate_memory_pools(gpu, pool_cb, &c));
  if (c.dump) { printf("have_gpu_fine=%d\n", have_gpu_fine); return 0; }
  const char *cmd = argv[1];
  if (!strcmp(cmd, "bw")) {
    setup_kernel(argv[2]); const char *mode = argv[3]; size_t bytes = (size_t)(atof(argv[4]) * GIB); const char *file = argc > 5 ? argv[5] : NULL; void *ptr = NULL; void *hostview = NULL; double t0;
    printf("[bw %s] MemAvailable before %.1f GiB\n", mode, mem_avail_gib());
    if (!strcmp(mode, "coarse")) { CK(hsa_amd_memory_pool_allocate(gpu_coarse, bytes, 0, &ptr)); }
    else if (!strcmp(mode, "gpufine")) { CK(hsa_amd_memory_pool_allocate(gpu_fine, bytes, 0, &ptr)); }
    else if (!strcmp(mode, "cpufine")) { CK(hsa_amd_memory_pool_allocate(cpu_fine, bytes, 0, &ptr)); CK(hsa_amd_agents_allow_access(1, &gpu, NULL, ptr)); }
    else if (!strcmp(mode, "cpucoarse")) { CK(hsa_amd_memory_pool_allocate(cpu_coarse, bytes, 0, &ptr)); CK(hsa_amd_agents_allow_access(1, &gpu, NULL, ptr)); }
    else if (!strcmp(mode, "malloclock") || !strcmp(mode, "mmapanonlock")) {
      void *h = !strcmp(mode, "malloclock") ? aligned_alloc(4096, bytes) : mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      for (size_t i = 0; i < bytes / 8; i++) ((unsigned long *)h)[i] = i * 0x9e3779b97f4a7c15ul; hostview = h; t0 = now(); CK(hsa_amd_memory_lock(h, bytes, &gpu, 1, &ptr)); printf("lock %.2f GiB: %.3f s\n", bytes / GIB, now() - t0); }
    else if (!strcmp(mode, "filelock") || !strcmp(mode, "filelock_rw")) {
      void *h = map_file(file, bytes, !strcmp(mode, "filelock") ? PROT_READ : PROT_READ | PROT_WRITE, 1, 0); touch(h, bytes); hostview = h;
      t0 = now(); CK(hsa_amd_memory_lock(h, bytes, &gpu, 1, &ptr)); printf("lock mapped file %.2f GiB: %.3f s\n", bytes / GIB, now() - t0); }
    else if (!strcmp(mode, "fileraw")) { ptr = map_file(file, bytes, PROT_READ, 1, 0); touch(ptr, bytes); hostview = ptr; }  // GPU reads unregistered page-cache pages (needs XNACK/HMM)
    else if (!strcmp(mode, "mallocraw")) { ptr = aligned_alloc(4096, bytes); for (size_t i = 0; i < bytes / 8; i++) ((unsigned long *)ptr)[i] = i * 0x9e3779b97f4a7c15ul; hostview = ptr; }
    else { fprintf(stderr, "unknown mode\n"); return 2; }
    if (!strcmp(mode, "coarse") || !strcmp(mode, "gpufine")) { /* initialise from the GPU side is unnecessary: reads of untouched pages still stream */ }
    bw_report(mode, ptr, bytes, 8); verify(mode, ptr, hostview, bytes);
    printf("[bw %s] MemAvailable after %.1f GiB\n", mode, mem_avail_gib()); return 0;
  }
  if (!strcmp(cmd, "pin")) { // lock cost and memory accounting of a mapped file, no kernel
    const char *file = argv[2]; size_t bytes = (size_t)(atof(argv[3]) * GIB); double a0 = mem_avail_gib(); printf("GTT used before %.2f GiB\n", gtt_used_gib());
    double t0 = now(); void *h = map_file(file, bytes, PROT_READ, 1, 0); touch(h, bytes); printf("map+populate %.2f GiB: %.2f s, MemAvailable %.1f -> %.1f\n", bytes / GIB, now() - t0, a0, mem_avail_gib());
    void *ptr = NULL; t0 = now(); hsa_status_t s = hsa_amd_memory_lock(h, bytes, &gpu, 1, &ptr); printf("lock: status=0x%x %.3f s, MemAvailable %.1f, GTT used %.2f GiB\n", s, now() - t0, mem_avail_gib(), gtt_used_gib());
    if (s == HSA_STATUS_SUCCESS) { t0 = now(); CK(hsa_amd_memory_unlock(h)); printf("unlock: %.3f s, MemAvailable %.1f\n", now() - t0, mem_avail_gib()); } return 0;
  }
  if (!strcmp(cmd, "load")) { // file -> coarse GPU buffer, the load-path candidates
    const char *file = argv[2]; size_t bytes = (size_t)(atof(argv[3]) * GIB); const char *mode = argv[4]; void *dst; CK(hsa_amd_memory_pool_allocate(gpu_coarse, bytes, 0, &dst));
    hsa_signal_t s; CK(hsa_signal_create(1, 0, NULL, &s)); double t0 = now();
    if (!strcmp(mode, "ring")) { // today's path: memcpy mapped pages into a pinned ring of staging buffers, DMA each into the coarse buffer
      void *m = map_file(file, bytes, PROT_READ, 0, 0); size_t chunk = 16u << 20; enum { N = 4 }; void *stg[N], *stga[N]; hsa_signal_t sg[N];
      for (int i = 0; i < N; i++) { stg[i] = aligned_alloc(4096, chunk); memset(stg[i], 0, chunk); CK(hsa_amd_memory_lock(stg[i], chunk, &gpu, 1, &stga[i])); CK(hsa_signal_create(0, 0, NULL, &sg[i])); }
      size_t i = 0; for (size_t off = 0; off < bytes; off += chunk, i++) { size_t n = bytes - off < chunk ? bytes - off : chunk; int k = i % N;
        hsa_signal_wait_scacquire(sg[k], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED); memcpy(stg[k], (char *)m + off, n);
        hsa_signal_store_relaxed(sg[k], 1); CK(hsa_amd_memory_async_copy((char *)dst + off, gpu, stga[k], cpu, n, 0, NULL, sg[k])); }
      for (int k = 0; k < N; k++) hsa_signal_wait_scacquire(sg[k], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    } else if (!strcmp(mode, "ring_pread")) { // poot today: pread (MappedFile::read_at) straight into the pinned staging slot, DMA, 4 slots of 64 MiB
      int fd = open(file, O_RDONLY); size_t chunk = 64u << 20; enum { N = 4 }; void *stg[N], *stga[N]; hsa_signal_t sg[N];
      for (int i = 0; i < N; i++) { stg[i] = aligned_alloc(4096, chunk); memset(stg[i], 0, chunk); CK(hsa_amd_memory_lock(stg[i], chunk, &gpu, 1, &stga[i])); CK(hsa_signal_create(0, 0, NULL, &sg[i])); }
      if (getenv("FADV_SEQ")) posix_fadvise(fd, 0, bytes, POSIX_FADV_SEQUENTIAL);
      if (getenv("FADV_WILLNEED")) posix_fadvise(fd, 0, bytes, POSIX_FADV_WILLNEED); // what the binder issues per span
      t0 = now(); size_t i = 0; for (size_t off = 0; off < bytes; off += chunk, i++) { size_t n = bytes - off < chunk ? bytes - off : chunk; int k = i % N;
        hsa_signal_wait_scacquire(sg[k], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED); size_t got = 0; while (got < n) { ssize_t r = pread(fd, (char *)stg[k] + got, n - got, off + got); if (r <= 0) { perror("pread"); exit(2); } got += r; }
        hsa_signal_store_relaxed(sg[k], 1); CK(hsa_amd_memory_async_copy((char *)dst + off, gpu, stga[k], cpu, n, 0, NULL, sg[k])); }
      for (int k = 0; k < N; k++) hsa_signal_wait_scacquire(sg[k], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    } else if (!strcmp(mode, "lockcopy")) { // pin the mapped file once, DMA straight from page cache
      void *m = map_file(file, bytes, PROT_READ, 1, 0); touch(m, bytes); double tl = now(); void *a; CK(hsa_amd_memory_lock(m, bytes, &gpu, 1, &a)); double tl2 = now() - tl;
      CK(hsa_amd_memory_async_copy(dst, gpu, a, cpu, bytes, 0, NULL, s)); hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED); printf("(lock part %.3f s)\n", tl2);
    } else if (!strcmp(mode, "memcpy_only")) { // CPU-only read of mapped pages: the page-cache/copy floor
      void *m = map_file(file, bytes, PROT_READ, 0, 0); void *buf = aligned_alloc(4096, 64u << 20); unsigned long sink = 0; for (size_t off = 0; off < bytes; off += 64u << 20) { size_t n = bytes - off < (64u << 20) ? bytes - off : (64u << 20); memcpy(buf, (char *)m + off, n); sink += ((unsigned char *)buf)[n - 1]; } printf("sink %lu\n", sink);
    } else { fprintf(stderr, "unknown mode\n"); return 2; }
    double t = now() - t0; printf("load %-12s %.2f GiB in %.2f s = %.2f GiB/s  (MemAvailable now %.1f)\n", mode, bytes / GIB, t, bytes / GIB / t, mem_avail_gib()); return 0;
  }
  if (!strcmp(cmd, "evict")) { evict(argv[2]); return 0; }
  return 1;
}
