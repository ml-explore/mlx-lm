
#include <cuda/atomic>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                  \
  do {                                                                                         \
    cudaError_t e = (x);                                                                       \
    if (e != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
      std::exit(2);                                                                            \
    }                                                                                          \
  } while (0)

enum Test { MP = 0, SB = 1, LB = 2 };
enum Variant { RELAXED = 0, PLAIN = 1, FENCE_BLOCK = 2, FENCE_DEVICE = 3, ORDERED = 4 };
static const char* TEST_NAMES[] = {"MP", "SB", "LB"};
static const char* VAR_NAMES[] = {"relaxed", "plain", "fence_block", "fence_device", "ordered"};

using Ref = cuda::atomic_ref<int, cuda::thread_scope_device>;
constexpr int STRIDE = 64;
constexpr int Y_OFF = 32;
constexpr long SPIN_LIMIT = 1L << 22;

__device__ __forceinline__ void cbar() { asm volatile("" ::: "memory"); }

template <int V>
__device__ __forceinline__ void mid_fence() {
  cbar();
  if (V == FENCE_BLOCK) cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_block);
  if (V == FENCE_DEVICE) cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
  cbar();
}

template <int T, int V>
__device__ __forceinline__ void st(int* p, bool second) {
  if (V == PLAIN) { *p = 1; return; }
  cuda::memory_order o = cuda::memory_order_relaxed;
  if (V == ORDERED && T == SB) o = cuda::memory_order_seq_cst;
  if (V == ORDERED && T != SB && second) o = cuda::memory_order_release;
  Ref(*p).store(1, o);
}

template <int T, int V>
__device__ __forceinline__ int ld(int* p, bool first) {
  if (V == PLAIN) { cbar(); int v = *p; cbar(); return v; }
  cuda::memory_order o = cuda::memory_order_relaxed;
  if (V == ORDERED && T == SB) o = cuda::memory_order_seq_cst;
  if (V == ORDERED && T != SB && first) o = cuda::memory_order_acquire;
  return Ref(*p).load(o);
}

template <int T, int V>
__global__ void litmus(int* loc, const int* perm, int* sync, int* res, int* invalid, int n, int* stress,
                       int stress_words, unsigned seed) {
  int b = blockIdx.x;
  // Blocks past the first 2n only generate memory traffic to stress the caches
  if (b >= 2 * n) {
    unsigned h = seed ^ (b * 0x9E3779B9u) ^ (threadIdx.x * 0x85EBCA6Bu);
    for (int i = 0; i < 256; i++) {
      h ^= h << 13; h ^= h >> 17; h ^= h << 5;
      int w = (int)(h % (unsigned)stress_words);
      stress[w] = stress[w] + 1;
    }
    return;
  }
  if (threadIdx.x != 0) return;
  int inst = b % n, role = b / n;
  int* x = loc + (size_t)perm[inst] * STRIDE;
  int* y = x + Y_OFF;

  int warm = 0;
  if (V == PLAIN) {
    if (T == MP && role == 1) warm = *x;
    if (T == SB && role == 0) warm = *y;
    if (T == SB && role == 1) warm = *x;
    cbar();
  }

  // Wait until both blocks of this instance are running so the test is concurrent
  Ref s(sync[inst]);
  s.fetch_add(1, cuda::memory_order_relaxed);
  long spins = 0;
  while (s.load(cuda::memory_order_relaxed) < 2 && ++spins < SPIN_LIMIT) {
  }
  if (spins >= SPIN_LIMIT) {
    invalid[inst] = 1;
    return;
  }

  auto load = [&](int* p, bool first) -> int { return ld<T, V>(p, first); };

  if (T == MP) {
    if (role == 0) { st<T, V>(x, false); mid_fence<V>(); st<T, V>(y, true); }
    else {
      int r0 = load(y, true);
      mid_fence<V>();
      int r1 = load(x, false);
      res[2 * inst] = r0;
      res[2 * inst + 1] = r1;
    }
  } else if (T == SB) {
    if (role == 0) { st<T, V>(x, false); mid_fence<V>(); res[2 * inst] = load(y, true); }
    else { st<T, V>(y, false); mid_fence<V>(); res[2 * inst + 1] = load(x, true); }
  } else {
    if (role == 0) { int r0 = load(x, true); mid_fence<V>(); st<T, V>(y, true); res[2 * inst] = r0; }
    else { int r1 = load(y, true); mid_fence<V>(); st<T, V>(x, true); res[2 * inst + 1] = r1; }
  }
  if (V == PLAIN && warm == 12345) res[0] = warm;
}

typedef void (*Kernel)(int*, const int*, int*, int*, int*, int, int*, int, unsigned);

template <int T>
Kernel pick(int v) {
  switch (v) {
    case RELAXED: return litmus<T, RELAXED>;
    case PLAIN: return litmus<T, PLAIN>;
    case FENCE_BLOCK: return litmus<T, FENCE_BLOCK>;
    case FENCE_DEVICE: return litmus<T, FENCE_DEVICE>;
    default: return litmus<T, ORDERED>;
  }
}

Kernel kernel_for(int t, int v) {
  if (t == MP) {
    return pick<MP>(v);
  }
  if (t == SB) {
    return pick<SB>(v);
  }
  return pick<LB>(v);
}

bool model_forbids(int v) { return v == FENCE_DEVICE || v == ORDERED; }

int main(int argc, char** argv) {
  int iters = 2000, n = 1024, stress_blocks = 128;
  std::string csv = "litmus.csv";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--inst" && i + 1 < argc) n = std::atoi(argv[++i]);
    else if (a == "--stress" && i + 1 < argc) stress_blocks = std::atoi(argv[++i]);
    else if (a == "--csv" && i + 1 < argc) csv = argv[++i];
  }
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s (sm_%d%d, %d SMs); %d instances x %d iterations per test, %d stress blocks\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, n, iters, stress_blocks);

  const int stress_words = 1 << 20;
  int *loc, *perm_d, *sync, *res, *invalid, *stress;
  CK(cudaMalloc(&loc, (size_t)n * STRIDE * sizeof(int)));
  CK(cudaMalloc(&perm_d, n * sizeof(int)));
  CK(cudaMalloc(&sync, n * sizeof(int)));
  CK(cudaMalloc(&res, 2 * n * sizeof(int)));
  CK(cudaMalloc(&invalid, n * sizeof(int)));
  CK(cudaMalloc(&stress, stress_words * sizeof(int)));
  CK(cudaMemset(stress, 0, stress_words * sizeof(int)));

  std::vector<int> perm(n), h_res(2 * n), h_inv(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937 rng(12345);

  FILE* out = std::fopen(csv.c_str(), "w");
  std::fprintf(out, "device,test,variant,valid,invalid,r00,r01,r10,r11,weak,weak_rate,model_forbids_weak\n");
  std::printf("\n%-4s %-13s %10s %8s %10s %10s %10s %10s %10s  %s\n", "test", "variant", "valid", "invalid",
              "(0,0)", "(0,1)", "(1,0)", "(1,1)", "weak", "verdict");
  int violations = 0;
  // Run every test and variant, counting how often the weak outcome appears
  for (int t = 0; t < 3; t++)
    for (int v = 0; v < 5; v++) {
      long long cnt[4] = {0, 0, 0, 0}, inval = 0, other = 0;
      Kernel k = kernel_for(t, v);
      for (int it = 0; it < iters; it++) {
        std::shuffle(perm.begin(), perm.end(), rng);
        CK(cudaMemcpy(perm_d, perm.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(loc, 0, (size_t)n * STRIDE * sizeof(int)));
        CK(cudaMemset(sync, 0, n * sizeof(int)));
        CK(cudaMemset(res, 0xFF, 2 * n * sizeof(int)));
        CK(cudaMemset(invalid, 0, n * sizeof(int)));
        k<<<2 * n + stress_blocks, 64>>>(loc, perm_d, sync, res, invalid, n, stress, stress_words, (unsigned)rng());
        CK(cudaGetLastError());
        CK(cudaMemcpy(h_res.data(), res, 2 * n * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_inv.data(), invalid, n * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) {
          int r0 = h_res[2 * i], r1 = h_res[2 * i + 1];
          if (h_inv[i] || r0 < 0 || r1 < 0) { inval++; continue; }
          if (r0 > 1 || r1 > 1) { other++; continue; }
          cnt[r0 * 2 + r1]++;
        }
      }
      long long valid = cnt[0] + cnt[1] + cnt[2] + cnt[3];
      long long weak = cnt[3];
      if (t == MP) {
        weak = cnt[2];
      } else if (t == SB) {
        weak = cnt[0];
      }
      bool forbids = model_forbids(v);
      bool viol = forbids && weak > 0;
      violations += viol;
      const char* verdict = "ok";
      if (viol) {
        verdict = "VIOLATION";
      }
      std::printf("%-4s %-13s %10lld %8lld %10lld %10lld %10lld %10lld %10lld  %s\n", TEST_NAMES[t], VAR_NAMES[v],
                  valid, inval + other, cnt[0], cnt[1], cnt[2], cnt[3], weak, verdict);
      std::fprintf(out, "%s,%s,%s,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%.3e,%d\n", prop.name, TEST_NAMES[t],
                   VAR_NAMES[v], valid, inval + other, cnt[0], cnt[1], cnt[2], cnt[3], weak,
                   (double)weak / valid, forbids);
    }
  std::fclose(out);
  return violations > 0;
}
