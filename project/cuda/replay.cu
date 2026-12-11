
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "npy.h"

#ifdef __CUDACC__
#define HD __host__ __device__
#include <cuda_runtime.h>
#define CK(x)                                                                     \
  do {                                                                            \
    cudaError_t e = (x);                                                          \
    if (e != cudaSuccess) {                                                       \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
      std::exit(2);                                                               \
    }                                                                             \
  } while (0)
#else
#define HD
#endif

struct QMat {
  const uint32_t* q;
  const float* s;
  const float* b;
  int E, out, in, group, bits;
};

HD inline float deq_one(const QMat& m, int e, int o, int i) {
  int per = 32 / m.bits;
  uint32_t mask = (1u << m.bits) - 1u;
  size_t row = (size_t)e * m.out + o;
  uint32_t w = m.q[row * (m.in / per) + i / per];
  float v = (float)((w >> (m.bits * (i % per))) & mask);
  size_t g = row * (m.in / m.group) + i / m.group;
  return m.s[g] * v + m.b[g];
}

// Dot product of one quantized weight row with x, strided across lanes
template <int BITS>
HD inline float dot_qb(const QMat& m, int e, int o, const float* x, int lane, int nlanes) {
  constexpr int PER = 32 / BITS;
  constexpr uint32_t MASK = (1u << BITS) - 1u;
  size_t row = (size_t)e * m.out + o;
  const uint32_t* qr = m.q + row * (m.in / PER);
  const float* sr = m.s + row * (m.in / m.group);
  const float* br = m.b + row * (m.in / m.group);
  float acc = 0.f;
  for (int w = lane; w < m.in / PER; w += nlanes) {
    uint32_t v = qr[w];
    int i0 = w * PER;
    float sc = sr[i0 / m.group], bi = br[i0 / m.group];
    float part = 0.f, xs = 0.f;
#pragma unroll
    for (int j = 0; j < PER; j++) {
      float xv = x[i0 + j];
      part += (float)((v >> (BITS * j)) & MASK) * xv;
      xs += xv;
    }
    acc += sc * part + bi * xs;
  }
  return acc;
}

HD inline float dot_q(const QMat& m, int e, int o, const float* x, int lane, int nlanes) {
  if (m.bits == 8) {
    return dot_qb<8>(m, e, o, x, lane, nlanes);
  }
  return dot_qb<4>(m, e, o, x, lane, nlanes);
}

HD inline float swiglu(float g, float u) {
  return g / (1.f + expf(-g)) * u;
}

// Reference MoE on the CPU: SiLU(gate) * up, then down, for every (row, expert) pair
void moe_cpu(const QMat& G, const QMat& U, const QMat& D, const float* x, const int* idx,
             int rows, int topk, float* y) {
  int hidden = G.in, inter = G.out;
  std::vector<float> act(inter);
  for (int r = 0; r < rows; r++)
    for (int k = 0; k < topk; k++) {
      int e = idx[r * topk + k];
      const float* xr = x + (size_t)r * hidden;
      for (int j = 0; j < inter; j++)
        act[j] = swiglu(dot_q(G, e, j, xr, 0, 1), dot_q(U, e, j, xr, 0, 1));
      for (int o = 0; o < hidden; o++) {
        float v = dot_q(D, e, o, act.data(), 0, 1);
        y[((size_t)r * topk + k) * hidden + o] = v;
      }
    }
}

#ifdef __CUDACC__
constexpr int WARPS = 4;

__device__ inline float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// One warp per output neuron per (row, expert) pair
__global__ void k_gate_up(QMat G, QMat U, const float* x, const int* idx, int topk, float* act) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int j = blockIdx.x * WARPS + warp;
  int pair = blockIdx.y;
  if (j >= G.out) return;
  int e = idx[pair], row = pair / topk;
  const float* xr = x + (size_t)row * G.in;
  float g = warp_sum(dot_q(G, e, j, xr, lane, 32));
  float u = warp_sum(dot_q(U, e, j, xr, lane, 32));
  if (lane == 0) act[(size_t)pair * G.out + j] = swiglu(g, u);
}

__global__ void k_down(QMat D, const float* act, const int* idx, float* y) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int o = blockIdx.x * WARPS + warp;
  int pair = blockIdx.y;
  if (o >= D.out) return;
  int e = idx[pair];
  float v = warp_sum(dot_q(D, e, o, act + (size_t)pair * D.in, lane, 32));
  if (lane == 0) y[(size_t)pair * D.out + o] = v;
}

__global__ void k_dequant(QMat m, int e, float* out) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)m.out * m.in) return;
  out[t] = deq_one(m, e, (int)(t / m.in), (int)(t % m.in));
}

template <class T> T* to_dev(const Npy& a) {
  T* d;
  CK(cudaMalloc(&d, a.data.size()));
  CK(cudaMemcpy(d, a.data.data(), a.data.size(), cudaMemcpyHostToDevice));
  return d;
}
#endif

struct Meta {
  std::map<std::string, std::string> kv;
  int geti(const std::string& k) const {
    return std::stoi(kv.at(k));
  }
  std::vector<int> list(const std::string& k) const {
    std::vector<int> v;
    std::istringstream ss(kv.at(k));
    int x;
    while (ss >> x) v.push_back(x);
    return v;
  }
};

Meta read_meta(const std::string& dir) {
  Meta m;
  std::ifstream f(dir + "/meta.txt");
  std::string line;
  while (std::getline(f, line)) {
    size_t sp = line.find(' ');
    m.kv[line.substr(0, sp)] = line.substr(sp + 1);
  }
  return m;
}

double rel_err(const float* a, const float* ref, size_t n) {
  double max_err = 0;
  double max_ref = 0;
  for (size_t i = 0; i < n; i++) {
    max_err = std::fmax(max_err, std::fabs((double)a[i] - ref[i]));
    max_ref = std::fmax(max_ref, std::fabs((double)ref[i]));
  }
  return max_err / max_ref;
}

int main(int argc, char** argv) {
  std::string dir = argv[1];
  const double tol = 1e-4;
  bool cpu = argc > 2 && std::string(argv[2]) == "--cpu";
#ifndef __CUDACC__
  cpu = true;
#endif
  Meta meta = read_meta(dir);
  const int E = meta.geti("num_experts");
  const int topk = meta.geti("top_k");
  const int hidden = meta.geti("hidden");
  const int inter = meta.geti("intermediate");
  const int ref_e = meta.geti("ref_expert");
  std::map<std::string, int> pbits;
  std::map<std::string, int> pgroup;
  auto parse_pairs = [&](const std::string& key, std::map<std::string, int>& dst) {
    std::istringstream ss(meta.kv.at(key));
    std::string tok;
    while (ss >> tok) {
      size_t c = tok.find(':');
      dst[tok.substr(0, c)] = std::stoi(tok.substr(c + 1));
    }
  };
  parse_pairs("proj_bits", pbits);
  parse_pairs("proj_group", pgroup);
  std::vector<int> round_ids;
  {
    std::istringstream ss(meta.kv.at("rounds"));
    std::string tok;
    while (ss >> tok) {
      round_ids.push_back(std::stoi(tok.substr(0, tok.find(':'))));
    }
  }
  std::printf("trace %s: %d experts, top-%d, %zu rounds\n", dir.c_str(), E, topk, round_ids.size());

  int failures = 0;
  int checks = 0;
  auto report = [&](int layer, const std::string& name, double rel) {
    bool ok = rel <= tol;
    checks++;
    failures += !ok;
    const char* verdict = "FAIL";
    if (ok) {
      verdict = "ok";
    }
    std::printf("layer %-3d %-12s rel err %.2e  %s\n", layer, name.c_str(), rel, verdict);
  };

  // For each dumped layer, check dequantization, then replay every round against MLX's float32 output
  for (int L : meta.list("layers")) {
    const char* pn[3] = {"gate", "up", "down"};
    Npy q[3], s[3], b[3];
    QMat M[3];
    for (int p = 0; p < 3; p++) {
      std::string base = dir + "/weights/L" + std::to_string(L) + "_" + pn[p];
      int out = hidden;
      int in = inter;
      if (p < 2) {
        out = inter;
        in = hidden;
      }
      q[p] = load_npy(base + "_q.npy");
      s[p] = load_npy(base + "_s.npy");
      b[p] = load_npy(base + "_b.npy");
      M[p] = {q[p].as<uint32_t>(), s[p].as<float>(), b[p].as<float>(), E, out, in, pgroup[pn[p]], pbits[pn[p]]};
    }

#ifdef __CUDACC__
    QMat Md[3];
    if (!cpu) {
      for (int p = 0; p < 3; p++) {
        Md[p] = {to_dev<uint32_t>(q[p]), to_dev<float>(s[p]), to_dev<float>(b[p]),
                 E, M[p].out, M[p].in, M[p].group, M[p].bits};
      }
    }
#endif

    for (int p = 0; p < 3; p++) {
      std::string name = dir + "/weights/L" + std::to_string(L) + "_" + pn[p] + "_e" + std::to_string(ref_e);
      Npy ref = load_npy(name + "_deq.npy");
      size_t n = (size_t)M[p].out * M[p].in;
      std::vector<float> got(n);
      if (cpu) {
        for (size_t t = 0; t < n; t++) {
          got[t] = deq_one(M[p], ref_e, (int)(t / M[p].in), (int)(t % M[p].in));
        }
      }
#ifdef __CUDACC__
      else {
        float* d;
        CK(cudaMalloc(&d, n * 4));
        k_dequant<<<(unsigned)((n + 255) / 256), 256>>>(Md[p], ref_e, d);
        CK(cudaGetLastError());
        CK(cudaMemcpy(got.data(), d, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(d));
      }
#endif
      report(L, std::string("dequant ") + pn[p], rel_err(got.data(), ref.as<float>(), n));
    }

    for (int rid : round_ids) {
      std::string base = dir + "/rounds/R" + std::to_string(rid) + "_L" + std::to_string(L);
      Npy x = load_npy(base + "_x.npy");
      Npy id = load_npy(base + "_idx.npy");
      Npy y32 = load_npy(base + "_y32.npy");
      int rows = (int)x.shape[0];
      std::vector<float> y((size_t)rows * topk * hidden);
      if (cpu) {
        moe_cpu(M[0], M[1], M[2], x.as<float>(), id.as<int>(), rows, topk, y.data());
      }
#ifdef __CUDACC__
      else {
        float *dx, *dact, *dy;
        int* didx;
        CK(cudaMalloc(&dx, x.data.size()));
        CK(cudaMalloc(&didx, id.data.size()));
        CK(cudaMalloc(&dact, (size_t)rows * topk * inter * 4));
        CK(cudaMalloc(&dy, y.size() * 4));
        CK(cudaMemcpy(dx, x.data.data(), x.data.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(didx, id.data.data(), id.data.size(), cudaMemcpyHostToDevice));
        dim3 blk(32 * WARPS);
        k_gate_up<<<dim3((inter + WARPS - 1) / WARPS, rows * topk), blk>>>(Md[0], Md[1], dx, didx, topk, dact);
        k_down<<<dim3((hidden + WARPS - 1) / WARPS, rows * topk), blk>>>(Md[2], dact, didx, dy);
        CK(cudaGetLastError());
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(dx));
        CK(cudaFree(didx));
        CK(cudaFree(dact));
        CK(cudaFree(dy));
      }
#endif
      report(L, "round " + std::to_string(rid), rel_err(y.data(), y32.as<float>(), y.size()));
    }
#ifdef __CUDACC__
    if (!cpu) {
      for (int p = 0; p < 3; p++) {
        CK(cudaFree((void*)Md[p].q));
        CK(cudaFree((void*)Md[p].s));
        CK(cudaFree((void*)Md[p].b));
      }
    }
#endif
  }
  std::printf("\n%d/%d checks pass\n", checks - failures, checks);
  return failures > 0;
}
