// wmma_dot: does the RDNA3 / 3.5 half WMMA see an operand whose partner is exactly zero?  D += p0*q0 + p1*q1 with q1 = 0 and p1 varied.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
struct T { _Float16 p0, q0, p1, q1, d; };
__global__ void k16(const T * t, _Float16 * o) { const T x = t[blockIdx.x]; h16 a = (_Float16) 0, b = (_Float16) 0, d = x.d; a[0] = x.p0; a[1] = x.p1; b[0] = x.q0; b[1] = x.q1;
    d = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, d, 0); if (threadIdx.x == 0) o[blockIdx.x] = d[0]; }
__global__ void k32(const T * t, float * o) { const T x = t[blockIdx.x]; h16 a = (_Float16) 0, b = (_Float16) 0; f8 d = (float) x.d; a[0] = x.p0; a[1] = x.p1; b[0] = x.q0; b[1] = x.q1;
    d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, d); if (threadIdx.x == 0) o[blockIdx.x] = d[0]; }
static float u(float lo, float hi) { return lo + (hi - lo) * (rand() / (float) RAND_MAX); }
template <class O, class K> static std::vector<O> run(K k, const std::vector<T> & t) {
    const int n = t.size(); T * dt; O * dout; hipMalloc(&dt, n * sizeof(T)); hipMalloc(&dout, n * sizeof(O)); hipMemcpy(dt, t.data(), n * sizeof(T), hipMemcpyHostToDevice);
    k<<<n, 32>>>(dt, dout); std::vector<O> o(n); hipDeviceSynchronize(); hipMemcpy(o.data(), dout, n * sizeof(O), hipMemcpyDeviceToHost); hipFree(dt); hipFree(dout); return o; }
template <class O, class K> static void exp(const char * nm, K k) {
    const int n = 200000; const char * cs[] = { "p0*q0 random, d = 0", "p0*q0 random, d random", "p0 = q0 = 0, d random (odd pass)", "p1 = 0, q1 random, d random (even pass, partner cleared)" };
    for (int c = 0; c < 4; c++) for (float mag : { 0.01f, 1.0f, 30.0f, 1000.0f }) {
        std::vector<T> a(n), b(n); srand(1);
        for (int i = 0; i < n; i++) {
            const float pr = exp2f(-u(0, 20)); T t = { (_Float16) u(-3, 3), (_Float16) pr, (_Float16) 0, (_Float16) 0, (_Float16) (c ? u(-1, 1) : 0) };
            if (c == 2) t.p0 = t.q0 = 0; T s = t; if (c == 3) s.q1 = (_Float16) (mag > 1 ? u(0, 1) : u(0, mag)); else s.p1 = (_Float16) u(-mag, mag); a[i] = t; b[i] = s; }
        const auto x = run<O>(k, a), y = run<O>(k, b); int nd = 0; double mr = 0;
        for (int i = 0; i < n; i++) if (memcmp(&x[i], &y[i], sizeof(O))) { nd++; const double r = fabs((double) x[i] - (double) y[i]) / (fabs((double) x[i]) + 1e-9); if (r > mr) mr = r; }
        printf("WMMA_DOT %s | %s | partner up to %g: %d of %d differ, max relative %.2g\n", nm, cs[c], mag, nd, n, mr);
    }
}
int main() { exp<_Float16>("f16 accumulate", k16); exp<float>("f32 accumulate", k32); return 0; }
