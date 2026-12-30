# SPDX-License-Identifier: AGPL-3.0-only
# test program: AT_GRP=1 runs only cases with 4 query heads per K/V head (flat texts of AT_KV cells with values of 32*AT_SCALE, and random ones); library: AT_LOG=1 names the kernel of each launch,
# AT_FORCE_TILE=1 takes the tile kernel (FP32 total) where the matrix kernel would run. Nothing else changes.
import sys
S = sys.argv[1]
def edit(p, reps):
    t = open(p, encoding="utf-8").read()
    for a, b in reps:
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    open(p, "w", encoding="utf-8").write(t)
edit(S + "/tests/test-backend-ops/attention.cpp", [
 ('{gqa, 1}, 98304, nb, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 2, 1, 3}, false) {}', '{gqa, 1}, std::getenv("AT_KV") ? atoll(std::getenv("AT_KV")) : 98304, nb, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 2, 1, 3}, false) {}'),
 ('    if (std::getenv("AT_ERR")) {\n', '''    if (std::getenv("AT_GRP")) {
        const int64_t kv = atoll(std::getenv("AT_KV"));
        for (int64_t hs : { 64, 128, 256 }) {
            for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                test_cases.emplace_back(new test_flash_attn_ext_large_sum(hs, 4, 512, type));
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 2, 1, 3}, false));
            }
        }
        return;
    }
    if (std::getenv("AT_ERR")) {\n''')])
edit(S + "/ggml/src/ggml-cuda/fattn.cu", [
 ("static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {\n", "static best_fattn_kernel at_best_fattn_kernel(const int device, const ggml_tensor * dst) {\n"),
 ("    const auto kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);\n", '''    const auto kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    if (getenv("AT_LOG")) {
        static int64_t at_n[8] = {};
        const int64_t n = ++at_n[kernel == BEST_FATTN_KERNEL_MMA_F16 ? 0 : kernel == BEST_FATTN_KERNEL_TILE ? 1 : kernel == BEST_FATTN_KERNEL_VEC ? 2 : 3];
        if ((n & (n - 1)) == 0) {
            fprintf(stderr, "AT_KERNEL %s launch %d head %d n_q %d n_kv %d heads %d of %d K %s\\n", kernel == BEST_FATTN_KERNEL_MMA_F16 ? "matrix" : kernel == BEST_FATTN_KERNEL_TILE ? "tile" : kernel == BEST_FATTN_KERNEL_VEC ? "vector" : "none",
                (int) n, (int) dst->src[0]->ne[0], (int) dst->src[0]->ne[1], (int) dst->src[1]->ne[1], (int) dst->src[0]->ne[2], (int) dst->src[1]->ne[2], ggml_type_name(dst->src[1]->type));
        }
    }
''')])
p = S + "/ggml/src/ggml-cuda/fattn.cu"; t = open(p, encoding="utf-8").read(); i = t.index("static best_fattn_kernel at_best_fattn_kernel("); j = t.index("\n}\n", i) + 3
t = t[:j] + '''
static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    static const bool force_tile = getenv("AT_FORCE_TILE") != nullptr;
    const best_fattn_kernel kernel = at_best_fattn_kernel(device, dst);
    return force_tile && kernel == BEST_FATTN_KERNEL_MMA_F16 ? BEST_FATTN_KERNEL_TILE : kernel;
}
''' + t[j:]; open(p, "w", encoding="utf-8").write(t)
