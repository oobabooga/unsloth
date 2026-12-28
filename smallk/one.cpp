#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int c0, char ** v) {
    if (c0 > 1) ggml_backend_load_all_from_path(v[1]); else ggml_backend_load_all();
    ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr); int nt = c0 > 2 ? (v[2][1] ? (v[2][0] - 48)*10 + v[2][1] - 48 : v[2][0] - 48) : 8;
    auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(b)), "ggml_backend_set_n_threads"); fn(b, nt);
    for (int k : {1, 2}) for (int m : {1, 3, 16}) for (int n : {1, 7, 3072}) for (int r = 0; r < 3; r++) {
        ggml_init_params p = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true }; ggml_context * c = ggml_init(p); int bad = 0;
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m), * y = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n), * z = ggml_mul_mat(c, x, y); ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, z);
        ggml_backend_buffer_t u = ggml_backend_alloc_ctx_tensors(c, b); std::vector<float> a(k*m), d(k*n), o(m*n); for (int i = 0; i < k*m; i++) a[i] = i + 1; for (int i = 0; i < k*n; i++) d[i] = i%50*0.5f - 3;
        ggml_backend_tensor_set(x, a.data(), 0, a.size()*4); ggml_backend_tensor_set(y, d.data(), 0, d.size()*4); fprintf(stderr, "k %d m %d n %d ", k, m, n); ggml_backend_graph_compute(b, g); ggml_backend_tensor_get(z, o.data(), 0, o.size()*4);
        for (int i = 0; i < m*n; i++) { float w = 0; for (int q = 0; q < k; q++) w += a[i % m*k + q]*d[i / m*k + q]; bad += o[i] != w; } ggml_backend_buffer_free(u); ggml_free(c); fprintf(stderr, "wrong %d\n", bad);
    }
}
