// flash attention with a causal mask: the value of a masked token must not change any bit of the rows that cannot see it

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_PAST = 100;
static constexpr int64_t N_KV   = 256;

// returns the number of tokens whose value changes an earlier row, -1 if the op is not supported
static int count_leaks(ggml_backend_t backend, int64_t n_embd_head, int64_t n_head, int64_t n_head_kv, int64_t n_tokens) {
    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd_head, n_tokens, n_head);
    ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, n_embd_head, N_KV, n_head_kv);
    ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, n_embd_head, N_KV, n_head_kv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, N_KV, n_tokens);

    ggml_tensor * out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, 1.0f/std::sqrt(float(n_embd_head)), 0.0f, 0.0f);
    if (!ggml_backend_supports_op(backend, out)) {
        return -1;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(1234);
    std::normal_distribution<float> dist;

    std::vector<float> q_data(ggml_nelements(q));
    for (float & x : q_data) {
        x = dist(rng);
    }
    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));

    std::vector<ggml_fp16_t> kv_data(ggml_nelements(k));
    for (ggml_tensor * t : { k, v }) {
        for (ggml_fp16_t & x : kv_data) {
            x = ggml_fp32_to_fp16(dist(rng));
        }
        ggml_backend_tensor_set(t, kv_data.data(), 0, ggml_nbytes(t));
    }

    std::vector<ggml_fp16_t> m_data(ggml_nelements(m));
    for (int64_t i = 0; i < n_tokens; i++) {
        for (int64_t j = 0; j < N_KV; j++) {
            m_data[i*N_KV + j] = ggml_fp32_to_fp16(j <= N_PAST + i ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(m, m_data.data(), 0, ggml_nbytes(m));

    const auto compute = [&]() {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<uint8_t> res(ggml_nbytes(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size());
        return res;
    };

    const std::vector<uint8_t> ref = compute();
    GGML_ASSERT(ref == compute());

    std::vector<ggml_fp16_t> row(n_embd_head);
    int n_leaks = 0;
    for (int64_t t = 1; t < n_tokens; t++) {
        for (int64_t h = 0; h < n_head_kv; h++) {
            for (ggml_fp16_t & x : row) {
                x = ggml_fp32_to_fp16(dist(rng));
            }
            ggml_backend_tensor_set(v, row.data(), h*v->nb[2] + (N_PAST + t)*v->nb[1], v->nb[1]);
        }
        const std::vector<uint8_t> cur = compute();
        n_leaks += memcmp(cur.data(), ref.data(), t*out->nb[2]) != 0;

        for (int64_t h = 0; h < n_head_kv; h++) {
            ggml_backend_tensor_set(v, kv_data.data() + (h*N_KV + N_PAST + t)*n_embd_head, h*v->nb[2] + (N_PAST + t)*v->nb[1], v->nb[1]);
        }
    }
    return n_leaks;
}

int main() {
    ggml_backend_load_all();

    int n_run  = 0;
    int n_fail = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            continue;
        }
        for (int64_t n_embd_head : { 64, 80, 112, 128, 256 }) {
            for (int64_t n_head_kv : { 2, 4 }) {
                for (int64_t n_tokens : { 9, 16, 32 }) {
                    const int n_leaks = count_leaks(backend.get(), n_embd_head, 16, n_head_kv, n_tokens);
                    if (n_leaks < 0) {
                        continue;
                    }
                    if (n_leaks > 0) {
                        printf("%s: head size %d, %d KV heads, %d tokens: %d later tokens change an earlier row\n", ggml_backend_dev_name(dev),
                                (int) n_embd_head, (int) n_head_kv, (int) n_tokens, n_leaks);
                    }
                    n_run++;
                    n_fail += n_leaks > 0;
                }
            }
        }
    }

    printf("%d run, %d failed\n", n_run, n_fail);
    return n_fail ? 1 : 0;
}
