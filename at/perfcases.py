# SPDX-License-Identifier: AGPL-3.0-only
# adds the timing cases of this job in front of the perf list (only with AT_PERF=1): masked prompts, 512 queries, 8K and 32K cells
import sys
p = sys.argv[1]; t = open(p, encoding="utf-8").read()
a = "void add_perf_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {\n"
assert t.count(a) == 1
t = t.replace(a, a + """    if (std::getenv("AT_PERF")) {
        struct at_case { int64_t hs, nh, gqa; ggml_type type; };
        for (const at_case & c : { at_case{64, 16, 1, GGML_TYPE_F16}, {128, 32, 1, GGML_TYPE_F16}, {128, 32, 1, GGML_TYPE_Q8_0}, {256, 8, 1, GGML_TYPE_F16}, {512, 2, 8, GGML_TYPE_F16}, {512, 2, 8, GGML_TYPE_Q8_0}, {256, 2, 4, GGML_TYPE_F16} }) {
            for (int64_t kv : { 8192, 32768 }) {
                for (int64_t nb : { 512, 4 }) {
                    test_cases.emplace_back(new test_flash_attn_ext(c.hs, c.hs, c.nh, {c.gqa, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, c.type, c.type, {0, 2, 1, 3}, false));
                }
            }
        }
        return;
    }
""")
open(p, "w", encoding="utf-8").write(t)
