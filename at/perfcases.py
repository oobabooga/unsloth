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

# the error of each case against the CPU (FP32 sums), with fixed random numbers (AT_SEED): AT_ERR=1 prints it and runs its own cases.
# AT_SCALE: the flat cases with values of 32*AT_SCALE, so the total can stay below 65,504
t = open(p, encoding="utf-8").read()
def r(a, b):
    global t
    assert t.count(a) == 1, a
    t = t.replace(a, b)
r("void add_eval_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {\n", """void add_eval_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {
    if (std::getenv("AT_ERR")) {
        for (int64_t kv : { 1024, 8192, 32768 }) {
            for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, {8, 1}, kv, 64, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 2, 1, 3}, false));
            }
            for (int64_t hs : { 40, 64, 72, 128, 256 }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {1, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
            }
        }
        for (int64_t hs : { 40, 64, 72, 128, 256 }) {
            test_cases.emplace_back(new test_flash_attn_ext_large_sum(hs, 1, 512));
        }
        test_cases.emplace_back(new test_flash_attn_ext_large_sum(512, 8, 64));
        test_cases.emplace_back(new test_flash_attn_ext_large_sum(512, 8, 64, GGML_TYPE_Q8_0));
        return;
    }
""")
r("            std::vector<float> row(p->ne[0], 0.0f);\n            for (size_t i = 0; name[0] == 'v' && i < row.size(); ++i) {\n                row[i] = i % 3 == 0 ? 32.0f : i % 3 == 1 ? -32.0f : 1.0f;\n",
  "            std::vector<float> row(p->ne[0], 0.0f);\n            const float at_scale = std::getenv(\"AT_SCALE\") ? (float) atof(std::getenv(\"AT_SCALE\")) : 1.0f;\n            for (size_t i = 0; name[0] == 'v' && i < row.size(); ++i) {\n                row[i] = at_scale*(i % 3 == 0 ? 32.0f : i % 3 == 1 ? -32.0f : 1.0f);\n")
open(p, "w", encoding="utf-8").write(t)
p = p.replace("attention.cpp", "common.cpp"); t = open(p, encoding="utf-8").read()
r("        if (err > ud->tc->max_err(ud->backend1)) {\n", "        if (std::getenv(\"AT_ERR\")) { printf(\"AT_ERR %s %.6e \", ggml_op_desc(t1), err); }\n        if (err > ud->tc->max_err(ud->backend1)) {\n")
r("thread_local std::default_random_engine gen(std::random_device{}());\n            std::uniform_real_distribution<float> distribution(min, max);",
  "std::default_random_engine gen(std::getenv(\"AT_SEED\") ? (unsigned) (atoi(std::getenv(\"AT_SEED\")) + std::hash<std::string>{}(tensor->name) + start) : std::random_device{}());\n            std::uniform_real_distribution<float> distribution(min, max);")
open(p, "w", encoding="utf-8").write(t)

# timing cases of the matrix kernel: prompts with 4 query heads per K/V head
t = open(sys.argv[1], encoding="utf-8").read()
r("    if (std::getenv(\"AT_PERF\")) {\n", """    if (std::getenv("AT_PERFG")) {
        for (int64_t kv : { 2048, 8192, 32768, 65536, 98304 }) {
            for (int64_t hs : { 64, 128, 256 }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
            }
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {4, 1}, kv, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
            test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, {16, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
        }
        return;
    }
    if (std::getenv("AT_PERF")) {\n""")
open(sys.argv[1], "w", encoding="utf-8").write(t)
