# instr_v3.py TREE (test only): GGML_VK_TEST_MAX_WG lowers the x limit, GGML_VK_TEST_SEL counts the dispatches of each rms_norm.comp variant
import sys
T=sys.argv[1]+'/ggml/src/ggml-vulkan/'
def sub(f,a,b):
    t=open(T+f).read(); assert t.count(a)==1,(f,a,t.count(a)); open(T+f,'w').write(t.replace(a,b))
sub('ggml-vulkan.cpp','        device->properties = props2.properties;\n','''        device->properties = props2.properties;
        if (const char * e = getenv("GGML_VK_TEST_MAX_WG")) {
            { auto & v = device->properties.limits.maxComputeWorkGroupCount[0]; v = std::min(v, (uint32_t) strtoul(e, nullptr, 10)); }
        }
        fprintf(stderr, "ggml_vulkan: TEST %s x limit %u\\n", device->properties.deviceName.data(), device->properties.limits.maxComputeWorkGroupCount[0]);
''')
sub('ggml-vulkan-common.h','inline void ggml_vk_dispatch_pipeline_impl(','void ggml_vk_test_sel(const std::string & name, const char * recipe, uint32_t x);\nvoid ggml_vk_test_alias(const std::string & name, const char * recipe);\n\ninline void ggml_vk_dispatch_pipeline_impl(')
sub('ggml-vulkan-common.h','    GGML_ASSERT(wg0 <= ctx->device->properties.limits.maxComputeWorkGroupCount[0] &&\n','    ggml_vk_test_sel(pipeline->name, pipeline->shader_data, wg0);\n    GGML_ASSERT(wg0 <= ctx->device->properties.limits.maxComputeWorkGroupCount[0] &&\n')
sub('ggml-vulkan.cpp','    GGML_ASSERT(base->compiled);\n    vk_pipeline pipeline = std::make_shared<vk_pipeline_struct>();\n','    GGML_ASSERT(base->compiled);\n    ggml_vk_test_alias(name, base->shader_data);\n    vk_pipeline pipeline = std::make_shared<vk_pipeline_struct>();\n')
open(T+'ggml-vulkan.cpp','a').write(r'''
#include <map>
#include <mutex>
struct ggml_vk_test_log {
    std::map<std::string, std::string> alias; std::map<std::string, std::pair<uint64_t, uint32_t>> n; std::mutex mu;
    ~ggml_vk_test_log() {
        if (!getenv("GGML_VK_TEST_SEL")) { return; }
        uint64_t rows = 0, orig = 0;
        for (auto & [k, v] : n) { (k.find("_rows") != std::string::npos ? rows : orig) += v.first; fprintf(stderr, "SEL %s n %llu max x %u\n", k.c_str(), (unsigned long long) v.first, v.second); }
        fprintf(stderr, "SELSUM original %llu rows variant %llu\n", (unsigned long long) orig, (unsigned long long) rows);
    }
};
static ggml_vk_test_log & ggml_vk_test_get() { static ggml_vk_test_log l; return l; }
void ggml_vk_test_alias(const std::string & name, const char * recipe) { auto & l = ggml_vk_test_get(); std::lock_guard<std::mutex> g(l.mu); l.alias[name] = recipe ? recipe : ""; }
void ggml_vk_test_sel(const std::string & name, const char * recipe, uint32_t x) {
    auto & l = ggml_vk_test_get(); std::lock_guard<std::mutex> g(l.mu);
    std::string r = recipe ? recipe : l.alias[name]; const bool epi = !recipe;
    r = r.substr(0, r.find('\n'));
    if (r.find(" rms_norm.comp ") == std::string::npos) { return; }
    auto & v = l.n[r.substr(0, r.find(' ')) + (epi ? "+epilogue" : "")]; v.first++; v.second = std::max(v.second, x);
}
''')
