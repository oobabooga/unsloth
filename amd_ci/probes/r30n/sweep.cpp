// Time of the convolution kernel by strip size and by step. Test only.
#define main test_main
#include "test-vulkan-video-vae.cpp"
#undef main
int main() {
    std::mt19937 rng(7); std::normal_distribution<float> normal(0.f, 1.f); some.resize(1 << 20); for (auto& v : some) v = normal(rng);
    ggml_backend_load_all(); ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !backend; ++i) if (!std::strncmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), "Vulkan", 6)) backend = ggml_backend_dev_init(ggml_backend_dev_get(i), nullptr);
    if (!backend) return 3;
    sd_ggml_register_extensions(backend);
    for (const char* name : {"wan-512-256", "wan-256", "wan-512", "wan-1024-large", "wan-1024-small", "wan-up-1024"}) for (const auto& c : layers) if (!std::strcmp(c.name, name)) {
        std::printf("SWEEP %-15s", name);
        for (const char* mib : {"8", "16", "24", "32", "64", "128", "256", "512", "1024"}) { setenv("SD_WINO_MIB", mib, 1); std::printf(" %s:%.1f", mib, run(backend, c, true, 5).ms); std::fflush(stdout); }
        std::printf(" |"); setenv("SD_WINO_MIB", "512", 1);
        for (const char* only : {"k", "i", "m", "o"}) { setenv("SD_WINO_ONLY", only, 1); std::printf(" %s:%.1f", only, run(backend, c, true, 5).ms); }
        setenv("SD_WINO_MIB", "32", 1);
        for (const char* only : {"k", "i", "m", "o"}) { setenv("SD_WINO_ONLY", only, 1); std::printf(" 32%s:%.1f", only, run(backend, c, true, 5).ms); }
        unsetenv("SD_WINO_ONLY"); unsetenv("SD_WINO_MIB"); std::printf("\n"); std::fflush(stdout);
    }
    return 0;
}
