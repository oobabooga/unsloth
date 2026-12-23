#include "unicode.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "pre_fn.h"
static std::vector<std::string> unicode_regex_split(const std::string & t, const std::vector<llama_vocab_regex> & r, bool b) { return llama_vocab_regex_split(t, r, b); }
struct P { std::string first; std::vector<llama_vocab_regex> second; };
static std::vector<P> mk() { std::vector<P> r; for (int i = 0; i <= LLAMA_VOCAB_PRE_TYPE_BILGE; ++i) r.push_back({ std::to_string(i), llama_vocab_get_bpe_pre((llama_vocab_pre_type) i).regexes }); return r; }
static const std::vector<P> & get_pres() { static const std::vector<P> p = mk(); return p; }
#define pres get_pres()
static std::string rep(const std::string & u, size_t n) { std::string r; while (r.size() < n) r += u; return r; }
// n = length of the run in characters of the unit
static std::string make(const std::string & k, size_t n) {
    if (k == "lower")   return std::string(n, 'a');
    if (k == "upper")   return std::string(n, 'A');
    if (k == "digits")  return std::string(n, '7');
    if (k == "spaces")  return "x" + std::string(n, ' ') + "y";
    if (k == "newlines")return "x" + std::string(n, '\n') + "y";
    if (k == "punct")   return std::string(n, '-');
    if (k == "cjk")     return rep("\xe4\xb8\xad", 3*n);
    if (k == "marks")   return "a" + rep("\xcc\x81", 2*n);
    if (k == "base64")  { std::string r; uint32_t s = 7; const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; while (r.size() < n) { s = s*1664525u+1013904223u; r += a[(s>>20)&63]; } return r; }
    if (k == "words")   return rep("the quick brown fox ", n);
    abort();
}
int main(int argc, char ** argv) {
    std::string mode = argv[1];
    if (mode == "list") { for (auto & p : pres) printf("%s\n", p.first.c_str()); return 0; }
    if (mode == "one") {
        const std::string text = make(argv[3], atol(argv[4]));
        const auto & rx = pres[atoi(argv[2])].second;
        int rc = 0;
        std::thread t([&] {
            const auto t0 = std::chrono::steady_clock::now();
            try { const auto r = unicode_regex_split(text, rx, false);
                  printf("ok pieces=%zu", r.size()); }
            catch (const std::exception & e) { printf("EXC %s", e.what()); rc = 3; }
            printf(" ms=%.2f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        });
        t.join(); return rc;
    }
    if (mode == "trigger") { // grammar trigger: argv[2] pattern, argv[3] text length
        const std::string pat = argv[2]; const std::string text(atol(argv[3]), 'a'); int rc = 0;
        std::thread t([&] { try { std::regex re(pat); std::smatch m; printf("ok match=%d\n", (int) std::regex_match(text, m, re)); }
            catch (const std::exception & e) { printf("EXC %s\n", e.what()); rc = 3; } });
        t.join(); return rc;
    }
    if (mode == "splits") { // argv[2] pre idx or all, argv[3] corpus (u32 length + bytes), argv[4] out
        std::ifstream f(argv[3], std::ios::binary); std::stringstream ss; ss << f.rdbuf(); const std::string d = ss.str();
        FILE * o = fopen(argv[4], "wb"); double ms = 0; size_t bytes = 0;
        for (size_t p = 0; p < pres.size(); ++p) {
            if (strcmp(argv[2], "all") && (size_t) atoi(argv[2]) != p) continue;
            for (size_t i = 0; i + 4 <= d.size(); ) {
                uint32_t n; memcpy(&n, &d[i], 4); const std::string t = d.substr(i + 4, n); i += 4 + n;
                const auto t0 = std::chrono::steady_clock::now();
                std::string line;
                try { const auto r = unicode_regex_split(t, pres[p].second, false);
                      ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); bytes += n;
                      for (auto & w : r) if (!w.empty()) line += " " + std::to_string(unicode_cpts_from_utf8(w).size()); }
                catch (const std::exception & e) { line = std::string("EXC ") + e.what(); }
                fprintf(o, "%zu%s\n", p, line.c_str());
            }
        }
        fclose(o); printf("%.1f ms %.2f MB/s\n", ms, bytes / 1e3 / ms); return 0;
    }
    return 9;
}
