// ids TOKENIZER.json PROMPT_DIR: every NAME.txt read three ways: the built-in word list of the other models, tokenizer.json (arm A), the built-in one of MiniMax-H3 (arm B)
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "tokenizers/hf_tokenizer.h"
#include "tokenizers/qwen2_tokenizer.h"
int main(int argc, char** argv) {
    HFTokenizer a(argv[1]);
    Qwen2Tokenizer m;
    MiniMaxH3Tokenizer b;
    for (const auto& f : std::filesystem::directory_iterator(argv[2])) {
        std::ifstream s(f.path(), std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(s)), {});
        int k = 0;
        for (Tokenizer* t : {static_cast<Tokenizer*>(&m), static_cast<Tokenizer*>(&a), static_cast<Tokenizer*>(&b)}) {
            std::vector<int> ids;
            t->tokenize(text, ids);
            printf("IDS %s %c", f.path().stem().string().c_str(), "MAB"[k++]);
            for (int i : ids) printf(" %d", i);
            printf("\n");
        }
    }
}
