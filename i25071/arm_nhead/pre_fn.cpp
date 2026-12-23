#include "pre_fn.h"
llama_vocab_bpe_pre llama_vocab_get_bpe_pre(enum llama_vocab_pre_type type) {
    using namespace llama_vocab_regex_dsl;

    // shared parts of the patterns
    const cset crlf       = any_of({'\r', '\n'});
    const cset crlf_slash = any_of({'\r', '\n', '/'});
    const cset not_space  = ~space;
    const cset ascii_alpha = range("A", "Z") | range("a", "z");
    const cset ascii_punct = any_of({range("!", "/"), range(":", "@"), range("[", "`"), range("{", "~")});
    const cset cjk = ranges("一-龥぀-ゟ゠-ヿ");

    // 's|'t|'re|'ve|'m|'ll|'d
    const expr contractions = lit("'s") | lit("'t") | lit("'re") | lit("'ve") | lit("'m") | lit("'ll") | lit("'d");
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    const expr contractions_i = icase(contractions);
    // [^\r\n\p{L}\p{N}]?
    const expr prefix = opt(none_of({crlf, L, N}));
    // <space>?[^\s\p{L}\p{N}]+
    const expr punct = opt(' ') + plus(none_of({space, L, N}));
    // whitespace at the end of most patterns
    const expr spaces =
        // \s*[\r\n]+
        (star(space) + plus(crlf))
            // \s+(?!\S)
            | (plus(space) + not_ahead(not_space))
            // \s+
            | plus(space);
    // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})), digits grouped by 3 from the right
    const expr num3_right = rep(N, 1, 3) + ahead(star(rep(N, 3, 3)) + not_ahead(N));

    const llama_vocab_regex gpt2(
        // 's|'t|'re|'ve|'m|'ll|'d
        contractions
            // <space>?\p{L}+
            | (opt(' ') + plus(L))
            // <space>?\p{N}+
            | (opt(' ') + plus(N))
            // <space>?[^\s\p{L}\p{N}]+
            | punct
            // \s+(?!\S)
            | (plus(space) + not_ahead(not_space)),
        unicode_split_gpt2);

    const llama_vocab_regex llama3(
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        contractions_i
            // [^\r\n\p{L}\p{N}]?\p{L}+
            | (prefix + plus(L))
            // \p{N}{1,3}
            | rep(N, 1, 3)
            // <space>?[^\s\p{L}\p{N}]+[\r\n]*
            | (punct + star(crlf))
            // \s*[\r\n]+|\s+(?!\S)|\s+
            | spaces,
        unicode_split_llama3);

    const llama_vocab_regex qwen2(
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        contractions_i
            // [^\r\n\p{L}\p{N}]?\p{L}+
            | (prefix + plus(L))
            // \p{N}
            | N
            // <space>?[^\s\p{L}\p{N}]+[\r\n]*
            | (punct + star(crlf))
            // \s*[\r\n]+|\s+(?!\S)|\s+
            | spaces,
        unicode_split_qwen2);

    // [^\n]+|[\n]+
    const llama_vocab_regex newlines(plus(~cset('\n')) | plus('\n'), unicode_split_newlines);

    // \p{N}
    const llama_vocab_regex num1(N, unicode_split_digit);
    // \p{N}{1,3}
    const llama_vocab_regex num3(rep(N, 1, 3), unicode_split_digits);
    // \p{N}+
    const llama_vocab_regex num_run(plus(N), unicode_split_digit_run);
    // [<cjk>]+
    const llama_vocab_regex cjk_run(plus(cjk), unicode_split_cjk);

    // words of the o200k regex, split on case
    const cset upper = any_of({Lu, Lt, Lm, Lo, M});
    const cset lower = any_of({Ll, Lm, Lo, M});
    const expr tekken_words =
        // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        (prefix + star(upper) + plus(lower))
            // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
            | (prefix + plus(upper) + star(lower));
    // <tekken words>(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    const expr o200k_words = tekken_words + opt(contractions_i);

    const expr deepseek3 =
        // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
        (ascii_punct + plus(ascii_alpha))
            // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            | (opt(none_of({crlf, L, P, S})) + plus(L | M))
            // <space>?[\p{P}\p{S}]+[\r\n]*
            | (opt(' ') + plus(P | S) + star(crlf))
            // \s*[\r\n]+|\s+(?!\S)|\s+
            | spaces;

    llama_vocab_bpe_pre res;

    switch (type) {
        case LLAMA_VOCAB_PRE_TYPE_FLINT:
            res.regexes = {
                // \p{N}{1,3}
                num3,
                // [一-龥぀-ゟ゠-ヿ]+
                cjk_run,
                llama_vocab_regex(
                    // <o200k words>
                    o200k_words
                        // <space>?[\p{P}\p{S}]+[\r\n]*
                        | (opt(' ') + plus(P | S) + star(crlf))
                        // \s*[\r\n]+|\s+(?!\S)|\s+
                        | spaces,
                    unicode_split_flint_words),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_LLAMA3:
        case LLAMA_VOCAB_PRE_TYPE_DBRX:
        case LLAMA_VOCAB_PRE_TYPE_SMAUG:
        case LLAMA_VOCAB_PRE_TYPE_CHATGLM4:
            res.regexes = { llama3 };
            break;
        case LLAMA_VOCAB_PRE_TYPE_JAIS2:
            res.regexes = {
                // same as llama3 but with cascading whitespace pattern
                // (?i:'s|'t|'re|'ve|'m|'ll|'d)
                contractions_i
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    | (prefix + plus(L))
                    // \p{N}{1,3}
                    | rep(N, 1, 3)
                    // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                    | (punct + star(crlf))
                    // \s*[\r\n]+
                    | (star(space) + plus(crlf))
                    // \s{512}(?!\S)
                    | (rep(space, 512, 512) + not_ahead(not_space))
                    // \s{256}(?!\S)
                    | (rep(space, 256, 256) + not_ahead(not_space))
                    // \s{128}(?!\S)
                    | (rep(space, 128, 128) + not_ahead(not_space))
                    // \s{64}(?!\S)
                    | (rep(space, 64, 64) + not_ahead(not_space))
                    // \s{32}(?!\S)
                    | (rep(space, 32, 32) + not_ahead(not_space))
                    // \s{16}(?!\S)
                    | (rep(space, 16, 16) + not_ahead(not_space))
                    // \s{8}(?!\S)
                    | (rep(space, 8, 8) + not_ahead(not_space))
                    // \s{4}(?!\S)
                    | (rep(space, 4, 4) + not_ahead(not_space))
                    // \s{1,2}(?!\S)
                    | (rep(space, 1, 2) + not_ahead(not_space))
                    // \s{1}
                    | space,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM:
            res.regexes = {
                // [\r\n]
                crlf,
                // \s?[<letters>]+
                opt(space) + plus(ranges("A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃")),
                // \s?[<punctuation>]+
                opt(space) + plus(ranges("!-/:-~！-／：-～‘-‟　-。")),
                // \s+$
                plus(space) + eol(),
                // [<cjk and other scripts>]+
                plus(ranges("一-龥ࠀ-一가-퟿")),
                // \p{N}+
                num_run,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM:
        case LLAMA_VOCAB_PRE_TYPE_HUNYUAN_DENSE:
        case LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM:
        case LLAMA_VOCAB_PRE_TYPE_HY_V4:
            res.regexes = {
                num3,
                cjk_run,
                deepseek3,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_SPARK2_5:
            res.regexes = {
                num3,
                cjk_run,
                // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
                (ascii_punct + plus(ascii_alpha))
                    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
                    | (opt(none_of({crlf, L, P, S})) + plus(L | M))
                    // <space>?[\p{P}\p{S}]+
                    | (opt(' ') + plus(P | S))
                    // [\r\n]
                    | crlf
                    // \s+(?!\S)
                    | (plus(space) + not_ahead(not_space))
                    // \s+
                    | plus(space),
                num1,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_YOUTU:
            res.regexes = {
                llama_vocab_regex(
                    // [<hangul>]+
                    plus(ranges("가-힣ㄱ-ㆎ"))
                        // [<punctuation>]+
                        | plus(ranges("！…“”‘’—：；，、-〿︰-﹏"))
                        // [<bopomofo>]+
                        | plus(ranges("ㄅ-ㄯ"))
                        // [<cjk>]+
                        | plus(cjk),
                    unicode_split_youtu),
                // <o200k words>
                o200k_words
                    // \p{N}
                    | N
                    // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
                    | (punct + star(crlf_slash))
                    // \s*[\r\n]+|\s+(?!\S)|\s+
                    | spaces,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_CODER:
            res.regexes = {
                // [\r\n]
                crlf,
                // \s?\p{L}+
                opt(space) + plus(L),
                // \s?\p{P}+
                opt(space) + plus(P),
                // [<cjk and other scripts>]+
                plus(ranges("一-龥ࠀ-一가-퟿")),
                // \p{N}
                num1,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_FALCON:
            res.regexes = {
                // [\p{P}\$\+<=>\^~\|`]+
                plus(P | any_of({'$', '+', '<', '=', '>', '^', '~', '|', '`'})),
                gpt2,
                // [0-9][0-9][0-9]
                rep(range("0", "9"), 3, 3),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_STARCODER:
        case LLAMA_VOCAB_PRE_TYPE_REFACT:
        case LLAMA_VOCAB_PRE_TYPE_COMMAND_R:
        case LLAMA_VOCAB_PRE_TYPE_SMOLLM:
        case LLAMA_VOCAB_PRE_TYPE_CODESHELL:
        case LLAMA_VOCAB_PRE_TYPE_EXAONE:
        case LLAMA_VOCAB_PRE_TYPE_MINERVA:
        case LLAMA_VOCAB_PRE_TYPE_MELLUM2:
            res.regexes = {
                num1,
                gpt2,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_GPT2:
        case LLAMA_VOCAB_PRE_TYPE_MPT:
        case LLAMA_VOCAB_PRE_TYPE_OLMO:
        case LLAMA_VOCAB_PRE_TYPE_JAIS:
        case LLAMA_VOCAB_PRE_TYPE_TRILLION:
        case LLAMA_VOCAB_PRE_TYPE_GRANITE_DOCLING:
            res.regexes = { gpt2 };
            break;
        case LLAMA_VOCAB_PRE_TYPE_STABLELM2:
        case LLAMA_VOCAB_PRE_TYPE_QWEN2:
        case LLAMA_VOCAB_PRE_TYPE_HUNYUAN:
        case LLAMA_VOCAB_PRE_TYPE_SOLAR_OPEN:
        case LLAMA_VOCAB_PRE_TYPE_GROK_2:
            res.regexes = { qwen2 };
            break;
        case LLAMA_VOCAB_PRE_TYPE_BILGE:
            res.regexes = {
                // llama3 without the English contractions
                llama_vocab_regex(
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    (prefix + plus(L))
                        // \p{N}{1,3}
                        | rep(N, 1, 3)
                        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                        | (punct + star(crlf))
                        // \s*[\r\n]+|\s+(?!\S)|\s+
                        | spaces,
                    unicode_split_llama3_nc),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_RAON:
            {
                // (?:(?:(?![<cjk>])\p{L})\p{M}*)+
                const expr letters = plus((L - cjk) + star(M));
                res.regexes = {
                    llama_vocab_regex(
                        // <space>?[<cjk>]+
                        (opt(' ') + plus(cjk))
                            // <space>?<letters>(?: <letters>)*
                            | (opt(' ') + letters + star(' ' + letters))
                            // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
                            | num3_right
                            // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
                            | (punct + star(crlf_slash))
                            // \s*[\r\n]+|\s+(?!\S)|\s+
                            | spaces,
                        unicode_split_raon),
                };
            }
            break;
        case LLAMA_VOCAB_PRE_TYPE_QWEN35:
            res.regexes = {
                llama_vocab_regex(
                    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
                    contractions_i
                        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
                        | (prefix + plus(L | M))
                        // \p{N}
                        | N
                        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
                        | (opt(' ') + plus(none_of({space, L, M, N})) + star(crlf))
                        // \s*[\r\n]+|\s+(?!\S)|\s+
                        | spaces,
                    unicode_split_qwen35),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_PORO:
        case LLAMA_VOCAB_PRE_TYPE_BLOOM:
        case LLAMA_VOCAB_PRE_TYPE_GPT3_FINNISH:
        case LLAMA_VOCAB_PRE_TYPE_VIKING:
            // " ?[^(\s|.,!?…。，、।۔،)]+"
            res.regexes = {
                opt(' ') + plus(none_of({space, ranges("(|.,!?…。，、।۔،)")})),
            };
            if (type == LLAMA_VOCAB_PRE_TYPE_VIKING) {
                res.regexes.push_back(num1);
            }
            break;
        case LLAMA_VOCAB_PRE_TYPE_TEKKEN:
        case LLAMA_VOCAB_PRE_TYPE_NEMOTRON_3_5_EMBD:
            // original regex from tokenizer.json:
            // "[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            res.regexes = {
                llama_vocab_regex(
                    // <tekken words>
                    tekken_words
                        // \p{N}
                        | N
                        // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
                        | (punct + star(crlf_slash))
                        // \s*[\r\n]+|\s+(?!\S)|\s+
                        | spaces,
                    unicode_split_tekken),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3:
            // same as tekken, but numbers are split into right-aligned groups of 3 digits
            res.regexes = {
                llama_vocab_regex(
                    // <tekken words>
                    tekken_words
                        // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
                        | num3_right
                        // \p{N}{1,2}
                        | rep(N, 1, 2)
                        // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
                        | (punct + star(crlf_slash))
                        // \s*[\r\n]+|\s+(?!\S)|\s+
                        | spaces,
                    unicode_split_tekken_num3),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_CHAMELEON:
            // Note: in theory, the special token (sentinel and image token) regexes below
            // are unnecessary, as they are split in `tokenizer_st_partition` anyway.
            // However, since the upstream pre-tokenizer uses them, they are also
            // included here (see https://huggingface.co/facebook/chameleon-7b).
            res.regexes = {
                // <sentinel:[0-9]+>
                lit("<sentinel:") + plus(range("0", "9")) + '>',
                // (IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z
                lit("IMGIMG") + rep(range("A", "I"), 1, 4) + 'Z',
                // ([\t\n]|    |  )
                any_of({'\t', '\n'}) | lit("    ") | lit("  "),
                // \p{N}
                num1,
                // [\p{P}!-/:-@\[-`{-~]
                P | ascii_punct,
                gpt2,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_GPT4O:
        case LLAMA_VOCAB_PRE_TYPE_MINIMAX_M2:
        case LLAMA_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI:
            // original regex from tokenizer.json:
            // "<o200k words>|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            res.regexes = {
                // <o200k words>
                o200k_words
                    // \p{N}{1,3}
                    | rep(N, 1, 3)
                    // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
                    | (punct + star(crlf_slash))
                    // \s*[\r\n]+|\s+(?!\S)|\s+
                    | spaces,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_TINY_AYA:
            res.regexes = {
                // \d{1,3}(?=(?:\d{3})*\b)
                llama_vocab_regex(rep(digit, 1, 3) + ahead(star(rep(digit, 3, 3)) + word_b()), unicode_split_afmoe),
                // <o200k words>
                o200k_words
                    // \p{N}{1,3}
                    | rep(N, 1, 3)
                    // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
                    | (punct + star(crlf_slash))
                    // \s*[\r\n]+|\s+(?!\S)|\s+
                    | spaces,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_KIMI_K2:
            {
                // regex from tokenization_kimi.py
                const cset upper_k2 = upper - han;
                const cset lower_k2 = lower - han;
                res.regexes = {
                    llama_vocab_regex(
                        // [\p{Han}]+
                        plus(han)
                            // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
                            | (prefix + star(upper_k2) + plus(lower_k2) + opt(contractions_i))
                            // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
                            | (prefix + plus(upper_k2) + star(lower_k2) + opt(contractions_i))
                            // \p{N}{1,3}
                            | rep(N, 1, 3)
                            // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                            | (punct + star(crlf))
                            // \s*[\r\n]+|\s+(?!\S)|\s+
                            | spaces,
                        unicode_split_kimi_k2),
                };
            }
            break;
        case LLAMA_VOCAB_PRE_TYPE_SUPERBPE:
            res.regexes = {
                // \p{N}+
                num_run,
                // (?=(\d{3})+(?!\d))
                ahead(plus(rep(digit, 3, 3)) + not_ahead(digit)),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_BAILINGMOE:
            // original regex from tokenizer.json
            // "'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            // FIXME? the possessive quantifiers (?+ and ++) are greedy here
            res.regexes = {
                // '(?i:[sdmt]|ll|ve|re)
                (lit("'") + icase(any_of({'s', 'd', 'm', 't'}) | lit("ll") | lit("ve") | lit("re")))
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    | (prefix + plus(L))
                    // \p{N}
                    | N
                    // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                    | (punct + star(crlf))
                    // \s*[\r\n]
                    | (star(space) + crlf)
                    // \s+(?!\S)
                    | (plus(space) + not_ahead(not_space))
                    // \s+
                    | plus(space),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_SEED_CODER:
            res.regexes = {
                // (?i:'s|'t|'re|'ve|'m|'ll|'d)
                contractions_i
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    | (prefix + plus(L))
                    // \p{N}{1}
                    | N
                    // <space>?[^\s\p{L}\p{N}\r\n]+
                    | (opt(' ') + plus(none_of({space, L, N, crlf})))
                    // \s*[\r\n]+|\s+(?!\S)|\s+
                    | spaces,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_UFAKZEKA:
            res.regexes = {
                // Qwen2 pattern without the English contraction group, so Turkish apostrophe suffixes stay attached
                // [^\r\n\p{L}\p{N}]?\p{L}+
                (prefix + plus(L))
                    // \p{N}
                    | N
                    // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                    | (punct + star(crlf))
                    // \s*[\r\n]+|\s+(?!\S)|\s+
                    | spaces,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_AFMOE:
            res.regexes = {
                // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
                llama_vocab_regex(num3_right, unicode_split_afmoe),
                // [<cjk and other asian scripts>]+
                plus(ranges("一-鿿㐀-䶿豈-﫿぀-ゟ゠-ヿ･-ﾟ⼀-⿟เ-๿຀-໿ក-៿က-႟ꩠ-ꩿꧠ-꧿가-힯ᄀ-ᇿ")),
                deepseek3,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_LAGUNA:
            res.regexes = {
                newlines,
                qwen2,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_EXAONE_MOE:
            {
                // \p{L}\p{M}*
                const expr letter = L + star(M);
                res.regexes = {
                    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
                    contractions_i
                        // [^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+
                        | (prefix + plus(letter + star(' ' + letter)))
                        // \p{N}
                        | N
                        // <space>?[^\s\p{L}\p{N}]+[\r\n/]?
                        | (punct + opt(crlf_slash))
                        // \s*[\r\n]
                        | (star(space) + crlf)
                        // \s+(?!\S)
                        | (plus(space) + not_ahead(not_space))
                        // \s+
                        | plus(space),
                };
            }
            break;
        case LLAMA_VOCAB_PRE_TYPE_GEMMA4:
        case LLAMA_VOCAB_PRE_TYPE_SARVAM_MOE:
        case LLAMA_VOCAB_PRE_TYPE_DOMYN_SMALL:
        case LLAMA_VOCAB_PRE_TYPE_MMBERT:
            // SPM-style BPE: spaces are replaced with U+2581 by the normalizer, then BPE merges run on
            // the whole text without word-level pre-splitting (MMBERT splits the words in tokenize()).
            // We only need to split on newlines since BPE merge lookup asserts no newlines in tokens.
            res.regexes = { newlines };
            res.byte_encode = false;
            break;
        case LLAMA_VOCAB_PRE_TYPE_MINICPM5:
            res.regexes = {
                // regexes from tokenizer.json (openbmb/MiniCPM5-1B)
                // \p{N}{1,3}
                num3,
                // (?i:'s|'t|'re|'ve|'m|'ll|'d)
                contractions_i
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    | (prefix + plus(L))
                    // \p{N}+
                    | plus(N)
                    // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                    | (punct + star(crlf))
                    // \s*[\r\n]+|\s+(?!\S)|\s+
                    | spaces,
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_K2_HORIZON:
            res.regexes = {
                llama_vocab_regex(
                    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
                    contractions_i
                        // [^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+
                        | (prefix + plus(any_of({L, M, 0x200C, 0x200D})))
                        // \p{N}{1,3}
                        | rep(N, 1, 3)
                        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                        | (punct + star(crlf))
                        // \s*[\r\n]+|\s+(?!\S)|\s+
                        | spaces,
                    unicode_split_k2_horizon),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_SOPRANO:
            res.regexes = {
                // \p{N}
                num1,
                // \s+
                plus(space)
                    // [\p{L}\p{N}_]+
                    | plus(any_of({L, N, '_'}))
                    // [^\p{L}\p{N}_\s]+
                    | plus(none_of({L, N, '_', space})),
            };
            res.byte_encode = false;
            break;
        case LLAMA_VOCAB_PRE_TYPE_ZONOS3:
            // SuperBPE: no split on whitespace, tokens can span several words
            res.regexes = {
                // \p{N}{1,3}
                rep(N, 1, 3)
                    // <space>?[^\s\p{L}\p{N}]{2,}[\r\n/]*
                    | (opt(' ') + rep(none_of({space, L, N}), 2, -1) + star(crlf_slash))
                    // <space>+(?!\S)
                    | (plus(' ') + not_ahead(not_space)),
            };
            break;
        case LLAMA_VOCAB_PRE_TYPE_WHITESPACE:
            // whitespace pre-tokenizer (jinaai/jina-embeddings-v2-base-zh)
            res.regexes = {
                // \S+
                plus(not_space),
            };
            res.byte_encode = false;
            break;
        default:
            // default regex for BPE tokenization pre-processing
            res.regexes = {
                // [\p{P}\$\+<=>\^~\|]+
                plus(P | any_of({'$', '+', '<', '=', '>', '^', '~', '|'})),
                gpt2,
                // \p{N}+
                num_run,
                // [0-9][0-9][0-9]
                rep(range("0", "9"), 3, 3),
            };
            break;
    }

    return res;
}
