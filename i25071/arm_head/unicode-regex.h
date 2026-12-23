// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Split for the pre-tokenizer expressions without a splitter in unicode.cpp, instead of std::regex:
// no recursion and no backtracking on the text, so a long run of one character class cannot fail.
// Matches are leftmost-first, same as std::regex, PCRE and Oniguruma.
// offsets: chunk lengths in codepoints, replaced by the lengths of the pieces.
// Returns false and leaves offsets as they are if the expression uses syntax that is not supported.
bool unicode_regex_split_linear(const std::vector<uint32_t> & cpts, const std::string & regex_expr, std::vector<size_t> & offsets);

// hand-written splitter for the tekken expressions, returns false for every other expression
bool unicode_regex_split_tekken(const std::vector<uint32_t> & cpts, const std::string & regex_expr, std::vector<size_t> & offsets);
