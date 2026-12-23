// SPDX-License-Identifier: AGPL-3.0-only
// The matcher follows the pre-tokenizer regex engine of upstream llama.cpp (src/llama-vocab-regex.cpp, MIT)
#include "unicode-regex.h"
#include "unicode.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

//
// codepoint classes
//

namespace {

enum : uint32_t {
    CAT_N     = 1u << 0,
    CAT_LU    = 1u << 1,
    CAT_LL    = 1u << 2,
    CAT_LX    = 1u << 3, // letters that are not Lu or Ll: Lt, Lm and Lo are not told apart
    CAT_M     = 1u << 4,
    CAT_P     = 1u << 5,
    CAT_S     = 1u << 6,
    CAT_SPACE = 1u << 7,
    CAT_L     = CAT_LU | CAT_LL | CAT_LX,
};

uint32_t cats_from_cpt(uint32_t cpt) {
    const auto flags = unicode_cpt_flags_from_cpt(cpt);
    uint32_t res = 0;
    if (flags.is_number)      { res |= CAT_N; }
    if (flags.is_letter)      { res |= flags.is_uppercase ? CAT_LU : flags.is_lowercase ? CAT_LL : CAT_LX; }
    if (flags.is_accent_mark) { res |= CAT_M; }
    if (flags.is_punctuation) { res |= CAT_P; }
    if (flags.is_symbol)      { res |= CAT_S; }
    if (flags.is_whitespace)  { res |= CAT_SPACE; }
    return res;
}

struct cset {
    std::vector<std::pair<uint32_t, uint32_t>> ranges; // inclusive
    uint32_t cats    = 0;
    bool     negated = false;

    bool match(uint32_t cpt, uint32_t cpt_cats) const {
        bool res = (cpt_cats & cats) != 0;
        if (!res && !ranges.empty()) {
            auto it = std::upper_bound(ranges.begin(), ranges.end(), cpt,
                [](uint32_t v, const std::pair<uint32_t, uint32_t> & r) { return v < r.first; });
            res = it != ranges.begin() && cpt <= std::prev(it)->second;
        }
        return res != negated;
    }

    void finish() {
        std::sort(ranges.begin(), ranges.end());
        std::vector<std::pair<uint32_t, uint32_t>> merged;
        for (const auto & r : ranges) {
            if (!merged.empty() && r.first <= merged.back().second + 1) {
                merged.back().second = std::max(merged.back().second, r.second);
            } else {
                merged.push_back(r);
            }
        }
        ranges = std::move(merged);
    }
};

//
// program (Thompson construction)
//

enum regex_op : uint8_t {
    OP_SET,   // x: set index
    OP_MATCH,
    OP_JMP,   // x: target
    OP_SPLIT, // x: preferred target, y: other target
    OP_EOL,
    OP_LOOK,  // x: lookahead index
};

struct regex_inst {
    regex_op op;
    int32_t  x = 0;
    int32_t  y = 0;
};

struct regex_look {
    int32_t pc      = -1; // body is [pc, end), the last instruction is MATCH
    int32_t end     = -1;
    int32_t set     = -1; // body is a single set, check it directly
    bool    negated = false;
};

struct regex_program {
    std::vector<cset>       sets;
    std::vector<regex_inst> code;
    std::vector<regex_look> looks;
};

struct regex_node {
    enum type_t { SET, CAT, ALT, REPEAT, LOOK, EOL };

    type_t type = CAT;
    cset   set;
    std::vector<regex_node> kids;
    int32_t min     = 0;
    int32_t max     = 0; // -1: no limit
    bool    negated = false;
};

struct regex_unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// the ECMAScript subset that the pre-tokenizer expressions use, plus \p{..}
class regex_parser {
public:
    explicit regex_parser(const std::string & expr) : s(unicode_cpts_from_utf8(expr)) {}

    regex_node parse() {
        regex_node res = parse_alt();
        if (i != s.size()) {
            throw regex_unsupported("unbalanced )");
        }
        return res;
    }

private:
    const std::vector<uint32_t> s;
    size_t i = 0;

    bool more() const { return i < s.size(); }

    bool accept(const char * lit) {
        size_t j = i;
        for (; *lit; ++lit, ++j) {
            if (j >= s.size() || s[j] != (uint32_t) *lit) {
                return false;
            }
        }
        i = j;
        return true;
    }

    uint32_t next() {
        if (!more()) {
            throw regex_unsupported("unexpected end");
        }
        return s[i++];
    }

    regex_node parse_alt() {
        regex_node res;
        res.type = regex_node::ALT;
        do {
            res.kids.push_back(parse_cat());
        } while (accept("|"));
        return res.kids.size() == 1 ? regex_node(res.kids[0]) : res;
    }

    regex_node parse_cat() {
        regex_node res;
        while (more() && s[i] != '|' && s[i] != ')') {
            res.kids.push_back(parse_repeat());
        }
        return res.kids.size() == 1 ? regex_node(res.kids[0]) : res;
    }

    int32_t parse_int() {
        if (!more() || s[i] < '0' || s[i] > '9') {
            throw regex_unsupported("bad repeat");
        }
        int32_t res = 0;
        while (more() && s[i] >= '0' && s[i] <= '9') {
            res = res * 10 + (int32_t) (s[i++] - '0');
            if (res > 1000) {
                throw regex_unsupported("repeat is too large");
            }
        }
        return res;
    }

    regex_node parse_repeat() {
        regex_node atom = parse_atom();
        int32_t min = 1;
        int32_t max = 1;
        if (accept("*")) {
            min = 0; max = -1;
        } else if (accept("+")) {
            min = 1; max = -1;
        } else if (accept("?")) {
            min = 0; max = 1;
        } else if (accept("{")) {
            min = max = parse_int();
            if (accept(",")) {
                max = more() && s[i] == '}' ? -1 : parse_int();
            }
            if (!accept("}") || (max >= 0 && max < min)) {
                throw regex_unsupported("bad repeat");
            }
        } else {
            return atom;
        }
        if (more() && (s[i] == '?' || s[i] == '+' || s[i] == '*' || s[i] == '{')) {
            throw regex_unsupported("lazy or possessive repeat");
        }
        regex_node res;
        res.type = regex_node::REPEAT;
        res.min  = min;
        res.max  = max;
        res.kids.push_back(std::move(atom));
        return res;
    }

    regex_node parse_atom() {
        regex_node res;
        if (accept("(")) {
            if (accept("?=") || accept("?!")) {
                res.type    = regex_node::LOOK;
                res.negated = s[i - 1] == '!';
                res.kids.push_back(parse_alt());
            } else {
                if (!accept("?:") && more() && s[i] == '?') {
                    throw regex_unsupported("group type");
                }
                res = parse_alt();
            }
            if (!accept(")")) {
                throw regex_unsupported("unbalanced (");
            }
            return res;
        }
        if (accept("$")) {
            res.type = regex_node::EOL;
            return res;
        }
        res.type = regex_node::SET;
        if (accept("[")) {
            parse_class(res.set);
            return res;
        }
        const uint32_t c = next();
        if (c == '\\') {
            parse_escape(res.set, true);
        } else if (c == '.' || c == '^' || c == '*' || c == '+' || c == '?' || c == '{' || c == '}' || c == ']') {
            throw regex_unsupported("special character");
        } else {
            res.set.ranges.emplace_back(c, c);
        }
        return res;
    }

    // after the backslash: adds the class or the literal, returns true for a literal
    bool parse_escape(cset & set, bool alone) {
        const uint32_t c = next();
        switch (c) {
            case 'p':
                {
                    if (!accept("{")) {
                        throw regex_unsupported("bad property");
                    }
                    std::string name;
                    for (uint32_t p = next(); p != '}'; p = next()) {
                        name += (char) p;
                    }
                    static const std::map<std::string, uint32_t> props = {
                        { "N",  CAT_N  }, { "L",  CAT_L  }, { "P",  CAT_P  }, { "M", CAT_M }, { "S", CAT_S },
                        { "Lu", CAT_LU }, { "Ll", CAT_LL }, { "Lt", CAT_LX }, { "Lm", CAT_LX }, { "Lo", CAT_LX },
                    };
                    const auto it = props.find(name);
                    if (it == props.end()) {
                        throw regex_unsupported("unknown property");
                    }
                    set.cats |= it->second;
                    return false;
                }
            case 's':
                set.cats |= CAT_SPACE;
                return false;
            case 'S':
                if (!alone) {
                    throw regex_unsupported("negated class in a set");
                }
                set.cats    = CAT_SPACE;
                set.negated = true;
                return false;
            case 'd': set.ranges.emplace_back('0', '9');   return false;
            case 'r': set.ranges.emplace_back('\r', '\r'); return true;
            case 'n': set.ranges.emplace_back('\n', '\n'); return true;
            case 't': set.ranges.emplace_back('\t', '\t'); return true;
            default:
                if (c >= 128 || (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
                    throw regex_unsupported("unknown escape");
                }
                set.ranges.emplace_back(c, c);
                return true;
        }
    }

    void parse_class(cset & set) {
        const bool negated = accept("^");
        if (more() && s[i] == ']') {
            throw regex_unsupported("empty set");
        }
        while (!accept("]")) {
            const uint32_t c = next();
            bool literal = true;
            if (c == '\\') {
                literal = parse_escape(set, false);
            } else {
                set.ranges.emplace_back(c, c);
            }
            if (i + 1 < s.size() && s[i] == '-' && s[i + 1] != ']') {
                ++i;
                cset hi;
                uint32_t h = next();
                if (h == '\\') {
                    if (!parse_escape(hi, false)) {
                        throw regex_unsupported("bad range");
                    }
                    h = hi.ranges[0].first;
                }
                if (!literal || h < set.ranges.back().first) {
                    throw regex_unsupported("bad range");
                }
                set.ranges.back().second = h;
            }
        }
        set.negated = negated;
        set.finish();
    }
};

class regex_compiler {
public:
    explicit regex_compiler(regex_program & prog) : prog(prog) {}

    void compile(const regex_node & root) {
        gen(root);
        emit(OP_MATCH);
        // lookahead bodies are placed after the main program
        for (size_t p = 0; p < pending.size(); ++p) {
            const auto [li, body] = pending[p];
            prog.looks[li].pc = here();
            if (body->type == regex_node::SET) {
                prog.looks[li].set = add_set(body->set);
            }
            gen(*body);
            emit(OP_MATCH);
            prog.looks[li].end = here();
        }
    }

private:
    regex_program & prog;
    std::vector<std::pair<int32_t, const regex_node *>> pending;

    int32_t emit(regex_op op, int32_t x = 0, int32_t y = 0) {
        if (prog.code.size() >= 100000) {
            throw regex_unsupported("expression is too large");
        }
        prog.code.push_back({ op, x, y });
        return (int32_t) prog.code.size() - 1;
    }

    int32_t here() const { return (int32_t) prog.code.size(); }

    int32_t add_set(const cset & set) {
        prog.sets.push_back(set);
        return (int32_t) prog.sets.size() - 1;
    }

    // the recursion only grows with the nesting of the expression, not with the text
    void gen(const regex_node & n) {
        switch (n.type) {
            case regex_node::SET:
                emit(OP_SET, add_set(n.set));
                break;
            case regex_node::CAT:
                for (const auto & kid : n.kids) {
                    gen(kid);
                }
                break;
            case regex_node::ALT:
                {
                    std::vector<int32_t> jumps;
                    for (size_t k = 0; k + 1 < n.kids.size(); ++k) {
                        const int32_t split = emit(OP_SPLIT);
                        gen(n.kids[k]);
                        jumps.push_back(emit(OP_JMP));
                        prog.code[split].x = split + 1;
                        prog.code[split].y = here();
                    }
                    gen(n.kids.back());
                    for (int32_t j : jumps) {
                        prog.code[j].x = here();
                    }
                }
                break;
            case regex_node::REPEAT:
                for (int32_t k = 0; k < n.min; ++k) {
                    gen(n.kids[0]);
                }
                if (n.max < 0) {
                    const int32_t split = emit(OP_SPLIT);
                    gen(n.kids[0]);
                    emit(OP_JMP, split);
                    prog.code[split].x = split + 1;
                    prog.code[split].y = here();
                } else {
                    // x{0,k} is (x(x(...)?)?)?
                    std::vector<int32_t> splits;
                    for (int32_t k = n.min; k < n.max; ++k) {
                        splits.push_back(emit(OP_SPLIT));
                        gen(n.kids[0]);
                    }
                    for (int32_t split : splits) {
                        prog.code[split].x = split + 1;
                        prog.code[split].y = here();
                    }
                }
                break;
            case regex_node::LOOK:
                {
                    const int32_t li = (int32_t) prog.looks.size();
                    prog.looks.push_back({});
                    prog.looks[li].negated = n.negated;
                    pending.emplace_back(li, &n.kids[0]);
                    emit(OP_LOOK, li);
                }
                break;
            case regex_node::EOL:
                emit(OP_EOL);
                break;
        }
    }
};

//
// matcher (Pike VM)
//

class regex_matcher {
public:
    regex_matcher(const regex_program & prog, const uint32_t * cpts, const uint32_t * cats) : prog(prog), cpts(cpts), cats(cats) {
        mark.assign(prog.code.size(), 0);
        dead.assign(prog.code.size(), {});
        tried.assign(prog.code.size(), {});
    }

    // limit matching to the chunk [b, e)
    void set_chunk(size_t chunk_b, size_t chunk_e) {
        b = chunk_b;
        e = chunk_e;
        memo.assign(prog.looks.size() * (e - b + 1), -1);
        std::fill(dead.begin(), dead.end(), interval());
    }

    // find the leftmost-first match starting at or after `from`
    // an empty match at `no_empty_at` is not allowed
    bool search(size_t from, size_t no_empty_at, size_t & ms, size_t & me) {
        bool matched = false;

        clist.clear();
        next_gen();
        for (size_t i = from; ; ++i) {
            // clist holds the threads at position i
            if (!matched) {
                add_thread(clist, 0, i, i);
            }
            if (clist.empty() && (matched || i >= e)) {
                break;
            }
            nlist.clear();
            next_gen();
            for (const thread & t : clist) {
                const regex_inst & in = prog.code[t.pc];
                if (in.op == OP_MATCH) {
                    if (t.start == no_empty_at && i == no_empty_at) {
                        continue;
                    }
                    matched = true;
                    ms = t.start;
                    me = i;
                    // the threads tried after the previous match can still lead here
                    clear_tried();
                    // drop the threads with lower priority
                    break;
                }
                if (matched && i > me + DEAD_MIN_DIST) {
                    if (dead[t.pc].has(i)) {
                        continue;
                    }
                    add_tried(t.pc, i);
                }
                if (i < e && prog.sets[in.x].match(cpts[i], cats[i])) {
                    add_thread(nlist, t.pc + 1, t.start, i + 1);
                }
            }
            std::swap(clist, nlist);
            if (i >= e) {
                break;
            }
        }
        // no match after `me`, so the threads tried there cannot match from a later start either
        for (int32_t pc : tried_pcs) {
            dead[pc].add(tried[pc]);
        }
        clear_tried();
        return matched;
    }

private:
    struct thread {
        int32_t pc;
        size_t  start;
    };

    struct interval {
        size_t lo = 0;
        size_t hi = 0; // not included

        bool has(size_t i) const { return lo <= i && i < hi; }

        // keep only one interval, forget the old one if there is a gap
        void add(const interval & o) {
            if (lo < hi && o.lo <= hi && lo <= o.hi) {
                lo = std::min(lo, o.lo);
                hi = std::max(hi, o.hi);
            } else {
                *this = o;
            }
        }
    };

    // the scan after a match is short most of the time, do not record it
    static constexpr size_t DEAD_MIN_DIST = 16;

    const regex_program & prog;
    const uint32_t * cpts;
    const uint32_t * cats;
    size_t b = 0;
    size_t e = 0;

    std::vector<thread>   clist;
    std::vector<thread>   nlist;
    std::vector<uint32_t> mark;
    std::vector<int32_t>  stack;
    uint32_t gen = 0;

    std::vector<int8_t> memo; // lookahead results, per lookahead and position

    // per instruction, the positions where a thread is known to not match
    // without this, \s*[\r\n]+|\s{4} scans a long run of spaces again after each match
    std::vector<interval> dead;
    std::vector<interval> tried; // same, for the search in progress
    std::vector<int32_t>  tried_pcs;

    void add_tried(int32_t pc, size_t i) {
        if (tried[pc].lo == tried[pc].hi) {
            tried_pcs.push_back(pc);
        }
        tried[pc].add({ i, i + 1 });
    }

    void clear_tried() {
        for (int32_t pc : tried_pcs) {
            tried[pc] = {};
        }
        tried_pcs.clear();
    }

    void next_gen() {
        if (++gen == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            gen = 1;
        }
    }

    bool check_look(int32_t li, size_t i) {
        int8_t & res = memo[li * (e - b + 1) + (i - b)];
        if (res < 0) {
            const regex_look & look = prog.looks[li];
            if (look.set >= 0) {
                const bool found = i < e && prog.sets[look.set].match(cpts[i], cats[i]);
                res = found != look.negated;
            } else {
                sweep_look(li);
            }
        }
        return res != 0;
    }

    // find the result of a lookahead at all positions of the chunk, from right to left:
    // linear in the chunk length, a separate run at each position would be quadratic
    // ok[k] tells if the MATCH of the body can be reached from instruction pc+k at the current position
    void sweep_look(int32_t li) {
        const regex_look & look = prog.looks[li];
        const size_t n = look.end - look.pc;
        std::vector<uint8_t> ok(n);
        std::vector<uint8_t> ok_next(n, 0);
        for (size_t j = e + 1; j-- > b; ) {
            std::fill(ok.begin(), ok.end(), 0);
            // loops jump back, repeat until nothing changes
            for (bool changed = true; changed; ) {
                changed = false;
                for (size_t k = n; k-- > 0; ) {
                    if (ok[k]) {
                        continue;
                    }
                    const regex_inst & in = prog.code[look.pc + k];
                    bool v = false;
                    switch (in.op) {
                        case OP_MATCH: v = true; break;
                        case OP_SET:   v = j < e && ok_next[k + 1] && prog.sets[in.x].match(cpts[j], cats[j]); break;
                        case OP_JMP:   v = ok[in.x - look.pc] != 0; break;
                        case OP_SPLIT: v = ok[in.x - look.pc] || ok[in.y - look.pc]; break;
                        case OP_EOL:   v = j == e && ok[k + 1]; break;
                        case OP_LOOK:  v = ok[k + 1] && check_look(in.x, j); break;
                    }
                    if (v) {
                        ok[k]   = 1;
                        changed = true;
                    }
                }
            }
            memo[li * (e - b + 1) + (j - b)] = (ok[0] != 0) != look.negated;
            std::swap(ok, ok_next);
        }
    }

    // follow the zero-width instructions from pc0, add the threads in priority order
    void add_thread(std::vector<thread> & list, int32_t pc0, size_t start, size_t i) {
        stack.clear();
        stack.push_back(pc0);
        while (!stack.empty()) {
            const int32_t pc = stack.back();
            stack.pop_back();
            if (mark[pc] == gen) {
                continue;
            }
            mark[pc] = gen;
            const regex_inst & in = prog.code[pc];
            switch (in.op) {
                case OP_JMP:
                    stack.push_back(in.x);
                    break;
                case OP_SPLIT:
                    stack.push_back(in.y);
                    stack.push_back(in.x);
                    break;
                case OP_EOL:
                    if (i == e) {
                        stack.push_back(pc + 1);
                    }
                    break;
                case OP_LOOK:
                    if (check_look(in.x, i)) {
                        stack.push_back(pc + 1);
                    }
                    break;
                case OP_SET:
                case OP_MATCH:
                    list.push_back({ pc, start });
                    break;
            }
        }
    }
};

// nullptr if the expression is not supported
std::shared_ptr<const regex_program> regex_program_get(const std::string & expr) {
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<const regex_program>> cache;

    std::lock_guard<std::mutex> lock(mutex);
    const auto it = cache.find(expr);
    if (it != cache.end()) {
        return it->second;
    }
    auto prog = std::make_shared<regex_program>();
    try {
        const regex_node root = regex_parser(expr).parse();
        regex_compiler(*prog).compile(root);
    } catch (const regex_unsupported &) {
        prog = nullptr;
    }
    return cache[expr] = prog;
}

} // namespace

//
// interface
//

bool unicode_regex_split_linear(const std::vector<uint32_t> & cpts, const std::string & regex_expr, std::vector<size_t> & offsets) {
    const auto prog = regex_program_get(regex_expr);
    if (!prog) {
        return false;
    }

    std::vector<uint32_t> cats(cpts.size());
    for (size_t i = 0; i < cpts.size(); ++i) {
        cats[i] = cats_from_cpt(cpts[i]);
    }

    regex_matcher matcher(*prog, cpts.data(), cats.data());

    std::vector<size_t> res;
    res.reserve(offsets.size());

    size_t start = 0;
    for (const size_t offset : offsets) {
        const size_t end = start + offset;
        matcher.set_chunk(start, end);

        size_t prev = start;
        size_t pos  = start;
        size_t ms   = start;
        size_t me   = start;
        size_t no_empty_at = SIZE_MAX;
        while (pos <= end && matcher.search(pos, no_empty_at, ms, me)) {
            if (ms > prev) {
                res.push_back(ms - prev);
            }
            if (me > ms) {
                res.push_back(me - ms);
            }
            prev = me;
            pos  = me;
            // after an empty match, the next match at the same position must not be empty
            no_empty_at = me == ms ? me : SIZE_MAX;
        }
        if (end > prev) {
            res.push_back(end - prev);
        }
        start = end;
    }

    offsets = std::move(res);
    return true;
}

// Lt is not in the flags, and it is in the first case class only
static bool is_titlecase(uint32_t cpt) {
    return cpt == 0x01C5 || cpt == 0x01C8 || cpt == 0x01CB || cpt == 0x01F2 ||
        (cpt >= 0x1F88 && cpt <= 0x1F8F) || (cpt >= 0x1F98 && cpt <= 0x1F9F) || (cpt >= 0x1FA8 && cpt <= 0x1FAF) ||
        cpt == 0x1FBC || cpt == 0x1FCC || cpt == 0x1FFC;
}

bool unicode_regex_split_tekken(const std::vector<uint32_t> & cpts, const std::string & regex_expr, std::vector<size_t> & offsets) {
    // These are the expressions of llama-vocab.cpp, where std::regex could only tell the case of ASCII letters.
    // The splitter follows the expression of the tokenizer files (tekken.json, tokenizer.json):
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|<numbers>|
    //    ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static const std::string words = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*|";
    static const std::string rest  = "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    static const std::string num1  = words + "\\p{N}" + rest;
    static const std::string num3  = words + "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}" + rest;

    const bool group3 = regex_expr == num3;
    if (!group3 && regex_expr != num1) {
        return false;
    }

    std::vector<size_t> res;
    res.reserve(cpts.size() / 4 + offsets.size());

    size_t start = 0;
    for (const size_t offset : offsets) {
        const size_t end = start + offset;

        auto get_cpt = [&](size_t i) -> uint32_t { return i < end ? cpts[i] : 0xFFFFFFFF; };
        auto get_flags = [&](size_t i) { return i < end ? unicode_cpt_flags_from_cpt(cpts[i]) : unicode_cpt_flags{}; };
        auto is_word = [&](size_t i) { const auto f = get_flags(i); return f.is_letter || f.is_accent_mark; };
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}]: marks and letters without case are in both
        auto is_upper = [&](size_t i) { const auto f = get_flags(i); return f.is_accent_mark || (f.is_letter && !f.is_lowercase); };
        auto is_lower = [&](size_t i) { const auto f = get_flags(i); return f.is_accent_mark || (f.is_letter && !f.is_uppercase && !is_titlecase(cpts[i])); };
        // [^\s\p{L}\p{N}]
        auto is_punct = [&](size_t i) { const auto f = get_flags(i); return i < end && !f.is_whitespace && !f.is_letter && !f.is_number; };

        for (size_t pos = start; pos < end; ) {
            const size_t   first = pos;
            const uint32_t cpt   = cpts[pos];
            const auto     flags = get_flags(pos);

            const bool   prefix = cpt != '\r' && cpt != '\n' && !flags.is_letter && !flags.is_number && is_word(pos + 1);
            const size_t word   = pos + prefix;

            if (is_word(word)) {
                // both word alternatives, the first one needs at least one [\p{Ll}\p{Lm}\p{Lo}\p{M}]
                size_t last_lower = word;
                for (pos = word; is_upper(pos); ++pos) {
                    if (is_lower(pos)) {
                        last_lower = pos + 1;
                    }
                }
                if (is_lower(pos)) {
                    while (is_lower(pos)) {
                        ++pos;
                    }
                } else if (last_lower > word) {
                    // the first class gives its last common codepoint back to the second one
                    pos = last_lower;
                } else if (prefix && flags.is_accent_mark) {
                    // the first alternative matches the mark alone, it is tried before the second alternative
                    pos = first + 1;
                }
            } else if (flags.is_number) {
                while (get_flags(pos).is_number) {
                    ++pos;
                }
                // \p{N} or \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the groups of 3 are counted from the right
                const size_t group = group3 ? 3 : 1;
                size_t len = (pos - first) % group;
                if (len > 0) {
                    res.push_back(len);
                }
                for (; first + len < pos; len += group) {
                    res.push_back(group);
                }
                continue;
            } else if (is_punct(pos + (cpt == ' '))) {
                //  ?[^\s\p{L}\p{N}]+[\r\n/]*
                pos += cpt == ' ';
                while (is_punct(pos)) {
                    ++pos;
                }
                while (get_cpt(pos) == '\r' || get_cpt(pos) == '\n' || get_cpt(pos) == '/') {
                    ++pos;
                }
            } else {
                // \s*[\r\n]+|\s+(?!\S)|\s+
                size_t last_newline = pos;
                for (; get_flags(pos).is_whitespace; ++pos) {
                    if (cpts[pos] == '\r' || cpts[pos] == '\n') {
                        last_newline = pos + 1;
                    }
                }
                if (last_newline > first) {
                    pos = last_newline;
                } else if (pos < end && pos - first > 1) {
                    --pos;
                }
            }
            res.push_back(pos - first);
        }
        start = end;
    }

    offsets = std::move(res);
    return true;
}
