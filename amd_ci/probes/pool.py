"""Small functions a 4B model can write, each with a reference and checks. A file of many of them outgrows a small window."""
F = {}
def f(name, sig, spec, checks):
    def keep(ref): F[name] = dict(sig=sig, spec=spec, checks=checks, ref=ref); return ref
    return keep
import re, math
from collections import Counter
@f("slugify", "slugify(text)", "lower-case, every run of characters other than a-z and 0-9 becomes one '-', no '-' at either end", [("slugify('Hello, World!')", "hello-world"), ("slugify('  A  b--C ')", "a-b-c")])
def slugify(text): return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
@f("chunk_list", "chunk_list(items, size)", "list of consecutive slices of at most size items; ValueError if size < 1", [("chunk_list([1,2,3,4,5],2)", [[1,2],[3,4],[5]]), ("raises(ValueError, chunk_list, [1], 0)", True)])
def chunk_list(items, size):
    if size < 1: raise ValueError
    return [items[i:i+size] for i in range(0, len(items), size)]
@f("flatten", "flatten(nested)", "flatten lists nested to any depth into one list", [("flatten([1,[2,[3,[]],4]])", [1,2,3,4])])
def flatten(n):
    out = []
    for x in n: out += flatten(x) if isinstance(x, list) else [x]
    return out
@f("is_palindrome", "is_palindrome(text)", "True if the letters and digits read the same backwards, ignoring case", [("is_palindrome('A man, a plan, a canal: Panama')", True), ("is_palindrome('ab')", False)])
def is_palindrome(t): s = [c.lower() for c in t if c.isalnum()]; return s == s[::-1]
@f("to_roman", "to_roman(n)", "Roman numeral for 1 to 3999; ValueError outside", [("to_roman(1994)", "MCMXCIV"), ("to_roman(49)", "XLIX"), ("raises(ValueError, to_roman, 0)", True)])
def to_roman(n):
    if not 1 <= n <= 3999: raise ValueError
    out = ""
    for v, s in zip((1000,900,500,400,100,90,50,40,10,9,5,4,1), "M CM D CD C XC L XL X IX V IV I".split()):
        out += s * (n // v); n %= v
    return out
@f("from_roman", "from_roman(text)", "integer value of a Roman numeral", [("from_roman('MCMXCIV')", 1994), ("from_roman('XLIX')", 49)])
def from_roman(t):
    v = dict(I=1,V=5,X=10,L=50,C=100,D=500,M=1000); s = [v[c] for c in t]; return sum(-a if a < b else a for a, b in zip(s, s[1:]+[0]))
@f("word_count", "word_count(text)", "dict of lower-case words (runs of letters) to how often they occur", [("word_count('The cat the DOG')", {"the":2,"cat":1,"dog":1})])
def word_count(t): return dict(Counter(re.findall(r"[a-z]+", t.lower())))
@f("clamp", "clamp(value, low, high)", "value limited to the range low to high", [("clamp(5,1,3)", 3), ("clamp(-1,0,9)", 0), ("clamp(2,1,3)", 2)])
def clamp(v, a, b): return max(a, min(b, v))
@f("gcd_all", "gcd_all(numbers)", "greatest common divisor of a non-empty list of positive integers", [("gcd_all([12,18,30])", 6), ("gcd_all([7])", 7)])
def gcd_all(n): return math.gcd(*n)
@f("is_prime", "is_prime(n)", "True if n is a prime number", [("[k for k in range(20) if is_prime(k)]", [2,3,5,7,11,13,17,19]), ("is_prime(-3)", False)])
def is_prime(n): return n > 1 and all(n % k for k in range(2, int(n**.5)+1))
@f("prime_factors", "prime_factors(n)", "sorted list of prime factors with repeats", [("prime_factors(360)", [2,2,2,3,3,5]), ("prime_factors(13)", [13])])
def prime_factors(n):
    out, k = [], 2
    while n > 1:
        while n % k == 0: out.append(k); n //= k
        k += 1
    return out
@f("fib", "fib(n)", "list of the first n Fibonacci numbers starting 0, 1", [("fib(7)", [0,1,1,2,3,5,8]), ("fib(0)", []), ("fib(1)", [0])])
def fib(n):
    out = [0,1]
    while len(out) < n: out.append(out[-1]+out[-2])
    return out[:n]
@f("transpose", "transpose(matrix)", "rows and columns of a list of lists swapped, as lists", [("transpose([[1,2,3],[4,5,6]])", [[1,4],[2,5],[3,6]])])
def transpose(m): return [list(r) for r in zip(*m)]
@f("rle_encode", "rle_encode(text)", "run-length encoding as a string, count then character: 'aab' gives '2a1b'", [("rle_encode('aaabcc')", "3a1b2c"), ("rle_encode('')", "")])
def rle_encode(t): return "".join(f"{len(m.group(0))}{m.group(1)}" for m in re.finditer(r"(.)\1*", t, re.S))
@f("rle_decode", "rle_decode(text)", "undo the encoding '3a1b' to 'aaab'; counts can have several digits", [("rle_decode('3a1b2c')", "aaabcc"), ("rle_decode('12x')", "x"*12)])
def rle_decode(t): return "".join(int(n)*c for n, c in re.findall(r"(\d+)(\D)", t))
@f("caesar", "caesar(text, shift)", "shift letters a-z and A-Z by shift places, wrapping round, everything else unchanged", [("caesar('xyz, ABC', 3)", "abc, DEF"), ("caesar('abc', -1)", "zab")])
def caesar(t, k): return "".join(chr((ord(c)-b+k)%26+b) if c.isalpha() and c.isascii() and (b := 65 if c.isupper() else 97) else c for c in t)
@f("median", "median(numbers)", "median of a non-empty list, the mean of the middle two when the length is even", [("median([3,1,2])", 2), ("median([4,1,3,2])", 2.5)])
def median(n): s = sorted(n); m = len(s)//2; return s[m] if len(s) % 2 else (s[m-1]+s[m])/2
@f("moving_average", "moving_average(numbers, window)", "list of means of every full window of that many consecutive numbers", [("moving_average([1,2,3,4],2)", [1.5,2.5,3.5]), ("moving_average([1],2)", [])])
def moving_average(n, w): return [sum(n[i:i+w])/w for i in range(len(n)-w+1)]
@f("group_by_length", "group_by_length(words)", "dict from word length to the list of words of that length, in their order", [("group_by_length(['a','bb','c'])", {1:["a","c"],2:["bb"]})])
def group_by_length(w):
    d = {}
    for x in w: d.setdefault(len(x), []).append(x)
    return d
@f("dedupe", "dedupe(items)", "items without repeats, the first of each kept in order", [("dedupe([3,1,3,2,1])", [3,1,2])])
def dedupe(i): return list(dict.fromkeys(i))
@f("rotate", "rotate(items, k)", "new list rotated right by k places; k may be larger than the list; an empty list stays empty", [("rotate([1,2,3,4],1)", [4,1,2,3]), ("rotate([1,2,3],4)", [3,1,2]), ("rotate([],3)", [])])
def rotate(i, k): k = k % len(i) if i else 0; return i[-k:]+i[:-k] if k else list(i)
@f("parse_duration", "parse_duration(text)", "seconds in a text such as '1h30m5s'; any part can be missing", [("parse_duration('1h30m5s')", 5405), ("parse_duration('45m')", 2700), ("parse_duration('10s')", 10)])
def parse_duration(t): return sum(int(n)*dict(h=3600,m=60,s=1)[u] for n, u in re.findall(r"(\d+)([hms])", t))
@f("format_duration", "format_duration(seconds)", "'H:MM:SS' with minutes and seconds in two digits", [("format_duration(3661)", "1:01:01"), ("format_duration(59)", "0:00:59")])
def format_duration(s): return f"{s//3600}:{s//60%60:02}:{s%60:02}"
@f("human_size", "human_size(count)", "bytes as text with one decimal and the unit B, KB, MB or GB, dividing by 1024 while the value is 1024 or more", [("human_size(512)", "512.0 B"), ("human_size(1536)", "1.5 KB"), ("human_size(5*1024**2)", "5.0 MB")])
def human_size(n):
    for u in ("B","KB","MB"):
        if n < 1024: return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} GB"
@f("balanced", "balanced(text)", "True if every bracket of ()[]{} is closed in the right order, other characters ignored", [("balanced('a(b[c]{d})')", True), ("balanced('(]')", False), ("balanced('((')", False)])
def balanced(t):
    st = []
    for c in t:
        if c in "([{": st.append(c)
        elif c in ")]}":
            if not st or "([{".index(st.pop()) != ")]}".index(c): return False
    return not st
@f("title_case", "title_case(text)", "first letter of every space-separated word upper-case, the rest lower-case, single spaces between", [("title_case('hELLO  wORLD')", "Hello World")])
def title_case(t): return " ".join(w[:1].upper()+w[1:].lower() for w in t.split())
@f("snake_to_camel", "snake_to_camel(name)", "'my_long_name' to 'myLongName'", [("snake_to_camel('my_long_name')", "myLongName"), ("snake_to_camel('one')", "one")])
def snake_to_camel(n): a, *b = n.split("_"); return a + "".join(x.capitalize() for x in b)
@f("camel_to_snake", "camel_to_snake(name)", "'myLongName' to 'my_long_name'", [("camel_to_snake('myLongName')", "my_long_name"), ("camel_to_snake('one')", "one")])
def camel_to_snake(n): return re.sub(r"([A-Z])", lambda m: "_"+m.group(1).lower(), n)
@f("binary_search", "binary_search(items, target)", "index of target in a sorted list, or -1", [("binary_search([1,3,5,7],5)", 2), ("binary_search([1,3],4)", -1), ("binary_search([],1)", -1)])
def binary_search(i, t): return i.index(t) if t in i else -1
@f("merge_sorted", "merge_sorted(a, b)", "one sorted list from two sorted lists", [("merge_sorted([1,4],[2,3,9])", [1,2,3,4,9]), ("merge_sorted([],[1])", [1])])
def merge_sorted(a, b): return sorted(a+b)
@f("hamming", "hamming(a, b)", "number of positions where two strings differ; ValueError if the lengths differ", [("hamming('karolin','kathrin')", 3), ("raises(ValueError, hamming, 'a', 'ab')", True)])
def hamming(a, b):
    if len(a) != len(b): raise ValueError
    return sum(x != y for x, y in zip(a, b))
@f("edit_distance", "edit_distance(a, b)", "Levenshtein distance of two strings", [("edit_distance('kitten','sitting')", 3), ("edit_distance('','abc')", 3)])
def edit_distance(a, b):
    p = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j]+1, q[-1]+1, p[j-1]+(x != y)))
        p = q
    return p[-1]
@f("digit_sum", "digit_sum(n)", "sum of the decimal digits of an integer, its sign ignored", [("digit_sum(-493)", 16), ("digit_sum(0)", 0)])
def digit_sum(n): return sum(map(int, str(abs(n))))
@f("to_base", "to_base(n, base)", "digits of a non-negative integer in base 2 to 16 as an upper-case string", [("to_base(255,16)", "FF"), ("to_base(5,2)", "101"), ("to_base(0,7)", "0")])
def to_base(n, b):
    out = ""
    while True:
        out = "0123456789ABCDEF"[n % b] + out; n //= b
        if not n: return out
@f("invert_dict", "invert_dict(mapping)", "values become keys, each with the sorted list of keys that had it", [("invert_dict({'a':1,'b':2,'c':1})", {1:["a","c"],2:["b"]})])
def invert_dict(m):
    d = {}
    for k in sorted(m): d.setdefault(m[k], []).append(k)
    return d
@f("deep_get", "deep_get(data, path, default=None)", "value at a dotted path of dict keys such as 'a.b.c', or default when a key is missing", [("deep_get({'a':{'b':3}},'a.b')", 3), ("deep_get({'a':1},'a.x','no')", "no"), ("deep_get({}, 'q')", None)])
def deep_get(d, p, default=None):
    for k in p.split("."):
        if not isinstance(d, dict) or k not in d: return default
        d = d[k]
    return d
@f("wrap_text", "wrap_text(text, width)", "list of lines of whole words, each at most width characters, filled greedily", [("wrap_text('the quick brown fox',9)", ["the quick","brown fox"]), ("wrap_text('a b c',1)", ["a","b","c"])])
def wrap_text(t, w):
    out = []
    for x in t.split():
        if out and len(out[-1])+1+len(x) <= w: out[-1] += " "+x
        else: out.append(x)
    return out
@f("mask_email", "mask_email(address)", "keep the first character of the name and the whole domain, replace the other name characters by '*'", [("mask_email('anna@site.org')", "a***@site.org"), ("mask_email('b@x.io')", "b@x.io")])
def mask_email(a): n, d = a.split("@"); return n[0]+"*"*(len(n)-1)+"@"+d
@f("luhn_ok", "luhn_ok(number)", "True if a string of digits passes the Luhn check", [("luhn_ok('79927398713')", True), ("luhn_ok('79927398710')", False)])
def luhn_ok(n): return sum(sum(divmod(int(c)*2, 10)) if i % 2 else int(c) for i, c in enumerate(reversed(n))) % 10 == 0
@f("leap_year", "leap_year(year)", "True if the Gregorian year is a leap year", [("[y for y in (1900,2000,2023,2024) if leap_year(y)]", [2000,2024])])
def leap_year(y): return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
@f("day_of_year", "day_of_year(year, month, day)", "1 for 1 January, counting leap days", [("day_of_year(2024,3,1)", 61), ("day_of_year(2023,3,1)", 60), ("day_of_year(2023,12,31)", 365)])
def day_of_year(y, m, d): return sum([31, 29 if leap_year(y) else 28, 31,30,31,30,31,31,30,31,30][:m-1]) + d
@f("intersect", "intersect(a, b)", "items of a that are also in b, in a's order, without repeats", [("intersect([3,1,2,3],[3,2])", [3,2])])
def intersect(a, b): return [x for x in dict.fromkeys(a) if x in b]
@f("pairs_with_sum", "pairs_with_sum(numbers, target)", "sorted list of (small, large) tuples of two different positions that add up to target, each pair of values once", [("pairs_with_sum([1,5,3,3,7],6)", [(1,5),(3,3)]), ("pairs_with_sum([1],2)", [])])
def pairs_with_sum(n, t): return sorted({tuple(sorted((n[i], n[j]))) for i in range(len(n)) for j in range(i) if n[i]+n[j] == t})
@f("matrix_multiply", "matrix_multiply(a, b)", "product of two matrices given as lists of rows", [("matrix_multiply([[1,2],[3,4]],[[5,6],[7,8]])", [[19,22],[43,50]])])
def matrix_multiply(a, b): return [[sum(x*y for x, y in zip(r, c)) for c in zip(*b)] for r in a]
@f("spiral", "spiral(matrix)", "values of a matrix in clockwise spiral order from the top left", [("spiral([[1,2,3],[4,5,6],[7,8,9]])", [1,2,3,6,9,8,7,4,5]), ("spiral([[1,2]])", [1,2])])
def spiral(m):
    m, out = [list(r) for r in m], []
    while m: out += m.pop(0); m = [list(r) for r in zip(*m)][::-1]
    return out
@f("top_n", "top_n(scores, n)", "names of the n highest scores in a dict, highest first, ties by name", [("top_n({'a':1,'b':3,'c':3},2)", ["b","c"])])
def top_n(s, n): return sorted(s, key=lambda k: (-s[k], k))[:n]
@f("percent_change", "percent_change(old, new)", "change in percent rounded to two decimals; ValueError when old is 0", [("percent_change(80,100)", 25.0), ("percent_change(3,2)", -33.33), ("raises(ValueError, percent_change, 0, 1)", True)])
def percent_change(o, n):
    if o == 0: raise ValueError
    return round((n-o)/o*100, 2)
@f("compound", "compound(amount, rate, years)", "amount after yearly compound interest of rate percent, rounded to two decimals", [("compound(1000,5,2)", 1102.5), ("compound(100,0,9)", 100)])
def compound(a, r, y): return round(a*(1+r/100)**y, 2)
def raises(kind, fn, *a):
    try: fn(*a)
    except kind: return True
    except Exception: return False
    return False
if __name__ == "__main__":
    g = {**{k: v["ref"] for k, v in F.items()}, "raises": raises}; bad = 0
    for k, v in F.items():
        for e, want in v["checks"]:
            got = eval(e, dict(g))
            if got != want: bad += 1; print("REF", k, e, got, want)
    print(len(F), "functions,", sum(len(v["checks"]) for v in F.values()), "checks, wrong references:", bad)
