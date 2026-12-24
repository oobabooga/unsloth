"""Three modules too long for one small window, each scored by hidden checks: functions right out of 14."""
import json, os, subprocess, sys
HEAD = "Write the Python module {file} in the working directory, using only the standard library, with exactly these {n} functions. Give every function a docstring and type hints, and check its arguments: raise ValueError with a helpful message on bad input. Then test every function yourself and fix what is wrong.\n\n"
TASKS = {}
def task(name, file, specs, checks, ref): TASKS[name] = dict(file=file, prompt=HEAD.format(file=file, n=len(specs)) + "\n".join(f"{i}. {s}" for i, s in enumerate(specs, 1)), checks=checks, ref=ref)
task("words", "words.py", [
 "slugify(text): lower case, every run of characters other than a-z and 0-9 becomes one '-', none at either end",
 "word_counts(text): dict of lower-cased words (letters, digits, apostrophes) to how often they occur",
 "wrap(text, width): list of lines, greedy, words never split; a word longer than width stands alone",
 "caesar(text, shift): shifts letters, keeps case and other characters, any integer shift",
 "is_palindrome(text): ignores case and everything that is not a letter or digit",
 "roman(n): Roman numeral for 1 to 3999",
 "from_roman(text): the reverse of roman; ValueError for anything roman would not write",
 "edit_distance(a, b): Levenshtein distance",
 "common_prefix(words): longest common prefix of a list, '' for an empty list",
 "title_case(text): capitalises each word except 'a', 'an', 'and', 'of', 'the', 'in' unless first",
 "run_length(text): 'aaab' gives 'a3b1'",
 "unrun(text): the reverse of run_length; counts may have several digits",
 "rot_words(text, k): the words rotated left by k places, joined by single spaces",
 "table(rows): text table from a list of lists of strings: columns padded to equal width with spaces, two spaces between columns, no trailing spaces, rows joined by newlines"],
 {"slugify": ["slugify('Hello,  World!')=='hello-world'", "slugify('--A b--')=='a-b'"], "word_counts": ["word_counts(\"Don't stop. don't\")=={\"don't\":2,'stop':1}"],
  "wrap": ["wrap('the quick brown fox',9)==['the quick','brown fox']", "wrap('a extraordinary b',5)==['a','extraordinary','b']"], "caesar": ["caesar('Xyz, a!',3)=='Abc, d!'", "caesar('abc',-27)=='zab'"],
  "is_palindrome": ["is_palindrome('A man, a plan, a canal: Panama') is True", "is_palindrome('ab') is False"], "roman": ["roman(1994)=='MCMXCIV'", "roman(3999)=='MMMCMXCIX'", "raises(lambda:roman(0))"],
  "from_roman": ["from_roman('MCMXCIV')==1994", "raises(lambda:from_roman('IIII'))"], "edit_distance": ["edit_distance('kitten','sitting')==3", "edit_distance('','ab')==2"],
  "common_prefix": ["common_prefix(['flower','flow','flight'])=='fl'", "common_prefix([])==''"], "title_case": ["title_case('the lord of the rings')=='The Lord of the Rings'"],
  "run_length": ["run_length('aaab')=='a3b1'"], "unrun": ["unrun('a12b1')=='a'*12+'b'"], "rot_words": ["rot_words('one two  three',1)=='two three one'", "rot_words('a b c',4)=='b c a'"],
  "table": ["table([['a','bbb'],['cc','d']])=='a   bbb\\ncc  d'"]},
"""
import re
def slugify(t): return re.sub(r'[^a-z0-9]+','-',t.lower()).strip('-')
def word_counts(t):
    d={}
    for w in re.findall(r"[a-z0-9']+",t.lower()): d[w]=d.get(w,0)+1
    return d
def wrap(t,w):
    out=[]
    for x in t.split():
        if out and len(out[-1])+1+len(x)<=w: out[-1]+=' '+x
        else: out.append(x)
    return out
def caesar(t,s): return ''.join(chr((ord(c)-b+s)%26+b) if (b:=65 if c.isupper() else 97) and c.isascii() and c.isalpha() else c for c in t)
def is_palindrome(t): s=[c for c in t.lower() if c.isalnum()]; return s==s[::-1]
R=[(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
def roman(n):
    if not 1<=n<=3999: raise ValueError('n')
    o=''
    for v,s in R:
        while n>=v: o+=s; n-=v
    return o
def from_roman(t):
    for n in range(1,4000):
        if roman(n)==t: return n
    raise ValueError(t)
def edit_distance(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(q[-1]+1,p[j]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
def common_prefix(w):
    import os; return os.path.commonprefix(w)
def title_case(t): return ' '.join(w if i and w in ('a','an','and','of','the','in') else w.capitalize() for i,w in enumerate(t.lower().split()))
def run_length(t): return ''.join(m[1]+str(len(m[0])) for m in re.finditer(r'(.)\\1*',t))
def unrun(t): return ''.join(c*int(n) for c,n in re.findall(r'(\\D)(\\d+)',t))
def rot_words(t,k): w=t.split(); k%=len(w) or 1; return ' '.join(w[k:]+w[:k])
def table(r): W=[max(map(len,c)) for c in zip(*r)]; return '\\n'.join('  '.join(x.ljust(n) for x,n in zip(q,W)).rstrip() for q in r)
""")
task("grids", "grids.py", [
 "transpose(grid): rows become columns",
 "rotate(grid): a quarter turn clockwise",
 "multiply(a, b): matrix product; ValueError when the shapes do not match",
 "determinant(m): of a square matrix, exact for integers",
 "spiral(grid): all values clockwise from the top left corner, inwards",
 "flood_fill(grid, row, col, value): new grid where the 4-connected area of equal values around the cell has the new value",
 "islands(grid): number of 4-connected groups of 1 in a grid of 0 and 1",
 "shortest_path(grid): fewest steps from the top left to the bottom right through cells that are 0, moving in 4 directions; None if there is no way",
 "life_step(grid): one step of Conway's Game of Life; cells outside the grid are dead",
 "neighbours(grid, row, col): values of the up to 8 cells around one, row by row",
 "diagonal_sums(grid): list with the sum of every diagonal going down and right, from the bottom left one to the top right one",
 "pascal(n): the first n rows of Pascal's triangle",
 "saddle_points(grid): sorted list of (row, col) that are the largest of their row and the smallest of their column",
 "render(grid): one string: rows joined by newlines, values joined by single spaces, each padded on the left to the widest value"],
 {"transpose": ["transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]"], "rotate": ["rotate([[1,2],[3,4]])==[[3,1],[4,2]]", "rotate([[1,2,3]])==[[1],[2],[3]]"],
  "multiply": ["multiply([[1,2],[3,4]],[[5,6],[7,8]])==[[19,22],[43,50]]", "raises(lambda:multiply([[1,2]],[[1,2]]))"], "determinant": ["determinant([[2,0,1],[1,3,2],[1,1,1]])==0", "determinant([[0,1],[1,0]])==-1", "determinant([[4,7,2],[3,6,1],[2,5,3]])==9"],
  "spiral": ["spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]", "spiral([[1,2],[3,4],[5,6]])==[1,2,4,6,5,3]"], "flood_fill": ["flood_fill([[1,1,0],[0,1,1]],0,0,7)==[[7,7,0],[0,7,7]]", "flood_fill([[1]],0,0,1)==[[1]]"],
  "islands": ["islands([[1,0,1],[1,0,0],[0,1,1]])==3", "islands([[0]])==0"], "shortest_path": ["shortest_path([[0,1,0],[0,0,0],[1,1,0]])==4", "shortest_path([[0,1],[1,0]]) is None"],
  "life_step": ["life_step([[0,1,0],[0,1,0],[0,1,0]])==[[0,0,0],[1,1,1],[0,0,0]]"], "neighbours": ["neighbours([[1,2,3],[4,5,6],[7,8,9]],1,1)==[1,2,3,4,6,7,8,9]", "neighbours([[1,2],[3,4]],0,0)==[2,3,4]"],
  "diagonal_sums": ["diagonal_sums([[1,2,3],[4,5,6],[7,8,9]])==[7,12,15,8,3]"], "pascal": ["pascal(4)==[[1],[1,1],[1,2,1],[1,3,3,1]]", "pascal(0)==[]"],
  "saddle_points": ["[tuple(p) for p in saddle_points([[9,8,7],[5,3,2],[6,6,7]])]==[(1,0)]"], "render": ["render([[1,22],[333,4]])=='  1  22\\n333   4'"]},
"""
from fractions import Fraction
from collections import deque
def transpose(g): return [list(r) for r in zip(*g)]
def rotate(g): return [list(r) for r in zip(*g[::-1])]
def multiply(a,b):
    if len(a[0])!=len(b): raise ValueError('shape')
    return [[sum(x*y for x,y in zip(r,c)) for c in zip(*b)] for r in a]
def determinant(m):
    if len(m)==1: return m[0][0]
    return sum((-1)**j*m[0][j]*determinant([r[:j]+r[j+1:] for r in m[1:]]) for j in range(len(m)))
def spiral(g):
    g=[list(r) for r in g]; o=[]
    while g: o+=g.pop(0); g=[list(r) for r in zip(*g)][::-1]
    return o
def _area(g,s,ok):
    seen={s}; q=[s]
    while q:
        r,c=q.pop()
        for a,b in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)):
            if 0<=a<len(g) and 0<=b<len(g[0]) and (a,b) not in seen and ok(g[a][b]): seen.add((a,b)); q.append((a,b))
    return seen
def flood_fill(g,r,c,v): S=_area(g,(r,c),lambda x:x==g[r][c]); return [[v if (i,j) in S else x for j,x in enumerate(q)] for i,q in enumerate(g)]
def islands(g):
    seen=set(); n=0
    for i,q in enumerate(g):
        for j,x in enumerate(q):
            if x==1 and (i,j) not in seen: seen|=_area(g,(i,j),lambda y:y==1); n+=1
    return n
def shortest_path(g):
    if g[0][0] or g[-1][-1]: return None
    d={(0,0):0}; q=deque(d)
    while q:
        r,c=q.popleft()
        for a,b in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)):
            if 0<=a<len(g) and 0<=b<len(g[0]) and (a,b) not in d and not g[a][b]: d[a,b]=d[r,c]+1; q.append((a,b))
    return d.get((len(g)-1,len(g[0])-1))
def neighbours(g,r,c): return [g[a][b] for a in range(r-1,r+2) for b in range(c-1,c+2) if (a,b)!=(r,c) and 0<=a<len(g) and 0<=b<len(g[0])]
def life_step(g): return [[int((s:=sum(neighbours(g,i,j)))==3 or (x==1 and s==2)) for j,x in enumerate(q)] for i,q in enumerate(g)]
def diagonal_sums(g):
    R,C=len(g),len(g[0]); return [sum(g[i][i+k] for i in range(R) if 0<=i+k<C) for k in range(-R+1,C)]
def pascal(n):
    o=[]
    for i in range(n): o.append([1]*(i+1) if i<2 else [1]+[a+b for a,b in zip(o[-1],o[-1][1:])]+[1])
    return o
def saddle_points(g): return [(i,j) for i,r in enumerate(g) for j,x in enumerate(r) if x==max(r) and x==min(q[j] for q in g)]
def render(g): w=max(len(str(x)) for r in g for x in r); return '\\n'.join(' '.join(str(x).rjust(w) for x in r) for r in g)
""")
task("ledger", "ledger.py", [
 "parse_amount(text): '1,234.50' or '$12' or '-3.5' to an integer number of cents",
 "format_amount(cents): 123450 gives '1,234.50', negative with a leading '-'",
 "parse_line(line): 'YYYY-MM-DD;category;amount;note' to a dict with date, category, cents, note; spaces around fields removed",
 "to_line(entry): the reverse of parse_line",
 "total(entries): sum of cents",
 "by_category(entries): dict of category to its sum of cents",
 "by_month(entries): dict of 'YYYY-MM' to its sum of cents",
 "between(entries, start, end): entries dated from start to end, both included, in date order",
 "largest(entries, n): the n entries with the largest amount regardless of sign, largest first",
 "running_balance(entries, opening): list of the balance after each entry",
 "search(entries, text): entries whose note or category contains text, ignoring case",
 "split_evenly(cents, people): list of whole cents that add up to the total and differ by at most one, larger shares first",
 "monthly_payment(cents, yearly_percent, months): fixed monthly loan payment in cents, rounded; works for 0 percent too",
 "report(entries): text with one line 'category: amount' per category sorted by name, amounts from format_amount, and a last line 'total: amount'"],
 {"parse_amount": ["parse_amount('1,234.50')==123450", "parse_amount('$12')==1200", "parse_amount('-3.5')==-350", "raises(lambda:parse_amount('abc'))"], "format_amount": ["format_amount(123450)=='1,234.50'", "format_amount(-5)=='-0.05'"],
  "parse_line": ["parse_line('2026-01-05; food ;12.30; lunch, with Ann ')=={'date':'2026-01-05','category':'food','cents':1230,'note':'lunch, with Ann'}", "raises(lambda:parse_line('a;b'))"],
  "to_line": ["parse_line(to_line(E[0]))==E[0]"], "total": ["total(E)==700"], "by_category": ["by_category(E)=={'food':-300,'pay':1000}"], "by_month": ["by_month(E)=={'2026-01':900,'2026-02':-200}"],
  "between": ["[e['cents'] for e in between(E,'2026-01-05','2026-01-31')]==[-100,1000]"], "largest": ["[e['cents'] for e in largest(E,2)]==[1000,-200]"], "running_balance": ["running_balance(E,50)==[-50,-250,750]"],
  "search": ["[e['cents'] for e in search(E,'LUN')]==[-100]", "[e['cents'] for e in search(E,'foo')]==[-100,-200]"], "split_evenly": ["split_evenly(100,3)==[34,33,33]", "raises(lambda:split_evenly(1,0))"],
  "monthly_payment": ["monthly_payment(1000000,6,12)==86066", "monthly_payment(1200,0,12)==100"], "report": ["report(E)=='food: -3.00\\npay: 10.00\\ntotal: 7.00'"]},
"""
import re, datetime
def parse_amount(t):
    m=re.fullmatch(r'(-?)\\$?(-?)([\\d,]+)(?:\\.(\\d{1,2}))?',t.strip())
    if not m: raise ValueError(t)
    v=int(m[3].replace(',',''))*100+int((m[4] or '0').ljust(2,'0')); return -v if m[1] or m[2] else v
def format_amount(c): return ('-' if c<0 else '')+f'{abs(c)//100:,}.{abs(c)%100:02d}'
def parse_line(l):
    p=[x.strip() for x in l.split(';',3)]
    if len(p)!=4: raise ValueError(l)
    datetime.date.fromisoformat(p[0]); return dict(date=p[0],category=p[1],cents=parse_amount(p[2]),note=p[3])
def to_line(e): return f"{e['date']};{e['category']};{format_amount(e['cents'])};{e['note']}"
def total(E): return sum(e['cents'] for e in E)
def _by(E,k):
    d={}
    for e in E: d[k(e)]=d.get(k(e),0)+e['cents']
    return d
def by_category(E): return _by(E,lambda e:e['category'])
def by_month(E): return _by(E,lambda e:e['date'][:7])
def between(E,a,b): return sorted((e for e in E if a<=e['date']<=b),key=lambda e:e['date'])
def largest(E,n): return sorted(E,key=lambda e:-abs(e['cents']))[:n]
def running_balance(E,o):
    r=[]
    for e in E: o+=e['cents']; r.append(o)
    return r
def search(E,t): return [e for e in E if t.lower() in e['note'].lower() or t.lower() in e['category'].lower()]
def split_evenly(c,p):
    if p<1: raise ValueError('people')
    return [c//p+(i<c%p) for i in range(p)]
def monthly_payment(c,y,m): r=y/1200; return round(c/m if not r else c*r/(1-(1+r)**-m))
def report(E): return '\\n'.join([f'{k}: {format_amount(v)}' for k,v in sorted(by_category(E).items())]+[f'total: {format_amount(total(E))}'])
""")
DISHES = "pancakes, lentil soup, tomato risotto, bean chili, apple pie, potato salad, vegetable curry, mushroom omelette, banana bread, pea soup, spinach lasagne, rice pudding, carrot cake, bread rolls".split(", ")
RECIPES = ("Ingredients", "Preparation", "Nutrition")
TASKS["recipes"] = dict(file="recipes.txt", checks={}, ref="\n".join(f"## {d.title()}\n\n" + "\n".join(f"{h}:\n" + "".join(f"  - {h} {d} {k}\n" for k in range(8)) for h in RECIPES) for d in DISHES),
 prompt="Write a small cookbook as the plain text file recipes.txt in the working directory. It has these fourteen recipes, in this order: " + ", ".join(DISHES) + ".\n\nEach recipe begins with a line '## ' and its name, and then has the same three parts, each under a line of its own: 'Ingredients:', 'Preparation:' and 'Nutrition:'. Below each of these lines every entry is a line that starts with two spaces and a dash. Give every recipe at least eight ingredients with amounts, at least eight full sentences of preparation with times and temperatures, and four lines of nutrition per serving. Write out every recipe in full.")
def score_recipes(path):
    import re
    text = open(path, errors="replace").read(); parts = re.split(r"(?m)^## +", text)[1:]; good, wrong = {}, []
    for part in parts:
        name = part.split("\n", 1)[0].strip().lower()
        entries = [len(re.findall(r"(?m)^ +[-*\d]", m[1])) if (m := re.search(rf"(?ms)^{h}:?[ \t]*\n(.*?)(?=^\S|\Z)", part)) else 0 for h in RECIPES]
        good[name] = good.get(name) or all(n >= least for n, least in zip(entries, (5, 5, 3)))
    found = {d: next((v for k, v in good.items() if d in k), None) for d in DISHES}
    return dict(right=sum(v is True for v in found.values()), there=sum(v is not None for v in found.values()), of=14, error="", wrong=[d for d, v in found.items() if v is not True], sections=len(parts), chars=len(text))
RUN = r'''
import json,sys,signal,importlib.util,io,contextlib
def raises(f):
    try: f()
    except ValueError: return True
    except Exception: return False
    return False
E=[dict(date='2026-01-05',category='food',cents=-100,note='Lunch'),dict(date='2026-02-01',category='food',cents=-200,note='Dinner'),dict(date='2026-01-20',category='pay',cents=1000,note='January')]
def late(*_): raise TimeoutError
signal.signal(signal.SIGALRM,late); sys.argv=["x"]
C=json.loads(sys.stdin.read()); G={"raises":raises,"E":E}; err=""
try:
    signal.alarm(20)
    with contextlib.redirect_stdout(io.StringIO()):
        s=importlib.util.spec_from_file_location("m",C["path"]); m=importlib.util.module_from_spec(s); sys.modules["m"]=m; s.loader.exec_module(m)
    G.update({k:v for k,v in vars(m).items() if not k.startswith("__") and k not in ("raises","E")})
except BaseException as e: err=repr(e)[:200]
finally: signal.alarm(0)
R={}
for name,checks in C["checks"].items():
    ok=name in G and not err
    for c in checks:
        if not ok: break
        try:
            signal.alarm(5)
            with contextlib.redirect_stdout(io.StringIO()): ok=bool(eval(c,G))
        except BaseException: ok=False
        finally: signal.alarm(0)
    R[name]=[bool(ok),name in G]
print("SCORE"+json.dumps(dict(right=sum(v[0] for v in R.values()),there=sum(v[1] for v in R.values()),of=len(R),error=err,wrong=[k for k,v in R.items() if not v[0]])))
'''
def score(name, folder):
    path = os.path.join(folder, TASKS[name]["file"])
    if not os.path.exists(path): return dict(right=0, there=0, of=14, error="no file", wrong=[])
    if name == "recipes": return score_recipes(path)
    p = subprocess.run([sys.executable, "-I", "-c", RUN], input=json.dumps(dict(path=path, checks=TASKS[name]["checks"])), capture_output=True, text=True, timeout=200, cwd=folder)
    line = next((l for l in p.stdout.splitlines() if l.startswith("SCORE")), None)
    return json.loads(line[5:]) if line else dict(right=0, there=0, of=14, error=(p.stderr or "no output")[-200:], wrong=[])
if __name__ == "__main__":
    import tempfile
    for n, t in TASKS.items():
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, t["file"]), "w").write(t["ref"]); print(n, len(t["prompt"]), "prompt chars", score(n, d))
            open(os.path.join(d, t["file"]), "w").write(t["ref"][:len(t["ref"])//2]); print("   half a file:", score(n, d)); os.remove(os.path.join(d, t["file"])); print("   no file:", score(n, d)["error"])
