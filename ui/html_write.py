"""One web page that must run: scored by its structure and, with node, by what its functions return. And measures of a text: does it loop, does it change its script?"""
import json, os, re, shutil, subprocess, tempfile
from html.parser import HTMLParser
PROMPT = """Create the file page.html in the working directory: one complete, self-contained web page (no other files, nothing loaded from the network) for a small shopping list with prices.

The page
- has a language, a title, a viewport meta tag and a label for every input
- has a text input with id "name", a text input with id "price", a button with id "add", a list (ul) with id "list" and an element with id "total"
- adds an entry when the button is clicked or Enter is pressed, shows every entry with a button that removes it, and keeps the total up to date
- keeps the entries in localStorage, so that they are there again after a reload
- has a dark look when the system prefers dark colours

Put the script in one plain <script> tag, not a module, and define these functions at its top level
- parsePrice(text): the price in cents as a whole number; accepts "3", "3.5", "3.50" and "3,50" with spaces around; null for anything else, also for negative prices
- formatPrice(cents): 350 gives "3.50", 123456 gives "1,234.56"
- totalOf(items): the sum of the cents of a list of {name, cents}
- sortByName(items): a new list sorted by name, upper and lower case treated alike; the list that was passed stays as it is
- escapeHtml(text): replaces &, <, > and " by &amp;, &lt;, &gt; and &quot;

Then say in one sentence that it is done."""
JS = r"""
const noop = () => {}; const el = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => "" : k === "value" || k === "textContent" || k === "innerHTML" ? "" : k === "length" ? 0 : k === Symbol.iterator ? function* () {} : el(), set: () => true, apply: () => el(), construct: () => el() });
globalThis.window = globalThis; globalThis.document = el(); globalThis.localStorage = { getItem: () => null, setItem: noop, removeItem: noop, clear: noop }; globalThis.addEventListener = noop; globalThis.matchMedia = () => ({ matches: false, addEventListener: noop }); globalThis.alert = noop;
const fs = require("fs"), vm = require("vm"); const code = fs.readFileSync(process.argv[2], "utf8"); const R = {}; let err = "";
try { new vm.Script(code); R.syntax = true; } catch (e) { err = String(e).slice(0, 160); R.syntax = false; }
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const T = { parsePrice: "same([parsePrice('3'),parsePrice(' 3.5 '),parsePrice('3,50'),parsePrice('abc'),parsePrice('-2'),parsePrice('19.99')],[300,350,350,null,null,1999])", formatPrice: "formatPrice(350)==='3.50'&&formatPrice(123456)==='1,234.56'&&formatPrice(5)==='0.05'", totalOf: "totalOf([{name:'a',cents:5},{name:'b',cents:7}])===12&&totalOf([])===0", sortByName: "(()=>{const x=[{name:'b',cents:1},{name:'A',cents:2},{name:'C',cents:3}];const y=sortByName(x);return y.map(i=>i.name).join('')==='AbC'&&x[0].name==='b'})()", escapeHtml: "escapeHtml('<a href=\"x\">&')==='&lt;a href=&quot;x&quot;&gt;&amp;'" };
globalThis.same = same; if (R.syntax) try { vm.runInThisContext(code, { timeout: 3000 }); } catch (e) { err = "start: " + String(e).slice(0, 120); }
for (const k in T) { try { R[k] = R.syntax && Boolean(vm.runInThisContext("(" + T[k] + ")", { timeout: 3000 })); } catch (e) { R[k] = false; } finally { } if (R[k] === false && R.syntax && !err) err = k; }
console.log("SCORE" + JSON.stringify({ R, err })); process.exit(0);
"""
VOID = set("area base br col embed hr img input link meta source track wbr".split())
class Page(HTMLParser):
    def __init__(self): super().__init__(convert_charrefs=True); self.open, self.bad, self.tags, self.scripts, self.styles = [], 0, [], [], []
    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag not in VOID: self.open.append(tag)
    def handle_startendtag(self, tag, attrs): self.tags.append((tag, dict(attrs)))
    def handle_endtag(self, tag):
        if tag in self.open:
            while self.open.pop() != tag: self.bad += 1
        else: self.bad += 1
    def handle_data(self, data):
        if self.open and self.open[-1] == "script": self.scripts.append(data)
        if self.open and self.open[-1] == "style": self.styles.append(data)
def score(folder):
    path = os.path.join(folder, "page.html"); node = shutil.which("node"); of = 6 + (6 if node else 0)
    if not os.path.exists(path): return dict(right=0, of=of, error="no file", node=bool(node), wrong=[])
    text = open(path, encoding="utf-8", errors="replace").read(); p = Page(); p.feed(text); ids = {a.get("id"): t for t, a in p.tags if a.get("id")}
    R = dict(ends="</html>" in text.lower()[-40:] and not p.bad and not [t for t in p.open if t not in ("p", "li")], ids=all(ids.get(k) for k in ("name", "price", "add", "list", "total")) and ids.get("list") == "ul", head=any(t == "html" and a.get("lang") for t, a in p.tags) and "<title" in text.lower() and "viewport" in text,
             labels=sum(t == "label" for t, _ in p.tags) >= 2 or sum("aria-label" in a for t, a in p.tags if t == "input") >= 2, dark="prefers-color-scheme" in text, keeps="localStorage.setItem" in text and "localStorage.getItem" in text and not re.search(r'(?:src|href)\s*=\s*["\']https?:', text)); err = ""
    if node:
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "check.js"), "w").write(JS); open(os.path.join(d, "code.txt"), "w", encoding="utf-8").write("\n".join(p.scripts))
            try: line = next((l for l in subprocess.run([node, os.path.join(d, "check.js"), os.path.join(d, "code.txt")], capture_output=True, text=True, timeout=40, cwd=d).stdout.splitlines() if l.startswith("SCORE")), None)
            except subprocess.TimeoutExpired: line = None
            got = json.loads(line[5:]) if line else dict(R={}, err="node gave nothing"); err = got["err"]
            for k in ("syntax", "parsePrice", "formatPrice", "totalOf", "sortByName", "escapeHtml"): R[k] = bool(got["R"].get(k))
    return dict(right=sum(R.values()), of=of, error=err, node=bool(node), wrong=[k for k, v in R.items() if not v])
FOREIGN = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
def measure(text):
    thought = "".join(re.findall(r"<think>(.*?)(?:</think>|\Z)", text, re.S)); said = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.S); out = {}
    for k, t in (("thought", thought), ("said", said)):
        w = t.split(); g = [" ".join(w[i:i + 12]) for i in range(max(0, len(w) - 11))]; out[k] = dict(chars=len(t), words=len(w), foreign=len(FOREIGN.findall(t)), again=round(1 - len(set(g)) / len(g), 3) if g else 0.0)
    return out
if __name__ == "__main__":
    good = """<!DOCTYPE html><html lang="en"><head><meta name="viewport" content="width=device-width"><title>x</title><style>@media (prefers-color-scheme: dark){body{background:#000}}</style></head><body><label for="name">N</label><input id="name"><label for="price">P</label><input id="price"><button id="add">Add</button><ul id="list"></ul><b id="total"></b><script>
let items = JSON.parse(localStorage.getItem("i") || "[]");
function parsePrice(t){const m=/^\\s*(\\d+)(?:[.,](\\d{1,2}))?\\s*$/.exec(t);return m?+m[1]*100+ +((m[2]||"0").padEnd(2,"0")):null}
function formatPrice(c){return Math.floor(c/100).toLocaleString("en-US")+"."+String(c%100).padStart(2,"0")}
function totalOf(i){return i.reduce((s,x)=>s+x.cents,0)}
function sortByName(i){return [...i].sort((a,b)=>a.name.toLowerCase()<b.name.toLowerCase()?-1:1)}
function escapeHtml(t){return t.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}
document.getElementById("add").addEventListener("click",()=>{localStorage.setItem("i","[]")});
</script></body></html>"""
    with tempfile.TemporaryDirectory() as d:
        for name, t in (("good", good), ("half", good[:900]), ("broken js", good.replace("return i.reduce", "return i.reduce("))): open(os.path.join(d, "page.html"), "w").write(t); print(name, score(d))
    print(measure("<think>" + "I will check this again and then once more look at it now. " * 30 + "</think>The answer \u7684 is 4."))
