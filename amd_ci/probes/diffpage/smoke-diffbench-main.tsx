import "./src/index.css";
import { applyCodeBlockContainment } from "@/components/assistant-ui/code-block-containment";
import { DiffView } from "@/components/diff-view";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";

const q = new URLSearchParams(location.search);
const mode = q.get("mode") ?? "file";
const rows = Number(q.get("rows") ?? 4800);
const files = Number(q.get("files") ?? 40);
const wrap = q.get("wrap") === "1";
const split = q.get("split") === "1";
let seed = 7;
const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
const names = ["loader", "tokens", "batch", "total", "handle", "rows", "path", "index", "state", "value"];
const pick = () => names[Math.floor(rnd() * names.length)];
const code = (n: number) => `${"    ".repeat(1 + Math.floor(rnd() * 3))}${pick()}_${n} = compute_${pick()}(${pick()}, "${pick()} ${n}", limit=${Math.floor(rnd() * 999)})  # ${pick()} ${pick()}`;
function makeDiff(count: number): string {
  const out = [`@@ -1,${count} +1,${count} @@ def main():`];
  for (let n = 0; out.length <= count; n++) {
    const base = code(n);
    if (n % 4 === 1) out.push(`-${base}`, `+${base.replace("compute_", "resolve_").replace("limit=", "bound=")}`);
    else if (n % 9 === 3) out.push(`+${base}`);
    else out.push(` ${base}`);
  }
  return out.join("\n");
}
function WhenNear({ height, children }: { height: number; children: () => ReactNode }) {
  const [near, setNear] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (near || !ref.current) return;
    const o = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) setNear(true); }, { rootMargin: "600px" });
    o.observe(ref.current);
    return () => o.disconnect();
  }, [near]);
  return near ? children() : <div ref={ref} style={{ height }} />;
}
const odd = [
  "@@ -12,14 +12,17 @@ class Loader:",
  " \tdef tabbed(self):\t# after a tab",
  "-\t\treturn self.value\t+ 1",
  "+\t\treturn self.total\t+ 2",
  " ",
  "-print('héllo wörld, 你好世界 emoji 🎉 done')",
  "+print('hello world, 你好世界 emoji 🎉🎉 done')",
  " " + "x".repeat(30) + " " + "averyveryverylongidentifierwithoutanybreaks".repeat(5),
  "+" + "    return " + "averyveryverylongidentifierwithoutanybreaks".repeat(4),
  " // שלום עולם rtl text and more latin words that wrap around the edge of the pane eventually, yes",
  "@@ -60,4 +63,5 @@ def later():",
  "     for row in rows:  # " + "words that go on and on ".repeat(8),
  "+        total += row.count  # comment",
  "-        total = 0",
  " ",
  "\\ No newline at end of file",
].join("\n");
const source = q.get("source") === "1" ? Array.from({ length: 400 }, (_, n) => code(n)) : null;
const one = mode === "odd" ? odd : mode === "file" ? makeDiff(rows) : "";
const whole = Array.from({ length: 900 }, (_, n) => code(n));
const hunk = (at: number) => [`@@ -${at},5 +${at},6 @@ def part_${at}():`, ...whole.slice(at - 1, at + 1).map((l) => ` ${l}`), `-old_${at} = 1`, `+${whole[at + 1]}`, `+${whole[at + 2]}`, ...whole.slice(at + 3, at + 5).map((l) => ` ${l}`)].join("\n");
const gapped = [60, 200, 640].map(hunk).join("\n").replace(/-(\d+),5 \+(\d+),6/g, (_, a) => `-${Number(a) - [60, 200, 640].indexOf(Number(a))},5 +${a},6`);
const many = mode === "panel" ? Array.from({ length: files }, () => makeDiff(400)) : [];
function App() {
  if (mode === "gaps") return <div id="scroller" className="size-full overflow-auto"><DiffView diff={gapped} source={whole.join("\n")} name="main.py" wrap={wrap} split={split} /></div>;
  return mode === "file" || mode === "odd" ? (
    <div id="scroller" className="size-full overflow-auto"><DiffView diff={one} name="main.py" wrap={wrap} split={split} /></div>
  ) : (
    <ul id="scroller" className="size-full overflow-y-auto">
      {many.map((diff, i) => (
        <li key={i}>
          <div className="edits-row sticky top-0 z-10 flex h-[30px] items-center ps-3">file_{i}.py</div>
          <WhenNear height={400 * 19}>{() => (
            <div data-edits-diff=""><div className="overflow-x-auto overflow-y-hidden">
              <DiffView diff={diff} name={`file_${i}.py`} maxRows={400} onMore={() => {}} wrap={wrap} split={split} className="py-0" />
            </div></div>
          )}</WhenNear>
        </li>
      ))}
    </ul>
  );
}
if (q.get("cv") !== "0") applyCodeBlockContainment();
if (q.get("dark") === "1") document.documentElement.classList.add("dark");
const root = createRoot(document.getElementById("root") as HTMLElement);
document.body.style.margin = "0";
(document.getElementById("root") as HTMLElement).style.cssText = "width:100vw;height:100vh;background:var(--background);color:var(--foreground)";
const t0 = performance.now();
flushSync(() => root.render(<App />));
(window as unknown as Record<string, unknown>).__mount = performance.now() - t0;
document.body.getBoundingClientRect();
(window as unknown as Record<string, unknown>).__layout = performance.now() - t0;
