const fs = require("node:fs");
const path = require("node:path");
const {stripTypeScriptTypes} = require("node:module");
const src = path.join(process.argv[2], "studio/frontend/src");
const read = name => fs.readFileSync(path.join(src, name), "utf8");
const hook = read("hooks/use-tauri-backend.ts");
const css = read("index.css");
const buffer = hook.includes("import { BackendLogBuffer }") ? read("hooks/backend-log-lines.ts").replace(/import \{[^}]+\} from "[^"]*startup-messages\.ts";/,"") : "";
const startup = read("components/tauri/startup-messages.ts").replace(/^import type .*$/m,"");
const logs = hook.match(/const \[logs, [^\n]+/)[0];
const scheduler = hook.slice(hook.indexOf("const [startupMessage,"), hook.indexOf("const seenStepsRef"));
const diagnostic = hook.match(/lastUiLogLines: (.*),/)[1];
const handlers = ["install-progress","repair-progress","server-log"].map(name => {
  const from = hook.indexOf('register<string>("'+name+'"');
  if (from < 0) throw Error(name);
  return hook.slice(from, hook.indexOf("\n      });", from) + 10);
});
const code = [startup, buffer, logs, scheduler, ...handlers].join("\n").replace(/\bexport /g,"");
const setup = new Function("useState","useRef","useCallback","register","requestAnimationFrame","cancelAnimationFrame","window",stripTypeScriptTypes(code)+"\nreturn {snapshot: () => "+diagnostic+", reset: () => setLogs([])};");
function run(hidden) {
  const states = [], events = {}, frames = new Map(), timers = new Map();
  function useState(init) {
    const s = {value: typeof init === "function" ? init() : init, writes:0};
    states.push(s);
    return [s.value, next => {s.writes++; s.value = typeof next === "function" ? next(s.value) : next;}];
  }
  let id = 0;
  const api = setup(useState, current => ({current}), f=>f, (name,f)=>events[name]=f,
    f=>{frames.set(++id,f);return id}, n=>frames.delete(n),
    {setTimeout(f,ms){timers.set(++id,{f,ms});return id},clearTimeout(n){timers.delete(n)}});
  for(let i=0;i<603;i++) {
    const name = ["server-log","install-progress","repair-progress"][i%3];
    events[name]({payload:i===0?"- Starting server...":String(i)});
  }
  const before = {queued:api.snapshot(), frames:frames.size, timers:[...timers.values()].map(x=>x.ms)};
  if(hidden) { for(const {f} of [...timers.values()]) f(); }
  else { for(const f of [...frames.values()]) f(); }
  const result = {...before, lines:states[0].value, writes:states[0].writes, startup:states[1], pending:frames.size+timers.size};
  events["repair-progress"]({payload:"before reset"});
  api.reset();
  events["install-progress"]({payload:"after reset"});
  for (const f of [...frames.values()]) f();
  return {...result, afterReset:states[0].value};
}
const durations = ["html.force-reduced-motion", "html:not(.force-motion)"].flatMap(prefix =>
  [" *::after {", " :is([class*=\"transition\"],"].map(selector => {
    const block = css.split(prefix+selector)[1].split("}")[0];
    return block.match(/transition-duration:\s*(\S+)\s*!important/)[1];
  }));
fs.writeFileSync(process.argv[3], JSON.stringify({node:process.version, frame:run(false), timer:run(true), durations}));
