#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""seq7.py (o1 r55 row 7): "d0 after a long prompt" sequence bench, any backend (CPU / HIP / Vulkan / CUDA). Stdlib only.

  seq7.py --bin DIR --out OUT --rounds N --arms ARMS --pp-file F [--pp-chars C] [--port P] [--d0-tokens 192] [--gap S] -- <model argv...>

ARMS: comma list of name=EXTRA, EXTRA = extra server argv with ';' between tokens, e.g.
      "def=--cache-ram;40108,zero=--cache-ram;0,aa=--cache-ram;40108,gap=--cache-ram;40108;@GAP"
      "@GAP" is not passed to the server: it inserts --gap seconds of idle between the long prompt and the first post-d0.
Per round, arms in rotated order, one fresh server per arm: d0 x3 (pre), long prompt x1 (2 output tokens, like fleet3 pp8k), d0 x5 (post).
Each d0 uses the SAME text across arms/rounds of the same position ("Request d0-<pos>.") so text identity can be checked.
Rows -> OUT/rows.jsonl (arm, round, pos, phase, client decode tok/s, server timings, sha); server log OUT/srv_<arm>_r<k>.log;
device samples (2 Hz: AMD sysfs sclk/busy/power/gtt, or nvidia-smi) -> OUT/dev_<arm>_r<k>.tsv, with request start/end marks in rows.
"""
import hashlib, json, os, signal, subprocess, sys, time, threading, urllib.request, glob

STORY = "Write an original story of about 600 words about %s. Do not quote or summarise any text above."
TOPICS = ["a lighthouse keeper who finds a map", "a chess club in a flooded town", "a baker who can taste memories",
          "two rival beekeepers", "a train that only runs at dawn", "a cartographer of dreams", "a violin found in an attic",
          "an orchard on the moon"]


def a_get(a, k, d=None):
    return a[a.index(k) + 1] if k in a else d


def post(port, body, timeout=3600):
    rq = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read())


def health(port):
    try:
        return b'"ok"' in urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5).read()
    except Exception:
        return False


class Dev(threading.Thread):
    """2 Hz device sampler: AMD (sysfs), NVIDIA (nvidia-smi), else host load only."""
    def __init__(self, path):
        super().__init__(daemon=True); self.f = open(path, "w"); self.stop_ = False
        self.amd = [d for d in glob.glob("/sys/class/drm/card*/device") if os.path.exists(d + "/gpu_busy_percent")]
        self.nv = (not self.amd) and subprocess.run(["which", "nvidia-smi"], capture_output=True).returncode == 0
        self.f.write("t\tsclk\tbusy\tpower_uw\tgtt_used\tvram_used\tload1\textra\n")

    def rd(self, p):
        try:
            return open(p).read().strip()
        except Exception:
            return ""

    def run(self):
        while not self.stop_:
            t = time.time(); load1 = self.rd("/proc/loadavg").split(" ")[0]
            if self.amd:
                d = self.amd[0]; s = [x for x in self.rd(d + "/pp_dpm_sclk").splitlines() if x.endswith("*")]
                hw = glob.glob(d + "/hwmon/hwmon*/power1_average") + glob.glob(d + "/hwmon/hwmon*/power1_input")
                row = [s[0] if s else "", self.rd(d + "/gpu_busy_percent"), self.rd(hw[0]) if hw else "",
                       self.rd(d + "/mem_info_gtt_used"), self.rd(d + "/mem_info_vram_used"), load1, ""]
            elif self.nv:
                q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,utilization.gpu,power.draw,memory.used,clocks_event_reasons.active",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
                q += [""] * 5
                row = [q[0], q[1], q[2], "", q[3], load1, q[4]]
            else:
                row = ["", "", "", "", "", load1, ""]
            self.f.write("%.3f\t%s\n" % (t, "\t".join(row))); self.f.flush()
            time.sleep(0.5)


def req(port, text, n, think):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0.0, "top_k": 1, "seed": 1,
            "stream": False, "chat_template_kwargs": {"enable_thinking": think}}
    if n > 4:
        body["ignore_eos"] = True  # fixed-length decode: every d0 is exactly n tokens, so tok/s is comparable
    t0 = time.time()
    try:
        r = post(port, body); err = None
    except Exception as e:
        r = {}; err = repr(e)[:300]
    t1 = time.time(); tm = r.get("timings") or {}
    c = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {"t0": round(t0, 3), "t1": round(t1, 3), "wall": round(t1 - t0, 3), "err": err, "n": tm.get("predicted_n"),
            "srv_dec": tm.get("predicted_per_second"), "srv_pp": tm.get("prompt_per_second"), "n_prompt": tm.get("prompt_n"),
            "predicted_ms": tm.get("predicted_ms"), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
            "sha": hashlib.sha1(c.encode()).hexdigest()[:10], "head": c[:50]}


def main():
    a = sys.argv[1:]
    k = a.index("--"); opt, margv = a[:k], a[k + 1:]
    b = a_get(opt, "--bin"); out = a_get(opt, "--out"); rounds = int(a_get(opt, "--rounds", "4"))
    port = int(a_get(opt, "--port", "18431")); nd = int(a_get(opt, "--d0-tokens", "192")); gap = float(a_get(opt, "--gap", "15"))
    think = a_get(opt, "--thinking", "off") == "on"
    pp = open(a_get(opt, "--pp-file")).read()[: int(a_get(opt, "--pp-chars", "33000"))]
    arms = [(x.split("=", 1)[0], [t for t in x.split("=", 1)[1].split(";") if t]) for x in a_get(opt, "--arms").split(",")]
    os.makedirs(out, exist_ok=True); rows = open(out + "/rows.jsonl", "a")
    exe = os.path.join(b, "llama-server") + (".exe" if os.name == "nt" else "")
    for rnd in range(rounds):
        order = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
        for name, extra in order:
            g = "@GAP" in extra; sargv = [x for x in extra if x != "@GAP"]
            cmd = [exe] + margv + sargv + ["--host", "127.0.0.1", "--port", str(port)]
            env = dict(os.environ); env["LD_LIBRARY_PATH"] = b + ":" + env.get("LD_LIBRARY_PATH", "")
            lf = open("%s/srv_%s_r%d.log" % (out, name, rnd), "w"); lf.write("[seq7] cmd %s\n" % " ".join(cmd)); lf.flush()
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=(os.name != "nt"))
            t0 = time.time()
            while time.time() - t0 < 1800 and p.poll() is None and not health(port):
                time.sleep(1)
            if p.poll() is not None or not health(port):
                rows.write(json.dumps({"arm": name, "round": rnd, "status": "no_server"}) + "\n"); rows.flush(); lf.close(); continue
            dev = Dev("%s/dev_%s_r%d.tsv" % (out, name, rnd)); dev.start()
            seq = [("pre", i) for i in range(3)] + [("long", 0)] + [("post", i) for i in range(5)]
            for phase, i in seq:
                if phase == "long":
                    r = req(port, "Request pp8k-%d.\n" % rnd + pp + "\n\nReply with one word.", 2, think)
                else:
                    if phase == "post" and i == 0 and g:
                        time.sleep(gap)
                    pos = i if phase == "pre" else 3 + i
                    r = req(port, "Request d0-%d.\n" % pos + STORY % TOPICS[pos % len(TOPICS)], nd, think)
                r.update({"arm": name, "round": rnd, "phase": phase, "pos": i, "status": "ok" if not r["err"] else "err",
                          "client_dec": round((r["n"] or 0) / max(1e-9, r["wall"]), 2)})
                rows.write(json.dumps(r) + "\n"); rows.flush()
                print("%s r%d %s%d dec=%s wall=%.2f n=%s err=%s" % (name, rnd, phase, i, r["srv_dec"] and round(r["srv_dec"], 1), r["wall"], r["n"], r["err"]), flush=True)
            dev.stop_ = True; time.sleep(0.6)
            try:
                os.killpg(p.pid, signal.SIGTERM) if os.name != "nt" else p.terminate(); p.wait(60)
            except Exception:
                p.kill()
            lf.close(); time.sleep(3)


if __name__ == "__main__":
    main()
