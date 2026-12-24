"""prefix.py DIR [K]: consecutive prompts of every replayed run. A step keeps the prefix when the new prompt starts with the old one
(without its opening of the reply). Each break: is it a compaction (tool results of the old prompt gone), and in which turn does it begin."""
import sys,re,glob,os,collections
D=sys.argv[1]; K=int((sys.argv[2:] or [5])[0]); runs=collections.defaultdict(dict)
for f in glob.glob(D+"/*.txt"):
    m=re.match(r"(.+?)\.((?:\d+\.)?\d+)\.txt$",os.path.basename(f))
    if m and m[1]!="cut": runs[m[1] if m[1]!="s" else m[1]][tuple(map(int,m[2].split(".")))]=f
# sessions: s.replayK.t.i.txt
norm=lambda t: re.sub(r"\S*/(?:p0home|replay|spill)_?\w*/","HOME/",t)
C=collections.Counter(); W=collections.Counter(); ex=[]; ex2=[]; notes=collections.Counter(); shares=[]
MARK="[Compacted to save room"
def turns(t): return re.split(r"(?=<\|im_start\|>)",t)
MARKS=(MARK,"[Removed to save room]","[Cut to save room]")
def note_of(t):
    """The notes with the call each stands under: two compactions can give the same text for another call."""
    ts=turns(t.replace("<think>\n\n</think>\n\n","")); return "".join(ts[i-1]+x for i,x in enumerate(ts) if any(m in x for m in MARKS))
for r,fs in sorted(runs.items()):
    ks=sorted(fs)
    for a,b in zip(ks,ks[1:]):
        if a[:-1]!=b[:-1]: C["new user message"]+=1; continue
        p,q=norm(open(fs[a],encoding="utf-8").read()),norm(open(fs[b],encoding="utf-8").read())
        old=p[:p.rfind("<|im_start|>assistant")]
        if q.startswith(old): C["prefix kept"]+=1; continue
        n=len(os.path.commonprefix([old,q])); T=turns(old); at=0
        for i,x in enumerate(T):
            if at+len(x)>n: break
            at+=len(x)
        gone=[x for x in T if x.startswith("<|im_start|>") and x not in q]
        # A compaction rewrites the notes or takes whole messages out. The same number of messages with other text is a shortened one.
        comp=note_of(p)!=note_of(q) or len(turns(q))<=len(T)
        kind="system" if i<=1 and T[i].startswith("<|im_start|>system") else "notes" if any(m in T[i] for m in (MARK,"[Removed to save room]","[Cut to save room]")) else "after system"
        C["break at a compaction" if comp else "BREAK BETWEEN COMPACTIONS"]+=1; W[("compaction" if comp else "between",kind)]+=1; shares.append(n/len(old))
        x,y=note_of(p),note_of(q)
        sysk="system same" if turns(p)[1:2]==turns(q)[1:2] else "system changed"; notes[("at compaction: " if comp else "between: ")+sysk]+=1
        if comp and x and y: notes["notes the same" if x==y else "notes only added to" if y.startswith(x.rstrip()) else "notes rewritten"]+=1
        if comp and note_of(p)==note_of(q): C["  of these without new notes"]+=1; W[("compaction without new notes",kind)]+=1; ex2.append((r,b,kind,len(T),len(turns(q)),old[n-60:n+100],q[n-60:n+100]))
        if not comp:
            # The template drops the empty think block of a call once a user turn follows it: the messages themselves are the same.
            bare=lambda t: t.replace("<think>\n\n</think>\n\n",""); newest=[x for x in turns(q)[len(T)-1:] if x.startswith("<|im_start|>user") and "<tool_response>" not in x]
            why="only empty think blocks, after a new user notice" if bare(q).startswith(bare(old)) and newest else "only empty think blocks" if bare(q).startswith(bare(old)) else "OTHER TEXT"
            C["  between: "+why]+=1
            if newest: W[newest[-1][17:75].strip()]+=1
            if why=="OTHER TEXT": print("OTHER",r,b,repr(old[n-150:n+60]),repr(q[n-150:n+60]))
        if not comp: ex.append((r,b,kind,old[n-60:n+120],q[n-60:n+120]))
print(dict(C)); print({str(k):v for k,v in W.items()}); print(dict(notes),"kept share of the old prompt at a break, median",round(sorted(shares)[len(shares)//2],3) if shares else None)
for e in ex[:K]: print("--",e[0],e[1],e[2]); print("   old",repr(e[3])); print("   new",repr(e[4]))
print("runs with a break between compactions",len({e[0] for e in ex}))
print("compactions without new notes, by run",len({e[0] for e in ex2}))
for e in ex2[:K]: print("--",*e[:5]); print("   old",repr(e[5])); print("   new",repr(e[6]))
bad=C["  between: OTHER TEXT"]+C["  between: only empty think blocks"]
print("VERDICT","OK" if not bad else "OLDER TEXT CHANGED BETWEEN COMPACTIONS",f"| {sum(v for k,v in C.items() if not k.startswith('  '))} pairs, kept {C['prefix kept']}, compactions {C['break at a compaction']}, breaks by a user notice {C['  between: only empty think blocks, after a new user notice']}, other breaks {bad}")
sys.exit(bool(bad))
