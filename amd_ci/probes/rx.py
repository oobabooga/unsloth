import sys,time; sys.path.insert(0,sys.argv[1]+"/studio/backend")
import core.inference.turn_record as T, core.inference.tools as L, core.inference.tool_call_parser as P, core.inference.checkpoint as K, core.inference.cut_matches as C
ins={"spaces":" ","aa":"a","a-":"a-","a.":"a.","a/":"a/","nl":"\n","sp-nl":"  \n","quote":"'a","digits":"1.","colon":"a:","tick":"`","brace":"[","dotsp":". ","cjk":"\u4e2d","tab|":"|\t","hash":"# ","ill":"i'll keep ","fut":"in future "}
fs={"_BLOCK":lambda s:list(T._blocks(s)),"_words":lambda s:T._words(s),"_LABELLED":lambda s:list(T._LABELLED.finditer(s)),"_ITEMS":lambda s:T._items(s),"_HIT":lambda s:T._hits(s),"_IMAGE":lambda s:T._IMAGE.findall(s),"_LIST_LIKE":lambda s:T._set_apart(s),"_uncut":lambda s:T._uncut(s),"own_file":lambda s:L._FILE_IN_QUERY.findall(s),"addr":lambda s:L._ADDRESS_IN_QUERY.search(s),"ADDRESS_RE":lambda s:L._ADDRESS_RE.fullmatch("https://a"+s),"BREAKS":lambda s:L._between_lines(s+"x",len(s)),"READON":lambda s:L._PAGE_READ_ON_RE.search(s),"STALE":lambda s:L._STALE_READ_ON_RE.sub("",s),"subjects":lambda s:K._subjects(s),"TASK_UPDATE":lambda s:K._TASK_UPDATE.search(s),"C_ITEMS":lambda s:C._ITEMS.split(s),"promise":lambda s:P._STANDING_PROMISE.sub("",s),"narr":lambda s:P._NARRATION.search(s),"quoted":lambda s:P._QUOTED.sub("",s),"block_items":lambda s:K._block_items(s)}
import signal
def boom(*a): raise TimeoutError
signal.signal(signal.SIGALRM,boom)
print('start',flush=True)
for f,g in fs.items():
    print(f,flush=True)
    for n,u in ins.items():
        r=[]; signal.alarm(8)
        for size in (1000,2000,4000):
            s=(u*size)[:size]; t=time.process_time()
            try: g(s)
            except TimeoutError: r.append(99.0); break
            r.append(time.process_time()-t)
        signal.alarm(0)
        if r[-1]>0.004 and (len(r)<3 or r[2]>3*r[1]): print(f'{f:12} {n:8} 1K/2K/4K', ' '.join(f'{x:.4f}' for x in r), 'SUPERLINEAR', flush=True)
print("done")
