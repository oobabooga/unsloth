# vocab-only GGUF: the key/value header of the public model file without the tensors
import struct,sys,urllib.request
url="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
n=int(sys.argv[2]) if len(sys.argv)>2 else 40_000_000
d=urllib.request.urlopen(urllib.request.Request(url,headers={"Range":"bytes=0-%d"%(n-1)}),timeout=300).read()
assert d[:4]==b"GGUF"; ver,nt,nkv=struct.unpack_from("<IQQ",d,4); p=24; out=[]
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def st(p): l,=struct.unpack_from("<Q",d,p); return d[p+8:p+8+l],p+8+l
def val(t,p):
    if t==8: return st(p)
    if t==9:
        et,l=struct.unpack_from("<IQ",d,p); p+=12
        if et in S: return None,p+S[et]*l
        for _ in range(l): _,p=val(et,p)
        return None,p
    return d[p:p+S[t]],p+S[t]
for _ in range(nkv):
    q=p; k,p=st(p); t,=struct.unpack_from("<I",d,p); v,p=val(t,p+4); k=k.decode()
    if k=="tokenizer.ggml.pre": print("pre",v)
    if k.startswith("split."): continue
    out.append(d[q:p])
b=b"GGUF"+struct.pack("<IQQ",ver,0,len(out))+b"".join(out); b+=b"\0"*(-len(b)%32)
open(sys.argv[1],"wb").write(b); print("kv",len(out),"bytes",len(b))
