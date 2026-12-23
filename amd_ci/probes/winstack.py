"""Native stacks of every thread of another x64 process, with ctypes and dbghelp only: module+offset and the nearest exported name."""
import ctypes, sys, time
from ctypes import wintypes as W
k = ctypes.WinDLL("kernel32", use_last_error = True); d = ctypes.WinDLL("dbghelp", use_last_error = True)
k.OpenProcess.restype = k.OpenThread.restype = k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
class TE(ctypes.Structure): _fields_ = [("dwSize", W.DWORD), ("cntUsage", W.DWORD), ("tid", W.DWORD), ("pid", W.DWORD), ("pri", W.LONG), ("dpri", W.LONG), ("flags", W.DWORD)]
class ADDR(ctypes.Structure): _fields_ = [("Offset", ctypes.c_uint64), ("Segment", W.WORD), ("Mode", ctypes.c_int)]
class FRAME(ctypes.Structure): _fields_ = [("PC", ADDR), ("Ret", ADDR), ("Frame", ADDR), ("Stack", ADDR), ("BStore", ADDR), ("FuncTable", ctypes.c_void_p), ("Params", ctypes.c_uint64 * 4), ("Far", W.BOOL), ("Virtual", W.BOOL), ("Reserved", ctypes.c_uint64 * 3), ("KdHelp", ctypes.c_uint64 * 16)]
class SYM(ctypes.Structure): _fields_ = [("SizeOfStruct", W.ULONG), ("TypeIndex", W.ULONG), ("Reserved", ctypes.c_uint64 * 2), ("Index", W.ULONG), ("Size", W.ULONG), ("ModBase", ctypes.c_uint64), ("Flags", W.ULONG), ("Value", ctypes.c_uint64), ("Address", ctypes.c_uint64), ("Register", W.ULONG), ("Scope", W.ULONG), ("Tag", W.ULONG), ("NameLen", W.ULONG), ("MaxNameLen", W.ULONG), ("Name", ctypes.c_char * 512)]
class MOD(ctypes.Structure): _fields_ = [("SizeOfStruct", W.DWORD), ("BaseOfImage", ctypes.c_uint64), ("ImageSize", W.DWORD), ("TimeDateStamp", W.DWORD), ("CheckSum", W.DWORD), ("NumSyms", W.DWORD), ("SymType", ctypes.c_int), ("ModuleName", ctypes.c_char * 32), ("ImageName", ctypes.c_char * 256), ("LoadedImageName", ctypes.c_char * 256)]
def walk(pid, limit = 40):
    out = []; H = ctypes.c_void_p(k.OpenProcess(0x1F0FFF, False, pid))
    if not H.value: return [f"OpenProcess failed {ctypes.get_last_error()}"]
    d.SymSetOptions(0x2 | 0x4 | 0x10)     # undecorated, deferred, lines
    if not d.SymInitialize(H, None, True): out.append(f"SymInitialize failed {ctypes.get_last_error()}")
    snap = ctypes.c_void_p(k.CreateToolhelp32Snapshot(4, 0)); te = TE(); te.dwSize = ctypes.sizeof(TE); tids = []; ok = k.Thread32First(snap, ctypes.byref(te))
    while ok:
        if te.pid == pid: tids.append(te.tid)
        ok = k.Thread32Next(snap, ctypes.byref(te))
    d.StackWalk64.argtypes = [W.DWORD, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_void_p] * 4; d.SymFunctionTableAccess64.restype = ctypes.c_void_p
    d.SymFromAddr.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]; d.SymGetModuleInfo64.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    for tid in tids:
        T = ctypes.c_void_p(k.OpenThread(0x1FFFFF, False, tid)); out.append(f"thread {tid}")
        if not T.value: out.append("  not opened"); continue
        k.SuspendThread(T)
        raw = ctypes.create_string_buffer(1232 + 16); base = (ctypes.addressof(raw) + 15) & ~15; ctypes.c_uint32.from_address(base + 0x30).value = 0x10000B
        if not k.GetThreadContext(T, ctypes.c_void_p(base)): out.append(f"  no context {ctypes.get_last_error()}"); k.ResumeThread(T); continue
        f = FRAME(); f.PC.Offset = ctypes.c_uint64.from_address(base + 0xF8).value; f.Stack.Offset = ctypes.c_uint64.from_address(base + 0x98).value; f.Frame.Offset = ctypes.c_uint64.from_address(base + 0xA0).value; f.PC.Mode = f.Stack.Mode = f.Frame.Mode = 3
        for _ in range(limit):
            if not d.StackWalk64(0x8664, H, T, ctypes.byref(f), base, None, ctypes.cast(d.SymFunctionTableAccess64, ctypes.c_void_p), ctypes.cast(d.SymGetModuleBase64, ctypes.c_void_p), None) or not f.PC.Offset: break
            m = MOD(); m.SizeOfStruct = ctypes.sizeof(MOD); s = SYM(); s.SizeOfStruct = 88; s.MaxNameLen = 500; off = ctypes.c_uint64()
            name = f"{m.ModuleName.decode(errors = 'replace')}+0x{f.PC.Offset - m.BaseOfImage:x}" if d.SymGetModuleInfo64(H, f.PC.Offset, ctypes.byref(m)) else hex(f.PC.Offset)
            if d.SymFromAddr(H, f.PC.Offset, ctypes.byref(off), ctypes.byref(s)): name += f"  {s.Name.decode(errors = 'replace')}+0x{off.value:x}"
            out.append("  " + name)
        k.ResumeThread(T); k.CloseHandle(T)
    d.SymCleanup(H); k.CloseHandle(H); return out
if __name__ == "__main__":
    for i in range(2): print("\n".join(walk(int(sys.argv[1])))); time.sleep(.5)
