"""Prints the limits of every Vulkan device that decide how large one tensor may be. Loader only, no SDK."""
import ctypes as C, json, os
def limits():
    vk = C.WinDLL("vulkan-1.dll") if os.name == "nt" else C.CDLL("libvulkan.so.1")
    class App(C.Structure): _fields_ = [("t", C.c_uint32), ("n", C.c_void_p), ("a", C.c_char_p), ("av", C.c_uint32), ("e", C.c_char_p), ("ev", C.c_uint32), ("api", C.c_uint32)]
    class Info(C.Structure): _fields_ = [("t", C.c_uint32), ("n", C.c_void_p), ("f", C.c_uint32), ("app", C.POINTER(App)), ("lc", C.c_uint32), ("l", C.c_void_p), ("ec", C.c_uint32), ("x", C.c_void_p)]
    app = App(0, None, b"p", 1, b"p", 1, (1 << 22) | (3 << 12)); inst = C.c_void_p()
    r = vk.vkCreateInstance(C.byref(Info(1, None, 0, C.pointer(app), 0, None, 0, None)), None, C.byref(inst))
    if r: return [{"error": f"vkCreateInstance {r}"}]
    n = C.c_uint32(); vk.vkEnumeratePhysicalDevices(inst, C.byref(n), None); d = (C.c_void_p * n.value)(); vk.vkEnumeratePhysicalDevices(inst, C.byref(n), d); out = []
    for x in d:
        m4 = (C.c_uint64 * 3)(1000413001, 0, 0); m3 = (C.c_uint64 * 4)(1000168000, C.addressof(m4), 0, 0); p = (C.c_uint64 * 256)(1000059001, C.addressof(m3))  # sType, pNext, then VkPhysicalDeviceProperties
        vk.vkGetPhysicalDeviceProperties2(C.c_void_p(x), C.byref(p)); b = bytes(p)[16:]; u = lambda o: int.from_bytes(b[o:o + 4], "little")
        mem = (C.c_uint32 * 130)(); vk.vkGetPhysicalDeviceMemoryProperties(C.c_void_p(x), C.byref(mem)); q = bytes(mem); h0 = 4 + 32 * 8 + 4; nh = int.from_bytes(q[h0 - 4:h0], "little"); h0 = (h0 + 7) // 8 * 8
        out.append({"device": b[20:276].split(b"\0")[0].decode("utf-8", "replace"), "api": f"{u(0) >> 22 & 127}.{u(0) >> 12 & 1023}.{u(0) & 4095}", "driver": hex(u(4)), "maxStorageBufferRange": u(296 + 28), "maxMemoryAllocationSize": m3[3], "maxBufferSize": m4[2], "maxComputeSharedMemorySize": u(296 + 216), "heaps_mib": [int.from_bytes(q[h0 + 16 * i:h0 + 16 * i + 8], "little") >> 20 for i in range(nh)]})
    return out
if __name__ == "__main__": print(json.dumps(limits(), indent = 1))
