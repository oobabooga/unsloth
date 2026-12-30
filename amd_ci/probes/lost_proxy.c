// vulkan-1.dll placed beside llama-server.exe: forwards to the system loader and, when armed, returns
// VK_ERROR_DEVICE_LOST from the first submit after a compute dispatch. Armed by DL_CTX_ABOVE (argv -c N) or DL_TRIGGER_FILE.
#include <windows.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#define X __declspec(dllexport)
static HMODULE sys; static volatile LONG dispatched, lost;
static PFN_vkQueueSubmit r_submit; static PFN_vkGetFenceStatus r_status; static PFN_vkWaitForFences r_wait; static PFN_vkCmdDispatch r_disp; static PFN_vkWaitSemaphores r_wsem;
static void *real(const char*n){ if(!sys){ char p[MAX_PATH]; GetSystemDirectoryA(p,MAX_PATH); strcat(p,"\\vulkan-1.dll"); sys=LoadLibraryA(p);} return (void*)GetProcAddress(sys,n); }
static long ctx(void){ const char*p=strstr(GetCommandLineA()," -c "); return p?atol(p+4):-1; }
static int is_lost(void){ if(!lost&&dispatched){ const char*t=getenv("DL_TRIGGER_FILE"),*a=getenv("DL_CTX_ABOVE"); if((t&&_access(t,0)==0)||(a&&ctx()>atol(a))){ lost=1; const char*l=getenv("DL_LOG"); FILE*f=l?fopen(l,"a"):0; if(f){fprintf(f,"INJECTED ctx=%ld\n",ctx()); fclose(f);} } } return lost; }
static VKAPI_ATTR void VKAPI_CALL L_disp(VkCommandBuffer c,uint32_t x,uint32_t y,uint32_t z){ dispatched=1; r_disp(c,x,y,z); }
static VKAPI_ATTR VkResult VKAPI_CALL L_submit(VkQueue q,uint32_t n,const VkSubmitInfo*s,VkFence f){ return is_lost()?VK_ERROR_DEVICE_LOST:r_submit(q,n,s,f); }
static VKAPI_ATTR VkResult VKAPI_CALL L_status(VkDevice d,VkFence f){ return lost?VK_ERROR_DEVICE_LOST:r_status(d,f); }
static VKAPI_ATTR VkResult VKAPI_CALL L_wait(VkDevice d,uint32_t n,const VkFence*f,VkBool32 a,uint64_t t){ return lost?VK_ERROR_DEVICE_LOST:r_wait(d,n,f,a,t); }
static VKAPI_ATTR VkResult VKAPI_CALL L_wsem(VkDevice d,const VkSemaphoreWaitInfo*i,uint64_t t){ return lost?VK_ERROR_DEVICE_LOST:r_wsem(d,i,t); }
X VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i,const char*n);
X VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d,const char*n);
static PFN_vkVoidFunction hook(const char*n,PFN_vkVoidFunction r){ if(!r) return r;
#define H(s,v,f) if(!strcmp(n,s)){ v=(void*)r; return (PFN_vkVoidFunction)f; }
 H("vkQueueSubmit",r_submit,L_submit) H("vkGetFenceStatus",r_status,L_status) H("vkWaitForFences",r_wait,L_wait) H("vkCmdDispatch",r_disp,L_disp) H("vkWaitSemaphores",r_wsem,L_wsem) return r; }
X VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i,const char*n){ if(!strcmp(n,"vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)vkGetInstanceProcAddr; if(!strcmp(n,"vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkGetDeviceProcAddr; return hook(n,((PFN_vkGetInstanceProcAddr)real("vkGetInstanceProcAddr"))(i,n)); }
X VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d,const char*n){ if(!strcmp(n,"vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkGetDeviceProcAddr; return hook(n,((PFN_vkGetDeviceProcAddr)real("vkGetDeviceProcAddr"))(d,n)); }
X VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice p,VkPhysicalDeviceFeatures2*f){ ((PFN_vkGetPhysicalDeviceFeatures2)real("vkGetPhysicalDeviceFeatures2"))(p,f); }
X VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer c,VkBuffer s,VkBuffer d,uint32_t n,const VkBufferCopy*r){ ((PFN_vkCmdCopyBuffer)real("vkCmdCopyBuffer"))(c,s,d,n,r); }
