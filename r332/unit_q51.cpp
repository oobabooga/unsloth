// SPDX-License-Identifier: AGPL-3.0-only
// unit + cold operator test of 119-q51-rows16 (r12 r119 bench.cpp): the packed bank must give the raw bank's bytes
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cassert>
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <algorithm>

extern ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
constexpr int K=704, N=2816, E=128, R=8;
static unsigned seed=2347;
static unsigned rnd(){seed=1664525*seed+1013904223; return seed;}
static double now(clockid_t which) {
    timespec t; clock_gettime(which,&t);
    return t.tv_sec*1e6+t.tv_nsec*1e-3;
}
static void initw(ggml_tensor *w) {
    uint8_t *p=(uint8_t*)w->data;
    for(size_t i=0;i<ggml_nbytes(w);i+=24) {
        uint16_t d=(rnd()>>24)==0?0:0x1800+(rnd()&4095);
        uint16_t m=0xb000+(rnd()&1023);
        memcpy(p+i,&d,2); memcpy(p+i+2,&m,2);
        for(int j=4;j<24;j+=4){uint32_t u=rnd();memcpy(p+i+j,&u,4);}
    }
}
struct Graph {
    ggml_tensor *y;
    ggml_cgraph *g;
    ggml_cplan p;
    std::vector<uint8_t> mem;
    Graph(ggml_context *ctx, ggml_tensor*w,ggml_tensor*x,ggml_tensor*ids,ggml_tensor*scale,int nth){
#ifdef SCALED
        y=ggml_mul_mat_id_ext(ctx,w,x,ids,scale,nullptr);
#else
        y=ggml_mul_mat_id(ctx,w,x,ids);
#endif
        g=ggml_new_graph(ctx);
        ggml_build_forward_expand(g,y);
        p=ggml_graph_plan(g,nth,nullptr);
        mem.resize(p.work_size);p.work_data=mem.data();
    }
    double run(clockid_t which){
        const double start=now(which);
        assert(ggml_graph_compute(g,&p)==GGML_STATUS_SUCCESS);
        return now(which)-start;
    }
};
static uint64_t hashmem(ggml_tensor *y) {
    uint64_t h=1;
    for(size_t i=0;i<ggml_nbytes(y);i++) h=h*137+((uint8_t*)y->data)[i];
    return h;
}
int main(int argc,char **argv){
    assert(argc==4);
    const bool cold=getenv("COLD");
    const bool on=atoi(argv[1]);const int nth=atoi(argv[2]);int reps=atoi(argv[3]);
    assert(nth==1||nth==2);
    const auto clock=nth==1?CLOCK_THREAD_CPUTIME_ID:CLOCK_MONOTONIC;
    auto cpu=ggml_backend_cpu_init();assert(cpu);
    auto raw=ggml_init({size_t(192)<<20,nullptr,false});assert(raw);
    auto meta=ggml_init({1<<20,nullptr,true});
    auto w=ggml_new_tensor_3d(raw,GGML_TYPE_Q5_1,K,N,E);
    auto pw=ggml_dup_tensor(meta,w);
    auto other=ggml_new_tensor_3d(meta,GGML_TYPE_Q5_1,640,N,2);
    auto buffer=ggml_backend_alloc_ctx_tensors_from_buft(meta,ggml_backend_cpu_repack_buffer_type());assert(buffer);
    assert(bool(pw->extra)==on&&!other->extra);
    initw(w);
    if(on){
        double t=now(clock);
        ggml_backend_tensor_set(pw,w->data,0,ggml_nbytes(w));
        printf("pack_us %.2f bytes %zu\n",now(clock)-t,ggml_nbytes(w));
    }
    for(int nt:{1,2,3,4,7,16,32,64}){
        auto ctx=ggml_init({size_t(32)<<20,nullptr,false});assert(ctx);
        auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,K,nt==7?1:R,nt);
        auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,nt);
        auto s=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,E);
        for(int i=0;i<E;i++)((float*)s->data)[i]=(int(i%23)-9)*0.174f;
        for(int i=0;i<ggml_nelements(x);i++)((float*)x->data)[i]=(i<32?0.f:(int(rnd()>>8)-8388608)*2.03e-7f);
        Graph a(ctx,w,x,ids,s,nth), b(ctx,pw,x,ids,s,nth);
        assert(ggml_backend_supports_op(cpu,b.y)==on);
        auto route=[&](int t,bool sparse){
            for(int j=0;j<nt;j++)for(int k=0;k<R;k++)
              ((int*)ids->data)[R*j+k]=sparse&&(j+k)%3==1?-1:(t*17+k*37+j*11)%E;
        };
        route(0,true);a.run(clock);if(on)b.run(clock);
        auto check=[&]{
            if(on&&memcmp(a.y->data,b.y->data,ggml_nbytes(a.y))){
                for(int i=0;i<ggml_nelements(a.y);i++){
                    float *u=(float*)a.y->data,*v=(float*)b.y->data;
                    if(memcmp(u+i,v+i,4)){fprintf(stderr,"nt=%d i=%d %a vs %a\n",nt,i,u[i],v[i]);abort();}
                }
            }
        };
        check();
        printf("check %d %016lx",nt,(unsigned long)hashmem(a.y));
        route(1,false);a.run(clock);if(on)b.run(clock);check();
        printf(" %016lx\n",(unsigned long)hashmem(a.y)); fflush(stdout);
        if(on && cold && (nt==1||nt==4)){
            for(int share : {0, 4, 8}) {
                if(nt==1 && share)continue;
                for(int i=0;i<reps;i++){
                    int *id=(int*)ids->data;
                    for(int j=0;j<nt;j++)for(int k=0;k<R;k++)
                        id[R*j+k]=((i*19+k+(k<share?0:j*8))*37)%E;
                    auto run=[&](Graph &g,ggml_tensor *mat) {
                        bool seen[E]={};
                        for(int j=0;j<nt*R;j++)if(!seen[id[j]]){
                            seen[id[j]]=true;
                            const char *p=(const char*)mat->data+mat->nb[2]*id[j];
                            for(size_t off=0;off<mat->nb[2];off+=64)_mm_clflushopt((void*)(p+off));
                        }
                        _mm_mfence();
                        return g.run(clock);
                    };
                    double u,v,aa,bb;
                    if(i%2){v=run(b,pw);u=run(a,w);aa=run(a,w);bb=run(b,pw);}
                    else{u=run(a,w);v=run(b,pw);bb=run(b,pw);aa=run(a,w);}
                    check();
                    printf("cold %d %d %d %.2f %.2f %.2f %.2f\n",nt,share,i,u,v,aa,bb);
                }
            }
        }
        if(on && !cold && (nt==1||nt==4||nt==32)){
            for(int i=0;i<reps/(nt==32?8:1);i++){
                route(i+2,false);
                double u,v,aa,bb;
                if(i%2){v=b.run(clock);u=a.run(clock);aa=a.run(clock);bb=b.run(clock);}
                else{u=a.run(clock);v=b.run(clock);bb=b.run(clock);aa=a.run(clock);}
                check();
                printf("time %d %d %.2f %.2f %.2f %.2f\n",nt,i,u,v,aa,bb);
            }
        }
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(buffer); ggml_free(meta);ggml_free(raw);ggml_backend_free(cpu);
}
