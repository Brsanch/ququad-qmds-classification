#!/usr/bin/env python3
"""
Reproducible pynauty isomorphism-class verification for non-F_16-linear PG(5, 4) line arcs
at n = 10 and n = 11, independently reproducing Ball-Gamboa-Lavrauw (2023) Table 5:
  - n = 10: 88,527 raw non-F_16-linear 10-arcs -> 203 equivalence classes (20 symplectic)
  - n = 11: 32 raw non-F_16-linear 11-arcs -> 1 equivalence class (0 symplectic)
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pynauty

from scripts.classify_pg5_4_f4_m7 import (
    DET_T,
    GL2,
    I2,
    build_f16_subalgebras,
    build_g2880,
    prepare_orbits,
)

FAST_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static uint8_t MUL4[4][4]={{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}};
static uint8_t INV4[4]={0,1,3,2};
static uint8_t DET_T[256], INV_T[256], MUL_T[256][256], SYMP_AB[256][256];
static uint64_t F16_MASK[256];
static uint8_t PT_ID[16];
static inline uint8_t m2_pack(uint8_t a,uint8_t b,uint8_t c,uint8_t d){return (uint8_t)(a|(b<<2)|(c<<4)|(d<<6));}
void init_tables(const uint64_t *f16_in){
    memcpy(F16_MASK, f16_in, 256*sizeof(uint64_t));
    for(int x=0;x<256;x++){
        uint8_t a=x&3,b=(x>>2)&3,c=(x>>4)&3,d=(x>>6)&3;
        uint8_t dt=MUL4[a][d]^MUL4[b][c]; DET_T[x]=dt;
        INV_T[x]=dt?m2_pack(MUL4[d][INV4[dt]],MUL4[b][INV4[dt]],MUL4[c][INV4[dt]],MUL4[a][INV4[dt]]):0;
        for(int y=0;y<256;y++){
            uint8_t e=y&3,f=(y>>2)&3,g=(y>>4)&3,h=(y>>6)&3;
            MUL_T[x][y]=m2_pack(MUL4[a][e]^MUL4[b][g],MUL4[a][f]^MUL4[b][h],MUL4[c][e]^MUL4[d][g],MUL4[c][f]^MUL4[d][h]);
        }
    }
    uint8_t J2=m2_pack(0,1,1,0);
    for(int x=0;x<256;x++){
        uint8_t xJ=MUL_T[x][J2];
        for(int y=0;y<256;y++){
            uint8_t yt=m2_pack(y&3,(y>>4)&3,(y>>2)&3,(y>>6)&3);
            SYMP_AB[x][y]=MUL_T[xJ][yt];
        }
    }
    uint8_t pts[5][2]={{1,0},{0,1},{1,1},{1,2},{1,3}};
    PT_ID[0]=255;
    for(int pid=0;pid<5;pid++) for(int c=1;c<=3;c++) PT_ID[MUL4[c][pts[pid][0]]|(MUL4[c][pts[pid][1]]<<2)]=(uint8_t)pid;
}
static inline int compat_ab(uint8_t a1,uint8_t b1,uint8_t s1,uint8_t s4,uint8_t a2,uint8_t b2,uint8_t t1,uint8_t t4){
    return DET_T[a1^a2] && DET_T[b1^b2] && DET_T[s1^t1] && DET_T[s4^t4];
}
static inline int triple_ok(uint8_t a1,uint8_t b1,uint8_t a2,uint8_t b2,uint8_t a3,uint8_t b3){
    return DET_T[MUL_T[b2^b1][INV_T[a2^a1]] ^ MUL_T[b3^b1][INV_T[a3^a1]]] != 0;
}
static int has_symp(int m, const uint8_t *as, const uint8_t *bs){
    uint8_t M[12][10], all_a[10], all_b[10], I2=m2_pack(1,0,0,1);
    all_a[0]=I2; all_b[0]=I2;
    for(int i=0;i<m-1;i++){all_a[i+1]=as[i]; all_b[i+1]=bs[i];}
    for(int c=0;c<m;c++){
        uint8_t a=all_a[c],b=all_b[c],s=SYMP_AB[a][b];
        M[0][c]=a&3;M[1][c]=(a>>2)&3;M[2][c]=(a>>4)&3;M[3][c]=(a>>6)&3;
        M[4][c]=b&3;M[5][c]=(b>>2)&3;M[6][c]=(b>>4)&3;M[7][c]=(b>>6)&3;
        M[8][c]=s&3;M[9][c]=(s>>2)&3;M[10][c]=(s>>4)&3;M[11][c]=(s>>6)&3;
    }
    int piv_cols[10], is_piv[10]={0}, r=0;
    for(int c=0;c<m&&r<12;c++){
        int piv=-1; for(int i=r;i<12;i++) if(M[i][c]){piv=i;break;}
        if(piv<0) continue;
        if(piv!=r) for(int j=c;j<m;j++){uint8_t t=M[r][j];M[r][j]=M[piv][j];M[piv][j]=t;}
        uint8_t inv=INV4[M[r][c]];
        if(inv!=1) for(int j=c;j<m;j++) M[r][j]=MUL4[M[r][j]][inv];
        for(int i=0;i<12;i++) if(i!=r&&M[i][c]){uint8_t f=M[i][c]; for(int j=c;j<m;j++) M[i][j]^=MUL4[f][M[r][j]];}
        piv_cols[r++]=c; is_piv[c]=1;
    }
    int nf=m-r; if(!nf) return 0;
    int fc[10], k=0; for(int c=0;c<m;c++) if(!is_piv[c]) fc[k++]=c;
    uint8_t basis[10][10];
    for(int i=0;i<nf;i++){memset(basis[i],0,(size_t)m); basis[i][fc[i]]=1; for(int j=0;j<r;j++) basis[i][piv_cols[j]]=M[j][fc[i]];}
    int tot=1<<(2*nf);
    for(int mask=1;mask<tot;mask++){
        uint8_t w[10]={0};
        for(int i=0;i<nf;i++){uint8_t ci=(mask>>(2*i))&3; if(ci) for(int j=0;j<m;j++) w[j]^=MUL4[ci][basis[i][j]];}
        if(w[0]!=1) continue;
        int ok=1; for(int j=1;j<m;j++) if(!w[j]){ok=0;break;}
        if(!ok) continue;
        uint8_t w1=0,w2=0,w3=0;
        for(int j=0;j<m;j++){w1^=w[j]; w2^=MUL4[w[j]][DET_T[all_a[j]]]; w3^=MUL4[w[j]][DET_T[all_b[j]]];}
        if(w1&&w2&&w3) return 1;
    }
    return 0;
}
void dump_orbit(int n_nbrs, uint8_t a5, uint8_t b5, int32_t g5,
                const uint8_t *na, const uint8_t *nb, const int32_t *ng, const int32_t *no,
                int n_l6, const int32_t *l6,
                int32_t *out10, uint8_t *out10_symp, int *n10,
                int32_t *out11, uint8_t *out11_symp, int *n11) {
    *n10 = 0; *n11 = 0;
    uint8_t I2=m2_pack(1,0,0,1);
    uint8_t *s1=malloc((size_t)n_nbrs), *s4=malloc((size_t)n_nbrs), *s5=malloc((size_t)n_nbrs);
    uint64_t *lm=malloc((size_t)n_nbrs*sizeof(uint64_t));
    for(int i=0;i<n_nbrs;i++){
        s1[i]=MUL_T[nb[i]][INV_T[na[i]]];
        s4[i]=MUL_T[nb[i]^I2][INV_T[na[i]^I2]];
        s5[i]=MUL_T[nb[i]^b5][INV_T[na[i]^a5]];
        lm[i]=F16_MASK[na[i]]&F16_MASK[nb[i]];
    }
    uint64_t m5=F16_MASK[a5]&F16_MASK[b5];
    int nw=(n_nbrs+63)/64;
    uint64_t *adj=calloc((size_t)n_nbrs*(size_t)nw, sizeof(uint64_t));
    for(int i=0;i<n_nbrs;i++) for(int j=i+1;j<n_nbrs;j++){
        if(DET_T[s5[i]^s5[j]] && compat_ab(na[i],nb[i],s1[i],s4[i],na[j],nb[j],s1[j],s4[j])){
            adj[(size_t)i*nw+(j>>6)] |= 1ULL<<(j&63);
            adj[(size_t)j*nw+(i>>6)] |= 1ULL<<(i&63);
        }
    }
    int *p6=malloc((size_t)n_nbrs*sizeof(int)), *p7=malloc((size_t)n_nbrs*sizeof(int)),
        *p8=malloc((size_t)n_nbrs*sizeof(int)), *p9=malloc((size_t)n_nbrs*sizeof(int));
    uint8_t *s6=malloc((size_t)n_nbrs), *s7=malloc((size_t)n_nbrs);
    for(int li=0;li<n_l6;li++){
        int i6=l6[li]; int32_t g6=ng[i6]; uint8_t a6=na[i6],b6=nb[i6]; uint64_t m6=m5&lm[i6];
        int c6=0; const uint64_t *a6r=adj+(size_t)i6*nw;
        for(int w=(i6>>6);w<nw;w++){
            uint64_t bits=a6r[w];
            if(w==(i6>>6)){int sh=(i6&63)+1; bits=(sh<64)?(bits&(~0ULL<<sh)):0ULL;}
            while(bits){int bp=__builtin_ctzll(bits); bits&=bits-1; int j=(w<<6)+bp; if(no[j]>=g6) p6[c6++]=j;}
        }
        if(c6<4) continue;
        for(int k=0;k<c6;k++) s6[k]=MUL_T[nb[p6[k]]^b6][INV_T[na[p6[k]]^a6]];
        for(int k7=0;k7<c6;k7++){
            int i7=p6[k7]; uint8_t a7=na[i7],b7=nb[i7],s67=s6[k7]; uint64_t m7=m6&lm[i7];
            const uint64_t *a7r=adj+(size_t)i7*nw; int c7=0;
            for(int k=k7+1;k<c6;k++){int j=p6[k]; if(((a7r[j>>6]>>(j&63))&1ULL)&&DET_T[s67^s6[k]]) p7[c7++]=j;}
            if(c7<3) continue;
            for(int k=0;k<c7;k++) s7[k]=MUL_T[nb[p7[k]]^b7][INV_T[na[p7[k]]^a7]];
            for(int k8=0;k8<c7;k8++){
                int i8=p7[k8]; uint8_t a8=na[i8],b8=nb[i8],s78=s7[k8]; uint64_t m8=m7&lm[i8];
                const uint64_t *a8r=adj+(size_t)i8*nw; int c8=0;
                for(int k=k8+1;k<c7;k++){
                    int j=p7[k];
                    if(((a8r[j>>6]>>(j&63))&1ULL)&&DET_T[s78^s7[k]]&&triple_ok(a6,b6,a8,b8,na[j],nb[j])) p8[c8++]=j;
                }
                if(c8<2) continue;
                for(int k9=0;k9<c8;k9++){
                    int i9=p8[k9]; uint8_t a9=na[i9],b9=nb[i9]; uint64_t m9=m8&lm[i9];
                    const uint64_t *a9r=adj+(size_t)i9*nw; int c9=0;
                    for(int k=k9+1;k<c8;k++){
                        int j=p8[k];
                        if(((a9r[j>>6]>>(j&63))&1ULL)&&triple_ok(a6,b6,a9,b9,na[j],nb[j])&&triple_ok(a7,b7,a9,b9,na[j],nb[j])&&triple_ok(a8,b8,a9,b9,na[j],nb[j])) p9[c9++]=j;
                    }
                    for(int k10=0;k10<c9;k10++){
                        int i10=p9[k10]; uint8_t a10=na[i10],b10=nb[i10]; uint64_t m10=m9&lm[i10];
                        if(!m10){
                            uint8_t as[6]={a5,a6,a7,a8,a9,a10}, bs[6]={b5,b6,b7,b8,b9,b10};
                            int idx=(*n10)++;
                            out10[idx*6]=g5; out10[idx*6+1]=g6; out10[idx*6+2]=ng[i7]; out10[idx*6+3]=ng[i8]; out10[idx*6+4]=ng[i9]; out10[idx*6+5]=ng[i10];
                            out10_symp[idx]=(uint8_t)has_symp(7, as, bs);
                        }
                        const uint64_t *a10r=adj+(size_t)i10*nw;
                        for(int k11=k10+1;k11<c9;k11++){
                            int i11=p9[k11];
                            if(!((a10r[i11>>6]>>(i11&63))&1ULL)) continue;
                            uint8_t a11=na[i11],b11=nb[i11];
                            if(!triple_ok(a6,b6,a10,b10,a11,b11)) continue;
                            if(!triple_ok(a7,b7,a10,b10,a11,b11)) continue;
                            if(!triple_ok(a8,b8,a10,b10,a11,b11)) continue;
                            if(!triple_ok(a9,b9,a10,b10,a11,b11)) continue;
                            if(!(m10&lm[i11])){
                                uint8_t as11[7]={a5,a6,a7,a8,a9,a10,a11}, bs11[7]={b5,b6,b7,b8,b9,b10,b11};
                                int idx=(*n11)++;
                                out11[idx*7]=g5; out11[idx*7+1]=g6; out11[idx*7+2]=ng[i7]; out11[idx*7+3]=ng[i8]; out11[idx*7+4]=ng[i9]; out11[idx*7+5]=ng[i10]; out11[idx*7+6]=ng[i11];
                                out11_symp[idx]=(uint8_t)has_symp(8, as11, bs11);
                            }
                        }
                    }
                }
            }
        }
    }
    free(s7);free(s6);free(p9);free(p8);free(p7);free(p6);free(adj);free(lm);free(s5);free(s4);free(s1);
}
void extract_minwt_cws(int n, const uint8_t *as, const uint8_t *bs, uint8_t *out_cws) {
    uint8_t rq[6][12]; memset(rq, 0, sizeof(rq));
    rq[0][0]=1; rq[1][0]=4; rq[2][1]=1; rq[3][1]=4; rq[4][2]=1; rq[5][2]=4;
    rq[0][3]=1; rq[1][3]=4; rq[2][3]=1; rq[3][3]=4; rq[4][3]=1; rq[5][3]=4;
    for(int i=0;i<n-4;i++){
        int c=4+i; uint8_t a=as[i], b=bs[i];
        rq[0][c]=1; rq[1][c]=4;
        rq[2][c]=(a&3)|(((a>>2)&3)<<2); rq[3][c]=((a>>4)&3)|(((a>>6)&3)<<2);
        rq[4][c]=(b&3)|(((b>>2)&3)<<2); rq[5][c]=((b>>4)&3)|(((b>>6)&3)<<2);
    }
    uint8_t rm[6][4][12];
    for(int r=0;r<6;r++) for(int k=0;k<4;k++) for(int j=0;j<n;j++) {
        uint8_t v=rq[r][j]; rm[r][k][j]=MUL4[k][v&3]|(MUL4[k][v>>2]<<2);
    }
    int cnt=0;
    for(int hi=0;hi<6;hi++){
        int lim=1<<(2*hi);
        for(int lo=0;lo<lim;lo++){
            uint8_t cw[12]; memcpy(cw, rq[hi], (size_t)n);
            for(int k=0;k<hi;k++){
                uint8_t ck=(lo>>(2*k))&3;
                if(ck) for(int j=0;j<n;j++) cw[j]^=rm[k][ck][j];
            }
            int z=0; for(int j=0;j<n;j++) if(!cw[j]) z++;
            if(z==2){
                uint8_t *dst=out_cws+cnt*n;
                for(int j=0;j<n;j++) dst[j]=PT_ID[cw[j]];
                cnt++;
            }
        }
    }
}
"""


_G_SO = ""
_G_F16_MASK: list[int] = []
_G_LINES: list[tuple[int, int]] = []
_G_ALL10: list[tuple[int, ...]] = []
_G_ALL10_SYMP: list[int] = []


def _worker_10(idx: int):
    lib = ctypes.CDLL(_G_SO)
    lib.init_tables((ctypes.c_uint64 * 256)(*_G_F16_MASK))
    sz = (len(_G_ALL10) + 15) // 16
    sub_arcs = _G_ALL10[idx * sz : (idx + 1) * sz]
    sub_symp = _G_ALL10_SYMP[idx * sz : (idx + 1) * sz]
    cws_buf = (ctypes.c_uint8 * 2250)()
    as6 = (ctypes.c_uint8 * 6)()
    bs6 = (ctypes.c_uint8 * 6)()
    base_adj = {j: [10 + 5 * j + p for p in range(5)] for j in range(10)}
    coloring = [set(range(10)), set(range(10, 60)), set(range(60, 285))]
    seen_all = set()
    seen_symp = {}
    for arc, is_s in zip(sub_arcs, sub_symp):
        for i in range(6):
            a, b = _G_LINES[arc[i]]
            as6[i] = a
            bs6[i] = b
        lib.extract_minwt_cws(10, as6, bs6, cws_buf)
        adj = dict(base_adj)
        raw = bytes(cws_buf)
        for ci in range(225):
            off = ci * 10
            adj[60 + ci] = [10 + 5 * j + raw[off + j] for j in range(10) if raw[off + j] < 5]
        g = pynauty.Graph(number_of_vertices=285, directed=False, adjacency_dict=adj, vertex_coloring=coloring)
        cert = pynauty.certificate(g)
        seen_all.add(cert)
        if is_s and cert not in seen_symp:
            seen_symp[cert] = list(arc)
    return seen_all, seen_symp


def main() -> None:
    global _G_SO, _G_F16_MASK, _G_LINES, _G_ALL10, _G_ALL10_SYMP
    t0 = time.time()
    f16_sub, f16_mask = build_f16_subalgebras()
    valid_A = [a for a in GL2 if DET_T[a ^ I2] != 0]
    lines = [(a, b) for a in valid_A for b in valid_A if DET_T[a ^ b] != 0]
    (s4_maps, pf_maps), _ = build_g2880(lines)
    orbit_data = prepare_orbits(lines, s4_maps, pf_maps)

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "f.c"
        sp = Path(td) / "f.so"
        cp.write_text(FAST_C)
        subprocess.run(["cc", "-O3", "-march=native", "-shared", "-fPIC", str(cp), "-o", str(sp)], check=True)
        lib = ctypes.CDLL(str(sp))
        lib.init_tables((ctypes.c_uint64 * 256)(*f16_mask))

        all10, all10_symp = [], []
        all11, all11_symp = [], []
        for oidx, rep, sz, stab_sz, na, nb, ng, no, l6 in orbit_data:
            nn = len(na)
            a5, b5 = lines[rep]
            o10 = (ctypes.c_int32 * (30000 * 6))()
            os10 = (ctypes.c_uint8 * 30000)()
            n10 = ctypes.c_int()
            o11 = (ctypes.c_int32 * (1000 * 7))()
            os11 = (ctypes.c_uint8 * 1000)()
            n11 = ctypes.c_int()
            lib.dump_orbit(
                nn,
                ctypes.c_uint8(a5),
                ctypes.c_uint8(b5),
                ctypes.c_int32(rep),
                (ctypes.c_uint8 * nn)(*na),
                (ctypes.c_uint8 * nn)(*nb),
                (ctypes.c_int32 * nn)(*ng),
                (ctypes.c_int32 * nn)(*no),
                len(l6),
                (ctypes.c_int32 * len(l6))(*l6),
                o10,
                os10,
                ctypes.byref(n10),
                o11,
                os11,
                ctypes.byref(n11),
            )
            for i in range(n10.value):
                all10.append(tuple(int(o10[i * 6 + j]) for j in range(6)))
                all10_symp.append(int(os10[i]))
            for i in range(n11.value):
                all11.append(tuple(int(o11[i * 7 + j]) for j in range(7)))
                all11_symp.append(int(os11[i]))

        _G_SO = str(sp)
        _G_F16_MASK = f16_mask
        _G_LINES = lines
        _G_ALL10 = all10
        _G_ALL10_SYMP = all10_symp

        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            res10 = list(ex.map(_worker_10, range(16)))
        certs10 = set()
        symp10_reps = {}
        for a, s in res10:
            certs10 |= a
            symp10_reps.update(s)

        # Canonicalize all 32 non-F_16 11-arcs
        cws11 = (ctypes.c_uint8 * (275 * 11))()
        as7 = (ctypes.c_uint8 * 7)()
        bs7 = (ctypes.c_uint8 * 7)()
        base11 = {j: [11 + 5 * j + p for p in range(5)] for j in range(11)}
        col11 = [set(range(11)), set(range(11, 66)), set(range(66, 341))]
        certs11 = set()
        for arc in all11:
            for i in range(7):
                a, b = lines[arc[i]]
                as7[i] = a
                bs7[i] = b
            lib.extract_minwt_cws(11, as7, bs7, cws11)
            adj = dict(base11)
            raw = bytes(cws11)
            for ci in range(275):
                off = ci * 11
                adj[66 + ci] = [11 + 5 * j + raw[off + j] for j in range(11) if raw[off + j] < 5]
            g = pynauty.Graph(number_of_vertices=341, directed=False, adjacency_dict=adj, vertex_coloring=col11)
            certs11.add(pynauty.certificate(g))

        assert len(certs10) == 203, f"Expected 203 BGL classes at n=10, got {len(certs10)}"
        assert len(certs11) == 1, f"Expected 1 BGL class at n=11, got {len(certs11)}"
        assert sum(all11_symp) == 0

        out = {
            "n10_raw_non_f16": len(all10),
            "n10_bgl_classes": len(certs10),
            "n10_raw_non_f16_symp": sum(all10_symp),
            "n10_non_f16_symp_classes": len(symp10_reps),
            "n10_symp_class_reps": list(symp10_reps.values()),
            "n11_raw_non_f16": len(all11),
            "n11_bgl_classes": len(certs11),
            "n11_raw_non_f16_symp": sum(all11_symp),
            "elapsed_s": round(time.time() - t0, 3),
        }
        out_path = Path("results/pg5_4_bgl_classes.json")
        out_path.write_text(json.dumps(out, indent=2))
        print(
            f"VERIFIED BGL 2023 EXACT COUNTS: n=10 -> {len(certs10)} classes ({len(symp10_reps)} symp), "
            f"n=11 -> {len(certs11)} class (0 symp) in {out['elapsed_s']}s. Saved to {out_path}"
        )


if __name__ == "__main__":
    main()
