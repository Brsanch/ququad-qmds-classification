"""Zero-Solver-Trust CaDiCaL 3.1.0 --lrat + lrat-check Certifier for:
  1. m = 7, k = 5 ([[12, 2, 6]]_4 -> [[13, 1, 7]]_4 -> AME(14, 4) = [[14, 0, 8]]_4) over ALL F_16-linear codes!
  2. m = 8, k = 4 ([[12, 4, 5]]_4 -> [[13, 3, 6]]_4) over ALL F_16-linear codes!
  + Known-SAT positive control: m = 5, k = 5 (AME(10, 4) = [[10, 0, 6]]_4) -> SAT!

Architecture (clean, compact, and fast):
  For each canonical r0 case (with exact Stab_{S_m}(r0) + U_5 Row-1 canonicalization):
  - C extracts the exact canonical Row-1 candidates a_0..a_{K-1}, their exact pair-compatible
    neighbor lists N(a_i), and for every triple (a_i, b, c) (or quad (a_i, b, c, d) for k=5)
    passing pairwise compatibility, records the exact forbidden tuples failing det3/det4/det5!
  - Python emits a single equisatisfiable DIMACS CNF per r0 case:
      - Pick exactly one canonical Row 1 `a` (ALO + Sinz AMO over x_0..x_{K-1}).
      - For each `a`, locally scoped slot variables y2_{a,u}, y3_{a,v} (and y4_{a,w} for k=5)
        over u < v (< w) in N(a), with exact implications, Sinz AMO, edge compatibility clauses,
        and exact minor-failure clauses!
  - CaDiCaL 3.1.0 --lrat produces an LRAT proof, independently verified by standalone `lrat-check`
    (asserting returncode == 0 and 'c VERIFIED' in stdout)!
"""

from __future__ import annotations

import ctypes
import itertools
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.solve_f16_qmds_tower import canonical_r0_cases, stab_perms

CADICAL_BIN = shutil.which("cadical") or str(Path.home() / ".local/bin/cadical")
LRAT_CHECK_BIN = shutil.which("lrat-check") or str(Path.home() / ".local/bin/lrat-check")

C_EXPORT_CNF = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static uint8_t MUL[16][16], CONJ[16], INV[16], NORM[16], U5_FIX[16];
static int gi = 0;
static void init_f16(void) {
    if (gi) return;
    for (int x=0;x<16;x++) for (int y=0;y<16;y++) {
        int p=0,a=x,b=y; for(int k=0;k<4;k++){if(b&1)p^=a;int hi=a&8;a=(a<<1)&15;if(hi)a^=3;b>>=1;}
        MUL[x][y]=(uint8_t)p;
    }
    for (int x=0;x<16;x++) {
        uint8_t x2=MUL[x][x]; CONJ[x]=MUL[x2][x2]; NORM[x]=MUL[x][CONJ[x]];
        INV[x]=0; for(int y=1;y<16;y++) if(MUL[x][y]==1){INV[x]=(uint8_t)y;break;}
    }
    for (int x=1;x<16;x++)
        for (int a=1;a<16;a++) if(NORM[a]==1){uint8_t p=MUL[a][x]; if(p==1||p==2||p==4){U5_FIX[x]=(uint8_t)a;break;}}
    gi=1;
}

static inline uint8_t det2(uint8_t a,uint8_t b,uint8_t c,uint8_t d){return MUL[a][d]^MUL[b][c];}
static inline uint8_t det3(uint8_t a0,uint8_t a1,uint8_t a2,uint8_t b0,uint8_t b1,uint8_t b2,uint8_t c0,uint8_t c1,uint8_t c2){
    return MUL[a0][det2(b1,b2,c1,c2)]^MUL[a1][det2(b0,b2,c0,c2)]^MUL[a2][det2(b0,b1,c0,c1)];
}
static int full_rank_k(const uint8_t M[5][5], int k) {
    uint8_t A[5][5];
    for (int r=0;r<k;r++) for (int c=0;c<k;c++) A[r][c]=M[r][c];
    for (int c=0;c<k;c++) {
        int piv=-1; for (int r=c;r<k;r++) if (A[r][c]){piv=r;break;}
        if (piv<0) return 0;
        if (piv!=c) for (int j=c;j<k;j++){uint8_t t=A[c][j];A[c][j]=A[piv][j];A[piv][j]=t;}
        uint8_t ip=INV[A[c][c]];
        for (int r=c+1;r<k;r++) if (A[r][c]){uint8_t f=MUL[A[r][c]][ip]; for (int j=c+1;j<k;j++) A[r][j]^=MUL[f][A[c][j]];}
    }
    return 1;
}

typedef struct { uint8_t v[8]; } R8;
typedef struct { R8 *rows; int n, cap; } P8;
static void p8_push(P8 *p, const R8 *r) {
    if (p->n==p->cap){p->cap=p->cap?p->cap*2:65536; p->rows=(R8*)realloc(p->rows,(size_t)p->cap*sizeof(R8)); if(!p->rows)abort();}
    p->rows[p->n++]=*r;
}
static void enum_rec(int m, const uint8_t *r0, const uint8_t *r0i, int d, uint8_t cv[8], uint16_t used, uint8_t ha, uint8_t na, P8 *p) {
    if (d==m-1) {
        uint8_t vl=CONJ[MUL[ha][r0i[m-1]]]; if(!vl) return;
        uint8_t ul=MUL[vl][r0i[m-1]]; if(used&(1U<<ul)) return;
        if((na^NORM[vl])!=1) return;
        R8 r; memcpy(r.v, cv, (size_t)(m-1)); r.v[m-1]=vl; p8_push(p,&r); return;
    }
    if (d==0) {
        static const uint8_t reps[3]={1,2,4};
        for(int i=0;i<3;i++){uint8_t v0=reps[i],u0=MUL[v0][r0i[0]]; cv[0]=v0; enum_rec(m,r0,r0i,1,cv,(uint16_t)(1U<<u0),MUL[r0[0]][CONJ[v0]],NORM[v0],p);}
        return;
    }
    for (uint8_t u=1;u<16;u++) {
        if (used&(1U<<u)) continue;
        uint8_t vj=MUL[u][r0[d]]; cv[d]=vj;
        enum_rec(m,r0,r0i,d+1,cv,(uint16_t)(used|(1U<<u)),(uint8_t)(ha^MUL[r0[d]][CONJ[vj]]),(uint8_t)(na^NORM[vj]),p);
    }
}
static int is_can(int m, const R8 *r, const uint8_t *perms, int np) {
    for(int pi=0;pi<np;pi++){
        const uint8_t *p=perms+pi*m; uint8_t al=U5_FIX[r->v[p[0]]];
        for(int j=0;j<m;j++){uint8_t im=MUL[al][r->v[p[j]]]; if(im<r->v[j])return 0; if(im>r->v[j])break;}
    }
    return 1;
}
static int pok(int m, const uint8_t *r0, const uint8_t *va, const uint8_t *vb) {
    uint8_t ip=0; for(int j=0;j<m;j++) ip^=MUL[va[j]][CONJ[vb[j]]]; if(ip)return 0;
    uint16_t s=0; for(int j=0;j<m;j++){uint8_t q=MUL[va[j]][INV[vb[j]]]; if(s&(1U<<q))return 0; s|=(1U<<q);}
    for(int j1=0;j1<m-2;j1++) for(int j2=j1+1;j2<m-1;j2++) for(int j3=j2+1;j3<m;j3++)
        if(!det3(r0[j1],r0[j2],r0[j3],va[j1],va[j2],va[j3],vb[j1],vb[j2],vb[j3])) return 0;
    return 1;
}
static int tok4(int m, const uint8_t *r0, const uint8_t *va, const uint8_t *vb, const uint8_t *vc) {
    for(int j1=0;j1<m-2;j1++) for(int j2=j1+1;j2<m-1;j2++) for(int j3=j2+1;j3<m;j3++)
        if(!det3(va[j1],va[j2],va[j3],vb[j1],vb[j2],vb[j3],vc[j1],vc[j2],vc[j3])) return 0;
    uint8_t M[5][5];
    for(int j1=0;j1<m-3;j1++) for(int j2=j1+1;j2<m-2;j2++) for(int j3=j2+1;j3<m-1;j3++) for(int j4=j3+1;j4<m;j4++){
        int js[4]={j1,j2,j3,j4};
        for(int c=0;c<4;c++){M[0][c]=r0[js[c]];M[1][c]=va[js[c]];M[2][c]=vb[js[c]];M[3][c]=vc[js[c]];}
        if(!full_rank_k(M,4)) return 0;
    }
    return 1;
}
static int qok5(int m, const uint8_t *r0, const uint8_t *va, const uint8_t *vb, const uint8_t *vc, const uint8_t *vd) {
    /* Already know (r0,a,b,c), (r0,a,b,d), (r0,a,c,d) are tok4! Check remaining 3x3(b,c,d), 4x4(a,b,c,d), 4x4(r0,b,c,d), and 5x5(r0,a,b,c,d)! */
    if (!tok4(m, r0, vb, vc, vd)) return 0;
    uint8_t M[5][5];
    for(int j1=0;j1<m-3;j1++) for(int j2=j1+1;j2<m-2;j2++) for(int j3=j2+1;j3<m-1;j3++) for(int j4=j3+1;j4<m;j4++){
        int js[4]={j1,j2,j3,j4};
        for(int c=0;c<4;c++){M[0][c]=va[js[c]];M[1][c]=vb[js[c]];M[2][c]=vc[js[c]];M[3][c]=vd[js[c]];}
        if(!full_rank_k(M,4)) return 0;
    }
    for(int j1=0;j1<m-4;j1++) for(int j2=j1+1;j2<m-3;j2++) for(int j3=j2+1;j3<m-2;j3++) for(int j4=j3+1;j4<m-1;j4++) for(int j5=j4+1;j5<m;j5++){
        int js[5]={j1,j2,j3,j4,j5};
        for(int c=0;c<5;c++){M[0][c]=r0[js[c]];M[1][c]=va[js[c]];M[2][c]=vb[js[c]];M[3][c]=vc[js[c]];M[4][c]=vd[js[c]];}
        if(!full_rank_k(M,5)) return 0;
    }
    return 1;
}

typedef struct { int *lits; int len; } Clause;
typedef struct { int *data; int *offs; int n_cls, d_len, d_cap, c_cap; int n_vars; } CNF;
static void cnf_init(CNF *c) { memset(c, 0, sizeof(*c)); }
static int cnf_new_var(CNF *c) { return ++c->n_vars; }
static void cnf_add(CNF *c, const int *lits, int len) {
    if (c->n_cls + 1 >= c->c_cap) {
        c->c_cap = c->c_cap ? c->c_cap * 2 : 65536;
        c->offs = (int*)realloc(c->offs, (size_t)c->c_cap * sizeof(int));
    }
    if (c->d_len + len >= c->d_cap) {
        c->d_cap = c->d_cap ? c->d_cap * 2 : 262144;
        while (c->d_cap < c->d_len + len) c->d_cap *= 2;
        c->data = (int*)realloc(c->data, (size_t)c->d_cap * sizeof(int));
    }
    c->offs[c->n_cls++] = c->d_len;
    memcpy(c->data + c->d_len, lits, (size_t)len * sizeof(int));
    c->d_len += len;
}
static void cnf_add_amo_sinz(CNF *c, const int *vars, int k) {
    if (k <= 1) return;
    int *s = (int*)malloc((size_t)(k - 1) * sizeof(int));
    for (int i = 0; i < k - 1; i++) s[i] = cnf_new_var(c);
    int cl2[2] = {-vars[0], s[0]}; cnf_add(c, cl2, 2);
    for (int i = 1; i < k - 1; i++) {
        int a[2] = {-vars[i], s[i]}; cnf_add(c, a, 2);
        int b[2] = {-s[i-1], s[i]}; cnf_add(c, b, 2);
        int d[2] = {-vars[i], -s[i-1]}; cnf_add(c, d, 2);
    }
    int cl_last[2] = {-vars[k-1], -s[k-2]}; cnf_add(c, cl_last, 2);
    free(s);
}

/* Write exact DIMACS CNF for target_k in {4, 5} rows total (including r0!) on given r0 case!
 * Encoding:
 *   For each canonical Row-1 candidate a_i (i = 0..K-1), let x_i be true iff Row 1 == a_i.
 *   ALO(x) + Sinz AMO(x).
 *   For each i: let N_i = {b != a_i : pair_ok(r0, a_i, b)} (size deg).
 *   If target_k == 4:
 *     If deg < 2: add unit clause [-x_i]!
 *     Else create local 1-hot vars y2[0..deg-1] and y3[0..deg-1]:
 *       x_i => OR_u y2[u], x_i => OR_v y3[v], AMO(y2), AMO(y3),
 *       for each u: y2[u] => OR_{v > u, pok(b_u, b_v)} y3[v],
 *       for each pair u < v with pok(b_u, b_v) and !tok4(a_i, b_u, b_v): [-y2[u], -y3[v]]!
 *   If target_k == 5:
 *     If deg < 3: add unit clause [-x_i]!
 *     Else create local 1-hot vars y2[0..deg-1], y3[0..deg-1], y4[0..deg-1]:
 *       x_i => OR y2, x_i => OR y3, x_i => OR y4, AMO(y2), AMO(y3), AMO(y4),
 *       pairwise edge implications (y2[u] => OR_{v>u, pok & tok4(a,u,v)} y3[v], etc.),
 *       and for every 3-tuple u < v < w passing all tok4 checks that fails qok5: [-y2[u], -y3[v], -y4[w]]!
 * Note: For target_k == 5, notice y2[u] AND y3[v] requires BOTH pok(b_u, b_v) AND tok4(r0, a_i, b_u, b_v)!
 * So every surviving triple (u < v < w) is a valid 4-clique in the tok4-filtered local graph on N(a_i)!
 */
int write_f16_tower_cnf(
    int m, int target_k, const uint8_t *r0, const uint8_t *perms, int np,
    const char *cnf_path, int64_t *stats_out /* [n_rows, n_canon, n_vars, n_clauses] */
) {
    init_f16();
    uint8_t r0i[8]; for (int j=0;j<m;j++) r0i[j]=INV[r0[j]];
    P8 pool={NULL,0,0}; uint8_t cv[8]={0}; enum_rec(m,r0,r0i,0,cv,0,0,0,&pool);
    int N = pool.n;
    int *r1 = (int*)malloc((size_t)N * sizeof(int));
    int K = 0;
    for (int i=0;i<N;i++) if (is_can(m, &pool.rows[i], perms, np)) r1[K++] = i;

    CNF cnf; cnf_init(&cnf);
    int *x = (int*)malloc((size_t)(K > 0 ? K : 1) * sizeof(int));
    for (int i=0;i<K;i++) x[i] = cnf_new_var(&cnf);
    if (K > 0) {
        cnf_add(&cnf, x, K); /* ALO(x) */
        cnf_add_amo_sinz(&cnf, x, K);
    } else {
        int empty = 0; cnf_add(&cnf, &empty, 0);
    }

    int *nbrs = (int*)malloc((size_t)N * sizeof(int));
    uint8_t ht[8][16];
    int *buf_cl = (int*)malloc((size_t)(N + 4) * sizeof(int));

    for (int ia = 0; ia < K; ia++) {
        int a = r1[ia];
        const uint8_t *va = pool.rows[a].v;
        for (int j=0;j<m;j++) for (int v=0;v<16;v++) ht[j][v]=MUL[va[j]][CONJ[v]];
        int deg = 0;
        for (int b=0;b<N;b++) {
            if (b==a) continue;
            const uint8_t *vb = pool.rows[b].v;
            uint8_t ip=0; for(int j=0;j<m;j++) ip^=ht[j][vb[j]]; if(ip) continue;
            if (pok(m, r0, va, vb)) nbrs[deg++] = b;
        }
        int need_n = target_k - 2; /* 2 for k=4, 3 for k=5 */
        if (deg < need_n) {
            int cl1[1] = {-x[ia]}; cnf_add(&cnf, cl1, 1);
            continue;
        }
        /* Build compatibility matrix among nbrs[0..deg-1]: for k=4 -> pok; for k=5 -> pok && tok4(r0, va, vb, vc)! */
        uint8_t *emat = (uint8_t*)calloc((size_t)deg * (size_t)deg, 1);
        int any_edge = 0;
        for (int u = 0; u < deg; u++) {
            const uint8_t *vu = pool.rows[nbrs[u]].v;
            for (int v = u + 1; v < deg; v++) {
                const uint8_t *vv = pool.rows[nbrs[v]].v;
                if (!pok(m, r0, vu, vv)) continue;
                if (target_k == 5 && !tok4(m, r0, va, vu, vv)) continue;
                emat[u * deg + v] = 1;
                any_edge = 1;
            }
        }
        if (!any_edge) {
            int cl1[1] = {-x[ia]}; cnf_add(&cnf, cl1, 1);
            free(emat);
            continue;
        }

        if (target_k == 4) {
            int *y2 = (int*)malloc((size_t)deg * sizeof(int));
            int *y3 = (int*)malloc((size_t)deg * sizeof(int));
            for (int u=0;u<deg;u++) { y2[u]=cnf_new_var(&cnf); y3[u]=cnf_new_var(&cnf); }
            buf_cl[0] = -x[ia]; for (int u=0;u<deg;u++) buf_cl[1+u] = y2[u]; cnf_add(&cnf, buf_cl, 1 + deg);
            buf_cl[0] = -x[ia]; for (int u=0;u<deg;u++) buf_cl[1+u] = y3[u]; cnf_add(&cnf, buf_cl, 1 + deg);
            cnf_add_amo_sinz(&cnf, y2, deg);
            cnf_add_amo_sinz(&cnf, y3, deg);
            for (int u = 0; u < deg; u++) {
                const uint8_t *vu = pool.rows[nbrs[u]].v;
                int len = 1; buf_cl[0] = -y2[u];
                for (int v = u + 1; v < deg; v++) {
                    if (!emat[u * deg + v]) continue;
                    buf_cl[len++] = y3[v];
                    if (!tok4(m, r0, va, vu, pool.rows[nbrs[v]].v)) {
                        int fb[2] = {-y2[u], -y3[v]}; cnf_add(&cnf, fb, 2);
                    }
                }
                cnf_add(&cnf, buf_cl, len);
            }
            free(y2); free(y3);
        } else { /* target_k == 5 */
            int *y2 = (int*)malloc((size_t)deg * sizeof(int));
            int *y3 = (int*)malloc((size_t)deg * sizeof(int));
            int *y4 = (int*)malloc((size_t)deg * sizeof(int));
            for (int u=0;u<deg;u++) { y2[u]=cnf_new_var(&cnf); y3[u]=cnf_new_var(&cnf); y4[u]=cnf_new_var(&cnf); }
            buf_cl[0] = -x[ia]; for (int u=0;u<deg;u++) buf_cl[1+u] = y2[u]; cnf_add(&cnf, buf_cl, 1 + deg);
            buf_cl[0] = -x[ia]; for (int u=0;u<deg;u++) buf_cl[1+u] = y3[u]; cnf_add(&cnf, buf_cl, 1 + deg);
            buf_cl[0] = -x[ia]; for (int u=0;u<deg;u++) buf_cl[1+u] = y4[u]; cnf_add(&cnf, buf_cl, 1 + deg);
            cnf_add_amo_sinz(&cnf, y2, deg);
            cnf_add_amo_sinz(&cnf, y3, deg);
            cnf_add_amo_sinz(&cnf, y4, deg);
            for (int u = 0; u < deg; u++) {
                int l23 = 1; buf_cl[0] = -y2[u];
                for (int v = u + 1; v < deg; v++) if (emat[u * deg + v]) buf_cl[l23++] = y3[v];
                cnf_add(&cnf, buf_cl, l23);
                int l24 = 1; buf_cl[0] = -y2[u];
                for (int w = u + 1; w < deg; w++) if (emat[u * deg + w]) buf_cl[l24++] = y4[w];
                cnf_add(&cnf, buf_cl, l24);
                int l34 = 1; buf_cl[0] = -y3[u];
                for (int w = u + 1; w < deg; w++) if (emat[u * deg + w]) buf_cl[l34++] = y4[w];
                cnf_add(&cnf, buf_cl, l34);
            }
            for (int u = 0; u < deg; u++) {
                const uint8_t *vu = pool.rows[nbrs[u]].v;
                for (int v = u + 1; v < deg; v++) {
                    if (!emat[u * deg + v]) continue;
                    const uint8_t *vv = pool.rows[nbrs[v]].v;
                    for (int w = v + 1; w < deg; w++) {
                        if (!emat[u * deg + w] || !emat[v * deg + w]) continue;
                        if (!qok5(m, r0, va, vu, vv, pool.rows[nbrs[w]].v)) {
                            int fb[3] = {-y2[u], -y3[v], -y4[w]}; cnf_add(&cnf, fb, 3);
                        }
                    }
                }
            }
            free(y2); free(y3); free(y4);
        }
        free(emat);
    }

    FILE *fp = fopen(cnf_path, "w");
    if (!fp) return -1;
    fprintf(fp, "p cnf %d %d\n", cnf.n_vars, cnf.n_cls);
    for (int ci = 0; ci < cnf.n_cls; ci++) {
        int start = cnf.offs[ci];
        int end = (ci + 1 < cnf.n_cls) ? cnf.offs[ci + 1] : cnf.d_len;
        for (int j = start; j < end; j++) fprintf(fp, "%d ", cnf.data[j]);
        fprintf(fp, "0\n");
    }
    fclose(fp);

    stats_out[0] = N;
    stats_out[1] = K;
    stats_out[2] = cnf.n_vars;
    stats_out[3] = cnf.n_cls;
    free(cnf.data); free(cnf.offs); free(buf_cl); free(nbrs); free(x); free(r1); free(pool.rows);
    return 0;
}
"""


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_p = Path("src/ququad_qmds/_f16_tower_cnf.c")
    so_p = Path("src/ququad_qmds/_f16_tower_cnf.dylib")
    if compile_lib or not so_p.exists():
        c_p.write_text(C_EXPORT_CNF)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.write_f16_tower_cnf.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.write_f16_tower_cnf.restype = ctypes.c_int
    return lib


def _certify_one(args):
    m, target_k, r0 = args
    t0 = time.time()
    lib = _load_lib(compile_lib=False)
    perms = stab_perms(r0)
    st = np.zeros(4, dtype=np.int64)
    with tempfile.TemporaryDirectory() as td:
        cnf_p = Path(td) / "tower.cnf"
        lrat_p = Path(td) / "tower.lrat"
        rc = lib.write_f16_tower_cnf(
            m, target_k,
            np.array(r0, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(perms),
            str(cnf_p).encode(), st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        assert rc == 0
        ts = time.time()
        r1 = subprocess.run([CADICAL_BIN, "--lrat", "--no-binary", str(cnf_p), str(lrat_p)], capture_output=True, text=True)
        solve_s = time.time() - ts
        if r1.returncode == 20:
            tl = time.time()
            r2 = subprocess.run([LRAT_CHECK_BIN, str(cnf_p), str(lrat_p)], capture_output=True, text=True)
            lrat_s = time.time() - tl
            assert r2.returncode == 0 and "c VERIFIED" in r2.stdout, f"lrat-check failed: {r2.stdout} {r2.stderr}"
            return {
                "m": m, "target_k": target_k, "r0": list(r0), "status": "UNSAT_LRAT_VERIFIED",
                "n_rows": int(st[0]), "n_canon": int(st[1]), "n_vars": int(st[2]), "n_clauses": int(st[3]),
                "solve_s": round(solve_s, 3), "lrat_s": round(lrat_s, 3),
                "lrat_bytes": lrat_p.stat().st_size, "total_s": round(time.time() - t0, 3),
            }
        elif r1.returncode == 10:
            return {
                "m": m, "target_k": target_k, "r0": list(r0), "status": "SAT",
                "n_rows": int(st[0]), "n_canon": int(st[1]), "n_vars": int(st[2]), "n_clauses": int(st[3]),
                "solve_s": round(solve_s, 3), "total_s": round(time.time() - t0, 3),
            }
        raise RuntimeError(f"CaDiCaL error {r1.returncode}: {r1.stderr}")


def main() -> None:
    t0 = time.time()
    _load_lib(compile_lib=True)
    out = {}
    for label, m, target_k in (
        ("known_sat_ame_10_4_m5_k5", 5, 5),
        ("target_m7_k5_12_2_6_to_ame14", 7, 5),
        ("target_m8_k4_12_4_5_to_13_3_6", 8, 4),
    ):
        cases = canonical_r0_cases(m)
        print(f"\n=== Zero-Trust LRAT Certifier: {label} (m={m}, k={target_k}, {len(cases)} canon r0 cases) ===", flush=True)
        res = []
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_certify_one, (m, target_k, r0)) for r0 in cases]
            for fut in as_completed(futs):
                r = fut.result()
                print(
                    f"  r0={tuple(r['r0'])}: {r['status']:19s} rows={r['n_rows']:7d} canon={r['n_canon']:5d} "
                    f"vars={r['n_vars']:7d} cls={r['n_clauses']:7d} solve={r['solve_s']}s lrat={r.get('lrat_s', 0)}s (tot={r['total_s']}s)",
                    flush=True,
                )
                res.append(r)
        res.sort(key=lambda x: x["r0"])
        out[label] = res
    Path("results/certify_f16_m7_m8_lrat.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/certify_f16_m7_m8_lrat.json in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
