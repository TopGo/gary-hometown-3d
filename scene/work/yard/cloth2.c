// 小布料求解器（XPBD，小步长）。clang -O3 -ffast-math -march=native -shared -fPIC cloth.c -o cloth.dylib
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef float F;
typedef struct { F x, y, z; } V;
static inline V sub(V a, V b) { V r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline V add(V a, V b) { V r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline V mul(V a, F s) { V r = {a.x * s, a.y * s, a.z * s}; return r; }
static inline F dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { V r = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; return r; }
static inline F frac_noise(int ix, int iy, int iz) { unsigned h = (unsigned)ix * 374761393u + (unsigned)iy * 668265263u + (unsigned)iz * 2147483647u; h = (h ^ (h >> 13)) * 1274126177u; return (F)((h ^ (h >> 16)) & 0xffffff) / 16777215.f; }
static F vnoise(F x, F y, F z) {
    int ix = (int)floorf(x), iy = (int)floorf(y), iz = (int)floorf(z); F fx = x - ix, fy = y - iy, fz = z - iz; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
    F r = 0; for (int k = 0; k < 8; k++) { int a = k & 1, b = (k >> 1) & 1, c = k >> 2; r += frac_noise(ix + a, iy + b, iz + c) * (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (c ? fz : 1 - fz); } return r * 2 - 1;
}
/* n 顶点；x,v 位置速度；w 逆质量（0=钉住）；nc 距离约束 ci/cj/rest/comp（柔度，米每牛）；kind: 0=双向 1=只抗拉
   nt 三角形 tri；caps: ncap 根胶囊 (ax ay az bx by bz r)；tgt 钉住点的目标位置（逐帧线性走到）
   wind: 平均风矢量；gust: 阵风强度随帧 (nframe)；out: 每 every 帧存一次 nout*n*3 */
int simulate(int n, F *X, F *Vv, const F *w, int nc, const int *ci, const int *cj, const F *rest, const F *comp, const unsigned char *kind,
             int nt, const int *tri, int ncap, const F *caps, const F *wind, const F *gust, F gustscale, int nframe, int nsub, F dt, F damp, F grav, F areadens,
             F selfr, const int *grp, F mu, F ground, int every, F *out, int seed, int f0, F press, F ztop) {
    V *x = (V *)X, *v = (V *)Vv; V *p = malloc(sizeof(V) * n), *fo = malloc(sizeof(V) * n); F h = dt / nsub; F *area = calloc(n, sizeof(F)); int no = 0;
    int HS = 1; while (HS < n * 2) HS <<= 1; int *head = malloc(sizeof(int) * HS), *nxt = malloc(sizeof(int) * n); F cell = selfr * 1.05f; int *cand = malloc(sizeof(int) * n * 24), ncand = 0;
    for (int f = 0; f < nframe; f++) {
        F g = gust ? gust[f] : 1.f; F T = (f + f0) * dt;
        for (int s = 0; s < nsub; s++) {
            if (s % 4 == 0) {   // 风力每四小步更新一次
                memset(fo, 0, sizeof(V) * n);
                if (wind) for (int t = 0; t < nt; t++) {
                    int a = tri[3 * t], b = tri[3 * t + 1], c = tri[3 * t + 2]; V N = cross(sub(x[b], x[a]), sub(x[c], x[a])); F A2 = sqrtf(dot(N, N)) + 1e-12f; V nn = mul(N, 1 / A2);
                    V q = x[a]; F k = 1.1f, tx = T * 1.4f; V W = {wind[0], wind[1], wind[2]}; F spd = g * gustscale;
                    F e1 = vnoise(q.x * k - tx + seed, q.y * k + tx * .4f, q.z * k * .8f + T * .5f), e2 = vnoise(q.x * 2.7f - tx * 2.f + 31, q.y * 2.7f + seed, q.z * 2.2f + T * 1.3f);
                    W = mul(W, spd * (1.f + .75f * e1 + .45f * e2)); W.x += spd * .5f * e2; W.z += spd * .25f * e1;
                    V vm = mul(add(add(v[a], v[b]), v[c]), 1.f / 3); V rel = sub(W, vm); F vn = dot(rel, nn); F fm = .6f * 1.2f * (A2 * .5f) * vn * fabsf(vn) * 1.15f + .04f * 1.2f * (A2 * .5f) * vn; V ff = mul(nn, fm / 3);
                    if (press != 0) { F zc = (x[a].z + x[b].z + x[c].z) / 3, dp = ztop - zc; if (dp > 0) ff = add(ff, mul(nn, press * dp * A2 * .5f / 3)); }   // 粮食的侧压：越深越大
                    fo[a] = add(fo[a], ff); fo[b] = add(fo[b], ff); fo[c] = add(fo[c], ff);
                }
            }
            for (int i = 0; i < n; i++) { p[i] = x[i]; if (w[i] == 0) continue; v[i].z -= grav * h; v[i] = add(v[i], mul(fo[i], h * w[i])); F d = 1.f - damp * h; v[i] = mul(v[i], d); x[i] = add(x[i], mul(v[i], h)); }
            F ih2 = 1.f / (h * h);
            for (int q = 0; q < nc; q++) {
                int c = (s & 1) ? nc - 1 - q : q; int i = ci[c], j = cj[c]; F wi = w[i], wj = w[j], ws = wi + wj; if (ws == 0) continue; V d = sub(x[i], x[j]); F l = sqrtf(dot(d, d)); if (l < 1e-9f) continue;
                F C = l - rest[c]; if (kind[c] && C < 0) continue; F lam = -C / (ws + comp[c] * ih2); V dd = mul(d, lam / l); x[i] = add(x[i], mul(dd, wi)); x[j] = sub(x[j], mul(dd, wj));
            }
            for (int k = 0; k < ncap; k++) {
                const F *c = caps + 7 * k; V a = {c[0], c[1], c[2]}, b = {c[3], c[4], c[5]}; V ab = sub(b, a); F L2 = dot(ab, ab) + 1e-12f, r = c[6];
                for (int i = 0; i < n; i++) { if (w[i] == 0) continue; V ap = sub(x[i], a); F t = dot(ap, ab) / L2; t = t < 0 ? 0 : (t > 1 ? 1 : t); V d = sub(ap, mul(ab, t)); F l2 = dot(d, d); if (l2 < r * r) { F l = sqrtf(l2) + 1e-9f; V nn = mul(d, 1 / l); x[i] = add(x[i], mul(nn, r - l)); V dx = sub(x[i], p[i]); V tn = sub(dx, mul(nn, dot(dx, nn))); F tl = sqrtf(dot(tn, tn)) + 1e-12f, mx = mu * (r - l) * 4 + mu * .0002f; x[i] = sub(x[i], mul(tn, tl < mx ? 1.f : mx / tl)); } }
            }
            if (selfr > 0) {
                if (s % 5 == 0) {   // 重新找近邻对
                    F R = selfr * 1.6f; cell = R; memset(head, -1, sizeof(int) * HS); ncand = 0;
                    for (int i = 0; i < n; i++) { int a = (int)floorf(x[i].x / cell), b = (int)floorf(x[i].y / cell), c = (int)floorf(x[i].z / cell); unsigned hsh = ((unsigned)a * 73856093u ^ (unsigned)b * 19349663u ^ (unsigned)c * 83492791u) & (HS - 1); nxt[i] = head[hsh]; head[hsh] = i; }
                    for (int i = 0; i < n; i++) { int a = (int)floorf(x[i].x / cell), b = (int)floorf(x[i].y / cell), c = (int)floorf(x[i].z / cell); int cnt = 0;
                        for (int da = -1; da <= 1; da++) for (int db = -1; db <= 1; db++) for (int dc = -1; dc <= 1; dc++) { unsigned hsh = ((unsigned)(a + da) * 73856093u ^ (unsigned)(b + db) * 19349663u ^ (unsigned)(c + dc) * 83492791u) & (HS - 1);
                            for (int j = head[hsh]; j >= 0; j = nxt[j]) if (j > i) { int gu = abs(grp[2 * i] - grp[2 * j]), gv = abs(grp[2 * i + 1] - grp[2 * j + 1]); if (gu + gv < 3) continue; V d = sub(x[i], x[j]); if (dot(d, d) < R * R && cnt < 12 && ncand < n * 12) { cand[2 * ncand] = i; cand[2 * ncand + 1] = j; ncand++; cnt++; } } } }
                }
                for (int q = 0; q < ncand; q++) { int i = cand[2 * q], j = cand[2 * q + 1]; F ws = w[i] + w[j]; if (ws == 0) continue; V d = sub(x[i], x[j]); F l2 = dot(d, d); if (l2 < selfr * selfr && l2 > 1e-14f) { F l = sqrtf(l2); V dd = mul(d, (selfr - l) / (l * ws) * .5f); x[i] = add(x[i], mul(dd, w[i])); x[j] = sub(x[j], mul(dd, w[j])); } }
            }
            for (int i = 0; i < n; i++) { if (w[i] == 0) continue; if (x[i].z < ground) { x[i].z = ground; x[i].x = p[i].x; x[i].y = p[i].y; } v[i] = mul(sub(x[i], p[i]), 1 / h); F vv = dot(v[i], v[i]); if (vv > 16.f) v[i] = mul(v[i], 4.f / sqrtf(vv)); }
            // 内阻尼：沿约束方向抹掉相对速度的一点点（防抖）
            if (s % 3 == 0) for (int c = 0; c < nc; c++) { int i = ci[c], j = cj[c]; F ws = w[i] + w[j]; if (ws == 0) continue; V dv = sub(v[i], v[j]); V dd = mul(dv, .02f / ws); v[i] = sub(v[i], mul(dd, w[i])); v[j] = add(v[j], mul(dd, w[j])); }
        }
        if (out && every && (f + 1) % every == 0) { memcpy(out + (size_t)no * n * 3, x, sizeof(V) * n); no++; }
    }
    free(p); free(fo); free(area); free(head); free(nxt); free(cand); return no;
}
