// Shared dequantization for the tiled / multi-token matmul kernels.
// The including shader defines buffers `w` (uint8_t[]), `w32` (uint[], same buffer) and `tbl` (uint[])
// and one -D<TYPE>. Buffers are padded by +16 bytes so aligned 32-bit funnel loads stay in bounds.
float f16at(uint o) { return unpackHalf2x16(w32[o >> 2] >> ((o & 2u) << 3)).x; }
uint u16at(uint o) { return (w32[o >> 2] >> ((o & 2u) << 3)) & 0xFFFFu; }
uint u32at(uint o) {
    uint a = o >> 2;
    uint sh = (o & 3u) << 3;
    return (w32[a] >> sh) | ((w32[a + 1u] << 1) << (31u - sh));
}
// 8 consecutive bytes starting at an even byte offset (2-byte aligned): 2 word loads if 4-byte aligned, 3 if 2 mod 4.
void load8_2(uint o, out uint lo, out uint hi) {
    uint a = o >> 2;
    uint w0 = w32[a];
    uint w1 = w32[a + 1u];
    if ((o & 2u) == 0u) {
        lo = w0;
        hi = w1;
    } else {
        uint w2 = w32[a + 2u];
        lo = (w0 >> 16) | (w1 << 16);
        hi = (w1 >> 16) | (w2 << 16);
    }
}
float s8(uint word, uint byte_idx) {
    return float(bitfieldExtract(int(word), int(8u * byte_idx), 8));
}

// Dequantize the 8 consecutive weights starting at column k0 (k0 % 8 == 0) of the row at rb.
void dq8(uint rb, uint k0, out float v[8]) {
#if defined(Q4_K)
    uint b = rb + (k0 >> 8) * 144u;
    uint j = (k0 >> 5) & 7u;
    uint l = k0 & 31u;
    uint wb = b >> 2;
    vec2 dm = unpackHalf2x16(w32[wb]);
    uint s03 = w32[wb + 1u];
    uint s47 = w32[wb + 2u];
    uint s811 = w32[wb + 3u];
    uint sc, mn;
    if (j < 4u) {
        uint sh8 = j * 8u;
        sc = (s03 >> sh8) & 63u;
        mn = (s47 >> sh8) & 63u;
    } else {
        uint sh8 = (j - 4u) * 8u;
        uint b8 = (s811 >> sh8) & 0xFFu;
        sc = (b8 & 0xFu) | (((s03 >> sh8) & 0xC0u) >> 2);
        mn = (b8 >> 4) | (((s47 >> sh8) & 0xC0u) >> 2);
    }
    float dl = dm.x * float(sc);
    float ml = dm.y * float(mn);
    uint qw = (b + 16u + (j >> 1) * 32u + l) >> 2;
    uint q0 = w32[qw];
    uint q1 = w32[qw + 1u];
    uint sh = (j & 1u) * 4u;
    q0 >>= sh;
    q1 >>= sh;
    for (uint i = 0u; i < 4u; i++) {
        v[i] = dl * float((q0 >> (8u * i)) & 0xFu) - ml;
        v[i + 4u] = dl * float((q1 >> (8u * i)) & 0xFu) - ml;
    }
#elif defined(Q5_K)
    uint b = rb + (k0 >> 8) * 176u;
    uint j = (k0 >> 5) & 7u;
    uint l = k0 & 31u;
    uint wb = b >> 2;
    vec2 dm = unpackHalf2x16(w32[wb]);
    uint s03 = w32[wb + 1u];
    uint s47 = w32[wb + 2u];
    uint s811 = w32[wb + 3u];
    uint sc, mn;
    if (j < 4u) {
        uint sh8 = j * 8u;
        sc = (s03 >> sh8) & 63u;
        mn = (s47 >> sh8) & 63u;
    } else {
        uint sh8 = (j - 4u) * 8u;
        uint b8 = (s811 >> sh8) & 0xFFu;
        sc = (b8 & 0xFu) | (((s03 >> sh8) & 0xC0u) >> 2);
        mn = (b8 >> 4) | (((s47 >> sh8) & 0xC0u) >> 2);
    }
    float dl = dm.x * float(sc);
    float ml = dm.y * float(mn);
    uint qw = (b + 48u + (j >> 1) * 32u + l) >> 2;
    uint hw = (b + 16u + l) >> 2;
    uint q0 = w32[qw] >> ((j & 1u) * 4u);
    uint q1 = w32[qw + 1u] >> ((j & 1u) * 4u);
    uint h0 = w32[hw] >> j;
    uint h1 = w32[hw + 1u] >> j;
    for (uint i = 0u; i < 4u; i++) {
        uint a = ((q0 >> (8u * i)) & 0xFu) | (((h0 >> (8u * i)) & 1u) << 4);
        uint c = ((q1 >> (8u * i)) & 0xFu) | (((h1 >> (8u * i)) & 1u) << 4);
        v[i] = dl * float(a) - ml;
        v[i + 4u] = dl * float(c) - ml;
    }
#elif defined(Q6_K)
    uint b = rb + (k0 >> 8) * 210u;
    uint n = k0 & 255u;
    uint half_ = n >> 7;
    uint g = (n >> 5) & 3u;
    uint l = n & 31u;
    uint qlo = b + half_ * 64u + (g & 1u) * 32u + l;
    uint qho = b + 128u + half_ * 32u + l;
    uint sl = (g >> 1) * 4u;
    uint sh = g * 2u;
    float dl = f16at(b + 208u) * float(int8_t(w[b + 192u + half_ * 8u + (l >> 4) + 2u * g]));
    uint l0, l1, h0, h1;
    load8_2(qlo, l0, l1);
    load8_2(qho, h0, h1);
    l0 >>= sl;
    l1 >>= sl;
    h0 >>= sh;
    h1 >>= sh;
    for (uint i = 0u; i < 4u; i++) {
        int a = int(((l0 >> (8u * i)) & 0xFu) | (((h0 >> (8u * i)) & 3u) << 4)) - 32;
        int c = int(((l1 >> (8u * i)) & 0xFu) | (((h1 >> (8u * i)) & 3u) << 4)) - 32;
        v[i] = dl * float(a);
        v[i + 4u] = dl * float(c);
    }
#elif defined(Q2_K)
    uint b = rb + (k0 >> 8) * 84u;
    uint n = k0 & 255u;
    uint half_ = n >> 7;
    uint g = (n >> 5) & 3u;
    uint l = n & 31u;
    uint sc = uint(w[b + half_ * 8u + 2u * g + (l >> 4)]);
    vec2 dm = unpackHalf2x16(w32[(b >> 2) + 20u]);
    float dl = dm.x * float(sc & 0xFu);
    float ml = dm.y * float(sc >> 4);
    uint qw = (b + 16u + half_ * 32u + l) >> 2;
    uint q0 = w32[qw] >> (2u * g);
    uint q1 = w32[qw + 1u] >> (2u * g);
    for (uint i = 0u; i < 4u; i++) {
        v[i] = dl * float((q0 >> (8u * i)) & 3u) - ml;
        v[i + 4u] = dl * float((q1 >> (8u * i)) & 3u) - ml;
    }
#elif defined(Q3_K)
    uint b = rb + (k0 >> 8) * 110u;
    uint n = k0 & 255u;
    uint half_ = n >> 7;
    uint g = (n >> 5) & 3u;
    uint l = n & 31u;
    uint is = half_ * 8u + 2u * g + (l >> 4);
    uint lo4 = (is < 8u) ? (uint(w[b + 96u + is]) & 0xFu) : (uint(w[b + 96u + is - 8u]) >> 4);
    uint hi2 = (uint(w[b + 104u + (is & 3u)]) >> (2u * (is >> 2))) & 3u;
    float dl = f16at(b + 108u) * float(int(lo4 | (hi2 << 4)) - 32);
    uint q0, q1, h0, h1;
    load8_2(b + 32u + half_ * 32u + l, q0, q1);
    load8_2(b + l, h0, h1);
    uint hs = half_ * 4u + g;
    q0 >>= 2u * g;
    q1 >>= 2u * g;
    h0 >>= hs;
    h1 >>= hs;
    for (uint i = 0u; i < 4u; i++) {
        int a = int((q0 >> (8u * i)) & 3u) - ((((h0 >> (8u * i)) & 1u) != 0u) ? 0 : 4);
        int c = int((q1 >> (8u * i)) & 3u) - ((((h1 >> (8u * i)) & 1u) != 0u) ? 0 : 4);
        v[i] = dl * float(a);
        v[i + 4u] = dl * float(c);
    }
#elif defined(Q8_0)
    uint b = rb + (k0 >> 5) * 34u;
    uint l = k0 & 31u;
    float d = f16at(b);
    uint q0, q1;
    load8_2(b + 2u + l, q0, q1);
    for (uint i = 0u; i < 4u; i++) {
        v[i] = d * s8(q0, i);
        v[i + 4u] = d * s8(q1, i);
    }
#elif defined(Q2_0)
    uint b = rb + (k0 >> 6) * 18u;
    float d = f16at(b);
    uint qo = b + 2u + ((k0 & 63u) >> 2);
    for (uint i = 0u; i < 8u; i++) v[i] = d * float(int((uint(w[qo + (i >> 2)]) >> (2u * (i & 3u))) & 3u) - 1);
#elif defined(PTQ1_0)
    uint b = rb + (k0 >> 7) * 28u;
    uint sub = k0 & 127u;
    float d = f16at(b + 26u);
    const uint POW3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
    if (sub < 80u) {
        uint n = sub >> 4;
        uint m0 = sub & 15u;
        uint p = POW3[n];
        for (uint i = 0u; i < 8u; i++) {
            uint qb = (uint(w[b + m0 + i]) * p) & 0xFFu;
            v[i] = d * float(int((qb * 3u) >> 8) - 1);
        }
    } else if (sub < 120u) {
        uint n = (sub - 80u) >> 3;
        uint p = POW3[n];
        for (uint i = 0u; i < 8u; i++) {
            uint qb = (uint(w[b + 16u + i]) * p) & 0xFFu;
            v[i] = d * float(int((qb * 3u) >> 8) - 1);
        }
    } else {
        uint b0 = uint(w[b + 24u]);
        uint b1 = uint(w[b + 25u]);
        for (uint n = 0u; n < 4u; n++) {
            uint p = POW3[n];
            v[2u * n]      = d * float(int((((b0 * p) & 0xFFu) * 3u) >> 8) - 1);
            v[2u * n + 1u] = d * float(int((((b1 * p) & 0xFFu) * 3u) >> 8) - 1);
        }
    }
#elif defined(Q4_0)
    uint b = rb + (k0 >> 5) * 18u;
    uint l = k0 & 31u;
    float d = f16at(b);
    uint q0, q1;
    load8_2(b + 2u + (l & 15u), q0, q1);
    uint sh = (l >> 4) * 4u;
    q0 >>= sh;
    q1 >>= sh;
    for (uint i = 0u; i < 4u; i++) {
        v[i] = d * (float((q0 >> (8u * i)) & 0xFu) - 8.0);
        v[i + 4u] = d * (float((q1 >> (8u * i)) & 0xFu) - 8.0);
    }
#elif defined(Q5_0)
    uint b = rb + (k0 >> 5) * 22u;
    uint l = k0 & 31u;
    float d = f16at(b);
    uint qh = u32at(b + 2u) >> l;
    uint q0, q1;
    load8_2(b + 6u + (l & 15u), q0, q1);
    uint sh = (l >> 4) * 4u;
    q0 >>= sh;
    q1 >>= sh;
    for (uint i = 0u; i < 4u; i++) {
        uint a = ((q0 >> (8u * i)) & 0xFu) | (((qh >> i) & 1u) << 4);
        uint c = ((q1 >> (8u * i)) & 0xFu) | (((qh >> (i + 4u)) & 1u) << 4);
        v[i] = d * (float(a) - 16.0);
        v[i + 4u] = d * (float(c) - 16.0);
    }
#elif defined(Q5_1)
    uint b = rb + (k0 >> 5) * 24u;
    uint l = k0 & 31u;
    uint wb = b >> 2;
    vec2 dm = unpackHalf2x16(w32[wb]);
    uint qh = w32[wb + 1u] >> l;
    uint qw = (b + 8u + (l & 15u)) >> 2;
    uint sh = (l >> 4) * 4u;
    uint q0 = w32[qw] >> sh;
    uint q1 = w32[qw + 1u] >> sh;
    for (uint i = 0u; i < 4u; i++) {
        uint a = ((q0 >> (8u * i)) & 0xFu) | (((qh >> i) & 1u) << 4);
        uint c = ((q1 >> (8u * i)) & 0xFu) | (((qh >> (i + 4u)) & 1u) << 4);
        v[i] = dm.x * float(a) + dm.y;
        v[i + 4u] = dm.x * float(c) + dm.y;
    }
#elif defined(F16)
    uint wo = (rb + k0 * 2u) >> 2;
    for (uint i = 0u; i < 4u; i++) {
        vec2 p = unpackHalf2x16(w32[wo + i]);
        v[2u * i] = p.x;
        v[2u * i + 1u] = p.y;
    }
#elif defined(BF16)
    uint wo = (rb + k0 * 2u) >> 2;
    for (uint i = 0u; i < 4u; i++) {
        uint p = w32[wo + i];
        v[2u * i] = uintBitsToFloat(p << 16);
        v[2u * i + 1u] = uintBitsToFloat(p & 0xFFFF0000u);
    }
#elif defined(MXFP4)
    // 17-byte blocks of 32: 1 E8M0 scale byte + 16 bytes of E2M1 nibbles (low = 0..15, high = 16..31).
    uint b = rb + (k0 >> 5) * 17u;
    uint l = k0 & 31u;
    uint e = uint(w[b]);
    float d = uintBitsToFloat((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u));
    uint qo = b + 1u + (l & 15u);
    uint sh = (l >> 4) * 4u;
    for (uint i = 0u; i < 8u; i++) {
        uint q = (uint(w[qo + i]) >> sh) & 0xFu;
        float mag = float((0xC8643210u >> (4u * (q & 7u))) & 0xFu);   // {0,1,2,3,4,6,8,12}
        v[i] = d * ((q >= 8u) ? -mag : mag);
    }
#elif defined(NVFP4)
    // 36-byte blocks of 64: 4 UE4M3 scales (one per 16) + 32 bytes of E2M1 nibbles; in each
    // 16-weight sub-block, byte j holds weight j (low nibble) and weight j + 8 (high nibble).
    uint b = rb + (k0 >> 6) * 36u;
    uint sbk = (k0 >> 4) & 3u;
    uint sh = ((k0 >> 3) & 1u) * 4u;
    uint sv = uint(w[b + sbk]);
    float d = 0.0;
    if (sv != 0u && sv != 0x7Fu) {
        int e = int((sv >> 3) & 0xFu);
        float mm = float(sv & 7u);
        d = ((e == 0) ? (mm * exp2(-9.0)) : ((1.0 + mm * 0.125) * exp2(float(e - 7)))) * 0.5;
    }
    uint qo = b + 4u + sbk * 8u;
    for (uint i = 0u; i < 8u; i++) {
        uint q = (uint(w[qo + i]) >> sh) & 0xFu;
        float mag = float((0xC8643210u >> (4u * (q & 7u))) & 0xFu);   // {0,1,2,3,4,6,8,12}
        v[i] = d * ((q >= 8u) ? -mag : mag);
    }
#elif defined(F32)
    uint wo = (rb + k0 * 4u) >> 2;
    for (uint i = 0u; i < 8u; i++) v[i] = uintBitsToFloat(w32[wo + i]);
#elif defined(IQ4_NL) || defined(IQ4_XS)
    uint p = k0 & 31u;
    uint nsh = (p >> 4) * 4u;
    uint q0, q1;
    float dl;
#if defined(IQ4_NL)
    uint b = rb + (k0 >> 5) * 18u;
    dl = f16at(b);
    load8_2(b + 2u + (p & 15u), q0, q1);
#else
    uint b = rb + (k0 >> 8) * 136u;
    uint ib = (k0 >> 5) & 7u;
    uint wb = b >> 2;
    uint d_sh = w32[wb];
    uint sl_all = w32[wb + 1u];
    int ls = int((sl_all >> (4u * ib)) & 0xFu) | int(((d_sh >> (16u + 2u * ib)) & 3u) << 4);
    dl = unpackHalf2x16(d_sh).x * float(ls - 32);
    uint qw = (b + 8u + ib * 16u + (p & 15u)) >> 2;
    q0 = w32[qw];
    q1 = w32[qw + 1u];
#endif
    q0 >>= nsh;
    q1 >>= nsh;
    for (uint i = 0u; i < 4u; i++) {
        v[i] = dl * float(int(tbl[1920u + ((q0 >> (8u * i)) & 0xFu)]));
        v[i + 4u] = dl * float(int(tbl[1920u + ((q1 >> (8u * i)) & 0xFu)]));
    }
#elif defined(IQ1_S) || defined(IQ1_M)
    uint ib = (k0 >> 5) & 7u;
    uint l = (k0 >> 3) & 3u;
    float dl, delta;
    uint gidx;
#if defined(IQ1_S)
    uint b = rb + (k0 >> 8) * 50u;
    uint qhb = u16at(b + 34u + 2u * ib);
    dl = f16at(b) * float(2u * ((qhb >> 12) & 7u) + 1u);
    delta = ((qhb & 0x8000u) != 0u) ? -0.125 : 0.125;
    gidx = uint(w[b + 2u + ib * 4u + l]) | (((qhb >> (3u * l)) & 7u) << 8);
#else
    uint b = rb + (k0 >> 8) * 56u;
    uint sc0 = u16at(b + 48u), sc1 = u16at(b + 50u), sc2 = u16at(b + 52u), sc3 = u16at(b + 54u);
    uint dbits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    float d = unpackHalf2x16(dbits).x;
    uint s16 = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
    uint ssh = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
    dl = d * float(2u * ((s16 >> ssh) & 7u) + 1u);
    uint qb = uint(w[b + 32u + ib * 2u + (l >> 1)]);
    uint hi = (l & 1u) == 0u ? ((qb << 8) & 0x700u) : ((qb << 4) & 0x700u);
    gidx = uint(w[b + ib * 4u + l]) | hi;
    uint dbit = (l & 1u) == 0u ? 0x08u : 0x80u;
    delta = ((qb & dbit) != 0u) ? -0.125 : 0.125;
#endif
    uint glo = tbl[4496u + 2u * gidx];
    uint ghi = tbl[4496u + 2u * gidx + 1u];
    for (uint j = 0u; j < 4u; j++) {
        v[j] = dl * (s8(glo, j) + delta);
        v[j + 4u] = dl * (s8(ghi, j) + delta);
    }
#else
    // 256-weight superblock IQ formats: thread-of-32 index t covers weights t*8 .. t*8+7.
    uint t = (k0 & 255u) >> 3;
    uint ib32 = t >> 2;
    uint l = t & 3u;
    uint glo, ghi, sg;
    float dl;
#if defined(IQ3_S)
    uint b = rb + (k0 >> 8) * 110u;
    float d = f16at(b);
    uint sc = uint(w[b + 106u + (ib32 >> 1)]);
    dl = d * float(1u + 2u * (((ib32 & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
    uint qh = uint(w[b + 66u + ib32]);
    uint i1 = uint(w[b + 2u + 2u * t]) | ((qh << (8u - 2u * l)) & 256u);
    uint i2 = uint(w[b + 2u + 2u * t + 1u]) | ((qh << (7u - 2u * l)) & 256u);
    glo = tbl[1280u + i1];
    ghi = tbl[1280u + i2];
    sg = uint(w[b + 74u + t]);
#elif defined(IQ3_XXS)
    uint b = rb + (k0 >> 8) * 98u;
    float d = f16at(b);
    uint so = b + 66u + ib32 * 4u;
    uint aux32 = uint(w[so]) | (uint(w[so + 1u]) << 8) | (uint(w[so + 2u]) << 16) | (uint(w[so + 3u]) << 24);
    dl = d * (0.5 + float(aux32 >> 28)) * 0.5;
    sg = tbl[1792u + ((aux32 >> (7u * l)) & 127u)];
    glo = tbl[1024u + uint(w[b + 2u + 2u * t])];
    ghi = tbl[1024u + uint(w[b + 2u + 2u * t + 1u])];
#elif defined(IQ2_XS)
    uint b = rb + (k0 >> 8) * 74u;
    float d = f16at(b);
    uint sc = uint(w[b + 66u + ib32]);
    dl = d * (0.5 + float((l < 2u) ? (sc & 0xFu) : (sc >> 4))) * 0.25;
    uint qo = b + 2u + 2u * t;
    uint q = uint(w[qo]) | (uint(w[qo + 1u]) << 8);
    uint gidx = q & 511u;
    glo = tbl[2u * gidx];
    ghi = tbl[2u * gidx + 1u];
    sg = tbl[1792u + (q >> 9)];
#elif defined(IQ2_S)
    uint b = rb + (k0 >> 8) * 82u;
    float d = f16at(b);
    uint sc = uint(w[b + 74u + ib32]);
    dl = d * (0.5 + float((l < 2u) ? (sc & 0xFu) : (sc >> 4))) * 0.25;
    uint qhb = uint(w[b + 66u + ib32]);
    uint gidx = uint(w[b + 2u + t]) | ((qhb << (8u - 2u * l)) & 0x300u);
    glo = tbl[2448u + 2u * gidx];
    ghi = tbl[2448u + 2u * gidx + 1u];
    sg = uint(w[b + 34u + t]);
#elif defined(IQ2_XXS)
    uint b = rb + (k0 >> 8) * 66u;
    uint q0 = b + 2u + ib32 * 8u;
    uint a0 = u32at(q0);
    uint a1 = u32at(q0 + 4u);
    dl = f16at(b) * (0.5 + float(a1 >> 28)) * 0.25;
    uint gidx = (a0 >> (8u * l)) & 0xFFu;
    glo = tbl[1936u + 2u * gidx];
    ghi = tbl[1936u + 2u * gidx + 1u];
    sg = tbl[1792u + ((a1 >> (7u * l)) & 127u)];
#else
#error "qmm_tiled: no weight type defined"
#endif
#ifdef DQ8_SIGN_AFTER_SCALE
    for (uint j = 0u; j < 4u; j++) {
        v[j] = dl * float((glo >> (8u * j)) & 0xFFu) * (((sg & (1u << j)) != 0u) ? -1.0 : 1.0);
        v[j + 4u] = dl * float((ghi >> (8u * j)) & 0xFFu) * (((sg & (1u << (j + 4u))) != 0u) ? -1.0 : 1.0);
    }
#else
    // Signs are applied to the grid bytes before the float conversion. Every magnitude of these
    // five grids is in 1..127, so the per-byte negation never carries or produces zero, and
    // dl * float(-g) is exactly the negation of dl * float(g).
    uint mlo = ((sg & 15u) * 0x00204081u) & 0x01010101u;
    uint mhi = (((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u;
    int slo = int((glo ^ (mlo * 255u)) + mlo);
    int shi = int((ghi ^ (mhi * 255u)) + mhi);
    for (int j = 0; j < 4; j++) {
        v[j] = dl * float(bitfieldExtract(slo, 8 * j, 8));
        v[j + 4] = dl * float(bitfieldExtract(shi, 8 * j, 8));
    }
#endif
#endif
}

