// bsimd_export_lanes_i8_avx512.inc
//
// Writes the int8 posteriors of all 64 lanes to their shots, sixteen bits a step, with AVX-512. A fragment of
// bp_simd_kernels.inc, included inside a function.
//
// Four unpack stages (bytes, words, dwords, qwords) transpose the 16 x 16 byte block inside every 128-bit lane. Lane q
// of tile row j then holds the sixteen posteriors of shot lane 16q + j in bit order, and each is copied as sixteen
// bytes.

    alignas(64) std::int8_t tile[16 * 64];
    for (; ::ldpc::bp_simd::full_row_block(b, bit_count, 16); b += 16) {
        __m512i r[16];
        __m512i s[16];
        for (int k = 0; k < 16; ++k) {
            r[k] = _mm512_loadu_si512(dl + static_cast<size_t>(b + k) * 64);
        }
        for (int p = 0; p < 8; ++p) {
            s[2 * p] = _mm512_unpacklo_epi8(r[2 * p], r[2 * p + 1]);
            s[2 * p + 1] = _mm512_unpackhi_epi8(r[2 * p], r[2 * p + 1]);
        }
        for (int q = 0; q < 4; ++q) {
            for (int h = 0; h < 2; ++h) {
                const __m512i x = s[4 * q + h];
                const __m512i y = s[4 * q + 2 + h];
                r[4 * q + 2 * h] = _mm512_unpacklo_epi16(x, y);
                r[4 * q + 2 * h + 1] = _mm512_unpackhi_epi16(x, y);
            }
        }
        for (int t = 0; t < 2; ++t) {
            for (int m = 0; m < 4; ++m) {
                const __m512i x = r[8 * t + m];
                const __m512i y = r[8 * t + 4 + m];
                // m = 2h + g, written to 8t + 4h + 2g (+1 for the high half).
                const int at = 8 * t + 4 * (m >> 1) + 2 * (m & 1);
                s[at] = _mm512_unpacklo_epi32(x, y);
                s[at + 1] = _mm512_unpackhi_epi32(x, y);
            }
        }
        for (int m = 0; m < 8; ++m) {
            // m = 4h + 2g + f holds lanes 8h + 4g + 2f and the next one.
            const int j = 2 * m;
            _mm512_store_si512(tile + 64 * j,
                               _mm512_unpacklo_epi64(s[m], s[8 + m]));
            _mm512_store_si512(tile + 64 * (j + 1),
                               _mm512_unpackhi_epi64(s[m], s[8 + m]));
        }
        for (int i = 0; i < count; ++i) {
            const int l = lane[i];
            std::memcpy(row[i] + b, tile + 64 * (l & 15) + 16 * (l >> 4), 16);
        }
    }
