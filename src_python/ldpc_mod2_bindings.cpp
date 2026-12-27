// ldpc_mod2_bindings.cpp
//
// Implement the C++ backend of ldpc.mod2 for binary matrices with bit-packed
// rows.
//
// Each call owns its workspace. Thin or sparse matrices are reduced by
// inserting rows, and dense matrices use lookup tables over pivot groups.
// Products add packed rows of the right factor one by one when the left factor
// is sparse, and from tables when it is dense.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string_view>
#include <vector>

#if defined(LDPC_BP_SIMD_AVX2) || defined(LDPC_BP_SIMD_AVX512)
#include <immintrin.h>
#elif defined(LDPC_BP_SIMD_NEON)
#include <arm_neon.h>
#endif

#include "call/array_output.hpp"
#include "call/gil_release.hpp"
#include "ldpc/runtime/backend_registry.hpp"
#include "ldpc/decoders/core/gf2_dense.hpp"
#include "ldpc/decoders/core/detail/packed_byte_codec.hpp"

namespace nb = nanobind;

namespace {
using namespace ldpc;
using namespace ldpc_py;
using Row = uint64_t*;
using Bytes = nb::ndarray<nb::numpy, const uint8_t, nb::ndim<2>, nb::c_contig>;
using Indices = nb::ndarray<nb::numpy, const int, nb::ndim<1>, nb::c_contig>;
using Offsets = nb::ndarray<nb::numpy, nb::ro, nb::ndim<1>, nb::c_contig>;  // int32 or int64
using Output = nb::ndarray<nb::numpy, int>;

// Each entry gives the multiple of the pivot rows to add for one pattern
// of bits. Both the pattern and the update start in the same packed word.
// Dispatch once per group, keeping all ISA-specific loads in these functions.
using Apply = void (*)(Row*, size_t, int, int, unsigned, const uint64_t*, int);

void apply_scalar(Row* rows, size_t count, int word, int shift, unsigned mask,
                  const uint64_t* table, int length) {
    for (size_t i = 0; i < count; ++i) {
        Row dst = rows[i] + word;
        const size_t key = (*dst >> shift) & mask;
        gf2_xor_row(dst, table + key * length, length);
    }
}

#if defined(LDPC_BP_SIMD_AVX2)
__attribute__((target("avx2")))
void apply_avx2(Row* rows, size_t count, int word, int shift, unsigned mask,
                const uint64_t* table, int length) {
    for (size_t i = 0; i < count; ++i) {
        Row dst = rows[i] + word;
        const size_t key = (*dst >> shift) & mask;
        auto src = table + key * length;
        int j = 0;
        for (; j + 4 <= length; j += 4) {
            auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + j));
            auto b = reinterpret_cast<__m256i*>(dst + j);
            _mm256_storeu_si256(b, _mm256_xor_si256(_mm256_loadu_si256(b), a));
        }
        gf2_xor_row(dst + j, src + j, length - j);
    }
}
#endif

#if defined(LDPC_BP_SIMD_AVX512)
__attribute__((target("avx512f")))
void apply_avx512(Row* rows, size_t count, int word, int shift, unsigned mask,
                  const uint64_t* table, int length) {
    const auto tail = static_cast<__mmask8>((1U << (length % 8)) - 1);
    for (size_t i = 0; i < count; ++i) {
        Row dst = rows[i] + word;
        const size_t key = (*dst >> shift) & mask;
        auto src = table + key * length;
        int j = 0;
        for (; j + 8 <= length; j += 8) {
            _mm512_storeu_si512(dst + j, _mm512_xor_si512(_mm512_loadu_si512(dst + j),
                                                          _mm512_loadu_si512(src + j)));
        }
        if (tail) {
            auto a = _mm512_maskz_loadu_epi64(tail, dst + j);
            auto b = _mm512_maskz_loadu_epi64(tail, src + j);
            _mm512_mask_storeu_epi64(dst + j, tail, _mm512_xor_si512(a, b));
        }
    }
}

__attribute__((target("avx512f,avx512bw")))
void expand_avx512(Row row, uint8_t* out, size_t cols) {
    const auto ones = _mm512_set1_epi8(1);
    size_t i = 0;
    for (; i + 64 <= cols; i += 64)
        _mm512_storeu_si512(out + i, _mm512_maskz_mov_epi8(row[i / 64], ones));
    if (i < cols)
        _mm512_mask_storeu_epi8(out + i, (1ULL << (cols - i)) - 1,
                               _mm512_maskz_mov_epi8(row[i / 64], ones));
}
#endif

// Record the bitwise OR of the input bytes (so callers can check for values
// above 1) and the number of set bits.
struct Seen {
    uint8_t bytes;
    size_t ones;
};

// Pack rows of `cols` bytes, all 0 or 1, into words `stride` apart. The bits
// past the last column are zero.
using Pack = Seen (*)(const uint8_t*, size_t, int, uint64_t*, size_t);

Seen pack_scalar(const uint8_t* src, size_t rows, int cols, uint64_t* out, size_t stride) {
    uint8_t seen = 0;
    size_t ones = 0;
    for (size_t i = 0; i < rows; ++i, src += cols, out += stride) {
        for (int j = 0; j < cols; ++j) seen |= src[j];
        for (int j = 0; j < cols; j += 64) {
            uint64_t word = 0;
            for (int k = j; k < std::min(cols, j + 64); k += 8)
                word |= uint64_t(ldpc::detail::pack_binary_byte(src + k, std::min(8, cols - k))) << (k - j);
            out[j / 64] = word;
            ones += std::popcount(word);
        }
    }
    return {seen, ones};
}

#if defined(LDPC_BP_SIMD_AVX2)
__attribute__((target("avx2,popcnt")))
Seen pack_avx2(const uint8_t* src, size_t rows, int cols, uint64_t* out, size_t stride) {
    auto seen = _mm256_setzero_si256();
    size_t ones = 0;
    alignas(32) uint8_t last[64]{};
    for (size_t i = 0; i < rows; ++i, src += cols, out += stride) {
        for (int j = 0; j < cols; j += 64) {
            const uint8_t* at = src + j;
            if (cols - j < 64) at = static_cast<const uint8_t*>(std::memcpy(last, at, cols - j));
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at + 32));
            seen = _mm256_or_si256(seen, _mm256_or_si256(a, b));
            const auto low = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(a, 7)));
            const auto high = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(b, 7)));
            out[j / 64] = low | uint64_t(high) << 32;
            ones += std::popcount(out[j / 64]);
        }
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(last), seen);
    return {std::accumulate(last, last + 32, uint8_t{0}, std::bit_or<uint8_t>{}), ones};
}
#endif

#if defined(LDPC_BP_SIMD_AVX512)
__attribute__((target("avx512f,avx512bw,popcnt")))
Seen pack_avx512(const uint8_t* src, size_t rows, int cols, uint64_t* out, size_t stride) {
    auto seen = _mm512_setzero_si512();
    size_t ones = 0;
    for (size_t i = 0; i < rows; ++i, src += cols, out += stride) {
        for (int j = 0; j < cols; j += 64) {
            const int left = cols - j;
            const auto bytes = left >= 64 ? _mm512_loadu_si512(src + j)
                : _mm512_maskz_loadu_epi8((1ULL << left) - 1, src + j);
            seen = _mm512_or_si512(seen, bytes);
            out[j / 64] = _mm512_test_epi8_mask(bytes, bytes);
            ones += std::popcount(out[j / 64]);
        }
    }
    alignas(64) uint8_t all[64];
    _mm512_store_si512(all, seen);
    return {std::accumulate(all, all + 64, uint8_t{0}, std::bit_or<uint8_t>{}), ones};
}
#endif

#if defined(LDPC_BP_SIMD_NEON)
Seen pack_neon(const uint8_t* src, size_t rows, int cols, uint64_t* out, size_t stride) {
    static constexpr uint8_t kWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const auto weights = vld1q_u8(kWeights);
    auto seen = vdupq_n_u8(0);
    size_t ones = 0;
    uint8_t last[64]{};
    for (size_t i = 0; i < rows; ++i, src += cols, out += stride) {
        for (int j = 0; j < cols; j += 64) {
            const uint8_t* at = src + j;
            if (cols - j < 64) at = static_cast<const uint8_t*>(std::memcpy(last, at, cols - j));
            const auto bytes = vld1q_u8_x4(at);
            seen = vorrq_u8(seen, vorrq_u8(vorrq_u8(bytes.val[0], bytes.val[1]), vorrq_u8(bytes.val[2], bytes.val[3])));
            // Map each byte to its bit and pack them with three pairwise sums.
            auto bits = [&](int k) { return vandq_u8(vtstq_u8(bytes.val[k], bytes.val[k]), weights); };
            const auto sum = vpaddq_u8(vpaddq_u8(bits(0), bits(1)), vpaddq_u8(bits(2), bits(3)));
            out[j / 64] = vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(sum, sum)), 0);
            ones += std::popcount(out[j / 64]);
        }
    }
    return {vmaxvq_u8(seen), ones};
}
#endif

// Pad packed product rows to a multiple of kUnit words so word loops need no
// tail handling.
constexpr size_t kUnit = 8;

// XOR eight rows of `words` words into dst.
LDPC_ALWAYS_INLINE void add_eight(uint64_t* LDPC_RESTRICT dst, const uint64_t* const* rows, size_t words) {
    const uint64_t *a = rows[0], *b = rows[1], *c = rows[2], *d = rows[3];
    const uint64_t *e = rows[4], *f = rows[5], *g = rows[6], *h = rows[7];
    for (size_t w = 0; w < words; w += kUnit)
        for (size_t x = w; x < w + kUnit; ++x)
            dst[x] ^= a[x] ^ b[x] ^ c[x] ^ d[x] ^ e[x] ^ f[x] ^ g[x] ^ h[x];
}

// XOR into dst the packed rows of `right` selected by a sparse left row.
struct NamedRows {
    const uint64_t* rows;
    const uint64_t* zero;
    size_t words;
};
using AddNamed = void (*)(uint64_t*, const NamedRows&, const int*, size_t);

LDPC_ALWAYS_INLINE void add_named(uint64_t* dst, const NamedRows& right, const int* ids, size_t count) {
    for (size_t k = 0; k < count; k += 8) {
        const uint64_t* rows[8];
        for (size_t x = 0; x < 8; ++x) rows[x] = k + x < count ? right.rows + ids[k + x] * right.words : right.zero;
        add_eight(dst, rows, right.words);
    }
}

// The tables cover at most this many words of the output at a time. Eight
// tables of 256 rows then take 256 KiB and stay in the L2 cache.
constexpr size_t kTile = 16;

// Multiply 64 columns of the packed left factor (one word per row) by the 64
// corresponding packed rows of the right factor.
struct ProductBlock {
    const uint64_t* left;  // the word of row i is left[i * left_stride]
    size_t left_stride, rows;
    const uint64_t* right;  // 64 rows of `words` words, then a zero row
    size_t words;
    uint64_t* out;    // `rows` rows of `words` words
    uint64_t* table;  // table_words() words

    // Count row additions to build and apply eight 256-row tables (`wide`) or
    // two passes over eight 16-row tables (`narrow`).
    size_t wide() const { return 8 * (256 + rows); }
    size_t narrow() const { return 16 * (16 + rows); }
    size_t table_words() const { return 8 * (wide() < narrow() ? 256 : 16) * std::min(kTile, words); }
};
using MultiplyBlock = void (*)(const ProductBlock&);

// Add eight table rows to each output row. A table holds the sums of every
// subset of Bits consecutive rows, so a pass covers 8 * Bits columns.
template <int Bits>
LDPC_ALWAYS_INLINE void multiply_tables(const ProductBlock& p) {
    constexpr size_t kEntries = size_t{1} << Bits;
    for (size_t tile = 0; tile < p.words; tile += kTile) {
        const size_t length = std::min(kTile, p.words - tile);
        for (int base = 0; base < 64; base += 8 * Bits) {
            for (int g = 0; g < 8; ++g) {
                uint64_t* table = p.table + g * kEntries * length;
                std::fill_n(table, length, 0);
                for (int b = 0; b < Bits; ++b) {
                    const uint64_t* row = p.right + (base + g * Bits + b) * p.words + tile;
                    for (size_t i = 0; i < (size_t{1} << b); ++i) {
                        const uint64_t* LDPC_RESTRICT src = table + i * length;
                        uint64_t* LDPC_RESTRICT dst = table + ((size_t{1} << b) + i) * length;
                        for (size_t w = 0; w < length; w += kUnit)
                            for (size_t x = w; x < w + kUnit; ++x) dst[x] = src[x] ^ row[x];
                    }
                }
            }
            for (size_t i = 0; i < p.rows; ++i) {
                const uint64_t key = p.left[i * p.left_stride] >> base;
                const uint64_t* rows[8];
                for (int g = 0; g < 8; ++g)
                    rows[g] = p.table + (g * kEntries + ((key >> (g * Bits)) & (kEntries - 1))) * length;
                add_eight(p.out + i * p.words + tile, rows, length);
            }
        }
    }
}

// Add rows directly per set left bit, or use tables if that takes fewer XORs.
LDPC_ALWAYS_INLINE void multiply_block(const ProductBlock& p) {
    size_t ones = 0;
    for (size_t i = 0; i < p.rows; ++i) ones += std::popcount(p.left[i * p.left_stride]);
    if (ones > std::min(p.narrow(), p.wide()))
        return p.wide() < p.narrow() ? multiply_tables<8>(p) : multiply_tables<4>(p);
    const uint64_t* zero = p.right + 64 * p.words;
    for (size_t i = 0; i < p.rows; ++i) {
        for (uint64_t bits = p.left[i * p.left_stride]; bits;) {
            const uint64_t* rows[8];
            for (auto& row : rows) {
                row = bits ? p.right + std::countr_zero(bits) * p.words : zero;
                bits &= bits - 1;
            }
            add_eight(p.out + i * p.words, rows, p.words);
        }
    }
}

void add_named_scalar(uint64_t* dst, const NamedRows& right, const int* ids, size_t count) {
    add_named(dst, right, ids, count);
}
void multiply_block_scalar(const ProductBlock& p) { multiply_block(p); }

#if defined(LDPC_BP_SIMD_AVX2)
__attribute__((target("avx2,popcnt")))
void add_named_avx2(uint64_t* dst, const NamedRows& right, const int* ids, size_t count) {
    add_named(dst, right, ids, count);
}
__attribute__((target("avx2,popcnt")))
void multiply_block_avx2(const ProductBlock& p) { multiply_block(p); }
#endif

#if defined(LDPC_BP_SIMD_AVX512)
__attribute__((target("avx512f,avx512bw,popcnt")))
void add_named_avx512(uint64_t* dst, const NamedRows& right, const int* ids, size_t count) {
    add_named(dst, right, ids, count);
}
__attribute__((target("avx512f,avx512bw,popcnt")))
void multiply_block_avx512(const ProductBlock& p) { multiply_block(p); }
#endif

struct Kernels {
    const char* name = "scalar";
    Apply apply = apply_scalar;
    Pack pack = pack_scalar;
    AddNamed add_named = add_named_scalar;
    MultiplyBlock multiply_block = multiply_block_scalar;
};

// Select the widest kernels allowed by the CPU and the backend cap. On AArch64
// the compiler uses NEON in the plain loops. Only the packing is written for
// NEON.
Kernels choose_kernels() {
    using namespace ldpc::runtime;
    [[maybe_unused]] const auto& cpu = cpu_simd_capabilities();
#if defined(LDPC_BP_SIMD_AVX512)
    if (cpu.popcnt && cpu.avx512f && cpu.avx512bw && process_simd_backend_allows(CpuSimdBackend::Avx512))
        return {"avx512", apply_avx512, pack_avx512, add_named_avx512, multiply_block_avx512};
#endif
#if defined(LDPC_BP_SIMD_AVX2)
    if (cpu.popcnt && cpu.avx2 && process_simd_backend_allows(CpuSimdBackend::Avx2))
        return {"avx2", apply_avx2, pack_avx2, add_named_avx2, multiply_block_avx2};
#endif
#if defined(LDPC_BP_SIMD_NEON)
    if (cpu.neon && process_simd_backend_allows(CpuSimdBackend::Neon)) return {.name = "neon", .pack = pack_neon};
#endif
    return {};
}

// The CPU and backend cap are fixed within a process, so choose once.
const Kernels& kernels() {
    static const Kernels chosen = choose_kernels();
    return chosen;
}

enum class Layout { Packed, Sparse, Tables };

Layout layout(int m, int n, size_t ones) {
    // Small groups need more nonzeros to amortise table construction.
    // Use at least 1/3 density below 512 rows, 1/8 from there on.
    const size_t divisor = m < 512 ? 3 : 8;
    const size_t entries = size_t(m) * n;
    if (m >= 80 && n >= 80 && ones >= (entries + divisor - 1) / divisor) return Layout::Tables;
    // Keep CSR rows unpacked when packing would take more than 1 MiB.
    return entries > 8 * 1024 * 1024 ? Layout::Sparse : Layout::Packed;
}

struct Elimination {
    const int m, n, width, stride, rhs;
    const bool track;
    std::vector<uint64_t> storage;
    std::vector<Row> pivot;
    std::vector<int> independent;

    Elimination(size_t rows, int cols, std::string_view op, Bytes right = {})
        : m(static_cast<int>(rows)), n(cols), width(gf2_words(cols)),
          stride(width + ((op == "echelon" || op == "reduced" || op == "inverse") ? gf2_words(m) :
                          right.is_valid() ? gf2_words(static_cast<int>(right.shape(1))) : 0)),
          rhs(right.is_valid() ? static_cast<int>(right.shape(1)) : 0),
          track(stride != width && !rhs), storage(rows * stride), pivot(n) {
        if (right.is_valid() != (op == "solve")) throw nb::value_error("expected solve with right-hand sides");
        if (right.is_valid()) {
            if (right.shape(0) != rows || !right.shape(1) || right.shape(1) > INT_MAX)
                throw nb::value_error("invalid right-hand side dimensions");
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < rhs; ++j)
                    if (right(i, j)) gf2_set_bit(row(i) + width, j);
        }
    }

    Row row(int i) { return storage.data() + static_cast<size_t>(i) * stride; }

    // A group stays in one word. Scan the remaining rows in their original
    // order. Only rows that already reduce to zero in this group can be
    // passed over, so no later pivot can change an earlier row's eligibility.
    void blocked(std::string_view op) {
        const bool reverse = op == "complement";
        const bool reduce = rhs || op == "systematic" || op == "kernel" || op == "reduced" || op == "inverse";
        const auto apply = stride < 8 ? apply_scalar : kernels().apply;
        std::vector<Row> active(m), done;
        done.reserve(m);
        for (int i = 0; i < m; ++i) {
            active[i] = row(i);
            if (track) gf2_set_bit(row(i) + width, i);
        }
        const int group = m < 256 ? 4 : 5;
        std::vector<uint64_t> table(static_cast<size_t>(stride) << group);
        size_t first = 0;
        for (int edge = reverse ? n : 0; first < active.size() && (reverse ? edge > 0 : edge < n);) {
            const int w = (reverse ? edge - 1 : edge) / 64;
            const int bits = std::min(group, reverse ? edge - 64 * w : std::min(n - edge, 64 - edge % 64));
            const int base = reverse ? edge - bits : edge;
            edge += reverse ? -bits : bits;
            const int shift = base % 64;
            const unsigned mask = (1U << bits) - 1;
            const int start = reverse ? 0 : w;
            const int length = reverse ? w + 1 : stride - w;
            auto add = [&](Row a, Row b) { gf2_xor_row(a + start, b + start, length); };
            unsigned used = 0;
            size_t scan = first;
            const size_t before = done.size();
            while (scan < active.size() && used != mask) {
                Row a = active[scan++];
                unsigned key = (a[w] >> shift) & mask;
                while (key) {
                    int bit = reverse ? 31 - std::countl_zero(key) : std::countr_zero(key);
                    Row& lead = pivot[base + bit];
                    if (!lead) {
                        lead = a;
                        used |= 1U << bit;
                        done.push_back(a);
                        break;
                    }
                    add(a, lead);
                    key = (a[w] >> shift) & mask;
                }
            }
            if (!used) continue;
            // Move just the scanned prefix. Unselected rows have a zero
            // group and the untouched suffix is already in the right place.
            size_t next = scan;
            for (size_t i = scan; i > first;) {
                Row a = active[--i];
                if (((a[w] >> shift) & mask) == 0) active[--next] = a;
            }
            first = next;
            if (!reduce && scan == active.size()) continue;

            // Back-substitute locally. The pivot positions now read as
            // unit vectors, so each doubling fills one half of the table.
            for (int j = 0; j < bits; ++j) {
                Row a = pivot[base + j];
                if (!a) continue;
                for (int k = 0; k < bits; ++k) {
                    Row b = pivot[base + k];
                    if (b && b != a && gf2_get_bit(b, base + j)) add(b, a);
                }
            }
            for (int j = 0; j < bits; ++j) {
                Row a = pivot[base + j];
                if (!a) continue;
                for (size_t i = 0; i < (1U << j); ++i) {
                    auto src = table.data() + i * length;
                    auto dst = src + (size_t{1} << j) * length;
                    for (int k = 0; k < length; ++k) dst[k] = src[k] ^ a[start + k];
                }
            }
            if (reverse) {
                // The key is at the end of this prefix.
                for (size_t i = scan; i < active.size(); ++i) {
                    const size_t key = (active[i][w] >> shift) & mask;
                    gf2_xor_row(active[i], table.data() + key * length, length);
                }
            } else {
                apply(active.data() + scan, active.size() - scan, w, shift, used, table.data(), length);
                if (reduce) apply(done.data(), before, w, shift, used, table.data(), length);
            }
        }
        independent.resize(done.size());
        if (rhs || op == "pivots" || op == "reduced" || op == "echelon") {
            size_t left = first, count = 0;
            for (int i = 0; i < m; ++i) {
                if (left < active.size() && active[left] == row(i)) ++left;
                else independent[count++] = i;
            }
        }
    }

    // Insert rows in input order. A new leading column certifies that the
    // original row is independent of its predecessors. The optional trailing
    // identity undergoes exactly the same operations as the input.
    void insert_rows(std::string_view op) {
        const bool reverse = op == "complement";
        const bool all_rows = rhs || op == "echelon" || op == "reduced";
        for (int i = 0; i < m; ++i) {
            if (!all_rows && independent.size() == pivot.size()) break;
            Row a = row(i);
            if (track) gf2_set_bit(a + width, i);
            for (int step = 0; step < width;) {
                const int w = reverse ? width - 1 - step : step;
                if (!a[w]) {
                    ++step;
                    continue;
                }
                const int bit = reverse ? 63 - std::countl_zero(a[w]) : std::countr_zero(a[w]);
                Row& lead = pivot[64 * w + bit];
                if (!lead) {
                    lead = a;
                    independent.push_back(i);
                    break;
                }
                const int start = reverse ? 0 : w;
                gf2_xor_row(a + start, lead + start, reverse ? w + 1 : stride - w);
            }
        }
    }

    // Visit the set bits to the right of a pivot. During back substitution
    // a reduced row can change free bits, but no other pivot bit.
    template <class F>
    void visit(int c, F emit) const {
        for (int w = c / 64; w < width; ++w) {
            auto bits = pivot[c][w];
            if (w == c / 64) bits &= bits - 1;
            for (; bits; bits &= bits - 1) emit(64 * w + std::countr_zero(bits));
        }
    }

#if defined(LDPC_BP_SIMD_AVX512)
    // Turn groups of 16 pivot rows into masks of column indices. Each
    // free column consumes its masks in order, writing a contiguous CSR
    // row. The scratch holds at most 32 columns, even for a wide matrix.
    __attribute__((target("avx512f")))
    nb::tuple dense_kernel() const {
        size_t count = n - independent.size();
        for (int j = 0; j < n; ++j) {
            if (!pivot[j]) continue;
            for (int w = j / 64; w < width; ++w) count += std::popcount(pivot[j][w]);
            --count;  // the pivot itself
        }
        if (count > INT_MAX) throw nb::value_error("too many kernel entries");
        auto indices = alloc_output<int>(count);
        std::vector<int> offsets{0};
        offsets.reserve(n - independent.size() + 1);
        const size_t blocks = (size_t(n) + 15) / 16;
        std::vector<uint16_t> masks(32 * blocks);
        static constexpr auto positions = [] {
            std::array<int, 16> columns{};
            std::iota(columns.begin(), columns.end(), 0);
            return columns;
        }();
        const auto relative = _mm512_loadu_si512(positions.data());
        size_t next = 0;
        for (size_t col = 0; col < size_t(n); col += 32) {
            const size_t stop = std::min(col + 32, size_t(n));
            bool needed = false;
            for (size_t c = col; c < stop; ++c) needed |= !pivot[c];
            if (!needed) continue;
            for (size_t first = 0; first < stop; first += 16) {
                alignas(64) uint32_t words[16]{};
                for (size_t r = first; r < std::min(stop, first + 16); ++r) {
                    if (pivot[r]) words[r - first] = static_cast<uint32_t>(pivot[r][col / 64] >> (col % 64));
                }
                const auto rows = _mm512_load_si512(words);
                for (size_t bit = 0; bit < stop - col; ++bit)
                    masks[bit * blocks + first / 16] =
                        _mm512_test_epi32_mask(rows, _mm512_set1_epi32(static_cast<int>(1U << bit)));
            }
            for (size_t c = col; c < stop; ++c) {
                if (pivot[c]) continue;
                // Only pivots to the left can occur. The final index is
                // the unit entry of this free variable.
                auto src = masks.data() + (c - col) * blocks;
                for (size_t b = 0; b <= c / 16; ++b) {
                    if (!src[b]) continue;
                    const auto base = _mm512_set1_epi32(static_cast<int>(b * positions.size()));
                    const auto ids = _mm512_add_epi32(base, relative);
                    _mm512_mask_compressstoreu_epi32(indices.get() + next, src[b], ids);
                    next += std::popcount(src[b]);
                }
                indices[next++] = static_cast<int>(c);
                offsets.push_back(static_cast<int>(next));
            }
        }
        return nb::make_tuple(copy_output<int, Output>(offsets),
                              adopt_output<int, Output>(std::move(indices), {count}));
    }
#endif

    // Each free variable identifies a kernel vector. Count and then scatter
    // its pivot entries in column order, avoiding a square dense identity.
    nb::tuple kernel(bool systematic) const {
        std::vector<int> slot(n);
        int k = 0;
        for (int j = 0; j < n; ++j) {
            if (!pivot[j]) slot[j] = k++;
        }
        std::vector<int> offsets(static_cast<size_t>(k) + 1);
        for (int j = 0; j < n; ++j) {
            if (pivot[j]) visit(j, [&](int f) { ++offsets[slot[f] + 1]; });
        }
        for (int r = 0; r < k; ++r) {
            if (offsets[r + 1] >= INT_MAX - offsets[r]) throw nb::value_error("too many kernel entries");
            offsets[r + 1] += offsets[r] + 1;
        }
        auto cursor = offsets;
        const size_t count = offsets.back();
        auto indices = alloc_output<int>(count);
        for (int j = 0; j < n; ++j) {
            auto append = [&](int f) { indices[cursor[slot[f]]++] = j; };
            if (pivot[j]) visit(j, append);
            else append(j);
        }
        if (systematic) {
            std::vector<int> free(k);
            for (int j = 0; j < n; ++j)
                if (!pivot[j]) free[slot[j]] = j;
            return nb::make_tuple(copy_output<int, Output>(offsets),
                                  adopt_output<int, Output>(std::move(indices), {count}),
                                  copy_output<int, Output>(free));
        }
        return nb::make_tuple(copy_output<int, Output>(offsets),
                              adopt_output<int, Output>(std::move(indices), {count}));
    }

    // Expand the requested columns of the packed form or transform to one byte
    // per bit.
    static nb::object expand(const std::vector<Row>& order, int start, size_t cols) {
        auto data = alloc_output<uint8_t>(order.size() * cols);
#if defined(LDPC_BP_SIMD_AVX512)
        const bool wide = kernels().apply == apply_avx512;
#endif
        for (size_t i = 0; i < order.size(); ++i) {
            uint8_t* out = data.get() + i * cols;
#if defined(LDPC_BP_SIMD_AVX512)
            if (cols && wide) {
                expand_avx512(order[i] + start, out, cols);
                continue;
            }
#endif
            for (size_t j = 0; j < cols; j += 8) {
                const auto byte = static_cast<uint8_t>(order[i][start + j / 64] >> (j % 64));
                std::copy_n(ldpc::detail::packed_byte_expansion[byte].begin(), std::min<size_t>(8, cols - j), out + j);
            }
        }
        return nb::cast(adopt_output<uint8_t, nb::ndarray<nb::numpy, uint8_t>>(std::move(data), {order.size(), cols}));
    }

    // A zero row of the form rules out each right-hand side whose
    // corresponding bit survives. Choosing zero for every free variable
    // leaves a pivot variable equal to its transformed right-hand side.
    nb::object solutions() {
        std::vector<uint64_t> valid(gf2_words(rhs), ~uint64_t{0});
        size_t index = 0;
        for (int i = 0; i < m; ++i) {
            if (index < independent.size() && independent[index] == i) {
                ++index;
            } else {
                for (size_t w = 0; w < valid.size(); ++w) valid[w] &= ~row(i)[width + w];
            }
        }
        std::vector<uint64_t> zeros(valid.size());
        for (Row& a : pivot) {
            if (!a) {
                a = zeros.data();
            } else {
                a += width;
                for (size_t w = 0; w < valid.size(); ++w) a[w] &= valid[w];
            }
        }
        return nb::make_tuple(expand(pivot, 0, rhs), expand({valid.data()}, 0, rhs));
    }

    nb::object form() {
        std::vector<Row> order;
        std::vector<int> pivots;
        order.reserve(m);
        for (int j = 0; j < n; ++j) {
            if (pivot[j]) {
                order.push_back(pivot[j]);
                pivots.push_back(j);
            }
        }
        size_t next = 0;
        for (int i = 0; i < m; ++i) {
            if (next < independent.size() && i == independent[next]) ++next;
            else order.push_back(row(i));
        }
        return nb::make_tuple(expand(order, 0, n), expand(order, width, m), pivots);
    }

    nb::object run(std::string_view op, size_t ones) {
        const bool dense = layout(m, n, ones) == Layout::Tables;
        if (dense) {
            GilRelease release;
            blocked(op);
        } else {
            insert_rows(op);
        }
        if (op == "complement") {
            // e_j extends the span of the rows and the earlier unit vectors
            // iff column j depends on columns to its right.
            std::vector<int> free;
            free.reserve(pivot.size() - independent.size());
            for (int j = 0; j < n; ++j) {
                if (!pivot[j]) free.push_back(j);
            }
            return nb::cast(copy_output<int, Output>(free));
        }
        if (op == "rank") return nb::int_(independent.size());
        if (op == "pivots") return nb::cast(copy_output<int, Output>(independent));
        if (op == "echelon") return form();
        // For a left inverse the reduced matrix is known to be [I; 0].
        // Once all columns have pivots, only the transform needs updating.
        const bool inverse = op == "inverse";
        if (inverse && independent.size() != pivot.size())
            throw nb::value_error("matrix must have full column rank");
        if (!dense) {
            // Only pivot columns can trigger an addition. Mask off all
            // free columns before enumerating bits on wide checks.
            std::vector<uint64_t> occupied(width);
            for (int c = n; c-- > 0;) {
                Row a = pivot[c];
                if (!a) continue;
                for (int w = c / 64; w < width; ++w) {
                    auto bits = a[w] & occupied[w];
                    for (; bits; bits &= bits - 1) {
                        const int start = inverse ? width : w;
                        Row b = pivot[64 * w + std::countr_zero(bits)];
                        gf2_xor_row(a + start, b + start, stride - start);
                    }
                }
                gf2_set_bit(occupied.data(), c);
            }
        }
        if (rhs) return solutions();
#if defined(LDPC_BP_SIMD_AVX512)
        if (dense && op == "kernel" && kernels().apply == apply_avx512) return dense_kernel();
#endif
        if (op == "kernel" || op == "systematic") return kernel(op == "systematic");
        if (inverse) return expand(pivot, width, m);
        if (op == "reduced") return form();
        throw nb::value_error("unknown elimination operation");
    }
};

nb::object dense(Bytes input, std::string_view op, Bytes right) {
    if (input.shape(0) > INT_MAX || input.shape(1) > INT_MAX)
        throw nb::value_error("invalid matrix dimensions");
    Elimination work(input.shape(0), static_cast<int>(input.shape(1)), op, right);
    if (!work.n) return work.run(op, 0);
    const Seen seen = kernels().pack(input.data(), work.m, work.n, work.storage.data(), work.stride);
    return work.run(op, seen.ones);
}

// Rank and input-row selection never need the transformed checks. Keep a
// leading row in CSR until it has to change. On wide detector matrices
// most rows can thus be inserted without touching their long zero tails.
nb::object sparse_pivots(const int* ptr, const int* columns, int m, int n, bool indices) {
    std::vector<int> owner(n, -1), selected;
    std::vector<std::vector<uint64_t>> reduced(m);
    const int width = gf2_words(n);
    std::vector<uint64_t> scratch;
    if (indices) selected.reserve(std::min(m, n));
    int rank = 0;
    for (int i = 0; i < m && rank < n; ++i) {
        if (ptr[i] == ptr[i + 1]) continue;
        int c = columns[ptr[i]];
        if (owner[c] != -1) {
            scratch.assign(width, 0);
            auto add_check = [&](int r) {
                for (int k = ptr[r]; k < ptr[r + 1]; ++k) gf2_toggle_bit(scratch.data(), columns[k]);
            };
            add_check(i);
            for (int w = c / 64; w < width;) {
                if (!scratch[w]) {
                    ++w;
                    continue;
                }
                c = 64 * w + std::countr_zero(scratch[w]);
                const int r = owner[c];
                if (r < 0) {
                    reduced[i].swap(scratch);
                    break;
                }
                if (reduced[r].empty()) add_check(r);
                else gf2_xor_row(scratch.data() + w, reduced[r].data() + w, width - w);
            }
            if (reduced[i].empty()) continue;
        }
        owner[c] = i;
        ++rank;
        if (indices) selected.push_back(i);
    }
    if (indices) return nb::cast(copy_output<int, Output>(selected));
    return nb::int_(rank);
}

nb::object csr(Indices ptr, Indices cols, int n, std::string_view op, Bytes right) {
    if (n < 0 || !ptr.size() || ptr.size() - 1 > INT_MAX || cols.size() > INT_MAX ||
        ptr(0) != 0 || ptr(ptr.size() - 1) != static_cast<int>(cols.size()))
        throw nb::value_error("invalid CSR dimensions");
    const int rows = static_cast<int>(ptr.size() - 1);
    if ((op == "rank" || op == "pivots") && !right.is_valid() &&
        layout(rows, n, cols.size()) == Layout::Sparse) {
        const int* offsets = ptr.data();
        const int* ids = cols.data();
        bool canonical = true;
        for (int i = 0; i < rows; ++i) {
            if (offsets[i + 1] < offsets[i] || offsets[i + 1] > static_cast<int>(cols.size()))
                throw nb::value_error("invalid row offset");
            int prev = -1;
            for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
                canonical &= ids[k] > prev && ids[k] < n;
                prev = ids[k];
            }
        }
        if (canonical) return sparse_pivots(offsets, ids, rows, n, op == "pivots");
    }
    Elimination work(rows, n, op, right);
    for (int i = 0; i < work.m; ++i) {
        if (ptr(i + 1) < ptr(i) || ptr(i + 1) > static_cast<int>(cols.size()))
            throw nb::value_error("invalid row offset");
        for (int k = ptr(i); k < ptr(i + 1); ++k) {
            if (cols(k) < 0 || cols(k) >= n) throw nb::value_error("invalid column index");
            gf2_toggle_bit(work.row(i), cols(k));
        }
    }
    return work.run(op, cols.size());
}

// Hold one matrix factor as either a dense byte array or CSR row arrays.
struct Factor {
    size_t rows = 0, entries = 0;
    int cols = 0;
    const uint8_t* bytes = nullptr;
    std::vector<size_t> ptr;
    const int* ids = nullptr;

    Factor(const Bytes& dense, const Offsets& offsets, const Indices& indices, int width) : cols(width) {
        if (dense.is_valid()) {
            rows = dense.shape(0);
            entries = rows * cols;
            bytes = dense.data();
            if (dense.shape(1) != static_cast<size_t>(cols)) throw nb::value_error("invalid product dimensions");
        } else {
            if (!offsets.is_valid() || !offsets.size() || !indices.is_valid())
                throw nb::value_error("invalid CSR dimensions");
            rows = offsets.size() - 1;
            entries = indices.size();
            ids = indices.data();
            auto copy = [&](const auto* data) { ptr.assign(data, data + offsets.size()); };
            if (offsets.dtype() == nb::dtype<int>()) copy(static_cast<const int*>(offsets.data()));
            else if (offsets.dtype() == nb::dtype<int64_t>()) copy(static_cast<const int64_t*>(offsets.data()));
            else throw nb::type_error("CSR offsets must be int32 or int64");
            if (ptr[0] || ptr[rows] != entries) throw nb::value_error("invalid CSR dimensions");
            for (size_t i = 0; i < rows; ++i)
                if (ptr[i] > ptr[i + 1]) throw nb::value_error("invalid row offset");
            bool valid = true;
            for (size_t k = 0; k < entries; ++k) valid &= ids[k] >= 0 && ids[k] < cols;
            if (!valid) throw nb::value_error("invalid column index");
        }
        if (cols < 0 || rows > INT_MAX) throw nb::value_error("invalid product dimensions");
    }

    // Pack `count` rows from `first` and return the 1-count. Duplicate CSR
    // indices cancel in `out` and still add to the count.
    size_t pack(Pack pack_bytes, size_t first, size_t count, uint64_t* out, size_t stride) const {
        if (stride) std::fill_n(out, count * stride, 0);
        if (bytes) {
            const Seen seen = pack_bytes(bytes + first * cols, count, cols, out, stride);
            if (seen.bytes > 1) throw nb::value_error("matrix entries must be 0 or 1");
            return seen.ones;
        }
        for (size_t i = 0; i < count; ++i)
            for (size_t k = ptr[first + i]; k < ptr[first + i + 1]; ++k) gf2_toggle_bit(out + i * stride, ids[k]);
        return ptr[first + count] - ptr[first];
    }
};

// Write into fresh storage, even when multiplying a matrix by itself. If both
// factors stay sparse, or if the right factor is sparse and toggling its CSR
// entries costs no more than packing it, toggle those entries for each 1 on
// the left. Otherwise, an unpacked sparse left factor XORs the packed right
// rows at its column indices, and a packed left factor multiplies 64 columns
// at a time while packing only the 64 matching right rows. A sparse left
// factor is packed when its bits take no more memory than its indices.
nb::object product(Bytes a, Offsets a_ptr, Indices a_ids, int a_cols,
                   Bytes b, Offsets b_ptr, Indices b_ids, int b_cols) {
    const Factor left(a, a_ptr, a_ids, a_cols), right(b, b_ptr, b_ids, b_cols);
    if (static_cast<size_t>(left.cols) != right.rows) throw nb::value_error("invalid product dimensions");
    const Kernels& use = kernels();
    auto padded = [](int cols) { return (static_cast<size_t>(gf2_words(cols)) + kUnit - 1) / kUnit * kUnit; };
    const size_t words = padded(right.cols), left_words = gf2_words(left.cols);
    std::vector<uint64_t> result(left.rows * words), bits;
    const bool packed = left.bytes || left.rows * left_words <= left.entries / 2;
    size_t ones = left.entries;
    if (packed) {
        bits.resize(left.rows * left_words);
        ones = left.pack(use.pack, 0, left.rows, bits.data(), left_words);
    }
    // Compare expected CSR toggles (from right's average row weight) with the
    // words needed to pack right.
    const bool toggle = !right.bytes &&
        (!packed || double(ones) * right.entries <= double(right.rows) * right.rows * words);
    if (toggle) {
        for (size_t i = 0; i < left.rows; ++i) {
            uint64_t* out = result.data() + i * words;
            auto add = [&](size_t j) {
                for (size_t k = right.ptr[j]; k < right.ptr[j + 1]; ++k) gf2_toggle_bit(out, right.ids[k]);
            };
            if (packed) {
                for (size_t w = 0; w < left_words; ++w)
                    for (uint64_t word = bits[i * left_words + w]; word; word &= word - 1)
                        add(64 * w + std::countr_zero(word));
            } else {
                for (size_t k = left.ptr[i]; k < left.ptr[i + 1]; ++k) add(left.ids[k]);
            }
        }
    } else if (!packed) {
        std::vector<uint64_t> rows((right.rows + 1) * words);
        right.pack(use.pack, 0, right.rows, rows.data(), words);
        const NamedRows named{rows.data(), rows.data() + right.rows * words, words};
        for (size_t i = 0; i < left.rows; ++i)
            use.add_named(result.data() + i * words, named, left.ids + left.ptr[i], left.ptr[i + 1] - left.ptr[i]);
    } else {
        std::vector<uint64_t> rows(65 * words);
        ProductBlock block{bits.data(), left_words, left.rows, rows.data(), words, result.data(), nullptr};
        const std::unique_ptr<uint64_t[]> table(new uint64_t[block.table_words()]);
        block.table = table.get();
        for (size_t w = 0; w < left_words; ++w) {
            const size_t count = std::min<size_t>(64, right.rows - 64 * w);
            right.pack(use.pack, 64 * w, count, rows.data(), words);
            if (count < 64) std::fill(rows.begin() + count * words, rows.end(), 0);
            block.left = bits.data() + w;
            use.multiply_block(block);
        }
    }
    std::vector<Row> order(left.rows);
    for (size_t i = 0; i < left.rows; ++i) order[i] = result.data() + i * words;
    return Elimination::expand(order, 0, right.cols);
}
}  // namespace

NB_MODULE(_mod2, m) {
    using namespace nb::literals;
    m.def("kernels", [] { return kernels().name; }, "Name the vector kernels in use.");
    m.def("product", &product, "Multiply two matrices over GF(2), each given by its bytes or by its CSR arrays and width.",
          "a"_a.none(), "a_ptr"_a.none(), "a_ids"_a.none(), "a_cols"_a,
          "b"_a.none(), "b_ptr"_a.none(), "b_ids"_a.none(), "b_cols"_a);
    m.def("dense", &dense, "input"_a, "operation"_a, nb::arg("rhs").none(), "Eliminate binary rows from a byte matrix.");
    m.def("all_ones", [](nb::ndarray<nb::numpy, const uint8_t, nb::c_contig, nb::ndim<1>> data) {
        const auto bytes = data.data();
        const size_t count = data.size();
        uint64_t different = 0;
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            uint64_t chunk;
            std::memcpy(&chunk, bytes + i, 8);
            different |= chunk ^ UINT64_C(0x0101010101010101);
        }
        for (; i < count; ++i) different |= bytes[i] ^ 1U;
        return different == 0;
    }, "Return True if every byte in a CSR data array is 1.");
    m.def("csr", &csr, "Eliminate binary rows given their offsets and column indices.",
          "ptr"_a, "cols"_a, "n"_a, "operation"_a, nb::arg("rhs").none());
}
