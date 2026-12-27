// vertical_wave_i16_kernel.inc
//
// One round of the int16 vertical wave with sixteen columns, for AVX2 and
// AVX-512. A fragment included by vertical_wave_i16_avx2.cpp and
// vertical_wave_i16_avx512.cpp after vertical_wave_i16_ops.hpp and the
// definition of LDPC_VERTICAL_I16_ROUND, the name of the round. The rescan of
// a row is the scalar helper of vertical_wave_i16_internal.hpp.

namespace ldpc {
namespace bp_simd {

namespace {

constexpr std::size_t kWidth = static_cast<std::size_t>(kVerticalWaveWidthI16);

// A row's strict total order, vectorised in DWORD lanes: smaller magnitude
// first and, on an exact magnitude tie, the later edge first. Both operands are
// in the local + 1 domain, and the shift is monotone, so the order is the one
// bp::row_cache_key_less imposes on global edge ids.
inline LaneMask key_less_i32(RecordVector left_abs,
                              RecordVector left_local,
                              RecordVector right_abs,
                              RecordVector right_local) {
    const LaneMask lower = record_less(left_abs, right_abs);
    const LaneMask tie = record_equal(left_abs, right_abs);
    const LaneMask later = record_greater(left_local, right_local);
    return mask_or(lower, mask_and(tie, later));
}

}  // namespace

void LDPC_VERTICAL_I16_ROUND(const VerticalWaveGraphI16& graph,
                                   const VerticalWaveLayout& layout,
                                   VerticalWaveStateI16::Impl& state,
                                   std::int32_t* posterior) {
    const __m256i zero_w = _mm256_setzero_si256();
    // `max_epi16(v, -mag_max)`: fp_symmetric, the repair that keeps -32768 out
    // of the store and therefore makes vpabsw safe.
    const __m256i magnitude_floor = _mm256_set1_epi16(
        static_cast<short>(-ensemble_simd::kFixedPointMagnitudeMax));
    const __m256i offset_w = _mm256_set1_epi16(graph.min_sum_offset);
    const __m256i normalization_w =
        _mm256_set1_epi16(graph.normalization_q15);
    const __m256i clamp_high_w = _mm256_set1_epi16(graph.min_sum_clamp);
    const __m256i clamp_low_w = _mm256_set1_epi16(
        static_cast<short>(-graph.min_sum_clamp));

    const RecordVector big_i = record_set(kVerticalWaveI16MagnitudeMax);
    const RecordVector degree_one_i =
        record_set(graph.degree_one_magnitude);
    // The pair dword an inactive lane must read: both magnitudes at the
    // empty-slot sentinel.
    const RecordVector big_pair_i = record_set(
        pack_record_i16_pair(kVerticalWaveI16MagnitudeMax,
                             kVerticalWaveI16MagnitudeMax));
    const RecordVector magnitude_mask =
        record_set(static_cast<int>(kRecordI16MagnitudeMask));
    const RecordVector local_mask =
        record_set(static_cast<int>(kRecordLocalMask));
    const RecordVector known_mask =
        record_set(static_cast<int>(kRecordKnownMask));
    const RecordVector parity_bit =
        record_set(static_cast<int>(kRecordParityBit));
    const RecordVector zero_i = record_zero();
    const RecordVector one_i = record_set(1);
    const RecordVector two_i = record_set(2);
    const RecordVector three_i = record_set(3);

    // The int spelling of the identity transform: each control is a quantised
    // step (or the Q0.15 scale), and "zero disables" is the format's own rule.
    const bool has_offset = graph.min_sum_offset > 0;
    const bool has_normalization = graph.normalization_q15 != 0;
    const bool has_clamp = graph.min_sum_clamp > 0;

    std::int32_t* const record = state.record.data();
    const std::int32_t* const channel_staged = state.channel_staged.data();
    std::int16_t* const b2c = state.b2c.data();
    std::int16_t* const parked = state.parked.data();
    std::int16_t* const message = state.message.data();
    std::int32_t* const stash_pair = state.stash_pair.data();
    std::int32_t* const stash_min3 = state.stash_min3.data();
    std::int32_t* const stash_meta = state.stash_meta.data();
    std::int32_t* const lane_pad = state.lane_pad.data();
    std::int16_t* const row_messages = state.row_messages.data();

    const int* const tile_col = layout.tile_col.data();
    const std::uint32_t* const tile_active = layout.tile_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();
    // The layout publishes rows. A record is three interleaved dwords, so its
    // gather index is row * 3, computed here from the row.
    const int* const slot_row = layout.slot_row.data();
    const int* const slot_local = layout.slot_local_plus_one.data();
    const std::uint32_t* const slot_active = layout.slot_active.data();
    const std::uint32_t* const slot_degree_one = layout.slot_degree_one.data();
    const int* const edge_pos = layout.edge_pos.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<std::size_t>(tile)];
        const int last_slot =
            tile_slot_begin[static_cast<std::size_t>(tile) + 1U];
        const LaneMask columns_present = static_cast<LaneMask>(
            tile_active[static_cast<std::size_t>(tile)]);
        const RecordVector columns = record_load_unaligned(
            tile_col + static_cast<std::size_t>(tile) * kWidth);

        // The forward scan's running posterior starts at the column's own
        // quantised channel prior, exactly as `Scalar running = channel[c]`
        // does. The prior is staged as dwords because there is no 16-bit
        // gather; vpmovdw brings it into the word domain exactly.
        const RecordVector running_dword = record_gather(
            zero_i, columns_present, columns, channel_staged);
        __m256i running = record_narrow(running_dword);

        // ---- Forward: emit each check message, park the partial, accumulate.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::size_t inside =
                static_cast<std::size_t>(slot - first_slot) * kWidth;
            const LaneMask active = static_cast<LaneMask>(
                slot_active[static_cast<std::size_t>(slot)]);
            const RecordVector rows_v = record_load_unaligned(
                slot_row + static_cast<std::size_t>(slot) * kWidth);
            // row * 3. A padding lane carries row 0 and indexes 0, exactly as
            // the layout's own record index does, and is masked out regardless.
            const RecordVector record_index =
                record_add(rows_v, record_shift_left(rows_v, 1));
            const RecordVector target_local = record_load_unaligned(
                slot_local + static_cast<std::size_t>(slot) * kWidth);

            // The twelve-byte record: three gathers, and min3 is fetched only
            // to be handed to the backward scan below.
            const RecordVector pair = record_gather(
                big_pair_i, active, record_index,
                record + kRecordI16PairWord);
            const RecordVector min3 = record_gather(
                big_i, active, record_index, record + kRecordI16Min3Word);
            const RecordVector meta = record_gather(
                zero_i, active, record_index, record + kRecordI16MetaWord);
            // The unpack, twice: an AND for the low field, and for the high
            // field a logical shift, which zeroes bits 16..31 by itself; no
            // second mask, and no sign to worry about, because a magnitude is
            // never negative.
            const RecordVector min1 = record_and(pair, magnitude_mask);
            const RecordVector min2 = record_shift_right(pair, kRecordI16Min2Shift);

            // Stashed for the backward scan as gathered: within a tile every
            // lane's rows are distinct and no other tile of this wave touches
            // them, so the records cannot go stale before this tile's backward
            // scan reads them back.
            record_store(stash_pair + inside, pair);
            record_store(stash_min3 + inside, min3);
            record_store(stash_meta + inside, meta);

            const __m256i incoming = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(
                    b2c + static_cast<std::size_t>(slot) * kWidth));

            // message_from_summary, per lane, in the DWORD domain because that
            // is where the record's magnitudes already are.
            const RecordVector min1_local = record_and(meta, local_mask);
            const LaneMask is_argmin =
                record_equal(target_local, min1_local);
            RecordVector magnitude_dword =
                record_blend(is_argmin, min1, min2);
            const LaneMask degree_one_lanes = static_cast<LaneMask>(
                slot_degree_one[static_cast<std::size_t>(slot)]);
            // The canonical finite degree-one BP bound, expressed in this
            // run's Q format. `min2` still carries the storage-ceiling
            // sentinel, so this blend is semantically required.
            magnitude_dword = record_blend(
                mask_and(is_argmin, degree_one_lanes), magnitude_dword,
                degree_one_i);
            // vpmovdw. Exact: every magnitude is in [0, mag_max].
            __m256i magnitude = record_narrow(magnitude_dword);

            if (has_offset) {
                // message_offset_and_normalization(): saturating subtract,
                // floored at zero.
                magnitude = _mm256_max_epi16(
                    _mm256_subs_epi16(magnitude, offset_w), zero_w);
            }
            if (has_normalization) {
                magnitude = _mm256_mulhrs_epi16(magnitude, normalization_w);
            }

            const LaneMask row_parity =
                record_test(meta, parity_bit);
            const LaneMask incoming_sign =
                word_compare(incoming, zero_w, _MM_CMPINT_LE);
            const LaneMask negative =
                mask_xor(row_parity, incoming_sign);
            // `magnitude` is in [0, mag_max], so its negation is exact and the
            // saturating subtract is a formality.
            __m256i emitted = word_mask_sub(
                magnitude, negative, zero_w, magnitude);
            if (has_clamp) {
                emitted = _mm256_min_epi16(emitted, clamp_high_w);
                emitted = _mm256_max_epi16(emitted, clamp_low_w);
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(message + inside),
                               emitted);

            // Guard 1 is inert for integers (vertical_wave_i16.hpp): the parked
            // value is the running posterior itself.
            _mm256_store_si256(reinterpret_cast<__m256i*>(parked + inside),
                               running);
            running = word_blend(
                active, running,
                _mm256_max_epi16(_mm256_adds_epi16(running, emitted),
                                 magnitude_floor));
        }

        // Publish the full posterior, once per column. vpmovsxwd back into the
        // staged dword block the convergence check and the export both read.
        record_scatter(posterior, columns_present, columns,
                                     record_widen(running));

        // ---- Backward: suffix, publish, one record update.
        __m256i suffix = zero_w;
        for (int slot = last_slot - 1; slot >= first_slot; --slot) {
            const std::size_t inside =
                static_cast<std::size_t>(slot - first_slot) * kWidth;
            const LaneMask active = static_cast<LaneMask>(
                slot_active[static_cast<std::size_t>(slot)]);
            std::int16_t* const b2c_slot =
                b2c + static_cast<std::size_t>(slot) * kWidth;

            const __m256i guard_value = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(parked + inside));
            // Guard 2 is inert at this precision; the stored value is the sum.
            const __m256i stored = _mm256_max_epi16(
                _mm256_adds_epi16(guard_value, suffix), magnitude_floor);
            const __m256i old_value = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(b2c_slot));

            word_store(b2c_slot, active, stored);

            // Integer equality is bit equality, so the f32 sibling's three
            // cases collapse to two: a lane either changed or it did not.
            const LaneMask changed = mask_and(
                active,
                word_compare(stored, old_value, _MM_CMPINT_NE));

            // ---- bp::update_row_summary_min3, branchlessly, over the record.
            const RecordVector stashed_pair = record_load(stash_pair + inside);
            const RecordVector slot0_abs =
                record_and(stashed_pair, magnitude_mask);
            const RecordVector slot1_abs =
                record_shift_right(stashed_pair, kRecordI16Min2Shift);
            const RecordVector slot2_abs = record_load(stash_min3 + inside);
            const RecordVector meta = record_load(stash_meta + inside);
            const RecordVector slot0_local = record_and(meta, local_mask);
            const RecordVector slot1_local = record_and(
                record_shift_right(meta, kRecordMin2Shift), local_mask);
            const RecordVector slot2_local = record_and(
                record_shift_right(meta, kRecordMin3Shift), local_mask);
            const RecordVector known = record_and(
                record_shift_right(meta, kRecordKnownShift), known_mask);
            const LaneMask old_parity =
                record_test(meta, parity_bit);
            const RecordVector target_local = record_load_unaligned(
                slot_local + static_cast<std::size_t>(slot) * kWidth);

            // Sign parity is a pure XOR fold and always moves in O(1). On an
            // unchanged lane the two signs agree, so the fold is the identity
            // there and the scatter below is masked away in any case.
            const LaneMask sign_before =
                word_compare(old_value, zero_w, _MM_CMPINT_LE);
            const LaneMask sign_after =
                word_compare(stored, zero_w, _MM_CMPINT_LE);
            const LaneMask new_parity = mask_xor(
                old_parity, mask_xor(sign_before, sign_after));

            // row_cache_abs at int16: `(v < 0) ? -v : v`, which vpabsw is
            // exactly, the -32768 case having been ruled out by the symmetric
            // repair above.
            const RecordVector abs_new =
                record_widen(_mm256_abs_epi16(stored));
            const LaneMask at_three =
                record_equal(known, three_i);
            // The prefix bound B: every comparable edge outside the prefix has
            // a key strictly greater than this one.
            const RecordVector bound_abs =
                record_blend(at_three, slot1_abs, slot2_abs);
            const RecordVector bound_local =
                record_blend(at_three, slot1_local, slot2_local);
            const LaneMask fits =
                key_less_i32(abs_new, target_local, bound_abs, bound_local);

            const LaneMask evict0 =
                record_equal(target_local, slot0_local);
            const LaneMask evict1 = mask_andnot(
                evict0, record_equal(target_local, slot1_local));
            const LaneMask evict2 = mask_andnot(
                mask_or(evict0, evict1),
                mask_and(at_three, record_equal(target_local,
                                                               slot2_local)));
            const LaneMask evicted =
                mask_or(evict0, mask_or(evict1, evict2));
            const LaneMask shift_from_two = mask_or(evict0, evict1);

            const RecordVector kept0_abs =
                record_blend(evict0, slot0_abs, slot1_abs);
            const RecordVector kept0_local =
                record_blend(evict0, slot0_local, slot1_local);
            const RecordVector kept1_abs =
                record_blend(shift_from_two, slot1_abs, slot2_abs);
            const RecordVector kept1_local = record_blend(
                shift_from_two, slot1_local, slot2_local);
            const RecordVector kept2_abs =
                record_blend(evicted, slot2_abs, big_i);
            const RecordVector kept2_local =
                record_blend(evicted, slot2_local, zero_i);
            const RecordVector kept_length =
                record_mask_sub(known, evicted, known, one_i);

            // Sorted insert into the sentinel-padded slots, dropping the
            // largest.
            const LaneMask before0 =
                key_less_i32(abs_new, target_local, kept0_abs, kept0_local);
            const LaneMask before1 = mask_andnot(
                before0, key_less_i32(abs_new, target_local, kept1_abs,
                                      kept1_local));
            const LaneMask last_place =
                mask_not(mask_or(before0, before1));

            const RecordVector fill1_abs =
                record_blend(before1, kept1_abs, abs_new);
            const RecordVector fill1_local =
                record_blend(before1, kept1_local, target_local);
            const RecordVector inserted0_abs =
                record_blend(before0, kept0_abs, abs_new);
            const RecordVector inserted0_local =
                record_blend(before0, kept0_local, target_local);
            const RecordVector inserted1_abs =
                record_blend(before0, fill1_abs, kept0_abs);
            const RecordVector inserted1_local =
                record_blend(before0, fill1_local, kept0_local);
            const RecordVector inserted2_abs =
                record_blend(last_place, kept1_abs, abs_new);
            const RecordVector inserted2_local =
                record_blend(last_place, kept1_local, target_local);
            const RecordVector inserted_length = record_min(
                record_add(kept_length, one_i), three_i);

            const RecordVector final0_abs =
                record_blend(fits, kept0_abs, inserted0_abs);
            const RecordVector final0_local =
                record_blend(fits, kept0_local, inserted0_local);
            const RecordVector final1_abs =
                record_blend(fits, kept1_abs, inserted1_abs);
            const RecordVector final1_local =
                record_blend(fits, kept1_local, inserted1_local);
            const RecordVector final2_abs =
                record_blend(fits, kept2_abs, inserted2_abs);
            const RecordVector final2_local =
                record_blend(fits, kept2_local, inserted2_local);
            const RecordVector final_length =
                record_blend(fits, kept_length, inserted_length);

            // A rescan is needed when the prefix was already too short to serve
            // min2, or when an eviction that did not refill left it so. A lane
            // outside the prefix that stays outside changed nothing observable,
            // and the blends above leave its slots untouched.
            const LaneMask rescan = mask_and(
                changed,
                mask_or(
                    record_less(known, two_i),
                    mask_andnot(fits, record_less(final_length,
                                                                two_i))));

            RecordVector new_meta = record_or(
                record_and(final0_local, local_mask),
                record_shift_left(
                    record_and(final1_local, local_mask),
                    kRecordMin2Shift));
            new_meta = record_or(
                new_meta,
                record_shift_left(
                    record_and(final2_local, local_mask),
                    kRecordMin3Shift));
            new_meta = record_or(
                new_meta,
                record_shift_left(record_and(final_length, known_mask),
                                  kRecordKnownShift));
            new_meta = record_mask_or(new_meta, new_parity, new_meta,
                                            parity_bit);

            // The pack, mirroring the unpack above: min1's field masked, min2's
            // shifted into the high half. Every value blended into `final0_abs`
            // and `final1_abs` is a magnitude or the sentinel, so both are in
            // [0, mag_max] and neither field can overflow into the other.
            const RecordVector final_pair = record_or(
                record_and(final0_abs, magnitude_mask),
                record_shift_left(final1_abs, kRecordI16Min2Shift));

            // Conflict-free by construction: within a tile the active lanes'
            // rows are pairwise distinct (they are columns of one wave), so
            // these scatters need no conflict detection. Only lanes whose
            // record actually moved are written; an unchanged lane is skipped,
            // as the scalar skips it.
            const RecordVector rows_v = record_load_unaligned(
                slot_row + static_cast<std::size_t>(slot) * kWidth);
            const RecordVector record_index =
                record_add(rows_v, record_shift_left(rows_v, 1));
            record_scatter(record + kRecordI16PairWord, changed,
                                         record_index, final_pair);
            record_scatter(record + kRecordI16Min3Word, changed,
                                         record_index, final2_abs);
            record_scatter(record + kRecordI16MetaWord, changed,
                                         record_index, new_meta);

            // Per-lane minima rescan, the one divergent step.
            if (rescan != 0) {
                record_store(lane_pad, new_meta);
                const int* const rows =
                    slot_row + static_cast<std::size_t>(slot) * kWidth;
                std::uint32_t remaining = static_cast<std::uint32_t>(rescan);
                while (remaining != 0U) {
                    const int lane = std::countr_zero(remaining);
                    remaining &= remaining - 1U;
                    const int row = rows[static_cast<std::size_t>(lane)];
                    const int start =
                        graph.csr_ptr[static_cast<std::size_t>(row)];
                    const int degree =
                        graph.csr_ptr[static_cast<std::size_t>(row) + 1U] -
                        start;
                    for (int local = 0; local < degree; ++local) {
                        row_messages[static_cast<std::size_t>(local)] =
                            b2c[static_cast<std::size_t>(
                                edge_pos[static_cast<std::size_t>(start +
                                                                  local)])];
                    }
                    const bool parity =
                        (static_cast<std::uint32_t>(
                             lane_pad[static_cast<std::size_t>(lane)]) &
                         kRecordParityBit) != 0U;
                    // The rescan: minima only, carrying the
                    // parity the vector ladder has already brought up to date.
                    refresh_row_record_minima_i16(
                        row_messages, degree, parity,
                        record + static_cast<std::size_t>(row) *
                                     static_cast<std::size_t>(
                                         kRecordI16Stride));
                }
            }

            suffix = word_blend(
                active, suffix,
                _mm256_max_epi16(
                    _mm256_adds_epi16(
                        suffix,
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(
                            message + inside))),
                    magnitude_floor));
        }
    }
}

}  // namespace bp_simd
}  // namespace ldpc
