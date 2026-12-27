// horizontal_edge_rows.inc
//
// The min-sum update of a check row for one shot, with the edges of the row in
// the lanes: one body for the serial-horizontal and the flooding round and for
// every message type. A fragment of horizontal_edge_avx2.cpp and
// horizontal_edge_neon.cpp, included once by each inside its anonymous
// namespace, after their lane types.
//
// A lane type gives its `Value`, `Vector` and `Mask`, `kWidth`, and the
// operations that the body names. It is made from the request, as int16 lanes
// hold the ceilings of their format. `zero_band` is the bound of the values
// that count as not positive: zero, or the flooding tolerance. `replace` gives
// a posterior in which a new message stands for the old one.
//
// Why a row gives the scalar bytes. A row names each column once, so no store
// of the second pass changes a posterior that the first pass kept. The two
// minima are the smallest of a multiset and the parity is an XOR, so the order
// of the edges does not matter. When several edges attain the least magnitude,
// both minima are equal and every choice sends the same message. Magnitudes
// clear the sign, so no -0 reaches the minima, and the minima ignore a NaN,
// which equals nothing and so takes `otherwise`, as the scalar argmin leaves
// it. The two magnitudes that a row sends are formed once, in scalar code.
//
// An int16 lane does not clamp an incoming message. A magnitude above the
// ceiling moves neither minimum, as both start at the ceiling. In the second
// pass it differs from the least one unless that is the ceiling, and then a row
// sends one magnitude to all its edges.
//
// The last register of single columns may repeat its last column (EdgeRows).
// The repeats are masked out of the minima and the parity. In the second pass
// they compute what their edge computes and store it again.

// The magnitudes that a row sends to an edge of the least incoming magnitude
// and to the others. The only edge of a row gets the fixed value of
// bp::degree_one_min_sum_magnitude. A floating row clips its minima at the
// message bound first.
template <typename T>
inline bp::MinSumRowPair<T> edge_row_pair(T min1, T min2, int degree,
                                          const EdgeRound<T>& round) noexcept {
    if constexpr (std::is_integral_v<T>) {
        const auto sent = [&](T magnitude) noexcept {
            if (round.default_transform) return magnitude;
            magnitude = std::max(static_cast<T>(magnitude - round.offset), T(0));
            return bpsimd::scale_mag<T>(magnitude, round.norm_q15, 1.0);
        };
        if (degree == 1) return {round.degree_one, round.degree_one};
        return {sent(min2), sent(min1)};
    } else {
        if (degree == 1) {
            min1 = min2 = bp::degree_one_min_sum_magnitude<T>();
        } else {
            min1 = bp::clip_minimum(min1, round.message_bound);
            min2 = bp::clip_minimum(min2, round.message_bound);
        }
        if (round.default_transform) return {min2, min1};
        return bp::min_sum_row_pair<T>(min1, min2, degree, round.offset, round.normalization, round.clamp);
    }
}

// `kInitial`, a shot's first round, takes every old message as +0 without
// loading it. `kTracked`, for a request with `sign_moves`, stores the lanes
// whose posterior changed its strict sign.
template <class Lanes, bool kFlooding, bool kInitial, bool kTracked = false>
LDPC_FLATTEN void run_edge_rows(const EdgeRound<typename Lanes::Value>& round) noexcept {
    using T = typename Lanes::Value;
    using V = typename Lanes::Vector;
    using M = typename Lanes::Mask;
    constexpr int kWidth = Lanes::kWidth;
    // Locals, as the stores below may alias the request for the compiler.
    const EdgeRow* const rows = round.rows->rows.data();
    const int* const all_columns = round.rows->columns.data();
    const int* const order = round.order;
    const std::uint8_t* const syndrome = round.syndrome;
    T* const target = round.posterior;
    const T* const source = kFlooding ? round.posterior_in : target;
    T* const kept = round.scratch;
    const int count = round.count;
    const Lanes lanes(round);
    const V band = Lanes::template zero_band<kFlooding>();
    const V zero = Lanes::set(T(0));
    const V top = Lanes::set(lanes.greatest());

    for (int step = 0; step < count; ++step) {
        const int check = order != nullptr ? order[step] : step;
        const EdgeRow row = rows[check];
        if (row.degree == 0) continue;
        const int* const columns = all_columns + row.first;
        T* const messages = round.messages + row.first;
        const M used = Lanes::first_lanes(kWidth - (row.fours - row.degree));

        // Pass one: the incoming messages into the minima and the parity. The
        // scratch keeps what pass two needs: the incoming message itself in a
        // flooding round, the posterior in a serial one.
        V least = top;
        V second = top;
        M odd = Lanes::none();
        const auto fold = [&]<Columns kind, bool kPartial>(int edge) {
            const V posterior = Lanes::template read<kind>(source, columns + edge);
            const V incoming = lanes.subtract(posterior, kInitial ? zero : Lanes::load(messages + edge));
            Lanes::store(kept + edge, kFlooding ? incoming : posterior);
            V magnitude = Lanes::magnitude(incoming);
            M negative = Lanes::not_positive(incoming, band);
            if constexpr (kPartial) {
                magnitude = Lanes::select(used, magnitude, top);
                negative = Lanes::both(used, negative);
            }
            odd = Lanes::differ(odd, negative);
            Lanes::template fold_minima<kInitial>(magnitude, least, second);
        };
        int edge = 0;
        for (; edge < row.singles - kWidth; edge += kWidth) fold.template operator()<Columns::Singles, false>(edge);
        if (row.singles != 0) {
            fold.template operator()<Columns::Singles, true>(edge);
            edge += kWidth;
        }
        for (; edge < row.pairs; edge += kWidth) fold.template operator()<Columns::Pairs, false>(edge);
        for (; edge < row.fours; edge += kWidth) fold.template operator()<Columns::Fours, false>(edge);

        const bool parity = (syndrome[check] != 0) != Lanes::odd_count(odd);
        T min1;
        T min2;
        Lanes::two_minima(least, second, min1, min2);
        const bp::MinSumRowPair<T> pair = edge_row_pair(min1, min2, row.degree, round);
        const V minimum = Lanes::set(min1);
        const V on_minimum = Lanes::set(pair.on_min1);
        const V otherwise = Lanes::set(pair.otherwise);
        const M flip = Lanes::all(parity);

        // Pass two: the new messages, and the posterior that they give.
        const auto emit = [&]<Columns kind>(int block) {
            const V before = Lanes::load(kept + block);
            const V old = kFlooding || kInitial ? zero : Lanes::load(messages + block);
            const V incoming = kFlooding ? before : lanes.subtract(before, old);
            const V sent = Lanes::select(Lanes::equal(Lanes::magnitude(incoming), minimum), on_minimum, otherwise);
            const V message = Lanes::negate_where(sent, Lanes::differ(flip, Lanes::not_positive(incoming, band)));
            Lanes::store(messages + block, message);
            const int* const at = columns + block;
            V updated;
            if constexpr (kFlooding) {
                updated = lanes.add(Lanes::template read<kind>(target, at), message);
            } else {
                updated = lanes.replace(before, old, incoming, message);
            }
            if constexpr (kTracked) {
                M moved = Lanes::differ(Lanes::not_positive(before, band), Lanes::not_positive(updated, band));
                if (block + kWidth == row.singles) moved = Lanes::both(used, moved);
                round.sign_moves[block / kWidth] = static_cast<std::uint8_t>(Lanes::bits(moved));
            }
            Lanes::template write<kind>(target, at, updated);
        };
        for (edge = 0; edge < row.singles; edge += kWidth) emit.template operator()<Columns::Singles>(edge);
        for (; edge < row.pairs; edge += kWidth) emit.template operator()<Columns::Pairs>(edge);
        for (; edge < row.fours; edge += kWidth) emit.template operator()<Columns::Fours>(edge);
    }
}

// With `sign_moves` for the floating types alone.
template <class Lanes>
void run_serial_rows(const EdgeRound<typename Lanes::Value>& round) noexcept {
    if constexpr (std::is_floating_point_v<typename Lanes::Value>) {
        if (round.sign_moves != nullptr) {
            round.initial_round ? run_edge_rows<Lanes, false, true, true>(round)
                                : run_edge_rows<Lanes, false, false, true>(round);
            return;
        }
    }
    round.initial_round ? run_edge_rows<Lanes, false, true>(round) : run_edge_rows<Lanes, false, false>(round);
}

// The int16 lanes for the ceilings of the request. Where a posterior and two
// messages fit a word together, `replace` needs no saturation.
template <template <bool kWide, bool kSticky> class Lanes>
void run_serial_int_rows(const EdgeRound<std::int16_t>& round) noexcept {
    if (round.post_max + 2 * round.mag_max > std::numeric_limits<std::int16_t>::max()) {
        run_serial_rows<Lanes<true, false>>(round);
    } else if (round.sticky) {
        run_serial_rows<Lanes<false, true>>(round);
    } else {
        run_serial_rows<Lanes<false, false>>(round);
    }
}

template <class Lanes>
void run_flooding_rows(const EdgeRound<typename Lanes::Value>& round) noexcept {
    round.initial_round ? run_edge_rows<Lanes, true, true>(round) : run_edge_rows<Lanes, true, false>(round);
}
