// Internal compact recurrence probe, compiled beside the actual CUDA kernels.
// Compare each serial column / independent tile with the rescan below, each
// summary with a fresh rebuild, and every iteration P/R/beta with a host literal
// exclude-self oracle. No test-only recurrence is used by production decoding;
// the per-column rescan below is the arithmetic oracle of the cached column tiles
// every vertical path runs.
// Match the compact CPU column recurrence: every exclusion reads the column's
// start posterior, while its updates accumulate in exact CSC order. Rescanning
// the incident rows needs no retained row cache.
template <class Group, typename Code, typename Numeric, typename Real>
__device__ void vertical_rescan_column(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, int column,
        Code *posterior, Code *messages, const std::uint8_t *target) {
    const int lane = Group::rank();
    const Code start = posterior[column];
    Code value = start;
    for (int k = g.csc_ptr[column]; k < g.csc_ptr[column + 1]; ++k) {
        const int row = g.csc_row[k], edge = g.csc_edge[k];
        if (lane == 0) {
            const auto summary = row_summary(p, numeric, g, row, posterior, messages, target);
            const Code old = messages[edge];
            const auto q = incoming(p, numeric, start, old);
            const auto magnitude = local_abs(q) == summary.low ? summary.second : summary.low;
            const Code message = finish_message<Code>(p, numeric, magnitude,
                summary.parity ^ unsigned(q <= 0), g.ptr[row + 1] - g.ptr[row] == 1);
            value = update_posterior(p, numeric, value, message, old);
            messages[edge] = message;
        }
        Group::sync();
    }
    if (lane == 0) posterior[column] = value;
    Group::sync();

}
template <typename T> __device__ bool same_code(T a, T b) {
    if constexpr (std::is_same_v<T, float>) return __float_as_uint(a) == __float_as_uint(b);
    else return a == b;
}
template <typename Code>
__global__ void vertical_probe_kernel(Plan<float> p, Graph<float> g, const ColumnTile* tiles, int tile_count,
        const float* priors, const std::uint8_t* target, Code* state,
        CacheRecord<Code>* cache,
        Code* saved, std::uint8_t* dirty, Code* trace, float* betas,
        SectorVerticalWork* counts, int* error) {
    const auto numeric = local_numerics<Code, false>(p, 0);
    const int lane = lane_index();
    const int stride = g.columns + g.edges;
    Code *post = state, *messages = post + g.columns;
    Code *reference_post = state + stride, *reference_messages = reference_post + g.columns;
    for (int e = lane; e < g.edges; e += 32) messages[e] = reference_messages[e] = 0;
    __syncwarp(warp_mask);
    SectorVerticalWork work;
    for (int visit = 0; visit < 3; ++visit) {
        for (int c = lane; c < g.columns; c += 32) {
            post[c] = install_prior(p, numeric, g, c, messages, priors[visit * g.columns + c], visit > 0);
            reference_post[c] = install_prior(p, numeric, g, c, reference_messages, priors[visit * g.columns + c], visit > 0);
        }
        __syncwarp(warp_mask);
        rebuild_vertical_cache<SectorWarpGroup>(p, numeric, g, post, messages, target, cache);
        if (lane == 0) work.build_edges += unsigned(g.edges);
        for (int iteration_index = 0; iteration_index < 3; ++iteration_index) {
            for (int t = 0; t < tile_count; ++t) {
                const auto tile = tiles[t];
                for (int i = 0; i < tile.count; ++i)
                    vertical_rescan_column<SectorWarpGroup>(p, numeric, g, tile.columns[i], reference_post, reference_messages, target);
                vertical_cached_tile<SectorWarpGroup, true>(p, numeric, g, tile, post, messages, target, cache, saved, dirty, work);
                for (int i = lane; i < stride; i += 32)
                    if (!same_code(state[i], state[stride + i])) atomicExch(error, 1);
                for (int r = lane; r < g.rows; r += 32) {
                    const auto rebuilt = row_summary(p, numeric, g, r, post, messages, target);
                    const auto decoded = CacheCodec<Code>::unpack(cache[r]);
                    if (!same_code(decoded.low, rebuilt.low) || !same_code(decoded.second, rebuilt.second) ||
                        decoded.parity != rebuilt.parity) atomicExch(error, 2);
                }
                __syncwarp(warp_mask);
            }
            const int step = visit * 3 + iteration_index;
            for (int i = lane; i < stride; i += 32) trace[step * stride + i] = state[i];
            for (int c = lane; c < g.columns; c += 32)
                betas[step * g.columns + c] = add_check_messages(p, numeric, g, c, messages);
            __syncwarp(warp_mask);
        }
    }
    work.rescanned_rows = SectorWarpGroup::sum(work.rescanned_rows);
    work.rescanned_edges = SectorWarpGroup::sum(work.rescanned_edges);
    work.avoided_rescan_edges = SectorWarpGroup::sum(work.avoided_rescan_edges);
    if (lane == 0) *counts = work;
}

template <typename Code>
void run_vertical_probe(bool bounded, int fraction, int storage_cap, float offset = 1) {
    using Wide = std::conditional_t<std::is_same_v<Code, float>, float, int>;
    Plan<float> p; p.cap = 30; p.offset = offset; p.normalization = .75f; p.bound = 20;
    p.q16 = sector_detail::make_quantization<std::int16_t>(fraction, 30, offset, .75, 20);
    p.q8 = sector_detail::make_quantization<std::int8_t>(fraction, 30, offset, .75, 20);
    const auto q = [&] { if constexpr (std::is_same_v<Code, std::int16_t>) return p.q16; else return p.q8; }();
    SectorGraph h;
    h.rows = bounded ? 36 : 45; h.csr_ptr = {0};
    const int degrees[] = {1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 64};
    int columns = 0;
    for (int r = 0; r < h.rows; ++r) {
        // Keep a degree-one row, an empty row and a common high-degree column.
        // Sanitizers need one full 32-column tile and a three-column tail,
        // repeated minima and dependent waves. The full geometry is unchanged.
        const int degree = r == h.rows - 1 ? 0 : degrees[r % (bounded ? 3 : 11)];
        for (int i = 0; i < degree; ++i) h.csr_ind.push_back(columns++);
        h.csr_ptr.push_back(int(h.csr_ind.size()));
    }
    const int shared_column = columns++;
    std::vector<int> ptr{0}, ind;
    for (int r = 0; r < h.rows; ++r) {
        ind.insert(ind.end(), h.csr_ind.begin() + h.csr_ptr[r], h.csr_ind.begin() + h.csr_ptr[r + 1]);
        if (r > 0 && r < h.rows - 1) ind.push_back(shared_column);
        ptr.push_back(int(ind.size()));
    }
    h.csr_ptr = ptr; h.csr_ind = ind; h.columns = columns + 1; h.edge_count = int(ind.size());
    h.csc_ptr.assign(std::size_t(h.columns) + 1, 0);
    for (int c : ind) ++h.csc_ptr[c + 1];
    std::partial_sum(h.csc_ptr.begin(), h.csc_ptr.end(), h.csc_ptr.begin());
    auto cursor = h.csc_ptr;
    h.csc_row.resize(ind.size()); h.csc_edge.resize(ind.size());
    for (int r = 0; r < h.rows; ++r) for (int e = ptr[r]; e < ptr[r + 1]; ++e) {
        const int k = cursor[ind[e]]++; h.csc_row[k] = r; h.csc_edge[k] = e;
    }
    Graph<float> g; g.rows = h.rows; g.columns = h.columns; g.edges = h.edge_count;
    Buffer<int> dptr, dind, dcptr, dcedge, dcrow;
    const auto upload_int = [](Buffer<int>& b, const std::vector<int>& a) { b.upload(a.data(), a.size(), nullptr); };
    upload_int(dptr, ptr); upload_int(dind, ind); upload_int(dcptr, h.csc_ptr);
    upload_int(dcedge, h.csc_edge); upload_int(dcrow, h.csc_row);
    g.ptr = dptr.data(); g.ind = dind.data(); g.csc_ptr = dcptr.data();
    g.csc_edge = dcedge.data(); g.csc_row = dcrow.data();
    std::vector<std::uint8_t> target(h.rows);
    for (int r = 0; r < h.rows; ++r) target[r] = std::uint8_t(r & 1);
    std::vector<float> priors(3 * h.columns);
    const float values[] = {-30, -4, -0.0f, 0.0f, 4, 30, 1, -1};
    for (int v = 0; v < 3; ++v) for (int c = 0; c < h.columns; ++c)
        priors[v * h.columns + c] = values[(c * 7 + (v == 1 ? 0 : v * 3)) % 8];
    Buffer<std::uint8_t> dtarget, dirty;
    Buffer<float> dpriors, dbeta;
    Buffer<Code> state, saved, trace;
    Buffer<CacheRecord<Code>> cache;
    Buffer<ColumnTile> dtiles;
    Buffer<SectorVerticalWork> dcounts;
    Buffer<int> error;
    dtarget.upload(target.data(), target.size(), nullptr);
    dpriors.upload(priors.data(), priors.size(), nullptr);
    const int stride = h.columns + h.edge_count;
    state.reserve(2 * stride); saved.reserve(h.rows); dirty.reserve(h.rows);
    cache.reserve(h.rows); trace.reserve(9 * stride); dbeta.reserve(9 * h.columns);
    dcounts.reserve(1); error.reserve(1);
    for (bool reverse : {false, true}) for (bool waves : {false, true}) {
        std::vector<int> order(h.columns); std::iota(order.begin(), order.end(), 0);
        if (reverse) std::reverse(order.begin(), order.end());
        std::vector<ColumnTile> tiles; int saved_capacity = 0;
        if (waves) append_column_tiles(h, order, tiles, saved_capacity);
        else for (int c : order) if (h.csc_ptr[c] != h.csc_ptr[c + 1]) {
            ColumnTile t; t.count = 1; t.columns[0] = c; tiles.push_back(t);
        }
        if (saved_capacity > h.rows) throw std::runtime_error("vertical tile exceeds row scratch bound");
        if (waves && bounded) {
            const bool full = std::any_of(tiles.begin(), tiles.end(), [](const auto& t) { return t.count == 32; });
            const bool tail = std::any_of(tiles.begin(), tiles.end(), [](const auto& t) { return t.count > 1 && t.count < 32; });
            if (!full || !tail) throw std::runtime_error("bounded vertical probe lacks full/tail tiles");
        }
        dtiles.upload(tiles.data(), tiles.size(), nullptr);
        check(cudaMemset(error.data(), 0, sizeof(int)), "reset vertical probe");
        vertical_probe_kernel<<<1, 32>>>(p,g,dtiles.data(),int(tiles.size()),dpriors.data(),dtarget.data(),state.data(),cache.data(),saved.data(),dirty.data(),trace.data(),dbeta.data(),dcounts.data(),error.data());
        check(cudaGetLastError(), "vertical probe launch");
        std::vector<Code> got(9 * stride);
        std::vector<float> beta(9 * h.columns);
        SectorVerticalWork count; int failure = 0;
        trace.download(got.data(), got.size(), nullptr); dbeta.download(beta.data(), beta.size(), nullptr);
        dcounts.download(&count, 1, nullptr); error.download(&failure,1,nullptr);
        check(cudaDeviceSynchronize(), "vertical probe join");
        if (failure) throw std::runtime_error("vertical cached tile/rescan/summary disagreement " + std::to_string(failure));
        // A saturated offset legitimately quenches every non-degree-one
        // message. Keep its exact-state checks; a separate offset-zero
        // control below must demonstrate actual invalidations in this format.
        const bool quenched = !std::is_same_v<Code, float> && q.offset == q.storage_cap;
        if ((!quenched && !count.rescanned_rows) || !count.avoided_rescan_edges || (waves && !count.tiles))
            throw std::runtime_error("vertical witness missing: code_bytes=" + std::to_string(sizeof(Code)) +
                " offset=" + std::to_string(offset) + " fraction=" + std::to_string(fraction) + " cap=" + std::to_string(storage_cap) +
                " reverse=" + std::to_string(reverse) + " waves=" + std::to_string(waves) +
                " rescans=" + std::to_string(count.rescanned_rows) +
                " avoided=" + std::to_string(count.avoided_rescan_edges) + " tiles=" + std::to_string(count.tiles));
        // Independent host literal exclude-self recurrence in the original user
        // order, without the cache exclusion helper.
        std::vector<Code> hp(h.columns), hr(h.edge_count, Code(0));
        const auto incoming_host = [&](Code posterior, Code message) -> Wide {
            if constexpr (std::is_same_v<Code,float>) return posterior - message;
            else return q.incoming(posterior,message);
        };
        for (int visit = 0; visit < 3; ++visit) {
            for (int c = 0; c < h.columns; ++c) {
                if constexpr (std::is_same_v<Code,float>) hp[c] = priors[visit*h.columns+c];
                else hp[c] = q.quantize(priors[visit*h.columns+c]);
                if (visit) for (int k = h.csc_ptr[c]; k < h.csc_ptr[c+1]; ++k) {
                    if constexpr (std::is_same_v<Code,float>) hp[c] += hr[h.csc_edge[k]];
                    else hp[c] = q.add_message(hp[c],hr[h.csc_edge[k]]);
                }
            }
            for (int iteration_index = 0; iteration_index < 3; ++iteration_index) {
                for (int c : order) {
                    const Code start = hp[c]; Code value = start;
                    for (int k = h.csc_ptr[c]; k < h.csc_ptr[c+1]; ++k) {
                        const int row = h.csc_row[k], edge = h.csc_edge[k];
                        Wide minimum = std::numeric_limits<Code>::max(); unsigned sign = target[row];
                        for (int e = ptr[row]; e < ptr[row+1]; ++e) if (e != edge) {
                            const auto x = incoming_host(hp[ind[e]],hr[e]);
                            minimum = std::min(minimum, Wide(std::abs(x))); sign ^= x <= 0;
                        }
                        Code message;
                        if constexpr (std::is_same_v<Code,float>) {
                            float magnitude = std::max(minimum - p.offset,0.0f);
                            magnitude *= p.normalization;
                            magnitude = std::min(magnitude,p.bound);
                            message = sign ? -magnitude : magnitude;
                            value = value + (message - hr[edge]);
                        } else {
                            message = q.finish_min_sum(minimum,sign,ptr[row+1]-ptr[row]==1);
                            value = q.update_posterior(value,message,hr[edge]);
                        }
                        hr[edge] = message;
                    }
                    hp[c] = value;
                }
                const int step = visit*3+iteration_index;
                const auto* snapshot = got.data() + step*stride;
                if (std::memcmp(snapshot,hp.data(),hp.size()*sizeof(Code)) ||
                    std::memcmp(snapshot+h.columns,hr.data(),hr.size()*sizeof(Code)))
                    throw std::runtime_error("vertical CPU literal P/R mismatch");
                for (int c = 0; c < h.columns; ++c) {
                    float evidence = 0;
                    for (int k=h.csc_ptr[c];k<h.csc_ptr[c+1];++k) {
                        if constexpr (std::is_same_v<Code,float>) evidence += hr[h.csc_edge[k]];
                        else evidence += q.template dequantize<float>(hr[h.csc_edge[k]]);
                    }
                    if (std::memcmp(&evidence,&beta[step*h.columns+c],sizeof(float)))
                        throw std::runtime_error("vertical CPU literal beta mismatch");
                }
            }
        }
        if (bounded) {
            std::printf("vertical changed-kernel PASS bytes=%zu fraction=%d cap=%d offset=%g "
                "reverse=%d waves=%d threads=%d rows=%d columns=%d edges=%d "
                "build_edges=%llu rescanned_rows=%llu rescanned_edges=%llu avoided_edges=%llu tiles=%llu\n",
                sizeof(Code), fraction, storage_cap, double(offset), int(reverse), int(waves), 32,
                h.rows, h.columns, h.edge_count,
                static_cast<unsigned long long>(count.build_edges), static_cast<unsigned long long>(count.rescanned_rows),
                static_cast<unsigned long long>(count.rescanned_edges), static_cast<unsigned long long>(count.avoided_rescan_edges),
                static_cast<unsigned long long>(count.tiles));
            std::fflush(stdout);
        }
    }
}

// A converged lower path forces the preemption boundary after eight tiles.
// Compare its counters with exactly that prefix, and the normal exit with the
// full iteration. The disabled statistics instance publishes zero on either exit.
template <class Group, bool CaptureWork>
__global__ void preempt_work_probe_kernel(Plan<float> p, Graph<float> g,
        const std::size_t *reference_ptr, const int *converged, bool stop,
        SectorVerticalWork *output, int *failure) {
    __shared__ float posterior[36], messages[36], saved[36];
    __shared__ CacheRecord<float> cache[18];
    __shared__ std::uint8_t target[18], dirty[18];
    const auto initialise = [&] {
        for (int i = Group::rank(); i < 36; i += Group::width) posterior[i] = 2, messages[i] = 0;
        for (int i = Group::rank(); i < 18; i += Group::width) target[i] = std::uint8_t(i & 1);
        Group::sync();
        rebuild_vertical_cache<Group>(p, UniformNumerics{}, g, posterior, messages, target, cache);
    };
    initialise();
    SectorResult actual;
    const VisitStop cutoff{stop ? converged : nullptr, 1, 1, 1};
    const bool left = iteration_vertical_preempt<Group, CaptureWork>(p, UniformNumerics{}, g, 0,
        posterior, messages, target, cache, saved, dirty, actual, cutoff);
    if (Group::rank() == 0) {
        output[0] = actual.vertical;
        if (left != stop) *failure = 1;
    }
    Group::sync();
    initialise();
    g.column_tile_ptr = reference_ptr;
    SectorResult reference;
    iteration_vertical_cached<Group, CaptureWork>(p, UniformNumerics{}, g, 0,
        posterior, messages, target, cache, saved, dirty, reference);
    if (Group::rank() == 0) output[1] = reference.vertical;
}

template <int Width, bool CaptureWork>
void run_preempt_work_probe() {
    Plan<float> p; p.cap = 30; p.normalization = 0.75f; p.bound = 30;
    Graph<float> g; g.rows = 18; g.columns = 36; g.edges = 36;
    std::vector<int> ptr(19), ind(36), cptr(37), crow(36);
    std::iota(ind.begin(), ind.end(), 0); std::iota(cptr.begin(), cptr.end(), 0);
    for (int r = 0; r <= 18; ++r) ptr[r] = 2 * r;
    for (int c = 0; c < 36; ++c) crow[c] = c / 2;
    Buffer<int> dptr, dind, dcptr, dcrow, converged, failure;
    dptr.upload(ptr.data(), ptr.size(), nullptr); dind.upload(ind.data(), ind.size(), nullptr);
    dcptr.upload(cptr.data(), cptr.size(), nullptr); dcrow.upload(crow.data(), crow.size(), nullptr);
    g.ptr = dptr.data(); g.ind = dind.data(); g.csc_ptr = dcptr.data();
    g.csc_edge = dind.data(); g.csc_row = dcrow.data();
    std::vector<ColumnTile> tiles(9);
    for (int t = 0; t < 9; ++t) {
        tiles[t].count = 2;
        tiles[t].saved_begin[0] = 0; tiles[t].saved_begin[1] = 1;
        tiles[t].columns[0] = 4 * t; tiles[t].columns[1] = 4 * t + 2;
    }
    Buffer<ColumnTile> dtiles; dtiles.upload(tiles.data(), tiles.size(), nullptr);
    g.column_tiles = dtiles.data();
    const std::size_t all[] = {0, 9};
    Buffer<std::size_t> tile_ptr, reference_ptr;
    tile_ptr.upload(all, 2, nullptr); g.column_tile_ptr = tile_ptr.data();
    const int zero = 0; converged.upload(&zero, 1, nullptr); failure.reserve(1);
    Buffer<SectorVerticalWork> output; output.reserve(2);
    for (bool stop : {false, true}) {
        const std::size_t prefix[] = {0, stop ? 8U : 9U};
        reference_ptr.upload(prefix, 2, nullptr);
        check(cudaMemset(failure.data(), 0, sizeof(int)), "preempt work reset");
        preempt_work_probe_kernel<SectorTaskGroup<Width>, CaptureWork><<<1, Width>>>(
            p, g, reference_ptr.data(), converged.data(), stop, output.data(), failure.data());
        check(cudaGetLastError(), "preempt work launch");
        SectorVerticalWork got[2]; int failed = 0;
        output.download(got, 2, nullptr); failure.download(&failed, 1, nullptr);
        check(cudaDeviceSynchronize(), "preempt work join");
        if (failed || std::memcmp(&got[0], &got[1], sizeof(got[0])) != 0 ||
            got[0].tiles != (CaptureWork ? (stop ? 8U : 9U) : 0U) ||
            got[0].columns != (CaptureWork ? (stop ? 16U : 18U) : 0U) ||
            got[0].avoided_rescan_edges != (CaptureWork ? (stop ? 32U : 36U) : 0U) ||
            got[0].rescanned_rows || got[0].rescanned_edges)
            throw std::runtime_error("preempted vertical work differs from its executed tile prefix");
    }
}
