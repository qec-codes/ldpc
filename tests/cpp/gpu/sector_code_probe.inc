// Internal probe of the int8 interface tables on the device, compiled beside the actual CUDA kernels: the
// uploaded host tables read through the device code_phi (every code 0..127) and the
// device Inv on every reachable sum of [0, domain], s = 0 included, against its independent reference.
// Both signs of every physical Inv output also equal the literal division by 2^f bit for bit.
template <typename Real>
__global__ void code_table_probe_kernel(CodeInterface<Real> code, int domain, int *phi, int *inv) {
    const int stride = int(gridDim.x * blockDim.x);
    for (int s = int(blockIdx.x * blockDim.x + threadIdx.x); s <= domain; s += stride) {
        inv[s] = code.table->inv(s);
        const Real expected = Real(inv[s]) / code.scale;
        const Real positive = code.physical(code.inverse(s, 0), code.step);
        const Real negative = code.physical(code.inverse(s, 1), code.step);
        if constexpr (std::is_same_v<Real, float>) {
            if (__float_as_uint(positive) != __float_as_uint(expected) ||
                __float_as_uint(negative) != __float_as_uint(-expected)) inv[s] = -1;
        } else {
            if (__double_as_longlong(positive) != __double_as_longlong(expected) ||
                __double_as_longlong(negative) != __double_as_longlong(-expected)) inv[s] = -1;
        }
        if (s < 128) phi[s] = code_phi(code, s);
    }
}
template <typename Real>
void run_code_table_probe(int f, double llr_cap, int group) {
    const auto q = sector_detail::make_quantization<std::int8_t>(f, llr_cap, 0.0, 1.0, 0.0);
    const auto table = sector_detail::make_sector_phi_table(f, q.cap, group);
    Buffer<sector_detail::SectorPhiTable> device_table;
    device_table.upload(&table, 1, nullptr);
    Buffer<int> phi, inv;
    phi.reserve(128);
    inv.reserve(std::size_t(table.domain) + 1);
    CodeInterface<Real> code;
    code.table = device_table.data();
    code.scale = Real(1 << f);
    code.step = Real(1) / code.scale;
    code_table_probe_kernel<Real><<<256, 256>>>(code, table.domain, phi.data(), inv.data());
    check(cudaGetLastError(), "code table probe launch");
    std::vector<int> got_phi(128), got_inv(std::size_t(table.domain) + 1);
    phi.download(got_phi.data(), got_phi.size(), nullptr);
    inv.download(got_inv.data(), got_inv.size(), nullptr);
    check(cudaDeviceSynchronize(), "code table probe join");
    for (int k = 0; k < 128; ++k)
        if (got_phi[std::size_t(k)] != table.phi[k])
            throw std::runtime_error("device Phi differs at code " + std::to_string(k) + " f" + std::to_string(f));
    for (std::int32_t s = 0; s <= table.domain; ++s)
        if (got_inv[std::size_t(s)] != table.inv(s) || table.inv(s) != table.inv_ref(s))
            throw std::runtime_error("device Inv differs at sum " + std::to_string(s) + " f" + std::to_string(f) +
                                     " cap" + std::to_string(llr_cap) + " group" + std::to_string(group));
}
// Rows of `parents` bytes as the kernels' bit rows (row_words).
inline std::vector<unsigned> packed_rows(const std::vector<std::uint8_t>& bytes, int parents) {
    const std::size_t rows=bytes.size()/std::size_t(parents),words=row_words(parents);
    std::vector<unsigned> out(rows*words);
    for(std::size_t row=0;row<rows;++row)
        for(int j=0;j<parents;++j)out[row*words+std::size_t(j>>5)]|=unsigned(bytes[row*std::size_t(parents)+std::size_t(j)]!=0)<<(j&31);
    return out;
}
// cheaper()'s content tie on the batch-one task's block-wide scan and the 128-thread task's steps, against the
// host's lexicographic order: each row pair ties on cost, so the bits alone decide.
template <int Width>
__global__ void tie_scan_probe_kernel(int parents, const unsigned *rows, int pairs, int *answers) {
    Plan<float> p{};
    p.parents = parents;
    const SectorResult incumbent(SectorRoute::Threshold, true, 0, 0, 1.0);
    for (int pair = 0; pair < pairs; ++pair) {
        const auto *bits = rows + std::size_t(2 * pair) * row_words(parents);
        const bool before = cheaper<SectorTaskGroup<Width>>(p, bits, bits + row_words(parents), 1.0, false, incumbent);
        if (threadIdx.x == 0) answers[pair] = before;
    }
}
// consider() on an equal-cost, differing-content candidate that comes first: every lane must take the same
// decision before any lane copies the candidate over the incumbent, so `best` ends as the candidate row and every
// lane passes the copy's barrier (a split decision leaves stale words or hangs the task). Zero priors tie every
// cost. `answers[pair]` is whether `best` holds the candidate afterwards.
template <int Width>
__global__ void consider_tie_probe_kernel(int parents, const unsigned *rows, int pairs, const double *lambda,
                                          unsigned *best, int *answers) {
    using Group = SectorTaskGroup<Width>;
    Plan<float> p{};
    p.parents = parents;
    p.lambda = lambda;
    const int words = int(row_words(parents));
    for (int pair = 0; pair < pairs; ++pair) {
        const auto *bits = rows + std::size_t(2 * pair) * words, *incumbent = bits + words;
        SectorResult result(SectorRoute::Threshold, true, 0, 0, 0.0);
        for (int w = Group::rank(); w < words; w += Width) best[w] = incumbent[w];
        Group::sync();
        consider<Group>(p, bits, best, result, SectorRoute::Lift, 0, 0);
        bool same = true;
        for (int w = Group::rank(); w < words; w += Width) same &= best[w] == bits[w];
        same = Group::all(same);
        if (Group::rank() == 0) answers[pair] = same;
        Group::sync();
    }
}
inline void run_tie_scan_probe(int parents) {
    std::vector<std::uint8_t> rows;
    std::vector<int> expected;
    std::uint32_t state = 12345U + std::uint32_t(parents);
    const auto bit = [&] { return std::uint8_t((state = state * 1664525U + 1013904223U) >> 31); };
    std::vector<std::uint8_t> a(static_cast<std::size_t>(parents));
    for (const int first : {-1, 0, 3, 127, 128, 511, 512, 2047, 2048, parents - 1})
        for (const int direction : {0, 1}) {
            if (first >= parents) continue;
            for (auto &value : a) value = bit();
            auto b = a;
            if (first >= 0) {
                // The first difference points one way, and every later bit the other.
                a[std::size_t(first)] = std::uint8_t(direction);
                b[std::size_t(first)] = std::uint8_t(1 - direction);
                for (int j = first + 1; j < parents; ++j) {
                    a[std::size_t(j)] = std::uint8_t(1 - direction);
                    b[std::size_t(j)] = std::uint8_t(direction);
                }
            }
            rows.insert(rows.end(), a.begin(), a.end());
            rows.insert(rows.end(), b.begin(), b.end());
            expected.push_back(std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end()));
        }
    const auto packed = packed_rows(rows, parents);
    Buffer<unsigned> device_rows;
    device_rows.upload(packed.data(), packed.size(), nullptr);
    Buffer<int> answers;
    answers.reserve(expected.size());
    const auto compare = [&](auto kernel, int width) {
        kernel<<<1, width>>>(parents, device_rows.data(), int(expected.size()), answers.data());
        check(cudaGetLastError(), "tie scan probe launch");
        std::vector<int> got(expected.size());
        answers.download(got.data(), got.size(), nullptr);
        check(cudaDeviceSynchronize(), "tie scan probe join");
        if (got != expected)
            throw std::runtime_error("content tie differs at width " + std::to_string(width) + ", " +
                                     std::to_string(parents) + " parents");
    };
    compare(tie_scan_probe_kernel<512>, 512);
    compare(tie_scan_probe_kernel<128>, 128);
    // The cluster form: four 512-thread CTAs, where the device and this image take clusters (a pre-9.0 image has
    // no cluster code, and its owners take no cluster task).
    int device = 0;
    check(cudaGetDevice(&device), "tie probe device");
    const bool clusters = cluster_image((const void *)tie_scan_probe_kernel<2048>, device);
    const auto cluster = [&](auto kernel, auto... arguments) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(4);
        config.blockDim = dim3(512);
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim.x = 4;
        attribute.val.clusterDim.y = attribute.val.clusterDim.z = 1;
        config.attrs = &attribute;
        config.numAttrs = 1;
        check(cudaLaunchKernelEx(&config, kernel, arguments...), "cluster tie probe launch");
    };
    if (clusters) {
        cluster(tie_scan_probe_kernel<2048>, parents, (const unsigned *)device_rows.data(), int(expected.size()),
                answers.data());
        std::vector<int> got(expected.size());
        answers.download(got.data(), got.size(), nullptr);
        check(cudaDeviceSynchronize(), "cluster tie scan probe join");
        if (got != expected)
            throw std::runtime_error("content tie differs at width 2048, " + std::to_string(parents) + " parents");
    }
    // consider() over the pairs whose first row comes first: the candidate must replace the incumbent at every width.
    std::vector<std::uint8_t> winners;
    for (std::size_t pair = 0; pair < expected.size(); ++pair)
        if (expected[pair])
            winners.insert(winners.end(), rows.begin() + std::ptrdiff_t(2 * pair * std::size_t(parents)),
                           rows.begin() + std::ptrdiff_t((2 * pair + 2) * std::size_t(parents)));
    const int pairs = int(winners.size() / (2 * std::size_t(parents)));
    if (!pairs) return;
    const auto packed_winners = packed_rows(winners, parents);
    Buffer<unsigned> device_winners, best;
    device_winners.upload(packed_winners.data(), packed_winners.size(), nullptr);
    best.reserve(row_words(parents));
    const std::vector<double> zero(static_cast<std::size_t>(parents));
    Buffer<double> lambda;
    lambda.upload(zero.data(), zero.size(), nullptr);
    Buffer<int> replaced;
    replaced.reserve(std::size_t(pairs));
    const auto expect_replaced = [&](int width) {
        check(cudaGetLastError(), "consider tie probe launch");
        std::vector<int> got(static_cast<std::size_t>(pairs));
        replaced.download(got.data(), got.size(), nullptr);
        check(cudaDeviceSynchronize(), "consider tie probe join");
        for (int value : got)
            if (value != 1)
                throw std::runtime_error("an equal-cost earlier candidate did not replace the incumbent at width " +
                                         std::to_string(width) + ", " + std::to_string(parents) + " parents");
    };
    for (int repeat = 0; repeat < 8; ++repeat) {
        consider_tie_probe_kernel<128><<<1, 128>>>(parents, device_winners.data(), pairs, lambda.data(), best.data(),
                                                   replaced.data());
        expect_replaced(128);
        consider_tie_probe_kernel<512><<<1, 512>>>(parents, device_winners.data(), pairs, lambda.data(), best.data(),
                                                   replaced.data());
        expect_replaced(512);
        if (!clusters) continue;
        cluster(consider_tie_probe_kernel<2048>, parents, (const unsigned *)device_winners.data(), pairs,
                (const double *)lambda.data(), best.data(), replaced.data());
        expect_replaced(2048);
    }
}
