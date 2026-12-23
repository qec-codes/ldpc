#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include "bp.hpp"
#include "ldpc.hpp"
#include "osd.hpp"
#include "gf2codes.hpp"

using namespace std;

TEST(OsdDecoder, rep_code_test1){

    auto rep_code = ldpc::gf2codes::rep_code<ldpc::bp::BpEntry>(3);
    auto error = vector<uint8_t>{0, 0, 1};
    auto syndrome = rep_code.mulvec(error);
    auto error_channel = vector<double>{0.1,0.1,0.1};
    auto lbr = vector<double>{0, 0, 0};
    auto decoder = ldpc::osd::OsdDecoder(rep_code,ldpc::osd::OSD_0,0,error_channel);
    auto decoding = decoder.decode(syndrome,lbr);
    auto syndrome2 = rep_code.mulvec(decoding);
    ASSERT_TRUE(syndrome2 == syndrome);

}

TEST(OsdDecoder, ring_code_test1){

    auto rep_code = ldpc::gf2codes::ring_code<ldpc::bp::BpEntry>(3);
    auto error = vector<uint8_t>{0, 0, 1};
    auto syndrome = rep_code.mulvec(error);
    auto error_channel = vector<double>{0.1,0.1,0.1};
    auto lbr = vector<double>{0, 0, 0};
    auto decoder = ldpc::osd::OsdDecoder(rep_code,ldpc::osd::OSD_0,0,error_channel);
    auto decoding = decoder.decode(syndrome,lbr);
    auto syndrome2 = rep_code.mulvec(decoding);
    ASSERT_TRUE(syndrome2 == syndrome);

}

TEST(OsdDecoder, PrintsCorrectly) {
    auto pcm = ldpc::bp::BpSparse(4, 4);
    
    for(int i = 0; i<4; i++) pcm.insert_entry(i, i);
    pcm.insert_entry(1, 0);
    pcm.insert_entry(2, 0);

    // ldpc::sparse_matrix_util::print_sparse_matrix(pcm);

    auto error = vector<uint8_t>{0, 1, 1, 1};
    auto error_channel = vector<double>{0.1,0.1,0.1,0.1};
    auto syndrome = pcm.mulvec(error);

    // cout<<endl;
    // ldpc::sparse_matrix_util::print_vector(syndrome);

    // cout<<endl;

    auto lbr = vector<double>{0, 0, 0, 0};
    for(int i = 0; i<4; i++) lbr[i] = log((1-error_channel[i])/(error_channel[i]));
    auto osdD = new ldpc::osd::OsdDecoder(pcm,ldpc::osd::OSD_0,0,error_channel);
    auto decoding = osdD->decode(syndrome, lbr);
    auto syndrome2 = pcm.mulvec(decoding);

    // cout<<endl;
    // ldpc::sparse_matrix_util::print_vector(syndrome2);

    ASSERT_TRUE(syndrome == syndrome2);


    auto LU = ldpc::gf2sparse_linalg::RowReduce(pcm);
    LU.rref(false,true);
    LU.lu_solve(syndrome);

    auto syndrome3 = pcm.mulvec(decoding);

    // ldpc::sparse_matrix_util::print_vector(syndrome3);
    // ldpc::sparse_matrix_util::print_vector(LU.rows);

    auto LUpcm = LU.L.matmul(LU.U);

    // ldpc::sparse_matrix_util::print_sparse_matrix(LUpcm);

    // cout<<endl;

    // ldpc::sparse_matrix_util::print_sparse_matrix(LU.L);
    // cout<<endl;
    // ldpc::sparse_matrix_util::print_sparse_matrix(LU.U);

    ASSERT_TRUE(syndrome == syndrome3);


    delete osdD;

}


TEST(OsdDecoder, ExactFastPathsMatchSparseLu) {
    // random matrices (some rank deficient), tied and distinct log-likelihood ratios, solvable and
    // unsolvable syndromes: the exact fast paths and the sparse LU path give the same decodings
    std::mt19937 rng(2024);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int trial = 0; trial < 300; trial++) {
        int m = 2 + static_cast<int>(rng() % 20);
        int n = m + 1 + static_cast<int>(rng() % 50);
        double density = 0.05 + 0.4 * uniform(rng);
        ldpc::bp::BpSparse pcm(m, n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (uniform(rng) < density) pcm.insert_entry(i, j);
        if (trial % 3 == 0) {  // a dependent row
            for (auto &e: pcm.iterate_row(0)) pcm.insert_entry(m - 1, e.col_index);
        }
        vector<double> channel(n);
        for (auto &p: channel) p = trial % 2 ? 0.01 + 0.2 * uniform(rng) : 0.05;
        vector<uint8_t> error(n), syndrome;
        for (auto &e: error) e = uniform(rng) < 0.15;
        if (trial % 5 == 4) {
            syndrome.resize(m);  // possibly unsolvable
            for (auto &s: syndrome) s = rng() % 2;
        } else {
            syndrome = pcm.mulvec(error);
        }
        vector<double> llrs(n);
        for (auto &l: llrs) l = trial % 4 == 0 ? std::floor(4 * uniform(rng)) : 10 * uniform(rng) - 3;

        const int k = ldpc::osd::OsdDecoder(pcm, ldpc::osd::OSD_0, 0, channel).k;
        for (auto [method, order]: vector<pair<ldpc::osd::OsdMethod, int>>{
                {ldpc::osd::OSD_0, 0}, {ldpc::osd::OSD_0, 2}, {ldpc::osd::COMBINATION_SWEEP, 1},
                {ldpc::osd::COMBINATION_SWEEP, 4}, {ldpc::osd::EXHAUSTIVE, 1}, {ldpc::osd::EXHAUSTIVE, 2},
                {ldpc::osd::EXHAUSTIVE, 4}, {ldpc::osd::EXHAUSTIVE, 7}}) {
            if (order > k) continue;  // osd_setup writes out of bounds then (issue #111)
            ldpc::osd::OsdDecoder fast(pcm, method, order, channel);
            ldpc::osd::OsdDecoder slow(pcm, method, order, channel);
            slow.exact_fast_paths = false;
            // the sparse LU path with candidate strings built on first use
            ldpc::osd::OsdDecoder deferred(pcm, ldpc::osd::OSD_OFF, 0, channel);
            deferred.osd_method = method;
            deferred.osd_order = order;
            deferred.defer_candidate_strings = true;
            deferred.osd_setup();
            ASSERT_TRUE(deferred.osd_candidate_strings.empty());
            deferred.exact_fast_paths = false;
            auto fast_decoding = fast.decode(syndrome, llrs);
            auto slow_decoding = slow.decode(syndrome, llrs);
            auto deferred_decoding = deferred.decode(syndrome, llrs);
            ASSERT_EQ(fast_decoding, slow_decoding) << "trial " << trial << " order " << order;
            ASSERT_EQ(fast.osd0_decoding, slow.osd0_decoding) << "trial " << trial;
            ASSERT_EQ(fast.osdw_decoding, slow.osdw_decoding) << "trial " << trial;
            ASSERT_EQ(deferred_decoding, slow_decoding) << "trial " << trial << " order " << order;
            // the matrix declared too large for the bit-packed elimination: the sparse LU path is taken,
            // for the rank in osd_setup as well as for the decodings
            ldpc::osd::OsdDecoder bounded(pcm, ldpc::osd::OSD_OFF, 0, channel);
            bounded.exact_osd.max_state_bytes = 0;
            bounded.osd_method = method;
            bounded.osd_order = order;
            bounded.defer_candidate_strings = true;
            bounded.osd_setup();
            ASSERT_EQ(bounded.k, fast.k) << "trial " << trial;
            auto bounded_decoding = bounded.decode(syndrome, llrs);
            ASSERT_EQ(bounded_decoding, fast_decoding) << "trial " << trial << " order " << order;
            ASSERT_EQ(bounded.osd0_decoding, fast.osd0_decoding) << "trial " << trial;
            ASSERT_EQ(deferred.osd_candidate_strings, slow.osd_candidate_strings) << "trial " << trial;
        }
    }
}

TEST(OsdDecoder, ExactFastPathsMatchSparseLuOnTallMatrix) {
    // more than 4096 rows, so the word masks of the exact fast paths take several words; the matrix is
    // block diagonal, which keeps the sparse LU small, and some blocks are rank deficient
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const int blocks = 69, block_m = 60, block_n = 80;
    ldpc::bp::BpSparse pcm(blocks * block_m, blocks * block_n);
    for (int b = 0; b < blocks; b++) {
        for (int j = 0; j < block_n; j++) {
            if (b % 7 == 3 && j % 2) continue;
            for (int i = 0; i < 3; i++) pcm.insert_entry(b * block_m + static_cast<int>(rng() % block_m), b * block_n + j);
        }
    }
    const int n = pcm.n;
    vector<double> channel(n);
    for (auto &p: channel) p = 0.01 + 0.1 * uniform(rng);
    for (auto [method, order]: vector<pair<ldpc::osd::OsdMethod, int>>{
            {ldpc::osd::OSD_0, 0}, {ldpc::osd::COMBINATION_SWEEP, 3}, {ldpc::osd::EXHAUSTIVE, 3}}) {
        ldpc::osd::OsdDecoder fast(pcm, method, order, channel);
        ldpc::osd::OsdDecoder slow(pcm, method, order, channel);
        slow.exact_fast_paths = false;
        for (int shot = 0; shot < 3; shot++) {
            vector<uint8_t> error(n);
            for (auto &e: error) e = uniform(rng) < 0.02;
            vector<uint8_t> syndrome = pcm.mulvec(error);
            vector<double> llrs(n);
            for (auto &l: llrs) l = 10 * uniform(rng) - 2;
            fast.decode(syndrome, llrs);
            ASSERT_TRUE(fast.exact_decode(syndrome)) << "shot " << shot; // the fast path applies
            slow.decode(syndrome, llrs);
            ASSERT_EQ(fast.osd0_decoding, slow.osd0_decoding) << "shot " << shot << " order " << order;
            ASSERT_EQ(fast.osdw_decoding, slow.osdw_decoding) << "shot " << shot << " order " << order;
        }
    }
}

TEST(OsdDecoder, AllZeroSyndrome) {
    auto pcm = ldpc::bp::BpSparse(4, 4);
    for(int i = 0; i<4; i++) pcm.insert_entry(i, i);
    pcm.insert_entry(1, 0);
    pcm.insert_entry(2, 0);

    auto error = vector<uint8_t>{0, 1, 1, 1};
    auto syndrome = vector<uint8_t>{0, 0, 0, 0};
    auto error_channel = vector<double>{0.1,0.1,0.1,0.1};
    auto lbr = vector<double>{0, 0, 0, 0};
    for(int i = 0; i<4; i++) lbr[i] = log((1-error_channel[i])/(error_channel[i]));
    auto osdD = new ldpc::osd::OsdDecoder(pcm,ldpc::osd::OSD_0,0,error_channel);
    auto decoding = osdD->decode(syndrome, lbr);
    for(int i = 0; i<4; i++) ASSERT_EQ(decoding[i], 0);
    delete osdD;
}


TEST(OsdDecoder, VariedErrorChannel) {
    auto pcm = ldpc::bp::BpSparse(4, 4);
    for(int i = 0; i<4; i++) pcm.insert_entry(i, i);
    pcm.insert_entry(1, 0);
    pcm.insert_entry(2, 0);

    auto error = vector<uint8_t>{0, 1, 1, 1};
    auto syndrome = vector<uint8_t>{0, 0, 0, 0};
    auto error_channel = vector<double>{0.1,0.2,0.3,0.4};
    auto lbr = vector<double>{0, 0, 0, 0};
    for(int i = 0; i<4; i++) lbr[i] = log((1-error_channel[i])/(error_channel[i]));
    auto osdD = new ldpc::osd::OsdDecoder(pcm,ldpc::osd::OSD_0,0,error_channel);
    auto decoding = osdD->decode(syndrome, lbr);
    auto syndrome2 = vector<uint8_t>{0, 0, 0, 0};
    pcm.mulvec(decoding, syndrome2);
    for(int i = 0; i<4; i++) ASSERT_EQ(syndrome[i], syndrome2[i]);
    delete osdD;

}

TEST(OsdDecoder, VariedErrorChannelLargerMatrix) {
    auto pcm = ldpc::bp::BpSparse(3, 5);
    pcm.insert_entry(0, 0);
    pcm.insert_entry(0, 1);
    pcm.insert_entry(1, 0);
    pcm.insert_entry(1, 2);
    pcm.insert_entry(1, 3);
    pcm.insert_entry(2, 1);
    pcm.insert_entry(2, 2);
    pcm.insert_entry(2, 4);

    auto error = vector<uint8_t>{1, 0, 1, 0, 1};
    auto syndrome = vector<uint8_t>{0, 0, 0};
    auto error_channel = vector<double>{0.1,0.2,0.3,0.4,0.5};
    auto lbr = vector<double>{0, 0, 0, 0, 0};
    for(int i = 0; i<5; i++) lbr[i] = log((1-error_channel[i])/(error_channel[i]));
    auto osdD = new ldpc::osd::OsdDecoder(pcm,ldpc::osd::OSD_0,0,error_channel);
    auto decoding = osdD->decode(syndrome, lbr);
    auto syndrome2 = vector<uint8_t>{0, 0, 0};
    pcm.mulvec(decoding, syndrome2);
    for(int i = 0; i<3; i++) ASSERT_EQ(syndrome[i], syndrome2[i]);


    delete osdD;
}


TEST(OsdDecoder, DecodeHammingCode) {
    auto pcm = ldpc::bp::BpSparse(3, 7);

    // Set up the Hamming parity check matrix
    pcm.insert_entry(0, 3); pcm.insert_entry(0, 4); pcm.insert_entry(0, 5); pcm.insert_entry(0, 6);
    pcm.insert_entry(1, 1); pcm.insert_entry(1, 2); pcm.insert_entry(1, 5); pcm.insert_entry(1, 6);
    pcm.insert_entry(2, 0); pcm.insert_entry(2, 2); pcm.insert_entry(2, 4); pcm.insert_entry(2, 6);

    // ldpc::sparse_matrix_util::print_sparse_matrix(pcm);

    // Create a received codeword with a single-bit error
    auto error = vector<uint8_t>{0, 1, 0, 1, 0, 1, 1};
    auto syndrome = vector<uint8_t>{0, 0, 0};
    pcm.mulvec(error, syndrome);

    // ldpc::sparse_matrix_util::print_vector(syndrome);

    // Create a vector of log-likelihood ratios for the received codeword
    auto error_channel = vector<double>{0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
    auto lbr = vector<double>(7);
    for (int i = 0; i < 7; i++) {
        lbr[i] = log((1 - error_channel[i]) / error_channel[i]);
    }

    // Decode the received codeword
    auto osdD = new ldpc::osd::OsdDecoder(pcm, ldpc::osd::OSD_OFF, 0, error_channel);

    osdD->osd_method = ldpc::osd::OSD_0;
    osdD->osd_order = 4;
    osdD->osd_setup();

    ASSERT_EQ(osdD->osd_candidate_strings.size(), 0);


    osdD->osd_method = ldpc::osd::EXHAUSTIVE;
    osdD->osd_order = 4;
    osdD->osd_setup();

    ASSERT_EQ(osdD->osd_candidate_strings.size(), 16-1);

    osdD->osd_method = ldpc::osd::COMBINATION_SWEEP;
    osdD->osd_order = 4;
    osdD->osd_setup();

    ASSERT_EQ(osdD->osd_candidate_strings.size(), 10);


    auto decoding = osdD->decode(syndrome, lbr);

    // Verify that the decoded codeword is valid by computing the syndrome
    auto syndrome2 = vector<uint8_t>{0, 0, 0};
    pcm.mulvec(decoding, syndrome2);
    // ldpc::sparse_matrix_util::print_vector(decoding);
    for (int i = 0; i < 3; i++) {
        ASSERT_EQ(syndrome[i], syndrome2[i]);
    }

    delete osdD;
}

TEST(OsdDecoder, ColumnSortMatchesQsort) {
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> normal(2.0, 4.0);
    std::vector<double> tied_values = {-0.0, 0.0, 1.5, -1.5, 3.0, -INFINITY, INFINITY, 1e-310, -1e-310};
    for (int N: {1, 2, 3, 17, 128, 129, 300, 1000, 5000}) {
        for (int trial = 0; trial < 20; trial++) {
            for (int tied = 0; tied < 2; tied++) {
                std::vector<double> values(N);
                for (auto &v: values) {
                    v = tied ? tied_values[rng() % tied_values.size()] * (1 + int(rng() % 3)) : normal(rng);
                }
                if (tied && N >= 2) {
                    values[0] = -0.0;
                    values[N - 1] = 0.0;
                }
                auto sorted_values = values;
                std::sort(sorted_values.begin(), sorted_values.end());
                bool has_ties = std::adjacent_find(sorted_values.begin(), sorted_values.end()) != sorted_values.end();
                ASSERT_EQ(has_ties, tied && N >= 2);

                std::vector<int> by_qsort(N), by_sort(N), by_value_then_index(N), expected(N);
                ldpc::sort::soft_decision_col_qsort(values, by_qsort, N);
                ldpc::sort::soft_decision_col_sort(values, by_sort, N);
                ASSERT_TRUE(ldpc::sort::sort_by_value_then_index(values, by_value_then_index, N));
                for (int i = 0; i < N; i++) expected[i] = i;
                std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return values[a] < values[b]; });

                // The dispatcher always reproduces qsort; sorting by (value, index) does so without ties,
                // and with ties where qsort is stable (glibc).
                ASSERT_EQ(by_sort, by_qsort);
                ASSERT_EQ(by_value_then_index, expected);
                if (!has_ties || ldpc::sort::QSORT_IS_STABLE) ASSERT_EQ(by_value_then_index, by_qsort);

                // NaN falls back to qsort.
                values[rng() % N] = NAN;
                ldpc::sort::soft_decision_col_qsort(values, by_qsort, N);
                ldpc::sort::soft_decision_col_sort(values, by_sort, N);
                ASSERT_EQ(by_sort, by_qsort);
                ASSERT_FALSE(ldpc::sort::sort_by_value_then_index(values, by_value_then_index, N));
            }
        }
    }
}

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}