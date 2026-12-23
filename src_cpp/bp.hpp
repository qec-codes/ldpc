#ifndef BP_H
#define BP_H

#include <utility>
#include <vector>
#include <memory>
#include <iterator>
#include <cmath>
#include <limits>
#include <cstring>
#include <random>
#include <chrono>
#include <stdexcept> // required for std::runtime_error
#include <set>

#include "math.h"
#include "sparse_matrix_base.hpp"
#include "gf2sparse.hpp"
#include "rng.hpp"
#include "bp_min_sum.hpp"

namespace ldpc {
    namespace bp {

        enum BpMethod {
            PRODUCT_SUM = 0,
            MINIMUM_SUM = 1
        };

        enum BpSchedule {
            SERIAL = 0,
            PARALLEL = 1,
            SERIAL_RELATIVE = 2
        };

        enum BpInputType {
            SYNDROME = 0,
            RECEIVED_VECTOR = 1,
            AUTO = 2
        };

        const std::vector<int> NULL_INT_VECTOR = {};

        class BpEntry : public ldpc::sparse_matrix_base::EntryBase<BpEntry> {
        public:
            double bit_to_check_msg = 0.0;
            double check_to_bit_msg = 0.0;

            ~BpEntry() = default;
        };
        using BpSparse = ldpc::gf2sparse::GF2Sparse<BpEntry>;

        class BpDecoder {
            // TODO properties should be private and only accessible via getters and setters
        public:
            BpSparse &pcm;
            std::vector<double> channel_probabilities;
            int check_count;
            int bit_count;
            int maximum_iterations;
            BpMethod bp_method;
            BpSchedule schedule;
            BpInputType bp_input_type;
            double ms_scaling_factor;
            std::vector<uint8_t> decoding;
            std::vector<uint8_t> candidate_syndrome;

            std::vector<double> log_prob_ratios;
            std::vector<double> initial_log_prob_ratios;
            std::vector<double> soft_syndrome;
            std::vector<int> serial_schedule_order;
            int iterations;
            int omp_thread_count;
            bool converge;
            int random_schedule_seed;
            bool random_serial_schedule;
            ldpc::rng::RandomListShuffle<int> rng_list_shuffle;
            MinSumLayout min_sum_layout; // flat copy of the matrix used by the minimum-sum kernels

            BpDecoder(
                    BpSparse &parity_check_matrix,
                    std::vector<double> channel_probabilities,
                    int maximum_iterations = 0,
                    BpMethod bp_method = PRODUCT_SUM,
                    BpSchedule schedule = PARALLEL,
                    double min_sum_scaling_factor = 0.625,
                    int omp_threads = 1,
                    const std::vector<int> &serial_schedule = NULL_INT_VECTOR,
                    int random_schedule_seed = 0,
                    bool random_serial_schedule = false,
                    BpInputType bp_input_type = AUTO) :
                    pcm(parity_check_matrix), channel_probabilities(std::move(channel_probabilities)),
                    check_count(pcm.m), bit_count(pcm.n), maximum_iterations(maximum_iterations), bp_method(bp_method),
                    schedule(schedule), ms_scaling_factor(min_sum_scaling_factor),
                    iterations(0) //the parity check matrix is passed in by reference
            {

                this->initial_log_prob_ratios.resize(bit_count);
                this->log_prob_ratios.resize(bit_count);
                this->candidate_syndrome.resize(check_count);
                this->decoding.resize(bit_count);
                this->converge = 0;
                this->omp_thread_count = omp_threads;
                this->random_schedule_seed = random_schedule_seed;
                this->random_serial_schedule = random_serial_schedule;
                this->bp_input_type = bp_input_type;


                if (this->channel_probabilities.size() != this->bit_count) {
                    throw std::runtime_error(
                            "Channel probabilities vector must have length equal to the number of bits");
                }
                if (serial_schedule != NULL_INT_VECTOR) {
                    this->serial_schedule_order = serial_schedule;
                    if (this->random_serial_schedule) {
                        throw std::runtime_error("Random schedule cannot be used with a fixed serial schedule. Set `random_serial_schedule` input parameter to false.");
                    }
                } else if (this->random_serial_schedule) {
                    this->serial_schedule_order.resize(bit_count);
                    for (int i = 0; i < bit_count; i++) {
                        this->serial_schedule_order[i] = i;
                    }
                    this->rng_list_shuffle.seed(this->random_schedule_seed);
                }
                else {
                    this->serial_schedule_order.resize(bit_count);
                    for (int i = 0; i < bit_count; i++) {
                        this->serial_schedule_order[i] = i;
                    }
                }

                //Initialise OMP thread pool
                // this->omp_thread_count = omp_threads;
                // this->set_omp_thread_count(this->omp_thread_count);
            }

            ~BpDecoder() = default;

            void set_omp_thread_count(int count) {
                this->omp_thread_count = count;
                // omp_set_num_threads(this->omp_thread_count);
                // NotImplemented
            }

            void set_random_schedule_seed(int seed) {
                this->random_schedule_seed = seed;
                this->rng_list_shuffle.seed(seed);
            }

            void initialise_log_domain_bp() {
                // initialise BP
                for (int i = 0; i < this->bit_count; i++) {
                    this->initial_log_prob_ratios[i] = std::log(
                            (1 - this->channel_probabilities[i]) / this->channel_probabilities[i]);

                    for (auto &e: this->pcm.iterate_column(i)) {
                        e.bit_to_check_msg = this->initial_log_prob_ratios[i];
                    }
                }
            }

            std::vector<uint8_t> decode(std::vector<uint8_t> &input_vector) {


                if ((this->bp_input_type == AUTO && input_vector.size() == this->bit_count) ||
                    this->bp_input_type == RECEIVED_VECTOR) {
                    auto syndrome = pcm.mulvec(input_vector);
                    std::vector<uint8_t> rv_decoding;
                    if (schedule == PARALLEL) {
                        rv_decoding = bp_decode_parallel(syndrome);
                    } else if (schedule == SERIAL || schedule == SERIAL_RELATIVE) {
                        rv_decoding = bp_decode_serial(syndrome);
                    } else {
                        throw std::runtime_error("Invalid BP schedule");
                    }

                    for (int i = 0; i < this->bit_count; i++) {
                        this->decoding[i] = rv_decoding[i] ^ input_vector[i];
                    }

                    return this->decoding;

                }


                if (schedule == PARALLEL) {
                    return bp_decode_parallel(input_vector);
                }
                if (schedule == SERIAL || schedule == SERIAL_RELATIVE) {
                    return bp_decode_serial(input_vector);
                } else { throw std::runtime_error("Invalid BP schedule"); }

            }

            std::vector<uint8_t> &bp_decode_parallel(std::vector<uint8_t> &syndrome) {

                if (this->bp_method == MINIMUM_SUM) {
                    return this->min_sum_decode_parallel(syndrome);
                }

                this->converge = 0;

                this->initialise_log_domain_bp();

                //main interation loop
                for (int it = 1; it <= this->maximum_iterations; it++) {

                    if (this->bp_method == PRODUCT_SUM) {
                        for (int i = 0; i < this->check_count; i++) {
                            this->candidate_syndrome[i] = 0;

                            double temp = 1.0;
                            for (auto &e: this->pcm.iterate_row(i)) {
                                e.check_to_bit_msg = temp;
                                temp *= std::tanh(e.bit_to_check_msg / 2);
                            }

                            temp = 1;
                            for (auto &e: this->pcm.reverse_iterate_row(i)) {
                                e.check_to_bit_msg *= temp;
                                int message_sign = syndrome[i] != 0u ? -1.0 : 1.0;
                                e.check_to_bit_msg =
                                        message_sign * std::log((1 + e.check_to_bit_msg) / (1 - e.check_to_bit_msg));
                                temp *= std::tanh(e.bit_to_check_msg / 2);
                            }
                        }
                    } else if (this->bp_method == MINIMUM_SUM) {

                        double alpha;
                        if(this->ms_scaling_factor == 0.0) {
                            alpha = 1.0 - std::pow(2.0, -1.0*it);
                        }
                        else {
                            alpha = this->ms_scaling_factor;
                        }

                        //check to bit updates
                        for (int i = 0; i < check_count; i++) {

                            this->candidate_syndrome[i] = 0;
                            int total_sgn = 0;
                            int sgn = 0;
                            total_sgn = syndrome[i];
                            double temp = std::numeric_limits<double>::max();

                            for (auto &e: this->pcm.iterate_row(i)) {
                                if (e.bit_to_check_msg <= 0) {
                                    total_sgn += 1;
                                }
                                e.check_to_bit_msg = temp;
                                double abs_bit_to_check_msg = std::abs(e.bit_to_check_msg);
                                if (abs_bit_to_check_msg < temp) {
                                    temp = abs_bit_to_check_msg;
                                }
                            }

                            temp = std::numeric_limits<double>::max();
                            for (auto &e: this->pcm.reverse_iterate_row(i)) {
                                sgn = total_sgn;
                                if (e.bit_to_check_msg <= 0) {
                                    sgn += 1;
                                }
                                if (temp < e.check_to_bit_msg) {
                                    e.check_to_bit_msg = temp;
                                }

                                int message_sign = (sgn % 2 == 0) ? 1.0 : -1.0;
                                
                                e.check_to_bit_msg *= message_sign * alpha;

                                
                                double abs_bit_to_check_msg = std::abs(e.bit_to_check_msg);
                                if (abs_bit_to_check_msg < temp) {
                                    temp = abs_bit_to_check_msg;
                                }

                            }

                        }
                    }


                    //compute log probability ratios
                    for (int i = 0; i < this->bit_count; i++) {
                        double temp = initial_log_prob_ratios[i];
                        for (auto &e: this->pcm.iterate_column(i)) {
                            e.bit_to_check_msg = temp;
                            temp += e.check_to_bit_msg;
                            // if(isnan(temp)) temp = e.bit_to_check_msg;


                        }

                        //make hard decision on basis of log probability ratio for bit i
                        this->log_prob_ratios[i] = temp;
                        // if(isnan(log_prob_ratios[i])) log_prob_ratios[i] = initial_log_prob_ratios[i];
                        if (temp <= 0) {
                            this->decoding[i] = 1;
                            for (auto &e: this->pcm.iterate_column(i)) {
                                this->candidate_syndrome[e.row_index] ^= 1;
                            }
                        } else {
                            this->decoding[i] = 0;
                        }
                    }

                    if (std::equal(candidate_syndrome.begin(), candidate_syndrome.end(), syndrome.begin())) {
                        this->converge = true;
                    }

                    this->iterations = it;

                    if (this->converge) {
                        return this->decoding;
                    }


                    //compute bit to check update
                    for (int i = 0; i < bit_count; i++) {
                        double temp = 0;
                        for (auto &e: this->pcm.reverse_iterate_column(i)) {
                            e.bit_to_check_msg += temp;
                            temp += e.check_to_bit_msg;
                        }
                    }

                }


                return this->decoding;

            }

            std::vector<uint8_t> &bp_decode_single_scan(std::vector<uint8_t> &syndrome) {

                converge = 0;
                int CONVERGED = 0;

                std::vector<double> log_prob_ratios_old;
                log_prob_ratios_old.resize(bit_count);

                for (int i = 0; i < bit_count; i++) {
                    this->initial_log_prob_ratios[i] = std::log(
                            (1 - this->channel_probabilities[i]) / this->channel_probabilities[i]);
                    this->log_prob_ratios[i] = this->initial_log_prob_ratios[i];

                }

                // initialise_log_domain_bp();

                //main interation loop
                for (int it = 1; it <= maximum_iterations; it++) {

                    if (CONVERGED != 0) {
                        continue;
                    }

                    // std::fill(candidate_syndrome.begin(), candidate_syndrome.end(), 0);

                    log_prob_ratios_old = this->log_prob_ratios;

                    if (it != 1) {
                        this->log_prob_ratios = this->initial_log_prob_ratios;
                    }

                    //check to bit updates
                    for (int i = 0; i < check_count; i++) {

                        this->candidate_syndrome[i] = 0;

                        int total_sgn = 0;
                        int sgn = 0;
                        total_sgn = syndrome[i];
                        double temp = std::numeric_limits<double>::max();

                        double bit_to_check_msg = NAN;

                        for (auto &e: pcm.iterate_row(i)) {
                            if (it == 1) {
                                e.check_to_bit_msg = 0;
                            }
                            bit_to_check_msg = log_prob_ratios_old[e.col_index] - e.check_to_bit_msg;
                            if (bit_to_check_msg <= 0) {
                                total_sgn += 1;
                            }
                            e.bit_to_check_msg = temp;
                            double abs_bit_to_check_msg = std::abs(bit_to_check_msg);
                            if (abs_bit_to_check_msg < temp) {
                                temp = abs_bit_to_check_msg;
                            }
                        }

                        temp = std::numeric_limits<double>::max();
                        for (auto &e: pcm.reverse_iterate_row(i)) {
                            sgn = total_sgn;
                            if (it == 1) {
                                e.check_to_bit_msg = 0;
                            }
                            bit_to_check_msg = log_prob_ratios_old[e.col_index] - e.check_to_bit_msg;
                            if (bit_to_check_msg <= 0) {
                                sgn += 1;
                            }
                            if (temp < e.bit_to_check_msg) {
                                e.bit_to_check_msg = temp;
                            }

                            int message_sign = (sgn % 2 == 0) ? 1.0 : -1.0;
                            e.check_to_bit_msg = message_sign * ms_scaling_factor * e.bit_to_check_msg;
                            this->log_prob_ratios[e.col_index] += e.check_to_bit_msg;


                            double abs_bit_to_check_msg = std::abs(bit_to_check_msg);
                            if (abs_bit_to_check_msg < temp) {
                                temp = abs_bit_to_check_msg;
                            }

                        }


                    }



                    //compute hard decisions and calculate syndrome
                    for (int i = 0; i < bit_count; i++) {
                        if (this->log_prob_ratios[i] <= 0) {
                            this->decoding[i] = 1;
                            for (auto &e: pcm.iterate_column(i)) {
                                this->candidate_syndrome[e.row_index] ^= 1;
                            }
                        } else {
                            this->decoding[i] = 0;
                        }
                    }

                    int loop_break = 0;
                    CONVERGED = 0;

                    if (std::equal(candidate_syndrome.begin(), candidate_syndrome.end(), syndrome.begin())) {
                        CONVERGED = 1;
                    }

                    iterations = it;

                    if (CONVERGED != 0) {
                        converge = (CONVERGED != 0);
                        return decoding;
                    }

                }


                converge = (CONVERGED != 0);
                return decoding;

            }

            /**
             * Updates the serial schedule at the start of iteration `it`: a new random order, or the
             * bits sorted by reliability (SERIAL_RELATIVE). Otherwise the order is left unchanged.
             */
            void update_serial_schedule(int it) {
                if (this->random_serial_schedule) {
                    this->rng_list_shuffle.shuffle(this->serial_schedule_order);
                } else if (this->schedule == BpSchedule::SERIAL_RELATIVE) {
                    // resort by LLRs in each iteration to ensure that the most reliable bits are considered first
                    std::sort(this->serial_schedule_order.begin(), this->serial_schedule_order.end(),
                              [this, it](int bit1, int bit2) {
                                  if (it != 1) {
                                      return this->log_prob_ratios[bit1] > this->log_prob_ratios[bit2];
                                  } else {
                                      return std::log(
                                              (1 - channel_probabilities[bit1]) / channel_probabilities[bit1]) >
                                             std::log((1 - channel_probabilities[bit2]) /
                                                      channel_probabilities[bit2]);
                                  }
                              });
                }
            }

            /**
             * The flat layout of the minimum-sum kernels, rebuilt whenever the structure of the parity
             * check matrix changed since it was built (pcm.structure_edits).
             */
            MinSumLayout &min_sum_layout_for_pcm() {
                if (!this->min_sum_layout.matches(this->pcm)) {
                    this->min_sum_layout.build(this->pcm);
                }
                return this->min_sum_layout;
            }

            /** As initialise_log_domain_bp, on the flat layout. */
            void initialise_min_sum(MinSumLayout &g) {
                for (int i = 0; i < this->bit_count; i++) {
                    this->initial_log_prob_ratios[i] = std::log(
                            (1 - this->channel_probabilities[i]) / this->channel_probabilities[i]);
                    for (int k = g.col_begin[i]; k < g.col_begin[i + 1]; k++) {
                        g.bit_to_check[g.col_edges[k]] = this->initial_log_prob_ratios[i];
                    }
                }
            }

            /**
             * Check-to-bit messages of one iteration of min_sum_decode_parallel, from the bit-to-check
             * messages in g (also clears candidate_syndrome). With RECORD, every message is also
             * recorded before its multiplication by message_sign * alpha, with the parity of sgn,
             * in g.first_magnitude and g.first_parity.
             */
            template<bool RECORD>
            void min_sum_check_to_bit(MinSumLayout &g, const uint8_t *syndrome, double alpha) {
                const int *row_begin = g.row_begin.data();
                const double *bit_to_check = g.bit_to_check.data();
                double *check_to_bit = g.check_to_bit.data();
                for (int i = 0; i < this->check_count; i++) {
                    this->candidate_syndrome[i] = 0;
                    int total_sgn = syndrome[i];
                    double temp = std::numeric_limits<double>::max();
                    for (int e = row_begin[i]; e < row_begin[i + 1]; e++) {
                        if (bit_to_check[e] <= 0) {
                            total_sgn += 1;
                        }
                        check_to_bit[e] = temp;
                        double abs_bit_to_check_msg = std::abs(bit_to_check[e]);
                        if (abs_bit_to_check_msg < temp) {
                            temp = abs_bit_to_check_msg;
                        }
                    }
                    temp = std::numeric_limits<double>::max();
                    for (int e = row_begin[i + 1] - 1; e >= row_begin[i]; e--) {
                        int sgn = total_sgn;
                        if (bit_to_check[e] <= 0) {
                            sgn += 1;
                        }
                        if (temp < check_to_bit[e]) {
                            check_to_bit[e] = temp;
                        }
                        if (RECORD) {
                            g.first_magnitude[e] = check_to_bit[e];
                            g.first_parity[e] = static_cast<uint8_t>(sgn % 2);
                        }
                        int message_sign = (sgn % 2 == 0) ? 1.0 : -1.0;
                        check_to_bit[e] *= message_sign * alpha;
                        double abs_bit_to_check_msg = std::abs(bit_to_check[e]);
                        if (abs_bit_to_check_msg < temp) {
                            temp = abs_bit_to_check_msg;
                        }
                    }
                }
            }

            /**
             * Iteration 1 of min_sum_decode_parallel, where the bit-to-check messages are the initial
             * log-likelihood ratios (as initialise_min_sum leaves them). The row loop then produces,
             * before the multiplication, the same value every shot, and sgn = syndrome[i] + (a count
             * that does not depend on the syndrome), whose parity is syndrome[i] + first_parity[e]
             * (both terms are nonnegative). The row loop is run once with a zero syndrome to record
             * both, and again whenever the ratios change bit for bit or the layout is rebuilt; each
             * shot then only performs the multiplication of the original statement.
             */
            void min_sum_first_check_to_bit(MinSumLayout &g, std::vector<uint8_t> &syndrome, double alpha) {
                const size_t llr_bytes = this->initial_log_prob_ratios.size() * sizeof(double);
                if (!g.first_cached || g.first_llrs.size() != this->initial_log_prob_ratios.size() ||
                    std::memcmp(g.first_llrs.data(), this->initial_log_prob_ratios.data(), llr_bytes) != 0) {
                    this->min_sum_check_to_bit<true>(g, g.zero_syndrome.data(), alpha);
                    g.first_llrs = this->initial_log_prob_ratios;
                    g.first_cached = true;
                }
                const int *row_begin = g.row_begin.data();
                const double *first_magnitude = g.first_magnitude.data();
                const uint8_t *first_parity = g.first_parity.data();
                double *check_to_bit = g.check_to_bit.data();
                for (int i = 0; i < this->check_count; i++) {
                    this->candidate_syndrome[i] = 0;
                    for (int e = row_begin[i]; e < row_begin[i + 1]; e++) {
                        int sgn = syndrome[i] + first_parity[e];
                        int message_sign = (sgn % 2 == 0) ? 1.0 : -1.0;
                        check_to_bit[e] = first_magnitude[e];
                        check_to_bit[e] *= message_sign * alpha;
                    }
                }
            }

            /**
             * Minimum-sum BP with the parallel schedule on the flat layout. Same floating-point
             * operations in the same order as the minimum-sum branch of the linked-list loop in
             * bp_decode_parallel (kept for the product-sum method), hence identical results.
             */
            std::vector<uint8_t> &min_sum_decode_parallel(std::vector<uint8_t> &syndrome) {
                MinSumLayout &g = this->min_sum_layout_for_pcm();
                const int *col_begin = g.col_begin.data();
                const int *col_edges = g.col_edges.data();
                const int *col_rows = g.col_rows.data();
                double *bit_to_check = g.bit_to_check.data();
                double *check_to_bit = g.check_to_bit.data();

                this->converge = false;
                this->initialise_min_sum(g);

                for (int it = 1; it <= this->maximum_iterations; it++) {
                    double alpha;
                    if (this->ms_scaling_factor == 0.0) {
                        alpha = 1.0 - std::pow(2.0, -1.0 * it);
                    } else {
                        alpha = this->ms_scaling_factor;
                    }

                    //check to bit updates
                    if (it == 1) {
                        this->min_sum_first_check_to_bit(g, syndrome, alpha);
                    } else {
                        this->min_sum_check_to_bit<false>(g, syndrome.data(), alpha);
                    }

                    // log probability ratios and hard decisions; the bit to check messages of the next
                    // iteration are computed in the same pass (they are not used if BP has converged)
                    for (int i = 0; i < this->bit_count; i++) {
                        double temp = this->initial_log_prob_ratios[i];
                        for (int k = col_begin[i]; k < col_begin[i + 1]; k++) {
                            bit_to_check[col_edges[k]] = temp;
                            temp += check_to_bit[col_edges[k]];
                        }
                        this->log_prob_ratios[i] = temp;
                        if (temp <= 0) {
                            this->decoding[i] = 1;
                            for (int k = col_begin[i]; k < col_begin[i + 1]; k++) {
                                this->candidate_syndrome[col_rows[k]] ^= 1;
                            }
                        } else {
                            this->decoding[i] = 0;
                        }
                        temp = 0;
                        for (int k = col_begin[i + 1] - 1; k >= col_begin[i]; k--) {
                            bit_to_check[col_edges[k]] += temp;
                            temp += check_to_bit[col_edges[k]];
                        }
                    }

                    if (std::equal(this->candidate_syndrome.begin(), this->candidate_syndrome.end(),
                                   syndrome.begin())) {
                        this->converge = true;
                    }
                    this->iterations = it;
                    if (this->converge) {
                        return this->decoding;
                    }
                }
                return this->decoding;
            }

            /**
             * Minimum-sum BP with a serial schedule on the flat layout. Same floating-point operations
             * in the same order as the minimum-sum branch of bp_decode_serial (kept for the
             * product-sum method), hence identical results. Differences:
             *  - the messages into a bit are computed before any of its outgoing messages is
             *    rewritten (each comes from a different row, so this changes nothing);
             *  - the syndrome of the hard decisions is maintained incrementally;
             *  - for long rows (circuit-level matrices) the two smallest magnitudes of every row are
             *    maintained instead of rescanning the row for every message.
             */
            std::vector<uint8_t> &min_sum_decode_serial(std::vector<uint8_t> &syndrome) {
                MinSumLayout &g = this->min_sum_layout_for_pcm();
                const int *row_begin = g.row_begin.data();
                const int *col_begin = g.col_begin.data();
                const int *col_edges = g.col_edges.data();
                const int *col_rows = g.col_rows.data();
                double *bit_to_check = g.bit_to_check.data();
                double *incoming = g.incoming.data();
                double *before = g.before.data();

                this->converge = false;
                this->initialise_min_sum(g);

                // syndrome of the current hard decisions (left over from the previous call until every
                // bit has been updated), and the number of checks where it differs from `syndrome`
                std::fill(this->candidate_syndrome.begin(), this->candidate_syndrome.end(), 0);
                for (int i = 0; i < this->bit_count; i++) {
                    if (this->decoding[i]) {
                        for (int k = col_begin[i]; k < col_begin[i + 1]; k++) {
                            this->candidate_syndrome[col_rows[k]] ^= 1;
                        }
                    }
                }
                int mismatches = 0;
                for (int i = 0; i < this->check_count; i++) {
                    mismatches += this->candidate_syndrome[i] != syndrome[i];
                }
                if (g.cached_rows) {
                    for (int i = 0; i < this->check_count; i++) {
                        g.summarize_row(i, syndrome[i]);
                    }
                }

                for (int it = 1; it <= this->maximum_iterations; it++) {
                    double alpha;
                    if (this->ms_scaling_factor == 0.0) {
                        alpha = 1.0 - std::pow(2.0, -1.0 * it);
                    } else {
                        alpha = this->ms_scaling_factor;
                    }
                    this->update_serial_schedule(it);

                    for (int bit_index: this->serial_schedule_order) {
                        const int begin = col_begin[bit_index];
                        const int degree = col_begin[bit_index + 1] - begin;

                        // check to bit messages into this bit
                        for (int j = 0; j < degree; j++) {
                            const int e = col_edges[begin + j];
                            const int check_index = col_rows[begin + j];
                            double temp;
                            int sgn;
                            if (g.cached_rows) {
                                const MinSumLayout::RowSummary &summary = g.summaries[check_index];
                                temp = e == summary.smallest_edge ? summary.second : summary.smallest;
                                sgn = summary.negatives - static_cast<int>(bit_to_check[e] <= 0);
                            } else {
                                sgn = syndrome[check_index];
                                temp = std::numeric_limits<double>::max();
                                for (int f = row_begin[check_index]; f < row_begin[check_index + 1]; f++) {
                                    if (f != e) {
                                        double abs_bit_to_check_msg = std::abs(bit_to_check[f]);
                                        if (abs_bit_to_check_msg < temp) {
                                            temp = abs_bit_to_check_msg;
                                        }
                                        if (bit_to_check[f] <= 0) {
                                            sgn += 1;
                                        }
                                    }
                                }
                            }
                            double message_sign = (sgn % 2 == 0) ? 1.0 : -1.0;
                            incoming[j] = alpha * message_sign * temp;
                        }

                        double llr = this->initial_log_prob_ratios[bit_index];
                        for (int j = 0; j < degree; j++) {
                            const int e = col_edges[begin + j];
                            before[j] = bit_to_check[e];
                            bit_to_check[e] = llr;
                            llr += incoming[j];
                        }
                        this->log_prob_ratios[bit_index] = llr;
                        const uint8_t hard = llr <= 0 ? 1 : 0;
                        if (hard != this->decoding[bit_index]) {
                            this->decoding[bit_index] = hard;
                            for (int j = 0; j < degree; j++) {
                                const int r = col_rows[begin + j];
                                mismatches -= this->candidate_syndrome[r] != syndrome[r];
                                this->candidate_syndrome[r] ^= 1;
                                mismatches += this->candidate_syndrome[r] != syndrome[r];
                            }
                        }
                        double temp = 0;
                        for (int j = degree - 1; j >= 0; j--) {
                            bit_to_check[col_edges[begin + j]] += temp;
                            temp += incoming[j];
                        }
                        if (g.cached_rows) {
                            for (int j = 0; j < degree; j++) {
                                const int e = col_edges[begin + j];
                                g.update_summary(col_rows[begin + j], e, before[j], bit_to_check[e]);
                            }
                        }
                    }

                    this->iterations = it;
                    if (mismatches == 0) {
                        this->converge = true;
                        return this->decoding;
                    }
                }
                return this->decoding;
            }

            std::vector<uint8_t> &bp_decode_serial(std::vector<uint8_t> &syndrome) {
                if (this->bp_method == MINIMUM_SUM) {
                    return this->min_sum_decode_serial(syndrome);
                }
                int check_index = 0;
                this->converge = false;
                // initialise BP
                this->initialise_log_domain_bp();

                for (int it = 1; it <= maximum_iterations; it++) {

                    double alpha;
                    if(this->ms_scaling_factor == 0.0) {
                        alpha = 1.0 - std::pow(2.0, -1.0*it);
                    }
                    else {
                        alpha = this->ms_scaling_factor;
                    }

                    this->update_serial_schedule(it);

                    for (int bit_index: this->serial_schedule_order) {
                        double temp = NAN;
                        this->log_prob_ratios[bit_index] = std::log(
                                (1 - channel_probabilities[bit_index]) / channel_probabilities[bit_index]);
                        if (this->bp_method == 0) {
                            for (auto &e: this->pcm.iterate_column(bit_index)) {
                                check_index = e.row_index;
                                e.check_to_bit_msg = 1.0;
                                for (auto &g: this->pcm.iterate_row(check_index)) {
                                    if (&g != &e) {
                                        e.check_to_bit_msg *= tanh(g.bit_to_check_msg / 2);
                                    }
                                }
                                e.check_to_bit_msg = pow(-1, syndrome[check_index]) *
                                                     std::log((1 + e.check_to_bit_msg) / (1 - e.check_to_bit_msg));
                                e.bit_to_check_msg = log_prob_ratios[bit_index];
                                this->log_prob_ratios[bit_index] += e.check_to_bit_msg;
                            }
                        } else if (this->bp_method == 1) {
                            for (auto &e: pcm.iterate_column(bit_index)) {
                                check_index = e.row_index;
                                int sgn = syndrome[check_index];
                                temp = std::numeric_limits<double>::max();
                                for (auto &g: this->pcm.iterate_row(check_index)) {
                                    if (&g != &e) {
                                        double abs_bit_to_check_msg = std::abs(g.bit_to_check_msg);
                                        if (abs_bit_to_check_msg < temp) {
                                            temp = abs_bit_to_check_msg;
                                        }
                                        if (g.bit_to_check_msg <= 0) {
                                            sgn += 1;
                                        }
                                    }
                                }
                                double message_sign = (sgn % 2 == 0) ? 1.0 : -1.0;
                                e.check_to_bit_msg = alpha * message_sign * temp;
                                e.bit_to_check_msg = log_prob_ratios[bit_index];
                                this->log_prob_ratios[bit_index] += e.check_to_bit_msg;
                            }
                        }
                        if (this->log_prob_ratios[bit_index] <= 0) {
                            this->decoding[bit_index] = 1;
                        } else {
                            this->decoding[bit_index] = 0;
                        }
                        temp = 0;
                        for (auto &e: this->pcm.reverse_iterate_column(bit_index)) {
                            e.bit_to_check_msg += temp;
                            temp += e.check_to_bit_msg;
                        }
                    }

                    // compute the syndrome for the current candidate decoding solution
                    this->candidate_syndrome = pcm.mulvec(decoding, candidate_syndrome);
                    this->iterations = it;
                    if (std::equal(candidate_syndrome.begin(), candidate_syndrome.end(), syndrome.begin())) {
                        this->converge = true;
                        return this->decoding;
                    }
                }
                return this->decoding;
            }

            std::vector<uint8_t> &
            soft_info_decode_serial(std::vector<double> &soft_info_syndrome, double cutoff, double sigma) {
                // compute the syndrome log-likelihoods and initialize hard syndrome
                std::vector<uint8_t> syndrome;
                this->soft_syndrome = soft_info_syndrome;
                for (int i = 0; i < this->check_count; i++) {
                    this->soft_syndrome[i] = 2 * this->soft_syndrome[i] / (sigma * sigma);
                    if (this->soft_syndrome[i] <= 0) {
                        syndrome.push_back(1);
                    } else {
                        syndrome.push_back(0);
                    }
                }

                int check_index = 0;
                this->converge = false;
                bool CONVERGED = false;
                bool loop_break = false;
                // initialise BP
                this->initialise_log_domain_bp();
                std::set<int> check_indices_updated;

                for (int it = 1; it <= maximum_iterations; it++) {
                    if (CONVERGED) {
                        continue;
                    }
                    if (this->random_serial_schedule && omp_thread_count == 1) {
                        // reorder schedule elements randomly
                        shuffle(serial_schedule_order.begin(), serial_schedule_order.end(),
                                std::default_random_engine(random_schedule_seed));
                    }

                    check_indices_updated.clear();
                    for (auto bit_index: serial_schedule_order) {
                        double temp = NAN;
                        log_prob_ratios[bit_index] = std::log(
                                (1 - channel_probabilities[bit_index]) / channel_probabilities[bit_index]);
                        for (auto &check_nbr: pcm.iterate_column(bit_index)) {
                            // first, we compute the min absolute value of neighbours excluding the current recipient
                            check_index = check_nbr.row_index;
                            int sgn = 0;
                            temp = std::numeric_limits<double>::max();
                            for (auto &g: pcm.iterate_row(check_index)) {
                                if (&g != &check_nbr) {
                                    if (std::abs(g.bit_to_check_msg) < temp) {
                                        temp = std::abs(g.bit_to_check_msg);
                                    }
                                    if (g.bit_to_check_msg <= 0) {
                                        sgn ^= 1;
                                    }
                                }
                            }
                            double min_bit_to_check_msg = temp;
                            double propagated_msg = min_bit_to_check_msg;
                            double soft_syndrome_magnitude = std::abs(this->soft_syndrome[check_index]);

                            // if the soft syndrome magnitude is below cutoff, we apply the virtual update rules
                            if (soft_syndrome_magnitude < cutoff) {
                                if (soft_syndrome_magnitude < std::abs(min_bit_to_check_msg)) {
                                    propagated_msg = soft_syndrome_magnitude;
                                    int check_node_sgn = sgn;
                                    if (check_nbr.bit_to_check_msg <= 0) {
                                        check_node_sgn ^= 1;
                                    }
                                    // now we check whether we have to update the soft syndrome magnitude and sign
                                    if (check_node_sgn == syndrome[check_index]) {
                                        if (std::abs(check_nbr.bit_to_check_msg) < min_bit_to_check_msg) {
                                            this->soft_syndrome[check_index] =
                                                    pow(-1, syndrome[check_index]) *
                                                    std::abs(check_nbr.bit_to_check_msg);
                                        } else {
                                            this->soft_syndrome[check_index] =
                                                    pow(-1, syndrome[check_index]) * min_bit_to_check_msg;
                                        }
                                    } else {
                                        syndrome[check_index] ^= 1;
                                        this->soft_syndrome[check_index] *= -1;
                                    }
                                }
                            }
                            sgn ^= syndrome[check_index];
                            check_nbr.check_to_bit_msg = ms_scaling_factor * pow(-1, sgn) * propagated_msg;
                            check_nbr.bit_to_check_msg = log_prob_ratios[bit_index];
                            log_prob_ratios[bit_index] += check_nbr.check_to_bit_msg;
                        }
                        // hard decision on bit
                        if (log_prob_ratios[bit_index] <= 0) {
                            decoding[bit_index] = 1;
                        } else {
                            decoding[bit_index] = 0;
                        }
                        temp = 0;
                        for (auto &e: pcm.reverse_iterate_column(bit_index)) {
                            e.bit_to_check_msg += temp;
                            temp += e.check_to_bit_msg;
                        }
                    }
                    // compute the syndrome for the current candidate decoding solution
                    loop_break = false;
                    CONVERGED = true;
                    for (auto i = 0; i < soft_info_syndrome.size(); i++) {
                        if (soft_info_syndrome[i] <= 0) {
                            candidate_syndrome[i] = 1;
                        } else {
                            candidate_syndrome[i] = 0;
                        }
                    }
                    candidate_syndrome = pcm.mulvec(decoding, candidate_syndrome);
                    for (auto i = 0; i < check_count && !loop_break; i++) {
                        if (candidate_syndrome[i] != syndrome[i]) {
                            CONVERGED = false;
                            loop_break = true;
                        }
                    }
                    iterations = it;
                }
                converge = CONVERGED;
                return decoding;
            }
        };
    }
}  // namespace ldpc::bp

#endif