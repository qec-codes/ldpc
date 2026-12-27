// gpu/sector_joint.cuh
//
// The joint repair on the device (sector_decoder_joint.inc has the rule and the processor's form): a launch takes the
// shots whose paths end with corrections of more than one class and repairs both sectors together from a few of them.
// Its steps, a kernel each:
//
// 1. open: lists the shots, after the paths' own repairs and the usual choice between them. The first stages of the shots
//    without a proof are solved beside those repairs, whether the shot is listed or not: one launch for both;
// 2. take_starts: prices the shot's candidates and takes its starts, the cheapest ones of every class;
// 3. place, prepare_pass: a start's passes on the trajectory kernels and the order-0 solvers, a slot a start: the other
//    sector beside the start's solution, then the logical sector beside that. Starts of a shot that meet the same
//    solution of the other sector share the second pass (share_passes);
// 4. join: the faults that two solutions stand for together. Of equal ones of a shot the first goes on (share_loops);
// 5. loops: exchanges of a few faults that make them cheaper (kernels/sector_joint_loops.inc);
// 6. choose: the cheapest correction of a shot takes the place of its answer, unless it is longer than the loops take.
//
// The steps 1 and 2 read the slots of the launch whose paths have ended. What the others need of a shot stays in a pool,
// so that a host call takes the shots of several launches through them together: they last about as long for a few starts
// as for many. Every decision is made on the device, so that a launch for a device caller needs no host between its
// kernels. sector_joint.cu has the kernels, sector_joint_launch.inc the order.
#pragma once
#include "../shared/sector_joint_price.hpp"
#include "sector_kernels.cuh"
#include <cstddef>
#include <cstdint>

namespace ldpc::gpu {
// What each shot that a launch opened adds to the error word of its packet; the bit below says that the launch failed.
inline constexpr int kJointOpened = 2;
// The CPU decoder's numbers (SectorDecoder::kJointStarts): starts a shot, starts of one class and BP iterations of a pass.
inline constexpr int kJointStarts = 8, kJointClassStarts = 2, kJointIterations = 3;

struct JointShot {
    std::int64_t price;  // the least so far: at first its answer's, kJointImpossible where that is no correction of both sectors
    double cost;         // of the start's correction
    unsigned first;
    int count;    // its starts are [first, first + count)
    int start;    // the one whose correction takes the place of its answer, or -1
    int repairs;  // of its passes
};
struct JointCandidate {
    double price;
    std::uint64_t word;  // of its class
};
struct JointStart {
    std::int64_t price;
    unsigned shot;    // of the pool
    unsigned passes;  // the slot of the pass whose solutions it takes: its own, or that of an earlier start (share_passes)
    int path, cycle;
};
// The model's part. Every pointer is to device memory and none owns anything.
struct JointTables {
    struct Single {
        std::int64_t price;
        int fault;
    };
    sector_detail::JointLoopTables loops;  // `slot` holds the cheapest of the faults that flip the same
    const std::int64_t *price{};           // [parent] whole_price
    const Single *single[2]{};             // [group] its cheapest fault that sets no group of the other sector
    bool twins{};                          // some faults flip the same
};
// The shots that one launch opened.
struct JointWork {
    unsigned *opened{};            // their number
    unsigned *shots{};             // [shots]
    JointCandidate *candidates{};  // [slots][2]: a shot's 2 x paths side by side
};
struct JointPool {
    JointShot *shots{};
    std::uint8_t *syndromes{};  // [shots][detectors]
    std::uint8_t *flips{};      // [shots][observables] what the start's correction flips
    unsigned *started{};        // the number of the starts
    unsigned *searched{};       // of those whose loops a block has taken up
    JointStart *starts{};       // [shots][kJointStarts]
    unsigned *rows{};           // [starts][row_words(groups)] its groups in the logical sector
};
// Where the answers go: beside the pool's shots, with the numbers that the shots have in the call, or without `call`
// over the launch's own, which stand at the shots of `work`.
struct JointAnswers {
    SectorResult *results{};
    std::uint8_t *output{};
    int *error{};
    std::size_t *call{};
};
// A sector's solver rows.
template <class Real> struct JointSolver {
    std::uint8_t *target{};
    Real *llrs{};
    std::uint8_t *output{}, *ok{}, *active{};
};
// One launch.
template <class Real> struct JointLaunch {
    sector_kernels::Plan<Real> plan;
    sector_kernels::Storage<Real> storage;
    sector_kernels::SegmentState segments;
    JointTables tables;
    JointWork work;
    JointPool pool;
    JointAnswers answers;
    JointSolver<Real> solver[2];
    const std::uint8_t *input{};
    std::uint8_t *output{};
    SectorResult *results{};
    const int *error{};
    int *packed_error{};
    std::size_t shots{}, first_bank{};  // of the launch; the solver row of slot 0's first stage
    std::size_t pooled{};               // shots of the pool; 0: the device counts them (JointWork::opened)
    int votes{};                        // that settle a shot, as voted_paths takes them, or 0

    // `blocks`: of a listed kernel, which take its entries in turn.
    void open(bool proofs, unsigned threads, cudaStream_t stream) const;
    // The launch's opened shots from place `at` of the pool on; the launch's first shot is `call_shot` of the call.
    void take_starts(std::size_t at, std::size_t call_shot, unsigned blocks, cudaStream_t stream) const;
    // The starts [first, first + slots) in slots 0 to slots - 1.
    void place(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const;
    void prepare_pass(int sector, std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const;
    void share(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const;
    void join(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const;
    void loops(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const;
    // `last`: no other starts follow.
    void choose(std::size_t first, std::size_t slots, bool last, unsigned blocks, cudaStream_t stream) const;
};
extern template struct JointLaunch<float>;
extern template struct JointLaunch<double>;
} // namespace ldpc::gpu
