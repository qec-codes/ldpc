// ldpc.hpp
//
// The umbrella header of the C++ library: the parity-check matrix, belief
// propagation, OSD and LSD, the serial-schedule ensembles and the pipelines
// that repair a failed BP shot, all on the CPU.
//
// These headers are included on their own: sector passing
// (decoders/sector/sector_decoder.hpp), sliding windows
// (decoders/window/window_decoder.hpp), higher-order repair
// (decoders/higher_order/higher_order_decoder.hpp), the direct SIMD decoders
// (decoders/bp/cpu/simd/bp_simd_decoder.hpp) and the CUDA decoders (the gpu/
// directory of each family).

#ifndef LDPC_LDPC_HPP
#define LDPC_LDPC_HPP

// Layer 1: general infrastructure.
#include "core/error.hpp"
#include "core/pcm.hpp"
#include "core/platform.hpp"

// Layer 2: decoder-facing shared contracts.
#include "decoders/core/batch_types.hpp"
#include "decoders/core/channel_models.hpp"
#include "decoders/core/decode_request.hpp"
#include "decoders/core/decode_result.hpp"
#include "decoders/core/decoder_concepts.hpp"
#include "decoders/core/logical_observables.hpp"

// Layer 3: the BP decoder family (backend-agnostic pieces, then the CPU
// implementation, which pulls in its own schedule/support units).
#include "decoders/bp/shared/bp_channel_adapter.hpp"
#include "decoders/bp/shared/bp_enums.hpp"
#include "decoders/bp/shared/bp_numerics.hpp"
#include "decoders/bp/shared/bp_options.hpp"
#include "decoders/bp/shared/bp_traits.hpp"
#include "decoders/bp/cpu/bp_decoder.hpp"

// Layer 2 additions: shared GF(2) + channel-LLR helpers.
#include "decoders/core/channel_llr.hpp"
#include "decoders/core/gf2_dense.hpp"

// Layer 3: the OSD/LSD families and serial-schedule ensemble family.
#include "decoders/osd/osd_decoder.hpp"
#include "decoders/lsd/lsd_decoder.hpp"
#include "decoders/ensemble/serial_ensemble_options.hpp"
#include "decoders/ensemble/serial_schedule_ensemble.hpp"

// Layer 4: composed pipelines.
#include "decoders/pipelines/bp_osd_decoder.hpp"
#include "decoders/pipelines/bp_lsd_decoder.hpp"
#include "decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "decoders/pipelines/ensemble_osd_decoder.hpp"

#endif  // LDPC_LDPC_HPP
