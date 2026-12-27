// call/decode_converted.inc
//
// Convert batch syndromes, run `decode_converted`, and return the output
// rows as a NumPy array.
//
// decoder_bindings.inc includes this CPU input-conversion helper directly.
// Nothing here is public API.

// Return each shot's observables when `logical` is true, or its correction
// otherwise. `decode(input, rows)` runs under the owner's call lock with the
// GIL released and writes into the buffer that NumPy adopts. Syndromes
// already checked during conversion are marked binary through
// FlatBatchAccess::with_binary_rows. Decoders with a batch marker then find
// zero rows without a second byte check, while others validate as usual.
template <typename DecoderT, typename Decode>
static ByteMatrix decode_converted(DecoderT& self, const nb::object& syndromes, bool logical, bool bit_packed,
                                   Decode&& decode) {
    const size_t width = row_width(self, logical);
    const BatchSyndromeInput input = to_syndrome_view(syndromes, checks_of(self), bit_packed, width);
    BatchOutputBlock out(input.view.shots, width);
    OwnerCall(&self).released([&] {
        ldpc::detail::FlatBatchAccess::with_binary_rows(self, input.view, input.binary_validated,
                                                        [&] { decode(input, out.view()); });
    });
    return out.adopt(bit_packed);
}
