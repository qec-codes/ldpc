// shared/sector_phi.hpp
//
// The float polynomial for phi(x) = -log tanh(x/2), written once over the
// arithmetic that each backend supplies, with explicit fused multiply-adds.
// Never reorder an expression: every backend must round in the same places to
// give the same bits.
//
// Both branches are evaluated (phi_exp for x >= 1, phi_log below) and selected
// for each lane. They are separate functions, so that a kernel whose lanes all
// lie on one side can run that side alone.

#pragma once
#include "../../../core/platform.hpp"
namespace ldpc::sector_detail {
template <typename O> struct Phi {
    using v = typename O::v;

    // sum_k c_k t^k, c given highest degree first, by Estrin's scheme (pairs
    // of fused multiply-adds combined through t^2 and t^4: a dependency depth
    // of three, where Horner's rule has N - 1; the same expression tree in
    // every ISA and in the scalar body)
    LDPC_HOST_DEVICE static v poly7(v t, const float (&c)[8]) noexcept { // degree 7
        const v t2 = O::mul(t, t);
        const v t4 = O::mul(t2, t2);
        const v a = O::fma(O::set(c[0]), t, O::set(c[1]));
        const v b = O::fma(O::set(c[2]), t, O::set(c[3]));
        const v d = O::fma(O::set(c[4]), t, O::set(c[5]));
        const v e = O::fma(O::set(c[6]), t, O::set(c[7]));
        return O::fma(O::fma(a, t2, b), t4, O::fma(d, t2, e));
    }
    LDPC_HOST_DEVICE static v poly6(v t, const float (&c)[7]) noexcept { // degree 6
        const v t2 = O::mul(t, t);
        const v t4 = O::mul(t2, t2);
        const v a = O::set(c[0]);
        const v b = O::fma(O::set(c[1]), t, O::set(c[2]));
        const v d = O::fma(O::set(c[3]), t, O::set(c[4]));
        const v e = O::fma(O::set(c[5]), t, O::set(c[6]));
        return O::fma(O::fma(a, t2, b), t4, O::fma(d, t2, e));
    }
    LDPC_HOST_DEVICE static v poly5(v t, const float (&c)[6]) noexcept { // degree 5
        const v t2 = O::mul(t, t);
        const v t4 = O::mul(t2, t2);
        const v a = O::fma(O::set(c[0]), t, O::set(c[1]));
        const v d = O::fma(O::set(c[2]), t, O::set(c[3]));
        const v e = O::fma(O::set(c[4]), t, O::set(c[5]));
        return O::fma(a, t4, O::fma(d, t2, e));
    }

    // log(y) for a positive normal float y
    LDPC_HOST_DEVICE static v log_pos(v y) noexcept {
        v k = O::exponent(y);
        v m = O::mantissa(y); // [0.5, 1)
        // fold to [sqrt(1/2), sqrt(2)): m < 0.70710678 -> m *= 2, k -= 1
        const typename O::mask low = O::lt(m, O::set(0.70710678118654752f));
        m = O::blend(low, m, O::mul(m, O::set(2.0f)));
        k = O::blend(low, k, O::sub(k, O::set(1.0f)));
        const v t = O::div(O::sub(m, O::set(1.0f)), O::add(m, O::set(1.0f))); // |t| <= 0.1716
        const v t2 = O::mul(t, t);
        static constexpr float c[] = {1.0f / 11.0f, 1.0f / 9.0f, 1.0f / 7.0f,
                                      1.0f / 5.0f,  1.0f / 3.0f, 1.0f};
        const v s = O::mul(O::mul(O::set(2.0f), t), poly5(t2, c));
        return O::fma(k, O::set(0.69314718055994531f), s);
    }

    // The argument floor of phi: a magnitude below 1e-30 is raised to it
    // (phi there is ~70, an LLR far past any cap, and the mantissa
    // extraction needs a normal float).
    LDPC_HOST_DEVICE static v floored(v x0) noexcept { return O::vmax(x0, O::set(1e-30f)); }

    // For x >= 1, evaluate 2 atanh(exp(-x)). The approximation returns zero
    // above 87, including +inf. The omitted tail is below 3.3e-38.
    LDPC_HOST_DEVICE static v phi_exp(v x) noexcept {
        const v cutoff = O::set(87.0f);
        const v xc = O::vmin(x, cutoff);
        const v n = O::nearest(O::mul(xc, O::set(1.44269504088896341f)));
        v r = O::fma(n, O::set(-0.693145751953125f), xc);   // ln2 high part (exact in float)
        r = O::fma(n, O::set(-1.42860682030941723e-6f), r); // ln2 low part
        const v s = O::sub(O::set(0.0f), r);                // e^-r = e^s, |s| <= 0.35
        static constexpr float ce[] = {1.0f / 5040.0f, 1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f,
                                       1.0f / 6.0f,    0.5f,          1.0f,          1.0f};
        const v e = O::mul(poly7(s, ce), O::pow2(O::sub(O::set(0.0f), n)));
        const v e2 = O::mul(e, e);
        static constexpr float ca[] = {1.0f / 13.0f, 1.0f / 11.0f, 1.0f / 9.0f, 1.0f / 7.0f,
                                       1.0f / 5.0f,  1.0f / 3.0f,  1.0f};
        return O::blend(O::lt(cutoff, x), O::mul(O::mul(O::set(2.0f), e), poly6(e2, ca)), O::set(0.0f));
    }

    // x < 1 (floored): phi = -log(u tanh(u)/u), u = x/2
    LDPC_HOST_DEVICE static v phi_log(v x) noexcept {
        const v u = O::mul(x, O::set(0.5f));
        const v u2 = O::mul(u, u);
        static constexpr float ct[] = {21844.0f / 6081075.0f,
                                       -1382.0f / 155925.0f,
                                       62.0f / 2835.0f,
                                       -17.0f / 315.0f,
                                       2.0f / 15.0f,
                                       -1.0f / 3.0f,
                                       1.0f};
        const v y = O::mul(u, poly6(u2, ct));
        return O::sub(O::set(0.0f), log_pos(y));
    }

    // x > 0 (floored; +inf is admitted and gives 0). Both branches run in
    // every lane and each lane selects its own; a caller that knows every
    // lane lies on one side of 1 may call that branch alone on the floored
    // argument and obtain the same bits.
    LDPC_HOST_DEVICE static v phi(v x0) noexcept {
        const v x = floored(x0);
        const v phi_a = phi_exp(x);
        const v phi_b = phi_log(x);
        return O::blend(O::lt(x, O::set(1.0f)), phi_a, phi_b);
    }
};

} // namespace ldpc::sector_detail
