#ifndef ALIGNLAB_CTC_H
#define ALIGNLAB_CTC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ctc_status {
    CTC_OK = 0,
    CTC_INFEASIBLE = 1,
    CTC_INVALID_INPUT = 2,
    CTC_ALLOCATION_FAILED = 3,
};

// Logits and outputs are disjoint row-major buffers of frames * vocab doubles.
// Blank is 0 and labels are in [1, vocab). Zero-length buffers may be null.
// Infeasible targets yield positive infinity and zero output matrices.
enum ctc_status ctc_align(
    const double* logits, size_t frames, size_t vocab,
    const size_t* labels, size_t label_count,
    double* loss, double* gradient, double* posterior
);

// Directional derivatives of the loss gradient: for every direction d, the
// response buffer holds J_v softmax(logits) minus the tangent of the frame-wise
// symbol posterior, which equals the derivative of grad(loss) along direction d.
// Directions are row-major doubles of shape direction_count * frames * vocab
// and every component must be finite and in [-1, 1]; response has the same
// shape. A direction constant within a frame is a zero-response null direction.
// Infeasible targets yield CTC_INFEASIBLE and a zero-filled response; a
// feasible alignment whose loss overflows still returns a finite response.
enum ctc_status ctc_directional(
    const double* logits, size_t frames, size_t vocab,
    const size_t* labels, size_t label_count,
    const double* directions, size_t direction_count,
    double* response
);

#ifdef __cplusplus
}
#endif

#endif
