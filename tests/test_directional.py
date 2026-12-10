import itertools
import math
import unittest

from alignlab.kernel import align, directional


def logsumexp(values):
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return -math.inf
    peak = max(finite)
    return peak + math.log(math.fsum(math.exp(value - peak) for value in finite))


def reference_response(logits, labels, direction):
    """Path-enumeration Hessian-vector product of the CTC loss in log space."""
    frames = len(logits)
    vocab = len(logits[0])

    # Per-frame log softmax; relative normalization mirrors the native kernel
    # so paths whose absolute probability underflows stay distinguishable.
    log_probabilities = []
    probabilities = []
    for row in logits:
        peak = max(row)
        logged = [value - peak for value in row]
        normalizer = logsumexp(logged)
        log_row = [value - normalizer for value in logged]
        log_probabilities.append(log_row)
        probabilities.append([math.exp(value) for value in log_row])

    log_tangent = []
    softmax_tangent = []
    for t in range(frames):
        mean_direction = math.fsum(
            probabilities[t][k] * direction[t][k] for k in range(vocab)
        )
        tangent = [direction[t][k] - mean_direction for k in range(vocab)]
        log_tangent.append(tangent)
        softmax_tangent.append([
            math.fsum(
                probabilities[t][k] * probabilities[t][j] * (tangent[k] - tangent[j])
                for j in range(vocab)
            )
            for k in range(vocab)
        ])

    matching = []
    for path in itertools.product(range(vocab), repeat=frames):
        collapsed = tuple(symbol for symbol, _ in itertools.groupby(path) if symbol)
        if collapsed != labels:
            continue
        log_weight = math.fsum(log_probabilities[t][path[t]] for t in range(frames))
        score = math.fsum(log_tangent[t][path[t]] for t in range(frames))
        matching.append((path, log_weight, score))

    if not matching:
        return None

    log_mass = logsumexp([item[1] for item in matching])
    expected_score = math.fsum(
        math.exp(log_weight - log_mass) * score for _, log_weight, score in matching
    )

    response = [[0.0] * vocab for _ in range(frames)]
    for path, log_weight, score in matching:
        relative = math.exp(log_weight - log_mass) * (score - expected_score)
        for t in range(frames):
            response[t][path[t]] += relative
    for t in range(frames):
        for k in range(vocab):
            response[t][k] = softmax_tangent[t][k] - response[t][k]
    return tuple(tuple(row) for row in response)


class DirectionalTests(unittest.TestCase):
    LOGITS = (
        (0.2, 1.1, -0.7),
        (1.4, -0.2, 0.7),
        (0.2, 1.2, -1.3),
        (-0.9, 1.6, 0.4),
        (0.5, -0.4, 1.0),
    )
    LABELS = ((), (1,), (2,), (1, 2), (1, 1), (2, 1, 1))
    DIRECTIONS = (
        ((1.0, 0.0, -1.0),) * 5,
        ((0.3, -0.7, 0.4), (-0.9, 0.1, 0.8), (0.2, 0.2, 0.6),
         (-0.5, 1.0, -0.5), (0.7, -0.2, -0.5)),
        ((-1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 0.0, 1.0),
         (0.5, 0.5, -1.0), (-0.25, 0.25, 0.0)),
        ((0.0, 0.0, 0.0),) * 5,
    )

    def assert_close_coordinatewise(self, actual, expected, tolerance=1e-10):
        self.assertEqual(len(actual), len(expected))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(len(actual_row), len(expected_row))
            for actual_value, expected_value in zip(actual_row, expected_row):
                self.assertLessEqual(abs(actual_value - expected_value), tolerance)

    def test_matches_path_enumeration_for_every_direction_and_target(self):
        for labels in self.LABELS:
            for direction in self.DIRECTIONS:
                with self.subTest(labels=labels, direction=direction):
                    expected = reference_response(self.LOGITS, labels, direction)
                    result = directional(self.LOGITS, labels, [direction])
                    self.assertTrue(result.feasible)
                    self.assertEqual(len(result.response), 1)
                    self.assert_close_coordinatewise(result.response[0], expected)

    def test_single_frame_separated_scores_keep_tiny_signed_residuals(self):
        logits = ((0.0, 80.0),)
        direction = ((0.0, 1.0),)
        result = directional(logits, (1,), [direction])
        self.assertTrue(result.feasible)
        response = result.response[0][0]
        tiny = math.exp(-80.0)
        self.assertLess(response[0], 0.0)
        self.assertGreater(response[1], 0.0)
        self.assertLessEqual(abs(abs(response[0]) - tiny) / tiny, 1e-10)
        self.assertLessEqual(abs(response[1] - tiny) / tiny, 1e-10)

    def test_frame_constant_direction_is_a_null_direction(self):
        direction = tuple(
            tuple((0.5 if t % 2 else -0.5) for _ in row)
            for t, row in enumerate(self.LOGITS)
        )
        result = directional(self.LOGITS, (1, 2, 1), [direction])
        self.assertTrue(result.feasible)
        residual = max(
            abs(value) for row in result.response[0] for value in row
        )
        # The analytic response is zero; only scaled-log roundoff remains.
        self.assertLessEqual(residual, 1e-30)

    def test_common_frame_offsets_do_not_change_the_response(self):
        direction = self.DIRECTIONS[1]
        offsets = (10_000.0, -20_000.0, 50_000.0, -7_500.0, 12_500.0)
        shifted = tuple(
            tuple(value + offset for value in row)
            for row, offset in zip(self.LOGITS, offsets)
        )
        expected = directional(self.LOGITS, (1, 1), [direction]).response[0]
        result = directional(shifted, (1, 1), [direction])
        self.assert_close_coordinatewise(result.response[0], expected)

    def test_multiple_directions_share_one_call_and_match_separate_calls(self):
        result = directional(self.LOGITS, (2, 1), self.DIRECTIONS)
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.response), len(self.DIRECTIONS))
        for index, direction in enumerate(self.DIRECTIONS):
            single = directional(self.LOGITS, (2, 1), [direction]).response[0]
            self.assertEqual(result.response[index], single)

    def test_infeasible_targets_are_explicit_and_zero_filled(self):
        for labels in ((1, 1), (1, 2, 1)):
            with self.subTest(labels=labels):
                result = directional(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), labels,
                                     [((1.0, -1.0, 0.0),) * 2])
                self.assertFalse(result.feasible)
                self.assertEqual(result.response,
                                 (((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),))

    def test_overflowing_loss_keeps_a_representable_response(self):
        # A 740-wide single-frame gap pushes the alignment probability below
        # the normal double range (exp(-740) is a subnormal), so the loss sits
        # beyond the representable probability range. The Hessian-vector
        # product still comes back finite with the correct signs.
        logits = ((370.0, -370.0),)
        direction = ((0.0, 1.0),)
        alignment_loss = align(logits, (1,)).loss
        self.assertTrue(math.isfinite(alignment_loss) and alignment_loss > 709.0)
        self.assertTrue(math.exp(-alignment_loss) < 5e-322)

        result = directional(logits, (1,), [direction])
        self.assertTrue(result.feasible)
        response = result.response[0][0]
        self.assertTrue(all(math.isfinite(value) for value in response))
        subnormal = response[1]
        self.assertGreater(subnormal, 0.0)
        self.assertLess(response[0], 0.0)
        self.assertEqual(response[0], -subnormal)

        # Once the probability fully underflows, the response is a finite zero
        # rather than NaN, and the alignment remains feasible.
        extreme = directional(((500.0, -500.0),), (1,), [direction])
        self.assertTrue(extreme.feasible)
        self.assertEqual(extreme.response[0], ((0.0, 0.0),))

    def test_every_response_frame_sums_to_zero(self):
        result = directional(self.LOGITS, (1, 2), self.DIRECTIONS)
        for matrix in result.response:
            for row in matrix:
                self.assertLessEqual(abs(math.fsum(row)), 1e-12)

    def test_hessian_operator_is_symmetric_in_two_directions(self):
        first = self.DIRECTIONS[1]
        second = self.DIRECTIONS[2]
        result = directional(self.LOGITS, (2, 1, 1), [first, second])
        left = math.fsum(
            value * direction_value
            for response_row, direction_row in zip(result.response[0], second)
            for value, direction_value in zip(response_row, direction_row)
        )
        right = math.fsum(
            value * direction_value
            for response_row, direction_row in zip(result.response[1], first)
            for value, direction_value in zip(response_row, direction_row)
        )
        self.assertLessEqual(abs(left - right), 1e-12)

    def test_single_symbol_vocabulary_only_supports_empty_targets(self):
        logits = ((0.5,), (-0.3,), (1.2,))
        direction = ((0.7,), (-0.4,), (0.9,))
        result = directional(logits, (), [direction])
        self.assertTrue(result.feasible)
        self.assertEqual(result.response, (((0.0,), (0.0,), (0.0,)),))
        impossible = directional(((0.0, 0.0),), (1, 1), [((1.0, -1.0),)])
        self.assertFalse(impossible.feasible)
        self.assertEqual(impossible.response, (((0.0, 0.0),),))

    def test_zero_frames_and_empty_target_behaviour(self):
        empty = directional((), (), [()], vocab=2)
        self.assertTrue(empty.feasible)
        self.assertEqual(empty.response, ((),))
        impossible = directional((), (1,), [()], vocab=2)
        self.assertFalse(impossible.feasible)
        self.assertEqual(impossible.response, ((),))

    def test_invalid_inputs_are_rejected(self):
        good_direction = ((1.0, 0.0), (0.0, -1.0))
        cases = (
            (((0.0, 1.0), (0.0,)), (), [good_direction], None),
            (((0.0, 1.0), (0.0, 1.0)), (), (), None),
            (((0.0, 1.0), (0.0, 1.0)), (),
             [((1.0, 0.0),)], None),
            (((0.0, 1.0), (0.0, 1.0)), (),
             [((1.0, 0.0), (1.5, -1.5))], None),
            (((0.0, 1.0), (0.0, 1.0)), (),
             [((1.0, math.inf), (0.0, 0.0))], None),
            (((0.0, 1.0), (0.0, 1.0)), (),
             [((1.0, math.nan), (0.0, 0.0))], None),
            (((0.0, math.inf), (0.0, 1.0)), (), [good_direction], None),
            (((0.0, 1.0), (0.0, 1.0)), (2,), [good_direction], None),
            (((0.0, 1.0), (0.0, 1.0)), (0,), [good_direction], None),
            (((0.0, 1.0), (0.0, 1.0)), (1.0,), [good_direction], None),
        )
        for logits, labels, directions, vocab in cases:
            with self.subTest(logits=logits, labels=labels, directions=directions):
                with self.assertRaises(ValueError):
                    directional(logits, labels, directions, vocab=vocab)


if __name__ == "__main__":
    unittest.main()
