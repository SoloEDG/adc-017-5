"""Python interface to the C++ full-sequence CTC kernel."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
import operator
import os
from pathlib import Path
import sys


@dataclass(frozen=True)
class AlignmentResult:
    loss: float
    gradient: tuple[tuple[float, ...], ...]
    posterior: tuple[tuple[float, ...], ...]
    feasible: bool


@dataclass(frozen=True)
class DirectionalResult:
    response: tuple[tuple[tuple[float, ...], ...], ...]
    feasible: bool


@lru_cache(maxsize=1)
def _native_align():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    default_path = Path(__file__).resolve().parent.parent / "build" / f"libctc{suffix}"
    path = Path(os.environ.get("ALIGNLAB_CTC_LIB", default_path)).resolve()
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise RuntimeError(f"Could not load the CTC library at {path}. Run make check first.") from error
    function = library.ctc_align
    double_pointer = ctypes.POINTER(ctypes.c_double)
    function.argtypes = (
        double_pointer, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        double_pointer, double_pointer, double_pointer,
    )
    function.restype = ctypes.c_int
    return function


@lru_cache(maxsize=1)
def _native_directional():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    default_path = Path(__file__).resolve().parent.parent / "build" / f"libctc{suffix}"
    path = Path(os.environ.get("ALIGNLAB_CTC_LIB", default_path)).resolve()
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise RuntimeError(f"Could not load the CTC library at {path}. Run make check first.") from error
    function = library.ctc_directional
    double_pointer = ctypes.POINTER(ctypes.c_double)
    function.argtypes = (
        double_pointer, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        double_pointer, ctypes.c_size_t, double_pointer,
    )
    function.restype = ctypes.c_int
    return function


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def _logit(value):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError("logits must contain finite numbers")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("logits must contain finite numbers") from error
    if not math.isfinite(result):
        raise ValueError("logits must contain finite numbers")
    return result


def align(logits, labels, vocab=None):
    """Align raw logits to labels with blank 0, returning loss, gradient and posterior.

    Logits have shape [frames, vocab]. The width is inferred from the first
    row unless provided explicitly and is required when there are zero frames.
    Labels are integer IDs in [1, vocab). An infeasible target returns positive
    infinity and zero-filled gradient and posterior matrices. When a feasible
    loss exceeds the range of float, the loss is infinite and the matrices
    still describe the valid alignment.
    """
    try:
        rows = tuple(tuple(row) for row in logits)
        targets = tuple(_integer(label, "label") for label in labels)
    except TypeError as error:
        raise ValueError("expected an iterable of logit rows and an iterable of labels") from error

    if vocab is None:
        if not rows:
            raise ValueError("vocab is required when there are no frames")
        vocab = len(rows[0])
    vocab = _integer(vocab, "vocab")
    if not 1 <= vocab <= ctypes.c_size_t(-1).value:
        raise ValueError("vocab must be a positive size_t")
    if any(len(row) != vocab for row in rows):
        raise ValueError("every logit row must have vocab entries")
    if any(not 1 <= label < vocab for label in targets):
        raise ValueError("labels must be in [1, vocab)")

    cells = len(rows) * vocab
    logit_array = (ctypes.c_double * cells)(*(_logit(value) for row in rows for value in row))
    target_array = (ctypes.c_size_t * len(targets))(*targets)
    gradient = (ctypes.c_double * cells)()
    posterior = (ctypes.c_double * cells)()
    loss = ctypes.c_double()
    status = _native_align()(
        logit_array, len(rows), vocab, target_array, len(targets),
        ctypes.byref(loss), gradient, posterior,
    )
    if status == 2:
        raise ValueError("invalid dimensions or values for the CTC kernel")
    if status == 3:
        raise MemoryError("the CTC kernel could not allocate its working arrays")
    if status not in (0, 1):
        raise RuntimeError(f"unexpected CTC status {status}")

    return AlignmentResult(
        loss.value,
        tuple(tuple(gradient[start:start + vocab]) for start in range(0, cells, vocab)),
        tuple(tuple(posterior[start:start + vocab]) for start in range(0, cells, vocab)),
        status == 0,
    )


def _direction_value(value):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError("directions must contain finite numbers in [-1, 1]")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("directions must contain finite numbers in [-1, 1]") from error
    if not math.isfinite(result) or not -1.0 <= result <= 1.0:
        raise ValueError("directions must contain finite numbers in [-1, 1]")
    return result


def directional(logits, labels, directions, vocab=None):
    """Return the rate of change of the loss gradient along each direction.

    ``logits`` has shape [frames, vocab] with blank 0 and ``labels`` are integer
    IDs in [1, vocab). ``directions`` is one or more arrays of the same shape as
    ``logits`` whose components are finite numbers in [-1, 1]. The result holds
    one response matrix per direction; each matrix is the directional derivative
    of the CTC loss gradient (the Hessian-vector product along the direction).

    A direction constant within a frame gives an all-zero response, and adding a
    common per-frame offset to the logits never changes the response. An
    infeasible target reports ``feasible=False`` with zero-filled responses. A
    feasible alignment whose loss overflows still returns representable
    responses.
    """
    try:
        rows = tuple(tuple(row) for row in logits)
        targets = tuple(_integer(label, "label") for label in labels)
        direction_rows = tuple(tuple(tuple(row) for row in direction) for direction in directions)
    except TypeError as error:
        raise ValueError("expected logit rows, labels and direction arrays") from error

    if not direction_rows:
        raise ValueError("at least one direction is required")
    if vocab is None:
        if not rows:
            raise ValueError("vocab is required when there are no frames")
        vocab = len(rows[0])
    vocab = _integer(vocab, "vocab")
    if not 1 <= vocab <= ctypes.c_size_t(-1).value:
        raise ValueError("vocab must be a positive size_t")
    if any(len(row) != vocab for row in rows):
        raise ValueError("every logit row must have vocab entries")
    if any(not 1 <= label < vocab for label in targets):
        raise ValueError("labels must be in [1, vocab)")
    if any(len(direction) != len(rows) for direction in direction_rows) or any(
        len(row) != vocab for direction in direction_rows for row in direction
    ):
        raise ValueError("every direction must have the same shape as the logits")

    cells = len(rows) * vocab
    logit_array = (ctypes.c_double * cells)(*(_logit(value) for row in rows for value in row))
    target_array = (ctypes.c_size_t * len(targets))(*targets)
    direction_count = len(direction_rows)
    direction_array = (ctypes.c_double * (direction_count * cells))(
        *(
            _direction_value(value)
            for direction in direction_rows
            for row in direction
            for value in row
        )
    )
    response = (ctypes.c_double * (direction_count * cells))()
    status = _native_directional()(
        logit_array, len(rows), vocab, target_array, len(targets),
        direction_array, direction_count, response,
    )
    if status == 2:
        raise ValueError("invalid dimensions or values for the directional kernel")
    if status == 3:
        raise MemoryError("the directional kernel could not allocate its working arrays")
    if status not in (0, 1):
        raise RuntimeError(f"unexpected directional status {status}")

    return DirectionalResult(
        tuple(
            tuple(
                tuple(response[(d * len(rows) + t) * vocab + k] for k in range(vocab))
                for t in range(len(rows))
            )
            for d in range(direction_count)
        ),
        status == 0,
    )
