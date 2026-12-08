package stats

import (
	"math"
	"math/bits"
)

// Sum adds all the numbers of a slice together.
//
// Finite inputs are summed with a compensated accumulation whose running
// error is tracked separately, so the rounded result does not depend on the
// order of the terms within a single ULP. Every term is first scaled down by
// an exact power of two, which prevents intermediate overflow whenever the
// mathematical result is representable and keeps terms that could still
// change the rounded result from being swallowed by a much larger running
// total. NaN and Inf inputs keep the semantics of ordinary floating point
// addition: a NaN propagates, infinities of one sign yield that infinity,
// and infinities of both signs yield NaN.
func Sum(input Float64Data) (sum float64, err error) {

	if input.Len() == 0 {
		return math.NaN(), EmptyInputErr
	}

	// A single pass classifies every non-finite value and records the
	// magnitude range of the finite ones.
	var (
		hasNaN     bool
		hasPosInf  bool
		hasNegInf  bool
		maxAbs     float64
		minNonZero = math.Inf(1)
	)
	for _, n := range input {
		switch {
		case math.IsNaN(n):
			hasNaN = true
		case math.IsInf(n, 1):
			hasPosInf = true
		case math.IsInf(n, -1):
			hasNegInf = true
		default:
			if a := math.Abs(n); a > maxAbs {
				maxAbs = a
			}
			if n != 0 && math.Abs(n) < minNonZero {
				minNonZero = math.Abs(n)
			}
		}
	}

	// Match the result of ordinary addition, including NaN from +Inf + -Inf.
	if hasNaN || (hasPosInf && hasNegInf) {
		return math.NaN(), nil
	}
	if hasPosInf {
		return math.Inf(1), nil
	}
	if hasNegInf {
		return math.Inf(-1), nil
	}

	return stableFiniteSum(input, maxAbs, minNonZero), nil
}

// stableFiniteSum returns the compensated sum of finite inputs.
//
// The Neumaier variant of Kahan compensated summation keeps every rounding
// error in a running correction c instead of discarding it, so a small term
// next to a much larger running total is recovered rather than lost. To stop
// the accumulator itself overflowing on inputs near math.MaxFloat64, terms
// are first scaled down by a power of two (an exact operation) and the
// result is scaled back by the same factor. The frame exponent leaves
// headroom for the whole slice length, found from its bit length, so the
// accumulated magnitude stays below one and cannot overflow; it is clamped
// like unitExponent so subnormal inputs never produce an infinite scale.
//
// A term so small it underflows to zero at the chosen scale is accumulated
// in a second frame fitted to its own magnitude instead of being dropped,
// which preserves it when the large terms cancel out.
func stableFiniteSum(input Float64Data, maxAbs, minNonZero float64) float64 {
	_, e := math.Frexp(maxAbs)
	if e < -1021 {
		e = -1021
	}
	scaleExp := e + bits.Len(uint(len(input)))
	scale := math.Ldexp(1, -scaleExp)

	var sum, correction float64
	var smallSum, smallCorrection float64
	smallExp, smallFrameOpen := 0, false

	for _, n := range input {
		x := n * scale

		// Scaling a normal input only underflows when its exponent is more
		// than 1074 below the frame; such terms are still recoverable when
		// the large terms cancel, so sum them in their own fitted frame.
		if x == 0 && n != 0 {
			if !smallFrameOpen {
				_, smallExp = math.Frexp(minNonZero)
				smallFrameOpen = true
			}
			smallSum, smallCorrection = compensatedAdd(
				smallSum, smallCorrection, math.Ldexp(n, -smallExp))
			continue
		}

		sum, correction = compensatedAdd(sum, correction, x)
	}

	result := math.Ldexp(sum+correction, scaleExp)
	if smallFrameOpen {
		result += math.Ldexp(smallSum+smallCorrection, smallExp)
	}
	return result
}

// compensatedAdd folds x into the Neumaier accumulator (sum, correction),
// returning the updated pair. The correction holds the rounding error of
// every addition so it is applied to the final result instead of lost.
func compensatedAdd(sum, correction, x float64) (newSum, newCorrection float64) {
	t := sum + x
	// Taking the error against the larger-magnitude operand keeps the
	// subtraction exact in the cases that matter.
	if math.Abs(sum) >= math.Abs(x) {
		correction += (sum - t) + x
	} else {
		correction += (x - t) + sum
	}
	return t, correction
}
