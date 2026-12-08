package stats

import "math"

// productMode is the state of the cumulative product after the values
// processed so far. A product of finite nonzero values stays productFinite
// even while its float64 representation overflows to Inf or underflows to
// zero, so a later value can bring it back into range.
type productMode uint8

const (
	// productFinite tracks a product of finite nonzero values. Its output
	// may be Inf or zero if the magnitude is temporarily outside the
	// float64 range, but the scale is kept.
	productFinite productMode = iota
	// productZero follows an input factor that is exactly zero; the
	// product stays zero with the accumulated sign until Inf or NaN.
	productZero
	// productInf follows an input factor that is exactly infinite; the
	// product stays infinite, flipping sign, until it meets zero or NaN.
	productInf
	// productNaN follows an input factor that is NaN; NaN absorbs all.
	productNaN
)

// productSign returns ±1 according to the sign bit of v, so negative zero
// contributes its sign the way IEEE 754 multiplication does.
func productSign(v float64) float64 {
	if math.Signbit(v) {
		return -1
	}
	return 1
}

// mantissaExponent holds the magnitude of a nonzero float64 as m * 2^e
// with m in [0.5, 1). Splitting the value this way keeps the scale of a
// product that float64 itself can no longer represent.
type mantissaExponent struct {
	m float64
	e int
}

// newMantissaExponent splits the magnitude of a finite nonzero value.
// math.Frexp is exact for subnormals too, so no precision is lost at the
// bottom of the float64 range.
func newMantissaExponent(v float64) mantissaExponent {
	m, e := math.Frexp(math.Abs(v))
	return mantissaExponent{m, e}
}

// mul returns v * w with the mantissa renormalized into [0.5, 1). Both
// mantissas start in [0.5, 1), so m stays in [0.25, 1) and at most one
// rescaling by a power of two is needed.
func (v mantissaExponent) mul(w mantissaExponent) mantissaExponent {
	m := v.m * w.m
	e := v.e + w.e
	if m >= 1 {
		return mantissaExponent{m / 2, e + 1}
	}
	if m < 0.5 {
		return mantissaExponent{m * 2, e - 1}
	}
	return mantissaExponent{m, e}
}

// float64 returns the tracked magnitude rounded to float64: Inf when it is
// above the float64 range and 0 when it is below it. The sign is applied
// after rounding, so a negative product never becomes -Inf midway only to
// become finite again later.
func (v mantissaExponent) float64(sign float64) float64 {
	r := math.Ldexp(v.m, v.e)
	if sign < 0 {
		r = -r
	}
	return r
}

// CumulativeProduct calculates the cumulative product of the input slice.
//
// The magnitude of the product is tracked as a mantissa and a power-of-two
// exponent, so an intermediate product outside the float64 range does not
// destroy its scale. A later factor that brings the true product back into
// the float64 range yields the correct finite value instead of leaving the
// rest of the result Inf or zero.
//
// Explicit non-finite values keep their usual IEEE 754 behaviour: a NaN
// absorbs every later value, an infinite factor makes the product infinite
// from then on (flipping sign with negative factors, NaN once it meets
// zero), and a zero factor makes the product zero, with the sign of the
// accumulated product, until an infinite or NaN factor appears. A product
// that overflowed because of its magnitude is not such an infinity: a
// factor that brings it back into range recovers a finite value, and a zero
// factor makes it zero.
//
// Each output is the true product rounded once to float64. Whenever the
// ordinary left-to-right float64 product stays in the normal range, the
// results are bit for bit the same. A true product below the normal range
// is rounded once to the nearest subnormal instead of being rounded at
// every intermediate step.
func CumulativeProduct(input Float64Data) ([]float64, error) {

	if input.Len() == 0 {
		return Float64Data{}, ErrEmptyInput
	}

	cumProduct := make([]float64, input.Len())

	mode := productFinite
	sign := 1.0
	var scale mantissaExponent

	first := input[0]
	switch {
	case math.IsNaN(first):
		mode = productNaN
	case math.IsInf(first, 0):
		mode = productInf
		sign = productSign(first)
	case first == 0:
		mode = productZero
		sign = productSign(first)
	default:
		sign = productSign(first)
		scale = newMantissaExponent(first)
	}
	cumProduct[0] = first

	for i := 1; i < input.Len(); i++ {
		val := input[i]
		switch mode {
		case productNaN:
			// NaN absorbs every later value.
			cumProduct[i] = math.NaN()

		case productZero:
			// A zero factor keeps the product zero, with the sign of the
			// accumulated product, until Inf or NaN appears: Inf * 0 is NaN
			// and NaN * 0 is NaN.
			if math.IsNaN(val) || math.IsInf(val, 0) {
				mode = productNaN
				cumProduct[i] = math.NaN()
			} else {
				sign *= productSign(val)
				cumProduct[i] = math.Copysign(0, sign)
			}

		case productInf:
			// An infinite factor from the input behaves as it always has:
			// it dominates finite factors, flips sign on a negative factor,
			// and 0 * Inf is NaN.
			if math.IsNaN(val) || val == 0 {
				mode = productNaN
				cumProduct[i] = math.NaN()
			} else {
				sign *= productSign(val)
				cumProduct[i] = math.Copysign(math.Inf(1), sign)
			}

		default: // productFinite
			switch {
			case math.IsNaN(val):
				mode = productNaN
				cumProduct[i] = math.NaN()
			case math.IsInf(val, 0):
				sign *= productSign(val)
				mode = productInf
				cumProduct[i] = math.Copysign(math.Inf(1), sign)
			case val == 0:
				sign *= productSign(val)
				mode = productZero
				cumProduct[i] = math.Copysign(0, sign)
			default:
				sign *= productSign(val)
				scale = scale.mul(newMantissaExponent(val))
				cumProduct[i] = scale.float64(sign)
			}
		}
	}

	return cumProduct, nil
}

// CumulativeMax calculates the cumulative maximum of the input slice.
// Like NumPy's maximum.accumulate, every value from the first NaN
// onward is NaN.
func CumulativeMax(input Float64Data) ([]float64, error) {

	if input.Len() == 0 {
		return Float64Data{}, ErrEmptyInput
	}

	cumMax := make([]float64, input.Len())

	for i, val := range input {
		if i == 0 || val > cumMax[i-1] || math.IsNaN(val) {
			cumMax[i] = val
		} else {
			cumMax[i] = cumMax[i-1]
		}
	}

	return cumMax, nil
}

// CumulativeMin calculates the cumulative minimum of the input slice.
// Like NumPy's minimum.accumulate, every value from the first NaN
// onward is NaN.
func CumulativeMin(input Float64Data) ([]float64, error) {

	if input.Len() == 0 {
		return Float64Data{}, ErrEmptyInput
	}

	cumMin := make([]float64, input.Len())

	for i, val := range input {
		if i == 0 || val < cumMin[i-1] || math.IsNaN(val) {
			cumMin[i] = val
		} else {
			cumMin[i] = cumMin[i-1]
		}
	}

	return cumMin, nil
}

// CumulativeProduct calculates the cumulative product of the data
func (f Float64Data) CumulativeProduct() ([]float64, error) {
	return CumulativeProduct(f)
}

// CumulativeMax calculates the cumulative maximum of the data
func (f Float64Data) CumulativeMax() ([]float64, error) {
	return CumulativeMax(f)
}

// CumulativeMin calculates the cumulative minimum of the data
func (f Float64Data) CumulativeMin() ([]float64, error) {
	return CumulativeMin(f)
}
