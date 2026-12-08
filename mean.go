package stats

import "math"

// Mean gets the average of a slice of numbers
func Mean(input Float64Data) (float64, error) {

	if input.Len() == 0 {
		return math.NaN(), EmptyInputErr
	}

	sum, _ := input.Sum()
	l := float64(input.Len())

	// The sum of finite values near math.MaxFloat64 can overflow even
	// though the mean cannot, so sum again scaled down by a power of two
	// at least the length, which is exact, and scale the mean back up.
	if math.IsInf(sum, 0) {
		_, e := math.Frexp(l)
		sum = 0
		for _, n := range input {
			sum += math.Ldexp(n, -e)
		}
		return math.Ldexp(sum/l, e), nil
	}

	return sum / l, nil
}

// GeometricMean gets the geometric mean for a slice of numbers
func GeometricMean(input Float64Data) (float64, error) {

	l := input.Len()
	if l == 0 {
		return math.NaN(), EmptyInputErr
	}

	// Get the sum of all the numbers natural logs and return an
	// error for values that cannot be included in geometric mean
	var p float64
	for _, n := range input {
		if n < 0 {
			return math.NaN(), NegativeErr
		} else if n == 0 {
			return math.NaN(), ZeroErr
		}
		p += math.Log(n)
	}

	return math.Exp(p / float64(l)), nil
}

// HarmonicMean gets the harmonic mean for a slice of numbers
func HarmonicMean(input Float64Data) (float64, error) {

	l := input.Len()
	if l == 0 {
		return math.NaN(), EmptyInputErr
	}

	// Validate the values in input order, keeping the historical error
	// semantics: the first negative or zero element encountered wins.
	m := input[0]
	for _, n := range input {
		if n < 0 {
			return math.NaN(), NegativeErr
		} else if n == 0 {
			return math.NaN(), ZeroErr
		}
		if n < m {
			m = n
		}
	}

	// The direct formula l / Σ(1/n) loses the result at extreme scales:
	// for subnormal inputs such as 1e-320 the reciprocal 1/n overflows
	// to +Inf (1/1e-320 = 1e320 > MaxFloat64), so the mean becomes 0,
	// while reciprocals of values near MaxFloat64 round down enough that
	// the final division overflows to +Inf (e.g. [MaxFloat64,
	// MaxFloat64]). Scale every reciprocal by the minimum m instead:
	//
	//	HM = l / Σ(1/n) = m * l / Σ(m/n)
	//
	// Because m is the smallest input, each normalized term m/n lies in
	// (0, 1] and the term for m itself is exactly 1, so the sum stays
	// finite and positive without any reciprocal overflow or underflow.
	var scaledSum float64
	for _, n := range input {
		scaledSum += m / n
	}

	// Scale the final product by a power of two as well, so rounding in
	// m*(l/scaledSum) can never produce an infinite result either.
	q := float64(l) / scaledSum
	mant, exp := math.Frexp(m)
	return math.Ldexp(mant*q, exp), nil
}
