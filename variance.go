package stats

import "math"

// _variance finds the variance for both population and sample data
func _variance(input Float64Data, sample int) (variance float64, err error) {

	if input.Len() == 0 {
		return math.NaN(), EmptyInputErr
	}

	v, e := scaledVariance(input, sample)
	return math.Ldexp(v, 2*e), nil
}

// scaledVariance returns the variance of the input divided by 2^(2e), where
// 2^e is near its largest magnitude. Squaring the scaled deviations cannot
// overflow or underflow, and scaling by a power of two is exact, so the
// variance is math.Ldexp(v, 2*e) and the standard deviation is
// math.Ldexp(math.Sqrt(v), e) even when the variance itself overflows.
func scaledVariance(input Float64Data, sample int) (variance float64, e int) {
	e = unitExponent(input)
	f := math.Ldexp(1, -e)

	// Sum the square of the mean subtracted from each number
	m, _ := Mean(input)
	m *= f

	for _, n := range input {
		d := n*f - m
		variance += d * d
	}

	// When getting the mean of the squared differences
	// "sample" will allow us to know if it's a sample
	// or population and wether to subtract by one or not
	return variance / float64((input.Len() - (1 * sample))), e
}

// Variance the amount of variation in the dataset
func Variance(input Float64Data) (sdev float64, err error) {
	return PopulationVariance(input)
}

// PopulationVariance finds the amount of variance within a population
func PopulationVariance(input Float64Data) (pvar float64, err error) {

	v, err := _variance(input, 0)
	if err != nil {
		return math.NaN(), err
	}

	return v, nil
}

// SampleVariance finds the amount of variance within a sample. It returns
// ErrTooFew for a single element, where the n-1 divisor is zero.
func SampleVariance(input Float64Data) (svar float64, err error) {

	if input.Len() == 1 {
		return math.NaN(), ErrTooFew
	}

	v, err := _variance(input, 1)
	if err != nil {
		return math.NaN(), err
	}

	return v, nil
}

// scaledCovariance computes the covariance of two columns in power-of-two
// scaled coordinates. It returns the scaled covariance together with
// e = e1+e2, where ei is the unit exponent of column i, so the covariance at
// the original scale is math.Ldexp(covariance, e).
//
// Each column is scaled by 2^-ei, which maps its largest magnitude into
// [0.5, 1) exactly (multiplying by a power of two only changes the exponent
// field). Centered cross products therefore stay bounded and cannot overflow
// or underflow, and opposite-sign products that cancel to zero at the true
// covariance no longer collapse into +Inf and -Inf whose sum is NaN. The
// accumulation order and denominators are unchanged from the public
// functions, so at ordinary scales rescaling recovers the original result
// bit-for-bit.
func scaledCovariance(data1, data2 Float64Data, sample int) (covariance float64, e int) {
	e1 := unitExponent(data1)
	e2 := unitExponent(data2)
	e = e1 + e2

	// Scale the means with the same exact power of two as the values, so the
	// scaled centered differences are the original centered differences
	// shifted by 2^-ei.
	m1, _ := Mean(data1)
	m2, _ := Mean(data2)
	scaledMean1 := math.Ldexp(m1, -e1)
	scaledMean2 := math.Ldexp(m2, -e2)

	n := float64(data1.Len())

	if sample == 1 {
		// Running mean of the centered cross products, the same recurrence
		// as Covariance; the n/(n-1) correction yields the sample covariance.
		var ss float64
		for i := 0; i < data1.Len(); i++ {
			delta1 := math.Ldexp(data1.Get(i), -e1) - scaledMean1
			delta2 := math.Ldexp(data2.Get(i), -e2) - scaledMean2
			product := delta1 * delta2
			ss += (product - ss) / float64(i+1)
		}
		return ss * n / (n - 1), e
	}

	// Sum the centered cross products for the population covariance.
	var sum float64
	for i := 0; i < data1.Len(); i++ {
		delta1 := math.Ldexp(data1.Get(i), -e1) - scaledMean1
		delta2 := math.Ldexp(data2.Get(i), -e2) - scaledMean2
		sum += delta1 * delta2
	}

	return sum / n, e
}

// Covariance is a measure of how much two sets of data change. It is the
// sample covariance, so it returns ErrTooFew for a single pair.
func Covariance(data1, data2 Float64Data) (float64, error) {

	l1 := data1.Len()
	l2 := data2.Len()

	if l1 == 0 || l2 == 0 {
		return math.NaN(), EmptyInputErr
	}

	if l1 != l2 {
		return math.NaN(), SizeErr
	}

	if l1 == 1 {
		return math.NaN(), ErrTooFew
	}

	covariance, e := scaledCovariance(data1, data2, 1)
	return math.Ldexp(covariance, e), nil
}

// CovariancePopulation computes covariance for entire population between two variables.
func CovariancePopulation(data1, data2 Float64Data) (float64, error) {

	l1 := data1.Len()
	l2 := data2.Len()

	if l1 == 0 || l2 == 0 {
		return math.NaN(), EmptyInputErr
	}

	if l1 != l2 {
		return math.NaN(), SizeErr
	}

	covariance, e := scaledCovariance(data1, data2, 0)
	return math.Ldexp(covariance, e), nil
}
