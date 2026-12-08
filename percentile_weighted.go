package stats

import (
	"math"
	"sort"
)

// PercentileWeighted finds the weighted percentile of a slice of floats
// using the weighted empirical CDF (inverse CDF / nearest-rank method).
//
// For a given percent p, it returns the smallest data value x such that
// the cumulative weight of all values <= x is at least p% of the total
// weight. This matches the behavior of Python's statsmodels
// DescrStatsW.quantile.
//
// The data and weights slices must be the same length. Weights must be
// non-negative and at least one weight must be positive. The percent
// parameter must be greater than 0 and at most 100.
//
// The result depends only on the ratios between weights, so multiplying
// every weight by the same positive factor leaves it unchanged. Weights are
// rescaled by a power of two derived from the largest weight before any
// cumulative sum is taken: the scaled weights lie in [0, 1] and the rescale
// is a pure exponent change, so total and cumulative weights can neither
// overflow nor lose a common scale to underflow. This keeps the result
// stable when, for example, both weights are math.MaxFloat64.
func PercentileWeighted(data, weights Float64Data, percent float64) (percentile float64, err error) {
	l := data.Len()
	if l == 0 {
		return math.NaN(), ErrEmptyInput
	}

	if weights.Len() != l {
		return math.NaN(), ErrSize
	}

	if math.IsNaN(percent) || percent <= 0 || percent > 100 {
		return math.NaN(), ErrBounds
	}

	// Validate the weights and locate the largest one. The weighted CDF
	// only uses weight ratios, so the largest weight sets the scale for
	// the normalization below.
	var maxWeight float64
	for i := 0; i < l; i++ {
		if weights[i] < 0 {
			return math.NaN(), ErrNegative
		}
		if weights[i] > maxWeight {
			maxWeight = weights[i]
		}
	}

	if maxWeight == 0 {
		return math.NaN(), ErrBounds
	}

	// math.Frexp returns maxWeight = mantissa * 2^e with mantissa in
	// [0.5, 1). Scaling each weight by 2^-e (math.Ldexp) puts the largest
	// scaled weight in [0.5, 1); the operation only adjusts the exponent
	// and is exact for every representable weight that stays in range.
	_, e := math.Frexp(maxWeight)

	// Build sorted pairs by data value, carrying the scaled weight.
	type pair struct {
		value  float64
		weight float64
	}
	pairs := make([]pair, l)
	totalWeight := 0.0
	for i := 0; i < l; i++ {
		scaledWeight := math.Ldexp(weights[i], -e)
		pairs[i] = pair{value: data[i], weight: scaledWeight}
		totalWeight += scaledWeight
	}

	sort.Slice(pairs, func(i, j int) bool {
		return pairs[i].value < pairs[j].value
	})

	// Find the smallest value where cumulative weight >= target
	target := (percent / 100) * totalWeight
	cumWeight := 0.0
	result := pairs[l-1].value
	for i := 0; i < l; i++ {
		cumWeight += pairs[i].weight
		if cumWeight >= target {
			result = pairs[i].value
			break
		}
	}

	return result, nil
}
