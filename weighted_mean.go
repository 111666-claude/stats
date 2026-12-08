package stats

import "math"

// WeightedMean finds the weighted mean of a slice of floats, defined as
// the sum of each data value multiplied by its weight divided by the sum
// of all the weights. This matches the behavior of Python's
// numpy.average with the weights argument.
//
// The data and weights slices must be the same length. Weights must be
// non-negative and at least one weight must be positive.
//
// The result is a convex combination of the data, so it lies within the
// range of the observations that have a positive weight. Extreme scales
// are handled without overflow or underflow whenever the result itself
// is representable: products of tiny data and tiny weights that would
// round to zero, and weight sums near math.MaxFloat64, are recomputed
// with exact power-of-two scaling and normalized weight shares.
func WeightedMean(data, weights Float64Data) (float64, error) {
	l := data.Len()
	if l == 0 {
		return math.NaN(), ErrEmptyInput
	}

	if weights.Len() != l {
		return math.NaN(), ErrSize
	}

	weightedSum := 0.0
	totalWeight := 0.0
	productUnderflowed := false
	lo, hi := math.Inf(1), math.Inf(-1)
	for i := 0; i < l; i++ {
		w := weights[i]
		if w < 0 {
			return math.NaN(), ErrNegative
		}
		x := data[i]
		if w > 0 {
			if x < lo {
				lo = x
			}
			if x > hi {
				hi = x
			}
		}
		product := x * w
		// A nonzero product rounding to zero means the direct
		// accumulation lost a term to underflow.
		if product == 0 && x != 0 && w != 0 {
			productUnderflowed = true
		}
		weightedSum += product
		totalWeight += w
	}

	if totalWeight == 0 {
		return math.NaN(), ErrZero
	}

	mean := weightedSum / totalWeight

	// The direct result is unchanged for ordinary magnitudes. Recompute
	// with scaled normalized shares only when the naive arithmetic has
	// collapsed: an infinite or NaN mean (products or sums overflowed, or
	// an infinite/NaN input), an overflowing weight sum whose division can
	// only yield zero, or a zero mean after a product underflowed (tiny
	// data and tiny weights whose products vanish even though the mean is
	// representable at the data scale).
	if !math.IsInf(mean, 0) && !math.IsNaN(mean) &&
		!math.IsInf(totalWeight, 0) &&
		!(productUnderflowed && mean == 0) {
		// The exact weighted mean is a convex combination of the data with
		// positive weights; rounding can only nudge it an ulp outside.
		return math.Max(lo, math.Min(mean, hi)), nil
	}

	return weightedMeanStable(data, weights), nil
}

// weightedMeanStable computes the weighted mean as the convex combination
// sum(share_i * data_i) with share_i = weight_i / sum(weights). The weights
// and data are each scaled down by an exact power of two derived from their
// largest magnitude before any product is formed, so no intermediate product
// or sum can overflow or underflow while the result is representable. The
// combination is clamped to the range of the data values with positive
// weights, which the exact weighted mean cannot leave.
func weightedMeanStable(data, weights Float64Data) float64 {
	l := len(data)

	// Scale the weights so the largest scaled weight is in [0.5, 1);
	// the scaled weight sum is then finite for any slice length.
	wmax := 0.0
	for _, w := range weights {
		if w > wmax {
			wmax = w
		}
	}
	_, we := math.Frexp(wmax)
	scaledWeightSum := 0.0
	for i := 0; i < l; i++ {
		scaledWeightSum += math.Ldexp(weights[i], -we)
	}

	// Scale the data the same way so the combination is summed at unit
	// magnitude instead of at 1e±308 where products lose their scale.
	// The scale comes only from observations with a positive weight; a
	// zero-weight extreme value must not shrink the scale for the rest.
	xmax := 0.0
	lo, hi := math.Inf(1), math.Inf(-1)
	for i := 0; i < l; i++ {
		w := weights[i]
		if !(w > 0) {
			continue
		}
		x := data[i]
		if a := math.Abs(x); a > xmax {
			xmax = a
		}
		if x < lo {
			lo = x
		}
		if x > hi {
			hi = x
		}
	}
	_, xe := math.Frexp(xmax)

	scaledMean := 0.0
	for i := 0; i < l; i++ {
		share := math.Ldexp(weights[i], -we) / scaledWeightSum
		scaledMean += share * math.Ldexp(data[i], -xe)
	}

	// Rounding the shares and the sum can carry the combination a fraction
	// outside the weighted range; clamp in scaled space before scaling back
	// and again on the final result, since the scaled extrema are rounded too.
	loScaled := math.Ldexp(lo, -xe)
	hiScaled := math.Ldexp(hi, -xe)
	scaledMean = math.Max(loScaled, math.Min(scaledMean, hiScaled))
	mean := math.Ldexp(scaledMean, xe)
	return math.Max(lo, math.Min(mean, hi))
}

// WeightedMean finds the weighted mean of the data using the given weights
func (f Float64Data) WeightedMean(weights Float64Data) (float64, error) {
	return WeightedMean(f, weights)
}
