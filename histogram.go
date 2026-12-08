package stats

import (
	"math"
	"sort"
)

// Histogram calculates the histogram of a slice using the given
// number of equal-width bins over [min, max], returning the count
// of values in each bin along with the bins+1 bin edges. Each bin
// is half-open [edges[i], edges[i+1]) except the last, which also
// includes the maximum value, so the counts always sum to the
// input length. A NaN cannot be placed in any bin, so input
// containing a NaN returns ErrNaN. Input containing an infinite
// value returns ErrInfValue, and a finite range too narrow to
// divide into strictly increasing representable edges returns
// ErrBounds; in both cases no counts or edges are returned.
func Histogram(input Float64Data, bins int) ([]int, []float64, error) {

	if input.Len() == 0 {
		return nil, nil, ErrEmptyInput
	}

	if bins < 1 {
		return nil, nil, ErrBounds
	}

	if hasNaN(input) {
		return nil, nil, ErrNaN
	}

	// Disregard errors, since input is not empty
	min, _ := Min(input)
	max, _ := Max(input)

	// Infinite values cannot be placed into finite equal-width bins
	if math.IsInf(min, 0) || math.IsInf(max, 0) {
		return nil, nil, ErrInfValue
	}

	// Expand the range by 0.5 on each side like
	// numpy when all of the values are equal
	if min == max {
		min -= 0.5
		max += 0.5
	}

	// Build bins+1 equal-width bin edges from min to max. The
	// edges are interpolated rather than accumulated so that a
	// range spanning huge negative and positive values cannot
	// overflow to +Inf in the intermediate subtraction.
	edges := make([]float64, bins+1)
	nb := float64(bins)
	if max-min <= math.MaxFloat64 {
		for i := range edges {
			edges[i] = min + (max-min)*(float64(i)/nb)
		}
	} else {
		// max - min overflows, so interpolate between the halved
		// bounds, which is exact for values this large, and double
		// the results back so the edges stay finite
		hmin, hmax := min/2, max/2
		for i := range edges {
			edges[i] = 2 * (hmin + (hmax-hmin)*(float64(i)/nb))
		}
	}
	edges[0], edges[bins] = min, max

	// The edges must be finite and strictly increasing for every
	// bin to be a well-formed half-open interval; a range too
	// narrow for the requested bins collapses edges together
	for i := 0; i < bins; i++ {
		if !(edges[i] < edges[i+1]) {
			return nil, nil, ErrBounds
		}
	}

	// Count each value into the last bin whose left
	// edge does not exceed it, so the maximum value
	// lands in the final closed bin
	counts := make([]int, bins)
	for _, v := range input {
		i := sort.Search(len(edges), func(i int) bool { return edges[i] > v }) - 1
		if i == bins {
			i--
		}
		counts[i]++
	}

	return counts, edges, nil
}

// Histogram returns the counts and equal-width bin edges of the data
func (f Float64Data) Histogram(bins int) ([]int, []float64, error) {
	return Histogram(f, bins)
}
