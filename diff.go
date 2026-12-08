package stats

import "math"

// Diff calculates the successive differences of the input slice,
// returning input[i] - input[i-1] for each i in 1..len(input)-1.
// The output has length len(input) - 1; a single-element input
// returns an empty slice.
func Diff(input Float64Data) ([]float64, error) {

	if input.Len() == 0 {
		return nil, ErrEmptyInput
	}

	diff := make([]float64, input.Len()-1)

	for i := 1; i < input.Len(); i++ {
		diff[i-1] = input[i] - input[i-1]
	}

	return diff, nil
}

// PercentChange calculates the fractional change between successive
// elements of the input slice, returning
// (input[i] - input[i-1]) / input[i-1] for each i in 1..len(input)-1.
// The output has length len(input) - 1; a single-element input
// returns an empty slice. A zero denominator follows IEEE 754
// semantics, yielding +Inf, -Inf, or NaN (for 0/0), matching the
// behavior of pandas pct_change.
//
// When both operands are finite but their subtraction overflows
// (opposite-sign values near math.MaxFloat64, such as 1e308 to -1e308),
// the algebraically identical ratio form input[i]/input[i-1] - 1 is
// used instead, so the change stays finite instead of becoming Inf.
// The subtraction form is kept everywhere else because it preserves the
// representable precision of nearly equal values that the ratio form
// would lose to cancellation.
func PercentChange(input Float64Data) ([]float64, error) {

	if input.Len() == 0 {
		return nil, ErrEmptyInput
	}

	change := make([]float64, input.Len()-1)

	for i := 1; i < input.Len(); i++ {
		prev, curr := input[i-1], input[i]
		diff := curr - prev
		if math.IsInf(diff, 0) && !math.IsInf(prev, 0) && !math.IsInf(curr, 0) {
			// Finite operands whose difference overflowed: the ratio
			// form cannot overflow here because |curr| and |prev| are
			// within a factor of two of each other when their sum does.
			change[i-1] = curr/prev - 1
			continue
		}
		change[i-1] = diff / prev
	}

	return change, nil
}

// Diff returns the successive differences of the data
func (f Float64Data) Diff() ([]float64, error) { return Diff(f) }

// PercentChange returns the fractional change between successive elements of the data
func (f Float64Data) PercentChange() ([]float64, error) { return PercentChange(f) }
