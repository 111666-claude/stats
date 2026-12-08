package stats_test

import (
	"math"
	"testing"

	"github.com/montanaflynn/stats"
)

// TestWeightedMeanTinyProducts is the regression for products of tiny data
// and tiny weights underflowing to zero: the naive sum then returned 0 with a
// nil error even though the weighted mean is representable at the data scale.
func TestWeightedMeanTinyProducts(t *testing.T) {
	// (1e-200*1e-200 + 2e-200*1e-200) / (1e-200 + 1e-200) = 1.5e-200
	data := stats.Float64Data{1e-200, 2e-200}
	weights := stats.Float64Data{1e-200, 1e-200}

	got, err := stats.WeightedMean(data, weights)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := 1.5e-200
	if got != want {
		t.Errorf("WeightedMean = %.17g (bits %016x), want %.17g (bits %016x)",
			got, math.Float64bits(got), want, math.Float64bits(want))
	}

	// Unequal tiny weights and data at the same scale:
	// (1e-200*1e-200 + 2e-200*2e-200) / 3e-200 = 5/3 * 1e-200.
	got, err = stats.WeightedMean(
		stats.Float64Data{1e-200, 2e-200},
		stats.Float64Data{1e-200, 2e-200},
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !close(got, 5.0/3.0*1e-200) {
		t.Errorf("unequal tiny weights: got %.17g, want %.17g", got, 5.0/3.0*1e-200)
	}

	// The same data with unit weights gives the same scale-correct answer.
	got, err = stats.WeightedMean(data, stats.Float64Data{1, 1})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != want {
		t.Errorf("unit weights: got %.17g, want %.17g", got, want)
	}
}

// TestWeightedMeanWeightScaleInvariance checks that multiplying every weight
// by a common positive factor, including factors at the extremes of the
// float64 exponent range, leaves the weighted mean unchanged.
func TestWeightedMeanWeightScaleInvariance(t *testing.T) {
	data := stats.Float64Data{1.5, 2.5, 3.5, 0.25, 9.0}
	baseWeights := stats.Float64Data{1.1, 2.2, 3.3, 0.7, 4.4}

	base, err := stats.WeightedMean(data, baseWeights)
	if err != nil {
		t.Fatalf("base call: %v", err)
	}

	for _, scale := range []float64{1e-300, 1e-200, 1e-100, 1e-50, 0.5, 2, 1e50, 1e100, 1e200, 1e300} {
		scaledWeights := make(stats.Float64Data, len(baseWeights))
		for i, w := range baseWeights {
			scaledWeights[i] = w * scale
		}
		got, err := stats.WeightedMean(data, scaledWeights)
		if err != nil {
			t.Errorf("scale %g: unexpected error %v", scale, err)
			continue
		}
		if !tolerance(got, base, 1e-12) {
			t.Errorf("scale %g: got %.17g, want %.17g", scale, got, base)
		}
		if got < wmTestMin(data) || got > wmTestMax(data) {
			t.Errorf("scale %g: result %v outside data range [%v, %v]",
				scale, got, wmTestMin(data), wmTestMax(data))
		}
	}

	// The flagship tiny pair is invariant to the weight scale down to and
	// up from the tiny weights themselves, bit for bit.
	tinyData := stats.Float64Data{1e-200, 2e-200}
	want := 1.5e-200
	for _, w := range []stats.Float64Data{
		{1e-200, 1e-200},
		{1, 1},
		{1e200, 1e200},
		{2e-200, 2e-200},
	} {
		got, err := stats.WeightedMean(tinyData, w)
		if err != nil {
			t.Errorf("weights %v: unexpected error %v", w, err)
			continue
		}
		if got != want {
			t.Errorf("weights %v: got %.17g bits %016x, want %.17g bits %016x",
				w, got, math.Float64bits(got), want, math.Float64bits(want))
		}
	}
}

// TestWeightedMeanExtremeAndCancellation adds rows for extremely large
// weights, weight-sum overflow with tiny data, and positive/negative
// cancellation at both huge and tiny scales.
func TestWeightedMeanExtremeAndCancellation(t *testing.T) {
	m := math.MaxFloat64
	for _, c := range []struct {
		name    string
		data    stats.Float64Data
		weights stats.Float64Data
		want    float64
	}{
		{
			name:    "equal max weights",
			data:    stats.Float64Data{1, 2},
			weights: stats.Float64Data{m, m},
			want:    1.5,
		},
		{
			// The weight sum overflows to Inf and the naive division yields
			// zero, but the mean of the tiny data is representable.
			name:    "overflowing weight sum with tiny data",
			data:    stats.Float64Data{1e-300, 2e-300},
			weights: stats.Float64Data{m, m},
			want:    1.5e-300,
		},
		{
			name:    "huge scale cancellation",
			data:    stats.Float64Data{1e308, -1e308, 1e308, 5},
			weights: stats.Float64Data{1, 2, 3, 4},
			want:    2e307,
		},
		{
			// Every tiny product underflows; the signed combination still
			// resolves at the data scale. (1 - 1 + 1 + 2) / 4 * 1e-200.
			name:    "tiny scale cancellation",
			data:    stats.Float64Data{1e-200, -1e-200, 1e-200, 2e-200},
			weights: stats.Float64Data{1e-200, 1e-200, 1e-200, 1e-200},
			want:    7.5e-201,
		},
		{
			name:    "tiny positive and negative observations",
			data:    stats.Float64Data{1e-200, -2e-200},
			weights: stats.Float64Data{1e-200, 1e-200},
			want:    -5e-201,
		},
	} {
		got, err := stats.WeightedMean(c.data, c.weights)
		if err != nil {
			t.Errorf("%s: unexpected error: %v", c.name, err)
			continue
		}
		if !close(got, c.want) {
			t.Errorf("%s: got %.17g, want %.17g", c.name, got, c.want)
		}
		lo, hi := wmTestRangeBounds(c.data, c.weights)
		if !math.IsNaN(got) && (got < lo || got > hi) {
			t.Errorf("%s: result %.17g outside positive-weight range [%v, %v]", c.name, got, lo, hi)
		}
	}
}

// TestWeightedMeanRangeProperty sweeps deterministic extreme inputs and
// verifies the mean stays within the range of observations carrying positive
// weights.
func TestWeightedMeanRangeProperty(t *testing.T) {
	m := math.MaxFloat64
	cases := []struct {
		data    stats.Float64Data
		weights stats.Float64Data
	}{
		{stats.Float64Data{1e-200, 2e-200}, stats.Float64Data{1e-200, 1e-200}},
		{stats.Float64Data{5e-324, 1e-320, 0, 2e-323}, stats.Float64Data{1, 2, 3, 4}},
		{stats.Float64Data{m, m, m, m}, stats.Float64Data{1, 2, 3, 4}},
		{stats.Float64Data{-m, -m}, stats.Float64Data{1, 3}},
		{stats.Float64Data{1e308, -1e308, 1e308, 5}, stats.Float64Data{1, 2, 3, 4}},
		{stats.Float64Data{1e-300, 2e-300}, stats.Float64Data{m, m}},
		{stats.Float64Data{0.4, 5.5, 9.0, -3.2}, stats.Float64Data{1e-200, 1e200, 1, 0}},
	}
	for i, c := range cases {
		got, err := stats.WeightedMean(c.data, c.weights)
		if err != nil {
			t.Errorf("case %d: unexpected error: %v", i, err)
			continue
		}
		if math.IsNaN(got) || math.IsInf(got, 0) {
			t.Errorf("case %d: non-finite result %v for finite inputs", i, got)
			continue
		}
		lo, hi := wmTestRangeBounds(c.data, c.weights)
		if got < lo || got > hi {
			t.Errorf("case %d: result %.17g outside range [%v, %v]", i, got, lo, hi)
		}
	}
}

func wmTestMin(xs stats.Float64Data) float64 {
	m := math.Inf(1)
	for _, x := range xs {
		m = math.Min(m, x)
	}
	return m
}

func wmTestMax(xs stats.Float64Data) float64 {
	m := math.Inf(-1)
	for _, x := range xs {
		m = math.Max(m, x)
	}
	return m
}

// wmTestRangeBounds returns the min and max data value among entries whose
// weight is strictly positive.
func wmTestRangeBounds(data, weights stats.Float64Data) (lo, hi float64) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for i, w := range weights {
		if w > 0 {
			lo = math.Min(lo, data[i])
			hi = math.Max(hi, data[i])
		}
	}
	return lo, hi
}
