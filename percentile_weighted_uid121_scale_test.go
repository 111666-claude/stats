package stats_test

import (
	"math"
	"reflect"
	"testing"

	"github.com/montanaflynn/stats"
)

// This file contains the regression checks for the weighted empirical CDF
// scale-distortion fix (feedback uid121): PercentileWeighted must depend
// only on weight ratios, so a common positive rescaling of the weights --
// including scales that overflow a naive total such as two MaxFloat64
// weights -- must not change the selected value.

// TestPercentileWeightedUID121MaxScaleRegression is the reported bug:
// data=[1,2] with equal weights [1,1] and with both weights at
// math.MaxFloat64 must agree; in particular 25% must return 1 in both.
// A raw total of the MaxFloat64 pair overflows to +Inf, which made the
// 25th percentile fall through to the second value.
func TestPercentileWeightedUID121MaxScaleRegression(t *testing.T) {
	data := stats.Float64Data{1, 2}

	rUnit, err := stats.PercentileWeighted(data, stats.Float64Data{1, 1}, 25)
	if err != nil {
		t.Fatalf("unit weights: unexpected error: %v", err)
	}
	rMax, err := stats.PercentileWeighted(data, stats.Float64Data{math.MaxFloat64, math.MaxFloat64}, 25)
	if err != nil {
		t.Fatalf("maxfloat weights: unexpected error: %v", err)
	}
	if rUnit != 1.0 || rMax != 1.0 {
		t.Errorf("25th percentile: unit weights got %v, maxfloat weights got %v; want both 1", rUnit, rMax)
	}

	// For two equal weights the first value carries half the total weight, so
	// the >= tie rule selects it through percent 50 and the second value
	// above 50. Both weight scales must agree at every point.
	want := map[float64]float64{
		1: 1, 10: 1, 24: 1, 25: 1, 49: 1, 50: 1,
		51: 2, 75: 2, 99: 2, 100: 2,
	}
	for _, weights := range []stats.Float64Data{
		{1, 1},
		{math.MaxFloat64, math.MaxFloat64},
	} {
		for p, expected := range want {
			got, err := stats.PercentileWeighted(data, weights, p)
			if err != nil {
				t.Fatalf("weights %v p=%v: unexpected error: %v", weights, p, err)
			}
			if got != expected {
				t.Errorf("weights %v p=%v: got %v, want %v", weights, p, got, expected)
			}
		}
	}
}

// TestPercentileWeightedUID121UnequalScaleInvariant checks multi-point
// unequal weights against an exact-rational nearest-rank reference and
// verifies that common positive rescaling (ordinary decimal factors, exact
// power-of-two exponents at extreme magnitudes, and a MaxFloat64-anchored
// vector whose naive total overflows) leaves every result unchanged.
func TestPercentileWeightedUID121UnequalScaleInvariant(t *testing.T) {
	cases := []struct {
		name    string
		data    stats.Float64Data
		weights stats.Float64Data
		percent float64
		want    float64
	}{
		// The GitHub issue example exercised by TestPercentileWeighted.
		{name: "issue-p10", data: stats.Float64Data{1, 2, 9, 3.2, 4}, weights: stats.Float64Data{0, 0.5, 1.0, 0.3, 0.5}, percent: 10, want: 2},
		{name: "issue-p25", data: stats.Float64Data{1, 2, 9, 3.2, 4}, weights: stats.Float64Data{0, 0.5, 1.0, 0.3, 0.5}, percent: 25, want: 3.2},
		{name: "issue-p50", data: stats.Float64Data{1, 2, 9, 3.2, 4}, weights: stats.Float64Data{0, 0.5, 1.0, 0.3, 0.5}, percent: 50, want: 4},
		{name: "issue-p75", data: stats.Float64Data{1, 2, 9, 3.2, 4}, weights: stats.Float64Data{0, 0.5, 1.0, 0.3, 0.5}, percent: 75, want: 9},
		{name: "issue-p90", data: stats.Float64Data{1, 2, 9, 3.2, 4}, weights: stats.Float64Data{0, 0.5, 1.0, 0.3, 0.5}, percent: 90, want: 9},

		// Five unequal integer weights, total 11: cumulative shares are
		// 1/11, 4/11, 6/11, 10/11, 1.
		{name: "five-p1", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 1, want: 10},
		{name: "five-p10", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 10, want: 20},
		{name: "five-p25", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 25, want: 20},
		{name: "five-p40", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 40, want: 30},
		{name: "five-p50", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 50, want: 30},
		{name: "five-p75", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 75, want: 40},
		{name: "five-p90", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 90, want: 40},
		{name: "five-p100", data: stats.Float64Data{10, 20, 30, 40, 50}, weights: stats.Float64Data{1, 3, 2, 4, 1}, percent: 100, want: 50},

		// Eight unequal weights, total 15.
		{name: "eight-p10", data: stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8}, weights: stats.Float64Data{1, 2, 1, 3, 2, 1, 4, 1}, percent: 10, want: 2},
		{name: "eight-p25", data: stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8}, weights: stats.Float64Data{1, 2, 1, 3, 2, 1, 4, 1}, percent: 25, want: 3},
		{name: "eight-p40", data: stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8}, weights: stats.Float64Data{1, 2, 1, 3, 2, 1, 4, 1}, percent: 40, want: 4},
		{name: "eight-p50", data: stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8}, weights: stats.Float64Data{1, 2, 1, 3, 2, 1, 4, 1}, percent: 50, want: 5},
		{name: "eight-p75", data: stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8}, weights: stats.Float64Data{1, 2, 1, 3, 2, 1, 4, 1}, percent: 75, want: 7},
		{name: "eight-p99", data: stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8}, weights: stats.Float64Data{1, 2, 1, 3, 2, 1, 4, 1}, percent: 99, want: 8},

		// Repeated observations: each duplicate carries its own weight and
		// the returned value is the shared observation value.
		{name: "duplicates-p25", data: stats.Float64Data{1, 2, 2, 3}, weights: stats.Float64Data{1, 2, 2, 1}, percent: 25, want: 2},
		{name: "duplicates-p50", data: stats.Float64Data{1, 2, 2, 3}, weights: stats.Float64Data{1, 2, 2, 1}, percent: 50, want: 2},
		{name: "duplicates-p90", data: stats.Float64Data{1, 2, 2, 3}, weights: stats.Float64Data{1, 2, 2, 1}, percent: 90, want: 3},

		// Unsorted data with a zero weight on the largest value.
		{name: "unsorted-zero-p10", data: stats.Float64Data{4, 1, 3, 2}, weights: stats.Float64Data{2, 0, 1, 3}, percent: 10, want: 2},
		{name: "unsorted-zero-p60", data: stats.Float64Data{4, 1, 3, 2}, weights: stats.Float64Data{2, 0, 1, 3}, percent: 60, want: 3},
		{name: "unsorted-zero-p75", data: stats.Float64Data{4, 1, 3, 2}, weights: stats.Float64Data{2, 0, 1, 3}, percent: 75, want: 4},
	}

	decimalScales := []float64{1e-300, 1e-200, 1e-100, 1e-50, 1e50, 1e100, 1e200, 1e300}
	powerScales := []int{-1000, -100, 0, 100, 900}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			origData := append(stats.Float64Data(nil), tc.data...)
			origWeights := append(stats.Float64Data(nil), tc.weights...)

			got, err := stats.PercentileWeighted(tc.data, tc.weights, tc.percent)
			if err != nil {
				t.Fatalf("base call: unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("base call: got %v, want %v", got, tc.want)
			}

			// Common decimal scaling, as a caller would build the weights.
			for _, s := range decimalScales {
				scaled := make(stats.Float64Data, len(tc.weights))
				for i := range tc.weights {
					scaled[i] = tc.weights[i] * s
					if math.IsInf(scaled[i], 0) || math.IsNaN(scaled[i]) {
						t.Fatalf("scale %g produced non-finite weights: %v", s, scaled)
					}
				}
				got, err := stats.PercentileWeighted(tc.data, scaled, tc.percent)
				if err != nil {
					t.Errorf("decimal scale %g: unexpected error: %v", s, err)
					continue
				}
				if got != tc.want {
					t.Errorf("decimal scale %g: got %v, want %v", s, got, tc.want)
				}
			}

			// Exact power-of-two scaling at extreme exponents.
			for _, k := range powerScales {
				scaled := make(stats.Float64Data, len(tc.weights))
				for i, w := range tc.weights {
					if w == 0 {
						continue
					}
					scaled[i] = math.Ldexp(w, k)
					if math.IsInf(scaled[i], 0) || math.IsNaN(scaled[i]) {
						t.Fatalf("Ldexp scale 2^%d produced non-finite weights: %v", k, scaled)
					}
				}
				got, err := stats.PercentileWeighted(tc.data, scaled, tc.percent)
				if err != nil {
					t.Errorf("power-of-two scale 2^%d: unexpected error: %v", k, err)
					continue
				}
				if got != tc.want {
					t.Errorf("power-of-two scale 2^%d: got %v, want %v", k, got, tc.want)
				}
			}

			// Anchor the largest weight at MaxFloat64 via the weight ratios
			// (w/maxW in [0,1] times Max stays finite; the max entry is
			// exactly Max). A naive sum of these weights overflows, but the
			// ratio decision must hold.
			var maxWeight float64
			for _, w := range tc.weights {
				if w > maxWeight {
					maxWeight = w
				}
			}
			if maxWeight > 0 {
				scaled := make(stats.Float64Data, len(tc.weights))
				for i, w := range tc.weights {
					scaled[i] = (w / maxWeight) * math.MaxFloat64
					if math.IsInf(scaled[i], 0) || math.IsNaN(scaled[i]) {
						t.Fatalf("MaxFloat64-anchored scale produced non-finite weights: %v", scaled)
					}
				}
				got, err := stats.PercentileWeighted(tc.data, scaled, tc.percent)
				if err != nil {
					t.Errorf("MaxFloat64-anchored scale: unexpected error: %v", err)
				} else if got != tc.want {
					t.Errorf("MaxFloat64-anchored scale: got %v, want %v (weights %v)", got, tc.want, scaled)
				}
			}

			if !reflect.DeepEqual(tc.data, origData) {
				t.Errorf("data slice was mutated: %v != %v", tc.data, origData)
			}
			if !reflect.DeepEqual(tc.weights, origWeights) {
				t.Errorf("weights slice was mutated: %v != %v", tc.weights, origWeights)
			}
		})
	}
}
