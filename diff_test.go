package stats_test

import (
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/montanaflynn/stats"
)

func ExampleDiff() {
	data := []float64{1, 4, 9, 16}
	diff, _ := stats.Diff(data)
	fmt.Println(diff)
	// Output: [3 5 7]
}

func ExamplePercentChange() {
	data := []float64{100, 110, 99}
	change, _ := stats.PercentChange(data)
	fmt.Println(change)
	// Output: [0.1 -0.1]
}

func TestDiff(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out []float64
	}{
		{[]float64{1, 4, 9, 16}, []float64{3, 5, 7}},
		{[]float64{1.5, 1.0, 2.5}, []float64{-0.5, 1.5}},
		{[]float64{-1, -3, 2}, []float64{-2, 5}},
		{[]float64{42}, []float64{}},
	} {
		got, err := stats.Diff(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if got == nil {
			t.Errorf("Diff(%.1f) returned a nil slice", c.in)
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("Diff(%.1f) => %.1f != %.1f", c.in, got, c.out)
		}
	}
	_, err := stats.Diff([]float64{})
	if err != stats.ErrEmptyInput {
		t.Errorf("Empty slice should have returned an empty input error")
	}
}

func TestDiffMethod(t *testing.T) {
	got, err := stats.Float64Data{1, 4, 9, 16}.Diff()
	if err != nil {
		t.Errorf("Returned an error")
	}
	if !reflect.DeepEqual([]float64{3, 5, 7}, got) {
		t.Errorf("Float64Data.Diff() => %.1f != [3 5 7]", got)
	}
}

func TestPercentChange(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out []float64
	}{
		{[]float64{100, 110, 99}, []float64{0.1, -0.1}},
		{[]float64{2, 1, 4}, []float64{-0.5, 3}},
		{[]float64{-10, -5}, []float64{-0.5}},
		{[]float64{42}, []float64{}},
	} {
		got, err := stats.PercentChange(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if got == nil {
			t.Errorf("PercentChange(%.1f) returned a nil slice", c.in)
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("PercentChange(%.1f) => %.1f != %.1f", c.in, got, c.out)
		}
	}
	_, err := stats.PercentChange([]float64{})
	if err != stats.ErrEmptyInput {
		t.Errorf("Empty slice should have returned an empty input error")
	}
}

func TestPercentChangeZeroDenominator(t *testing.T) {
	got, err := stats.PercentChange([]float64{0, 5, 0, -5, 0, 0})
	if err != nil {
		t.Errorf("Returned an error")
	}
	if !math.IsInf(got[0], 1) {
		t.Errorf("Change from 0 to 5 should be +Inf, got %v", got[0])
	}
	if got[1] != -1 {
		t.Errorf("Change from 5 to 0 should be -1, got %v", got[1])
	}
	if !math.IsInf(got[2], -1) {
		t.Errorf("Change from 0 to -5 should be -Inf, got %v", got[2])
	}
	if !math.IsNaN(got[4]) {
		t.Errorf("Change from 0 to 0 should be NaN, got %v", got[4])
	}
}

func TestPercentChangeOverflow(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out []float64
	}{
		// The reported case: the difference -2e308 overflows, but the
		// true fractional change is exactly -2.
		{[]float64{1e308, -1e308}, []float64{-2}},
		{[]float64{-1e308, 1e308}, []float64{-2}},
		{[]float64{math.MaxFloat64, -math.MaxFloat64}, []float64{-2}},
		// Mixed magnitudes still take the overflow path without losing
		// the finite result.
		{[]float64{1e308, -1e308, 1e308, 5}, []float64{-2, -2, -1}},
		// Differences that stay finite keep the subtraction formula.
		{[]float64{1e308, 1e308 / 2}, []float64{-0.5}},
	} {
		got, err := stats.PercentChange(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("PercentChange(%g) => %g != %g", c.in, got, c.out)
		}
		for _, v := range got {
			if math.IsInf(v, 0) || math.IsNaN(v) {
				t.Errorf("PercentChange(%g) produced non-finite result %g", c.in, got)
			}
		}
	}
}

func TestPercentChangeNearEqual(t *testing.T) {
	// Adjacent floats: b is one ULP below a. The subtraction formula
	// keeps the representable relative change; the ratio-only formula
	// would round it away to a coarser value.
	a := 1.5
	b := math.Float64frombits(math.Float64bits(a) - 1)
	want := (b - a) / a
	if want == 0 {
		t.Fatalf("test setup error: adjacent floats show zero change")
	}
	got, err := stats.PercentChange([]float64{a, b})
	if err != nil {
		t.Errorf("Returned an error")
	}
	if got[0] != want {
		t.Errorf("PercentChange of adjacent floats => %.17g != %.17g", got[0], want)
	}

	// Near-equal values at the top of the float range must also retain
	// precision instead of collapsing to zero.
	hi := math.MaxFloat64
	lo := math.Float64frombits(math.Float64bits(hi) - 1)
	wantHi := (lo - hi) / hi
	gotHi, err := stats.PercentChange([]float64{hi, lo})
	if err != nil {
		t.Errorf("Returned an error")
	}
	if gotHi[0] != wantHi || gotHi[0] == 0 {
		t.Errorf("PercentChange of adjacent MaxFloat64 values => %.17g != %.17g", gotHi[0], wantHi)
	}
}

func TestPercentChangeScaleInvariance(t *testing.T) {
	// Multiplying every finite observation by the same nonzero scale
	// must leave every fractional change unchanged.
	base := []float64{3.2, 1.1, 4.8, -2.5, 9.0, 0.4}
	want, err := stats.PercentChange(base)
	if err != nil {
		t.Fatalf("Returned an error")
	}
	for _, s := range []float64{-1, 0.5, 1e100, 1e-100, 1e150, 1e-150, 1e200, 1e-200} {
		scaled := make([]float64, len(base))
		for i, v := range base {
			scaled[i] = v * s
		}
		got, err := stats.PercentChange(scaled)
		if err != nil {
			t.Errorf("Returned an error at scale %g", s)
			continue
		}
		for i := range want {
			if !tolerance(got[i], want[i], 1e-9) {
				t.Errorf("PercentChange at scale %g, index %d => %.17g != %.17g", s, i, got[i], want[i])
			}
		}
	}

	// The overflowing pair itself is invariant under every scale that
	// keeps the observations representable.
	for _, s := range []float64{-1, 0.5, 0.25, 1e-100, 1e-200} {
		got, err := stats.PercentChange([]float64{1e308 * s, -1e308 * s})
		if err != nil {
			t.Errorf("Returned an error at scale %g", s)
		}
		if got[0] != -2 {
			t.Errorf("PercentChange of scaled extreme pair => %g != -2", got[0])
		}
	}
}

func TestPercentChangeMethod(t *testing.T) {
	got, err := stats.Float64Data{100, 110, 99}.PercentChange()
	if err != nil {
		t.Errorf("Returned an error")
	}
	if !reflect.DeepEqual([]float64{0.1, -0.1}, got) {
		t.Errorf("Float64Data.PercentChange() => %.1f != [0.1 -0.1]", got)
	}
}

func BenchmarkDiffLargeFloatSlice(b *testing.B) {
	lf := makeFloatSlice(100000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.Diff(lf)
	}
}

func BenchmarkPercentChangeLargeFloatSlice(b *testing.B) {
	lf := makeFloatSlice(100000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.PercentChange(lf)
	}
}
