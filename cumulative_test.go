package stats_test

import (
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/montanaflynn/stats"
)

func ExampleCumulativeProduct() {
	data := []float64{1.0, 2.0, 3.0, 4.0}
	cprod, _ := stats.CumulativeProduct(data)
	fmt.Println(cprod)
	// Output: [1 2 6 24]
}

func TestCumulativeProduct(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out []float64
	}{
		{[]float64{1, 2, 3, 4}, []float64{1, 2, 6, 24}},
		{[]float64{2, 0.5, 4}, []float64{2, 1, 4}},
		{[]float64{-1, 2, -3}, []float64{-1, -2, 6}},
		{[]float64{5, 0, 3}, []float64{5, 0, 0}},
	} {
		got, err := stats.CumulativeProduct(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("CumulativeProduct(%.1f) => %.1f != %.1f", c.in, got, c.out)
		}
	}
	_, err := stats.CumulativeProduct([]float64{})
	if err != stats.ErrEmptyInput {
		t.Errorf("Empty slice should have returned an empty input error")
	}
}

// TestCumulativeProductKeepsScale checks that an intermediate product
// which overflows to Inf or underflows to zero does not lose the scale of
// the true product: later factors bring it back into float64 range with
// the correct value and sign.
func TestCumulativeProductKeepsScale(t *testing.T) {
	for _, c := range []struct {
		in   []float64
		want []float64
	}{
		{[]float64{1e200, 1e200, 1e-200, 1e-200, 0}, []float64{1e200, math.Inf(1), 1e200, 1, 0}},
		{[]float64{1e200, 1e200, 1e-200}, []float64{1e200, math.Inf(1), 1e200}},
		{[]float64{1e-200, 1e-200, 1e200, 1e200}, []float64{1e-200, 0, 1e-200, 1}},
		{[]float64{-1e200, 1e200, -1e-200, 1e-200}, []float64{-1e200, math.Inf(-1), 1e200, 1}},
		{[]float64{1e200, -1e200, -1e-200, 1e-200}, []float64{1e200, math.Inf(-1), 1e200, 1}},
		// A later factor can bring the product out of zero and back into
		// range again; track the scale across many factors.
		{[]float64{1e150, 1e150, 1e150, 1e150, 1e-150, 1e-150, 1e-150, 1e-150},
			[]float64{1e150, 1e300, math.Inf(1), math.Inf(1), math.Inf(1), 1e300, 1e150, 1}},
		{[]float64{1e-250, 1e-100, 1e100, 1e250, 1e-100}, []float64{1e-250, 0, 1e-250, 1, 1e-100}},
		// Negating a product that has underflowed keeps negative zero.
		{[]float64{1e-300, -1e-300}, []float64{1e-300, math.Copysign(0, -1)}},
	} {
		got, err := stats.CumulativeProduct(c.in)
		if err != nil {
			t.Errorf("CumulativeProduct(%v) returned an error: %v", c.in, err)
			continue
		}
		for i := range c.want {
			if i >= len(got) || !tolerance(got[i], c.want[i], 1e-12) || math.Signbit(got[i]) != math.Signbit(c.want[i]) {
				t.Errorf("CumulativeProduct(%v) = %v, want %v", c.in, got, c.want)
				break
			}
		}
	}
}

// TestCumulativeProductExplicitNonFinite checks that NaN and infinite
// input values keep their usual IEEE 754 semantics, unchanged by the
// internal scale tracking.
func TestCumulativeProductExplicitNonFinite(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	for _, c := range []struct {
		name string
		in   []float64
		want []float64
	}{
		{"NaN absorbs", []float64{1, nan, 1e200, 0}, []float64{1, nan, nan, nan}},
		{"Inf dominates finite factors", []float64{1, inf, 2, 0.5}, []float64{1, inf, inf, inf}},
		{"negative factor flips Inf", []float64{1, inf, -2, 0.5}, []float64{1, inf, -inf, -inf}},
		{"Inf times zero is NaN", []float64{1, inf, 0, 3}, []float64{1, inf, nan, nan}},
		{"-Inf times zero is NaN", []float64{1, -inf, 0, 3}, []float64{1, -inf, nan, nan}},
		{"zero product times Inf is NaN", []float64{5, 0, inf, 2}, []float64{5, 0, nan, nan}},
		{"negative zero product", []float64{-2, 0, 3}, []float64{-2, math.Copysign(0, -1), math.Copysign(0, -1)}},
		{"overflowed to zero then negated", []float64{0, -1, 1e200, 0}, []float64{0, math.Copysign(0, -1), math.Copysign(0, -1), math.Copysign(0, -1)}},
		{"negative zero product times negative", []float64{-2, 0, -3}, []float64{-2, math.Copysign(0, -1), 0}},
		{"NaN before signed zero", []float64{-2, 0, nan}, []float64{-2, math.Copysign(0, -1), nan}},
		{"leading -Inf then negative", []float64{-inf, -2}, []float64{-inf, inf}},
		{"leading NaN", []float64{nan, 2}, []float64{nan, nan}},
	} {
		got, err := stats.CumulativeProduct(c.in)
		if err != nil {
			t.Errorf("%s: returned an error: %v", c.name, err)
			continue
		}
		for i := range c.want {
			w := c.want[i]
			if i >= len(got) || math.IsNaN(w) != math.IsNaN(got[i]) ||
				(!math.IsNaN(w) && (got[i] != w || math.Signbit(got[i]) != math.Signbit(w))) {
				t.Errorf("%s: CumulativeProduct(%v) = %v, want %v", c.name, c.in, got, c.want)
				break
			}
		}
	}
}

// TestCumulativeProductMatchesNaiveProduct checks that whenever the naive
// left-to-right product is finite and nonzero, the scaled implementation
// returns the same value, so representable results are unchanged.
func TestCumulativeProductMatchesNaiveProduct(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	for _, in := range []stats.Float64Data{
		{1, 2, 3, 4},
		{2, 0.5, 4},
		{-1, 2, -3},
		{5, 0, 3},
		{1e-320, 1e-320, 1e-10, 1e200},
		{1e308, 1e308, 1e-308},
		{math.MaxFloat64, 0.5},
		{math.SmallestNonzeroFloat64, 2},
		{3.2, 1.1, 4.8, 2.5, 9.0, 7.3, 0.4, 5.5},
		// Inputs with a NaN: both implementations propagate it, and the
		// comparison below accepts equal NaNs.
		{1, nan, 3},
		{1, inf, 3},
	} {
		got, err := stats.CumulativeProduct(in)
		if err != nil {
			t.Errorf("CumulativeProduct(%v) returned an error: %v", in, err)
			continue
		}
		naive := make([]float64, len(in))
		for i, v := range in {
			if i == 0 {
				naive[i] = v
			} else {
				naive[i] = naive[i-1] * v
			}
		}
		if !naiveIsBounded(naive) {
			continue
		}
		for i := range naive {
			if math.IsNaN(naive[i]) && math.IsNaN(got[i]) {
				continue
			}
			if got[i] != naive[i] {
				t.Errorf("CumulativeProduct(%v) = %v, want %v", in, got, naive)
				break
			}
		}
	}
}

// naiveIsBounded reports whether every value of the naive cumulative
// product is finite and nonzero, i.e. exactly representable without losing
// scale, so the scaled implementation must reproduce it bit for bit. NaN
// is allowed: it has no magnitude to lose.
func naiveIsBounded(product []float64) bool {
	for _, v := range product {
		if math.IsInf(v, 0) || v == 0 {
			return false
		}
	}
	return true
}

func ExampleCumulativeMax() {
	data := []float64{3.0, 1.0, 4.0, 1.0, 5.0}
	cmax, _ := stats.CumulativeMax(data)
	fmt.Println(cmax)
	// Output: [3 3 4 4 5]
}

func TestCumulativeMax(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out []float64
	}{
		{[]float64{3, 1, 4, 1, 5}, []float64{3, 3, 4, 4, 5}},
		{[]float64{1, 2, 3}, []float64{1, 2, 3}},
		{[]float64{-1, -3, -2}, []float64{-1, -1, -1}},
		{[]float64{2.5}, []float64{2.5}},
	} {
		got, err := stats.CumulativeMax(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("CumulativeMax(%.1f) => %.1f != %.1f", c.in, got, c.out)
		}
	}
	_, err := stats.CumulativeMax([]float64{})
	if err != stats.ErrEmptyInput {
		t.Errorf("Empty slice should have returned an empty input error")
	}
}

func ExampleCumulativeMin() {
	data := []float64{3.0, 1.0, 4.0, 1.0, 5.0}
	cmin, _ := stats.CumulativeMin(data)
	fmt.Println(cmin)
	// Output: [3 1 1 1 1]
}

func TestCumulativeMin(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out []float64
	}{
		{[]float64{3, 1, 4, 1, 5}, []float64{3, 1, 1, 1, 1}},
		{[]float64{3, 2, 1}, []float64{3, 2, 1}},
		{[]float64{-1, -3, -2}, []float64{-1, -3, -3}},
		{[]float64{2.5}, []float64{2.5}},
	} {
		got, err := stats.CumulativeMin(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("CumulativeMin(%.1f) => %.1f != %.1f", c.in, got, c.out)
		}
	}
	_, err := stats.CumulativeMin([]float64{})
	if err != stats.ErrEmptyInput {
		t.Errorf("Empty slice should have returned an empty input error")
	}
}

func TestCumulativeMethods(t *testing.T) {
	data := stats.Float64Data{3, 1, 4, 1, 5}

	cprod, err := data.CumulativeProduct()
	if err != nil {
		t.Errorf("Returned an error")
	}
	if !reflect.DeepEqual([]float64{3, 3, 12, 12, 60}, cprod) {
		t.Errorf("Float64Data.CumulativeProduct() => %.1f != [3 3 12 12 60]", cprod)
	}

	cmax, err := data.CumulativeMax()
	if err != nil {
		t.Errorf("Returned an error")
	}
	if !reflect.DeepEqual([]float64{3, 3, 4, 4, 5}, cmax) {
		t.Errorf("Float64Data.CumulativeMax() => %.1f != [3 3 4 4 5]", cmax)
	}

	cmin, err := data.CumulativeMin()
	if err != nil {
		t.Errorf("Returned an error")
	}
	if !reflect.DeepEqual([]float64{3, 1, 1, 1, 1}, cmin) {
		t.Errorf("Float64Data.CumulativeMin() => %.1f != [3 1 1 1 1]", cmin)
	}
}

func TestCumulativeDoesNotMutateInput(t *testing.T) {
	in := []float64{3, 1, 4, 1, 5}
	want := []float64{3, 1, 4, 1, 5}
	_, _ = stats.CumulativeProduct(in)
	_, _ = stats.CumulativeMax(in)
	_, _ = stats.CumulativeMin(in)
	if !reflect.DeepEqual(want, in) {
		t.Errorf("Input slice was mutated: %.1f != %.1f", in, want)
	}
}

func BenchmarkCumulativeProductSmallFloatSlice(b *testing.B) {
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeProduct(makeFloatSlice(5))
	}
}

func BenchmarkCumulativeProductLargeFloatSlice(b *testing.B) {
	lf := makeFloatSlice(100000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeProduct(lf)
	}
}

func BenchmarkCumulativeMaxSmallFloatSlice(b *testing.B) {
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeMax(makeFloatSlice(5))
	}
}

func BenchmarkCumulativeMaxLargeFloatSlice(b *testing.B) {
	lf := makeFloatSlice(100000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeMax(lf)
	}
}

func BenchmarkCumulativeMinSmallFloatSlice(b *testing.B) {
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeMin(makeFloatSlice(5))
	}
}

func BenchmarkCumulativeMinLargeFloatSlice(b *testing.B) {
	lf := makeFloatSlice(100000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeMin(lf)
	}
}

// TestCumulativeProductRoundsOnce checks that the scale kept across
// overflow and underflow does not degrade precision: wherever the true
// product is a normal float64, the result is within a few ulps of it.
func TestCumulativeProductRoundsOnce(t *testing.T) {
	in := stats.Float64Data{1e200, 1e-200, 1e150, 1e-150, 1e300, 1e-300, 3, 7}
	got, err := stats.CumulativeProduct(in)
	if err != nil {
		t.Errorf("Returned an error")
	}
	// Exact products, scaled by hand so each step pairs a large and a
	// small factor, ending at 21.
	for i, want := range []float64{1e200, 1, 1e150, 1, 1e300, 1, 3, 21} {
		if !tolerance(got[i], want, 1e-14) {
			t.Errorf("CumulativeProduct(%v)[%d] = %v, want %v", in, i, got[i], want)
		}
	}
}

// BenchmarkCumulativeProductOverflow measures the cost once the product
// leaves the float64 range, where each step materializes the tracked scale.
func BenchmarkCumulativeProductOverflow(b *testing.B) {
	in := make(stats.Float64Data, 100000)
	for i := range in {
		in[i] = 1e150
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.CumulativeProduct(in)
	}
}
