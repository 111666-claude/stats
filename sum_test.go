package stats_test

import (
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/montanaflynn/stats"
)

func ExampleSum() {
	d := []float64{1.1, 2.2, 3.3}
	a, _ := stats.Sum(d)
	fmt.Println(a)
	// Output: 6.6
}

func TestSum(t *testing.T) {
	for _, c := range []struct {
		in  []float64
		out float64
	}{
		{[]float64{1, 2, 3}, 6},
		{[]float64{1.0, 1.1, 1.2, 2.2}, 5.5},
		{[]float64{1, -1, 2, -3}, -1},
	} {
		got, err := stats.Sum(c.in)
		if err != nil {
			t.Errorf("Returned an error")
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("Sum(%.1f) => %.1f != %.1f", c.in, got, c.out)
		}
	}
	_, err := stats.Sum([]float64{})
	if err == nil {
		t.Errorf("Empty slice should have returned an error")
	}
}

// ulpDistance returns the number of floating point values between a and b,
// treating the float64 ordering as monotonic including across zero. It is
// zero for equal values and a large sentinel for infinities or NaNs.
func ulpDistance(a, b float64) int64 {
	if a == b {
		return 0
	}
	if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return 1 << 62
	}
	x, y := math.Float64bits(a), math.Float64bits(b)
	if x&(1<<63) != 0 {
		x = -x
	} else {
		x = ^x
	}
	if y&(1<<63) != 0 {
		y = -y
	} else {
		y = ^y
	}
	if d := int64(x) - int64(y); d >= 0 {
		return d
	} else {
		return -d
	}
}

// TestSumStable pins the cases a plain sequential addition gets wrong:
// intermediate overflow that cancels out, and a small term swallowed by a
// magnitude much larger than it. The mathematical results are all exactly
// representable.
func TestSumStable(t *testing.T) {
	maxFloat := math.MaxFloat64
	for _, c := range []struct {
		name string
		in   []float64
		want float64
	}{
		{"intermediate overflow cancels", []float64{1e308, 1e308, -1e308, -1e308}, 0},
		{"small term kept", []float64{1e16, 1, -1e16}, 1},
		{"maxfloat pair minus one", []float64{maxFloat, maxFloat, -maxFloat}, maxFloat},
	} {
		got, err := stats.Sum(c.in)
		if err != nil {
			t.Errorf("%s: unexpected error %v", c.name, err)
		}
		if got != c.want {
			t.Errorf("%s: Sum(%g) = %g, want %g", c.name, c.in, got, c.want)
		}
	}
}

// TestSumPermutationInvariant checks that summing the same finite values in
// different orders returns the same number within an explicit ULP tolerance.
// The correctly rounded accumulator is expected to be bit-for-bit stable.
func TestSumPermutationInvariant(t *testing.T) {
	const maxULP = int64(2)
	for _, c := range []struct {
		name string
		in   []float64
	}{
		{"overflow cancels", []float64{1e308, 1e308, -1e308, -1e308}},
		{"small term", []float64{1e16, 1, -1e16}},
		{"maxfloat", []float64{math.MaxFloat64, math.MaxFloat64, -math.MaxFloat64}},
		{"wide magnitude range", []float64{1e300, -1e300, 1.0, 1e-100, 4.2, -4.2}},
		{"subnormals", []float64{5e-324, 1e-320, 0, 2e-323}},
		{"ordinary decimals", []float64{1.1, 2.2, 3.3, -0.7, 10.5}},
	} {
		ref, err := stats.Sum(c.in)
		if err != nil {
			t.Errorf("%s: unexpected error %v", c.name, err)
			continue
		}
		// Every distinct permutation for short inputs; a deterministic
		// shuffled sample for the longer ones.
		perms := permutations(c.in)
		if len(perms) > 120 {
			perms = perms[:120]
		}
		for _, p := range perms {
			got, err := stats.Sum(p)
			if err != nil {
				t.Errorf("%s: permutation %v returned error %v", c.name, p, err)
				continue
			}
			if d := ulpDistance(got, ref); d > maxULP {
				t.Errorf("%s: Sum(%g) = %g, differs from %g by %d ULP",
					c.name, p, got, ref, d)
			}
		}
	}
}

// permutations returns every distinct ordering of in. Inputs here are small
// enough that the factorial growth stays bounded.
func permutations(in []float64) [][]float64 {
	var out [][]float64
	var walk func([]float64, int)
	walk = func(xs []float64, k int) {
		if k == len(xs) {
			out = append(out, append([]float64(nil), xs...))
			return
		}
		seen := map[float64]bool{}
		for i := k; i < len(xs); i++ {
			if seen[xs[i]] {
				continue
			}
			seen[xs[i]] = true
			xs[k], xs[i] = xs[i], xs[k]
			walk(xs, k+1)
			xs[k], xs[i] = xs[i], xs[k]
		}
	}
	walk(append([]float64(nil), in...), 0)
	return out
}

// TestSumNaNAndInfSemantics preserves the results of ordinary floating
// point addition for non-finite inputs: NaN propagates, a single-signed
// infinity yields that infinity, and opposite-signed infinities yield NaN.
// No error is returned, matching the previous behavior.
func TestSumNaNAndInfSemantics(t *testing.T) {
	inf := math.Inf(1)
	for _, c := range []struct {
		name     string
		in       []float64
		wantNaN  bool
		wantSign int // +1 or -1 for an infinite result, 0 otherwise
	}{
		{"nan", []float64{1, math.NaN(), 3, 4}, true, 0},
		{"all nan", []float64{math.NaN(), math.NaN()}, true, 0},
		{"positive inf", []float64{1, inf, 3, 4}, false, +1},
		{"negative inf", []float64{1, -inf, 3, 4}, false, -1},
		{"opposite infinities", []float64{-inf, inf, 3, 4}, true, 0},
		{"opposite infinities reversed", []float64{inf, -inf}, true, 0},
		{"nan with inf", []float64{math.NaN(), inf}, true, 0},
	} {
		got, err := stats.Sum(c.in)
		if err != nil {
			t.Errorf("%s: unexpected error %v", c.name, err)
		}
		if c.wantNaN {
			if !math.IsNaN(got) {
				t.Errorf("%s: Sum(%g) = %g, want NaN", c.name, c.in, got)
			}
			continue
		}
		if !math.IsInf(got, c.wantSign) {
			t.Errorf("%s: Sum(%g) = %g, want Inf with sign %d",
				c.name, c.in, got, c.wantSign)
		}
	}
}

// TestSumEmptyInput keeps the empty-input contract.
func TestSumEmptyInput(t *testing.T) {
	got, err := stats.Sum([]float64{})
	if err != stats.ErrEmptyInput {
		t.Errorf("empty Sum error = %v, want ErrEmptyInput", err)
	}
	if !math.IsNaN(got) {
		t.Errorf("empty Sum = %v, want NaN", got)
	}
}

// TestSumDoesNotMutateInput checks the stable accumulation never reorders or
// otherwise writes back to the caller's slice.
func TestSumDoesNotMutateInput(t *testing.T) {
	in := stats.Float64Data{1e308, 1e16, 1, -1e16, -1e308, 5e-324}
	want := append(stats.Float64Data(nil), in...)
	if _, err := stats.Sum(in); err != nil {
		t.Fatalf("unexpected error %v", err)
	}
	if !reflect.DeepEqual(in, want) {
		t.Errorf("Sum mutated its input: %g != %g", in, want)
	}
}

// TestSumNoFalseOverflowForRepresentableResults feeds inputs whose plain
// sequential sum overflows even though the mathematical result is finite,
// including the tiny term that survives a full large-magnitude cancellation.
func TestSumNoFalseOverflowForRepresentableResults(t *testing.T) {
	for _, c := range []struct {
		name string
		in   []float64
		want float64
	}{
		{"cancellation leaves subnormal", []float64{1e308, -1e308, 5e-324}, 5e-324},
		{"cancellation leaves one", []float64{1e300, -1e300, 1}, 1},
	} {
		got, err := stats.Sum(c.in)
		if err != nil {
			t.Errorf("%s: unexpected error %v", c.name, err)
		}
		if math.IsInf(got, 0) || math.IsNaN(got) {
			t.Errorf("%s: Sum(%g) = %g, want finite %g", c.name, c.in, got, c.want)
		}
		if got != c.want {
			t.Errorf("%s: Sum(%g) = %g, want %g", c.name, c.in, got, c.want)
		}
	}

	// Genuine overflow, where the mathematical result itself exceeds the
	// float64 range, still reports infinity rather than a finite number.
	got, err := stats.Sum([]float64{math.MaxFloat64, math.MaxFloat64})
	if err != nil {
		t.Errorf("genuine overflow: unexpected error %v", err)
	}
	if !math.IsInf(got, 1) {
		t.Errorf("genuine overflow: Sum = %g, want +Inf", got)
	}
}

func BenchmarkSumSmallFloatSlice(b *testing.B) {
	for i := 0; i < b.N; i++ {
		_, _ = stats.Sum(makeFloatSlice(5))
	}
}

func BenchmarkSumLargeFloatSlice(b *testing.B) {
	lf := makeFloatSlice(100000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = stats.Sum(lf)
	}
}
