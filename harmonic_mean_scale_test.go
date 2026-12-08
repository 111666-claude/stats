package stats_test

import (
	"errors"
	"math"
	"math/big"
	"math/rand"
	"reflect"
	"testing"

	"github.com/montanaflynn/stats"
)

// hmHighPrecisionReference is an independent harmonic-mean reference that
// evaluates n / sum(1/x) at 256-bit precision. SetFloat64 preserves the
// exact value of each float64 input, so the reference is computed from
// the same bit patterns the implementation sees rather than from decimal
// literals.
func hmHighPrecisionReference(in []float64) *big.Float {
	const prec = uint(256)
	one := big.NewFloat(1).SetPrec(prec)
	sum := new(big.Float).SetPrec(prec)
	for _, v := range in {
		x := new(big.Float).SetPrec(prec).SetFloat64(v)
		inv := new(big.Float).SetPrec(prec).Quo(one, x)
		sum.Add(sum, inv)
	}
	n := new(big.Float).SetPrec(prec).SetInt64(int64(len(in)))
	return new(big.Float).SetPrec(prec).Quo(n, sum)
}

// hmUlpDistance returns the number of float64 ulps between two finite,
// positive float64 values.
func hmUlpDistance(a, b float64) int64 {
	ba := int64(math.Float64bits(a))
	bb := int64(math.Float64bits(b))
	d := ba - bb
	if d < 0 {
		d = -d
	}
	return d
}

// hmAssertReference checks a HarmonicMean result three ways:
//   - it is finite and strictly positive;
//   - its relative error against the 256-bit reference is within relTol
//     (the tolerance is chosen from the float64 grid at the result scale:
//     subnormal results have a relative ulp of up to ~3.7e-4);
//   - it is within maxUlp ulps of the correctly rounded nearest float64
//     of the high-precision reference.
//
// The Float64Data method must agree with the package function exactly.
func hmAssertReference(t *testing.T, in stats.Float64Data, got float64, err error, relTol float64, maxUlp int64) {
	t.Helper()
	if err != nil {
		t.Fatalf("HarmonicMean(%v) returned unexpected error: %v", in, err)
	}
	if math.IsNaN(got) || math.IsInf(got, 0) || got <= 0 {
		t.Fatalf("HarmonicMean(%v) = %v; want finite positive result", in, got)
	}

	ref := hmHighPrecisionReference(in)
	refNearest, _ := ref.Float64()

	gotBig := new(big.Float).SetPrec(256).SetFloat64(got)
	diff := new(big.Float).SetPrec(256).Sub(gotBig, ref)
	diff.Abs(diff)
	refAbs := new(big.Float).SetPrec(256).Abs(ref)
	relErr := new(big.Float).SetPrec(256).Quo(diff, refAbs)
	if relErr.Cmp(big.NewFloat(relTol)) > 0 {
		t.Errorf("HarmonicMean(%v) = %.17g; relative error %s exceeds tolerance %.0e (reference %s)",
			in, got, relErr.Text('e', 3), relTol, ref.Text('g', 30))
	}
	if d := hmUlpDistance(got, refNearest); d > maxUlp {
		t.Errorf("HarmonicMean(%v) = %.17g; %d ulps from nearest-float reference %.17g (limit %d)",
			in, got, d, refNearest, maxUlp)
	}

	mgot, merr := in.HarmonicMean()
	if merr != nil || mgot != got {
		t.Errorf("Float64Data.HarmonicMean(%v) = (%v, %v); function returned (%v, %v)",
			in, mgot, merr, got, err)
	}
}

// TestHarmonicMeanExtremeScales is the regression test for the numerical
// distortion where tiny positive inputs (subnormals such as 1e-320) made
// the reciprocal sum overflow and the harmonic mean collapse to 0, while
// values near MaxFloat64 could make the result overflow to +Inf.
func TestHarmonicMeanExtremeScales(t *testing.T) {
	const (
		// At ~1.33e-320 the value is subnormal: one ulp is 2^-1074
		// (~4.94e-324), a relative step of ~3.7e-4. The high-precision
		// reference for the exact float64 inputs [1e-320, 2e-320] is
		// 1.3333184895769107...e-320, whose nearest float64 is the
		// literal 1.3335e-320.
		subnormalRelTol = 5e-4
		// Normal-scale float64 arithmetic stays within a few ulps, so a
		// 1e-12 relative bound is far tighter than the algorithm needs.
		normalRelTol = 1e-12
	)

	cases := []struct {
		name      string
		in        stats.Float64Data
		want      float64 // exact expected float64 when the result is canonical
		checkWant bool
		relTol    float64
	}{
		{
			name:      "report case [1e-320, 2e-320]",
			in:        stats.Float64Data{1e-320, 2e-320},
			want:      1.3335e-320,
			checkWant: true,
			relTol:    subnormalRelTol,
		},
		{
			name:      "repeated tiny with two scales [1e-320, 1e-320, 2e-320]",
			in:        stats.Float64Data{1e-320, 1e-320, 2e-320},
			want:      1.2e-320,
			checkWant: true,
			relTol:    subnormalRelTol,
		},
		{
			name:      "three tiny scales [1e-320, 2e-320, 3e-320]",
			in:        stats.Float64Data{1e-320, 2e-320, 3e-320},
			want:      1.6363454190262086e-320, // exact reference 3312 * 2^-1074
			checkWant: true,
			relTol:    subnormalRelTol,
		},
		{
			name:      "tiny endpoints [1e-320, 3e-320]",
			in:        stats.Float64Data{1e-320, 3e-320},
			want:      1.5e-320, // exact reference 3036 * 2^-1074
			checkWant: true,
			relTol:    subnormalRelTol,
		},
		{
			name:      "smallest subnormal against MaxFloat64",
			in:        stats.Float64Data{math.SmallestNonzeroFloat64, math.MaxFloat64},
			want:      1e-323,
			checkWant: true,
			relTol:    subnormalRelTol,
		},
		{
			name:      "tiny against huge [1e-320, 1e308]",
			in:        stats.Float64Data{1e-320, 1e308},
			want:      2e-320,
			checkWant: true,
			relTol:    subnormalRelTol,
		},
		{
			name: "multi-scale sweep subnormal to max",
			in: stats.Float64Data{
				1e-320, 1e-280, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e308, math.MaxFloat64,
			},
			relTol: normalRelTol,
		},
		{
			name:      "wide symmetric scale [1e-300, 1e300]",
			in:        stats.Float64Data{1e-300, 1e300},
			want:      2e-300,
			checkWant: true,
			relTol:    normalRelTol,
		},
		{
			name:      "all MaxFloat64 must stay finite and exact",
			in:        stats.Float64Data{math.MaxFloat64, math.MaxFloat64},
			want:      math.MaxFloat64,
			checkWant: true,
			relTol:    normalRelTol,
		},
		{
			name: "adjacent top values [MaxFloat64 predecessor, MaxFloat64]",
			in: stats.Float64Data{
				math.Nextafter(math.MaxFloat64, 0), math.MaxFloat64,
			},
			relTol: normalRelTol,
		},
		// Ordinary data with independently known references.
		{
			name:      "ordinary [1,2,3,4,5]",
			in:        stats.Float64Data{1, 2, 3, 4, 5},
			want:      2.18978102189781,
			checkWant: true,
			relTol:    normalRelTol,
		},
		{
			name:      "ordinary decimal [10, 51.2, 8]",
			in:        stats.Float64Data{10, 51.2, 8},
			want:      12.268370607028753,
			checkWant: true,
			relTol:    normalRelTol,
		},
		{
			name:      "single positive value is itself",
			in:        stats.Float64Data{7.5},
			want:      7.5,
			checkWant: true,
			relTol:    normalRelTol,
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// Snapshot the input to prove the computation does not mutate it.
			wantCopy := append(stats.Float64Data(nil), c.in...)

			got, err := stats.HarmonicMean(c.in)
			hmAssertReference(t, c.in, got, err, c.relTol, 2)

			if c.checkWant && got != c.want {
				t.Errorf("HarmonicMean(%v) = %.17g (bits %#x); want canonical %.17g (bits %#x)",
					c.in, got, math.Float64bits(got), c.want, math.Float64bits(c.want))
			}

			if !reflect.DeepEqual(c.in, wantCopy) {
				t.Errorf("HarmonicMean mutated its input: %v != %v", c.in, wantCopy)
			}

			// The harmonic mean of positive numbers always lies in
			// [min(input), max(input)] and is finite and positive.
			mn, mx := c.in[0], c.in[0]
			for _, v := range c.in[1:] {
				if v < mn {
					mn = v
				}
				if v > mx {
					mx = v
				}
			}
			if math.IsNaN(got) || math.IsInf(got, 0) || got <= 0 || got < mn || got > mx {
				t.Errorf("HarmonicMean(%v) = %v outside finite positive [%v, %v]", c.in, got, mn, mx)
			}
		})
	}
}

// TestHarmonicMeanScaling verifies the homogeneity property
// HM(c*x) = c*HM(x) for every positive proportional factor, including
// powers of two that move results between the subnormal and normal ranges.
func TestHarmonicMeanScaling(t *testing.T) {
	base := stats.Float64Data{1.5, 2.5, 3.5, 7.25, 11.0}
	baseHM, err := stats.HarmonicMean(base)
	if err != nil {
		t.Fatalf("base HarmonicMean: %v", err)
	}

	// Exact power-of-two rescaling must track Ldexp of the base result
	// within one ulp (the two paths round the final subnormal scaling
	// slightly differently only in rare cases).
	for _, k := range []int{-120, -60, -10, -1, 1, 10, 60, 120} {
		scaled := make(stats.Float64Data, len(base))
		for i, v := range base {
			scaled[i] = math.Ldexp(v, k)
		}
		got, err := stats.HarmonicMean(scaled)
		if err != nil {
			t.Fatalf("power-of-two scale k=%d: %v", k, err)
		}
		want := math.Ldexp(baseHM, k)
		if d := hmUlpDistance(got, want); d > 1 {
			t.Errorf("HM(2^%d * base) = %.17g, want 2^%d * HM(base) = %.17g (ulp distance %d)",
				k, got, k, want, d)
		}
	}

	// Arbitrary positive factors at normal magnitude: relative change
	// must match the factor to 1e-12.
	for _, c := range []float64{0.37, 2.7, 1000.0, 1e-6, 1e6} {
		scaled := make(stats.Float64Data, len(base))
		for i, v := range base {
			scaled[i] = v * c
		}
		got, err := stats.HarmonicMean(scaled)
		if err != nil {
			t.Fatalf("factor %v: %v", c, err)
		}
		want := baseHM * c
		if rel := math.Abs(got-want) / want; rel > 1e-12 {
			t.Errorf("HM(%v * base) = %.17g; want %.17g; relative deviation %.3e", c, got, want, rel)
		}
	}

	// The headline subnormal pair scaled up by 2^60 crosses into the
	// normal range. The proportionality oracle is the high-precision
	// reference of the original pair multiplied by 2^60 -- not the scaled
	// copy of the rounded subnormal answer, whose coarse grid carries
	// ~1e-4 relative rounding. Recomputing at the scaled inputs should
	// match the exact scaled reference to normal-scale precision.
	tiny := stats.Float64Data{1e-320, 2e-320}
	scaledTiny := make(stats.Float64Data, len(tiny))
	for i, v := range tiny {
		scaledTiny[i] = math.Ldexp(v, 60)
	}
	got, err := stats.HarmonicMean(scaledTiny)
	if err != nil {
		t.Fatalf("scaled tiny pair: %v", err)
	}
	hmAssertReference(t, scaledTiny, got, err, 1e-12, 2)

	scaledRef := new(big.Float).SetPrec(256).Mul(
		hmHighPrecisionReference(tiny), big.NewFloat(float64(1<<60)))
	gotBig := new(big.Float).SetPrec(256).SetFloat64(got)
	scaledRel := new(big.Float).SetPrec(256).Abs(
		new(big.Float).SetPrec(256).Sub(gotBig, scaledRef))
	scaledRel.Quo(scaledRel, scaledRef)
	if scaledRel.Cmp(big.NewFloat(1e-12)) > 0 {
		t.Errorf("HM(2^60 * [1e-320,2e-320]) = %.17g; proportional to high-precision reference with relative error %s",
			got, scaledRel.Text('e', 3))
	}
}

// TestHarmonicMeanErrorSemantics locks the existing error behavior:
// empty input -> ErrEmptyInput; zero -> ErrZero; negative -> ErrNegative,
// with the first offending element in iteration order determining which
// error is returned. Results are always NaN alongside the error.
func TestHarmonicMeanErrorSemantics(t *testing.T) {
	cases := []struct {
		name string
		in   stats.Float64Data
		want error
	}{
		{"empty", stats.Float64Data{}, stats.ErrEmptyInput},
		{"nil", nil, stats.ErrEmptyInput},
		{"zero", stats.Float64Data{1, 0, 9}, stats.ErrZero},
		{"negative", stats.Float64Data{10, -51.2, 8}, stats.ErrNegative},
		{"zero before negative", stats.Float64Data{0, -1}, stats.ErrZero},
		{"negative before zero", stats.Float64Data{-1, 0}, stats.ErrNegative},
		{"only zero", stats.Float64Data{0}, stats.ErrZero},
		{"only negative", stats.Float64Data{-1}, stats.ErrNegative},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := stats.HarmonicMean(c.in)
			if !errors.Is(err, c.want) {
				t.Errorf("HarmonicMean(%v) error = %v; want errors.Is(_, %v)", c.in, err, c.want)
			}
			if !math.IsNaN(got) {
				t.Errorf("HarmonicMean(%v) result = %v; want NaN with error", c.in, got)
			}
			mgot, merr := c.in.HarmonicMean()
			if !errors.Is(merr, c.want) || !math.IsNaN(mgot) {
				t.Errorf("Float64Data.HarmonicMean(%v) = (%v, %v); want NaN and %v", c.in, mgot, merr, c.want)
			}
		})
	}
}

// TestHarmonicMeanNaNPropagation preserves the historical behavior for
// NaN inputs: NaN propagates as a NaN result with a nil error (NaN is
// neither negative nor zero, so it is not an invalid-input error).
func TestHarmonicMeanNaNPropagation(t *testing.T) {
	nan := math.NaN()
	for _, in := range []stats.Float64Data{
		{nan, 1, 3},
		{1, nan, 3},
		{1, 3, nan},
	} {
		got, err := stats.HarmonicMean(in)
		if err != nil || !math.IsNaN(got) {
			t.Errorf("HarmonicMean(%v) = (%v, %v); want (NaN, nil)", in, got, err)
		}
		if mgot, merr := in.HarmonicMean(); merr != nil || !math.IsNaN(mgot) {
			t.Errorf("method HarmonicMean(%v) = (%v, %v); want (NaN, nil)", in, mgot, merr)
		}
	}
}

// TestHarmonicMeanRandomScaleFuzz compares deterministic random datasets
// spanning subnormal, normal and extreme magnitudes against the
// high-precision reference, checking finiteness, positivity and the
// min/max bounds on every case.
func TestHarmonicMeanRandomScaleFuzz(t *testing.T) {
	rng := rand.New(rand.NewSource(137137))
	for iter := 0; iter < 3000; iter++ {
		n := 1 + rng.Intn(10)
		in := make(stats.Float64Data, n)
		for i := range in {
			switch rng.Intn(3) {
			case 0:
				// Subnormal significand on the 2^-1074 grid.
				sig := 1 + rng.Uint64()%(1<<52)
				in[i] = math.Ldexp(float64(sig), -1074)
			case 1:
				// Normal value across the whole exponent range.
				frac := float64(rng.Uint64()&((1<<52)-1)) / float64(1<<52)
				in[i] = math.Ldexp(1+frac, rng.Intn(1024))
			default:
				// Mixed-scale clusters near familiar magnitudes.
				exp := []int{-1070, -900, -700, -300, -10, 0, 10, 300, 700, 1000}[rng.Intn(10)]
				in[i] = math.Ldexp(1+float64(rng.Intn(1<<40))/float64(1<<40), exp)
			}
			if in[i] == 0 || math.IsInf(in[i], 0) {
				in[i] = math.SmallestNonzeroFloat64
			}
		}

		got, err := stats.HarmonicMean(in)
		if err != nil {
			t.Fatalf("iter %d: HarmonicMean(%v) unexpected error %v", iter, in, err)
		}
		if math.IsNaN(got) || math.IsInf(got, 0) || got <= 0 {
			t.Fatalf("iter %d: HarmonicMean(%v) = %v; want finite positive", iter, in, got)
		}
		mn, mx := in[0], in[0]
		for _, v := range in[1:] {
			if v < mn {
				mn = v
			}
			if v > mx {
				mx = v
			}
		}
		if got < mn || got > mx {
			t.Fatalf("iter %d: got %v outside [%v, %v] for %v", iter, got, mn, mx, in)
		}

		ref := hmHighPrecisionReference(in)
		refNearest, _ := ref.Float64()
		if d := hmUlpDistance(got, refNearest); d > 2 {
			t.Fatalf("iter %d: got %.17g is %d ulps from reference %.17g for %v",
				iter, got, d, refNearest, in)
		}
	}
}
