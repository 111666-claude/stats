package stats_test

import (
	"math"
	"math/big"
	"math/rand"
	"reflect"
	"testing"

	"github.com/montanaflynn/stats"
)

// covZeroX and covZeroY are the sign-symmetric pair from the overflow
// report: each centered cross product is +/-1e400, so the positive and
// negative products cancel exactly and the true covariance is zero for
// both the sample and population definitions.
var covZeroX = stats.Float64Data{1e200, 1e200, -1e200, -1e200}
var covZeroY = stats.Float64Data{1e200, -1e200, 1e200, -1e200}

func covAllFinite(d stats.Float64Data) bool {
	for _, v := range d {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func covScale(d stats.Float64Data, s float64) stats.Float64Data {
	out := make(stats.Float64Data, len(d))
	for i, v := range d {
		out[i] = v * s
	}
	return out
}

// covExactReference computes the covariance of the exact float64 input
// values with arbitrary-precision rationals. sample selects the n-1
// denominator instead of the population n denominator.
func covExactReference(x, y stats.Float64Data, sample bool) float64 {
	n := int64(len(x))
	sumX := new(big.Rat)
	sumY := new(big.Rat)
	for i := range x {
		sumX.Add(sumX, new(big.Rat).SetFloat64(x[i]))
		sumY.Add(sumY, new(big.Rat).SetFloat64(y[i]))
	}
	nr := big.NewRat(n, 1)
	meanX := new(big.Rat).Quo(sumX, nr)
	meanY := new(big.Rat).Quo(sumY, nr)

	sum := new(big.Rat)
	for i := range x {
		dx := new(big.Rat).Sub(new(big.Rat).SetFloat64(x[i]), meanX)
		dy := new(big.Rat).Sub(new(big.Rat).SetFloat64(y[i]), meanY)
		sum.Add(sum, new(big.Rat).Mul(dx, dy))
	}
	if sample {
		sum.Quo(sum, big.NewRat(n-1, 1))
	} else {
		sum.Quo(sum, nr)
	}
	ref, _ := sum.Float64()
	return ref
}

func covCall(x, y stats.Float64Data, sample bool) (float64, error) {
	if sample {
		return stats.Covariance(x, y)
	}
	return stats.CovariancePopulation(x, y)
}

// TestCovarianceExtremeCancellation is the regression for the reported
// overflow: raw cross products are +/-1e400, overflow to +/-Inf and their
// cancellation becomes NaN. Both APIs must return exactly 0 with no error.
func TestCovarianceExtremeCancellation(t *testing.T) {
	xOrig := append(stats.Float64Data(nil), covZeroX...)
	yOrig := append(stats.Float64Data(nil), covZeroY...)

	for _, sample := range []bool{false, true} {
		got, err := covCall(covZeroX, covZeroY, sample)
		label := "CovariancePopulation"
		if sample {
			label = "Covariance"
		}
		if err != nil {
			t.Errorf("%s(extreme pair) returned error %v; want nil", label, err)
			continue
		}
		if got != 0 {
			t.Errorf("%s(extreme pair) = %v (NaN=%v); want exactly 0", label, got, math.IsNaN(got))
		}
	}

	// The Float64Data method receivers must be fixed as well.
	if v, err := covZeroX.Covariance(covZeroY); err != nil || v != 0 {
		t.Errorf("Float64Data.Covariance = %v, %v; want 0, nil", v, err)
	}
	if v, err := covZeroX.CovariancePopulation(covZeroY); err != nil || v != 0 {
		t.Errorf("Float64Data.CovariancePopulation = %v, %v; want 0, nil", v, err)
	}

	// The fix must not mutate the caller's slices.
	if !reflect.DeepEqual(covZeroX, xOrig) || !reflect.DeepEqual(covZeroY, yOrig) {
		t.Error("covariance modified its input slices")
	}
}

// TestCovarianceExtremeColumnScale checks the covariance scaling relation
// Cov(a*x, y) = a*Cov(x, y) on the zero-covariance extreme pair: scaling a
// whole column by any finite factor that keeps the inputs finite must still
// give exactly zero, even when the scaled cross products overflow in the
// unscaled computation.
func TestCovarianceExtremeColumnScale(t *testing.T) {
	scales := []float64{-1, 0.1, 2, 3.5, 1e50, 1e100, 1e-100, 1e-200}
	for _, s := range scales {
		scaledX := covScale(covZeroX, s)
		scaledY := covScale(covZeroY, s)
		if !covAllFinite(scaledX) || !covAllFinite(scaledY) {
			continue
		}

		// Scale only the first column: Cov(s*x, y) must stay zero.
		for _, sample := range []bool{false, true} {
			got, err := covCall(scaledX, covZeroY, sample)
			name := "population"
			if sample {
				name = "sample"
			}
			if err != nil {
				t.Errorf("%s covariance with scaled first column s=%g: %v; want nil", name, s, err)
				continue
			}
			if got != 0 {
				t.Errorf("%s covariance with scaled first column s=%g = %v; want exactly 0", name, s, got)
			}
		}

		// Scale only the second column: Cov(x, s*y) must stay zero.
		for _, sample := range []bool{false, true} {
			got, err := covCall(covZeroX, scaledY, sample)
			name := "population"
			if sample {
				name = "sample"
			}
			if err != nil {
				t.Errorf("%s covariance with scaled second column s=%g: %v; want nil", name, s, err)
				continue
			}
			if got != 0 {
				t.Errorf("%s covariance with scaled second column s=%g = %v; want exactly 0", name, s, got)
			}
		}

		// Scaling both columns by the same factor preserves the zero too.
		for _, sample := range []bool{false, true} {
			if got, err := covCall(scaledX, scaledY, sample); err != nil || got != 0 {
				t.Errorf("both columns scaled by %g sample=%v: got %v, %v; want 0, nil", s, sample, got, err)
			}
		}
	}
}

// TestCovarianceAgainstHighPrecisionReference checks small-magnitude and
// ordinary samples against an exact rational reference computed from the
// float64 input values. The sample recurrence keeps its historical rounding,
// so a relative tolerance well above a few ulps is used.
func TestCovarianceAgainstHighPrecisionReference(t *testing.T) {
	rng := rand.New(rand.NewSource(20261209))
	randomX := make(stats.Float64Data, 64)
	randomY := make(stats.Float64Data, 64)
	for i := range randomX {
		randomX[i] = (rng.Float64() - 0.5) * 200
		randomY[i] = 0.7*randomX[i] + (rng.Float64()-0.5)*10
	}

	datasets := []struct {
		name string
		x, y stats.Float64Data
	}{
		// The arrays pinned by the original covariance tests.
		{"pinned-sample", stats.Float64Data{1, 2, 3, 4, 5}, stats.Float64Data{1, 2, 3, 5, 6}},
		{"pinned-pop", stats.Float64Data{1, 2, 3.5, 3.7, 8, 12}, stats.Float64Data{0.5, 1, 2.1, 3.4, 3.4, 4}},
		// The data used by the data-method tests.
		{"methods", stats.Float64Data{-10, -10.001, 5, 1.1, 2, 3, 4.20, 5}, stats.Float64Data{-9, -9.001, 4, .1, 1, 2, 3.20, 5}},
		// Small magnitudes whose covariance is still representable.
		{"small-1e-100", covScale(stats.Float64Data{1, 2, 3, 4, 5, 6}, 1e-100), covScale(stats.Float64Data{2, -1, 3, -4, 5, -6}, 1e-100)},
		{"small-1e-150", covScale(stats.Float64Data{1.5, 2.5, 3.5, 4.5}, 1e-150), covScale(stats.Float64Data{4, 3, 2, 1}, 1e-150)},
		// Denormal-adjacent tiny values.
		{"tiny-denorm", stats.Float64Data{5e-324, 1e-323, 0, 2e-323, 0}, stats.Float64Data{1e-323, 5e-324, 2e-323, 0, 1e-323}},
		// Deterministic ordinary random sample with a linear relationship.
		{"random-normal", randomX, randomY},
		// Large but safe magnitudes with a nonzero, representable result.
		{"large-safe", covScale(stats.Float64Data{1, 2, 3, 4, 5}, 1e150), covScale(stats.Float64Data{1, 2, 3, 4, 5}, 1e150)},
	}

	for _, d := range datasets {
		for _, sample := range []bool{false, true} {
			want := covExactReference(d.x, d.y, sample)
			got, err := covCall(d.x, d.y, sample)
			label := d.name
			if sample {
				label += "/sample"
			} else {
				label += "/population"
			}
			if err != nil {
				t.Errorf("%s: unexpected error %v", label, err)
				continue
			}
			if math.IsNaN(got) {
				t.Errorf("%s: got NaN; high-precision reference is %v", label, want)
				continue
			}
			if !tolerance(got, want, 1e-12) {
				t.Errorf("%s = %.17g; high-precision reference = %.17g (rel diff %g)", label, got, want, math.Abs((got-want)/want))
			}
		}
	}
}

// TestCovarianceScaleRelationNonZero checks Cov(a*x, y) = a*Cov(x, y) and
// Cov(a*x, b*y) = a*b*Cov(x, y) on ordinary data pushed to extreme scales
// where the final covariance is still representable.
func TestCovarianceScaleRelationNonZero(t *testing.T) {
	x := stats.Float64Data{3.2, 1.1, 4.8, 2.5, 9.0, 7.3, 0.4, 5.5}
	y := stats.Float64Data{1.5, 2.7, 3.1, 4.9, 5.2, 6.8, 7.4, 8.6}

	for _, sample := range []bool{false, true} {
		base, err := covCall(x, y, sample)
		if err != nil {
			t.Fatalf("base covariance: %v", err)
		}

		for _, s := range []float64{-3, 2, 0.5, 1e100, 1e-100, 1e150, 1e-150} {
			xs := covScale(x, s)
			if !covAllFinite(xs) {
				continue
			}
			got, err := covCall(xs, y, sample)
			if err != nil {
				t.Errorf("one-column scale %g sample=%v: %v", s, sample, err)
				continue
			}
			if want := base * s; !tolerance(got, want, 1e-9) {
				t.Errorf("Cov(s*x, y) at s=%g sample=%v: got %.17g, want %.17g", s, sample, got, want)
			}
		}

		for _, s := range []float64{2, -2, 1e100, 1e-100} {
			xs := covScale(x, s)
			ys := covScale(y, s)
			if !covAllFinite(xs) || !covAllFinite(ys) {
				continue
			}
			got, err := covCall(xs, ys, sample)
			if err != nil {
				t.Errorf("two-column scale %g sample=%v: %v", s, sample, err)
				continue
			}
			want := base * s * s
			if !tolerance(got, want, 1e-9) {
				t.Errorf("Cov(s*x, s*y) at s=%g sample=%v: got %.17g, want %.17g", s, sample, got, want)
			}
		}
	}
}

// TestCovarianceErrorSemanticsUnchanged locks the pre-existing validation
// and NaN/Inf propagation behavior.
func TestCovarianceErrorSemanticsUnchanged(t *testing.T) {
	nan := math.NaN()
	inf := math.Inf(1)
	cases := []struct {
		name      string
		x, y      stats.Float64Data
		sample    bool
		wantErr   error
		wantNaN   bool
		wantValue float64
	}{
		{"empty-sample", stats.Float64Data{}, stats.Float64Data{1}, true, stats.EmptyInputErr, true, 0},
		{"empty-population", stats.Float64Data{}, stats.Float64Data{1}, false, stats.EmptyInputErr, true, 0},
		{"mismatched-sample", stats.Float64Data{1, 2}, stats.Float64Data{1}, true, stats.SizeErr, true, 0},
		{"mismatched-population", stats.Float64Data{1, 2}, stats.Float64Data{1}, false, stats.SizeErr, true, 0},
		{"single-sample-toofew", stats.Float64Data{3}, stats.Float64Data{2}, true, stats.ErrTooFew, true, 0},
		{"single-population-zero", stats.Float64Data{3}, stats.Float64Data{2}, false, nil, false, 0},
		{"nan-sample", stats.Float64Data{1, nan, 3, 4}, stats.Float64Data{1, 2, 3, 4}, true, nil, true, 0},
		{"nan-population", stats.Float64Data{1, nan, 3, 4}, stats.Float64Data{1, 2, 3, 4}, false, nil, true, 0},
		{"inf-sample", stats.Float64Data{1, inf, 3, 4}, stats.Float64Data{1, 2, 3, 4}, true, nil, true, 0},
		{"inf-population", stats.Float64Data{1, inf, 3, 4}, stats.Float64Data{1, 2, 3, 4}, false, nil, true, 0},
		{"neginf-sample", stats.Float64Data{1, -inf, 3, 4}, stats.Float64Data{1, 2, 3, 4}, true, nil, true, 0},
	}

	for _, c := range cases {
		got, err := covCall(c.x, c.y, c.sample)
		if err != c.wantErr {
			t.Errorf("%s: err = %v; want %v", c.name, err, c.wantErr)
		}
		if c.wantNaN && !math.IsNaN(got) {
			t.Errorf("%s: result = %v; want NaN", c.name, got)
		}
		if !c.wantNaN && c.wantErr == nil && got != c.wantValue {
			t.Errorf("%s: result = %v; want %v", c.name, got, c.wantValue)
		}
	}
}
