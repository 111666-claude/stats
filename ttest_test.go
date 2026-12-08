package stats_test

import (
	"math"
	"testing"

	"github.com/montanaflynn/stats"
)

func TestTTestOneSample(t *testing.T) {
	// Test against known values from scipy.stats.ttest_1samp
	data := stats.Float64Data{2.5, 3.1, 2.8, 3.0, 2.9, 3.2, 2.7, 3.3, 2.6, 3.1}

	tstat, p, err := stats.TTest(data, nil, 2.5)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	// mean=2.92, sample sd≈0.2658, se=0.2658/sqrt(10)=0.08406
	// t=(2.92-2.5)/0.08406 ≈ 4.997
	if math.Abs(tstat-4.997) > 0.01 {
		t.Errorf("t statistic: got %v, want ~4.997", tstat)
	}

	if p > 0.001 {
		t.Errorf("p-value should be very small, got %v", p)
	}
}

func TestTTestTwoSample(t *testing.T) {
	data1 := stats.Float64Data{5.1, 5.5, 4.8, 5.2, 5.0}
	data2 := stats.Float64Data{4.2, 4.8, 4.0, 4.5, 4.3}

	tstat, p, err := stats.TTest(data1, data2, 0)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	// Should detect significant difference between groups
	if math.Abs(tstat) < 1.0 {
		t.Errorf("t statistic should indicate significant difference, got %v", tstat)
	}

	if p > 0.05 {
		t.Errorf("p-value should be < 0.05 for these clearly different groups, got %v", p)
	}
}

func TestTTestTwoSampleEqual(t *testing.T) {
	// Two samples from the same distribution should not be significant
	data1 := stats.Float64Data{5.0, 5.1, 4.9, 5.0, 5.1}
	data2 := stats.Float64Data{5.0, 4.9, 5.1, 5.0, 4.9}

	_, p, err := stats.TTest(data1, data2, 0)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	if p < 0.05 {
		t.Errorf("p-value should be > 0.05 for similar groups, got %v", p)
	}
}

func TestTTestEmptyInput(t *testing.T) {
	_, _, err := stats.TTest(stats.Float64Data{}, nil, 0)
	if err != stats.ErrEmptyInput {
		t.Errorf("expected ErrEmptyInput, got %v", err)
	}
}

func TestTTestOneSampleTooFewValues(t *testing.T) {
	_, _, err := stats.TTest(stats.Float64Data{1.0}, nil, 0)
	if err != stats.ErrBounds {
		t.Errorf("expected ErrBounds for single value one-sample test, got %v", err)
	}
}

func TestTTestTwoSampleTooFewValues(t *testing.T) {
	_, _, err := stats.TTest(stats.Float64Data{1.0}, stats.Float64Data{2.0}, 0)
	if err != stats.ErrBounds {
		t.Errorf("expected ErrBounds for too few values in two-sample test, got %v", err)
	}
}

func TestTTestOneSampleNoEffect(t *testing.T) {
	// Sample mean matches population mean
	data := stats.Float64Data{10.0, 10.0, 10.0, 10.0}

	tstat, p, err := stats.TTest(data, nil, 10.0)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	if tstat != 0 {
		t.Errorf("t statistic should be 0 when sample mean equals population mean, got %v", tstat)
	}

	if p != 1.0 {
		t.Errorf("p-value should be 1.0 when t=0, got %v", p)
	}
}

func TestTTestOneSampleZeroVarianceDifferentMean(t *testing.T) {
	// All identical values but different from population mean
	data := stats.Float64Data{10.0, 10.0, 10.0, 10.0}

	_, _, err := stats.TTest(data, nil, 5.0)
	if err != stats.ErrBounds {
		t.Errorf("expected ErrBounds for zero variance with different mean, got %v", err)
	}
}

func TestTTestTwoSampleSingleElement(t *testing.T) {
	// scipy.stats.ttest_ind([1], [2, 3])
	tstat, p, err := stats.TTest(stats.Float64Data{1}, stats.Float64Data{2, 3}, 0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !close(tstat, -1.7320508075688774) {
		t.Errorf("t statistic = %v, want -1.7320508075688774", tstat)
	}
	if !tolerance(p, 0.3333333333333333, 1e-10) {
		t.Errorf("p-value = %v, want 0.3333333333333333", p)
	}
}

func TestTTestTwoSampleZeroVarianceEqualMeans(t *testing.T) {
	tstat, p, err := stats.TTest(stats.Float64Data{1, 1}, stats.Float64Data{1, 1, 1}, 0)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if tstat != 0 || p != 1.0 {
		t.Errorf("got t=%v p=%v, want t=0 p=1", tstat, p)
	}
}

func TestTTestTwoSampleZeroVarianceDifferentMeans(t *testing.T) {
	tstat, p, err := stats.TTest(stats.Float64Data{1, 1}, stats.Float64Data{2, 2}, 0)
	if err != stats.ErrBounds {
		t.Errorf("expected ErrBounds for zero variance with different means, got %v", err)
	}
	if !math.IsNaN(tstat) || !math.IsNaN(p) {
		t.Errorf("got t=%v p=%v, want NaN", tstat, p)
	}
}

func TestTTestLargeStatistic(t *testing.T) {
	// Very different groups to produce extreme t value
	data1 := stats.Float64Data{100, 101, 102, 103, 104}
	data2 := stats.Float64Data{1, 2, 3, 4, 5}

	tstat, p, err := stats.TTest(data1, data2, 0)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	if tstat < 50 {
		t.Errorf("t statistic should be very large, got %v", tstat)
	}

	if p > 0.0001 {
		t.Errorf("p-value should be extremely small, got %v", p)
	}
}

// TestTTestScaleInvariance checks that scaling every value in both samples by
// the same positive factor leaves the two-sample t statistic and p-value
// unchanged. Squaring deviations of 1e-200 data underflows to zero, which
// used to turn a nonzero pooled variance into a false zero-variance case,
// and squaring 1e200 data used to overflow to Inf.
func TestTTestScaleInvariance(t *testing.T) {
	data1 := stats.Float64Data{1, 2}
	data2 := stats.Float64Data{3, 4}

	tstat, p, err := stats.TTest(data1, data2, 0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	const wantT = -2.82842712474619
	const wantP = 0.105572809
	if math.Abs(tstat-wantT) > 1e-10 {
		t.Errorf("t statistic = %v, want %v", tstat, wantT)
	}
	if math.Abs(p-wantP) > 1e-10 {
		t.Errorf("p-value = %v, want %v", p, wantP)
	}

	for _, s := range []float64{1e-200, 1e-300, 1e200, 1e300} {
		sa := make(stats.Float64Data, len(data1))
		sb := make(stats.Float64Data, len(data2))
		for i := range data1 {
			sa[i] = data1[i] * s
		}
		for i := range data2 {
			sb[i] = data2[i] * s
		}
		gotT, gotP, err := stats.TTest(sa, sb, 0)
		if err != nil {
			t.Errorf("scale %g: unexpected error: %v", s, err)
			continue
		}
		if math.Abs(gotT-wantT) > 1e-10 {
			t.Errorf("scale %g: t statistic = %v, want %v", s, gotT, wantT)
		}
		if math.Abs(gotP-wantP) > 1e-10 {
			t.Errorf("scale %g: p-value = %v, want %v", s, gotP, wantP)
		}
		if gotP < 0 || gotP > 1 {
			t.Errorf("scale %g: p-value %v out of [0,1]", s, gotP)
		}
	}
}
