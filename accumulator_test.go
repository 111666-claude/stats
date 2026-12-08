package stats_test

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/montanaflynn/stats"
)

// uid154RelClose reports whether got and want agree within tol relative to
// the larger magnitude. Unlike the package's close helper it does not require
// an absolute 1e-14 agreement when the expected value is zero at extreme
// scales, where cancellation rounding dominates.
func uid154RelClose(got, want, tol float64) bool {
	if got == want {
		return true
	}
	d := math.Abs(got - want)
	scale := math.Max(math.Abs(got), math.Abs(want))
	if scale == 0 {
		return d == 0
	}
	return d/scale <= tol
}

func uid154RelDiff(got, want float64) float64 {
	scale := math.Max(math.Abs(got), math.Abs(want))
	if scale == 0 {
		return math.Abs(got - want)
	}
	return math.Abs(got-want) / scale
}

// uid154From builds an accumulator by appending every value one at a time.
func uid154From(xs []float64) *stats.Accumulator {
	a := stats.NewAccumulator()
	for _, x := range xs {
		a.Add(x)
	}
	return a
}

// uid154CheckStat compares one accumulator statistic against a reference
// value, treating matching infinities and NaNs as agreement.
func uid154CheckStat(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	switch {
	case math.IsNaN(want):
		if !math.IsNaN(got) {
			t.Errorf("%s = %v, want NaN", name, got)
		}
	case math.IsInf(want, 0):
		if !math.IsInf(got, 0) || math.Signbit(got) != math.Signbit(want) {
			t.Errorf("%s = %v, want %v", name, got, want)
		}
	default:
		if !uid154RelClose(got, want, tol) {
			t.Errorf("%s = %.17g, want %.17g (relative diff %.3g > %.0e)",
				name, got, want, uid154RelDiff(got, want), tol)
		}
	}
}

// TestAccumulatorCanonicalShardMerge pins the example from the task:
// shards [1,2] and [3,4] merged must give count 4, mean 2.5,
// population variance 1.25 and sample variance 5/3.
func TestUID154AccumulatorCanonicalShardMerge(t *testing.T) {
	shard1 := stats.NewAccumulator()
	shard1.Add(1)
	shard1.Add(2)

	shard2 := stats.NewAccumulator()
	shard2.Append(3) // exercise the Append alias
	shard2.Push(4)   // exercise the Push alias

	merged := shard1.Merge(shard2)
	if merged != shard1 {
		t.Fatal("Merge should return the receiver for chaining")
	}
	if shard2.Count() != 2 {
		t.Errorf("Merge must not modify the other shard's count: got %d", shard2.Count())
	}
	if shard1.Count() != 4 {
		t.Errorf("Count = %d, want 4", shard1.Count())
	}

	if m, err := shard1.Mean(); err != nil || m != 2.5 {
		t.Errorf("Mean = %v, %v; want 2.5, nil", m, err)
	}
	if pv, err := shard1.PopulationVariance(); err != nil || pv != 1.25 {
		t.Errorf("PopulationVariance = %v, %v; want 1.25, nil", pv, err)
	}
	if sv, err := shard1.SampleVariance(); err != nil || sv != 5.0/3 {
		t.Errorf("SampleVariance = %.17g, %v; want %.17g (5/3), nil", sv, err, 5.0/3)
	}
	if psd, err := shard1.PopulationStdDev(); err != nil || !close(psd, math.Sqrt(1.25)) {
		t.Errorf("PopulationStdDev = %v, %v; want %v", psd, err, math.Sqrt(1.25))
	}
	if ssd, err := shard1.SampleStdDev(); err != nil || !close(ssd, math.Sqrt(5.0/3)) {
		t.Errorf("SampleStdDev = %v, %v; want %v", ssd, err, math.Sqrt(5.0/3))
	}

	// The snapshot carries the same headline values as exported fields.
	s := shard1.Summary()
	if s.Count != 4 {
		t.Errorf("Summary.Count = %d, want 4", s.Count)
	}
	if s.Mean != 2.5 || s.PopulationVariance != 1.25 || s.SampleVariance != 5.0/3 {
		t.Errorf("Summary = %+v; want Mean 2.5, PopVar 1.25, SampleVar 5/3", s)
	}
	if !close(s.PopulationStdDev, math.Sqrt(1.25)) || !close(s.SampleStdDev, math.Sqrt(5.0/3)) {
		t.Errorf("Summary stddevs = %v, %v; want %v, %v",
			s.PopulationStdDev, s.SampleStdDev, math.Sqrt(1.25), math.Sqrt(5.0/3))
	}

	// The pure two-shard merge produces the same result and leaves both
	// inputs untouched.
	pure := stats.MergeAccumulators(uid154From([]float64{1, 2}), uid154From([]float64{3, 4}))
	if pure.Count() != 4 {
		t.Errorf("MergeAccumulators Count = %d, want 4", pure.Count())
	}
	ps := pure.Summary()
	if ps.Mean != 2.5 || ps.PopulationVariance != 1.25 || ps.SampleVariance != 5.0/3 {
		t.Errorf("MergeAccumulators summary = %+v", ps)
	}
}

// TestAccumulatorEmptyAndSingle gives the required explicit semantics for
// the empty set and a single observation, matching the package's existing
// error sentinels.
func TestUID154AccumulatorEmptyAndSingle(t *testing.T) {
	// The zero value is a usable empty accumulator.
	var empty stats.Accumulator
	if empty.Count() != 0 {
		t.Fatalf("zero-value Count = %d, want 0", empty.Count())
	}

	wantEmpty := func(name string, got float64, err error) {
		t.Helper()
		if !math.IsNaN(got) {
			t.Errorf("%s on empty = %v; want NaN", name, got)
		}
		if !errors.Is(err, stats.ErrEmptyInput) {
			t.Errorf("%s on empty error = %v; want ErrEmptyInput", name, err)
		}
	}
	m, err := empty.Mean()
	wantEmpty("Mean", m, err)
	v, err := empty.PopulationVariance()
	wantEmpty("PopulationVariance", v, err)
	v, err = empty.SampleVariance()
	wantEmpty("SampleVariance", v, err)
	d, err := empty.PopulationStdDev()
	wantEmpty("PopulationStdDev", d, err)
	d, err = empty.SampleStdDev()
	wantEmpty("SampleStdDev", d, err)
	// ErrTooFew generalizes ErrEmptyInput via errors.Is, as elsewhere.
	if _, err := empty.SampleVariance(); !errors.Is(err, stats.ErrEmptyInput) {
		t.Errorf("empty SampleVariance error %v does not match ErrEmptyInput", err)
	}

	s := empty.Summary()
	if s.Count != 0 || !allNaN([]float64{s.Mean, s.PopulationVariance, s.SampleVariance,
		s.PopulationStdDev, s.SampleStdDev}) {
		t.Errorf("empty Summary = %+v; want Count 0 and all-NaN stats", s)
	}

	// A single finite point: mean and population moments are well defined
	// (population variance/stddev are zero); sample moments need n-1.
	one := stats.NewAccumulator()
	one.Add(3.5)
	if one.Count() != 1 {
		t.Fatalf("single Count = %d, want 1", one.Count())
	}
	if m, err := one.Mean(); err != nil || m != 3.5 {
		t.Errorf("single Mean = %v, %v; want 3.5", m, err)
	}
	if v, err := one.PopulationVariance(); err != nil || v != 0 {
		t.Errorf("single PopulationVariance = %v, %v; want 0", v, err)
	}
	if d, err := one.PopulationStdDev(); err != nil || d != 0 {
		t.Errorf("single PopulationStdDev = %v, %v; want 0", d, err)
	}
	for name, call := range map[string]func() (float64, error){
		"SampleVariance": one.SampleVariance,
		"SampleStdDev":   one.SampleStdDev,
		"VarS":           one.VarS,
		"StdDevS":        one.StdDevS,
	} {
		got, err := call()
		if !math.IsNaN(got) || err != stats.ErrTooFew {
			t.Errorf("single %s = %v, %v; want NaN, ErrTooFew", name, got, err)
		}
	}
	ss := one.Summary()
	if ss.Mean != 3.5 || ss.PopulationVariance != 0 || ss.PopulationStdDev != 0 {
		t.Errorf("single Summary = %+v", ss)
	}
	if !math.IsNaN(ss.SampleVariance) || !math.IsNaN(ss.SampleStdDev) {
		t.Errorf("single Summary sample stats = %v, %v; want NaN",
			ss.SampleVariance, ss.SampleStdDev)
	}

	// Nil merges are treated as empty shards.
	if merged := stats.MergeAccumulators(nil, nil); merged.Count() != 0 {
		t.Errorf("MergeAccumulators(nil,nil) Count = %d, want 0", merged.Count())
	}
	if got := one.Merge(nil); got != one {
		t.Error("Merge(nil) should return the receiver unchanged")
	}
}

// TestAccumulatorRandomShardsAgainstStats splits random data into random
// shards, merges them in a random order, and checks every statistic against
// the package's slice-based functions on the full data.
func TestUID154AccumulatorRandomShardsAgainstStats(t *testing.T) {
	r := rand.New(rand.NewSource(1540154))
	scales := []float64{
		1, 1e-300, math.Ldexp(1, -1000), 1e-200, 1e-150, 1e-6,
		1e6, 1e150, math.Ldexp(1, 1000), 1e200, 1e300,
	}

	for trial := 0; trial < 300; trial++ {
		n := 2 + r.Intn(400)
		scale := scales[r.Intn(len(scales))]
		full := make(stats.Float64Data, n)
		for i := range full {
			// Positive location keeps the mean non-zero at every scale so
			// relative comparisons stay meaningful. Spread is uniform.
			base := 100 + 10*r.Float64()
			full[i] = base * scale
		}

		// Random non-empty contiguous shards.
		limit := 6
		if n < limit {
			limit = n
		}
		k := 1 + r.Intn(limit)
		cuts := r.Perm(n - 1)[:k-1]
		sort.Ints(cuts)
		bounds := make([]int, 0, k+1)
		bounds = append(bounds, 0)
		for _, c := range cuts {
			bounds = append(bounds, c+1)
		}
		bounds = append(bounds, n)

		shards := make([]*stats.Accumulator, k)
		for j := 0; j < k; j++ {
			seg := full[bounds[j]:bounds[j+1]]
			shards[j] = stats.NewAccumulatorFromData(seg)
			if shards[j].Count() != len(seg) {
				t.Fatalf("trial %d shard %d count = %d, want %d", trial, j,
					shards[j].Count(), len(seg))
			}
		}

		// Merge the shards in a random permutation into a fresh accumulator.
		order := r.Perm(k)
		merged := stats.NewAccumulator()
		for _, idx := range order {
			merged.Merge(shards[idx])
		}
		if merged.Count() != n {
			t.Fatalf("trial %d merged Count = %d, want %d", trial, merged.Count(), n)
		}

		sum := merged.Summary()
		wantMean, err := stats.Mean(full)
		if err != nil {
			t.Fatalf("trial %d Mean reference error: %v", trial, err)
		}
		wantPV, err := stats.PopulationVariance(full)
		if err != nil {
			t.Fatalf("trial %d PopulationVariance reference error: %v", trial, err)
		}
		wantSV, err := stats.SampleVariance(full)
		if err != nil {
			t.Fatalf("trial %d SampleVariance reference error: %v", trial, err)
		}
		wantPSD, err := stats.StandardDeviationPopulation(full)
		if err != nil {
			t.Fatalf("trial %d StandardDeviationPopulation reference error: %v", trial, err)
		}
		wantSSD, err := stats.StandardDeviationSample(full)
		if err != nil {
			t.Fatalf("trial %d StandardDeviationSample reference error: %v", trial, err)
		}

		const tol = 1e-10
		uid154CheckStat(t, fmt.Sprintf("trial%d Mean(scale=%g)", trial, scale),
			sum.Mean, wantMean, tol)
		uid154CheckStat(t, fmt.Sprintf("trial%d PopVar(scale=%g)", trial, scale),
			sum.PopulationVariance, wantPV, tol)
		uid154CheckStat(t, fmt.Sprintf("trial%d SampleVar(scale=%g)", trial, scale),
			sum.SampleVariance, wantSV, tol)
		uid154CheckStat(t, fmt.Sprintf("trial%d PopStd(scale=%g)", trial, scale),
			sum.PopulationStdDev, wantPSD, tol)
		uid154CheckStat(t, fmt.Sprintf("trial%d SampleStd(scale=%g)", trial, scale),
			sum.SampleStdDev, wantSSD, tol)
	}
}

// TestAccumulatorMixedShardScales gives every shard its own extreme scale
// and checks the merged standard deviations against the whole-data package
// functions, which use the same single global power-of-two frame.
func TestUID154AccumulatorMixedShardScales(t *testing.T) {
	r := rand.New(rand.NewSource(15499))
	scales := []float64{1e-200, 1e-100, 1, 1e100, 1e200, math.MaxFloat64 / 1e300}

	for trial := 0; trial < 80; trial++ {
		k := 2 + r.Intn(4)
		var full stats.Float64Data
		shards := make([]*stats.Accumulator, k)
		for j := 0; j < k; j++ {
			scale := scales[r.Intn(len(scales))]
			m := 1 + r.Intn(50)
			seg := make([]float64, m)
			for i := range seg {
				seg[i] = (r.Float64()*2 - 1) * 10 * scale
				full = append(full, seg[i])
			}
			shards[j] = uid154From(seg)
		}

		merged := stats.MergeAccumulators(shards[0], shards[1])
		for _, s := range shards[2:] {
			merged.Merge(s)
		}
		if merged.Count() != len(full) {
			t.Fatalf("mixed trial %d count = %d, want %d", trial, merged.Count(), len(full))
		}

		gotPSD, err := merged.PopulationStdDev()
		if err != nil {
			t.Fatalf("mixed trial %d PopStdDev error: %v", trial, err)
		}
		wantPSD, err := stats.StandardDeviationPopulation(full)
		if err != nil {
			t.Fatalf("mixed trial %d ref PopStdDev error: %v", trial, err)
		}
		uid154CheckStat(t, fmt.Sprintf("mixed%d PopStdDev", trial), gotPSD, wantPSD, 1e-8)

		gotSSD, err := merged.SampleStdDev()
		if err != nil {
			t.Fatalf("mixed trial %d SampleStdDev error: %v", trial, err)
		}
		wantSSD, err := stats.StandardDeviationSample(full)
		if err != nil {
			t.Fatalf("mixed trial %d ref SampleStdDev error: %v", trial, err)
		}
		uid154CheckStat(t, fmt.Sprintf("mixed%d SampleStdDev", trial), gotSSD, wantSSD, 1e-8)

		gotMean, err := merged.Mean()
		if err != nil {
			t.Fatalf("mixed trial %d Mean error: %v", trial, err)
		}
		wantMean, _ := stats.Mean(full)
		uid154CheckStat(t, fmt.Sprintf("mixed%d Mean", trial), gotMean, wantMean, 1e-8)
	}
}

// TestAccumulatorMergeOrderAndSplitInvariance compares several ways of
// accumulating the same data: one pass, contiguous shards in order, shards
// merged in reverse order, and a pairwise tree merge.
func TestUID154AccumulatorMergeOrderAndSplitInvariance(t *testing.T) {
	r := rand.New(rand.NewSource(154321))
	for trial := 0; trial < 200; trial++ {
		n := 10 + r.Intn(300)
		data := make([]float64, n)
		for i := range data {
			data[i] = (r.Float64()*2 - 1) * 1e6
		}

		direct := uid154From(data).Summary()

		// Split into random shards.
		k := 2 + r.Intn(5)
		if k > n {
			k = n
		}
		bounds := make([]int, k+1)
		for j := 1; j < k; j++ {
			bounds[j] = j * n / k
		}
		bounds[k] = n

		natural := stats.NewAccumulator()
		for j := 0; j < k; j++ {
			natural.Merge(uid154From(data[bounds[j]:bounds[j+1]]))
		}

		reversed := stats.NewAccumulator()
		for j := k - 1; j >= 0; j-- {
			reversed.Merge(uid154From(data[bounds[j]:bounds[j+1]]))
		}

		// Pairwise tree merge of the shard accumulators.
		var level []*stats.Accumulator
		for j := 0; j < k; j++ {
			level = append(level, uid154From(data[bounds[j]:bounds[j+1]]))
		}
		for len(level) > 1 {
			var next []*stats.Accumulator
			for i := 0; i < len(level); i += 2 {
				if i+1 < len(level) {
					next = append(next, stats.MergeAccumulators(level[i], level[i+1]))
				} else {
					next = append(next, level[i])
				}
			}
			level = next
		}
		tree := level[0].Summary()
		nat := natural.Summary()
		rev := reversed.Summary()

		if direct.Count != n || nat.Count != n || rev.Count != n || tree.Count != n {
			t.Fatalf("trial %d counts: direct=%d natural=%d reversed=%d tree=%d want %d",
				trial, direct.Count, nat.Count, rev.Count, tree.Count, n)
		}
		for _, other := range []uid154SummaryLike{
			{name: "natural", s: nat}, {name: "reversed", s: rev}, {name: "tree", s: tree},
		} {
			uid154CheckStat(t, fmt.Sprintf("order%d %s Mean", trial, other.name),
				other.s.Mean, direct.Mean, 1e-12)
			uid154CheckStat(t, fmt.Sprintf("order%d %s PopVar", trial, other.name),
				other.s.PopulationVariance, direct.PopulationVariance, 1e-12)
			uid154CheckStat(t, fmt.Sprintf("order%d %s SampleVar", trial, other.name),
				other.s.SampleVariance, direct.SampleVariance, 1e-12)
			uid154CheckStat(t, fmt.Sprintf("order%d %s PopStd", trial, other.name),
				other.s.PopulationStdDev, direct.PopulationStdDev, 1e-12)
			uid154CheckStat(t, fmt.Sprintf("order%d %s SampleStd", trial, other.name),
				other.s.SampleStdDev, direct.SampleStdDev, 1e-12)
		}
	}
}

// uid154SummaryLike is a tiny local adapter for table-free loop checks.
type uid154SummaryLike struct {
	name string
	s    stats.MomentSummary
}

// TestAccumulatorExtremeScales mirrors the library's own extreme-scale
// variance regression: [1,2,3,4]*s with s=1e±150 split across two shards.
func TestUID154AccumulatorExtremeScales(t *testing.T) {
	for _, s := range []float64{1e150, 1e-150, 1e200, 1e-200, math.Ldexp(1, 900), math.Ldexp(1, -900)} {
		shards := []*stats.Accumulator{
			uid154From([]float64{1 * s, 2 * s}),
			uid154From([]float64{3 * s, 4 * s}),
		}
		merged := stats.MergeAccumulators(shards[0], shards[1])

		wantPV := 1.25 * s * s
		wantSV := (5.0 / 3) * s * s
		pv, err := merged.PopulationVariance()
		if err != nil {
			t.Errorf("s=%g PopulationVariance error: %v", s, err)
		}
		sv, err := merged.SampleVariance()
		if err != nil {
			t.Errorf("s=%g SampleVariance error: %v", s, err)
		}
		uid154CheckStat(t, fmt.Sprintf("extreme s=%g PopVar", s), pv, wantPV, 1e-12)
		uid154CheckStat(t, fmt.Sprintf("extreme s=%g SampleVar", s), sv, wantSV, 1e-12)

		// Standard deviations must stay finite whenever their magnitude is
		// representable; the squared variance is allowed to overflow.
		psd, err := merged.PopulationStdDev()
		if err != nil {
			t.Errorf("s=%g PopulationStdDev error: %v", s, err)
		}
		if math.IsNaN(psd) {
			t.Errorf("s=%g PopulationStdDev is NaN", s)
		}
		wantPSD := math.Sqrt(1.25) * math.Abs(s)
		if !math.IsInf(wantPSD, 0) && !math.IsNaN(wantPSD) {
			uid154CheckStat(t, fmt.Sprintf("extreme s=%g PopStd", s), psd, wantPSD, 1e-12)
		} else if !math.IsInf(psd, 0) {
			t.Errorf("s=%g PopStdDev = %v; want Inf", s, psd)
		}
	}

	// A MaxFloat64-anchored pair must not produce NaN intermediates and its
	// population standard deviation is representable (~0.25 MaxFloat).
	big := uid154From([]float64{math.MaxFloat64, math.MaxFloat64 / 2})
	psd, err := big.PopulationStdDev()
	if err != nil || math.IsNaN(psd) || math.IsInf(psd, 0) {
		t.Errorf("MaxFloat pair PopStdDev = %v, %v; want finite", psd, err)
	}
	wantBig, _ := stats.StandardDeviationPopulation(stats.Float64Data{
		math.MaxFloat64, math.MaxFloat64 / 2,
	})
	if !uid154RelClose(psd, wantBig, 1e-12) {
		t.Errorf("MaxFloat pair PopStdDev = %.17g, ref %.17g", psd, wantBig)
	}

	// Subnormal-scale observations stay on the non-NaN path and agree with
	// the package's own scaled implementation within subnormal rounding.
	tiny := uid154From([]float64{1e-320, 2e-320, 3e-320, 4e-320})
	tsd, err := tiny.PopulationStdDev()
	if err != nil || math.IsNaN(tsd) {
		t.Errorf("subnormal PopStdDev = %v, %v; want non-NaN", tsd, err)
	}
	wantTiny, _ := stats.StandardDeviationPopulation(stats.Float64Data{
		1e-320, 2e-320, 3e-320, 4e-320,
	})
	if !uid154RelClose(tsd, wantTiny, 1e-6) {
		t.Errorf("subnormal PopStdDev = %.17g, ref %.17g", tsd, wantTiny)
	}
}

// TestAccumulatorIndependenceAndNoGlobalState checks that accumulators do
// not share state and that the functional merge does not alias inputs.
func TestUID154AccumulatorIndependenceAndNoGlobalState(t *testing.T) {
	a := uid154From([]float64{1, 2, 3})
	b := uid154From([]float64{10, 20})

	m := stats.MergeAccumulators(a, b)
	if m.Count() != 5 {
		t.Fatalf("merged count = %d, want 5", m.Count())
	}
	// Mutating the merged accumulator must not touch either input.
	m.Add(100)
	if a.Count() != 3 || b.Count() != 2 {
		t.Errorf("inputs mutated after merge: a=%d b=%d", a.Count(), b.Count())
	}
	if ma, _ := a.Mean(); ma != 2 {
		t.Errorf("a.Mean after merged add = %v; want 2", ma)
	}
	if mb, _ := b.Mean(); mb != 15 {
		t.Errorf("b.Mean after merged add = %v; want 15", mb)
	}

	// Repeated independent accumulators over the same stream agree exactly
	// on the headline moments (deterministic, no package-global randomness).
	x := uid154From([]float64{1.5, -2.5, 3.5, -4.5, 5.5})
	y := stats.NewAccumulatorFromData(stats.Float64Data{1.5, -2.5, 3.5, -4.5, 5.5})
	sx, sy := x.Summary(), y.Summary()
	if sx != sy {
		t.Errorf("independent accumulators differ:\n%+v\n%+v", sx, sy)
	}
}

// TestAccumulatorCompatibilitySurface exercises every documented alias and
// alternative entry point so the supported API stays coherent.
func TestUID154AccumulatorCompatibilitySurface(t *testing.T) {
	// Alternative type names and constructors share the implementation.
	var ma *stats.MomentAccumulator = stats.NewMomentAccumulator()
	var sa *stats.StreamingAccumulator = stats.NewStreamingAccumulator()
	var ss *stats.StreamingStats = stats.NewStreamingStats()
	var mm *stats.Moments = stats.NewMoments()
	var mo *stats.Moment = stats.NewMoment()

	for i, a := range []*stats.Accumulator{
		ma, (*stats.Accumulator)(sa), (*stats.Accumulator)(ss),
		(*stats.Accumulator)(mm), (*stats.Accumulator)(mo),
	} {
		a.AddAll(1, 2)
		a.AddData(stats.Float64Data{3, 4})
		if a.Count() != 4 {
			t.Errorf("alias %d Count = %d, want 4", i, a.Count())
		}
		if m, err := a.Mean(); err != nil || m != 2.5 {
			t.Errorf("alias %d Mean = %v, %v", i, m, err)
		}
		if v, err := a.VarP(); err != nil || v != 1.25 {
			t.Errorf("alias %d VarP = %v, %v; want 1.25", i, v, err)
		}
		if v, err := a.VarS(); err != nil || v != 5.0/3 {
			t.Errorf("alias %d VarS = %v, %v; want 5/3", i, v, err)
		}
		if d, err := a.StdDevP(); err != nil || !close(d, math.Sqrt(1.25)) {
			t.Errorf("alias %d StdDevP = %v, %v", i, d, err)
		}
		if d, err := a.StdDevS(); err != nil || !close(d, math.Sqrt(5.0/3)) {
			t.Errorf("alias %d StdDevS = %v, %v", i, d, err)
		}
		if a.Result() != a.Summary() || a.Stats() != a.Summary() || a.Moments() != a.Summary() {
			t.Errorf("alias %d snapshot methods disagree with Summary", i)
		}
	}
}

// TestAccumulatorLargeStream feeds two million points and cross-checks the
// result against the slice functions, proving the state stays O(1) and the
// scaled moments do not overflow on long streams.
func TestUID154AccumulatorLargeStream(t *testing.T) {
	const n = 2_000_000
	data := make(stats.Float64Data, n)
	a := stats.NewAccumulator()
	for i := 0; i < n; i++ {
		v := math.Sin(float64(i)*0.01) * 1e6
		data[i] = v
		a.Add(v)
	}
	if a.Count() != n {
		t.Fatalf("Count = %d, want %d", a.Count(), n)
	}
	s := a.Summary()
	wantMean, _ := stats.Mean(data)
	wantPV, _ := stats.PopulationVariance(data)
	wantSV, _ := stats.SampleVariance(data)
	uid154CheckStat(t, "large Mean", s.Mean, wantMean, 1e-10)
	uid154CheckStat(t, "large PopVar", s.PopulationVariance, wantPV, 1e-10)
	uid154CheckStat(t, "large SampleVar", s.SampleVariance, wantSV, 1e-10)
}

// TestAccumulatorVariadicEntryPoints checks the variadic constructors / Add
// and the package-level variadic Merge.
func TestUID154AccumulatorVariadicEntryPoints(t *testing.T) {
	a := stats.NewAccumulator(1, 2)
	a.Add(3, 4)
	if a.Count() != 4 {
		t.Fatalf("variadic Add Count = %d, want 4", a.Count())
	}
	if m, _ := a.Mean(); m != 2.5 {
		t.Errorf("seeded/variadic Mean = %v, want 2.5", m)
	}

	b := stats.NewMomentAccumulator([]float64{1, 2}...)
	c := stats.NewStreamingAccumulator([]float64{3, 4}...)
	merged := stats.Merge(b, c)
	if merged.Count() != 4 {
		t.Errorf("stats.Merge Count = %d, want 4", merged.Count())
	}
	s := merged.Summary()
	if s.Mean != 2.5 || s.PopulationVariance != 1.25 || s.SampleVariance != 5.0/3 {
		t.Errorf("stats.Merge summary = %+v", s)
	}

	// Merge accepts a whole shard slice spread with ... and many shards.
	shards := []*stats.Accumulator{uid154From([]float64{1}), uid154From([]float64{2}), uid154From([]float64{3})}
	triple := stats.Merge(shards...)
	if triple.Count() != 3 {
		t.Errorf("Merge(shards...) Count = %d, want 3", triple.Count())
	}

	// Observe is a single-point alias.
	o := stats.NewAccumulator()
	o.Observe(7)
	if o.Count() != 1 {
		t.Errorf("Observe Count = %d, want 1", o.Count())
	}
}

// TestUID154AccumulatorNaNPropagation checks that a NaN observation poisons
// every moment result (matching the package's NaN propagation), including
// after a merge with a valid shard.
func TestUID154AccumulatorNaNPropagation(t *testing.T) {
	bad := stats.NewAccumulator(1, math.NaN(), 3)
	if bad.Count() != 3 {
		t.Errorf("NaN accumulator Count = %d, want 3", bad.Count())
	}
	if m, err := bad.Mean(); err != nil || !math.IsNaN(m) {
		t.Errorf("NaN Mean = %v, %v; want NaN, nil", m, err)
	}
	if v, err := bad.PopulationVariance(); err != nil || !math.IsNaN(v) {
		t.Errorf("NaN PopulationVariance = %v, %v; want NaN, nil", v, err)
	}
	if v, err := bad.SampleVariance(); err != nil || !math.IsNaN(v) {
		t.Errorf("NaN SampleVariance = %v, %v; want NaN, nil", v, err)
	}

	merged := stats.MergeAccumulators(uid154From([]float64{1, 2}), bad)
	s := merged.Summary()
	if merged.Count() != 5 || !math.IsNaN(s.Mean) || !math.IsNaN(s.PopulationVariance) ||
		!math.IsNaN(s.SampleVariance) || !math.IsNaN(s.PopulationStdDev) || !math.IsNaN(s.SampleStdDev) {
		t.Errorf("merge with NaN shard summary = %+v; want count 5 and all-NaN moments", s)
	}

	// A lone NaN still reports the n-1 semantics first (ErrTooFew), matching
	// SampleVariance over a one-element slice.
	onlyNaN := stats.NewAccumulator(math.NaN())
	if _, err := onlyNaN.SampleVariance(); err != stats.ErrTooFew {
		t.Errorf("single NaN SampleVariance error = %v; want ErrTooFew", err)
	}
}

// BenchmarkUID154AccumulatorAdd measures per-point streaming cost.
func BenchmarkUID154AccumulatorAdd(b *testing.B) {
	a := stats.NewAccumulator()
	v := 1.23456789
	for i := 0; i < b.N; i++ {
		a.Add(v)
		v = -v*1.0000001 + 0.5
	}
	benchmarkSink, _ = a.PopulationVariance()
}

// ExampleUID154Accumulator demonstrates merging two shards and reading the
// moments from the snapshot.
func ExampleAccumulator_uid154() {
	shard1 := stats.NewAccumulator()
	shard1.Add(1)
	shard1.Add(2)

	shard2 := stats.NewAccumulator()
	shard2.Add(3)
	shard2.Add(4)

	shard1.Merge(shard2)
	s := shard1.Summary()
	fmt.Println(s.Count)
	fmt.Println(s.Mean)
	fmt.Println(s.PopulationVariance)
	fmt.Println(s.SampleVariance)
	// Output:
	// 4
	// 2.5
	// 1.25
	// 1.6666666666666667
}
