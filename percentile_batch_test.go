package stats_test

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"testing"
	"time"

	"github.com/montanaflynn/stats"
)

// pbSameFloat reports whether two results are exactly equal, treating two NaNs
// as equal (the package propagates NaN rather than returning an error).
func pbSameFloat(a, b float64) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	return a == b
}

func pbCloneFloat64Data(in stats.Float64Data) stats.Float64Data {
	out := make(stats.Float64Data, len(in))
	copy(out, in)
	return out
}

// pbFloatSlicesEqualNaN compares element-wise with NaN == NaN.
func pbFloatSlicesEqualNaN(a, b stats.Float64Data) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !pbSameFloat(a[i], b[i]) {
			return false
		}
	}
	return true
}

// percentileGrid is the set of request percentages used by the equivalence
// checks: ordinary points, the 1..100 dashboard grid neighbours, boundary
// values and percentages that trigger rank rounding/underflow.
var percentileGrid = []float64{
	math.SmallestNonzeroFloat64,
	0.001, 0.13, 1, 2, 5, 10, 25, 33.333, 50,
	66.667, 75, 90, 95, 99, 99.9, 99.999, 100,
}

// TestPercentiles_MatchesPercentile checks that every batch entry returns
// bit-identical results to the existing Percentile for every requested
// percent, across ordinary, duplicated, boundary and extreme-scale data.
func TestPercentiles_MatchesPercentile(t *testing.T) {
	extreme := math.Ldexp(1, 1023)
	datasets := []stats.Float64Data{
		{43, 54, 56, 61, 62, 66},
		{43},
		{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
		{20.737737800911837, 59.05787249563947, 16.547458636949685, 78.6771074284816},
		{193.71, 197.24, 216.39},
		// Duplicates and runs of equal values.
		{7, 7, 7, 1, 1, 2, 2, 3, 3, 3, 3},
		{42, 42},
		{math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64},
		// Signed zeros and negatives.
		{0, -0.0, 0.0, -1, -0.0, 1},
		// Extreme scales and infinities, mirroring TestPercentile_ExtremeValues.
		{-math.MaxFloat64, math.MaxFloat64},
		{-extreme, extreme},
		{-math.MaxFloat64, -extreme, math.MaxFloat64},
		{-extreme, math.Inf(1)},
		{-math.Inf(1), 5},
		{5, math.Inf(1)},
		{math.Inf(1), math.Inf(1)},
		{math.Inf(-1), math.Inf(-1)},
		{1, 2, math.Inf(1)},
		{math.MaxFloat64, math.MaxFloat64, -math.MaxFloat64},
	}

	// Deterministic pseudo-random datasets at several sizes and scales,
	// including duplicates produced by a small value alphabet.
	rng := rand.New(rand.NewSource(280))
	scales := []float64{1, 1000, 1e-6, 1e100, 1e-100, math.MaxFloat64 / 2, -math.MaxFloat64 / 2}
	for _, n := range []int{2, 3, 4, 5, 8, 17, 64, 300} {
		d := make(stats.Float64Data, n)
		for i := range d {
			scale := scales[rng.Intn(len(scales))]
			d[i] = scale * (rng.Float64()*2 - 1)
			if rng.Intn(4) == 0 {
				d[i] = d[rng.Intn(i+1)] // inject duplicates
			}
		}
		datasets = append(datasets, d)
	}
	for _, n := range []int{1000, 5000} {
		d := make(stats.Float64Data, n)
		for i := range d {
			d[i] = rng.Float64()*1e6 - 5e5
		}
		datasets = append(datasets, d)
	}

	for di, data := range datasets {
		// Oracle: the existing API, one call per percent on independent
		// copies (Percentile never mutates its input).
		want := make([]float64, len(percentileGrid))
		for pi, p := range percentileGrid {
			w, err := stats.Percentile(pbCloneFloat64Data(data), p)
			if err != nil {
				t.Fatalf("dataset %d, percent %v: Percentile error: %v", di, p, err)
			}
			want[pi] = w
		}

		// Flagship context batch on the dataset itself (it sorts in place).
		got, err := stats.Percentiles(context.Background(), data, percentileGrid)
		if err != nil {
			t.Fatalf("dataset %d: Percentiles error: %v", di, err)
		}
		if len(got) != len(want) {
			t.Fatalf("dataset %d: len(got)=%d want %d", di, len(got), len(want))
		}
		for pi, p := range percentileGrid {
			if !pbSameFloat(got[pi], want[pi]) {
				t.Errorf("dataset %d, percent %v: Percentiles = %v, Percentile = %v", di, p, got[pi], want[pi])
			}
		}

		// Method form on a fresh copy.
		methodGot, err := pbCloneFloat64Data(data).Percentiles(context.Background(), percentileGrid)
		if err != nil {
			t.Fatalf("dataset %d: Float64Data.Percentiles error: %v", di, err)
		}
		for pi := range want {
			if !pbSameFloat(methodGot[pi], want[pi]) {
				t.Errorf("dataset %d, percent %v: method Percentiles = %v want %v", di, percentileGrid[pi], methodGot[pi], want[pi])
			}
		}

		// Variadic PR-style entry.
		multiGot, err := stats.MultiPercentile(pbCloneFloat64Data(data), percentileGrid...)
		if err != nil {
			t.Fatalf("dataset %d: MultiPercentile error: %v", di, err)
		}
		for pi := range want {
			if !pbSameFloat(multiGot[pi], want[pi]) {
				t.Errorf("dataset %d, percent %v: MultiPercentile = %v want %v", di, percentileGrid[pi], multiGot[pi], want[pi])
			}
		}

		// Interleaved stream collected back into request order.
		var streamGot []float64
		var indexes []int
		err = stats.PercentilesStream(context.Background(), pbCloneFloat64Data(data), percentileGrid, func(r stats.PercentileResult) error {
			streamGot = append(streamGot, r.Value)
			indexes = append(indexes, r.Index)
			return nil
		})
		if err != nil {
			t.Fatalf("dataset %d: PercentilesStream error: %v", di, err)
		}
		if !reflect.DeepEqual(indexes, pbMakeIndexRange(len(percentileGrid))) {
			t.Errorf("dataset %d: stream indexes = %v, want sequential request indexes", di, indexes)
		}
		for pi := range want {
			if !pbSameFloat(streamGot[pi], want[pi]) {
				t.Errorf("dataset %d, percent %v: PercentilesStream = %v want %v", di, percentileGrid[pi], streamGot[pi], want[pi])
			}
		}
	}
}

func pbMakeIndexRange(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}

// TestPercentiles_FullDashboardGrid mirrors the monitoring dashboard: all
// integer percentages 1..100 in one batch on a duplicated, unsorted
// dataset, compared point by point (exactly) with the existing Percentile.
func TestPercentiles_FullDashboardGrid(t *testing.T) {
	rng := rand.New(rand.NewSource(2801))
	n := 2000
	data := make(stats.Float64Data, n)
	for i := range data {
		data[i] = rng.Float64()*100000 + float64(rng.Intn(50)) // duplicate-heavy
	}
	grid := make([]float64, 0, 104)
	for p := 1; p <= 100; p++ {
		grid = append(grid, float64(p))
	}
	// Repeat and shuffle a few points to exercise duplicate/out-of-order
	// handling inside the dashboard-shaped request set.
	grid = append(grid, 1, 50, 99, 100)
	rng.Shuffle(len(grid), func(i, j int) { grid[i], grid[j] = grid[j], grid[i] })

	got, err := stats.Percentiles(context.Background(), pbCloneFloat64Data(data), grid)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(grid) {
		t.Fatalf("len(got) = %d, want %d", len(got), len(grid))
	}
	for i, p := range grid {
		want, err := stats.Percentile(pbCloneFloat64Data(data), p)
		if err != nil {
			t.Fatalf("percent %v: %v", p, err)
		}
		if got[i] != want { // exact bit equality for the shared core
			t.Errorf("grid request %d percent %v: Percentiles = %v, Percentile = %v", i, p, got[i], want)
		}
	}
}

// TestPercentiles_DuplicateAndOutOfOrderRequests verifies alignment and
// identity when the same percentage is requested several times and the
// request order is shuffled.
func TestPercentiles_DuplicateAndOutOfOrderRequests(t *testing.T) {
	data := stats.Float64Data{43, 54, 56, 61, 62, 66}
	requests := []float64{90, 1, 50, 50, 100, 25, 90, 0.13}

	got, err := stats.Percentiles(context.Background(), pbCloneFloat64Data(data), requests)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(requests) {
		t.Fatalf("len(got) = %d, want %d", len(got), len(requests))
	}
	for i, p := range requests {
		want, err := stats.Percentile(pbCloneFloat64Data(data), p)
		if err != nil {
			t.Fatalf("percent %v: %v", p, err)
		}
		if !pbSameFloat(got[i], want) {
			t.Errorf("request %d (percent %v): got %v want %v", i, p, got[i], want)
		}
	}

	// Duplicate requests must yield identical values.
	if got[0] != got[6] { // both 90
		t.Errorf("duplicate 90 requests differ: %v vs %v", got[0], got[6])
	}
	if got[2] != got[3] { // both 50
		t.Errorf("duplicate 50 requests differ: %v vs %v", got[2], got[3])
	}

	// The stream echoes request metadata and emits in request order.
	var streamed []stats.PercentileResult
	err = stats.PercentilesStream(context.Background(), pbCloneFloat64Data(data), requests, func(r stats.PercentileResult) error {
		streamed = append(streamed, r)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(streamed) != len(requests) {
		t.Fatalf("stream delivered %d results, want %d", len(streamed), len(requests))
	}
	for i, r := range streamed {
		if r.Index != i || r.Percent != requests[i] || !pbSameFloat(r.Value, got[i]) {
			t.Errorf("stream result %d = %+v, want index %d percent %v value %v", i, r, i, requests[i], got[i])
		}
	}

	// Method form agrees with the package function. The method sorts its
	// receiver (data) in place; the oracle below uses the original values.
	methodGot, err := data.Percentiles(context.Background(), requests)
	if err != nil {
		t.Fatal(err)
	}
	originalData := stats.Float64Data{43, 54, 56, 61, 62, 66}
	for i, p := range requests {
		want, _ := stats.Percentile(originalData, p)
		if !pbSameFloat(methodGot[i], want) {
			t.Errorf("method request %d percent %v: got %v want %v", i, p, methodGot[i], want)
		}
	}
}

// TestPercentiles_EmptyAndInvalid covers the error matrix and guarantees no
// result is handed out before an error.
func TestPercentiles_EmptyAndInvalid(t *testing.T) {
	ctx := context.Background()
	validData := stats.Float64Data{1, 2, 3, 4, 5}
	badPercents := []float64{0, math.Copysign(0, -1), -1, -0.01, 101, 100.0001, math.NaN(), math.Inf(1), math.Inf(-1)}

	// Empty input takes precedence and is reported by every entry.
	for _, call := range []struct {
		name string
		fn   func() error
	}{
		{"Percentiles nil data", func() error {
			got, err := stats.Percentiles(ctx, nil, []float64{50})
			if got != nil {
				t.Errorf("Percentiles on empty data returned non-nil results: %v", got)
			}
			return err
		}},
		{"Percentiles empty data no requests", func() error {
			got, err := stats.Percentiles(ctx, stats.Float64Data{}, nil)
			if got != nil {
				t.Errorf("Percentiles on empty data returned non-nil results: %v", got)
			}
			return err
		}},
		{"MultiPercentile empty", func() error {
			got, err := stats.MultiPercentile(stats.Float64Data{}, 50)
			if got != nil {
				t.Errorf("MultiPercentile on empty data returned non-nil results: %v", got)
			}
			return err
		}},
		{"Stream empty", func() error {
			calls := 0
			err := stats.PercentilesStream(ctx, stats.Float64Data{}, []float64{50}, func(stats.PercentileResult) error {
				calls++
				return nil
			})
			if calls != 0 {
				t.Errorf("stream emitted %d results for empty input", calls)
			}
			return err
		}},
	} {
		t.Run(call.name, func(t *testing.T) {
			if err := call.fn(); err != stats.EmptyInputErr {
				t.Fatalf("expected EmptyInputErr, got %v", err)
			}
		})
	}

	// Every invalid percentage, in any position and mixed with valid ones,
	// must produce BoundsErr with no results and no callback emission.
	for _, bad := range badPercents {
		requestSets := [][]float64{
			{bad},
			{50, bad},
			{bad, 50},
			{1, 25, bad, 75, 100},
			{50, 50, bad, bad},
		}
		for _, ps := range requestSets {
			label := pbFormatPercents(ps)
			got, err := stats.Percentiles(ctx, pbCloneFloat64Data(validData), ps)
			if err != stats.BoundsErr {
				t.Errorf("Percentiles(%s): err = %v, want BoundsErr", label, err)
			}
			if got != nil {
				t.Errorf("Percentiles(%s): got %v, want nil results on error", label, got)
			}

			calls := 0
			err = stats.PercentilesStream(ctx, pbCloneFloat64Data(validData), ps, func(r stats.PercentileResult) error {
				calls++
				return nil
			})
			if err != stats.BoundsErr {
				t.Errorf("PercentilesStream(%s): err = %v, want BoundsErr", label, err)
			}
			if calls != 0 {
				t.Errorf("PercentilesStream(%s) emitted %d results before validation error", label, calls)
			}

			multiArgs := append([]float64{50}, ps...)
			multiGot, err := stats.MultiPercentile(pbCloneFloat64Data(validData), multiArgs...)
			if err != stats.BoundsErr {
				t.Errorf("MultiPercentile(%s): err = %v, want BoundsErr", label, err)
			}
			if multiGot != nil {
				t.Errorf("MultiPercentile(%s): got %v, want nil on error", label, multiGot)
			}
		}
	}

	// A nil callback is a programming error and must not panic.
	if err := stats.PercentilesStream(ctx, validData, []float64{50}, nil); err == nil {
		t.Error("PercentilesStream with nil emit callback: expected error")
	}
}

func pbFormatPercents(ps []float64) string {
	out := ""
	for i, p := range ps {
		if i > 0 {
			out += ","
		}
		out += pbFormatFloat(p)
	}
	return "[" + out + "]"
}

func pbFormatFloat(f float64) string {
	switch {
	case math.IsNaN(f):
		return "NaN"
	case math.IsInf(f, 1):
		return "+Inf"
	case math.IsInf(f, -1):
		return "-Inf"
	default:
		return strconv.FormatFloat(f, 'g', -1, 64)
	}
}

// TestPercentiles_NaN verifies the package's NaN propagation convention
// (NaN results, nil error, matching Percentile) and that the NaN fast path
// does not sort or otherwise mutate the input.
func TestPercentiles_NaN(t *testing.T) {
	nan := math.NaN()
	cases := []stats.Float64Data{
		{nan, 1, 3, 4},
		{1, nan, 3, 4},
		{1, 3, 4, nan},
		{nan},
		{1, 2, nan, nan, 5},
	}
	requests := []float64{1, 50, 99, 100}

	for ci, d := range cases {
		original := pbCloneFloat64Data(d)

		got, err := stats.Percentiles(context.Background(), d, requests)
		if err != nil {
			t.Fatalf("case %d: Percentiles NaN input returned error %v", ci, err)
		}
		if len(got) != len(requests) || !allNaN(got) {
			t.Errorf("case %d: Percentiles = %v, want all NaN", ci, got)
		}
		if !pbFloatSlicesEqualNaN(d, original) {
			t.Errorf("case %d: NaN path mutated input: %v vs original %v", ci, d, original)
		}

		for i, p := range requests {
			want, err := stats.Percentile(pbCloneFloat64Data(original), p)
			if err != nil || !math.IsNaN(want) {
				t.Errorf("case %d, percent %v: Percentile = %v, %v; want NaN, nil", ci, p, want, err)
			}
			if !math.IsNaN(got[i]) {
				t.Errorf("case %d, percent %v: batch = %v", ci, p, got[i])
			}
		}

		var streamed []float64
		err = stats.PercentilesStream(context.Background(), pbCloneFloat64Data(original), requests, func(r stats.PercentileResult) error {
			streamed = append(streamed, r.Value)
			return nil
		})
		if err != nil || !allNaN(streamed) {
			t.Errorf("case %d: stream = %v, err %v; want all NaN, nil", ci, streamed, err)
		}

		multi, err := stats.MultiPercentile(pbCloneFloat64Data(original), requests...)
		if err != nil || !allNaN(multi) {
			t.Errorf("case %d: MultiPercentile = %v, err %v; want all NaN, nil", ci, multi, err)
		}
	}
}

// TestPercentiles_Cancellation exercises canceled and expired contexts and
// cooperative stopping from the stream callback.
func TestPercentiles_Cancellation(t *testing.T) {
	data := makeFloatSlice(1000)
	requests := []float64{1, 10, 25, 50, 75, 90, 99, 100}

	// Already-canceled context: nothing is computed or emitted.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	got, err := stats.Percentiles(ctx, pbCloneFloat64Data(data), requests)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Percentiles with canceled ctx: err = %v, want context.Canceled", err)
	}
	if got != nil {
		t.Errorf("Percentiles with canceled ctx: got %v, want nil", got)
	}
	calls := 0
	err = stats.PercentilesStream(ctx, pbCloneFloat64Data(data), requests, func(stats.PercentileResult) error {
		calls++
		return nil
	})
	if !errors.Is(err, context.Canceled) || calls != 0 {
		t.Errorf("stream with canceled ctx: err=%v calls=%d, want Canceled and 0 emits", err, calls)
	}

	// Already-expired deadline.
	expired, cancelTimeout := context.WithTimeout(context.Background(), -time.Second)
	defer cancelTimeout()
	if _, err := stats.Percentiles(expired, pbCloneFloat64Data(data), requests); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Percentiles with expired ctx: err = %v, want DeadlineExceeded", err)
	}

	// Canceling from inside the callback stops the stream at the next check.
	ctx2, cancel2 := context.WithCancel(context.Background())
	emitted := 0
	err = stats.PercentilesStream(ctx2, pbCloneFloat64Data(data), requests, func(r stats.PercentileResult) error {
		emitted++
		if emitted == 2 {
			cancel2()
		}
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Errorf("cancel-from-callback: err = %v, want context.Canceled", err)
	}
	if emitted != 2 {
		t.Errorf("cancel-from-callback: emitted %d results, want 2", emitted)
	}

	// A callback error aborts with that exact error and no further emits.
	sentinel := errors.New("consumer stopped")
	emitted = 0
	err = stats.PercentilesStream(context.Background(), pbCloneFloat64Data(data), requests, func(r stats.PercentileResult) error {
		emitted++
		if emitted == 1 {
			return sentinel
		}
		return nil
	})
	if !errors.Is(err, sentinel) {
		t.Errorf("callback error: err = %v, want sentinel", err)
	}
	if emitted != 1 {
		t.Errorf("callback error: emitted %d results, want 1", emitted)
	}

	// A nil context is treated as background and works. makeFloatSlice(1000)
	// is 0,100,...,99900, so p50 interpolates between 49900 and 50000.
	if got, err := stats.Percentiles(nil, pbCloneFloat64Data(data), []float64{50}); err != nil || len(got) != 1 || got[0] != 49950 {
		t.Errorf("nil ctx: got %v err %v", got, err)
	}
}

// TestPercentiles_InPlaceSortContract pins the memory-friendly contract:
// the batch entry sorts the caller's slice once in place.
func TestPercentiles_InPlaceSortContract(t *testing.T) {
	data := stats.Float64Data{9, 1, 7, 3, 5}
	got, err := stats.Percentiles(context.Background(), data, []float64{50})
	if err != nil {
		t.Fatal(err)
	}
	if !sort.Float64sAreSorted(data) {
		t.Errorf("Percentiles did not sort the input in place: %v", data)
	}
	if got[0] != 5 { // sorted {1,3,5,7,9}, rank 2
		t.Errorf("p50 = %v, want 5", got[0])
	}

	// Sorting an already-sorted slice is harmless and stable results.
	sorted := stats.Float64Data{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	got, err = stats.MultiPercentile(sorted, 50, 100)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 5.5 || got[1] != 10 {
		t.Errorf("MultiPercentile on sorted data = %v, want [5.5 10]", got)
	}
	if !sort.Float64sAreSorted(sorted) {
		t.Error("MultiPercentile left sorted data unsorted")
	}
}

// TestPercentiles_EmptyRequestList checks that no requested percentages is a
// successful empty batch rather than an error.
func TestPercentiles_EmptyRequestList(t *testing.T) {
	data := stats.Float64Data{1, 2, 3}
	got, err := stats.Percentiles(context.Background(), data, nil)
	if err != nil {
		t.Fatalf("empty percent list: unexpected error %v", err)
	}
	if len(got) != 0 {
		t.Errorf("empty percent list: got %v, want empty", got)
	}
	calls := 0
	if err := stats.PercentilesStream(context.Background(), data, []float64{}, func(stats.PercentileResult) error {
		calls++
		return nil
	}); err != nil || calls != 0 {
		t.Errorf("empty stream: err=%v calls=%d", err, calls)
	}
}

// TestPercentileBatchAliasAndEach checks the name alias and the positional
// callback entry produce the same aligned results.
func TestPercentileBatchAliasAndEach(t *testing.T) {
	data := stats.Float64Data{43, 54, 56, 61, 62, 66}
	requests := []float64{90, 1, 50, 100}

	aliasGot, err := stats.PercentileBatch(context.Background(), pbCloneFloat64Data(data), requests)
	if err != nil {
		t.Fatal(err)
	}
	batchGot, err := stats.Percentiles(context.Background(), pbCloneFloat64Data(data), requests)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(aliasGot, batchGot) {
		t.Errorf("PercentileBatch %v != Percentiles %v", aliasGot, batchGot)
	}

	var eachIndexes []int
	var eachValues []float64
	err = stats.PercentilesEach(context.Background(), pbCloneFloat64Data(data), requests, func(i int, p, v float64) {
		eachIndexes = append(eachIndexes, i)
		if p != requests[i] || v != batchGot[i] {
			t.Errorf("Each callback (%d, %v, %v) mismatches request/result", i, p, v)
		}
		eachValues = append(eachValues, v)
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(eachIndexes, []int{0, 1, 2, 3}) || !reflect.DeepEqual(eachValues, batchGot) {
		t.Errorf("PercentilesEach indexes=%v values=%v", eachIndexes, eachValues)
	}

	if err := stats.PercentilesEach(context.Background(), data, requests, nil); err == nil {
		t.Error("PercentilesEach with nil callback: expected error")
	}
}

// BenchmarkPercentiles_500K_100Points reproduces the dashboard workload from
// the task statement at 500k values and 100 percentiles. Each iteration
// restores an unsorted copy so the single sort is measured honestly.
func BenchmarkPercentiles_500K_100Points(b *testing.B) {
	n := 500000
	original := make(stats.Float64Data, n)
	for i := range original {
		original[i] = float64(i%1000) + float64(i)/1e6
	}
	work := make(stats.Float64Data, n)
	percents := make([]float64, 100)
	for i := range percents {
		percents[i] = float64(i + 1)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copy(work, original)
		got, err := stats.Percentiles(context.Background(), work, percents)
		if err != nil {
			b.Fatal(err)
		}
		runtime.KeepAlive(got)
	}
}

// BenchmarkPercentiles_10M_100Points is the acceptance-scale workload:
// 10,000,000 values and the 1..100 percentiles, one in-place sort per run.
func BenchmarkPercentiles_10M_100Points(b *testing.B) {
	n := 10_000_000
	rng := rand.New(rand.NewSource(280))
	original := make(stats.Float64Data, n)
	for i := range original {
		original[i] = rng.Float64() * 1_000_000
	}
	work := make(stats.Float64Data, n)
	percents := make([]float64, 100)
	for i := range percents {
		percents[i] = float64(i + 1)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copy(work, original)
		got, err := stats.Percentiles(context.Background(), work, percents)
		if err != nil {
			b.Fatal(err)
		}
		runtime.KeepAlive(got)
	}
}
