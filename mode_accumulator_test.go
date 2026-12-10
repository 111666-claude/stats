package stats_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"sync"
	"testing"

	"github.com/montanaflynn/stats"
)

// modeEqual compares two Mode results the way the package's own edge
// conventions treat floats: +0 and -0 are the same value (Go ==) and all
// NaNs are equivalent for the purposes of the Mode contract. It is used
// for differential checks against stats.Mode, whose reflect.DeepEqual
// comparison cannot match NaN slices.
func modeEqual(want, got []float64) bool {
	if len(want) != len(got) {
		return false
	}
	for i := range want {
		w, g := want[i], got[i]
		if math.Float64bits(w) == math.Float64bits(g) {
			continue
		}
		if w == g { // +0 == -0
			continue
		}
		if math.IsNaN(w) && math.IsNaN(g) {
			continue
		}
		return false
	}
	return true
}

// modeBitsEqual requires bit-for-bit identical results, used for inputs
// that contain neither signed zeros nor NaNs.
func modeBitsEqual(want, got []float64) bool {
	if len(want) != len(got) {
		return false
	}
	for i := range want {
		if math.Float64bits(want[i]) != math.Float64bits(got[i]) {
			return false
		}
	}
	return true
}

// feedChunks feeds data through a in the given chunk sizes.
func feedChunks(a *stats.ModeAccumulator, data []float64, sizes ...int) {
	pos := 0
	si := 0
	for pos < len(data) {
		size := 1
		if len(sizes) > 0 {
			size = sizes[si%len(sizes)]
			si++
		}
		if size <= 0 {
			size = 1
		}
		end := pos + size
		if end > len(data) {
			end = len(data)
		}
		a.AddChunk(data[pos:end])
		pos = end
	}
}

// TestModeAccumulatorMatchesModeTable replays every case in TestMode
// through the streaming entry in a single chunk and checks the exact same
// expectations.
func TestModeAccumulatorMatchesModeTable(t *testing.T) {
	cases := []struct {
		in  []float64
		out []float64
	}{
		{[]float64{2, 2, 2, 2}, []float64{2}},
		{[]float64{5, 3, 4, 2, 1}, []float64{}},
		{[]float64{5, 5, 3, 3, 4, 4, 2, 2, 1, 1}, []float64{}},
		{[]float64{5, 5, 3, 4, 2, 1}, []float64{5}},
		{[]float64{5, 5, 3, 3, 4, 2, 1}, []float64{3, 5}},
		{[]float64{1}, []float64{1}},
		{[]float64{-50, -46.325, -46.325, -.87, 1, 2.1122, 3.20, 5, 15, 15, 15.0001}, []float64{-46.325, 15}},
		{[]float64{1, 2, 3, 4, 4, 4, 4, 4, 5, 3, 6, 7, 5, 0, 8, 8, 7, 6, 9, 9}, []float64{4}},
		{[]float64{76, 76, 110, 76, 76, 76, 76, 119, 76, 76, 76, 76, 31, 31, 31, 31, 83, 83, 83, 78, 78, 78, 78, 78, 78, 78, 78}, []float64{76}},
	}
	for _, c := range cases {
		a := stats.NewModeAccumulator(c.in...)
		got, err := a.Mode()
		if err != nil {
			t.Errorf("NewModeAccumulator(%v).Mode() error = %v", c.in, err)
			continue
		}
		if !reflect.DeepEqual(c.out, got) {
			t.Errorf("streaming Mode(%v) = %#v; want %#v", c.in, got, c.out)
		}
		if a.Count() != len(c.in) {
			t.Errorf("Count() = %d; want %d", a.Count(), len(c.in))
		}
	}

	// The empty-input error convention is checked in
	// TestModeAccumulatorEmptyError via errors.Is.
}

// TestModeAccumulatorEmptyError checks the sentinel error identity.
func TestModeAccumulatorEmptyError(t *testing.T) {
	a := stats.NewModeAccumulator()
	if _, err := a.Mode(); !errors.Is(err, stats.ErrEmptyInput) {
		t.Fatalf("empty Mode error = %v; want errors.Is ErrEmptyInput", err)
	}
	if snap := a.Snapshot(); snap != nil {
		t.Fatalf("empty Snapshot() = %#v; want nil", snap)
	}
	var zero stats.ModeAccumulator // zero value must be usable
	zero.Add(1)
	if got, err := zero.Mode(); err != nil || !reflect.DeepEqual(got, []float64{1}) {
		t.Fatalf("zero-value accumulator after Add(1) = %v, %v; want [1], nil", got, err)
	}
}

// TestModeAccumulatorEdgeConventions pins the four edge conventions called
// out in the acceptance: multi-mode order, +0/-0 grouping, all-distinct
// emptiness and NaN handling, with bit-level checks for the zero sign the
// legacy Mode produces on the same ordered input.
func TestModeAccumulatorEdgeConventions(t *testing.T) {
	nan := math.NaN()

	edge := []struct {
		name string
		in   []float64
		want []float64 // compared with modeEqual (NaN/zero tolerant)
		bits []uint64  // optional strict bit expectation for the result
	}{
		{"multimode sorted", []float64{5, 5, 3, 3, 4, 2, 1}, []float64{3, 5}, nil},
		{"all distinct empty", []float64{5, 3, 4, 2, 1}, []float64{}, nil},
		{"equal frequencies empty", []float64{5, 5, 3, 3, 4, 4, 2, 2, 1, 1}, []float64{}, nil},
		{"zeros grouped negzero first", []float64{math.Copysign(0, -1), 0, 1}, []float64{0}, []uint64{0x0000000000000000}},
		{"zeros last negative", []float64{0, 0, math.Copysign(0, -1)}, []float64{-0}, []uint64{0x8000000000000000}},
		{"mixed zeros and ones tie empty", []float64{0, math.Copysign(0, -1), 1, 1}, []float64{}, nil},
		{"constant negative zero run", []float64{math.Copysign(0, -1), math.Copysign(0, -1), 0, 0}, []float64{0}, []uint64{0x0000000000000000}},
		{"nan with repeated one", []float64{nan, 1, 1}, []float64{1}, nil},
		{"two nans and pair", []float64{nan, nan, 1, 1}, []float64{1}, nil},
		{"nan pads equal groups", []float64{nan, nan, 1, 1, 2, 2}, []float64{1, 2}, nil},
		{"only nans empty", []float64{nan, nan, nan}, []float64{}, nil},
		{"single nan", []float64{nan}, []float64{nan}, nil},
		{"infinities", []float64{math.Inf(1), math.Inf(1), 1}, []float64{math.Inf(1)}, nil},
		{"negative inf tie with ones empty", []float64{math.Inf(-1), math.Inf(-1), 1, 1}, []float64{}, nil},
		{"extreme constant", []float64{math.MaxFloat64, math.MaxFloat64}, []float64{math.MaxFloat64}, nil},
	}
	for _, c := range edge {
		t.Run(c.name, func(t *testing.T) {
			// Feed one value per Add to exercise the Push path too.
			a := stats.NewModeAccumulator()
			for _, v := range c.in {
				a.Push(v)
			}
			got, err := a.Mode()
			if err != nil {
				t.Fatalf("Mode() error = %v", err)
			}
			if !modeEqual(c.want, got) {
				t.Fatalf("Mode() = %v (bits %s); want %v", got, bitDump(got), c.want)
			}
			if c.bits != nil {
				if len(got) != len(c.bits) {
					t.Fatalf("result length %d; want %d", len(got), len(c.bits))
				}
				for i, b := range c.bits {
					if math.Float64bits(got[i]) != b {
						t.Errorf("result[%d] bits = %016x; want %016x (value %v)", i, math.Float64bits(got[i]), b, got[i])
					}
				}
			}
			// Must agree with the legacy whole-table reference.
			ref, refErr := stats.Mode(c.in)
			if refErr != nil {
				t.Fatalf("stats.Mode reference error = %v", refErr)
			}
			if !modeEqual(ref, got) {
				t.Errorf("streaming result %v disagrees with stats.Mode %v", got, ref)
			}
		})
	}
}

func bitDump(xs []float64) string {
	s := "["
	for i, x := range xs {
		if i > 0 {
			s += " "
		}
		s += fmt.Sprintf("%016x", math.Float64bits(x))
	}
	return s + "]"
}

// TestModeAccumulatorArbitraryChunksDifferential is the core acceptance
// check: random data from an edge-rich alphabet is split at random cut
// points and the streaming result must equal stats.Mode on the full table.
func TestModeAccumulatorArbitraryChunksDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(260260))
	nan := math.NaN()
	pool := []float64{
		0, math.Copysign(0, -1), 1, -1, 2, 3, 5, 8, 13, 21,
		1e-12, 1e12, math.MaxFloat64, -math.MaxFloat64,
		math.SmallestNonzeroFloat64, math.Inf(1), math.Inf(-1), nan,
	}
	for iter := 0; iter < 20000; iter++ {
		n := rng.Intn(48) + 1
		data := make([]float64, n)
		for i := range data {
			switch rng.Intn(3) {
			case 0:
				data[i] = pool[rng.Intn(len(pool))]
			case 1:
				data[i] = float64(rng.Intn(6)) // small alphabet, frequent ties
			default:
				data[i] = rng.Float64() * 100
			}
		}

		// Random chunk sizes, sometimes a single chunk and sometimes
		// one value per chunk.
		a := stats.NewModeAccumulator()
		pos := 0
		for pos < n {
			size := rng.Intn(5) + 1
			if rng.Intn(4) == 0 {
				size = 1
			}
			end := pos + size
			if end > n {
				end = n
			}
			switch rng.Intn(3) {
			case 0:
				a.AddChunk(data[pos:end])
			case 1:
				a.Add(data[pos:end]...)
			default:
				for _, v := range data[pos:end] {
					a.Push(v)
				}
			}
			pos = end
		}

		got, err := a.Mode()
		if err != nil {
			t.Fatalf("iter %d: streaming Mode error: %v; data=%v", iter, err, data)
		}
		want, err := stats.Mode(data)
		if err != nil {
			t.Fatalf("iter %d: reference Mode error: %v", iter, err)
		}
		if !modeEqual(want, got) {
			t.Fatalf("iter %d chunked mismatch:\ndata=%v\nref =%v bits=%s\nstream=%v bits=%s",
				iter, data, want, bitDump(want), got, bitDump(got))
		}

		// Snapshot must agree and must be an independent copy.
		snap := a.Snapshot()
		if !modeEqual(want, snap) {
			t.Fatalf("iter %d: Snapshot %v != Mode reference %v", iter, snap, want)
		}
		if len(snap) > 0 {
			snap[0] = -123456789
			if again := a.Snapshot(); len(again) > 0 && again[0] == -123456789 {
				t.Fatalf("iter %d: Snapshot aliases internal state", iter)
			}
		}
	}
}

// TestModeAccumulatorAllPartitions exhaustively enumerates every cut
// pattern of a fixed sequence (2^(n-1) chunkings) and checks each one
// against the whole-table reference.
func TestModeAccumulatorAllPartitions(t *testing.T) {
	sequences := [][]float64{
		{1, 1, 2, 2, 3},
		{math.Copysign(0, -1), 0, 0, 1, 1, 1},
		{math.NaN(), 1, 1, math.NaN(), 2, 2},
		{7, 3, 7, 3, 7, 3, 9},
	}
	for _, data := range sequences {
		want, err := stats.Mode(data)
		if err != nil {
			t.Fatal(err)
		}
		n := len(data)
		partitions := 1 << (n - 1)
		for mask := 0; mask < partitions; mask++ {
			a := stats.NewModeAccumulator()
			start := 0
			for i := 0; i < n-1; i++ {
				if mask&(1<<uint(i)) != 0 {
					a.AddChunk(data[start : i+1])
					start = i + 1
				}
			}
			a.AddChunk(data[start:])
			got, err := a.Mode()
			if err != nil {
				t.Fatalf("mask %b: %v", mask, err)
			}
			if !modeEqual(want, got) {
				t.Fatalf("data=%v mask=%b: got %v bits=%s; want %v bits=%s",
					data, mask, got, bitDump(got), want, bitDump(want))
			}
		}
	}
}

// TestModeAccumulatorOrderStable checks that repeated calls and reshuffled
// feeds return the same ascending order for non-zero data.
func TestModeAccumulatorOrderStable(t *testing.T) {
	data := []float64{9, 9, 1, 1, 5, 5, 2, 2, 7, 7, 3} // pairs for 1,2,5,7,9 and singleton 3
	a := stats.NewModeAccumulator(data...)
	first, err := a.Mode()
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 2, 5, 7, 9}
	if !modeBitsEqual(want, first) {
		t.Fatalf("first Mode = %v; want %v", first, want)
	}
	for i := 0; i < 50; i++ {
		got := a.Snapshot()
		if !modeBitsEqual(want, got) {
			t.Fatalf("repeat %d: Snapshot = %v; want %v", i, got, want)
		}
	}

	// Feeding the same multiset in a shuffled order (in chunks) must give
	// the same sorted result.
	rng := rand.New(rand.NewSource(7))
	shuffled := append([]float64(nil), data...)
	rng.Shuffle(len(shuffled), func(i, j int) { shuffled[i], shuffled[j] = shuffled[j], shuffled[i] })
	b := stats.NewModeAccumulator()
	feedChunks(b, shuffled, 3, 1, 7)
	got, err := b.Mode()
	if err != nil {
		t.Fatal(err)
	}
	if !modeBitsEqual(want, got) {
		t.Fatalf("shuffled feed = %v; want %v", got, want)
	}
}

// TestModeAccumulatorReset verifies repeated reset returns the accumulator
// to an empty state and that it can be reused with new data, including
// resetting between cycles many times.
func TestModeAccumulatorReset(t *testing.T) {
	first := []float64{1, 1, 2, 2, 2} // mode [2]
	second := []float64{9, 9, 9, 1}   // mode [9]
	for cycle := 0; cycle < 10; cycle++ {
		a := stats.NewModeAccumulator(first...)
		if got, _ := a.Mode(); !modeBitsEqual([]float64{2}, got) {
			t.Fatalf("cycle %d: initial = %v; want [2]", cycle, got)
		}
		a.Reset()
		if a.Count() != 0 {
			t.Fatalf("cycle %d: Count after Reset = %d; want 0", cycle, a.Count())
		}
		if _, err := a.Mode(); !errors.Is(err, stats.ErrEmptyInput) {
			t.Fatalf("cycle %d: Mode after Reset error = %v; want ErrEmptyInput", cycle, err)
		}
		if snap := a.Snapshot(); snap != nil {
			t.Fatalf("cycle %d: Snapshot after Reset = %v; want nil", cycle, snap)
		}
		a.AddChunk(second)
		got, err := a.Mode()
		if err != nil {
			t.Fatalf("cycle %d: reused Mode error = %v", cycle, err)
		}
		if !modeBitsEqual([]float64{9}, got) {
			t.Fatalf("cycle %d: reused Mode = %v; want [9]", cycle, got)
		}
		a.Reset()
	}

	// Reset on a never-used zero value is fine.
	var z stats.ModeAccumulator
	z.Reset()
	if z.Count() != 0 {
		t.Fatal("zero-value Reset did not leave count 0")
	}
}

// TestModeAccumulatorConcurrentSnapshots runs many goroutines taking
// read-only snapshots and Mode results against a fixed accumulator. The
// test is meant to be run under -race as well.
func TestModeAccumulatorConcurrentSnapshots(t *testing.T) {
	data := []float64{76, 76, 110, 76, 76, 76, 76, 119, 76, 76, 76, 76, 31, 31, 31, 31, 83, 83, 83, 78, 78, 78, 78, 78, 78, 78, 78}
	want, err := stats.Mode(data)
	if err != nil {
		t.Fatal(err)
	}
	a := stats.NewModeAccumulator(data...)

	const goroutines = 16
	const iterations = 200
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				got, err := a.Mode()
				if err != nil {
					t.Errorf("goroutine %d iter %d: Mode error %v", id, i, err)
					return
				}
				if !modeBitsEqual(want, got) {
					t.Errorf("goroutine %d iter %d: Mode = %v; want %v", id, i, got, want)
					return
				}
				snap := a.Snapshot()
				if !modeBitsEqual(want, snap) {
					t.Errorf("goroutine %d iter %d: Snapshot = %v; want %v", id, i, snap, want)
					return
				}
				// Mutating a returned slice must not corrupt later reads.
				if len(got) > 0 {
					got[0] = math.NaN()
				}
				if i%10 == 0 && a.Count() != len(data) {
					t.Errorf("Count = %d; want %d", a.Count(), len(data))
					return
				}
			}
		}(g)
	}
	wg.Wait()

	// Alias accessors must work under the same read-only pattern.
	if got, err := a.Result(); err != nil || !modeBitsEqual(want, got) {
		t.Fatalf("Result() = %v, %v; want %v", got, err, want)
	}
	if got := a.Modes(); !modeBitsEqual(want, got) {
		t.Fatalf("Modes() = %v; want %v", got, want)
	}
}

// TestModeAccumulatorConcurrentWriters exercises concurrent Add with
// concurrent readers and Reset under the race detector. Intermediate
// states are not asserted (Reset makes them arbitrary); the final state
// after a clean re-feed must be correct.
func TestModeAccumulatorConcurrentWriters(t *testing.T) {
	a := stats.NewModeAccumulator()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var readers sync.WaitGroup
	for r := 0; r < 4; r++ {
		readers.Add(1)
		go func() {
			defer readers.Done()
			for {
				select {
				case <-ctx.Done():
					return
				default:
					_ = a.Snapshot()
					_, _ = a.Mode()
				}
			}
		}()
	}

	var writers sync.WaitGroup
	const workers = 8
	const perWorker = 20000
	for w := 0; w < workers; w++ {
		writers.Add(1)
		go func(w int) {
			defer writers.Done()
			rng := rand.New(rand.NewSource(int64(w + 1)))
			for i := 0; i < perWorker; i++ {
				a.Push(float64(rng.Intn(64)))
			}
		}(w)
	}
	// A resetter toggles the accumulator while writers run.
	writers.Add(1)
	go func() {
		defer writers.Done()
		for i := 0; i < 50; i++ {
			a.Reset()
			a.Add(1, 2, 2, 3, 3, 3)
		}
	}()

	writers.Wait()
	cancel()
	readers.Wait()

	a.Reset()
	a.AddChunk([]float64{1, 1, 2, 2, 3, 3, 3})
	got, err := a.Mode()
	if err != nil {
		t.Fatal(err)
	}
	if !modeBitsEqual([]float64{3}, got) {
		t.Fatalf("post-concurrency Mode = %v; want [3]", got)
	}
}

// TestModeAccumulatorHugeDistinctSet checks exact handling of a large
// cardinality set: every value distinct is an empty mode set, adding a few
// repeats produces the stable tie order, and Reset releases reuse works.
func TestModeAccumulatorHugeDistinctSet(t *testing.T) {
	const u = 200000
	data := make([]float64, u)
	for i := range data {
		data[i] = float64(i)
	}
	a := stats.NewModeAccumulator()
	feedChunks(a, data, 777, 10000, 1)
	if a.Count() != u {
		t.Fatalf("Count = %d; want %d", a.Count(), u)
	}
	got, err := a.Mode()
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || len(got) != 0 {
		t.Fatalf("all-distinct huge set Mode = %#v; want non-nil empty", got)
	}

	// Raise 7 and 42 to frequency 5 (they already occurred once).
	a.Add(7, 7, 7, 7)
	a.AddChunk([]float64{42, 42, 42, 42})
	got, err = a.Mode()
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{7, 42}; !modeBitsEqual(want, got) {
		t.Fatalf("huge set with tie modes = %v; want %v", got, want)
	}
	if snap := a.Snapshot(); !modeBitsEqual([]float64{7, 42}, snap) {
		t.Fatalf("huge set Snapshot = %v; want [7 42]", snap)
	}

	a.Reset()
	if a.Count() != 0 {
		t.Fatal("Reset did not clear the huge set")
	}
	a.Add(100, 100, 200)
	got, err = a.Mode()
	if err != nil {
		t.Fatal(err)
	}
	if !modeBitsEqual([]float64{100}, got) {
		t.Fatalf("reuse after huge Reset = %v; want [100]", got)
	}
}

// TestModeAccumulatorAliases exercises the alternative entry names and
// ingestion/result aliases so any caller vocabulary works.
func TestModeAccumulatorAliases(t *testing.T) {
	a := stats.NewModeStream()
	a.Append(1, 1)
	a.AddChunk(stats.Float64Data{2, 2})
	a.AddData(stats.Float64Data{3, 3})
	a.Push(1) // 1 now count 3
	got, err := a.Result()
	if err != nil {
		t.Fatal(err)
	}
	if !modeBitsEqual([]float64{1}, got) {
		t.Fatalf("ModeStream aliases result = %v; want [1] (counts 1x3,2x2,3x2)", got)
	}

	b := stats.NewStreamingMode(5, 5, 3, 3, 4) // 4 is a singleton, so 3 and 5 tie as modes
	if got := b.Modes(); !modeBitsEqual([]float64{3, 5}, got) {
		t.Fatalf("StreamingMode.Modes = %v; want [3 5]", got)
	}
}

// BenchmarkModeAccumulator20M64 is the acceptance workload: 20,000,000
// observations drawn from 64 values, fed in 100,000-value chunks. The
// counting work is O(n) with a tiny resident map; -benchmem reports the
// small allocation footprint. Run with:
//
//	go test -run=^$ -bench=BenchmarkModeAccumulator20M64 -benchmem .
func BenchmarkModeAccumulator20M64(b *testing.B) {
	const n = 20_000_000
	const alphabet = 64
	data := make([]float64, n)
	for i := range data {
		data[i] = float64(i % alphabet)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		a := stats.NewModeAccumulator()
		const chunk = 100_000
		for lo := 0; lo < n; lo += chunk {
			hi := lo + chunk
			if hi > n {
				hi = n
			}
			a.AddChunk(data[lo:hi])
		}
		modes, err := a.Mode()
		if err != nil {
			b.Fatal(err)
		}
		// 20M is exactly 64 * 312,500, so every value ties and the
		// Mode convention returns an empty non-nil slice.
		if len(modes) != 0 {
			b.Fatalf("expected equal-frequency empty result, got %v", modes)
		}
	}
}

// BenchmarkModeAccumulator20M64Skewed uses a skewed 64-value alphabet so
// the result path selects and returns a real mode, matching log traffic
// with one hot value.
func BenchmarkModeAccumulator20M64Skewed(b *testing.B) {
	const n = 20_000_000
	data := make([]float64, n)
	rng := rand.New(rand.NewSource(260))
	for i := range data {
		if rng.Intn(2) == 0 {
			data[i] = 0 // value 0 receives about half of all observations
		} else {
			data[i] = float64(rng.Intn(63) + 1)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		a := stats.NewModeAccumulator()
		a.Add(data...)
		modes, err := a.Mode()
		if err != nil {
			b.Fatal(err)
		}
		if len(modes) != 1 || modes[0] != 0 {
			b.Fatalf("expected single mode [0], got %v", modes)
		}
	}
}

// ExampleModeAccumulator shows chunked log processing: blocks arrive
// independently and the accumulator reports the stable sorted modes.
func ExampleModeAccumulator() {
	a := stats.NewModeAccumulator()
	for _, chunk := range [][]float64{
		{7, 7, 3, 3},
		{7, 3, 5, 5},
		{3, 7},
	} {
		a.AddChunk(chunk)
	}
	modes, err := a.Mode()
	fmt.Println(modes, err)
	// Output: [3 7] <nil>
}
