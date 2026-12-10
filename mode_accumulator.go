package stats

import (
	"sort"
	"sync"
)

// ModeAccumulator is an exact, resettable, streaming mode counter. It
// incorporates float64 observations in arbitrary chunks and keeps only a
// frequency table. Grouping uses the same equality as Mode: +0 and -0 are
// counted together because their == comparison is true, while every NaN
// is its own map key because NaN != NaN, so repeated NaNs never form a
// mode.
//
// Unlike Mode, which copies and sorts the whole input (a 5,000,000-value
// slice costs roughly 40 MiB), a ModeAccumulator never stores the
// observations and never sorts more than the candidate modes. Its state is
// O(number of distinct values); for a log stream drawn from a small
// alphabet (for example 64 values) the resident state stays at a few KiB
// even after tens of millions of observations.
//
// Feeding the concatenation of any sequence of chunks and then calling
// Mode yields exactly what Mode returns for that concatenation, including
// the package conventions for a single observation, an all-distinct input
// and an input where every distinct value occurs the same number of
// times (the latter two return an empty non-nil slice with a nil error),
// and the NaN rules above. Modes are returned in ascending sorted order,
// so the result is stable across chunkings, repeated calls and resets.
//
// A ModeAccumulator is safe for concurrent use: Add, AddChunk, AddData,
// Push, Append and Reset take the write lock, while Count, Mode, Result,
// Snapshot and Modes take the read lock and the result accessors return
// independent slices. The zero value is an empty accumulator ready for
// use; NewModeAccumulator returns an equivalent pointer and may seed it
// with initial observations.
type ModeAccumulator struct {
	mu     sync.RWMutex
	counts map[float64]int
	n      int
}

// NewModeAccumulator returns a ModeAccumulator and incorporates the given
// initial observations in order, equivalent to calling Add for each value.
func NewModeAccumulator(values ...float64) *ModeAccumulator {
	a := &ModeAccumulator{}
	a.Add(values...)
	return a
}

// Add incorporates one or more observations. Process a block of a
// stream with a.Add(chunk...); the variadic call reuses the chunk's
// backing array and the accumulator retains no reference to it.
func (a *ModeAccumulator) Add(values ...float64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.counts == nil {
		a.counts = make(map[float64]int)
	}
	for _, v := range values {
		a.counts[v]++
		a.n++
	}
}

// AddChunk incorporates every value in chunk. It is the explicit
// chunk-oriented form of Add(chunk...); chunk is not retained. A
// Float64Data argument is accepted directly.
func (a *ModeAccumulator) AddChunk(chunk []float64) {
	a.Add(chunk...)
}

// AddData incorporates every value in data, bridging slice-based code and
// streaming chunks.
func (a *ModeAccumulator) AddData(data Float64Data) {
	a.Add(data...)
}

// Push incorporates a single observation, matching the common streaming
// terminology for one-value-at-a-time feeds.
func (a *ModeAccumulator) Push(v float64) {
	a.Add(v)
}

// Append is an alias for Add.
func (a *ModeAccumulator) Append(values ...float64) {
	a.Add(values...)
}

// Reset discards all incorporated observations and frequency state,
// returning the accumulator to its empty state. The frequency map is
// replaced rather than cleared so the memory held by a very large
// distinct-value set is released. Reset may be called repeatedly; the
// accumulator remains usable afterwards.
func (a *ModeAccumulator) Reset() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.counts = nil
	a.n = 0
}

// Count returns the total number of incorporated observations.
func (a *ModeAccumulator) Count() int {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.n
}

// Mode returns the most frequent value(s) of all observations incorporated
// so far, in ascending order, with the same semantics and error as the
// package-level Mode function: an empty accumulator returns nil and
// EmptyInputErr; one observation returns a one-element slice (including a
// NaN or either zero sign); when no value repeats, or every distinct value
// has the same frequency, it returns an empty non-nil slice and a nil
// error. The returned slice is a fresh copy and may be modified by the
// caller without affecting the accumulator.
func (a *ModeAccumulator) Mode() ([]float64, error) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.modeLocked()
}

// Result is an alias for Mode.
func (a *ModeAccumulator) Result() ([]float64, error) {
	return a.Mode()
}

// Snapshot returns an independent, concurrency-safe copy of the current
// mode list. It never returns an error: an empty accumulator yields nil,
// while the "no mode" conventions yield an empty non-nil slice exactly as
// Mode does. The returned slice is safe to retain and mutate; taking a
// snapshot does not change the accumulator.
func (a *ModeAccumulator) Snapshot() []float64 {
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.n == 0 {
		return nil
	}
	modes, _ := a.modeLocked()
	return modes
}

// Modes is the error-free accessor corresponding to Snapshot.
func (a *ModeAccumulator) Modes() []float64 {
	return a.Snapshot()
}

// modeLocked computes the result. The caller must hold a.mu at least for
// reading; the returned slice is always newly allocated.
func (a *ModeAccumulator) modeLocked() ([]float64, error) {
	if a.n == 0 {
		return nil, EmptyInputErr
	}

	// Mode special-cases a one-element input by returning it directly.
	// With one observation the table has exactly one key, including for a
	// NaN (each NaN is a distinct map key) and for either zero sign.
	if a.n == 1 {
		for v := range a.counts {
			return []float64{v}, nil
		}
	}

	maxCount := 1
	for _, c := range a.counts {
		if c > maxCount {
			maxCount = c
		}
	}

	// maxCount == 1 means no two observations share an == group:
	// all-distinct finite data, NaN-only data or a mixture of singletons.
	// Mode reports an empty mode set rather than choosing arbitrary
	// singleton values.
	if maxCount == 1 {
		return []float64{}, nil
	}

	modes := make([]float64, 0, len(a.counts))
	for v, c := range a.counts {
		if c == maxCount {
			modes = append(modes, v)
		}
	}
	sort.Float64s(modes)

	// Reproduce Mode's equal-frequency convention. After sorting, the
	// candidates are exactly the groups whose frequency equals maxCount,
	// so len(modes)*maxCount counts every observation belonging to a
	// maximum-frequency group. When that covers all n observations every
	// group has the same frequency and Mode returns an empty result. A
	// single constant group (len(modes) == 1 and maxCount == n) is exempt,
	// matching Mode's "maxCnt != l" clause. NaN observations are
	// singleton groups of frequency 1 and therefore keep the product below
	// n whenever a repeated finite value exists.
	if len(modes)*maxCount == a.n && maxCount != a.n {
		return []float64{}, nil
	}

	return modes, nil
}

// ModeStream is an alternative name for ModeAccumulator, matching the
// "streaming mode" vocabulary of chunked log processing.
type ModeStream = ModeAccumulator

// NewModeStream returns an empty ModeStream, optionally seeded with
// initial observations.
func NewModeStream(values ...float64) *ModeStream {
	return NewModeAccumulator(values...)
}

// StreamingMode is an alternative name for ModeAccumulator.
type StreamingMode = ModeAccumulator

// NewStreamingMode returns an empty StreamingMode, optionally seeded with
// initial observations.
func NewStreamingMode(values ...float64) *StreamingMode {
	return NewModeAccumulator(values...)
}
