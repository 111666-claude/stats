package stats

import (
	"context"
	"errors"
	"math"
	"sort"
)

// PercentileResult is one result delivered by PercentilesStream.
type PercentileResult struct {
	// Index is the position of the requested percentage in the percents
	// slice passed to the entry. Duplicate requests and requests given in
	// any order keep their own Index, so the consumer can place every
	// result back into request order.
	Index int

	// Percent is the requested percentage, echoed unchanged.
	Percent float64

	// Value is the percentile, computed with the same Linear Interpolation
	// Between Closest Ranks method (Hyndman & Fan type 7) as Percentile,
	// including its overflow and infinite-endpoint rules.
	Value float64
}

// Percentiles computes many percentiles of input with a single sort.
//
// It is the batch counterpart of Percentile: every returned value is
// bit-identical to calling Percentile on the same data with the matching
// percentage. The percents slice may contain duplicates and may be in any
// order; the returned slice has the same length and order as percents, so
// results align with requests one to one.
//
// The data is sorted exactly once, in place on the backing array of input
// (the same contract as sort.Float64s): the original order of input is not
// preserved. Pass a copy when the caller needs the input order afterwards.
// Sorting in place is what keeps the extra memory of a 10,000,000-value
// / 100-percentile calculation to the output slice and a few stack frames
// instead of a second 80 MiB array.
//
// All inputs are validated before any result is produced: an empty input
// returns ErrEmptyInput, any percentage outside (0, 100] (including NaN and
// infinities) returns ErrBounds, and a canceled or expired ctx returns its
// context error. On any such error the returned slice is nil and no partial
// or guessed result is returned. If input contains a NaN, every result is
// NaN with a nil error, exactly as Percentile does.
//
// ctx is checked before the sort and between requests; a context canceled
// while the sort is running is observed as soon as the sort finishes.
// For incremental, interleaved delivery of results use PercentilesStream.
func Percentiles(ctx context.Context, input Float64Data, percents []float64) ([]float64, error) {
	results := make([]float64, len(percents))

	err := PercentilesStream(ctx, input, percents, func(r PercentileResult) error {
		results[r.Index] = r.Value
		return nil
	})
	if err != nil {
		return nil, err
	}
	return results, nil
}

// PercentileBatch is an alias for Percentiles with the same contract and
// signature: one sort, order-aligned results, context cancellation and
// upfront validation.
func PercentileBatch(ctx context.Context, input Float64Data, percents []float64) ([]float64, error) {
	return Percentiles(ctx, input, percents)
}

// PercentilesEach is the positional-callback form of PercentilesStream:
// each computed percentile is delivered as (request index, requested
// percent, value) in request order. Delivery stops when ctx is canceled;
// the returned error is ctx.Err() in that case.
func PercentilesEach(ctx context.Context, input Float64Data, percents []float64, each func(index int, percent, value float64)) error {
	if each == nil {
		return errors.New("stats: PercentilesEach requires a non-nil each callback")
	}
	return PercentilesStream(ctx, input, percents, func(r PercentileResult) error {
		each(r.Index, r.Percent, r.Value)
		return nil
	})
}

// PercentilesStream computes many percentiles with one sort and delivers each
// result to emit as soon as it is computed, in request order, with its
// original Index and the requested Percent echoed. This is the interleaved
// output entry: a dashboard or pipeline can consume, render, or forward
// points as they arrive without waiting for a result slice.
//
// The sort happens exactly once and in place on input, with the same
// equivalence and validation rules as Percentiles. Validation and the
// context check run before the sort and before the first emit, so a
// validation or cancellation error produces no callback calls and no
// guessed values. If emit returns an error, iteration stops and that error
// is returned; ctx is also checked before every result, so canceling ctx
// stops the stream with ctx.Err() (for example context.Canceled).
//
// The callback must not be nil. PercentilesStream is not safe for concurrent
// use of the same input; the caller may use the delivered values from the
// callback before it returns.
func PercentilesStream(ctx context.Context, input Float64Data, percents []float64, emit func(PercentileResult) error) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if emit == nil {
		return errors.New("stats: PercentilesStream requires a non-nil emit callback")
	}

	length := input.Len()
	if length == 0 {
		return EmptyInputErr
	}

	// Validate every request up front, mirroring the Percentile checks
	// (NaN, <= 0, > 100) so a bad request can never surface after some
	// results have already been delivered.
	for _, percent := range percents {
		if math.IsNaN(percent) || percent <= 0 || percent > 100 {
			return BoundsErr
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}

	// Sorting places a NaN below every number, so it has no rank;
	// Percentile answers NaN for every percent. Answer the same way without
	// sorting (and therefore without mutating input).
	if hasNaN(input) {
		for i, percent := range percents {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := emit(PercentileResult{
				Index:   i,
				Percent: percent,
				Value:   math.NaN(),
			}); err != nil {
				return err
			}
		}
		return nil
	}

	// A single value is its own percentile for every valid percent. The
	// general path gives the same answer (rank 0, no interpolation); this
	// also avoids touching the slice.
	if length == 1 {
		value := input[0]
		for i, percent := range percents {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := emit(PercentileResult{
				Index:   i,
				Percent: percent,
				Value:   value,
			}); err != nil {
				return err
			}
		}
		return nil
	}

	// The one and only sort of the batch. It is in place on the caller's
	// backing array and allocates no auxiliary array.
	sort.Float64s(input)

	// Cancellation requested during the sort window is observed before any
	// result is emitted.
	if err := ctx.Err(); err != nil {
		return err
	}

	for i, percent := range percents {
		if err := ctx.Err(); err != nil {
			return err
		}
		value := percentileFromSorted(input, percent)
		if err := emit(PercentileResult{
			Index:   i,
			Percent: percent,
			Value:   value,
		}); err != nil {
			return err
		}
	}
	return nil
}

// MultiPercentile returns multiple percentiles of input computed from a
// single sort, using the same method and exact results as Percentile.
//
// It is the variadic, no-context entry compatible with the historical
// multi-percentile helper naming:
//
//	values, err := stats.MultiPercentile(data, 1, 25, 50, 75, 99, 100)
//
// Requests may be repeated and out of order; the returned slice follows the
// argument order. As with Percentiles, input is sorted in place. Cancellation
// and interleaved delivery are available through Percentiles and
// PercentilesStream.
func MultiPercentile(input Float64Data, percents ...float64) ([]float64, error) {
	return Percentiles(context.Background(), input, percents)
}

// Percentiles is the Float64Data method form of Percentiles. The receiver
// slice is sorted in place; see the package-level Percentiles for the full
// contract.
func (f Float64Data) Percentiles(ctx context.Context, percents []float64) ([]float64, error) {
	return Percentiles(ctx, f, percents)
}

// PercentilesStream is the Float64Data method form of PercentilesStream.
func (f Float64Data) PercentilesStream(ctx context.Context, percents []float64, emit func(PercentileResult) error) error {
	return PercentilesStream(ctx, f, percents, emit)
}

// MultiPercentile is the Float64Data method form of MultiPercentile.
func (f Float64Data) MultiPercentile(percents ...float64) ([]float64, error) {
	return MultiPercentile(f, percents...)
}
