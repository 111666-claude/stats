package stats

import "math"

// Accumulator is a mergeable, single-pass accumulator for the count and the
// first two moments of a stream of float64 observations: the mean and the
// sum of squared deviations, from which the population and sample variance
// and standard deviation are derived.
//
// An Accumulator keeps only O(1) state (a count, a power-of-two scale
// exponent and two scaled Welford moments). It never stores the observations
// and uses no package-level or global state, so many independent shards can
// each have their own Accumulator. Two accumulators built from disjoint
// shards can be combined with Merge (or the package-level MergeAccumulators);
// the result matches accumulating the concatenation of the shards up to
// floating-point rounding. The same holds for any split of the input into
// shards and any merge order.
//
// The moment updates run in a power-of-two normalized frame using the same
// scaling discipline as scaledVariance: scaled deviations stay O(1), so
// squaring them at scales near math.MaxFloat64 or near the smallest
// subnormal does not overflow or underflow the intermediate sums whenever
// the requested statistic is itself representable. A result that genuinely
// lies outside the float64 range (for instance the variance of values
// around 1e308) is returned as +/-Inf, matching the slice-based functions.
//
// The zero value is an empty accumulator ready for use:
//
//	var a stats.Accumulator
//	a.Add(1)
//
// NewAccumulator returns an equivalent pointer. An Accumulator is not safe
// for concurrent use; give each goroutine its own and merge the results.
type Accumulator struct {
	n          int     // number of incorporated observations
	exp        int     // exponent of the normalized frame, x*2^-exp is O(1)
	meanScaled float64 // Welford mean of the scaled observations
	m2Scaled   float64 // Welford sum of squared scaled deviations
}

// MomentSummary is a value snapshot of the moments held by an Accumulator.
// For an empty accumulator every statistic field is NaN. For a single
// observation the SampleVariance and SampleStdDev fields are NaN because
// the n-1 divisor is zero.
type MomentSummary struct {
	Count              int
	Mean               float64
	PopulationVariance float64
	SampleVariance     float64
	PopulationStdDev   float64
	SampleStdDev       float64
}

// NewAccumulator returns an empty Accumulator. Any initial observations may
// be passed and are incorporated in order, which is equivalent to calling
// Add for each of them.
func NewAccumulator(values ...float64) *Accumulator {
	a := &Accumulator{}
	a.Add(values...)
	return a
}

// momentExponent returns e such that |x| * 2^-e is in [0.5, 1) for finite
// nonzero x, using math.Frexp's power-of-two decomposition. The lower clamp
// keeps the scaling factor 2^-e finite for subnormal inputs; e is 0 for
// zero, Inf and NaN, where the subsequent arithmetic propagates the
// non-finite value just like the rest of the package.
func momentExponent(x float64) int {
	_, e := math.Frexp(math.Abs(x))
	if e < -1021 {
		e = -1021
	}
	return e
}

// stateIsNaN reports whether a non-finite observation has poisoned the
// running moments.
func (a *Accumulator) stateIsNaN() bool {
	return math.IsNaN(a.meanScaled) || math.IsNaN(a.m2Scaled)
}

// Add incorporates one or more observations using Welford's online
// algorithm in the accumulator's normalized frame. It is safe to call
// repeatedly with values at arbitrary scales: when a new observation is
// larger than the frame currently covers, the existing moments are rescaled
// by an exact power of two before the update.
func (a *Accumulator) Add(values ...float64) {
	for _, x := range values {
		a.addOne(x)
	}
}

// addOne incorporates a single observation.
func (a *Accumulator) addOne(x float64) {
	ex := momentExponent(x)

	if a.n == 0 {
		a.exp = ex
		a.meanScaled = math.Ldexp(x, -ex)
		a.m2Scaled = 0
		a.n = 1
		return
	}

	if ex > a.exp {
		// Grow the frame to the new magnitude. The shift is non-positive,
		// so the rescaling factor is at most one and cannot overflow.
		shift := a.exp - ex
		a.meanScaled = math.Ldexp(a.meanScaled, shift)
		a.m2Scaled = math.Ldexp(a.m2Scaled, 2*shift)
		a.exp = ex
	}

	y := math.Ldexp(x, -a.exp)

	// Welford update: the two deltas keep the squared term non-negative and
	// avoid the catastrophic cancellation of a naive sum of squares.
	a.n++
	delta := y - a.meanScaled
	a.meanScaled += delta / float64(a.n)
	delta2 := y - a.meanScaled
	a.m2Scaled += delta * delta2
}

// Append is an alias for Add, matching the streaming terminology of
// appending observations one at a time (or several at once).
func (a *Accumulator) Append(values ...float64) { a.Add(values...) }

// Push is an alias for Add for a single observation.
func (a *Accumulator) Push(x float64) { a.Add(x) }

// Observe is an alias for Add for a single observation.
func (a *Accumulator) Observe(x float64) { a.Add(x) }

// AddAll incorporates all the given observations. It is a convenience for
// shards already available as a slice; the accumulator itself still retains
// no copy of them.
func (a *Accumulator) AddAll(values ...float64) {
	a.Add(values...)
}

// AddData incorporates every value in data.
func (a *Accumulator) AddData(data Float64Data) {
	for _, x := range data {
		a.Add(x)
	}
}

// NewAccumulatorFromData builds an Accumulator by incorporating all values
// in data, for bridging slice-based code and streaming shards.
func NewAccumulatorFromData(data Float64Data) *Accumulator {
	a := NewAccumulator()
	a.AddData(data)
	return a
}

// Merge combines the moments of the independent accumulator other into a
// using the parallel Welford (Chan) combination formula, then returns a so
// the call can be chained. other is not modified; a becomes the accumulator
// for the union of both streams. A nil other is treated as empty, and
// merging an empty receiver copies other's state.
//
// The combination is associative in exact arithmetic; in floating point the
// result depends only on rounding, so different shard splits and merge
// orders agree within a tight relative tolerance.
func (a *Accumulator) Merge(other *Accumulator) *Accumulator {
	if a == nil {
		return nil
	}
	if other == nil || other.n == 0 {
		return a
	}
	if a.n == 0 {
		*a = *other
		return a
	}

	commonExp := a.exp
	if other.exp > commonExp {
		commonExp = other.exp
	}

	// Bring the receiver's state into the common frame.
	if a.exp < commonExp {
		shift := a.exp - commonExp
		a.meanScaled = math.Ldexp(a.meanScaled, shift)
		a.m2Scaled = math.Ldexp(a.m2Scaled, 2*shift)
		a.exp = commonExp
	}

	// Read the other state in the common frame without mutating it.
	otherMean := other.meanScaled
	otherM2 := other.m2Scaled
	if other.exp < commonExp {
		shift := other.exp - commonExp
		otherMean = math.Ldexp(otherMean, shift)
		otherM2 = math.Ldexp(otherM2, 2*shift)
	}

	nA := float64(a.n)
	nB := float64(other.n)
	n := a.n + other.n

	delta := otherMean - a.meanScaled
	a.meanScaled += delta * (nB / float64(n))
	a.m2Scaled += otherM2 + delta*delta*(nA*nB/float64(n))
	a.n = n
	a.exp = commonExp

	return a
}

// MergeAccumulators returns a new Accumulator holding the combined moments
// of a and b. Neither input is modified. Either argument may be nil, which
// is treated as an empty shard.
func MergeAccumulators(a, b *Accumulator) *Accumulator {
	merged := NewAccumulator()
	if a != nil {
		merged.Merge(a)
	}
	if b != nil {
		merged.Merge(b)
	}
	return merged
}

// Merge combines any number of independent shard accumulators into a fresh
// Accumulator and returns it. Nil arguments are treated as empty shards;
// the inputs are not modified. With exactly two arguments it is the
// functional form of (*Accumulator).Merge.
func Merge(shards ...*Accumulator) *Accumulator {
	merged := NewAccumulator()
	for _, s := range shards {
		merged.Merge(s)
	}
	return merged
}

// Count returns the number of incorporated observations.
func (a *Accumulator) Count() int { return a.n }

// Mean returns the arithmetic mean of the incorporated observations. It
// returns math.NaN and ErrEmptyInput for an empty accumulator, matching
// Mean(Float64Data).
func (a *Accumulator) Mean() (float64, error) {
	if a.n == 0 {
		return math.NaN(), ErrEmptyInput
	}
	if a.stateIsNaN() {
		return math.NaN(), nil
	}
	return math.Ldexp(a.meanScaled, a.exp), nil
}

// PopulationVariance returns the variance with divisor Count. It returns
// math.NaN and ErrEmptyInput for an empty accumulator. A single observation
// has population variance zero.
func (a *Accumulator) PopulationVariance() (float64, error) {
	if a.n == 0 {
		return math.NaN(), ErrEmptyInput
	}
	if a.stateIsNaN() {
		return math.NaN(), nil
	}
	scaled := a.m2Scaled / float64(a.n)
	return math.Ldexp(scaled, 2*a.exp), nil
}

// SampleVariance returns the variance with divisor Count-1. It returns
// math.NaN and ErrEmptyInput for an empty accumulator and math.NaN and
// ErrTooFew for a single observation, matching SampleVariance.
func (a *Accumulator) SampleVariance() (float64, error) {
	if a.n == 0 {
		return math.NaN(), ErrEmptyInput
	}
	if a.n == 1 {
		return math.NaN(), ErrTooFew
	}
	if a.stateIsNaN() {
		return math.NaN(), nil
	}
	scaled := a.m2Scaled / float64(a.n-1)
	return math.Ldexp(scaled, 2*a.exp), nil
}

// PopulationStdDev returns the population standard deviation. The square
// root is taken in the normalized frame before scaling back, so the result
// stays finite at extreme scales whenever sqrt(variance) is representable.
func (a *Accumulator) PopulationStdDev() (float64, error) {
	if a.n == 0 {
		return math.NaN(), ErrEmptyInput
	}
	if a.stateIsNaN() {
		return math.NaN(), nil
	}
	scaled := math.Max(0, a.m2Scaled) / float64(a.n)
	return math.Ldexp(math.Sqrt(scaled), a.exp), nil
}

// SampleStdDev returns the sample standard deviation. It returns
// math.NaN and ErrTooFew for a single observation.
func (a *Accumulator) SampleStdDev() (float64, error) {
	if a.n == 0 {
		return math.NaN(), ErrEmptyInput
	}
	if a.n == 1 {
		return math.NaN(), ErrTooFew
	}
	if a.stateIsNaN() {
		return math.NaN(), nil
	}
	scaled := math.Max(0, a.m2Scaled) / float64(a.n-1)
	return math.Ldexp(math.Sqrt(scaled), a.exp), nil
}

// VarP is a shortcut for PopulationVariance, matching the package's VarP
// function naming.
func (a *Accumulator) VarP() (float64, error) { return a.PopulationVariance() }

// VarS is a shortcut for SampleVariance, matching the package's VarS
// function naming.
func (a *Accumulator) VarS() (float64, error) { return a.SampleVariance() }

// StdDevP is a shortcut for PopulationStdDev, matching the package's
// StdDevP function naming.
func (a *Accumulator) StdDevP() (float64, error) { return a.PopulationStdDev() }

// StdDevS is a shortcut for SampleStdDev, matching the package's StdDevS
// function naming.
func (a *Accumulator) StdDevS() (float64, error) { return a.SampleStdDev() }

// Summary returns a MomentSummary containing every statistic in one value.
// Errors are represented as NaN fields (see MomentSummary); use the
// individual accessors when the sentinel errors are needed.
func (a *Accumulator) Summary() MomentSummary {
	s := MomentSummary{Count: a.n}
	if a.n == 0 {
		s.Mean = math.NaN()
		s.PopulationVariance = math.NaN()
		s.SampleVariance = math.NaN()
		s.PopulationStdDev = math.NaN()
		s.SampleStdDev = math.NaN()
		return s
	}

	s.Mean, _ = a.Mean()
	s.PopulationVariance, _ = a.PopulationVariance()
	s.PopulationStdDev, _ = a.PopulationStdDev()
	if a.n >= 2 {
		s.SampleVariance, _ = a.SampleVariance()
		s.SampleStdDev, _ = a.SampleStdDev()
	} else {
		s.SampleVariance = math.NaN()
		s.SampleStdDev = math.NaN()
	}
	return s
}

// Result is an alias for Summary.
func (a *Accumulator) Result() MomentSummary { return a.Summary() }

// Stats is an alias for Summary.
func (a *Accumulator) Stats() MomentSummary { return a.Summary() }

// Moments is an alias for Summary.
func (a *Accumulator) Moments() MomentSummary { return a.Summary() }

// MomentStats is an alternative name for MomentSummary, the snapshot type
// returned by the Summary, Result, Stats and Moments accessors.
type MomentStats = MomentSummary

// MomentAccumulator is an alternative name for Accumulator.
type MomentAccumulator = Accumulator

// NewMomentAccumulator returns an empty MomentAccumulator, optionally seeded
// with initial observations.
func NewMomentAccumulator(values ...float64) *MomentAccumulator {
	return NewAccumulator(values...)
}

// StreamingAccumulator is an alternative name for Accumulator.
type StreamingAccumulator = Accumulator

// NewStreamingAccumulator returns an empty StreamingAccumulator, optionally
// seeded with initial observations.
func NewStreamingAccumulator(values ...float64) *StreamingAccumulator {
	return NewAccumulator(values...)
}

// StreamingStats is an alternative name for Accumulator.
type StreamingStats = Accumulator

// NewStreamingStats returns an empty StreamingStats, optionally seeded with
// initial observations.
func NewStreamingStats(values ...float64) *StreamingStats {
	return NewAccumulator(values...)
}

// Moments is an alternative name for Accumulator.
type Moments = Accumulator

// NewMoments returns an empty Moments accumulator, optionally seeded with
// initial observations.
func NewMoments(values ...float64) *Moments { return NewAccumulator(values...) }

// Moment is an alternative name for Accumulator.
type Moment = Accumulator

// NewMoment returns an empty Moment accumulator, optionally seeded with
// initial observations.
func NewMoment(values ...float64) *Moment { return NewAccumulator(values...) }
