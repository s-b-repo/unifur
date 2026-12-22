//! Scope-level timing harness (roadmap item 13.5).
//!
//! A profiler that answers the only question worth asking before optimizing:
//! *where does the time actually go?* Named scopes accumulate wall-clock
//! samples, and [`Profiler::render`] reports count, total, mean, median, p95
//! and share of total, sorted by total time -- so the first row is the thing
//! to work on.
//!
//! Percentiles rather than means alone, because the distributions here are
//! routinely skewed: a denoise step that is usually fast but occasionally
//! stalls on allocation has a healthy mean and a terrible p95, and only the
//! second one is visible to a user.
//!
//! Recent samples are retained in a fixed-capacity ring buffer (8 bytes each,
//! [`DEFAULT_MAX_SAMPLES`] per scope by default) so memory stays bounded even
//! across millions of entries. Count, total, mean, min, max and Welford
//! variance stay exact over every recorded sample; percentiles operate on the
//! retained bounded window and cache their sorted slice so repeated queries
//! (such as `p50` and `p95` in [`Profiler::render`]) sort at most once per
//! update.

use std::{
    collections::BTreeMap,
    sync::OnceLock,
    time::{Duration, Instant},
};

/// Default per-scope ring-buffer capacity (4,096 samples ≈ 32 KiB per scope).
pub const DEFAULT_MAX_SAMPLES: usize = 4_096;

/// Accumulated timings for one named scope.
#[derive(Debug, Clone)]
pub struct ScopeStats {
    samples: Vec<u64>,
    head: usize,
    capacity: usize,
    count: usize,
    total_ns: u128,
    min_ns: u64,
    max_ns: u64,
    mean_ns: f64,
    m2_ns: f64,
    sorted: OnceLock<Vec<u64>>,
}

impl Default for ScopeStats {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
            head: 0,
            capacity: DEFAULT_MAX_SAMPLES,
            count: 0,
            total_ns: 0,
            min_ns: 0,
            max_ns: 0,
            mean_ns: 0.0,
            m2_ns: 0.0,
            sorted: OnceLock::new(),
        }
    }
}

impl ScopeStats {
    /// Create stats retaining at most `max_samples` recent samples.
    pub fn with_capacity(max_samples: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(
            max_samples > 0,
            "scope sample capacity must be > 0, got {max_samples}"
        );
        Ok(Self {
            capacity: max_samples,
            ..Self::default()
        })
    }

    fn record_duration(&mut self, elapsed: Duration) {
        let raw = elapsed.as_nanos();
        let sample = raw.min(u64::MAX as u128) as u64;
        let cap = self.capacity.max(1);
        if self.samples.len() < cap {
            self.samples.push(sample);
        } else {
            self.samples[self.head] = sample;
            self.head = (self.head + 1) % cap;
        }
        self.count = self.count.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(raw);
        if self.count == 1 {
            self.min_ns = sample;
            self.max_ns = sample;
        } else {
            self.min_ns = self.min_ns.min(sample);
            self.max_ns = self.max_ns.max(sample);
        }
        // Welford's online variance over all recorded samples.
        let x = sample as f64;
        let delta = x - self.mean_ns;
        self.mean_ns += delta / self.count as f64;
        let delta2 = x - self.mean_ns;
        self.m2_ns += delta * delta2;
        self.sorted = OnceLock::new();
    }

    /// Total number of samples recorded (including evicted ones).
    pub fn count(&self) -> usize {
        self.count
    }

    /// Number of samples currently retained in the bounded ring buffer.
    pub fn retained_count(&self) -> usize {
        self.samples.len()
    }

    /// Maximum number of samples retained in the ring buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn total(&self) -> Duration {
        Duration::from_nanos(self.total_ns.min(u64::MAX as u128) as u64)
    }

    pub fn total_nanos(&self) -> u128 {
        self.total_ns
    }

    pub fn mean(&self) -> Duration {
        if self.count == 0 {
            return Duration::ZERO;
        }
        Duration::from_nanos((self.total_ns / self.count as u128).min(u64::MAX as u128) as u64)
    }

    pub fn min(&self) -> Duration {
        Duration::from_nanos(self.min_ns)
    }

    pub fn max(&self) -> Duration {
        Duration::from_nanos(self.max_ns)
    }

    /// Sample standard deviation across all recorded samples (Welford online
    /// algorithm, roadmap Phase 28).
    pub fn std(&self) -> Duration {
        if self.count < 2 {
            return Duration::ZERO;
        }
        let variance = (self.m2_ns / (self.count - 1) as f64).max(0.0);
        let std_ns = variance.sqrt();
        if std_ns.is_finite() {
            Duration::from_nanos(std_ns as u64)
        } else {
            Duration::ZERO
        }
    }

    /// Half-width of the 95% t-interval on the retained sample window; zero
    /// below two samples.
    pub fn ci95_half_width(&self) -> Duration {
        let values: Vec<f64> = self.samples.iter().map(|&s| s as f64).collect();
        crate::experiment::Summary::of(&values)
            .map(|s| {
                if s.ci95_half_width.is_nan() {
                    0.0
                } else {
                    s.ci95_half_width
                }
            })
            .map_or(Duration::ZERO, |ns| Duration::from_nanos(ns as u64))
    }

    /// Retained samples in nanoseconds, in chronological insertion order.
    pub fn samples_nanos(&self) -> Vec<u64> {
        if self.samples.len() < self.capacity.max(1) || self.head == 0 {
            return self.samples.clone();
        }
        let mut out = Vec::with_capacity(self.samples.len());
        out.extend_from_slice(&self.samples[self.head..]);
        out.extend_from_slice(&self.samples[..self.head]);
        out
    }

    /// Nearest-rank percentile over the retained sample window: the smallest
    /// sample at or above `q` of the window. `q` is clamped to `[0, 1]`.
    /// The sorted view is cached until the next sample is recorded.
    pub fn percentile(&self, q: f64) -> Duration {
        if self.samples.is_empty() {
            return Duration::ZERO;
        }
        let sorted = self.sorted.get_or_init(|| {
            let mut v = self.samples.clone();
            v.sort_unstable();
            v
        });
        let q = q.clamp(0.0, 1.0);
        // Nearest-rank: rank = ceil(q * n), clamped into 1..=n, then 0-indexed.
        let rank = (q * sorted.len() as f64).ceil().max(1.0) as usize;
        Duration::from_nanos(sorted[rank.min(sorted.len()) - 1])
    }
}

/// Collects timings for named scopes with bounded per-scope sample storage.
#[derive(Debug, Clone)]
pub struct Profiler {
    scopes: BTreeMap<String, ScopeStats>,
    max_samples_per_scope: usize,
}

impl Default for Profiler {
    fn default() -> Self {
        Self {
            scopes: BTreeMap::new(),
            max_samples_per_scope: DEFAULT_MAX_SAMPLES,
        }
    }
}

impl Profiler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a profiler retaining at most `max_samples_per_scope` recent
    /// samples per named scope.
    pub fn with_capacity(max_samples_per_scope: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(
            max_samples_per_scope > 0,
            "max_samples_per_scope must be > 0, got {max_samples_per_scope}"
        );
        Ok(Self {
            scopes: BTreeMap::new(),
            max_samples_per_scope,
        })
    }

    /// Record one sample against `name`.
    pub fn record(&mut self, name: &str, elapsed: Duration) {
        let cap = self.max_samples_per_scope.max(1);
        let entry = self
            .scopes
            .entry(name.to_string())
            .or_insert_with(|| ScopeStats {
                capacity: cap,
                ..ScopeStats::default()
            });
        entry.record_duration(elapsed);
    }

    /// Time `f`, record it against `name`, and return its value.
    pub fn time<T>(&mut self, name: &str, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let value = f();
        self.record(name, start.elapsed());
        value
    }

    pub fn stats(&self, name: &str) -> Option<&ScopeStats> {
        self.scopes.get(name)
    }

    pub fn scope_names(&self) -> Vec<&str> {
        self.scopes.keys().map(String::as_str).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.scopes.is_empty()
    }

    /// Summed time across every scope.
    ///
    /// Scopes are independent counters, not a partition of wall-clock time:
    /// nesting one scope inside another double-counts, by design, since both
    /// numbers are separately useful.
    pub fn total_nanos(&self) -> u128 {
        self.scopes.values().map(|s| s.total_ns).sum()
    }

    pub fn clear(&mut self) {
        self.scopes.clear();
    }

    /// Scopes ordered by total time, descending -- the optimization worklist.
    pub fn ranked(&self) -> Vec<(&str, &ScopeStats)> {
        let mut rows: Vec<(&str, &ScopeStats)> =
            self.scopes.iter().map(|(k, v)| (k.as_str(), v)).collect();
        rows.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns).then(a.0.cmp(b.0)));
        rows
    }

    /// Table sorted by total time.
    pub fn render(&self) -> String {
        let total = self.total_nanos().max(1);
        let mut out = String::new();
        out.push_str(&format!(
            "{:<28} {:>8} {:>12} {:>11} {:>11} {:>11} {:>7}\n",
            "scope", "count", "total", "mean", "p50", "p95", "share"
        ));
        out.push_str(&"-".repeat(94));
        out.push('\n');
        for (name, s) in self.ranked() {
            out.push_str(&format!(
                "{:<28} {:>8} {:>12} {:>11} {:>11} {:>11} {:>6.1}%\n",
                name,
                s.count(),
                format_duration(s.total()),
                format_duration(s.mean()),
                format_duration(s.percentile(0.5)),
                format_duration(s.percentile(0.95)),
                100.0 * s.total_ns as f64 / total as f64
            ));
        }
        out
    }
}

/// Compact human-readable duration.
pub fn format_duration(d: Duration) -> String {
    let ns = d.as_nanos();
    if ns < 1_000 {
        format!("{ns}ns")
    } else if ns < 1_000_000 {
        format!("{:.1}us", ns as f64 / 1e3)
    } else if ns < 1_000_000_000 {
        format!("{:.1}ms", ns as f64 / 1e6)
    } else {
        format!("{:.2}s", ns as f64 / 1e9)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;

    /// Build stats from explicit nanosecond samples so the tests do not
    /// depend on wall-clock timing at all.
    fn stats_from(samples: &[u64]) -> anyhow::Result<ScopeStats> {
        let mut p = Profiler::new();
        for &ns in samples {
            p.record("s", Duration::from_nanos(ns));
        }
        Ok(p.stats("s").context("expected stats")?.clone())
    }

    #[test]
    fn test_accumulation() -> anyhow::Result<()> {
        let s = stats_from(&[10, 20, 30, 40])?;
        assert_eq!(s.count(), 4);
        assert_eq!(s.total_nanos(), 100);
        assert_eq!(s.mean(), Duration::from_nanos(25));
        assert_eq!(s.min(), Duration::from_nanos(10));
        assert_eq!(s.max(), Duration::from_nanos(40));
        Ok(())
    }

    #[test]
    fn test_nearest_rank_percentiles() -> anyhow::Result<()> {
        // Nearest-rank on 1..=100: p50 = 50, p95 = 95, p100 = 100, p0 = 1.
        let s = stats_from(&(1..=100).collect::<Vec<u64>>())?;
        assert_eq!(s.percentile(0.5), Duration::from_nanos(50));
        assert_eq!(s.percentile(0.95), Duration::from_nanos(95));
        assert_eq!(s.percentile(1.0), Duration::from_nanos(100));
        assert_eq!(s.percentile(0.0), Duration::from_nanos(1));
        // Out-of-range quantiles clamp instead of panicking.
        assert_eq!(s.percentile(-5.0), Duration::from_nanos(1));
        assert_eq!(s.percentile(9.0), Duration::from_nanos(100));
        Ok(())
    }

    #[test]
    fn test_percentiles_ignore_insertion_order() -> anyhow::Result<()> {
        let ascending = stats_from(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])?;
        let shuffled = stats_from(&[7, 2, 10, 4, 1, 9, 3, 8, 5, 6])?;
        assert_eq!(ascending.percentile(0.5), shuffled.percentile(0.5));
        assert_eq!(ascending.percentile(0.95), shuffled.percentile(0.95));
        assert_eq!(ascending.total_nanos(), shuffled.total_nanos());
        Ok(())
    }

    #[test]
    fn test_percentiles_expose_a_skewed_tail() -> anyhow::Result<()> {
        // The reason percentiles are reported at all: a mean that looks fine
        // can hide a p95 that does not.
        let mut samples = vec![10u64; 95];
        samples.extend(std::iter::repeat_n(1000u64, 5));
        let s = stats_from(&samples)?;
        assert_eq!(s.percentile(0.5), Duration::from_nanos(10));
        assert_eq!(s.percentile(0.95), Duration::from_nanos(10));
        assert_eq!(s.percentile(0.96), Duration::from_nanos(1000));
        assert!(s.mean() < Duration::from_nanos(100), "mean hides the tail");
        Ok(())
    }

    #[test]
    fn test_empty_scope_is_all_zero() {
        let s = ScopeStats::default();
        assert_eq!(s.count(), 0);
        assert_eq!(s.mean(), Duration::ZERO);
        assert_eq!(s.percentile(0.5), Duration::ZERO);
        assert_eq!(s.min(), Duration::ZERO);
    }

    #[test]
    fn test_time_returns_the_value_and_records_a_sample() -> anyhow::Result<()> {
        let mut p = Profiler::new();
        let value = p.time("work", || 6 * 7);
        assert_eq!(value, 42);
        assert_eq!(p.stats("work").context("expected stats")?.count(), 1);
        assert!(p.stats("missing").is_none());
        Ok(())
    }

    #[test]
    fn test_ranking_is_by_total_time() -> anyhow::Result<()> {
        let mut p = Profiler::new();
        p.record("fast", Duration::from_nanos(1));
        p.record("slow", Duration::from_nanos(1000));
        p.record("medium", Duration::from_nanos(100));
        assert_eq!(p.scope_names(), vec!["fast", "medium", "slow"]); // BTreeMap order
        assert_eq!(
            p.ranked().iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            vec!["slow", "medium", "fast"]
        );

        let rendered = p.render();
        let slow_line = rendered
            .lines()
            .nth(2)
            .context("expected the requested item")?;
        assert!(
            slow_line.starts_with("slow"),
            "slowest scope must come first"
        );
        assert!(rendered.contains('%'));

        p.clear();
        assert!(p.is_empty());
        Ok(())
    }

    #[test]
    fn test_shares_sum_to_one_hundred_percent() -> anyhow::Result<()> {
        let mut p = Profiler::new();
        p.record("a", Duration::from_nanos(250));
        p.record("b", Duration::from_nanos(750));
        // Read the shares the table actually prints, not a recomputation of
        // them in the test.
        let shares: Vec<f64> = p
            .render()
            .lines()
            .skip(2)
            .map(|l| {
                Ok(l.split_whitespace()
                    .last()
                    .context("expected a last item")?
                    .trim_end_matches('%')
                    .parse()?)
            })
            .collect::<anyhow::Result<_>>()?;
        assert_eq!(shares, vec![75.0, 25.0]);
        assert!((shares.iter().sum::<f64>() - 100.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn test_duration_formatting_switches_units() {
        assert_eq!(format_duration(Duration::from_nanos(999)), "999ns");
        assert_eq!(format_duration(Duration::from_nanos(1_500)), "1.5us");
        assert_eq!(format_duration(Duration::from_micros(1_500)), "1.5ms");
        assert_eq!(format_duration(Duration::from_millis(1_500)), "1.50s");
    }

    #[test]
    fn test_ring_buffer_bounds_samples_and_preserves_running_stats() -> anyhow::Result<()> {
        let mut p = Profiler::with_capacity(16)?;
        for i in 1..=500u64 {
            p.record("loop", Duration::from_nanos(i * 10));
        }
        let s = p.stats("loop").context("expected stats")?;
        assert_eq!(s.count(), 500);
        assert_eq!(s.retained_count(), 16);
        assert_eq!(s.capacity(), 16);
        assert_eq!(s.total_nanos(), (1..=500u128).sum::<u128>() * 10);
        assert_eq!(s.min(), Duration::from_nanos(10));
        assert_eq!(s.max(), Duration::from_nanos(5000));
        assert_eq!(s.mean(), Duration::from_nanos(2505));
        let expected_samples: Vec<u64> = (485..=500).map(|i| i * 10).collect();
        assert_eq!(s.samples_nanos(), expected_samples);
        // Percentile queries share the cached sorted view and reflect the latest window.
        assert_eq!(s.percentile(0.5), Duration::from_nanos(4920));
        assert_eq!(s.percentile(1.0), Duration::from_nanos(5000));
        let all: Vec<f64> = (1..=500u64).map(|i| (i * 10) as f64).collect();
        let exact_std = crate::experiment::Summary::of(&all)
            .context("expected summary")?
            .std as u64;
        assert_eq!(s.std(), Duration::from_nanos(exact_std));
        Ok(())
    }

    #[test]
    fn test_with_capacity_refuses_zero() {
        assert!(Profiler::with_capacity(0).is_err());
        assert!(ScopeStats::with_capacity(0).is_err());
    }
}
