//! Deterministic random numbers: SplitMix64 for seeding, xoshiro256++ for the stream. Our own implementation
//! (Blackman and Vigna's public-domain reference algorithms), so a seed gives the same bandit decisions on every
//! machine. Not bit-compatible with numpy's PCG64, which Zeus uses; decisions agree in distribution, not in value.

#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Xoshiro256pp {
    s: [u64; 4],
}

impl Xoshiro256pp {
    /// State from four SplitMix64 outputs, the seeding the xoshiro authors recommend. Never all zero.
    pub fn from_seed(seed: u64) -> Xoshiro256pp {
        let mut sm = SplitMix64::new(seed);
        Xoshiro256pp { s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()] }
    }

    /// Restore a saved generator state (Zeus persists the generator state per job when a seed is set).
    pub fn from_state(s: [u64; 4]) -> Result<Xoshiro256pp, String> {
        if s == [0; 4] {
            return Err("xoshiro256++ state must not be all zero".into());
        }
        Ok(Xoshiro256pp { s })
    }

    pub fn state(&self) -> [u64; 4] {
        self.s
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in `[0, n)` without modulo bias (rejection on the top of the range).
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "below(0)");
        let zone = u64::MAX - (u64::MAX % n + 1) % n;
        loop {
            let x = self.next_u64();
            if x <= zone {
                return x % n;
            }
        }
    }

    /// Normal sample by the Box-Muller transform (cosine branch; two uniforms per call, so the stream position is
    /// predictable). `std = 0` returns `mean` exactly, as numpy does (needed for arms with infinite precision).
    pub fn normal(&mut self, mean: f64, std: f64) -> f64 {
        if std == 0.0 {
            // Still consume the draws so the stream does not depend on the arm's variance.
            self.next_u64();
            self.next_u64();
            return mean;
        }
        let u1 = 1.0 - self.next_f64(); // (0, 1]
        let u2 = self.next_f64();
        mean + std * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Fisher-Yates permutation of `v` (numpy `rng.choice(arr, len(arr), replace=False)` equivalent in distribution).
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // SplitMix64 reference outputs for seed 0 (the widely published test vector; also reproduced by an independent
    // Python reimplementation written for this crate).
    #[test]
    fn splitmix64_seed_zero_vector() {
        let mut s = SplitMix64::new(0);
        assert_eq!(s.next_u64(), 0xe220a8397b1dcdaf);
        assert_eq!(s.next_u64(), 0x6e789e6aa1b965f4);
        assert_eq!(s.next_u64(), 0x06c45d188009454f);
    }

    // xoshiro256++ from state [1,2,3,4]: first output is rotl(1+4, 23) + 1 = 41943041 (hand-derivable); the rest from
    // an independent Python implementation of the reference algorithm.
    #[test]
    fn xoshiro256pp_state_1_2_3_4_vector() {
        let mut r = Xoshiro256pp::from_state([1, 2, 3, 4]).unwrap();
        let got: Vec<u64> = (0..4).map(|_| r.next_u64()).collect();
        assert_eq!(got, [41943041, 58720359, 3588806011781223, 3591011842654386]);
    }

    #[test]
    fn seeding_through_splitmix_vector() {
        let r = Xoshiro256pp::from_seed(42);
        assert_eq!(r.state(), [0xbdd732262feb6e95, 0x28efe333b266f103, 0x47526757130f9f52, 0x581ce1ff0e4ae394]);
        let mut r = r;
        assert_eq!([r.next_u64(), r.next_u64(), r.next_u64()], [15021278609987233951, 5881210131331364753, 18149643915985481100]);
    }

    #[test]
    fn same_seed_same_stream_and_state_round_trips() {
        let (mut a, mut b) = (Xoshiro256pp::from_seed(7), Xoshiro256pp::from_seed(7));
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = Xoshiro256pp::from_state(a.state()).unwrap();
        assert_eq!(a.next_f64(), c.next_f64());
        assert!(Xoshiro256pp::from_state([0; 4]).is_err());
    }

    #[test]
    fn uniform_and_below_are_in_range_and_roughly_uniform() {
        let mut r = Xoshiro256pp::from_seed(1);
        let mut buckets = [0u32; 10];
        for _ in 0..100_000 {
            let x = r.next_f64();
            assert!((0.0..1.0).contains(&x));
            buckets[(x * 10.0) as usize] += 1;
        }
        // chi-square with 9 dof, 99.9% critical value 27.88
        let chi: f64 = buckets.iter().map(|&o| (o as f64 - 10_000.0).powi(2) / 10_000.0).sum();
        assert!(chi < 27.88, "chi2 {chi}");
        let mut seen = [false; 7];
        for _ in 0..1000 {
            seen[r.below(7) as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn normal_has_the_right_moments_and_zero_std_is_exact() {
        let mut r = Xoshiro256pp::from_seed(3);
        let n = 200_000;
        let xs: Vec<f64> = (0..n).map(|_| r.normal(-10.0, 2.0)).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!((mean + 10.0).abs() < 0.03, "{mean}");
        assert!((var - 4.0).abs() < 0.08, "{var}");
        assert_eq!(r.normal(5.5, 0.0), 5.5);
    }

    #[test]
    fn shuffle_is_a_permutation_and_reaches_every_position() {
        let mut r = Xoshiro256pp::from_seed(9);
        let mut first = [0u32; 4];
        for _ in 0..4000 {
            let mut v = [0, 1, 2, 3];
            r.shuffle(&mut v);
            let mut s = v;
            s.sort();
            assert_eq!(s, [0, 1, 2, 3]);
            first[v[0]] += 1;
        }
        assert!(first.iter().all(|&c| c > 800 && c < 1200), "{first:?}");
    }
}
