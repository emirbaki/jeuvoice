//! Python's `random.Random(0)` as far as the manifest needs it: `shuffle`.
//!
//! The engine shuffles the manifest rows with `random.Random(0)` and then cuts the dev rows
//! from the front. The order is part of the data the trainer sees, so the port repeats the
//! Mersenne Twister and CPython's seeding instead of using a different generator.
//! `random_seed` turns the integer 0 into the one-word key `[0]` and calls `init_by_array`.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7fff_ffff;

/// A Mersenne Twister seeded as CPython seeds it from an integer.
pub struct Mt19937 {
    mt: [u32; N],
    index: usize,
}

impl Mt19937 {
    /// `random.Random(seed)` for a small `seed`: `init_by_array` over the little-endian
    /// 32-bit words of the absolute value, and one zero word when the value is zero.
    pub fn new(seed: u64) -> Self {
        let mut key: Vec<u32> = Vec::new();
        let mut v = seed;
        loop {
            key.push((v & 0xffff_ffff) as u32);
            v >>= 32;
            if v == 0 {
                break;
            }
        }
        let mut me = Self { mt: [0; N], index: N };
        me.init_by_array(&key);
        me
    }

    /// CPython's `init_by_array`.
    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19650218);
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = N.max(key.len());
        while k > 0 {
            self.mt[i] = (self.mt[i] ^ ((self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        let mut k = N - 1;
        while k > 0 {
            self.mt[i] = (self.mt[i] ^ ((self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1_566_083_941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        self.mt[0] = UPPER;
        self.index = N;
    }

    /// CPython's `init_genrand`.
    fn init_genrand(&mut self, seed: u32) {
        self.mt[0] = seed;
        for i in 1..N {
            self.mt[i] = (1_812_433_253u32.wrapping_mul(self.mt[i - 1] ^ (self.mt[i - 1] >> 30))).wrapping_add(i as u32);
        }
        self.index = N;
    }

    /// One 32-bit word, with the twist when the state is used up.
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn twist(&mut self) {
        for kk in 0..N {
            let y = (self.mt[kk] & UPPER) | (self.mt[(kk + 1) % N] & LOWER);
            let mut mag = y >> 1;
            if y & 1 != 0 {
                mag ^= MATRIX_A;
            }
            self.mt[kk] = self.mt[(kk + M) % N] ^ mag;
        }
        self.index = 0;
    }

    /// CPython's `getrandbits(k)` for `1 <= k <= 32`: the top `k` bits of one word.
    fn getrandbits(&mut self, k: u32) -> u64 {
        debug_assert!(k <= 32);
        (self.next_u32() >> (32 - k)) as u64
    }

    /// CPython's `_randbelow(n)`.
    pub fn below(&mut self, n: u64) -> u64 {
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// `random.shuffle`: the Fisher-Yates walk from the end.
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

    #[test]
    fn seeding_zero_repeats_pythons_shuffle() {
        // Python: random.Random(0).shuffle(["c1", "c1-x2", "c2", "c3"]).
        let mut v = ["c1", "c1-x2", "c2", "c3"];
        Mt19937::new(0).shuffle(&mut v);
        assert_eq!(v, ["c2", "c1", "c1-x2", "c3"]);

        let mut v: Vec<u32> = (0..8).collect();
        Mt19937::new(0).shuffle(&mut v);
        assert_eq!(v, [4, 1, 5, 2, 0, 3, 7, 6]);
    }

    #[test]
    fn one_word_is_enough() {
        let mut r = Mt19937::new(0);
        assert_eq!(r.getrandbits(32), 3626764237);
    }

    #[test]
    fn below_stays_under_the_bound() {
        let mut r = Mt19937::new(0);
        for n in 1..50u64 {
            for _ in 0..50 {
                assert!(r.below(n) < n);
            }
        }
    }
}
