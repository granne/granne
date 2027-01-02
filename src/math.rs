#[cfg(feature = "blas")]
use blas;

#[cfg(not(feature = "blas"))]
pub fn dot_product_f32(x: &[f32], y: &[f32]) -> f32 {
    // optimized code to compute the dot product for systems supporting avx2
    // with fallback for other systems

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_product_avx2(x: &[f32], y: &[f32]) -> f32 {
        // this function will be inlined and take advantage of avx2 auto-vectorization
        dot_product_fallback(x, y)
    }

    #[inline(always)]
    fn dot_product_fallback(x: &[f32], y: &[f32]) -> f32 {
        const CHUNK_SIZE: usize = 32;
        let mut chunk = [0.0f32; CHUNK_SIZE];

        for (a, b) in x.chunks_exact(CHUNK_SIZE).zip(y.chunks_exact(CHUNK_SIZE)) {
            for i in 0..CHUNK_SIZE {
                chunk[i] = a[i].mul_add(b[i], chunk[i]);
            }
        }

        let mut r = 0.0f32;
        for i in 0..CHUNK_SIZE {
            r += chunk[i];
        }

        for (ai, bi) in x
            .chunks_exact(CHUNK_SIZE)
            .remainder()
            .iter()
            .zip(y.chunks_exact(CHUNK_SIZE).remainder())
        {
            r = ai.mul_add(*bi, r);
        }

        r
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_product_avx2(x, y) };
        }
    }

    dot_product_fallback(x, y)
}

#[cfg(feature = "blas")]
pub fn dot_product_f32(x: &[f32], y: &[f32]) -> f32 {
    unsafe { blas::sdot(x.len() as i32, x, 1, y, 1) }
}

pub fn dot_product_and_squared_norms_i8(x: &[i8], y: &[i8]) -> (i32, i32, i32) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn compute_r_dx_dy_avx2(x: &[i8], y: &[i8]) -> (i32, i32, i32) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        #[inline(always)]
        unsafe fn hsum_i32x4(v: __m128i) -> i32 {
            let hi64 = _mm_unpackhi_epi64(v, v);
            let sum64 = _mm_add_epi32(v, hi64);
            let hi32 = _mm_shuffle_epi32(sum64, 0x01);
            _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
        }

        let len = x.len().min(y.len());
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_ptr();
        let mut i = 0usize;

        // Each i8 product fits in i16 ([-16256, 16384]), and vpmaddwd sums adjacent
        // pairs into exact i32 lanes ([-32512, 32768]) without intermediate overflow.
        let mut acc_r = _mm256_setzero_si256();
        let mut acc_dx = _mm256_setzero_si256();
        let mut acc_dy = _mm256_setzero_si256();

        while i + 16 <= len {
            let xv = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_ptr.add(i) as *const __m128i));
            let yv = _mm256_cvtepi8_epi16(_mm_loadu_si128(y_ptr.add(i) as *const __m128i));

            acc_r = _mm256_add_epi32(acc_r, _mm256_madd_epi16(xv, yv));
            acc_dx = _mm256_add_epi32(acc_dx, _mm256_madd_epi16(xv, xv));
            acc_dy = _mm256_add_epi32(acc_dy, _mm256_madd_epi16(yv, yv));

            i += 16;
        }

        let mut sum_r = _mm_add_epi32(_mm256_castsi256_si128(acc_r), _mm256_extracti128_si256(acc_r, 1));
        let mut sum_dx = _mm_add_epi32(_mm256_castsi256_si128(acc_dx), _mm256_extracti128_si256(acc_dx, 1));
        let mut sum_dy = _mm_add_epi32(_mm256_castsi256_si128(acc_dy), _mm256_extracti128_si256(acc_dy, 1));

        if i + 8 <= len {
            let xv = _mm_cvtepi8_epi16(_mm_loadl_epi64(x_ptr.add(i) as *const __m128i));
            let yv = _mm_cvtepi8_epi16(_mm_loadl_epi64(y_ptr.add(i) as *const __m128i));

            sum_r = _mm_add_epi32(sum_r, _mm_madd_epi16(xv, yv));
            sum_dx = _mm_add_epi32(sum_dx, _mm_madd_epi16(xv, xv));
            sum_dy = _mm_add_epi32(sum_dy, _mm_madd_epi16(yv, yv));

            i += 8;
        }

        let mut r = hsum_i32x4(sum_r);
        let mut dx = hsum_i32x4(sum_dx);
        let mut dy = hsum_i32x4(sum_dy);

        while i < len {
            let xi = i32::from(*x_ptr.add(i));
            let yi = i32::from(*y_ptr.add(i));
            r += xi * yi;
            dx += xi * xi;
            dy += yi * yi;
            i += 1;
        }

        (r, dx, dy)
    }

    #[inline(always)]
    fn compute_r_dx_dy_fallback(x: &[i8], y: &[i8]) -> (i32, i32, i32) {
        let mut r = 0i32;
        let mut dx = 0i32;
        let mut dy = 0i32;

        for (xi, yi) in x.iter().map(|&xi| i32::from(xi)).zip(y.iter().map(|&yi| i32::from(yi))) {
            r += xi * yi;
            dx += xi * xi;
            dy += yi * yi;
        }

        (r, dx, dy)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if x.len().min(y.len()) >= 8 && is_x86_feature_detected!("avx2") {
            return unsafe { compute_r_dx_dy_avx2(x, y) };
        }
    }

    compute_r_dx_dy_fallback(x, y)
}

#[cfg(not(feature = "blas"))]
pub fn sum_into_f32(x: &mut [f32], y: &[f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_into_avx2(x: &mut [f32], y: &[f32]) {
        sum_into_fallback(x, y)
    }

    #[inline(always)]
    fn sum_into_fallback(x: &mut [f32], y: &[f32]) {
        assert_eq!(x.len(), y.len());

        for i in 0..x.len() {
            x[i] += y[i];
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { sum_into_avx2(x, y) };
        }
    }

    sum_into_fallback(x, y)
}

#[cfg(feature = "blas")]
pub fn sum_into_f32(x: &mut [f32], y: &[f32]) {
    unsafe { blas::saxpy(x.len() as i32, 1f32, y, 1, x, 1) };
}

#[cfg(not(feature = "blas"))]
pub fn normalize_f32(x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn normalize_avx2(x: &mut [f32]) {
        normalize_fallback(x)
    }

    #[inline(always)]
    fn normalize_fallback(x: &mut [f32]) {
        let norm = dot_product_f32(x, x).sqrt();

        if norm > 0.0 {
            for i in 0..x.len() {
                x[i] /= norm;
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { normalize_avx2(x) };
        }
    }

    normalize_fallback(x)
}

#[cfg(feature = "blas")]
pub fn normalize_f32(x: &mut [f32]) {
    let n = x.len() as i32;
    let norm = unsafe { blas::snrm2(n, x, 1) };
    if norm > 0.0 {
        unsafe { blas::sscal(n, 1.0 / norm, x, 1) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helper;

    #[test]
    fn sum() {
        for i in 1..101 {
            let mut x: Vec<f32> = test_helper::random_floats().take(i).collect();
            let y: Vec<f32> = test_helper::random_floats().take(i).collect();

            let mut expected = x.clone();
            for (i, xi) in expected.iter_mut().enumerate() {
                *xi += y[i];
            }

            sum_into_f32(&mut x, &y);

            assert_eq!(expected, x);
        }
    }

    #[test]
    fn dot_product() {
        for i in 1..101 {
            let x: Vec<f32> = test_helper::random_floats().take(i).collect();
            let y: Vec<f32> = test_helper::random_floats().take(i).collect();

            let mut expected = 0.0f32;
            for i in 0..i {
                expected += x[i] * y[i];
            }

            assert!((expected - dot_product_f32(&x, &y)).abs() < 0.000001f32);
        }
    }

    #[test]
    fn dot_product_and_squared_norms_i8_matches_reference() {
        fn ref_i64(x: &[i8], y: &[i8]) -> (i32, i32, i32) {
            let (mut r, mut dx, mut dy) = (0i64, 0i64, 0i64);
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                let (xi, yi) = (i64::from(xi), i64::from(yi));
                r += xi * yi;
                dx += xi * xi;
                dy += yi * yi;
            }
            (r as i32, dx as i32, dy as i32)
        }

        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_i8 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xff) as i8
        };

        let mut dims: Vec<usize> = (0..=130).collect();
        dims.extend_from_slice(&[200, 255, 256, 257, 300, 512]);

        for d in dims {
            let rx: Vec<i8> = (0..d).map(|_| next_i8()).collect();
            let ry: Vec<i8> = (0..d).map(|_| next_i8()).collect();
            assert_eq!(dot_product_and_squared_norms_i8(&rx, &ry), ref_i64(&rx, &ry));

            // Boundary cases including i8::MIN (-128), i8::MAX (127), and zeros.
            let mins = vec![-128i8; d];
            let maxs = vec![127i8; d];
            let zeros = vec![0i8; d];
            assert_eq!(dot_product_and_squared_norms_i8(&mins, &mins), ref_i64(&mins, &mins));
            assert_eq!(dot_product_and_squared_norms_i8(&mins, &maxs), ref_i64(&mins, &maxs));
            assert_eq!(dot_product_and_squared_norms_i8(&maxs, &maxs), ref_i64(&maxs, &maxs));
            assert_eq!(dot_product_and_squared_norms_i8(&zeros, &mins), ref_i64(&zeros, &mins));
        }

        // Mismatched slice lengths must match zip truncation.
        let a: Vec<i8> = (0..37).map(|i| (i * 7 - 120) as i8).collect();
        let b: Vec<i8> = (0..19).map(|i| (100 - i * 11) as i8).collect();
        assert_eq!(dot_product_and_squared_norms_i8(&a, &b), ref_i64(&a, &b));
        assert_eq!(dot_product_and_squared_norms_i8(&b, &a), ref_i64(&b, &a));
    }
}
