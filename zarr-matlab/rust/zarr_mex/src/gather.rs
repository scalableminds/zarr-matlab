// Gather a region of a column-major (MATLAB) buffer into a dense row-major
// (C-order) buffer, as zarrs encodes chunks from.
//
// Writes hand each chunk to zarrs in C order. zarrs can gather chunks from an
// F-order buffer itself (`ElementOrder::F`), but for a transposing copy it
// walks the elements one at a time; for a uint8 shard that is one bounds-
// checked single-byte copy per element, which made shard-aligned slab writes
// up to ~1.9x slower than gathering here.
//
// The kernel tiles the source's fastest axis (the first one, in F order)
// against the destination's fastest axis (the last one, in C order), so both
// the reads and the writes of each tile stay within a few cache lines. The
// remaining axes are walked by an odometer. Axes of extent 1 are dropped first,
// so e.g. a single XY slice still tiles its two non-trivial axes.

use std::slice;

// Tile extents (in elements) along the source-fastest and destination-fastest
// axes.
const TILE_SRC: usize = 64;
const TILE_DST: usize = 16;

/// Copy the region `start .. start + shape` of `src`, a dense F-order array of
/// `src_shape` with elements of `elem_size` bytes, into a new C-order buffer.
pub fn gather_f_to_c(
    src: &[u8],
    src_shape: &[u64],
    start: &[u64],
    shape: &[u64],
    elem_size: usize,
) -> Vec<u8> {
    let ndim = src_shape.len();
    assert!(start.len() == ndim && shape.len() == ndim);
    let num_elements: usize = shape.iter().product::<u64>() as usize;
    let mut dst = vec![0u8; num_elements * elem_size];
    if num_elements == 0 {
        return dst;
    }

    // F-order strides of the source and the element offset of `start`.
    let mut src_strides = Vec::with_capacity(ndim);
    let mut stride = 1u64;
    for &extent in src_shape {
        src_strides.push(stride);
        stride *= extent;
    }
    let offset: u64 = std::iter::zip(start, &src_strides).map(|(s, st)| s * st).sum();

    // Every element read lies within `src`; this makes the unchecked copies in
    // the kernel sound.
    let last_index = offset
        + std::iter::zip(shape, &src_strides)
            .map(|(&n, &st)| (n - 1) * st)
            .sum::<u64>();
    assert!(
        std::iter::zip(start, shape).zip(src_shape).all(|((&s, &n), &e)| s + n <= e)
            && ((last_index + 1) as usize) * elem_size <= src.len(),
        "gather region out of bounds"
    );

    // Drop axes of extent 1: they move no data and would defeat the tiling.
    let (shape, src_strides): (Vec<usize>, Vec<usize>) = std::iter::zip(shape, &src_strides)
        .filter(|(&n, _)| n > 1)
        .map(|(&n, &st)| (n as usize, st as usize))
        .unzip();

    let src = &src[offset as usize * elem_size..];
    match elem_size {
        1 => gather::<1>(as_elements(src), as_elements_mut(&mut dst), &shape, &src_strides),
        2 => gather::<2>(as_elements(src), as_elements_mut(&mut dst), &shape, &src_strides),
        4 => gather::<4>(as_elements(src), as_elements_mut(&mut dst), &shape, &src_strides),
        8 => gather::<8>(as_elements(src), as_elements_mut(&mut dst), &shape, &src_strides),
        16 => gather::<16>(as_elements(src), as_elements_mut(&mut dst), &shape, &src_strides),
        _ => panic!("unsupported element size {}", elem_size),
    }
    dst
}

// Reinterpret a byte slice as a slice of `N`-byte elements. Sound because
// `[u8; N]` has alignment 1, and the trailing partial element (if any) is
// dropped.
fn as_elements<const N: usize>(buf: &[u8]) -> &[[u8; N]] {
    unsafe { slice::from_raw_parts(buf.as_ptr() as *const [u8; N], buf.len() / N) }
}
fn as_elements_mut<const N: usize>(buf: &mut [u8]) -> &mut [[u8; N]] {
    unsafe { slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut [u8; N], buf.len() / N) }
}

// `shape` has no axes of extent 1, `dst` holds exactly its elements, and every
// source index reached through `src_strides` is in bounds (checked by the
// caller).
fn gather<const N: usize>(src: &[[u8; N]], dst: &mut [[u8; N]], shape: &[usize], src_strides: &[usize]) {
    let ndim = shape.len();
    if ndim == 0 {
        dst[0] = src[0];
        return;
    }
    if ndim == 1 {
        for (i, d) in dst.iter_mut().enumerate() {
            *d = src[i * src_strides[0]];
        }
        return;
    }

    // C-order strides of the destination.
    let mut dst_strides = vec![1usize; ndim];
    for i in (0..ndim - 1).rev() {
        dst_strides[i] = dst_strides[i + 1] * shape[i + 1];
    }

    // Tile axis 0 (source-fastest) against the last axis (destination-
    // fastest); walk the axes in between with an odometer.
    let last = ndim - 1;
    let (n0, nl) = (shape[0], shape[last]);
    let (s0, sl) = (src_strides[0], src_strides[last]);
    let d0 = dst_strides[0];
    let middle = 1..last;
    let mut idx = vec![0usize; ndim];
    let (mut s_base, mut d_base) = (0usize, 0usize);
    loop {
        let mut i0 = 0;
        while i0 < n0 {
            let i0_end = (i0 + TILE_SRC).min(n0);
            let mut il = 0;
            while il < nl {
                let il_end = (il + TILE_DST).min(nl);
                for l in il..il_end {
                    let mut s = s_base + l * sl + i0 * s0;
                    let mut d = d_base + l + i0 * d0;
                    for _ in i0..i0_end {
                        unsafe {
                            *dst.get_unchecked_mut(d) = *src.get_unchecked(s);
                        }
                        s += s0;
                        d += d0;
                    }
                }
                il = il_end;
            }
            i0 = i0_end;
        }

        // Advance the odometer over the middle axes (innermost last).
        let mut k = middle.end;
        loop {
            if k == middle.start {
                return;
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < shape[k] {
                s_base += src_strides[k];
                d_base += dst_strides[k];
                break;
            }
            idx[k] = 0;
            s_base -= src_strides[k] * (shape[k] - 1);
            d_base -= dst_strides[k] * (shape[k] - 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference: element-by-element gather in C order of the region.
    fn reference(src: &[u8], src_shape: &[u64], start: &[u64], shape: &[u64], es: usize) -> Vec<u8> {
        let ndim = shape.len();
        let n: u64 = shape.iter().product();
        let mut out = Vec::with_capacity(n as usize * es);
        let mut idx = vec![0u64; ndim];
        for _ in 0..n {
            let mut lin = 0u64;
            let mut stride = 1u64;
            for d in 0..ndim {
                lin += (start[d] + idx[d]) * stride;
                stride *= src_shape[d];
            }
            let lin = lin as usize * es;
            out.extend_from_slice(&src[lin..lin + es]);
            for d in (0..ndim).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    #[test]
    fn matches_reference() {
        let cases: &[(&[u64], &[u64], &[u64])] = &[
            (&[7], &[2], &[4]),
            (&[5, 3], &[0, 0], &[5, 3]),
            (&[130, 70], &[3, 1], &[100, 40]),
            (&[37, 29, 21], &[1, 2, 3], &[35, 20, 17]),
            (&[37, 29, 21], &[0, 0, 4], &[37, 29, 1]),
            (&[37, 29, 21], &[5, 0, 0], &[1, 29, 21]),
            (&[37, 29, 21], &[5, 7, 0], &[1, 1, 21]),
            (&[37, 29, 21], &[5, 7, 9], &[1, 1, 1]),
            (&[9, 8, 7, 6], &[1, 2, 0, 1], &[8, 3, 7, 4]),
            (&[9, 8, 7, 6], &[0, 0, 0, 0], &[9, 8, 7, 6]),
            (&[9, 8, 7, 6], &[0, 0, 0, 0], &[0, 8, 7, 6]),
        ];
        for es in [1usize, 2, 4, 8, 16] {
            for &(src_shape, start, shape) in cases {
                let len = src_shape.iter().product::<u64>() as usize * es;
                let src: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
                assert_eq!(
                    gather_f_to_c(&src, src_shape, start, shape, es),
                    reference(&src, src_shape, start, shape, es),
                    "src_shape {:?} start {:?} shape {:?} elem {}",
                    src_shape,
                    start,
                    shape,
                    es
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn rejects_out_of_bounds_region() {
        gather_f_to_c(&[0u8; 12], &[3, 4], &[1, 1], &[3, 3], 1);
    }
}
