//! The safetensors reader and the f16/bf16 load-time numerics — the bytes-to-tensors seam.

use apeiron::map::hashtrinity::Table;

// ── tiny scanners (no serde): config.json fields + the safetensors header ──────────────────────

pub fn json_num(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let i = s.find(&pat)?;
    let rest = &s[i + pat.len()..];
    let j = rest.find(':')?;
    let v: String = rest[j + 1..]
        .trim_start()
        .chars()
        .take_while(|c| {
            c.is_ascii_digit() || *c == '-' || *c == '.' || *c == 'e' || *c == 'E' || *c == '+'
        })
        .collect();
    v.parse().ok()
}

pub fn json_bool(s: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let i = s.find(&pat)?;
    let rest = s[i + pat.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    Some(rest.starts_with("true"))
}

/// A string field (`"scoring_func": "sigmoid"`). Same scanner shape as [`json_num`]/[`json_bool`];
/// returns `None` when the key is absent OR its value is not a string, so a numeric key never
/// comes back as a bare token.
pub fn json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let i = s.find(&pat)?;
    let rest = s[i + pat.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    let body = rest.strip_prefix('"')?;
    let end = body.find('"')?;
    Some(body[..end].to_string())
}

/// One tensor record from the safetensors header: dtype, shape, byte range in the data blob.
pub struct TRec {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub off: (usize, usize),
}

/// Parse a safetensors file: 8-byte LE header length, JSON header, then the data blob. Returns
/// the records collected straight into the map face (`Table<name → TRec>`) + the blob offset.
pub fn parse_safetensors(bytes: &[u8]) -> (Table<String, TRec>, usize) {
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[8..8 + hlen]).expect("safetensors header utf8");
    let mut recs: Vec<(String, TRec)> = Vec::new();
    let b = header.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'"' {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < b.len() && b[j] != b'"' {
            j += if b[j] == b'\\' { 2 } else { 1 };
        }
        let key = header[i + 1..j].to_string();
        let mut k = j + 1;
        while k < b.len() && b[k] != b'{' {
            k += 1;
        }
        let mut depth = 0i32;
        let mut e = k;
        while e < b.len() {
            if b[e] == b'{' {
                depth += 1;
            } else if b[e] == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            e += 1;
        }
        let obj = &header[k..=e.min(header.len() - 1)];
        if key != "__metadata__" {
            let dtype = obj
                .find("\"dtype\"")
                .and_then(|d| obj[d..].find(':').map(|c| d + c + 1))
                .map(|st| {
                    obj[st..]
                        .trim_start()
                        .trim_start_matches('"')
                        .chars()
                        .take_while(|c| *c != '"')
                        .collect::<String>()
                })
                .unwrap_or_default();
            let nums = |tag: &str| -> Vec<usize> {
                obj.find(tag)
                    .and_then(|d| {
                        let rest = &obj[d..];
                        let a = rest.find('[')?;
                        let z = rest.find(']')?;
                        Some(
                            rest[a + 1..z]
                                .split(',')
                                .filter_map(|t| t.trim().parse().ok())
                                .collect(),
                        )
                    })
                    .unwrap_or_default()
            };
            let shape = nums("\"shape\"");
            let offs = nums("\"data_offsets\"");
            if offs.len() == 2 {
                recs.push((
                    key,
                    TRec {
                        dtype,
                        shape,
                        off: (offs[0], offs[1]),
                    },
                ));
            }
        }
        i = e + 1;
    }
    (recs.into_iter().collect::<Table<String, TRec>>(), 8 + hlen)
}

// ── f16/bf16 numerics (the load-time carrier conversion) ────────────────────────────────────────

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | u16::from(m != 0);
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return s | 0x7c00;
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return s;
        }
        (m | 0x80_0000, (13 + 1 - e16) as u32)
    } else {
        (m, 13u32)
    };
    let base = if e16 <= 0 { 0u32 } else { (e16 as u32) << 10 };
    let kept = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && kept & 1 == 1);
    s | ((base | (kept & 0x3ff)) + u32::from(round_up)) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    if e == 0 {
        let v = m as f32 * (-24f32).exp2();
        if s == 1 {
            -v
        } else {
            v
        }
    } else if e == 31 {
        if m == 0 {
            f32::INFINITY * if s == 1 { -1.0 } else { 1.0 }
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
    }
}

pub fn f32_vec(t: &[u16]) -> Vec<f32> {
    t.iter().map(|&h| bf16_to_f32(h)).collect()
}
