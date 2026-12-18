// font install: https://github.com/aijungeum/font-aijungeum/tree/main/_output
// src/aje_pua.rs
pub const PUA_A_START: u32 = 0xF0000;
pub const PUA_A_LIMIT: u32 = 0xF7FFF;
pub const PUA_B_START: u32 = 0x100000;
pub const PUA_B_LIMIT: u32 = 0x107FFF;
pub const JUMP_THRESHOLD: u32 = 0x8000;
pub const BASE27_PUA_START: u32 = 0xE200;

#[inline(always)]
pub fn encode_aje_pua_u16(w: u16) -> char {
    let val = w as u32;
    let codepoint = if val < JUMP_THRESHOLD {
        PUA_A_START + val
    } else {
        PUA_B_START + (val - JUMP_THRESHOLD)
    };
    char::from_u32(codepoint).unwrap_or('\u{FFFD}')
}

#[inline(always)]
pub fn decode_aje_pua_u16(ch: char) -> Option<u16> {
    let cp = ch as u32;
    if (PUA_A_START..=PUA_A_LIMIT).contains(&cp) {
        Some((cp - PUA_A_START) as u16)
    } else if (PUA_B_START..=PUA_B_LIMIT).contains(&cp) {
        Some((cp - PUA_B_START + JUMP_THRESHOLD) as u16)
    } else {
        None
    }
}

pub fn encode_17_char_aje_digest(digest_words: [u64; 4]) -> (String, String) {
    let mut words = [0u16; 16];
    for i in 0..4 {
        words[i * 4] = (digest_words[i] & 0xFFFF) as u16;
        words[i * 4 + 1] = ((digest_words[i] >> 16) & 0xFFFF) as u16;
        words[i * 4 + 2] = ((digest_words[i] >> 32) & 0xFFFF) as u16;
        words[i * 4 + 3] = ((digest_words[i] >> 48) & 0xFFFF) as u16;
    }

    let mut digest_17 = String::with_capacity(17 * 4);
    let mut codepoints = Vec::with_capacity(17);
    let mut parity_acc: u32 = 0;

    for &w in &words {
        parity_acc = parity_acc.wrapping_add(w as u32);
        let ch = encode_aje_pua_u16(w);
        digest_17.push(ch);
        codepoints.push(format!("U+{:X}", ch as u32));
    }

    let parity_idx = parity_acc % 27;
    let parity_ch = char::from_u32(BASE27_PUA_START + parity_idx).unwrap_or('\u{FFFD}');
    digest_17.push(parity_ch);
    codepoints.push(format!("U+{:X}", parity_ch as u32));

    (digest_17, codepoints.join(" "))
}

pub fn verify_and_decode_17_char_digest(digest_17: &str) -> Result<String, &'static str> {
    let chars: Vec<char> = digest_17.chars().collect();
    if chars.len() != 17 {
        return Err("서명 길이가 17글자가 아닙니다.");
    }

    let mut words = [0u16; 16];
    let mut parity_acc: u32 = 0;

    for i in 0..16 {
        let w = decode_aje_pua_u16(chars[i]).ok_or("유효하지 않은 AiJungEum PUA A/B 코드포인트")?;
        words[i] = w;
        parity_acc = parity_acc.wrapping_add(w as u32);
    }

    let parity_cp = chars[16] as u32;
    if !(BASE27_PUA_START..BASE27_PUA_START + 27).contains(&parity_cp) {
        return Err("유효하지 않은 Base-27 PUA 패리티 문자");
    }
    if (parity_cp - BASE27_PUA_START) != (parity_acc % 27) {
        return Err("Base-27 패리티 무결성 검증 실패");
    }

    let mut d = [0u64; 4];
    for i in 0..4 {
        d[i] = (words[i * 4] as u64)
            | ((words[i * 4 + 1] as u64) << 16)
            | ((words[i * 4 + 2] as u64) << 32)
            | ((words[i * 4 + 3] as u64) << 48);
    }

    Ok(format!(
        "{:016X}{:016X}{:016X}{:016X}",
        d[0], d[1], d[2], d[3]
    ))
}
