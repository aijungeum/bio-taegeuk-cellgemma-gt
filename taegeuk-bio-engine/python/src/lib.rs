//! Python 바인딩 — C ABI (cdylib "taegeuk_bio_engine")
//!
//! 노출 함수:
//!   tbe_version() -> *const c_char
//!   tbe_smiles_to_trits(smiles_ptr, len, out72: *mut i8) -> i32 (0=성공)
//!   tbe_score_batch(smiles_json_ptr, len, out_fitness: *mut i32, out_effect: *mut i32, cap) -> i32
//!   tbe_free_cstring(ptr)
//!
//! 설계 원칙: C ABI 경계는 최소(3함수)·배치 중심·할당 해제는 호출자 책임 명시.
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

use rayon::prelude::*;

use taegeuk_bio_core::smiles_mapper::{smiles_to_72trits_center, smiles_to_72trits};

/// 엔진 버전 문자열 (정적 — 해제 불필요)
#[no_mangle]
pub extern "C" fn tbe_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// SMILES → 72트릿 (+1/0/−1, i8 배열 72개). center_case=2(기본, C9 축소 인코딩).
/// 반환 0=성공, 1=파싱 실패, 2=NULL 포인터.
#[no_mangle]
pub extern "C" fn tbe_smiles_to_trits(
    smiles_ptr: *const c_char,
    center_case: c_int,
    out72: *mut i8,
) -> c_int {
    if smiles_ptr.is_null() || out72.is_null() {
        return 2;
    }
    let s = unsafe { CStr::from_ptr(smiles_ptr) }.to_string_lossy();
    let trits = smiles_to_72trits_center(&s, center_case as u8);
    let out = unsafe { std::slice::from_raw_parts_mut(out72, 72) };
    for (i, t) in trits.iter().enumerate() {
        out[i] = match t {
            taegeuk_bio_core::Trit::Pos => 1,
            taegeuk_bio_core::Trit::Zero => 0,
            taegeuk_bio_core::Trit::Neg => -1,
        };
    }
    0
}

/// 배치 채점 — 개행으로 구분된 SMILES 블록을 파싱해 fitness·effect 채널 동시 산출.
/// out_fitness/out_effect는 호출자가 n개 int32 버퍼를 준비.
/// 반환 0=성공, 2=NULL 포인터. 채점은 decode_cells와 동일 규칙:
///   fitness = 팔(on−off+admet, centroid variant), effect = tristate(경보→−arm, drug_like→+arm, 0)
#[no_mangle]
pub extern "C" fn tbe_score_batch(
    blob_ptr: *const c_char,
    blob_len: usize,
    out_fitness: *mut i32,
    out_effect: *mut i32,
    n: usize,
) -> c_int {
    if blob_ptr.is_null() || (n > 0 && (out_fitness.is_null() || out_effect.is_null())) {
        return 2;
    }
    let blob = unsafe { std::slice::from_raw_parts(blob_ptr as *const u8, blob_len) };
    let text = std::str::from_utf8(blob).unwrap_or("");
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("smiles"))
        .take(n)
        .collect();

    // 가중치: core 내장(no_toxic 팔 + centroid fitness) — decode_cells.py와 동일 규칙.
    // w는 compat_shim이 아니라 core의 가중치 합성 함수를 써야 하나, 현 단계에서는
    // decode_cells가 덤프한 _w_no_toxic.tsv/_w_centroid.tsv와 동일한 내장 상수를 사용한다.
    // (데이터셋별 가중치 파일 주입은 --weights 경로 API로 확장 예정 — sub_가중치)
    let arm_nt = taegeuk_bio_core::built_in::no_toxic_arm();
    let w_cen = taegeuk_bio_core::built_in::centroid_weights();

    let scored: Vec<(i32, i32)> = lines
        .par_iter()
        .map(|s| {
            let trits = smiles_to_72trits_center(s, 2);
            let t: Vec<i32> = trits
                .iter()
                .map(|t| match t {
                    taegeuk_bio_core::Trit::Pos => 1,
                    taegeuk_bio_core::Trit::Zero => 0,
                    taegeuk_bio_core::Trit::Neg => -1,
                })
                .collect();
            let mut on = 0i32;
            let mut off = 0i32;
            let mut ad = 0i32;
            for i in 0..72 {
                let tv = t[i];
                on += w_cen.on[i] as i32 * tv;
                off += w_cen.off[i] as i32 * tv;
                ad += w_cen.admet[i] as i32 * tv;
            }
            let fitness = on - off + ad;
            let alert = (60..72).any(|i| t[i] < 0);
            let dlike = t[60] > 0;
            let arm: i32 = (0..60).map(|i| arm_nt[i] * t[i]).sum();
            let effect = if alert {
                -arm
            } else if dlike {
                arm
            } else {
                0
            };
            (fitness, effect)
        })
        .collect();

    let out_f = unsafe { std::slice::from_raw_parts_mut(out_fitness, n) };
    let out_e = unsafe { std::slice::from_raw_parts_mut(out_effect, n) };
    for (i, (f, e)) in scored.into_iter().enumerate() {
        out_f[i] = f;
        out_e[i] = e;
    }
    0
}

/// 호출자가 할당한 CString 해제 (tbe_version은 정적이라 불필요 — 범용 제공)
#[no_mangle]
pub extern "C" fn tbe_free_cstring(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe { drop(CString::from_raw(ptr)) };
    }
}