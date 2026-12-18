use taegeuk_bio_core::codec::{TaegeukBlock128, Trit, derive_row_key};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC_HEADER: &[u8; 8] = b"TGDNA001";

#[derive(Debug, Clone)]
pub struct TgdnaHeader {
    pub mode_flag: u8,
    pub total_trits: u64,
    pub total_blocks: u64,
    pub integrity_tag: u64,
}

pub fn convert_vcf_to_tgdna<P: AsRef<Path>>(
    vcf_path: P,
    out_path: P,
    master_key: u128,
) -> io::Result<TgdnaHeader> {
    let file = File::open(vcf_path)?;
    let reader = BufReader::new(file);

    let mut blocks: Vec<TaegeukBlock128> = Vec::new();
    let mut trit_buf = [Trit::Zero; 72];
    let mut buf_count: usize = 0;
    let mut total_trits: u64 = 0;
    let mut integrity_tag: u64 = 0;

    for line_res in reader.lines() {
        let line = line_res?;
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 {
            continue;
        }

        let gt_str = cols[9].split(':').next().unwrap_or("./.");
        let trit = match gt_str {
            "0/0" | "0|0" => Trit::Neg,
            "0/1" | "1/0" | "0|1" | "1|0" => Trit::Zero,
            "1/1" | "1|1" => Trit::Pos,
            _ => continue,
        };

        trit_buf[buf_count] = trit;
        buf_count += 1;
        total_trits += 1;

        if buf_count == 72 {
            let block_idx = blocks.len() as u64;
            let row_key = derive_row_key(master_key, block_idx);
            let enc_block = TaegeukBlock128::encode_and_encrypt(&trit_buf, row_key, false, 0b0001);

            integrity_tag ^= (enc_block.word as u64) ^ ((enc_block.word >> 64) as u64);
            blocks.push(enc_block);
            trit_buf = [Trit::Zero; 72];
            buf_count = 0;
        }
    }

    if buf_count > 0 {
        let block_idx = blocks.len() as u64;
        let row_key = derive_row_key(master_key, block_idx);
        let mut enc_block = TaegeukBlock128::encode_and_encrypt(&trit_buf, row_key, false, 0b0001);
        let valid_super_syms = ((buf_count + 8) / 9).saturating_sub(1) as u128;
        enc_block.word =
            (enc_block.word & !(0b111u128 << 124)) | ((valid_super_syms & 0b111) << 124);

        integrity_tag ^= (enc_block.word as u64) ^ ((enc_block.word >> 64) as u64);
        blocks.push(enc_block);
    }

    let header = TgdnaHeader {
        mode_flag: 0b0001,
        total_trits,
        total_blocks: blocks.len() as u64,
        integrity_tag,
    };

    write_tgdna_container(out_path, &header, &blocks)?;
    Ok(header)
}

fn write_tgdna_container<P: AsRef<Path>>(
    out_path: P,
    header: &TgdnaHeader,
    blocks: &[TaegeukBlock128],
) -> io::Result<()> {
    let file = File::create(out_path)?;
    let mut writer = BufWriter::new(file);

    writer.write_all(MAGIC_HEADER)?;
    writer.write_all(&[header.mode_flag])?;
    writer.write_all(&[0u8; 7])?;
    writer.write_all(&header.total_trits.to_le_bytes())?;
    writer.write_all(&header.total_blocks.to_le_bytes())?;
    writer.write_all(&header.integrity_tag.to_le_bytes())?;

    for blk in blocks {
        writer.write_all(&blk.word.to_le_bytes())?;
    }
    writer.flush()
}

pub fn load_and_verify_tgdna<P: AsRef<Path>>(
    in_path: P,
) -> io::Result<(TgdnaHeader, Vec<TaegeukBlock128>)> {
    let file = File::open(in_path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != MAGIC_HEADER {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "유효하지 않은 TGDNA 포맷",
        ));
    }

    let mut meta = [0u8; 8];
    reader.read_exact(&mut meta)?;
    let mode_flag = meta[0];

    let mut u64_buf = [0u8; 8];
    reader.read_exact(&mut u64_buf)?;
    let total_trits = u64::from_le_bytes(u64_buf);

    reader.read_exact(&mut u64_buf)?;
    let total_blocks = u64::from_le_bytes(u64_buf);

    reader.read_exact(&mut u64_buf)?;
    let expected_tag = u64::from_le_bytes(u64_buf);

    let mut blocks = Vec::with_capacity(total_blocks as usize);
    let mut calc_tag: u64 = 0;
    let mut u128_buf = [0u8; 16];

    for _ in 0..total_blocks {
        reader.read_exact(&mut u128_buf)?;
        let word = u128::from_le_bytes(u128_buf);
        calc_tag ^= (word as u64) ^ ((word >> 64) as u64);
        blocks.push(TaegeukBlock128 { word });
    }

    if calc_tag != expected_tag {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "무결성 태그 불일치",
        ));
    }

    Ok((
        TgdnaHeader {
            mode_flag,
            total_trits,
            total_blocks,
            integrity_tag: expected_tag,
        },
        blocks,
    ))
}
