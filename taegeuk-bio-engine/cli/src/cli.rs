use std::env;

#[derive(Clone, Debug)]
pub struct CliConfig {
    pub vcf_path: String,
    pub ref_fasta_path: String,
    pub sample_fasta_path: String,
    pub pdb_path: Option<String>,
    pub out_prefix: String,
    pub pop_size: usize,
    pub generations: usize,
    pub top_k: usize,
    // CellGemma MLX 폐루프 브릿지 전용 옵션
    pub cg_in_path: Option<String>,
    pub cg_out_path: Option<String>,
    pub gpu_ratio: usize,
    // 연구 계측(감사용): 최종 세대 풀에서 균등 무작위 표본을 덤프한다. 알고리즘 무변경.
    pub dump_sample: Option<usize>,
    pub dump_seed: u64,
    pub dump_path: Option<String>,
    // 연구 재현성: master_key(세션 키) 주입. 미지정 시 기존 상수 사용.
    pub seed: Option<u128>,
    // 진화 난수 salt — 탐색 궤적 자체를 바꾼다(3시드 반복 실험용).
    pub rng_seed: u64,
    // 연구 계측: 고정 SMILES 목록을 가중치 변형별로 채점(--score-smiles).
    pub score_smiles: Option<String>,
    /// 중심축(60..72) 인코딩 케이스: 12=현행, 1/2/3=균형3진 3¹/3²/3³ 압축 (2026-12-17 실험)
    pub center_encoding: u8,
    /// 경보 centroid를 중심축(60..72)까지 확장해 가중치 형성 (케이스 실험용)
    pub center_weights: bool,
    /// 채점 시 트릿 덤프(--dump-trits): SMILES 순서 그대로 72문자('-','0','+') 사이드카
    pub dump_trits: bool,
    /// 채점에 쓴 가중치 덤프(--dump-weights <file>): on/off/admet 각 72열 TSV
    pub dump_weights: Option<String>,
    pub weight_variant: String,
    // 디코더 어휘 JSON 경로(런타임 로딩) — 미지정 시 내장 기본값.
    pub vocab_path: Option<String>,
    // tar(csv) 스트림에서 SMILES 후보 라인을 고속 필터링해 파일로 저장(파이프용).
    pub scan_smiles: Option<String>,
    // 평문 CSV(해제본) 병렬 스캔: mmap + rayon 병렬 필터·유니크화(--scan-csv).
    pub scan_csv: Option<String>,
    // 병렬 스캔 출력 경로(--scan-csv-out, 기본 zinc_candidates_parallel.smi).
    pub scan_csv_out: Option<String>,
    // [통합 진입점] --scan <tar.xz|csv>: 기본 = 해제(1회 캐시)+병렬.
    pub scan: Option<String>,
    // true면 해제하지 않고 tar 스트림을 stdin에서 순차 처리(--no-decompress).
    pub no_decompress: bool,
    // 스캔 출력 경로(--scan-out).
    pub scan_out: Option<String>,
    // 해제 캐시 경로(--cache, 기본: 아카이브 옆 <stem>.csv).
    pub cache: Option<String>,
    // 유니크 후보 상한(--scan-limit N): N종 도달 시 조기 종료. 미지정 시 전체.
    pub scan_limit: Option<usize>,
    // ResidualSeed JSON 경로(--seeds-file): on/off 가중치를 실제 잔차 시드에서 형성.
    pub seeds_file: Option<String>,
    // 경보군 SMILES 파일(--centroid-smiles): off_w를 경보군 지문 centroid로 교체.
    // 근거(루프 5 실측): toxic_controls 14종은 경보군 centroid 추정의 퇴화 형태 —
    // centroid 교체 시 동일 지문에서 AUC 0.519→0.654.
    pub centroid_smiles: Option<String>,
    // 활성제 SMILES 파일(--centroid-on-smiles): on_w를 활성제 지문 centroid로 교체.
    // 근거: on/off 대칭성 — off의 centroid 교체(AUC +0.153)와 동일 추정 원리.
    pub centroid_on_smiles: Option<String>,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            vcf_path: "testdata/cohort_100k.vcf".to_string(),
            ref_fasta_path: "testdata/ref_720k.fasta".to_string(),
            sample_fasta_path: "testdata/sample_720k.fasta".to_string(),
            pdb_path: None,
            out_prefix: "novel_drug_candidates_report".to_string(),
            pop_size: 50_000,
            generations: 80,
            top_k: 8,
            cg_in_path: None,
            cg_out_path: None,
            gpu_ratio: 80,
            dump_sample: None,
            dump_seed: 0x2026_1215_0000_0001,
            dump_path: None,
            seed: None,
            rng_seed: 0,
            score_smiles: None,
            center_encoding: 2,
            center_weights: true,
            dump_trits: false,
            dump_weights: None,
            weight_variant: "current".to_string(),
            vocab_path: None,
            scan_smiles: None,
            scan_csv: None,
            scan_csv_out: None,
            scan: None,
            no_decompress: false,
            scan_out: None,
            cache: None,
            scan_limit: None,
            seeds_file: None,
            centroid_smiles: None,
            centroid_on_smiles: None,
        }
    }
}

impl CliConfig {
    pub fn parse() -> Self {
        let mut cfg = Self::default();
        let args: Vec<String> = env::args().collect();
        let mut i = 1;

        while i < args.len() {
            match args[i].as_str() {
                "-h" | "--help" => {
                    Self::print_help();
                    std::process::exit(0);
                }
                "--vcf" if i + 1 < args.len() => {
                    cfg.vcf_path = args[i + 1].clone();
                    i += 2;
                }
                "--ref" if i + 1 < args.len() => {
                    cfg.ref_fasta_path = args[i + 1].clone();
                    i += 2;
                }
                "--fasta" if i + 1 < args.len() => {
                    cfg.sample_fasta_path = args[i + 1].clone();
                    i += 2;
                }
                "--pdb" if i + 1 < args.len() => {
                    cfg.pdb_path = Some(args[i + 1].clone());
                    i += 2;
                }
                "--out" if i + 1 < args.len() => {
                    cfg.out_prefix = args[i + 1].clone();
                    i += 2;
                }
                "--pop" if i + 1 < args.len() => {
                    cfg.pop_size = args[i + 1].parse().unwrap_or(cfg.pop_size);
                    i += 2;
                }
                "--gen" if i + 1 < args.len() => {
                    cfg.generations = args[i + 1].parse().unwrap_or(cfg.generations);
                    i += 2;
                }
                "--top" if i + 1 < args.len() => {
                    cfg.top_k = args[i + 1].parse().unwrap_or(cfg.top_k);
                    i += 2;
                }
                "--cg-in" if i + 1 < args.len() => {
                    cfg.cg_in_path = Some(args[i + 1].clone());
                    i += 2;
                }
                "--cg-out" if i + 1 < args.len() => {
                    cfg.cg_out_path = Some(args[i + 1].clone());
                    i += 2;
                }
                "--gpu-ratio" if i + 1 < args.len() => {
                    cfg.gpu_ratio = args[i + 1].parse().unwrap_or(80).min(100);
                    i += 2;
                }
                "--dump-sample" if i + 1 < args.len() => {
                    cfg.dump_sample = args[i + 1].parse().ok();
                    i += 2;
                }
                "--dump-seed" if i + 1 < args.len() => {
                    cfg.dump_seed = args[i + 1].parse().unwrap_or(cfg.dump_seed);
                    i += 2;
                }
                "--dump-out" if i + 1 < args.len() => {
                    cfg.dump_path = Some(args[i + 1].clone());
                    i += 2;
                }
                "--rng-seed" if i + 1 < args.len() => {
                    cfg.rng_seed = args[i + 1].parse().unwrap_or(0);
                    i += 2;
                }
                "--score-smiles" if i + 1 < args.len() => {
                    cfg.score_smiles = Some(args[i + 1].clone());
                    i += 2;
                }
                "--weight-variant" if i + 1 < args.len() => {
                    cfg.weight_variant = args[i + 1].clone();
                    i += 2;
                }
                "--center-encoding" if i + 1 < args.len() => {
                    cfg.center_encoding = args[i + 1].parse().unwrap_or(2);
                    i += 2;
                }
                "--center-weights" => {
                    cfg.center_weights = true;
                    i += 1;
                }
                "--dump-trits" => {
                    cfg.dump_trits = true;
                    i += 1;
                }
                "--dump-weights" if i + 1 < args.len() => {
                    cfg.dump_weights = Some(args[i + 1].clone());
                    i += 2;
                }
                "--vocab" if i + 1 < args.len() => {
                    cfg.vocab_path = Some(args[i + 1].clone());
                    i += 2;
                }
                "--scan-smiles" if i + 1 < args.len() => {
                    cfg.scan_smiles = Some(args[i + 1].clone());
                    i += 2;
                }
                "--scan-csv" if i + 1 < args.len() => {
                    cfg.scan_csv = Some(args[i + 1].clone());
                    i += 2;
                }
                "--scan-csv-out" if i + 1 < args.len() => {
                    cfg.scan_csv_out = Some(args[i + 1].clone());
                    i += 2;
                }
                // [통합 진입점] --scan <tar.xz|csv>: 기본 = 해제(1회 캐시)+병렬 처리
                "--scan" if i + 1 < args.len() => {
                    cfg.scan = Some(args[i + 1].clone());
                    i += 2;
                }
                // 해제 없이 스트림 순차 처리(xz -dc … | engine --scan - --no-decompress)
                "--no-decompress" => {
                    cfg.no_decompress = true;
                    i += 1;
                }
                // 스캔 출력 경로(--scan-out)
                "--scan-out" if i + 1 < args.len() => {
                    cfg.scan_out = Some(args[i + 1].clone());
                    i += 2;
                }
                // 해제 캐시 경로 강제 지정(기본: 아카이브 옆 <stem>.csv)
                "--cache" if i + 1 < args.len() => {
                    cfg.cache = Some(args[i + 1].clone());
                    i += 2;
                }
                // 유니크 후보 상한(조기 종료)
                "--scan-limit" if i + 1 < args.len() => {
                    cfg.scan_limit = args[i + 1].parse::<usize>().ok();
                    i += 2;
                }
                // ResidualSeed JSON(경보군 트릿 가중치 재생성용)
                "--seeds-file" if i + 1 < args.len() => {
                    cfg.seeds_file = Some(args[i + 1].clone());
                    i += 2;
                }
                // 경보군 SMILES → off_w centroid 교체
                "--centroid-smiles" if i + 1 < args.len() => {
                    cfg.centroid_smiles = Some(args[i + 1].clone());
                    i += 2;
                }
                // 활성제 SMILES → on_w centroid 교체
                "--centroid-on-smiles" if i + 1 < args.len() => {
                    cfg.centroid_on_smiles = Some(args[i + 1].clone());
                    i += 2;
                }
                "--seed" if i + 1 < args.len() => {
                    let s = args[i + 1].trim();
                    cfg.seed = if let Some(hex) = s.strip_prefix("0x") {
                        u128::from_str_radix(hex, 16).ok()
                    } else {
                        s.parse::<u128>().ok()
                    };
                    i += 2;
                }
                positional if !positional.starts_with('-') && i == 1 => {
                    cfg.vcf_path = positional.to_string();
                    i += 1;
                }
                _ => {
                    i += 1;
                }
            }
        }
        cfg
    }

    pub fn print_help() {
        println!(
            r#"bio-taegeuk-zeromul-cellgemma - CellGemma 통합 컨피덴셜 신약 역설계 엔진

옵션:
  --cg-in <PATH>     CellGemma 잔차 시드 TSV 입력 경로 (SMILES \t UP \t DOWN)
  --cg-out <PATH>    Zero-MUL 역설계 Top-K 후보 및 PUA 서명 JSONL 출력 경로
  --pdb <PATH>       표적 단백질 3D 구조(.pdb / .cif) 경로 (생략 시 내장 활성 포켓 사용)
  --vcf <PATH>       환자 유전체 VCF 경로 (Cell Sentence 유전자 추출 및 PRS 스캔)
  --pop <NUM>        진화 세대당 분자 개체수 (기본값: 50000)
  --gen <NUM>        진화 세대 수 (기본값: 80)
  --top <NUM>        상위 후보 추출 개수 (기본값: 8)
  --gpu-ratio <0-100> Apple Metal UMA GPU 분담 비율 (기본값: 80)
  --dump-sample <NUM>  연구 계측: 최종 세대 풀에서 균등 무작위 표본 NUM개를 TSV로 덤프 (알고리즘 무변경)
  --dump-seed <NUM>    위 표본 추출 시드 (재현용)
  --dump-out <PATH>    위 덤프 출력 경로
  --seed <HEX|DEC>     master_key(세션 키) 주입 (암호화 키만 변경, 탐색 궤적 불변)
  --rng-seed <NUM>     진화 난수 salt — 탐색 궤적을 바꾼다(3시드 반복 실험용)
  --score-smiles <F>   고정 SMILES 목록을 채점(TSV 출력) — 연구 계측용
  --weight-variant <V> current | no_toxic | no_forced | expanded  (가중치 구성 변형)"#
        );
    }
}
