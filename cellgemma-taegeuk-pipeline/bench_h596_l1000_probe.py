# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pandas"]
# ///
# L1000 siginfo에 NCI-H596 서명 확인 (trt_cp·QC·gold 조건별)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P
import pandas as pd
L = str(P.l1000_dir)
si = pd.read_csv(f"{L}/siginfo_beta.txt", sep="\t", low_memory=False,
                 usecols=["sig_id", "pert_type", "cell_iname", "qc_pass", "is_ncs_sig",
                          "ss_ngene", "pert_id", "cmap_name", "pert_dose", "pert_itime"])
h = si[si.cell_iname == "NCIH596"]
print("NCIH596 전체 서명:", len(h))
t = h[h.pert_type == "trt_cp"]
print("trt_cp:", len(t), "· qc_pass=1:", int((t.qc_pass == 1).sum()))
q = t[t.qc_pass == 1]
print("  중 is_ncs=0:", int((q.is_ncs_sig == 0).sum()), "· ss_ngene>=50:", int((q.ss_ngene >= 50).sum()))
qq = q[q.is_ncs_sig == 0]
g = qq[qq.ss_ngene >= 50]
print("  → gold 조건:", len(g), "· 고유 약물:", g.pert_id.nunique(), "· cmap_name:", g.cmap_name.nunique())
print("  세포주 표기 변형 확인:", si.cell_iname.str.contains("H596", na=False).unique().tolist())
