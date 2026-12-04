"""Thin wrapper: run the overnight training pipeline on the final_v4 cohort
(final_v3 minus usage<setup / AHI<5 / setup_latency>1095). Namespaces artifacts
`v4_` + performance_summary_v4.csv so v2/v3 results are preserved.

    python -m phase2_adherence_prediction.train_baseline --smoke   # fast sanity run
    python -m phase2_adherence_prediction.train_baseline            # full 12-model run
    python -m phase2_adherence_prediction.train_baseline --resume   # skip already-trained v4_ models
"""
from pathlib import Path

import phase2_adherence_prediction.xgboost_pipeline as ro

ro.DATA_ROOT = Path(__file__).resolve().parents[1] / Path("data/final_v4")
ro.SUMMARY_NAME = "performance_summary_v4.csv"
ro.ART_PREFIX = "v4_"

# final_v4 cohort folders were renamed to accurate row counts (95k->74k, 18k->15k).
ro.FAMILIES = {"74k": "ins_74k", "15k": "ins_15k", "15k_noquest": "ins_15k_noquest"}
ro.MODELS = [(f"model_{fam}_{okey}", fam, okey, ycol)
             for fam in ro.FAMILIES for okey, ycol in ro.OUTCOMES]
# default --smoke model must exist after the family rename ('model_18k_cms' is gone)
ro.SMOKE_MODEL = "model_15k_cms"

if __name__ == "__main__":
    ro.main()
