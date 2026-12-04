"""Shared raw predictor schema for the UPenn parsimonious models."""

UPENN_PARSIMONIOUS_RAW_FEATURES = (
    "AHI",
    "age",
    "ANALYSIS_DURATION",
    "RACE_ETH",
    "Elixhauser",
    "icdx_e_ex_Dep",
    "ODI4PCT",
    "GENDER",
    "BMI",
)

# Calendar days 1--7 after the first night with positive CPAP use. These are
# the same usage features used by the day-8 trajectory model.
SEVEN_DAY_CPAP_FEATURES = (
    "mean_hrs_night",
    "pct_nights_used",
    "pct_nights_ge4h",
    "mean_usage_used",
    "mean_leak95_lpm",
    "mean_p95_cmh2o",
    "mean_rahi",
)
