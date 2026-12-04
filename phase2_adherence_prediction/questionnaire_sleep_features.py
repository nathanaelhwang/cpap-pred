"""Questionnaire, sleep-study, and requested demographic Somnoware predictors."""

from phase2_adherence_prediction.parsimonious_features import SEVEN_DAY_CPAP_FEATURES


# analyses/create_subsets_ins.ipynb, code cell 4: quest_cols, excluding the
# contact date. Verified against the final_v4/ins_15k parquet schemas; retain
# the current FOSQ and STOP fields and existing composite-score definitions.
QUESTIONNAIRE_FEATURES = (
    "ESS1",
    "ESS2",
    "ESS3",
    "ESS4",
    "ESS5",
    "ESS6",
    "ESS7",
    "ESS8",
    "GASP",
    "SLEEPY",
    "DROWSYDRIVING",
    "CLAUST",
    "MEDS",
    "PARTNER",
    "PARASOMNIA",
    "SLEEPATTACK",
    "SLEEPHALLUCINATION",
    "CATAPLEXY",
    "ISI1",
    "ISI2",
    "ISI3",
    "ISI4",
    "ISI5",
    "ISI6",
    "ISI7",
    "PHQ1",
    "PHQ2",
    "FOSQ1",
    "FOSQ2",
    "FOSQ3",
    "FOSQ4",
    "FOSQ5",
    "FOSQ6",
    "FOSQ7",
    "FOSQ8",
    "FOSQ9",
    "FOSQ10",
    "PTSD",
    "SHIFT",
    "BEDTIME",
    "WAKETIME",
    "LATENCY",
    "RLS1",
    "RLS2",
    "RLS3",
    "SVS1",
    "SVS2",
    "NAPS",
    "HEADACHE",
    "AWAKENINGS",
    "CAFFEINE",
    "STOP1",
    "STOP2",
    "STOP3",
    "SLEEPTIME",
    "SLEEPPARALYSIS",
    "CC_SNORING_APNEA",
    "CC_INSOMNIA",
    "CC_SLEEPINESS",
    "CC_FATIGUE",
    "CC_RESTLESS_LEGS",
    "CC_PARASOMNIA",
    "CC_PAP_THERAPY",
    "CC_HEADACHE",
    "CC_DRY_MOUTH",
    "CC_NOCTURIA",
    "CC_REFERRAL",
    "CC_OTHER",
    "ESS_comp",
    "ISI_comp",
    "FOSQ_total",
    "general_productivity_score",
    "vigilance_score",
    "social_outcome_score",
    "activity_level_score",
    "intimacy_score",
)

# Retained index-study block in the final_v4/ins_15k schema, following
# analyses/final_clean_slpstudy.ipynb. The additional requested demographic
# fields are declared separately below; medications and setup timing are omitted.
SLEEP_STUDY_FEATURES = (
    "HSAT/PSG",
    "ANALYSIS_DURATION",
    "SUPINE_DURATION",
    "SUPINE_DURATION_PERCENT",
    "ODI4PCT",
    "ODT4PCT_SUPINE",
    "ODI4PCT_NONSUPINE",
    "T90%",
    "T80%",
    "AVERAGE_DESATURATION",
    "MEAN_SPO2",
    "MINIMUM_SPO2",
    "MEAN_PULSE_RATE",
    "MINIMUM_PULSE_RATE",
    "MAXIMUM_PULSE_RATE",
    "AHI_SUPINE",
    "AHI_NONSUPINE",
    "AHI",
)

# Explicit user addition: age, sex, height, and weight. Sex retains the existing
# GENDER encoding (F=0, M=1; other/unknown values become missing).
DEMOGRAPHIC_FEATURES = ("age", "GENDER", "HT", "WT")

SOMNOWARE_RAW_FEATURES = (
    QUESTIONNAIRE_FEATURES + SLEEP_STUDY_FEATURES + DEMOGRAPHIC_FEATURES
)
