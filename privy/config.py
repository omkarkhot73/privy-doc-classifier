"""Configuration: classes, critical types, resource rates from the brief, and design assumptions."""

CLASSES = [
    "Bank Statement", "Legal Contract", "Proof of Identity", "Proof of Address",
    "Loan Application Form", "Salary Slip", "ITR", "Property & Collateral Documents",
    "Credit Card Application", "Credit Card Statement", "Class 10 Marksheet",
    "Class 12 Marksheet", "Company Constitution & Board Resolution",
    "GST Registration / Return", "Audited Financial Statements",
]
# Assumed critical types (not specified in the brief)
CRITICAL = {
    "Legal Contract", "Property & Collateral Documents",
    "Company Constitution & Board Resolution", "Proof of Identity",
}
ABSTAIN = "ABSTAIN"

# ---- Rates given in the assignment brief (INR) ----
CPU_PER_HOUR = 32.0
T4_PER_HOUR = 80.0
LLM_IN_PER_M = 22.0
LLM_OUT_PER_M = 88.0
READ_PER_1000 = 0.033

# ---- Design assumptions (to be replaced by measured values on real data) ----
ASSUMED = {
    "parse_docs_per_sec": 40.0,     # text-native parsing, per 8 vCPU box
    "ocr_pages_per_sec": 2.25,      # CPU OCR, per box (mid of 1.5-3 range)
    "layout_imgs_per_sec": 40.0,    # T4 layout model for scanned docs
    "s3_in_tokens": 500, "s3_out_tokens": 20,
    "s3b_in_tokens": 2000, "s3b_out_tokens": 20,
    "duplicate_rate": 0.15,
}
TOTAL_OBJECTS = 5_000_000
BUDGET_CAP = 100_000.0
RESERVE_FRACTION = 0.10
# Per-stage precision targets used to calibrate class thresholds on the VALIDATION split.
# Abstentions count as errors, so later stages accept at a lower precision than S2.
STAGE_TARGETS = {"s2": 0.95, "s3_agree": 0.93, "s3_disagree": 0.90, "s3b": 0.70}
