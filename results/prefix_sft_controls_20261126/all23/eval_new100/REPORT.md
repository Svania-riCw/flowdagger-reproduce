# 混合 SFT：新100场景泛化评测

{
  "stage": "complete",
  "updated_beijing": "2026-11-26 11:40:16",
  "completed": 100,
  "planned": 100,
  "successes": 67,
  "active": {},
  "errors": {},
  "image_drift_seeds": [
    300014,
    300022,
    300030,
    300038,
    300046,
    300054,
    300062,
    300070,
    300078
  ],
  "comparisons": {
    "baseline_n42": {
      "reference_success": 0.31,
      "difference": 0.36,
      "bootstrap95": [
        0.24,
        0.48
      ]
    },
    "baseline_noise_avg": {
      "reference_success": 0.2866666666666666,
      "difference": 0.38333333333333336,
      "bootstrap95": [
        0.27666666666666667,
        0.49000000000000005
      ]
    },
    "original_latent048": {
      "reference_success": 0.43,
      "difference": 0.24,
      "bootstrap95": [
        0.11,
        0.37
      ]
    }
  }
}
