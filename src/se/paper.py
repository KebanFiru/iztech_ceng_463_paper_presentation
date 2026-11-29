"""Numbers reported in arXiv:2508.14496v3 (percent): (AUROC, AUPR, FPR@95)."""
TABLE1 = {
    ("qwen", "csqa"): {"entropy": (71.6, 53.6, 77.0), "energy": (76.1, 61.4, 74.6)},
    ("qwen", "triviaqa"): {"entropy": (69.6, 73.5, 79.1), "energy": (74.8, 79.2, 74.7)},
    ("ernie", "csqa"): {"entropy": (77.4, 73.2, 70.9), "energy": (80.2, 77.5, 65.0)},
    ("ernie", "triviaqa"): {"entropy": (75.1, 85.0, 69.9), "energy": (81.0, 89.9, 63.7)},
}
TABLE2 = {  # questions with a single semantic cluster
    ("qwen", "csqa"): {"entropy": (50.0, 55.8, 95.0), "energy": (66.7, 67.6, 80.3)},
    ("qwen", "triviaqa"): {"entropy": (50.0, 75.1, 95.0), "energy": (62.1, 81.6, 86.9)},
    ("ernie", "csqa"): {"entropy": (50.0, 77.0, 95.0), "energy": (58.9, 81.9, 88.4)},
    ("ernie", "triviaqa"): {"entropy": (50.0, 85.9, 95.0), "energy": (65.8, 91.4, 83.4)},
}
