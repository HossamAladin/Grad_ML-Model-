"""
=============================================================================
CENTRALIZED CONFIGURATION
=============================================================================
Single source of truth for all generation hyperparameters, split ratios,
noise settings, and validation thresholds.

Usage:
    from core.config import CFG
    print(CFG.SEED)
    print(CFG.NOISE_RATE)
=============================================================================
"""

import random


class Config:
    # -------------------------------------------------------------------------
    # REPRODUCIBILITY
    # -------------------------------------------------------------------------
    SEED: int = 42

    # -------------------------------------------------------------------------
    # GENERATION
    # -------------------------------------------------------------------------
    TARGET_SAMPLES: int       = 15_000      # generation target before dedup
    MAX_TRIES_MULTIPLIER: int = 8           # max attempts = n * this
    SHORTHAND_RATIO: float    = 0.07        # shorthand samples as fraction of batch

    # Complexity tier weights  (must sum to 1.0)
    COMPLEXITY_WEIGHTS = {
        "simple":  0.30,
        "medium":  0.50,
        "complex": 0.20,
    }

    # -------------------------------------------------------------------------
    # NOISE INJECTION
    # -------------------------------------------------------------------------
    NOISE_RATE: float = 0.18        # probability a sample receives noise
    # Applied AFTER BIO labeling; only affects O-labeled tokens → entity-safe
    NOISE_TYPES = ["lowercase_o", "typo_o", "drop_filler", "full_lowercase"]
    NOISE_TYPE_WEIGHTS = [0.35, 0.25, 0.25, 0.15]  # must sum to 1.0

    # -------------------------------------------------------------------------
    # DATASET SPLITS
    # -------------------------------------------------------------------------
    TRAIN_RATIO: float = 0.80
    VAL_RATIO:   float = 0.10
    TEST_RATIO:  float = 0.10

    # -------------------------------------------------------------------------
    # BALANCE / VALIDATION THRESHOLDS
    # -------------------------------------------------------------------------
    MIN_ENTITY_COVERAGE_PCT: float    = 8.0    # each entity type in ≥ this % of samples
    TARGET_ENTITY_BALANCE_RATIO: float = 3.0   # max/min entity presence ratio
    BALANCE_BOOST_THRESHOLD: float    = 20.0   # trigger targeted boost below this %

    # -------------------------------------------------------------------------
    # NEAR-DUPLICATE DETECTION
    # -------------------------------------------------------------------------
    NEAR_DUP_NGRAM_SIZE: int     = 3
    NEAR_DUP_JACCARD_THRESHOLD: float = 0.85   # above → treat as near-duplicate

    # -------------------------------------------------------------------------
    # OUTPUT
    # -------------------------------------------------------------------------
    OUTPUT_DIR: str = "datasets/ner_dataset"

    # -------------------------------------------------------------------------
    # PUBLIC DATASET INTEGRATION
    # -------------------------------------------------------------------------
    USE_ATIS:  bool = True
    USE_SNIPS: bool = True
    MAX_PUBLIC_SAMPLES_PER_SOURCE: int = 6_000  # cap per public dataset (ATIS has ~5871 total)


# Singleton
CFG = Config()


def seed_everything(seed: int = CFG.SEED) -> None:
    """Seed Python random, numpy, and torch for full reproducibility."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
