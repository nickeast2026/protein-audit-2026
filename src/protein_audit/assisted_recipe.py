"""Original v11 feature transformations, retained from its training script."""

from __future__ import annotations

ENDPOINTS = ("activity", "binding", "expression", "stability", "organismal_fitness")

def _rank_within_assay(matrix: np.ndarray, assays: np.ndarray) -> np.ndarray:
    """Replace each feature by its percentile inside its own assay.

    A campaign ranks candidates only against itself, so the absolute value of a
    feature carries assay-specific scale the model would otherwise have to learn
    around. This is the same correction that fixed the plate-score fit.

    Ties MUST take the average rank. Six of these features are constant within an
    assay, and the row order of the cache correlates with the label at a median
    Spearman of +0.60 across 30 of 38 assays. Breaking ties by position therefore
    turns any constant feature into a direct readout of the label: doing that
    scored 0.9926 AUC, which was row order and not biology.
    """
    import numpy as np
    from scipy.stats import rankdata
    output = np.empty_like(matrix, dtype=np.float32)
    for assay in set(assays.tolist()):
        rows = np.flatnonzero(assays == assay)
        ranks = rankdata(matrix[rows], method='average', axis=0).astype(np.float32)
        output[rows] = (ranks - 1.0) / max(len(rows) - 1, 1)
    return output

STRUCTURE_BASE = 154

EVOLUTION_BASE = 195

COL_NEIGHBOUR_DENSITY = STRUCTURE_BASE + 3

COL_EXPOSED_FRACTION = STRUCTURE_BASE + 5

COL_BURIED_FRACTION = STRUCTURE_BASE + 7

COL_STRUCT_BLOSUM = STRUCTURE_BASE + 15

COL_MEAN_LOG_ODDS = EVOLUTION_BASE + 3

COL_SUM_LOG_ODDS = EVOLUTION_BASE + 4

COL_MIN_LOG_ODDS = EVOLUTION_BASE + 5

COL_WILDTYPE_PROB = EVOLUTION_BASE + 7

COL_ENTROPY = EVOLUTION_BASE + 11

COL_EFFECTIVE_SEQS = EVOLUTION_BASE + 13

COL_LOG_ODDS_SPREAD = EVOLUTION_BASE + 16

def _rsalor_interactions(matrix: np.ndarray) -> np.ndarray:
    """Append explicit products of evolutionary log-odds and structural burial.

    Every leading ProteinGym system builds on the same backbone: a position-
    specific MSA log-odds, log P(mutant) / P(wild type), modulated by structural
    context. RSALOR reaches 0.465 average Spearman with nothing but relative
    solvent accessibility and that log-odds ratio.

    This cache already contains both halves -- log-odds at columns 198-201 and
    burial at 157/159/161 -- but only as separate columns. A gradient-boosted
    tree approximates a product with axis-aligned splits and does it badly, so
    the pairing RSALOR relies on has to be discovered rather than given. These
    are the products stated outright, plus reliability weighting by alignment
    depth, since a log-odds from a shallow alignment deserves less trust.
    """
    import numpy as np
    from scipy.stats import rankdata
    log_odds = matrix[:, COL_SUM_LOG_ODDS]
    mean_log_odds = matrix[:, COL_MEAN_LOG_ODDS]
    minimum = matrix[:, COL_MIN_LOG_ODDS]
    buried = matrix[:, COL_BURIED_FRACTION]
    exposed = matrix[:, COL_EXPOSED_FRACTION]
    density = matrix[:, COL_NEIGHBOUR_DENSITY]
    depth = matrix[:, COL_EFFECTIVE_SEQS]
    entropy = matrix[:, COL_ENTROPY]
    spread = matrix[:, COL_LOG_ODDS_SPREAD]
    structure_blosum = matrix[:, COL_STRUCT_BLOSUM]
    wildtype = matrix[:, COL_WILDTYPE_PROB]
    extra = np.stack([log_odds * buried, log_odds * exposed, log_odds * density, mean_log_odds * buried, minimum * buried, log_odds * depth, mean_log_odds * depth, log_odds * (1.0 - entropy), mean_log_odds * (1.0 - entropy), log_odds / (1.0 + np.abs(spread)), structure_blosum * buried, wildtype * buried, np.sign(log_odds) * np.square(log_odds)], axis=1).astype(np.float32)
    return np.concatenate((matrix, extra), axis=1)
