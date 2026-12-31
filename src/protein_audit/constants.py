"""Scientific constants and embedded citation metadata.

Constants are kept in one file so changes are reviewable and versionable.
Average residue masses represent residues in a peptide chain; one water molecule
is added for an unmodified linear chain.
"""

from __future__ import annotations


STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AMINO_ACIDS = frozenset("BJOUXZ")

AVERAGE_RESIDUE_MASS = {
    "A": 71.0788,
    "R": 156.1875,
    "N": 114.1038,
    "D": 115.0886,
    "C": 103.1388,
    "E": 129.1155,
    "Q": 128.1307,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "L": 113.1594,
    "K": 128.1741,
    "M": 131.1926,
    "F": 147.1766,
    "P": 97.1167,
    "S": 87.0782,
    "T": 101.1051,
    "W": 186.2132,
    "Y": 163.1760,
    "V": 99.1326,
}
WATER_AVERAGE_MASS = 18.01528

KYTE_DOOLITTLE = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}

# A documented, fixed Bjellqvist-style pKa set. These values produce a
# theoretical estimate; solution conditions and terminal modifications matter.
PKA = {
    "n_term": 7.50,
    "c_term": 3.55,
    "D": 4.05,
    "E": 4.45,
    "C": 9.00,
    "Y": 10.00,
    "H": 5.98,
    "K": 10.00,
    "R": 12.00,
}

HYDROPHOBIC_RESIDUES = frozenset("AVILMFWY")
BASIC_RESIDUES = frozenset("KRH")
ACIDIC_RESIDUES = frozenset("DE")

SEVERITY_PENALTY = {"info": 0.0, "low": 1.0, "medium": 3.0, "high": 6.0}

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


# Guruprasad's dipeptide instability weights, the 400 values behind the
# instability index. Generated from Biopython 1.88, which ships the
# table and cites the paper below, by scripts/... rather than transcribed: four
# hundred numbers are exactly the kind of reference data that must not be
# retyped. `scripts/verify_instability_index.py` checks the implementation
# against Biopython's own on every sequence in the campaign corpora.
_DIWV_ROWS = (
    "1 44.94 -7.49 1 1 1 -7.49 1 1 1 1 1 20.26 1 1 1 1 1 1 1",  # A
    "1 1 20.26 1 1 1 33.6 1 1 20.26 33.6 1 20.26 -6.54 1 1 33.6 -6.54 24.68 1",  # C
    "1 1 1 1 -6.54 1 1 1 -7.49 1 1 1 1 1 -6.54 20.26 -14.03 1 1 1",  # D
    "1 44.94 20.26 33.6 1 1 -6.54 20.26 1 1 1 1 20.26 20.26 1 20.26 1 1 -14.03 1",  # E
    "1 1 13.34 1 1 1 1 1 -14.03 1 1 1 20.26 1 1 1 1 1 1 33.601",  # F
    "-7.49 1 1 -6.54 1 13.34 1 -7.49 -7.49 1 1 -7.49 1 1 1 1 -7.49 1 13.34 -7.49",  # G
    "1 1 1 1 -9.37 -9.37 1 44.94 24.68 1 1 24.68 -1.88 1 1 1 -6.54 1 -1.88 44.94",  # H
    "1 1 1 44.94 1 1 13.34 1 -7.49 20.26 1 1 -1.88 1 1 1 1 -7.49 1 1",  # I
    "1 1 1 1 1 -7.49 1 -7.49 1 -7.49 33.6 1 -6.54 24.64 33.6 1 1 -7.49 1 1",  # K
    "1 1 1 1 1 1 1 1 -7.49 1 1 1 20.26 33.6 20.26 1 1 1 24.68 1",  # L
    "13.34 1 1 1 1 1 58.28 1 1 1 -1.88 1 44.94 -6.54 -6.54 44.94 -1.88 1 1 24.68",  # M
    "1 -1.88 1 1 -14.03 -14.03 1 44.94 24.68 1 1 1 -1.88 -6.54 1 1 -7.49 1 -9.37 1",  # N
    "20.26 -6.54 -6.54 18.38 20.26 1 1 1 1 1 -6.54 1 20.26 20.26 -6.54 20.26 1 20.26 -1.88 1",  # P
    "1 -6.54 20.26 20.26 -6.54 1 1 1 1 1 1 1 20.26 20.26 1 44.94 1 -6.54 1 -6.54",  # Q
    "1 1 1 1 1 -7.49 20.26 1 1 1 1 13.34 20.26 20.26 58.28 44.94 1 1 58.28 -6.54",  # R
    "1 33.6 1 20.26 1 1 1 1 1 1 1 1 44.94 20.26 20.26 20.26 1 1 1 1",  # S
    "1 1 1 20.26 13.34 -7.49 1 1 1 1 1 -14.03 1 -6.54 1 1 1 1 -14.03 1",  # T
    "1 1 -14.03 1 1 -7.49 1 1 -1.88 1 1 1 20.26 1 1 1 -7.49 1 1 -6.54",  # V
    "-14.03 1 1 1 1 -9.37 24.68 1 1 13.34 24.68 13.34 1 1 1 1 -14.03 -7.49 1 1",  # W
    "24.68 1 24.68 -6.54 1 -7.49 13.34 1 1 1 44.94 1 13.34 1 -15.91 1 -7.49 1 -9.37 13.34",  # Y
)
DIPEPTIDE_INSTABILITY = {
    (first, second): value
    for first, row in zip(_AA_ORDER, _DIWV_ROWS, strict=True)
    for second, value in zip(_AA_ORDER, map(float, row.split()), strict=True)
}


CITATIONS = {
    "gasteiger2005": {
        "title": "Protein Identification and Analysis Tools on the ExPASy Server",
        "url": "https://web.expasy.org/docs/expasy_tools05.pdf",
    },
    "prilusky2005": {
        "title": "FoldIndex: a simple tool to predict whether a given protein "
                 "sequence is intrinsically unfolded",
        "url": "https://doi.org/10.1093/bioinformatics/bti537",
    },
    "das2013": {
        "title": "Conformations of intrinsically disordered proteins are "
                 "influenced by linear sequence distributions of oppositely "
                 "charged residues",
        "url": "https://doi.org/10.1073/pnas.1304749110",
    },
    "kyte_doolittle1982": {
        "title": "A simple method for displaying the hydropathic character of a protein",
        "url": "https://doi.org/10.1016/0022-2836(82)90515-0",
    },
    "gill_vonhippel1989": {
        "title": "Calculation of protein extinction coefficients from amino acid sequence data",
        "url": "https://doi.org/10.1016/0003-2697(89)90602-7",
    },
    "guruprasad1990": {
        "title": "Correlation between stability of a protein and its dipeptide "
                 "composition: a novel approach for predicting in vivo stability "
                 "of a protein from its primary sequence",
        "url": "https://doi.org/10.1093/protein/4.2.155",
    },
    "ikai1980": {
        "title": "Thermostability and aliphatic index of globular proteins",
        "url": "https://pubmed.ncbi.nlm.nih.gov/7462208/",
    },
    "bak2015": {
        "title": "Early Engineering Approaches to Improve Peptide Developability and Manufacturability",
        "url": "https://doi.org/10.1208/s12249-014-0218-3",
    },
    "netNGlyc_motif": {
        "title": "N-linked glycosylation consensus sequon",
        "url": "https://www.uniprot.org/help/carbohyd",
    },
    "netsolp2021": {
        "title": "NetSolP: predicting protein solubility in Escherichia coli using language models",
        "url": "https://doi.org/10.1093/bioinformatics/btab801",
    },
    "rp3net2026": {
        "title": "RP3Net: a deep learning model for predicting recombinant protein production in Escherichia coli",
        "year": 2026,
        "url": "https://doi.org/10.1093/bioinformatics/btag003",
    },
    "proteingym2023": {
        "title": "ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design",
        "authors": "Notin et al.",
        "year": 2023,
        "url": "https://proceedings.neurips.cc/paper_files/paper/2023/file/cac723e5ff29f65e3fcbb0739ae91bee-Paper-Datasets_and_Benchmarks.pdf",
    },
    "prosst2024": {
        "title": "ProSST: Protein Language Modeling with Quantized Structure and Disentangled Attention",
        "authors": "Li et al.",
        "year": 2024,
        "url": "https://proceedings.neurips.cc/paper_files/paper/2024/file/3ed57b293db0aab7cc30c44f45262348-Paper-Conference.pdf",
    },
    "s3f2024": {
        "title": "Multi-Scale Representation Learning for Protein Fitness Prediction",
        "authors": "Zhang et al.",
        "year": 2024,
        "url": "https://proceedings.neurips.cc/paper_files/paper/2024/file/b7d795e655c1463d7299688d489e8ef4-Paper-Conference.pdf",
    },
    "protein_sol2017": {
        "title": "Protein-Sol: a web tool for predicting protein solubility from sequence",
        "url": "https://doi.org/10.1093/bioinformatics/btx345",
    },
    "niwa2009": {
        "title": "Bimodal protein solubility distribution revealed by an aggregation analysis of the entire ensemble of Escherichia coli proteins",
        "url": "https://doi.org/10.1073/pnas.0811922106",
    },
    "meltome2020": {
        "title": "Meltome atlas—thermal proteome stability across the tree of life",
        "authors": "Jarzab et al.",
        "year": 2020,
        "doi": "10.1038/s41592-020-0801-4",
        "url": "https://doi.org/10.1038/s41592-020-0801-4",
    },
    "fireprotdb2026": {
        "title": "FireProtDB 2.0: large-scale manually curated database of protein stability data",
        "authors": "Musil et al.",
        "year": 2026,
        "doi": "10.1093/nar/gkaf1211",
        "url": "https://doi.org/10.1093/nar/gkaf1211",
    },
    "protein_sol_source2017": {
        "title": "Official Protein-Sol sequence prediction software download",
        "url": "https://protein-sol.manchester.ac.uk/software",
    },
    "rocklin2017": {
        "title": "Global analysis of protein folding using massively parallel design, synthesis, and testing",
        "url": "https://doi.org/10.1126/science.aan0693",
    },
    "tape2019": {
        "title": "Evaluating Protein Transfer Learning with TAPE",
        "url": "https://proceedings.neurips.cc/paper/2019/hash/37f65c068b7723cd7809ee2d31d7861c-Abstract.html",
    },
    "peptidecutter_rules": {
        "title": "PeptideCutter cleavage specificity rules",
        "url": "https://web.expasy.org/peptide_cutter/peptidecutter_enzymes.html",
    },
    "vonheijne1986": {
        "title": "A new method for predicting signal sequence cleavage sites",
        "url": "https://doi.org/10.1111/j.1432-1033.1986.tb09378.x",
    },
    "hochuli1988": {
        "title": "Genetic approach to facilitate purification of recombinant proteins with a novel metal chelate adsorbent",
        "url": "https://doi.org/10.1038/nbt1188-1321",
    },
    "schmidt_skerra2007": {
        "title": "The Strep-tag system for one-step purification and high-affinity detection or capturing of proteins",
        "url": "https://doi.org/10.1038/nprot.2007.209",
    },
    "epitope_tags2022": {
        "title": "Structural basis of an epitope tagging system and comparison of common epitope tags",
        "url": "https://doi.org/10.1002/pro.4351",
    },
    "gfp_structure1996": {
        "title": "Crystal structure of the Aequorea victoria green fluorescent protein",
        "url": "https://doi.org/10.1126/science.273.5280.1392",
    },
    "griffin1998": {
        "title": "Specific covalent labeling of recombinant protein molecules inside live cells",
        "url": "https://doi.org/10.1126/science.281.5374.269",
    },
    "hrv3c2020": {
        "title": "Quantitative analysis of the substrate specificity of human rhinovirus 3C protease",
        "url": "https://doi.org/10.1021/acschembio.9b00539",
    },
    "enterokinase2008": {
        "title": "Enhancing the specificity of the enterokinase cleavage reaction",
        "url": "https://doi.org/10.1186/1472-6750-8-48",
    },
    "factorxa2008": {
        "title": "Factor Xa active site substrate specificity with substrate phage display",
        "url": "https://doi.org/10.1074/jbc.M709886200",
    },
    "pfam_current": {
        "title": "Pfam current-release files",
        "url": "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/",
    },
    "pfam_manual": {
        "title": "Pfam user manual and gathering-threshold documentation",
        "url": "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/userman.txt",
    },
    "interpro2021": {
        "title": "The InterPro protein families and domains database: 20 years on",
        "url": "https://doi.org/10.1093/nar/gkaa977",
    },
    "mcsa2018": {
        "title": "M-CSA: a database of enzyme mechanisms and catalytic sites",
        "url": "https://doi.org/10.1093/nar/gkx1012",
    },
    "mcsa_download": {
        "title": "M-CSA curated data download",
        "url": "https://www.ebi.ac.uk/thornton-srv/m-csa/download/",
    },
}
