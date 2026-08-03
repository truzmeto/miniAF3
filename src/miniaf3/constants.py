"""Protein vocabulary and atom constants used throughout the pipeline."""

AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
AA_ORDER = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_ID = {aa: i for i, aa in enumerate(AA_ORDER)}
UNK_ID = AA_TO_ID["X"]
PAD_ID = len(AA_ORDER)
VOCAB_SIZE = PAD_ID + 1

# A compact model predicts a residue backbone rather than AF3's all-atom output.
ATOM_NAMES = ("N", "CA", "C", "O")
CA_INDEX = 1

