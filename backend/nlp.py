"""
NLP utilities for MOSAIC.
Text comparison, edit distance, and prediction parsing.
"""
import re
from difflib import SequenceMatcher

import Levenshtein
import numpy as np
import pandas as pd


def levenshtein_distance(text1: str, text2: str) -> int:
    """Calculate the Levenshtein distance between two texts."""
    return Levenshtein.distance(text1, text2)


def get_edit_distances(text: str, df: pd.DataFrame, column: str = "paragraphText") -> np.ndarray:
    """
    Compare text to a column in a dataframe using Levenshtein distance.

    Returns:
        Array of distances, one per row.
    """
    return np.array([levenshtein_distance(text, row) for row in df[column].values])


def get_smarts_from_prediction(pred_text: str) -> str:
    """Extract the reaction SMARTS from a model prediction text."""
    smarts = pred_text.split("Reaction SMARTS: ")[-1]
    smarts = smarts.split("Reagents (SMILES):")[0]
    if smarts.endswith("|"):
        smarts = smarts[:-1]
        pipe_idx = smarts.find("|")
        if pipe_idx >= 0:
            smarts = smarts[:pipe_idx]
    return smarts.strip()


def parse_prediction_fields(pred_text: str) -> dict:
    """
    Parse a model prediction text into structured fields.

    Returns:
        Dictionary with keys for each extracted field.
    """
    fields = {}

    def _extract(text, start_key, end_key=None):
        if start_key not in text:
            return ""
        val = text.split(start_key)[-1]
        if end_key and end_key in val:
            val = val.split(end_key)[0]
        return val.strip()

    fields["reaction_smarts"] = get_smarts_from_prediction(pred_text)
    fields["reagents"] = _extract(pred_text, "Reagents (SMILES):", "Solvent (SMILES):")
    fields["solvent"] = _extract(pred_text, "Solvent (SMILES):", "Product Name:")
    fields["product_name"] = _extract(pred_text, "Product Name:", "Reactant Name:")
    fields["reactant_name"] = _extract(pred_text, "Reactant Name:", "Solvent Name:")
    fields["solvent_name"] = _extract(pred_text, "Solvent Name:", "Reaction Procedure")
    fields["procedure"] = _extract(pred_text, "Reaction Procedure:\n", "Reaction Name and Classification:")
    if not fields["procedure"]:
        fields["procedure"] = _extract(pred_text, "Procedure:\n", "Reaction Name")
    fields["reaction_class"] = _extract(pred_text, "Reaction Name and Classification:", "Yield and Characterization:")
    fields["yield_info"] = _extract(pred_text, "Yield and Characterization:")

    return fields


def highlight_differences_html(text1: str, text2: str) -> tuple[str, str]:
    """
    Generate HTML-formatted strings with color-coded differences.

    Returns:
        Tuple of (formatted_text1, formatted_text2).
    """
    def tokenize(text):
        return re.findall(r"\S+|\s+", text)

    tokens1 = tokenize(text1)
    tokens2 = tokenize(text2)
    matcher = SequenceMatcher(None, tokens1, tokens2)

    formatted1, formatted2 = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        chunk1 = "".join(tokens1[i1:i2])
        chunk2 = "".join(tokens2[j1:j2])
        if tag == "equal":
            span = f'<span style="background-color: #90EE90">{chunk1}</span>'
            formatted1.append(span)
            formatted2.append(span)
        elif tag == "replace":
            formatted1.append(f'<span style="background-color: #FFD700">{chunk1}</span>')
            formatted2.append(f'<span style="background-color: #FFD700">{chunk2}</span>')
        elif tag == "delete":
            formatted1.append(f'<span style="background-color: #FFB6C6">{chunk1}</span>')
        elif tag == "insert":
            formatted2.append(f'<span style="background-color: #ADD8E6">{chunk2}</span>')

    return "".join(formatted1), "".join(formatted2)
