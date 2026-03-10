"""
Chemistry utilities for MOSAIC.
Handles molecular fingerprinting, SMILES canonicalization, and molecule rendering.
"""
import io
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Draw


def create_rxn_fingerprint(rxn: str, fp_size: int = 1024, use_chirality: bool = True):
    """
    Create a combined reaction fingerprint from a reaction SMILES string.

    The fingerprint concatenates RDKit (path-based) and Morgan (circular)
    fingerprints for both reactants and products.

    Args:
        rxn: Reaction SMILES in the format "reactants>>products".
        fp_size: Size of each fingerprint vector.
        use_chirality: Whether to consider stereochemistry.

    Returns:
        A list [product_fp, reactant_fp, difference_fp] where each is a numpy
        array, or None if fingerprint generation fails.
    """
    fpgen = AllChem.GetRDKitFPGenerator(maxPath=4, fpSize=fp_size)

    rsmi, psmi = rxn.split(">>")
    rct_mol = Chem.MolFromSmiles(rsmi)
    prd_mol = Chem.MolFromSmiles(psmi)

    if rct_mol is None or prd_mol is None:
        return None

    rfp = _mol_fingerprint(rct_mol, fpgen, fp_size, use_chirality)
    pfp = _mol_fingerprint(prd_mol, fpgen, fp_size, use_chirality)

    if rfp is None or pfp is None:
        return None

    return [pfp, rfp, pfp - rfp]


def _mol_fingerprint(mol, fpgen, fp_size: int, use_chirality: bool):
    """Generate combined RDKit + Morgan fingerprint for a single molecule."""
    try:
        morgan_bit = AllChem.GetMorganFingerprintAsBitVect(
            mol=mol, radius=2, nBits=fp_size,
            useFeatures=False, useChirality=use_chirality,
        )
        morgan_fp = np.empty(fp_size, dtype=int)
        DataStructs.ConvertToNumpyArray(morgan_bit, morgan_fp)

        rdkit_fp = np.array(fpgen.GetFingerprint(mol).ToList())
        return np.concatenate((rdkit_fp, morgan_fp), axis=-1)
    except Exception:
        return None


def canonicalize(smiles: str, keep_stereo: bool = True) -> str:
    """Canonicalize a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol, isomericSmiles=keep_stereo)


def parse_reaction_smiles(rxn: str, keep_stereo: bool = True):
    """
    Parse a reaction SMILES into canonicalized reactant and product lists.

    Args:
        rxn: Reaction SMILES "reactants>>products" (dot-separated components).

    Returns:
        Tuple of (reactant_list, product_list) with canonical SMILES.
    """
    reactants_str, products_str = rxn.split(">>")
    reactants = [canonicalize(r, keep_stereo) for r in reactants_str.split(".")]
    products = [canonicalize(p, keep_stereo) for p in products_str.split(".")]
    return reactants, products


def validate_reaction_smiles(rxn: str) -> tuple[bool, str]:
    """
    Validate a reaction SMILES string.

    Returns:
        Tuple of (is_valid, error_message).
    """
    if ">>" not in rxn:
        return False, "Reaction must contain '>>' separating reactants and products."
    parts = rxn.split(">>")
    if len(parts) != 2:
        return False, "Reaction must have exactly one '>>' separator."
    reactants_str, products_str = parts
    if not reactants_str.strip():
        return False, "Reactants side is empty."
    if not products_str.strip():
        return False, "Products side is empty."

    for smi in reactants_str.split("."):
        if Chem.MolFromSmiles(smi.strip()) is None:
            return False, f"Invalid reactant SMILES: {smi}"
    for smi in products_str.split("."):
        if Chem.MolFromSmiles(smi.strip()) is None:
            return False, f"Invalid product SMILES: {smi}"

    return True, ""


def mol_to_png(smiles: str, width: int = 400, height: int = 300) -> bytes:
    """Render a molecule SMILES to PNG bytes."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return b""
    Draw.rdDepictor.SetPreferCoordGen(True)
    d2d = Draw.MolDraw2DCairo(width, height)
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    return d2d.GetDrawingText()


def rxn_to_png(rxn_smarts: str, width: int = 900, height: int = 300) -> bytes:
    """Render a reaction SMARTS/SMILES to PNG bytes."""
    try:
        rxn = AllChem.ReactionFromSmarts(rxn_smarts, useSmiles=True)
        d2d = Draw.MolDraw2DCairo(width, height)
        d2d.DrawReaction(rxn, highlightByReactant=True)
        d2d.FinishDrawing()
        return d2d.GetDrawingText()
    except Exception:
        return b""


def pass_check(answer: str) -> bool:
    """Check that a model prediction contains all required output fields."""
    required_fields = [
        "Reagents (SMILES)",
        "Solvent (SMILES)",
        "Product Name",
        "Reactant Name",
        "Solvent Name",
        "Reaction Procedure",
        "Reaction Name and Classification",
        "Yield and Characterization",
    ]
    return all(field in answer for field in required_fields)
