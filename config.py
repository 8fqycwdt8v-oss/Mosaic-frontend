"""
MOSAIC Configuration
Central configuration for all paths and model parameters.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----- Checkpoint Paths -----
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
KERNEL_METRIC_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "kernel_metric_network.pt")
FAISS_INDEX_PATH = os.path.join(CHECKPOINTS_DIR, "faiss_index.bin")
REACTION_DB_PATH = os.path.join(CHECKPOINTS_DIR, "reaction_database.pkl")
EXPERT_ADAPTERS_DIR = os.path.join(CHECKPOINTS_DIR, "expert_adapters")

# ----- Model Parameters -----
FP_SIZE = 1024
INPUT_DIM = FP_SIZE * 3 * 2  # (RDKit + Morgan) * 3 (reactant, diff, product) = 6144
NUM_CLASSES = 2285  # Number of named reaction classes (KMN output dim)
FAISS_NPROBE = 5  # Number of cells to probe during FAISS search

# ----- LLM Configuration -----
BASE_MODEL_NAME = "unsloth/Meta-Llama-3.1-8B-Instruct"
HF_HOME_PATH = os.environ.get("HF_HOME", os.path.join(BASE_DIR, "hf_cache"))
MAX_SEQ_LENGTH = 2048

# ----- Default Prediction Parameters -----
DEFAULT_N_EXPERTS = 3
DEFAULT_BEAM_SIZE = 20
DEFAULT_BEAM_GROUPS = 2
DEFAULT_RETURN_SEQUENCES = 20
DEFAULT_DIVERSITY_PENALTY = 0.1

# ----- Prompt Template (matches the training format) -----
INSTRUCTION_TEMPLATE = """### Input:
Product (SMILES): {product}
Reactant (SMILES): {reactant}
Reaction SMARTS: """

RESPONSE_FIELDS = [
    "Reagents (SMILES)",
    "Solvent (SMILES)",
    "Product Name",
    "Reactant Name",
    "Solvent Name",
    "Reaction Procedure",
    "Reaction Name and Classification",
    "Yield and Characterization",
]
