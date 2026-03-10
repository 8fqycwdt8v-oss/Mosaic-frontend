"""
MOSAIC Prediction Pipeline.
Orchestrates the full prediction flow: fingerprinting → expert routing → LLM generation.
"""
import os
import pickle
from dataclasses import dataclass, field

import faiss
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend.chemistry import (
    create_rxn_fingerprint,
    parse_reaction_smiles,
    pass_check,
)
from backend.model import KernelMetricNetwork, load_kernel_metric_network
from backend.nlp import (
    get_edit_distances,
    get_smarts_from_prediction,
    parse_prediction_fields,
)
from config import (
    BASE_MODEL_NAME,
    DEFAULT_BEAM_GROUPS,
    DEFAULT_BEAM_SIZE,
    DEFAULT_DIVERSITY_PENALTY,
    DEFAULT_N_EXPERTS,
    DEFAULT_RETURN_SEQUENCES,
    EXPERT_ADAPTERS_DIR,
    FAISS_INDEX_PATH,
    FAISS_NPROBE,
    FP_SIZE,
    HF_HOME_PATH,
    INSTRUCTION_TEMPLATE,
    KERNEL_METRIC_CHECKPOINT,
    MAX_SEQ_LENGTH,
    REACTION_DB_PATH,
)


@dataclass
class ExpertInfo:
    """Information about a single expert domain."""
    expert_id: int
    centroid_distance: float
    total_reactions: int
    reaction_types: dict  # {reaction_name: percentage}


@dataclass
class PredictionResult:
    """A single prediction from one expert."""
    expert_id: int
    expert_rank: int
    prediction_index: int
    raw_text: str
    parsed_fields: dict
    reaction_smarts: str


@dataclass
class ReactionPrediction:
    """Complete prediction output for a single reaction."""
    reaction_smiles: str
    experts: list[ExpertInfo]
    predictions: list[PredictionResult]
    references: list[dict] = field(default_factory=list)


class MosaicPredictor:
    """
    Main prediction class that loads all required models and runs the
    MOSAIC prediction pipeline.
    """

    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._kernel_model = None
        self._faiss_index = None
        self._reaction_db = None
        self._base_model = None
        self._tokenizer = None
        self._loaded_expert_id = None

    @property
    def is_ready(self) -> bool:
        """Check if all required components are loaded."""
        return (
            self._kernel_model is not None
            and self._faiss_index is not None
        )

    def get_missing_components(self) -> list[str]:
        """List checkpoint files that are missing."""
        missing = []
        if not os.path.exists(KERNEL_METRIC_CHECKPOINT):
            missing.append(f"Kernel Metric Network checkpoint: {KERNEL_METRIC_CHECKPOINT}")
        if not os.path.exists(FAISS_INDEX_PATH):
            missing.append(f"FAISS index: {FAISS_INDEX_PATH}")
        if not os.path.exists(REACTION_DB_PATH):
            missing.append(f"Reaction database: {REACTION_DB_PATH}")
        if not os.path.isdir(EXPERT_ADAPTERS_DIR):
            missing.append(f"Expert adapters directory: {EXPERT_ADAPTERS_DIR}")
        return missing

    def load_routing_components(self):
        """Load the kernel metric network and FAISS index (lightweight)."""
        self._kernel_model = load_kernel_metric_network(
            KERNEL_METRIC_CHECKPOINT, device=self.device,
        )
        self._faiss_index = faiss.read_index(FAISS_INDEX_PATH)
        self._faiss_index.nprobe = FAISS_NPROBE

        if os.path.exists(REACTION_DB_PATH):
            self._reaction_db = pd.read_pickle(REACTION_DB_PATH)

    def load_base_llm(self, progress_callback=None):
        """
        Load the base Llama model and tokenizer.
        This is the heavy operation (~16GB for 8B model).
        """
        os.environ["HF_HOME"] = HF_HOME_PATH

        if progress_callback:
            progress_callback("Loading tokenizer...")
        self._tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        if progress_callback:
            progress_callback("Loading base model (this may take a few minutes)...")
        self._base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self._loaded_expert_id = None

    def _load_expert_adapter(self, expert_id: int):
        """Load a LoRA adapter for a specific expert domain."""
        if self._loaded_expert_id == expert_id:
            return

        adapter_path = os.path.join(EXPERT_ADAPTERS_DIR, f"Expert_{expert_id}")
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(
                f"Expert adapter not found: {adapter_path}"
            )

        # Reload base model with new adapter
        self._base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self._base_model = PeftModel.from_pretrained(
            self._base_model, adapter_path,
        )
        self._base_model.eval()
        self._loaded_expert_id = expert_id

    def route_reaction(
        self, rxn: str, n_experts: int = DEFAULT_N_EXPERTS,
    ) -> list[ExpertInfo]:
        """
        Route a reaction to the best expert domains using the kernel metric
        network and FAISS index.

        Args:
            rxn: Reaction SMILES "reactants>>products".
            n_experts: Number of top experts to return.

        Returns:
            List of ExpertInfo objects ranked by proximity.
        """
        if not self.is_ready:
            raise RuntimeError("Routing components not loaded. Call load_routing_components() first.")

        fp = create_rxn_fingerprint(rxn, fp_size=FP_SIZE, use_chirality=True)
        if fp is None:
            raise ValueError(f"Could not generate fingerprint for: {rxn}")

        # Concatenate as: reactant, diff, product
        rxn_fp = np.concatenate((fp[1], fp[2], fp[0]), axis=-1)

        with torch.no_grad():
            feat_tensor = torch.from_numpy(rxn_fp).view(1, -1).float().to(self.device)
            embedding = self._kernel_model.get_embeddings(feat_tensor)
            embedding = embedding.cpu().numpy().reshape(1, -1)

        distances, cell_ids = self._faiss_index.quantizer.search(embedding, k=n_experts)

        experts = []
        for k in range(n_experts):
            expert_id = int(cell_ids[0][k])
            info = ExpertInfo(
                expert_id=expert_id,
                centroid_distance=float(distances[0][k]),
                total_reactions=0,
                reaction_types={},
            )

            if self._reaction_db is not None:
                sub_df = self._reaction_db[
                    self._reaction_db["quadrant"].values == expert_id
                ]
                info.total_reactions = len(sub_df)
                if len(sub_df) > 0 and "namerxndef" in sub_df.columns:
                    counts = sub_df["namerxndef"].value_counts()
                    info.reaction_types = {
                        name: round(100 * count / len(sub_df), 2)
                        for name, count in counts.items()
                    }

            experts.append(info)

        return experts

    def generate_predictions(
        self,
        rxn: str,
        expert_id: int,
        beam_size: int = DEFAULT_BEAM_SIZE,
        beam_groups: int = DEFAULT_BEAM_GROUPS,
        return_sequences: int = DEFAULT_RETURN_SEQUENCES,
        diversity_penalty: float = DEFAULT_DIVERSITY_PENALTY,
        progress_callback=None,
    ) -> list[PredictionResult]:
        """
        Generate predictions using a specific expert model.

        Args:
            rxn: Reaction SMILES.
            expert_id: The expert domain ID to use.
            beam_size: Beam search width.
            beam_groups: Number of beam groups for diverse beam search.
            return_sequences: Number of sequences to return.
            diversity_penalty: Penalty for diversity in beam search.

        Returns:
            List of PredictionResult objects.
        """
        if self._base_model is None or self._tokenizer is None:
            raise RuntimeError("Base LLM not loaded. Call load_base_llm() first.")

        if progress_callback:
            progress_callback(f"Loading Expert {expert_id} adapter...")
        self._load_expert_adapter(expert_id)

        reactants, products = parse_reaction_smiles(rxn)
        prompt = INSTRUCTION_TEMPLATE.format(
            product=".".join(products),
            reactant=".".join(reactants),
        )

        if progress_callback:
            progress_callback(f"Generating predictions with Expert {expert_id}...")

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self._base_model.generate(
                **inputs,
                max_new_tokens=MAX_SEQ_LENGTH,
                num_beams=beam_size,
                num_beam_groups=beam_groups,
                num_return_sequences=return_sequences,
                diversity_penalty=diversity_penalty,
                do_sample=False,
            )

        results = []
        for idx, output in enumerate(outputs):
            text = self._tokenizer.decode(output, skip_special_tokens=True)
            # Remove the prompt portion
            if prompt in text:
                text = text[text.index(prompt) + len(prompt):]

            if pass_check(text):
                parsed = parse_prediction_fields(text)
                results.append(PredictionResult(
                    expert_id=expert_id,
                    expert_rank=0,
                    prediction_index=len(results),
                    raw_text=text,
                    parsed_fields=parsed,
                    reaction_smarts=parsed.get("reaction_smarts", ""),
                ))

        return results

    def find_references(
        self, procedure_text: str, expert_id: int, n_references: int = 3,
    ) -> list[dict]:
        """
        Find the closest reference reactions in the training database
        for a given predicted procedure text.
        """
        if self._reaction_db is None:
            return []

        sub_df = self._reaction_db[
            self._reaction_db["quadrant"].values == expert_id
        ]
        if len(sub_df) == 0:
            return []

        distances = get_edit_distances(procedure_text, sub_df)
        sorted_indices = np.argsort(distances)

        refs = []
        for j in range(min(n_references, len(sorted_indices))):
            idx = sorted_indices[j]
            row = sub_df.iloc[idx]
            refs.append({
                "rank": j + 1,
                "distance": int(distances[idx]),
                "reaction": row.get("reaction", ""),
                "smiles": row.get("smiles", ""),
                "paragraph": row.get("paragraphText", ""),
            })

        return refs

    def predict_full(
        self,
        rxn: str,
        n_experts: int = DEFAULT_N_EXPERTS,
        beam_size: int = DEFAULT_BEAM_SIZE,
        beam_groups: int = DEFAULT_BEAM_GROUPS,
        return_sequences: int = DEFAULT_RETURN_SEQUENCES,
        diversity_penalty: float = DEFAULT_DIVERSITY_PENALTY,
        n_references: int = 1,
        progress_callback=None,
    ) -> ReactionPrediction:
        """
        Run the complete MOSAIC prediction pipeline:
        1. Route the reaction to top experts.
        2. Generate predictions with each expert.
        3. Find reference reactions.

        Returns:
            A ReactionPrediction with all results.
        """
        if progress_callback:
            progress_callback("Routing reaction to experts...")
        experts = self.route_reaction(rxn, n_experts)

        all_predictions = []
        all_references = []

        for rank, expert in enumerate(experts):
            if progress_callback:
                progress_callback(
                    f"Generating with Expert {rank + 1}/{n_experts} "
                    f"(ID: {expert.expert_id})..."
                )

            try:
                preds = self.generate_predictions(
                    rxn, expert.expert_id,
                    beam_size=beam_size,
                    beam_groups=beam_groups,
                    return_sequences=return_sequences,
                    diversity_penalty=diversity_penalty,
                    progress_callback=progress_callback,
                )
                for p in preds:
                    p.expert_rank = rank + 1

                all_predictions.extend(preds)

                # Find references for the first valid prediction
                if preds and self._reaction_db is not None:
                    procedure = preds[0].parsed_fields.get("procedure", "")
                    if procedure:
                        refs = self.find_references(
                            procedure, expert.expert_id, n_references,
                        )
                        all_references.extend(refs)
            except FileNotFoundError:
                # Expert adapter not available — skip
                continue

        return ReactionPrediction(
            reaction_smiles=rxn,
            experts=experts,
            predictions=all_predictions,
            references=all_references,
        )
