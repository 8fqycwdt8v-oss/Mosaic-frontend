# MOSAIC Frontend

Streamlit-based web interface for **MOSAIC** (Mixture Of Specialized Agents for Informed Chemistry) — an AI-assisted chemical synthesis prediction system.

MOSAIC uses 2,498 fine-tuned Llama 3.1-8B expert models, each specialized for a different region of chemical reaction space, to predict complete reaction conditions from input reaction SMILES.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

## Project Structure

```
Mosaic-frontend/
├── app.py                  # Streamlit frontend application
├── config.py               # Central configuration (paths, model params)
├── requirements.txt        # Python dependencies
├── backend/
│   ├── __init__.py
│   ├── chemistry.py        # Molecular fingerprinting, SMILES utilities
│   ├── model.py            # KernelMetricNetwork definition & loading
│   ├── nlp.py              # Text comparison & prediction parsing
│   └── prediction.py       # Full prediction pipeline (routing + LLM)
├── checkpoints/            # Place checkpoint files here
│   └── .gitkeep
└── data/                   # Optional data files
    └── .gitkeep
```

## Checkpoint Files

Place the following files in `checkpoints/` before running predictions:

| File | Description |
|------|-------------|
| `kernel_metric_network.pt` | Trained routing network weights |
| `faiss_index.bin` | FAISS index for expert domain lookup |
| `reaction_database.pkl` | Reaction database (pandas DataFrame) |
| `expert_adapters/Expert_<ID>/` | LoRA adapter directories for each expert |

## Features

- **Reaction Input**: Enter reaction SMILES with real-time validation and molecule visualization
- **Expert Routing**: Route reactions to the most relevant specialized experts
- **Full Prediction**: Generate complete reaction conditions (reagents, solvents, procedures, yields)
- **Expert Explorer**: Browse expert domains and their reaction type distributions
- **Reference Matching**: Find similar known reactions from the training database

## Based On

[MOSAIC](https://github.com/haoteli/MOSAIC) — original research implementation.
