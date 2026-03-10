"""
MOSAIC - Streamlit Frontend
AI-Assisted Chemical Synthesis Prediction using Mixture of Experts.
"""
import io
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from backend.chemistry import (
    canonicalize,
    mol_to_png,
    parse_reaction_smiles,
    rxn_to_png,
    validate_reaction_smiles,
)
from backend.nlp import highlight_differences_html, parse_prediction_fields

st.set_page_config(
    page_title="MOSAIC",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1a73e8, #34a853);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        color: #5f6368;
        font-size: 1.1rem;
        margin-top: -10px;
        margin-bottom: 20px;
    }
    .expert-card {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 10px;
        background: #fafafa;
    }
    .prediction-card {
        border-left: 4px solid #1a73e8;
        padding: 15px;
        margin: 10px 0;
        background: #f8f9fa;
        border-radius: 0 8px 8px 0;
    }
    .reference-card {
        border-left: 4px solid #34a853;
        padding: 15px;
        margin: 10px 0;
        background: #f0f7f0;
        border-radius: 0 8px 8px 0;
    }
    .status-ready { color: #34a853; font-weight: bold; }
    .status-missing { color: #ea4335; font-weight: bold; }
    .metric-box {
        text-align: center;
        padding: 10px;
        border-radius: 8px;
        background: #e8f0fe;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def init_predictor():
    """Initialize or return the cached MosaicPredictor."""
    if "predictor" not in st.session_state:
        st.session_state.predictor = None
        st.session_state.predictor_status = "not_loaded"
    return st.session_state.predictor


def display_molecule(smiles: str, caption: str = "", width: int = 350, height: int = 250):
    """Render and display a molecule image from SMILES."""
    png = mol_to_png(smiles, width, height)
    if png:
        st.image(png, caption=caption, use_container_width=False)
    else:
        st.warning(f"Could not render: {smiles}")


def display_reaction(rxn_smarts: str, caption: str = ""):
    """Render and display a reaction image."""
    png = rxn_to_png(rxn_smarts)
    if png:
        st.image(png, caption=caption, use_container_width=True)
    else:
        st.warning(f"Could not render reaction: {rxn_smarts}")


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Settings")

    st.markdown("### Expert Routing")
    n_experts = st.slider(
        "Number of experts to consult",
        min_value=1, max_value=10, value=3,
        help="How many specialized experts to query for each reaction.",
    )

    st.markdown("### Generation Parameters")
    beam_size = st.slider("Beam size", 1, 50, 20)
    beam_groups = st.slider("Beam groups", 1, 10, 2)
    return_sequences = st.slider("Return sequences", 1, 50, 20)
    diversity_penalty = st.slider(
        "Diversity penalty", 0.0, 2.0, 0.1, step=0.05,
    )

    st.markdown("### Reference Search")
    n_references = st.slider("References per prediction", 0, 10, 1)

    st.markdown("---")
    st.markdown("### System Status")

    # Check component availability
    from config import (
        KERNEL_METRIC_CHECKPOINT,
        FAISS_INDEX_PATH,
        REACTION_DB_PATH,
        EXPERT_ADAPTERS_DIR,
    )

    components = {
        "Kernel Network": os.path.exists(KERNEL_METRIC_CHECKPOINT),
        "FAISS Index": os.path.exists(FAISS_INDEX_PATH),
        "Reaction DB": os.path.exists(REACTION_DB_PATH),
        "Expert Adapters": os.path.isdir(EXPERT_ADAPTERS_DIR)
        and len(os.listdir(EXPERT_ADAPTERS_DIR)) > 0,
    }

    for name, ready in components.items():
        icon = "+" if ready else "-"
        css_class = "status-ready" if ready else "status-missing"
        label = "Ready" if ready else "Missing"
        st.markdown(
            f"**{name}**: <span class='{css_class}'>{label}</span>",
            unsafe_allow_html=True,
        )

    all_ready = all(components.values())
    routing_ready = components["Kernel Network"] and components["FAISS Index"]


# ── Main Content ─────────────────────────────────────────────────────────────

st.markdown('<p class="main-header">MOSAIC</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">'
    "Mixture Of Specialized Agents for Informed Chemistry — "
    "AI-Assisted Chemical Synthesis Prediction"
    "</p>",
    unsafe_allow_html=True,
)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_predict, tab_explore, tab_about = st.tabs(
    ["Predict Reaction", "Explore Experts", "About"],
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB: PREDICT REACTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_predict:
    st.markdown("### Enter a Reaction")
    st.markdown(
        "Provide a reaction SMILES in the format: "
        "`reactants>>products` (use `.` to separate multiple components)."
    )

    col_input, col_examples = st.columns([3, 1])

    with col_examples:
        st.markdown("**Example reactions:**")
        examples = {
            "Buchwald-Hartley": "c1ccc(Br)cc1.NC1CCCCC1>>c1ccc(NC2CCCCC2)cc1",
            "Suzuki Coupling": "c1ccc(B(O)O)cc1.c1ccc(Br)cc1>>c1ccc(-c2ccccc2)cc1",
            "Williamson Ether": "OCC1CO1.BrCCCCBr>>OCC1CO1.BrCCCCOCC2CO2",
        }
        for name, smi in examples.items():
            if st.button(name, key=f"ex_{name}", use_container_width=True):
                st.session_state["rxn_input"] = smi

    with col_input:
        rxn_input = st.text_area(
            "Reaction SMILES",
            value=st.session_state.get("rxn_input", ""),
            height=80,
            placeholder="e.g., c1ccc(Br)cc1.NC1CCCCC1>>c1ccc(NC2CCCCC2)cc1",
            label_visibility="collapsed",
        )

    # ── Validate & Preview ───────────────────────────────────────────────────
    if rxn_input.strip():
        is_valid, err_msg = validate_reaction_smiles(rxn_input.strip())

        if is_valid:
            st.success("Valid reaction SMILES")
            reactants, products = parse_reaction_smiles(rxn_input.strip())

            col_r, col_arrow, col_p = st.columns([5, 1, 5])
            with col_r:
                st.markdown("**Reactants**")
                for r in reactants:
                    display_molecule(r, caption=r)
            with col_arrow:
                st.markdown("")
                st.markdown("")
                st.markdown(
                    "<div style='text-align:center; font-size:2rem; "
                    "margin-top:50px;'>→</div>",
                    unsafe_allow_html=True,
                )
            with col_p:
                st.markdown("**Products**")
                for p in products:
                    display_molecule(p, caption=p)
        else:
            st.error(err_msg)

    # ── Run Prediction ───────────────────────────────────────────────────────
    st.markdown("---")

    if not routing_ready:
        st.info(
            "**Checkpoint files are required to run predictions.** "
            "Please place the following files in the `checkpoints/` directory:\n\n"
            "1. `kernel_metric_network.pt` — Trained routing network weights\n"
            "2. `faiss_index.bin` — FAISS index for expert lookup\n"
            "3. `reaction_database.pkl` — Reaction database (pandas DataFrame)\n"
            "4. `expert_adapters/Expert_<ID>/` — LoRA adapter folders for each expert\n\n"
            "Once checkpoint files are in place, refresh this page."
        )
    else:
        run_col1, run_col2 = st.columns([1, 3])
        with run_col1:
            run_routing = st.button(
                "Route to Experts",
                type="secondary",
                use_container_width=True,
                disabled=not rxn_input.strip(),
            )
            run_full = st.button(
                "Full Prediction",
                type="primary",
                use_container_width=True,
                disabled=not (rxn_input.strip() and all_ready),
            )

        # ── Expert Routing Only ──────────────────────────────────────────────
        if run_routing and rxn_input.strip():
            from backend.prediction import MosaicPredictor

            with st.spinner("Loading routing components..."):
                predictor = init_predictor()
                if predictor is None:
                    predictor = MosaicPredictor()
                    predictor.load_routing_components()
                    st.session_state.predictor = predictor
                    st.session_state.predictor_status = "routing_loaded"

            with st.spinner("Routing reaction to experts..."):
                try:
                    experts = predictor.route_reaction(
                        rxn_input.strip(), n_experts=n_experts,
                    )
                    st.session_state["last_experts"] = experts
                except Exception as e:
                    st.error(f"Routing failed: {e}")
                    experts = []

            if experts:
                st.markdown("### Expert Routing Results")
                for i, expert in enumerate(experts):
                    with st.expander(
                        f"Expert #{i+1} — ID {expert.expert_id} "
                        f"(distance: {expert.centroid_distance:.2f})",
                        expanded=(i == 0),
                    ):
                        col_m1, col_m2 = st.columns(2)
                        col_m1.metric("Total Reactions", expert.total_reactions)
                        col_m2.metric(
                            "Distance", f"{expert.centroid_distance:.2f}",
                        )

                        if expert.reaction_types:
                            st.markdown("**Reaction type distribution:**")
                            for rtype, pct in list(expert.reaction_types.items())[:10]:
                                st.progress(
                                    min(pct / 100.0, 1.0),
                                    text=f"{rtype}: {pct:.1f}%",
                                )

        # ── Full Prediction ──────────────────────────────────────────────────
        if run_full and rxn_input.strip():
            from backend.prediction import MosaicPredictor

            predictor = init_predictor()
            progress_bar = st.progress(0, text="Initializing...")
            status_text = st.empty()

            step = 0
            total_steps = 2 + n_experts  # loading + routing + n experts

            def update_progress(msg):
                nonlocal step
                step += 1
                progress_bar.progress(
                    min(step / total_steps, 1.0), text=msg,
                )
                status_text.text(msg)

            try:
                if predictor is None:
                    predictor = MosaicPredictor()
                    st.session_state.predictor = predictor

                if st.session_state.predictor_status != "routing_loaded":
                    update_progress("Loading routing components...")
                    predictor.load_routing_components()

                if predictor._base_model is None:
                    update_progress("Loading base LLM...")
                    predictor.load_base_llm(progress_callback=update_progress)

                st.session_state.predictor_status = "full_loaded"

                result = predictor.predict_full(
                    rxn_input.strip(),
                    n_experts=n_experts,
                    beam_size=beam_size,
                    beam_groups=beam_groups,
                    return_sequences=return_sequences,
                    diversity_penalty=diversity_penalty,
                    n_references=n_references,
                    progress_callback=update_progress,
                )

                progress_bar.progress(1.0, text="Done!")
                st.session_state["last_result"] = result

            except Exception as e:
                st.error(f"Prediction failed: {e}")
                result = None

            if result:
                st.markdown("---")
                st.markdown("### Prediction Results")

                # Expert summary
                st.markdown("#### Experts Consulted")
                expert_cols = st.columns(min(len(result.experts), 4))
                for i, expert in enumerate(result.experts):
                    with expert_cols[i % len(expert_cols)]:
                        st.markdown(
                            f'<div class="metric-box">'
                            f"<b>Expert {i+1}</b><br>"
                            f"ID: {expert.expert_id}<br>"
                            f"Distance: {expert.centroid_distance:.2f}<br>"
                            f"Reactions: {expert.total_reactions}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                # Predictions
                st.markdown("#### Generated Predictions")
                if not result.predictions:
                    st.warning(
                        "No valid predictions were generated. "
                        "Try adjusting beam search parameters."
                    )
                else:
                    for pred in result.predictions:
                        with st.expander(
                            f"Expert {pred.expert_rank} — "
                            f"Prediction {pred.prediction_index + 1}",
                            expanded=(pred.prediction_index == 0),
                        ):
                            # Reaction SMARTS visualization
                            if pred.reaction_smarts:
                                display_reaction(
                                    pred.reaction_smarts,
                                    caption="Predicted reaction",
                                )

                            fields = pred.parsed_fields
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.markdown(f"**Reagents:** {fields.get('reagents', 'N/A')}")
                                st.markdown(f"**Solvent:** {fields.get('solvent', 'N/A')}")
                                st.markdown(f"**Product Name:** {fields.get('product_name', 'N/A')}")
                                st.markdown(f"**Reactant Name:** {fields.get('reactant_name', 'N/A')}")
                            with col_b:
                                st.markdown(f"**Solvent Name:** {fields.get('solvent_name', 'N/A')}")
                                st.markdown(f"**Reaction Class:** {fields.get('reaction_class', 'N/A')}")
                                st.markdown(f"**Yield:** {fields.get('yield_info', 'N/A')}")

                            if fields.get("procedure"):
                                st.markdown("**Procedure:**")
                                st.text(fields["procedure"])

                            # Raw output
                            with st.expander("Raw model output"):
                                st.code(pred.raw_text, language=None)

                # References
                if result.references:
                    st.markdown("#### Reference Reactions")
                    for ref in result.references:
                        with st.expander(
                            f"Reference {ref['rank']} "
                            f"(edit distance: {ref['distance']})"
                        ):
                            st.markdown(f"**Reaction:** {ref['reaction']}")
                            if ref["smiles"]:
                                display_reaction(ref["smiles"], caption="Reference")
                            if ref["paragraph"]:
                                st.markdown("**Procedure:**")
                                st.text(ref["paragraph"])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB: EXPLORE EXPERTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_explore:
    st.markdown("### Explore Expert Domains")
    st.markdown(
        "Browse the expert domains to understand what types of reactions "
        "each specialized model handles."
    )

    if not os.path.exists(REACTION_DB_PATH):
        st.info(
            "The reaction database is required to explore expert domains. "
            "Place `reaction_database.pkl` in the `checkpoints/` directory."
        )
    else:
        import pandas as pd

        @st.cache_data
        def load_reaction_db():
            return pd.read_pickle(REACTION_DB_PATH)

        try:
            df = load_reaction_db()

            col_stats1, col_stats2, col_stats3 = st.columns(3)
            col_stats1.metric("Total Reactions", f"{len(df):,}")

            if "quadrant" in df.columns:
                n_domains = df["quadrant"].nunique()
                col_stats2.metric("Expert Domains", f"{n_domains:,}")

            if "namerxndef" in df.columns:
                n_types = df["namerxndef"].nunique()
                col_stats3.metric("Reaction Types", f"{n_types:,}")

            st.markdown("---")

            # Expert browser
            if "quadrant" in df.columns:
                expert_ids = sorted(df["quadrant"].unique())
                selected_expert = st.selectbox(
                    "Select Expert ID",
                    expert_ids,
                    index=0,
                )

                sub_df = df[df["quadrant"] == selected_expert]
                st.markdown(f"**Expert {selected_expert}** — {len(sub_df)} reactions")

                if "namerxndef" in sub_df.columns:
                    rxn_dist = sub_df["namerxndef"].value_counts().head(15)
                    st.bar_chart(rxn_dist)

                # Show sample reactions
                st.markdown("**Sample Reactions:**")
                display_cols = [
                    c for c in ["smiles", "namerxndef", "yield", "product_name", "reactant_name"]
                    if c in sub_df.columns
                ]
                if display_cols:
                    st.dataframe(
                        sub_df[display_cols].head(20),
                        use_container_width=True,
                    )

        except Exception as e:
            st.error(f"Error loading reaction database: {e}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB: ABOUT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_about:
    st.markdown("### About MOSAIC")
    st.markdown("""
**MOSAIC** (Mixture Of Specialized Agents for Informed Chemistry) is a system
that fine-tunes the Llama 3.1-8B-Instruct model into **2,498 specialized
chemistry experts**. Each expert is trained on a specific region of chemical
reaction space, defined by Voronoi tessellation of molecular fingerprints.

#### How It Works

1. **Reaction Fingerprinting**: Input reactions are converted to combined
   RDKit + Morgan fingerprints (6,144-dimensional vectors).

2. **Kernel Metric Network**: A small neural network embeds the fingerprints
   into a 128-dimensional latent space.

3. **Expert Routing**: A FAISS index finds the nearest Voronoi centroids,
   identifying which specialized experts are most relevant.

4. **Expert Prediction**: The selected expert model (base Llama + LoRA adapter)
   generates detailed reaction conditions including reagents, solvents,
   procedures, and expected yields.

5. **Reference Matching**: Predicted procedures are compared against the
   training database to find the most similar known reactions.

#### Architecture

- **Base Model**: Meta Llama 3.1-8B-Instruct
- **Fine-tuning**: LoRA (rank 16) with two-stage training
- **Routing Network**: 3-layer MLP (6144 → 256 → 128 → 2498)
- **Index**: FAISS IVF for fast nearest-neighbor lookup

#### Citation

If you use MOSAIC in your research, please cite the original paper.
See the [GitHub repository](https://github.com/haoteli/MOSAIC) for details.
    """)

    st.markdown("---")
    st.markdown("### Checkpoint Files")
    st.markdown("""
The following checkpoint files are required to run predictions. Place them in
the `checkpoints/` directory:

| File | Description |
|------|-------------|
| `kernel_metric_network.pt` | Trained routing network weights |
| `faiss_index.bin` | FAISS index for expert domain lookup |
| `reaction_database.pkl` | Reaction database (pandas DataFrame with `quadrant`, `namerxndef`, `smiles`, `paragraphText` columns) |
| `expert_adapters/Expert_<ID>/` | LoRA adapter directories for each expert model |
    """)

    st.markdown("### Directory Structure")
    st.code("""
checkpoints/
├── kernel_metric_network.pt
├── faiss_index.bin
├── reaction_database.pkl
└── expert_adapters/
    ├── Expert_0/
    │   ├── adapter_config.json
    │   └── adapter_model.safetensors
    ├── Expert_1/
    │   └── ...
    └── Expert_2497/
        └── ...
    """, language=None)
