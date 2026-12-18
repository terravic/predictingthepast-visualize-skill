# Predicting The Past (Visualize)

## 1. Overview
The `predictingthepast-visualize` skill provides neural epigraphic intelligence for ancient Latin and Ancient Greek inscriptions using the **Aeneas** (Latin) and **Ithaca** (Ancient Greek) models. The system performs five analytical tasks:
- **Text Restoration**: Probabilistic gap reconstruction for damaged characters and phrases using beam search and attention tracking.
- **Geographical Provenance Attribution**: Attribution across ancient Mediterranean administrative provinces and regions.
- **Chronological Dating**: Probability distribution estimation across 160 ten-year intervals spanning 800 BCE to 800 CE.
- **Contextualization**: Semantic and epigraphic parallel inscription retrieval with Trismegistos linkage.
- **Dense Vector Embedding**: Extraction of 384-dimensional dense representation vectors.

![Epigraphic Analysis Workflow and Dashboard Overview](assets/workflow_overview.jpg)

Results are compiled into a self-contained, interactive **HTML Dashboard (`dashboard.html`)** containing an interactive Mediterranean provenance map, a chronological distribution chart with historical epoch demarcations, an annotated restoration explorer with Latin proper name detection, and a contextualization concordance card grid.

---

## 2. Non-Technical User Guide

This skill is designed to help researchers, students, and museum curators analyze damaged ancient stone inscriptions without requiring technical programming expertise.

### How Inscriptions Are Formatted
When submitting a damaged inscription, standard bracket conventions (known as Leiden notation) indicate missing or illegible letters:
- Use `?` for each single missing letter you want the model to restore. For example, `in ??????????rtis` represents ten missing letters before the ending `rtis`.
- Use `#` if an unknown number of letters are missing and you want the model to guess the sequence length and text.
- Use `-` for damaged or lost letters that should remain blank without restoration.

---

### Real-World Usage Examples

#### Example 1: Restoring a Damaged Latin Dedication
A fragmentary limestone inscription found in Roman Italy contains damaged words:
```text
primurudem basilia donat in ??????????rtis
```
**What the skill does**:
1. Identifies the ten missing letters (`??????????`) as `templum ma`, reconstructing the phrase to `primurudem basilia donat in templum martis` ("...donates a basilica to the temple of Mars").
2. Detects the proper name *Basilia* and mythological dedication *Martis* using historical name records.
3. Estimates the most probable date of creation (around 225 CE) and historical region (Italy / Central Mediterranean).
4. Displays matching parallel inscriptions from published epigraphic corpora (such as the Epigraphic Database Heidelberg).

#### Example 2: Dating and Localizing an Ancient Greek Decree
A bronze tablet records an official civic decree:
```text
ετους σ μηνος πανημου ??????????? αγαθηι τυχηι εδοξεν τηι βουληι
```
**What the skill does**:
1. Restores the missing administrative formula.
2. Plots the estimated geographic origin on the interactive Mediterranean map.
3. Calculates the chronological dating curve across historical epochs (Classical, Hellenistic, Roman Provincial, Late Antiquity).

---

### Viewing Results in the Visual Dashboard
When the analysis finishes, open `dashboard.html` in any web browser to explore:
- **4D Provenance & Geodesic Network Map**: Displays predicted regions with proportional probability markers, geodesic network arcs connecting provenance to parallel findspots, and an interactive chronological epoch filter (-800 BCE to 800 CE).
- **Bivariate Linguistic Saliency Comparator**: Side-by-side character-level attention matrix contrasting features driving Chronological Dating (Amber) vs Geographical Provenance (Purple), with dominant delta modes and key anchor token analysis.
- **Epigraphic Entity & Formula Tagger**: Identifies ancient Greek civic magistracies (*archon*, *strategos*), deity invocations (*Apollo*, *Zeus*, *Agathe Tyche*), and Latin consular/administrative formulas.
- **2D Semantic Embedding Space Projection (PCA)**: Projects the 384-dimensional dense transformer representation into 2D space alongside benchmark epigraphic genre clusters (Imperial Edicts, Sacred Votives, Civic Decrees, Funerary Epitaphs, Milestones).
- **Digital Epigraphic Stone Simulator**: Simulates chiseled stone lettering with 5 epigraphic materials (Limestone, Parian Marble, Travertine, Porphyry, Bronze), red lead rubrication (*Minium*) infill, and solar raking light angle controls.
- **Timeline Graph**: Shows dating probability across ancient historical periods with peak and average dates.
- **Parallels Concordance Grid**: Shows related ancient texts with Trismegistos reference links and shared lexical stem counts.
- **Scholarly Export Suite**: Instant one-click export for TEI-EpiDoc XML (Leiden-in-XML compliant), LaTeX Critical Apparatus, BibTeX citations, and raw JSON.
- **Theme Selector**: Switch between Light, Dark, and System (live OS preference) viewing modes using the icon-only 3-way selector in the header.

---

## 3. Prerequisites & Installation

### System Requirements
- Operating System: Linux, macOS, or Windows
- Python: Version 3.10 or higher
- Dependencies: Listed in `requirements.txt` (`jax`, `predictingthepast`, `pytest`, `numpy`)

### Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Command-Line Workflows

### Unified Pipeline Execution
Run the end-to-end pipeline to preprocess, execute inference, and generate the visual dashboard:

```bash
# Run with Latin text in offline mock mode
python3 scripts/run_pipeline.py \
    --language=latin \
    --input="primurudem basilia donat in ??????????rtis" \
    --attribute --restore --contextualize \
    --mock \
    --output_dir=output/latin_demo/

# Run with Ancient Greek text in offline mock mode
python3 scripts/run_pipeline.py \
    --language=greek \
    --input="ετους σ μηνος πανημου ??????????? αγαθηι τυχηι" \
    --attribute --restore --contextualize \
    --mock \
    --output_dir=output/greek_demo/
```

### Generated Files
- `output/preprocessed.txt`: Normalized text filtered to the target language alphabet.
- `output/results.json`: Structured JSON containing predictions, saliency arrays, and metadata.
- `output/dashboard.html`: Standalone interactive HTML dashboard.

### Running Modular Scripts Independently
Each analysis step can also be run as a standalone script:

```bash
# Step 1: Sanitation
python3 scripts/preprocess.py \
    --language=latin \
    --input="Primurudem [Basilia] donat in ??????????rtis" \
    --output_file=output/cleaned.txt

# Step 2: Neural Inference
python3 scripts/run_inference.py \
    --language=latin \
    --input_file=output/cleaned.txt \
    --attribute --restore --contextualize --embedding \
    --output_json=output/results.json \
    --mock

# Step 3: Visualization
python3 scripts/visualize_results.py \
    --input=output/results.json \
    --output=output/dashboard.html
```

### Running the Test Suite
Execute the automated test suite from the repository root:
```bash
pytest -v tests/
```

---

## 5. Repository File Structure

```
predictingthepast-visualize/
├── LICENSE                           # Apache License, Version 2.0
├── SKILL.md                          # Skill orchestration instructions
├── README.md                         # Project documentation and user guide
├── requirements.txt                  # Python dependencies
├── SKILL_LICENSES.md                 # Upstream license registry
├── .licenses/                        # Legal compliance records
│   └── predictingthepast-visualize_LICENSE.txt
├── documents/
│   └── prd.md                        # Product Requirement Document
├── assets/
│   ├── output_schema.json            # JSON schema for inference outputs
│   ├── sample_latin.txt              # Sample synthetic Latin inscription
│   ├── sample_greek.txt              # Sample synthetic Greek inscription
│   └── workflow_overview.jpg         # Workflow and dashboard overview diagram
├── references/
│   ├── led-region-sub.txt            # Latin region name lookup table
│   ├── iphi-region-sub.txt           # Greek region name lookup table
│   ├── led-region-sub-loc.json       # Latin Mediterranean coordinates
│   ├── iphi-region-sub-loc.json      # Greek Mediterranean coordinates
│   ├── led-proper-names.txt          # Latin proper name lexicon
│   └── output_format.md              # JSON output format documentation
├── scripts/
│   ├── preprocess.py                 # Text normalization and Leiden parser
│   ├── run_inference.py              # Neural inference and mock engine
│   ├── visualize_results.py          # Interactive HTML dashboard generator
│   └── run_pipeline.py               # Unified pipeline orchestrator
└── tests/
    ├── conftest.py                   # Pytest fixtures and mock synthetic data
    ├── test_preprocess.py            # Unit tests for text normalization
    ├── test_inference.py             # Unit tests for windowing and attribution
    ├── test_visualize.py             # Unit tests for dashboard rendering
    ├── test_pipeline.py              # Integration tests for pipeline execution
    └── test_legal_guard.py           # Unit tests for compliance checks
```

---

## 6. Academic Citations & Legal Acknowledgments

### Paper Citations
- **Aeneas (Latin Epigraphy)**:
  Assael, Y., Sommerschield, T., Cooley, A. et al. Contextualizing ancient texts with generative neural networks. *Nature* 645, 141–147 (2025). https://doi.org/10.1038/s41586-025-09292-5
- **Ithaca (Ancient Greek Epigraphy)**:
  Assael, Y., Sommerschield, T., Shillingford, B. et al. Restoring and attributing ancient texts using deep neural networks. *Nature* 603, 280–283 (2022). https://doi.org/10.1038/s41586-022-04448-z

### Corpus Acknowledgments
- **Epigraphic Database Roma (EDR)**: Available under CC-BY 4.0 on [Zenodo](https://zenodo.org/records/3575495) and [edr-edr.it](http://edr-edr.it).
- **Epigraphic Database Heidelberg (EDH)**: Available under CC-BY-SA 4.0 on [Zenodo](https://zenodo.org/records/3575155) and [edh.ub.uni-heidelberg.de](https://edh.ub.uni-heidelberg.de/).
- **Epigraphic Database Clauss-Slaby (EDCS_ETL)**: Available under CC-BY 4.0 on [Zenodo](https://zenodo.org/records/7072337) and [manfredclauss.de](http://www.manfredclauss.de/).
- **Searchable Greek Inscriptions (PHI)**: Packard Humanities Institute under Fair Use Research License on [inscriptions.packhum.org](https://inscriptions.packhum.org).

### Disclaimer
All neural restorations, attributions, dates, and parallels are probabilistic statistical inferences and must not be treated as authoritative epigraphic proofs without autopsy verification.

---

## 7. License

This project is licensed under the **Apache License, Version 2.0**. See the [LICENSE](LICENSE) file for the full license text.
