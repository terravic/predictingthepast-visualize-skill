---
name: predictingthepast-visualize
description: >
  Ancient text restoration, geographical attribution, chronological dating,
  contextualization, and interactive visual dashboard generation via Aeneas (Latin)
  and Ithaca (Ancient Greek). Use when asked to restore damaged inscriptions, date
  ancient texts, locate provenance on an interactive map, find epigraphic
  parallels, or visualize epigraphic neural predictions.
---

# Predicting The Past (Visualize)

Predicting The Past (Visualize) provides neural epigraphic intelligence for ancient texts using the **Aeneas** (Latin) and **Ithaca** (Ancient Greek) models. It performs five analytical tasks:

1. **Text Restoration**: Probabilistic gap filling with beam search and per-step saliency tracking.
2. **Geographical Attribution**: Mediterranean provenance prediction across historical provinces and regions.
3. **Chronological Attribution**: Discretized dating across 160 ten-year intervals between 800 BCE and 800 CE.
4. **Contextualization**: Semantic and epigraphic parallel inscription retrieval with Trismegistos linkage.
5. **Embedding Generation**: 384-dimensional dense representation extraction.

All predictions are synthesized into a self-contained, interactive **HTML Dashboard (`dashboard.html`)** featuring Mediterranean provenance mapping, chronological epoch distributions, a digital epigraphic stone simulator with grazing raking light controls, Latin proper name entity detection, and parallel inscription concordances with a 3-way Light / Dark / System theme selector.

---

## Prerequisites & Legal Compliance

### 1. Legal Guard Verification
Before executing inference or presenting results, verify that `.licenses/predictingthepast-visualize_LICENSE.txt` exists in the workspace root.
- If absent, display the license terms, paper citations, and dataset acknowledgments to the user.
- Create `.licenses/predictingthepast-visualize_LICENSE.txt` recording the notification and UTC timestamp.
- The unified orchestrator `scripts/run_pipeline.py` enforces this check automatically.

### 2. Mandatory Citations in Responses
When presenting results to the user, include the respective paper citations:
- **Aeneas (Latin)**: Assael, Y., Sommerschield, T., Cooley, A. et al. Contextualizing ancient texts with generative neural networks. *Nature* 645, 141–147 (2025). https://doi.org/10.1038/s41586-025-09292-5
- **Ithaca (Ancient Greek)**: Assael, Y., Sommerschield, T., Shillingford, B. et al. Restoring and attributing ancient texts using deep neural networks. *Nature* 603, 280–283 (2022). https://doi.org/10.1038/s41586-022-04448-z

### 3. Probabilistic Disclaimer
Remind the user that all neural outputs are probabilistic hypotheses requiring validation by professional epigraphists against stone autopsies.

---

## Inscription Markup Reference

When soliciting or formatting damaged epigraphic texts, use standardized Leiden markup conventions:

- **`?` (Known-Length Gap)**: Predict exactly one character at this position.
  - *Example*: `primurudem basilia donat in ??????????rtis`
- **`#` (Unknown-Length Gap)**: Predict a sequence of unknown length at this position.
  - *Example*: `donat in #rtis`
- **`-` (Preserved Damage / Fixed Gap)**: Missing or damaged character that should **not** be restored.
  - *Example*: `prolixin---s fecit`
- **`_` (Preserved Damage / Variable Gap)**: Missing section of unknown length that should **not** be restored.
  - *Example*: `prolixin_s fecit`

---

## Pre-Flight Checks & Complexity Warnings

Before launching full neural inference, evaluate input complexity and warn the user when appropriate:

1. **Restoration Complexity**: If the input contains more than **10** `?` characters or uses `#` with `--restore_max_len > 10`:
   - Warn: *"This restoration involves N characters which scales computation time (~10 s per character on CPU). Do you wish to proceed or restore section by section?"*
2. **Long Text Windowing**: If the input text exceeds **750 characters**:
   - The text is automatically divided into 33% overlapping windows (25 to 750 characters each).
   - Warn: *"This text is N characters long and will be processed across W overlapping windows. Attribution scores will be averaged across windows."*

---

## Interactive Dashboard Output

When generating or updating the interactive HTML dashboard, write the standalone HTML file to the target output directory as `dashboard.html`.

### Dashboard Features
- **3-Way Theme Selector**: Icon-only Light / Dark / System selector in the top header with live OS preference sync, dynamically updating card backgrounds, text, charts, and map tile layers.
- **Epigraphic Stone Squeeze Simulator**: Interactive raking light angle slider simulating grazing solar illumination over preserved and restored stone lettering.
- **Mediterranean Provenance Map**: Region probability markers and contextual findspots.
- **Chronological Dating Distribution**: 160-bin timeline chart with historical epoch demarcations and Top/Mean year callouts.
- **Restoration Hypotheses Explorer**: Monospaced table with proper name recognition (`led-proper-names.txt`).
- **Parallel Inscription Concordance**: Cards with Trismegistos linkage and shared lexical token highlighting.
- **Scholarly Export Suite**: One-click export for TEI-EpiDoc XML, LaTeX Critical Apparatus, BibTeX citations, and raw inference JSON.

---

## Unified Execution Workflow

Run the unified orchestrator `scripts/run_pipeline.py` to preprocess, run inference, and generate the visual dashboard in a single command:

```bash
# Neural Inference Execution
python3 scripts/run_pipeline.py \
    --language=latin \
    --input="primurudem basilia donat in ??????????rtis" \
    --attribute --restore --contextualize \
    --output_dir=output/inscription_01/

# Offline Synthetic Mock Mode (Testing & Verification)
python3 scripts/run_pipeline.py \
    --language=latin \
    --input="primurudem basilia donat in ??????????rtis" \
    --attribute --restore --contextualize \
    --mock \
    --output_dir=output/mock_run/
```

---

## Modular Script Execution

For fine-grained control, individual pipeline stages can be executed independently:

### Step 1: Preprocessing & Text Sanitation
```bash
python3 scripts/preprocess.py \
    --language=latin \
    --input="Primurudem [Basilia] donat in ??????????rtis" \
    --output_file=output/cleaned.txt
```

### Step 2: Neural Inference & Mock Engine
```bash
python3 scripts/run_inference.py \
    --language=latin \
    --input_file=output/cleaned.txt \
    --attribute --restore --contextualize --embedding \
    --output_json=output/results.json \
    --mock
```

### Step 3: Interactive Dashboard Generation
```bash
python3 scripts/visualize_results.py \
    --input=output/results.json \
    --output=output/dashboard.html
```

---

## Local HTTP Server

To serve the generated dashboard for browser viewing:
```bash
python3 -m http.server 8080 --directory output/
```

---

## Dataset Acknowledgments

- **Epigraphic Database Roma (EDR)**: Available under CC-BY 4.0 on [Zenodo](https://zenodo.org/records/3575495) and [edr-edr.it](http://edr-edr.it/).
- **Epigraphic Database Heidelberg (EDH)**: Available under CC-BY-SA 4.0 on [Zenodo](https://zenodo.org/records/3575155) and [edh.ub.uni-heidelberg.de](https://edh.ub.uni-heidelberg.de/).
- **Epigraphic Database Clauss-Slaby (EDCS_ETL)**: Available under CC-BY 4.0 on [Zenodo](https://zenodo.org/records/7072337) and [manfredclauss.de](http://www.manfredclauss.de/).
- **Searchable Greek Inscriptions (PHI)**: Packard Humanities Institute under Fair Use Research License on [inscriptions.packhum.org](https://inscriptions.packhum.org).
