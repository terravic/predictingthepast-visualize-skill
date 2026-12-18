# Product Requirement Document (PRD)
## Project: predictingthepast-visualize Agent Skill

---

## 1. Executive Summary & Mission

The `predictingthepast-visualize` skill provides neural epigraphic analysis of ancient texts using the Aeneas (Latin) and Ithaca (Ancient Greek) models. It provides five analytical capabilities:
1. Probabilistic Text Restoration
2. Geographical Provenance Attribution
3. Chronological Attribution (800 BCE to 800 CE across 160 ten-year intervals)
4. Contextualization and Parallel Concordance Retrieval
5. Dense 384-dimensional Vector Embedding Generation

In addition to command-line analysis, the skill compiles multi-task predictions into a standalone, interactive HTML dashboard (`dashboard.html`) featuring a 3-way Light / Dark / System theme selector, interactive Mediterranean maps, chronological distribution charts, a digital epigraphic stone squeeze simulator with raking light controls, restoration hypotheses with named entity detection, and parallel inscription cards.

---

## 2. User Stories & Scope

### 2.1 Target Personas
- Digital Epigraphists & Historians: Domain researchers requiring granular restoration hypotheses, proper name verification, chronological probability distributions, and provenance mapping.
- Autonomous Agents & Workflows: Automated workflows querying ancient text attributions, embeddings, and parallels programmatically via JSON interfaces or generating visual dashboards.
- Museum Curators & Educators: Users seeking accessible visual representations of damaged inscriptions, simulated stone squeezes, and contextual historical parallels.

### 2.2 In-Scope Capabilities
- Text Preprocessing & Sanitation: Normalization of epigraphic Leiden conventions, case folding, accent stripping (Greek), Roman numeral conversion (Latin), and validation of gap syntax.
- Multi-Task Inference: Execution of Aeneas and Ithaca inference pipelines with sliding window chunking for long inscriptions (>750 characters).
- High-Fidelity Mock Engine: Deterministic offline mode generating valid synthetic predictions matching target schemas without GPU/JAX dependencies.
- Interactive Web Visualization: Single-file HTML output featuring an icon-only 3-way Light / Dark / System theme selector, Mediterranean map integration, chronological timelines, digital stone simulator, monospaced hypothesis tables with Latin proper name detection, and contextualization cards.
- Dashboard Generation: Direct generation of `dashboard.html` in the specified output directory for browser and viewer rendering.
- License Compliance & Legal Guard: Automated detection of licensing terms, persistent tracking of user notification in workspace directories, and strict attribution schemas.

### 2.3 Out-of-Scope Capabilities
- Real-time OCR from raw stone photography (inscriptions must be provided as transcribed text).
- Database ingestion or persistent modification of upstream epigraphic corpora (EDH, EDR, EDCS, PHI).
- Languages outside Classical Latin and Ancient Greek (e.g., Demotic, Coptic, Hebrew, Etruscan).

---

## 3. Technical Architecture

### 3.1 Interaction Architecture
The predictingthepast-visualize architecture operates across four distinct abstraction layers: the User/Agent Orchestrator, Text Sanitation Engine, Inference/Mock Runtime, and Visualization Engine.

```
+--------------------------------------------------------------------------------+
|                            User / Agent Interface                              |
+---------------------------------------+----------------------------------------+
                                        |
                                        v
                        +-------------------------------+
                        |           SKILL.md            |
                        | (Agent System Instructions &  |
                        |  Legal Guard Specification)   |
                        +---------------+---------------+
                                        |
+---------------------------------------+----------------------------------------+
| scripts/run_pipeline.py (Unified Orchestrator & CLI Facade)                    |
+-------------------+-------------------+-------------------+--------------------+
                    |                   |                   |
                    v                   v                   v
          +-------------------+ +-------------------+ +-------------------+
          | scripts/          | | scripts/          | | scripts/          |
          | preprocess.py     | | run_inference.py  | | visualize_res.py  |
          | (Text Sanitation) | | (JAX & Mock Engine)| | (HTML Dashboard)  |
          +-------------------+ +-------------------+ +-------------------+
                    |                   |                   |
                    v                   v                   v
          [preprocessed.txt]    [results.json]       [dashboard.html]
```

### 3.2 Data Flow & Component Interaction Sequence
1. The user or agent invokes `scripts/run_pipeline.py` with raw text, target language, and task flags.
2. Legal Guard verification checks for `.licenses/predictingthepast-visualize_LICENSE.txt`. If absent, license terms are recorded upon user notification.
3. `scripts/preprocess.py` sanitizes text against language-specific character sets and validates gap syntax (`?`, `#`, `-`, `_`).
4. `scripts/run_inference.py` evaluates windowing requirements (>750 characters split into 33% overlapping chunks).
5. The neural model (or `--mock` synthetic engine) computes attribution, beam-search restorations, parallel similarities, and embeddings.
6. `scripts/visualize_results.py` consumes the resulting JSON, crosses geographical coordinates against `references/*-loc.json` and lexical terms against `references/led-proper-names.txt`, and generates `dashboard.html`.

---

## 4. Functional Requirements

### 4.1 Module 1: Preprocessing & Leiden Sanitation (`scripts/preprocess.py`)
- FR-1.1 (Latin Pipeline): Converts text to lowercase, maps Arabic digits and Roman numerals to `'0'`, strips Leiden brackets (`[]`, `()`, `<>`) while retaining internal text, removes punctuation, and enforces the Latin alphabet vocabulary (`abcdefghiklmnopqrstuvxyz` plus `0 . - _ ? # <space>`).
- FR-1.2 (Greek Pipeline): Converts text to lowercase, applies Unicode NFD normalization to strip combining diacritical marks (category `Mn`), normalizes lunate sigmas (`ϲ` to `σ`), strips editorial curly brackets `{...}`, retains text within angle brackets `<...>` and parentheses `(...)`, normalizes double brackets `〚〛` to `[]`, maps Arabic digit sequences to `'0'`, and enforces the Greek alphabet vocabulary (`αβγδεζηθικλμνξοπρςστυφχψωϛ` plus `0 . - _ ? # <space>`).
- FR-1.3 (Validation Rules): Validates minimum input length (>= 25 characters) and raises warnings to pad with hyphens (`-`). Rejects invalid gap configurations: consecutive `##` or adjacent combinations `?#` / `#?`.

### 4.2 Module 2: Neural Inference & Mock Engine (`scripts/run_inference.py`)
- FR-2.1 (Execution Modes): Supports full neural inference via JAX and `predictingthepast` checkpoints, as well as a `--mock` flag that executes completely offline without hardware acceleration or external network access.
- FR-2.2 (Windowing & Aggregation): Inscriptions exceeding 750 characters are divided into overlapping windows (33% overlap). Geographical probability distributions and 160-bin chronological probability arrays are averaged across windows. Restorations and contextualization parallels are aggregated per window.
- FR-2.3 (Geographical Attribution): Computes probabilities across ancient Mediterranean regions, enriching output records with region names from `references/led-region-sub.txt` or `references/iphi-region-sub.txt`.
- FR-2.4 (Chronological Attribution): Computes probability distributions across 160 ten-year bins spanning 800 BCE to 800 CE. Calculates the argmax peak (`top_year`) and probability-weighted mean (`weighted_average_year`).
- FR-2.5 (Text Restoration): Executes beam search across missing characters (`?` for fixed single character, `#` for variable length sequence). Outputs top predictions with confidence scores and character-level prediction saliency maps.
- FR-2.6 (Contextualization Retrieval): Retrieves top-K parallel inscriptions with metadata including record number, Trismegistos identifier (`TMid`), geographic provenance, dating range, and cosine similarity.
- FR-2.7 (Embedding Generation): Generates 384-dimensional dense semantic vectors when `--embedding` is requested.

### 4.3 Module 3: HTML Dashboard Generation (`scripts/visualize_results.py`)
- FR-3.1 (Theme Management): Features an icon-only 3-way theme selector (Light / Dark / System) in the top header with live OS preference sync, dynamically updating CSS properties, map tile layers, and charts.
- FR-3.2 (4D Geographic Provenance & Geodesic Arcs): Integrates Leaflet.js and offline SVG fallback to render an interactive map centered on the Mediterranean basin. Plots regional attribution probability markers and draws quadratic/great-circle geodesic network arcs connecting predicted provenance to contextual parallel findspots. Includes an interactive chronological epoch filter bar (-800 BCE to 800 CE) dynamically filtering active sites.
- FR-3.3 (Bivariate Linguistic Saliency Comparator): Side-by-side comparative character-level attention matrix contrasting features driving Chronological Dating (Amber) vs Geographical Provenance (Purple), with dominant delta modes and key anchor token extraction.
- FR-3.4 (Chronological Epoch Timeline): Visualizes the 160-bin distribution from 800 BCE to 800 CE. Highlights historical epochs (Archaic, Classical, Hellenistic, Roman Republic, Roman Empire, Late Antiquity) with distinct callouts for Top Year (blue) and Weighted Average Year (red).
- FR-3.5 (Digital Epigraphic Stone Simulator): Stone reconstruction display featuring chiseled lettering, restored character highlighting, 5 epigraphic material shaders (Limestone, Parian Marble, Travertine, Porphyry, Bronze), red lead rubrication (*Minium*) infill, and an interactive grazing raking light angle slider (RTI simulation).
- FR-3.6 (2D Semantic Embedding Space Projection): Projects 384-dimensional dense transformer representation into 2D PCA coordinate space alongside benchmark epigraphic genre clusters (Imperial Edicts, Sacred Votives, Civic Decrees, Funerary Epitaphs, Milestones).
- FR-3.7 (Restoration Explorer & Epigraphic Entity Tagger): Monospaced display comparing original text, missing indices, and top beam-search candidates. Implements lexical matching against Greek civic magistracies (*archon*, *strategos*), deity invocations (*Apollo*, *Zeus*, *Agathe Tyche*), and Latin proper names/titles.
- FR-3.8 (Parallel Concordance Cards): Responsive grid of contextualization cards with Trismegistos links, similarity progress bars, and shared token highlighting.
- FR-3.9 (Scholarly Export Suite): Modal research suite providing instant export for TEI-EpiDoc XML (Leiden-in-XML compliant), LaTeX Critical Apparatus, BibTeX citations, and raw JSON.
- FR-3.10 (Attribution & Disclaimers): Formats academic citations (Ithaca 2022, Aeneas 2025) and dataset acknowledgements (EDR, EDH CC-BY-SA 4.0, EDCS_ETL, PHI) with clear disclaimers regarding probabilistic outputs.

### 4.4 Module 4: Unified Orchestration (`scripts/run_pipeline.py`)
- FR-4.1 (CLI Pipeline): Provides a single CLI entry point accepting input text or input files, executing preprocessing, inference, and visualization, and saving outputs (`preprocessed.txt`, `results.json`, `dashboard.html`) into the specified directory.
- FR-4.2 (Legal Guard Check): Automates verification of `.licenses/predictingthepast-visualize_LICENSE.txt` and logs consent prior to pipeline execution.

---

## 5. Non-Functional Requirements

### 5.1 Performance & Resource Constraints
- In Mock Mode (`--mock`), execution of the full pipeline (preprocessing, inference generation, and dashboard rendering) must complete within 2.0 seconds on standard CPU hardware.
- Memory footprint in mock mode must remain below 150 MB.
- Dashboard HTML files must be completely self-contained, requiring zero local backend runtime beyond a standard web browser or static HTTP server.

### 5.2 Security & Data Privacy
- Synthetic Data Guardrail: All sample texts, test fixtures, and mock corpora must be entirely synthetic epigraphic records.
- Zero Protected Health Information (PHI) and zero Personally Identifiable Information (PII) are permitted within any test suite or codebase file.
- Path isolation: All file operations must use relative pathing or explicitly parameterized paths. No external telemetry or unsolicited network calls are permitted.

### 5.3 Legal, Licensing & Compliance
- Core License: Apache License 2.0. All source files must include Apache 2.0 headers.
- Epigraphic Database Heidelberg (EDH): Distributed under CC-BY-SA 4.0. Model inferences consuming this data are permitted; direct data extracts retain ShareAlike obligations.
- Epigraphic Database Roma (EDR) & Clauss-Slaby (EDCS_ETL): Attributed under CC-BY 4.0.
- Searchable Greek Inscriptions (PHI): Used under Fair Use research license. No raw dump redistribution permitted; citations to David Packard and PHI required.

---

## 6. Error Handling & Edge Cases Matrix

| Error Condition | Trigger Condition | System Behavior | Recovery / User Guidance |
| :--- | :--- | :--- | :--- |
| Insufficient Text Length | Cleaned input text < 25 characters | Emit stderr warning; proceed without auto-padding | Recommend user pad text with `-` characters to reach 25 characters. |
| Consecutive Wildcards | Text contains `##` | `preprocess.py` emits `ERROR:` and exits with code 1 | Instruct user to replace multiple consecutive `#` with a single `#`. |
| Adjacent Gap Markers | Text contains `?#` or `#?` | `preprocess.py` emits `ERROR:` and exits with code 1 | Instruct user to separate fixed-length `?` from variable-length `#`. |
| Unsupported Characters | Text contains digits or non-alphabet symbols | Character is mapped to `'0'` (digits) or stripped/converted to space | User text is sanitized automatically; warning logged if major alterations occur. |
| Missing Task Selection | No task flags (`--attribute`, `--restore`, `--contextualize`) | `run_inference.py` exits with code 1 | Display CLI help indicating at least one task is required. |
| Restoration Without Markers | `--restore` passed without `?` or `#` | Emit warning; skip restoration task; proceed with remaining tasks | Suggest adding `?` or `#` markers if restoration was intended. |
| Overlength Text | Text exceeds 750 characters | Split into overlapping 750-char windows (33% overlap); average attribution | Advise user of multi-window execution and compound computation time. |
| Missing Model Files (Offline/No-JAX) | Checkpoints not found in `models_dir` and `--mock` not specified | Download attempted from GCS; if offline, exits with code 1 | Instruct user to pass `--mock` for offline execution without JAX models. |
| Missing License Acceptance | `.licenses/predictingthepast-visualize_LICENSE.txt` missing | Display license and citations; create file with timestamp | Automated creation upon acknowledgement; allows pipeline to proceed. |

---

## 7. Verification & Acceptance Criteria

1. Preprocessing Sanitation: Pass 100% of unit tests covering Latin numeral mapping, bracket stripping, Greek accent removal, lunate sigma conversion, and gap marker validation.
2. Inference Schema Integrity: Ensure all output JSON files conform to `references/output_format.md` across Latin and Greek models for single and multi-window inputs.
3. Dashboard Interactivity: Confirm `dashboard.html` renders maps, chronological timelines, stone squeeze simulator, proper name badges, theme toggle, and parallel cards with zero JavaScript console errors.
4. Test Suite Execution: All tests in `tests/` pass with exit code 0 via `pytest tests/`.
5. Code Quality: Standard Apache 2.0 headers and verified syntax across all code and documentation files.
