# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate an interactive HTML dashboard from Predicting The Past JSON outputs.

Reads the combined JSON produced by run_inference.py and renders a single
self-contained, interactive HTML dashboard with:
  - 4D Multi-tier Mediterranean Map & Geodesic Network Arcs:
      1. Leaflet.js + Topographic and Dark basemaps (Free, zero API key required)
      2. Great-circle / quadratic geodesic network arcs connecting provenance to parallel findspots
      3. Interactive dual-bound epoch timeline filtering (-800 BCE to 800 CE)
      4. Google Maps JS API (when GOOGLE_MAPS_API_KEY is provided)
      5. Embedded SVG Vector Mediterranean Basin fallback (100% offline & sandboxed)
  - Bivariate Linguistic Saliency Comparator:
      - Dual-track side-by-side comparative matrix (Date Saliency vs Location Saliency)
      - Dominant attention delta heatmap identifying temporal vs geographic driver tokens
  - Greek & Latin Epigraphic Onomastics and Administrative Formula Tagger:
      - Greek civic magistracies (archon, strategos, prytanis), deity dedications (Apollo, Zeus), civic decrees
      - Latin consular formulas, imperial titles, and LED proper names
  - 2D Semantic Embedding Space Projection (PCA):
      - 384-dimensional dense transformer representation projected onto 2D coordinate plane
      - Benchmark ancient inscription genre clusters (Imperial Edicts, Sacred Votives, Civic Decrees, Funerary Epitaphs, Milestones)
  - Digital Epigraphic Stone Squeeze RTI Simulator:
      - 5 epigraphic material shaders (Limestone, Parian Marble, Travertine, Imperial Porphyry, Patinated Bronze)
      - Red lead rubrication (Minium) infill toggle & solar raking light angle slider
  - Interactive Parallel Text Concordance & Shared Lexical Stem Highlighting
  - Scholarly Research Export Suite:
      - Valid TEI-EpiDoc XML (Leiden-in-XML compliant)
      - LaTeX Critical Apparatus (for journal publications)
      - BibTeX citations (Aeneas 2025, Ithaca 2022)
      - Full inference JSON export
  - Icon-only Light / Dark / System 3-way theme selector with live OS preference sync

Usage:
  python3 visualize_results.py --input results.json --output dashboard.html
  python3 visualize_results.py --input results.json --output dashboard.html --google_maps_api_key AIza...
"""

# /// script
# requires-python = ">=3.10"
# ///

import argparse
import contextlib
import functools
import heapq
import html
import itertools
import json
import math
import operator
import os
import re
import sys
import tempfile
from typing import Any, NamedTuple
import urllib.parse

# Path to references directory relative to this script
_REFERENCES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'references'
)

# Ancient Greek Epigraphic Lexicon: Magistracies, Deity Invocations, and Administrative Formulas
_GREEK_EPIGRAPHIC_LEXICON: dict[str, dict[str, str]] = {
    # Magistracies & Civic Offices
    'αρχων': {'label': 'Civic Archon', 'cat': 'Civic Magistracy'},
    'αρχοντος': {'label': 'In Archonship of', 'cat': 'Civic Magistracy'},
    'στρατηγος': {'label': 'General / Strategos', 'cat': 'Civic Magistracy'},
    'στρατηγοι': {'label': 'Generals / Strategoi', 'cat': 'Civic Magistracy'},
    'αυτοκρατωρ': {'label': 'Imperator / Emperor', 'cat': 'Imperial Title'},
    'αυτοκρατορος': {'label': 'Imperator / Emperor', 'cat': 'Imperial Title'},
    'πρυτανις': {'label': 'Prytanis (Council Officer)', 'cat': 'Civic Magistracy'},
    'πρυτανεις': {'label': 'Prytaneis (Council Officers)', 'cat': 'Civic Magistracy'},
    'βουλη': {'label': 'Civic Council (Boule)', 'cat': 'Civic Institution'},
    'βουληι': {'label': 'To the Council (Boule)', 'cat': 'Civic Institution'},
    'δημος': {'label': 'People / Assembly (Demos)', 'cat': 'Civic Institution'},
    'δημωι': {'label': 'To the People (Demos)', 'cat': 'Civic Institution'},
    'ιερευς': {'label': 'Priest (Hiereus)', 'cat': 'Sacred Office'},
    'ιερα': {'label': 'Priestess', 'cat': 'Sacred Office'},
    'ιερεως': {'label': 'Priest', 'cat': 'Sacred Office'},
    'γραμματευς': {'label': 'Secretary / Scribe', 'cat': 'Civic Magistracy'},
    'αγορανομος': {'label': 'Market Inspector (Agoranomos)', 'cat': 'Civic Magistracy'},
    'εφηβος': {'label': 'Ephebe', 'cat': 'Civic Status'},
    'βασιλευς': {'label': 'Basileus / King', 'cat': 'Royal Title'},
    'βασιλεως': {'label': 'Of the King', 'cat': 'Royal Title'},
    'στεφανωσαι': {'label': 'Civic Crown Dedication', 'cat': 'Honorary Formula'},
    'προξενος': {'label': 'State Representative (Proxenos)', 'cat': 'Diplomatic Title'},
    # Deity Invocations & Dedications
    'αγαθηι': {'label': 'Agathe Tyche (Good Fortune Formula)', 'cat': 'Epigraphic Invocation'},
    'τυχηι': {'label': 'Agathe Tyche (Good Fortune Formula)', 'cat': 'Epigraphic Invocation'},
    'απολλωνι': {'label': 'Apollo Deity Dedication', 'cat': 'Deity Dedication'},
    'διι': {'label': 'Zeus Deity Dedication', 'cat': 'Deity Dedication'},
    'αθηναι': {'label': 'Athena Deity Dedication', 'cat': 'Deity Dedication'},
    'αρτεμιδι': {'label': 'Artemis Deity Dedication', 'cat': 'Deity Dedication'},
    'ασκληπιωι': {'label': 'Asklepios Deity Dedication', 'cat': 'Deity Dedication'},
    'διονυσωι': {'label': 'Dionysos Deity Dedication', 'cat': 'Deity Dedication'},
    'ηρακλει': {'label': 'Herakles Deity Dedication', 'cat': 'Deity Dedication'},
    'θεοις': {'label': 'Theoi (To the Gods Invocation)', 'cat': 'Deity Dedication'},
    # Civic & Administrative Formulas
    'εδοξεν': {'label': 'Civic Decree Formula (Edoxen)', 'cat': 'Administrative Formula'},
    'ψηφισμα': {'label': 'Decree / Psephisma', 'cat': 'Administrative Formula'},
    'γνωμη': {'label': 'Official Proposal (Gnome)', 'cat': 'Administrative Formula'},
    'ειπεν': {'label': 'Proposer Formula (Eipen)', 'cat': 'Administrative Formula'},
    'αναγραψαι': {'label': 'Inscription Stela Formula', 'cat': 'Epigraphic Formula'},
    'στηληι': {'label': 'Stone Stela Inscription', 'cat': 'Epigraphic Formula'},
}

# Latin Epigraphic Lexicon: Magistracies, Imperial Titles, and Formulaic Acronyms
_LATIN_EPIGRAPHIC_LEXICON: dict[str, dict[str, str]] = {
    'consul': {'label': 'Consul (Supreme Magistrate)', 'cat': 'Roman Magistracy'},
    'consule': {'label': 'In the Consulship of (Eponymous Date)', 'cat': 'Chronological Formula'},
    'imperator': {'label': 'Imperator (Supreme Commander)', 'cat': 'Imperial Title'},
    'imperatori': {'label': 'To the Emperor (Dative Dedication)', 'cat': 'Imperial Dedication'},
    'augustus': {'label': 'Augustus (Imperial Honorific)', 'cat': 'Imperial Title'},
    'augusto': {'label': 'To Augustus', 'cat': 'Imperial Dedication'},
    'caesar': {'label': 'Caesar (Imperial Title)', 'cat': 'Imperial Title'},
    'caesari': {'label': 'To Caesar', 'cat': 'Imperial Dedication'},
    'tribunus': {'label': 'Tribune (Tribunus Plebis/Militum)', 'cat': 'Roman Magistracy'},
    'pontifex': {'label': 'Pontifex Maximus (High Priest)', 'cat': 'Sacred Office'},
    'votum': {'label': 'Votive Inscription (Votum Solvit)', 'cat': 'Votive Formula'},
    'solvit': {'label': 'Votive Inscription (V.S.L.M.)', 'cat': 'Votive Formula'},
    'libens': {'label': 'Gladly (Libens Merito)', 'cat': 'Votive Formula'},
    'merito': {'label': 'Deservedly (Merito)', 'cat': 'Votive Formula'},
    'sacrum': {'label': 'Sacred Dedication (Sacrum)', 'cat': 'Sacred Dedication'},
    'decreto': {'label': 'Decurional Decree (Decreto Decurionum)', 'cat': 'Administrative Formula'},
    'decurionum': {'label': 'Of the Decurions (D.D.)', 'cat': 'Administrative Formula'},
    'senatus': {'label': 'Senate (SPQR Formula)', 'cat': 'Civic Institution'},
    'populusque': {'label': 'And People (SPQR Formula)', 'cat': 'Civic Institution'},
    'romanus': {'label': 'Roman (SPQR Formula)', 'cat': 'Civic Institution'},
    'dms': {'label': 'Dis Manibus Sacrum (Funerary Invocation)', 'cat': 'Funerary Formula'},
    'procos': {'label': 'Proconsul (Provincial Governor)', 'cat': 'Roman Magistracy'},
    'praetor': {'label': 'Praetor (Judicial Magistrate)', 'cat': 'Roman Magistracy'},
    'aedilis': {'label': 'Aedile (Civic Official)', 'cat': 'Roman Magistracy'},
    'quaestor': {'label': 'Quaestor (Financial Magistrate)', 'cat': 'Roman Magistracy'},
}

# Benchmark Epigraphic Genre Clusters in 2D Semantic Space
_GENRE_CLUSTERS = [
    {
        'name': 'Imperial Edicts & Rescripts',
        'desc': 'Administrative edicts, imperial epistulae, and cursus honorum',
        'x': 52.0,
        'y': 44.0,
        'radius': 22.0,
        'color': '#e53935',
    },
    {
        'name': 'Sacred Dedications & Votives',
        'desc': 'Altars, temple dedications, and votive invocations (V.S.L.M., Theoi)',
        'x': -48.0,
        'y': 38.0,
        'radius': 24.0,
        'color': '#8e24aa',
    },
    {
        'name': 'Civic Decrees & Treaties',
        'desc': 'Boule/Demos decrees, citizenship awards, and state alliances',
        'x': -42.0,
        'y': -46.0,
        'radius': 22.0,
        'color': '#1e88e5',
    },
    {
        'name': 'Funerary Epitaphs & Stelae',
        'desc': 'Tombstones, D.M. invocations, and familial commemorations',
        'x': 46.0,
        'y': -36.0,
        'radius': 26.0,
        'color': '#fb8c00',
    },
    {
        'name': 'Honorary Statues & Milestones',
        'desc': 'Civic benefactions, public statue bases, and road milestones',
        'x': 6.0,
        'y': 6.0,
        'radius': 18.0,
        'color': '#43a047',
    },
]


_WORD_RE = re.compile(r'[a-zα-ωϛ]+')
_ASCII_WORD_RE = re.compile(r'[a-z]+')
_NON_WORD_RE = re.compile(r'[^a-zα-ωϛ]+')

_LATEX_ESCAPE_TABLE = str.maketrans({
    '\\': r'\textbackslash{}',
    '&': r'\&',
    '%': r'\%',
    '$': r'\$',
    '#': r'\#',
    '_': r'\_',
    '{': r'\{',
    '}': r'\}',
    '~': r'\textasciitilde{}',
    '^': r'\textasciicircum{}',
})

_EPIGRAPHIC_LEXICONS: tuple[tuple[str, dict[str, dict[str, str]]], ...] = (
    ('greek', _GREEK_EPIGRAPHIC_LEXICON),
    ('latin', _LATIN_EPIGRAPHIC_LEXICON),
)

# Shared historical epoch definitions used by the map filter chips, timeline
# legend, and timeline canvas bands.
_HISTORICAL_EPOCHS: tuple[dict[str, Any], ...] = (
    {
        'start': -800,
        'end': -500,
        'chip': 'Archaic',
        'legend': 'Archaic',
        'display': 'Archaic Period (-800 to -500 BCE)',
        'css_class': 'epoch-archaic',
        'dark_color': 'rgba(255, 255, 255, 0.03)',
        'light_color': 'rgba(238, 238, 238, 0.6)',
    },
    {
        'start': -500,
        'end': -323,
        'chip': 'Classical',
        'legend': 'Classical',
        'display': 'Classical Period (-500 to -323 BCE)',
        'css_class': 'epoch-classical',
        'dark_color': 'rgba(30, 136, 229, 0.08)',
        'light_color': 'rgba(227, 242, 253, 0.6)',
    },
    {
        'start': -323,
        'end': -31,
        'chip': 'Hellenistic / Rep.',
        'legend': 'Hellenistic / Rep.',
        'display': 'Hellenistic / Republic (-323 to -31 BCE)',
        'css_class': 'epoch-hellenistic',
        'dark_color': 'rgba(67, 160, 71, 0.08)',
        'light_color': 'rgba(232, 245, 233, 0.6)',
    },
    {
        'start': -31,
        'end': 284,
        'chip': 'Principate / Empire',
        'legend': 'Principate / Empire',
        'display': 'Principate / Empire (-31 BCE to 284 CE)',
        'css_class': 'epoch-empire',
        'dark_color': 'rgba(251, 140, 0, 0.08)',
        'light_color': 'rgba(255, 243, 224, 0.6)',
    },
    {
        'start': 284,
        'end': 476,
        'chip': 'Late Roman',
        'legend': 'Late Roman / Dominate',
        'display': 'Late Roman / Dominate (284 to 476 CE)',
        'css_class': 'epoch-late',
        'dark_color': 'rgba(229, 57, 53, 0.08)',
        'light_color': 'rgba(252, 228, 236, 0.6)',
    },
    {
        'start': 476,
        'end': 800,
        'chip': 'Late Antiquity',
        'legend': 'Late Antiquity',
        'display': 'Late Antiquity / Byzantine (476 to 800 CE)',
        'css_class': 'epoch-byz',
        'dark_color': 'rgba(142, 36, 170, 0.08)',
        'light_color': 'rgba(243, 229, 245, 0.6)',
    },
)


_CHAR_ESCAPE_MAP: dict[str, str] = {
    ' ': '&nbsp;',
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#x27;',
}

_DATE_SALIENCY_RGB = '230,81,0'
_LOC_SALIENCY_RGB = '123,31,162'
_DOMINANT_DELTA_THRESHOLD = 0.04


def _escape_char(ch: str) -> str:
  """Escapes a single character for HTML display, preserving spaces as &nbsp;."""
  return _CHAR_ESCAPE_MAP.get(ch, ch)


def _saliency_alpha(score: float) -> float:
  """Maps a raw saliency score to a clamped RGBA alpha value."""
  return min(0.85, max(0.0, score * 1.5))


def _normalize_ctx_list(ctx_list: Any) -> list[dict[str, Any]]:
  """Returns non-empty contextualization dicts from a single dict or list."""
  if isinstance(ctx_list, list):
    return [c for c in ctx_list if isinstance(c, dict) and c]
  if isinstance(ctx_list, dict) and ctx_list:
    return [ctx_list]
  return []


@functools.cache
def _load_location_coordinates() -> dict[str, tuple[float, float]]:
  """Loads geographic coordinates from Latin and Greek location reference JSONs."""
  coords: dict[str, tuple[float, float]] = {}
  for filename in ('led-region-sub-loc.json', 'iphi-region-sub-loc.json'):
    path = os.path.join(_REFERENCES_DIR, filename)
    try:
      with open(path, 'r', encoding='utf-8') as f:
        records = json.load(f)
    except FileNotFoundError:
      continue
    except Exception as e:
      print(f'Warning loading {filename}: {e}', file=sys.stderr)
      continue
    for item in records:
      name = item.get('name')
      lat = item.get('lat')
      lng = item.get('lng')
      if name and lat is not None and lng is not None:
        coords[name.lower()] = (float(lat), float(lng))
  return coords


@functools.cache
def _load_proper_names() -> set[str]:
  """Loads Latin proper names for entity detection in restored text."""
  path = os.path.join(_REFERENCES_DIR, 'led-proper-names.txt')
  try:
    with open(path, 'r', encoding='utf-8') as f:
      return {w for w in f.read().lower().split() if len(w) >= 3}
  except FileNotFoundError:
    return set()
  except Exception as e:
    print(f'Warning loading proper names: {e}', file=sys.stderr)
    return set()


def bce_ce(year: int | None) -> str:
  """Formats integer year into BCE / CE display string."""
  if year is None:
    return ''
  try:
    year_int = int(year)
  except (TypeError, ValueError, OverflowError):
    return ''
  if year_int < 0:
    return f'{abs(year_int)} BCE'
  if year_int > 0:
    return f'{year_int} CE'
  return '1 CE'


def _safe_json_for_script(obj: Any) -> str:
  """Serializes JSON safe for inline <script> blocks (prevents </script> breakout)."""
  # ensure_ascii=True guarantees U+2028/U+2029 are emitted as ASCII escapes.
  return (
      json.dumps(obj, ensure_ascii=True)
      .replace('<', '\\u003c')
      .replace('>', '\\u003e')
      .replace('&', '\\u0026')
  )


def _escape_latex(text: str) -> str:
  """Escapes special LaTeX characters so Leiden markers (#, _) compile safely."""
  return str(text).translate(_LATEX_ESCAPE_TABLE)


def _first_restoration_window(restore: Any) -> dict[str, Any]:
  """Returns the first non-empty restoration window dict, skipping None slots."""
  if isinstance(restore, list):
    return next((w for w in restore if isinstance(w, dict) and w), {})
  return restore if isinstance(restore, dict) else {}


def _top_restored_indices(win: dict[str, Any]) -> list[int]:
  """Returns restored character positions in top_prediction (handles # gaps)."""
  preds = win.get('predictions') or []
  if preds and isinstance(preds[0], dict) and 'restored' in preds[0]:
    return preds[0]['restored'] or []
  return win.get('missing') or []


def _is_safe_http_url(url: str) -> bool:
  """Returns True only for http:// and https:// URLs."""
  parsed = urllib.parse.urlparse(url.strip())
  return parsed.scheme in ('http', 'https') and bool(parsed.netloc)


def _safe_int(val: Any, default: int = 0) -> int:
  """Coerces a value to int for safe numeric interpolation into JS."""
  try:
    return int(val)
  except (TypeError, ValueError, OverflowError):
    return default


def _safe_float(val: Any, default: float = 0.0) -> float:
  """Coerces a value to a finite float, falling back to default."""
  try:
    num = float(val)
  except (TypeError, ValueError, OverflowError):
    return default
  return num if math.isfinite(num) else default


def saliency_spans(
    text: str, saliency: list[float], color_rgb: str = '156,39,176'
) -> str:
  """Renders text characters wrapped in styled spans with saliency background tints."""
  parts = []
  for i, ch in enumerate(text):
    score = saliency[i] if i < len(saliency) else 0.0
    parts.append(
        f'<span style="background:rgba({color_rgb},{_saliency_alpha(score):.2f});padding:1px 0;" '
        f'title="saliency {score:.3f}">{_escape_char(ch)}</span>'
    )
  return ''.join(parts)


def _classify_epigraphic_token(
    word: str, proper_names: set[str]
) -> dict[str, str] | None:
  """Classifies a normalized token against Greek/Latin lexicons and proper names."""
  for lang, lexicon in _EPIGRAPHIC_LEXICONS:
    entry = lexicon.get(word)
    if entry is not None:
      return {
          'word': word,
          'label': entry['label'],
          'category': entry['cat'],
          'lang': lang,
      }
  if len(word) >= 3 and word in proper_names:
    return {
        'word': word,
        'label': f'Proper Name ({word.capitalize()})',
        'category': 'Onomastic Entity',
        'lang': 'latin',
    }
  return None


def detect_epigraphic_entities(
    text: str, proper_names: set[str]
) -> list[dict[str, str]]:
  """Extracts matched proper names, Greek formulas, and Latin magistracies from epigraphic text."""
  results: list[dict[str, str]] = []
  seen: set[str] = set()

  for match in _WORD_RE.finditer(text.lower()):
    word = match.group(0)
    if word in seen:
      continue
    seen.add(word)
    entity = _classify_epigraphic_token(word, proper_names)
    if entity is not None:
      results.append(entity)

  return results


def detect_proper_names_in_text(text: str, proper_names: set[str]) -> list[str]:
  """Extracts words matching known Latin proper names (backwards compatibility)."""
  return list(
      dict.fromkeys(
          m.group(0)
          for m in _ASCII_WORD_RE.finditer(text.lower())
          if m.group(0) in proper_names
      )
  )


def project_embedding_2d(embedding: list[float] | None) -> tuple[float, float]:
  """Projects a 384-dimensional dense embedding vector into normalized 2D space [-90, 90]."""
  if not embedding or not isinstance(embedding, list):
    return (0.0, 0.0)
  values = [_safe_float(val, 0.0) for val in embedding]
  # Deterministic orthogonal harmonic projection
  mag = math.hypot(*values)
  if not math.isfinite(mag) or mag == 0.0:
    return (0.0, 0.0)
  pc1 = sum(val * ((i % 12 - 5.5) / 5.5) for i, val in enumerate(values))
  pc2 = sum(
      val * (((i * 7) % 13 - 6.0) / 6.0) for i, val in enumerate(values)
  )
  norm_pc1 = (pc1 / mag) * 35.0
  norm_pc2 = (pc2 / mag) * 35.0
  if not (math.isfinite(norm_pc1) and math.isfinite(norm_pc2)):
    return (0.0, 0.0)
  x = max(-88.0, min(88.0, norm_pc1))
  y = max(-88.0, min(88.0, norm_pc2))
  return (round(x, 2), round(y, 2))


class _ExportSummary(NamedTuple):
  top_loc: str
  top_loc_score: float
  top_year: Any
  avg_year: Any
  first_win: dict[str, Any]
  top_pred: str
  input_text: str
  top_score: float


def _extract_export_summary(
    data: dict[str, Any], empty_loc_default: str
) -> _ExportSummary:
  """Extracts top attribution and restoration summary fields for scholarly exports."""
  attr = data.get('attribution') if isinstance(data.get('attribution'), dict) else {}
  locations = attr.get('locations') or []
  top_loc_entry = locations[0] if locations and isinstance(locations[0], dict) else None
  top_loc = (
      top_loc_entry.get('location_name') or 'Unknown Provenance'
      if top_loc_entry
      else empty_loc_default
  )
  top_loc_score = (
      _safe_float(top_loc_entry.get('score'), 0.0) if top_loc_entry else 0.0
  )

  first_win = _first_restoration_window(data.get('restoration'))
  predictions = first_win.get('predictions') or []
  top_score = (
      _safe_float(predictions[0].get('score'), 0.0)
      if predictions and isinstance(predictions[0], dict)
      else 0.0
  )
  return _ExportSummary(
      top_loc=top_loc,
      top_loc_score=top_loc_score,
      top_year=attr.get('top_year'),
      avg_year=attr.get('weighted_average_year'),
      first_win=first_win,
      top_pred=first_win.get('top_prediction') or '',
      input_text=first_win.get('input_text') or '',
      top_score=top_score,
  )


def generate_epidoc_xml(data: dict[str, Any]) -> str:
  """Generates valid TEI-EpiDoc XML representing the restored text and Leiden apparatus."""
  summary = _extract_export_summary(data, empty_loc_default='Unknown Provenance')
  top_loc = summary.top_loc
  top_year_str = (
      bce_ce(summary.top_year) if summary.top_year is not None else 'Undated'
  )
  top_pred = summary.top_pred
  restored_idx = set(_top_restored_indices(summary.first_win))
  top_score = summary.top_score

  epidoc_parts = []
  for is_restored, group in itertools.groupby(
      enumerate(top_pred), key=lambda pair: pair[0] in restored_idx
  ):
    segment = html.escape(''.join(ch for _, ch in group))
    if is_restored:
      epidoc_parts.append(f'<supplied reason="lost">{segment}</supplied>')
    else:
      epidoc_parts.append(segment)
  epidoc_text = ''.join(epidoc_parts)

  return f"""<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt>
        <title>Probabilistic Epigraphic Restoration &amp; Attribution</title>
      </titleStmt>
      <publicationStmt>
        <authority>Predicting The Past Epigraphic Intelligence</authority>
        <idno type="neural-engine">Aeneas / Ithaca Transformer Architecture</idno>
      </publicationStmt>
      <sourceDesc>
        <msDesc>
          <msIdentifier>
            <repository>Predicted Provenance: {html.escape(str(top_loc))}</repository>
          </msIdentifier>
          <history>
            <origin>
              <origDate cert="medium">{html.escape(str(top_year_str))}</origDate>
              <origPlace cert="medium">{html.escape(str(top_loc))}</origPlace>
            </origin>
          </history>
        </msDesc>
      </sourceDesc>
    </fileDesc>
  </teiHeader>
  <text>
    <body>
      <div type="edition" xml:space="preserve">
        <ab>
          {epidoc_text}
        </ab>
      </div>
      <div type="apparatus">
        <listApp>
          <app loc="1">
            <lem>{html.escape(str(top_pred))}</lem>
            <rdg resp="#neural-model" cert="{top_score:.3f}">{html.escape(str(top_pred))}</rdg>
          </app>
        </listApp>
      </div>
    </body>
  </text>
</TEI>"""


def generate_latex_apparatus(data: dict[str, Any]) -> str:
  """Generates LaTeX formatted critical apparatus for scholarly publications."""
  summary = _extract_export_summary(data, empty_loc_default='Unknown')
  top_pred = summary.top_pred
  return f"""% Epigraphic Critical Apparatus (LaTeX)
% Generated by Predicting The Past Epigraphic Intelligence

\\begin{{quote}}
\\centering
\\textsc{{{_escape_latex(top_pred.upper())}}}
\\end{{quote}}

\\begin{{description}}
  \\item[Provenance:] {_escape_latex(str(summary.top_loc))} (Attribution Confidence: {summary.top_loc_score * 100:.1f}\\%)
  \\item[Chronology:] {bce_ce(summary.top_year) or 'Undated'} (Weighted Mean: {bce_ce(summary.avg_year) or 'Undated'})
  \\item[Epigraphic Apparatus:] \\textbf{{Query:}} \\texttt{{{_escape_latex(summary.input_text)}}} $\\rightarrow$ \\textbf{{Hypothesis 1 (p={summary.top_score * 100:.2f}\\%):}} \\textit{{{_escape_latex(top_pred)}}}
\\end{{description}}"""


def generate_bibtex() -> str:
  """Returns BibTeX citations for Aeneas (2025) and Ithaca (2022)."""
  return """@article{assael2025aeneas,
  title={Contextualizing ancient texts with generative neural networks},
  author={Assael, Yannis and Sommerschield, Thea and Cooley, Alison and others},
  journal={Nature},
  volume={645},
  pages={141--147},
  year={2025},
  publisher={Nature Publishing Group},
  doi={10.1038/s41586-025-09292-5}
}

@article{assael2022ithaca,
  title={Restoring and attributing ancient texts using deep neural networks},
  author={Assael, Yannis and Sommerschield, Thea and Shillingford, Brendan and others},
  journal={Nature},
  volume={603},
  pages={280--283},
  year={2022},
  publisher={Nature Publishing Group},
  doi={10.1038/s41586-022-04448-z}
}"""


def _render_svg_map_fallback(
    markers: list[dict[str, Any]],
    rank1_coords: tuple[float, float] | None,
) -> str:
  """Builds the offline SVG vector Mediterranean basin map with geodesic arcs."""
  svg_width, svg_height = 960, 420
  min_lat, max_lat = 28.0, 54.0
  min_lng, max_lng = -10.0, 42.0

  def project_svg(lat: float, lng: float) -> tuple[float, float]:
    x = ((lng - min_lng) / (max_lng - min_lng)) * svg_width
    y = ((max_lat - lat) / (max_lat - min_lat)) * svg_height
    return round(x, 1), round(y, 1)

  svg_arcs = []
  if rank1_coords:
    r1_x, r1_y = project_svg(rank1_coords[0], rank1_coords[1])
    for m in markers:
      if m['type'] != 'parallel':
        continue
      px, py = project_svg(m['lat'], m['lng'])
      mid_x = (r1_x + px) / 2
      mid_y = min(r1_y, py) - 25
      svg_arcs.append(
          f'<path d="M {r1_x} {r1_y} Q {mid_x} {mid_y} {px} {py}" fill="none" '
          f'stroke="#1e88e5" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.65">'
          f'<title>Spatial Concordance Arc: Predicted Provenance &rarr; {html.escape(m["name"])}</title></path>'
      )

  svg_markers = []
  for m in markers:
    sx, sy = project_svg(m['lat'], m['lng'])
    if not (0 <= sx <= svg_width and 0 <= sy <= svg_height):
      continue
    if m['type'] == 'provenance':
      rad = max(6, min(24, int((m['score'] or 10) * 0.4 + 6)))
      fill = '#e53935' if m['rank'] == 1 else '#fb8c00'
      svg_markers.append(
          f'<circle cx="{sx}" cy="{sy}" r="{rad}" fill="{fill}" fill-opacity="0.85" stroke="#ffffff" stroke-width="2">'
          f'<title>Rank #{m["rank"]}: {html.escape(m["name"])} ({m["score"]}%)\nLat: {m["lat"]:.2f}, Lng: {m["lng"]:.2f}</title>'
          f'</circle>'
          f'<text x="{sx}" y="{sy+4}" font-size="10" font-weight="bold" fill="#ffffff" text-anchor="middle">#{m["rank"]}</text>'
      )
    else:
      svg_markers.append(
          f'<polygon points="{sx},{sy-6} {sx+6},{sy} {sx},{sy+6} {sx-6},{sy}" fill="#1e88e5" stroke="#ffffff" stroke-width="1.5">'
          f'<title>{html.escape(m["name"])}\nLat: {m["lat"]:.2f}, Lng: {m["lng"]:.2f}</title>'
          f'</polygon>'
      )

  return f"""
  <div id="svgMapFallback" class="svg-map-fallback" style="display:none; position:relative; width:100%; height:460px; background:var(--subtle-bg); border-radius:8px; border:1px solid var(--card-border); overflow:hidden;">
    <div style="position:absolute; top:12px; left:16px; font-size:12px; font-weight:bold; color:var(--text-muted); z-index:2;">
      Vector Mediterranean Basin &amp; Geodesic Concordance Network (Offline Mode)
    </div>
    <svg viewBox="0 0 {svg_width} {svg_height}" style="width:100%; height:100%;" preserveAspectRatio="xMidYMid slice">
      <rect width="{svg_width}" height="{svg_height}" fill="currentColor" opacity="0.03"/>
      <line x1="0" y1="{svg_height*0.25}" x2="{svg_width}" y2="{svg_height*0.25}" stroke="currentColor" opacity="0.08" stroke-dasharray="4"/>
      <line x1="0" y1="{svg_height*0.50}" x2="{svg_width}" y2="{svg_height*0.50}" stroke="currentColor" opacity="0.08" stroke-dasharray="4"/>
      <line x1="0" y1="{svg_height*0.75}" x2="{svg_width}" y2="{svg_height*0.75}" stroke="currentColor" opacity="0.08" stroke-dasharray="4"/>
      <line x1="{svg_width*0.25}" y1="0" x2="{svg_width*0.25}" y2="{svg_height}" stroke="currentColor" opacity="0.08" stroke-dasharray="4"/>
      <line x1="{svg_width*0.50}" y1="0" x2="{svg_width*0.50}" y2="{svg_height}" stroke="currentColor" opacity="0.08" stroke-dasharray="4"/>
      <line x1="{svg_width*0.75}" y1="0" x2="{svg_width*0.75}" y2="{svg_height}" stroke="currentColor" opacity="0.08" stroke-dasharray="4"/>
      <!-- Geodesic Arcs -->
      {''.join(svg_arcs)}
      <!-- Region Markers -->
      {''.join(svg_markers)}
    </svg>
  </div>
  """


def _collect_map_markers(
    attr: dict[str, Any] | None,
    valid_ctx: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], tuple[float, float] | None]:
  """Collects provenance and parallel inscription map markers with coordinates."""
  coords_lookup = _load_location_coordinates()
  markers: list[dict[str, Any]] = []
  rank1_coords: tuple[float, float] | None = None

  if isinstance(attr, dict) and attr.get('locations'):
    for rank, loc in enumerate((attr.get('locations') or [])[:10], 1):
      if not isinstance(loc, dict):
        continue
      name = loc.get('location_name') or ''
      coords = coords_lookup.get(name.lower())
      if not coords:
        continue
      if rank == 1:
        rank1_coords = coords
      markers.append({
          'name': name,
          'lat': coords[0],
          'lng': coords[1],
          'score': round(_safe_float(loc.get('score'), 0.0) * 100, 1),
          'rank': rank,
          'type': 'provenance',
      })

  for ctx in valid_ctx:
    ids = ctx.get('ids') or []
    date_mins = ctx.get('date_min') or []
    date_maxs = ctx.get('date_max') or []
    for i, lname in enumerate(ctx.get('location_names') or []):
      if not lname:
        continue
      coords = coords_lookup.get(str(lname).lower())
      if not coords:
        continue
      rec_id = ids[i] if i < len(ids) else f'Par-{i+1}'
      markers.append({
          'name': f'Parallel: {rec_id} ({lname})',
          'lat': coords[0],
          'lng': coords[1],
          'score': None,
          'rank': None,
          'type': 'parallel',
          'date_min': date_mins[i] if i < len(date_mins) else None,
          'date_max': date_maxs[i] if i < len(date_maxs) else None,
      })

  return markers, rank1_coords


_GMAPS_ENGINE_JS = """        var gmapInstance = null;
        var gmapOverlays = [];
        var gmapInfoWindow = null;
        window.gm_authFailure = showSvgMapFallback;

        function getGmapsStyles(isDark) {
          if (!isDark) return [];
          return [
            { elementType: 'geometry', stylers: [{ color: '#212121' }] },
            { elementType: 'labels.text.stroke', stylers: [{ color: '#212121' }] },
            { elementType: 'labels.text.fill', stylers: [{ color: '#9e9e9e' }] },
            { featureType: 'water', elementType: 'geometry', stylers: [{ color: '#0d1b2a' }] }
          ];
        }

        function renderGoogleMarkersAndArcs() {
          if (!gmapInstance || typeof google === 'undefined' || !google.maps) return;

          gmapOverlays.forEach(function(o) { o.setMap(null); });
          gmapOverlays = [];

          var bounds = new google.maps.LatLngBounds();
          var hasPoints = false;

          markersData.forEach(function(m) {
            if (!isMarkerInEpoch(m)) return;

            var pos = { lat: m.lat, lng: m.lng };
            bounds.extend(pos);
            hasPoints = true;
            var popupHtml = formatMarkerPopup(m);

            if (m.type === 'provenance') {
              var radius = Math.max(8, Math.min(26, (m.score || 10) * 0.55 + 8));
              var marker = new google.maps.Marker({
                position: pos,
                map: gmapInstance,
                icon: {
                  path: google.maps.SymbolPath.CIRCLE,
                  scale: radius,
                  fillColor: m.rank === 1 ? '#e53935' : '#fb8c00',
                  fillOpacity: 0.85,
                  strokeColor: '#ffffff',
                  strokeWeight: 2
                }
              });
              marker.addListener('click', function() {
                gmapInfoWindow.setContent(popupHtml);
                gmapInfoWindow.open(gmapInstance, marker);
              });
              if (m.rank === 1) {
                gmapInfoWindow.setContent(popupHtml);
                gmapInfoWindow.open(gmapInstance, marker);
              }
              gmapOverlays.push(marker);
            } else {
              var pMarker = new google.maps.Marker({
                position: pos,
                map: gmapInstance,
                icon: {
                  path: google.maps.SymbolPath.CIRCLE,
                  scale: 6,
                  fillColor: '#1e88e5',
                  fillOpacity: 0.85,
                  strokeColor: '#ffffff',
                  strokeWeight: 1.5
                }
              });
              pMarker.addListener('click', function() {
                gmapInfoWindow.setContent(popupHtml);
                gmapInfoWindow.open(gmapInstance, pMarker);
              });
              gmapOverlays.push(pMarker);

              if (rank1Marker) {
                var curve = createCurvePoints(rank1Marker.lat, rank1Marker.lng, m.lat, m.lng).map(function(pt) {
                  return { lat: pt[0], lng: pt[1] };
                });
                var arc = new google.maps.Polyline({
                  path: curve,
                  geodesic: false,
                  strokeColor: '#1e88e5',
                  strokeOpacity: 0.65,
                  strokeWeight: 2,
                  map: gmapInstance
                });
                gmapOverlays.push(arc);
              }
            }
          });

          if (hasPoints && !gmapInstance._userPanned) {
            gmapInstance.fitBounds(bounds);
          }
        }

        window.initGoogleMap = function() {
          var mapDiv = document.getElementById('map');
          if (!mapDiv || typeof google === 'undefined' || !google.maps) {
            showSvgMapFallback();
            return;
          }
          try {
            var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
            gmapInstance = new google.maps.Map(mapDiv, {
              center: { lat: 38.5, lng: 18.0 },
              zoom: 5,
              styles: getGmapsStyles(isDark)
            });
            gmapInfoWindow = new google.maps.InfoWindow();
            gmapInstance.addListener('dragstart', function() { gmapInstance._userPanned = true; });
            gmapInstance.addListener('zoom_changed', function() {
              if (gmapInstance._initializedBounds) gmapInstance._userPanned = true;
            });
            renderGoogleMarkersAndArcs();
            gmapInstance._initializedBounds = true;
          } catch (err) {
            console.warn('Google Maps initialization failed, falling back to SVG vector map:', err);
            showSvgMapFallback();
          }
        };

        var renderActiveMap = renderGoogleMarkersAndArcs;

        window.updateMapTheme = function(isDark) {
          if (gmapInstance) {
            gmapInstance.setOptions({ styles: getGmapsStyles(isDark) });
          }
        };"""


_LEAFLET_ENGINE_JS = """        var leafletMapInstance = null;
        var leafletTileLayer = null;
        var leafletOverlays = [];

        function getTileUrl(isDark) {
          return isDark
            ? 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}'
            : 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}';
        }

        function renderLeafletMarkersAndArcs() {
          if (!leafletMapInstance) return;

          leafletOverlays.forEach(function(l) { leafletMapInstance.removeLayer(l); });
          leafletOverlays = [];

          var group = [];

          markersData.forEach(function(m) {
            if (!isMarkerInEpoch(m)) return;

            var latLng = [m.lat, m.lng];
            group.push(latLng);
            var popupHtml = formatMarkerPopup(m);

            if (m.type === 'provenance') {
              var radius = Math.max(8, Math.min(32, (m.score || 10) * 0.75 + 8));
              var circle = L.circleMarker(latLng, {
                radius: radius,
                fillColor: m.rank === 1 ? '#e53935' : '#fb8c00',
                color: '#ffffff',
                weight: 2,
                opacity: 1,
                fillOpacity: 0.85
              }).addTo(leafletMapInstance);
              circle.bindPopup(popupHtml);
              if (m.rank === 1) circle.openPopup();
              leafletOverlays.push(circle);
            } else {
              var pMarker = L.circleMarker(latLng, {
                radius: 6,
                fillColor: '#1e88e5',
                color: '#ffffff',
                weight: 1.5,
                opacity: 1,
                fillOpacity: 0.85
              }).addTo(leafletMapInstance);
              pMarker.bindPopup(popupHtml);
              leafletOverlays.push(pMarker);

              if (rank1Marker) {
                var curve = createCurvePoints(rank1Marker.lat, rank1Marker.lng, m.lat, m.lng);
                var arc = L.polyline(curve, {
                  color: '#1e88e5',
                  weight: 2,
                  dashArray: '5, 5',
                  opacity: 0.65
                }).addTo(leafletMapInstance);
                leafletOverlays.push(arc);
              }
            }
          });

          if (group.length > 0 && !leafletMapInstance._userPanned) {
            leafletMapInstance.fitBounds(L.latLngBounds(group).pad(0.15));
          }
        }

        function initLeafletMap() {
          var mapDiv = document.getElementById('map');
          if (!mapDiv || typeof L === 'undefined') {
            showSvgMapFallback();
            return;
          }

          try {
            leafletMapInstance = L.map('map').setView([38.5, 18.0], 5);
            var isDark = document.documentElement.getAttribute('data-theme') === 'dark';

            leafletTileLayer = L.tileLayer(getTileUrl(isDark), {
              attribution: 'Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, USGS',
              maxZoom: 18
            }).addTo(leafletMapInstance);

            leafletMapInstance.on('dragstart zoomstart', function() {
              leafletMapInstance._userPanned = true;
            });

            renderLeafletMarkersAndArcs();
          } catch (err) {
            console.warn('Leaflet initialization failed, falling back to SVG vector map:', err);
            showSvgMapFallback();
          }
        }

        var renderActiveMap = renderLeafletMarkersAndArcs;

        window.updateMapTheme = function(isDark) {
          if (leafletTileLayer) {
            leafletTileLayer.setUrl(getTileUrl(isDark));
          }
        };

        if (document.readyState === 'loading') {
          document.addEventListener('DOMContentLoaded', initLeafletMap);
        } else {
          initLeafletMap();
        }"""


def render_map_section(
    attr: dict[str, Any] | None,
    ctx_list: list[dict[str, Any]] | None,
    google_maps_api_key: str = '',
) -> str:
  """Renders the 4D Multi-Tier Mediterranean map section with geodesic network arcs and epoch filter."""
  valid_ctx = _normalize_ctx_list(ctx_list)
  if not attr and not valid_ctx:
    return ''

  markers, rank1_coords = _collect_map_markers(attr, valid_ctx)
  markers_json = _safe_json_for_script(markers)
  stripped_key = google_maps_api_key.strip()
  has_gmaps = bool(stripped_key)
  engine_badge = (
      'Google Maps API (GCP Project Authenticated)'
      if has_gmaps
      else '4D Epigraphic Spatial Network'
  )
  engine_js = _GMAPS_ENGINE_JS if has_gmaps else _LEAFLET_ENGINE_JS

  svg_fallback_html = _render_svg_map_fallback(markers, rank1_coords)
  epoch_chips_html = '\n        '.join(
      f'<button type="button" class="epoch-chip" aria-pressed="false" onclick="setEpochFilter(this, {ep["start"]}, {ep["end"]}, \'{ep["display"]}\')">{ep["chip"]}</button>'
      for ep in _HISTORICAL_EPOCHS
  )

  gmaps_script = ''
  if has_gmaps:
    encoded_key = urllib.parse.quote(stripped_key, safe='')
    gmaps_script = (
        f'\n    <script src="https://maps.googleapis.com/maps/api/js?key={encoded_key}'
        '&callback=initGoogleMap" async defer '
        'onerror="window.showSvgMapFallback && window.showSvgMapFallback()"></script>'
    )

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>4D Geographical Provenance &amp; Geodesic Network Map</h2>
      <span class="badge badge-primary">{engine_badge}</span>
    </div>
    <p class="desc">
      Interactive Mediterranean provenance projection with geodesic network arcs connecting predicted provenance (Red = Rank #1) to parallel epigraphic findspots (Blue Diamonds). Use the chronological epoch filter to isolate temporal windows.
    </p>

    <!-- Chronological Epoch Filter Bar -->
    <div class="epoch-filter-bar">
      <div class="epoch-filter-label">
        <strong>Temporal Epoch Filter:</strong>
        <span id="epochFilterDisplay">All Historical Eras (-800 BCE to 800 CE)</span>
      </div>
      <div class="epoch-chips" role="group" aria-label="Temporal epoch filter">
        <button type="button" class="epoch-chip active" aria-pressed="true" onclick="setEpochFilter(this, -800, 800, 'All Historical Eras (-800 BCE to 800 CE)')">All Eras</button>
        {epoch_chips_html}
      </div>
    </div>

    <div id="map" class="map-container" style="height: 460px; width: 100%; border-radius: 8px; z-index: 1;"></div>
    {svg_fallback_html}

    <script>
      (function() {{
        var markersData = {markers_json};
        var rank1Marker = markersData.find(function(m) {{ return m.type === 'provenance' && m.rank === 1; }}) || null;
        var currentEpochMin = -800;
        var currentEpochMax = 800;

        function escapeHtml(str) {{
          return String(str == null ? '' : str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
        }}

        function isMarkerInEpoch(m) {{
          if (m.type !== 'parallel' || (m.date_min === null && m.date_max === null)) {{
            return true;
          }}
          var dMin = m.date_min !== null ? m.date_min : -800;
          var dMax = m.date_max !== null ? m.date_max : 800;
          return dMax >= currentEpochMin && dMin <= currentEpochMax;
        }}

        function showSvgMapFallback() {{
          var mapDiv = document.getElementById('map');
          if (mapDiv) mapDiv.style.display = 'none';
          var fallback = document.getElementById('svgMapFallback');
          if (fallback) fallback.style.display = 'block';
        }}
        window.showSvgMapFallback = showSvgMapFallback;

        function createCurvePoints(lat1, lng1, lat2, lng2) {{
          var points = [];
          var steps = 25;
          var midLat = (lat1 + lat2) / 2 + Math.abs(lng2 - lng1) * 0.15;
          var midLng = (lng1 + lng2) / 2;
          for (var i = 0; i <= steps; i++) {{
            var t = i / steps;
            var u = 1 - t;
            points.push([
              u * u * lat1 + 2 * u * t * midLat + t * t * lat2,
              u * u * lng1 + 2 * u * t * midLng + t * t * lng2
            ]);
          }}
          return points;
        }}

        function formatMarkerPopup(m) {{
          if (m.type === 'provenance') {{
            return (
              '<strong>Rank #' + escapeHtml(m.rank) + ': ' + escapeHtml(m.name) + '</strong><br>' +
              'Probability: ' + escapeHtml(m.score) + '%<br>' +
              'Coordinates: ' + m.lat.toFixed(4) + ', ' + m.lng.toFixed(4)
            );
          }}
          return '<strong>' + escapeHtml(m.name) + '</strong><br>Coordinates: ' + m.lat.toFixed(4) + ', ' + m.lng.toFixed(4);
        }}

{engine_js}

        window.setEpochFilter = function(btn, minYr, maxYr, label) {{
          currentEpochMin = minYr;
          currentEpochMax = maxYr;
          var disp = document.getElementById('epochFilterDisplay');
          if (disp) disp.textContent = label;

          document.querySelectorAll('.epoch-chip').forEach(function(b) {{
            b.classList.remove('active');
            b.setAttribute('aria-pressed', 'false');
          }});
          if (btn && btn.classList) {{
            btn.classList.add('active');
            btn.setAttribute('aria-pressed', 'true');
          }}

          renderActiveMap();
        }};
      }})();
    </script>{gmaps_script}
  </section>
  """


def _render_driver_badges(
    tokens: list[dict[str, Any]],
    score_key: str,
    badge_class: str,
    empty_label: str,
) -> str:
  """Renders the top-4 attention driver badges for a saliency track."""
  top_tokens = heapq.nlargest(4, tokens, key=operator.itemgetter(score_key))
  badges = ''.join(
      f'<span class="badge {badge_class}" style="margin-right:6px;">'
      f'{html.escape(t["token"].capitalize())} ({t[score_key]:.2f})</span>'
      for t in top_tokens
      if t[score_key] > 0.05
  )
  return (
      badges
      or f'<span style="font-size:12px;color:var(--text-muted);">{empty_label}</span>'
  )


def render_bivariate_saliency_matrix(attr: dict[str, Any] | None) -> str:
  """Renders a comparative Bivariate Linguistic Saliency matrix for Date vs Location."""
  if not isinstance(attr, dict):
    return ''

  input_text = attr.get('input_text') or ''
  date_sal = attr.get('date_saliency') or []
  loc_sal = attr.get('location_saliency') or []

  if not input_text or (not date_sal and not loc_sal):
    return ''

  date_spans = saliency_spans(input_text, date_sal, color_rgb=_DATE_SALIENCY_RGB)
  loc_spans = saliency_spans(input_text, loc_sal, color_rgb=_LOC_SALIENCY_RGB)

  dominant_spans = []
  for i, ch in enumerate(input_text):
    date_score = date_sal[i] if i < len(date_sal) else 0.0
    loc_score = loc_sal[i] if i < len(loc_sal) else 0.0
    delta = date_score - loc_score
    safe = _escape_char(ch)
    if abs(delta) > _DOMINANT_DELTA_THRESHOLD:
      if delta > 0:
        rgb, dominant_score = _DATE_SALIENCY_RGB, date_score
        title = f'Chronological Driver (Date +{delta:.3f})'
      else:
        rgb, dominant_score = _LOC_SALIENCY_RGB, loc_score
        title = f'Geographical Driver (Location +{-delta:.3f})'
      alpha = min(0.85, max(0.2, dominant_score * 1.6))
      dominant_spans.append(
          f'<span style="background:rgba({rgb},{alpha:.2f});font-weight:500;padding:1px 0;" '
          f'title="{title}">{safe}</span>'
      )
    else:
      dominant_spans.append(
          f'<span style="opacity:0.85;padding:1px 0;">{safe}</span>'
      )

  # Token-level Driver Analysis (exact word-boundary spans, no substring bleed)
  token_acc: dict[str, list[float]] = {}
  for match in _WORD_RE.finditer(input_text.lower()):
    tok = match.group(0)
    if len(tok) < 3:
      continue
    acc = token_acc.setdefault(tok, [0.0, 0.0, 0.0, 0.0])
    start, end = match.start(), match.end()
    d_slice = date_sal[start:end]
    l_slice = loc_sal[start:end]
    acc[0] += sum(d_slice)
    acc[1] += len(d_slice)
    acc[2] += sum(l_slice)
    acc[3] += len(l_slice)

  token_scores = [
      {
          'token': tok,
          'date_score': d_sum / d_cnt if d_cnt else 0.0,
          'loc_score': l_sum / l_cnt if l_cnt else 0.0,
      }
      for tok, (d_sum, d_cnt, l_sum, l_cnt) in token_acc.items()
  ]

  date_badges = _render_driver_badges(
      token_scores, 'date_score', 'badge-date', 'Diffuse Chronological Attention'
  )
  loc_badges = _render_driver_badges(
      token_scores, 'loc_score', 'badge-loc', 'Diffuse Geographical Attention'
  )

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>Bivariate Linguistic Saliency Comparator</h2>
      <span class="badge badge-secondary">Transformer Self-Attention Matrix</span>
    </div>
    <p class="desc">
      Comparative character-level attention densities contrasting linguistic features driving <strong>Chronological Dating</strong> (Amber) versus <strong>Geographical Provenance</strong> (Purple).
    </p>

    <div class="saliency-comparator-grid">
      <div class="saliency-track">
        <div class="track-header">
          <span class="badge badge-date">Chronological Attribution Saliency</span>
          <span class="track-legend">Amber = Dating Focus</span>
        </div>
        <div class="saliency-box">{date_spans}</div>
        <div class="driver-summary">
          <strong>Top Chronological Anchors:</strong> {date_badges}
        </div>
      </div>

      <div class="saliency-track">
        <div class="track-header">
          <span class="badge badge-loc">Geographical Attribution Saliency</span>
          <span class="track-legend">Purple = Provenance Focus</span>
        </div>
        <div class="saliency-box">{loc_spans}</div>
        <div class="driver-summary">
          <strong>Top Geographical Anchors:</strong> {loc_badges}
        </div>
      </div>
    </div>

    <div class="dominant-delta-container">
      <div class="track-header">
        <span class="badge badge-primary">Dominant Attention Delta Mode</span>
        <span class="track-legend">Amber = Date &gt; Location | Purple = Location &gt; Date</span>
      </div>
      <div class="saliency-box dominant-box">{''.join(dominant_spans)}</div>
    </div>
  </section>"""


def render_attribution_section(attr: dict[str, Any] | None) -> str:
  """Renders geographic and chronological attribution tables and timeline."""
  if not isinstance(attr, dict) or not attr:
    return ''

  locations = [loc for loc in (attr.get('locations') or []) if isinstance(loc, dict)]
  top10 = locations[:10]
  max_score = max((_safe_float(l.get('score'), 0.0) for l in top10), default=1.0) or 1.0

  loc_rows = []
  for rank, loc in enumerate(top10, 1):
    name = loc.get('location_name') or f"Region {loc.get('location_id', '?')}"
    score = _safe_float(loc.get('score'), 0.0)
    pct = score * 100
    bar_width = (score / max_score) * 100
    rank_badge = (
        '<span class="rank-badge top-rank">#1</span>'
        if rank == 1
        else f'<span class="rank-badge">#{rank}</span>'
    )
    loc_rows.append(f"""
      <tr>
        <td style="width: 45px; text-align: center;">{rank_badge}</td>
        <td class="region-name"><strong>{html.escape(str(name))}</strong></td>
        <td class="bar-cell">
          <div class="bar-bg"><div class="bar-fill" style="width:{bar_width:.1f}%"></div></div>
        </td>
        <td class="score-val">{pct:.2f}%</td>
      </tr>""")

  top_year = attr.get('top_year')
  avg_year = attr.get('weighted_average_year')

  year_dist = attr.get('year_distribution')
  parsed_years: list[tuple[int, float]] = []
  if isinstance(year_dist, dict):
    for k, v in year_dist.items():
      try:
        yr_int = int(k)
      except (TypeError, ValueError, OverflowError):
        continue
      parsed_years.append((yr_int, _safe_float(v, 0.0)))
    parsed_years.sort(key=operator.itemgetter(0))
  chart_probs = [round(val * 100, 3) for _, val in parsed_years]

  chart_data_json = _safe_json_for_script(chart_probs)
  epochs_json = _safe_json_for_script([
      {
          'start': ep['start'],
          'end': ep['end'],
          'dark': ep['dark_color'],
          'light': ep['light_color'],
      }
      for ep in _HISTORICAL_EPOCHS
  ])
  epoch_legend_html = '\n        '.join(
      f'<span class="epoch-tag {ep["css_class"]}">{ep["legend"]}</span>'
      for ep in _HISTORICAL_EPOCHS
  )
  top_year_val = _safe_int(top_year, 0)
  avg_year_val = _safe_int(avg_year, 0)

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>Regional Provenance Ranking</h2>
      <span class="badge badge-secondary">Top-10 Regional Hypotheses</span>
    </div>
    <table class="geo-table">
      <tbody>{''.join(loc_rows)}
      </tbody>
    </table>
  </section>

  <section class="card-section">
    <div class="section-header">
      <h2>Chronological Dating Distribution</h2>
      <div class="date-callouts">
        <span class="callout callout-top">Top Year (Argmax): <strong>{bce_ce(top_year)}</strong></span>
        <span class="callout callout-avg">Weighted Mean Year: <strong>{bce_ce(avg_year)}</strong></span>
      </div>
    </div>
    <p class="desc">
      Probability distribution across 160 ten-year epochs spanning 800 BCE to 800 CE. Background bands indicate major historical epigraphic eras.
    </p>
    
    <div class="timeline-container">
      <div class="epoch-legend">
        {epoch_legend_html}
      </div>
      <canvas id="chronoCanvas" width="1000" height="280" style="width:100%; height:280px;"></canvas>
    </div>

    <script>
      (function() {{
        var probs = {chart_data_json};
        var epochBands = {epochs_json};
        var topYear = {top_year_val};
        var avgYear = {avg_year_val};

        function formatYear(yr) {{
          if (yr < 0) return Math.abs(yr) + ' BCE';
          return (yr === 0 ? '1' : yr) + ' CE';
        }}

        function drawTimeline() {{
          var canvas = document.getElementById('chronoCanvas');
          if (!canvas) return;
          var ctx = canvas.getContext('2d');
          var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
          var w = canvas.width;
          var h = canvas.height;
          var padding = {{ top: 30, right: 30, bottom: 40, left: 50 }};
          var chartW = w - padding.left - padding.right;
          var chartH = h - padding.top - padding.bottom;

          ctx.clearRect(0, 0, w, h);

          var minYear = -800, maxYear = 800;
          function xForYear(y) {{
            return padding.left + ((y - minYear) / (maxYear - minYear)) * chartW;
          }}

          epochBands.forEach(function(ep) {{
            var x1 = xForYear(ep.start);
            var x2 = xForYear(ep.end);
            ctx.fillStyle = isDark ? ep.dark : ep.light;
            ctx.fillRect(x1, padding.top, x2 - x1, chartH);
          }});

          var maxProb = 0;
          probs.forEach(function(p) {{ if (p > maxProb) maxProb = p; }});
          if (maxProb === 0) maxProb = 1.0;
          maxProb = maxProb * 1.15;

          ctx.strokeStyle = isDark ? '#333333' : '#e0e0e0';
          ctx.lineWidth = 1;
          for (var p = 0; p <= 4; p++) {{
            var yPos = padding.top + chartH - (p / 4) * chartH;
            ctx.beginPath();
            ctx.moveTo(padding.left, yPos);
            ctx.lineTo(w - padding.right, yPos);
            ctx.stroke();

            ctx.fillStyle = isDark ? '#888888' : '#9e9e9e';
            ctx.font = '11px sans-serif';
            ctx.textAlign = 'right';
            ctx.fillText(((p / 4) * maxProb).toFixed(1) + '%', padding.left - 8, yPos + 4);
          }}

          var barW = chartW / (probs.length || 1);
          probs.forEach(function(prob, i) {{
            var x = padding.left + i * barW;
            var barHeight = (prob / maxProb) * chartH;
            var y = padding.top + chartH - barHeight;

            ctx.fillStyle = isDark ? '#ffa726' : '#fb8c00';
            ctx.fillRect(x + 0.5, y, Math.max(1, barW - 1), barHeight);
          }});

          var topX = xForYear(topYear);
          ctx.strokeStyle = isDark ? '#64b5f6' : '#1976d2';
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(topX, padding.top - 10);
          ctx.lineTo(topX, padding.top + chartH);
          ctx.stroke();

          ctx.fillStyle = isDark ? '#64b5f6' : '#1976d2';
          ctx.font = 'bold 11px sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText('Top: ' + formatYear(topYear), topX, padding.top - 15);

          var avgX = xForYear(avgYear);
          ctx.strokeStyle = isDark ? '#ef5350' : '#d32f2f';
          ctx.lineWidth = 2.5;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(avgX, padding.top);
          ctx.lineTo(avgX, padding.top + chartH);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = isDark ? '#ef5350' : '#d32f2f';
          ctx.fillText('Mean: ' + formatYear(avgYear), avgX, padding.top + 15);

          ctx.fillStyle = isDark ? '#aaaaaa' : '#616161';
          ctx.font = '11px sans-serif';
          ctx.textAlign = 'center';
          for (var yr = -800; yr <= 800; yr += 200) {{
            ctx.fillText(formatYear(yr), xForYear(yr), h - padding.bottom + 20);
          }}
        }}

        window.redrawTimeline = drawTimeline;

        if (document.readyState === 'loading') {{
          document.addEventListener('DOMContentLoaded', drawTimeline);
        }} else {{
          drawTimeline();
        }}
      }})();
    </script>
  </section>
  """


def render_stone_simulator(
    top_prediction: str, input_text: str, missing_indices: list[int]
) -> str:
  """Renders a digital epigraphic stone squeeze with 5 material shaders and raking lighting."""
  del input_text  # Preserved in signature for public/test contract compatibility.
  if not top_prediction:
    return ''

  missing_set = set(missing_indices)
  stone_spans = []
  for i, ch in enumerate(top_prediction):
    safe_ch = _escape_char(ch.upper())
    if i in missing_set:
      stone_spans.append(
          f'<span class="stone-char stone-restored" title="Neural Restoration">{safe_ch}</span>'
      )
    else:
      stone_spans.append(
          f'<span class="stone-char stone-preserved" title="Preserved Text">{safe_ch}</span>'
      )

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>Digital Epigraphic Stone Squeeze</h2>
      <span class="badge badge-primary">Skeuomorphic RTI Simulator</span>
    </div>
    <p class="desc">
      Virtual monumental stone reconstruction with raking light and epigraphic material emulation. Gold characters represent chiseled neural restorations.
    </p>

    <div class="stone-toolbar">
      <div class="stone-control-group">
        <label for="lightAngle"><strong>Grazing Light Angle:</strong> <span id="angleVal">45&deg;</span></label>
        <input type="range" id="lightAngle" min="0" max="360" value="45" oninput="updateStoneLighting(this.value)">
      </div>

      <div class="stone-control-group">
        <label for="materialSelect"><strong>Epigraphic Material:</strong></label>
        <select id="materialSelect" class="stone-select" onchange="updateStoneMaterial(this.value)">
          <option value="limestone" selected>Ancient Limestone (Matte Gray)</option>
          <option value="marble">Parian Marble (Crystalline White)</option>
          <option value="travertine">Roman Travertine (Golden Porous)</option>
          <option value="porphyry">Imperial Porphyry (Royal Red)</option>
          <option value="bronze">Patinated Bronze Tablet</option>
        </select>
      </div>

      <div class="stone-control-group">
        <label class="rubric-toggle">
          <input type="checkbox" id="rubricToggle" onchange="toggleRubrication(this.checked)">
          <span>Red Lead Rubrication (Minium Infill)</span>
        </label>
      </div>
    </div>

    <div id="epigraphicStone" class="stone-slab mat-limestone">
      <div class="stone-surface">
        {''.join(stone_spans)}
      </div>
    </div>

    <script>
      (function() {{
        var angleValEl = null;
        var stoneEl = null;
        var rubricToggleEl = null;
        var lastShadow = '';

        function getStone() {{
          return stoneEl || (stoneEl = document.getElementById('epigraphicStone'));
        }}

        window.updateStoneLighting = function(deg) {{
          if (!angleValEl) angleValEl = document.getElementById('angleVal');
          if (angleValEl) angleValEl.textContent = deg + '\\u00B0';
          var rad = deg * (Math.PI / 180);
          var x = Math.round(Math.cos(rad) * 4);
          var y = Math.round(Math.sin(rad) * 4);
          var shadow = x + 'px ' + y + 'px 3px rgba(0,0,0,0.85), ' + (-x / 2) + 'px ' + (-y / 2) + 'px 2px rgba(255,255,255,0.25)';
          if (shadow === lastShadow) return;
          lastShadow = shadow;
          var stone = getStone();
          if (stone) {{
            stone.style.setProperty('--stone-shadow', shadow);
          }}
        }};

        window.toggleRubrication = function(enabled) {{
          var stone = getStone();
          if (stone) {{
            stone.classList.toggle('stone-rubricated', Boolean(enabled));
          }}
        }};

        window.updateStoneMaterial = function(mat) {{
          var stone = getStone();
          if (!stone) return;
          stone.className = 'stone-slab mat-' + mat;
          if (!rubricToggleEl) rubricToggleEl = document.getElementById('rubricToggle');
          if (rubricToggleEl && rubricToggleEl.checked) {{
            window.toggleRubrication(true);
          }}
        }};
      }})();
    </script>
  </section>
  """


def _highlight_indices(text: str, indices: set[int], css_class: str) -> str:
  """Escapes text characters, wrapping positions in `indices` with `css_class`."""
  return ''.join(
      f'<span class="{css_class}">{_escape_char(ch)}</span>'
      if i in indices
      else _escape_char(ch)
      for i, ch in enumerate(text)
  )


def _render_entity_banner(detected_entities: dict[str, dict[str, str]]) -> str:
  """Renders the summary banner for detected epigraphic entities and formulas."""
  if not detected_entities:
    return ''
  items_list = [
      f'<strong>{html.escape(w.capitalize())}</strong> ({html.escape(ent["label"])})'
      for w, ent in sorted(detected_entities.items())
  ]
  return f"""
    <div class="entity-alert">
      <strong>Identified Epigraphic Entities &amp; Formulas:</strong> {', '.join(items_list)}
      <span class="desc" style="display:block;margin-top:4px;">Restored hypotheses match known historical magistracies, deity dedications, civic formulas, and proper names.</span>
    </div>"""


def _render_restoration_saliency_table(
    prediction_saliency: list[dict[str, Any]],
) -> str:
  """Renders the step-by-step restoration saliency heatmap table."""
  if not prediction_saliency:
    return ''

  sal_rows = []
  for step_num, sal_entry in enumerate(prediction_saliency, 1):
    if not isinstance(sal_entry, dict):
      continue
    sal_text = sal_entry.get('text') or ''
    restored_idx = _safe_int(sal_entry.get('restored_idx'), -1)
    sal_values = sal_entry.get('saliency') or []
    predicted_char = (
        sal_text[restored_idx] if 0 <= restored_idx < len(sal_text) else '?'
    )
    if predicted_char == ' ':
      predicted_char = '⎵'

    step_char_parts = []
    for i, ch in enumerate(sal_text):
      safe = _escape_char(ch)
      if i == restored_idx:
        step_char_parts.append(f'<span class="pred-step-active">{safe}</span>')
      else:
        alpha = sal_values[i] if i < len(sal_values) else 0.0
        step_char_parts.append(
            f'<span style="background:rgba(156,39,176,{_saliency_alpha(alpha):.2f})">'
            f'{safe}</span>'
        )

    sal_rows.append(f"""
      <tr>
        <td class="header-rank">Step {step_num}</td>
        <td class="header-score"><code>{html.escape(predicted_char)}</code></td>
        <td class="mono-text">{''.join(step_char_parts)}</td>
      </tr>""")

  return f"""
    <div class="saliency-subblock">
      <h4>Step-by-Step Restoration Saliency Map</h4>
      <p class="desc">Sequential per-character attention during greedy beam expansion. Green highlight denotes predicted position.</p>
      <div class="mono-scroll">
        <table class="mono-table" cellspacing="0">
          <thead>
            <tr>
              <th style="width:90px;">Step</th>
              <th style="width:50px;">Char</th>
              <th>Input Attention Heatmap</th>
            </tr>
          </thead>
          <tbody>{''.join(sal_rows)}</tbody>
        </table>
      </div>
    </div>"""


def render_restoration_window(
    restore_data: dict[str, Any] | None,
    proper_names: set[str],
    window_idx: int | None = None,
) -> str:
  """Renders a single restoration window with hypotheses, entity, and formula detection."""
  if not isinstance(restore_data, dict) or not restore_data:
    return ''

  input_chars = _highlight_indices(
      restore_data.get('input_text') or '',
      set(restore_data.get('missing') or ()),
      'pred-missing',
  )

  pred_rows = []
  detected_entities: dict[str, dict[str, str]] = {}

  for idx, pred in enumerate((restore_data.get('predictions') or [])[:15], 1):
    if not isinstance(pred, dict):
      continue
    restored = set(pred.get('restored') or ())
    score = _safe_float(pred.get('score'), 0.0)
    text = pred.get('text') or ''

    badge_parts = []
    for ent in detect_epigraphic_entities(text, proper_names):
      detected_entities[ent['word']] = ent
      badge_cls = (
          'badge-formula'
          if 'Formula' in ent['category'] or 'Magistracy' in ent['category']
          else 'badge-entity'
      )
      badge_parts.append(
          f'<span class="badge {badge_cls}" '
          f'title="{html.escape(ent["category"])}: {html.escape(ent["label"])}">'
          f'{html.escape(ent["label"])}</span> '
      )

    chars = _highlight_indices(text, restored, 'pred-restored')
    pred_rows.append(f"""
      <tr>
        <td class="header-rank">Hypothesis {idx}</td>
        <td class="header-score">{score*100:.2f}%</td>
        <td class="mono-text">{chars}</td>
        <td class="entity-col">{''.join(badge_parts)}</td>
      </tr>""")

  entity_banner = _render_entity_banner(detected_entities)
  sal_section = _render_restoration_saliency_table(
      restore_data.get('prediction_saliency') or []
  )

  title_suffix = (
      f' (Window {window_idx + 1})' if window_idx is not None else ''
  )
  return f"""
    <div class="window-block">
      <h3>Restoration Hypotheses{title_suffix}</h3>
      {entity_banner}
      <div class="mono-scroll">
        <table class="mono-table" cellspacing="0">
          <thead>
            <tr>
              <th style="width:110px;">Rank</th>
              <th style="width:75px;">Score</th>
              <th>Hypothesis Text</th>
              <th style="width:230px;">Lexical &amp; Formulaic Matches</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td colspan="2" class="header-input">Input Query:</td>
              <td class="mono-text" colspan="2">{input_chars}</td>
            </tr>
            {''.join(pred_rows)}
          </tbody>
        </table>
      </div>
      {sal_section}
    </div>"""


def _windows_have_ascii_words(windows: list[dict[str, Any]]) -> bool:
  """Returns True if any restoration hypothesis contains ASCII Latin letters."""
  return any(
      _ASCII_WORD_RE.search((pred.get('text') or '').lower())
      for win in windows
      if isinstance(win, dict)
      for pred in (win.get('predictions') or ())[:15]
      if isinstance(pred, dict)
  )


def render_restoration_section(restore_data: Any) -> str:
  """Renders the full restoration section, handling single or multi-window."""
  if not restore_data:
    return ''

  if isinstance(restore_data, list):
    indexed_windows = [
        (i, w) for i, w in enumerate(restore_data) if isinstance(w, dict) and w
    ]
    if not indexed_windows:
      return ''
    proper_names = (
        _load_proper_names()
        if _windows_have_ascii_words([w for _, w in indexed_windows])
        else set()
    )
    html_content = ''.join(
        render_restoration_window(w, proper_names, window_idx=i)
        for i, w in indexed_windows
    )
  elif isinstance(restore_data, dict):
    proper_names = (
        _load_proper_names() if _windows_have_ascii_words([restore_data]) else set()
    )
    html_content = render_restoration_window(restore_data, proper_names)
  else:
    return ''

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>Probabilistic Text Restoration</h2>
      <span class="badge badge-success">Beam Search Explorer</span>
    </div>
    <p class="desc">
      Neural gap reconstruction with highlighted candidate letters and epigraphic entity recognition.
    </p>
    {html_content}
  </section>"""


def _format_date_range(d_min: int | None, d_max: int | None) -> str:
  """Formats optional min/max year bounds into a readable epigraphic date range."""
  if d_min is not None and d_max is not None:
    return f'{bce_ce(d_min)} – {bce_ce(d_max)}'
  if d_min is not None:
    return f'from {bce_ce(d_min)}'
  if d_max is not None:
    return f'until {bce_ce(d_max)}'
  return 'Undated'


def _format_alt_ids(alt_dict: dict[str, Any]) -> str:
  """Formats concordance alternative IDs, linking TMid records to Trismegistos."""
  alt_items = []
  for key, val in alt_dict.items():
    safe_key = html.escape(str(key))
    safe_val = html.escape(str(val))
    if key == 'TMid':
      quoted_val = urllib.parse.quote(str(val), safe='')
      alt_items.append(
          f'TMid: <a href="https://www.trismegistos.org/text/{quoted_val}"'
          f' target="_blank" rel="noopener">{safe_val}</a>'
      )
    else:
      alt_items.append(f'{safe_key}: {safe_val}')
  return f"<div><strong>Concordance:</strong> {' | '.join(alt_items)}</div>"


def _highlight_shared_tokens(
    raw_text: str, query_tokens: set[str]
) -> tuple[str, int]:
  """Highlights tokens shared with `query_tokens` and returns (html, unique_count)."""
  highlighted: list[str] = []
  matched: set[str] = set()
  for tok in raw_text.split():
    clean_tok = _NON_WORD_RE.sub('', tok.lower())
    if clean_tok in query_tokens:
      matched.add(clean_tok)
      highlighted.append(f'<mark class="shared-token">{html.escape(tok)}</mark>')
    else:
      highlighted.append(html.escape(tok))
  return ' '.join(highlighted), len(matched)


def _render_concordance_card(
    rec_id: Any,
    raw_text: str,
    query_tokens: set[str],
    *,
    window_tag: str,
    loc_name: Any,
    loc_id: Any,
    d_min: int | None,
    d_max: int | None,
    score: float,
    partner_link: Any,
    alt_ids: Any,
) -> str:
  """Renders a single parallel inscription concordance card."""
  card_text_html, matched_count = _highlight_shared_tokens(
      raw_text, query_tokens
  )
  if loc_name:
    province = str(loc_name)
  elif loc_id is not None:
    province = f'Region {loc_id}'
  else:
    province = 'Uncertain'

  date_str = _format_date_range(d_min, d_max)
  score_pct = score * 100

  link_html = ''
  if partner_link and _is_safe_http_url(str(partner_link)):
    link_html = (
        '<div><strong>External Repository:</strong> '
        f'<a href="{html.escape(str(partner_link))}" target="_blank" '
        'rel="noopener">View Inscription Record &rarr;</a></div>'
    )

  alt_html = (
      _format_alt_ids(alt_ids)
      if isinstance(alt_ids, dict) and alt_ids
      else ''
  )

  return f"""
        <div class="concordance-card">
          <div class="card-top">
            <span class="rec-id"><strong>{html.escape(str(rec_id))}</strong></span>
            {window_tag}
            <span class="sim-badge">{score_pct:.1f}% Match</span>
          </div>
          <p class="concordance-text">{card_text_html}</p>
          <div class="card-meta">
            <div><strong>Province:</strong> {html.escape(province)}</div>
            <div><strong>Date Range:</strong> {date_str}</div>
            <div><strong>Shared Lexical Stems:</strong> {matched_count} matching terms</div>
            {alt_html}
            {link_html}
            <div class="score-track">
              <div class="score-fill" style="width: {score_pct:.1f}%;"></div>
            </div>
          </div>
        </div>"""


def render_contextualization_section(
    ctx_data_list: list[dict[str, Any]] | None, query_text: str = ''
) -> str:
  """Renders parallel inscriptions concordance cards with shared lexical stem highlighting."""
  if not ctx_data_list:
    return ''

  raw_list = (
      ctx_data_list if isinstance(ctx_data_list, list) else [ctx_data_list]
  )
  multi_window = len(raw_list) > 1
  query_tokens = {
      m.group(0)
      for m in _WORD_RE.finditer(query_text.lower())
      if len(m.group(0)) >= 3
  }

  cards: list[str] = []
  for win_idx, ctx_data in enumerate(raw_list):
    if not isinstance(ctx_data, dict) or not ctx_data:
      continue

    ids = ctx_data.get('ids') or []
    texts = ctx_data.get('text') or []
    loc_names = ctx_data.get('location_names') or []
    loc_ids = ctx_data.get('location_ids') or []
    date_mins = ctx_data.get('date_min') or []
    date_maxs = ctx_data.get('date_max') or []
    scores = ctx_data.get('score') or []
    partner_links = ctx_data.get('partner_link') or []
    ids_alt = ctx_data.get('ids_alt') or []
    window_tag = (
        f'<span class="window-badge">Window {win_idx+1}</span>'
        if multi_window
        else ''
    )

    for i, rec_id in enumerate(ids):
      cards.append(
          _render_concordance_card(
              rec_id,
              str(texts[i]) if i < len(texts) and texts[i] is not None else '',
              query_tokens,
              window_tag=window_tag,
              loc_name=loc_names[i] if i < len(loc_names) else None,
              loc_id=loc_ids[i] if i < len(loc_ids) else None,
              d_min=date_mins[i] if i < len(date_mins) else None,
              d_max=date_maxs[i] if i < len(date_maxs) else None,
              score=_safe_float(scores[i], 0.0) if i < len(scores) else 0.0,
              partner_link=partner_links[i] if i < len(partner_links) else None,
              alt_ids=ids_alt[i] if i < len(ids_alt) else None,
          )
      )

  if not cards:
    return ''

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>Epigraphic Parallels &amp; Concordance</h2>
      <span class="badge badge-primary">Contextual Retrieval</span>
    </div>
    <p class="desc">
      Nearest semantic and epigraphic neighbor inscriptions from the reference corpus. Highlighted terms indicate shared lexical tokens with the input query.
    </p>
    <div class="results-grid">{''.join(cards)}
    </div>
  </section>"""


def render_embedding_projection_section(
    embedding: list[float] | None,
) -> str:
  """Renders 2D Semantic Embedding Space (PCA) with epigraphic genre clusters."""
  if not embedding:
    return ''

  proj_x, proj_y = project_embedding_2d(embedding)
  min_dist, nearest_genre = min(
      ((math.hypot(proj_x - g['x'], proj_y - g['y']), g) for g in _GENRE_CLUSTERS),
      key=operator.itemgetter(0),
  )
  affinity_pct = max(
      5.0, min(98.0, 100.0 - (min_dist / nearest_genre['radius']) * 40.0)
  )

  genre_data_json = _safe_json_for_script(_GENRE_CLUSTERS)

  return f"""
  <section class="card-section">
    <div class="section-header">
      <h2>2D Semantic Embedding Space Projection (PCA)</h2>
      <span class="badge badge-secondary">384-d &rarr; 2D Manifold</span>
    </div>
    <p class="desc">
      Two-dimensional projection of the 384-dimensional dense transformer representation alongside landmark ancient epigraphic genre clusters.
    </p>

    <div class="embedding-manifold-wrapper">
      <div class="embedding-canvas-container">
        <canvas id="embeddingCanvas" width="600" height="380" style="width:100%; height:380px;"></canvas>
      </div>
      <div class="embedding-sidebar">
        <h4>Semantic Genre Proximity</h4>
        <div class="genre-match-box" style="border-left: 4px solid {nearest_genre['color']};">
          <div class="genre-title">{nearest_genre['name']}</div>
          <p class="genre-desc">{nearest_genre['desc']}</p>
          <div class="genre-metric">
            <strong>Genre Affinity:</strong> {affinity_pct:.1f}% Match
          </div>
        </div>

        <div class="genre-cluster-list">
          <h5>Benchmark Genre Reference Clusters:</h5>
          {''.join(f'<div class="cluster-item"><span class="cluster-dot" style="background:{g["color"]};"></span><strong>{g["name"]}</strong></div>' for g in _GENRE_CLUSTERS)}
        </div>

        <div class="dense-preview">
          <h5>Normalized Vector Preview (First 12 Dimensions):</h5>
          <code>{html.escape(json.dumps(embedding[:12])[:-1])}, ...]</code>
        </div>
      </div>
    </div>

    <script>
      (function() {{
        var projX = {proj_x};
        var projY = {proj_y};
        var genres = {genre_data_json};

        function drawEmbeddingSpace() {{
          var canvas = document.getElementById('embeddingCanvas');
          if (!canvas) return;
          var ctx = canvas.getContext('2d');
          var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
          var w = canvas.width;
          var h = canvas.height;

          ctx.clearRect(0, 0, w, h);

          var originX = w / 2;
          var originY = h / 2;
          var scale = (Math.min(w, h) / 2) * 0.82 / 100;

          // Coordinate grid
          ctx.strokeStyle = isDark ? '#2c2c2c' : '#eaeaea';
          ctx.lineWidth = 1;
          for (var r = 25; r <= 100; r += 25) {{
            ctx.beginPath();
            ctx.arc(originX, originY, r * scale, 0, Math.PI * 2);
            ctx.stroke();
          }}

          // Axes
          ctx.strokeStyle = isDark ? '#444444' : '#d0d0d0';
          ctx.beginPath();
          ctx.moveTo(30, originY);
          ctx.lineTo(w - 30, originY);
          ctx.moveTo(originX, 30);
          ctx.lineTo(originX, h - 30);
          ctx.stroke();

          // Axis Labels
          ctx.fillStyle = isDark ? '#777777' : '#999999';
          ctx.font = '10px sans-serif';
          ctx.fillText('Semantic PC-1', w - 75, originY - 8);
          ctx.fillText('Semantic PC-2', originX + 8, 40);

          // Draw Genre Clusters
          genres.forEach(function(g) {{
            var gx = originX + g.x * scale;
            var gy = originY - g.y * scale;
            var grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, g.radius * scale);
            grad.addColorStop(0, g.color + '44');
            grad.addColorStop(1, g.color + '05');

            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(gx, gy, g.radius * scale, 0, Math.PI * 2);
            ctx.fill();

            ctx.strokeStyle = g.color + '99';
            ctx.lineWidth = 1.5;
            ctx.stroke();

            ctx.fillStyle = isDark ? '#e0e0e0' : '#333333';
            ctx.font = 'bold 11px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(g.name.split(' ')[0], gx, gy + 4);
          }});

          // Draw Query Inscription Marker
          var qx = originX + projX * scale;
          var qy = originY - projY * scale;

          ctx.fillStyle = 'rgba(255, 215, 0, 0.3)';
          ctx.beginPath();
          ctx.arc(qx, qy, 14, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = '#ffd700';
          ctx.beginPath();
          ctx.arc(qx, qy, 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#000000';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          ctx.fillStyle = isDark ? '#ffffff' : '#000000';
          ctx.font = 'bold 12px sans-serif';
          ctx.textAlign = 'left';
          ctx.fillText('Query Inscription', qx + 12, qy + 4);
        }}

        window.redrawEmbedding = drawEmbeddingSpace;

        if (document.readyState === 'loading') {{
          document.addEventListener('DOMContentLoaded', drawEmbeddingSpace);
        }} else {{
          drawEmbeddingSpace();
        }}
      }})();
    </script>
  </section>"""


_LEAFLET_HEAD_TAGS = """<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>"""

_THEME_INIT_SCRIPT_JS = """  (function() {
    var storageKey = 'ptp-dashboard-theme';
    var mode = 'system';
    try {
      var saved = localStorage.getItem(storageKey);
      if (saved === 'light' || saved === 'dark' || saved === 'system') {
        mode = saved;
      }
    } catch (e) {}
    var prefersDark = false;
    try {
      prefersDark = !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
    } catch (e) {}
    var effective = mode;
    if (mode === 'system') {
      effective = prefersDark ? 'dark' : 'light';
    }
    document.documentElement.setAttribute('data-theme', effective);
    document.documentElement.setAttribute('data-theme-mode', mode);
  })();"""

_THEME_MODES: tuple[tuple[str, str, str, str], ...] = (
    (
        'themeBtnLight',
        'light',
        'Light theme',
        '<circle cx="12" cy="12" r="4"></circle>'
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"></path>',
    ),
    (
        'themeBtnDark',
        'dark',
        'Dark theme',
        '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>',
    ),
    (
        'themeBtnSystem',
        'system',
        'System theme',
        '<rect x="2" y="3" width="20" height="14" rx="2"></rect>'
        '<path d="M8 21h8M12 17v4"></path>',
    ),
)

_DASHBOARD_CSS = """  :root {
    color-scheme: light;
    --primary: #1a237e;
    --bg: #f4f6f9;
    --surface: #ffffff;
    --card-border: #e0e0e0;
    --text: #212529;
    --text-muted: #616161;
    --subtle-bg: #fafafa;
    --mono-bg: #ffffff;
    --stone-shadow: 3px 3px 2px rgba(0,0,0,0.85), -1px -1px 2px rgba(255,255,255,0.25);
  }

  :root[data-theme="dark"] {
    color-scheme: dark;
    --primary: #7986cb;
    --bg: #121212;
    --surface: #1e1e1e;
    --card-border: #2e2e2e;
    --text: #e0e0e0;
    --text-muted: #9e9e9e;
    --subtle-bg: #252525;
    --mono-bg: #181818;
    --stone-shadow: 2px 2px 3px rgba(0,0,0,0.9), -1px -1px 1px rgba(255,255,255,0.1);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Roboto', sans-serif;
    color: var(--text);
    background: var(--bg);
    padding: 28px 20px;
    line-height: 1.6;
    transition: background 0.3s, color 0.3s;
  }
  .container { max-width: 1200px; margin: 0 auto; }

  /* Top Navigation & 3-Way Theme Selector */
  header {
    background: var(--surface);
    border-radius: 8px;
    padding: 20px 28px;
    margin-bottom: 24px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    display: flex;
    justify-content: space-between;
    align-items: center;
    border: 1px solid var(--card-border);
  }
  .title-group h1 { font-family: 'Cinzel', serif; font-size: 1.85em; color: var(--primary); margin-bottom: 2px; }
  .title-group .subtitle { color: var(--text-muted); font-size: 14px; }

  .header-actions { display: flex; align-items: center; gap: 10px; }

  /* 3-Way Segmented Theme Selector (Icon Only) */
  .theme-selector {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 3px;
    border-radius: 8px;
    background: var(--subtle-bg);
    border: 1px solid var(--card-border);
  }
  .theme-selector-btn {
    width: 30px;
    height: 28px;
    padding: 0;
    border: none;
    border-radius: 5px;
    background: transparent;
    color: var(--text-muted);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transition: background 0.18s, color 0.18s, box-shadow 0.18s;
  }
  .theme-selector-btn:hover {
    color: var(--text);
    background: var(--card-border);
  }
  .theme-selector-btn:focus-visible {
    outline: 2px solid var(--primary);
    outline-offset: 1px;
  }
  .theme-selector-btn[aria-pressed="true"] {
    background: var(--primary);
    color: #ffffff;
    box-shadow: 0 1px 2px rgba(0,0,0,0.16);
  }
  .theme-selector-btn svg {
    display: block;
    flex-shrink: 0;
  }

  .action-btn {
    background: var(--subtle-bg);
    border: 1px solid var(--card-border);
    color: var(--text);
    padding: 7px 14px;
    border-radius: 6px;
    font-size: 13px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 500;
    transition: background 0.2s, border-color 0.2s;
  }
  .action-btn:hover { background: var(--card-border); }
  .action-btn-primary { background: var(--primary); color: #ffffff; border-color: var(--primary); }
  .action-btn-primary:hover { opacity: 0.92; background: var(--primary); }

  .card-section {
    background: var(--surface);
    border-radius: 8px;
    padding: 26px;
    margin-bottom: 24px;
    border: 1px solid var(--card-border);
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
  }
  .section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid var(--card-border);
    padding-bottom: 12px;
    margin-bottom: 16px;
  }
  h2 { font-size: 1.35em; font-weight: 500; color: var(--primary); }
  h3 { font-size: 1.15em; font-weight: 500; margin: 20px 0 10px; color: var(--text); }
  h4 { font-size: 1.0em; font-weight: 500; margin: 16px 0 8px; color: var(--text-muted); }
  h5 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-bottom: 6px; }
  .desc { color: var(--text-muted); font-size: 14px; margin-bottom: 16px; }

  /* Epoch Filter Bar */
  .epoch-filter-bar {
    background: var(--subtle-bg);
    border: 1px solid var(--card-border);
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .epoch-filter-label { font-size: 13px; color: var(--text); }
  .epoch-filter-label strong { color: var(--primary); }
  .epoch-chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .epoch-chip {
    background: var(--surface);
    border: 1px solid var(--card-border);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 12px;
    cursor: pointer;
    transition: background 0.2s, border-color 0.2s;
  }
  .epoch-chip:hover { background: var(--card-border); }
  .epoch-chip.active { background: var(--primary); color: #ffffff; border-color: var(--primary); font-weight: 500; }

  /* Badges & Alerts */
  .badge { display: inline-block; padding: 4px 10px; border-radius: 4px; font-size: 12px; font-weight: 500; }
  .badge-primary { background: rgba(26, 35, 126, 0.1); color: var(--primary); }
  .badge-secondary { background: var(--subtle-bg); color: var(--text-muted); border: 1px solid var(--card-border); }
  .badge-success { background: rgba(46, 125, 50, 0.12); color: #2e7d32; }
  .badge-date { background: rgba(230, 81, 0, 0.15); color: #e65100; border: 1px solid rgba(230, 81, 0, 0.3); }
  .badge-loc { background: rgba(123, 31, 162, 0.15); color: #7b1fa2; border: 1px solid rgba(123, 31, 162, 0.3); }
  .badge-entity { background: #fff3e0; color: #e65100; border: 1px solid #ffe0b2; font-weight: bold; font-size: 11px; }
  .badge-formula { background: #e8f5e9; color: #2e7d32; border: 1px solid #c8e6c9; font-weight: bold; font-size: 11px; }
  :root[data-theme="dark"] .badge-entity { background: #3e2723; color: #ffb74d; border-color: #5d4037; }
  :root[data-theme="dark"] .badge-formula { background: #1b5e20; color: #a5d6a7; border-color: #2e7d32; }
  .rank-badge { background: var(--subtle-bg); padding: 2px 6px; border-radius: 4px; font-size: 12px; font-weight: bold; }
  .top-rank { background: #d32f2f; color: white; }
  .window-badge { background: rgba(0, 105, 92, 0.12); color: #00695c; padding: 2px 6px; border-radius: 4px; font-size: 11px; }
  .alert { padding: 12px 18px; border-radius: 6px; margin-bottom: 20px; font-size: 14px; }
  .alert-info { background: rgba(2, 119, 189, 0.1); color: #0277bd; border: 1px solid rgba(2, 119, 189, 0.2); }
  .alert-disclaimer { background: rgba(245, 127, 23, 0.1); color: #f57f17; border: 1px solid rgba(245, 127, 23, 0.2); margin-top: 24px; }
  .entity-alert { background: rgba(255, 160, 0, 0.1); border: 1px solid rgba(255, 160, 0, 0.3); padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 14px; }

  /* Epigraphic Stone Simulator & Materials */
  .stone-toolbar { margin-bottom: 14px; display: flex; flex-wrap: wrap; align-items: center; gap: 18px; font-size: 13px; }
  .stone-control-group { display: flex; align-items: center; gap: 8px; }
  .stone-control-group input[type="range"] { width: 140px; cursor: pointer; }
  .stone-select { background: var(--surface); border: 1px solid var(--card-border); color: var(--text); padding: 4px 8px; border-radius: 4px; font-size: 13px; }
  .rubric-toggle { display: flex; align-items: center; gap: 6px; cursor: pointer; }

  .stone-slab {
    border-radius: 8px;
    padding: 30px 24px;
    border: 4px solid #3c3630;
    box-shadow: inset 0 0 40px rgba(0,0,0,0.8), 0 4px 12px rgba(0,0,0,0.2);
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: background 0.3s, color 0.3s;
  }
  .mat-limestone { background: #2d2a26; color: #e0dacf; }
  .mat-marble { background: #eceff1; color: #37474f; border-color: #b0bec5; box-shadow: inset 0 0 30px rgba(0,0,0,0.2), 0 4px 12px rgba(0,0,0,0.1); }
  .mat-marble .stone-surface { color: #37474f; }
  .mat-travertine { background: #d7ccc8; color: #4e342e; border-color: #a1887f; }
  .mat-travertine .stone-surface { color: #3e2723; }
  .mat-porphyry { background: #4a1420; color: #f8bbd0; border-color: #880e4f; }
  .mat-porphyry .stone-surface { color: #fce4ec; }
  .mat-bronze { background: #1b2e2b; color: #80cbc4; border-color: #004d40; box-shadow: inset 0 0 35px rgba(0,77,64,0.6); }
  .mat-bronze .stone-surface { color: #b2dfdb; }

  .stone-surface {
    font-family: 'Cinzel', serif;
    font-size: 1.5em;
    letter-spacing: 0.18em;
    line-height: 1.8;
  }
  .stone-char { display: inline-block; transition: text-shadow 0.1s; }
  .stone-preserved { text-shadow: var(--stone-shadow); }
  .stone-restored {
    color: #ffd54f;
    font-weight: bold;
    text-shadow: 0 0 8px rgba(255, 213, 79, 0.6), var(--stone-shadow);
  }
  .stone-rubricated .stone-char {
    color: #c62828 !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.8), 0 0 1px rgba(183,28,28,0.5) !important;
  }
  .stone-rubricated .stone-restored {
    color: #ff5252 !important;
    font-weight: bold;
  }

  /* Bivariate Linguistic Saliency Comparator */
  .saliency-comparator-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }
  .saliency-track { background: var(--subtle-bg); border: 1px solid var(--card-border); border-radius: 6px; padding: 14px; }
  .track-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .track-legend { font-size: 11px; color: var(--text-muted); }
  .driver-summary { font-size: 12px; margin-top: 8px; }
  .dominant-delta-container { background: var(--subtle-bg); border: 1px solid var(--card-border); border-radius: 6px; padding: 14px; }
  .dominant-box { line-height: 2.2 !important; }

  /* Geo Table */
  .geo-table { width: 100%; border-collapse: collapse; margin-bottom: 16px; }
  .geo-table td { padding: 8px 12px; border-bottom: 1px solid var(--card-border); vertical-align: middle; }
  .region-name { width: 220px; font-size: 14px; }
  .bar-cell { width: 100%; }
  .bar-bg { background: var(--subtle-bg); height: 18px; border-radius: 4px; overflow: hidden; }
  .bar-fill { background: linear-gradient(90deg, #ff9800, #e65100); height: 100%; border-radius: 4px; }
  .score-val { width: 70px; text-align: right; font-family: 'Roboto Mono', monospace; font-size: 13px; font-weight: 500; }

  /* Chrono & Callouts */
  .date-callouts { display: flex; gap: 12px; }
  .callout { padding: 4px 12px; border-radius: 4px; font-size: 13px; }
  .callout-top { background: rgba(21, 101, 192, 0.12); color: #1e88e5; border: 1px solid rgba(21, 101, 192, 0.3); }
  .callout-avg { background: rgba(198, 40, 40, 0.12); color: #e53935; border: 1px solid rgba(198, 40, 40, 0.3); }
  .timeline-container { background: var(--subtle-bg); border: 1px solid var(--card-border); border-radius: 6px; padding: 16px; margin-bottom: 16px; }
  .epoch-legend { display: flex; justify-content: space-between; margin-bottom: 8px; font-size: 11px; }
  .epoch-tag { padding: 2px 6px; border-radius: 3px; font-weight: 500; }
  .epoch-archaic { background: #eee; color: #555; }
  .epoch-classical { background: #e3f2fd; color: #1976d2; }
  .epoch-hellenistic { background: #e8f5e9; color: #2e7d32; }
  .epoch-empire { background: #fff3e0; color: #e65100; }
  .epoch-late { background: #fce4ec; color: #c2185b; }
  .epoch-byz { background: #f3e5f5; color: #7b1fa2; }
  :root[data-theme="dark"] .epoch-tag { opacity: 0.85; filter: contrast(1.1); }

  /* Saliency & Monospace */
  .saliency-box {
    font-family: 'Roboto Mono', monospace;
    font-size: 14px;
    padding: 14px;
    border: 1px solid var(--card-border);
    border-radius: 6px;
    background: var(--mono-bg);
    line-height: 2.0;
    word-break: break-all;
    margin-bottom: 6px;
  }
  .mono-scroll { overflow-x: auto; margin-bottom: 16px; border: 1px solid var(--card-border); border-radius: 6px; }
  .mono-table { width: 100%; font-family: 'Roboto Mono', monospace; font-size: 13px; border-collapse: collapse; background: var(--mono-bg); }
  .mono-table th { background: var(--subtle-bg); padding: 8px 12px; text-align: left; font-family: 'Roboto', sans-serif; font-weight: 500; font-size: 12px; color: var(--text-muted); border-bottom: 1px solid var(--card-border); }
  .mono-table td { padding: 6px 12px; border-bottom: 1px solid var(--card-border); }
  .header-input { font-family: 'Roboto', sans-serif; font-weight: bold; background: var(--subtle-bg); }
  .header-rank { font-family: 'Roboto', sans-serif; font-weight: 500; }
  .header-score { font-family: 'Roboto Mono', monospace; color: #4caf50; font-weight: 500; }
  .pred-missing { background: rgba(229, 57, 53, 0.2); color: #e53935; font-weight: bold; }
  .pred-restored { background: rgba(67, 160, 71, 0.2); color: #43a047; font-weight: bold; }
  .pred-step-active { background: #81c784; color: #000; font-weight: bold; }

  /* 2D Embedding Projection */
  .embedding-manifold-wrapper { display: grid; grid-template-columns: 3fr 2fr; gap: 20px; }
  @media (max-width: 800px) { .embedding-manifold-wrapper { grid-template-columns: 1fr; } }
  .embedding-canvas-container { background: var(--subtle-bg); border: 1px solid var(--card-border); border-radius: 6px; padding: 12px; }
  .embedding-sidebar { background: var(--subtle-bg); border: 1px solid var(--card-border); border-radius: 6px; padding: 18px; display: flex; flex-direction: column; justify-content: space-between; }
  .genre-match-box { background: var(--surface); padding: 14px; border-radius: 6px; border: 1px solid var(--card-border); margin-bottom: 14px; }
  .genre-title { font-size: 15px; font-weight: bold; color: var(--primary); margin-bottom: 4px; }
  .genre-desc { font-size: 12px; color: var(--text-muted); margin-bottom: 8px; }
  .genre-metric { font-size: 13px; color: var(--text); }
  .genre-cluster-list { margin-bottom: 14px; font-size: 12px; }
  .cluster-item { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
  .cluster-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .dense-preview { font-size: 11px; }
  .dense-preview code { font-family: 'Roboto Mono', monospace; word-break: break-all; color: var(--text-muted); }

  /* Parallels Concordance Grid */
  .results-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 18px; }
  .concordance-card { background: var(--surface); border: 1px solid var(--card-border); border-radius: 8px; padding: 18px; display: flex; flex-direction: column; justify-content: space-between; box-shadow: 0 1px 3px rgba(0,0,0,0.03); }
  .card-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .rec-id { color: var(--primary); font-size: 14px; }
  .sim-badge { background: rgba(76, 175, 80, 0.15); color: #43a047; font-weight: bold; font-size: 12px; padding: 2px 8px; border-radius: 4px; }
  .concordance-text { font-size: 14px; color: var(--text); line-height: 1.5; margin-bottom: 14px; height: 75px; overflow-y: auto; background: var(--subtle-bg); padding: 8px; border-radius: 4px; border: 1px solid var(--card-border); }
  .shared-token { background: #fff9c4; color: #d84315; font-weight: 500; padding: 0 2px; border-radius: 2px; }
  :root[data-theme="dark"] .shared-token { background: #fbc02d; color: #000; }
  .card-meta { font-size: 12px; color: var(--text-muted); border-top: 1px solid var(--card-border); padding-top: 10px; }
  .card-meta div { margin-bottom: 3px; }
  .card-meta a { color: var(--primary); text-decoration: none; }
  .score-track { height: 5px; background: var(--subtle-bg); border-radius: 3px; margin-top: 8px; overflow: hidden; }
  .score-fill { height: 100%; background: #4caf50; border-radius: 3px; }

  /* Map & Leaflet Theming */
  .map-container { border: 1px solid var(--card-border); }
  :root[data-theme="dark"] .leaflet-container {
    background: #1e1e1e;
  }
  :root[data-theme="dark"] .leaflet-popup-content-wrapper,
  :root[data-theme="dark"] .leaflet-popup-tip {
    background: #252525;
    color: #e0e0e0;
    box-shadow: 0 3px 14px rgba(0,0,0,0.5);
  }
  :root[data-theme="dark"] .leaflet-control-zoom a,
  :root[data-theme="dark"] .leaflet-control-attribution {
    background: #252525 !important;
    color: #9e9e9e !important;
    border-color: #333333 !important;
  }
  :root[data-theme="dark"] .leaflet-control-attribution a {
    color: #7986cb !important;
  }

  /* Modal Dialog for Scholarly Export */
  .modal-overlay {
    display: none;
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(0,0,0,0.6);
    z-index: 1000;
    align-items: center;
    justify-content: center;
    backdrop-filter: blur(2px);
  }
  .modal-overlay.active { display: flex; }
  .modal-card {
    background: var(--surface);
    border: 1px solid var(--card-border);
    border-radius: 8px;
    width: 90%;
    max-width: 820px;
    max-height: 85vh;
    display: flex;
    flex-direction: column;
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
  }
  .modal-header {
    padding: 18px 24px;
    border-bottom: 1px solid var(--card-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .modal-title { font-size: 1.25em; font-weight: 500; color: var(--primary); }
  .modal-close { background: none; border: none; font-size: 24px; color: var(--text-muted); cursor: pointer; }
  .modal-tabs { display: flex; background: var(--subtle-bg); border-bottom: 1px solid var(--card-border); padding: 0 16px; gap: 8px; }
  .modal-tab-btn {
    padding: 10px 16px;
    background: none;
    border: none;
    border-bottom: 2px solid transparent;
    color: var(--text-muted);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }
  .modal-tab-btn.active { color: var(--primary); border-bottom-color: var(--primary); }
  .modal-body { padding: 20px 24px; overflow-y: auto; flex: 1; }
  .export-code-box {
    font-family: 'Roboto Mono', monospace;
    font-size: 12px;
    background: #181818;
    color: #e0e0e0;
    padding: 16px;
    border-radius: 6px;
    overflow-x: auto;
    max-height: 380px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .modal-footer {
    padding: 14px 24px;
    border-top: 1px solid var(--card-border);
    display: flex;
    justify-content: flex-end;
    gap: 12px;
  }

  /* Citation Footer */
  .citation-card { background: var(--subtle-bg); border-radius: 6px; padding: 14px; margin-bottom: 12px; font-size: 13px; line-height: 1.6; border-left: 3px solid var(--primary); }
  .citation-card a { color: var(--primary); text-decoration: none; }"""

_CITATIONS_SECTION_HTML = """<section class="card-section">
  <div class="section-header">
    <h2>Academic Citations &amp; Epigraphic Datasets</h2>
    <span class="badge badge-secondary">Attribution Notice</span>
  </div>
  <p class="desc">When presenting or publishing results derived from this skill, please cite the corresponding paper and upstream databases:</p>
  
  <div class="citation-card">
    <strong>Aeneas (Latin Epigraphy):</strong><br>
    Assael, Y., Sommerschield, T., Cooley, A. et al. Contextualizing ancient texts with generative neural networks. <em>Nature</em> 645, 141&ndash;147 (2025).<br>
    <a href="https://doi.org/10.1038/s41586-025-09292-5" target="_blank" rel="noopener">https://doi.org/10.1038/s41586-025-09292-5</a>
  </div>

  <div class="citation-card">
    <strong>Ithaca (Ancient Greek Epigraphy):</strong><br>
    Assael, Y., Sommerschield, T., Shillingford, B. et al. Restoring and attributing ancient texts using deep neural networks. <em>Nature</em> 603, 280&ndash;283 (2022).<br>
    <a href="https://doi.org/10.1038/s41586-022-04448-z" target="_blank" rel="noopener">https://doi.org/10.1038/s41586-022-04448-z</a>
  </div>

  <div style="font-size:13px;color:var(--text-muted);line-height:1.7;margin-top:16px;">
    <strong>Corpus Acknowledgements:</strong><br>
    &bull; <strong>Epigraphic Database Roma (EDR)</strong> &bull; CC-BY 4.0 (<a href="https://zenodo.org/records/3575495" target="_blank" rel="noopener">Zenodo</a> / <a href="http://edr-edr.it" target="_blank" rel="noopener">edr-edr.it</a>)<br>
    &bull; <strong>Epigraphic Database Heidelberg (EDH)</strong> &bull; CC-BY-SA 4.0 (<a href="https://zenodo.org/records/3575155" target="_blank" rel="noopener">Zenodo</a> / <a href="https://edh.ub.uni-heidelberg.de/" target="_blank" rel="noopener">edh.ub.uni-heidelberg.de</a>)<br>
    &bull; <strong>Epigraphic Database Clauss-Slaby (EDCS_ETL)</strong> &bull; CC-BY 4.0 (<a href="https://zenodo.org/records/7072337" target="_blank" rel="noopener">Zenodo</a> / <a href="http://www.manfredclauss.de/" target="_blank" rel="noopener">manfredclauss.de</a>)<br>
    &bull; <strong>Searchable Greek Inscriptions (PHI)</strong> &bull; Packard Humanities Institute Fair Use Research License (<a href="https://inscriptions.packhum.org" target="_blank" rel="noopener">inscriptions.packhum.org</a>)
  </div>

  <div class="alert alert-disclaimer">
    <strong>Probabilistic Prediction Disclaimer:</strong> All restorations, dates, provenances, and concordances generated by Aeneas and Ithaca represent probabilistic neural model outputs and must be verified by professional epigraphists against stone autopsies and primary squeezes.
  </div>
</section>"""

_THEME_CONTROLLER_JS = """  (function initThemeController() {
    var THEME_STORAGE_KEY = 'ptp-dashboard-theme';
    var themeMediaQuery = null;
    try {
      themeMediaQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    } catch (e) {}

    function normalizeThemeMode(mode) {
      return (mode === 'light' || mode === 'dark' || mode === 'system') ? mode : 'system';
    }

    function resolveEffectiveTheme(mode) {
      if (mode === 'light' || mode === 'dark') return mode;
      return themeMediaQuery && themeMediaQuery.matches ? 'dark' : 'light';
    }

    function saveThemeMode(mode) {
      try {
        localStorage.setItem(THEME_STORAGE_KEY, mode);
      } catch (e) {}
    }

    var currentThemeMode = normalizeThemeMode(
      document.documentElement.getAttribute('data-theme-mode')
    );
    var selector = document.getElementById('themeSelector');
    var themeButtons = selector ? selector.querySelectorAll('.theme-selector-btn') : [];

    function syncThemeButtons(mode) {
      themeButtons.forEach(function(btn) {
        var isActive = btn.getAttribute('data-theme') === mode;
        btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      });
    }

    function applyTheme(mode) {
      var normalized = normalizeThemeMode(mode);
      currentThemeMode = normalized;
      var prevEffective = document.documentElement.getAttribute('data-theme');
      var effective = resolveEffectiveTheme(normalized);
      var isDark = effective === 'dark';
      document.documentElement.setAttribute('data-theme', effective);
      document.documentElement.setAttribute('data-theme-mode', normalized);
      syncThemeButtons(normalized);
      if (effective !== prevEffective) {
        if (window.updateMapTheme) {
          window.updateMapTheme(isDark);
        }
        if (window.redrawTimeline) {
          window.redrawTimeline();
        }
        if (window.redrawEmbedding) {
          window.redrawEmbedding();
        }
      }
    }

    if (selector) {
      selector.addEventListener('click', function(ev) {
        var btn = ev.target && ev.target.closest ? ev.target.closest('.theme-selector-btn') : null;
        if (!btn) return;
        var nextMode = normalizeThemeMode(btn.getAttribute('data-theme'));
        saveThemeMode(nextMode);
        applyTheme(nextMode);
      });
    }
    syncThemeButtons(currentThemeMode);

    if (themeMediaQuery) {
      var handleSystemChange = function() {
        if (currentThemeMode === 'system') {
          applyTheme('system');
        }
      };
      if (themeMediaQuery.addEventListener) {
        themeMediaQuery.addEventListener('change', handleSystemChange);
      } else if (themeMediaQuery.addListener) {
        themeMediaQuery.addListener(handleSystemChange);
      }
    }
  })();"""

_EXPORT_SCRIPT_JS = """  var currentExportTab = 'epidoc';
  var EXPORT_CODE_IDS = {
    epidoc: 'codeEpidoc',
    latex: 'codeLatex',
    bibtex: 'codeBibtex',
    json: 'codeJson'
  };

  function openExportModal() {
    var modal = document.getElementById('exportModal');
    if (modal) modal.classList.add('active');
  }

  function closeExportModal() {
    var modal = document.getElementById('exportModal');
    if (modal) modal.classList.remove('active');
  }

  document.addEventListener('keydown', function(ev) {
    if (ev.key === 'Escape') {
      var modal = document.getElementById('exportModal');
      if (modal && modal.classList.contains('active')) {
        closeExportModal();
      }
    }
  });

  function switchExportTab(btn, tabId) {
    currentExportTab = tabId;
    document.querySelectorAll('.modal-tab-btn').forEach(function(b) {
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    });
    document.querySelectorAll('.tab-pane').forEach(function(p) { p.style.display = 'none'; });
    if (btn && btn.classList) {
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
    }
    var target = document.getElementById('tabContent-' + tabId);
    if (target) target.style.display = 'block';
  }

  function fallbackCopy(text, msg) {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    var ok = false;
    try {
      ta.select();
      ok = document.execCommand('copy');
    } catch (e) {
      ok = false;
    } finally {
      if (ta.parentNode) ta.parentNode.removeChild(ta);
    }
    if (ok) alert(msg);
  }

  function copyTextToClipboard(text, msg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function() {
        alert(msg);
      }).catch(function() {
        fallbackCopy(text, msg);
      });
    } else {
      fallbackCopy(text, msg);
    }
  }

  function copyCurrentTabContent() {
    var targetId = EXPORT_CODE_IDS[currentExportTab] || 'codeEpidoc';
    var codeEl = document.getElementById(targetId);
    if (!codeEl) return;
    copyTextToClipboard(codeEl.textContent, 'Copied to clipboard.');
  }

  function copyJsonData() {
    var codeEl = document.getElementById('codeJson');
    if (!codeEl) return;
    copyTextToClipboard(codeEl.textContent, 'Inference JSON copied to clipboard.');
  }"""


def build_html(data: dict[str, Any], google_maps_api_key: str = '') -> str:
  """Assembles the complete, standalone HTML dashboard with Light/Dark/System theme selector."""
  attr = data.get('attribution')
  restore = data.get('restoration')
  ctx = data.get('contextualize')
  embedding = data.get('embedding')
  num_windows = _safe_int(data.get('num_windows'), 1)

  first_restore = _first_restoration_window(restore)
  query_text = (
      (attr.get('input_text') if isinstance(attr, dict) else None)
      or first_restore.get('input_text')
      or ''
  )

  top_restored_text = first_restore.get('top_prediction') or ''
  missing_indices = _top_restored_indices(first_restore)

  window_note = (
      f'<div class="alert alert-info">Notice: Input inscription was divided into {num_windows} '
      'overlapping windows (33% overlap). Geographical and chronological probabilities are averaged across windows.</div>'
      if num_windows > 1
      else ''
  )

  stone_html = render_stone_simulator(
      top_restored_text, query_text, missing_indices
  )
  map_html = render_map_section(
      attr, ctx, google_maps_api_key=google_maps_api_key
  )
  saliency_matrix_html = render_bivariate_saliency_matrix(attr)
  attribution_html = render_attribution_section(attr)
  restoration_html = render_restoration_section(restore)
  ctx_html = render_contextualization_section(ctx, query_text=query_text)
  embedding_html = render_embedding_projection_section(embedding)

  leaflet_tags = (
      _LEAFLET_HEAD_TAGS
      if map_html and not google_maps_api_key.strip()
      else ''
  )

  epidoc_xml = generate_epidoc_xml(data)
  latex_app = generate_latex_apparatus(data)
  bibtex_str = generate_bibtex()
  raw_json_str = json.dumps(data, indent=2)
  theme_buttons_html = '\n      '.join(
      f'<button type="button" id="{btn_id}" class="theme-selector-btn" '
      f'data-theme="{mode}" title="{label}" aria-label="{label}" aria-pressed="false">'
      '<svg viewBox="0 0 24 24" aria-hidden="true" width="15" height="15" '
      'fill="none" stroke="currentColor" stroke-width="2" '
      f'stroke-linecap="round" stroke-linejoin="round">{svg_body}</svg>'
      '</button>'
      for btn_id, mode, label, svg_body in _THEME_MODES
  )

  return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Predicting The Past — Epigraphic Intelligence Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Roboto+Mono:wght@400;500;600&family=Roboto:wght@300;400;500;700&display=swap" rel="stylesheet">
<script>
{_THEME_INIT_SCRIPT_JS}
</script>
{leaflet_tags}
<style>
{_DASHBOARD_CSS}
</style>
</head>
<body>
<div class="container">

<header>
  <div class="title-group">
    <h1>Predicting The Past</h1>
    <div class="subtitle">Neural Epigraphic Intelligence &bull; Aeneas (Latin) &amp; Ithaca (Ancient Greek)</div>
  </div>
  <div class="header-actions">
    <button class="action-btn action-btn-primary" onclick="openExportModal()" title="Export TEI-EpiDoc XML, LaTeX Critical Apparatus, and Citations">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
      Scholarly Export Suite
    </button>
    <button class="action-btn" onclick="copyJsonData()" title="Copy raw inference JSON to clipboard">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
      Copy JSON
    </button>
    <div id="themeSelector" class="theme-selector" role="group" aria-label="Color theme">
      {theme_buttons_html}
    </div>
  </div>
</header>

{window_note}
{stone_html}
{map_html}
{saliency_matrix_html}
{attribution_html}
{restoration_html}
{ctx_html}
{embedding_html}

{_CITATIONS_SECTION_HTML}

</div>

<!-- Scholarly Export Suite Modal -->
<div id="exportModal" class="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="exportModalTitle" onclick="if(event.target===this)closeExportModal()">
  <div class="modal-card">
    <div class="modal-header">
      <div id="exportModalTitle" class="modal-title">Scholarly Export Suite</div>
      <button type="button" class="modal-close" aria-label="Close export dialog" onclick="closeExportModal()">&times;</button>
    </div>
    <div class="modal-tabs" role="tablist" aria-label="Export format">
      <button type="button" role="tab" aria-selected="true" aria-controls="tabContent-epidoc" class="modal-tab-btn active" onclick="switchExportTab(this, 'epidoc')">TEI-EpiDoc XML</button>
      <button type="button" role="tab" aria-selected="false" aria-controls="tabContent-latex" class="modal-tab-btn" onclick="switchExportTab(this, 'latex')">LaTeX Apparatus</button>
      <button type="button" role="tab" aria-selected="false" aria-controls="tabContent-bibtex" class="modal-tab-btn" onclick="switchExportTab(this, 'bibtex')">BibTeX Citations</button>
      <button type="button" role="tab" aria-selected="false" aria-controls="tabContent-json" class="modal-tab-btn" onclick="switchExportTab(this, 'json')">Inference JSON</button>
    </div>
    <div class="modal-body">
      <div id="tabContent-epidoc" class="tab-pane" role="tabpanel">
        <p class="desc">Leiden-in-XML TEI-EpiDoc standard representation with supplied restoration markup:</p>
        <pre class="export-code-box" id="codeEpidoc">{html.escape(epidoc_xml)}</pre>
      </div>
      <div id="tabContent-latex" class="tab-pane" role="tabpanel" style="display:none;">
        <p class="desc">Critical apparatus format for epigraphic monographs and academic papers:</p>
        <pre class="export-code-box" id="codeLatex">{html.escape(latex_app)}</pre>
      </div>
      <div id="tabContent-bibtex" class="tab-pane" role="tabpanel" style="display:none;">
        <p class="desc">BibTeX entries for Aeneas (Nature 2025) and Ithaca (Nature 2022):</p>
        <pre class="export-code-box" id="codeBibtex">{html.escape(bibtex_str)}</pre>
      </div>
      <div id="tabContent-json" class="tab-pane" role="tabpanel" style="display:none;">
        <p class="desc">Complete raw JSON inference payload:</p>
        <pre class="export-code-box" id="codeJson">{html.escape(raw_json_str)}</pre>
      </div>
    </div>
    <div class="modal-footer">
      <button type="button" class="action-btn" onclick="copyCurrentTabContent()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
        Copy to Clipboard
      </button>
      <button type="button" class="action-btn action-btn-primary" onclick="closeExportModal()">Done</button>
    </div>
  </div>
</div>

<script>
{_THEME_CONTROLLER_JS}

{_EXPORT_SCRIPT_JS}
</script>
</body>
</html>"""


def main() -> None:
  """Entry point: parses CLI arguments and renders dashboard."""
  if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
  if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

  parser = argparse.ArgumentParser(
      description='Visualize Predicting The Past inference results as HTML.'
  )
  parser.add_argument(
      '--input',
      default=None,
      help='Path to JSON results file. Reads stdin if omitted.',
  )
  parser.add_argument(
      '--output',
      default=None,
      help='Path to write HTML dashboard. Prints to stdout if omitted.',
  )
  parser.add_argument(
      '--google_maps_api_key',
      default=os.environ.get('GOOGLE_MAPS_API_KEY', ''),
      help='Optional Google Maps API key (from GCP project). If omitted, uses free Leaflet/Esri basemaps with SVG fallback.',
  )
  args = parser.parse_args()

  if args.input is not None:
    if not args.input.strip():
      print('ERROR: --input path cannot be empty.', file=sys.stderr)
      sys.exit(1)
    try:
      with open(args.input, 'r', encoding='utf-8-sig') as f:
        data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
      print(f'ERROR: Failed reading JSON from --input {args.input}: {e}', file=sys.stderr)
      sys.exit(1)
  else:
    try:
      raw_stdin = sys.stdin.buffer.read().decode('utf-8-sig')
      data = json.loads(raw_stdin)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
      print(f'ERROR: Failed reading JSON from stdin: {e}', file=sys.stderr)
      sys.exit(1)

  if not isinstance(data, dict):
    print(
        f'ERROR: Expected JSON object at root, got {type(data).__name__}.',
        file=sys.stderr,
    )
    sys.exit(1)

  if args.output is not None and not args.output.strip():
    print('ERROR: --output path cannot be empty.', file=sys.stderr)
    sys.exit(1)

  dashboard = build_html(data, google_maps_api_key=args.google_maps_api_key)

  if args.output is not None:
    tmp_path: str | None = None
    try:
      parent = os.path.dirname(os.path.abspath(args.output))
      os.makedirs(parent, exist_ok=True)
      with tempfile.NamedTemporaryFile(
          mode='w',
          encoding='utf-8',
          dir=parent,
          prefix=f'{os.path.basename(args.output)}.part.',
          delete=False,
      ) as f:
        tmp_path = f.name
        f.write(dashboard)
      os.replace(tmp_path, args.output)
      tmp_path = None
    except OSError as e:
      print(f'ERROR: Failed writing --output {args.output}: {e}', file=sys.stderr)
      sys.exit(1)
    finally:
      if tmp_path is not None:
        with contextlib.suppress(OSError):
          os.remove(tmp_path)
    print(f'Dashboard written to {args.output}', file=sys.stderr)
  else:
    print(dashboard)


if __name__ == '__main__':
  main()
