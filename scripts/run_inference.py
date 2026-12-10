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

"""Run Predicting The Past inference on preprocessed ancient text.

Supports two models: Aeneas (Latin) and Ithaca (Ancient Greek).
Performs up to four tasks per input: geographical and chronological
attribution, text restoration (if gaps marked with ? or # are present),
contextualization via parallel inscription retrieval, and dense text
embedding generation. Supports both neural JAX inference and an offline
high-fidelity mock engine.

For texts exceeding 750 characters, the input is split into overlapping
windows and attribution scores are averaged across all windows.
"""

# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "jax",
#   "predictingthepast",
# ]
# ///

import argparse
import functools
import hashlib
import http.client
import json
import math
import os
import pickle
import random
import sys
from typing import Any
import urllib.error
import urllib.request

# Per-language model checkpoint, dataset, and retrieval-embedding filenames.
_LATIN_FILES: dict[str, str] = {
    'checkpoint': 'aeneas_117149994_2.pkl',
    'dataset': 'led.json',
    'retrieval': 'led_emb_xid117149994.pkl',
}

_GREEK_FILES: dict[str, str] = {
    'checkpoint': 'ithaca_153143996_2.pkl',
    'dataset': 'iphi.json',
    'retrieval': 'iphi_emb_xid153143996.pkl',
}

# Region-name lookup files mapping numeric location IDs to human-readable names.
_LATIN_REGION_FILE: str = 'led-region-sub.txt'
_GREEK_REGION_FILE: str = 'iphi-region-sub.txt'

# Path to the skill's references/ directory, resolved relative to this script.
_REFERENCES_DIR: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'references'
)

# Date-bin boundaries: years are discretised into 10-year bins from 800 BCE
# to 800 CE, giving 160 bins total.
_DATE_MIN: int = -800
_DATE_MAX: int = 800
_DATE_INTERVAL: int = 10
_NUM_DATE_BINS: int = (_DATE_MAX - _DATE_MIN) // _DATE_INTERVAL  # 160

_MODELS_DIR: str = os.path.join(
    os.path.expanduser('~'), '.predictingthepast', 'models'
)

GCS_BASE: str = 'https://storage.googleapis.com/ithaca-resources/models'

# Windowing constraints: texts longer than _MAX_LEN characters are split into
# overlapping windows. The final window is discarded if shorter than _MIN_LEN.
_MAX_LEN: int = 750
_MIN_LEN: int = 25


@functools.cache
def _load_region_names(language: str) -> list[str]:
  """Loads region names from a line-delimited text file.

  Args:
    language: 'latin' or 'greek', selects the correct region file.

  Returns:
    Ordered list of region name strings, indexed by location_id.
  """
  filename = _LATIN_REGION_FILE if language == 'latin' else _GREEK_REGION_FILE
  path = os.path.join(_REFERENCES_DIR, filename)
  if not os.path.isfile(path):
    print(f'WARNING: Region file not found: {path}', file=sys.stderr)
    return []
  with open(path, 'r', encoding='utf-8') as f:
    return [line.strip() for line in f if line.strip()]


def _year_bin_to_year(bin_idx: int) -> int:
  """Converts a year-bin index to the midpoint calendar year of that bin."""
  return _DATE_MIN + bin_idx * _DATE_INTERVAL + _DATE_INTERVAL // 2


def _load_checkpoint(
    path: str, language: str
) -> tuple[dict[str, Any], Any, Any, Any, Any]:
  """Loads a model checkpoint from a pickle file.

  Args:
    path: Absolute path to the .pkl checkpoint.
    language: 'latin' or 'greek', determines which alphabet to instantiate.

  Returns:
    A tuple of (model_config, region_map, alphabet, params, forward_fn).
  """
  import jax
  from predictingthepast.models import model as model_lib
  from predictingthepast.util import alphabet as util_alphabet

  with open(path, 'rb') as f:
    checkpoint = pickle.load(f)

  params = jax.device_put(checkpoint['params'])
  model = model_lib.Model(**checkpoint['model_config'])
  forward = model.apply
  region_map = checkpoint['region_map']

  if language == 'latin':
    alphabet = util_alphabet.LatinAlphabet()
  elif language == 'greek':
    alphabet = util_alphabet.GreekAlphabet()
  else:
    raise ValueError(f'Unknown language: {language}')

  return checkpoint['model_config'], region_map, alphabet, params, forward


def _enrich_attribution(
    attr: Any | None,
    region_names: list[str],
) -> dict[str, Any] | None:
  """Enriches attribution result with years and region names.

  Calculates the continuous calendar year from date bins, maps region IDs to
  human-readable strings, and adds helper fields for summaries.

  Args:
    attr: The raw attribution result.
    region_names: List of region names indexed by location_id.

  Returns:
    Enriched attribution dictionary, or None if input is None.
  """
  if not attr:
    return None

  if hasattr(attr, 'dict'):
    attr_dict = attr.dict()
  elif hasattr(attr, 'json'):
    attr_dict = json.loads(attr.json())
  else:
    attr_dict = dict(attr)

  if 'year_scores' in attr_dict:
    scores = attr_dict['year_scores']
    years = [_year_bin_to_year(i) for i in range(len(scores))]
    attr_dict['year_distribution'] = {str(y): s for y, s in zip(years, scores)}
    if scores:
      top_idx = max(range(len(scores)), key=lambda i: scores[i])
      attr_dict['top_year'] = years[top_idx]
      total = sum(scores)
      if total > 0:
        attr_dict['weighted_average_year'] = round(
            sum(y * s for y, s in zip(years, scores)) / total
        )

  if region_names and 'locations' in attr_dict:
    for loc in attr_dict['locations']:
      loc_id = loc.get('location_id', -1)
      if 0 <= loc_id < len(region_names):
        loc['location_name'] = region_names[loc_id]

  return attr_dict


def _enrich_contextualization(
    ctx: Any | None,
    region_names: list[str],
) -> dict[str, Any] | None:
  """Enriches contextualization result with region names.

  Maps parallel arrays of location IDs to human-readable region names.

  Args:
    ctx: The raw contextualization result.
    region_names: List of region names indexed by location_id.

  Returns:
    Enriched contextualization dictionary, or None if input is None.
  """
  if not ctx:
    return None

  if hasattr(ctx, 'dict'):
    ctx_dict = ctx.dict()
  elif hasattr(ctx, 'json'):
    ctx_dict = json.loads(ctx.json())
  else:
    ctx_dict = dict(ctx)

  if region_names and 'location_ids' in ctx_dict:
    ctx_dict['location_names'] = [
        region_names[lid]
        if lid is not None and 0 <= lid < len(region_names)
        else None
        for lid in ctx_dict['location_ids']
    ]
  return ctx_dict


def split_into_windows(
    text: str,
    max_len: int = _MAX_LEN,
    overlap: float = 0.33,
) -> list[str]:
  """Splits text into overlapping windows.

  If text exceeds max_len, it is divided into chunks. An overlap ensures
  context is preserved across boundaries. If the final window is too small,
  it expands backwards to maintain length.

  Args:
    text: Input text string.
    max_len: Maximum length of each window.
    overlap: Overlap fraction between windows.

  Returns:
    List of text windows.
  """
  if max_len < _MIN_LEN:
    raise ValueError(f'max_len must be >= {_MIN_LEN}, got {max_len}')
  if not (0.0 <= overlap < 1.0):
    raise ValueError(f'overlap must be in [0.0, 1.0), got {overlap}')

  if len(text) <= max_len:
    return [text]

  step = max(1, int(max_len * (1 - overlap)))
  windows = []
  for start in range(0, len(text), step):
    window = text[start : start + max_len]
    if len(window) < _MIN_LEN:
      if windows:
        new_start = max(0, len(text) - max_len)
        tail = text[new_start:]
        if tail != windows[-1]:
          windows.append(tail)
      break
    windows.append(window)
    if start + max_len >= len(text):
      break
  return windows


def average_attributions(
    attr_list: list[dict[str, Any] | None],
) -> dict[str, Any] | None:
  """Averages attribution scores across windows.

  Takes a list of attribution dictionaries (one per window) and returns a
  single dictionary with numerical scores averaged together.

  Args:
    attr_list: List of attribution dictionaries to average.

  Returns:
    A dictionary with averaged scores, or None if input list is empty.
  """
  if not attr_list or not any(attr_list):
    return None

  valid = [a for a in attr_list if a is not None]
  if len(valid) == 1:
    return valid[0]

  averaged = json.loads(json.dumps(valid[0]))

  if 'year_scores' in averaged:
    n = len(valid)
    scores = list(averaged['year_scores'])
    for attr in valid[1:]:
      if 'year_scores' in attr:
        for i, score in enumerate(attr['year_scores']):
          if i < len(scores):
            scores[i] = scores[i] + score
    averaged['year_scores'] = [s / n for s in scores]

  if 'locations' in averaged:
    loc_map: dict[int, dict[str, Any]] = {}
    for attr in valid:
      for loc in attr.get('locations', []):
        lid = loc.get('location_id')
        if lid not in loc_map:
          loc_map[lid] = {
              'location_id': lid,
              'location_name': loc.get('location_name'),
              'score': 0.0,
          }
        loc_map[lid]['score'] += loc.get('score', 0.0) / len(valid)
    sorted_locs = sorted(
        loc_map.values(), key=lambda x: x['score'], reverse=True
    )
    averaged['locations'] = sorted_locs

  return averaged


def _download_model_file(url: str, dest_path: str) -> None:
  """Downloads a model file atomically from a URL to a local path."""
  print(f'[*] Downloading {url} to {dest_path}...', file=sys.stderr)

  parent = os.path.dirname(os.path.abspath(dest_path))
  os.makedirs(parent, exist_ok=True)
  tmp_path = f'{dest_path}.part.{os.getpid()}'
  try:
    with urllib.request.urlopen(url, timeout=60) as resp:
      with open(tmp_path, 'wb') as f:
        while True:
          chunk = resp.read(65536)
          if not chunk:
            break
          f.write(chunk)
    os.replace(tmp_path, dest_path)
    print(f'[*] Successfully downloaded to {dest_path}', file=sys.stderr)
  except (
      urllib.error.URLError,
      http.client.HTTPException,
      TimeoutError,
      OSError,
  ) as e:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)
    print(
        f'ERROR: Failed downloading model file {url}: {e}', file=sys.stderr
    )
    sys.exit(1)
  except BaseException:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)
    raise


def _load_resources(
    args: argparse.Namespace,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
  """Loads the model checkpoint, and dataset/retrieval embeddings if needed."""
  from predictingthepast.eval import inference

  files = _LATIN_FILES if args.language == 'latin' else _GREEK_FILES
  needed_keys = ['checkpoint'] + (
      ['dataset', 'retrieval'] if args.contextualize else []
  )
  for key in needed_keys:
    filename = files[key]
    path = os.path.join(args.models_dir, filename)
    if not os.path.isfile(path):
      url = f'{GCS_BASE}/{filename}'
      _download_model_file(url, path)

  checkpoint_path = os.path.join(args.models_dir, files['checkpoint'])
  print(f'Loading checkpoint from {checkpoint_path}...', file=sys.stderr)
  model_config, region_map, alphabet, params, forward = _load_checkpoint(
      checkpoint_path, args.language
  )

  dataset = None
  retrieval = None
  if args.contextualize:
    dataset_path = os.path.join(args.models_dir, files['dataset'])
    retrieval_path = os.path.join(args.models_dir, files['retrieval'])
    print(f'Loading dataset from {dataset_path}...', file=sys.stderr)
    dataset = inference.load_dataset(dataset_path)
    print(f'Loading retrieval from {retrieval_path}...', file=sys.stderr)
    retrieval = inference.load_retrieval(retrieval_path)

  return model_config, region_map, alphabet, params, forward, dataset, retrieval


# ==============================================================================
# Mock Inference Generator
# ==============================================================================


def _generate_mock_attribution(
    text: str, language: str, region_names: list[str]
) -> dict[str, Any]:
  """Generates high-fidelity synthetic attribution data."""
  seed = int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16)
  rng = random.Random(seed)

  num_regions = len(region_names) if region_names else 50
  # Pick top 10 regions
  top_loc_indices = (
      rng.sample(range(num_regions), min(10, num_regions))
      if num_regions >= 10
      else list(range(num_regions))
  )

  # Exponential decay weights
  raw_weights = [math.exp(-0.4 * i) for i in range(len(top_loc_indices))]
  total_w = sum(raw_weights) + 0.05
  loc_scores = [w / total_w for w in raw_weights]

  locations = []
  for idx, score in zip(top_loc_indices, loc_scores):
    name = region_names[idx] if idx < len(region_names) else f'Region {idx}'
    locations.append({
        'location_id': idx,
        'location_name': name,
        'score': round(score, 4),
    })

  # Chronological 160 bins
  target_year = 220 if language == 'latin' else -330
  target_bin = max(
      0, min(_NUM_DATE_BINS - 1, (target_year - _DATE_MIN) // _DATE_INTERVAL)
  )
  sigma = 6.0  # 60-year std deviation

  year_scores = []
  for b in range(_NUM_DATE_BINS):
    val = math.exp(-0.5 * ((b - target_bin) / sigma) ** 2)
    # Add minor noise
    val += 0.0001 + 0.0002 * rng.random()
    year_scores.append(val)

  total_ys = sum(year_scores)
  year_scores = [round(s / total_ys, 6) for s in year_scores]

  years = [_year_bin_to_year(i) for i in range(_NUM_DATE_BINS)]
  year_dist = {str(y): s for y, s in zip(years, year_scores)}
  top_idx = max(range(_NUM_DATE_BINS), key=lambda i: year_scores[i])
  top_year = years[top_idx]
  weighted_avg_year = round(
      sum(y * s for y, s in zip(years, year_scores)) / sum(year_scores)
  )

  # Saliency maps
  date_saliency = [round(0.05 + 0.85 * (rng.random() ** 3), 3) for _ in text]
  loc_saliency = [round(0.05 + 0.85 * (rng.random() ** 3), 3) for _ in text]

  return {
      'input_text': text,
      'locations': locations,
      'year_scores': year_scores,
      'year_distribution': year_dist,
      'date_saliency': date_saliency,
      'location_saliency': loc_saliency,
      'top_year': top_year,
      'weighted_average_year': weighted_avg_year,
  }


def _generate_mock_restoration(
    text: str, language: str, beam_width: int = 100
) -> dict[str, Any]:
  """Generates high-fidelity synthetic restoration hypotheses."""
  seed = int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16)
  rng = random.Random(seed)

  missing_indices = [i for i, c in enumerate(text) if c in ('?', '#')]
  if not missing_indices:
    return {}

  latin_candidates = [
      'templum martis',
      'basilia donat',
      'antoninus pius',
      'consul romanus',
      'imperator caesar',
      'feliciter vixit',
      'monumentum posuit',
      'deae dianae',
      'senatus populusque',
      'augusto sacrum',
  ]
  greek_candidates = [
      'θεοις πασι',
      'βασιλευς μεγας',
      'ψηφισμα βουλης',
      'ιερον απολλωνος',
      'στεφανηφορος',
      'δημος αθηναιων',
      'στρατηγος αυτοκρατωρ',
      'αρχοντος ενιαυτου',
      'αγαθη τυχη',
      'μνημης χαριν',
  ]
  candidates_pool = (
      latin_candidates if language == 'latin' else greek_candidates
  )

  predictions = []
  raw_scores = [math.exp(-0.25 * i) for i in range(min(10, beam_width))]
  total_s = sum(raw_scores) + 0.01

  for idx, raw_sc in enumerate(raw_scores):
    score = round(raw_sc / total_s, 6)
    cand_text = candidates_pool[idx % len(candidates_pool)]

    text_chars = list(text)
    restored_pos = []
    cand_char_idx = 0
    for pos in missing_indices:
      rep_char = cand_text[cand_char_idx % len(cand_text)]
      text_chars[pos] = rep_char
      restored_pos.append(pos)
      cand_char_idx += 1

    predictions.append({
        'text': ''.join(text_chars),
        'restored': restored_pos,
        'score': score,
    })

  # Saliency for top prediction
  top_pred = predictions[0] if predictions else {'text': text, 'restored': []}
  prediction_saliency = []
  for step_i, r_idx in enumerate(top_pred.get('restored', [])):
    step_chars = list(text)
    for p in top_pred.get('restored', [])[: step_i + 1]:
      step_chars[p] = top_pred['text'][p]
    sal_array = [round(0.02 + 0.90 * (rng.random() ** 4), 3) for _ in text]
    prediction_saliency.append({
        'text': ''.join(step_chars),
        'restored_idx': r_idx,
        'saliency': sal_array,
    })

  return {
      'input_text': text,
      'top_prediction': top_pred.get('text', text),
      'missing': missing_indices,
      'predictions': predictions,
      'prediction_saliency': prediction_saliency,
  }


def _generate_mock_contextualization(
    text: str,
    language: str,
    region_names: list[str],
    top_k: int = 10,
    exclude_test_valid: bool = False,
) -> dict[str, Any]:
  """Generates high-fidelity synthetic contextualization parallel records."""
  seed = int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16)
  rng = random.Random(seed)

  latin_samples = [
      (
          'HD000012',
          '199228',
          '21473',
          'Primurudem Basilia donat in templum Martis votum solvit libens merito',
          17,
          'Britannia',
          301,
          400,
          'https://edh.ub.uni-heidelberg.de/edh/inschrift/HD000012',
      ),
      (
          'HD055268',
          '212458',
          '14230',
          'Dibus Manibus Basilia coniugi carissimae et sibi vivus fecit',
          17,
          'Britannia',
          151,
          270,
          'https://edh.ub.uni-heidelberg.de/edh/inschrift/HD055268',
      ),
      (
          'EDCS-04500120',
          '348192',
          '3190',
          'In honorem domus divinae templum Martis et Victoriae restituit',
          53,
          'Roma',
          212,
          245,
          'http://www.manfredclauss.de/edcs/EDCS-04500120',
      ),
      (
          'EDR102948',
          '489102',
          '3190',
          'Marti Augusto sacrum Titus Flavius basilicam ampliari curavit',
          53,
          'Roma',
          180,
          230,
          'http://www.edr-edr.it/edr_programmi/res_complex_comune.php?do=book&id_nr=EDR102948',
      ),
      (
          'HD018492',
          '158923',
          '1002',
          'Voto suscepto basiliam et signum Martis ponendum curavit',
          30,
          'Germania inferior',
          170,
          235,
          'https://edh.ub.uni-heidelberg.de/edh/inschrift/HD018492',
      ),
      (
          'HD029481',
          '284719',
          '5421',
          'Deo Marti victori aram posuit pro salute sua et suorum',
          49,
          'Pannonia superior',
          195,
          260,
          'https://edh.ub.uni-heidelberg.de/edh/inschrift/HD029481',
      ),
      (
          'EDCS-11200340',
          '193847',
          '8721',
          'Basilia pia vixit annis triginta mensibus quinque diebus decem',
          3,
          'Africa Proconsularis',
          250,
          320,
          'http://www.manfredclauss.de/edcs/EDCS-11200340',
      ),
      (
          'HD049281',
          '502918',
          '4210',
          'Iovi Optimo Maximo et Marti conservatori votum libens reddidit',
          45,
          'Narbonensis',
          160,
          210,
          'https://edh.ub.uni-heidelberg.de/edh/inschrift/HD049281',
      ),
      (
          'EDR074819',
          '391820',
          '3190',
          'Victoriae Augustae et Marti Pacifero sacrum posuit',
          53,
          'Roma',
          190,
          250,
          'http://www.edr-edr.it/edr_programmi/res_complex_comune.php?do=book&id_nr=EDR074819',
      ),
      (
          'HD031829',
          '410291',
          '7491',
          'Dis Deabusque omnibus aram aramque templi Martis dedicavit',
          13,
          'Baetica',
          140,
          200,
          'https://edh.ub.uni-heidelberg.de/edh/inschrift/HD031829',
      ),
  ]

  greek_samples = [
      (
          'PHI318291',
          '201948',
          '1102',
          'εδοξεν τηι βουληι και τωι δημωι επαινεσαι τον στρατηγον',
          9,
          'Attica',
          -350,
          -300,
          'https://inscriptions.packhum.org/text/318291',
      ),
      (
          'PHI194820',
          '392019',
          '4401',
          'επι αρχοντος εν αθηναις μηνυτος πανημου αγαθηι τυχηι',
          9,
          'Attica',
          -320,
          -270,
          'https://inscriptions.packhum.org/text/194820',
      ),
      (
          'PHI281940',
          '491029',
          '3302',
          'βασιλευς πτολεμαιος θεος ευεργετης τον ναον ανεθηκεν',
          30,
          'Egypt and Nubia',
          -240,
          -200,
          'https://inscriptions.packhum.org/text/281940',
      ),
      (
          'PHI102948',
          '182940',
          '5501',
          'στεφανηφορου πασι θεοις ναον και αλσος καθιερωσαν',
          42,
          'Ionia',
          -210,
          -150,
          'https://inscriptions.packhum.org/text/102948',
      ),
      (
          'PHI492810',
          '581920',
          '6602',
          'ιερον απολλωνος πυθιου ψηφισμα δελφων εδοξεν',
          27,
          'Delphi',
          -380,
          -320,
          'https://inscriptions.packhum.org/text/492810',
      ),
      (
          'PHI391820',
          '291029',
          '2201',
          'θεοις μεγαλοις σαμοθραξι ευχαριστηριον ανεθηκεν',
          79,
          'Thrace',
          -200,
          -100,
          'https://inscriptions.packhum.org/text/391820',
      ),
      (
          'PHI501928',
          '601928',
          '7701',
          'δημος ο εφεσιων ετιμησεν χρυσωι στεφανωι τον πρεσβευτην',
          42,
          'Ionia',
          -180,
          -120,
          'https://inscriptions.packhum.org/text/501928',
      ),
      (
          'PHI410291',
          '381920',
          '8802',
          'μνημης χαριν ανεστησεν τον βωμον ευσεβειας ενεκεν',
          49,
          'Macedonia',
          -150,
          -50,
          'https://inscriptions.packhum.org/text/410291',
      ),
  ]

  pool = latin_samples if language == 'latin' else greek_samples
  name_to_id = {n.lower(): idx for idx, n in enumerate(region_names)}
  eligible = [
      item
      for item in pool
      if not (
          exclude_test_valid
          and int(hashlib.md5(item[0].encode()).hexdigest(), 16) % 10 in (3, 4)
      )
  ]

  ids, ids_alt, texts, loc_ids, loc_names = [], [], [], [], []
  d_mins, d_maxs, partner_links, scores = [], [], [], []

  base_score = 0.985
  for i, item in enumerate(eligible[:top_k]):
    rec_num, tmid, geoid, txt, fallback_lid, lname, dmin, dmax, plink = item
    lid = name_to_id.get(lname.lower(), fallback_lid)
    if 0 <= lid < len(region_names):
      lname = region_names[lid]

    score = round(base_score - (i * 0.035) - (0.01 * rng.random()), 3)
    ids.append(rec_num)
    ids_alt.append({'TMid': tmid, 'geoID': geoid})
    texts.append(txt)
    loc_ids.append(lid)
    loc_names.append(lname)
    d_mins.append(dmin)
    d_maxs.append(dmax)
    partner_links.append(plink)
    scores.append(score)

  return {
      'ids': ids,
      'ids_alt': ids_alt,
      'text': texts,
      'location_ids': loc_ids,
      'location_names': loc_names,
      'date_min': d_mins,
      'date_max': d_maxs,
      'partner_link': partner_links,
      'score': scores,
  }


def _generate_mock_embedding(text: str) -> list[float]:
  """Generates a 384-dimensional normalized synthetic vector."""
  seed = int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16)
  rng = random.Random(seed)
  vec = [rng.gauss(0.0, 1.0) for _ in range(384)]
  norm = math.sqrt(sum(x * x for x in vec)) or 1.0
  return [round(x / norm, 6) for x in vec]


def _process_mock(
    windows: list[str], args: argparse.Namespace
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]] | None,
    list[dict[str, Any]] | None,
    list[float] | None,
]:
  """Executes inference in synthetic mock mode."""
  region_names = _load_region_names(args.language)

  all_attr = []
  all_restore = []
  all_ctx = []

  for w in windows:
    if args.attribute:
      all_attr.append(_generate_mock_attribution(w, args.language, region_names))
    else:
      all_attr.append(None)

    if args.restore and ('?' in w or '#' in w):
      all_restore.append(
          _generate_mock_restoration(
              w, args.language, beam_width=args.restore_beam_width
          )
      )
    else:
      all_restore.append(None)

    if args.contextualize:
      all_ctx.append(
          _generate_mock_contextualization(
              w,
              args.language,
              region_names,
              top_k=args.contextualize_top_k,
              exclude_test_valid=args.contextualize_exclude_test_valid,
          )
      )
    else:
      all_ctx.append(None)

  final_attr = None
  if args.attribute:
    if len(windows) > 1:
      final_attr = _enrich_attribution(
          average_attributions(all_attr), region_names
      )
    else:
      final_attr = all_attr[0] if all_attr else None

  final_restore = all_restore if any(all_restore) else None
  final_ctx = all_ctx if args.contextualize else None

  embedding = None
  if args.embedding:
    embedding = _generate_mock_embedding(windows[0] if windows else '')

  return final_attr, final_restore, final_ctx, embedding


# ==============================================================================
# Live JAX Processing
# ==============================================================================


def _process_windows(
    *,
    windows: list[str],
    args: argparse.Namespace,
    forward: Any,
    params: Any,
    alphabet: Any,
    vocab_char_size: int,
    dataset: Any,
    retrieval: Any,
    region_map: Any,
) -> tuple[
    list[dict[str, Any] | None],
    list[dict[str, Any] | None],
    list[dict[str, Any] | None],
]:
  """Runs attribution, restoration, and contextualization on each window."""
  from predictingthepast.eval import inference

  all_attr = []
  all_restore = []
  all_ctx = []

  include_test = not args.contextualize_exclude_test_valid

  for i, window in enumerate(windows):
    print(f'Processing window {i+1}/{len(windows)}...', file=sys.stderr)

    # 1. Attribution
    if args.attribute:
      try:
        attr = inference.attribute(
            window,
            forward=forward,
            params=params,
            alphabet=alphabet,
            vocab_char_size=vocab_char_size,
        )
        attr_dict = _enrich_attribution(attr, [])
        if attr_dict:
          attr_dict['input_text'] = window
        all_attr.append(attr_dict)
      except Exception as e:
        print(f'Attribution failed for window {i+1}: {e}', file=sys.stderr)
        all_attr.append(None)
    else:
      all_attr.append(None)

    # 2. Restoration
    if args.restore and ('?' in window or '#' in window):
      try:
        restore = inference.restore(
            window,
            forward=forward,
            params=params,
            alphabet=alphabet,
            vocab_char_size=vocab_char_size,
            beam_width=args.restore_beam_width,
            temperature=args.restore_temperature,
            unk_restoration_max_len=args.restore_max_len,
        )
        if hasattr(restore, 'dict'):
          restore_dict = restore.dict()
        elif hasattr(restore, 'json'):
          restore_dict = json.loads(restore.json())
        else:
          restore_dict = restore

        if restore_dict:
          restore_dict['input_text'] = window
        all_restore.append(restore_dict)
      except Exception as e:
        print(f'Restoration failed for window {i+1}: {e}', file=sys.stderr)
        all_restore.append(None)
    else:
      all_restore.append(None)

    # 3. Contextualization
    if args.contextualize:
      try:
        ctx = inference.contextualize(
            text=window,
            dataset=dataset,
            retrieval=retrieval,
            forward=forward,
            params=params,
            alphabet=alphabet,
            region_map=region_map,
            include_test=include_test,
            top_k=args.contextualize_top_k,
        )
        if hasattr(ctx, 'dict'):
          ctx_dict = ctx.dict()
        elif hasattr(ctx, 'json'):
          ctx_dict = json.loads(ctx.json())
        else:
          ctx_dict = ctx
        all_ctx.append(ctx_dict)
      except Exception as e:
        print(
            f'Contextualization failed for window {i+1}: {e}', file=sys.stderr
        )
        all_ctx.append(None)
    else:
      all_ctx.append(None)

  return all_attr, all_restore, all_ctx


def generate_embedding(
    *,
    text: str,
    forward: Any,
    params: Any,
    alphabet: Any,
) -> list[float] | None:
  """Generates a text embedding vector using JAX."""
  from predictingthepast.eval import inference

  try:
    emb = inference._generate_text_emb(
        params, forward, alphabet, text, emb_mode='avg'
    )
    return emb.tolist()
  except Exception as e:
    print(f'Embedding generation failed: {e}', file=sys.stderr)
    return None


# ==============================================================================
# Output Formatting
# ==============================================================================


def _handle_output(
    *,
    output: dict[str, Any],
    args: argparse.Namespace,
    final_attr: dict[str, Any] | None,
    final_restore: list[dict[str, Any] | None] | None,
    final_ctx: list[dict[str, Any] | None] | None,
    embedding: list[float] | None = None,
) -> None:
  """Prints a human-readable inference summary and writes the output JSON."""
  print('\n=== Inference Summary ===', file=sys.stderr)

  if final_attr:
    locations = final_attr.get('locations', [])[:10]
    if locations:
      print('\nTop Locations:', file=sys.stderr)
      for i, loc in enumerate(locations, 1):
        name = loc.get('location_name', 'Unknown')
        score = loc.get('score', 0)
        print(f'  {i:2d}. {name} ({score:.4f})', file=sys.stderr)

    top_year = final_attr.get('top_year')
    avg_year = final_attr.get('weighted_average_year')
    if top_year is not None:
      top_str = f'{abs(top_year)} BCE' if top_year < 0 else f'{top_year} CE'
      print(f'\nMost Probable Year: {top_str}', file=sys.stderr)
    if avg_year is not None:
      avg_str = f'{abs(avg_year)} BCE' if avg_year < 0 else f'{avg_year} CE'
      print(f'Weighted Average Year: {avg_str}', file=sys.stderr)
  elif args.attribute:
    print('\nAttribution: failed or empty', file=sys.stderr)

  if final_restore:
    print('\nTop Restorations:', file=sys.stderr)
    count = 0
    for window_restore in final_restore:
      if not window_restore:
        continue
      for pred in window_restore.get('predictions', []):
        if count >= 10:
          break
        restored_indices = pred.get('restored', [])
        text = pred.get('text', '')
        restored_text = ''.join(
            text[i] for i in restored_indices if i < len(text)
        )
        score = pred.get('score', 0)
        count += 1
        print(f'  {count:2d}. {restored_text} ({score:.6f})', file=sys.stderr)
      if count >= 10:
        break
  elif args.restore:
    print('\nRestoration: no ? or # markers found', file=sys.stderr)

  if final_ctx and any(c for c in final_ctx if c is not None):
    ctx_count = sum(len(c.get('ids', [])) for c in final_ctx if c is not None)
    print(
        f'\nContextualization: {ctx_count} parallels written to output_json',
        file=sys.stderr,
    )
  elif args.contextualize:
    print('\nContextualization: failed or empty', file=sys.stderr)

  if embedding is not None:
    print(f'\nEmbedding ({len(embedding)} dimensions):', file=sys.stderr)
    preview = repr(embedding[:5])[:-1] + f', ... ({len(embedding)} floats total)]'
    print(preview, file=sys.stderr)

  print('\n=========================\n', file=sys.stderr)

  if args.output_json is not None:
    with open(args.output_json, 'w', encoding='utf-8') as f:
      json.dump(output, f, indent=2)
  else:
    print(json.dumps(output, indent=2))


def _parse_args() -> argparse.Namespace:
  """Parses and returns command-line arguments for the inference script."""
  parser = argparse.ArgumentParser(
      description='Run Predicting The Past inference.'
  )
  parser.add_argument(
      '--language',
      required=True,
      choices=['latin', 'greek'],
      help='Language of the input text.',
  )
  input_group = parser.add_mutually_exclusive_group(required=True)
  input_group.add_argument('--input', default=None, help='Input text string.')
  input_group.add_argument(
      '--input_file', default=None, help='Path to input text file.'
  )
  parser.add_argument(
      '--models_dir',
      default=_MODELS_DIR,
      help='Directory containing model files.',
  )
  parser.add_argument(
      '--output_json', default=None, help='Save combined JSON to file.'
  )
  parser.add_argument('--restore_beam_width', type=int, default=100)
  parser.add_argument('--restore_max_len', type=int, default=15)
  parser.add_argument('--restore_temperature', type=float, default=1.0)
  parser.add_argument(
      '--window_overlap',
      type=float,
      default=0.33,
      help='Overlap fraction for long-text windowing.',
  )
  parser.add_argument(
      '--attribute',
      action='store_true',
      default=False,
      help='Run geographical and chronological attribution.',
  )
  parser.add_argument(
      '--contextualize',
      action='store_true',
      default=False,
      help='Run contextualization (parallel inscription retrieval).',
  )
  parser.add_argument(
      '--restore',
      action='store_true',
      default=False,
      help='Run text restoration (requires ? or # in input).',
  )
  parser.add_argument(
      '--contextualize_top_k',
      type=int,
      default=10,
      help='Number of top parallel inscriptions to return (default: 10).',
  )
  parser.add_argument(
      '--contextualize_exclude_test_valid',
      action='store_true',
      default=False,
      help=(
          'Exclude test/validation texts from contextualization '
          '(IDs ending in 3 or 4).'
      ),
  )
  parser.add_argument(
      '--embedding',
      action='store_true',
      default=False,
      help='Generate a text embedding vector.',
  )
  parser.add_argument(
      '--mock',
      action='store_true',
      default=False,
      help='Execute in synthetic mock mode without JAX or remote weights.',
  )
  return parser.parse_args()


def main() -> None:
  """Entry point: parses args, loads models or mock engine, and outputs."""
  if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
  if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

  args = _parse_args()

  if not (args.attribute or args.contextualize or args.restore or args.embedding):
    print(
        'ERROR: At least one of --attribute, --contextualize, --restore, '
        'or --embedding must be provided.',
        file=sys.stderr,
    )
    sys.exit(1)

  if not (0.0 <= args.window_overlap < 1.0):
    print(
        f'ERROR: --window_overlap must be in [0.0, 1.0), got {args.window_overlap}.',
        file=sys.stderr,
    )
    sys.exit(1)

  for flag, val in (
      ('--restore_beam_width', args.restore_beam_width),
      ('--restore_max_len', args.restore_max_len),
      ('--restore_temperature', args.restore_temperature),
      ('--contextualize_top_k', args.contextualize_top_k),
  ):
    if val <= 0:
      print(f'ERROR: {flag} must be > 0, got {val}.', file=sys.stderr)
      sys.exit(1)

  if args.output_json is not None and not args.output_json.strip():
    print('ERROR: --output_json path cannot be empty.', file=sys.stderr)
    sys.exit(1)

  if args.input is not None:
    if not args.input.strip():
      print('ERROR: --input cannot be empty.', file=sys.stderr)
      sys.exit(1)
    text = args.input
  else:
    if not args.input_file or not args.input_file.strip():
      print('ERROR: --input_file path cannot be empty.', file=sys.stderr)
      sys.exit(1)
    with open(args.input_file, 'r', encoding='utf-8-sig') as f:
      text = f.read()

  if args.restore and ('?' not in text and '#' not in text):
    print(
        'WARNING: --restore was requested but no ? or # found in input. '
        'Restoration will be skipped.',
        file=sys.stderr,
    )

  windows = split_into_windows(
      text, max_len=_MAX_LEN, overlap=args.window_overlap
  )
  print(
      f'Text length: {len(text)} chars, split into {len(windows)} window(s)',
      file=sys.stderr,
  )

  if args.mock:
    final_attr, final_restore, final_ctx, embedding = _process_mock(
        windows, args
    )
  else:
    model_config, region_map, alphabet, params, forward, dataset, retrieval = (
        _load_resources(args)
    )
    vocab_char_size = model_config['vocab_char_size']

    all_attr, all_restore, all_ctx = _process_windows(
        windows=windows,
        args=args,
        forward=forward,
        params=params,
        alphabet=alphabet,
        vocab_char_size=vocab_char_size,
        dataset=dataset,
        retrieval=retrieval,
        region_map=region_map,
    )

    if args.attribute:
      if len(windows) > 1:
        final_attr = average_attributions(all_attr)
      else:
        final_attr = all_attr[0] if all_attr else None
      region_names_list = _load_region_names(args.language)
      if final_attr:
        final_attr = _enrich_attribution(final_attr, region_names_list)
    else:
      final_attr = None
      region_names_list = []

    final_restore = all_restore if any(all_restore) else None

    if args.contextualize:
      if not region_names_list:
        region_names_list = _load_region_names(args.language)
      final_ctx = [
          _enrich_contextualization(c, region_names_list) for c in all_ctx
      ]
    else:
      final_ctx = None

    embedding = None
    if args.embedding:
      embedding = generate_embedding(
          text=windows[0] if windows else text,
          forward=forward,
          params=params,
          alphabet=alphabet,
      )

  output = {
      'attribution': final_attr,
      'restoration': final_restore,
      'contextualize': final_ctx,
      'embedding': embedding,
      'num_windows': len(windows),
  }

  _handle_output(
      output=output,
      args=args,
      final_attr=final_attr,
      final_restore=final_restore,
      final_ctx=final_ctx,
      embedding=embedding,
  )


if __name__ == '__main__':
  main()
