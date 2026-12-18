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
import contextlib
import functools
import hashlib
import http.client
import itertools
import json
import math
import os
import pickle
import random
import sys
import tempfile
from typing import Any, NamedTuple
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

_LANGUAGE_FILES: dict[str, dict[str, str]] = {
    'latin': _LATIN_FILES,
    'greek': _GREEK_FILES,
}

# Region-name lookup files mapping numeric location IDs to human-readable names.
_REGION_FILES: dict[str, str] = {
    'latin': 'led-region-sub.txt',
    'greek': 'iphi-region-sub.txt',
}

_MOCK_TARGET_YEARS: dict[str, int] = {
    'latin': 220,
    'greek': -330,
}

_EMBEDDING_DIM: int = 384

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
# overlapping windows. If the final window is shorter than _MIN_LEN, it expands
# backwards to cover the tail.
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
  filename = _REGION_FILES[language]
  path = os.path.join(_REFERENCES_DIR, filename)
  try:
    with open(path, 'r', encoding='utf-8') as f:
      return [line.strip() for line in f if line.strip()]
  except (FileNotFoundError, IsADirectoryError):
    print(f'WARNING: Region file not found: {path}', file=sys.stderr)
    return []


def _to_dict(obj: Any) -> dict[str, Any] | None:
  """Normalizes upstream predictingthepast Pydantic/dict results to a plain dict."""
  if not obj:
    return None
  if hasattr(obj, 'dict'):
    return obj.dict()
  if hasattr(obj, 'json'):
    return json.loads(obj.json())
  return dict(obj)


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
  attr_dict = _to_dict(attr)
  if not attr_dict:
    return None

  if 'year_scores' in attr_dict:
    scores = attr_dict['year_scores']
    years = [_year_bin_to_year(i) for i in range(len(scores))]
    attr_dict['year_distribution'] = {str(y): s for y, s in zip(years, scores)}
    if scores:
      top_idx = max(range(len(scores)), key=scores.__getitem__)
      attr_dict['top_year'] = years[top_idx]
      total = sum(scores)
      if total > 0:
        attr_dict['weighted_average_year'] = round(
            sum(y * s for y, s in zip(years, scores)) / total
        )

  if region_names and 'locations' in attr_dict:
    for loc in attr_dict['locations'] or ():
      loc_id = loc.get('location_id')
      if (
          isinstance(loc_id, int)
          and not isinstance(loc_id, bool)
          and 0 <= loc_id < len(region_names)
      ):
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
  ctx_dict = _to_dict(ctx)
  if not ctx_dict:
    return None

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
  windows: list[str] = []
  for start in range(0, len(text), step):
    window = text[start : start + max_len]
    if len(window) < _MIN_LEN:
      tail = text[max(0, len(text) - max_len) :]
      if windows and tail != windows[-1]:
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
  valid = [a for a in attr_list if a is not None]
  if not valid:
    return None
  if len(valid) == 1:
    return valid[0]

  n = len(valid)
  averaged = dict(valid[0])

  if 'year_scores' in averaged:
    scores = list(averaged['year_scores'])
    for attr in valid[1:]:
      for i, score in enumerate(attr.get('year_scores', ())[: len(scores)]):
        scores[i] += score
    averaged['year_scores'] = [s / n for s in scores]

  if 'locations' in averaged:
    loc_map: dict[int, dict[str, Any]] = {}
    for attr in valid:
      for loc in attr.get('locations', ()):
        lid = loc.get('location_id')
        entry = loc_map.setdefault(
            lid,
            {
                'location_id': lid,
                'location_name': loc.get('location_name'),
                'score': 0.0,
            },
        )
        entry['score'] += loc.get('score', 0.0) / n
    averaged['locations'] = sorted(
        loc_map.values(), key=lambda x: x['score'], reverse=True
    )

  return averaged


def _download_model_file(url: str, dest_path: str) -> None:
  """Downloads a model file atomically from a URL to a local path."""
  print(f'[*] Downloading {url} to {dest_path}...', file=sys.stderr)

  parent = os.path.dirname(os.path.abspath(dest_path))
  tmp_path: str | None = None
  try:
    os.makedirs(parent, exist_ok=True)
    with (
        urllib.request.urlopen(url, timeout=60) as resp,
        tempfile.NamedTemporaryFile(
            mode='wb',
            dir=parent,
            prefix=f'{os.path.basename(dest_path)}.part.',
            delete=False,
        ) as f,
    ):
      tmp_path = f.name
      bytes_written = 0
      while chunk := resp.read(65536):
        f.write(chunk)
        bytes_written += len(chunk)
      headers = getattr(resp, 'headers', None)
      content_length = (
          headers.get('Content-Length') if headers is not None else None
      )
      if content_length is not None:
        raw_len = str(content_length).strip()
        if raw_len.isdigit() and bytes_written != int(raw_len):
          raise http.client.IncompleteRead(
              b'', expected=int(raw_len) - bytes_written
          )
    os.replace(tmp_path, dest_path)
    tmp_path = None
    print(f'[*] Successfully downloaded to {dest_path}', file=sys.stderr)
  except (
      urllib.error.URLError,
      http.client.HTTPException,
      TimeoutError,
      OSError,
  ) as e:
    print(
        f'ERROR: Failed downloading model file {url}: {e}', file=sys.stderr
    )
    sys.exit(1)
  finally:
    if tmp_path is not None:
      with contextlib.suppress(OSError):
        os.remove(tmp_path)


def _load_resources(
    args: argparse.Namespace,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
  """Loads the model checkpoint, and dataset/retrieval embeddings if needed."""
  from predictingthepast.eval import inference

  files = _LANGUAGE_FILES[args.language]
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


class _MockParallelRecord(NamedTuple):
  record_id: str
  tmid: str
  geoid: str
  text: str
  fallback_location_id: int
  location_name: str
  date_min: int
  date_max: int
  partner_link: str


_MOCK_RESTORATION_CANDIDATES: dict[str, tuple[str, ...]] = {
    'latin': (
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
    ),
    'greek': (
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
    ),
}

_MOCK_CONTEXTUALIZATION_SAMPLES: dict[str, tuple[_MockParallelRecord, ...]] = {
    'latin': (
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
    ),
    'greek': (
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
        _MockParallelRecord(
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
    ),
}


def _seeded_rng(text: str) -> random.Random:
  """Returns a deterministic RNG seeded from the text's MD5 prefix."""
  seed = int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16)
  return random.Random(seed)


def _generate_mock_attribution(
    text: str, language: str, region_names: list[str]
) -> dict[str, Any]:
  """Generates high-fidelity synthetic attribution data."""
  rng = _seeded_rng(text)

  num_regions = len(region_names) if region_names else 50
  top_loc_indices = (
      rng.sample(range(num_regions), 10)
      if num_regions >= 10
      else list(range(num_regions))
  )

  raw_weights = [math.exp(-0.4 * i) for i in range(len(top_loc_indices))]
  total_w = sum(raw_weights) + 0.05
  locations = [
      {
          'location_id': idx,
          'location_name': (
              region_names[idx] if idx < len(region_names) else f'Region {idx}'
          ),
          'score': round(w / total_w, 4),
      }
      for idx, w in zip(top_loc_indices, raw_weights)
  ]

  target_year = _MOCK_TARGET_YEARS[language]
  target_bin = max(
      0, min(_NUM_DATE_BINS - 1, (target_year - _DATE_MIN) // _DATE_INTERVAL)
  )
  sigma = 6.0  # 60-year std deviation

  raw_year_scores = [
      math.exp(-0.5 * ((b - target_bin) / sigma) ** 2)
      + 0.0001
      + 0.0002 * rng.random()
      for b in range(_NUM_DATE_BINS)
  ]
  total_ys = sum(raw_year_scores)
  year_scores = [round(s / total_ys, 6) for s in raw_year_scores]

  date_saliency = [round(0.05 + 0.85 * (rng.random() ** 3), 3) for _ in text]
  loc_saliency = [round(0.05 + 0.85 * (rng.random() ** 3), 3) for _ in text]

  return {
      'input_text': text,
      'locations': locations,
      'year_scores': year_scores,
      'date_saliency': date_saliency,
      'location_saliency': loc_saliency,
  }


def _generate_mock_restoration(
    text: str, language: str, beam_width: int = 100
) -> dict[str, Any]:
  """Generates high-fidelity synthetic restoration hypotheses."""
  rng = _seeded_rng(text)

  missing_indices = [i for i, c in enumerate(text) if c in ('?', '#')]
  if not missing_indices:
    return {}

  candidates_pool = _MOCK_RESTORATION_CANDIDATES[language]

  predictions = []
  raw_scores = [math.exp(-0.25 * i) for i in range(min(10, beam_width))]
  total_s = sum(raw_scores) + 0.01

  for idx, raw_sc in enumerate(raw_scores):
    score = round(raw_sc / total_s, 6)
    cand_text = candidates_pool[idx % len(candidates_pool)]

    text_chars = list(text)
    for cand_char_idx, pos in enumerate(missing_indices):
      text_chars[pos] = cand_text[cand_char_idx % len(cand_text)]

    predictions.append({
        'text': ''.join(text_chars),
        'restored': list(missing_indices),
        'score': score,
    })

  top_pred = predictions[0] if predictions else {'text': text, 'restored': []}
  top_text = top_pred['text']
  step_chars = list(text)
  prediction_saliency = []
  for r_idx in top_pred.get('restored', []):
    step_chars[r_idx] = top_text[r_idx]
    sal_array = [round(0.02 + 0.90 * (rng.random() ** 4), 3) for _ in text]
    prediction_saliency.append({
        'text': ''.join(step_chars),
        'restored_idx': r_idx,
        'saliency': sal_array,
    })

  return {
      'input_text': text,
      'top_prediction': top_text,
      'missing': missing_indices,
      'predictions': predictions,
      'prediction_saliency': prediction_saliency,
  }


def _is_mock_test_or_valid(record_id: str) -> bool:
  """Returns True when a mock record ID hashes into the held-out split (3 or 4)."""
  return int(hashlib.md5(record_id.encode()).hexdigest(), 16) % 10 in (3, 4)


def _generate_mock_contextualization(
    text: str,
    language: str,
    region_names: list[str],
    top_k: int = 10,
    exclude_test_valid: bool = False,
) -> dict[str, Any]:
  """Generates high-fidelity synthetic contextualization parallel records."""
  rng = _seeded_rng(text)

  pool = _MOCK_CONTEXTUALIZATION_SAMPLES[language]
  name_to_id = {n.lower(): idx for idx, n in enumerate(region_names)}
  if exclude_test_valid:
    eligible = [item for item in pool if not _is_mock_test_or_valid(item.record_id)]
  else:
    eligible = list(pool)

  result: dict[str, list[Any]] = {
      'ids': [],
      'ids_alt': [],
      'text': [],
      'location_ids': [],
      'location_names': [],
      'date_min': [],
      'date_max': [],
      'partner_link': [],
      'score': [],
  }

  base_score = 0.985
  for i, item in enumerate(eligible[:top_k]):
    location_id = name_to_id.get(
        item.location_name.lower(), item.fallback_location_id
    )
    location_name = (
        region_names[location_id]
        if 0 <= location_id < len(region_names)
        else item.location_name
    )

    score = round(base_score - (i * 0.035) - (0.01 * rng.random()), 3)
    result['ids'].append(item.record_id)
    result['ids_alt'].append({'TMid': item.tmid, 'geoID': item.geoid})
    result['text'].append(item.text)
    result['location_ids'].append(location_id)
    result['location_names'].append(location_name)
    result['date_min'].append(item.date_min)
    result['date_max'].append(item.date_max)
    result['partner_link'].append(item.partner_link)
    result['score'].append(score)

  return result


def _generate_mock_embedding(text: str) -> list[float]:
  """Generates a 384-dimensional normalized synthetic vector."""
  rng = _seeded_rng(text)
  vec = [rng.gauss(0.0, 1.0) for _ in range(_EMBEDDING_DIM)]
  norm = math.hypot(*vec) or 1.0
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

  final_attr = (
      _enrich_attribution(average_attributions(all_attr), region_names)
      if args.attribute
      else None
  )
  final_restore = all_restore if any(all_restore) else None
  final_ctx = all_ctx if args.contextualize else None
  embedding = (
      _generate_mock_embedding(windows[0] if windows else '')
      if args.embedding
      else None
  )

  return final_attr, final_restore, final_ctx, embedding


# ==============================================================================
# Live JAX Processing
# ==============================================================================


def _run_window_attribution(
    inference: Any,
    window: str,
    window_num: int,
    *,
    forward: Any,
    params: Any,
    alphabet: Any,
    vocab_char_size: int,
) -> dict[str, Any] | None:
  """Runs attribution on a single window, returning None on failure."""
  try:
    attr = inference.attribute(
        window,
        forward=forward,
        params=params,
        alphabet=alphabet,
        vocab_char_size=vocab_char_size,
    )
    attr_dict = _to_dict(attr)
    if attr_dict:
      attr_dict['input_text'] = window
    return attr_dict
  except Exception as e:
    print(f'Attribution failed for window {window_num}: {e}', file=sys.stderr)
    return None


def _run_window_restoration(
    inference: Any,
    window: str,
    window_num: int,
    *,
    args: argparse.Namespace,
    forward: Any,
    params: Any,
    alphabet: Any,
    vocab_char_size: int,
) -> dict[str, Any] | None:
  """Runs restoration on a single window, returning None on failure."""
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
    restore_dict = _to_dict(restore)
    if restore_dict:
      restore_dict['input_text'] = window
    return restore_dict
  except Exception as e:
    print(f'Restoration failed for window {window_num}: {e}', file=sys.stderr)
    return None


def _run_window_contextualization(
    inference: Any,
    window: str,
    window_num: int,
    *,
    args: argparse.Namespace,
    include_test: bool,
    dataset: Any,
    retrieval: Any,
    forward: Any,
    params: Any,
    alphabet: Any,
    region_map: Any,
) -> dict[str, Any] | None:
  """Runs contextualization on a single window, returning None on failure."""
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
    return _to_dict(ctx)
  except Exception as e:
    print(
        f'Contextualization failed for window {window_num}: {e}',
        file=sys.stderr,
    )
    return None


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

  for i, window in enumerate(windows, 1):
    print(f'Processing window {i}/{len(windows)}...', file=sys.stderr)

    if args.attribute:
      all_attr.append(
          _run_window_attribution(
              inference,
              window,
              i,
              forward=forward,
              params=params,
              alphabet=alphabet,
              vocab_char_size=vocab_char_size,
          )
      )

    if args.restore and ('?' in window or '#' in window):
      all_restore.append(
          _run_window_restoration(
              inference,
              window,
              i,
              args=args,
              forward=forward,
              params=params,
              alphabet=alphabet,
              vocab_char_size=vocab_char_size,
          )
      )
    else:
      all_restore.append(None)

    if args.contextualize:
      all_ctx.append(
          _run_window_contextualization(
              inference,
              window,
              i,
              args=args,
              include_test=include_test,
              dataset=dataset,
              retrieval=retrieval,
              forward=forward,
              params=params,
              alphabet=alphabet,
              region_map=region_map,
          )
      )

  return all_attr, all_restore, all_ctx


def _process_live(
    windows: list[str], args: argparse.Namespace
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]] | None,
    list[dict[str, Any] | None] | None,
    list[float] | None,
]:
  """Executes inference in live JAX mode across all windows."""
  model_config, region_map, alphabet, params, forward, dataset, retrieval = (
      _load_resources(args)
  )
  all_attr, all_restore, all_ctx = _process_windows(
      windows=windows,
      args=args,
      forward=forward,
      params=params,
      alphabet=alphabet,
      vocab_char_size=model_config['vocab_char_size'],
      dataset=dataset,
      retrieval=retrieval,
      region_map=region_map,
  )

  region_names = (
      _load_region_names(args.language)
      if args.attribute or args.contextualize
      else []
  )
  final_attr = (
      _enrich_attribution(average_attributions(all_attr), region_names)
      if args.attribute
      else None
  )
  final_restore = all_restore if any(all_restore) else None
  final_ctx = (
      [_enrich_contextualization(c, region_names) for c in all_ctx]
      if args.contextualize
      else None
  )
  embedding = (
      generate_embedding(
          text=windows[0],
          forward=forward,
          params=params,
          alphabet=alphabet,
      )
      if args.embedding
      else None
  )
  return final_attr, final_restore, final_ctx, embedding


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


def _format_year(year: int) -> str:
  """Formats an integer year as '<N> BCE' or '<N> CE' (no year 0)."""
  return f'{abs(year)} BCE' if year < 0 else f'{year or 1} CE'


def _print_summary(output: dict[str, Any], args: argparse.Namespace) -> None:
  """Prints a human-readable inference summary to stderr."""
  final_attr = output['attribution']
  final_restore = output['restoration']
  final_ctx = output['contextualize']
  embedding = output['embedding']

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
      print(f'\nMost Probable Year: {_format_year(top_year)}', file=sys.stderr)
    if avg_year is not None:
      print(
          f'Weighted Average Year: {_format_year(avg_year)}', file=sys.stderr
      )
  elif args.attribute:
    print('\nAttribution: failed or empty', file=sys.stderr)

  if final_restore:
    print('\nTop Restorations:', file=sys.stderr)
    all_preds = (
        pred
        for win in final_restore
        if win
        for pred in win.get('predictions', ())
    )
    for count, pred in enumerate(itertools.islice(all_preds, 10), 1):
      restored_indices = pred.get('restored', ())
      text = pred.get('text', '')
      restored_text = ''.join(
          text[i] for i in restored_indices if i < len(text)
      )
      score = pred.get('score', 0)
      print(f'  {count:2d}. {restored_text} ({score:.6f})', file=sys.stderr)
  elif args.restore:
    print('\nRestoration: no ? or # markers found', file=sys.stderr)

  if final_ctx and any(c is not None for c in final_ctx):
    ctx_count = sum(len(c.get('ids', [])) for c in final_ctx if c is not None)
    print(
        f'\nContextualization: {ctx_count} parallels written to output_json',
        file=sys.stderr,
    )
  elif args.contextualize:
    print('\nContextualization: failed or empty', file=sys.stderr)

  if embedding is not None:
    print(f'\nEmbedding ({len(embedding)} dimensions):', file=sys.stderr)
    preview = (
        repr(embedding[:5])[:-1] + f', ... ({len(embedding)} floats total)]'
    )
    print(preview, file=sys.stderr)

  print('\n=========================\n', file=sys.stderr)


def _write_output_json(
    output: dict[str, Any], output_json_path: str | None
) -> None:
  """Writes the inference output dict atomically to a file or stdout."""
  if output_json_path is not None:
    tmp_path: str | None = None
    try:
      parent = os.path.dirname(os.path.abspath(output_json_path))
      os.makedirs(parent, exist_ok=True)
      with tempfile.NamedTemporaryFile(
          mode='w',
          encoding='utf-8',
          dir=parent,
          prefix=f'{os.path.basename(output_json_path)}.part.',
          delete=False,
      ) as f:
        tmp_path = f.name
        json.dump(output, f, indent=2)
      os.replace(tmp_path, output_json_path)
      tmp_path = None
    except OSError as e:
      print(
          f'ERROR: Failed writing --output_json {output_json_path}: {e}',
          file=sys.stderr,
      )
      sys.exit(1)
    finally:
      if tmp_path is not None:
        with contextlib.suppress(OSError):
          os.remove(tmp_path)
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
    if not math.isfinite(val) or val <= 0:
      print(
          f'ERROR: {flag} must be a finite number > 0, got {val}.',
          file=sys.stderr,
      )
      sys.exit(1)

  if not args.models_dir.strip():
    print('ERROR: --models_dir path cannot be empty.', file=sys.stderr)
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
    if not args.input_file.strip():
      print('ERROR: --input_file path cannot be empty.', file=sys.stderr)
      sys.exit(1)
    try:
      with open(args.input_file, 'r', encoding='utf-8-sig') as f:
        text = f.read()
    except (OSError, UnicodeDecodeError) as e:
      print(
          f'ERROR: Failed reading --input_file {args.input_file}: {e}',
          file=sys.stderr,
      )
      sys.exit(1)
    if not text.strip():
      print('ERROR: --input_file cannot be empty.', file=sys.stderr)
      sys.exit(1)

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
    final_attr, final_restore, final_ctx, embedding = _process_live(
        windows, args
    )

  output = {
      'attribution': final_attr,
      'restoration': final_restore,
      'contextualize': final_ctx,
      'embedding': embedding,
      'num_windows': len(windows),
  }

  _print_summary(output, args)
  _write_output_json(output, args.output_json)


if __name__ == '__main__':
  main()
