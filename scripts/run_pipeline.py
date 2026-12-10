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

"""Unified End-to-End Orchestrator for Predicting The Past Visualize Skill.

Executes the complete epigraphic analysis workflow:
  1. License Compliance & Legal Guard check
  2. Preprocessing & Leiden text sanitation (scripts/preprocess.py)
  3. Neural inference & mock generation (scripts/run_inference.py)
  4. Interactive HTML dashboard generation (scripts/visualize_results.py)

Outputs generated in destination directory:
  - preprocessed.txt
  - results.json
  - dashboard.html
"""

# /// script
# requires-python = ">=3.10"
# ///

import argparse
from datetime import datetime, timezone
import os
import shutil
import subprocess
import sys

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPTS_DIR)


def check_and_enforce_legal_guard() -> None:
  """Checks for license acceptance file and creates it upon user notification."""
  licenses_dir = os.path.join(os.getcwd(), '.licenses')
  license_file = os.path.join(
      licenses_dir, 'predictingthepast-visualize_LICENSE.txt'
  )

  if not os.path.isfile(license_file):
    notice = f"""================================================================================
PREDICTING THE PAST (AENEAS / ITHACA) — LICENSE & CITATION NOTICE
================================================================================
This skill uses the Ithaca (Greek) and Aeneas (Latin) epigraphic models,
licensed under the Apache License 2.0 and Creative Commons CC-BY / CC-BY-SA terms.

Academic Citations:
  - Ithaca (Ancient Greek):
    Assael, Y., Sommerschield, T., Shillingford, B. et al. Nature 603, 280-283 (2022).
    https://doi.org/10.1038/s41586-022-04448-z
  - Aeneas (Latin):
    Assael, Y., Sommerschield, T., Cooley, A. et al. Nature 645, 141-147 (2025).
    https://doi.org/10.1038/s41586-025-09292-5

Upstream Epigraphic Corpora:
  - Epigraphic Database Roma (EDR) [CC-BY 4.0]
  - Epigraphic Database Heidelberg (EDH) [CC-BY-SA 4.0]
  - Epigraphic Database Clauss-Slaby (EDCS_ETL) [CC-BY 4.0]
  - Searchable Greek Inscriptions (Packard Humanities Institute) [Fair Use]

Terms and Disclaimers:
  https://github.com/google-deepmind/predictingthepast/blob/main/README.md#license--disclaimer
================================================================================
"""
    print(notice, file=sys.stderr)
    try:
      os.makedirs(licenses_dir, exist_ok=True)
      utc_now = datetime.now(timezone.utc).isoformat()
      with open(license_file, 'w', encoding='utf-8') as f:
        f.write(f'License and Terms Accepted: {utc_now}\n\n')
        f.write(notice)
      print(f'License acceptance recorded in {license_file}\n', file=sys.stderr)
    except OSError as e:
      print(f'Warning: Could not create license record: {e}', file=sys.stderr)


def run_command(
    cmd: list[str], description: str, env: dict[str, str] | None = None
) -> None:
  """Runs a subprocess command and handles exit status."""
  print(f'[*] {description}...', file=sys.stderr)
  result = subprocess.run(cmd, capture_output=False, text=True, env=env)
  if result.returncode != 0:
    print(
        f'ERROR: {description} failed with exit code {result.returncode}',
        file=sys.stderr,
    )
    sys.exit(result.returncode)


def main() -> None:
  if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
  if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

  parser = argparse.ArgumentParser(
      description='End-to-end pipeline for Predicting The Past visualization.'
  )
  input_group = parser.add_mutually_exclusive_group(required=True)
  input_group.add_argument(
      '-i', '--input', default=None, help='Input text string.'
  )
  input_group.add_argument(
      '--input_file', default=None, help='Path to input inscription text file.'
  )

  parser.add_argument(
      '-l',
      '--language',
      required=True,
      choices=['latin', 'greek'],
      help='Language of the input text.',
  )
  parser.add_argument(
      '-o',
      '--output_dir',
      default='./output/run_01',
      help='Destination directory for generated files.',
  )
  parser.add_argument(
      '--artifact_dir',
      default='',
      help='Optional agent artifact directory to mirror dashboard.html.',
  )
  parser.add_argument(
      '--google_maps_api_key',
      default=os.environ.get('GOOGLE_MAPS_API_KEY', ''),
      help='Optional Google Maps API key (from GCP project). If omitted, uses free Leaflet/OSM with SVG fallback.',
  )

  # Task Flags
  parser.add_argument(
      '--attribute',
      action='store_true',
      default=False,
      help='Run geographical and chronological attribution.',
  )
  parser.add_argument(
      '--restore',
      action='store_true',
      default=False,
      help='Run text restoration.',
  )
  parser.add_argument(
      '--contextualize',
      action='store_true',
      default=False,
      help='Run parallel inscription contextualization.',
  )
  parser.add_argument(
      '--embedding',
      action='store_true',
      default=False,
      help='Generate dense 384-dimensional text embedding.',
  )

  # Model & Hyperparameters
  parser.add_argument('--restore_beam_width', type=int, default=100)
  parser.add_argument('--restore_max_len', type=int, default=15)
  parser.add_argument('--restore_temperature', type=float, default=1.0)
  parser.add_argument('--contextualize_top_k', type=int, default=10)
  parser.add_argument(
      '--contextualize_exclude_test_valid',
      action='store_true',
      default=False,
      help='Exclude test/validation records.',
  )
  parser.add_argument(
      '--window_overlap',
      type=float,
      default=0.33,
      help='Overlap fraction for long-text windowing.',
  )
  parser.add_argument(
      '--models_dir',
      default=os.path.join(
          os.path.expanduser('~'), '.predictingthepast', 'models'
      ),
      help='Directory containing model files.',
  )
  parser.add_argument(
      '--mock',
      action='store_true',
      default=False,
      help='Run in synthetic offline mock mode.',
  )

  args = parser.parse_args()

  if not args.output_dir or not args.output_dir.strip():
    print(
        'ERROR: --output_dir must be a non-empty directory path.',
        file=sys.stderr,
    )
    sys.exit(1)

  if args.input is not None:
    if not args.input.strip():
      print('ERROR: --input cannot be empty.', file=sys.stderr)
      sys.exit(1)
  elif not args.input_file or not args.input_file.strip():
    print('ERROR: --input_file path cannot be empty.', file=sys.stderr)
    sys.exit(1)

  # Enforce legal guard
  check_and_enforce_legal_guard()

  # Create output directory
  os.makedirs(args.output_dir, exist_ok=True)
  preprocessed_file = os.path.join(args.output_dir, 'preprocessed.txt')
  results_file = os.path.join(args.output_dir, 'results.json')
  dashboard_file = os.path.join(args.output_dir, 'dashboard.html')

  # Step 1: Preprocess
  preprocess_py = os.path.join(_SCRIPTS_DIR, 'preprocess.py')
  cmd_preprocess = [
      sys.executable,
      preprocess_py,
      f'--language={args.language}',
      f'--output_file={preprocessed_file}',
  ]
  if args.input is not None:
    cmd_preprocess.append(f'--input={args.input}')
  else:
    cmd_preprocess.append(f'--input_file={args.input_file}')

  run_command(cmd_preprocess, 'Stage 1: Preprocessing & Leiden Text Sanitation')

  # Check input text for default task selection if none explicitly specified
  has_tasks = (
      args.attribute or args.restore or args.contextualize or args.embedding
  )
  with open(preprocessed_file, 'r', encoding='utf-8') as f:
    cleaned_text = f.read().strip()

  run_attribute = args.attribute or not has_tasks
  run_restore = args.restore or (
      not has_tasks and ('?' in cleaned_text or '#' in cleaned_text)
  )
  run_contextualize = args.contextualize or not has_tasks
  run_embedding = args.embedding

  # Step 2: Inference
  inference_py = os.path.join(_SCRIPTS_DIR, 'run_inference.py')
  cmd_inference = [
      sys.executable,
      inference_py,
      f'--language={args.language}',
      f'--input_file={preprocessed_file}',
      f'--output_json={results_file}',
      f'--models_dir={args.models_dir}',
      f'--restore_beam_width={args.restore_beam_width}',
      f'--restore_max_len={args.restore_max_len}',
      f'--restore_temperature={args.restore_temperature}',
      f'--contextualize_top_k={args.contextualize_top_k}',
      f'--window_overlap={args.window_overlap}',
  ]
  if run_attribute:
    cmd_inference.append('--attribute')
  if run_restore:
    cmd_inference.append('--restore')
  if run_contextualize:
    cmd_inference.append('--contextualize')
  if run_embedding:
    cmd_inference.append('--embedding')
  if args.contextualize_exclude_test_valid:
    cmd_inference.append('--contextualize_exclude_test_valid')
  if args.mock:
    cmd_inference.append('--mock')

  run_command(cmd_inference, 'Stage 2: Neural Inference & Attribution Analysis')

  # Step 3: Visualization
  visualize_py = os.path.join(_SCRIPTS_DIR, 'visualize_results.py')
  cmd_visualize = [
      sys.executable,
      visualize_py,
      f'--input={results_file}',
      f'--output={dashboard_file}',
  ]
  viz_env = os.environ.copy()
  if args.google_maps_api_key:
    viz_env['GOOGLE_MAPS_API_KEY'] = args.google_maps_api_key
  else:
    viz_env.pop('GOOGLE_MAPS_API_KEY', None)

  run_command(
      cmd_visualize,
      'Stage 3: Interactive HTML Dashboard Generation',
      env=viz_env,
  )

  # Copy to artifact directory if specified
  if args.artifact_dir:
    try:
      os.makedirs(args.artifact_dir, exist_ok=True)
      dest_artifact = os.path.join(args.artifact_dir, 'dashboard.html')
      if not (
          os.path.exists(dest_artifact)
          and os.path.samefile(dashboard_file, dest_artifact)
      ):
        shutil.copyfile(dashboard_file, dest_artifact)
      print(f'Artifact mirrored to: {dest_artifact}', file=sys.stderr)
    except OSError as e:
      print(
          f'ERROR: Failed mirroring dashboard to --artifact_dir '
          f'{args.artifact_dir}: {e}',
          file=sys.stderr,
      )
      sys.exit(1)

  print('\n========================================================', file=sys.stderr)
  print('Pipeline Execution Completed Successfully!', file=sys.stderr)
  print(f'Cleaned Text:  {preprocessed_file}', file=sys.stderr)
  print(f'JSON Results:  {results_file}', file=sys.stderr)
  print(f'Dashboard UI:  {dashboard_file}', file=sys.stderr)
  print('========================================================\n', file=sys.stderr)


if __name__ == '__main__':
  main()
