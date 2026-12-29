#Проверка целостности артефактов модели: manifest.json + SHA-256 + обязательные файлы.
#Никакой неявной деградации: при неполном ансамбле / битом хэше / несовместимой версии — ошибка.
import hashlib
import json
import os
from typing import Dict, Optional

MANIFEST_NAME = 'manifest.json'
SUPPORTED_FEATURE_SCHEMAS = {'v6.1', 'v6'}


class ArtifactError(RuntimeError):
    """Ошибка целостности/комплектности артефактов модели."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(model_dir: str) -> Dict:
    path = os.path.join(model_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        raise ArtifactError(f'manifest not found: {path}')
    try:
        with open(path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)
    except Exception as e:
        raise ArtifactError(f'manifest is not valid JSON: {e}')
    for key in ('model_version', 'feature_schema_version', 'champion', 'files', 'required'):
        if key not in manifest:
            raise ArtifactError(f'manifest missing key: {key}')
    schema = manifest.get('feature_schema_version')
    if schema not in SUPPORTED_FEATURE_SCHEMAS:
        raise ArtifactError(f'unsupported feature_schema_version: {schema} (supported: {sorted(SUPPORTED_FEATURE_SCHEMAS)})')
    return manifest


def verify_file(model_dir: str, manifest: Dict, key: str) -> str:
    """Проверяет наличие файла из manifest.files[key] и его SHA-256. Возвращает полный путь."""
    files = manifest.get('files', {})
    if key not in files:
        raise ArtifactError(f'manifest has no file entry for "{key}"')
    entry = files[key]
    rel = entry.get('path') if isinstance(entry, dict) else None
    expected = entry.get('sha256') if isinstance(entry, dict) else None
    if not rel or not expected:
        raise ArtifactError(f'manifest entry "{key}" must define path and sha256')
    #защита от выхода за пределы каталога модели
    full = os.path.abspath(os.path.join(model_dir, rel))
    base = os.path.abspath(model_dir)
    if not full.startswith(base + os.sep):
        raise ArtifactError(f'manifest path escapes model dir: {rel}')
    if not os.path.exists(full):
        raise ArtifactError(f'required artifact missing: {rel} ({key})')
    actual = sha256_file(full)
    if actual.lower() != str(expected).lower():
        raise ArtifactError(f'sha256 mismatch for {rel} ({key}): expected {expected[:12]}..., got {actual[:12]}...')
    return full


def verify_required(model_dir: str, manifest: Dict) -> Dict[str, str]:
    """Проверяет все required-файлы; возвращает {key: absolute_path}."""
    out = {}
    for key in manifest.get('required', []):
        out[key] = verify_file(model_dir, manifest, key)
    return out


def validate_ensemble_config(manifest: Dict) -> Optional[Dict]:
    """Проверяет корректность конфигурации ансамбля, если champion == 'ensemble'."""
    if manifest.get('champion') != 'ensemble':
        return None
    members = manifest.get('ensemble_members') or []
    weights = manifest.get('ensemble_weights') or {}
    if not members:
        raise ArtifactError('ensemble champion requires non-empty ensemble_members')
    if set(weights.keys()) != set(members):
        raise ArtifactError(f'ensemble_weights keys {sorted(weights.keys())} != members {sorted(members)}')
    total = sum(float(v) for v in weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ArtifactError(f'ensemble weights must sum to 1.0, got {total}')
    if any(float(v) < 0 for v in weights.values()):
        raise ArtifactError('ensemble weights must be non-negative')
    files = manifest.get('files', {})
    for m in members:
        if m not in files:
            raise ArtifactError(f'ensemble member "{m}" has no file in manifest')
    return weights
