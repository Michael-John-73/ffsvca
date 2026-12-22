"""We verify the local study files before optional image generation on Windows."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import csv
import io

HERE = Path(__file__).resolve().parent
RELEASE_DIGEST = '6ec142486aeb849fa7f31dd471181b93a04cac7abdea8a11577ecd3f10251f11'
SHARED = 'revised/supplement/src/'
LOCAL = 'generation/src/'
INPUTS = 'generation/inputs/'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def path(value):
    return Path(value).expanduser().resolve()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'robin', 'model', 'coco', 'wam-repo', 'wam-weights'):
        p.add_argument('--' + name, type=path)
    p.add_argument('--core-only', action='store_true', help='Core stages without WAM or the matched CPU extension.')
    p.add_argument('--execute', action='store_true', help='New image generation and scoring after successful preflight.')
    return p.parse_args()


def prepare_sources():
    """We check the published bytes separately from the original study records."""
    manifest = HERE / 'environment' / 'release.json'
    raw = manifest.read_bytes()
    require(sha(raw) == RELEASE_DIGEST, 'Generation release manifest mismatch')
    files = {}
    for name, expected in json.loads(raw).items():
        file = (HERE.parent / name).resolve()
        require(file.is_relative_to(HERE.parent), 'Unexpected source path ' + name)
        data = file.read_bytes()
        require(sha(data) == expected, 'Release digest mismatch for ' + name)
        if name.endswith('.py'):
            compile(data, name, 'exec')
        if name.startswith((SHARED, LOCAL)):
            target = 'src/' + file.name
            require(target not in files, 'Duplicate module ' + target)
            files[target] = data
        elif name.startswith(INPUTS):
            files['inputs/' + file.name] = data
        elif name == 'generation/environment/study.json':
            study = json.loads(data)
    names = set(study['study_source_sha256'])
    names.remove('src/review_checks.py')
    names.add('src/bootstrap_checks.py')
    require(files.keys() == names | set(study['inputs_sha256']), 'Incomplete input or code set')
    for name, expected in study['inputs_sha256'].items():
        require(sha(files[name]) == expected, 'Original input mismatch for ' + name)
    prompts = list(csv.DictReader(io.StringIO(files['inputs/prompts.csv'].decode('utf8'))))
    require(len(prompts) == len({item['prompt'] for item in prompts}) == 1000 and
            {int(item['prompt_id']) for item in prompts} == set(range(1000)), 'Prompt bank')
    print('PASS | package | 12 modules, 1,000 prompts, fixed split and processing inputs')
    return files, study


def check_tree(folder, records):
    for relative, wanted in records.items():
        require(digest(folder / relative) == wanted, 'Digest mismatch ' + str(folder / relative))


def check_robin(folder, records):
    """We distinguish the recorded implementation from the inference reconstruction."""
    key = 'ckpts/optimized_r5_15_step10.pt'
    check_tree(folder, {key: records[key]})
    original = {k: v for k, v in records.items() if k != key}
    actual = {k: digest(folder / k) for k in original}
    if actual == original:
        print('ROBIN | recorded sources and checkpoint')
        return
    adapted = json.loads((HERE / 'environment/inference.json').read_bytes())['sources']
    require(actual == adapted, 'ROBIN source hashes differ from both recorded and reconstructed sets')
    print('ROBIN | reconstructed inference sources and recorded checkpoint')


def check_coco(folder, ids, expected):
    files = sorted(folder.glob('*.jpg'))
    require(len(files) == 5000, 'Expected 5,000 validation JPEGs')
    random.Random(0).shuffle(files)
    subset = files[:1000]
    require([f.stem for f in subset] == ids, 'Unexpected photograph selection')
    table = 'image_id,noise_base,sha256\n'
    for j, f in enumerate(subset):
        table += f'{f.stem},{30000000+j},{digest(f)}\n'
    require(sha(table.encode()) == expected, 'COCO selection or image digest mismatch')


def check_wam(folder, manifest):
    check_tree(folder, manifest['model_files_sha256']['wam_audit'])
    selected = [*folder.glob('watermark_anything/**/*.py'), *folder.glob('configs/*.yaml'),
                folder / 'checkpoints/params.json']
    raw = ''.join(f.relative_to(folder).as_posix() + digest(f) for f in sorted(selected))
    require(sha(raw.encode()) == manifest['wam_code_configuration_sha256'], 'WAM bundle differs')


def preflight(a, sources, m):
    """We check model inputs and package versions without loading model code."""
    issues = []
    if os.name != 'nt':
        issues.append('Windows required for the study lock.')
    if platform.python_version() != m['runtime']['python']:
        issues.append('Python version expected: ' + m['runtime']['python'])
    if not shutil.which('nvidia-smi'):
        issues.append('nvidia-smi is missing from PATH.')
    versions = dict(m['selected_versions'])
    if a.core_only:
        for name in ('omegaconf', 'timm', 'einops'):
            versions.pop(name, None)
    mismatches = []
    for name, version in versions.items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = 'missing'
        if found != version:
            mismatches.append(f'{name}=={version} (found {found})')
    if mismatches:
        issues.append('Package versions: ' + ', '.join(mismatches))
    else:
        print('Checked versions of', len(versions), 'packages.')
    records = m['model_files_sha256']
    checks = [('imwatermark', lambda: check_tree(Path(metadata.distribution('invisible-watermark')
                  .locate_file('imwatermark')), records['imwatermark_recorded']))]
    required = ('robin', 'model', 'coco') + (() if a.core_only else ('wam_repo', 'wam_weights'))
    for key in required:
        if getattr(a, key) is None:
            issues.append('Missing --' + key.replace('_', '-'))
    if a.work is None:
        issues.append('Missing --work for a new directory.')
    elif a.work.exists() or a.work.is_symlink() or not a.work.parent.is_dir():
        issues.append('Expected a new directory with an existing parent.')
    elif any(f and (a.work == f or f in a.work.parents) for f in
             (HERE.parent, a.robin, a.model, a.coco, a.wam_repo)):
        issues.append('Work directory overlaps the package or external inputs.')
    if a.robin:
        checks.append(('ROBIN', lambda: check_robin(a.robin, records['robin'])))
    if a.model:
        checks.append(('SD 2.1', lambda: check_tree(a.model, records['sd21'])))
    if a.coco:
        checks.append(('COCO', lambda: check_coco(a.coco, json.loads(sources['inputs/coco_ids.json']),
                                      m['coco_plan_sha256'])))
    if not a.core_only and a.wam_repo:
        checks.append(('WAM implementation', lambda: check_wam(a.wam_repo, m)))
    if not a.core_only and a.wam_weights:
        checks.append(('WAM-MIT', lambda: require(digest(a.wam_weights) == m['wam_mit_sha256'],
                                                  'Unexpected WAM checkpoint')))
    for label, test in checks:
        try:
            test()
            print(label, 'hash checks passed.')
        except (OSError, ValueError, metadata.PackageNotFoundError) as exc:
            issues.append(f'{label}: {exc}')
    if issues:
        raise ValueError('Preflight incomplete:\n  ' + '\n  '.join(issues))
    print('PASS | preflight | runtime metadata and local input hashes only')


def execute(a, sources):
    work = a.work
    work.mkdir(exist_ok=False)
    for sub in ('src', 'inputs', 'run', 'logs'):
        (work / sub).mkdir()
    for name, data in sources.items():
        dest = work / name
        with dest.open('xb') as stream:
            stream.write(data)
        require(digest(dest) == sha(data), 'Failed to copy ' + name)
    env = os.environ.copy()
    env.update(P3_DATA=str(work), P3_ROBIN=str(a.robin), P3_MODEL=str(a.model),
               P3_COCO=str(a.coco), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf-8')
    env.pop('PYTHONPATH', None)
    prefix = [sys.executable, '-s', '-B', '-X', 'utf8', '-u']

    def launch(module, *args, cpu=True, threads=4):
        local = dict(env, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                     OPENBLAS_NUM_THREADS=str(threads))
        if cpu:
            local['CUDA_VISIBLE_DEVICES'] = ''
        print('Starting', module, *args, flush=True)
        subprocess.run([*prefix, str(work / 'src' / (module + '.py')), *map(str, args)],
                       env=local, cwd=work, check=True)

    launch('run', cpu=False)
    run = work / 'run'
    require((run / 'verified.json').is_file(), 'Core run incomplete')
    if a.core_only:
        print('Core results only. No three-seed matched analysis.')
        return
    shared = ('--root', run)
    wam = ('--repo', a.wam_repo, '--weights', a.wam_weights)
    launch('learned', *shared, *wam, '--score')
    launch('matched_cpu', *shared, '--method', 'wam', *wam)
    launch('matched_cpu', *shared, '--method', 'dwt', threads=1)
    launch('matched_analysis', *shared)
    # We compute the conditional bootstrap tails and map from the new scores only.
    job = ("import sys; from pathlib import Path; sys.path.insert(0, 'src'); "
           "import bootstrap_checks; r=Path('run'); "
           "bootstrap_checks.generate(r, r/'results', r/'results', write=True)")
    subprocess.run([*prefix, '-c', job], cwd=work, check=True, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    print('Finished core and matched analyses in', run / 'results')


def main():
    a = arguments()
    try:
        sources, study = prepare_sources()
        if not any(vars(a).values()):
            print('Package check only. No model, runtime or external input checks.')
            return 0
        preflight(a, sources, study)
        if a.execute:
            execute(a, sources)
        else:
            print('Dry run only. No workspace created.')
    except (OSError, KeyError, ValueError, SyntaxError,
            subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
