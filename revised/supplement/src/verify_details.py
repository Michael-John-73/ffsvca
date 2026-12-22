"""We checked mask geometry, paired rankings, order contrasts and regeneration counts.

We identified the original processing code by its hashes and reconstructed the
masks from their published coordinates.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

NOISE = ('noise_s003', 'noise_s005', 'noise_s008', 'blurring+noise')
SEEDS = range(5)
MATCHED = range(3)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(root, key):
    with (root / (key + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masks(root, manifest):
    """We reconstructed the binary masks from the published coordinates."""
    sha_record = manifest['inputs_and_records_sha256']
    engine = sha_record['src/engine.py']
    result = dict(size=[64, 64], index_base=0, axes=['row', 'column'], channel=3,
                  fftshift_zero=[32, 32], mask_center=[31, 32],
                  squared_radius='(row-31)^2 + (column-32)^2',
                  digest_input='4096 row-major bytes, 1 inside and 0 outside',
                  engine_sha256=engine,
                  external_optim_utils_sha256=manifest['model_files_sha256']['robin']['optim_utils.py'])
    for name, lo, hi, count in [('ROBIN', 25, 225, 628), ('Tree-Ring', -1, 100, 317)]:
        mask = bytes(lo < (i - 31)**2 + (j - 32)**2 <= hi
                     for i in range(64) for j in range(64))
        reversed_rows = bytes(lo < (63 - i - 32)**2 + (j - 32)**2 <= hi
                              for i in range(64) for j in range(64))
        require(mask == reversed_rows and sum(mask) == count, name + ' mask')
        centered = bytes(lo < (i - 32)**2 + (j - 32)**2 <= hi
                         for i in range(64) for j in range(64))
        overlap = sum(x and y for x, y in zip(mask, centered))
        require(sum(centered) == count and overlap == (586 if lo == 25 else 296),
                name + ' zero-frequency comparison')
        result[name] = dict(overlap_with_mask_at_fftshift_zero=overlap,
                            unique_to_each_mask=count - overlap,
                            rule='25 < r^2 <= 225' if lo == 25 else 'r^2 <= 100',
                            count=sum(mask), sha256=hashlib.sha256(mask).hexdigest())
    return result


def load(root, name):
    grid = defaultdict(dict)
    for r in rows(root, 'scores/' + name):
        group = grid[int(r['seed']), r['attack_id'], int(r['label'])]
        pid = int(r['prompt_id'])
        require(pid not in group, 'Duplicate score')
        group[pid] = float(r['score_z'])
    return grid


def cutoff(scores, s, cal):
    # We selected rank ceil((500 + 1) * 0.95) = 476 at zero-based index 475.
    return sorted(scores[s, 'none', 0][i] for i in cal)[475]


def paired_ranking(root, scores, tau, test):
    archive = {(int(r['seed']), r['attack_id']): float(r['auc_test'])
               for r in rows(root, 'main/score_distributions') if r['label'] == '0'}
    auc = {}
    for a in ('none', 'rotation', 'noise_s001') + NOISE:
        values = []
        for s in SEEDS:
            neg = sorted(scores[s, a, 0][i] for i in test)
            pos = [scores[s, a, 1][i] for i in test]
            # We compared all positive-negative pairs and assigned half credit to ties.
            twice = sum(bisect_left(neg, p) + bisect_right(neg, p) for p in pos)
            area = twice / (2 * len(neg) * len(pos))
            require(abs(area - archive[s, a]) < 1e-12, 'AUC mismatch')
            values.append(area)
        auc[a] = dict(by_seed=values, mean=round(sum(values) / len(values), 9))

    # We paired each missed detection with its control from the same prompt and seed.
    details = []
    for s in SEEDS:
        pos, neg = (scores[s, 'rotation', y] for y in (1, 0))
        missed = [i for i in test if pos[i] <= tau[s]]
        above = sum(pos[i] > neg[i] for i in missed)
        shift = [sum(scores[s, 'rotation', y][i] - scores[s, 'none', y][i]
                     for i in test) / len(test) for y in (0, 1)]
        require(shift[1] < shift[0] < 0, 'Rotation score shift')
        details.append(dict(seed=s, missed=len(missed), missed_above_paired_control=above))
    n = sum(r['missed'] for r in details)
    k = sum(r['missed_above_paired_control'] for r in details)
    require((n, k) == (2369, 2305), 'Rotation pairing')
    return dict(auc=auc, rotation=dict(total=2500, missed=n,
                                      missed_above_paired_control=k, by_seed=details))


def directions(root, robin, cal, test):
    tree = load(root, 'tree')
    cells = {}
    for name, data in [('ROBIN', robin), ('Tree-Ring', tree)]:
        for s in MATCHED:
            t = cutoff(data, s, cal)
            for a in ('none',) + NOISE:
                cells[name, s, a] = sum(data[s, a, 0][i] > t for i in test)
    for r in rows(root, 'matched/by_seed'):
        key = (r['detector'], int(r['seed']), r['attack_id'])
        if key in cells and float(r['alpha']) == .05 and r['metric'] == 'fpr':
            require(cells[key] == int(r['k']), 'Matched FP count')
    changes, consistent = {}, []
    for a in NOISE:
        delta = {name: [cells[name, s, a] - cells[name, s, 'none'] for s in MATCHED]
                 for name in ('ROBIN', 'Tree-Ring')}
        changes[a] = delta
        if all(x > 0 for x in delta['ROBIN']) and all(x < 0 for x in delta['Tree-Ring']):
            consistent.append(a)
    require(consistent == ['noise_s005', 'blurring+noise'], 'Seed directions')
    return dict(seeds=list(MATCHED), denominator_per_seed=len(test),
                false_positive_count_changes=changes,
                robin_up_tree_ring_down_every_seed=consistent)


def order_check(root, robin, tau, test):
    bridge = load(root, 'bridge')
    gain = loss = nonzero = 0
    for i in test:
        changes = [int(bridge[s, 'noise+blurring', 1][i] > tau[s]) -
                   int(robin[s, 'blurring+noise', 1][i] > tau[s]) for s in SEEDS]
        gain += changes.count(1)
        loss += changes.count(-1)
        nonzero += int(sum(changes) != 0)
    r, = [r for r in rows(root, 'mechanism/bridge_contrasts')
          if r['contrast'] == 'order' and r['metric'] == 'tpr']
    require((gain, loss, nonzero) == (0, 2, 2) ==
            tuple(int(r[k]) for k in ('gain', 'loss', 'n_nonzero_clusters')),
            'Sparse order contrast')
    return dict(comparison='noise+blurring minus blurring+noise',
                n_prompts=len(test), n_nonzero_prompts=nonzero, gain=gain, loss=loss,
                delta_pp=100 * (gain - loss) / (len(test) * len(SEEDS)))


def regeneration(root, robin, tau, test):
    subset = test[:200]
    source = [sum(robin[s, 'none', 1][i] > tau[s] for s in MATCHED) for i in subset]
    require(set(source) == {3}, 'Expected constant source TPR across prompt clusters')
    counts = defaultdict(int)
    for r in rows(root, 'scores/regen'):
        if r['label'] != '1':
            continue
        s = int(r['seed'])
        require(int(r['prompt_id']) in subset and s in MATCHED, 'Regeneration subset')
        counts[r['strength']] += int(float(r['score_z']) > tau[s])
    for r in rows(root, 'external/e8'):
        if r['seed'] == 'all' and float(r['alpha']) == .05 and r['metric'] == 'tpr':
            require(int(r['none_hits']) == sum(source) and int(r['n_source_images']) == 600
                    and int(r['draw_hits']) == counts[r['strength']], 'Figure 3 counts')
    require(counts == {'0.2': 1180, '0.3': 962, '0.5': 462}, 'Regeneration counts')
    return dict(n_prompts=len(subset), n_sources=len(source) * len(MATCHED),
                source_tp=sum(source), source_interval_status='constant_prompt_totals',
                n_draws_per_strength=1200, true_positives_by_strength=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    manifest = json.loads((root / 'source_hashes.json').read_bytes())
    for name in ('plan', 'main', 'tree', 'bridge', 'regen'):
        require(sha(root / 'scores' / (name + '.csv')) ==
                manifest['inputs_and_records_sha256']['run/' + name + '.csv'], 'Input digest ' + name)
    plan = {(int(r['seed']), int(r['prompt_id'])): r['split'] for r in rows(root, 'scores/plan')}
    require(len(plan) == 5000 and all(v == plan[0, i] for (s, i), v in plan.items()), 'Split')
    cal, test = ([i for i in range(1000) if plan[0, i] == v] for v in ('cal', 'test'))
    require(len(cal) == len(test) == 500, 'Split sizes')
    robin = load(root, 'main')
    tau = [cutoff(robin, s, cal) for s in SEEDS]
    result = dict(alpha=.05, masks=masks(root, manifest),
                  ranking=paired_ranking(root, robin, tau, test),
                  matched_signs=directions(root, robin, cal, test),
                  order_tpr=order_check(root, robin, tau, test),
                  regeneration_tpr=regeneration(root, robin, tau, test))
    target = root / 'details.json'
    payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if target.exists():
        require(target.read_bytes() == payload, 'details.json differs from recalculation')
        print('Verified details.json')
    else:
        with target.open('xb') as f:
            f.write(payload)
        print('Created details.json')


if __name__ == '__main__':
    main()
