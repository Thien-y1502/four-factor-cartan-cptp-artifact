"""Recreate figure CSVs from supplied aggregates, without running experiments."""
from __future__ import annotations
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def write_csv(name: str, fields: list[str], rows: list[dict]) -> None:
    with (ROOT / name).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:
    evidence = json.loads((ROOT / 'numerical_evidence.json').read_text())
    primary, secondary = evidence['primary'], evidence['secondary']
    rows = []
    for y, value, bounds, seeds, pairs, contrast in [
        (2, primary['fold_reduction'], primary['fold_interval'], 30, 2250,
         'PL4_over_step3_primary'),
        (1, secondary['fold_reduction'], secondary['fold_interval'], 10, 180,
         'perturbed_word_over_step3_secondary')]:
        lower, upper = bounds
        if not 0 < lower <= value <= upper:
            raise ValueError('Invalid supplied interval for ' + contrast)
        rows.append(dict(y=y, fold=value, lower=lower, upper=upper, seeds=seeds,
                         pairs=pairs, contrast=contrast, minus=value-lower, plus=upper-value))
    write_csv('recorded_error_contrasts.csv',
              ['y','fold','lower','upper','seeds','pairs','contrast','minus','plus'], rows)
    rows = []
    for mesh, values in sorted(primary['cost_by_mesh'].items(), key=lambda item:int(item[0])):
        row = dict(mesh=int(mesh), **values)
        row.update(minus_iqr=values['median']-values['q25'],
                   plus_iqr=values['q75']-values['median'],
                   minus_range=values['median']-values['minimum'],
                   plus_range=values['maximum']-values['median'])
        rows.append(row)
    write_csv('recorded_cpu_by_mesh.csv',
              ['mesh','minimum','q25','median','q75','maximum',
               'minus_iqr','plus_iqr','minus_range','plus_range'], rows)
    order = ['step3_compiler','step2_compiler','pl4_replay',
             'exponential_midpoint','joint_log_diagnostic']
    rows = []
    for y, method in zip(range(5,0,-1), order):
        rows.append(dict(y=y, cp_y=y+0.12, tp_y=y-0.12, method=method,
                         **primary['physicality'][method]))
    write_csv('recorded_physicality_counts.csv',
              ['y','cp_y','tp_y','method','n','cp_fail','tp_fail'], rows)
    print('Three plotting tables recreated. No simulation or resampling was executed.')

if __name__ == '__main__':
    main()
