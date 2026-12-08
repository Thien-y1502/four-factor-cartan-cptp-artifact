"""Structural and aggregate-data checks, not proof or experiment certification."""
from __future__ import annotations
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def close(a: object, b: object) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-14)

def read_csv(name: str) -> list[dict]:
    with (ROOT/name).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

def check() -> dict:
    text = (ROOT/'main.tex').read_text()
    body = text.split(r'\begin{thebibliography}')[0]
    # Explicit double-backslash regexes distinguish LaTeX commands from words.
    labels = re.findall(r'\\label\{([^}]+)\}', text)
    references = re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', text)
    assert not [key for key,count in Counter(labels).items() if count > 1], 'Duplicate label'
    assert not set(references)-set(labels), 'Unresolved source reference'
    citations = []
    for group in re.findall(r'\\cite(?:t|p)?(?:\[[^\]]*\])*\{([^}]+)\}', body):
        for key in group.split(','):
            if key not in citations: citations.append(key)
    bibliography = re.findall(r'\\bibitem\{([^}]+)\}', text)
    assert citations == bibliography, 'Bibliography first-occurrence order mismatch'
    assert not re.search(r'\b(?:we|our|us|it|itself|its|claim|claims)\b',body,re.I), 'Banned prose token'
    assert not re.search(r'(?:^|[.!?]\s+)(?:Figure|Table|Equation|Figures|Tables|Equations)\b',body,re.M), 'Object at sentence start'
    eq_labels = [label for label in labels if label.startswith('eq:')]
    assert {row['latex_label'] for row in read_csv('equation_provenance.csv')} == set(eq_labels)
    for stem in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',body):
        path=ROOT/stem
        assert path.exists() and path.read_bytes().startswith(b'%PDF'), 'Missing vector PDF'
    data=json.loads((ROOT/'numerical_evidence.json').read_text())
    primary,secondary=data['primary'],data['secondary']
    for row,target in zip(read_csv('recorded_error_contrasts.csv'),[primary,secondary]):
        for field,value in [('fold',target['fold_reduction']),('lower',target['fold_interval'][0]),('upper',target['fold_interval'][1])]:
            assert close(row[field],value), 'Error-contrast mismatch'
    for row in read_csv('recorded_cpu_by_mesh.csv'):
        target=primary['cost_by_mesh'][row['mesh']]
        assert all(close(row[key],value) for key,value in target.items()), 'Cost mismatch'
    for row in read_csv('recorded_physicality_counts.csv'):
        target=primary['physicality'][row['method']]
        assert all(int(row[key])==value for key,value in target.items()), 'Physicality mismatch'
    current_refs=json.loads((ROOT/'reference_verification.json').read_text())
    assert [r['key'] for r in current_refs] == bibliography, 'Reference ledger mismatch'
    assert all(r['type']=='journal article' for r in current_refs), 'Nonjournal bibliography entry'
    analytical=json.loads((ROOT/'analytical_figure_provenance.json').read_text())
    import hashlib
    for filename,digest in analytical['data_sha256'].items():
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest, 'Analytical CSV hash mismatch'
    assert analytical['max_Bloch_Liouville_difference'] < 1e-12
    assert analytical['minimum_tested_Choi_eigenvalue'] >= -1e-12
    assert max(abs(z-1) for z in analytical['Q_normalization']) < 1e-12
    return dict(status='PASS',scope='Source structure and supplied aggregates only',
                figures=body.count(r'\begin{figure}'),tables=body.count(r'\begin{table}'),
                numbered_equations=len(eq_labels),journal_references=len(bibliography),
                experiments_rerun=False,independent_human_proof_review=False)

if __name__=='__main__':
    print(json.dumps(check(),indent=2))
