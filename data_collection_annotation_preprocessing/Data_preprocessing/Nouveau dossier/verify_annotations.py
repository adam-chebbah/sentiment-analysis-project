import csv
from pathlib import Path

script_dir = Path(__file__).resolve().parent
orig_path = script_dir.parent / 'Data_annotation' / 'comments.csv'
proc_path = script_dir / 'preprocessd_comments.csv'

orig_ann = []
proc_ann = []
with open(orig_path, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        orig_ann.append(row['annotation'])
with open(proc_path, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        proc_ann.append(row['annotation'])

if orig_ann == proc_ann:
    print('All annotations identical.')
else:
    diffs = sum(1 for o,p in zip(orig_ann, proc_ann) if o != p)
    print(f'Annotations differ in {diffs} rows.')
