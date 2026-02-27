from pathlib import Path
d = Path('datasets/scanty/25001201A-206')
files = sorted(list(d.glob('*.JPG')), key=lambda p: int(''.join(filter(str.isdigit, p.stem))))
ids = [int(''.join(filter(str.isdigit, p.stem))) for p in files]
missing = []
for i in range(ids[0], ids[-1] + 1):
    if i not in ids:
        missing.append(i)
print(f'Total missing files in scanty: {len(missing)}')
print(f'First 10 missing: {missing[:10]}')
