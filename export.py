from pathlib import Path
import numpy as np,json,sys
weights={}
for t in range(2):
    for b in range(2):
        a=np.load(f'results/nn01/task{t}_probe{b}.npz')
        weights[f'{t}_{b}']=[a[k].tolist() for k in a.files]
source=Path('demo_template.html').read_text(encoding='utf8')
target=Path(sys.argv[1])
if target.exists() and not target.read_text(encoding='utf8').startswith('<!doctype html>\n<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n<title>HIDDEN WORLD'):
    raise ValueError('not a generated Hidden World page')
with target.open('w',encoding='utf8') as f:
    f.write(source.replace('MODEL_WEIGHTS',json.dumps(weights,separators=(',',':'))))
