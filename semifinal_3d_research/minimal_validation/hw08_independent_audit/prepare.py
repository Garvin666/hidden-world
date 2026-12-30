from pathlib import Path
import json,re,hashlib
R=Path('tasks/HW08_01')
P=Path('交付/HW08研究预览_01')
A=Path('tasks/HW08_独立验收_01')
def rd(x):return x.read_text(encoding='utf8')
def j(x):return json.loads(rd(x))
import shutil
dig=j(R/'freeze.json')['digests']
def cp(src,out):
 assert src.resolve()==Path.cwd()/src and src.is_file()
 assert out.resolve().is_relative_to(A.resolve()) and not out.exists()
 out.parent.mkdir(exist_ok=True,parents=True)
 shutil.copyfile(src,out)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def prepare(tag,fixed):
 root=A/tag
 root.mkdir()
 for f,h in dig['protected'].items():
  if h is not None:
   assert sha(Path(f))==h,(f,h,sha(Path(f)))
   cp(Path(f),root/f)
 for module in ['hw04','hw05','hw06']:
  for f in Path(module).glob('*'):
   if f.suffix in ['.py','.json'] and not (root/f).exists():cp(f,root/f)
 for key,h in dig['code'].items():
  if key!='tests':assert sha(R/key)==h
  else:
   for file,h2 in h.items():assert sha(R/'tests'/file)==h2
 for f in [*R.glob('*.py'), R/'protocol.json', *(R/'tests').glob('*.py')]:
  cp(f,root/f)
 for f in [*P.glob('*'),*(R/'view').glob('*')]:
  if f.is_file():cp(f,root/f)
 if fixed:
  def fix(file,old,new,n):
   p=root/R/file
   s=rd(p)
   assert s.count(old)==n,(file,s.count(old))
   p.write_text(s.replace(old,new),encoding='utf8')
  fix("policy.py","softmax_rows(logp0 - 0.5 * d2)","softmax_rows(model['log_prior'][None, :] - 0.5 * d2)",1)
  fix("baselines.py","log_prior[None, None, :]","np.log(np.maximum(p0[s:e, None, :], 1e-300))",2)
 print(tag, 'ready')
prepare('original',False)
prepare('corrected',True)
