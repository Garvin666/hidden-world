from pathlib import Path
import json,re,hashlib
R=Path('tasks/HW08_01')
P=Path('交付/HW08研究预览_01')
A=Path('tasks/HW08_独立验收_01')
def rd(x):return x.read_text(encoding='utf8')
def j(x):return json.loads(rd(x))
import sys
base=A/'corrected'/R
sys.path[:0]=[str(base.resolve()),str((base/'view').resolve())]
import export_scenes as ex, build, run, world as W, policy as pol
seed=10811
ev=base/'results/evaluate'
split=W.sample_split(seed,128,W.GROUPS)
fits=run.compute_fits(split)
def rows(file):
 return {(v['seed'],v['episode']):v for v in map(json.loads,rd(ev/file).splitlines()) if v['seed']==seed and v.get('method','adaptive')=='adaptive'}
det=rows('adaptive_selections.jsonl')
eps=rows('episodes.jsonl')
frames={seed:dict(split=split,fits=fits,ok=pol.build_ok_table(fits['m'],split),det=det)}
cal=j(base/'results/calibration.json')
sc=[]
for i,number in enumerate([809,830,775]):
 key=(seed,number)
 a=ex.build_scene(*key,{'label':f'样本 {number}','tag':'质疑'},det[key],eps[key],cal,frames)
 b=a['future']['branches']
 assert a['public']['xD']==3 and a['public']['xstar']==4
 assert (b['4']['hit'],b['3']['hit'])==[(True,False),(False,True),(False,False)][i]
 print(number,[(b[x]['J'],b[x]['alarm'],b[x]['hit']) for x in ['4','3']])
 sc.append(a)
doc=j(R/'view/scenes.json')
doc['scenes']=sc+[ex.build_fixture()]
doc['text']['mode_badge']='复核样本 · 冻结回放'
def encode(o):return json.dumps(o,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
html=build.bundle()[0]
assert html==rd(P/'index.html')
html=html.replace(encode(j(R/'view/scenes.json')),encode(doc))
assert '样本 809' in html
html=html.replace('正式回放<small>冻结策略 · 7 例','复核回放<small>同阈值 · 3 例').replace('正式回合','选定回合').replace('一个知道何时应该质疑自身认知的世界模型','质疑这一次，行动会变好吗？').replace('一次试探下的辨识、质疑与三维交互','修正后验 · 同一世界换一次试探').replace('HW-08 研究预览','HW-08 复核样本 · 事后选例，不代表平均收益').replace('冻结策略回放','冻结复核回放')
anchor="var kv = '<dl class=\"kv\">' +"
assert html.count(anchor)==1
html=html.replace(anchor,"""var alternative=sc.future.branches['3'], picked=sc.future.branches['4'];
      var note=p.a0>p.threshold?'首次试探前就已越线，所有分支均暂停。':(picked.hit?'这一次，换成辨识点会失去命中。':'这一次，改选辨识点可以挽回命中。');
      h+=card('只换试探位置','<span class="tag">同一报警阈值</span>', '<div style="font-size:14px;line-height:1.7">质疑 0.55 m　'+(picked.executed?(picked.hit?'命中':'未命中'):'暂停')+'<br>辨识 0.4125 m　'+(alternative.executed?(alternative.hit?'命中':'未命中'):'暂停')+'<br><b style="color:#5eeed7">'+note+'</b></div>');
      """+anchor)
(A/'三维复核对照.html').write_text(html,encoding='utf8')
(A/'cases.json').write_text(json.dumps(sc,ensure_ascii=False,indent=2),encoding='utf8')
