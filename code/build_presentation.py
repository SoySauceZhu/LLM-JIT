"""Build the project presentation from frozen evidence, using editable OOXML.

No model training or API calls. Layout JSON also supports the macOS PDF renderer.
"""
from pathlib import Path
import csv, json, math, hashlib, io, zipfile
from xml.sax.saxutils import escape
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'result/presentation'
OUT.mkdir(exist_ok=True)
TMP = Path('/private/tmp/llm-jit-pre')
BG='F7FAF7'; INK='16343F'; MUTED='4D6874'; GRID='CFDDDA'
BLUE='225DB0'; GREEN='00877B'; ORANGE='AD694C'; GREY='64727C'; PURPLE='8A6BA0'
ev=json.loads((ROOT/'result/project-report/evidence.json').read_text())
rows=list(csv.DictReader((ROOT/'result/phase-2-cost-analysis/policies.csv').open()))
pol={r['policy_id']:{k:(float(v) if v and k not in ('policy_id','model') else v) for k,v in r.items()} for r in rows}
T=pol['teacher']; SIZES=[0,100,200,500,*range(1000,9001,1000)]
slides=[]
def tx(s,text,x,y,w,h,size=18,color=INK,bold=False,align='left'):
    s['items'].append(dict(type='text',text=text,x=x,y=y,w=w,h=h,size=size,color=color,bold=bold,align=align))
def line(s,x,y,w,h=0,color=GRID,width=1,dash=False):
    s['items'].append(dict(type='line',x=x,y=y,w=w,h=h,color=color,width=width,dash=dash))
def new(title,kicker,notes,source,foot=''):
    s=dict(title=title,notes=notes+'\n\nSources: '+source,items=[],bg=BG)
    slides.append(s)
    tx(s,kicker.upper(),44,24,870,20,10,GREEN,True)
    tx(s,title,44,55,872,67,29,INK,True)
    line(s,44,510,872)
    tx(s,'LLM-JIT  /  CFPB CLASSIFICATION',44,519,650,12,8,MUTED)
    tx(s,f'{len(slides):02d}',875,519,40,12,8,MUTED,False,'right')
    if foot:tx(s,foot,44,476,872,30,10,MUTED)
    return s
def body(s,heading,text,x,y,w=255):
    tx(s,heading,x,y,w,28,18,INK,True);tx(s,text,x,y+38,w,115,17,MUTED)
def legend(s,entries,x,y,w=150):
    for i,(name,col,dash) in enumerate(entries):
        line(s,x+i*w,y+8,23,0,col,2,dash);tx(s,name,x+29+i*w,y,w-31,21,12,MUTED)
def series(name,x,y,col,marker='none',dash=False,width=2):
    return dict(name=name,x=list(x),y=list(y),color=col,marker=marker,dash=dash,width=width)
def chart(s,x,y,w,h,data,xmin,xmax,ymin,ymax,xtick,ytick,xlabel,ylabel,xfmt='0',yfmt='0',logx=False):
    obj=dict(type='chart',x=x,y=y,w=w,h=h,series=data,xmin=xmin,xmax=xmax,ymin=ymin,ymax=ymax,xtick=xtick,ytick=ytick,xlabel=xlabel,ylabel=ylabel,xfmt=xfmt,yfmt=yfmt,logx=logx)
    s['items'].append(obj);return obj
def table(s,headers,data,x,y,widths,rowh=37,size=15):
    s['items'].append(dict(type='table',x=x,y=y,w=sum(widths),h=rowh*(len(data)+1),widths=widths,rowh=rowh,rows=[headers]+data,size=size))
def p(m,n,t):return pol[f'{m}_n{n:04d}_t{t:.3f}']
def cost(p):return f"${p['total_cost_usd']:.4f}"
def best(m,n):return min((v for v in pol.values() if v['model']==m and v['n_train']==n and v['macro_f1']>=.6633),key=lambda v:v['total_cost_usd'])
learn='result/project-report/evidence.json; result/project-report.md sections 2-5'
costsrc='result/phase-2-cost-analysis/policies.csv; assumptions.json; training_costs.csv; report.md'
common='Modeled costs: $0.50/GPU hour, 100% service utilization, no Teacher input cache. Each ready Student serves 5,000 future requests.'

# 01: cover
s=new('','', '本报告回答一个部署问题：随着 Teacher 标签积累，何时训练 Student、如何回退，才能兼顾质量和收益。核心结果是 BGE + LR 在当前价格假设下具有明显经济优势，但门控阈值仍需要独立验证。', 'result/project-report.md')
s['bg']='122D37';s['items']=[]
tx(s,'LLM-JIT  /  EXPERIMENTS AND ECONOMICS',54,60,850,25,12,'61D7C5',True)
tx(s,'Just-in-time distillation\nfor text classification',54,139,850,120,40,'FFFFFF',True)
line(s,54,291,852,0,'42636B')
tx(s,'When can a small classifier replace its Teacher profitably?',54,328,852,70,23,'D3E8E5')
tx(s,'CFPB mortgage complaints\nTraining, confidence gating and 5,000 future requests',54,437,852,56,16,'D3E8E5')

# 02: protocol
s=new('Earlier requests train a Student for future traffic','System and evaluation',
'我们用 2024 年的房贷投诉模拟同一热点持续到达。1 至 9 月有 9,159 条历史请求，其中 9,155 条 Teacher 标签有效。每个 n 从相同基座独立训练，再在相同的 1,013 条 10 月验证样本上评价。成本比较从各模型就绪后开始，各服务未来 5,000 条，不是所有模型共享一个含等待期的 5,000 条流。11 至 12 月的 2,024 条 Test 尚未用于最终 Student 评估。',learn,
'Teacher: DeepSeek-V4.1-Flash-1017. Five labels A–E come from CFPB Issue mappings.\nThreshold selection is retrospective on the same validation set.')
for x,h,t in [(44,'1  Collect','DeepSeek labels historical requests.\nRecord labels, tokens and retries.'),(344,'2  Train','Use the first n valid Teacher labels.\nTrain each checkpoint independently.'),(644,'3  Route','Keep a confident Student answer.\nSend uncertain requests to Teacher.')]:
    line(s,x,142,270,0,GREEN,2);body(s,h,t,x,159,270)
table(s,['History: Jan–Sep','Validation: October','Test: Nov–Dec'],[['9,159 requests','1,013 paired cases','2,024 reserved cases'],['9,155 valid labels','Model and gate selection','Student test still pending']],44,323,[290,290,292],38,16)

# 03: models
s=new('Two deployment candidates, one quality comparator','Models and experiment coverage',
'主要经济比较是 Gemma3 270M LoRA 与 BGE small 加 LR。Gemma3 使用 rank 8、三轮训练、学习率 2e-4，有 368,640 个可训练参数。BGE 冻结，产生 384 维文本向量，LR 只有 1,925 个参数。Qwen3 0.6B 作为第一阶段质量对照，但尚未具备同口径完整门控与成本测量，因此不进入主经济排名。共归档 36 组 LoRA 训练和 12 个 LR 拟合头，39 个标准评估节点包括各家 n0。',learn+'; result/project-report.md section 3',
'Embedding: BAAI/bge-small-en-v1.5. n = valid fitting labels: 100, 200, 500, then 1,000 to 9,000.\nn0 uses a prompted base model or a BGE prototype. Gemma3 and BGE timing: Quadro RTX 6000.')
table(s,['Model','What learns','Configuration'],[
['Gemma3 270M IT','LoRA: 368,640 parameters','Rank 8, 3 epochs, lr 2e-4'],
['BGE small + LR','LR: 1,925 parameters','Frozen 384-D encoder, C=10'],
['Qwen3 0.6B','LoRA quality comparator','L40 mixed-precision training']],44,142,[230,305,337],47,16)
body(s,'36 LoRA training runs','Standard curves, hyperparameter trials\nand a class-weighted experiment.',44,359,410)
body(s,'12 LR fits + n0 prototype','Complete paired predictions, probabilities\nand retrospective fallback simulations.',510,359,406)

# 04: learning accuracy
s=new('More labels improve accuracy, with local reversals','Student learning curves',
'横轴为训练标签数，纵轴为 CFPB 参考准确率。所有模型用同一组验证请求，所以可以逐条比较。Qwen3 n8000 最高 77.10%，Teacher 为 78.58%。BGE n7000 达到 75.12%，Gemma3 n8000 为 74.83%。曲线存在回落，不能说每增加数据所有指标就都上升。n0 的生成模型提示中含固定示例，因此不能简单称为 zero-shot。',learn,
'Same 1,013 validation cases. One seed per standard curve. Gemma3/Qwen3 use strict generated labels. Hardware and training precision differ.')
data=[series(label,SIZES,[ev['students'][f'{f}_{n}']['accuracy']*100 for n in SIZES],c,'circle') for f,c,label in [('gemma',GREEN,'Gemma3'),('bge',BLUE,'BGE + LR'),('qwen',ORANGE,'Qwen3')]]
data.append(series('Teacher',[0,9000],[T['accuracy']*100]*2,GREY,dash=True))
chart(s,44,141,622,299,data,0,9000,15,85,3000,10,'Teacher fitting labels n','Accuracy (%)')
legend(s,[('Gemma3',GREEN,False),('BGE + LR',BLUE,False),('Qwen3',ORANGE,False),('Teacher',GREY,True)],85,442,143)
body(s,'Best accuracy','Qwen3 n8000: 77.10%\nTeacher: 78.58%',702,150,214)
body(s,'Best training size','BGE + LR peaks at n7000.\nGemma3 peaks at n8000.\nMore data is not always better.',702,305,214)

# 05 quality
s=new('Pure Students remain below the Macro-F1 target','Quality beyond accuracy',
'Macro-F1 对五类等权，能揭示多数类准确率掩盖的问题。质量门槛设为 Teacher 的 Macro-F1 减 0.02，即 0.6633。现有纯模型配置都未达标。右图是一致率，回答的是是否复制 Teacher，而不是是否匹配 CFPB 标签。Teacher 自身与参考标签有分歧，因此一致率增加不一定带来准确率增加。',learn,
'Quality floor: Teacher Macro-F1 minus 0.02, rounded to 0.6633. This is an experimental tolerance, not a statistical non-inferiority result.')
for j,(key,label,lo,hi,step) in enumerate([('macro_f1','Macro-F1',0,.75,.15),('teacher_agreement_all_cases','Teacher agreement (%)',15,100,20)]):
    d=[series(label2,SIZES,[ev['students'][f'{f}_{n}'][key]*(100 if j else 1) for n in SIZES],col,'circle') for f,col,label2 in [('gemma',GREEN,'Gemma3'),('bge',BLUE,'BGE + LR'),('qwen',ORANGE,'Qwen3')]]
    d.append(series('Teacher',[0,9000],[ev['teacher'][key]*(100 if j else 1)]*2,GREY,dash=True))
    if j==0:d.append(series('F1 floor',[0,9000],[.6633]*2,PURPLE,dash=True))
    chart(s,44+452*j,145,420,285,d,0,9000,lo,hi,3000,step,'Fitting labels n',label,yfmt='0' if j else '0.00')
legend(s,[('Gemma3',GREEN,False),('BGE + LR',BLUE,False),('Qwen3',ORANGE,False),('Teacher',GREY,True),('F1 floor',PURPLE,True)],100,444,158)

# 06 cost accounting
s=new('GPU occupancy and API tokens share a dollar scale','Cost assumptions',
'GPU 成本采用实例占用时间，而非瞬时 GPU 利用率。主场景每小时 0.50 美元，服务占用率 100%，Teacher 输入无缓存。训练准备、加载、训练、保存和一次验证计入固定投入。Gemma3 的门控当前还要独立计算一次置信度，BGE 的概率则已包含在推理中。Teacher 使用每条实际 Token 和重试计费。5,000 条未来请求是按验证分布外推，不是新增实测数据。',costsrc+'; https://www.siliconflow.com/pricing (snapshot 2026-11-27)',
'Price snapshot: 2026-11-27. GPU rate is an assumption. Costs exclude common past research and historical Teacher service.')
tx(s,'Student cost = fixed deployment cost + future serving cost',44,142,872,37,23,INK,True)
tx(s,'GPU dollars = occupied seconds × hourly rate / 3,600',44,191,872,35,22,GREEN)
table(s,['Input','Main scenario'],[
['GPU instance / service utilization','$0.50 per hour / 100%'],
['Teacher input / output tokens','$0.15 / $0.60 per million'],
['Teacher requests and pricing','Actual tokens, including retries, no input cache'],
['Future traffic per ready Student','5,000 requests from the validation distribution']],44,246,[390,482],35,16)
tx(s,'Always Teacher: $0.7704 for 5,000 future requests',44,431,872,31,22,INK,True)

# 07 training cost
s=new('Frozen embeddings need much less upfront investment','Training and deployment costs',
'图中是无门控策略的一次性完整投入，不仅是优化器训练时间。Gemma3 n9000 固定费用约 0.57893 美元，BGE 加 LR 约 0.00303 美元。右侧把 BGE 纵轴放大，所以不能直接比较两图线的斜率。Gemma3 n9000 优化本身约 4,043 秒；BGE 9,000 条特征编码约 14.79 秒，LR 拟合约 2.69 秒。门控 Gemma3 还要追加一次验证置信度的固定费用。',costsrc,
'No-gate fixed costs include preparation, loading, optimization, saving and one validation pass. Different y-axis scales expose BGE costs.')
for j,(m,col,ymax,step) in enumerate([('gemma',GREEN,.6,.15),('bge',BLUE,.0035,.001)]):
    chart(s,44+452*j,145,420,285,[series('Fixed cost',SIZES,[p(m,n,0)['fixed_cost_usd'] for n in SIZES],col,'circle')],0,9000,0,ymax,3000,step,'Fitting labels n','Fixed cost (USD)',yfmt='$0.000' if j else '$0.00')
    tx(s,('Gemma3: $0.57893' if j==0 else 'BGE + LR: $0.00303')+' at n9000',70+452*j,442,390,25,18,col,True)

# 08 threshold
s=new('Fallback improves quality while consuming savings','Confidence gating',
'规则是置信度低于阈值才回退，阈值相等时保留 Student。左图展示两种 n9000 策略的最终错误率，Teacher 也会出错，所以错误曲线可以局部上升。右图展示总成本，提高阈值带来更多付费 Teacher 调用。BGE 阈值 0.68 时回退 18.56%，准确率为 78.58%，Macro-F1 为 0.6856。Gemma3 主规则保留原始无效生成，未偷偷加入强制失败回退。',costsrc+'; result/project-report.md section 6',
'All 1,013 validation cases participate in the threshold scan. Fallback uses archived Teacher answers. No independent gate-selection split.')
for j,(key,lab,ymax,step) in enumerate([('error_rate','Final error rate (%)',30,5),('total_cost_usd','Total cost (USD)',1.6,.4)]):
    d=[]
    for m,c in [('gemma',GREEN),('bge',BLUE)]:
        v=sorted([v for v in pol.values() if v['model']==m and v['n_train']==9000],key=lambda a:a['threshold'])
        d.append(series(m,[v0['threshold'] for v0 in v],[v0[key]*(100 if j==0 else 1) for v0 in v],c))
    d.append(series('Teacher',[0,1],[T[key]*(100 if j==0 else 1)]*2,GREY,dash=True))
    chart(s,44+452*j,142,420,284,d,0,1,18 if j==0 else 0,ymax,.2,step,'Confidence threshold',lab,xfmt='0.0',yfmt='0' if j==0 else '$0.0')
legend(s,[('Gemma3 n9000',GREEN,False),('BGE + LR n9000',BLUE,False),('Always Teacher',GREY,True)],140,443,235)

# 09 payback
s=new('Payback depends on training size and fallback','Compile timing and payback',
'每条曲线从 Student 就绪后开始，起点是固定费用的负值。阈值选取每个节点中满足 F1 门槛的最低费用策略。Gemma3 n2000 约 1,682 条回本，n9000 约 5,948 条，超过本场景 5,000 条热点。BGE 这些节点回本仅需 11 至 23 条。所有节点获得同样 5,000 条未来服务机会；等待数据积累的机会成本没有混进该比较。',costsrc,
'For each n, select the lowest-cost threshold with Macro-F1 ≥ 0.6633. Future requests start after readiness. Thresholds are retrospective.')
for j,(m,col) in enumerate([('gemma',GREEN),('bge',BLUE)]):
    data=[]
    for n,c,dash in [(1000,'91BDB7' if not j else '9AB8DF',True),(2000,GREEN if not j else '6493CF',False),(9000,'004E48' if not j else BLUE,False)]:
        v=best(m,n);xs=[0,500,1000,2000,3000,4000,5000]
        data.append(series(f'n{n}',xs,[-v['fixed_cost_usd']+z*v['marginal_saving_usd'] for z in xs],c,dash=dash))
    data.append(series('Zero',[0,5000],[0,0],GREY,dash=True,width=1))
    chart(s,44+452*j,142,420,271,data,0,5000,-.65,.8,1000,.25,'Future requests after readiness','Net compute savings (USD)',yfmt='$0.00')
    tx(s,('Gemma3: n2000 pays back at 1,682' if j==0 else 'BGE + LR: n9000 pays back at 23'),54+452*j,420,410,25,16,col,True)
    legend(s,[(f'n{n}',c,d) for n,c,d in [(1000,'91BDB7' if not j else '9AB8DF',True),(2000,GREEN if not j else '6493CF',False),(9000,'004E48' if not j else BLUE,False)]],90+452*j,450,112)

# 10 central cost quality
s=new('BGE with fallback matches observed Teacher accuracy','Cost and accuracy at 5,000 requests',
'这是核心比较图。横轴是包含固定投入的总费用，纵轴是参考准确率。空心点为无门控，实心点为门控。BGE n9000 阈值 0.60 是满足 F1 门槛的最低费用策略，节省 85.58%，但准确率比 Teacher 低约 1.09 个百分点。提高到 0.68 后，观察准确率与 Teacher 同为 78.58%，仍节省 79.65%。灰线是全部候选中的准确率成本 Pareto 前沿，不表示连续中间点都是实测策略。',costsrc,
'Observed validation accuracy, modeled future cost. Hollow markers: no gate. Filled markers: with gate. The grey line is the candidate Pareto frontier.')
ids=['bge_n7000_t0.000','gemma_n8000_t0.000','bge_n9000_t0.600','bge_n9000_t0.680','gemma_n2000_t0.730','gemma_n1000_t0.960','teacher']
front=[]; top=-1
for v in sorted(pol.values(),key=lambda a:a['total_cost_usd']):
    if v['accuracy']>top+1e-12:front.append(v);top=v['accuracy']
d=[series('Pareto',[v['total_cost_usd'] for v in front],[v['accuracy']*100 for v in front],'9AABA7',width=1)]
for ident in ids:
    v=pol[ident];col=BLUE if v['model']=='bge' else GREEN if v['model']=='gemma' else GREY
    marker=('hollowSquare' if v['model']=='bge' else 'hollowCircle') if v['model']!='teacher' and not v['threshold'] else ('diamond' if v['model']=='teacher' else 'square' if v['model']=='bge' else 'circle')
    d.append(series(ident,[v['total_cost_usd']],[v['accuracy']*100],col,marker,width=0))
chart(s,44,141,620,300,d,0,.85,73,80,.2,2,'Total modeled cost (USD)','Accuracy (%)',xfmt='$0.0')
# Inline labels are positioned independently of the editable native chart.
tx(s,'BGE n9000, τ=0.68',168,171,210,22,12,BLUE,True)
tx(s,'Always Teacher',500,221,150,22,12,GREY)
tx(s,'BGE n9000, τ=0.60',128,225,210,22,12,BLUE)
tx(s,'Gemma3 n2000, τ=0.73',370,206,220,22,12,GREEN)
tx(s,'Gemma3 n1000, τ=0.96',476,171,185,22,11,GREEN)
tx(s,'BGE n7000',114,329,140,22,11,BLUE)
tx(s,'Gemma3 n8000',438,345,165,22,11,GREEN)
body(s,'79.65% lower cost','BGE + LR n9000\nThreshold 0.68\n$0.1567 versus $0.7704',702,145,214)
body(s,'Observed quality','Accuracy: 78.58%\nMacro-F1: 0.6856\nTeacher calls: 18.56%',702,314,214)

# 11 economic benefit
s=new('Error losses change the preferred threshold','Business loss and net benefit',
'净收益等于 Teacher 计算费用减策略费用，再减去新增错误数量乘每次错误损失。Teacher 的错误也计入基线。左图放大低损失区间，BGE 0.60、0.64、0.68 之间发生切换。右图显示高损失时 Gemma3 n1000 阈值 0.96 的点估计会胜出，但只依据验证集比 Teacher 多答对 3 条。配对准确率差区间跨过零，不能把高损失放大的收益当成已证实的生产收益。',costsrc+'; optimal_intervals.json; bootstrap_intervals.csv',
'Net benefit = Teacher compute cost − policy compute cost + error loss × (Teacher errors − policy errors). F1-qualified candidates only.')
tx(s,'High-loss Gemma gain: only 3 extra correct cases. The paired accuracy-gain interval includes zero.',44,117,872,22,13,PURPLE,True)
for j,(xmax,ymin,ymax,step) in enumerate([(.004,.4,.7,.1),(.1,-.1,1.5,.4)]):
    xs=[xmax*i/100 for i in range(101)]
    choices=[('bge',9000,.6,BLUE),('bge',9000,.64,'6A91C4'),('bge',9000,.68,'143F79')] if j==0 else [('bge',9000,.68,BLUE),('gemma',1000,.96,GREEN)]
    d=[]
    for m,n,t,c in choices:
        v=p(m,n,t);d.append(series(f'{m} {t}',xs,[v['savings_usd']+x*(T['expected_errors']-v['expected_errors']) for x in xs],c))
    eligible=[v for v in pol.values() if v['macro_f1']>=.6633]
    d.append(series('Best eligible',xs,[max(v['savings_usd']+x*(T['expected_errors']-v['expected_errors']) for v in eligible) for x in xs],INK,dash=True,width=1.5))
    if j:d.append(series('Teacher',[0,xmax],[0,0],GREY,dash=True))
    chart(s,44+452*j,145,420,279,d,0,xmax,ymin,ymax,xmax/4 if j==0 else .02,step,'Assumed loss per error (USD)','Net benefit (USD)',xfmt='$0.000' if j==0 else '$0.00',yfmt='$0.0')
legend(s,[('BGE τ=.60',BLUE,False),('τ=.64','6A91C4',False),('τ=.68','143F79',False)],73,438,125)
legend(s,[('BGE τ=.68',BLUE,False),('Gemma τ=.96',GREEN,False),('Best',INK,True)],525,438,128)

# 12 decision
s=new('The deployment choice depends on the quality objective','Main findings',
'在本次假设下，若目标是在 F1 达标条件下最低计算费用，选择 BGE n9000、阈值 0.60。若希望验证准确率达到 Teacher，则阈值 0.68 更有代表性。若只看纯模型质量，Qwen3 表现最强，但它不能因为质量好就自动成为经济最优。高错误损失的最优策略需独立验证。我们最终交付的是带条件的选择规则，而不是一个所有场景都最好模型。',costsrc+'; '+learn,
'All recommendations are conditional on the frozen validation results, 5,000 future requests and the stated cost assumptions.')
table(s,['Objective','Candidate','Observed outcome'],[
['Lowest compute cost, F1 ≥ .6633','BGE n9000, τ=.60','85.58% saved, 77.49% accuracy'],
['Match Teacher accuracy estimate','BGE n9000, τ=.68','79.65% saved, 78.58% accuracy'],
['Best pure Student accuracy','Qwen3 n8000','77.10%, cost comparison pending'],
['High loss per error','Revalidate Gemma n1000, τ=.96','Only 3 extra correct cases']],44,145,[290,267,315],47,15)
tx(s,'More training and more fallback both need an economic justification',44,408,872,57,24,GREEN,True)

# 13 limitations / conclusion
s=new('Independent testing is the next decision point','Evidence and next steps',
'已有的实验足以支持两阶段分析，但部署前还需冻结模型和阈值，在 2,024 条 Test 上评价。验证集同时用于模型和阈值搜索，因此存在选择偏差。5,000 条未来请求是分布外推，未发生实际线上运行。GPU 单价、服务占用率和错误损失都要用真实业务数据替换。答辩时可以强调这些边界是结论的适用条件，不影响已完成训练与回放的可复现性。', 'result/project-report.md sections 10 and appendices',
'Evidence: archived predictions and parameters, GPU timing replays, paired token costs, threshold results and reproducible analysis scripts.')
for x,num,label,desc in [(44,'39','standard checkpoints','Three Student families\nSame 1,013 validation cases'),(344,'2,552','cost candidates','Student policies plus Teacher\nPaired quality and token costs'),(644,'2,024','reserved test cases','Freeze model and threshold\nThen evaluate future-period quality')]:
    tx(s,num,x,149,270,62,43,GREEN,True);tx(s,label,x,221,270,28,18,INK,True);tx(s,desc,x,259,270,80,17,MUTED)
line(s,44,362,872)
body(s,'Current boundary','Validation-selected thresholds and one seed.\nFuture traffic and GPU prices are assumptions.',44,381,420)
body(s,'Deployment check','Independent test, actual GPU occupancy,\nAPI bills and business error costs.',510,381,406)

# 14 backup recall
s=new('Minority classes explain part of the quality gap','Backup / class-level evidence',
'B 类和 E 类样本少，各模型这些类别的召回率明显偏低。C 类占验证集 55.48%，仅预测 C 就有看似不错的准确率，但 Macro-F1 很低。表中每个 Student 选择标准曲线的最高准确率节点，不能混称是所有类别都最好的节点。',learn,
'A: application/refinance. B: closing. C: servicing. D: hardship. E: credit reporting. Checkpoints selected by validation accuracy.')
table(s,['Recall by class','A: 106','B: 84','C: 562','D: 215','E: 46'],[[name,*[f"{score['per_class'][c]['recall']:.1%}" for c in 'ABCDE']] for name,score in [('Teacher',ev['teacher']),('Gemma n8000',ev['students']['gemma_8000']),('Qwen n8000',ev['students']['qwen_8000']),('BGE n7000',ev['students']['bge_7000'])]],44,146,[252,124,124,124,124,124],47,16)
tx(s,'A majority-only C classifier scores 55.48% accuracy, but just 0.1427 Macro-F1',44,408,872,55,22,GREEN,True)

# 15 backup confidence
s=new('High confidence does not guarantee correctness','Backup / confidence calibration',
'这里用 Gemma3 n9000 首 Token 五选一结果做诊断，与主经济分析的严格生成口径区分。最高置信组平均置信度 98.80%，实际参考准确率 87.80%。还存在 29 条严格生成空回复，其五类内概率却在 80.55% 至 91.38%，因为五个标签在完整词表里的概率总和很低。这个结果解释了为什么置信度筛选有用，但不能直接当正确概率，也不能自动处理输出失败。', 'result/validation/gemma3-270m-it-v3-confidence/note.md; result/project-report.md section 5',
'Gemma3 n9000 five-way diagnostic output. Economic results use strict generated labels. Binned validation estimates, without calibration fitting.')
d=[series('Perfect calibration',[.4,1],[.4,1],GREY,dash=True),series('Observed',[.5294,.7021,.8539,.9282,.988],[.4028,.5271,.6423,.7576,.878],GREEN,'circle')]
chart(s,44,145,600,290,d,.4,1,.35,1,.1,.1,'Mean confidence','Observed accuracy',xfmt='0%',yfmt='0%')
body(s,'The most confident bin','98.80% mean confidence\n87.80% reference accuracy\n590 validation cases',700,152,216)
body(s,'Empty replies','29 strict replies are empty.\nTheir five-way confidence\ncan still exceed 80%.',700,310,216)

# 16 backup historical timing
s=new('Training triggers occur at different stream positions','Backup / timing convention',
'这页对应最初的手绘图。训练前所有请求由 Teacher 处理，所以相对 Teacher 净节省是零。达到前缀时扣除固定投入，然后按单位节省开始累积。使用归档实际触发位置，横轴为历史请求位置加未来请求数，每条线都再向右延伸 5,000。不同线的终点不是同一个全局请求时刻，训练期间新增到达量未建模。', 'result/phase-2-cost-analysis/training_timing.csv; result/phase-2-cost-analysis/report.md',
'Illustration for independent candidate deployments. Each curve receives 5,000 requests after readiness. Training-time arrivals are not modeled.')
# Read the archived trigger positions from the timing plot data.
timing_path=ROOT/'result/phase-2-cost-analysis/training_timing.csv'
if timing_path.exists():
    timing=list(csv.DictReader(timing_path.open()))
else:timing=[]
manifest=json.loads((ROOT/'data/lora/teacher_deepseek-v4.1-flash-1017_v3/manifest.json').read_text())
# Relative placement uses n (valid accumulated labels), not elapsed wall time.
d=[]
for n,c in [(1000,'91BDB7'),(2000,GREEN),(9000,'004E48')]:
    v=best('gemma',n)
    d.append(series(f'n{n}',[0,n,n,n+5000],[0,0,-v['fixed_cost_usd'],-v['fixed_cost_usd']+5000*v['marginal_saving_usd']],c))
d.append(series('Zero',[0,14000],[0,0],GREY,dash=True))
chart(s,44,142,622,290,d,0,14000,-.65,.5,2000,.25,'Accumulated valid labels / subsequent requests','Net compute savings (USD)',yfmt='$0.00')
legend(s,[('Gemma n1000','91BDB7',False),('n2000',GREEN,False),('n9000','004E48',False)],100,444,168)
body(s,'Equal future opportunity','Each endpoint is 5,000\nrequests after its own\nStudent becomes ready.',702,153,214)
body(s,'What shifts the curve','More labels delay training.\nFixed costs cause a drop.\nServing savings set the slope.',702,310,214)
s['notes']=s['notes'].replace('使用归档实际触发位置，横轴为历史请求位置加未来请求数','横轴以有效训练标签数 n 标出触发节点，再追加各自未来请求数，不是实际历史请求编号').replace('Sources: result/phase-2-cost-analysis/training_timing.csv;','Sources: result/phase-2-cost-analysis/policies.csv;')

# 17 backup sensitivity
s=new('Idle capacity and cached API inputs reduce savings','Backup / economic sensitivity',
'同一模型的经济结果依赖资源付费方式。如果 GPU 长时间闲置却持续计费，应把活跃服务时间按占用率放大。另一方面 Teacher 缓存命中降低输入 API 单价，也会压缩 Student 价值。图中固定 BGE n9000、阈值 0.68，每条曲线改变缓存比例，横轴改变服务占用率。这里的缓存比例是假设，因为历史用量没有提供真实缓存命中字段。',costsrc+'; result/phase-2-cost-analysis/sensitivity.csv',
'Fixed BGE n9000, τ=.68. GPU $0.50/hour. Cache hit rate applies to input tokens. Occupancy denotes paid serving time spent on active requests.')
v=p('bge',9000,.68);xs=[.1,.25,.5,1.]
d=[]
# Infer input/output composition from frozen per-request token means.
for cache,col in [(0,BLUE),(.5,'6291CC'),(.9,'A1B9D9')]:
    ct=5000*(T['fallback_input_tokens_mean']*(.15*(1-cache)+.003*cache)+T['fallback_output_tokens_mean']*.6)/1e6
    fb=5000*(v['fallback_input_tokens_mean']*(.15*(1-cache)+.003*cache)+v['fallback_output_tokens_mean']*.6)/1e6
    ys=[(ct-v['fixed_cost_usd']-v['student_future_cost_usd']/u-fb)/ct*100 for u in xs]
    d.append(series(f'{cache:.0%} cache',xs,ys,col,'circle'))
chart(s,44,145,622,290,d,.1,1,0,90,.2,20,'Service utilization','Compute cost saved (%)',xfmt='0%')
legend(s,[('0% cache',BLUE,False),('50% cache','6291CC',False),('90% cache','A1B9D9',False)],100,447,168)
body(s,'One policy, several bills','The same quality can have\ndifferent dollar savings\nunder a different workload.',702,156,214)
body(s,'Deployment inputs','Actual instance prices,\npaid idle time and\nTeacher cache behavior.',702,311,214)

# Persist authoring model and presentation outline.
(OUT/'presentation-data.json').write_text(json.dumps(dict(width=960,height=540,slides=slides),ensure_ascii=False,indent=2)+'\n')

# Open XML package. All charts and tables are native, with literal workbooks.
A='http://schemas.openxmlformats.org/drawingml/2006/main'; P='http://schemas.openxmlformats.org/presentationml/2006/main'; R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'; C='http://schemas.openxmlformats.org/drawingml/2006/chart'
def esc(v):return escape(str(v),{'"':'&quot;'})
def emu(v):return str(round(v*12700))
def solid(c):return f'<a:solidFill><a:srgbClr val="{c}"/></a:solidFill>'
def textparas(text,size,col,bold=False,align='left'):
    return ''.join(f'<a:p><a:pPr algn="{dict(left="l",right="r",center="ctr")[align]}"><a:lnSpc><a:spcPct val="110000"/></a:lnSpc></a:pPr><a:r><a:rPr lang="en-US" sz="{round(size*100)}" b="{int(bold)}">{solid(col)}<a:latin typeface="Arial"/><a:ea typeface="PingFang SC"/></a:rPr><a:t>{esc(t)}</a:t></a:r><a:endParaRPr lang="en-US" sz="{round(size*100)}"/></a:p>' for t in text.split('\n'))
def xfrm(o):return f'<a:xfrm><a:off x="{emu(o["x"])}" y="{emu(o["y"])}"/><a:ext cx="{emu(o["w"])}" cy="{emu(o["h"])}"/></a:xfrm>'
def shape(o,i):
    if o['type']=='text':
        return f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Text {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(o)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>{textparas(o["text"],o["size"],o["color"],o["bold"],o["align"])}</p:txBody></p:sp>'
    dash='<a:prstDash val="dash"/>' if o.get('dash') else ''
    return f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Line {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(o)}<a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{emu(o["width"])}">{solid(o["color"])}{dash}</a:ln></p:spPr></p:sp>'
def frame(o,i,body,uri):
    return f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="Editable evidence {i}"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="{emu(o["x"])}" y="{emu(o["y"])}"/><a:ext cx="{emu(o["w"])}" cy="{emu(o["h"])}"/></p:xfrm><a:graphic><a:graphicData uri="{uri}">{body}</a:graphicData></a:graphic></p:graphicFrame>'
def native_table(o,i):
    rs=[]
    for ri,row in enumerate(o['rows']):
        cs=[]
        for cell in row:
            bg=INK if ri==0 else ('FFFFFF' if ri%2 else 'EDF3F0');col='FFFFFF' if ri==0 else INK
            cs.append(f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{textparas(cell,o["size"],col,ri==0)}</a:txBody><a:tcPr marL="91440" marR="91440" marT="45720" marB="45720" anchor="ctr">{solid(bg)}<a:lnL w="6350">{solid(BG)}</a:lnL><a:lnR w="6350">{solid(BG)}</a:lnR><a:lnT w="6350">{solid(BG)}</a:lnT><a:lnB w="6350">{solid(BG)}</a:lnB></a:tcPr></a:tc>')
        rs.append(f'<a:tr h="{emu(o["rowh"])}">'+''.join(cs)+'</a:tr>')
    tbl='<a:tbl><a:tblPr firstRow="1" bandRow="0"/><a:tblGrid>'+''.join(f'<a:gridCol w="{emu(w)}"/>' for w in o['widths'])+'</a:tblGrid>'+''.join(rs)+'</a:tbl>'
    return frame(o,i,tbl,A+'/table')
def chart_xml(o):
    ss=[]
    for i,s in enumerate(o['series']):
        def vals(key):
            col=openpyxl.utils.get_column_letter(i*2+(1 if key=='x' else 2))
            formula=f"'Chart data'!${col}$2:${col}${len(s[key])+1}"
            return f'<c:numRef><c:f>{formula}</c:f><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="{len(s[key])}"/>'+''.join(f'<c:pt idx="{j}"><c:v>{v:.16g}</c:v></c:pt>' for j,v in enumerate(s[key]))+'</c:numCache></c:numRef>'
        hollow=s['marker'].startswith('hollow');mark=s['marker'].replace('hollow','').lower()
        marker=f'<c:marker><c:symbol val="{mark}"/><c:size val="5"/><c:spPr>{solid(BG if hollow else s["color"])}<a:ln w="19050">{solid(s["color"])}</a:ln></c:spPr></c:marker>' if mark!='none' else '<c:marker><c:symbol val="none"/></c:marker>'
        ln=(f'<a:ln w="{emu(s["width"])}">{solid(s["color"])}'+('<a:prstDash val="dash"/>' if s['dash'] else '')+'</a:ln>') if s['width'] else '<a:ln><a:noFill/></a:ln>'
        ss.append(f'<c:ser><c:idx val="{i}"/><c:order val="{i}"/><c:tx><c:v>{esc(s["name"])}</c:v></c:tx><c:spPr>{ln}</c:spPr>{marker}<c:xVal>{vals("x")}</c:xVal><c:yVal>{vals("y")}</c:yVal><c:smooth val="0"/></c:ser>')
    def axis(dim,ident,other):
        isx=dim=='x';lab=o['xlabel'] if isx else o['ylabel'];fmt=o['xfmt'] if isx else o['yfmt'];pos='b' if isx else 'l'
        grid='' if isx else f'<c:majorGridlines><c:spPr><a:ln w="6350">{solid(GRID)}</a:ln></c:spPr></c:majorGridlines>'
        title=f'<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/>{textparas(lab,12,INK)}</c:rich></c:tx><c:overlay val="0"/></c:title>'
        return f'<c:valAx><c:axId val="{ident}"/><c:scaling><c:orientation val="minMax"/><c:max val="{o[dim+"max"]}"/><c:min val="{o[dim+"min"]}"/></c:scaling><c:delete val="0"/><c:axPos val="{pos}"/>{grid}{title}<c:numFmt formatCode="{esc(fmt)}" sourceLinked="0"/><c:majorTickMark val="none"/><c:minorTickMark val="none"/><c:tickLblPos val="low"/><c:spPr><a:ln w="6350">{solid(MUTED)}</a:ln></c:spPr><c:txPr><a:bodyPr/><a:lstStyle/>{textparas("",11,MUTED)}</c:txPr><c:crossAx val="{other}"/><c:crosses val="min"/><c:crossBetween val="midCat"/><c:majorUnit val="{o["xtick" if isx else "ytick"]}"/></c:valAx>'
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><c:chartSpace xmlns:c="{C}" xmlns:a="{A}" xmlns:r="{R}"><c:lang val="en-US"/><c:chart><c:autoTitleDeleted val="1"/><c:plotArea><c:layout/><c:scatterChart><c:scatterStyle val="lineMarker"/>'+''.join(ss)+f'<c:axId val="101"/><c:axId val="102"/></c:scatterChart>{axis("x",101,102)}{axis("y",102,101)}<c:spPr>{solid(BG)}<a:ln><a:noFill/></a:ln></c:spPr></c:plotArea><c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart><c:spPr>{solid(BG)}<a:ln><a:noFill/></a:ln></c:spPr><c:txPr><a:bodyPr/><a:lstStyle/>{textparas("",11,MUTED)}</c:txPr><c:externalData r:id="rIdWorkbook"><c:autoUpdate val="0"/></c:externalData></c:chartSpace>'
def rels(items):return '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="{i}" Type="{R}/{kind}" Target="{esc(target)}"/>' for i,kind,target in items)+'</Relationships>'
group='<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
package={}; overrides=[]
def add(path,text,ct=None):
    package[path]=text.encode() if isinstance(text,str) else text
    if ct:overrides.append((path,ct))
add('_rels/.rels',rels([('rId1','officeDocument','ppt/presentation.xml')]))
add('ppt/presentation.xml',f'<p:presentation xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rIdMaster"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rIdNotes"/></p:notesMasterIdLst><p:sldIdLst>'+''.join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1,len(slides)+1))+f'</p:sldIdLst><p:sldSz cx="{emu(960)}" cy="{emu(540)}" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>','application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml')
add('ppt/_rels/presentation.xml.rels',rels([('rIdMaster','slideMaster','slideMasters/slideMaster1.xml'),('rIdNotes','notesMaster','notesMasters/notesMaster1.xml')]+[(f'rId{i}','slide',f'slides/slide{i}.xml') for i in range(1,len(slides)+1)]))
colors=[('dk1',INK),('lt1','FFFFFF'),('dk2',MUTED),('lt2',BG),('accent1',GREEN),('accent2',BLUE),('accent3',ORANGE),('accent4',PURPLE),('accent5',GREY),('accent6',GRID),('hlink',BLUE),('folHlink',PURPLE)]
theme=f'<a:theme xmlns:a="{A}" name="CFPB research"><a:themeElements><a:clrScheme name="Research">'+''.join(f'<a:{n}><a:srgbClr val="{c}"/></a:{n}>' for n,c in colors)+'''</a:clrScheme><a:fontScheme name="Arial"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface="PingFang SC"/><a:cs typeface="Arial"/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface="PingFang SC"/><a:cs typeface="Arial"/></a:minorFont></a:fontScheme><a:fmtScheme name="Research"><a:fillStyleLst>'''+''.join(solid(BG) for _ in range(3))+'</a:fillStyleLst><a:lnStyleLst>'+''.join(f'<a:ln w="12700">{solid(GRID)}<a:prstDash val="solid"/></a:ln>' for _ in range(3))+'</a:lnStyleLst><a:effectStyleLst>'+('<a:effectStyle><a:effectLst/></a:effectStyle>'*3)+'</a:effectStyleLst><a:bgFillStyleLst>'+solid(BG)*3+'</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'
add('ppt/theme/theme1.xml',theme,'application/vnd.openxmlformats-officedocument.theme+xml')
clr='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
add('ppt/slideMasters/slideMaster1.xml',f'<p:sldMaster xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"><p:cSld><p:spTree>{group}</p:spTree></p:cSld>{clr}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rIdLayout"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>','application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml')
add('ppt/slideMasters/_rels/slideMaster1.xml.rels',rels([('rIdLayout','slideLayout','../slideLayouts/slideLayout1.xml'),('rIdTheme','theme','../theme/theme1.xml')]))
add('ppt/slideLayouts/slideLayout1.xml',f'<p:sldLayout xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}" type="blank" preserve="1"><p:cSld name="Research blank"><p:spTree>{group}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>','application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml')
add('ppt/slideLayouts/_rels/slideLayout1.xml.rels',rels([('rIdMaster','slideMaster','../slideMasters/slideMaster1.xml')]))
add('ppt/notesMasters/notesMaster1.xml',f'<p:notesMaster xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"><p:cSld><p:spTree>{group}</p:spTree></p:cSld>{clr}<p:notesStyle/></p:notesMaster>','application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml')
add('ppt/notesMasters/_rels/notesMaster1.xml.rels',rels([('rIdTheme','theme','../theme/theme1.xml')]))
chartn=0
for si,s in enumerate(slides,1):
    elements=[];sr=[('rIdLayout','slideLayout','../slideLayouts/slideLayout1.xml'),('rIdNotes','notesSlide',f'../notesSlides/notesSlide{si}.xml')]
    for i,o in enumerate(s['items'],2):
        if o['type']=='table':elements.append(native_table(o,i))
        elif o['type']=='chart':
            chartn+=1;rid=f'rIdChart{chartn}';sr.append((rid,'chart',f'../charts/chart{chartn}.xml'))
            elements.append(frame(o,i,f'<c:chart xmlns:c="{C}" xmlns:r="{R}" r:id="{rid}"/>',C))
            add(f'ppt/charts/chart{chartn}.xml',chart_xml(o),'application/vnd.openxmlformats-officedocument.drawingml.chart+xml')
            wb=openpyxl.Workbook();ws=wb.active;ws.title='Chart data'
            for j,se in enumerate(o['series']):
                ws.cell(1,j*2+1,se['name']+' / x');ws.cell(1,j*2+2,se['name']+' / y')
                for k,(x,y) in enumerate(zip(se['x'],se['y']),2):ws.cell(k,j*2+1,x);ws.cell(k,j*2+2,y)
            b=io.BytesIO();wb.save(b);add(f'ppt/embeddings/chart{chartn}.xlsx',b.getvalue())
            add(f'ppt/charts/_rels/chart{chartn}.xml.rels',rels([('rIdWorkbook','package',f'../embeddings/chart{chartn}.xlsx')]))
        else:elements.append(shape(o,i))
    add(f'ppt/slides/slide{si}.xml',f'<p:sld xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"><p:cSld name="{esc(s["title"])}"><p:bg><p:bgPr>{solid(s["bg"])}<a:effectLst/></p:bgPr></p:bg><p:spTree>{group}'+''.join(elements)+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>','application/vnd.openxmlformats-officedocument.presentationml.slide+xml')
    add(f'ppt/slides/_rels/slide{si}.xml.rels',rels(sr))
    note=f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Speaker notes"/><p:cNvSpPr/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{textparas(s["notes"],12,INK)}</p:txBody></p:sp>'
    add(f'ppt/notesSlides/notesSlide{si}.xml',f'<p:notes xmlns:a="{A}" xmlns:r="{R}" xmlns:p="{P}"><p:cSld><p:spTree>{group}{note}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>','application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml')
    add(f'ppt/notesSlides/_rels/notesSlide{si}.xml.rels',rels([('rIdMaster','notesMaster','../notesMasters/notesMaster1.xml'),('rIdSlide','slide',f'../slides/slide{si}.xml')]))
add('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="xlsx" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"/>'+''.join(f'<Override PartName="/{path}" ContentType="{ct}"/>' for path,ct in overrides)+'</Types>')
with zipfile.ZipFile(OUT/'LLM-JIT-Presentation.pptx','w',zipfile.ZIP_DEFLATED) as z:
    for name,data in package.items():z.writestr(name,data)

intro='''# LLM-JIT 演示讲解稿

这份演示把模型训练、置信度回退和部署经济性串成一个问题：积累 Teacher 标签后，什么时候值得把未来请求交给 Student？正文为第 1–13 页，建议用约 15 分钟；第 14–17 页用于答辩补充。英文幻灯片的备注中也保存了中文讲解和数据来源。

核心结论是：在 GPU $0.50/小时、服务占用率 100%、Teacher 无缓存、各模型就绪后处理 5,000 条未来请求的假设下，BGE + LR n9000、阈值 0.68 的观察准确率与 Teacher 同为 78.58%，预计计算费用节省 79.65%。这来自 1,013 条验证样本的回顾性分析，并未证明上线非劣效。

## 逐页解释

'''
chunks=[]
for i,s in enumerate(slides,1):
    title=s['title'] or 'Just-in-time distillation for text classification'
    chunks.append(f'### {i:02d} {title}\n\n'+s['notes'].split('\n\nSources:')[0]+'\n')
outro='''
## 答辩时需要区分的四个概念

- **Accuracy 和 Agreement**：前者对 CFPB 参考标签，后者对 Teacher。Teacher 有错误，所以两个目标并不一致。
- **纯 Student 和混合系统**：门控后达到 Teacher 的观察准确率，包含了 Teacher 对低置信请求的直接接管。
- **实测和推算**：训练、推理、标签、Token 和补测时间有归档；未来 5,000 条的成本和错误数量由验证分布外推。
- **回本和净收益**：回本曲线只考虑计算费用；净收益另计双方的分类错误损失。

## 关键数字速查

| 策略 | Accuracy | Macro-F1 | 5,000 条总费用 | 节省 |
|---|---:|---:|---:|---:|
| 全部 Teacher | 78.58% | 0.6833 | $0.7704 | 0% |
| BGE n9000，阈值 0.60 | 77.49% | 0.6638 | $0.1111 | 85.58% |
| BGE n9000，阈值 0.68 | 78.58% | 0.6856 | $0.1567 | 79.65% |
| Gemma3 n2000，阈值 0.73 | 77.99% | 0.6642 | $0.4830 | 37.30% |

完整证据见 [项目综合报告](../project-report.md) 和 [第二阶段成本报告](../phase-2-cost-analysis/report.md)。参考演示仅用于视觉风格，未沿用其中的 AG News、Gemini、三种请求顺序或独立门控校准协议。价格采用 2026 年 11 月 27 日快照。
'''
(OUT/'presentation-guide.md').write_text(intro+'\n'.join(chunks)+outro)
print(f'Created {len(slides)} slides, {chartn} editable charts, native tables and speaker notes in {OUT}')
