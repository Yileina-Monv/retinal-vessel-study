"""Build and execute the optional experiment notebook against the local PR26 lab."""
import os,sys,asyncio,nbformat as nb
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from pathlib import Path
from textwrap import dedent
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(dedent(s).strip()))
def code(s):cells.append(nb.v4.new_code_cell(dedent(s).strip()))
md("""
# 视网膜血管分割 · PR #26 后续实验

在同一批眼底照片上更换 U-Net 权重或推理倍率，观察出血邻近区域细血管的命中变化。默认每个数据集取两张照片，先检查流程。

**可用范围**　IDRiD 81 张，MAPLES 138 张。历史池还缺 60 张 MAPLES。本文用过原 IDRiD Test 的 27 张，全部结果限于研究复核。无需 U 盘，不启动训练，不自动上传文件。

[固定提交](https://github.com/Yileina-Monv/retinal-vessel-study/tree/eb5d91efeb36bed8b55372d8a0d4ddf570fd04b1/outputs/scale_bc_20261217)　·　[IDRiD 数据](https://zenodo.org/records/18676805)　·　[MAPLES 数据条件](https://liv4d.github.io/MAPLES-DR/en/welcome/messidor.html)
""")
md("""
## 1　找到实验目录

**本机**　从 PR26 文件夹打开本笔记本，或将 ROOT_DIR 改成含 experiment.py 的目录。分析内核需有 pandas 和 Matplotlib。模型优先使用项目的 .venv，其他位置默认用内核所在的 Python。

**已有授权的 Colab 环境**　可把 ROOT_DIR 设成已解压的 PR26 目录，实验结果写在该目录内。若运行时已能读取本人私有离线包及同名 .sha256 文件，可只设置 ARCHIVE，例如 Path('/content/drive/MyDrive/PR26-219-private.zip')。笔记本不自动挂载云盘。启用离线包模式时只在临时计算目录解压，结果也留在那里。结束会话前需自行留存结果。核对数据使用条件后再决定在哪台设备运行。
""")
code(r'''
from pathlib import Path
import hashlib, json, subprocess, sys, zipfile
import pandas as pd
from IPython.display import display

ROOT_DIR = None                   # 例如 Path(r"D:\research\PR26")
ARCHIVE = None                    # 如已解压或在本机，用默认值
WORK = Path("/content/pr26_local") if Path("/content").is_dir() else Path.cwd() / "pr26_local"

def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def unpack(private_zip, target):
    expected = Path(str(private_zip) + ".sha256").read_text(encoding="utf8").split()[0]
    if file_hash(private_zip) != expected:
        raise ValueError("压缩包 SHA-256 与清单不符")
    marker = target / "source.sha256"
    if target.exists():
        if not marker.is_file() or marker.read_text().strip() != expected:
            raise FileExistsError("请指定空的 WORK 路径，已有文件保持原样。")
    else:
        target.mkdir(parents=True)
        with zipfile.ZipFile(private_zip) as z:
            for name in z.namelist():
                if not name.startswith("PR26/") or "\\" in name or ":" in name or ".." in name.split("/"):
                    raise ValueError("归档路径异常")
                if not (target / name).resolve().is_relative_to(target.resolve()):
                    raise ValueError("归档路径越界")
            z.extractall(target)
        marker.write_text(expected)
    return target / "PR26"
''')
code('''
if ARCHIVE is not None:
    root = unpack(Path(ARCHIVE), WORK)
elif ROOT_DIR is not None:
    root = Path(ROOT_DIR).expanduser()
else:
    options = [Path.cwd(), Path.cwd()/"PR26", Path("/content/PR26")]
    root = next((d for d in options if (d/"experiment.py").is_file()), None)
if root is None or not (root/"experiment.py").is_file():
    raise FileNotFoundError("请设置 ROOT_DIR 或 ARCHIVE 后重试。")
root = root.resolve()
local_py = root.parent / ".venv/Scripts/python.exe"
python = str(local_py) if local_py.is_file() else sys.executable

def invoke(module, *args):
    task = subprocess.run([python, "-B", "-X", "utf8", str(root/module), *map(str,args)],
                          cwd=root, capture_output=True, text=True, encoding="utf8", errors="replace")
    if task.returncode:
        print((task.stdout + task.stderr)[-1800:])
        task.check_returncode()
    return task.stdout

lab = root / "available219/replay"
if (root/"SHA256SUMS.txt").exists() and not (root/"available219/audit_inputs.json").exists():
    print(invoke("rebuild.py").splitlines()[-1])
device = subprocess.check_output([python, "-c",
    "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"], text=True).strip()
print("可用设备", device, "｜", "已找到 219 张恢复数据" if (lab/"data/cohort.csv").is_file() else "请先运行离线重建")
''')
md("""
## 2　核对图像和分母

只有近区存在合格细点的照片能计算 D1。近区按 PR 的角度网格定义，排除出血本身和无效区域。下表每行对应一套数据。
""")
code('''
def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"uid":str})

cohort = read(lab/"data/cohort.csv")
assert len(cohort) == cohort.uid.nunique() == 219
counts = cohort.assign(ring_ok=cohort.ring.gt(0), eligible=cohort.n.gt(0)).groupby("domain").agg(
    照片总数=("uid","size"), 有近区=("ring_ok","sum"), 可算近区D1=("eligible","sum"), 近区细点=("n","sum"))
assert counts.loc[["IDRiD","MAPLES"]].values.tolist() == [[81,80,74,4498],[138,91,47,411]]
display(counts.rename_axis("数据集"))
''')
md("""
## 3　查阅已有基线

这里读取本机五份训练权重对 219 张图的结果。先在同一张图内平均五个分数，再对图片求均值。优先显示当前目录已复算的结果，只有离线包未运行基线时才显示 recorded219 的快照。

D1 允许命中中心点或其上下左右邻点。每张图用真值限定近区误报预算为每千像素 15 个。远区召回和全图 Dice 均使用固定 0.5 阈值。**单位为百分点**，正数表示 1.5× 高于 1×。区间来自按图配对的 20,000 次重采样。
""")
code('''
source = lab if (lab/"results/panel.csv").is_file() else root/"recorded219"
print("基线来源", source.relative_to(root).as_posix() + "/results/panel.csv")
panel = read(source/"results/panel.csv")
base = panel.query("tag=='avg' and series=='all' and unit=='pp'").set_index(["metric","domain"])
metrics = ["D1", "far_recall", "dice"]
datasets = ["IDRiD", "MAPLES"]
base = base.loc[[(m,d) for m in metrics for d in datasets], ["images","right","left","mean","lo","hi"]]
assert list(base.images) == [74,47,81,138,81,138]
assert ((base.left-base.right-base["mean"]).abs()<1e-7).all()
assert (base.lo.le(base["mean"]) & base["mean"].le(base.hi)).all()
table = base.rename(columns={"images":"图数","right":"1× (%)","left":"1.5× (%)","mean":"差值","lo":"下限","hi":"上限"})
display(table.rename_axis(["指标","数据集"]).round(2))
''')
code('''
import matplotlib.pyplot as plt
from matplotlib import font_manager
from io import BytesIO
from IPython.display import Image

cn = any(f.name == "Microsoft YaHei" for f in font_manager.fontManager.ttflist)
labels = ["近区细点 D1","远区召回","全图 Dice"] if cn else ["Near D1","Far recall","Dice"]
title = "五份训练权重的逐图配对结果" if cn else "Paired changes across five trained models"
xlabel = "1.5× 相对 1× 的变化（百分点），线段表示 95% 配对重采样区间" if cn else "1.5× minus 1× (percentage points), 95% paired bootstrap interval"
with plt.rc_context({"font.family":"Microsoft YaHei" if cn else "DejaVu Sans",
                     "axes.unicode_minus":False, "font.size":10, "text.color":"#203349"}):
    fig, ax = plt.subplots(figsize=(8.7,3.9), layout="constrained")
    ys = [7,6,4,3,1,0]
    for j, ((m,d),r) in enumerate(base.iterrows()):
        x,y = r["mean"], ys[j]
        color = "#1858A3" if d=="IDRiD" else "#9B4C1C"
        ax.errorbar(x,y,xerr=[[x-r.lo],[r.hi-x]],fmt="o" if d=="IDRiD" else "s",
                    markersize=6,capsize=4,lw=1.8,color=color,markerfacecolor=color if d=="IDRiD" else "white")
        ax.text(r.hi+0.52 if x>=0 else r.lo-0.52,y,f"{x:+.2f}",va="center",
                ha="left" if x>=0 else "right",fontweight="bold",color=color)
    ax.set_yticks(ys,[f"{labels[j//2]}   {d}   n={int(base.iloc[j].images)}" for j,(_,d) in enumerate(base.index)])
    ax.set_xlim(min(-9,base.lo.min()-3.8),max(21,base.hi.max()+4.5))
    ax.axvline(0,color="#526377",lw=1)
    ax.grid(axis="x",color="#e1e6ec",lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=8)
    ax.set_ylim(-.8,7.8)
    ax.set_title(title,loc="left",pad=14,fontsize=14,weight="bold")
    ax.set_xlabel(xlabel,labelpad=8)
    stream = BytesIO()
    fig.savefig(stream,format="png",dpi=112,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    display(Image(data=stream.getvalue(),width=850))
''')
md("""
两域的近区细点召回均有提高，但固定阈值下的远区召回均下降。MAPLES 子集的全图 Dice 也下降。用新方法做对照时，可以同时保留这三个指标。缺失的 60 张照片可能改变 MAPLES 的均值，不能由本子集推回原队列。

## 4　修改参数并试跑

- **权重**　I27、I28、I29 来自 IDRiD，M27、M28 来自 MAPLES。F0 是 FIVES 初始权重。取多份时输出逐模型结果和同图分数均值。
- **倍率**　第一项为参照，建议保留 1×。默认使用 1× 与 1.5×。
- **图像**　默认按固定顺序取各域两张合格图。设 UIDS 为匿名编号列表即可指定个案，或将 ALL_IMAGES 改成 True 跑选定域全部图。不要同时启用两者。
- **输出**　每次新建实验目录，保存配置、脚本、逐图分数和汇总。启用 SAVE_MAPS 后，每张图每份权重每个倍率会多占约 4 MiB。
""")
code('''
TAGS = ["I27"]
SCALES = [1, 1.5]
DOMAINS = ["IDRiD", "MAPLES"]
PER_DOMAIN = 2
UIDS = []                   # 从 cohort.uid 中选择匿名编号
ALL_IMAGES = False
SAVE_MAPS = False
DEVICE = device             # 可指定 "cpu" 或 "cuda"
''')
code('''
from datetime import datetime
assert not (UIDS and ALL_IMAGES)
pick = ["--uids", *UIDS] if UIDS else (["--all"] if ALL_IMAGES else ["--per-domain", PER_DOMAIN])
name = datetime.now().strftime("lab_%Y%m%d_%H%M%S_%f")
args = ["--name",name,"--tags",*TAGS,"--scales",*SCALES,"--domains",*DOMAINS,"--device",DEVICE,*pick]
if SAVE_MAPS:
    args.append("--save-maps")
log = invoke("experiment.py", *args)
run = root/"experiments"/name
info = json.loads((run/"run.json").read_text(encoding="utf8"))
assert info["status"]=="complete" and info["args"]["tags"]==TAGS
print("本轮目录",run.relative_to(root).as_posix())
print("本轮照片",len(info["uids"]),"张 ｜ 设备",info["hardware"],"｜ 不代表完整基线")
''')
md("""
## 5　检查本轮结果

确认图数、权重和倍率组合无遗漏，并逐图核对误报预算。多份权重时下表显示同图平均分，逐份结果保存在 summary.csv。无合格细点的图在 D1 中保持缺失。
""")
code('''
scores = read(run/"per_image.csv")
summary = read(run/"summary.csv")
assert len(scores) == len(info["uids"])*len(TAGS)*len(SCALES)
assert not scores.duplicated(["uid","tag","scale"]).any()
assert (1000*scores.used_fp <= 15*scores.ring).all()
view = summary[(summary.weights=="+".join(TAGS)) & summary.metric.isin(metrics)]
view = view[["domain","metric","scale","images","value_pct","delta_pp"]]
display(view.rename(columns={"domain":"数据集","metric":"指标","scale":"倍率","images":"图数",
                             "value_pct":"当前值 (%)","delta_pp":"相对首倍率 (百分点)"}).round(2).head(24).reset_index(drop=True))
''')
md("""
## 下一步

只改一个因素后重新运行第 4、5 节。对比实验应使用相同匿名编号、权重和评分规则。若要换推理方法，可在实验目录里复制 experiment.py，修改副本的 predict_one，并在 invoke 调用中换成副本文件名。模型前向只接收 RGB，不能使用标注调参后再把这批照片当独立测试集。

**保密提示**　逐图编号、局部图、概率图和原始资料留在个人授权环境。保存或分享笔记本之前，请检查自己的输出是否含个案信息。
""")
notebook=nb.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
nb.validate(notebook)
client=NotebookClient(notebook,timeout=900,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
if sys.platform=='win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
asyncio.run(client.async_execute())
nb.validate(notebook)
for cell in notebook.cells:
    if cell.cell_type=='code':
        assert cell.execution_count is not None and not any(q.output_type=='error' for q in cell.outputs)
        cell.metadata.pop('execution',None)
        for q in cell.outputs:
            if q.output_type=='stream':print(q.text[:400])
            if 'image/png' in q.get('data',{}):
                import base64
                (ROOT/'.tools/nbplot.png').write_bytes(base64.b64decode(q.data['image/png']))
out=ROOT/'实验入口.ipynb'
nb.write(notebook,out)
view=nb.read(out,as_version=4)
nb.validate(view)
html,_=HTMLExporter(template_name="lab").from_notebook_node(view)
(ROOT/'.tools/lab-preview.html').write_text(html,encoding='utf8')
print('PASS notebook',len(cells),'cells,',sum(1 for c in cells if c.cell_type=='code'),'code cells.')
