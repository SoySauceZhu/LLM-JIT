"""Update the tracked Validation presentation with the frozen Test results.

Read the original PPTX and its shared layout from the historical deck commit so
rebuilding is repeatable and preserves the original editable chart workbooks.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/presentation"
TEST = ROOT / "result/test-final"
TRANSCRIPT = OUT / "english-transcript.md"
BASE_REVISION = "80d5670"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
BG, INK, MUTED, GREEN, BLUE = "F7FAF7", "16343F", "4D6874", "00877B", "225DB0"
for prefix, uri in (("a", A), ("p", P), ("r", R)):
    ET.register_namespace(prefix, uri)


def name(ns, local):
    return f"{{{ns}}}{local}"


def sub(node, ns, local, attrs=None):
    return ET.SubElement(node, name(ns, local), attrs or {})


def base_file(filename):
    return subprocess.check_output(
        ["git", "show", f"{BASE_REVISION}:result/presentation/{filename}"], cwd=ROOT
    )


def records(filename, horizon=None):
    with (TEST / filename).open(newline="") as f:
        return [r for r in csv.DictReader(f) if horizon is None or r["horizon"] == str(horizon)]


def display(key):
    return {"teacher": "Always Teacher", "gemma_quality": "Gemma3 .96",
            "bge_cost": "BGE + LR .60", "bge_balanced": "BGE + LR .68"}[key]


def bars_text(slide, content, x, y, w, h, size=18, color=INK, bold=False):
    slide["items"].append(dict(type="text", text=content, x=x, y=y, w=w, h=h,
                               size=size, color=color, bold=bold, align="left"))


def slide(title, kicker, number, notes, sources, foot):
    # Match the theme and frame of the existing presentation.
    s = dict(title=title, notes=f"{notes}\n\nSources: {sources}", items=[], bg=BG)
    bars_text(s, kicker.upper(), 44, 24, 870, 20, 10, GREEN, True)
    bars_text(s, title, 44, 55, 872, 67, 29, INK, True)
    s["items"].append(dict(type="line", x=44, y=510, w=872, h=0, color="CFDDDA", width=1, dash=False))
    bars_text(s, "LLM-JIT  /  CFPB CLASSIFICATION", 44, 519, 650, 12, 8, MUTED)
    bars_text(s, f"{number:02d}", 875, 519, 40, 12, 8, MUTED)
    s["items"][-1]["align"] = "right"
    bars_text(s, foot, 44, 476, 872, 30, 10, MUTED)
    return s


def figure(s, filename, alt, y, width=864):
    path = TEST / "figures" / filename
    w, h = struct.unpack(">II", path.read_bytes()[16:24])
    s["items"].append(dict(type="image", path=str(path.relative_to(ROOT)), alt=alt,
                           x=(960 - width) / 2, y=y, w=width, h=width*h/w))


def build_pricing_slide():
    s = slide("GPU hourly rate and Teacher token pricing", "Cost assumptions", 6,
        "实验在 NVIDIA Quadro RTX 6000（Turing、24 GB）上测量用时。我们按同型号单卡整机报价给用时定价。"
        "centron 的 GPU 为 €0.2764/h，加 8 vCPU（8 × €0.0023）、32 GB RAM（32 × €0.0026）"
        "和 640 GB SSD（640 × €0.00007），合计 €0.4228/h。按 ECB 2026-11-27 的汇率 1.0957 美元/欧元，"
        "折算为税前 $0.4633/h，向上取整到 $0.50/h 作为主场景。Akamai 同型号和配置的 $1.50/h 用于高价情景。"
        "GPU 报价核对于 2026-11-29。用实测占用秒数乘小时价并除以 3,600 得到 GPU 成本。"
        "这是实例占用时间分摊，centron 按已启动的整小时计费，实际预算要再核对计费规则和空闲时间。"
        "Teacher 按归档 token 用量（含重试）计费，输入不计缓存。",
        "NVIDIA Quadro RTX 6000 specification: https://www.nvidia.com/en-eu/products/workstations/quadro/rtx-6000/\n"
        "centron Cloud GPU Pricing: https://www.centron.de/en/pricing/gpu\n"
        "Akamai Cloud compute plans: https://techdocs.akamai.com/cloud-computing/docs/compute-instance-plan-types\n"
        "ECB EUR/USD reference rate: https://www.ecb.europa.eu/stats/exchange/eurofxref/shared/pdf/2026/11/20261127.pdf\n"
        "Teacher rate snapshot: https://www.siliconflow.com/pricing (2026-11-27). result/phase-2-cost-analysis/report.md.",
        "GPU quotes checked Nov 29, 2026. ECB exchange rate from Nov 27 ($1.0957 per euro). Supplier links in speaker notes.")
    bars_text(s, "GPU cost = occupied seconds × hourly rate / 3,600", 44, 119, 872, 34, 23, GREEN, True)
    s["items"].append(dict(type="line", x=44, y=168, w=872, h=0, color="CFDDDA", width=1, dash=False))
    bars_text(s, "Main cost assumptions", 44, 190, 395, 27, 20, INK, True)
    bars_text(s, "$0.50 per single-GPU instance hour\n100% service utilization", 44, 228, 395, 57, 19, INK, True)
    bars_text(s, "Teacher: $0.15 input and $0.60 output\nper million tokens. Includes retry tokens\nand assumes no input cache.", 44, 310, 395, 80, 17, MUTED)
    bars_text(s, "5,000 requests per ready Student", 44, 423, 395, 29, 17, MUTED)
    bars_text(s, "Same-GPU cloud quotes", 482, 190, 434, 27, 20, INK, True)
    bars_text(s, "Quadro RTX 6000 (Turing, 24 GB)\n8 vCPU, 32 GB RAM, 640 GB SSD", 482, 228, 434, 51, 17, MUTED)
    bars_text(s, "centron   €0.2764 GPU + €0.1464 host / hour", 482, 294, 434, 25, 17, INK)
    bars_text(s, "≈ $0.46 before tax, rounded up to $0.50", 482, 330, 434, 29, 18, GREEN, True)
    bars_text(s, "Akamai   $1.50 / hour (high-price case)", 482, 399, 434, 29, 17, INK)
    return s


def build_test_slides(metrics, costs, intervals, benefits):
    ids = ("teacher", "gemma_quality", "bge_cost", "bge_balanced")
    lr = metrics["bge_balanced"]
    gemma = metrics["gemma_quality"]
    t = metrics["teacher"]
    delta = (float(lr["accuracy"]) - float(t["accuracy"])) * 100
    lr_ci = intervals["bge_balanced"]
    ci = f'{float(lr_ci["ci_low"])*100:+.2f} to {float(lr_ci["ci_high"])*100:+.2f} pp'
    def acc(row):
        return f'{float(row["accuracy"]):.2%}'
    def money(row):
        return f'${float(row["total_cost_usd"]):.4f}'

    s12 = slide("Frozen policies on the November–December Test", "Held-out evaluation", 12,
        "10 月 Validation 选定两个 Student 和三档门控后，固定 Gemma3 n1000、阈值 0.96，"
        "以及 BGE+LR n9000、阈值 0.60 与 0.68。11–12 月的 2,024 条 Test 按时间留出。"
        "两份模型各推理三遍，第 0 遍用于质量，三遍用于计时。Teacher 使用已归档输出。"
        f"纯 BGE+LR 与纯 Gemma3 的准确率分别为 {acc(metrics['bge_pure'])} 和 {acc(metrics['gemma_pure'])}。"
        "跨月份看，Teacher 和三个门控方案的准确率点估计均上升，Macro-F1 均下降。",
        "result/test-final/report.md §§2–5; validation_comparison.csv; protocol.json",
        "October Validation selected the policies. Test used the same checkpoints and gates on 2,024 later requests.")
    figure(s12, "01_validation_vs_test.png", "Validation vs Test accuracy, Macro-F1 and Teacher agreement", 119)
    bars_text(s12, f"Pure Students on Test: BGE + LR {acc(metrics['bge_pure'])}  ·  Gemma3 {acc(metrics['gemma_pure'])}",
              44, 412, 872, 25, 19, INK, True)
    bars_text(s12, "Accuracy rose for all three gated policies, while Macro-F1 fell.", 44, 445, 872, 21, 15, MUTED)

    s13 = slide("BGE + LR .68 saves 79% at 5,000 requests", "Test quality and projected cost", 13,
        f"最终 Test 中，Teacher 准确率 {acc(t)}。BGE+LR 门控 0.68 为 {acc(lr)}，"
        f"差 {delta:+.2f} 个百分点，配对 Bootstrap 95% 区间为 {ci}。"
        "Gemma 门控最接近 Teacher，但 76.33% 请求由 Teacher 完成，在 5,000 条时预计费用比 Teacher 高 1.84%。"
        "两档 BGE+LR 均有显著的账面成本下降。图中纵轴使用实测 Test 准确率，横轴把 Test 的计时、Token 和路由外推到 5,000 条。",
        "result/test-final/report.md §§4,6; costs.csv; bootstrap_intervals.csv",
        "Includes fixed deployment cost. Projected on the Test request mix at $0.50/GPU hour, 100% utilization and no input cache.")
    figure(s13, "03_cost_accuracy_and_components.png", "Cost vs accuracy and cost components at 5,000 future requests", 116, 852)
    bars_text(s13, f"BGE + LR .68  {acc(lr)} / {money(costs['bge_balanced'])}     |     Teacher  {acc(t)} / {money(costs['teacher'])}",
              44, 437, 872, 28, 19, INK, True)

    s14 = slide("BGE + LR pays back after 23–25 requests", "Compute payback after readiness", 14,
        "回本请求数从 Student 就绪后开始，按固定费用除以每条边际节省并向上取整。"
        "BGE+LR 两档分别需要 23 和 25 条，Gemma3 需要 6,041 条。"
        "示例中，同一热点方案每秒实际完成 50 条适用请求，对应 BGE+LR 约 0.46–0.50 秒。"
        "这个换算从就绪后起算，实际吞吐还受到批处理、硬件容量和 Teacher 回退影响。"
        "积累训练样本与训练上线耗时应加在前面。右图将分类错误损失计入净收益。"
        "沿用计时与回退，仅将 GPU 价格改为 $1.50/h 时，BGE+LR 0.68 在 5,000 条下仍估计节省 76.22%，75 条回本。"
        "主图按占用时间分摊，实际账单还应考虑云厂商的整小时计费和空闲时间。",
        "result/test-final/report.md §§6–8; costs.csv; net_benefit.csv; timing.csv",
        "Example: 50 completed eligible requests/s gives 0.46–0.50 s for LR after readiness.\n"
        "Payback prorates occupied GPU time. Actual bills depend on hourly billing and idle time.")
    for x, key, color in ((44, "bge_cost", BLUE), (344, "bge_balanced", BLUE), (644, "gemma_quality", GREEN)):
        n = int(costs[key]["break_even_requests"])
        bars_text(s14, f"{n:,}  ·  {display(key)}", x, 106, 272, 31, 20, color, True)
    figure(s14, "04_payback_and_error_loss.png", "Payback curves and net benefit by assumed loss per error", 147, 848)

    s15 = slide("Test results for deployment decisions", "Fixed policies and error costs", 15,
        "用相同口径比较 Teacher 和三项冻结策略。Gemma3 的准确率差最小，但在这一请求量下没有计算费用优势。"
        "错误损失取每次 0.01 美元时，BGE+LR 0.68 相对 Teacher 的净收益点估计为 0.276 美元，"
        "高于 0.60 的 0.055 美元。两档 LR 的点估计在每次错误约 0.0019 美元时相交。"
        "上线前测量的是实际热点吞吐、Teacher 回退延迟、GPU 占用率和错误损失；这些量决定计算费用优势是否转化为业务收益。",
        "result/test-final/report.md §§4,6–8; metrics.csv; costs.csv; net_benefit.csv; bootstrap_intervals.csv",
        "Accuracy compares with CFPB labels. The LR .68 accuracy gap is −0.69 pp (paired 95% CI: −1.68 to +0.30 pp).")
    rows = [["Frozen policy", "Test accuracy", "Macro-F1", "5,000 cost", "Payback"]]
    for k in ids:
        c = costs[k]
        n = f'{int(c["break_even_requests"]):,}' if c["break_even_requests"] else "—"
        rows.append([display(k), acc(metrics[k]), f'{float(metrics[k]["macro_f1"]):.4f}', money(c), n])
    s15["items"].append(dict(type="table", x=44, y=132, w=872, h=190,
                             widths=[248, 164, 145, 172, 143], rowh=38, rows=rows, size=16))
    bars_text(s15, "At $0.01 per error, LR .68 has the larger modeled net benefit", 44, 351, 872, 32, 23, GREEN, True)
    bars_text(s15, f"${float(benefits['bge_balanced']['net_benefit_usd']):.3f} for LR .68 vs "
              f"${float(benefits['bge_cost']['net_benefit_usd']):.3f} for LR .60, relative to Teacher.",
              44, 395, 872, 23, 17, MUTED)
    bars_text(s15, "For deployment, measure hotspot throughput, paid GPU time and error losses.", 44, 431, 872, 24, 16, MUTED)

    additional = int(lr["fallback_count"]) - int(metrics["bge_cost"]["fallback_count"])
    gain = int(lr["correct"]) - int(metrics["bge_cost"]["correct"])
    s20 = slide("What Teacher fallback changes on Test", "Backup / error analysis", 20,
        f"LR 阈值从 0.60 提到 0.68 后，多回退 {additional} 条。其中 26 条修复 Student 错误，"
        f"15 条覆盖 Student 原来的正确答案，净增 {gain} 条正确分类。"
        "五类 F1 中，B 类表现最弱。类别指标和混淆矩阵可用于评估不同类型错误的损失。",
        "result/test-final/report.md §5; class_metrics.csv; confusion_matrices.csv; metrics.csv",
        "The fallback bars compare each gated policy with its own pure Student. Class F1 uses the CFPB reference labels.")
    figure(s20, "02_class_quality_and_fallback_errors.png", "Test class F1 and errors corrected or introduced by fallback", 121, 856)
    bars_text(s20, f"LR .60 → .68: {additional} additional Teacher calls and {gain} more correct classifications",
              44, 445, 872, 25, 18, INK, True)
    return {12: s12, 13: s13, 18: s14, 19: s15, 20: s20}


def paragraph(node, text, size, color, bold=False, align="left"):
    p = sub(node, A, "p")
    props = sub(p, A, "pPr", {"algn": {"left": "l", "right": "r", "center": "ctr"}[align]})
    sub(sub(props, A, "lnSpc"), A, "spcPct", {"val": "110000"})
    run = sub(p, A, "r")
    style = sub(run, A, "rPr", {"lang": "en-US", "sz": str(round(size * 100)), "b": str(int(bold))})
    sub(sub(style, A, "solidFill"), A, "srgbClr", {"val": color})
    sub(style, A, "latin", {"typeface": "Arial"})
    sub(style, A, "ea", {"typeface": "PingFang SC"})
    sub(run, A, "t").text = text


def emu(v):
    return str(round(v * 12700))


def geometry(node, ns, item):
    tr = sub(node, ns, "xfrm")
    sub(tr, A, "off", {"x": emu(item["x"]), "y": emu(item["y"])})
    sub(tr, A, "ext", {"cx": emu(item["w"]), "cy": emu(item["h"])})


def to_shape(tree, item, index):
    kind = item["type"]
    if kind in ("text", "line"):
        shape = sub(tree, P, "sp")
        nv = sub(shape, P, "nvSpPr")
        sub(nv, P, "cNvPr", {"id": str(index), "name": f"{kind.title()} {index}"})
        sub(nv, P, "cNvSpPr", {"txBox": "1"} if kind == "text" else {})
        sub(nv, P, "nvPr")
        props = sub(shape, P, "spPr")
        geometry(props, A, item)
        sub(sub(props, A, "prstGeom", {"prst": "rect" if kind == "text" else "line"}), A, "avLst")
        if kind == "text":
            sub(props, A, "noFill")
            sub(sub(props, A, "ln"), A, "noFill")
            body = sub(shape, P, "txBody")
            sub(sub(body, A, "bodyPr", {"wrap": "square", **{f"{side}Ins": "0" for side in "lrtb"}}), A, "noAutofit")
            sub(body, A, "lstStyle")
            for txt in item["text"].splitlines():
                paragraph(body, txt, item["size"], item["color"], item["bold"], item["align"])
        else:
            style = sub(props, A, "ln", {"w": emu(item["width"])})
            sub(sub(style, A, "solidFill"), A, "srgbClr", {"val": item["color"]})
    elif kind == "image":
        pic = sub(tree, P, "pic")
        nv = sub(pic, P, "nvPicPr")
        sub(nv, P, "cNvPr", {"id": str(index), "name": f"Figure {index}", "descr": item["alt"]})
        sub(sub(nv, P, "cNvPicPr"), A, "picLocks", {"noChangeAspect": "1"})
        sub(nv, P, "nvPr")
        fill = sub(pic, P, "blipFill")
        sub(fill, A, "blip", {name(R, "embed"): f"rIdFigure{index}"})
        sub(sub(fill, A, "stretch"), A, "fillRect")
        props = sub(pic, P, "spPr")
        geometry(props, A, item)
        sub(sub(props, A, "prstGeom", {"prst": "rect"}), A, "avLst")
    elif kind == "table":
        frame = sub(tree, P, "graphicFrame")
        nv = sub(frame, P, "nvGraphicFramePr")
        sub(nv, P, "cNvPr", {"id": str(index), "name": "Frozen policy results"})
        sub(nv, P, "cNvGraphicFramePr")
        sub(nv, P, "nvPr")
        geometry(frame, P, item)
        graphic_data = sub(sub(frame, A, "graphic"), A, "graphicData", {"uri": A + "/table"})
        table = sub(graphic_data, A, "tbl")
        sub(table, A, "tblPr", {"firstRow": "1"})
        grid = sub(table, A, "tblGrid")
        for width in item["widths"]:
            sub(grid, A, "gridCol", {"w": emu(width)})
        for ri, values in enumerate(item["rows"]):
            row = sub(table, A, "tr", {"h": emu(item["rowh"])})
            for value in values:
                cell = sub(row, A, "tc")
                tx = sub(cell, A, "txBody")
                sub(tx, A, "bodyPr")
                sub(tx, A, "lstStyle")
                paragraph(tx, value, item["size"], INK if ri else "FFFFFF", not ri)
                props = sub(cell, A, "tcPr", {"marL": "91440", "marR": "91440", "marT": "45720", "marB": "45720", "anchor": "ctr"})
                sub(sub(props, A, "solidFill"), A, "srgbClr", {"val": INK if not ri else "EDF3F0" if ri % 2 == 0 else "FFFFFF"})
    else:
        raise ValueError(kind)


def notes_part(root, text):
    body = root.find(f".//{name(P, 'txBody')}")
    for p in body.findall(name(A, "p")):
        body.remove(p)
    for value in text.splitlines():
        paragraph(body, value, 12, INK)


def load_transcript():
    text = TRANSCRIPT.read_text(encoding="utf-8")
    headings = list(re.finditer(r"^## (\d{2}) · (\d+:[0-5]\d) — .+$", text, re.MULTILINE))
    if [int(m[1]) for m in headings] != list(range(1, 16)):
        raise ValueError("English transcript must cover main slides 01–15 in order")
    scripts = []
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        speech = text[heading.end():end].strip()
        if not speech:
            raise ValueError(f"Missing speech for slide {heading[1]}")
        scripts.append((heading[2], speech))
    return scripts


def order_table_borders(slide_xml):
    """Put legacy table borders before fills as required by ECMA-376."""
    border_tags = {name(A, side) for side in ("lnL", "lnR", "lnT", "lnB", "lnTlToBr", "lnBlToTr")}
    changed = False
    for props in slide_xml.iter(name(A, "tcPr")):
        children = list(props)
        ordered = sorted(children, key=lambda child: child.tag not in border_tags)
        if children != ordered:
            props[:] = ordered
            changed = True
    return changed


def write_pptx(deck, new_slides, old_updates, order, scripts):
    ET.register_namespace("", PKG)
    with ZipFile(io.BytesIO(base_file("LLM-JIT-Presentation.pptx"))) as z:
        parts = {n: z.read(n) for n in z.namelist()}

    def parse(n):
        return ET.fromstring(parts[n])

    def put(n, node):
        parts[n] = ET.tostring(node, encoding="utf-8", xml_declaration=True)

    slide_xml = parts["ppt/slides/slide12.xml"]
    rel_xml = parts["ppt/slides/_rels/slide12.xml.rels"]
    note_xml = parts["ppt/notesSlides/notesSlide12.xml"]
    note_rel_xml = parts["ppt/notesSlides/_rels/notesSlide12.xml.rels"]
    content_types = parse("[Content_Types].xml")
    content_types.insert(0, ET.Element(name(CT, "Default"), {"Extension": "png", "ContentType": "image/png"}))

    def relation(node, rid, kind, target):
        sub(node, PKG, "Relationship", {"Id": rid, "Type": f"{R}/{kind}", "Target": target})

    for index, edited in new_slides.items():
        node, rel = ET.fromstring(slide_xml), ET.fromstring(rel_xml)
        csld = node.find(name(P, "cSld"))
        csld.set("name", edited["title"])
        tree = csld.find(name(P, "spTree"))
        for child in list(tree)[2:]:
            tree.remove(child)
        for i, item in enumerate(edited["items"], 2):
            to_shape(tree, item, i)
            if item["type"] == "image":
                source = Path(item["path"])
                parts[f"ppt/media/{source.name}"] = (ROOT / source).read_bytes()
                relation(rel, f"rIdFigure{i}", "image", f"../media/{source.name}")
        for elem in rel:
            if elem.get("Id") == "rIdNotes":
                elem.set("Target", f"../notesSlides/notesSlide{index}.xml")
        note, nr = ET.fromstring(note_xml), ET.fromstring(note_rel_xml)
        notes_part(note, edited["notes"])
        for elem in nr:
            if elem.get("Id") == "rIdSlide":
                elem.set("Target", f"../slides/slide{index}.xml")
        slide_path, notes_path = f"ppt/slides/slide{index}.xml", f"ppt/notesSlides/notesSlide{index}.xml"
        put(slide_path, node)
        put(notes_path, note)
        put(f"ppt/slides/_rels/slide{index}.xml.rels", rel)
        put(f"ppt/notesSlides/_rels/notesSlide{index}.xml.rels", nr)
        if index > 17:
            for path, kind in ((slide_path, "slide"), (notes_path, "notesSlide")):
                sub(content_types, CT, "Override", {"PartName": "/" + path,
                       "ContentType": f"application/vnd.openxmlformats-officedocument.presentationml.{kind}+xml"})

    for i, replacements in old_updates.items():
        p = f"ppt/slides/slide{i}.xml"
        node = parse(p)
        for text_node in node.iter(name(A, "t")):
            text_node.text = replacements.get(text_node.text, text_node.text)
        node.find(name(P, "cSld")).set("name", deck[i-1]["title"])
        put(p, node)
        p = f"ppt/notesSlides/notesSlide{i}.xml"
        node = parse(p)
        notes_part(node, deck[i-1]["notes"])
        put(p, node)

    for number, (i, (timecode, speech)) in enumerate(zip(order[:len(scripts)], scripts, strict=True), 1):
        reference = (new_slides[i] if i in new_slides else deck[i-1])["notes"]
        note_path = f"ppt/notesSlides/notesSlide{i}.xml"
        note = parse(note_path)
        notes_part(note, f"English talk script · Slide {number:02d} · {timecode}\n\n{speech}"
                         f"\n\nReference notes and sources\n\n{reference}")
        put(note_path, note)

    for i in order:
        slide_path = f"ppt/slides/slide{i}.xml"
        slide_xml = parse(slide_path)
        if order_table_borders(slide_xml):
            put(slide_path, slide_xml)

    presentation = parse("ppt/presentation.xml")
    ids = presentation.find(name(P, "sldIdLst"))
    ids.clear()
    rel = parse("ppt/_rels/presentation.xml.rels")
    for i in order:
        sub(ids, P, "sldId", {"id": str(255+i), name(R, "id"): f"rId{i}"})
        if i > 17:
            relation(rel, f"rId{i}", "slide", f"slides/slide{i}.xml")
    put("ppt/presentation.xml", presentation)
    put("ppt/_rels/presentation.xml.rels", rel)
    ET.register_namespace("", CT)
    put("[Content_Types].xml", content_types)
    path = OUT / "LLM-JIT-Presentation.pptx"
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for n, data in parts.items():
            z.writestr(n, data)
    temp.replace(path)


def main():
    metrics = {r["policy_id"]: r for r in records("metrics.csv")}
    costs = {r["policy_id"]: r for r in records("costs.csv", 5000)}
    intervals = {r["policy_id"]: r for r in records("bootstrap_intervals.csv") if r["metric"] == "accuracy_minus_teacher"}
    benefits = {r["policy_id"]: r for r in records("net_benefit.csv", 5000) if float(r["error_cost_usd"]) == .01}
    original = json.loads(base_file("presentation-data.json"))
    deck = original["slides"]
    new_slides = {6: build_pricing_slide(), **build_test_slides(metrics, costs, intervals, benefits)}
    order = [*range(1, 14), 18, 19, *range(14, 18), 20]
    updates = {
        2: {"Student test still pending": "Frozen-policy evaluation"},
        9: {"COMPILE TIMING AND PAYBACK": "VALIDATION / TRAINING TIMING AND PAYBACK"},
        10: {"COST AND ACCURACY AT 5,000 REQUESTS": "VALIDATION / COST AND ACCURACY AT 5,000 REQUESTS",
             "BGE with fallback matches observed Teacher accuracy": "BGE .68 matches Teacher accuracy on Validation"},
        11: {"BUSINESS LOSS AND NET BENEFIT": "VALIDATION / BUSINESS LOSS AND NET BENEFIT",
             "Error losses change the preferred threshold": "Validation suggests a trade-off in error costs"}
    }
    notes_updates = {
        1: ("但门控阈值仍需要独立验证", "两档 LR 门控在最终 Test 的成本外推中仍有明显优势"),
        2: ("11 至 12 月的 2,024 条 Test 尚未用于最终 Student 评估。", "11 至 12 月的 2,024 条 Test 用于最终评价，使用事先固定的 Student 和门控阈值。"),
    }
    for i in range(14, 18):
        updates[i] = {f"{i:02d}": f"{i+2:02d}"}
    for i, edits in updates.items():
        s = deck[i-1]
        s["title"] = edits.get(s["title"], s["title"])
        for item in s["items"]:
            if item["type"] == "text":
                item["text"] = edits.get(item["text"], item["text"])
            elif item["type"] == "table":
                item["rows"] = [[edits.get(value, value) for value in row] for row in item["rows"]]
    for i, (old, new) in notes_updates.items():
        deck[i-1]["notes"] = deck[i-1]["notes"].replace(old, new)
        updates.setdefault(i, {})
    deck[10]["notes"] = deck[10]["notes"].replace("答对 3 条。", "答对 3 条。最终 Test 上，Gemma 门控比 Teacher 少判对 4 条，见第 13–15 页。")
    write_pptx(deck, new_slides, updates, order, load_transcript())

    shown = [new_slides[i] if i in new_slides else deck[i-1] for i in order]
    core = "最终 Test 中，BGE+LR n9000 的 0.68 门控准确率为 78.75%，Teacher 为 79.45%。以 Test 请求分布外推 5,000 条时，预计计算费用节省 79.19%，Student 就绪后约 25 条回本。0.60 门控预计节省 85.67%，23 条回本。"
    scope = "正文 15 页。英文逐字稿以约 9 分 30 秒为目标。第 16–20 页用于答辩补充。"
    labels = ("teacher", "bge_cost", "bge_balanced", "gemma_quality")
    quick = [f'{display(k)}  ·  Accuracy {float(metrics[k]["accuracy"]):.2%}  ·  F1 {float(metrics[k]["macro_f1"]):.4f}  ·  ${float(costs[k]["total_cost_usd"]):.4f}' for k in labels]
    data = {**original, "slides": shown, "guide": {"scope": scope, "summary": core, "key_numbers": "\n".join(quick)}}
    (OUT / "presentation-data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    sections = [f'### {i:02d} {s["title"] or "Just-in-time distillation for text classification"}\n\n' +
                s["notes"].split("\n\nSources:")[0] for i, s in enumerate(shown, 1)]
    guide = ["# LLM-JIT 演示讲解稿", scope, core, "## 逐页解释", *sections,
             "## 关键数字", "\n".join(f"- {r}" for r in quick),
             "完整数据见[最终 Test 报告](../test-final/report.md)与[第二阶段成本报告](../phase-2-cost-analysis/report.md)。"]
    (OUT / "presentation-guide.md").write_text("\n\n".join(guide) + "\n")
    sources = json.loads(base_file("source-sha256.json"))
    sources.update({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__), TRANSCRIPT, ROOT / "code/render_presentation.swift", TEST / "report.md",
                              TEST / "metrics.csv", TEST / "costs.csv", TEST / "bootstrap_intervals.csv",
                              TEST / "net_benefit.csv", *sorted((TEST / "figures").glob("*.png"))]})
    (OUT / "source-sha256.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(f"Updated {len(shown)} slides with four Test figures and timed English speaker notes.")


if __name__ == "__main__":
    main()
