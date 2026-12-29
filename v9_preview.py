"""Standalone report. Escape all text that originated in an image or model."""
from html import escape


def display(x):
    return "—" if x is None else f"{100*x:.2f}%"


def preview(summary, records):
    arms = list(summary["arms"])
    body = []
    for split, name in (("overall","两集合计"), ("scifig125","SciFig125"), ("aegis120","AEGIS120")):
        for arm in arms:
            r = summary["arms"][arm][split+"_paired"]
            data = [name, "V"+arm, r["n"], display(r["accuracy"]), display(r["balanced_accuracy"]),
                    display(r["recall"]), display(r["FPR"]), display(r["F1"]), r["FN"], r["FP"],
                    r["weak"], r["trials"], display(r["partial_ai_recall"])]
            body.append("<tr>"+"".join(f"<td>{v}</td>" for v in data)+"</tr>")
    change = summary["changes"].get("9.2->9.3")
    notes = ""
    if change:
        notes = (f'<h2>反事实验证前后 · V9.2 → V9.3</h2><p>纠正漏判 {change["FN_to_TP"]} 张，'
                 f'新增漏判 {change["TP_to_FN"]} 张。纠正误报 {change["FP_to_TN"]} 张，'
                 f'新增误报 {change["TN_to_FP"]} 张。</p>')
    files = {}
    for item in records:
        files.setdefault(item["file"], {})[item["arm"]] = item
    lines = []
    for filename, row in sorted(files.items()):
        truth = next(iter(row.values()))["truth"]
        cells = []
        for arm in arms:
            if arm not in row:
                cells.append("<td>待完成</td>")
                continue
            v = row[arm]
            pred = "生成" if v["prediction"] != "real" else "真实"
            cls = "ok" if v["correct"] else "err"
            cells.append(f'<td class="{cls}"><details><summary>{pred} · {escape(v["basis"])}</summary>'
                         f'{escape(v["reason"]) + " · " + escape(v["roles"]) + " · 干预 " + str(v["trials"])}</details></td>')
        changed = len({r["prediction"] for r in row.values()}) > 1
        error = any(not r["correct"] for r in row.values())
        lines.append(f'<tr data-change="{int(changed)}" data-error="{int(error)}"><td>{escape(filename)}</td>'
                     f'<td>{escape(truth)}</td>{"".join(cells)}</tr>')
    header = "".join(f"<th>V{a}</th>" for a in arms)
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V9 取证对照</title><style>
body{{font:15px/1.6 system-ui;color:#192b3f;margin:3vw;background:#f6f9fc}}h1,h2{{line-height:1.3}}
table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}
td,th{{text-align:left;padding:9px;border-bottom:1px solid #dde6ec}}th{{background:#163657;color:white}}
tr:nth-child(even){{background:#edf4f8}}.err{{color:#ab2817;font-weight:bold}}.ok{{color:#106651}}
section{{overflow:auto}}summary,select{{cursor:pointer}}select{{font:inherit;padding:4px}}
details{{min-width:135px;max-width:360px;overflow-wrap:anywhere}}td:first-child{{max-width:240px;overflow-wrap:anywhere}}
</style><h1>V9 科学图像取证对照</h1><p>共同完成 {summary["paired"]} / {summary["expected"]} 张。
指标仅统计全部参评版本均有结果的图片。局部生成计入正类。分数未校准，弱判断和干预次数单列。</p>
<section><table><tr><th>数据集</th><th>版本</th><th>张数</th><th>准确率</th><th>平衡准确率</th>
<th>召回率</th><th>误报率</th><th>F1</th><th>漏判</th><th>误报</th><th>弱测量</th><th>干预次数</th><th>局部生成召回率</th></tr>
{''.join(body)}</table></section>{notes}
<h2>逐图依据</h2><p>点击预测展开依据，红色表示错误。包含各版本已完成的未配对结果。</p>
<p><select onchange="document.querySelectorAll('#cases tr').forEach(t=>t.hidden=!!this.value&&t.dataset[this.value]!='1')">
<option value="">全部图片</option><option value="change">仅看意见不同</option><option value="error">仅看有错误</option>
</select></p><section><table><thead><tr><th>图片</th><th>真值</th>{header}</tr></thead>
<tbody id="cases">{''.join(lines)}</tbody></table></section></html>"""
