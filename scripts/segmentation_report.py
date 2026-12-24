"""Build an offline, aggregate-only comparison. No scans or manuscript text."""
from collections import defaultdict
import csv
from html import escape
import json
from statistics import mean


def report(root):
    groups = defaultdict(list)
    for row in json.loads((root/"results.json").read_text()):
        groups[row["code"], row["matcher"], row["threshold"]].append(row)
    books = [r["book"] for r in next(iter(groups.values()))]
    records = []
    for (code, matcher, threshold), rows in groups.items():
        assert books == [r["book"] for r in rows]
        scores = {r["book"]: 100*r["correct"]/r["num_samples"] for r in rows}
        records.append(dict(code=code, matcher=matcher, threshold=threshold, **scores,
                            macro=mean(scores.values()), ari=mean(r["ari"] for r in rows),
                            tp=sum(r["tp"] for r in rows), fp=sum(r["fp"] for r in rows),
                            fn=sum(r["fn"] for r in rows), k_mae=mean(r["k_error"] for r in rows)))
    primary = [r for r in records if not r["code"].startswith("extra")]
    held = []
    if len(books) > 1:
        for book in books:
            best = max(primary, key=lambda r: mean(r[b] for b in books if b != book))
            held.append(dict(book=book, code=best["code"], matcher=best["matcher"],
                             threshold=best["threshold"], accuracy=best[book]))
    for filename, data in [("summary", records), ("leave_one_book_out", held)]:
        if data:
            with (root/f"{filename}.csv").open("w",encoding="utf-8-sig",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    labels = ["策略","匹配","阈值",*books,"等权平均","ARI","命中","误切","漏切","人数 MAE"]
    names = dict(multi="多原型",center="单中心",nn1="1-NN",knn3="3-NN")
    headers = "".join(f"<th>{escape(label)}</th>" for label in labels)
    lines = []
    for row in sorted(records,key=lambda r:-r["macro"]):
        cells = []
        for k,v in row.items():
            if k in books or k == "macro":
                cells.append(f'<td style="background:linear-gradient(to right,#c4ebdf {v:.1f}%,transparent 0)">{v:.2f}%</td>')
            else:
                value = names.get(v,v) if k == "matcher" else v
                cells.append(f'<td>{escape(str(round(value,4) if isinstance(value,float) else value))}</td>')
        lines.append('<tr>'+''.join(cells)+'</tr>')
    (root/"report.html").write_text('''<!doctype html><html lang="zh"><meta charset="UTF-8">
<title>TopoProto 分段实验</title>
<style>body{background:#f4f7f5;color:#173d39;font:15px system-ui;margin:3vw}h1{font-size:26px}
p{line-height:1.7}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e5eeed}
th{background:#144c46;color:white;cursor:pointer;position:sticky;top:0}
tr:hover{outline:2px solid #20837a}input{padding:10px;width:250px;margin-right:16px}</style>
<h1>TopoProto　分段与作者匹配实验</h1>
<p>每本书独立冷启动。百分比为全书作者编号最优匹配后的采样准确率。点击列名排序。<br>
S0 逐窗口　S1 全局 DP 2.2　S2 全局 DP 变更惩罚　S3 行级 DP　S4 整行　S5 行内 2.2，后缀为跨行惩罚。<br>
extra 为补测，m 后为最短段长，末尾为行内惩罚。阈值控制新作者发现。边界容差为归一化后 64 像素。</p>
<p><input placeholder="筛选策略或匹配方式" aria-label="筛选"><span></span></p>
<table><thead><tr>'''+headers+'''</tr></thead><tbody>'''+''.join(lines)+'''</tbody></table>
<script>
const body=document.querySelector('tbody'),rows=Array.from(body.rows),input=document.querySelector('input');
(input.oninput=()=>{let count=0;for(const r of rows){
r.hidden=!r.textContent.toLowerCase().includes(input.value.toLowerCase());if(!r.hidden)count++}
document.querySelector('span').textContent=count+' 组配置'})();
document.querySelectorAll('th').forEach((th,i)=>{let dir=1;th.onclick=()=>{
dir*=-1;const val=r=>r.cells[i].textContent;
rows.sort((a,b)=>dir*(i<2?val(a).localeCompare(val(b)):parseFloat(val(a))-parseFloat(val(b))));
body.append(...rows)}})
</script></html>''')
