#!/usr/bin/env python3
# Build a self-contained interactive BTS flight-delay dashboard.
# ruff: noqa: E501  # Embedded HTML/CSS/JS templates intentionally contain long lines.
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path, required: set[str]):
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл оценки: {path}")
    df = pd.read_csv(path)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: отсутствуют столбцы {sorted(missing)}")
    return df


def num(v, default=0.0):
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def build_full(full):
    groups = full.get("groups")
    expected = {
        "month",
        "carrier",
        "origin_airport",
        "destination_airport",
        "route",
        "departure_hour",
    }
    if not isinstance(groups, dict):
        raise ValueError("В full aggregates отсутствует groups")
    missing = expected - set(groups)
    if missing:
        raise ValueError(f"В full aggregates отсутствуют группы: {sorted(missing)}")
    normalized = {}
    for dim in expected:
        rows = []
        for source in groups[dim]:
            r = dict(source)
            n = int(r.get("n") or 0)
            delayed = int(r.get("delayed") or 0)
            if n <= 0 or delayed < 0 or delayed > n:
                continue
            r["n"] = n
            r["delayed"] = delayed
            r["delay_rate"] = num(r.get("delay_rate"), delayed / n)
            r["delay_rate_pct"] = num(r.get("delay_rate_pct"), 100 * delayed / n)
            rows.append(r)
        if not rows:
            raise ValueError(f"Пустая группа агрегатов: {dim}")
        normalized[dim] = rows
    normalized["month"].sort(key=lambda r: (int(r["year"]), int(r["month"])))
    for dim in expected - {"month"}:
        normalized[dim].sort(key=lambda r: r["n"], reverse=True)
    n = int(full.get("n") or 0)
    delayed = int(full.get("delayed") or 0)
    if n <= 0 or not 0 <= delayed <= n:
        raise ValueError("Некорректные общие n/delayed")
    return {
        "period": full.get("period", {}),
        "n": n,
        "delayed": delayed,
        "delay_rate": num(full.get("delay_rate"), delayed / n),
        "groups": normalized,
    }


def js_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def main():
    ap = argparse.ArgumentParser(description="Сборка автономного интерактивного HTML-дашборда")
    ap.add_argument("--evaluation-dir", required=True)
    ap.add_argument("--full-aggregates", required=True)
    ap.add_argument("--output", default="dashboard.html")
    args = ap.parse_args()
    e = Path(args.evaluation_dir)
    full = build_full(read_json(Path(args.full_aggregates)))
    metrics = read_json(e / "test_metrics.json")
    decision = read_json(e / "decision.json")
    period = read_csv(e / "by_period.csv", {"period", "n", "fp_per_1000", "fn_per_1000"})
    carrier = read_csv(
        e / "by_Reporting_Airline.csv",
        {"Reporting_Airline", "n", "fp_per_1000", "fn_per_1000"},
    )
    airport = read_csv(
        e / "by_OriginAirportID.csv",
        {"OriginAirportID", "n", "fp_per_1000", "fn_per_1000"},
    )
    calibration = read_csv(e / "calibration.csv", {"mean_p", "rate"})
    ntest = int(metrics["n"])
    tp, fp, fn, tn = (int(metrics[k]) for k in ("tp", "fp", "fn", "tn"))
    if ntest <= 0 or min(tp, fp, fn, tn) < 0:
        raise ValueError("Некорректные значения test_metrics.json")
    if tp + fp + fn + tn != ntest:
        raise ValueError("TP+FP+FN+TN не равно числу тестовых рейсов")
    evaluation = {
        "metrics": metrics,
        "decision": decision,
        "period": period.fillna("").to_dict("records"),
        "carrier": carrier.fillna("").to_dict("records"),
        "airport": airport.fillna("").to_dict("records"),
        "calibration": calibration.fillna("").to_dict("records"),
    }
    payload = js_json({"full": full, "evaluation": evaluation})
    plotly = get_plotlyjs()
    start = full["period"].get("start", "—")
    end = full["period"].get("end", "—")
    years = sorted({int(row["year"]) for row in full["groups"]["month"]})
    year_options = '<option value="all">Весь период</option>' + "".join(
        f'<option value="{year}">{year}</option>' for year in years
    )
    # fmt: off
    html = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Flight Delay Dashboard — BTS</title>
<style>
:root{--ink:#17243a;--muted:#66758b;--line:#e4e9f1;--bg:#f4f6fa;--blue:#2457a7}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Arial,sans-serif}
header{background:#172b4d;color:white;padding:26px max(20px,calc((100% - 1380px)/2))}header h1{margin:0 0 5px;font-size:27px}header p{margin:0;color:#d8e2f1}
main{max-width:1380px;margin:22px auto;padding:0 18px}h2{font-size:20px;margin:0 0 12px}.sub{color:var(--muted);margin:0 0 16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:13px;margin-bottom:16px}
.card,.panel{background:white;border:1px solid var(--line);border-radius:13px;padding:17px;margin-bottom:16px;box-shadow:0 2px 8px #172b4d08}
.k-label{font-size:13px;color:var(--muted)}.value{font-size:26px;font-weight:750;margin-top:3px}
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;align-items:end}
label{display:block;font-size:13px;font-weight:650;margin-bottom:5px}
select,input{width:100%;border:1px solid #cbd4e1;border-radius:8px;padding:10px;background:white;color:var(--ink);font:inherit}
button{border:0;border-radius:8px;background:var(--blue);color:white;padding:10px 15px;font:inherit;font-weight:650;cursor:pointer}
.chart{width:100%;min-height:360px}.tall{min-height:430px}.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.notice{background:#f0f5ff;border-left:4px solid #4777bd;padding:12px 14px;border-radius:7px;color:#34445c}
.small{font-size:13px;color:var(--muted)}table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:650}.table-wrap{overflow:auto;max-height:430px}footer{padding:10px 2px 30px;color:var(--muted);font-size:12px}
@media(max-width:800px){.two{grid-template-columns:1fr}header h1{font-size:22px}.chart{min-height:320px}}
</style><script>__PLOTLY__</script></head><body>
<header><h1>Flight Delay Dashboard</h1><p>Пунктуальность BTS и качество прогноза · полный период __START__ — __END__</p></header>
<main><section class="grid" id="kpis"></section>
<section class="panel"><h2>Фильтры аналитики пунктуальности</h2>
<p class="sub">Год влияет на помесячный график; минимальный размер группы и число категорий — на категориальные графики.</p>
<div class="controls">
<div><label for="year">Год на графике по месяцам</label><select id="year">__YEAR_OPTIONS__</select></div>
<div><label for="minN">Минимум рейсов в группе</label><select id="minN"><option value="1">Без ограничения</option><option value="100">100</option><option value="500">500</option><option value="1000" selected>1 000</option><option value="5000">5 000</option><option value="10000">10 000</option></select></div>
<div><label for="topN">Число категорий</label><select id="topN"><option>10</option><option selected>20</option><option>40</option><option>100</option><option value="all">Все</option></select></div>
<div><label for="routeQ">Поиск маршрута</label><input id="routeQ" type="search" placeholder="Например: 12173-&gt;13830"></div>
<div><button id="reset">Сбросить фильтры</button></div></div><p class="small" id="filterStatus"></p>
<div class="notice">Агрегаты содержат отдельные срезы по каждому измерению. Поэтому нельзя корректно пересечь фильтры разных измерений (например, перевозчик + аэропорт) без повторной агрегации исходных данных по комбинациям полей.</div></section>
<section class="panel"><h2>Динамика задержек по месяцам</h2><p class="sub">Число рейсов и доля прибытий с задержкой не менее 15 минут.</p><div id="monthChart" class="chart"></div></section>
<div class="two"><section class="panel"><h2>По перевозчикам</h2><div id="carrierChart" class="chart"></div></section><section class="panel"><h2>По часам вылета</h2><div id="hourChart" class="chart"></div></section></div>
<div class="two"><section class="panel"><h2>Аэропорты отправления</h2><div id="originChart" class="chart tall"></div></section><section class="panel"><h2>Аэропорты прибытия</h2><div id="destChart" class="chart tall"></div></section></div>
<section class="panel"><h2>Задержки по маршрутам</h2><p class="sub">Направление: аэропорт отправления → аэропорт прибытия.</p><div id="routeChart" class="chart tall"></div>
<div class="table-wrap"><table id="routeTable"><thead><tr><th>Маршрут</th><th>Рейсов</th><th>Задержек</th><th>Доля</th></tr></thead><tbody></tbody></table></div></section>
<section class="panel"><h2>Качество прогноза на тесте</h2><p class="sub">Тестовый период: 01.07.2024–31.12.2024. Порог зафиксирован по validation.</p>
<div class="grid" id="evalKpis"></div><div class="two"><div><h3>Матрица ошибок</h3><div id="cm" class="chart"></div></div><div><h3>Ошибки по месяцам теста</h3><div id="monthErr" class="chart"></div></div></div>
<div class="two"><div><h3>Ошибки по перевозчикам</h3><div id="carrierErr" class="chart"></div></div><div><h3>Ошибки по аэропортам вылета</h3><div id="airportErr" class="chart"></div></div></div><div id="calibration" class="chart"></div></section>
<section class="panel"><h2>Последствия ошибок для пассажира</h2><div id="impact"></div>
<p class="small">FP — ложное предупреждение о задержке; FN — пропуск фактической задержки. Последствия зависят от сценария поездки и не являются гарантированным ущербом.</p></section>
<section class="panel"><h2>Методология и ограничения</h2><ul>
<li>Полный период: __START__ — __END__; число рейсов: <b id="totalN"></b>.</li>
<li>ArrDel15 = 1 означает прибытие не менее чем на 15 минут позже расписания. Отменённые и перенаправленные рейсы исключены на этапе подготовки данных.</li>
<li>Размер группы показывается рядом с долей задержек; малые группы следует интерпретировать осторожно.</li>
<li>FP/1000 и FN/1000 на тесте рассчитаны от всех рейсов соответствующей группы.</li>
<li>Аэропорты обозначены BTS Airport ID, а не названиями.</li>
<li>HTML автономный: Plotly встроен, интернет для отображения графиков не требуется.</li></ul></section>
<footer>Сборка: scripts/build_dashboard.py · автономный HTML.</footer></main>
<script>
const DATA=__DATA__,F=DATA.full,E=DATA.evaluation,M=E.metrics,D=E.decision;
const fmt=x=>Number(x).toLocaleString('ru-RU'), rate=r=>Number(r.delay_rate_pct??100*r.delay_rate);
const base={paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{family:'system-ui,Arial',color:'#26364d'},margin:{l:65,r:25,t:55,b:85},legend:{orientation:'h',y:1.13},xaxis:{gridcolor:'#edf0f5'},yaxis:{gridcolor:'#edf0f5'}};
const cfg={responsive:true,displaylogo:false};
function draw(id,traces,layout={}){Plotly.react(id,traces,{...base,...layout},cfg)}
function kpi(label,value,sub=''){return `<div class="card"><div class="k-label">${label}</div><div class="value">${value}</div>${sub?`<div class="small">${sub}</div>`:''}</div>`}
function groupLabel(r,key){return `${r[key]} · n=${fmt(r.n)} · ${rate(r).toFixed(1)}%`}
function renderFull(){
 const yr=document.getElementById('year').value,min=Number(document.getElementById('minN').value),top=document.getElementById('topN').value;
 const limit=a=>{let z=a.filter(r=>r.n>=min).slice().sort((x,y)=>y.n-x.n);return top==='all'?z:z.slice(0,Number(top))};
 const months=F.groups.month.filter(r=>yr==='all'||String(r.year)===yr).slice().sort((a,b)=>+a.year-+b.year||+a.month-+b.month);
 draw('monthChart',[
 {type:'bar',x:months.map(r=>`${r.year}-${String(r.month).padStart(2,'0')}`),y:months.map(r=>r.n),name:'Рейсов',marker:{color:'#9bb5dc'},yaxis:'y'},
 {type:'scatter',x:months.map(r=>`${r.year}-${String(r.month).padStart(2,'0')}`),y:months.map(rate),name:'Доля задержек, %',mode:'lines+markers',line:{color:'#d05b4b',width:3},yaxis:'y2',customdata:months.map(r=>[r.n,r.delayed]),hovertemplate:'%{x}<br>Доля: %{y:.2f}%<br>Рейсов: %{customdata[0]:,}<br>Задержек: %{customdata[1]:,}<extra></extra>'}
 ],{title:'Помесячная динамика',xaxis:{title:'Месяц',tickangle:-35},yaxis:{title:'Число рейсов'},yaxis2:{title:'Доля задержек, %',overlaying:'y',side:'right',range:[0,35]},bargap:.28});
 function vertical(id,dim,field,title,all=false){
  const rows=all?limit(F.groups[dim]):limit(F.groups[dim]);
  draw(id,[{type:'bar',x:rows.map(r=>groupLabel(r,field)),y:rows.map(rate),marker:{color:'#4777bd'},customdata:rows.map(r=>[r.n,r.delayed]),hovertemplate:'%{x}<br>Доля: %{y:.2f}%<br>Задержанных: %{customdata[1]:,}<extra></extra>'}],{title,xaxis:{tickangle:-35,title},yaxis:{title:'Доля задержек, %'},margin:{l:60,r:20,t:50,b:120}});
 }
 function horizontal(id,dim,field,title){
  const rows=limit(F.groups[dim]);
  draw(id,[{type:'bar',orientation:'h',x:rows.map(rate),y:rows.map(r=>groupLabel(r,field)),marker:{color:'#4777bd'},customdata:rows.map(r=>[r.n,r.delayed]),hovertemplate:'%{y}<br>Доля: %{x:.2f}%<br>Рейсов: %{customdata[0]:,}<extra></extra>'}],{title,xaxis:{title:'Доля задержек, %'},yaxis:{automargin:true,categoryorder:'total ascending'},margin:{l:190,r:20,t:50,b:50}});
 }
 vertical('carrierChart','carrier','Reporting_Airline','Перевозчики');
 vertical('hourChart','departure_hour','departure_hour','Час вылета');
 horizontal('originChart','origin_airport','OriginAirportID','Аэропорты отправления');
 horizontal('destChart','destination_airport','DestAirportID','Аэропорты прибытия');
 let routes=F.groups.route.filter(r=>r.n>=min),q=document.getElementById('routeQ').value.trim().toLowerCase();
 if(q)routes=routes.filter(r=>String(r.route).toLowerCase().includes(q));
 routes.sort((a,b)=>b.n-a.n);if(top!=='all')routes=routes.slice(0,Number(top));
 draw('routeChart',[{type:'bar',orientation:'h',x:routes.map(rate),y:routes.map(r=>`${r.route} · n=${fmt(r.n)}`),marker:{color:'#4777bd'},customdata:routes.map(r=>r.delayed),hovertemplate:'%{y}<br>Доля: %{x:.2f}%<br>Задержек: %{customdata:,}<extra></extra>'}],{title:'Доля задержек по маршрутам',xaxis:{title:'Доля задержек, %'},yaxis:{automargin:true,categoryorder:'total ascending'},margin:{l:230,r:20,t:50,b:50}});
 document.querySelector('#routeTable tbody').innerHTML=routes.slice(0,100).map(r=>`<tr><td>${r.route}</td><td>${fmt(r.n)}</td><td>${fmt(r.delayed)}</td><td>${rate(r).toFixed(2)}%</td></tr>`).join('')||'<tr><td colspan="4">Нет групп для выбранных фильтров</td></tr>';
 document.getElementById('filterStatus').textContent=`После порога выборки: перевозчики ${limit(F.groups.carrier).length}; аэропорты отправления ${limit(F.groups.origin_airport).length}; аэропорты прибытия ${limit(F.groups.destination_airport).length}; маршруты ${F.groups.route.filter(r=>r.n>=min).length}; часы ${limit(F.groups.departure_hour).length}.`;
}
['year','minN','topN'].forEach(id=>document.getElementById(id).addEventListener('change',renderFull));
document.getElementById('routeQ').addEventListener('input',renderFull);
document.getElementById('reset').addEventListener('click',()=>{document.getElementById('year').value='all';document.getElementById('minN').value='1000';document.getElementById('topN').value='20';document.getElementById('routeQ').value='';renderFull()});
document.getElementById('kpis').innerHTML=[
 kpi('Рейсов за период',fmt(F.n),`${F.period.start} — ${F.period.end}`),kpi('Задержанных рейсов',fmt(F.delayed)),
 kpi('Доля задержек',(100*F.delay_rate).toFixed(2)+'%'),kpi('Перевозчиков',fmt(F.groups.carrier.length)),
 kpi('Маршрутов',fmt(F.groups.route.length)),kpi('Часов вылета',fmt(F.groups.departure_hour.length))].join('');
document.getElementById('totalN').textContent=fmt(F.n);renderFull();
document.getElementById('evalKpis').innerHTML=[
 kpi('Тестовых рейсов',fmt(M.n),'01.07.2024–31.12.2024'),kpi('Порог',Number(D.threshold).toFixed(2)),
 kpi('Average Precision',Number(M.ap).toFixed(3)),kpi('ROC-AUC',Number(M.roc_auc).toFixed(3)),
 kpi('FP на 1000',Number(M.fp_per_1000).toFixed(1)),kpi('FN на 1000',Number(M.fn_per_1000).toFixed(1))].join('');
const cm=[[M.tp,M.fn],[M.fp,M.tn]];
draw('cm',[{type:'heatmap',z:cm,x:['Прогноз: задержка','Прогноз: без задержки'],y:['Факт: задержка','Факт: без задержки'],text:[[`TP: ${fmt(M.tp)}`,`FN: ${fmt(M.fn)}`],[`FP: ${fmt(M.fp)}`,`TN: ${fmt(M.tn)}`]],texttemplate:'%{text}',colorscale:'Blues'}],{title:'Матрица ошибок',margin:{l:130,r:20,t:50,b:80}});
const months=E.period.slice().sort((a,b)=>String(a.period).localeCompare(String(b.period)));
draw('monthErr',[{type:'scatter',mode:'lines+markers',x:months.map(r=>r.period),y:months.map(r=>+r.fp_per_1000),name:'FP / 1000'},{type:'scatter',mode:'lines+markers',x:months.map(r=>r.period),y:months.map(r=>+r.fn_per_1000),name:'FN / 1000'}],{title:'Ошибки по месяцам теста',xaxis:{title:'Месяц'},yaxis:{title:'Ошибок на 1000 рейсов'}});
function errChart(id,rows,key,title){rows=rows.slice().sort((a,b)=>+b.n-+a.n).slice(0,20);draw(id,[{type:'bar',x:rows.map(r=>String(r[key])),y:rows.map(r=>+r.fp_per_1000),name:'FP / 1000'},{type:'bar',x:rows.map(r=>String(r[key])),y:rows.map(r=>+r.fn_per_1000),name:'FN / 1000'}],{title,barmode:'group',xaxis:{tickangle:-35},yaxis:{title:'Ошибок на 1000 рейсов'}})}
errChart('carrierErr',E.carrier,'Reporting_Airline','Перевозчики · TOP 20 по объёму');
errChart('airportErr',E.airport,'OriginAirportID','Аэропорты вылета · TOP 20 по объёму');
draw('calibration',[{type:'scatter',mode:'lines+markers',x:E.calibration.map(r=>+r.mean_p),y:E.calibration.map(r=>+r.rate),name:'Фактическая доля'},{type:'scatter',mode:'lines',x:[0,1],y:[0,1],name:'Идеальная калибровка',line:{dash:'dash'}}],{title:'Калибровка вероятностей',xaxis:{title:'Средняя прогнозная вероятность',range:[0,1]},yaxis:{title:'Фактическая доля',range:[0,1]}});
document.getElementById('impact').innerHTML=`<div class="grid">${kpi('Ложные предупреждения (FP)',fmt(M.fp),`${(+M.fp_per_1000).toFixed(1)} на 1000 рейсов`)}${kpi('Пропущенные задержки (FN)',fmt(M.fn),`${(+M.fn_per_1000).toFixed(1)} на 1000 рейсов`)}</div>
<p>На условных 1000 рейсов приходится около <b>${(+M.fp_per_1000).toFixed(1)} FP</b> и <b>${(+M.fn_per_1000).toFixed(1)} FN</b>.</p>
<p><b>FP:</b> пассажир может отказаться от подходящего рейса или выбрать более дорогую альтернативу из-за неподтвердившегося предупреждения.</p>
<p><b>FN:</b> пассажир не получает предупреждение и может не предусмотреть запас времени на пересадку, трансфер или дальнейшие планы.</p>
<p>Модель обнаружила ${fmt(M.tp)} из ${fmt(M.tp+M.fn)} фактически задержанных рейсов; recall ${(100*Number(M.recall)).toFixed(1)}%. Порог ${Number(D.threshold).toFixed(2)}.</p>`;
</script></body></html>"""
    # fmt: on
    html = (
        html.replace("__PLOTLY__", plotly)
        .replace("__DATA__", payload)
        .replace("__START__", str(start))
        .replace("__END__", str(end))
        .replace("__YEAR_OPTIONS__", year_options)
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
