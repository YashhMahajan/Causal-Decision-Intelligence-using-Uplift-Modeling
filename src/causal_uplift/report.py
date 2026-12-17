"""A self-contained HTML report for one saved decision. Every figure is read from stored records."""
from __future__ import annotations

from html import escape

from . import data as D
from . import store

_CSS = """body{margin:0;background:#F3F6F8;color:#0E1B2B;font:400 15px/1.55 'Hanken Grotesk','Avenir Next','Segoe UI',system-ui,sans-serif}
main{max-width:820px;margin:0 auto;padding:40px 24px 64px}h1{font-size:30px;line-height:1.15;letter-spacing:-.02em;margin:0 0 6px;text-wrap:balance}
h2{font-size:18px;margin:34px 0 8px}.m{color:#5b6879}.box{background:#fff;border:1px solid rgba(14,27,43,.1);border-radius:16px;padding:18px 20px;margin:14px 0}
.box.warn{background:#FBF3E2}.box.ok{background:#E5F5F0}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:8px 10px 8px 0;border-top:1px solid rgba(14,27,43,.1);vertical-align:top}th{font-weight:600;border-top:0}
td.n,th.n{text-align:right;padding-right:0}svg{width:100%;height:auto;display:block}svg text{font-size:11px;fill:#5b6879}code{font-size:13px}
@media print{body{background:#fff}main{padding:0}.box{break-inside:avoid}}"""


def fmt(rec):
    cur = D.DATASETS[rec["dataset"]]["currency"]
    amount = rec["outcome_kind"] == "amount"

    def money(v):
        return ("−" if v < 0 else "") + cur + f"{abs(v):,.0f}"

    def lift(v):
        return f"{cur}{v:,.3f}".replace(cur + "-", "−" + cur) if amount else f"{v * 100:+.2f} points".replace("-", "−")
    return money, lift


def _profit_svg(c, share, money):
    W, H, L, R, T, B = 760, 260, 70, 20, 12, 28
    allv = c["estimate"] + c.get("lo", []) + c.get("hi", []) + [0]
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1

    def X(i):
        return L + (W - L - R) * i / 100

    def Y(v):
        return T + (H - T - B) * (1 - (v - lo) / span)

    def line(v):
        return "M" + "L".join(f"{X(i):.1f},{Y(x):.1f}" for i, x in enumerate(v))
    s = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Profit by share of audience contacted">'
    if "lo" in c:
        s += f'<path d="{line(c["hi"])}L{"L".join(f"{X(i):.1f},{Y(c["lo"][i]):.1f}" for i in range(100, -1, -1))}Z" fill="#0E9F7E" opacity=".13"/>'
        s += f'<path d="{line(c["measured"])}" fill="none" stroke="#0E9F7E" stroke-width="2.4"/>'
    s += f'<path d="{line(c["estimate"])}" fill="none" stroke="#0E1B2B" stroke-width="1.6" stroke-dasharray="5 4"/>'
    s += f'<line x1="{L}" x2="{W - R}" y1="{Y(0)}" y2="{Y(0)}" stroke="#98A4B4"/>'
    s += f'<line x1="{X(share * 100)}" x2="{X(share * 100)}" y1="{T}" y2="{H - B}" stroke="#0E1B2B" stroke-dasharray="2 3"/>'
    for v in sorted({lo, 0, hi}):
        s += f'<text x="{L - 8}" y="{Y(v) + 4}" text-anchor="end">{escape(money(v))}</text>'
    for k in (0, 25, 50, 75, 100):
        s += f'<text x="{X(k)}" y="{H - 8}" text-anchor="middle">{k}%</text>'
    return s + "</svg>"


def _table(head, rows):
    h = "".join(f'<th{" class=n" if i else ""}>{escape(x)}</th>' for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f'<td{" class=n" if i else ""}>{escape(str(x))}</td>' for i, x in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def html(decision_id: str) -> str:
    rec = store.decision(decision_id)
    run = store.run(rec["run"])
    c, m, r = run["config"], run["metrics"], rec["result"]
    info = D.DATASETS[rec["dataset"]]
    money, lift = fmt(rec)
    ms, v = r["measured"], r.get("verdict", {})

    def rng(a, f):
        return f"{f(a[0])} to {f(a[1])}"
    e = escape
    if not r["n"]:
        title, box = "Contact nobody at these prices", "No customer's estimated lift is worth the contact cost, or the budget covers no contacts."
        cls = "warn"
    else:
        title = f"Contact {r['n']:,} of {r['audience']:,} customers"
        if ms is None:
            cls, box = "warn", "Too few comparable held-out customers to measure this list, so there is no range. Treat the estimate with care."
        else:
            p = {"profit": "The whole range is above zero, so the list is likely to make money.",
                 "loss": "The whole range is below zero, so the list is likely to lose money.",
                 "unclear": "The range includes zero, so a loss is possible."}[v["profit"]]
            q = {"beats": "The model's picks beat picking the same number at random.",
                 "worse": "The model's picks did worse than picking the same number at random.",
                 "same": "The list is the whole audience, so there is no ranking to compare with random.",
                 "unproven": "The model's picks are not shown to beat picking the same number at random."}[v["random"]]
            box, cls = f"{p} {q}", "ok" if v["profit"] == "profit" and v["random"] in ("beats", "same") else "warn"
    rows = [["Contacts", f"{r['n']:,}", ""], ["Campaign cost", money(r["spend"]), ""]]
    if ms:
        rows += [["Incremental profit, measured", money(ms["profit"]), rng(ms["profit_ci"], money)],
                 ["Same number at random", money(ms["random_profit"]), rng(ms["random_ci"], money)],
                 ["Model's gain over random", money(ms["gain_profit"]), rng(ms["gain_profit_ci"], money)],
                 [f"Everyone (costs {money(ms['everyone_cost'])})", money(ms["everyone_profit"]), rng(ms["everyone_ci"], money)]]
    rows += [["Incremental profit, model's own estimate", money(r["estimate"]["profit"]), "no range"]]
    q = m["qini"]
    tests = [["Average lift", lift(m["ate"]["value"]), rng([m["ate"]["lo"], m["ate"]["hi"]], lift)],
             ["Qini (per 1,000 customers)", f"{q['value'] * 1000:.2f}", f"{q['lo'] * 1000:.2f} to {q['hi'] * 1000:.2f}"],
             ["AUUC (per 1,000 customers)", f"{m['auuc']['value'] * 1000:.2f}", f"{m['auuc']['lo'] * 1000:.2f} to {m['auuc']['hi'] * 1000:.2f}; random {m['auuc']['random'] * 1000:.2f}"]]
    tests += [[f"Lift in the top {u['k']}%", lift(u["value"]), rng([u["lo"], u["hi"]], lift)] for u in m["uplift_at"]]
    where = ("the held-out customers on this list" if rec["audience_id"] == "holdout"
             else "held-out experiment customers scoring at or above this list's cut-off. This assumes your customers respond like the ones in the experiment")
    warns = "".join(f"<li>{e(w)}</li>" for w in run["warnings"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>{_CSS}</style></head><body><main>
<h1>{e(title)}</h1><p class="m">{e(info['title'])} · {e(rec['audience'])} · {e(rec['created'][:16].replace('T', ' '))}</p>
<div class="box {cls}">{e(box)}</div>
<h2>Expected result</h2><div class="box">{_table(["", "Value", "95% range"], rows)}</div>
<p class="m">Measured figures compare contacted with not-contacted people among {e(where)}.</p>
<h2>Profit by share of the audience contacted</h2><div class="box">{_profit_svg(r['curve'], r['n'] / max(r['audience'], 1), money)}</div>
<p class="m">{'Green: measured on held-out customers, with a 95% band. ' if 'lo' in r['curve'] else ''}Dashed: the model's estimate. Vertical line: this list.</p>
<h2>Assumptions entered by the user</h2><div class="box">{_table(["", "Value"], [["Contact cost", f"{info['currency']}{rec['inputs']['cost']:g}"], ["Profit per extra " + ("1 of spend" if rec['outcome_kind'] == 'amount' else rec['outcome_label'].lower()), f"{info['currency']}{rec['inputs']['value']:g}"], ["Budget", f"{info['currency']}{rec['inputs']['budget']:,g}"]])}</div>
<h2>Model</h2><div class="box">{_table(["", "Value"], [["Run", c['id']], ["Version", c['version']], ["Method", c['learner'] + "-learner"], ["Comparison", info['contrasts'][c['contrast']]['label']], ["Outcome", rec['outcome_label']], ["Training customers", f"{c['n_train']:,}" + (f" (quick mode, sampled from {c['n_train_total']:,})" if c['mode'] == 'quick' else "")], ["Held-out customers", f"{c['n_test']:,}"], ["Data fingerprint", c['data_hash']], ["Random seed", c['seed']]])}</div>
<h2>Held-out test of the model</h2><div class="box">{_table(["", "Value", "95% range"], tests)}</div>
<h2>Limits</h2><ul><li>Lift for a single customer is an estimate. Nobody can be both contacted and not contacted, so it can't be checked one person at a time.</li>
<li>Ranges cover sampling noise in the held-out customers. They leave out retraining the model, changes over time and errors in the assumptions above.</li>
<li>Trying many models or settings against the same held-out customers makes the best one look better than it is.</li>{warns}</ul>
</main></body></html>"""
