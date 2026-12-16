"""Optional local interactive regression. Requires Playwright, a Chromium executable and an existing review."""

import argparse
import csv
import hashlib
import io
import json
from math import isclose
from pathlib import Path

from review import assemble, render, sha, source_hashes

VIEWS = ("response", "coverage", "signal", "residuals")
FIELDS = ("P", "M", "Q_late", "QU", "PQUM")
CUTS = ("by_day_0", "by_day_5", "by_day_10", "by_day_15", "at_next_month_end", "by_day_93", "eventually")


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def close(a, b):
    if b is None:
        check(a == "", "Blank quantity expected")
    else:
        check(isclose(float(a), float(b), abs_tol=1e-15, rel_tol=1e-14), (a, b))


def export_check(index, page, data):
    with page.expect_download() as download:
        page.locator("#export").click()
    blob = download.value.path().read_bytes()
    check(blob.startswith(b"\xef\xbb\xbf"), "Excel compatible UTF-8")
    header, *body = csv.reader(io.StringIO(blob.decode("utf-8-sig")))
    check(all(len(r) == len(header) and "undefined" not in r for r in body), "CSV shape")
    check(len(body) == [116, 340, 320, 5][index], "CSV rows")
    if index == 0:
        check(len({(r[0], r[2]) for r in body}) == 116, "Duplicate paths")
        for h, name, var, *values in body:
            check(bool(name), "Empty label")
            for x, y in zip(values, data["y"][int(h)][var], strict=True):
                close(x, y)
    elif index == 1:
        seen = set()
        sums = {}
        for m, hold, k, name, date, *tail in body:
            r = next(v for v in data["months"][hold] if v["month"] == m)
            check((m, hold, k) not in seen and name and (r[k] or "") == date, "Month and delay")
            seen.add((m, hold, k))
            for cut, flag in zip(CUTS, tail[:-2], strict=True):
                totals = sums.setdefault(hold + "_" + k, {})
                totals[cut] = totals.get(cut, 0) + int(flag)
            check(tail[-2] == ("、".join(r["gaps"]) if k in ("M", "PQUM") else ""), "Gap dates")
            check(
                tail[-1] == (data["files"].get(r["source"], "") if k in ("QU", "PQUM") else ""), "Report URL"
            )
        for key, dates in sums.items():
            for cut, value in dates.items():
                check(data["dates"][key][cut] == value, (key, cut, value))
    elif index == 2:
        targets = {"成本状态": "z_m", "当期成本创新": "e_m", "调产边际项": "adjust", "负荷边际项": "load"}
        cutoffs = {"当月末": "0", "月末后 5 天": "5", "月末后 10 天": "10", "月末后 15 天": "15"}
        combos = set()
        for name, cutoff, form, lag, weight, relative, *scores in body:
            tgt = targets[name]
            cut = cutoffs[cutoff]
            check(relative == ("是" if cut in ("5", "10") else "否"), "Relative timing")
            key = "|".join((tgt, cut, form, lag, str(round(float(weight) * 4))))
            combos.add(key)
            expected = data["mixing"][key] + [
                data["signals"][tgt + "|" + cut + "|" + n] for n in ("PQ", "PQM", "PQM_round")
            ]
            for x, y in zip(scores, expected, strict=True):
                close(x, y)
        check(combos == set(data["mixing"]), "Mix mapping")
    else:
        for row, r in zip(body, data["records"], strict=True):
            for a, b in zip(row[:5], r[:5], strict=True):
                close(a, b)
            check(row[5] == str(r[5]).lower() and row[6], "Convergence label")
    return {"data_rows": len(body), "columns": len(header), "sha256": hashlib.sha256(blob).hexdigest()}


# Exercise the native listeners, including every input value. Compare the actual DOM to
# the independent Python reconstruction and to the source CSVs in the export check.
INTERACTIONS = r"""
expected=>{
 const one=s=>document.querySelector(s);
 const many=s=>Array.from(document.querySelectorAll(s));
 const press=(k,v,mode='button')=>one(mode+'[data-key="'+k+'"][data-id="'+v+'"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
 const choose=(k,v)=>{const e=one('#'+k);e.value=v;e.dispatchEvent(new Event('change',{bubbles:true}))};
 const require=(yes,s)=>{if(!yes)throw Error(s)};
 const metrics=()=>many('.stat b').map(e=>Number(e.textContent.replace('−','-').replace('%','')));
 const near=(a,b,eps=.005001)=>require(Math.abs(a-b)<eps,'display '+a+' != '+b);
 const visible=(v,cut)=>v.PQUM&&(!v.cutoffs[cut]||v.PQUM<=v.cutoffs[cut]);
 const cuts=Array.from(Object.keys(expected.months[0][0].cutoffs));
 let n=0,months=0,cost=0;
 press('page',0);one('summary').click();
 for(const lines of [0,1]){
  press('lines',lines);
  const cols=lines?['J','C','K_e']:['P','F','Q'];
  for(let h=0;h<4;h++){
   press('h',h,'rect');
   const y=expected.y[h],m=metrics();
   ['m','P','F','Q'].forEach((k,i)=>near(m[i],y[k][4],i ? .000501 : .00000501));
   require(one('details[open]')&&many('tbody tr').length===14,'expand');
   const txt=many('#water text').map(e=>e.textContent);
   ['m','load_marginal','wage_unit','adjust_now','adjust_next','P'].forEach((k,i)=>near(Number(txt[2*i+1].replace('−','-')),y[k][3]*1000,.0000501));
   const dots=many('#path circle title').map(e=>e.textContent.split(' · ')[1].replace('−','-').replace('%',''));
   require(dots.length===12 && many('#path rect[data-key] title').length===4,'response graph');
   dots.forEach((v,i)=>near(Number(v),expected.y[i%4][cols[Math.floor(i/4)]][4],.0000501));
   cost++;
  }
 }
 press('page',1);
 for(const hold of ['0','7']){
  choose('extra',hold);
  for(const q of cuts){
   choose('deadline',q);
   const cells=many('tbody tr').map(r=>Array.from(r.cells,e=>e.textContent));
   ['P','M','Q_late','QU','PQUM'].forEach((k,i)=>{
    const a=expected.dates[hold+'_'+k];
    require(Number(cells[i][1])===a[q]&&Number(cells[i][2])===a.eventually&&Number(cells[i][3])===a.eventually-a[q],'coverage '+k);
   });
   const heat=many('.calendar button');
   require(heat.length===34,'calendar');
   expected.months[hold].forEach((r,i)=>{
    const cl=!r.PQUM?'missing':visible(r,q)?'on':'later';
    require(heat[i].className===cl,'calendar flag');
    press('focus',i);
    const info=one('.calinfo').textContent;
    require(info.includes(r.month)&&(!r.PQUM||info.includes(r.PQUM))&&r.gaps.every(gap=>info.includes(gap)),'calendar detail');
    months++;
   });
  }
 }
 press('page',2);
 for(const [key,triple] of Object.entries(expected.mixing)){
  const [target,cut,form,lag,idx]=key.split('|');
  for(const [k,v] of Object.entries({target,timing:cut,relation:form,lag})){
    if(one('#'+k).value!==v)choose(k,v);
  }
  press('g',idx,one('#mix rect[data-key]')?'rect':'button');
  const s=plan=>expected.signals[[target,cut,plan].join('|')];
  const stats=metrics();
  [s('PQ_round'),s('PQM_round'),triple[1],triple[2]].forEach((x,i)=>near(stats[i],x*100));
  const table=many('tbody tr').flatMap(r=>Array.from(r.cells).slice(1).map(e=>Number(e.textContent.replace('%',''))));
  ['PQ','PQ_round','PQM','PQM_round'].forEach((plan,i)=>near(table[i],100*s(plan)));
  const dots=many('#mix circle title');
  if(target==='e_m'&&cut==='0')require(dots.length===0&&one('#mix').textContent.includes('0%'),'zero information');
  else{
   require(dots.length===15,'mix plot');
   dots.forEach((e,i)=>{
    const row=expected.mixing[[target,cut,form,lag,i%5].join('|')];
    near(Number(e.textContent.split(' · ')[1].replace('−','-').replace('%','')),100*row[[1,2,0][Math.floor(i/5)]],.0000501);
   });
  }
  n++;
 }
 press('page',3);
 require(many('tbody tr').length===17&&many('.bad').length===1&&one('code').textContent===expected.certificate,'certification');
 return {cost_views:cost,calendar_clicks:months,signal_views:n};
}"""


def run(browser, src, out):
    check(src.read_text(encoding="utf8") == render(), "Build this revision before testing")
    from importlib.metadata import version

    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=False)
    issues = []
    data = assemble()
    widths = [320, 390, 768, 1024, 1280, 1440]
    exports = {}
    with sync_playwright() as play:
        b = play.chromium.launch(
            executable_path=str(browser),
            headless=True,
            args=["--disable-background-networking", "--no-first-run", "--disable-sync"],
        )
        try:
            browser_version = b.version
            page = b.new_page(offline=True, accept_downloads=True, viewport={"width": 1440, "height": 960})
            page.on("pageerror", lambda e: issues.append(str(e)))
            page.on("console", lambda e: issues.append(e.text) if e.type == "error" else None)
            page.on(
                "request", lambda e: issues.append(e.url) if e.url.startswith(("http:", "https:")) else None
            )
            page.goto(src.resolve().as_uri())
            page.set_default_timeout(8000)
            check(json.loads(page.locator("#payload").text_content()) == data, "Payload integrity")
            for width in widths:
                page.set_viewport_size({"width": width, "height": 960})
                page.wait_for_timeout(155)
                for index, name in enumerate(VIEWS):
                    page.locator(f'button[data-key="page"][data-id="{index}"]').click()
                    if index == 0:
                        page.locator("summary").click()
                    invalid = page.evaluate("""() => Array.from(document.querySelectorAll(
                        'body,main,.wrap,.stat b,.card,.controls,.spread,.tabs,.seg,.legend'
                        )).filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>e.className)""")
                    check(not invalid, (index, width, invalid))
                    check(
                        not any(
                            k in page.locator("body").inner_text() for k in ("NaN", "undefined", "Infinity")
                        ),
                        "Numeric text",
                    )
                    if width in (390, 1440):
                        page.screenshot(path=str(out / f"{name}_{width}.png"), full_page=True)
                    if width == 1440:
                        exports[name] = export_check(index, page, data)
                        page.pdf(
                            path=str(out / f"{name}.pdf"),
                            format="A4",
                            print_background=True,
                            prefer_css_page_size=True,
                        )
            page.reload()
            controls = page.evaluate(INTERACTIONS, data)
            check(
                controls == {"cost_views": 8, "calendar_clicks": 476, "signal_views": 320}, "Control count"
            )
            check(not issues, issues[:10])
        finally:
            b.close()
    record = {
        "scope": "Offline Chinese phase 1 review. Public calendar metadata, counts and synthetic outputs only.",
        "build": "python scripts/lc_phase1/review.py --out local/phase1_review.html",
        "browser_test": "python scripts/lc_phase1/check_preview.py --page local/phase1_review.html --browser <chromium-executable> --out local/preview_qa",
        "requires": {"playwright": version("playwright"), "browser": browser_version},
        "sha256_lf": source_hashes(),
        "page_sha256_lf": sha(src),
        "widths": widths,
        "external_requests": 0,
        "browser_errors": 0,
        "views": len(VIEWS),
        "verified_csv_exports": exports,
        "controls": controls,
    }
    (out / "checked.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
    print(
        json.dumps(
            {
                "browser": browser_version,
                "widths": widths,
                "controls": controls,
                "exports": {k: v["data_rows"] for k, v in exports.items()},
                "errors": len(issues),
                "page_sha256": sha(src),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("browser", "page", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    args = p.parse_args()
    run(args.browser, args.page, args.out)
