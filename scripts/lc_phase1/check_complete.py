"""Check the five offline views and CSV exports with a local Playwright/Chromium installation."""

import argparse
import csv
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

from check_preview import INTERACTIONS, VIEWS, check, close, export_check
from review import assemble, get, rows, sha
from review_complete import MIXING, SCORES, comparison_data, render, source_hashes


def check_comparison_export(page):
    with page.expect_download() as download:
        page.locator("#export").click()
    blob = download.value.path().read_bytes()
    check(blob.startswith(b"\xef\xbb\xbf"), "UTF-8 for Excel")
    labels, *content = csv.reader(io.StringIO(blob.decode("utf-8-sig")))
    check(len(labels) == 13 and len(content) == 320 and len(set(labels)) == 13, "Comparison CSV shape")
    check(
        labels[6:]
        == [
            "仅价格与产量",
            *[
                prefix + "_" + kind
                for kind in ("考虑联动", "忽略联动")
                for prefix in ("连续单月", "跨月累计", "后报推算")
            ],
        ],
        "Comparison CSV order",
    )
    targets = {"成本状态": "z_m", "调产边际项": "adjust", "负荷边际项": "load", "当期成本创新": "e_m"}
    modes = {"替代部分成本信息": "substitution", "叠加现货报价": "additive"}
    for row, ref in zip(content, rows(MIXING), strict=True):
        tgt, when, mode, lag, weight, relative, *scores = row
        cut = ref["cutoff"]
        check(targets[tgt] == ref["target"] and modes[mode] == ref["form"] and lag == ref["lag"], "Measure")
        check(when == (f"月末后 {cut} 天" if cut != "0" else "当月末"), "Release cutoff")
        check(relative == ("是" if ref["plan"].endswith("_R") else "否"), "Relative information")
        close(weight, ref["gamma"])
        for value, field in zip(scores, SCORES, strict=True):
            close(value, ref[field])
    return {"data_rows": len(content), "columns": len(labels), "sha256": hashlib.sha256(blob).hexdigest()}


CONTRASTS = r"""
expected=>{
 const all=s=>Array.from(document.querySelectorAll(s));
 const one=s=>document.querySelector(s);
 const check=(ok,reason)=>{if(!ok)throw Error(reason)};
 const click=(k,i,tag='button')=>one(tag+'[data-key="'+k+'"][data-id="'+i+'"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
 const near=(label,x,eps=.005001)=>{
   const value=Number(label.replace('−','-').replace('%',''));
   check(Math.abs(value-100*x)<eps,'Wrong score: '+label+' vs '+x);
 };
 click('page',4);
 const refs=all('#app a');
 const links=[...expected.gaps.flatMap(r=>[r.schedule,r.page]),expected.advice];
 check(refs.length===links.length&&refs.every((a,i)=>a.href===links[i]&&a.rel.includes('noopener')),'Sources');
 const lines=all('tbody tr');
 check(lines.length===3,'Calendar');
 lines.forEach((tr,i)=>{
   const r=expected.gaps[i],cells=Array.from(tr.cells).map(c=>c.textContent.replace(' ↗',''));
   check([r.when,r.acid.toFixed(1),r.naoh.toFixed(1),r.published,r.start+' 至 '+r.end,r.ready].every((x,j)=>x===cells[j]),'Dates and prices');
 });
 let count=0,losses=0,zeros=0;
 for(const rule of [0,1]){
  click('gapRule',rule);
  for (const [k,row] of Object.entries(expected.grid)){
   const [t,d,m,l,g]=k.split('|');
   for(const [id,v] of Object.entries({gapTarget:t,gapDate:d,gapForm:m,gapLag:l})){
    const el=one('#'+id);
    if(el.value===v)continue;
    el.value=v;
    el.dispatchEvent(new Event('change',{bubbles:true}));
   }
   click('gapWeight',g,one('#shift rect[data-key]')&&rule===0?'rect':'button');
   const at=1+rule*3;
   const actual=all('.stat b');
   check(actual.length===4&&one('button[data-key="gapWeight"].active').dataset.id===g,'Selection');
   [row[0],...row.slice(at,at+3)].forEach((v,i)=>near(actual[i].textContent,v));
   if(Math.min(...row.slice(at,at+3))<-.00005)losses++;
   const dots=all('#shift circle title');
   if(t==='e_m'&&d==='0'){
     check(!dots.length&&one('#shift').textContent.includes('0%'),'Zero innovation information');zeros++;
   }else{
     check(dots.length===15,'Comparison curves');
     dots.forEach((e,i)=>{
        const values=expected.grid[[t,d,m,l,i%5].join('|')];
        near(e.textContent.split(' · ')[1],values[at+Math.floor(i/5)],.0000501);
     });
   }
   count++;
  }
 }
 return {comparison_views:count,negative_score_views:losses,zero_innovation_views:zeros};
}"""


def verify_views(page, out, issues, widths):
    data, extra = assemble(), comparison_data()
    check(json.loads(page.locator("#payload").text_content()) == data, "Original observations")
    check(json.loads(page.locator("#comparison").text_content()) == extra, "Comparison payload")
    exports = {}
    for width in widths:
        page.set_viewport_size({"width": width, "height": 960})
        page.wait_for_timeout(155)
        for i, name in enumerate((*VIEWS, "comparison")):
            page.locator(f'button[data-key="page"][data-id="{i}"]').click()
            if i == 0:
                page.locator("summary").click()
            wide = page.evaluate("""()=>Array.from(document.querySelectorAll(
             'body,main,.wrap,.stat b,.card,.controls,.spread,.tabs,.seg,.legend'
            )).filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>e.className)""")
            check(not wide, (width, name, wide))
            text = page.locator("body").inner_text()
            check(not any(k in text for k in ("undefined", "NaN", "Infinity")), "Numeric values")
            if width in (390, 1440):
                page.screenshot(path=str(out / f"{name}_{width}.png"), full_page=True)
            if width == 1440:
                if i == 4:
                    exports[name] = check_comparison_export(page)
                else:
                    exports[name] = export_check(i, page, data)
                    check(
                        exports[name] == get("review")["verified_csv_exports"][name], "Previous CSV changed"
                    )
                page.pdf(
                    path=str(out / f"{name}.pdf"),
                    format="A4",
                    print_background=True,
                    prefer_css_page_size=True,
                )
    page.reload()
    controls = page.evaluate(INTERACTIONS, data)
    check(controls == get("review")["controls"], "Previous interactions")
    controls.update(page.evaluate(CONTRASTS, extra))
    check(
        controls["comparison_views"] == 640
        and controls["negative_score_views"] > 0
        and controls["zero_innovation_views"] == 40,
        "Coverage",
    )
    check(not issues, issues[:10])
    return exports, controls


def run(browser, src, out):
    from playwright.sync_api import sync_playwright

    check(src.read_text(encoding="utf8") == render(), "Rebuild the combined HTML from this revision")
    out.mkdir(exist_ok=False, parents=True)
    widths = [320, 390, 768, 1024, 1280, 1440]
    issues = []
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
            exports, controls = verify_views(page, out, issues, widths)
        finally:
            b.close()
    record = {
        "scope": "Offline cost response, archive timing, signal, solver validation and observed endpoint comparison. No empirical fit.",
        "build": "python scripts/lc_phase1/review_complete.py --out local/phase1_complete.html",
        "browser_test": "python scripts/lc_phase1/check_complete.py --page local/phase1_complete.html --browser <chromium-executable> --out local/complete_qa",
        "requires": {"playwright": version("playwright"), "browser": browser_version},
        "sha256_lf": source_hashes(),
        "page_sha256_lf": sha(src),
        "widths": widths,
        "external_requests": 0,
        "browser_errors": 0,
        "views": len(exports),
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
