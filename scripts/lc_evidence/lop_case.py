"""A project-level E09-E12 capacity bound from issuer and government disclosures."""
import argparse
from calendar import monthrange
from datetime import datetime
from pathlib import Path
import re
import time

from model.dsge.parameters import Parameters
from .record import (ROOT,VERIFY,check_hashes,close,digest,fingerprints,finish,months,
                     private_directory,read,require,write_json)

SOURCES = ROOT/'references/lc_evidence_lop_20261219.json'
OUT = VERIFY/'lc_evidence_lop_20261219.json'
FILES = [SOURCES,ROOT/'model/dsge/parameters.py',Path(__file__).resolve()]


def fetch(root):
    import requests
    dst = private_directory(root)
    records = {}
    for name,entry in read(SOURCES)['sources'].items():
        file = dst/entry['file']
        try:
            r = requests.get(entry['url'],timeout=(7,20),headers={
                'User-Agent':'Mozilla/5.0 LC academic project (public documents)'})
            file.parent.mkdir(parents=True,exist_ok=True)
            with file.open('xb') as f:
                f.write(r.content)
            records[name] = dict(url=entry['url'],status=r.status_code,final=r.url,
                access=datetime.now().astimezone().isoformat(),sha256=digest(file),
                same_bytes=digest(file)==entry['sha256'])
        except requests.RequestException as e:
            records[name] = dict(url=entry['url'],failure=type(e).__name__,same_bytes=False)
        time.sleep(1)
    write_json(root/'download.json',records)
    return sum(v['same_bytes'] for v in records.values())


def confirm(root):
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup
    spec = read(SOURCES)
    checked = []
    for name,record in spec['sources'].items():
        file = root/record['file']
        require(file.stat().st_size==record['length'] and digest(file)==record['sha256'],name)
        if file.suffix=='.pdf':
            with pdf.PdfDocument(file) as doc:
                captured = {p:doc[int(p)-1].get_textpage().get_text_range()
                            for p in record['tokens_by_pdf_page']}
        else:
            captured = {'html':BeautifulSoup(file.read_bytes(),'html.parser').get_text()}
        for p,words in record['tokens_by_pdf_page'].items():
            text = re.sub(r'\s+','',captured[p])
            require(all(w in text for w in words),f'{name} location {p}')
            checked.append(dict(source=name,location=p,publication=record['posted'],
                                verified_tokens=len(words),sha256=record['sha256']))
    return checked


def yearly(first,year,exit_rate,ramp,calendar):
    """A unit installed project. No independent reinvestment or throughput multiplier."""
    result = []
    age0 = (year-int(first[:4]))*12+1-int(first[5:])
    days = [monthrange(year,m)[1] for m in range(1,13)]
    for j,d in enumerate(days):
        age = age0+j
        weight = 0 if age<0 else (ramp[age] if age<len(ramp) else 1.)
        amount = weight*(1-exit_rate)**max(0,age)
        result.append(amount*(d/sum(days) if calendar else 1/12))
    return result


def study():
    v = read(SOURCES)['facts']
    nameplate = v['plan_battery']+v['plan_industrial']
    y24 = v['battery24']+v['industrial24']
    low24 = v['other24']
    y25 = v['battery25']
    require(y24>low24>nameplate and y25>y24,'Check order')
    para = Parameters()
    costs,series = [],[]
    for first in ('2023-12','2024-01','2024-03'):
        for speed,ramp in [('instant',()),('synthetic',para.ramp_weights)]:
            for exit_rate in (0.,para.depreciation):
                for cal in (False,True):
                    weights = {}
                    for year in (2024,2025):
                        w = yearly(first,year,exit_rate,ramp,cal)
                        weights[year] = nameplate*sum(w)
                        for m,x in enumerate(w,1):
                            series.append(dict(first=first,mode=speed,exit_rate=exit_rate,days=cal,
                                month=f'{year}-{m:02}',maximum_tonnes=x*nameplate))
                    u = weights[2024]
                    t = weights[2025]
                    costs.append(dict(first=first,mode=speed,months_after_start=len(months('2022-09',first))-1,
                        exit_rate=exit_rate,days=cal,capacity24=u,capacity25_no_new=t,shortfall24=y24-u,
                        shortfall24_other=low24-u,minimum24=y24/u,minimum24_other=low24/u,
                        minimum25_no_new=y25/t,extra25_at_lower24=max(0,y25-y24*t/u),
                        minimum_both_no_new=max(y24/u,y25/t)))
    candidates = [r['minimum24'] for r in costs]
    early = next(r for r in costs if r['first']=='2023-12' and r['mode']=='synthetic'
                 and not r['days'] and r['exit_rate']==para.depreciation)
    close(early['capacity24'],nameplate/12*(para.ramp_weights[1]*(1-para.depreciation)
          +sum((1-para.depreciation)**j for j in range(2,13))))
    metrics = dict(nameplate=nameplate,total24=y24,source_difference=y24-low24,
        direct_ratio=y24/nameplate,other_ratio=low24/nameplate,
        max_throughput_hours_if_unit_speed=366*24*nameplate/y24,
        annual_envelope=[min(candidates),max(candidates)],early_example=early,
        all_variants_violated=sum(1 for r in costs if r['shortfall24_other']>0),
        reported_output25_lower=y25,electricity_per_reported_tonne=v['electric25_10k']*10000/y25,
        steam_per_reported_tonne=v['steam25']/y25,
        declared_hours_fraction25=v['hours25']/(365*24),reported_min_tph25=y25/v['hours25'],
        start_to_trial=len(months('2022-09','2023-12'))-1,
        start_to_operation=len(months('2022-09','2024-03'))-1,
        unit='tonnes product, hours, kWh per reported battery-grade tonne, steam t/t',
        enterprise_data_only=True,monthly_output_observed=False,parameter_change=False)
    return metrics,{'capacity.csv':costs,'services.csv':series}


def validate(receipt):
    check_hashes(receipt,FILES)
    obs,tables = study()
    require(receipt['metrics']==obs and obs['all_variants_violated']==len(tables['capacity.csv'])==24
            and receipt['confirmed']==len(read(SOURCES)['sources']),'Project bound')
    return obs


def run(root,out):
    out = private_directory(out)
    verified = confirm(root)
    obs,tab = study()
    tab['checked.csv'] = verified
    rec = dict(sha256_lf=fingerprints(FILES),metrics=obs,
               confirmed=len(set(x['source'] for x in verified)))
    validate(rec)
    return finish(out,rec,tab)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',type=Path)
    cli.add_argument('--input',type=Path)
    cli.add_argument('--out',type=Path)
    a=cli.parse_args()
    if a.fetch:
        print(fetch(a.fetch))
    elif a.input and a.out:
        print(run(a.input,a.out)['metrics'])
    else:
        require(not (a.input or a.out),'Specify both folders')
        print(validate(read(OUT)))
