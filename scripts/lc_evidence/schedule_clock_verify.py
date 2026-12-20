"""Independent replay of archived baseline and augmented forecasts by augmented least squares."""
import argparse
from pathlib import Path

import numpy as np

from . import schedule_clock as study
from .record import close, mapped, read, require, rows


def prediction(train,current,fields):
    def extract(r):
        return [float(r[k]) for k in fields]
    data = np.array([extract(r) for r in train])
    y = np.array([float(r['y']) for r in train])
    n = len(train)
    sd = data.std(axis=0)
    keep = sd>1e-12
    z = np.vstack([data,extract(current)])-data.mean(axis=0)
    z = z[:,keep]/sd[keep]
    x = np.column_stack([np.ones(n),z[:-1]])
    penalty = np.column_stack([np.zeros(keep.sum()),np.sqrt(n)*np.eye(keep.sum())])
    fit = np.linalg.lstsq(np.vstack([x,penalty]),np.r_[y,np.zeros(keep.sum())],rcond=None)[0]
    return float(np.r_[1.,z[-1]]@fit)


def verify(folder):
    v = study.validate(read(study.OUT))
    require(read(folder/'audit.json')==v,'Local run')
    tables = {k:rows(folder/k,h) for k,h in v['local_sha256'].items()}
    count,worst = 0,0.
    for key,bundle in v['experiments'].items():
        for mode in ('expanding','rolling','locked','delayed'):
            tag = 'delayed' if mode=='delayed' else 'main'
            records = [r for r in tables['visibility.csv'] if r['case']==key and r['clock']==tag]
            index = mapped(records,'month')
            dates = bundle[mode]['months']
            for model in ('baseline','augmented'):
                subset = [a for a in tables['predictions.csv'] if a['case']==key and
                          a['mode']==mode and a['model']==model]
                require([r['month'] for r in subset]==dates,'All predictions')
                errors = []
                for row in subset:
                    t = index[row['month']]
                    cutoff = index[dates[0]]['origin'] if mode=='locked' else t['origin']
                    require(t['lag_date']<=t['origin']==row['origin']<t['release'] and
                            t['quote_end']<t['origin'][:10] and cutoff==row['cutoff'],'Chronology')
                    tr = [a for a in records if a['release'][:10]<cutoff[:10]]
                    if mode=='rolling':
                        tr = tr[-8:]
                    require(len(tr)==int(row['trained']) and row['training']=='|'.join(a['month'] for a in tr),
                            'Training membership')
                    fields = ['days','spring','return_month','sin','cos','previous','spot','ore']
                    if key in ('steel_lc','smm_lfp','steel_lfp','smm_lfp_control'):
                        fields.append('lag')
                    if key.endswith('_control'):
                        fields.append('lfp_plan')
                    if model=='augmented':
                        fields.append('signal')
                    yhat = prediction(tr,t,fields)
                    worst = max(worst,abs(yhat-float(row['prediction'])))
                    errors.append(yhat-float(t['y']))
                    count += 1
                q = bundle[mode]['errors'][model]
                close(float(np.mean(np.abs(errors))),q['mae'],1e-10)
                close(float(np.mean(np.square(errors))**.5),q['rmse'],1e-10)
    require(count==678 and worst<1e-10,'Sequential replay')
    return count,worst


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True)
    print(verify(parser.parse_args().folder))
