"""Package 216 independent audit. Decode OOXML, never import the extraction program."""
import csv
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

DOC = Path(__file__).resolve().parents[1]/'references/lc_evidence_emp216_20261225.json'
PLAN = json.loads(DOC.read_text(encoding='utf-8'))
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
EPOCH = date(1899, 12, 30)
COLUMNS = 'BCDEFGHIJKLMNOPQRSTWX'
EXPECTED = dict(zip(COLUMNS, (2230,2612,2230,1303,1728,4452,1303,1304,4432,1304,3859,
                             1943,1469,1069,1303,1304,1069,2707,1469,1093,1093), strict=True))
PERIODS = [f'{2005+j//12:04}-{1+j%12:02}' for j in range(259)]
DAILY = 'day column series unit raw value excel_row'.split()
MONTHLY = 'month column series unit count first_day last_day mean last low high partial thin'.split()
HASHES = {'compact':'eff4d8f6e38f0fda554c2f740acea4e2357aed618dda544437bfed828ebb2f65',
          'expanded':'b7085d2b9d4db9929aa65c3de7ee562c116a4c8c4b4a6fc08179d30670a1ff0c'}


def check(condition, context):
    if not condition:
        raise ValueError(context)


def decode(c, strings):
    value = c.findtext(NS+'v')
    kind = c.get('t', 'n')
    if kind=='s':
        return strings[int(value)]
    check(kind=='n' and c.find(NS+'f') is None, 'Only raw numbers or shared text')
    return value


def calendar(serial):
    check(serial.isdigit() and int(serial)>60, 'Whole post-February 1900 date')
    return EPOCH + timedelta(days=int(serial))


def unpack(path):
    with ZipFile(path) as package:
        def xml(name):
            return ET.fromstring(package.read(name))
        b = xml('xl/workbook.xml')
        check(b.find(NS+'workbookPr').get('date1904','0') in ('0','false'), 'Excel epoch')
        sheet, = b.iter(NS+'sheet')
        where, = [e.get('Target') for e in xml('xl/_rels/workbook.xml.rels')
                  if e.get('Id')==sheet.get(REL)]
        check(where=='worksheets/sheet1.xml' and sheet.get('state','visible')=='visible',
              'Single visible worksheet')
        styles = xml('xl/styles.xml')
        formats = {r.get('numFmtId'):r.get('formatCode') for r in styles.iter(NS+'numFmt')}
        s = styles.find(NS+'cellXfs')
        strings = [''.join(t.text or '' for t in r.iter(NS+'t'))
                   for r in xml('xl/sharedStrings.xml').iter(NS+'si')]
        data = xml('xl/'+where)
    check(data.find('.//'+NS+'f') is None and
          not any(c.get('hidden')=='1' for c in data.iter(NS+'col')), 'Plain source columns')
    matrix = {}
    for row in data.iter(NS+'row'):
        ix = int(row.get('r'))
        check(ix not in matrix and row.get('hidden')!='1', 'Unique visible row')
        v = {}
        for c in row.iter(NS+'c'):
            ref = c.get('r')
            letter = ref[0]
            check(ref==letter+str(ix) and letter not in v, 'Excel coordinates')
            if ix in range(5,5310) and letter=='A':
                code = formats[s[int(c.get('s'))].get('numFmtId')]
                check(code.replace('\\','')=='yyyy-mm-dd', 'Date formatting')
            v[letter] = decode(c, strings)
        matrix[ix] = v
    check(list(matrix)==[*range(1,5310),5311] and set(matrix[5311])=={'A'},
          'Four headers, 5305 dated rows, gap, footer')
    return matrix


def pair(folder):
    found = {sha256(f.read_bytes()).hexdigest():f for f in folder.glob('*.xlsx')}
    check(set(HASHES.values())<=found.keys(), 'Two original SHA-256 hashes')
    small, large = [unpack(found[HASHES[k]]) for k in ('compact','expanded')]
    for ix in range(1,5310):
        a, b = small[ix], large[ix]
        expanded = {chr(ord(k)+(k>'K')):v for k,v in a.items()}
        check(expanded=={k:v for k,v in b.items() if k!='L'} and
              set(b)==set('ABCDEFGHIJKLMNOPQRSTUVWX'), f'Full raw text / null alignment at {ix}')
        check(b['S']==b['U'] and b['T']==b['V'], f'Exact duplicated columns at {ix}')
    check([large[j]['A'] for j in range(1,5)]==['指标名称','频率','单位','来源'],
          'Header order')
    for c in COLUMNS:
        obj = PLAN['series'][c]
        check([obj[k] for k in ('name','frequency','unit','source')]==
              [large[i][c] for i in range(1,5)], f'Label / units / source at {c}')
    return large


def unit(c, text):
    if c=='L':
        check(text=='元', 'Equity quote')
        return '元', 1
    check(text in ('万元/吨','元/吨'), 'Physical commodity price')
    return '元/吨', 10000 if text=='万元/吨' else 1


def independent(matrix):
    series = {}
    groups = defaultdict(list)
    dates = []
    for i in range(5,5310):
        row = matrix[i]
        t = calendar(row['A'])
        day = t.isoformat()
        dates.append(t)
        check(any(row[c] is not None for c in COLUMNS), 'Expected nonblank date')
        for c in COLUMNS:
            if row[c] is None:
                continue
            raw = Decimal(row[c])
            name, factor = unit(c, matrix[3][c])
            check(raw.is_finite() and raw>0, f'Invalid price {i} {c}')
            y = raw*factor
            series[day,c] = (raw, y, i, name)
            groups[c,day[:7]].append((day, y))
    check(dates==sorted(set(dates)) and dates[0]==date(2005,1,4) and dates[-1]==date(2026,7,6)
          and sum(d.weekday()>4 for d in dates)==49, 'Calendar')
    check(Counter(c for d,c in series)==EXPECTED and len(series)==41276 and
          sum(date.fromisoformat(d).weekday()>4 for d,c in series)==172,
          'Observations and weekend quotes by source')
    check(len(groups)==2584 and sum(len(g)<10 for g in groups.values())==807, 'Nonempty months')
    return series, groups


def close(x, y, context):
    # The XML records the original decimal token, while the tables serialize
    # binary64. Permit rounding only at the last few significant digits.
    val = Decimal(x)
    check(val.is_finite() and abs(val-y)<=Decimal('5e-14')*abs(y), context)


def table(file, fields):
    with file.open(encoding='utf-8-sig', newline='') as fh:
        data = csv.DictReader(fh)
        check(data.fieldnames==fields, f'Fields of {file.name}')
        for row in data:
            check(None not in row and None not in row.values(), 'Malformed CSV')
            yield row


def daily(out, values):
    seen = set()
    for row in table(out/'daily.csv', DAILY):
        key = row['day'], row['column']
        check(key in values and key not in seen, 'Unknown, filled or repeated day '+str(key))
        seen.add(key)
        raw, scaled, ix, name = values[key]
        check(row['series']==PLAN['series'][key[1]]['series'] and row['unit']==name and
              int(row['excel_row'])==ix, 'Daily label '+str(key))
        close(row['raw'], raw, 'Source number '+str(key))
        close(row['value'], scaled, 'Converted number '+str(key))
    check(seen==set(values), 'All nonempty source cells')


def check_month(row, entries, endpoints):
    n = len(entries)
    key = row['month'], row['column']
    check(int(row['count'])==n and int(row['partial'])==int(key[0] in endpoints)
          and int(row['thin'])==int(n<10), 'Count / boundary flags '+str(key))
    if not n:
        check(all(row[field]=='' for field in MONTHLY[5:11]), 'No filled month '+str(key))
        return
    dates, y = zip(*entries, strict=True)
    check(row['first_day']==dates[0] and row['last_day']==dates[-1], 'Observation days '+str(key))
    for f, amount in zip(('mean','last','low','high'), (sum(y)/n,y[-1],min(y),max(y)), strict=True):
        close(row[f], amount, 'Monthly '+f+' '+str(key))


def monthly(out, groups):
    unseen = {(c,t) for c in COLUMNS for t in PERIODS}
    bounds = {}
    inside = {}
    for c in COLUMNS:
        periods = [t for t in PERIODS if (c,t) in groups]
        bounds[c] = (periods[0], periods[-1])
        gap = PERIODS.index(periods[-1])-PERIODS.index(periods[0])+1-len(periods)
        if gap:
            inside[c] = gap
    check(inside=={'G':16,'J':17}, 'Internal missing months')
    for row in table(out/'monthly.csv', MONTHLY):
        key = c, t = row['column'], row['month']
        check(key in unseen, 'Unexpected or duplicate month '+str(key))
        unseen.remove(key)
        check(row['series']==PLAN['series'][c]['series'] and row['unit']==('元' if c=='L' else '元/吨'),
              'Monthly label '+str(key))
        check_month(row, groups.get((c,t), []), bounds[c])
    check(not unseen, 'All monthly grid points')


def audit(folder, out):
    matrix = pair(folder)
    series, groups = independent(matrix)
    print('Verified two OOXML sources, 5305 dates, 21 distinct series', flush=True)
    daily(out, series)
    monthly(out, groups)
    print('Verified 41276 raw and converted observations, 5439 monthly rows, 2855 empty months')


if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1]!='--local':
        raise SystemExit('Usage: python -m tests.test_lc_emp216_xml --local SOURCE_DIR TABLE_DIR')
    audit(Path(sys.argv[2]), Path(sys.argv[3]))
