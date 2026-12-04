"""Rebuild the BF16 NN acceptance workbook from its case list and archived timings."""
import argparse
import csv
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path('/workspace')
RELEASE = ROOT / 'bf16_nn_steady_release'
FINISH = RELEASE / 'decode_finish_20261202'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'v7_coverage/exports'))
import export_groupgemm_excel as excel  # Existing OOXML styles and cached formula writer.

PREFILL = RELEASE / 'prefill_policy_20261127_archive/policy_prefill_incremental_1193.csv'
MEAN = ROOT / 'myy-decode/bf16_nn/antigravity_validation/decode_mean30/result.json'
ROUND1 = RELEASE / 'decode_opt_round1/bench_16_lps20_results.json'
CONTROL = FINISH / 'finish_qualification/report.json'
TEN = FINISH / 'strict0621_transposed_20261204/ten/report.json'
FROZEN = RELEASE / 'BF16_NN_GroupGEMM_Matmul_1193_对比.xlsx'
TARGET = RELEASE / 'BF16_NN_GroupGEMM_Matmul_1191_对比.xlsx'
NS = {'s': excel.NS}


def read_cases():
    with (HERE / 'cases.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    cases = {int(r['case_id'].removeprefix('case_')): r for r in rows}
    if len(rows) != len(cases) or set(cases) != set(range(1, 1194)) - {1188, 1189}:
        raise ValueError('Unexpected BF16 NN acceptance IDs')
    if Counter(r['phase'] for r in rows) != {'prefill': 310, 'decode': 881}:
        raise ValueError('Unexpected phase counts')
    return cases


def read_measurements():
    with PREFILL.open(encoding='utf-8-sig') as stream:
        data = {int(r['ID']): (float(r['CK_ms']), int(r['instance_id']), 'Prefill 11-27')
                for r in csv.DictReader(stream) if r['phase'] == 'prefill'}
    for r in json.loads(MEAN.read_bytes())['results']:
        data[r['id']] = (r['mean_ms'], r['instance_id'], 'Decode mean30')
    for r in json.loads(ROUND1.read_bytes())['rows']:
        arm = r['round1_3x20']
        data[r['id']] = (arm['ms'], arm['inst'], 'Decode 第一轮 3×20')
    control = next(r for r in json.loads(CONTROL.read_bytes())['timing'] if r['id'] == 211)
    data[211] = (control['new_ms'], control['rounds'][0][1]['instance'], 'Decode 对照 3×20')
    for case_id, r in json.loads(TEN.read_bytes())['results'].items():
        data[int(case_id)] = (r['median_ms'], r['instance'], 'Decode 最终十条 3×20')
    return data


def detail(book, cases, measurements):
    root = ET.fromstring(book.read('xl/worksheets/sheet1.xml'))
    data = root.find('s:sheetData', NS)
    title, header, *entries, footer = list(data)
    title.find('s:c/s:is/s:t', NS).text = f'BF16 NN · {len(cases)} shapes'
    last = len(cases) + 2
    for col, name in [('S', '实测实例'), ('T', 'CK 计时来源')]:
        excel.cell(header, col + '2', name, 6)
    excel.node(root.find('s:cols', NS), 'col', {'min': 19, 'max': 20, 'width': 24, 'customWidth': 1})
    data[:] = [title, header]
    ratios = {}
    paired = set()
    for row in entries:
        cells = {c.get('r').rstrip('0123456789'): c for c in row}

        def value(col):
            return cells[col].findtext('s:v', namespaces=NS)

        case_id = int(value('A'))
        if case_id not in cases:
            continue
        case = cases[case_id]
        dims = [int(value(k)) for k in 'BCDE']
        if dims != [int(case[k]) for k in ('m','n','k','groups')] or case['phase'] != cells['F'].findtext('s:is/s:t', namespaces=NS):
            raise ValueError(f'Frozen shape mismatch for {case_id}')
        old = row.get('r')
        new = str(len(ratios) + 3)
        row.set('r', new)
        for col, c in cells.items():
            c.set('r', col + new)
            formula = c.find('s:f', NS)
            if formula is not None and old != new:
                # Each detail formula references only cells on its own row.
                formula.text = re.sub(r'([A-Z]+)' + old + r'(?!\d)', r'\g<1>' + new, formula.text)
        ms, instance, source = measurements[case_id]
        gg = float(value('G'))
        mm = float(value('N')) if value('N') else None
        fastest = min(gg, mm) if mm is not None else gg
        if mm is not None:
            paired.add(case_id)
        ratios[case_id] = fastest / ms
        for col, num in [('K', ms), ('L', 2 * math.prod(dims) / (ms * 1e9)), ('M', gg / ms),
                         ('P', max(float(value('H')), float(value('O') or 0))), ('R', ratios[case_id])]:
            c = cells[col]
            c.attrib.pop('t', None)
            c.find('s:v', NS).text = repr(num)
        cells['K'].set('s', '9')
        cells['P'].find('s:f', NS).text = f'MAX(H{new},O{new})'
        excel.cell(row, 'S' + new, instance, 8)
        excel.cell(row, 'T' + new, source, 8)
        data.append(row)
    if set(ratios) != set(cases) or len(paired) != 1178:
        raise ValueError('Frozen baseline coverage mismatch')
    # Update the visible-row counter, printable range and filter to match the manifest.
    bottom = last + 2
    footer.set('r', str(bottom))
    for c in footer:
        col = c.get('r').rstrip('0123456789')
        c.set('r', f'{col}{bottom}')
        if col in ('G', 'P'):
            index, ref, count = (103, 'A', len(cases)) if col == 'G' else (102, 'N', len(paired))
            c.find('s:f', NS).text = f'SUBTOTAL({index},{ref}3:{ref}{last})'
            c.find('s:v', NS).text = str(count)
    data.append(footer)
    root.find('s:dimension', NS).set('ref', f'A1:T{bottom}')
    for c in root.findall('s:mergeCells/s:mergeCell', NS):
        if c.get('ref').startswith('A1197:'):
            c.set('ref', f'A{bottom}:F{bottom}')
    for c in root.findall('s:conditionalFormatting', NS):
        col = c.get('sqref')[0]
        c.set('sqref', f'{col}3:{col}{last}')
        if col == 'R':
            green, yellow, _ = c.findall('s:cfRule/s:formula', NS)
            green.text = 'AND(ISNUMBER(R3),R3>1)'
            yellow.text = 'AND(ISNUMBER(R3),R3>=0.8,R3<=1)'
    table = ET.fromstring(book.read('xl/tables/table1.xml'))
    for t in [table, table.find('s:autoFilter', NS)]:
        t.set('ref', f'A2:T{last}')
    columns = table.find('s:tableColumns', NS)
    for name in ('实测实例', 'CK 计时来源'):
        excel.node(columns, 'tableColumn', {'id': len(columns) + 1, 'name': name})
    columns.set('count', str(len(columns)))
    return root, table, ratios, paired


def summary(cases, ratios, paired):
    root, data = excel.sheet('F5', [20, 17, 19, 22, 20, 18])
    last = len(cases) + 2
    for n, labels in [(1, ['BF16 NN 验收汇总']), (2, ['范围', 'shape 数', '双 BLAS', '仅 GroupGEMM', 'R > 1', 'R ≤ 1'])]:
        row = excel.node(data, 'row', {'r': n})
        for j, label in enumerate(labels, 1):
            excel.cell(row, excel.column(j) + str(n), label, 6)
    for n, phase in enumerate(('prefill', 'decode', '合计'), 3):
        row = excel.node(data, 'row', {'r': n})
        excel.cell(row, f'A{n}', phase, 8)
        ids = {i for i, r in cases.items() if phase == '合计' or r['phase'] == phase}
        count = len(ids)
        both = len(ids & paired)
        wins = sum(ratios[i] > 1 for i in ids)
        phase_test = f"'明细'!$F$3:$F${last},A{n}"
        forms = [f'COUNTIF({phase_test})', f'COUNTIFS({phase_test},\'明细\'!$N$3:$N${last},">0")',
                 f'B{n}-C{n}', f'COUNTIFS({phase_test},\'明细\'!$R$3:$R${last},">1")', f'B{n}-E{n}']
        for col, number, formula in zip('BCDEF', [count, both, count-both, wins, count-wins], forms):
            if phase == '合计':
                formula = f'SUM({col}3:{col}4)'
            excel.cell(row, f'{col}{n}', number, 8, formula)
    excel.merges(root, ['A1:F1'])
    return root


def notes():
    rows = [('BF16 NN 验收口径', '2026-12-04'),
            ('统计范围', '采用 cases.csv 中的原始 ID。310 条 Prefill，881 条 Decode。'),
            ('移出范围', '1188、1189 均为 G64、N256、K512，M 分别为 512、1024。'),
            ('BLAS 比较', '双基线取最快耗时。缺 Matmul 时采用 GroupGEMM。CK/Max 大于 1 表示 CK 更快。'),
            ('统计性质', '逐行汇总历史实测。最终构建 b6503c5 的联合复测覆盖最后十条 Decode。'),
            ('冻结 BLAS', str(FROZEN)), ('Prefill 11-27', str(PREFILL)), ('Decode mean30', str(MEAN)),
            ('Decode 第一轮 3×20', str(ROUND1)), ('Decode 对照 3×20（0211）', str(CONTROL)),
            ('Decode 最终十条 3×20', str(TEN))]
    root, data = excel.sheet(f'B{len(rows)}', [28, 135])
    for n, (name, desc) in enumerate(rows, 1):
        row = excel.node(data, 'row', {'r': n})
        excel.cell(row, f'A{n}', name, 6 if n == 1 else 14)
        excel.cell(row, f'B{n}', desc, 6 if n == 1 else 15)
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=TARGET)
    out = ap.parse_args().output.resolve()
    if out == FROZEN.resolve():
        ap.error('Choose a separate output from the frozen workbook')
    cases = read_cases()
    with ZipFile(FROZEN) as book, tempfile.TemporaryDirectory(dir=out.parent) as temp:
        worksheet, table, ratios, paired = detail(book, cases, read_measurements())
        updated = {'xl/worksheets/sheet1.xml': worksheet, 'xl/tables/table1.xml': table,
                   'xl/worksheets/sheet2.xml': summary(cases, ratios, paired), 'xl/worksheets/sheet3.xml': notes()}
        path = Path(temp) / out.name
        with ZipFile(path, 'w', ZIP_DEFLATED) as dest:
            for name in book.namelist():
                dest.writestr(name, excel.xml(updated[name]) if name in updated else book.read(name))
        path.replace(out)
    print(f'{out} | {len(cases)} cases | {len(paired)} paired | {sum(r > 1 for r in ratios.values())} above 1')


if __name__ == '__main__':
    main()
