#!/usr/bin/env python3
"""Plot the Owner 24 GB concurrency timeline and four-engine comparison (fig:conc)."""

import csv

from matplotlib.figure import Figure
from matplotlib.patches import Patch

from serving_plot import COLORS, ENGINES, GOODPUT, LANES, arguments, export, load


def timeline(raw, engine):
    records = sorted(raw['records'], key=lambda row: row['start'])
    origin = raw['observation']['start'] if 'observation' in raw else records[0]['start']
    ends = [0.0] * LANES
    rows = []
    for record in records:
        lane = record['trace'] % LANES
        start = record['start'] - origin
        if start < ends[lane] - 0.001:
            raise ValueError(f'{engine}: overlapping records in client lane {lane + 1}')
        ends[lane] = start + record['latency']
        rows.append(dict(engine=engine, lane=lane + 1, trace=record['trace'], request=record['req'],
                         start_s=start, first_token_s=start + record['ttft'], end_s=ends[lane]))
    return rows


def main():
    args = arguments(__doc__)
    cells = load(args, ['owner'], [24])
    if len(cells) != len(ENGINES) or any(not raw['records'] for metrics, raw in cells.values()):
        raise SystemExit('Need four verified Owner 24 GB cells with completed requests')
    stats = {engine: cells['owner', 24, engine][0] for engine in ENGINES}
    fast = stats['instinct']['mode'] == 'fast'
    seconds = min(90, min(values['wall_s'] for values in stats.values()))
    scope = f"{stats['instinct']['duration_s']} s fast window" if fast else 'Full replay'
    figure = Figure(figsize=(13.2, 6.2))
    figure.text(.055, .925, 'Four client lanes  /  Owner trajectory', fontsize=19, weight='bold', color='#142f43')
    figure.text(.055, .871, f'Qwen3.8-27B    •    24 GB    •    Requested server cap: 4    •    {scope}',
                fontsize=11, color='#40586c')
    left = figure.add_gridspec(2, 1, left=.075, right=.605, top=.735, bottom=.25, hspace=.66)
    rows = []
    for index, engine in enumerate(('sglang', 'instinct')):
        axis = figure.add_subplot(left[index])
        requests = timeline(cells['owner', 24, engine][1], engine)
        rows.extend(requests)
        count = sum(row['end_s'] <= seconds + 1e-6 for row in requests)
        for row in requests:
            start, first, end = row['start_s'], row['first_token_s'], row['end_s']
            axis.barh(row['lane'], first - start, left=start, height=.69, color='#c3cfdc')
            axis.barh(row['lane'], end - first, left=first, height=.69, color=COLORS[engine])
            axis.vlines(start, row['lane'] - .345, row['lane'] + .345, color='white', lw=.65)
        axis.set(xlim=(0, seconds), ylim=(LANES + .55, .45), yticks=range(1, LANES + 1))
        axis.set_ylabel('Client lane', fontsize=9)
        axis.set_title(f"{ENGINES[engine]}    /    {count} finished in {seconds:g} s    /    "
                       f"effective cap {stats[engine]['effective_cap']}", loc='left', fontsize=11, weight='bold')
        axis.set_axisbelow(True)
        axis.grid(axis='x', color='#dae1e9', lw=.7)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9)
    axis.set_xlabel('Seconds since replay start', fontsize=10)
    figure.legend(handles=[Patch(color=color, label=label) for color, label in
                           [('#c3cfdc', 'Waiting for first token'), (COLORS['sglang'], 'SGLang generation'),
                            (COLORS['instinct'], 'Pokemon generation')]],
                  loc='lower left', bbox_to_anchor=(.061, .103), ncol=3, frameon=False, fontsize=9)
    right = figure.add_gridspec(3, 1, left=.733, right=.965, top=.764, bottom=.132, hspace=.62)
    for index, (field, title) in enumerate([('ttft_p50_s', 'TTFT p50  (s)  ↓'),
                                            ('latency_mean_s', 'Mean latency  (s)  ↓'),
                                            (GOODPUT, 'Goodput  (req/s)  ↑')]):
        axis = figure.add_subplot(right[index])
        values = [stats[engine][field] for engine in ENGINES]
        bars = axis.barh(list(ENGINES.values()), values, color=list(COLORS.values()), height=.64)
        axis.bar_label(bars, fmt='%.3f' if field == GOODPUT else '%.2f', padding=5, fontsize=9)
        axis.set_xlim(0, max(values) * 1.25 or 1)
        axis.invert_yaxis()
        axis.set_title(title, loc='left', fontsize=11, weight='bold')
        axis.spines[:].set_visible(False)
        axis.set_xticks([])
        axis.tick_params(length=0, labelsize=9)
    note = 'Completed requests only; blank tails do not imply idle time.' if fast else 'Bars use the full replay.'
    figure.text(.055, .04, f'{note}    Goodput: TTFT ≤ 5 s and TPOT ≤ 100 ms.    Server cap is not batch size.',
                fontsize=9, color='#40586c')
    export(args.output, 'conc-c4', figure, stats.values())
    with (args.output / 'timeline.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
