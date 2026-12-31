#!/usr/bin/env python3
"""Plot the fixed-concurrency Matrix relative to llama.cpp (fig:new-e2e)."""

from matplotlib.figure import Figure
from matplotlib.patches import Patch

from serving_plot import COLORS, ENGINES, GOODPUT, arguments, export, load


WORKLOADS = {'owner': 'A   Owner', 'agentx': 'B   AgentX', 'freeinference': 'C   FreeInference'}
TIERS = (24, 48, 80)


def main():
    args = arguments(__doc__)
    cells = load(args, WORKLOADS, TIERS)
    groups = {(workload, tier): [cells[workload, tier, engine][0] for engine in ENGINES]
              for workload in WORKLOADS for tier in TIERS
              if all((workload, tier, engine) in cells for engine in ENGINES)}
    if not groups:
        raise SystemExit('No complete four-engine groups')
    sample = next(iter(groups.values()))[0]
    scope = f"{sample['duration_s']} s fast window" if sample['mode'] == 'fast' else 'Full replay'
    figure = Figure(figsize=(13.2, 7.4))
    figure.text(.065, .93, 'End-to-end performance  /  Four client lanes', fontsize=18, weight='bold', color='#142f43')
    figure.text(.065, .884, f'Qwen3.8-27B    •    {scope}    •    Requested server cap: 4    •    '
                f'{len(groups)}/9 complete groups', color='#40586c', fontsize=11)
    figure.legend(handles=[Patch(color=COLORS[key], label=value) for key, value in ENGINES.items()],
                  loc='upper right', bbox_to_anchor=(.985, .93), frameon=False, ncol=4, fontsize=10)
    grid = figure.add_gridspec(3, 3, left=.095, right=.98, top=.78, bottom=.155, wspace=.08, hspace=.16)
    for index, (field, title) in enumerate([('ttft_p50_s', 'TTFT p50  ↓'), ('tpot_p50_ms', 'TPOT p50  ↓'),
                                            (GOODPUT, 'Goodput  ↑')]):
        axes = []
        for column, (workload, label) in enumerate(WORKLOADS.items()):
            axis = figure.add_subplot(grid[index, column], sharey=axes[0] if axes else None)
            axes.append(axis)
            if index == 0:
                axis.set_title(label, weight='bold', pad=12, fontsize=12)
            if column == 0:
                axis.set_ylabel(title, weight='bold', fontsize=10)
            axis.set_xticks(range(3), [f'{tier} GB' for tier in TIERS])
            axis.tick_params(length=0, labelsize=9, labelleft=column == 0, labelbottom=index == 2)
            axis.set_xlim(-.5, 2.5)
            axis.spines[:].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis='y', color='#e3eaf1', linewidth=.7)
            axis.axhline(1, color='#70879a', linestyle='--', linewidth=.8, zorder=1)
            for position, tier in enumerate(TIERS):
                group = groups.get((workload, tier))
                if not group or any(row.get(field) is None for row in group) or group[0][field] == 0:
                    axis.axvspan(position - .48, position + .48, color='#f3f6fa')
                    axis.text(position, .5, 'Incomplete' if not group else 'N/A', ha='center', va='center',
                              transform=axis.get_xaxis_transform(), color='#70879a', fontsize=9)
                    continue
                for offset, row in enumerate(group):
                    ratio = row[field] / group[0][field]
                    axis.bar(position + (offset - 1.5) * .21, ratio, .19, color=COLORS[row['engine']])
        axes[0].set_ylim(bottom=0)
    figure.text(.065, .068, 'Each bar is the measured value divided by llama.cpp in the same group (dashed line = 1).'
                '    Goodput SLO: 5 s / 100 ms.', fontsize=10, color='#40586c')
    figure.text(.065, .03, 'Completed requests only. Effective server caps can be lower than 4; see CSV. '
                'Incomplete groups are not estimated.', fontsize=10, color='#40586c')
    export(args.output, 'new-e2e-c4', figure, [metrics for metrics, raw in cells.values()])


if __name__ == '__main__':
    main()
