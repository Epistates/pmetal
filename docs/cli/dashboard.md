# pmetal dashboard

Follow training in the terminal. Compare loss, learning rate, and throughput at the same recorded step, then inspect gradient norm and step time to investigate a change. The dashboard opens the Monitor tab of [pmetal tui](tui.md).

## Usage

```bash
pmetal dashboard [OPTIONS]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--metrics-file` | none | Training metrics JSONL file to follow (written by a trainer's `--log-metrics`) |

## Inspect a training run

For a local checkpoint in `./base`, start a run and write metrics to the output directory.

```bash
pmetal train --model ./base --dataset train.jsonl --output adapter --log-metrics metrics.jsonl
```

Once the metrics file exists, follow it from a second terminal in the same working directory.

```bash
pmetal dashboard --metrics-file adapter/metrics.jsonl
```

| Action | Mouse | Keyboard |
| --- | --- | --- |
| Inspect one sample across the plots | Hover to preview, click to pin, drag to move | `Left` or `Right` |
| Change the visible range | Scroll over a plot | `+` or `-` |
| Switch between throughput and diagnostics | **Diagnostics** or **Throughput** | `g` |
| Return to the full chart and latest sample | Double-click a plot or select **Follow** | `End` or `Esc` |
| Pause or resume incoming metrics | **Pause** or **Resume** | `p` |
| Clear displayed history | **reset** in the footer | `r` |

**Pin a sample to inspect a live run.** New steps continue to arrive while you inspect an earlier point. Pause skips incoming samples until you resume. Neither action pauses training. Clearing the display leaves the metrics file intact.

The plots show samples in recording order. PMetal thins long histories and retains the endpoints and pinned sample. Timing details depend on what the trainer reports. Missing readings appear as gaps. A warning counts non-finite loss values so a diverging run stays visible.

## See Also

- [Explore the terminal workspace](tui.md)
- [Configure a training run](train.md)
