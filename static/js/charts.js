/* Responsive SVG charts. Metrics and method records come from the project page tables. */
(() => {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const color = {
    ink: "#182230",
    muted: "#586676",
    axis: "#c3cdda",
    grid: "#e3e8ed",
    accent: "#245589",
    accentDark: "#163e68",
    highlight: "#f0f5fa",
    robot: "#c3cdda",
  };
  const neutralBars = ["#aab6c3", "#8796a7", "#65768b", "#435871"];
  const blueBars = ["#8da8c3", "#6a8aab", "#47749f", "#245589"];

  /* Benchmark records from the project page. */
  const dojo = [
    { name: "NativeRUA-9B (Ours, 32k)", woOpen: 52.9, all5: 51.3, scoreWo: 61.7, scoreAll: 59.8, dims: "Gen 41.6 · Prec 66.5 · Long 46.8 · Mem 56.6 · Open 44.8", ours: true },
    { name: "Logic-S0.5 (Top WAM)", woOpen: 47.2, all5: 42.4, scoreWo: 54.5, scoreAll: 48.4, dims: "Gen 39.3 · Prec 37.3 · Long 44.9 · Mem 67.0 · Open 23.2" },
    { name: "Era0 (Top VLA)", woOpen: 43.4, all5: 38.6, scoreWo: 49.8, scoreAll: 43.8, dims: "Gen 41.7 · Prec 36.1 · Long 39.7 · Mem 56.3 · Open 19.2" },
    { name: "GPT-6 Astra (uni-robot-agent)", woOpen: 43.2, all5: 46.7, scoreWo: 49.2, scoreAll: 51.9, dims: "Gen 31.9 · Prec 20.8 · Long 39.6 · Mem 80.6 · Open 60.4 (252 eps)" },
    { name: "DeepSeek-V4.1-Flash (552B, ZS)", woOpen: 21.4, all5: 25.0, scoreWo: 28.6, scoreAll: 31.3, dims: "Gen 16.3 · Prec 6.7 · Long 12.6 · Mem 50.0 · Open 39.6" },
    { name: "π0.5 (VLA)", woOpen: 8.2, all5: 6.9, scoreWo: 13.8, scoreAll: 11.4, dims: "Gen 8.2 · Prec 5.5 · Long 14.7 · Mem 4.6 · Open 1.7" },
    { name: "PEAR (27B, 256k)", woOpen: null, all5: 5.5, scoreWo: null, scoreAll: null, dims: "Reported All 5-Dim SR: 5.5% (540 eps)" },
  ];

  const twin = [
    { name: "NativeRUA-9B\n(Ours, RGB)", clean: 70.8, rand: 55.6, avg: 63.2, note: "Pure RGB · Zero external modules · Clean-only training", ours: true },
    { name: "π0.5\n(VLA, RGB)", clean: 70.7, rand: 46.0, avg: 58.3, note: "VLA · Clean-only training" },
    { name: "OLA-Geo\n(WAM, RGB)", clean: 83.0, rand: 33.6, avg: 58.3, note: "WAM · Strong clean, sharp OOD drop (-49.4 pp)" },
    { name: "RoboHarness-RL\n(9B, RGB-D)", clean: 44.0, rand: 38.0, avg: 41.0, note: "RGB-D + SAM 3 + GraspNet · Clean-only" },
    { name: "Qwen3.5-27B\n(LiteHarness ZS)", clean: 33.2, rand: 29.6, avg: 31.4, note: "Zero-shot · RGB-D + SAM 3 + GraspNet" },
  ];

  const libero = [
    { name: "NativeRUA-9B\n(Ours, 32k)", std: 95.8, pro: 74.2, plus: 83.3, avg: 84.4, note: "Pure RGB · 9B / 32k · 19,930 official episodes", ours: true },
    { name: "π0.5\n(VLA, 3B)", std: 96.9, pro: 53.3, plus: 85.7, avg: 78.6, note: "VLA · Strong Plus, -20.9 pp behind on LIBERO-PRO" },
    { name: "PEAR\n(27B / 256k)", std: 74.4, pro: 62.1, plus: 62.2, avg: 66.2, note: "3× larger model, 8× longer context · -18.2 pp avg" },
    { name: "OpenVLA-OFT\n(VLA, 7B)", std: 97.1, pro: 23.3, plus: 69.6, avg: 63.3, note: "VLA · Severe drop under LIBERO-PRO perturbations" },
  ];

  const tiers = [
    { name: "Uncached BF16 (Baseline)", vlm: 19.9, robot: 9.6, tok: "91.8 tok/s", call: "4.96 s/call", sr: "94.6%", vram: "19.8 GB", ours: false },
    { name: "Lossless Prefix + 7-Tok Speculative", vlm: 5.8, robot: 9.8, tok: "341.4 tok/s (3.7×)", call: "1.43 s/call", sr: "93.6%", vram: "20.4 GB", ours: false },
    { name: "FP8 Fused + Speculative", vlm: 3.7, robot: 9.7, tok: "810.0 tok/s (8.8×)", call: "0.88 s/call", sr: "93.4%", vram: "10.9 GB", ours: false },
    { name: "Mixed FP4/FP8 + Speculative", vlm: 3.1, robot: 9.8, tok: "1,009.7 tok/s (11.0×)", call: "0.75 s/call", sr: "92.8%", vram: "8.3 GB", ours: true },
  ];

  function svgNode(tag, attributes, content) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (content !== undefined) node.textContent = content;
    return node;
  }

  const tip = document.createElement("div");
  tip.className = "chart-tooltip";
  tip.hidden = true;
  tip.setAttribute("aria-hidden", "true");
  document.body.append(tip);
  let shownRow;
  let pinned = false;

  function hideTip() {
    shownRow?.setAttribute("aria-expanded", "false");
    shownRow = undefined;
    pinned = false;
    tip.hidden = true;
  }

  function showTip(row, lines, point) {
    if (shownRow !== row) {
      hideTip();
      shownRow = row;
      row.setAttribute("aria-expanded", "true");
      tip.replaceChildren(...lines.map((line, i) => {
        const entry = document.createElement(i === 0 ? "strong" : "p");
        entry.textContent = line;
        return entry;
      }));
      tip.hidden = false;
    }
    const {width, height} = tip.getBoundingClientRect();
    const anchor = row.getBoundingClientRect();
    const x = point?.clientX ?? anchor.left + Math.min(anchor.width / 2, 120);
    const y = point?.clientY ?? anchor.bottom;
    const left = Math.max(8, Math.min(window.innerWidth - width - 8, x + 12));
    const top = Math.max(8, y + height + 12 <= window.innerHeight ? y + 12 : y - height - 12);
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }

  document.addEventListener("pointerdown", (event) => {
    if (shownRow && !shownRow.contains(event.target)) hideTip();
  });
  window.addEventListener("scroll", hideTip, {passive: true, capture: true});
  window.addEventListener("resize", hideTip);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") hideTip();
  });

  function chartRow(svg, width, y, height, ours, lines) {
    const row = svgNode("g", {
      class: "chart-row",
      tabindex: "0",
      role: "button",
      "aria-label": lines.join(". "),
      "aria-expanded": "false",
    });
    if (ours) {
      row.append(svgNode("rect", {x: 2, y: y + 1, width: width - 4, height: height - 2, fill: color.highlight, rx: 2}));
    }
    row.append(svgNode("rect", {
      class: "chart-row-focus", x: 2, y: y + 1, width: width - 4, height: height - 2, rx: 2,
    }));
    svg.append(row);
    row.addEventListener("pointermove", (event) => {
      if (event.pointerType !== "touch" && !pinned) showTip(row, lines, event);
    });
    row.addEventListener("pointerleave", () => {
      if (shownRow === row && !pinned && !row.matches(":focus-visible")) hideTip();
    });
    row.addEventListener("focus", () => {
      if (row.matches(":focus-visible")) showTip(row, lines);
    });
    row.addEventListener("blur", () => {
      if (shownRow === row) hideTip();
    });

    function toggle() {
      if (shownRow === row && pinned) {
        hideTip();
      } else {
        showTip(row, lines);
        pinned = true;
      }
    }
    row.addEventListener("click", toggle);
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        toggle();
      }
    });
    return row;
  }

  function text(parent, content, x, y, options = {}) {
    const {fill = color.ink, size = 12, weight = 500, anchor = "start"} = options;
    parent.append(svgNode("text", {
      x, y, fill, "font-size": size, "font-weight": weight, "text-anchor": anchor,
    }, content));
  }

  function line(parent, x1, y1, x2, y2, stroke = color.grid) {
    parent.append(svgNode("line", {x1, y1, x2, y2, stroke, "stroke-width": 1, "aria-hidden": "true"}));
  }

  function bar(parent, x, y, width, height, fill) {
    parent.append(svgNode("rect", {x, y, width, height, fill, rx: 2, "aria-hidden": "true"}));
  }

  function grid(parent, scale, ticks, top, bottom) {
    ticks.forEach((tick) => line(parent, scale(tick), top, scale(tick), bottom));
  }

  function axis(parent, scale, ticks, y, unit) {
    const firstX = scale(ticks[0]);
    const lastX = scale(ticks.at(-1));
    line(parent, firstX, y, lastX, y, color.axis);
    ticks.forEach((tick) => {
      const x = scale(tick);
      line(parent, x, y, x, y + 4, color.axis);
      const anchor = tick === 0 ? "start" : "middle";
      text(parent, tick + unit, x, y + 18, {size: 11, fill: color.muted, anchor});
    });
  }

  function nameLabel(row, name, x, center, ours, compact) {
    const lines = name.split("\n");
    const firstY = compact ? center : center + 4 - (lines.length - 1) * 7;
    lines.forEach((label, i) => {
      text(row, label, x, firstY + i * 14, {
        size: i ? 11 : 12.5,
        weight: ours ? 700 : 550,
        fill: ours ? color.accentDark : i ? color.muted : color.ink,
      });
    });
  }

  function seriesColor(index, count, ours) {
    return (ours ? blueBars : neutralBars)[4 - count + index];
  }

  const dojoSeries = [
    {key: "woOpen", label: "Without Open-ended (RoboDojo-Agent)"},
    {key: "all5", label: "All five dimensions (RoboDojo-Sim)"},
  ];
  const twinSeries = [
    {key: "clean", label: "Clean"},
    {key: "rand", label: "Zero-shot randomized"},
    {key: "avg", label: "Average"},
  ];
  const liberoSeries = [
    {key: "std", label: "LIBERO"},
    {key: "pro", label: "LIBERO-PRO"},
    {key: "plus", label: "LIBERO-Plus"},
    {key: "avg", label: "Three-benchmark mean"},
  ];
  const percent = (value) => value.toFixed(1) + "%";

  function dojoDetails(row) {
    const details = [row.name];
    if (row.woOpen !== null) details.push("Without Open-ended: " + percent(row.woOpen) + " (score " + row.scoreWo + ")");
    const score = row.scoreAll === null ? "" : " (score " + row.scoreAll + ")";
    details.push("All five dimensions: " + percent(row.all5) + score, row.dims);
    return details;
  }

  function comparisonDetails(row, series) {
    return [row.name.replace("\n", " "), ...series.map(({key, label}) => label + ": " + percent(row[key])), row.note];
  }

  function buildComparison(width, {rows, series, maximum, ticks, title, details = comparisonDetails}) {
    const compact = width < 650;
    const padLeft = compact ? 10 : 242;
    const plotWidth = width - padLeft - 54;
    const scale = (value) => padLeft + plotWidth * value / maximum;
    const step = 18;
    const layouts = rows.map((seriesRow) => {
      const bars = series.map((item, index) => ({...item, index})).filter(({key}) => seriesRow[key] !== null);
      const titleHeight = compact ? (seriesRow.name.includes("\n") ? 35 : 22) : 0;
      return {seriesRow, bars, titleHeight, height: Math.max(43, titleHeight + bars.length * step + 13)};
    });

    const plotBottom = layouts.reduce((bottom, layout) => bottom + layout.height, 3);
    const height = plotBottom + 25;
    const svg = svgNode("svg", {width, height, viewBox: "0 0 " + width + " " + height, role: "group", "aria-label": title});
    let y = 3;

    layouts.forEach(({seriesRow, bars, titleHeight, height: rowHeight}) => {
      const row = chartRow(svg, width, y, rowHeight, seriesRow.ours, details(seriesRow, series));
      const top = y + titleHeight + (rowHeight - titleHeight - bars.length * step) / 2;

      nameLabel(row, seriesRow.name, 10, compact ? y + 16 : y + rowHeight / 2, seriesRow.ours, compact);
      grid(row, scale, ticks, top - 4, top + bars.length * step + 3);

      bars.forEach(({index, key}, i) => {
        const value = seriesRow[key];
        const end = scale(value);
        const mid = top + (i + 0.5) * step;
        bar(row, padLeft, mid - 5.5, end - padLeft, 11, seriesColor(index, series.length, seriesRow.ours));
        text(row, percent(value), end + 6, mid + 4, {
          fill: seriesRow.ours ? color.accentDark : color.ink,
          weight: seriesRow.ours ? 700 : 550,
        });
      });
      y += rowHeight;
    });
    axis(svg, scale, ticks, plotBottom + 3, "%");
    return svg;
  }

  const speedLabels = [
    "BF16 baseline", "BF16 + cache + draft", "FP8 + cache + draft", "FP4/FP8 + cache + draft",
  ];
  const seconds = (value) => value.toFixed(1) + " s";

  function buildSpeed(width) {
    const compact = width < 650;
    const left = compact ? 10 : 212;
    const plotWidth = width - left - (compact ? 55 : 142);
    const rowHeight = compact ? 64 : 52;
    const plotBottom = 8 + tiers.length * rowHeight;
    const height = plotBottom + 25;
    const scale = (value) => left + plotWidth * value / 32;
    const ticks = compact ? [0, 10, 20, 30] : [0, 5, 10, 15, 20, 25, 30];
    const svg = svgNode("svg", {
      width, height, viewBox: "0 0 " + width + " " + height,
      role: "group", "aria-label": "LIBERO episode time breakdown on one RTX 5090",
    });

    tiers.forEach((tier, i) => {
      const y = 5 + i * rowHeight;
      const total = tier.vlm + tier.robot;
      const share = Math.round(tier.vlm / total * 100);
      const row = chartRow(svg, width, y, rowHeight, tier.ours, [
        tier.name,
        "Total episode: " + seconds(total),
        "Model inference: " + seconds(tier.vlm) + " (" + share + "%)",
        "Simulated robot execution: " + seconds(tier.robot),
        "Decode throughput: " + tier.tok,
        "Time per call: " + tier.call,
        "GPU memory: " + tier.vram,
        "LIBERO-1200 success rate: " + tier.sr,
      ]);
      const mid = y + (compact ? 42 : rowHeight / 2);
      const fill = tier.ours ? color.accentDark : color.ink;
      nameLabel(row, speedLabels[i], 10, compact ? y + 17 : mid, tier.ours, compact);
      text(row, tier.call, width - 10, compact ? y + 17 : mid + 4, {
        fill, anchor: "end", weight: tier.ours ? 700 : 550,
      });
      grid(row, scale, ticks, mid - 13, mid + 13);

      const split = scale(tier.vlm);
      const end = scale(total);
      bar(row, left, mid - 9, split - left, 18, color.accent);
      bar(row, split, mid - 9, end - split, 18, color.robot);
      if (split - left >= 39) {
        text(row, seconds(tier.vlm), (split + left) / 2, mid + 4, {fill: "#fff", size: 11, anchor: "middle"});
      }
      if (end - split >= 39) {
        text(row, seconds(tier.robot), (end + split) / 2, mid + 4, {size: 11, anchor: "middle"});
      }
      text(row, seconds(total), end + 6, mid + 4, {fill, weight: tier.ours ? 700 : 550});
    });

    axis(svg, scale, ticks, plotBottom + 3, " s");
    return svg;
  }

  function mountChart(id, entries, build) {
    const host = document.getElementById(id);
    const legend = document.createElement("ul");
    legend.className = "chart-legend";
    legend.setAttribute("aria-label", "Chart legend");
    entries.forEach(({label, fill}) => {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "chart-swatch";
      swatch.style.backgroundColor = fill;
      swatch.setAttribute("aria-hidden", "true");
      item.append(swatch, document.createTextNode(label));
      legend.append(item);
    });
    const plot = document.createElement("div");
    plot.className = "chart-plot";
    host.replaceChildren(legend, plot);
    let drawnWidth = 0;
    function render() {
      const width = Math.floor(plot.clientWidth);
      if (width === 0 || width === drawnWidth) return;
      drawnWidth = width;
      hideTip();
      plot.replaceChildren(build(width));
    }
    render();
    if ("ResizeObserver" in window) {
      new ResizeObserver(render).observe(plot);
    } else {
      window.addEventListener("resize", render);
    }
  }

  function mountComparison(id, options) {
    const entries = options.series.map(({label}, i) => ({
      label, fill: seriesColor(i, options.series.length, false),
    }));
    mountChart(id, entries, (width) => buildComparison(width, options));
  }

  mountComparison("chart-robodojo", {
    rows: dojo, series: dojoSeries, maximum: 65, ticks: [0, 20, 40, 60],
    title: "RoboDojo success rates", details: dojoDetails,
  });
  mountComparison("chart-robotwin", {
    rows: twin, series: twinSeries, maximum: 90, ticks: [0, 20, 40, 60, 80],
    title: "RoboTwin 2.0 success rates",
  });
  mountComparison("chart-libero", {
    rows: libero, series: liberoSeries, maximum: 105, ticks: [0, 25, 50, 75, 100],
    title: "LIBERO, LIBERO-PRO and LIBERO-Plus success rates",
  });
  mountChart("chart-speed", [
    {label: "VLM inference", fill: color.accent},
    {label: "Simulated robot execution", fill: color.robot},
  ], buildSpeed);
})();

