// Zero-dependency crisp HiDPI Canvas chart renderer (flat engineering style)

const ChartKit = (() => {
  const FONT = '11px "Segoe UI", system-ui, sans-serif';
  const FONT_BOLD = '600 11px "Segoe UI", system-ui, sans-serif';
  const FONT_MONO = '11px "Cascadia Mono", Consolas, monospace';

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(240, Math.floor(rect.width));
    const height = Math.max(160, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawLegend(ctx, items, xStart, y) {
    ctx.font = FONT;
    let x = xStart;
    items.forEach((item) => {
      ctx.fillStyle = item.color;
      ctx.fillRect(x, y - 7, 10, 8);
      ctx.fillStyle = "#374151";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(item.label, x + 14, y - 3);
      x += 14 + ctx.measureText(item.label).width + 16;
    });
  }

  // 1. Multi-series Line Chart with optional horizontal thresholds & vertical markers
  function drawLineChart(canvas, opts) {
    const { ctx, width, height } = setupCanvas(canvas);
    const pad = { top: 28, right: 18, bottom: 32, left: 52 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const series = opts.series || [];
    const labels = opts.labels || [];
    const yMin = opts.yMin !== undefined ? opts.yMin : 0;
    const yMax = opts.yMax !== undefined ? opts.yMax : 100;
    const yTicks = opts.yTicks || 5;
    const yUnit = opts.yUnit || "";

    // Legend
    if (series.length > 0) {
      drawLegend(ctx, series.map((s) => ({ label: s.label, color: s.color })), pad.left, 14);
    }

    // Plot border & horizontal grid
    ctx.strokeStyle = "#e5e9f0";
    ctx.lineWidth = 1;
    ctx.font = FONT_MONO;
    ctx.fillStyle = "#6b7280";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let i = 0; i <= yTicks; i++) {
      const ratio = i / yTicks;
      const val = yMax - ratio * (yMax - yMin);
      const y = pad.top + ratio * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      const formatted = Math.abs(yMax - yMin) <= 3 ? val.toFixed(2) : val.toFixed(0);
      ctx.fillText(formatted + yUnit, pad.left - 6, y);
    }

    // Axes lines
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    // Optional horizontal threshold lines
    (opts.thresholds || []).forEach((th) => {
      if (th.value < yMin || th.value > yMax) return;
      const y = pad.top + ((yMax - th.value) / (yMax - yMin)) * plotH;
      ctx.save();
      ctx.strokeStyle = th.color || "#b91c1c";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = th.color || "#b91c1c";
      ctx.font = FONT_BOLD;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(th.label, pad.left + plotW - 4, y - 2);
      ctx.restore();
    });

    // Optional vertical milestone markers (for lead-time timeline)
    const maxLen = Math.max(labels.length, ...series.map((s) => s.data.length), 2);
    (opts.vMarkers || []).forEach((vm) => {
      const x = pad.left + (vm.index / (maxLen - 1)) * plotW;
      ctx.save();
      ctx.strokeStyle = vm.color || "#1d4ed8";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = vm.color || "#1d4ed8";
      ctx.font = FONT_BOLD;
      ctx.textAlign = vm.align || "left";
      ctx.textBaseline = "top";
      const textX = vm.align === "right" ? x - 4 : x + 4;
      ctx.fillText(vm.label, textX, pad.top + (vm.yOffset || 4));
      ctx.restore();
    });

    // X-axis labels
    if (labels.length > 0) {
      ctx.font = FONT_MONO;
      ctx.fillStyle = "#6b7280";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const step = Math.max(1, Math.ceil(labels.length / 6));
      for (let i = 0; i < labels.length; i += step) {
        const x = pad.left + (i / Math.max(1, labels.length - 1)) * plotW;
        ctx.fillText(labels[i], x, pad.top + plotH + 8);
      }
      if ((labels.length - 1) % step !== 0) {
        const xLast = pad.left + plotW;
        ctx.textAlign = "right";
        ctx.fillText(labels[labels.length - 1], xLast, pad.top + plotH + 8);
      }
    }

    // Plot series lines
    series.forEach((s) => {
      const pts = s.data || [];
      if (pts.length < 2) return;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      if (s.dashed) ctx.setLineDash([5, 3]);
      ctx.beginPath();
      pts.forEach((val, idx) => {
        const x = pad.left + (idx / Math.max(1, maxLen - 1)) * plotW;
        const clamped = Math.max(yMin, Math.min(yMax, val));
        const y = pad.top + ((yMax - clamped) / (yMax - yMin)) * plotH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    });
  }

  // 2. Vertical Bar Chart
  function drawBarChart(canvas, opts) {
    const { ctx, width, height } = setupCanvas(canvas);
    const pad = { top: 24, right: 16, bottom: 32, left: 48 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const labels = opts.labels || [];
    const values = opts.values || [];
    const colors = opts.colors || [];
    const yMin = opts.yMin !== undefined ? opts.yMin : 0;
    const yMax = opts.yMax !== undefined ? opts.yMax : Math.max(1, ...values) * 1.15;
    const yTicks = opts.yTicks || 4;
    const yUnit = opts.yUnit || "";
    const decimals = opts.decimals !== undefined ? opts.decimals : 2;

    // Gridlines
    ctx.strokeStyle = "#e5e9f0";
    ctx.lineWidth = 1;
    ctx.font = FONT_MONO;
    ctx.fillStyle = "#6b7280";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let i = 0; i <= yTicks; i++) {
      const ratio = i / yTicks;
      const val = yMax - ratio * (yMax - yMin);
      const y = pad.top + ratio * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(decimals > 1 ? 1 : decimals) + yUnit, pad.left - 6, y);
    }

    // Axes
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    // Bars
    const n = values.length;
    if (n === 0) return;
    const slotW = plotW / n;
    const barW = Math.max(10, Math.min(44, slotW * 0.62));

    for (let i = 0; i < n; i++) {
      const v = values[i];
      const clamped = Math.max(yMin, Math.min(yMax, v));
      const h = ((clamped - yMin) / (yMax - yMin)) * plotH;
      const x = pad.left + i * slotW + (slotW - barW) / 2;
      const y = pad.top + plotH - h;

      ctx.fillStyle = colors[i] || "#1d4ed8";
      ctx.fillRect(x, y, barW, h);

      // Value label
      ctx.fillStyle = "#1f2937";
      ctx.font = FONT_MONO;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(v.toFixed(decimals) + (opts.showUnitOnBar ? yUnit : ""), x + barW / 2, y - 3);

      // X label
      ctx.fillStyle = "#4b5563";
      ctx.font = FONT;
      ctx.textBaseline = "top";
      ctx.fillText(labels[i] || "", x + barW / 2, pad.top + plotH + 8);
    }

    // Threshold lines
    (opts.thresholds || []).forEach((th) => {
      if (th.value < yMin || th.value > yMax) return;
      const y = pad.top + ((yMax - th.value) / (yMax - yMin)) * plotH;
      ctx.save();
      ctx.strokeStyle = th.color || "#b91c1c";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = th.color || "#b91c1c";
      ctx.font = FONT_BOLD;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(th.label, pad.left + plotW - 4, y - 2);
      ctx.restore();
    });
  }

  // 3. Horizontal Bar Chart (great for Reach / Sector Impact & Cost Comparison)
  function drawHorizontalBarChart(canvas, opts) {
    const { ctx, width, height } = setupCanvas(canvas);
    const pad = { top: 14, right: 78, bottom: 24, left: opts.leftPad || 145 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const items = opts.items || [];
    const maxVal = opts.maxVal || Math.max(1, ...items.map((d) => d.value)) * 1.1;

    // Vertical gridlines
    ctx.strokeStyle = "#e5e9f0";
    ctx.lineWidth = 1;
    ctx.font = FONT_MONO;
    ctx.fillStyle = "#6b7280";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";

    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const ratio = i / ticks;
      const x = pad.left + ratio * plotW;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillText((ratio * maxVal).toFixed(0) + (opts.unit || ""), x, pad.top + plotH + 6);
    }

    const rowH = plotH / Math.max(1, items.length);
    const barH = Math.max(12, Math.min(24, rowH * 0.56));

    items.forEach((item, idx) => {
      const yCenter = pad.top + idx * rowH + rowH / 2;
      const w = Math.max(2, (Math.min(item.value, maxVal) / maxVal) * plotW);

      // Track
      ctx.fillStyle = "#eef2f6";
      ctx.fillRect(pad.left, yCenter - barH / 2, plotW, barH);

      // Bar
      ctx.fillStyle = item.color || "#1d4ed8";
      ctx.fillRect(pad.left, yCenter - barH / 2, w, barH);

      // Left label
      ctx.fillStyle = "#1f2937";
      ctx.font = FONT_BOLD;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(item.label, pad.left - 10, yCenter);

      // Right value
      ctx.fillStyle = "#111827";
      ctx.font = FONT_MONO;
      ctx.textAlign = "left";
      ctx.fillText(item.displayValue || (item.value + (opts.unit || "")), pad.left + plotW + 8, yCenter);
    });
  }

  // 4. Grouped Bar Chart (side-by-side method comparison)
  function drawGroupedBarChart(canvas, opts) {
    const { ctx, width, height } = setupCanvas(canvas);
    const pad = { top: 28, right: 16, bottom: 34, left: 48 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const groups = opts.groups || [];
    const series = opts.series || [];
    const yMax = opts.yMax || 100;
    const yUnit = opts.yUnit || "";

    drawLegend(ctx, series.map((s) => ({ label: s.label, color: s.color })), pad.left, 14);

    // Grid
    ctx.strokeStyle = "#e5e9f0";
    ctx.lineWidth = 1;
    ctx.font = FONT_MONO;
    ctx.fillStyle = "#6b7280";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let i = 0; i <= 4; i++) {
      const ratio = i / 4;
      const val = yMax * (1 - ratio);
      const y = pad.top + ratio * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(0) + yUnit, pad.left - 6, y);
    }

    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    const groupW = plotW / Math.max(1, groups.length);
    const sCount = series.length;
    const innerPad = groupW * 0.16;
    const barW = Math.max(10, Math.min(34, (groupW - innerPad * 2) / sCount - 4));

    groups.forEach((gLabel, gi) => {
      const groupCenter = pad.left + gi * groupW + groupW / 2;
      const totalBarsW = sCount * barW + (sCount - 1) * 4;
      const startX = groupCenter - totalBarsW / 2;

      series.forEach((s, si) => {
        const val = s.data[gi] || 0;
        const h = (Math.min(val, yMax) / yMax) * plotH;
        const x = startX + si * (barW + 4);
        const y = pad.top + plotH - h;

        ctx.fillStyle = s.color;
        ctx.fillRect(x, y, barW, h);

        ctx.fillStyle = "#1f2937";
        ctx.font = FONT_MONO;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(val + yUnit, x + barW / 2, y - 3);
      });

      ctx.fillStyle = "#374151";
      ctx.font = FONT;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(gLabel, groupCenter, pad.top + plotH + 8);
    });
  }

  return {
    drawLineChart,
    drawBarChart,
    drawHorizontalBarChart,
    drawGroupedBarChart
  };
})();
