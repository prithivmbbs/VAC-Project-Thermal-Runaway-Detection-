// Live ESP32 Wi-Fi Telemetry Client + Interactive Thermal Runaway Simulator
// Supports:
//   1. Thermal Runaway Simulator (customizable target cell, fault mode, severity)
//   2. Live ESP32 Wi-Fi JSON Feed (GET http://<ESP32-IP>/api/telemetry)

(() => {
  const MAX_HISTORY = 45;
  const N_VOLT_CH = 12;
  const N_NTC_CH = 24;

  const THRESHOLDS = {
    maxSafeTemp: 55.0,
    thermalStressTemp: 65.0,
    preRunawayDtDt: 1.0,
    criticalDtDt: 3.0,
    minCellV: 2.5,
    maxCellV: 4.35
  };

  let activeTab = "live";
  let dataSource = "sim"; // "sim" | "wifi"
  let isPaused = false;
  let scenario = "normal";
  let faultCellIdx = 4;
  let faultSeverity = 1.0;
  let tickCount = 0;
  let scenarioAge = 0;

  let espIp = localStorage.getItem("esp32_ip") || "10.147.83.235";
  let wifiConnected = false;
  let wifiBusy = false;

  const history = {
    labels: [],
    packV: [],
    minCellV: [],
    maxCellV: [],
    maxTemp: [],
    meanTemp: [],
    dtDt: [],
    risk: []
  };

  const state = {
    cellsV: new Array(N_VOLT_CH).fill(3.92),
    voltStatus: new Array(N_VOLT_CH).fill("OK"),
    cellsR: new Array(N_VOLT_CH).fill(32.0),
    prevCellsV: new Array(N_VOLT_CH).fill(3.92),

    ntcT: new Array(N_NTC_CH).fill(30.5),
    ntcStatus: new Array(N_NTC_CH).fill("OK"),
    prevNtcT: new Array(N_NTC_CH).fill(30.5),

    boardsOnline: 9,
    boardsTotal: 9,
    packCurrent: 12.4,
    packV: 47.04,
    maxTemp: 31.2,
    meanTemp: 30.5,
    maxDtDt: 0.04,
    riskScore: 4,
    ttrSec: null,
    statusCode: 0,
    statusText: "Normal",
    dtwNormal: 0.14,
    dtwStress: 1.85,
    dtwRunaway: 4.60,
    feedLog: []
  };

  function randNoise(amp) {
    return (Math.random() - 0.5) * 2 * amp;
  }

  function formatTime(sec) {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function pushHistory(label, minV, maxV) {
    history.labels.push(label);
    history.packV.push(state.packV);
    history.minCellV.push(minV);
    history.maxCellV.push(maxV);
    history.maxTemp.push(state.maxTemp);
    history.meanTemp.push(state.meanTemp);
    history.dtDt.push(state.maxDtDt);
    history.risk.push(state.riskScore);

    if (history.labels.length > MAX_HISTORY) {
      history.labels.shift();
      history.packV.shift();
      history.minCellV.shift();
      history.maxCellV.shift();
      history.maxTemp.shift();
      history.meanTemp.shift();
      history.dtDt.shift();
      history.risk.shift();
    }

    state.feedLog.unshift({
      time: label,
      source: dataSource === "wifi" ? "WIFI" : "SIM",
      packV: state.packV.toFixed(2),
      maxT: state.maxTemp.toFixed(1),
      deltaT: (state.maxTemp - state.meanTemp).toFixed(1),
      dtDt: state.maxDtDt.toFixed(2),
      risk: state.riskScore,
      statusCode: state.statusCode,
      statusText: state.statusText
    });
    if (state.feedLog.length > 20) state.feedLog.pop();
  }

  // ---- 1. THERMAL RUNAWAY SIMULATOR ----
  function stepSimulation() {
    tickCount += 1;
    scenarioAge += 1;

    for (let i = 0; i < N_VOLT_CH; i++) state.prevCellsV[i] = state.cellsV[i];
    for (let i = 0; i < N_NTC_CH; i++) state.prevNtcT[i] = state.ntcT[i];

    const ramp = Math.min(1, scenarioAge / 22);
    const sev = faultSeverity;

    if (scenario === "normal") {
      state.packCurrent = 11.8 + Math.sin(tickCount * 0.18) * 1.4 + randNoise(0.25);
    } else if (scenario === "imbalance") {
      state.packCurrent = 14.5 + Math.sin(tickCount * 0.2) * 1.2 + randNoise(0.3);
    } else if (scenario === "precursor") {
      state.packCurrent = 15.2 + randNoise(0.35);
    } else {
      state.packCurrent = 18.0 + ramp * 6.0 * sev + randNoise(0.5);
    }

    // 12 Voltage Channels
    for (let i = 0; i < N_VOLT_CH; i++) {
      const cellBiasV = ((i % 4) - 1.5) * 0.008;
      const isFaultCell = i === faultCellIdx;
      let targetV = 3.92 + cellBiasV - (tickCount * 0.00015) + randNoise(0.003);
      let targetR = 31.5 + (i % 4) * 1.1 + randNoise(0.4);

      if (scenario === "imbalance" && isFaultCell) {
        targetV -= (0.08 + ramp * 0.22) * sev + randNoise(0.006);
        targetR += (18.0 + ramp * 22.0) * sev;
      } else if (scenario === "precursor" && isFaultCell) {
        targetV -= (0.14 + ramp * 0.36) * sev + randNoise(0.01);
        targetR += (28.0 + ramp * 35.0) * sev;
      } else if (scenario === "runaway" && isFaultCell) {
        targetV -= (0.30 + ramp * 0.95) * sev + randNoise(0.018);
        targetR += (45.0 + ramp * 75.0) * sev;
      }

      targetV = Math.max(2.1, targetV);
      state.cellsV[i] = state.cellsV[i] + 0.30 * (targetV - state.cellsV[i]);
      state.cellsR[i] = state.cellsR[i] + 0.25 * (targetR - state.cellsR[i]);
      state.voltStatus[i] = "OK";
    }

    // 24 NTC Channels (NTC 0..11 sit on Cells 0..11; NTC 12..23 sit on secondary/tab points)
    for (let i = 0; i < N_NTC_CH; i++) {
      const cellPair = i % N_VOLT_CH;
      const isPrimaryFault = i === faultCellIdx;
      const isSecondaryFault = i === (faultCellIdx + 12);
      const isNeighbor = Math.abs(cellPair - faultCellIdx) === 1;

      let targetT = 30.8 + ((i % 3) - 1) * 0.45 + Math.sin(tickCount * 0.08 + i) * 0.25 + randNoise(0.12);

      if (scenario === "imbalance") {
        if (isPrimaryFault) targetT += (6.0 + ramp * 18.0) * sev;
        else if (isSecondaryFault) targetT += (3.5 + ramp * 11.0) * sev;
        else if (isNeighbor) targetT += ramp * 3.0 * sev;
      } else if (scenario === "precursor") {
        if (isPrimaryFault) targetT += (16.0 + ramp * 25.0) * sev;
        else if (isSecondaryFault) targetT += (10.0 + ramp * 16.0) * sev;
        else if (isNeighbor) targetT += ramp * 7.0 * sev;
      } else if (scenario === "runaway") {
        if (isPrimaryFault) targetT += (30.0 + ramp * 62.0) * sev;
        else if (isSecondaryFault) targetT += (20.0 + ramp * 42.0) * sev;
        else if (isNeighbor) targetT += ramp * 15.0 * sev;
      }

      const alpha = isPrimaryFault && scenario === "runaway" ? 0.36 : 0.28;
      state.ntcT[i] = state.ntcT[i] + alpha * (targetT - state.ntcT[i]);
      state.ntcStatus[i] = "OK";
    }

    // Aggregate metrics
    let sumV = 0, minV = 999, maxV = -999;
    for (let i = 0; i < N_VOLT_CH; i++) {
      sumV += state.cellsV[i];
      if (state.cellsV[i] < minV) minV = state.cellsV[i];
      if (state.cellsV[i] > maxV) maxV = state.cellsV[i];
    }

    let sumT = 0, maxT = -999, peakDtDt = -999;
    for (let i = 0; i < N_NTC_CH; i++) {
      sumT += state.ntcT[i];
      if (state.ntcT[i] > maxT) maxT = state.ntcT[i];
      const dt = state.ntcT[i] - state.prevNtcT[i];
      if (dt > peakDtDt) peakDtDt = dt;
    }

    if (scenario === "precursor") peakDtDt = Math.max(peakDtDt, (0.85 + ramp * 0.75) * sev);
    else if (scenario === "runaway") peakDtDt = Math.max(peakDtDt, (2.4 + ramp * 2.1) * sev);
    else if (scenario === "imbalance") peakDtDt = Math.max(peakDtDt, (0.22 + ramp * 0.35) * sev);

    state.boardsOnline = 9;
    state.boardsTotal = 9;
    state.packV = sumV;
    state.meanTemp = sumT / N_NTC_CH;
    state.maxTemp = maxT;
    state.maxDtDt = peakDtDt;

    if (scenario === "normal") {
      state.dtwNormal = 0.16 + Math.abs(randNoise(0.04));
      state.dtwStress = 1.92 + randNoise(0.08);
      state.dtwRunaway = 4.65 + randNoise(0.12);
      state.riskScore = Math.round(4 + Math.abs(randNoise(3)));
      state.ttrSec = null;
      state.statusCode = 0;
      state.statusText = "Normal";
    } else if (scenario === "imbalance") {
      state.dtwNormal = 1.15 + ramp * 0.85;
      state.dtwStress = Math.max(0.25, 0.85 - ramp * 0.45);
      state.dtwRunaway = Math.max(1.8, 3.4 - ramp * 1.1);
      state.riskScore = Math.min(75, Math.round((28 + ramp * 26) * sev));
      state.ttrSec = Math.max(120, Math.round(780 - ramp * 240));
      state.statusCode = 1;
      state.statusText = "Thermal Stress";
    } else if (scenario === "precursor") {
      state.dtwNormal = 2.6 + ramp * 1.1;
      state.dtwStress = 0.95;
      state.dtwRunaway = Math.max(0.30, 1.35 - ramp * 0.85);
      state.riskScore = Math.min(92, Math.round((62 + ramp * 22) * Math.min(1.2, sev)));
      state.ttrSec = Math.max(60, Math.round(360 - ramp * 150));
      state.statusCode = 2;
      state.statusText = "Pre-Runaway Warning";
    } else {
      state.dtwNormal = 4.3;
      state.dtwStress = 2.1;
      state.dtwRunaway = Math.max(0.10, 0.45 - ramp * 0.25);
      state.riskScore = Math.min(99, Math.round(88 + ramp * 11));
      state.ttrSec = Math.max(15, Math.round(95 - ramp * 65));
      state.statusCode = 3;
      state.statusText = "Critical Thermal Runaway";
    }

    pushHistory(formatTime(tickCount), minV, maxV);
  }

  // ---- 2. LIVE ESP32 WI-FI TELEMETRY POLLING ----
  async function pollWifiTelemetry() {
    if (wifiBusy) return;
    wifiBusy = true;
    const simDot = document.getElementById("sim-dot");
    const simLabel = document.getElementById("sim-label");

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 2500);

    try {
      let base = espIp.trim().replace(/\/+$/, "");
      if (!/^https?:\/\//i.test(base)) {
        base = "http://" + base;
      }
      if (window.location.protocol === "https:" && base.startsWith("http://")) {
        simDot.className = "sim-dot error";
        simLabel.textContent = "HTTPS Mixed-Content Blocked";
        document.getElementById("source-banner").innerHTML =
          `<strong>HTTPS Mixed Content Blocked:</strong> Vercel serves over <code>https://</code>, so browsers block plain <code>http://${espIp}</code>. Paste an <code>https://</code> tunnel URL (e.g. Cloudflare Tunnel: <code>cloudflared tunnel --url http://10.147.83.235</code>) or use <strong>Thermal Runaway Simulator</strong>.`;
        wifiBusy = false;
        return;
      }
      const res = await fetch(`${base}/api/telemetry`, { signal: controller.signal });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      wifiConnected = true;
      simDot.className = "sim-dot";
      simLabel.textContent = `ESP32 Live (${base.replace(/^https?:\/\//, "")})`;

      tickCount = data.seq || (tickCount + 1);
      state.boardsOnline = data.boards_online ?? 0;
      state.boardsTotal = data.boards_total ?? 9;
      state.packV = Number(data.pack_v || 0);
      state.maxTemp = Number(data.max_temp || 0);
      state.meanTemp = Number(data.mean_temp || 0);
      state.maxDtDt = Number(data.peak_dt_dt || 0);
      state.riskScore = Number(data.risk_score || 0);
      state.statusCode = Number(data.status_code || 0);
      state.statusText = data.status_text || "Normal";
      state.ttrSec = state.statusCode >= 2 ? 180 : null;

      let minV = 999, maxV = -999, validV = 0;
      (data.voltages || []).forEach((item, idx) => {
        if (idx < N_VOLT_CH) {
          state.prevCellsV[idx] = state.cellsV[idx];
          state.cellsV[idx] = Number(item.v || 0);
          state.voltStatus[idx] = item.status || "OK";
          if (state.voltStatus[idx] === "OK") {
            validV++;
            if (state.cellsV[idx] < minV) minV = state.cellsV[idx];
            if (state.cellsV[idx] > maxV) maxV = state.cellsV[idx];
          }
        }
      });
      if (validV === 0) { minV = 0; maxV = 0; }

      (data.ntcs || []).forEach((item, idx) => {
        if (idx < N_NTC_CH) {
          state.prevNtcT[idx] = state.ntcT[idx];
          state.ntcT[idx] = Number(item.t || 0);
          state.ntcStatus[idx] = item.status || "OK";
        }
      });

      // Derive DTW proxy visualization from live status
      state.dtwNormal = state.statusCode === 0 ? 0.18 : 1.5 + state.statusCode * 0.9;
      state.dtwStress = state.statusCode === 1 ? 0.35 : 1.8;
      state.dtwRunaway = state.statusCode >= 2 ? 0.45 : 4.2;

      const now = new Date();
      const ts = now.toTimeString().slice(0, 8);
      pushHistory(ts, minV, maxV);
      renderActiveTab();
    } catch (err) {
      clearTimeout(timer);
      wifiConnected = false;
      simDot.className = "sim-dot error";
      simLabel.textContent = "ESP32 Offline / Unreachable";
    } finally {
      wifiBusy = false;
    }
  }

  function statusClass(code) {
    if (code === 0) return "status-ok";
    if (code === 1) return "status-warn";
    return "status-danger";
  }

  function renderLiveTab() {
    const validVoltages = state.cellsV.filter((_, i) => state.voltStatus[i] === "OK");
    const minV = validVoltages.length ? Math.min(...validVoltages) : 0;
    const maxV = validVoltages.length ? Math.max(...validVoltages) : 0;
    const spreadMv = (maxV - minV) * 1000;
    const deltaT = state.maxTemp - state.meanTemp;

    document.getElementById("kpi-pack-v").textContent = `${state.packV.toFixed(2)} V`;
    document.getElementById("kpi-pack-v-sub").textContent = validVoltages.length
      ? `Spread: ${spreadMv.toFixed(0)} mV (${minV.toFixed(2)}–${maxV.toFixed(2)} V)`
      : "No active cell voltages";

    document.getElementById("kpi-max-t").textContent = `${state.maxTemp.toFixed(1)} °C`;
    document.getElementById("kpi-max-t-sub").textContent = `Mean: ${state.meanTemp.toFixed(1)} °C (ΔT +${deltaT.toFixed(1)} °C)`;

    document.getElementById("kpi-dtdt").textContent = `${state.maxDtDt >= 0 ? "+" : ""}${state.maxDtDt.toFixed(2)} °C/s`;
    document.getElementById("kpi-dtdt-sub").textContent = `Warn ≥ ${THRESHOLDS.preRunawayDtDt.toFixed(1)} | Crit ≥ ${THRESHOLDS.criticalDtDt.toFixed(1)} °C/s`;

    document.getElementById("kpi-current").textContent = dataSource === "wifi"
      ? `${state.boardsOnline} / ${state.boardsTotal} ADCs`
      : `${state.packCurrent.toFixed(1)} A`;
    document.getElementById("kpi-current-sub").textContent = dataSource === "wifi"
      ? "Bus0 (3V) + Bus1 (4T) + Bus2 (2T)"
      : "Simulated 12S Bench Load";

    document.getElementById("kpi-risk").textContent = `${state.riskScore}%`;
    document.getElementById("kpi-risk-sub").textContent = state.ttrSec !== null
      ? `Est. TTR: ~${Math.floor(state.ttrSec / 60)}m ${state.ttrSec % 60}s`
      : "Est. TTR: No runaway trend";

    const statusEl = document.getElementById("kpi-status");
    statusEl.innerHTML = `<span class="status-pill ${statusClass(state.statusCode)}">${state.statusText}</span>`;
    document.getElementById("kpi-status-sub").textContent = dataSource === "wifi"
      ? (wifiConnected ? `Wi-Fi Packet #${tickCount}` : "Waiting for ESP32...")
      : `Sim Packet #${tickCount}`;

    // 12-Channel Voltage Strip
    const cellGrid = document.getElementById("cell-strip");
    let cellsHtml = "";
    for (let i = 0; i < N_VOLT_CH; i++) {
      const v = state.cellsV[i];
      const st = state.voltStatus[i];
      const boardNum = Math.floor(i / 4) + 1;
      const pinNum = i % 4;
      let cls = "cell-box";
      if (st === "SATURATED" || st === "I2C_ERR" || st === "OFFLINE" || (st === "OK" && v < 3.35)) cls += " danger";
      else if (st === "NOISY" || (st === "OK" && (maxV - v) > 0.12)) cls += " warn";

      cellsHtml += `
        <div class="${cls}">
          <div class="cell-head">
            <span>CH${i}</span>
            <span>ADC${boardNum} A${pinNum}</span>
          </div>
          <div class="cell-main">${st === "OFFLINE" ? "---" : v.toFixed(3) + " V"}</div>
          <div class="cell-sub">${st}${dataSource === "sim" ? " | " + state.cellsR[i].toFixed(0) + " mΩ" : ""}</div>
        </div>
      `;
    }
    cellGrid.innerHTML = cellsHtml;

    // 24-Channel NTC Strip
    const ntcGrid = document.getElementById("ntc-strip");
    let ntcHtml = "";
    for (let i = 0; i < N_NTC_CH; i++) {
      const t = state.ntcT[i];
      const st = state.ntcStatus[i];
      const busLabel = i < 16 ? `B1-A${i % 4}` : `B2-A${i % 4}`;
      let cls = "cell-box";
      if (st === "OPEN" || st === "SHORT" || st === "OFFLINE" || st === "OVER_VREF" || (st === "OK" && t >= THRESHOLDS.thermalStressTemp)) {
        cls += " danger";
      } else if (st === "OK" && t >= 46) {
        cls += " warn";
      }
      ntcHtml += `
        <div class="${cls}">
          <div class="cell-head">
            <span>NTC${i}</span>
            <span>${busLabel}</span>
          </div>
          <div class="cell-main">${st === "OK" ? t.toFixed(1) + " °C" : st}</div>
          <div class="cell-sub">${st === "OK" ? (i < 16 ? "HW Wire1" : "SW Bus2") : "Check sensor"}</div>
        </div>
      `;
    }
    ntcGrid.innerHTML = ntcHtml;

    // Live Feed Log
    const feedEl = document.getElementById("live-feed-list");
    feedEl.innerHTML = state.feedLog.map((row) => `
      <div class="feed-row">
        <span>[${row.source} ${row.time}] Vpack=${row.packV}V | Tmax=${row.maxT}°C (ΔT +${row.deltaT}) | dT/dt=${row.dtDt}</span>
        <span class="status-pill ${statusClass(row.statusCode)}">${row.risk}% ${row.statusText}</span>
      </div>
    `).join("");

    if (activeTab === "live") {
      ChartKit.drawLineChart(document.getElementById("chart-live-temp"), {
        labels: history.labels,
        yMin: 20,
        yMax: 100,
        yTicks: 4,
        yUnit: "°C",
        series: [
          { label: "Max NTC Temp", color: "#b91c1c", data: history.maxTemp, width: 2.2 },
          { label: "Pack Mean Temp", color: "#1d4ed8", data: history.meanTemp, width: 1.8 }
        ],
        thresholds: [
          { value: THRESHOLDS.maxSafeTemp, color: "#b45309", label: "Safe Limit 55°C" },
          { value: THRESHOLDS.thermalStressTemp, color: "#b91c1c", label: "Stress 65°C" }
        ]
      });

      ChartKit.drawLineChart(document.getElementById("chart-live-volt"), {
        labels: history.labels,
        yMin: 0,
        yMax: 4.5,
        yTicks: 5,
        yUnit: "V",
        series: [
          { label: "Highest Cell V", color: "#15803d", data: history.maxCellV, width: 1.8 },
          { label: "Lowest Cell V", color: "#b45309", data: history.minCellV, width: 2.2 }
        ],
        thresholds: [
          { value: 3.2, color: "#b91c1c", label: "Sag Warning 3.2V" }
        ]
      });

      const barColors = state.cellsV.map((v, idx) => {
        if (state.voltStatus[idx] !== "OK" && state.voltStatus[idx] !== "IDLE") return "#b91c1c";
        if (state.voltStatus[idx] === "IDLE") return "#94a3b8";
        if (v < 3.35) return "#b91c1c";
        if ((maxV - v) > 0.12) return "#b45309";
        return "#1d4ed8";
      });

      ChartKit.drawBarChart(document.getElementById("chart-cell-bars"), {
        labels: Array.from({ length: N_VOLT_CH }, (_, i) => `C${i}`),
        values: state.cellsV,
        colors: barColors,
        yMin: 0,
        yMax: 4.5,
        yTicks: 4,
        yUnit: "V",
        decimals: 2,
        thresholds: [
          { value: 4.2, color: "#6b7280", label: "4.20V Full" }
        ]
      });
    }
  }

  function renderDiagnosticsTab() {
    if (activeTab !== "diagnostics") return;

    const validV = state.cellsV.filter((_, i) => state.voltStatus[i] === "OK");
    const meanV = validV.length ? validV.reduce((a, b) => a + b, 0) / validV.length : 0;
    const tbody = document.getElementById("diag-table-body");
    let rows = "";

    for (let i = 0; i < N_VOLT_CH; i++) {
      const v = state.cellsV[i];
      const t = state.ntcT[i];
      const vSt = state.voltStatus[i];
      const tSt = state.ntcStatus[i];
      const dvMv = vSt === "OK" ? (v - meanV) * 1000 : 0;
      const dtMean = tSt === "OK" ? t - state.meanTemp : 0;
      const dtDt = tSt === "OK" ? t - state.prevNtcT[i] : 0;
      const boardIdx = Math.floor(i / 4);
      const addrHex = ["0x48", "0x49", "0x4A"][boardIdx];

      let badge = `<span class="status-pill status-ok">Normal</span>`;
      if (vSt !== "OK" && vSt !== "IDLE") badge = `<span class="status-pill status-danger">${vSt}</span>`;
      else if (tSt !== "OK") badge = `<span class="status-pill status-danger">NTC ${tSt}</span>`;
      else if (t >= THRESHOLDS.thermalStressTemp || (vSt === "OK" && v < 3.35)) badge = `<span class="status-pill status-danger">Critical</span>`;
      else if (t >= 46 || Math.abs(dvMv) > 90) badge = `<span class="status-pill status-warn">Diverging</span>`;

      rows += `
        <tr>
          <td class="mono"><strong>CH${i}</strong></td>
          <td class="mono">ADC${boardIdx + 1} (${addrHex}) A${i % 4}</td>
          <td class="mono">${vSt === "OFFLINE" ? "---" : v.toFixed(3) + " V"}</td>
          <td class="mono">${dvMv >= 0 ? "+" : ""}${dvMv.toFixed(0)} mV</td>
          <td class="mono">${tSt === "OK" ? t.toFixed(1) + " °C" : tSt}</td>
          <td class="mono">${dtMean >= 0 ? "+" : ""}${dtMean.toFixed(1)} °C</td>
          <td class="mono">${dtDt >= 0 ? "+" : ""}${dtDt.toFixed(2)} °C/s</td>
          <td class="mono">${dataSource === "sim" ? state.cellsR[i].toFixed(1) + " mΩ" : "--"}</td>
          <td>${badge}</td>
        </tr>
      `;
    }
    tbody.innerHTML = rows;

    ChartKit.drawBarChart(document.getElementById("chart-dtw-dist"), {
      labels: ["Normal Template", "Stress Template", "Runaway Template"],
      values: [state.dtwNormal, state.dtwStress, state.dtwRunaway],
      colors: ["#15803d", "#b45309", "#b91c1c"],
      yMin: 0,
      yMax: 5.5,
      yTicks: 5,
      yUnit: "",
      decimals: 2
    });

    ChartKit.drawLineChart(document.getElementById("chart-risk-trend"), {
      labels: history.labels,
      yMin: 0,
      yMax: 100,
      yTicks: 5,
      yUnit: "%",
      series: [
        { label: "ML + DTW Risk Score", color: "#b91c1c", data: history.risk, width: 2.2 }
      ],
      thresholds: [
        { value: 50, color: "#b45309", label: "Warning 50%" },
        { value: 80, color: "#b91c1c", label: "Critical 80%" }
      ]
    });

    const tempPct = Math.min(100, (state.maxTemp / 90) * 100);
    const dtPct = Math.min(100, (Math.max(0, state.maxDtDt) / 4.0) * 100);
    const dvSpread = validV.length ? (Math.max(...validV) - Math.min(...validV)) * 1000 : 0;
    const dvPct = Math.min(100, (dvSpread / 500) * 100);

    setMeter("meter-temp", tempPct, `${state.maxTemp.toFixed(1)} °C / 65.0 °C`, state.maxTemp >= 65 ? "danger" : state.maxTemp >= 50 ? "warn" : "ok");
    setMeter("meter-dtdt", dtPct, `${state.maxDtDt.toFixed(2)} °C/s / 3.00 °C/s`, state.maxDtDt >= 3.0 ? "danger" : state.maxDtDt >= 1.0 ? "warn" : "ok");
    setMeter("meter-dv", dvPct, `${dvSpread.toFixed(0)} mV / 300 mV`, dvSpread >= 250 ? "danger" : dvSpread >= 100 ? "warn" : "ok");
    setMeter("meter-risk", state.riskScore, `${state.riskScore}% / 100%`, state.riskScore >= 80 ? "danger" : state.riskScore >= 50 ? "warn" : "ok");
  }

  function setMeter(prefix, pct, label, level) {
    document.getElementById(`${prefix}-val`).textContent = label;
    const fill = document.getElementById(`${prefix}-fill`);
    fill.style.width = `${Math.max(2, Math.min(100, pct))}%`;
    fill.className = `thresh-fill ${level}`;
  }

  function renderNeedTab() {
    if (activeTab !== "need") return;
    const timeLabels = ["0m", "2m", "4m", "6m", "8m", "10m", "12m", "13m", "14m", "14.5m", "15m"];
    ChartKit.drawLineChart(document.getElementById("chart-need-leadtime"), {
      labels: timeLabels,
      yMin: 20,
      yMax: 240,
      yTicks: 5,
      yUnit: "°C",
      series: [
        { label: "Faulty Cell Temperature", color: "#b91c1c", data: [31, 32, 34, 38, 44, 52, 64, 78, 108, 155, 220], width: 2.3 },
        { label: "Pack Average Temp", color: "#4b5563", data: [31, 31.5, 32, 32.5, 33.2, 34.0, 35.5, 37.5, 42.0, 50.0, 62.0], width: 1.8, dashed: true }
      ],
      thresholds: [{ value: 150, color: "#991b1b", label: "Runaway Onset (~150°C)" }],
      vMarkers: [
        { index: 3.5, color: "#15803d", label: "Our DTW Precursor Alert (~8 min lead)", align: "left", yOffset: 6 },
        { index: 7.2, color: "#b45309", label: "Standard BMS Alert (~1.5 min)", align: "right", yOffset: 24 }
      ]
    });

    ChartKit.drawGroupedBarChart(document.getElementById("chart-need-compare"), {
      groups: ["Threshold BMS", "Cloud / GPU ML", "Lab Gas / IR", "Our Edge DTW"],
      yMax: 10,
      yUnit: "m",
      series: [
        { label: "Typical Warning Lead Time (min)", color: "#1d4ed8", data: [1.5, 6.5, 7.0, 6.8] },
        { label: "Available Evacuation Margin (min)", color: "#15803d", data: [0.8, 5.0, 5.5, 6.2] }
      ]
    });

    ChartKit.drawHorizontalBarChart(document.getElementById("chart-need-causes"), {
      maxVal: 45,
      unit: "%",
      leftPad: 155,
      items: [
        { label: "Internal Short / Dendrite", value: 38, color: "#b91c1c", displayValue: "38%" },
        { label: "Overcharge / BMS Fault", value: 26, color: "#b45309", displayValue: "26%" },
        { label: "Thermal / Contact Heating", value: 19, color: "#1d4ed8", displayValue: "19%" },
        { label: "Mechanical Impact", value: 11, color: "#4b5563", displayValue: "11%" },
        { label: "Water / External Short", value: 6, color: "#6b7280", displayValue: "6%" }
      ]
    });
  }

  function renderReachTab() {
    if (activeTab !== "reach") return;
    ChartKit.drawHorizontalBarChart(document.getElementById("chart-reach-sectors"), {
      maxVal: 100,
      unit: "%",
      leftPad: 165,
      items: [
        { label: "2-Wheelers & E-Scooters", value: 94, color: "#1d4ed8", displayValue: "94% fit (High volume)" },
        { label: "3-Wheelers / E-Rickshaws", value: 91, color: "#15803d", displayValue: "91% fit (Cost-sensitive)" },
        { label: "Battery Swapping Packs", value: 88, color: "#0f766e", displayValue: "88% fit (Heavy cycling)" },
        { label: "Passenger EVs (4W)", value: 78, color: "#4338ca", displayValue: "78% fit (Pack retrofit)" },
        { label: "Stationary Solar / BESS", value: 85, color: "#b45309", displayValue: "85% fit (24/7 guard)" }
      ]
    });

    ChartKit.drawBarChart(document.getElementById("chart-reach-cost"), {
      labels: ["Lab Gas/IR", "Cloud + Edge GPU", "Dedicated AFE", "Our ESP32+ADS"],
      values: [850, 240, 65, 18],
      colors: ["#9ca3af", "#6b7280", "#1d4ed8", "#15803d"],
      yMin: 0,
      yMax: 950,
      yTicks: 4,
      yUnit: "$",
      decimals: 0,
      showUnitOnBar: true
    });

    ChartKit.drawHorizontalBarChart(document.getElementById("chart-reach-edge"), {
      maxVal: 100,
      unit: "%",
      leftPad: 155,
      items: [
        { label: "ESP32 SRAM Used", value: 18, color: "#15803d", displayValue: "~58 KB / 320 KB" },
        { label: "Flash Storage Used", value: 24, color: "#1d4ed8", displayValue: "~320 KB / 1.3 MB" },
        { label: "Inference Latency Budget", value: 36, color: "#0f766e", displayValue: "~18 ms / 50 ms" },
        { label: "Cloud / Network Need", value: 0, color: "#6b7280", displayValue: "0% (100% offline)" }
      ]
    });
  }

  function renderActiveTab() {
    renderLiveTab();
    renderDiagnosticsTab();
    renderNeedTab();
    renderReachTab();
  }

  function switchTab(tabId) {
    activeTab = tabId;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabId}`);
    });
    requestAnimationFrame(renderActiveTab);
  }

  function clearHistory() {
    tickCount = 0;
    scenarioAge = 0;
    Object.values(history).forEach((arr) => { arr.length = 0; });
    state.feedLog.length = 0;
  }

  function resetSimulation() {
    clearHistory();
    for (let i = 0; i < N_VOLT_CH; i++) {
      state.cellsV[i] = 3.92;
      state.prevCellsV[i] = 3.92;
      state.cellsR[i] = 31.5;
      state.voltStatus[i] = "OK";
    }
    for (let i = 0; i < N_NTC_CH; i++) {
      state.ntcT[i] = 30.8;
      state.prevNtcT[i] = 30.8;
      state.ntcStatus[i] = "OK";
    }
    for (let k = 0; k < 15; k++) stepSimulation();
    renderActiveTab();
  }

  function setDataSource(src) {
    dataSource = src;
    const wifiCtrls = document.getElementById("wifi-controls");
    const simCtrls = document.getElementById("sim-controls");
    const faultPanel = document.getElementById("sim-fault-panel");
    const banner = document.getElementById("source-banner");
    const simDot = document.getElementById("sim-dot");
    const simLabel = document.getElementById("sim-label");

    if (src === "wifi") {
      wifiCtrls.classList.remove("hidden");
      simCtrls.classList.add("hidden");
      faultPanel.classList.add("hidden");
      simDot.className = "sim-dot paused";
      simLabel.textContent = `Connecting (${espIp})...`;
      banner.innerHTML = `<strong>Live ESP32 Wi-Fi Mode:</strong> Polling <code>http://${espIp}/api/telemetry</code> every 1 s for all 12 voltage channels and 24 NTC channels across 3 I2C buses.`;
      clearHistory();
      pollWifiTelemetry();
    } else {
      wifiCtrls.classList.add("hidden");
      simCtrls.classList.remove("hidden");
      faultPanel.classList.remove("hidden");
      simDot.className = isPaused ? "sim-dot paused" : "sim-dot";
      simLabel.textContent = isPaused ? "Simulator Paused" : "Simulator Feed";
      banner.innerHTML = `<strong>Thermal Runaway Simulator Active:</strong> Feeding synthetic 12S voltage &amp; 24-NTC telemetry into the dashboard. Use the fault injector below or switch to <strong>Live ESP32 (Wi-Fi)</strong> above to stream real hardware data.`;
      resetSimulation();
    }
  }

  function init() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Source selector (Simulator vs Live Wi-Fi)
    document.getElementById("source-select").addEventListener("change", (e) => {
      setDataSource(e.target.value);
    });

    // Wi-Fi IP input + Connect button
    const ipInput = document.getElementById("esp-ip-input");
    ipInput.value = espIp;
    document.getElementById("btn-wifi-connect").addEventListener("click", () => {
      espIp = ipInput.value.trim() || "10.147.83.235";
      localStorage.setItem("esp32_ip", espIp);
      setDataSource("wifi");
    });

    // Scenario selector & Simulator fault injector
    const scenarioSel = document.getElementById("scenario-select");
    scenarioSel.addEventListener("change", (e) => {
      scenario = e.target.value;
      scenarioAge = 0;
    });

    const sevSlider = document.getElementById("sim-severity");
    const sevVal = document.getElementById("sim-severity-val");
    sevSlider.addEventListener("input", () => {
      faultSeverity = parseFloat(sevSlider.value);
      sevVal.textContent = `${faultSeverity.toFixed(2)}x`;
    });

    document.getElementById("btn-inject-fault").addEventListener("click", () => {
      faultCellIdx = parseInt(document.getElementById("sim-target-ch").value, 10);
      scenario = document.getElementById("sim-fault-type").value;
      scenarioSel.value = scenario;
      scenarioAge = 0;
      if (isPaused) document.getElementById("btn-pause").click();
    });

    document.getElementById("btn-clear-fault").addEventListener("click", () => {
      scenario = "normal";
      scenarioSel.value = "normal";
      scenarioAge = 0;
    });

    // Pause / Reset
    const pauseBtn = document.getElementById("btn-pause");
    pauseBtn.addEventListener("click", () => {
      isPaused = !isPaused;
      pauseBtn.textContent = isPaused ? "Resume Feed" : "Pause Feed";
      if (dataSource === "sim") {
        document.getElementById("sim-dot").className = isPaused ? "sim-dot paused" : "sim-dot";
        document.getElementById("sim-label").textContent = isPaused ? "Simulator Paused" : "Simulator Feed";
      }
    });

    document.getElementById("btn-reset").addEventListener("click", resetSimulation);

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(renderActiveTab, 80);
    });

    resetSimulation();
    setInterval(() => {
      if (dataSource === "wifi") {
        pollWifiTelemetry();
      } else if (!isPaused) {
        stepSimulation();
        renderActiveTab();
      }
    }, 1000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
