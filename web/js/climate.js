/**
 * 独立气候快照面板。
 *
 * 客户端只读取服务器已经计算好的网格，并计算风速、降水单位换算和面积加权
 * 统计；这里不推进轨道、气候时间，也不启动或控制气候任务。
 */

const VARIABLES = [
  { key: "wind", label: "近地面风速", unit: "m/s", palette: "coldWarm", zeroBased: true },
  { key: "shear", label: "对流层风切变", unit: "m/s", palette: "coldWarm", zeroBased: true },
  { key: "ts", label: "地表温度", unit: "K", palette: "coldWarm" },
  { key: "ntr", label: "顶层净辐射", unit: "W/m²", palette: "redBlue", diverging: true },
  // pyburn 的 pr 是液态水当量深度 m/s；乘 86400×1000 即为 mm/日。
  { key: "pr", label: "降水", unit: "mm/日", palette: "coldWarm", zeroBased: true, scale: 86400000 },
];

const PALETTES = {
  // 固定冷暖色：低值蓝色，高值红色。
  coldWarm: [
    [49, 54, 149], [69, 117, 180], [116, 173, 209], [224, 243, 248],
    [255, 255, 191], [253, 174, 97], [244, 109, 67], [165, 0, 38],
  ],
  // 固定红蓝发散色：负值蓝色，零近白，正值红色。
  redBlue: [
    [33, 102, 172], [103, 169, 207], [209, 229, 240], [247, 247, 247],
    [253, 219, 199], [239, 138, 98], [178, 24, 43],
  ],
};

const STATE_LABELS = {
  initializing: "初始化中",
  ready: "已就绪",
  running: "运行中",
  paused: "已暂停",
  idle: "待启动",
  done: "已完成",
  stopped: "已停止",
  error: "错误",
};

const numberFormatters = new Map();

function node(tag, className = "", text = null) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== null) element.textContent = text;
  return element;
}

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function formatNumber(value, digits = 3) {
  if (!finite(value)) return "—";
  const magnitude = Math.abs(value);
  if (magnitude > 0 && (magnitude >= 1e6 || magnitude < 1e-3)) {
    return value.toExponential(3);
  }
  if (!numberFormatters.has(digits)) {
    numberFormatters.set(digits, new Intl.NumberFormat("zh-CN", {
      maximumFractionDigits: digits,
    }));
  }
  return numberFormatters.get(digits).format(value);
}

function formatDays(value) {
  return finite(value) ? `${formatNumber(value, 6)} 天` : "—";
}

function formatLatitude(value) {
  if (!finite(value)) return "—";
  if (Math.abs(value) < 0.05) return "0°";
  return `${formatNumber(Math.abs(value), 1)}°${value > 0 ? "N" : "S"}`;
}

function formatLongitude(value) {
  if (!finite(value)) return "—";
  // 同时兼容 0…360 与 -180…180 经度输入。
  const wrapped = ((value + 180) % 360 + 360) % 360 - 180;
  if (Math.abs(wrapped) < 0.05 || Math.abs(Math.abs(wrapped) - 180) < 0.05) {
    return `${formatNumber(Math.abs(wrapped), 1)}°`;
  }
  return `${formatNumber(Math.abs(wrapped), 1)}°${wrapped > 0 ? "E" : "W"}`;
}

function errorMessage(error) {
  if (error instanceof Error && error.message) return error.message;
  return String(error || "未知错误");
}

function validCoordinates(values) {
  return Array.isArray(values) && values.length > 0 && values.every(finite);
}

function readGrid(data) {
  const grid = data && typeof data === "object" ? data.grid : null;
  if (!grid || !validCoordinates(grid.lat) || !validCoordinates(grid.lon)) return null;
  const nlat = grid.lat.length;
  const nlon = grid.lon.length;
  const count = nlat * nlon;
  if (!Number.isSafeInteger(count) || count <= 0 || count > 10_000_000) return null;
  return {
    lat: grid.lat,
    lon: grid.lon,
    nlat,
    nlon,
    count,
    resolution: typeof grid.resolution === "string" ? grid.resolution : "—",
  };
}

function flatField(fields, key, count) {
  const values = fields && typeof fields === "object" ? fields[key] : null;
  return Array.isArray(values) && values.length === count ? values : null;
}

/** 取得当前选项对应的显示场；无效格点保留为 NaN，不参与统计。 */
function displayField(data, grid, variable) {
  const fields = data?.fields;
  const count = grid.count;
  const scale = variable.scale ?? 1;
  let raw;
  let vector = null;

  if (variable.key === "wind") {
    const ua = flatField(fields, "ua", count);
    const va = flatField(fields, "va", count);
    if (!ua || !va) {
      return { values: null, reason: "近地面风速需要与网格等长的 ua、va 数组。" };
    }
    vector = { ua, va };
  } else if (variable.key === "shear") {
    // 后端直接给出 hypot(ua_top-ua_near, va_top-va_near)，不能用单层风伪造切变。
    raw = flatField(fields, "shear", count);
    if (!raw) return { values: null, reason: "服务器尚未提供对流层风切变 shear 网格。" };
  } else {
    raw = flatField(fields, variable.key, count);
    if (!raw) return { values: null, reason: `服务器尚未提供 ${variable.key} 气候网格。` };
  }

  const values = new Float64Array(count);
  if (vector) {
    for (let index = 0; index < count; index++) {
      const u = vector.ua[index];
      const v = vector.va[index];
      values[index] = finite(u) && finite(v) ? Math.hypot(u, v) : NaN;
    }
  } else {
    for (let index = 0; index < count; index++) {
      const value = raw[index];
      values[index] = finite(value) ? value * scale : NaN;
    }
  }
  return { values, reason: "" };
}

/** 纬向采用 cos(latitude) 面积权重，经向等权；无效值不参与权重归一化。 */
function areaStatistics(values, grid) {
  if (!values) return null;
  let weightSum = 0;
  let weightedSum = 0;
  let min = Infinity;
  let max = -Infinity;
  let validCount = 0;

  for (let row = 0; row < grid.nlat; row++) {
    const latitude = grid.lat[row];
    const cosine = Math.cos(latitude * Math.PI / 180);
    const weight = finite(latitude) && cosine > 1e-15 ? cosine : 0;
    if (weight === 0) continue;
    for (let column = 0; column < grid.nlon; column++) {
      const value = values[row * grid.nlon + column];
      if (!finite(value)) continue;
      weightSum += weight;
      weightedSum += weight * value;
      min = Math.min(min, value);
      max = Math.max(max, value);
      validCount++;
    }
  }
  if (weightSum === 0 || validCount === 0) return null;
  return { mean: weightedSum / weightSum, min, max, validCount };
}

function colorDomain(values, variable, stats) {
  if (!stats) return null;
  let low = stats.min;
  let high = stats.max;
  if (variable.diverging) {
    const extent = Math.max(Math.abs(low), Math.abs(high));
    if (extent === 0) return [-1, 1];
    return [-extent, extent];
  }
  if (variable.zeroBased) low = 0;
  if (high === low) {
    if (variable.zeroBased && high === 0) high = 1;
    else {
      const padding = Math.max(Math.abs(high) * 0.01, 0.5);
      low -= padding;
      high += padding;
    }
  }
  return low < high ? [low, high] : null;
}

function colorAt(value, domain, palette) {
  if (!finite(value) || !domain) return [42, 47, 61];
  const t = Math.max(0, Math.min(1, (value - domain[0]) / (domain[1] - domain[0])));
  const position = t * (palette.length - 1);
  const left = Math.min(Math.floor(position), palette.length - 2);
  const fraction = position - left;
  const a = palette[left];
  const b = palette[left + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * fraction),
    Math.round(a[1] + (b[1] - a[1]) * fraction),
    Math.round(a[2] + (b[2] - a[2]) * fraction),
  ];
}

function cssColor(rgb) {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function longitudeEastSign(lon) {
  if (lon.length < 2) return 1;
  let difference = 0;
  for (let index = 1; index < lon.length; index++) {
    let step = lon[index] - lon[index - 1];
    if (step > 180) step -= 360;
    if (step < -180) step += 360;
    difference += step;
  }
  return difference < 0 ? -1 : 1;
}

function tickIndices(length, maximum = 5) {
  const intervals = Math.min(maximum, length) - 1;
  if (intervals <= 0) return [0];
  const result = [];
  for (let index = 0; index <= intervals; index++) {
    const value = Math.round(index * (length - 1) / intervals);
    if (!result.includes(value)) result.push(value);
  }
  return result;
}

async function httpError(response) {
  let message = `${response.status} ${response.statusText || "请求失败"}`;
  try {
    const text = await response.text();
    if (text) {
      try {
        const body = JSON.parse(text);
        message = body.detail?.toString() || body.error?.toString() || text;
      } catch {
        message = text;
      }
    }
  } catch {
    // 保留 HTTP 状态；读取错误正文失败不应遮蔽原错误。
  }
  return new Error(message.trim());
}

/**
 * 创建气候面板。
 *
 * @param {{system: object, container: HTMLElement}} options 主代理提供的系统信息与空容器。
 * @returns {{setBody: function(string|null): void, refresh: function(): Promise<object|null>,
 *   setVisible: function(boolean): void}} 面板控制接口；只有 refresh 会发起网络请求。
 */
export function initClimate({ system, container }) {
  if (!container || typeof container.appendChild !== "function") {
    throw new TypeError("initClimate 需要一个有效的 HTMLElement container。");
  }

  const root = node("section", "climate-panel");
  root.setAttribute("aria-label", "气候面板");

  const header = node("header", "climate-head");
  const titleBox = node("div", "climate-title-box");
  const eyebrow = node("div", "climate-eyebrow", "CLIMATE SNAPSHOT");
  const title = node("h2", "climate-title", "气候面板");
  const bodyTitle = node("span", "climate-body-name", "未选择天体");
  title.appendChild(node("span", "climate-title-separator", " · "));
  title.appendChild(bodyTitle);
  const worldName = system?.world ?? system?.name;
  const subtitle = node("div", "climate-subtitle",
    worldName ? `${String(worldName)} · 服务器气候快照` : "服务器气候快照");
  titleBox.append(eyebrow, title, subtitle);
  const stateBadge = node("span", "climate-state", "等待选择");
  header.append(titleBox, stateBadge);

  const toolbar = node("div", "climate-toolbar");
  const variableLabel = node("label", "climate-variable-label", "显示变量");
  const select = node("select", "climate-variable");
  select.setAttribute("aria-label", "气候显示变量");
  for (const variable of VARIABLES) {
    const option = node("option", "", variable.label);
    option.value = variable.key;
    select.appendChild(option);
  }
  variableLabel.appendChild(select);
  const refreshButton = node("button", "climate-refresh", "刷新快照");
  refreshButton.type = "button";
  refreshButton.title = "只读取服务器快照，不推进气候或轨道";
  toolbar.append(variableLabel, refreshButton);

  const readout = node("div", "climate-readout");
  const gridReadout = node("span", "climate-grid-readout", "格点 —");
  const timeReadout = node("span", "climate-time-readout", "最新气候时间 —");
  readout.append(gridReadout, timeReadout);

  const mapWrap = node("div", "climate-map-wrap");
  const canvas = node("canvas", "climate-map");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "等距经纬气候网格图，北向上，风箭头每四格绘制");
  canvas.appendChild(document.createTextNode("当前浏览器不支持 canvas，无法显示气候网格。"));
  const empty = node("div", "climate-empty", "请选择天体后刷新。");
  empty.setAttribute("role", "status");
  mapWrap.append(canvas, empty);

  const legend = node("section", "climate-legend");
  legend.setAttribute("aria-label", "颜色条");
  const legendHead = node("div", "climate-legend-head");
  const legendName = node("strong", "climate-legend-name", VARIABLES[0].label);
  const legendUnit = node("span", "climate-legend-unit", VARIABLES[0].unit);
  legendHead.append(legendName, legendUnit);
  const colorbar = node("canvas", "climate-colorbar");
  colorbar.setAttribute("role", "img");
  colorbar.setAttribute("aria-label", "当前变量颜色条");
  const legendValues = node("div", "climate-legend-values");
  const legendLow = node("span", "", "—");
  const legendMiddle = node("span", "", "—");
  const legendHigh = node("span", "", "—");
  legendValues.append(legendLow, legendMiddle, legendHigh);
  const interpolationNote = node("div", "climate-interpolation-note",
    "原生像素格 · 最近邻放大（无显示插值）；显示不提高动力学分辨率。");
  legend.append(legendHead, colorbar, legendValues, interpolationNote);

  const stats = node("section", "climate-stats");
  stats.setAttribute("aria-label", "面积加权统计");
  const statValues = {};
  for (const [key, label] of [["mean", "面积加权平均"], ["min", "格点最小"], ["max", "格点最大"]]) {
    const card = node("div", "climate-stat");
    const statLabel = node("span", "climate-stat-label", label);
    const value = node("strong", "climate-stat-value", "—");
    statValues[key] = value;
    card.append(statLabel, value);
    stats.appendChild(card);
  }
  const statisticsNote = node("div", "climate-statistics-note",
    "平均采用 cos(纬度) 面积权重、经向等权；最小/最大为有效格点极值。");

  const diagnosticsBox = node("section", "climate-diagnostics");
  diagnosticsBox.setAttribute("aria-label", "气候收敛与分类诊断");
  const coverageLine = node("div", "climate-diagnostic-line", "统计窗口：尚无完成段");
  const energyLine = node("div", "climate-diagnostic-line", "能量漂移：样本不足");
  const waterLine = node("div", "climate-diagnostic-line", "水收支：样本不足");
  const classificationLine = node("div", "climate-diagnostic-line", "分类：不可用");
  diagnosticsBox.append(coverageLine, energyLine, waterLine, classificationLine);

  const statusBox = node("section", "climate-status");
  const statusLine = node("div", "climate-status-line", "等待选择天体。");
  const sequenceLine = node("div", "climate-sequence-line", "提交 — · 消费 — · 积压 —");
  const errorLine = node("div", "climate-error");
  errorLine.setAttribute("role", "alert");
  errorLine.hidden = true;
  const boundaryNote = node("div", "climate-boundary-note",
    "白色箭头：ua 为东向、va 为北向，每 4 格绘制。客户端仅显示服务器网格，不推进气候或轨道。");
  statusBox.append(statusLine, sequenceLine, errorLine, boundaryNote);

  root.append(header, toolbar, readout, mapWrap, legend, stats, statisticsNote,
    diagnosticsBox, statusBox);
  container.appendChild(root);

  let bodyName = "";
  let visible = true;
  let snapshot = null;
  let snapshotError = null;
  let loading = false;
  let requestVersion = 0;
  let activeController = null;
  let currentGrid = null;
  let currentField = null;
  let currentStats = null;
  let currentDomain = null;

  function variable() {
    return VARIABLES.find((item) => item.key === select.value) || VARIABLES[0];
  }

  function setBadge(state, loadingState = false) {
    stateBadge.className = "climate-state";
    if (loadingState) {
      stateBadge.classList.add("is-busy");
      stateBadge.textContent = "读取中";
      return;
    }
    const normalized = typeof state === "string" ? state : "idle";
    if (["error"].includes(normalized)) stateBadge.classList.add("is-error");
    else if (["initializing", "running", "paused"].includes(normalized)) {
      stateBadge.classList.add("is-busy");
    } else if (["ready", "done"].includes(normalized)) stateBadge.classList.add("is-ready");
    stateBadge.textContent = STATE_LABELS[normalized] || normalized;
  }

  function updateLoading() {
    refreshButton.disabled = loading || !visible || !bodyName;
    refreshButton.textContent = loading ? "读取中…" : "刷新快照";
    select.disabled = loading && !snapshot;
    if (loading) {
      setBadge(null, true);
      statusLine.textContent = `正在读取 ${bodyName} 的服务器气候快照…`;
      empty.textContent = snapshot ? empty.textContent : "正在读取气候快照…";
      empty.hidden = Boolean(snapshot && currentField?.values);
    }
  }

  function renderDiagnostics() {
    const analysis = snapshot?.diagnostics?.analysis;
    if (!analysis) {
      coverageLine.textContent = "统计窗口：尚无完成段";
      energyLine.textContent = "能量漂移：样本不足";
      waterLine.textContent = "水收支：样本不足";
      classificationLine.textContent = "分类：不可用";
      return;
    }
    const coverage = analysis.coverage || {};
    const coveredDays = finite(coverage.covered_s) ? coverage.covered_s / 86400 : null;
    const fraction = finite(coverage.window_coverage_fraction)
      ? coverage.window_coverage_fraction * 100 : null;
    coverageLine.textContent = `统计覆盖 ${formatDays(coveredDays)} · 窗口 ${formatNumber(fraction, 1)}% · 完整 bin ${formatNumber(coverage.complete_bins, 0)}/${formatNumber(coverage.rolling_window_bins, 0)}（bin 不是物理年）`;
    const energy = analysis.energy || {};
    energyLine.textContent = energy.available
      ? `TOA 漂移 ${formatNumber(energy.drift_wm2_per_window, 4)} W/m²/统计窗口 · 能量收敛 ${energy.energy_converged === true ? "是" : energy.energy_converged === false ? "否" : "未判定"}`
      : `能量漂移：不可用（${energy.reason || "样本不足"}）`;
    const water = analysis.water || {};
    waterLine.textContent = finite(water.covered_mean_mm_day)
      ? `已覆盖净水收支 ${formatNumber(water.covered_mean_mm_day, 6)} mm/日 · 累计 ${formatNumber(water.covered_integral_mm, 4)} mm`
      : `水收支：不可用（${water.reason || "缺 pr/evap"}）`;
    const classification = analysis.classification || {};
    classificationLine.textContent = classification.available
      ? `简化 Koppen-like：${classification.dominant_label}（不代表气候平衡，也不是完整 Koppen）`
      : `分类：不可用（${classification.reason || "完整逐格点窗口不足"}）`;
  }

  function renderStatus() {
    if (loading) {
      updateLoading();
      return;
    }
    const status = snapshot?.status && typeof snapshot.status === "object" ? snapshot.status : {};
    const state = snapshotError ? "error" : status.state;
    setBadge(state || (bodyName ? "idle" : "待选择"));

    if (snapshotError) {
      statusLine.textContent = "气候快照刷新失败。";
    } else if (!bodyName) {
      statusLine.textContent = "等待选择天体。";
    } else if (!snapshot) {
      statusLine.textContent = "尚未读取气候快照。";
    } else {
      const stateText = STATE_LABELS[status.state] || status.state || "状态未知";
      statusLine.textContent = `状态：${stateText} · 世界时间 ${formatDays(status.world_time_days)} · 气候时间 ${formatDays(status.climate_time_days)}`;
    }
    sequenceLine.textContent = `提交 ${formatNumber(status.committed_seq, 0)} · 消费 ${formatNumber(status.consumed_seq, 0)} · 积压 ${formatNumber(status.backlog_steps, 0)} 步`;

    const serverError = status.state === "error" && status.error ? String(status.error) : "";
    const message = snapshotError ? `请求错误：${snapshotError}` : serverError ? `气候错误：${serverError}` : "";
    errorLine.textContent = message;
    errorLine.hidden = !message;
    renderDiagnostics();
  }

  function renderReadout(grid) {
    if (grid) {
      gridReadout.textContent = `${grid.resolution} · ${grid.nlat} 纬 × ${grid.nlon} 经 · ${formatNumber(grid.count, 0)} 格点`;
    } else {
      gridReadout.textContent = "格点 —";
    }
    timeReadout.textContent = `最新气候时间 ${formatDays(snapshot?.status?.climate_time_days)}`;
  }

  function renderLegend(selected, domain) {
    legendName.textContent = selected.label;
    legendUnit.textContent = selected.unit;
    interpolationNote.textContent = currentGrid
      ? `${currentGrid.resolution} 原生像素格 · 最近邻放大（无显示插值）；显示不提高动力学分辨率。`
      : "原生像素格 · 最近邻放大（无显示插值）；显示不提高动力学分辨率。";
    if (!domain) {
      legendLow.textContent = "—";
      legendMiddle.textContent = "—";
      legendHigh.textContent = "—";
    } else {
      legendLow.textContent = formatNumber(domain[0]);
      legendMiddle.textContent = formatNumber((domain[0] + domain[1]) / 2);
      legendHigh.textContent = formatNumber(domain[1]);
    }
    drawColorbar(selected, domain);
  }

  function drawColorbar(selected, domain) {
    const width = Math.max(180, Math.round(colorbar.parentElement?.clientWidth || root.clientWidth || 320));
    const height = 14;
    const ratio = Math.min(globalThis.devicePixelRatio || 1, 2);
    colorbar.width = Math.round(width * ratio);
    colorbar.height = Math.round(height * ratio);
    const context = colorbar.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    if (!domain) {
      context.fillStyle = "#2a2f3d";
      context.fillRect(0, 0, width, height);
      return;
    }
    const palette = PALETTES[selected.palette];
    const gradient = context.createLinearGradient(0, 0, width, 0);
    for (let index = 0; index < palette.length; index++) {
      gradient.addColorStop(index / (palette.length - 1), cssColor(palette[index]));
    }
    context.fillStyle = gradient;
    context.fillRect(0, 0, width, height);
  }

  function drawWindArrows(context, data, grid, bounds) {
    const ua = flatField(data?.fields, "ua", grid.count);
    const va = flatField(data?.fields, "va", grid.count);
    if (!ua || !va) return;
    let maximum = 0;
    for (let index = 0; index < grid.count; index++) {
      if (finite(ua[index]) && finite(va[index])) {
        maximum = Math.max(maximum, Math.hypot(ua[index], va[index]));
      }
    }
    if (maximum === 0) return;

    const { left, top, width, height } = bounds;
    const spacing = Math.min(4 * width / grid.nlon, 4 * height / grid.nlat);
    const maximumLength = Math.max(5, Math.min(18, spacing * 0.38));
    const eastSign = longitudeEastSign(grid.lon);
    context.lineCap = "round";
    context.lineJoin = "round";

    for (let row = 0; row < grid.nlat; row += 4) {
      for (let column = 0; column < grid.nlon; column += 4) {
        const index = row * grid.nlon + column;
        const u = ua[index];
        const v = va[index];
        if (!finite(u) || !finite(v)) continue;
        const speed = Math.hypot(u, v);
        if (speed === 0) continue;
        const length = Math.max(2.5, maximumLength * speed / maximum);
        // 经度数组可能东到西排列；东向箭头必须随坐标方向翻转，北向始终向上。
        const dx = eastSign * u / speed * length;
        const dy = -v / speed * length;
        const x = left + (column + 0.5) * width / grid.nlon;
        const y = top + (row + 0.5) * height / grid.nlat;
        const startX = x - dx / 2;
        const startY = y - dy / 2;
        const endX = x + dx / 2;
        const endY = y + dy / 2;
        const angle = Math.atan2(dy, dx);
        const head = Math.min(4, Math.max(2, length * 0.32));

        context.beginPath();
        context.moveTo(startX, startY);
        context.lineTo(endX, endY);
        context.moveTo(endX, endY);
        context.lineTo(endX + Math.cos(angle + 2.55) * head, endY + Math.sin(angle + 2.55) * head);
        context.moveTo(endX, endY);
        context.lineTo(endX + Math.cos(angle - 2.55) * head, endY + Math.sin(angle - 2.55) * head);
        context.strokeStyle = "rgba(5, 8, 14, .72)";
        context.lineWidth = 3;
        context.stroke();
        context.strokeStyle = "rgba(244, 247, 255, .82)";
        context.lineWidth = 1.1;
        context.stroke();
      }
    }
  }

  function drawMap() {
    const selected = variable();
    const width = Math.max(280, Math.round(mapWrap.clientWidth || root.clientWidth || 720));
    const height = Math.max(280, Math.min(520, Math.round(width * 0.54 + 54)));
    const ratio = Math.min(globalThis.devicePixelRatio || 1, 2);
    canvas.style.height = `${height}px`;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.fillStyle = "#0c0f15";
    context.fillRect(0, 0, width, height);

    const compact = width < 430;
    const margin = { left: compact ? 47 : 59, right: compact ? 12 : 18, top: 27, bottom: 47 };
    const bounds = {
      left: margin.left,
      top: margin.top,
      width: Math.max(1, width - margin.left - margin.right),
      height: Math.max(1, height - margin.top - margin.bottom),
    };

    context.fillStyle = "#9aa0b4";
    context.font = "10px 'Segoe UI', 'Microsoft YaHei', sans-serif";
    context.textAlign = "left";
    context.textBaseline = "middle";
    context.fillText("等距经纬网格 · 北 ↑", margin.left, 13);

    if (!currentGrid || !currentField?.values || !currentDomain) {
      context.strokeStyle = "#2a2f3d";
      context.strokeRect(bounds.left + 0.5, bounds.top + 0.5, bounds.width - 1, bounds.height - 1);
      return;
    }

    const grid = currentGrid;
    const source = document.createElement("canvas");
    source.width = grid.nlon;
    source.height = grid.nlat;
    const sourceContext = source.getContext("2d");
    if (!sourceContext) return;
    const image = sourceContext.createImageData(grid.nlon, grid.nlat);
    const palette = PALETTES[selected.palette];
    for (let index = 0; index < grid.count; index++) {
      const rgb = colorAt(currentField.values[index], currentDomain, palette);
      const offset = index * 4;
      image.data[offset] = rgb[0];
      image.data[offset + 1] = rgb[1];
      image.data[offset + 2] = rgb[2];
      image.data[offset + 3] = finite(currentField.values[index]) ? 255 : 90;
    }
    sourceContext.putImageData(image, 0, 0);

    // 一个源像素对应一个服务器格点；关闭平滑，避免把显示插值误作新数据。
    context.imageSmoothingEnabled = false;
    context.drawImage(source, bounds.left, bounds.top, bounds.width, bounds.height);

    context.font = "10px 'Cascadia Mono', Consolas, monospace";
    context.lineWidth = 1;
    const latTicks = tickIndices(grid.nlat, 5);
    context.textAlign = "right";
    for (const row of latTicks) {
      const y = bounds.top + (row + 0.5) * bounds.height / grid.nlat;
      context.beginPath();
      context.moveTo(bounds.left, y);
      context.lineTo(bounds.left + bounds.width, y);
      context.strokeStyle = "rgba(216, 219, 228, .16)";
      context.stroke();
      context.fillStyle = "#9aa0b4";
      context.fillText(formatLatitude(grid.lat[row]), bounds.left - 7, y);
    }

    const lonTicks = tickIndices(grid.nlon, compact ? 3 : 5);
    context.textAlign = "center";
    context.textBaseline = "top";
    for (const column of lonTicks) {
      const x = bounds.left + (column + 0.5) * bounds.width / grid.nlon;
      context.beginPath();
      context.moveTo(x, bounds.top);
      context.lineTo(x, bounds.top + bounds.height);
      context.strokeStyle = "rgba(216, 219, 228, .13)";
      context.stroke();
      context.fillStyle = "#9aa0b4";
      context.fillText(formatLongitude(grid.lon[column]), x, bounds.top + bounds.height + 8);
    }
    context.fillStyle = "#6b7186";
    context.font = "9px 'Segoe UI', 'Microsoft YaHei', sans-serif";
    context.fillText("经度（E 东 / W 西）", bounds.left + bounds.width / 2, height - 14);

    context.strokeStyle = "rgba(154, 160, 180, .55)";
    context.lineWidth = 1;
    context.strokeRect(bounds.left + 0.5, bounds.top + 0.5, bounds.width - 1, bounds.height - 1);
    drawWindArrows(context, snapshot, grid, bounds);
  }

  function renderAll() {
    const selected = variable();
    currentGrid = readGrid(snapshot);
    currentField = currentGrid ? displayField(snapshot, currentGrid, selected) : null;
    currentStats = currentField?.values ? areaStatistics(currentField.values, currentGrid) : null;
    currentDomain = currentField?.values ? colorDomain(currentField.values, selected, currentStats) : null;

    renderReadout(currentGrid);
    for (const key of ["mean", "min", "max"]) {
      statValues[key].textContent = currentStats
        ? `${formatNumber(currentStats[key])} ${selected.unit}`
        : "—";
    }
    renderLegend(selected, currentDomain);

    let emptyMessage = "";
    if (!bodyName) emptyMessage = "请选择天体后刷新。";
    else if (snapshotError && !snapshot) emptyMessage = `气候快照不可用：${snapshotError}`;
    else if (!snapshot) emptyMessage = loading ? "正在读取气候快照…" : "尚未读取气候快照。";
    else if (!currentGrid) emptyMessage = "响应没有有效的 lat/lon 网格，暂无可绘制数据。";
    else if (!currentField?.values) {
      const state = snapshot?.status?.state;
      if (state === "initializing") emptyMessage = `气候初始化中，暂无数据。${currentField?.reason || ""}`;
      else if (state === "error") emptyMessage = `气候求解错误，暂无数据。${currentField?.reason || ""}`;
      else emptyMessage = currentField?.reason || "当前变量无有效数据。";
    } else if (!currentStats) emptyMessage = "当前变量没有有限值格点。";
    empty.textContent = emptyMessage;
    empty.classList.toggle("is-error", Boolean(snapshotError || snapshot?.status?.state === "error"));
    empty.hidden = !emptyMessage;

    renderStatus();
    drawMap();
  }

  select.addEventListener("change", renderAll);
  refreshButton.addEventListener("click", () => { void refresh(); });

  /** 切换天体并立即清除旧图；不会在未调用 refresh 时隐式请求。 */
  function setBody(name) {
    requestVersion++;
    activeController?.abort();
    activeController = null;
    bodyName = name == null ? "" : String(name);
    snapshot = null;
    snapshotError = null;
    loading = false;
    bodyTitle.textContent = bodyName || "未选择天体";
    bodyTitle.title = bodyName;
    select.disabled = false;
    refreshButton.disabled = !visible || !bodyName;
    renderAll();
  }

  /**
   * 设置可见性。隐藏会使在途响应失效；重新显示只重绘缓存，不自动请求。
   * 隐藏期间调用 refresh 不访问网络，也不更新界面。
   */
  function setVisible(value) {
    const next = Boolean(value);
    if (next === visible) {
      root.hidden = !visible;
      container.hidden = !visible;
      return;
    }
    visible = next;
    root.hidden = !visible;
    container.hidden = !visible;
    requestVersion++;
    activeController?.abort();
    activeController = null;
    loading = false;
    select.disabled = false;
    refreshButton.disabled = !visible || !bodyName;
    if (visible) renderAll();
  }

  /** 读取最新气候快照；请求序号与天体名共同阻止旧响应覆盖新选择。 */
  async function refresh() {
    if (!visible || !bodyName) return null;
    const requestedBody = bodyName;
    const version = ++requestVersion;
    activeController?.abort();
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    activeController = controller;
    loading = true;
    snapshotError = null;
    updateLoading();

    try {
      const options = { headers: { Accept: "application/json" }, cache: "no-store" };
      if (controller) options.signal = controller.signal;
      const response = await fetch(
        `/api/body/${encodeURIComponent(requestedBody)}/climate`,
        options,
      );
      if (!response.ok) throw await httpError(response);
      const data = await response.json();
      if (!data || typeof data !== "object" || Array.isArray(data)) {
        throw new Error("气候接口返回的不是有效对象。");
      }
      if (version !== requestVersion || !visible || bodyName !== requestedBody) return null;
      snapshot = data;
      snapshotError = null;
      loading = false;
      renderAll();
      return data;
    } catch (error) {
      if (version !== requestVersion || !visible || bodyName !== requestedBody) return null;
      loading = false;
      if (error?.name === "AbortError") return null;
      snapshotError = errorMessage(error);
      renderAll();
      return null;
    } finally {
      if (version === requestVersion) {
        activeController = null;
        loading = false;
        updateLoading();
        if (!loading && visible) renderStatus();
      }
    }
  }

  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(() => {
      if (!visible) return;
      renderLegend(variable(), currentDomain);
      drawMap();
    });
    observer.observe(mapWrap);
  }

  renderAll();
  return { setBody, refresh, setVisible };
}
