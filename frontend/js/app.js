import { ServerImpactModel } from './server-model.js';

const MAX_TILES = 6000;
const BATCH_SIZE = 64;
const DOWNSCALE_LIMIT = 2000;

const $ = (id) => document.getElementById(id);

const els = {
  modelStatus: $('modelStatus'),
  modelChoice: $('modelChoice'),
  modelSelect: $('modelSelect'),
  dropzone: $('dropzone'),
  fileInput: $('fileInput'),
  fileInfo: $('fileInfo'),
  downscale: $('downscale'),
  markUncertain: $('markUncertain'),
  opacity: $('opacity'),
  opacityValue: $('opacityValue'),
  classifyBtn: $('classifyBtn'),
  resetBtn: $('resetBtn'),
  mapStage: $('mapStage'),
  mapEmpty: $('mapEmpty'),
  mapLayers: $('mapLayers'),
  mapImage: $('mapImage'),
  overlay: $('overlay'),
  legend: $('legend'),
  mapMeta: $('mapMeta'),
  errorBox: $('errorBox'),
  results: $('results'),
  summary: $('summary'),
  confidence: $('confidence'),
  resultMeta: $('resultMeta'),
  progress: $('progress'),
  progressBar: $('progressBar'),
  progressText: $('progressText'),
  progressPct: $('progressPct'),
  modelFacts: $('modelFacts'),
  selfTestBtn: $('selfTestBtn'),
  selfTestOut: $('selfTestOut'),
  tooltip: $('tooltip'),
  toast: $('toast'),
};

const runner = new ServerImpactModel('model/');

const state = {
  file: null,
  imageWidth: 0,
  imageHeight: 0,
  width: 0,
  height: 0,
  source: null,       // canvas с обработената снимка
  previewUrl: null,   // data URL за показване
  xs: [],
  ys: [],
  results: null,
  busy: false,
};

const tileCanvas = document.createElement('canvas');
const tileCtx = tileCanvas.getContext('2d', { willReadFrequently: true });

init();

async function init() {
  bindEvents();
  renderModelFacts();
  setStatus('loading');

  try {
    await runner.init();
  } catch (error) {
    // init() сам прихваща грешките; това е предпазна мрежа.
    console.error(error);
  }

  setStatus(runner.mode);
  if (runner.mode === 'server') {
    els.modelSelect.replaceChildren(...runner.models.map((model) => new Option(model.name, model.id)));
    els.modelSelect.value = runner.activeModel.id;
    els.modelChoice.hidden = false;
  }
  renderModelFacts();
  buildLegend();
  updateThresholdText();
  setBusy(false);

  if (runner.mode === 'demo') {
    console.info('Демо режим:', runner.modelError || runner.preprocessingError);
  } else {
    console.info('Моделът е зареден. Нормализация:', runner.normalizationLabel);
  }
}

/* ------------------------------------------------------------------ */
/* Събития                                                             */
/* ------------------------------------------------------------------ */

function bindEvents() {
  els.dropzone.addEventListener('click', () => els.fileInput.click());
  els.dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      els.fileInput.click();
    }
  });

  els.fileInput.addEventListener('change', () => {
    const file = els.fileInput.files?.[0];
    if (file) handleFile(file);
  });

  for (const eventName of ['dragenter', 'dragover']) {
    els.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      els.dropzone.classList.add('dragover');
    });
  }
  for (const eventName of ['dragleave', 'dragend']) {
    els.dropzone.addEventListener(eventName, () => {
      els.dropzone.classList.remove('dragover');
    });
  }
  els.dropzone.addEventListener('drop', (event) => {
    event.preventDefault();
    els.dropzone.classList.remove('dragover');
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  // Предотвратява отварянето на файл в таба при пускане извън зоната.
  window.addEventListener('dragover', (event) => event.preventDefault());
  window.addEventListener('drop', (event) => event.preventDefault());

  document.addEventListener('paste', (event) => {
    const item = [...(event.clipboardData?.items || [])]
      .find((entry) => entry.type.startsWith('image/'));
    if (item) {
      const file = item.getAsFile();
      if (file) handleFile(file);
    }
  });

  els.classifyBtn.addEventListener('click', classify);
  els.resetBtn.addEventListener('click', reset);
  els.modelSelect.addEventListener('change', () => {
    if (state.busy || runner.mode !== 'server') return;
    runner.selectModel(els.modelSelect.value);
    clearResults();
    hideError();
    els.selfTestOut.replaceChildren();
    setStatus(runner.mode);
    renderModelFacts();
    setBusy(false);
  });

  els.opacity.addEventListener('input', () => {
    els.opacityValue.textContent = `${els.opacity.value}%`;
    drawOverlay();
  });
  els.markUncertain.addEventListener('change', drawOverlay);

  els.downscale.addEventListener('change', () => {
    if (state.file && !state.busy) handleFile(state.file);
  });

  els.overlay.addEventListener('pointermove', showTooltip);
  els.overlay.addEventListener('pointerleave', hideTooltip);

  els.selfTestBtn.addEventListener('click', runSelfTest);
}

/* ------------------------------------------------------------------ */
/* Зареждане на снимка                                                 */
/* ------------------------------------------------------------------ */

async function handleFile(file) {
  if (!file || state.busy) return;
  const isImage = file.type
    ? file.type.startsWith('image/')
    : /\.(jpe?g|png|webp|bmp|gif|tiff?)$/i.test(file.name || '');
  if (!isImage) {
    toast('Моля, изберете изображение (JPG, PNG или WebP).', 'error');
    return;
  }

  setBusy(true);
  hideError();

  try {
    const bitmap = await decodeImage(file);
    const originalWidth = bitmap.width;
    const originalHeight = bitmap.height;
    if (!originalWidth || !originalHeight) throw new Error('Липсват размери на изображението.');

    const scale = els.downscale.checked
      ? Math.min(1, DOWNSCALE_LIMIT / Math.max(originalWidth, originalHeight))
      : 1;
    const width = Math.max(1, Math.round(originalWidth * scale));
    const height = Math.max(1, Math.round(originalHeight * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.imageSmoothingQuality = 'high';
    context.drawImage(bitmap, 0, 0, width, height);
    bitmap.close?.();

    state.file = file;
    state.imageWidth = originalWidth;
    state.imageHeight = originalHeight;
    state.width = width;
    state.height = height;
    state.source = canvas;
    state.results = null;
    state.xs = [];
    state.ys = [];

    state.previewUrl = canvas.toDataURL('image/jpeg', 0.92);
    showImage();
    clearResults();
    updateFileInfo(scale < 1);
    updateMapMeta();

    els.classifyBtn.disabled = !runner.ready;
    els.resetBtn.disabled = false;
    els.fileInput.value = '';
  } catch (error) {
    console.error(error);
    toast('Снимката не може да бъде прочетена. Опитайте с JPG или PNG.', 'error');
  } finally {
    setBusy(false);
  }
}

async function decodeImage(file) {
  if ('createImageBitmap' in window) {
    try {
      return await createImageBitmap(file);
    } catch {
      // някои формати не се поддържат от createImageBitmap — пробваме с <img>
    }
  }
  const url = URL.createObjectURL(file);
  try {
    return await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Неуспешно декодиране на изображението.'));
      image.src = url;
    });
  } finally {
    // Изображението вече е декодирано; освобождаваме URL-а.
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

function showImage() {
  els.mapImage.src = state.previewUrl;
  els.mapEmpty.classList.add('hidden');
  els.mapLayers.classList.remove('hidden');
  els.legend.hidden = true;
  els.errorBox.classList.add('hidden');
}

function updateFileInfo(wasDownscaled) {
  const tiles = positions(state.width, runner.tileSize).length
    * positions(state.height, runner.tileSize).length;
  const groundWidth = (state.imageWidth * 10) / 1000;
  const groundHeight = (state.imageHeight * 10) / 1000;
  const tileGround = wasDownscaled
    ? Math.round((runner.tileSize / Math.min(1, DOWNSCALE_LIMIT / Math.max(state.imageWidth, state.imageHeight))) * 10)
    : 640;

  els.fileInfo.innerHTML = `
    <strong title="${escapeHtml(state.file.name)}">${escapeHtml(state.file.name)}</strong>
    <span>Оригинал: ${state.imageWidth} × ${state.imageHeight} px ·
      обработена: ${state.width} × ${state.height} px</span>
    <span>Район: ≈ ${formatNumber(groundWidth)} × ${formatNumber(groundHeight)} km
      при 10 m/px · ${tiles} участъка</span>
    ${wasDownscaled
      ? `<span class="warn">Снимката е намалена. Един участък покрива ≈ ${tileGround} m,
           т.е. по-голяма площ от 640 m — резултатът е по-груб.</span>`
      : ''}
  `;
  els.fileInfo.classList.remove('hidden');
}

function updateMapMeta() {
  if (!state.source) {
    els.mapMeta.textContent = '';
    return;
  }
  const cols = positions(state.width, runner.tileSize).length;
  const rows = positions(state.height, runner.tileSize).length;
  els.mapMeta.textContent = `${cols * rows} участъка · ${runner.tileSize}×${runner.tileSize} px`;
}

/* ------------------------------------------------------------------ */
/* Класификация                                                        */
/* ------------------------------------------------------------------ */

async function classify() {
  if (!state.source || state.busy || !runner.ready) return;

  hideError();
  const tile = runner.tileSize;
  const xs = positions(state.width, tile);
  const ys = positions(state.height, tile);
  const total = xs.length * ys.length;

  if (total > MAX_TILES) {
    showError(
      `Снимката изисква ${total} участъка, а максимумът е ${MAX_TILES}. `
      + 'Качете по-малка снимка или оставете опцията за намаляване до 2000 px.',
    );
    return;
  }

  setBusy(true);
  clearResults();
  els.progress.hidden = false;
  setProgress(0, total);
  await nextFrame();

  tileCanvas.width = tile;
  tileCanvas.height = tile;
  tileCtx.imageSmoothingEnabled = false;

  const results = new Array(total);
  let done = 0;
  const batchSize = Math.min(BATCH_SIZE, runner.maxBatch);

  try {
    for (let start = 0; start < total; start += batchSize) {
      const batch = [];
      const specs = [];

      for (let index = start; index < Math.min(start + batchSize, total); index++) {
        const col = index % xs.length;
        const row = Math.floor(index / xs.length);
        const x = xs[col];
        const y = ys[row];
        const w = Math.min(tile, state.width);
        const h = Math.min(tile, state.height);

        tileCtx.clearRect(0, 0, tile, tile);
        tileCtx.drawImage(state.source, x, y, w, h, 0, 0, tile, tile);
        batch.push(tileCtx.getImageData(0, 0, tile, tile).data);
        specs.push({ x, y, w, h });
      }

      const predictions = await runner.predictBatch(batch);
      for (let i = 0; i < predictions.length; i++) {
        results[start + i] = {
          ...specs[i],
          probs: predictions[i].probs,
          index: predictions[i].index,
          confidence: predictions[i].confidence,
        };
      }

      done += batch.length;
      setProgress(done, total);
      await nextFrame();
    }

    state.xs = xs;
    state.ys = ys;
    state.results = results;

    drawOverlay();
    renderResults();
    els.legend.hidden = false;
  } catch (error) {
    console.error(error);
    showError(error.message || 'Класификацията се провали.');
    toast('Класификацията се провали. Вижте съобщението до картата.', 'error');
  } finally {
    els.progress.hidden = true;
    setBusy(false);
  }
}

function positions(length, tile) {
  if (length <= tile) return [0];
  const values = [];
  for (let position = 0; position + tile < length; position += tile) {
    values.push(position);
  }
  values.push(length - tile);
  return values;
}

/* ------------------------------------------------------------------ */
/* Резултати и карта                                                   */
/* ------------------------------------------------------------------ */

function renderResults() {
  const results = state.results;
  if (!results) return;

  const total = results.length;
  const counts = new Array(runner.groups.length).fill(0);
  let confidenceSum = 0;
  let uncertain = 0;

  for (const result of results) {
    counts[result.index] = (counts[result.index] || 0) + 1;
    if (result.confidence !== null) {
      confidenceSum += result.confidence;
      if (result.confidence < runner.threshold) uncertain++;
    }
  }

  const meanConfidence = confidenceSum / total;
  const uncertainShare = uncertain / total;

  els.summary.innerHTML = runner.groups.map((group, index) => {
    const share = counts[index] / total;
    return `
      <div class="stat" style="--c:${group.color}">
        <div class="stat-top">
          <span class="stat-dot"></span>
          <span class="stat-name">${escapeHtml(group.name)}</span>
          <strong class="stat-val">${formatPercent(share)}</strong>
        </div>
        <div class="stat-bar"><span style="width:${(share * 100).toFixed(1)}%"></span></div>
        <div class="stat-sub">${counts[index]} от ${total} участъка</div>
      </div>
    `;
  }).join('');

  const messages = [];
  if (runner.mode === 'demo') {
    messages.push(`
      <div class="notice demo">
        <strong>Демонстрационен режим</strong>
        <p>Моделът не е зареден, затова резултатите са евристични и служат само
        за проверка на интерфейса. Поставете <code>model.json</code>,
        <code>*.bin</code> и <code>preprocessing.json</code> в папката
        <code>model/</code>, за да видите реалните предсказания.</p>
      </div>
    `);
  }

  if (!runner.hasConfidence) {
    messages.push('<p class="muted">RBF SVM връща група за всеки участък. Оценка на увереността не е налична.</p>');
  } else if (meanConfidence < 0.5 || uncertainShare > 0.3) {
    messages.push(`
      <div class="notice danger">
        <strong>Резултатът е несигурен.</strong>
        <p>Средната увереност е ${formatPercent(meanConfidence)}, а
        ${formatPercent(uncertainShare)} от участъците са под
        ${formatPercent(runner.threshold)}. Опитайте следното:</p>
        <ul>
          <li>изрежете по-голям и по-еднороден район;</li>
          <li>уверете се, че около 64 пиксела отговарят на 640 m на терена;</li>
          <li>използвайте снимка без облаци, сенки и снежна покривка;</li>
          <li>проверете терена или се консултирайте със специалист.</li>
        </ul>
      </div>
    `);
  } else if (uncertainShare > 0.1) {
    messages.push(`
      <div class="notice warning">
        <strong>Част от резултата е несигурна.</strong>
        <p>${formatPercent(uncertainShare)} от участъците са с увереност под
        ${formatPercent(runner.threshold)}. Проверете маркираните участъци
        и, ако е възможно, качете снимка с по-добро качество и мащаб.</p>
      </div>
    `);
  } else {
    messages.push(`
      <div class="notice success">
        <strong>Моделът е относително уверен.</strong>
        <p>Средната увереност е ${formatPercent(meanConfidence)}. Резултатът
        все още е ориентировъчен и не заменя теренна проверка.</p>
      </div>
    `);
  }

  const confidenceSummary = runner.hasConfidence ? `
    <div class="conf-row">
      <span>Средна увереност</span>
      <div class="bar"><span style="width:${(meanConfidence * 100).toFixed(1)}%"></span></div>
      <strong>${formatPercent(meanConfidence)}</strong>
    </div>
    <p class="muted">
      Несигурни участъци (под ${formatPercent(runner.threshold)}):
      <strong>${uncertain}</strong> от ${total} (${formatPercent(uncertainShare)}).
    </p>
  ` : '';
  els.confidence.innerHTML = confidenceSummary + messages.join('');

  const modelName = runner.mode === 'server' ? `${runner.name} · ` : '';
  els.resultMeta.textContent = `${modelName}${total} участъка · ${runner.tileSize}×${runner.tileSize} px`;
  els.results.classList.remove('hidden');
}

function drawOverlay() {
  if (!state.results) return;

  const canvas = els.overlay;
  const context = canvas.getContext('2d');
  canvas.width = state.width;
  canvas.height = state.height;
  context.clearRect(0, 0, state.width, state.height);

  const opacity = Number(els.opacity.value) / 100;
  if (opacity <= 0) return;

  const lineWidth = Math.max(1, Math.round(state.width / 1200));

  for (const result of state.results) {
    const group = runner.groups[result.index] || runner.groups[0];
    const alpha = Math.min(1, opacity * (0.3 + 0.7 * (result.confidence ?? 1)));
    context.fillStyle = hexToRgba(group.color, alpha);
    context.fillRect(result.x, result.y, result.w, result.h);

    if (els.markUncertain.checked && result.confidence !== null && result.confidence < runner.threshold) {
      context.strokeStyle = 'rgba(255, 255, 255, 0.95)';
      context.lineWidth = lineWidth;
      context.setLineDash([6, 4]);
      context.strokeRect(
        result.x + lineWidth,
        result.y + lineWidth,
        Math.max(0, result.w - lineWidth * 2),
        Math.max(0, result.h - lineWidth * 2),
      );
      context.setLineDash([]);
    }
  }
}

function buildLegend() {
  els.legend.innerHTML = runner.groups.map((group) => `
    <span class="legend-item">
      <i style="background:${group.color}"></i>${escapeHtml(group.name)}
    </span>
  `).join('') + `
    <span class="legend-item legend-uncertain">
      <i></i>несигурен участък
    </span>
  `;
}

/* ------------------------------------------------------------------ */
/* Tooltip                                                             */
/* ------------------------------------------------------------------ */

function showTooltip(event) {
  if (!state.results) return;

  const rect = els.overlay.getBoundingClientRect();
  if (!rect.width || !rect.height) return;

  const x = ((event.clientX - rect.left) / rect.width) * state.width;
  const y = ((event.clientY - rect.top) / rect.height) * state.height;
  const hit = tileAt(x, y);

  if (!hit) {
    hideTooltip();
    return;
  }

  const { tile, col, row } = hit;
  const group = runner.groups[tile.index] || { name: '—', color: '#999' };

  els.tooltip.innerHTML = `
    <strong>${escapeHtml(group.name)}</strong>
    ${tile.confidence === null ? '' : `<span>увереност ${formatPercent(tile.confidence)}</span>`}
    <small>участък ${col + 1} × ${row + 1}</small>
  `;
  els.tooltip.hidden = false;

  const gap = 14;
  const box = els.tooltip.getBoundingClientRect();
  let left = event.clientX + gap;
  let top = event.clientY + gap;
  if (left + box.width > window.innerWidth - 8) left = event.clientX - box.width - gap;
  if (top + box.height > window.innerHeight - 8) top = event.clientY - box.height - gap;
  els.tooltip.style.left = `${Math.max(8, left)}px`;
  els.tooltip.style.top = `${Math.max(8, top)}px`;
}

function hideTooltip() {
  els.tooltip.hidden = true;
}

function tileAt(x, y) {
  if (!state.results || !state.xs.length || !state.ys.length) return null;
  if (x < 0 || y < 0 || x >= state.width || y >= state.height) return null;

  let col = 0;
  while (col + 1 < state.xs.length && state.xs[col + 1] <= x) col++;
  let row = 0;
  while (row + 1 < state.ys.length && state.ys[row + 1] <= y) row++;

  const tile = state.results[row * state.xs.length + col];
  if (!tile) return null;
  if (x < tile.x || x > tile.x + tile.w || y < tile.y || y > tile.y + tile.h) return null;
  return { tile, col, row };
}

/* ------------------------------------------------------------------ */
/* Проверка с тестовите примери                                        */
/* ------------------------------------------------------------------ */

async function runSelfTest() {
  if (!runner.hasTestExamples || state.busy) return;

  setBusy(true);
  els.selfTestOut.innerHTML = '<p class="muted">Изчисляване…</p>';

  try {
    const rows = await runner.selfTest();
    const allPass = rows.every((row) => row.pass);
    const groupName = (index) => escapeHtml(runner.groups[index]?.name ?? String(index));

    els.selfTestOut.innerHTML = `
      <div class="notice ${allPass ? 'success' : 'danger'}">
        <strong>${allPass ? 'Проверката мина.' : 'Има разлика с очаквания резултат.'}</strong>
        <p>${allPass
          ? 'Предсказанията съвпадат със запазените примери.'
          : 'В таблицата са показани примерите с разлика.'}</p>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Пример</th><th>Очаквано</th><th>Предсказано</th><th>Увереност</th><th>Макс. разлика</th><th>Статус</th></tr>
          </thead>
          <tbody>
            ${rows.map((row, index) => `
              <tr>
                <td>${index + 1}</td>
                <td>${groupName(row.expected)}</td>
                <td>${groupName(row.predicted)}</td>
                <td>${row.confidence === null ? '—' : formatPercent(row.confidence)}</td>
                <td>${row.maxDiff === null ? '—' : row.maxDiff.toExponential(1)}</td>
                <td>${row.pass ? '✓' : '✗'}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    `;
  } catch (error) {
    console.error(error);
    els.selfTestOut.innerHTML = `
      <div class="notice danger">
        <strong>Проверката не може да се изпълни.</strong>
        <p>${escapeHtml(error.message || 'Неизвестна грешка.')}</p>
      </div>
    `;
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------------ */
/* Състояние, прогрес, грешки                                          */
/* ------------------------------------------------------------------ */

function setStatus(mode) {
  const title = els.modelStatus.querySelector('.status-text strong');
  const text = els.modelStatus.querySelector('.status-text span');
  els.modelStatus.dataset.mode = mode === 'server' ? 'model' : mode;

  if (mode === 'server') {
    title.textContent = runner.name;
    text.textContent = `${runner.height}×${runner.width} px · ${runner.groups.length} групи · FastAPI`;
    els.modelStatus.title = '';
  } else if (mode === 'model') {
    title.textContent = 'Моделът е зареден';
    text.textContent = `CNN · ${runner.height}×${runner.width} px · `
      + `${runner.groups.length} групи · изпълнение в браузъра`;
    els.modelStatus.title = runner.modelError ? String(runner.modelError) : '';
  } else if (mode === 'demo') {
    title.textContent = 'Демо режим — моделът не е зареден';
    const reason = runner.modelError || runner.preprocessingError;
    text.textContent = runner.preprocessingError
      ? 'Липсват файловете на модела. Поставете ги в папка model/. Резултатите са евристични.'
      : 'Моделът не се зареди. Резултатите са евристични — вижте конзолата за грешката.';
    els.modelStatus.title = reason ? String(reason.message || reason) : '';
  } else if (mode === 'error') {
    title.textContent = 'Сървърът не е достъпен';
    text.textContent = 'Стартирайте FastAPI сървъра и презаредете страницата.';
    els.modelStatus.title = runner.modelError?.message ?? '';
  } else {
    title.textContent = 'Зареждане на модела…';
    text.textContent = 'Това може да отнеме няколко секунди.';
    els.modelStatus.title = '';
  }
}

function renderModelFacts() {
  if (!els.modelFacts) return;
  const facts = [
    ['Вход', `${runner.height}×${runner.width} px · RGB`],
    ['Изход', `${runner.groups.length} групи: ${runner.groups.map((group) => group.name).join(' · ')}`],
    ['Признаци', runner.activeModel?.inputs ?? runner.normalizationLabel],
    ['Данни', 'EuroSAT RGB · 27 000 снимки · 64×64 px'],
    ['Изпълнение', runner.mode === 'server' ? 'FastAPI сървър' : runner.mode === 'model'
      ? 'изцяло в браузъра (TensorFlow.js)'
      : runner.mode === 'demo'
        ? 'демо евристика (моделът липсва)'
        : runner.mode === 'error' ? 'сървърът не е достъпен' : 'зареждане…'],
  ];
  els.modelFacts.innerHTML = facts.map(([term, value]) => `
    <dt>${escapeHtml(term)}</dt><dd>${escapeHtml(value)}</dd>
  `).join('');
}

function updateThresholdText() {
  // Прагът се показва динамично в резултатите; тук само подготвяме заглавието.
  if (els.selfTestBtn && runner.mode === 'demo') {
    els.selfTestBtn.title = 'Проверката изисква зареден модел и test_examples в preprocessing.json.';
  }
}

function setBusy(busy) {
  state.busy = busy;
  els.dropzone.classList.toggle('disabled', busy);
  els.classifyBtn.disabled = busy || !state.source || !runner.ready;
  els.resetBtn.disabled = busy || !state.source;
  els.modelSelect.disabled = busy || runner.mode !== 'server';
  els.selfTestBtn.disabled = busy || !runner.hasTestExamples;
  els.markUncertain.disabled = !runner.hasConfidence;
  if (busy) hideTooltip();
}

function setProgress(done, total) {
  const percent = total ? Math.round((done / total) * 100) : 0;
  els.progressBar.style.width = `${percent}%`;
  els.progressPct.textContent = `${percent}%`;
  els.progressText.textContent = `Класифициране… ${done} / ${total} участъка`;
}

function showError(message) {
  els.errorBox.textContent = message;
  els.errorBox.classList.remove('hidden');
}

function hideError() {
  els.errorBox.classList.add('hidden');
}

function clearResults() {
  hideTooltip();
  state.results = null;
  state.xs = [];
  state.ys = [];
  els.results.classList.add('hidden');
  els.summary.innerHTML = '';
  els.confidence.innerHTML = '';
  els.resultMeta.textContent = '';
  els.legend.hidden = true;

  const canvas = els.overlay;
  canvas.width = 1;
  canvas.height = 1;
  canvas.getContext('2d').clearRect(0, 0, 1, 1);
}

function reset() {
  if (state.busy) return;

  state.file = null;
  state.source = null;
  state.results = null;
  state.xs = [];
  state.ys = [];
  state.previewUrl = null;

  els.mapImage.removeAttribute('src');
  els.mapLayers.classList.add('hidden');
  els.mapEmpty.classList.remove('hidden');
  els.fileInfo.classList.add('hidden');
  els.fileInfo.innerHTML = '';
  els.mapMeta.textContent = '';
  els.classifyBtn.disabled = true;
  els.resetBtn.disabled = true;
  els.fileInput.value = '';
  els.progress.hidden = true;
  els.errorBox.classList.add('hidden');
  clearResults();
}

/* ------------------------------------------------------------------ */
/* Малки помощни функции                                               */
/* ------------------------------------------------------------------ */

function nextFrame() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function formatPercent(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

function formatNumber(value) {
  return Number(value).toLocaleString('bg-BG', { maximumFractionDigits: 1 });
}

function hexToRgba(hex, alpha) {
  const normalized = hex.replace('#', '');
  const full = normalized.length === 3
    ? normalized.split('').map((char) => char + char).join('')
    : normalized;
  const number = Number.parseInt(full, 16);
  const r = (number >> 16) & 255;
  const g = (number >> 8) & 255;
  const b = number & 255;
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

let toastTimer = null;

function toast(message, kind = 'info') {
  els.toast.textContent = message;
  els.toast.classList.toggle('error', kind === 'error');
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 3200);
}
