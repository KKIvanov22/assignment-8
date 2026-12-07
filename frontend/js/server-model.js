import { DEFAULT_GROUPS, ImpactModel } from './model.js';

const SERVER_ERROR = 'Връзката със сървъра за класификация не е налична.';

async function readJson(response) {
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : SERVER_ERROR);
  return data;
}

function loadBrowserRuntime() {
  if (window.tf) return Promise.resolve();
  return new Promise((resolve) => {
    const script = document.createElement('script');
    script.src = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
    const timeout = setTimeout(() => {
      script.remove();
      resolve();
    }, 5000);
    const finish = () => {
      clearTimeout(timeout);
      resolve();
    };
    script.addEventListener('load', finish, { once: true });
    script.addEventListener('error', finish, { once: true });
    document.head.append(script);
  });
}

export class ServerImpactModel extends ImpactModel {
  models = [];
  maxBatch = 64;
  activeModel = null;

  get ready() {
    return this.mode === 'server' || super.ready;
  }

  get hasTestExamples() {
    return this.mode === 'server' || super.hasTestExamples;
  }

  get hasConfidence() {
    return this.activeModel?.has_probabilities ?? true;
  }

  get name() {
    return this.activeModel?.name ?? 'CNN';
  }

  async init() {
    try {
      const response = await fetch('/api/models', { cache: 'no-store' });
      if (response.status === 404 || response.status === 405
        || (response.ok && !response.headers.get('content-type')?.includes('application/json'))) {
        await loadBrowserRuntime();
        return super.init();
      }
      const catalog = await readJson(response);
      this.models = catalog.models;
      this.selectModel(catalog.default);
      this.tileSize = this.width = this.height = catalog.tile_size;
      this.maxBatch = catalog.max_batch;
      this.groups = DEFAULT_GROUPS.map((group, i) => ({ ...group, name: catalog.labels[i] }));
      this.mode = 'server';
    } catch (error) {
      this.modelError = error;
      this.mode = 'error';
    }
    return this;
  }

  selectModel(id) {
    const model = this.models.find((item) => item.id === id);
    if (!model) throw new Error('Неизвестен модел.');
    this.activeModel = model;
  }

  async predictBatch(rgbaTiles) {
    if (this.mode !== 'server') return super.predictBatch(rgbaTiles);
    if (!rgbaTiles.length) return [];
    const modelId = this.activeModel.id;
    const tilePixels = this.width * this.height;
    const batch = new Uint8Array(rgbaTiles.length * tilePixels * 3);
    let cursor = 0;
    for (const tile of rgbaTiles) {
      if (tile.length !== tilePixels * 4) throw new Error('Невалиден размер на участък.');
      for (let pixel = 0; pixel < tile.length; pixel += 4) {
        batch[cursor++] = tile[pixel];
        batch[cursor++] = tile[pixel + 1];
        batch[cursor++] = tile[pixel + 2];
      }
    }
    const response = await fetch(`/api/predict/${encodeURIComponent(modelId)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: batch,
    });
    const result = await readJson(response);
    if (result.model !== modelId || result.predictions?.length !== rgbaTiles.length) {
      throw new Error('Сървърът върна непълен резултат.');
    }
    return result.predictions;
  }

  async selfTest() {
    if (this.mode !== 'server') return super.selfTest();
    return readJson(await fetch(`/api/self-test/${encodeURIComponent(this.activeModel.id)}`));
  }
}
