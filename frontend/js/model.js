/**
 * Зареждане на експортирания модел и на preprocessing.json.
 *
 * Очакван формат (създаден от export_for_web в notebook-а):
 *   model/model.json          – TensorFlow.js graph model
 *   model/*.bin               – тегла
 *   model/preprocessing.json  – параметри за подготовка на входа
 *
 * Ако файловете липсват, приложението минава в демонстрационен режим с
 * евристика, за да може интерфейсът да се тества преди готовия модел.
 * Демо резултатите са ясно обозначени в интерфейса и НЕ са изход от CNN.
 */

export const DEFAULT_GROUPS = [
  { name: 'Природни', color: '#2e7d32' },
  { name: 'Земеделски', color: '#e8a300' },
  { name: 'Урбанизирани', color: '#d32f2f' },
];

const DEFAULT_TILE = 64;
const DEFAULT_THRESHOLD = 0.6;

export class ImpactModel {
  constructor(baseUrl = 'model/') {
    this.baseUrl = baseUrl;
    this.mode = 'loading'; // loading | model | demo
    this.preprocessing = {};
    this.groups = DEFAULT_GROUPS;
    this.tileSize = DEFAULT_TILE;
    this.height = DEFAULT_TILE;
    this.width = DEFAULT_TILE;
    this.threshold = DEFAULT_THRESHOLD;
    this.classGroups = null;
    this.normalizer = (value) => value / 255;
    this.normalizationLabel = 'деление на 255 (пиксели в [0, 1])';
    this.model = null;
    this.inputName = null;
    this.outputClasses = 0;
    this.modelError = null;
    this.preprocessingError = null;
  }

  get ready() {
    return this.mode === 'model' || this.mode === 'demo';
  }

  get hasTestExamples() {
    const examples = this.preprocessing?.test_examples;
    return this.mode === 'model'
      && examples
      && Array.isArray(examples.input)
      && examples.input.length > 0
      && Array.isArray(examples.output);
  }

  async init() {
    await this.#loadPreprocessing();
    await this.#loadModel();
    return this;
  }

  async #loadPreprocessing() {
    try {
      const response = await fetch(`${this.baseUrl}preprocessing.json`, { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const pre = await response.json();
      if (!pre || typeof pre !== 'object') throw new Error('Файлът не съдържа JSON обект.');
      this.preprocessing = pre;
      this.#applyPreprocessing(pre);
    } catch (error) {
      this.preprocessingError = error;
      this.#applyPreprocessing({});
    }
  }

  #applyPreprocessing(pre) {
    this.groups = readGroups(pre);

    let shape = readInputShape(pre);
    if (shape[0] !== shape[1]) {
      console.warn('Очаква се квадратен вход; използваме 64×64.', shape);
      shape = [DEFAULT_TILE, DEFAULT_TILE, 3];
    }
    this.height = shape[0];
    this.width = shape[1];
    this.tileSize = shape[0];

    this.threshold = readThreshold(pre);
    this.classGroups = readClassGroups(pre, this.groups.length);

    const normalizer = readNormalizer(pre);
    this.normalizer = normalizer.fn;
    this.normalizationLabel = normalizer.label;
  }

  async #loadModel() {
    try {
      const tf = window.tf;
      if (!tf) {
        throw new Error('TensorFlow.js не е зареден. Проверете интернет връзката и презаредете страницата.');
      }

      this.model = await tf.loadGraphModel(`${this.baseUrl}model.json`);
      this.inputName = this.model.inputs?.[0]?.name || null;

      // Ако preprocessing.json не указва форма (или не съвпада), взимаме
      // реалната форма от модела. Очакваме NHWC: [null, H, W, 3].
      const inputShape = this.model.inputs?.[0]?.shape;
      if (Array.isArray(inputShape) && inputShape.length === 4) {
        const height = Number(inputShape[1]);
        const width = Number(inputShape[2]);
        const channels = Number(inputShape[3]);
        if (Number.isFinite(height) && Number.isFinite(width)
            && height > 0 && width > 0 && height === width && channels === 3) {
          if (height !== this.height || width !== this.width) {
            console.info(`Използваме входа на модела: ${height}×${width}×3.`);
          }
          this.height = height;
          this.width = width;
          this.tileSize = height;
        }
      } else {
        console.warn('Не може да се прочете формата на входа на модела; използваме 64×64.');
      }

      const outputShape = this.model.outputs?.[0]?.shape;
      this.outputClasses = Array.isArray(outputShape)
        ? Number(outputShape[outputShape.length - 1])
        : 0;

      // Загряване, за да не е първото предсказание изключително бавно.
      const warm = tf.zeros([1, this.height, this.width, 3]);
      try {
        const { tensor, extras } = this.#execute(warm);
        await tensor.data();
        tensor.dispose();
        extras.forEach((item) => item?.dispose?.());
      } finally {
        warm.dispose();
      }

      this.mode = 'model';
    } catch (error) {
      this.modelError = error;
      this.mode = 'demo';
    }
  }

  #execute(input) {
    const tf = window.tf;
    let output;
    if (this.inputName) {
      try {
        output = this.model.execute({ [this.inputName]: input });
      } catch {
        // Някои graph модели приемат директно тензора.
        output = this.model.execute(input);
      }
    } else {
      output = this.model.execute(input);
    }

    const extras = [];
    let tensor;

    if (output instanceof tf.Tensor) {
      tensor = output;
    } else if (Array.isArray(output)) {
      tensor = output[0];
      extras.push(...output.slice(1));
    } else if (output && typeof output === 'object') {
      const values = Object.values(output);
      tensor = values[0];
      extras.push(...values.slice(1));
    } else {
      throw new Error('Моделът не върна тензор.');
    }

    if (!tensor || typeof tensor.data !== 'function') {
      throw new Error('Моделът върна неочакван изход.');
    }

    return { tensor, extras };
  }

  /**
   * @param {Uint8ClampedArray[]} rgbaTiles по един RGBA масив (64×64×4) за участък
   * @returns {Promise<Array<{probs: Float32Array, index: number, confidence: number}>>}
   */
  async predictBatch(rgbaTiles) {
    if (!rgbaTiles.length) return [];
    if (this.mode === 'model') return this.#predictModel(rgbaTiles);
    return rgbaTiles.map((rgba) => demoPredict(rgba, this.groups.length));
  }

  async #predictModel(rgbaTiles) {
    const tf = window.tf;
    const count = rgbaTiles.length;
    const pixels = this.height * this.width;
    const data = new Float32Array(count * pixels * 3);
    const normalize = this.normalizer;

    let cursor = 0;
    for (let t = 0; t < count; t++) {
      const rgba = rgbaTiles[t];
      for (let i = 0; i < pixels; i++) {
        const p = i * 4;
        data[cursor++] = normalize(rgba[p], 0);
        data[cursor++] = normalize(rgba[p + 1], 1);
        data[cursor++] = normalize(rgba[p + 2], 2);
      }
    }

    const input = tf.tensor4d(data, [count, this.height, this.width, 3]);
    let tensor = null;
    let extras = [];

    try {
      ({ tensor, extras } = this.#execute(input));
      const flat = await tensor.data();
      const shape = tensor.shape;
      const classes = shape[shape.length - 1];

      const result = [];
      for (let t = 0; t < count; t++) {
        const probs = reduceToGroups(
          (index) => flat[t * classes + index],
          classes,
          this.groups.length,
          this.classGroups,
        );
        result.push(withConfidence(probs));
      }
      return result;
    } finally {
      input.dispose();
      tensor?.dispose();
      extras.forEach((item) => item?.dispose?.());
    }
  }

  /**
   * Проверка с примерите, записани от export_for_web.
   * Входовете се подават директно (те са "вече подготвени" за модела).
   */
  async selfTest() {
    if (!this.hasTestExamples) {
      throw new Error('Няма тестови примери в preprocessing.json или моделът не е зареден.');
    }

    const tf = window.tf;
    const { input: inputs, output: expected } = this.preprocessing.test_examples;
    const count = inputs.length;
    const pixels = this.height * this.width;
    const flat = new Float32Array(count * pixels * 3);

    let cursor = 0;
    for (const image of inputs) {
      if (!Array.isArray(image) || image.length !== this.height) {
        throw new Error('Тестовите примери не отговарят на формата на входа на модела.');
      }
      for (let y = 0; y < this.height; y++) {
        const row = image[y];
        for (let x = 0; x < this.width; x++) {
          const channel = row?.[x] ?? [0, 0, 0];
          flat[cursor++] = Number(channel[0] ?? 0);
          flat[cursor++] = Number(channel[1] ?? 0);
          flat[cursor++] = Number(channel[2] ?? 0);
        }
      }
    }

    const input = tf.tensor4d(flat, [count, this.height, this.width, 3]);
    let tensor = null;
    let extras = [];

    try {
      ({ tensor, extras } = this.#execute(input));
      const flatOutput = await tensor.data();
      const shape = tensor.shape;
      const classes = shape[shape.length - 1];

      const rows = [];
      for (let i = 0; i < count; i++) {
        const predicted = withConfidence(reduceToGroups(
          (index) => flatOutput[i * classes + index],
          classes,
          this.groups.length,
          this.classGroups,
        ));

        const expectedRaw = Array.isArray(expected[i]) ? expected[i] : [];
        const expectedProbs = reduceToGroups(
          (index) => Number(expectedRaw[index] ?? 0),
          expectedRaw.length || classes,
          this.groups.length,
          this.classGroups,
        );

        let expectedIndex = 0;
        let expectedMax = -Infinity;
        let maxDiff = 0;
        for (let c = 0; c < expectedProbs.length; c++) {
          if (expectedProbs[c] > expectedMax) {
            expectedMax = expectedProbs[c];
            expectedIndex = c;
          }
          maxDiff = Math.max(maxDiff, Math.abs(expectedProbs[c] - predicted.probs[c]));
        }

        rows.push({
          predicted: predicted.index,
          expected: expectedIndex,
          confidence: predicted.confidence,
          maxDiff,
          pass: predicted.index === expectedIndex && maxDiff < 5e-3,
        });
      }
      return rows;
    } finally {
      input.dispose();
      tensor?.dispose();
      extras.forEach((item) => item?.dispose?.());
    }
  }
}

/* ------------------------------------------------------------------ */
/* Помощни функции                                                     */
/* ------------------------------------------------------------------ */

function readGroups(pre) {
  const raw = pre?.group_names ?? pre?.groups ?? pre?.class_names ?? null;

  if (Array.isArray(raw)) {
    if (raw.length === 3 && raw.every((value) => typeof value === 'string')) {
      return raw.map((name, index) => ({ name, color: colorForGroup(name, index) }));
    }
    if (raw.length === 3 && raw.every((value) => value && typeof value === 'object')) {
      return raw.map((group, index) => ({
        name: String(group.name ?? DEFAULT_GROUPS[index].name),
        color: group.color || colorForGroup(group.name, index),
      }));
    }
  }

  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const keys = Object.keys(raw);
    if (keys.length === 3) {
      return keys.map((name, index) => ({ name, color: colorForGroup(name, index) }));
    }
  }

  return DEFAULT_GROUPS;
}

function colorForGroup(name, index) {
  const normalized = String(name ?? '').toLowerCase();
  if (normalized.includes('природ') || normalized.includes('natural')) return '#2e7d32';
  if (normalized.includes('земедел') || normalized.includes('agric')) return '#e8a300';
  if (normalized.includes('урбан') || normalized.includes('urban')) return '#d32f2f';
  return DEFAULT_GROUPS[index]?.color || '#777777';
}

function readInputShape(pre) {
  const shape = pre?.input_shape;
  if (Array.isArray(shape)) {
    if (shape.length === 3) {
      const values = shape.map(Number);
      // Поддържаме NHWC (64, 64, 3). CHW се преобразува.
      if (values[2] === 3 || values[2] === 1) return values;
      if (values[0] === 3) return [values[1], values[2], values[0]];
    }
    if (shape.length === 2) {
      return [Number(shape[0]), Number(shape[1]), 3];
    }
  }
  return [DEFAULT_TILE, DEFAULT_TILE, 3];
}

function readThreshold(pre) {
  const raw = Number(pre?.uncertainty_threshold ?? pre?.confidence_threshold);
  return Number.isFinite(raw) && raw > 0 && raw < 1 ? raw : DEFAULT_THRESHOLD;
}

function readClassGroups(pre, groupCount) {
  const direct = pre?.class_groups ?? pre?.group_mapping ?? pre?.group_indices;
  if (Array.isArray(direct) && direct.length === groupCount && direct.every(Array.isArray)) {
    return direct;
  }

  // Ако моделът връща 10 класа, но preprocessing.json съдържа GROUPS
  // (име на група → имена на класове) и class_names, извеждаме индексите.
  const groups = pre?.groups;
  const classNames = pre?.class_names;
  if (
    groups && typeof groups === 'object' && !Array.isArray(groups)
    && Array.isArray(classNames)
  ) {
    const keys = Object.keys(groups);
    if (keys.length === groupCount) {
      const mapping = keys.map((key) => {
        const names = Array.isArray(groups[key]) ? groups[key] : [];
        return names.map((name) => classNames.indexOf(name));
      });
      if (mapping.every((list) => list.length > 0 && list.every((index) => index >= 0))) {
        return mapping;
      }
    }
  }

  return null;
}

function readNormalizer(pre) {
  const raw = pre?.normalization ?? pre?.normalisation ?? null;

  if (raw && typeof raw === 'object') {
    if (raw.mean !== undefined && raw.std !== undefined) {
      const mean = fillChannels(raw.mean, 0);
      const std = fillChannels(raw.std, 1);
      const unitRange = [...mean, ...std].every((value) => Math.abs(value) <= 2);
      const base = unitRange ? 255 : 1;
      return {
        label: `стандартизация mean/std (${unitRange ? '0–1' : '0–255'})`,
        fn: (value, channel) => ((value / base) - mean[channel]) / (std[channel] || 1),
      };
    }
    if (typeof raw.scale === 'number') {
      return {
        label: `умножение по ${raw.scale}`,
        fn: (value) => value * raw.scale,
      };
    }
    if (typeof raw.divisor === 'number') {
      return {
        label: `деление на ${raw.divisor}`,
        fn: (value) => value / raw.divisor,
      };
    }
  }

  if (typeof raw === 'string' && /255/.test(raw)) {
    return { label: 'деление на 255 (пиксели в [0, 1])', fn: (value) => value / 255 };
  }

  if (typeof pre?.rescale === 'number') {
    return {
      label: `умножение по ${pre.rescale}`,
      fn: (value) => value * pre.rescale,
    };
  }

  return { label: 'деление на 255 (пиксели в [0, 1])', fn: (value) => value / 255 };
}

function fillChannels(value, fallback) {
  const values = Array.isArray(value) ? value.map(Number) : [Number(value), Number(value), Number(value)];
  return [0, 1, 2].map((index) => (Number.isFinite(values[index]) ? values[index] : fallback));
}

function reduceToGroups(getter, classes, groupCount, classGroups) {
  if (classes === groupCount) {
    const probs = new Float32Array(groupCount);
    for (let c = 0; c < groupCount; c++) probs[c] = Number(getter(c) || 0);
    return probs;
  }

  if (classGroups) {
    const probs = new Float32Array(groupCount);
    for (let g = 0; g < groupCount; g++) {
      for (const classIndex of classGroups[g] || []) {
        if (classIndex >= 0 && classIndex < classes) {
          probs[g] += Number(getter(classIndex) || 0);
        }
      }
    }
    return probs;
  }

  throw new Error(
    `Моделът връща ${classes} класа, но приложението очаква ${groupCount} групи. `
    + 'Добавете class_groups (или groups + class_names) в preprocessing.json.',
  );
}

function withConfidence(probs) {
  let index = 0;
  let confidence = -Infinity;
  for (let c = 0; c < probs.length; c++) {
    if (probs[c] > confidence) {
      confidence = probs[c];
      index = c;
    }
  }
  if (!Number.isFinite(confidence)) confidence = 0;
  return { probs, index, confidence };
}

/**
 * Демонстрационна евристика — само за да работи интерфейсът без модел.
 * Не е обучен модел и не трябва да се използва за реален анализ.
 */
export function demoPredict(rgba, groupCount = 3) {
  const pixels = rgba.length / 4;
  let r = 0;
  let g = 0;
  let b = 0;
  let luminance = 0;
  let luminanceSq = 0;

  for (let p = 0; p < rgba.length; p += 4) {
    const red = rgba[p];
    const green = rgba[p + 1];
    const blue = rgba[p + 2];
    r += red;
    g += green;
    b += blue;
    const l = (red + green + blue) / 3;
    luminance += l;
    luminanceSq += l * l;
  }

  r /= pixels;
  g /= pixels;
  b /= pixels;
  luminance /= pixels;
  const variance = Math.max(0, (luminanceSq / pixels) - (luminance * luminance));

  const chroma = Math.max(r, g, b) - Math.min(r, g, b);
  const greenness = clamp((g - (r + b) / 2) / 60, 0, 1);
  const yellowness = clamp(((r + g) / 2 - b) / 60, 0, 1);
  const grayness = clamp(1 - chroma / 60, 0, 1);
  const texture = clamp(Math.sqrt(variance) / 45, 0, 1);
  const water = clamp((b - Math.max(r, g)) / 45, 0, 1);

  const scores = [
    2.4 * greenness + 2.2 * water + 0.2,
    1.9 * yellowness + 0.9 * greenness + 0.2 * texture + 0.25,
    1.8 * grayness + 1.5 * texture - 0.8 * greenness - 0.5 * yellowness,
  ];

  const max = Math.max(...scores);
  const exps = scores.map((score) => Math.exp(2.5 * (score - max)));
  const sum = exps.reduce((total, value) => total + value, 0);

  const probs = new Float32Array(groupCount);
  for (let c = 0; c < groupCount; c++) {
    probs[c] = (exps[c] ?? 0) / sum;
  }
  return withConfidence(probs);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}
