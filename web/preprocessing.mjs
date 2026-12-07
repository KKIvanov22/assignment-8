const f32 = Math.fround;
const side = 64;
const pixels = side * side;

function reflect(index) {
  while (index < 0 || index >= side) {
    index = index < 0 ? -index : 2 * side - index - 2;
  }
  return index;
}

function correlate(gray, kernel, x, y) {
  const radius = Math.floor(kernel.length / 2);
  let value = 0;
  for (let j = 0; j < kernel.length; j++) {
    const row = reflect(y + j - radius) * side;
    for (let i = 0; i < kernel[j].length; i++) {
      value += kernel[j][i] * gray[row + reflect(x + i - radius)];
    }
  }
  return value;
}

function texture(gray, x, y, config, entropy) {
  const radius = Math.floor(config.window_size / 2);
  const area = config.window_size ** 2;
  const counts = entropy ? new Uint16Array(config.entropy_bins) : null;
  let mean = 0;
  let squares = 0;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      const value = gray[reflect(y + dy) * side + reflect(x + dx)];
      if (entropy) {
        counts[Math.min(Math.floor(f32(value * config.entropy_bins)), config.entropy_bins - 1)]++;
      } else {
        mean += value;
        squares += value * value;
      }
    }
  }
  if (!entropy) return Math.sqrt(Math.max(0, squares / area - (mean / area) ** 2));
  let result = 0;
  for (const count of counts) {
    if (count) {
      const probability = count / area;
      result -= probability * Math.log2(probability);
    }
  }
  return result;
}

export function preprocess(raw, config) {
  if (raw.length !== pixels * 3) throw new RangeError("Expected 64×64 RGB uint8.");
  const names = config.channel_order.slice(3);
  const [wr, wg, wb] = config.grayscale_weights.map(f32);
  const count = config.channel_order.length;
  const output = new Float32Array(pixels * count);
  const gray = new Float32Array(pixels);
  for (let index = 0; index < pixels; index++) {
    const pos = index * count;
    const r = f32(raw[index * 3] / config.rgb_divisor);
    const g = f32(raw[index * 3 + 1] / config.rgb_divisor);
    const b = f32(raw[index * 3 + 2] / config.rgb_divisor);
    output[pos] = r;
    output[pos + 1] = g;
    output[pos + 2] = b;
    gray[index] = f32(f32(f32(r * wr) + f32(g * wg)) + f32(b * wb));
  }
  for (let index = 0; index < pixels; index++) {
    const pos = index * count;
    const [r, g, b] = [output[pos], output[pos + 1], output[pos + 2]];
    const x = index % side;
    const y = Math.floor(index / side);
    for (let channel = 0; channel < names.length; channel++) {
      const name = names[channel];
      let value;
      switch (name) {
        case "exg":
          value = 2 * g - r - b;
          break;
        case "sobel":
          value = Math.hypot(...config.sobel_kernels.map(kernel => correlate(gray, kernel, x, y)));
          break;
        case "local_std":
          value = texture(gray, x, y, config, false);
          break;
        case "gabor":
          value = config.gabor.pairs.reduce(
            (sum, pair) => sum + Math.hypot(...pair.map(kernel => correlate(gray, kernel, x, y))), 0
          ) / config.gabor.pairs.length;
          break;
        case "saturation": {
          const high = Math.max(r, g, b);
          value = (high - Math.min(r, g, b)) / (high + config.epsilon);
          break;
        }
        case "green_red":
          value = (g - r) / (g + r + config.epsilon);
          break;
        case "entropy":
          value = texture(gray, x, y, config, true);
          break;
        default:
          throw new Error("Unrecognized feature " + name);
      }
      const {mean, std} = config.standardization[name];
      output[pos + channel + 3] = (value - mean) / std;
    }
  }
  return output;
}
