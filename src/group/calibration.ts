import {
  DEFAULT_FEATURE_BIAS,
  DEFAULT_FEATURE_WEIGHTS,
  FEATURE_NAMES,
  scoreWakeFeatures,
  sigmoid,
  type FeatureName,
  type WakeFeatures,
} from './features.js';
import { isRecord } from '../record.js';

export interface CalibrationSample {
  features: WakeFeatures;
  label: number;
}

export interface CalibrationResult {
  weights: Record<FeatureName, number>;
  bias: number;
  metrics: {
    samples: number;
    accuracy: number;
    falseWakeRate: number;
    meanLoss: number;
  };
}

function toFeatures(raw: unknown): WakeFeatures | undefined {
  if (!isRecord(raw)) return undefined;
  const out: Partial<WakeFeatures> = {};
  for (const name of FEATURE_NAMES) {
    const value = raw[name];
    if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
    out[name] = value;
  }
  return out as WakeFeatures;
}

export function parseCalibrationJsonl(content: string): CalibrationSample[] {
  const samples: CalibrationSample[] = [];
  for (const line of content.split(/\r?\n/u)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parsed: unknown = JSON.parse(trimmed);
    if (!isRecord(parsed)) throw new Error('样本行必须是 JSON 对象');
    const features = toFeatures(parsed.features ?? parsed);
    const label = parsed.label;
    if (!features || typeof label !== 'number' || !Number.isFinite(label) || label < 0 || label > 1) {
      throw new Error('样本必须包含完整 9 维特征及 [0, 1] 区间标签');
    }
    samples.push({features, label});
  }
  return samples;
}

/**
 * Fit L2-regularized logistic regression weights from offline labeled group chat samples.
 */
export function calibrateWakeWeights(
  samples: readonly CalibrationSample[],
  options: {epochs?: number; learningRate?: number; l2?: number} = {},
): CalibrationResult {
  if (samples.length === 0) throw new Error('至少需要 1 条校准样本');
  const epochs = options.epochs ?? 500;
  const lr = options.learningRate ?? 0.2;
  const l2 = options.l2 ?? 0.05;

  const weights: Record<FeatureName, number> = {...DEFAULT_FEATURE_WEIGHTS};
  let bias = DEFAULT_FEATURE_BIAS;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW: Record<FeatureName, number> = Object.fromEntries(
      FEATURE_NAMES.map(name => [name, 0]),
    ) as Record<FeatureName, number>;
    let gradB = 0;

    for (const sample of samples) {
      let logit = bias;
      for (const name of FEATURE_NAMES) logit += weights[name] * sample.features[name];
      const pred = sigmoid(logit);
      const err = pred - sample.label;
      gradB += err;
      for (const name of FEATURE_NAMES) {
        gradW[name] += err * sample.features[name];
      }
    }

    const scale = 1 / samples.length;
    bias -= lr * (gradB * scale);
    for (const name of FEATURE_NAMES) {
      weights[name] -= lr * (gradW[name] * scale + l2 * weights[name]);
    }
  }

  const roundedWeights = Object.fromEntries(
    FEATURE_NAMES.map(name => [name, Number(weights[name].toFixed(4))]),
  ) as Record<FeatureName, number>;
  const roundedBias = Number(bias.toFixed(4));

  let correct = 0;
  let negativeCount = 0;
  let falseWakes = 0;
  let totalLoss = 0;
  for (const sample of samples) {
    const pred = scoreWakeFeatures(sample.features, roundedWeights, roundedBias).probability;
    const eps = 1e-9;
    totalLoss += -(sample.label * Math.log(pred + eps) + (1 - sample.label) * Math.log(1 - pred + eps));
    const predBinary = pred >= 0.5 ? 1 : 0;
    const trueBinary = sample.label >= 0.5 ? 1 : 0;
    if (predBinary === trueBinary) correct++;
    if (sample.label < 0.5) {
      negativeCount++;
      if (pred >= 0.5) falseWakes++;
    }
  }

  return {
    weights: roundedWeights,
    bias: roundedBias,
    metrics: {
      samples: samples.length,
      accuracy: Number((correct / samples.length).toFixed(4)),
      falseWakeRate: negativeCount > 0 ? Number((falseWakes / negativeCount).toFixed(4)) : 0,
      meanLoss: Number((totalLoss / samples.length).toFixed(4)),
    },
  };
}
