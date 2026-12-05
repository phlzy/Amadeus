import { cosineSimilarity } from '../media/embedding.js';
import type { PassiveEntry } from './passive-buffer.js';

export interface WakeFeatures {
  s_interest: number;
  s_memory: number;
  s_topic_shift: number;
  u_continuity: number;
  u_question: number;
  u_chorus: number;
  d_affinity: number;
  d_pace_fit: number;
  d_info_len: number;
}

export type FeatureName = keyof WakeFeatures;
export type PromptRoute = 'direct' | 'chorus' | 'question' | 'continuity' | 'interest';

export const FEATURE_NAMES: readonly FeatureName[] = [
  's_interest',
  's_memory',
  's_topic_shift',
  'u_continuity',
  'u_question',
  'u_chorus',
  'd_affinity',
  'd_pace_fit',
  'd_info_len',
];

export const DEFAULT_FEATURE_WEIGHTS: Readonly<Record<FeatureName, number>> = {
  s_interest: 1.8,
  s_memory: 1.4,
  s_topic_shift: 0.3,
  u_continuity: 1.6,
  u_question: 1.1,
  u_chorus: 0.9,
  d_affinity: 0.6,
  d_pace_fit: 0.8,
  d_info_len: 0.5,
};

export const DEFAULT_FEATURE_BIAS = -2.6;

export const DEFAULT_QUESTION_PROTOTYPES: readonly string[] = [
  '这个报错怎么解决啊，卡半天了',
  '有没有懂的群友帮忙看一下',
  '请问大家推荐用哪个工具比较好',
  '有人知道这是什么原因导致的吗',
  '为什么这里运行起来不对劲',
  '求问一下这个配置怎么改才行',
];

const QUESTION_WORD_RE = /(?:怎么|咋|为啥|为什么|请问|求问|推荐|懂哥|救命|帮忙看看|有人知道|谁知道|行不行|能不能|是什么)/u;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function sigmoid(logit: number): number {
  if (logit >= 30) return 1;
  if (logit <= -30) return 0;
  return 1 / (1 + Math.exp(-logit));
}

/**
 * Inverted-U pace curve centered around comfortable chat velocity (~4 msg/min):
 * too quiet -> low (~0.2), conversational -> ~0.85-1.0, heavy spam -> drops near 0.
 */
export function computePaceFit(messagesPerMinute: number): number {
  const rate = Math.max(0, messagesPerMinute);
  if (rate <= 0) return 0.15;
  const logDiff = Math.log1p(rate) - Math.log1p(4);
  const sigma = rate < 4 ? 1.1 : 0.85;
  return clamp01(Math.exp(-(logDiff * logDiff) / (2 * sigma * sigma)));
}

export function computeQuestionScore(text: string, questionCosMax = 0): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  let syntactic = 0;
  if (/[?？]/u.test(trimmed)) syntactic += 0.55;
  if (QUESTION_WORD_RE.test(trimmed)) syntactic += 0.45;
  syntactic = clamp01(syntactic);
  if (questionCosMax <= 0) return syntactic;
  return clamp01(syntactic * 0.6 + clamp01(questionCosMax) * 0.4);
}

export function computeChorusScore(entries: readonly PassiveEntry[], nowMs: number): number {
  const windowStart = nowMs - 45_000;
  const recent = entries.filter(entry => !entry.isSelf && entry.timestamp >= windowStart);
  if (recent.length === 0) return 0;
  const distinctSpeakers = new Set(recent.map(entry => entry.senderId)).size;
  let score = distinctSpeakers >= 3 ? 0.65 : distinctSpeakers === 2 ? 0.35 : 0.1;

  // Detect repetition / meme chorus across speakers
  const normalizedCounts = new Map<string, number>();
  let exclamationHits = 0;
  for (const entry of recent) {
    const key = entry.text.toLowerCase().replace(/[\s\p{P}\p{S}]+/gu, '');
    if (key) normalizedCounts.set(key, (normalizedCounts.get(key) ?? 0) + 1);
    if (/[!！~～草哈笑]/u.test(entry.text)) exclamationHits++;
  }
  const maxRepeat = Math.max(0, ...normalizedCounts.values());
  if (maxRepeat >= 2) score += 0.25;
  if (exclamationHits >= 2) score += 0.15;
  return clamp01(score);
}

export interface FeatureExtractionInput {
  text: string;
  senderIds: readonly string[];
  recentEntries: readonly PassiveEntry[];
  recent3MinCount?: number;
  nowMs: number;
  messageEmbedding?: readonly number[];
  interestEmbeddings?: readonly (readonly number[])[];
  questionEmbeddings?: readonly (readonly number[])[];
  groupEmaEmbedding?: readonly number[];
  lastBotReplyAt?: number;
  lastBotTargetSenders?: ReadonlySet<string>;
  memorySimilarity?: number;
  speakerAffinity?: number;
}

export function extractWakeFeatures(input: FeatureExtractionInput): WakeFeatures {
  const {text, senderIds, recentEntries, nowMs, messageEmbedding} = input;

  let s_interest = 0;
  if (messageEmbedding?.length && input.interestEmbeddings?.length) {
    for (const proto of input.interestEmbeddings) {
      s_interest = Math.max(s_interest, cosineSimilarity(messageEmbedding, proto));
    }
    s_interest = clamp01(s_interest);
  }

  let questionCosMax = 0;
  if (messageEmbedding?.length && input.questionEmbeddings?.length) {
    for (const proto of input.questionEmbeddings) {
      questionCosMax = Math.max(questionCosMax, cosineSimilarity(messageEmbedding, proto));
    }
  }

  const s_memory = clamp01(input.memorySimilarity ?? 0);

  let s_topic_shift = 0.5;
  if (messageEmbedding?.length && input.groupEmaEmbedding?.length) {
    s_topic_shift = clamp01(1 - Math.max(0, cosineSimilarity(messageEmbedding, input.groupEmaEmbedding)));
  }

  let u_continuity = 0;
  if (input.lastBotReplyAt && input.lastBotReplyAt > 0 && nowMs >= input.lastBotReplyAt) {
    const elapsedMs = nowMs - input.lastBotReplyAt;
    if (elapsedMs <= 120_000) {
      const sameParticipants = !input.lastBotTargetSenders?.size ||
        senderIds.some(id => input.lastBotTargetSenders!.has(id));
      if (sameParticipants) {
        const shiftPenalty = s_topic_shift > 0.72 ? 0.35 : 1;
        u_continuity = clamp01(Math.exp(-elapsedMs / 45_000) * shiftPenalty);
      }
    }
  }

  const u_question = computeQuestionScore(text, questionCosMax);
  const u_chorus = computeChorusScore(recentEntries, nowMs);
  const d_affinity = clamp(input.speakerAffinity ?? 0, -1, 1);

  const threeMinCount = input.recent3MinCount ??
    recentEntries.filter(entry => !entry.isSelf && entry.timestamp >= nowMs - 180_000).length;
  const d_pace_fit = computePaceFit(threeMinCount / 3);

  const cleanLen = text.replace(/\s+/gu, '').length;
  const d_info_len = cleanLen > 0 ? clamp01(Math.log1p(cleanLen) / Math.log(80)) : 0;

  return {
    s_interest,
    s_memory,
    s_topic_shift,
    u_continuity,
    u_question,
    u_chorus,
    d_affinity,
    d_pace_fit,
    d_info_len,
  };
}

export interface FeatureScoreResult {
  logit: number;
  probability: number;
  dominantDriver: Exclude<PromptRoute, 'direct'>;
}

export function scoreWakeFeatures(
  features: WakeFeatures,
  weightOverrides?: Readonly<Record<string, number>>,
  bias = DEFAULT_FEATURE_BIAS,
): FeatureScoreResult {
  let logit = bias;
  for (const name of FEATURE_NAMES) {
    const weight = weightOverrides?.[name] ?? DEFAULT_FEATURE_WEIGHTS[name];
    logit += weight * features[name];
  }
  const driverContributions: Array<{driver: Exclude<PromptRoute, 'direct'>; score: number}> = [
    {driver: 'continuity', score: features.u_continuity * (weightOverrides?.u_continuity ?? DEFAULT_FEATURE_WEIGHTS.u_continuity)},
    {driver: 'question', score: features.u_question * (weightOverrides?.u_question ?? DEFAULT_FEATURE_WEIGHTS.u_question)},
    {driver: 'interest', score: Math.max(features.s_interest, features.s_memory) * (weightOverrides?.s_interest ?? DEFAULT_FEATURE_WEIGHTS.s_interest)},
    {driver: 'chorus', score: features.u_chorus * (weightOverrides?.u_chorus ?? DEFAULT_FEATURE_WEIGHTS.u_chorus)},
  ];
  driverContributions.sort((a, b) => b.score - a.score);
  return {
    logit,
    probability: sigmoid(logit),
    dominantDriver: driverContributions[0]!.driver,
  };
}

export function toFeatureVector(features: WakeFeatures): number[] {
  return FEATURE_NAMES.map(name => features[name]);
}
