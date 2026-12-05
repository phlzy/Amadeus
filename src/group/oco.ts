import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { z } from 'zod';
import { writeAtomicFile } from '../atomic-file.js';
import type { ChattingMode } from '../config.js';
import { logEvent, logFailure } from '../log.js';
import { hasCode } from '../record.js';

export interface ModePreset {
  targetRatePerHour: number;
  baseThreshold: number;
  etaLambda: number;
  lambdaBase: number;
}

export const MODE_PRESETS: Readonly<Record<ChattingMode, ModePreset>> = {
  mentionOnly: {targetRatePerHour: 0, baseThreshold: 1, etaLambda: 0, lambdaBase: 1},
  restrained: {targetRatePerHour: 1.5, baseThreshold: 0.62, etaLambda: 0.18, lambdaBase: 0.15},
  natural: {targetRatePerHour: 3.5, baseThreshold: 0.50, etaLambda: 0.14, lambdaBase: 0.10},
  lively: {targetRatePerHour: 6.0, baseThreshold: 0.40, etaLambda: 0.10, lambdaBase: 0.05},
};

const OFFLINE_RESET_MS = 4 * 3600_000;
const OBSERVATION_WINDOW_MS = 180_000;
const CLOSURE_COOLDOWN_MS = 15 * 60_000;
const MAX_LAMBDA = 2.0;

const observationSchema = z.object({
  repliedAt: z.number().finite(),
  baselineRatePerMin: z.number().nonnegative(),
  directHits: z.number().int().nonnegative(),
  resolved: z.boolean(),
});

const groupStateSchema = z.object({
  version: z.literal(1),
  lambda: z.number().min(0).max(MAX_LAMBDA),
  updatedAt: z.number().finite(),
  closureCooldownUntil: z.number().finite().default(0),
  lastBotReplyAt: z.number().finite().default(0),
  thresholdBias: z.number().min(-0.25).max(0.25).default(0),
  pendingObservation: observationSchema.optional(),
});

export type GroupOcoState = z.infer<typeof groupStateSchema>;

export interface WakeChargeToken {
  groupId: string;
  deltaLambda: number;
  appliedAt: number;
  id: string;
}

export interface SoftDecision {
  wake: boolean;
  reason: 'mention_only' | 'closure_cooldown' | 'below_threshold' | 'wake';
  effectiveThreshold: number;
  lambda: number;
  charge?: WakeChargeToken;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function extractGroupId(conversationId: string): string {
  return conversationId.startsWith('group:') ? conversationId.slice('group:'.length) : conversationId;
}

export function resolveEffectiveMode(
  configuredMode: ChattingMode,
  recent10MinMessages: number,
  largeThreshold: number,
): ChattingMode {
  if (recent10MinMessages < largeThreshold) return configuredMode;
  if (configuredMode === 'lively') return 'natural';
  if (configuredMode === 'natural') return 'restrained';
  return configuredMode;
}

export class GroupOcoController {
  private readonly states = new Map<string, GroupOcoState>();
  private readonly inflightCharges = new Set<string>();
  private writes = Promise.resolve();

  constructor(
    private readonly stateDir: string,
    private readonly now: () => number = () => Date.now(),
  ) {}

  private fileFor(groupId: string): string {
    return path.join(this.stateDir, 'chatting', 'groups', `${groupId}.json`);
  }

  async loadGroup(conversationId: string, mode: ChattingMode): Promise<GroupOcoState> {
    const groupId = extractGroupId(conversationId);
    const existing = this.states.get(groupId);
    if (existing) {
      this.calibrateCrossRestart(existing, mode);
      return existing;
    }

    const preset = MODE_PRESETS[mode];
    const currentNow = this.now();
    let loaded: GroupOcoState | undefined;
    try {
      const raw = await readFile(this.fileFor(groupId), 'utf8');
      loaded = groupStateSchema.parse(JSON.parse(raw.replace(/^\uFEFF/, '')));
    } catch (error) {
      if (!hasCode(error, 'ENOENT')) {
        logFailure('warn', 'group_oco_state_read_failed', 'load_group_oco_state', error, 'invalid_config');
      }
    }

    const state: GroupOcoState = loaded ?? {
      version: 1,
      lambda: preset.lambdaBase,
      updatedAt: currentNow,
      closureCooldownUntil: 0,
      lastBotReplyAt: 0,
      thresholdBias: 0,
    };
    this.calibrateCrossRestart(state, mode);
    this.states.set(groupId, state);
    return state;
  }

  private calibrateCrossRestart(state: GroupOcoState, mode: ChattingMode): void {
    const currentNow = this.now();
    const preset = MODE_PRESETS[mode];
    const elapsed = Math.max(0, currentNow - state.updatedAt);

    if (elapsed > OFFLINE_RESET_MS) {
      state.lambda = preset.lambdaBase;
      state.updatedAt = currentNow;
      if (state.pendingObservation && currentNow - state.pendingObservation.repliedAt > OBSERVATION_WINDOW_MS) {
        state.pendingObservation = undefined;
      }
    }
    if (state.closureCooldownUntil > 0 && state.closureCooldownUntil <= currentNow) {
      state.closureCooldownUntil = 0;
    }
  }

  private advanceLambda(state: GroupOcoState, preset: ModePreset): void {
    const currentNow = this.now();
    const elapsedHours = Math.min(2, Math.max(0, currentNow - state.updatedAt) / 3600_000);
    if (elapsedHours > 0) {
      state.lambda = Math.max(0, state.lambda - preset.etaLambda * preset.targetRatePerHour * elapsedHours);
      state.updatedAt = currentNow;
    }
  }

  async evaluateSoftWake(
    conversationId: string,
    mode: ChattingMode,
    probability: number,
    thresholdBiasOverride = 0,
  ): Promise<SoftDecision> {
    if (mode === 'mentionOnly') {
      return {wake: false, reason: 'mention_only', effectiveThreshold: 1, lambda: 1};
    }

    const state = await this.loadGroup(conversationId, mode);
    const preset = MODE_PRESETS[mode];
    const currentNow = this.now();
    this.advanceLambda(state, preset);

    if (state.closureCooldownUntil > currentNow) {
      return {
        wake: false,
        reason: 'closure_cooldown',
        effectiveThreshold: 1,
        lambda: state.lambda,
      };
    }

    // Scale lambda into a bounded [0, 0.35] threshold adjustment
    const lambdaPenalty = Math.min(0.35, state.lambda * 0.25);
    const effectiveThreshold = clamp(
      preset.baseThreshold + state.thresholdBias + thresholdBiasOverride + lambdaPenalty,
      0.15,
      0.95,
    );

    if (probability < effectiveThreshold) {
      return {
        wake: false,
        reason: 'below_threshold',
        effectiveThreshold,
        lambda: state.lambda,
      };
    }

    const previousLambda = state.lambda;
    state.lambda = Math.min(MAX_LAMBDA, state.lambda + preset.etaLambda);
    state.updatedAt = currentNow;
    const charge: WakeChargeToken = {
      groupId: extractGroupId(conversationId),
      deltaLambda: state.lambda - previousLambda,
      appliedAt: currentNow,
      id: randomUUID(),
    };
    this.inflightCharges.add(charge.id);
    void this.persistGroup(charge.groupId, state);
    return {
      wake: true,
      reason: 'wake',
      effectiveThreshold,
      lambda: state.lambda,
      charge,
    };
  }

  async rollbackWake(charge: WakeChargeToken): Promise<void> {
    if (!this.inflightCharges.delete(charge.id)) return;
    const state = this.states.get(charge.groupId);
    if (!state) return;
    state.lambda = Math.max(0, state.lambda - charge.deltaLambda);
    state.updatedAt = this.now();
    logEvent('info', 'group_soft_wake_rolled_back', 'rollback_oco_budget');
    await this.persistGroup(charge.groupId, state);
  }

  confirmChargeUsed(charge?: WakeChargeToken): void {
    if (charge) this.inflightCharges.delete(charge.id);
  }

  async applyClosureCooldown(conversationId: string, mode: ChattingMode, durationMs = CLOSURE_COOLDOWN_MS): Promise<void> {
    const state = await this.loadGroup(conversationId, mode);
    state.closureCooldownUntil = Math.max(state.closureCooldownUntil, this.now() + durationMs);
    state.updatedAt = this.now();
    await this.persistGroup(extractGroupId(conversationId), state);
  }

  async recordBotReply(conversationId: string, mode: ChattingMode, baselineRatePerMin: number): Promise<void> {
    const state = await this.loadGroup(conversationId, mode);
    const currentNow = this.now();
    state.lastBotReplyAt = currentNow;
    state.closureCooldownUntil = 0;
    state.pendingObservation = {
      repliedAt: currentNow,
      baselineRatePerMin: Math.max(0, baselineRatePerMin),
      directHits: 0,
      resolved: false,
    };
    state.updatedAt = currentNow;
    await this.persistGroup(extractGroupId(conversationId), state);
  }

  async recordDirectFollowup(conversationId: string, mode: ChattingMode): Promise<void> {
    const state = await this.loadGroup(conversationId, mode);
    const obs = state.pendingObservation;
    const currentNow = this.now();
    if (!obs || obs.resolved || currentNow - obs.repliedAt > OBSERVATION_WINDOW_MS) return;
    obs.directHits += 1;
    obs.resolved = true;
    state.thresholdBias = clamp(state.thresholdBias - 0.02, -0.25, 0.25);
    state.updatedAt = currentNow;
    await this.persistGroup(extractGroupId(conversationId), state);
  }

  async settleObservationIfDue(
    conversationId: string,
    mode: ChattingMode,
    postRatePerMin: number,
  ): Promise<'positive' | 'mood_kill' | 'neutral' | undefined> {
    const state = await this.loadGroup(conversationId, mode);
    const obs = state.pendingObservation;
    if (!obs || obs.resolved) return undefined;
    const currentNow = this.now();
    if (currentNow - obs.repliedAt < OBSERVATION_WINDOW_MS) return undefined;

    obs.resolved = true;
    state.updatedAt = currentNow;
    const preset = MODE_PRESETS[mode];

    // Confounder-free cold-room attribution: only penalize when active group chatter dropped sharply right after our message.
    if (obs.directHits === 0 && obs.baselineRatePerMin >= 2.0 && postRatePerMin < obs.baselineRatePerMin * 0.2) {
      state.lambda = Math.min(MAX_LAMBDA, state.lambda + preset.etaLambda * 1.5);
      state.thresholdBias = clamp(state.thresholdBias + 0.03, -0.25, 0.25);
      await this.persistGroup(extractGroupId(conversationId), state);
      logEvent('info', 'group_oco_cold_room_adjusted', 'settle_observation');
      return 'mood_kill';
    }

    await this.persistGroup(extractGroupId(conversationId), state);
    return obs.directHits > 0 ? 'positive' : 'neutral';
  }

  flush(): Promise<void> {
    return this.writes.then(() => undefined, () => undefined);
  }

  private persistGroup(groupId: string, state: GroupOcoState): Promise<void> {
    const snapshot = structuredClone(state);
    const task = this.writes.then(() =>
      writeAtomicFile(this.fileFor(groupId), JSON.stringify(snapshot, null, 2) + '\n'),
    ).catch(error => {
      logFailure('warn', 'group_oco_state_write_failed', 'save_group_oco_state', error);
    });
    this.writes = task;
    return task;
  }
}
