import type { ChattingMode, Config } from '../config.js';
import type { ChatMessage, PlatformMessage } from '../core/contracts.js';
import { classifyPlatformMessage } from '../input/normalize.js';
import { logEvent, logFailure } from '../log.js';
import {
  emaVector,
  PrototypeVectorCache,
  type EmbeddingClient,
} from '../media/embedding.js';
import { GroupBatcher, type FlushedBatch } from './batcher.js';
import {
  DEFAULT_QUESTION_PROTOTYPES,
  extractWakeFeatures,
  scoreWakeFeatures,
} from './features.js';
import {
  classifyClosureSignal,
  isFishBurst,
  isJunkMessage,
  isQuietHours,
  isSpamOrCommand,
} from './guards.js';
import {
  GroupOcoController,
  resolveEffectiveMode,
  type WakeChargeToken,
} from './oco.js';
import { PassiveGroupBuffer } from './passive-buffer.js';
import { applyGroupRoutingContext } from './prompt-routing.js';

export interface CoordinatorDeps {
  config: Pick<Config, 'owner' | 'ownerAllowed' | 'blockedUsers' | 'groupAllowed' | 'chatting' | 'embedding'>;
  stateDir: string;
  enqueue: (message: ChatMessage) => void;
  hasPendingOwner: () => boolean;
  onOwnerControlMessage?: (text: string) => boolean;
  embeddingClient?: EmbeddingClient;
  now?: () => number;
}

const CLOSURE_WINDOW_MS = 180_000;
const EMA_ALPHA = 0.25;

function groupPeerId(conversationId: string): string {
  return conversationId.startsWith('group:') ? conversationId.slice('group:'.length) : conversationId;
}

export class GroupAttentionCoordinator {
  private readonly passiveBuffer: PassiveGroupBuffer;
  private readonly batcher: GroupBatcher;
  private readonly oco: GroupOcoController;
  private readonly interestCache?: PrototypeVectorCache;
  private readonly questionCache?: PrototypeVectorCache;
  private readonly embeddingClient?: EmbeddingClient;
  private readonly groupEmas = new Map<string, number[]>();
  private readonly pendingCharges = new Map<string, WakeChargeToken>();
  private readonly lastBotInterlocutors = new Map<string, Set<string>>();
  private readonly lastBotReplies = new Map<string, number>();
  private readonly flushChains = new Map<string, Promise<void>>();
  private readonly now: () => number;
  private readonly lifetime = new AbortController();
  private timer: ReturnType<typeof setTimeout> | undefined;
  private disposed = false;

  constructor(private readonly deps: CoordinatorDeps) {
    this.now = deps.now ?? (() => Date.now());
    this.passiveBuffer = new PassiveGroupBuffer({now: this.now});
    this.batcher = new GroupBatcher({
      directWindowMs: deps.config.chatting.directWindowMs,
      softWindowMs: deps.config.chatting.softWindowMs,
      now: this.now,
    });
    this.oco = new GroupOcoController(deps.stateDir, this.now);
    this.embeddingClient = deps.embeddingClient;
    if (this.embeddingClient) {
      this.interestCache = new PrototypeVectorCache(this.embeddingClient);
      this.questionCache = new PrototypeVectorCache(this.embeddingClient);
    }
  }

  handlePlatformMessage(input: PlatformMessage): void {
    if (this.disposed) return;
    const classified = classifyPlatformMessage(input, this.deps.config, this.deps.config.chatting.aliases);
    if (!classified) return;

    if (classified.kind === 'owner') {
      if (this.deps.onOwnerControlMessage?.(classified.message.text)) return;
      this.deps.enqueue(classified.message);
      return;
    }

    const {message, direct, calledName} = classified;
    if (!this.deps.config.chatting.passiveListen) {
      if (direct) {
        this.deps.enqueue({
          ...message,
          ttlMs: this.deps.config.chatting.groupTtlMs,
          promptRoute: 'direct',
        });
      }
      return;
    }

    const recorded = this.passiveBuffer.recordMessage(message);
    const taggedMessage = recorded ? {...message, batchPassiveSeqs: [recorded.seq]} : message;
    const effectiveMode = this.effectiveModeFor(message.conversationId);

    if (direct) {
      void this.oco.recordDirectFollowup(message.conversationId, effectiveMode);
    } else {
      const lastBotAt = this.lastBotReplies.get(message.conversationId) ?? 0;
      const closure = classifyClosureSignal(message.text);
      if (lastBotAt > 0 && this.now() - lastBotAt <= CLOSURE_WINDOW_MS &&
          (closure === 'farewell' || closure === 'ack')) {
        void this.oco.applyClosureCooldown(message.conversationId, effectiveMode);
      }
    }

    const softBlocked =
      effectiveMode === 'mentionOnly' ||
      Boolean(message.atOther) ||
      Boolean(message.quoteTargetIsOther) ||
      isJunkMessage(message.text) ||
      isSpamOrCommand(message.text) ||
      isQuietHours(this.now(), this.deps.config.chatting.quietHours);

    if (!direct && softBlocked) return;

    const immediate = this.batcher.push({
      message: taggedMessage,
      direct,
      calledName,
      softEligible: !direct && !softBlocked,
      arrivedAt: this.now(),
    });
    if (immediate) this.scheduleBatchProcessing(immediate);
    this.armTimer();
  }

  prepareForRun(message: ChatMessage): ChatMessage {
    if (message.audience !== 'group') return message;
    if (message.softWakeChargeIds?.length) {
      const charges = message.softWakeChargeIds
        .map(id => {
          const charge = this.pendingCharges.get(id);
          if (charge) this.pendingCharges.delete(id);
          return charge;
        })
        .filter((charge): charge is WakeChargeToken => Boolean(charge));
      if (message.promptRoute === 'direct') {
        for (const charge of charges) void this.oco.rollbackWake(charge);
      } else if (charges.length > 0) {
        this.oco.confirmChargeUsed(charges[charges.length - 1]);
        for (const extra of charges.slice(0, -1)) void this.oco.rollbackWake(extra);
      }
    }
    if (!this.deps.config.chatting.passiveListen) return message;
    const recentContext = this.passiveBuffer.formatContext(message.conversationId, {
      excludeMessageIds: message.batchMessageIds ? new Set(message.batchMessageIds) : undefined,
      excludeSeqs: message.batchPassiveSeqs ? new Set(message.batchPassiveSeqs) : undefined,
    });
    return applyGroupRoutingContext(message, {
      recentContext,
      route: message.promptRoute,
    });
  }

  onGroupExpired(message: ChatMessage): void {
    for (const id of message.softWakeChargeIds ?? []) {
      const charge = this.pendingCharges.get(id);
      if (!charge) continue;
      this.pendingCharges.delete(id);
      void this.oco.rollbackWake(charge);
    }
  }

  onBotReplySent(conversationId: string, text: string): void {
    const currentNow = this.now();
    this.passiveBuffer.recordBotReply(conversationId, text, currentNow);
    this.lastBotReplies.set(conversationId, currentNow);

    const recentWindow = this.passiveBuffer.recent(conversationId, 180_000).filter(entry => !entry.isSelf);
    const interlocutors = new Set(recentWindow.slice(-4).map(entry => entry.senderId));
    if (interlocutors.size > 0) this.lastBotInterlocutors.set(conversationId, interlocutors);

    const baselineRatePerMin = this.passiveBuffer.countSince(conversationId, 180_000) / 3;
    const mode = this.effectiveModeFor(conversationId);
    void this.oco.recordBotReply(conversationId, mode, baselineRatePerMin);
  }

  async flushPending(): Promise<void> {
    const batches = this.batcher.flushAll(this.now());
    for (const batch of batches) {
      this.scheduleBatchProcessing(batch);
    }
    await Promise.all([...this.flushChains.values()]);
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    if (this.timer !== undefined) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    this.lifetime.abort();
    this.pendingCharges.clear();
    await Promise.allSettled([...this.flushChains.values()]);
    await this.oco.flush();
  }

  private configuredModeFor(conversationId: string): ChattingMode {
    const peerId = groupPeerId(conversationId);
    return this.deps.config.chatting.groupModes[peerId] ?? this.deps.config.chatting.mode;
  }

  private effectiveModeFor(conversationId: string): ChattingMode {
    const recent10Min = this.passiveBuffer.countSince(conversationId, 10 * 60_000);
    return resolveEffectiveMode(
      this.configuredModeFor(conversationId),
      recent10Min,
      this.deps.config.chatting.largeGroupMessageThreshold,
    );
  }

  private armTimer(): void {
    if (this.disposed) return;
    if (this.timer !== undefined) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    const deadline = this.batcher.nextDeadline();
    if (deadline === undefined) return;
    const delayMs = Math.max(0, deadline - this.now());
    this.timer = setTimeout(() => {
      this.timer = undefined;
      if (this.disposed) return;
      for (const batch of this.batcher.flushDue(this.now())) {
        this.scheduleBatchProcessing(batch);
      }
      this.armTimer();
    }, delayMs);
    this.timer.unref?.();
  }

  private scheduleBatchProcessing(batch: FlushedBatch): void {
    const previous = this.flushChains.get(batch.conversationId) ?? Promise.resolve();
    const task = previous
      .then(() => this.processBatch(batch))
      .catch(error => {
        if (!this.disposed && !this.lifetime.signal.aborted) {
          logFailure('warn', 'group_attention_batch_failed', 'process_group_batch', error);
        }
      })
      .finally(() => {
        if (this.flushChains.get(batch.conversationId) === task) {
          this.flushChains.delete(batch.conversationId);
        }
      });
    this.flushChains.set(batch.conversationId, task);
  }

  private async processBatch(batch: FlushedBatch): Promise<void> {
    if (this.disposed || this.lifetime.signal.aborted) return;
    const batchMessageIds = batch.messages
      .map(message => message.messageId)
      .filter((id): id is string => Boolean(id));

    if (batch.hasDirect) {
      this.deps.enqueue({
        ...batch.merged,
        ttlMs: this.deps.config.chatting.groupTtlMs,
        formattedGroupContext: true,
        promptRoute: 'direct',
        ...(batchMessageIds.length ? {batchMessageIds} : {}),
      });
      return;
    }

    if (!batch.hasSoftEligible) return;
    if (this.deps.hasPendingOwner()) return;

    const currentNow = this.now();
    if (isQuietHours(currentNow, this.deps.config.chatting.quietHours)) return;

    const recent5Min = this.passiveBuffer.recent(batch.conversationId, 5 * 60_000);
    if (isFishBurst(recent5Min)) return;

    const mode = this.effectiveModeFor(batch.conversationId);
    if (mode === 'mentionOnly') return;

    const recentEntries = this.passiveBuffer.recent(batch.conversationId, 180_000);
    const recent3MinCount = this.passiveBuffer.countSince(batch.conversationId, 180_000);
    await this.oco.settleObservationIfDue(batch.conversationId, mode, recent3MinCount / 3);

    const batchText = batch.merged.text.trim();
    let messageEmbedding: number[] | undefined;
    let interestEmbeddings: number[][] | undefined;
    let questionEmbeddings: number[][] | undefined;

    if (this.embeddingClient && batchText) {
      try {
        const questionProtos = this.deps.config.chatting.questionPrototypes ?? DEFAULT_QUESTION_PROTOTYPES;
        const [msgVectors, interestVecs, questionVecs] = await Promise.all([
          this.embeddingClient.embed([batchText], this.lifetime.signal),
          this.interestCache
            ? this.interestCache.get(this.deps.config.chatting.interestPrototypes, this.lifetime.signal)
            : Promise.resolve([]),
          this.questionCache
            ? this.questionCache.get(questionProtos, this.lifetime.signal)
            : Promise.resolve([]),
        ]);
        messageEmbedding = msgVectors[0];
        interestEmbeddings = interestVecs;
        questionEmbeddings = questionVecs;
      } catch (error) {
        if (this.lifetime.signal.aborted) return;
        logFailure('warn', 'group_embedding_failed', 'fetch_embeddings', error);
      }
    }

    const previousEma = this.groupEmas.get(batch.conversationId);
    const senderIds = batch.messages.map(m => m.senderId).filter((id): id is string => Boolean(id));
    const features = extractWakeFeatures({
      text: batchText,
      senderIds,
      recentEntries,
      recent3MinCount,
      nowMs: currentNow,
      messageEmbedding,
      interestEmbeddings,
      questionEmbeddings,
      groupEmaEmbedding: previousEma,
      lastBotReplyAt: this.lastBotReplies.get(batch.conversationId),
      lastBotTargetSenders: this.lastBotInterlocutors.get(batch.conversationId),
    });

    if (messageEmbedding?.length) {
      this.groupEmas.set(batch.conversationId, emaVector(previousEma, messageEmbedding, EMA_ALPHA));
    }

    const scored = scoreWakeFeatures(
      features,
      this.deps.config.chatting.weights,
      this.deps.config.chatting.bias,
    );
    const decision = await this.oco.evaluateSoftWake(
      batch.conversationId,
      mode,
      scored.probability,
      this.deps.config.chatting.thresholdBias ?? 0,
    );

    if (!decision.wake) return;

    logEvent('info', 'group_soft_wake_triggered', 'evaluate_soft_wake');
    if (decision.charge) {
      this.pendingCharges.set(decision.charge.id, decision.charge);
    }
    this.deps.enqueue({
      ...batch.merged,
      ttlMs: this.deps.config.chatting.softTtlMs,
      formattedGroupContext: true,
      promptRoute: scored.dominantDriver,
      ...(batchMessageIds.length ? {batchMessageIds} : {}),
      ...(decision.charge ? {softWakeChargeIds: [decision.charge.id]} : {}),
    });
  }
}
