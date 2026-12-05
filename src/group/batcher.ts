import type { ChatMessage } from '../core/contracts.js';
import { coalesceGroupMessages } from '../scheduler/global.js';
import { looksUnfinished } from './guards.js';

export interface BatchCandidate {
  message: ChatMessage;
  direct: boolean;
  calledName: boolean;
  softEligible: boolean;
  arrivedAt?: number;
}

export interface FlushedBatch {
  conversationId: string;
  messages: ChatMessage[];
  merged: ChatMessage;
  hasDirect: boolean;
  calledName: boolean;
  hasSoftEligible: boolean;
  openedAt: number;
  closedAt: number;
}

export interface GroupBatcherOptions {
  directWindowMs?: number;
  softWindowMs?: number;
  maxItems?: number;
  now?: () => number;
}

interface Bucket {
  items: BatchCandidate[];
  openedAt: number;
  deadlineAt: number;
  hasDirect: boolean;
}

const DEFAULT_DIRECT_WINDOW_MS = 2_000;
const DEFAULT_SOFT_WINDOW_MS = 5_000;
const DEFAULT_MAX_ITEMS = 8;

/**
 * Pure per-conversation debounce batcher.
 * Direct triggers (@/replyToSelf/alias) shorten the wait window to `directWindowMs`;
 * merging takes the logical OR of wakeup flags across all batched bursts.
 */
export class GroupBatcher {
  private readonly buckets = new Map<string, Bucket>();
  private readonly directWindowMs: number;
  private readonly softWindowMs: number;
  private readonly maxItems: number;
  private readonly now: () => number;

  constructor(options: GroupBatcherOptions = {}) {
    this.directWindowMs = Math.max(0, options.directWindowMs ?? DEFAULT_DIRECT_WINDOW_MS);
    this.softWindowMs = Math.max(0, options.softWindowMs ?? DEFAULT_SOFT_WINDOW_MS);
    this.maxItems = Math.max(1, options.maxItems ?? DEFAULT_MAX_ITEMS);
    this.now = options.now ?? (() => Date.now());
  }

  push(candidate: BatchCandidate): FlushedBatch | undefined {
    const arrivedAt = candidate.arrivedAt ?? this.now();
    const {conversationId} = candidate.message;
    let bucket = this.buckets.get(conversationId);
    if (!bucket) {
      bucket = {
        items: [],
        openedAt: arrivedAt,
        deadlineAt: arrivedAt + (candidate.direct ? this.directWindowMs : this.softWindowMs),
        hasDirect: candidate.direct,
      };
      this.buckets.set(conversationId, bucket);
    }

    bucket.items.push({...candidate, arrivedAt});
    if (candidate.direct) {
      bucket.hasDirect = true;
      const directCap = bucket.openedAt + Math.max(this.directWindowMs * 2, this.directWindowMs);
      bucket.deadlineAt = Math.min(directCap, arrivedAt + this.directWindowMs);
    } else if (!bucket.hasDirect) {
      const unfinishedBonus = looksUnfinished(candidate.message.text) ? Math.min(3_000, this.softWindowMs) : 0;
      const softCap = bucket.openedAt + Math.max(this.softWindowMs * 2, this.softWindowMs + 3_000);
      bucket.deadlineAt = Math.min(softCap, arrivedAt + this.softWindowMs + unfinishedBonus);
    }

    if (bucket.items.length >= this.maxItems || (bucket.hasDirect && this.directWindowMs === 0) ||
        (!bucket.hasDirect && this.softWindowMs === 0)) {
      return this.flushBucket(conversationId, arrivedAt);
    }
    return undefined;
  }

  nextDeadline(): number | undefined {
    let earliest: number | undefined;
    for (const bucket of this.buckets.values()) {
      if (bucket.items.length === 0) continue;
      if (earliest === undefined || bucket.deadlineAt < earliest) earliest = bucket.deadlineAt;
    }
    return earliest;
  }

  flushDue(at = this.now()): FlushedBatch[] {
    const readyIds: string[] = [];
    for (const [conversationId, bucket] of this.buckets) {
      if (bucket.items.length > 0 && bucket.deadlineAt <= at) {
        readyIds.push(conversationId);
      }
    }
    return readyIds.flatMap(id => {
      const flushed = this.flushBucket(id, at);
      return flushed ? [flushed] : [];
    });
  }

  flushAll(at = this.now()): FlushedBatch[] {
    const ids = [...this.buckets.keys()];
    return ids.flatMap(id => {
      const flushed = this.flushBucket(id, at);
      return flushed ? [flushed] : [];
    });
  }

  pendingCount(): number {
    let total = 0;
    for (const bucket of this.buckets.values()) total += bucket.items.length;
    return total;
  }

  private flushBucket(conversationId: string, closedAt: number): FlushedBatch | undefined {
    const bucket = this.buckets.get(conversationId);
    if (!bucket || bucket.items.length === 0) return undefined;
    this.buckets.delete(conversationId);

    const messages = bucket.items.map(item => item.message);
    const hasDirect = bucket.items.some(item => item.direct);
    const calledName = bucket.items.some(item => item.calledName);
    const hasSoftEligible = bucket.items.some(item => item.softEligible);

    const mergedRaw = coalesceGroupMessages(messages);
    const merged: ChatMessage = {
      ...mergedRaw,
      ...(messages.some(m => m.mentioned) ? {mentioned: true} : {}),
      ...(messages.some(m => m.quoteTargetIsSelf) ? {quoteTargetIsSelf: true} : {}),
      // Only treat the merged burst as directed at others if nobody triggered a direct wake.
      ...(hasDirect ? {atOther: false, quoteTargetIsOther: false} : {}),
    };

    return {
      conversationId,
      messages,
      merged,
      hasDirect,
      calledName,
      hasSoftEligible,
      openedAt: bucket.openedAt,
      closedAt,
    };
  }
}
