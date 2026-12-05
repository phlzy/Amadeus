import type { ChatMessage, MessagePart, ReplyTarget } from '../core/contracts.js';

export interface PassiveEntry {
  seq: number;
  conversationId: string;
  senderId: string;
  displayName: string;
  isSelf: boolean;
  messageId?: string;
  replySummary?: string;
  text: string;
  hasMedia: boolean;
  timestamp: number;
}

export interface PassiveBufferOptions {
  maxEntriesPerGroup?: number;
  retentionMs?: number;
  now?: () => number;
}

export interface ContextFormatOptions {
  maxEntries?: number;
  maxChars?: number;
  excludeMessageIds?: ReadonlySet<string>;
  excludeSeqs?: ReadonlySet<number>;
}

const DEFAULT_MAX_ENTRIES = 40;
const DEFAULT_RETENTION_MS = 20 * 60_000;
const DEFAULT_ACTIVITY_RETENTION_MS = 20 * 60_000;
const MAX_ACTIVITY_TIMESTAMPS = 2_000;

function sanitizeDisplay(value: string): string {
  return value.replace(/[\r\n]+/gu, ' ').trim();
}

function summarizeMedia(parts: readonly MessagePart[]): string {
  const tags: string[] = [];
  for (const part of parts) {
    if (part.type === 'image') tags.push('[图片]');
    else if (part.type === 'audio') tags.push('[语音]');
    else if (part.type === 'file') tags.push(`[文件: ${part.name}]`);
  }
  return [...new Set(tags)].join(' ');
}

function formatReplySummary(replyTo?: ReplyTarget): string | undefined {
  if (!replyTo) return undefined;
  const target = replyTo.isSelf ? '我' : sanitizeDisplay(replyTo.senderName || '') || '某人';
  const excerpt = replyTo.excerpt ? sanitizeDisplay(replyTo.excerpt).slice(0, 40) : '';
  return excerpt ? `（回复 ${target}: "${excerpt}"）` : `（回复 ${target}）`;
}

/**
 * In-memory per-group L1 passive ring buffer.
 * Cleared naturally on bridge restart and never logs QQ numbers or message contents.
 */
export class PassiveGroupBuffer {
  private readonly groups = new Map<string, PassiveEntry[]>();
  private readonly activityTimestamps = new Map<string, number[]>();
  private readonly maxEntries: number;
  private readonly retentionMs: number;
  private readonly activityRetentionMs: number;
  private readonly now: () => number;
  private nextSeq = 0;

  constructor(options: PassiveBufferOptions = {}) {
    this.maxEntries = options.maxEntriesPerGroup ?? DEFAULT_MAX_ENTRIES;
    this.retentionMs = options.retentionMs ?? DEFAULT_RETENTION_MS;
    this.activityRetentionMs = Math.max(this.retentionMs, DEFAULT_ACTIVITY_RETENTION_MS);
    this.now = options.now ?? (() => Date.now());
  }

  recordMessage(message: ChatMessage): PassiveEntry | undefined {
    if (message.audience !== 'group') return undefined;
    const timestamp = message.timestamp ?? this.now();
    this.recordActivity(message.conversationId, timestamp);
    const mediaText = summarizeMedia(message.parts);
    const body = sanitizeDisplay(message.text);
    const combined = [body, mediaText].filter(Boolean).join(' ').trim();
    if (!combined) return undefined;

    const entry: PassiveEntry = {
      seq: ++this.nextSeq,
      conversationId: message.conversationId,
      senderId: message.senderId ?? 'unknown',
      displayName: sanitizeDisplay(message.senderName || '') || '群友',
      isSelf: false,
      ...(message.messageId ? {messageId: message.messageId} : {}),
      ...(formatReplySummary(message.replyTo) ? {replySummary: formatReplySummary(message.replyTo)} : {}),
      text: combined,
      hasMedia: mediaText.length > 0,
      timestamp,
    };
    this.push(entry);
    return entry;
  }

  recordBotReply(conversationId: string, text: string, timestamp = this.now()): void {
    const clean = sanitizeDisplay(text);
    if (!clean) return;
    this.push({
      seq: ++this.nextSeq,
      conversationId,
      senderId: 'self',
      displayName: '我',
      isSelf: true,
      text: clean,
      hasMedia: false,
      timestamp,
    });
  }

  recent(conversationId: string, windowMs = this.retentionMs): readonly PassiveEntry[] {
    const entries = this.prune(conversationId);
    if (!entries.length) return [];
    const cutoff = this.now() - windowMs;
    return entries.filter(entry => entry.timestamp >= cutoff);
  }

  countSince(conversationId: string, windowMs: number, includeSelf = false): number {
    const cutoff = this.now() - windowMs;
    const nonSelfCount = this.pruneActivity(conversationId).filter(ts => ts >= cutoff).length;
    if (!includeSelf) return nonSelfCount;
    const selfCount = this.recent(conversationId, windowMs).filter(entry => entry.isSelf).length;
    return nonSelfCount + selfCount;
  }

  formatContext(conversationId: string, options: ContextFormatOptions = {}): string {
    const entries = this.prune(conversationId);
    if (!entries.length) return '';
    const maxEntries = options.maxEntries ?? 10;
    const maxChars = options.maxChars ?? 600;
    const excluded = options.excludeMessageIds;
    const excludedSeqs = options.excludeSeqs;

    const picked: string[] = [];
    let used = 0;
    for (let i = entries.length - 1; i >= 0 && picked.length < maxEntries; i--) {
      const entry = entries[i]!;
      if (excludedSeqs?.has(entry.seq)) continue;
      if (entry.messageId && excluded?.has(entry.messageId)) continue;
      const line = `- ${entry.displayName}${entry.replySummary ?? ''}：${entry.text}`;
      if (picked.length > 0 && used + line.length + 1 > maxChars) break;
      picked.unshift(line.length > maxChars ? line.slice(0, maxChars - 1).toWellFormed() + '…' : line);
      used += line.length + 1;
    }
    return picked.join('\n');
  }

  private recordActivity(conversationId: string, timestamp: number): void {
    const list = this.activityTimestamps.get(conversationId) ?? [];
    list.push(timestamp);
    this.activityTimestamps.set(conversationId, list);
    this.pruneActivity(conversationId);
  }

  private pruneActivity(conversationId: string): number[] {
    const list = this.activityTimestamps.get(conversationId);
    if (!list || list.length === 0) return [];
    const cutoff = this.now() - this.activityRetentionMs;
    let dropCount = 0;
    while (dropCount < list.length && list[dropCount]! < cutoff) {
      dropCount++;
    }
    if (dropCount > 0) list.splice(0, dropCount);
    if (list.length > MAX_ACTIVITY_TIMESTAMPS) {
      list.splice(0, list.length - MAX_ACTIVITY_TIMESTAMPS);
    }
    if (list.length === 0) {
      this.activityTimestamps.delete(conversationId);
      return [];
    }
    return list;
  }

  private push(entry: PassiveEntry): void {
    const list = this.groups.get(entry.conversationId) ?? [];
    list.push(entry);
    this.groups.set(entry.conversationId, list);
    this.prune(entry.conversationId);
  }

  private prune(conversationId: string): PassiveEntry[] {
    const list = this.groups.get(conversationId);
    if (!list || list.length === 0) return [];
    const cutoff = this.now() - this.retentionMs;
    let dropCount = 0;
    while (dropCount < list.length && list[dropCount]!.timestamp < cutoff) {
      dropCount++;
    }
    if (dropCount > 0) list.splice(0, dropCount);
    if (list.length > this.maxEntries) {
      list.splice(0, list.length - this.maxEntries);
    }
    if (list.length === 0) {
      this.groups.delete(conversationId);
      return [];
    }
    return list;
  }
}
