import type { PassiveEntry } from './passive-buffer.js';

const JUNK_PATTERNS = [
  /^[\s\p{P}\p{S}]+$/u,
  /^(?:6+|草+|艹+|233+|hhh+|哈哈+|笑死|确实|\?{2,}|？{2,}|！{2,}|。{2,})$/iu,
];

const UNFINISHED_TAIL_RE = /(?:你知道|等一下|等会|待会|我跟你讲|其实吧|但是|所以说|然后|那个|就是|我想说|主要是|毕竟|因为|所以)$/u;
const UNFINISHED_PUNCT_RE = /[，、；：,;:]$/u;
const FINISHED_TAIL_RE = /[。！？!?…～~]+$/u;

const FAREWELL_RE = /(?:晚安|拜拜|再见|886|先这样|先撤|溜了|去忙|睡了|下了|回头聊|明天见|下次聊)/u;
const ACK_TOKEN = '(?:嗯+|哦+|噢+|喔+|好+|行+|可以|收到|了解|明白|懂了|知道了|ok|好的+|哈哈+|笑死|草+|6+)';
const ACK_RE = new RegExp(`^(?:${ACK_TOKEN}[呀啦哦喔~～。！!？?…，,\\s]*)+$`, 'iu');

export function isJunkMessage(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return true;
  if (trimmed.length > 12) return false;
  if (/^(.)\1{2,}$/u.test(trimmed)) return true;
  return JUNK_PATTERNS.some(pattern => pattern.test(trimmed));
}

export function isSpamOrCommand(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith('#') && trimmed.length <= 24 && /^#[^\s#]{1,20}$/u.test(trimmed)) return true;
  if (trimmed.startsWith('/')) return true;
  return false;
}

export function looksUnfinished(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed || FINISHED_TAIL_RE.test(trimmed)) return false;
  return UNFINISHED_TAIL_RE.test(trimmed) || UNFINISHED_PUNCT_RE.test(trimmed);
}

export function matchesAlias(text: string, aliases: readonly string[]): boolean {
  if (!text || aliases.length === 0) return false;
  const lower = text.toLowerCase();
  return aliases.some(alias => {
    const clean = alias.trim().toLowerCase();
    return clean.length > 0 && lower.includes(clean);
  });
}

export type ClosureSignal = 'farewell' | 'ack' | 'other';

export function classifyClosureSignal(text: string): ClosureSignal {
  const trimmed = text.trim();
  if (!trimmed) return 'other';
  if (FAREWELL_RE.test(trimmed)) return 'farewell';
  if (trimmed.length <= 20 && ACK_RE.test(trimmed)) return 'ack';
  return 'other';
}

/**
 * Detect automated multi-bot / sticker-spam bursts ("fish density"):
 * multiple distinct senders sending exclusively ultra-short non-question lines.
 */
export function isFishBurst(entries: readonly PassiveEntry[], threshold = 3): boolean {
  const bySender = new Map<string, string[]>();
  for (const entry of entries) {
    if (entry.isSelf || !entry.senderId) continue;
    const list = bySender.get(entry.senderId) ?? [];
    list.push(entry.text);
    bySender.set(entry.senderId, list);
  }
  const totalSenders = bySender.size;
  if (totalSenders < threshold) return false;
  let fishAccounts = 0;
  for (const lines of bySender.values()) {
    if (lines.length >= 3 && lines.every(line => line.length < 12 && !/[?？]/u.test(line))) {
      fishAccounts++;
    }
  }
  return fishAccounts >= threshold || (totalSenders > 0 && fishAccounts / totalSenders >= 0.6);
}

function parseClockMinutes(clock: string): number | undefined {
  const match = /^(\d{1,2}):(\d{2})$/u.exec(clock.trim());
  if (!match) return undefined;
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  if (!Number.isInteger(hours) || !Number.isInteger(minutes) || hours > 23 || minutes > 59) return undefined;
  return hours * 60 + minutes;
}

export function isQuietHours(nowMs: number, quietHours?: {start: string; end: string}): boolean {
  if (!quietHours) return false;
  const start = parseClockMinutes(quietHours.start);
  const end = parseClockMinutes(quietHours.end);
  if (start === undefined || end === undefined || start === end) return false;
  const date = new Date(nowMs);
  const minuteOfDay = date.getHours() * 60 + date.getMinutes();
  if (start < end) return minuteOfDay >= start && minuteOfDay < end;
  return minuteOfDay >= start || minuteOfDay < end;
}
