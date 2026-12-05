import type { Config } from '../config.js';
import type { ChatMessage, MessagePart, PlatformMessage, ReplyTarget } from '../core/contracts.js';
import { matchesAlias } from '../group/guards.js';

function normalizeParts(input: PlatformMessage): MessagePart[] {
  if (input.parts.length > 0) return input.parts;
  return input.text ? [{type: 'text', text: input.text}] : [];
}

function sanitizeReplyTarget(replyTo: ReplyTarget | undefined, blockedUsers: ReadonlySet<string>): ReplyTarget | undefined {
  if (!replyTo) return undefined;
  if (replyTo.senderId && blockedUsers.has(replyTo.senderId)) {
    return {
      messageId: replyTo.messageId,
      ...(replyTo.isSelf !== undefined ? {isSelf: replyTo.isSelf} : {}),
    };
  }
  return replyTo;
}

function commonMeta(input: PlatformMessage, blockedUsers: ReadonlySet<string>) {
  const replyTo = sanitizeReplyTarget(input.replyTo, blockedUsers);
  return {
    senderId: input.senderId,
    ...(input.senderName ? {senderName: input.senderName} : {}),
    ...(input.messageId ? {messageId: input.messageId} : {}),
    ...(input.timestamp !== undefined ? {timestamp: input.timestamp} : {}),
    ...(input.mentioned ? {mentioned: true} : {}),
    ...(input.mentionedIds?.length ? {mentionedIds: [...input.mentionedIds]} : {}),
    ...(input.mentionAll ? {mentionAll: true} : {}),
    ...(input.atOther ? {atOther: true} : {}),
    ...(input.replyToId ? {replyToId: input.replyToId} : {}),
    ...(replyTo ? {replyTo} : {}),
    ...(input.quoteTargetIsSelf !== undefined ? {quoteTargetIsSelf: input.quoteTargetIsSelf} : {}),
    ...(input.quoteTargetIsOther !== undefined ? {quoteTargetIsOther: input.quoteTargetIsOther} : {}),
  };
}

export type InboundClassification =
  | {kind: 'owner'; message: ChatMessage}
  | {kind: 'group'; message: ChatMessage; direct: boolean; calledName: boolean};

export function classifyPlatformMessage(
  input: PlatformMessage,
  policy: Pick<Config, 'owner' | 'ownerAllowed' | 'blockedUsers' | 'groupAllowed'>,
  aliases: readonly string[] = [],
): InboundClassification | undefined {
  if (input.senderId === input.selfId || policy.blockedUsers.has(input.senderId)) return undefined;
  const parts = normalizeParts(input);
  const meta = commonMeta(input, policy.blockedUsers);
  if (input.conversation.kind === 'private') {
    if (!policy.ownerAllowed || input.senderId !== policy.owner || parts.length === 0) return undefined;
    return {
      kind: 'owner',
      message: {
        conversation: input.conversation,
        conversationId: input.conversationId,
        audience: 'owner',
        ...meta,
        parts,
        text: input.text,
      },
    };
  }
  if (!policy.groupAllowed(input.conversation.peerId)) return undefined;
  const calledName = matchesAlias(input.text, aliases);
  const direct = input.mentioned || input.quoteTargetIsSelf === true || calledName;
  const fallbackText = input.mentioned
    ? '（群友 @ 了你）'
    : input.quoteTargetIsSelf === true
      ? '（群友回复了你）'
      : '';
  const groupParts = parts.length > 0 ? parts : (fallbackText ? [{type: 'text', text: fallbackText} satisfies MessagePart] : []);
  if (groupParts.length === 0) return undefined;
  return {
    kind: 'group',
    direct,
    calledName,
    message: {
      conversation: input.conversation,
      conversationId: input.conversationId,
      audience: 'group',
      ...meta,
      parts: groupParts,
      text: input.text || fallbackText,
    },
  };
}

export function acceptMessage(
  input: PlatformMessage,
  policy: Pick<Config, 'owner' | 'ownerAllowed' | 'blockedUsers' | 'groupAllowed'>,
): ChatMessage | undefined {
  const classified = classifyPlatformMessage(input, policy);
  if (!classified) return undefined;
  if (classified.kind === 'owner') return classified.message;
  return classified.direct ? classified.message : undefined;
}
