import type { ChatMessage, MessagePart } from '../core/contracts.js';
import type { PromptRoute } from './features.js';

export const GROUP_CONTEXT_HEADER = '【最近群聊前情】\n';
export const ROUTE_HINT_HEADER = '【回复语气参考】';

const ROUTE_HINTS: Readonly<Record<Exclude<PromptRoute, 'direct'>, string>> = {
  chorus: '大家正在轻松闲聊或接梗，用 1 句自然口语短句搭个腔即可；不要说教、不要列清单，不合适插话就保持沉默。',
  interest: '聊到了你感兴趣的话题，用群友口吻简短聊一两句即可，像日常随口分享看法。',
  question: '有人在询问你了解的问题，保持群友口吻给出直接有用的短答案，不要写成客服说明书。',
  continuity: '大家正顺着你刚才的话继续往下聊，直接自然接上一句即可，不用重新开场。',
};

export function routeHintFor(route: PromptRoute): string | undefined {
  if (route === 'direct') return undefined;
  return `${ROUTE_HINT_HEADER}${ROUTE_HINTS[route]}`;
}

export function applyGroupRoutingContext(
  message: ChatMessage,
  options: {recentContext?: string; route?: PromptRoute} = {},
): ChatMessage {
  if (message.audience !== 'group') return message;
  const sections: string[] = [];
  if (options.recentContext?.trim()) {
    sections.push(`${GROUP_CONTEXT_HEADER}${options.recentContext.trim()}`);
  }
  const routeHint = options.route ? routeHintFor(options.route) : undefined;
  if (routeHint) {
    sections.push(routeHint);
  }
  if (sections.length === 0) return message;

  const prefix = sections.join('\n\n') + '\n\n';
  const parts: MessagePart[] = [...message.parts];
  const firstTextIndex = parts.findIndex((part): part is Extract<MessagePart, {type: 'text'}> => part.type === 'text');
  if (firstTextIndex >= 0) {
    const first = parts[firstTextIndex] as Extract<MessagePart, {type: 'text'}>;
    parts[firstTextIndex] = {type: 'text', text: prefix + first.text};
  } else {
    parts.unshift({type: 'text', text: prefix.trimEnd()});
  }
  return {
    ...message,
    parts,
    text: prefix + message.text,
  };
}
