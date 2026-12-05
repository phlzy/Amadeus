import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { randomBytes } from 'node:crypto';
import type { AddressInfo } from 'node:net';
import type { Config } from '../config.js';
import { parseConversationKey } from '../core/conversation.js';
import { isRecord } from '../record.js';
import { detectSensitiveCategory, sensitiveRejectionMessage } from '../sensitive.js';
import { logEvent, logFailure } from '../log.js';

const SILENT_REPLY = /^\[(?:沉默|silent)\]$/iu;

export function isSilentReply(text: string): boolean {
  return SILENT_REPLY.test(text.trim());
}

export class GroupReplyService {
  readonly server;
  private readonly tickets = new Map<string, {conversationId: string; expiresAt: number}>();
  private readonly secrets: string[];

  constructor(
    private readonly config: Config,
    private readonly sendText: (conversationId: string, text: string) => Promise<void>,
    dshToken: string,
    private readonly sensitivePaths: readonly string[] = [],
    private readonly onSent?: (conversationId: string, text: string) => void,
  ) {
    const urlToken = URL.parse(config.snow.wsUrl)?.searchParams.get('access_token');
    this.secrets = [
      config.snow.accessToken, config.snow.wsToken, urlToken ?? '', config.dsh.authToken ?? '',
      config.snowStartup.webUiPassword, config.embedding.apiKey, dshToken,
    ];
    this.server = createServer({requestTimeout: 15000}, (request, response) => {
      void this.handle(request, response);
    });
  }

  issue(conversationId: string): string {
    this.removeExpired();
    const ticket = 'ama_' + randomBytes(24).toString('hex');
    this.tickets.set(ticket, {conversationId, expiresAt: Date.now() + 600_000});
    return ticket;
  }

  revoke(ticket: string): boolean {
    return this.tickets.delete(ticket);
  }

  close(): void {
    this.tickets.clear();
    this.server.close();
    this.server.closeAllConnections();
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    const reply = (status: number, message: string) => {
      response.writeHead(status, {'content-type': 'application/json'}).end(JSON.stringify({message}));
    };
    if (request.method !== 'POST' || request.url !== '/reply') return reply(404, '未知接口');
    const address = this.server.address();
    const expectedPort = address && typeof address === 'object' ? (address as AddressInfo).port : this.config.port;
    if (request.headers.origin || request.headers.host !== '127.0.0.1:' + expectedPort ||
        request.headers['content-type'] !== 'application/json') return reply(403, '来源错误');
    const ticket = request.headers['x-amadeus-ticket'];
    if (typeof ticket !== 'string') return reply(403, '授权已失效');
    const entry = this.tickets.get(ticket);
    const ref = entry ? parseConversationKey(entry.conversationId) : undefined;
    if (!entry || entry.expiresAt < Date.now() || ref?.kind !== 'group' || !this.config.groupAllowed(ref.peerId)) {
      return reply(403, '授权已失效');
    }
    try {
      const chunks: Buffer[] = [];
      let length = 0;
      for await (const chunk of request) {
        const part = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        length += part.length;
        if (length > 8192) return reply(413, '请求过大');
        chunks.push(part);
      }
      let body: unknown;
      try {
        body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      } catch (error) {
        if (error instanceof SyntaxError) return reply(400, '无效 JSON');
        throw error;
      }
      const text = isRecord(body) ? body.text : undefined;
      if (!isRecord(body) || Object.keys(body).length !== 1 || typeof text !== 'string' || !text.trim() || text.length > 500) {
        return reply(400, '仅接受一条 1 到 500 字的文本');
      }
      if (isSilentReply(text)) {
        if (!this.tickets.delete(ticket) || entry.expiresAt < Date.now()) return reply(403, '授权已失效');
        logEvent('info', 'group_reply_silenced', 'send_group_reply');
        return reply(200, '已保持沉默');
      }
      const sensitive = detectSensitiveCategory(text, {
        knownSecrets: this.secrets,
        sensitivePaths: this.sensitivePaths,
      });
      if (sensitive) {
        return reply(403, sensitiveRejectionMessage(sensitive));
      }
      if (!this.tickets.delete(ticket) || entry.expiresAt < Date.now()) return reply(403, '授权已失效');
      await this.sendText(entry.conversationId, text);
      this.onSent?.(entry.conversationId, text);
      reply(200, '已发送');
    } catch (error) {
      logFailure('warn', 'group_reply_failed', 'send_group_reply', error);
      reply(502, '未取得平台发送回执');
    }
  }

  private removeExpired(): void {
    const now = Date.now();
    for (const [ticket, entry] of this.tickets) {
      if (entry.expiresAt < now) this.tickets.delete(ticket);
    }
  }
}
