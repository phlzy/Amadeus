import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { z } from 'zod';
import { writeAtomicFile } from './atomic-file.js';
import { isRecord, validId } from './record.js';
import { failureReason, OperationError } from './failure.js';
import { parseConversationKey, type ConversationRef } from './core/conversation.js';

export interface AppPaths {
  dshHome: string;
  installedDataDir: string;
  dataDir: string;
  stateDir: string;
  configFile: string;
  personaConfigFile: string;
}

export const packageRoot = fileURLToPath(new URL('../../', import.meta.url));
export const groupPreset = 'amadeus-qq-text';

export function resolveAppPaths(envDshHome = process.env.DSH_HOME, pkgRoot = packageRoot): AppPaths {
  const dshHome = path.resolve(envDshHome || path.join(os.homedir(), '.dsh'));
  const installedDataDir = path.join(dshHome, 'amadeus');
  const dataDir = !existsSync(path.join(installedDataDir, 'config.json')) &&
    existsSync(path.join(pkgRoot, 'config.json')) ? pkgRoot : installedDataDir;
  return {
    dshHome,
    installedDataDir,
    dataDir,
    stateDir: path.join(dataDir, 'state'),
    personaConfigFile: path.join(dataDir, 'persona.json'),
    configFile: path.join(dataDir, 'config.json'),
  };
}

export function collectSensitivePaths(paths: Pick<AppPaths, 'dshHome' | 'dataDir'>, cwd?: string): string[] {
  return [...new Set([os.homedir(), paths.dshHome, paths.dataDir, packageRoot, ...(cwd ? [cwd] : [])])];
}

export async function readObject(file: string): Promise<Record<string, unknown>> {
  const data: unknown = JSON.parse((await readFile(file, 'utf8')).replace(/^\uFEFF/, ''));
  if (!isRecord(data)) throw new Error('配置或会话文件格式无效');
  return data;
}

function ids(list: unknown): Set<string> {
  if (list === undefined) return new Set();
  if (!Array.isArray(list) || list.some(id => !validId(id))) throw new OperationError('validate_access_lists', 'invalid_config');
  return new Set(list.map(String));
}

export { validId } from './record.js';

const id = z.union([z.string(), z.number()]);
const list = z.array(id).optional();
const mediaSchema = z.object({
  imageMode: z.enum(['multimodal', 'fallback', 'off']).default('multimodal'),
  maxImageBytes: z.number().int().positive().max(20 * 1024 * 1024).default(5 * 1024 * 1024),
  linkAllowlist: z.array(z.string().trim().min(1)).optional(),
}).optional();
const embeddingSchema = z.object({
  enabled: z.boolean().default(false),
  baseUrl: z.string().trim().min(1).default('http://127.0.0.1:11434/v1'),
  apiKey: z.string().default(''),
  model: z.string().trim().min(1).default('bge-small-zh-v1.5'),
  timeoutMs: z.number().int().positive().max(30_000).default(3_000),
}).optional();
const chattingModeSchema = z.enum(['mentionOnly', 'restrained', 'natural', 'lively']);
export type ChattingMode = z.infer<typeof chattingModeSchema>;
const quietHoursSchema = z.object({
  start: z.string().regex(/^([01]?\d|2[0-3]):[0-5]\d$/).default('23:30'),
  end: z.string().regex(/^([01]?\d|2[0-3]):[0-5]\d$/).default('08:30'),
});
const chattingSchema = z.object({
  passiveListen: z.boolean().default(true),
  mode: chattingModeSchema.default('mentionOnly'),
  aliases: z.array(z.string().trim().min(1)).max(32).default([]),
  interestPrototypes: z.array(z.string().trim().min(1)).max(64).default([]),
  questionPrototypes: z.array(z.string().trim().min(1)).max(64).optional(),
  quietHours: quietHoursSchema.optional(),
  groupModes: z.record(z.string().refine(validId), chattingModeSchema).default({}),
  directWindowMs: z.number().int().min(0).max(30_000).default(2_000),
  softWindowMs: z.number().int().min(0).max(60_000).default(5_000),
  groupTtlMs: z.number().int().min(5_000).max(600_000).default(180_000),
  softTtlMs: z.number().int().min(5_000).max(300_000).default(55_000),
  largeGroupMessageThreshold: z.number().int().positive().default(60),
  weights: z.record(z.string(), z.number().finite()).optional(),
  bias: z.number().finite().optional(),
  thresholdBias: z.number().finite().optional(),
}).optional();
const configSchema = z.object({
  ownerQQ: id.nullish(), agentPort: z.number().optional(),
  queueLimit: z.number().int().positive().default(20),
  ownerPrivateSandbox: z.string().optional(), ownerPrivatePreset: z.string().optional(),
  allowAllWhenEmpty: z.boolean().optional(), sessionCwd: z.string().optional(),
  allow: z.object({groups: list}).optional(),
  deny: z.object({groups: list, private: list, users: list}).optional(),
  dsh: z.object({baseUrl: z.string().optional(), authToken: z.string().optional()}).optional(),
  snowluma: z.object({wsUrl: z.string().optional(), httpUrl: z.string().optional(),
    accessToken: z.string().optional(), wsToken: z.string().optional(), botQQ: id.nullish(),
    installDir: z.string().optional(), webUiUrl: z.string().optional(), webUiPassword: z.string().optional(),
  }).optional(),
  media: mediaSchema,
  embedding: embeddingSchema,
  chatting: chattingSchema,
});

export type Config = Awaited<ReturnType<typeof loadConfig>>;
export async function loadConfig(paths = resolveAppPaths()) {
  const data = await readObject(paths.configFile).catch((cause: unknown) => {
    throw new OperationError('load_config', failureReason(cause, 'invalid_config'), {cause});
  });
  const parsed = configSchema.safeParse(data);
  if (!parsed.success) throw new OperationError('validate_config', 'invalid_config', {cause: parsed.error});
  const cfg = parsed.data;
  const port = cfg.agentPort ?? 3100;
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new OperationError('validate_bridge_port', 'invalid_config');
  if (cfg.ownerQQ != null && cfg.ownerQQ !== '' && !validId(cfg.ownerQQ)) throw new OperationError('validate_owner', 'invalid_config');
  const groups = ids(cfg.allow?.groups);
  const blockedGroups = ids(cfg.deny?.groups);
  const blockedUsers = ids(cfg.deny?.users);
  const blockedPrivate = ids(cfg.deny?.private);
  const owner = String(cfg.ownerQQ ?? '');
  const bot = String(cfg.snowluma?.botQQ ?? '');
  if (bot && (!validId(bot) || bot === owner)) throw new OperationError('validate_snowluma_account', 'invalid_config');
  const sandbox = cfg.ownerPrivateSandbox || 'danger-full-access';
  if (!['read-only','workspace-write','danger-full-access'].includes(sandbox)) {
    throw new OperationError('validate_owner_permissions', 'invalid_config');
  }
  const embeddingUrl = cfg.embedding?.baseUrl ?? 'http://127.0.0.1:11434/v1';
  if (cfg.embedding?.enabled) {
    const parsedUrl = URL.parse(embeddingUrl);
    if (!parsedUrl || !['http:', 'https:'].includes(parsedUrl.protocol)) {
      throw new OperationError('validate_embedding_url', 'invalid_config');
    }
  }
  return {
    owner, blockedUsers, port, sandbox, queueLimit: cfg.queueLimit,
    ownerPreset: cfg.ownerPrivatePreset || 'standard',
    ownerAllowed: validId(owner) && !blockedUsers.has(owner) && !blockedPrivate.has(owner),
    groupAllowed: (id: string) => validId(id) && !blockedGroups.has(id) &&
      (groups.has(id) || (groups.size === 0 && cfg.allowAllWhenEmpty === true)),
    cwd: path.resolve(paths.dataDir, cfg.sessionCwd || 'state/agents'),
    dsh: cfg.dsh ?? {},
    snow: {
      bot,
      wsUrl: cfg.snowluma?.wsUrl || 'ws://127.0.0.1:3001',
      httpUrl: cfg.snowluma?.httpUrl || 'http://127.0.0.1:3000',
      accessToken: cfg.snowluma?.accessToken || '',
      wsToken: cfg.snowluma?.wsToken ?? cfg.snowluma?.accessToken ?? '',
    },
    snowStartup: {
      installDir: cfg.snowluma?.installDir ?? '',
      webUiUrl: cfg.snowluma?.webUiUrl || 'http://127.0.0.1:5099',
      webUiPassword: cfg.snowluma?.webUiPassword ?? '',
    },
    media: {
      imageMode: cfg.media?.imageMode ?? 'multimodal',
      maxImageBytes: cfg.media?.maxImageBytes ?? 5 * 1024 * 1024,
      linkAllowlist: cfg.media?.linkAllowlist ?? [],
    },
    embedding: {
      enabled: cfg.embedding?.enabled ?? false,
      baseUrl: embeddingUrl,
      apiKey: cfg.embedding?.apiKey ?? '',
      model: cfg.embedding?.model ?? 'bge-small-zh-v1.5',
      timeoutMs: cfg.embedding?.timeoutMs ?? 3_000,
    },
    chatting: {
      passiveListen: cfg.chatting?.passiveListen ?? true,
      mode: cfg.chatting?.mode ?? 'mentionOnly',
      aliases: cfg.chatting?.aliases ?? [],
      interestPrototypes: cfg.chatting?.interestPrototypes ?? [],
      questionPrototypes: cfg.chatting?.questionPrototypes,
      quietHours: cfg.chatting?.quietHours,
      groupModes: cfg.chatting?.groupModes ?? {},
      directWindowMs: cfg.chatting?.directWindowMs ?? 2_000,
      softWindowMs: cfg.chatting?.softWindowMs ?? 5_000,
      groupTtlMs: cfg.chatting?.groupTtlMs ?? 180_000,
      softTtlMs: cfg.chatting?.softTtlMs ?? 55_000,
      largeGroupMessageThreshold: cfg.chatting?.largeGroupMessageThreshold ?? 60,
      weights: cfg.chatting?.weights,
      bias: cfg.chatting?.bias,
      thresholdBias: cfg.chatting?.thresholdBias,
    },
  };
}

export async function removeLegacyWebUiPassword(paths = resolveAppPaths()): Promise<void> {
  const config = await readObject(paths.configFile);
  if (!isRecord(config.snowluma) || !Object.hasOwn(config.snowluma, 'webUiPassword')) return;
  delete config.snowluma.webUiPassword;
  await writeAtomicFile(paths.configFile, JSON.stringify(config, null, 2) + '\n');
}

export function presetFor(target: string | ConversationRef, cfg: Config): string | null {
  const ref = typeof target === 'string' ? parseConversationKey(target) : target;
  if (!ref) return null;
  if (ref.kind === 'private' && cfg.ownerAllowed && ref.peerId === cfg.owner) return cfg.ownerPreset;
  if (ref.kind === 'group' && cfg.groupAllowed(ref.peerId)) return groupPreset;
  return null;
}
