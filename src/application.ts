import { once } from 'node:events';
import { mkdir } from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import { collectSensitivePaths, loadConfig, presetFor, resolveAppPaths, type AppPaths, type Config } from './config.js';
import { discoverDshBaseUrl, isLoopbackBaseUrl, probeDshBaseUrl } from './agent/discovery.js';
import { createActiveTurnStore } from './agent/active-turn.js';
import { DshClient } from './agent/client.js';
import { DshAgent, type DshStatus } from './agent/dsh-agent.js';
import { DshEventStream } from './agent/event-stream.js';
import { DshRpcClient } from './agent/rpc-client.js';
import { SessionBinding } from './agent/session-binding.js';
import { createSessionRegistry } from './agent/session-registry.js';
import { createAudiencePolicies, sendOwnerResult, type AudiencePolicy } from './core/audience-policy.js';
import type { BridgeStatus } from './core/bridge-ipc.js';
import { conversationKey, makeConversationRef } from './core/conversation.js';
import { OneBotPlatform } from './platform/onebot.js';
import { OwnerInteractions } from './input/owner-interactions.js';
import { GlobalScheduler } from './scheduler/global.js';
import { OutputDispatcher } from './output/dispatcher.js';
import { GroupReplyService } from './output/replies.js';
import { createHttpEmbeddingClient, type EmbeddingClient } from './media/embedding.js';
import { enrichMessage, type MediaProviders } from './media/pipeline.js';
import { GroupAttentionCoordinator } from './group/coordinator.js';
import type {
  AgentContentPart,
  AgentPort,
  AgentResult,
  ChatMessage,
  PlatformPort,
  PlatformStatus,
} from './core/contracts.js';
import { failureReason, OperationError } from './failure.js';
import { logEvent, logFailure } from './log.js';
import type { PersonaProfile } from './persona/profile.js';
import { createPersonaReader } from './persona/settings.js';
import { hasCode, isRecord } from './record.js';

const ENRICH_TIMEOUT_MS = 30_000;

function deliveryNotice(error: unknown, stage: 'enrich' | 'agent'): string {
  if (hasCode(error, 'MODEL_DOES_NOT_SUPPORT_IMAGES')) {
    return '当前模型不支持图片，请在配置中关闭图片直传或启用本地识图。';
  }
  if (hasCode(error, 'IMAGE_TYPE_MISMATCH') || hasCode(error, 'INVALID_IMAGE_BASE64')) {
    return '图片格式校验未通过，请换一张图片或启用本地识图后重试。';
  }
  if (isRecord(error) && error.status === 413) {
    return '图片体积超过 DSH 请求限制，请调小 maxImageBytes 或压缩后重试。';
  }
  if (stage === 'enrich' && failureReason(error) === 'timeout') {
    return '媒体预处理超时，请检查图片或网络后重试。';
  }
  return '本次消息投递失败，请检查桥接与 DSH。';
}

async function runChat(
  message: ChatMessage,
  agent: AgentPort,
  output: OutputDispatcher,
  policy: AudiencePolicy,
  enrich: (message: ChatMessage, signal: AbortSignal) => Promise<AgentContentPart[]>,
  signal: AbortSignal,
): Promise<void> {
  const ticket = policy.issueTicket(message.conversationId);
  let result: AgentResult;
  let stage: 'enrich' | 'agent' = 'enrich';
  let ticketUnused = false;
  try {
    const enrichSignal = AbortSignal.any([signal, AbortSignal.timeout(ENRICH_TIMEOUT_MS)]);
    const content = await enrich(message, enrichSignal);
    stage = 'agent';
    result = await agent.run({
      conversationId: message.conversationId,
      audience: message.audience,
      content,
    }, ticket);
  } catch (error) {
    if (signal.aborted) return;
    logFailure('error', 'agent_delivery_failed', stage === 'enrich' ? 'enrich_media' : 'run_turn', error);
    await output.sendText(message.conversationId, deliveryNotice(error, stage));
    return;
  } finally {
    ticketUnused = policy.revokeTicket(ticket);
  }
  if (message.audience === 'group' && result.reason === 'completed' && ticketUnused) {
    logEvent('info', 'group_turn_silent', 'run_turn');
  }
  await policy.deliverResult(output, message.conversationId, result);
}

export type { BridgeStatus } from './core/bridge-ipc.js';

export interface ManagedAgent extends AgentPort {
  start(
    report: (status: DshStatus) => void,
    deliverRecovered: (destination: string, result: AgentResult) => Promise<void>,
    signal: AbortSignal,
  ): Promise<void>;
}

export interface ApplicationOverrides {
  paths?: AppPaths;
  config?: Config;
  readPersona?: () => Promise<PersonaProfile>;
  platform?: PlatformPort;
  mediaProviders?: MediaProviders;
  embeddingClient?: EmbeddingClient;
  now?: () => number;
  dshAddress?: string;
  dshToken?: string;
  replyListenPort?: number;
  onReplyListening?: (port: number) => void;
  createAgent?: (context: {
    config: Config;
    paths: AppPaths;
    controls: OwnerInteractions;
    readPersona: () => Promise<PersonaProfile>;
    secrets: readonly string[];
    address: string;
    token: string;
  }) => Promise<ManagedAgent>;
}

export async function startApplication(
  launchUrl?: string,
  reportStatus = (_status: BridgeStatus) => {},
  shutdown?: AbortSignal,
  overrides: ApplicationOverrides = {},
): Promise<void> {
  shutdown?.throwIfAborted();
  const paths = overrides.paths ?? resolveAppPaths();
  const readPersona = overrides.readPersona ?? await createPersonaReader(paths);
  const config = overrides.config ?? await loadConfig(paths);
  const explicitAddress = launchUrl ?? overrides.dshAddress ?? process.env.DSH_WEB_URL;
  let address = explicitAddress || config.dsh.baseUrl;
  const addressToken = address ? URL.parse(address)?.searchParams.get('token') : undefined;
  const token = launchUrl === undefined
    ? overrides.dshToken ?? (process.env.DSH_LAUNCH_TOKEN || addressToken || config.dsh.authToken)
    : addressToken;
  if (!overrides.createAgent) {
    if (!explicitAddress && (!address || (isLoopbackBaseUrl(address) && !await probeDshBaseUrl(new URL(address).origin)))) {
      address = await discoverDshBaseUrl() || address;
    }
    if (!isLoopbackBaseUrl(address)) throw new OperationError('configure_dsh_address', 'invalid_config');
    if (!token) throw new OperationError('read_dsh_launch_token', 'not_found');
  }
  const sensitivePaths = collectSensitivePaths(paths, config.cwd);
  const platform = overrides.platform ?? new OneBotPlatform(config.snow);
  const output = new OutputDispatcher(platform, destination => Boolean(presetFor(destination, config)));
  let coordinator: GroupAttentionCoordinator | undefined;
  const replies = new GroupReplyService(
    config,
    (destination, text) => output.sendText(destination, text),
    token ?? '',
    sensitivePaths,
    (conversationId, text) => coordinator?.onBotReplySent(conversationId, text),
  );
  const policies = createAudiencePolicies(replies);
  const ownerDestination = config.owner ? conversationKey(makeConversationRef('private', config.owner)) : '';
  const controls = new OwnerInteractions(text => output.sendText(ownerDestination, text));
  const lifetime = new AbortController();
  const signal = shutdown ? AbortSignal.any([shutdown, lifetime.signal]) : lifetime.signal;
  let scheduler: GlobalScheduler | undefined;
  try {
    signal.throwIfAborted();
    replies.server.listen({port: overrides.replyListenPort ?? config.port, host: '127.0.0.1', signal});
    await once(replies.server, 'listening', {signal}).catch((cause: unknown) => {
      throw new OperationError('listen_group_reply', failureReason(cause), {cause});
    });
    const bound = replies.server.address();
    if (bound && typeof bound === 'object') overrides.onReplyListening?.((bound as AddressInfo).port);

    await mkdir(config.cwd, {recursive: true}).catch((cause: unknown) => {
      throw new OperationError('create_session_directory', failureReason(cause), {cause});
    });
    const secrets = [
      token ?? '', config.dsh.authToken ?? '', config.snow.accessToken, config.snow.wsToken,
      config.snowStartup.webUiPassword, config.embedding.apiKey,
    ];
    const agent = overrides.createAgent
      ? await overrides.createAgent({config, paths, controls, readPersona, secrets, address: address ?? '', token: token ?? ''})
      : await (async () => {
        const origin = new URL(address!).origin;
        const rpc = new DshRpcClient(origin, token!);
        const client = new DshClient(rpc);
        const events = new DshEventStream(origin, rpc);
        const binding = new SessionBinding(client, events, config, await createSessionRegistry(config, paths.stateDir),
          secrets, readPersona, paths.stateDir, sensitivePaths, overrides.now);
        return new DshAgent(client, events, binding, controls, createActiveTurnStore(paths.stateDir));
      })();
    const enrich = (message: ChatMessage, turnSignal: AbortSignal) => enrichMessage(message, {
      media: config.media,
      fetchMedia: platform.fetchMedia?.bind(platform),
      providers: overrides.mediaProviders,
    }, turnSignal);
    const embeddingClient = overrides.embeddingClient ??
      (config.embedding.enabled ? createHttpEmbeddingClient(config.embedding) : undefined);
    const queue = scheduler = new GlobalScheduler(
      config.queueLimit,
      message => runChat(coordinator!.prepareForRun(message), agent, output, policies[message.audience], enrich, signal),
      {
        groupTtlMs: config.chatting.groupTtlMs,
        now: overrides.now,
        onGroupExpired: message => coordinator?.onGroupExpired(message),
      },
    );
    coordinator = new GroupAttentionCoordinator({
      config,
      stateDir: paths.stateDir,
      enqueue: message => queue.enqueue(message),
      hasPendingOwner: () => queue.hasPendingOwner(),
      onOwnerControlMessage: text => controls.consume(text),
      embeddingClient,
      now: overrides.now,
    });
    let dsh: DshStatus = {connected: false, recovery: 'idle'};
    let oneBot: PlatformStatus = {state: 'connecting'};
    const publish = () => {
      const ready = !signal.aborted && dsh.connected && dsh.recovery === 'idle' && oneBot.state === 'connected';
      reportStatus({ready, dsh, oneBot});
    };
    await agent.start(status => {
      dsh = status;
      queue.setAvailable(!signal.aborted && dsh.connected && dsh.recovery === 'idle');
      publish();
    }, (destination, result) => sendOwnerResult(output, destination, result), signal);
    await platform.run({
      receive(input) {
        coordinator!.handlePlatformMessage(input);
      },
      report(status) {
        oneBot = status;
        publish();
      },
      signal,
    });
  } catch (error) {
    if (!shutdown?.aborted) throw error;
  } finally {
    lifetime.abort();
    await coordinator?.dispose();
    scheduler?.setAvailable(false);
    controls.clear();
    replies.close();
  }
}
