import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import { loadConfig, resolveAppPaths, type Config } from '../src/config.js';
import type { ChatMessage, PlatformMessage } from '../src/core/contracts.js';
import { makeConversationRef } from '../src/core/conversation.js';
import { GroupBatcher } from '../src/group/batcher.js';
import { calibrateWakeWeights, parseCalibrationJsonl } from '../src/group/calibration.js';
import { GroupAttentionCoordinator } from '../src/group/coordinator.js';
import {
  computePaceFit,
  extractWakeFeatures,
  scoreWakeFeatures,
  type WakeFeatures,
} from '../src/group/features.js';
import {
  classifyClosureSignal,
  isFishBurst,
  isJunkMessage,
  isQuietHours,
  isSpamOrCommand,
  looksUnfinished,
  matchesAlias,
} from '../src/group/guards.js';
import { GroupOcoController, resolveEffectiveMode } from '../src/group/oco.js';
import { PassiveGroupBuffer } from '../src/group/passive-buffer.js';
import { applyGroupRoutingContext } from '../src/group/prompt-routing.js';
import {
  cosineSimilarity,
  createHttpEmbeddingClient,
  PrototypeVectorCache,
  type EmbeddingClient,
} from '../src/media/embedding.js';
import { summarizeHandoff } from '../src/persona/handoff.js';
import { GlobalScheduler } from '../src/scheduler/global.js';
import { waitUntil } from './wait.js';

const tempDirs: string[] = [];

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'amadeus-phase1-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length) {
    const dir = tempDirs.pop()!;
    await rm(dir, {recursive: true, force: true});
  }
});

describe('HTTP Embedding client & prototype cache', () => {
  it('calls /embeddings, sorts indexed results, normalizes vectors, and caches prototypes', async () => {
    let calls = 0;
    const client = createHttpEmbeddingClient(
      {
        baseUrl: 'http://127.0.0.1:11434/v1/',
        apiKey: 'emb-secret',
        model: 'bge-small-zh-v1.5',
        timeoutMs: 2000,
      },
      async (input, init) => {
        calls++;
        assert.equal(String(input), 'http://127.0.0.1:11434/v1/embeddings');
        assert.equal((init?.headers as Record<string, string>)?.authorization, 'Bearer emb-secret');
        return new Response(JSON.stringify({
          data: [
            {index: 1, embedding: [0, 3]},
            {index: 0, embedding: [4, 0]},
          ],
        }), {status: 200});
      },
    );

    const cache = new PrototypeVectorCache(client);
    const signal = AbortSignal.timeout(3000);
    const first = await cache.get(['原型A', '原型B'], signal);
    const second = await cache.get(['原型A', '原型B'], signal);

    assert.equal(calls, 1);
    assert.deepEqual(first, [[1, 0], [0, 1]]);
    assert.deepEqual(second, first);
    assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
  });
});

describe('Passive buffer, zero-cost guards, and batcher', () => {
  it('detects junk, spam commands, unfinished fragments, quiet hours, aliases, and fish bursts', () => {
    assert.equal(isJunkMessage('666'), true);
    assert.equal(isJunkMessage('哈哈哈'), true);
    assert.equal(isJunkMessage('今晚吃什么拉面好'), false);

    assert.equal(isSpamOrCommand('#签到'), true);
    assert.equal(isSpamOrCommand('/help'), true);
    assert.equal(isSpamOrCommand('普通聊天'), false);

    assert.equal(looksUnfinished('等一下'), true);
    assert.equal(looksUnfinished('其实吧，'), true);
    assert.equal(looksUnfinished('我先走了。'), false);

    assert.equal(matchesAlias('助手你看看这个', ['红莉栖', '助手']), true);
    assert.equal(classifyClosureSignal('先睡了晚安'), 'farewell');
    assert.equal(classifyClosureSignal('嗯嗯好的'), 'ack');

    const night = new Date(2026, 11, 5, 2, 15, 0).getTime();
    const day = new Date(2026, 11, 5, 14, 15, 0).getTime();
    assert.equal(isQuietHours(night, {start: '23:30', end: '08:30'}), true);
    assert.equal(isQuietHours(day, {start: '23:30', end: '08:30'}), false);

    const buffer = new PassiveGroupBuffer({now: () => 1_000_000});
    const conv = makeConversationRef('group', '20001');
    for (const sender of ['50001', '50002', '50003']) {
      for (let i = 0; i < 3; i++) {
        buffer.recordMessage({
          conversation: conv, conversationId: 'group:20001', audience: 'group',
          senderId: sender, senderName: `bot-${sender}`, messageId: `${sender}-${i}`,
          parts: [{type: 'text', text: '签到成功'}], text: '签到成功', timestamp: 1_000_000,
        });
      }
    }
    assert.equal(isFishBurst(buffer.recent('group:20001')), true);

    // 10-minute traffic volume exceeds 40-entry context limit cleanly (largeGroupMessageThreshold = 60 works)
    const highTraffic = new PassiveGroupBuffer({maxEntriesPerGroup: 40, now: () => 2_000_000});
    for (let i = 0; i < 65; i++) {
      highTraffic.recordMessage({
        conversation: conv, conversationId: 'group:20001', audience: 'group',
        senderId: '30001', senderName: '刷屏人', messageId: `f-${i}`,
        parts: [{type: 'text', text: `消息${i}`}], text: `消息${i}`, timestamp: 1_900_000 + i * 1000,
      });
    }
    assert.equal(highTraffic.recent('group:20001').length, 40);
    assert.equal(highTraffic.countSince('group:20001', 10 * 60_000), 65);
    assert.equal(resolveEffectiveMode('lively', highTraffic.countSince('group:20001', 10 * 60_000), 60), 'natural');
  });

  it('batches rapid bursts with OR-union wakeup signals and extends soft wait for unfinished lines', () => {
    let clock = 10_000;
    const batcher = new GroupBatcher({directWindowMs: 2000, softWindowMs: 5000, now: () => clock});
    const conv = makeConversationRef('group', '20001');

    assert.equal(batcher.push({
      message: {
        conversation: conv, conversationId: 'group:20001', audience: 'group',
        senderId: '30001', senderName: '阿明', messageId: 'm1',
        parts: [{type: 'text', text: '那个，'}], text: '那个，',
      },
      direct: false, calledName: false, softEligible: true, arrivedAt: clock,
    }), undefined);

    // Unfinished soft line uses 5000 + 3000 = 8000ms
    assert.equal(batcher.nextDeadline(), 18_000);

    // Direct @ arrives at +1000ms -> shortens bucket deadline to directWindowMs (11_000 + 2_000 = 13_000)
    clock = 11_000;
    batcher.push({
      message: {
        conversation: conv, conversationId: 'group:20001', audience: 'group',
        senderId: '30001', senderName: '阿明', messageId: 'm2', mentioned: true,
        parts: [{type: 'text', text: '帮我看看这个'}], text: '帮我看看这个',
      },
      direct: true, calledName: false, softEligible: false, arrivedAt: clock,
    });
    assert.equal(batcher.nextDeadline(), 13_000);

    clock = 13_000;
    const flushed = batcher.flushDue(clock);
    assert.equal(flushed.length, 1);
    assert.equal(flushed[0]?.hasDirect, true);
    assert.equal(flushed[0]?.merged.mentioned, true);
    assert.ok(flushed[0]?.merged.text.includes('帮我看看这个'));
  });
});

describe('9-dim WakeFeatures & OCO frequency controller', () => {
  it('computes inverted-U pace fit and scores multi-prototype interest & continuity', () => {
    const slow = computePaceFit(0.1);
    const sweet = computePaceFit(4);
    const spam = computePaceFit(30);
    assert.ok(sweet > slow && sweet > spam);

    const buffer = new PassiveGroupBuffer({now: () => 100_000});
    const conv = makeConversationRef('group', '20001');
    buffer.recordMessage({
      conversation: conv, conversationId: 'group:20001', audience: 'group',
      senderId: '30001', senderName: '阿明', messageId: 'a1',
      parts: [{type: 'text', text: '刚才说Docker代理'}], text: '刚才说Docker代理', timestamp: 90_000,
    });
    buffer.recordBotReply('group:20001', '试试改 host 网络', 95_000);

    const features = extractWakeFeatures({
      text: '我试了，还是报连不上怎么破？',
      senderIds: ['30001'],
      recentEntries: buffer.recent('group:20001'),
      nowMs: 100_000,
      messageEmbedding: [1, 0],
      interestEmbeddings: [[0.95, 0.05]],
      questionEmbeddings: [[0.8, 0.2]],
      groupEmaEmbedding: [0.9, 0.1],
      lastBotReplyAt: 95_000,
      lastBotTargetSenders: new Set(['30001']),
    });
    assert.ok(features.s_interest > 0.9);
    assert.ok(features.u_continuity > 0.8);
    assert.ok(features.u_question > 0.6);

    const scored = scoreWakeFeatures(features);
    assert.ok(scored.probability > 0.7);
  });

  it('tracks lambda budget, rolls back TTL-expired soft wakes, resets after long offline gap, and distinguishes mood-kill', async () => {
    const dir = await makeTempDir();
    let clock = 1_000_000;
    const oco = new GroupOcoController(dir, () => clock);

    assert.equal(resolveEffectiveMode('lively', 80, 60), 'natural');
    assert.equal(resolveEffectiveMode('natural', 80, 60), 'restrained');

    const d1 = await oco.evaluateSoftWake('group:20001', 'natural', 0.8);
    assert.equal(d1.wake, true);
    assert.ok(d1.charge);
    const afterChargeLambda = d1.lambda;

    await oco.rollbackWake(d1.charge!);
    const afterRollback = await oco.loadGroup('group:20001', 'natural');
    assert.ok(afterRollback.lambda < afterChargeLambda);

    // Simulate active room before reply (3 msg/min) followed by total silence after 3 min -> mood_kill
    await oco.recordBotReply('group:20001', 'natural', 3.0);
    clock += 181_000;
    const verdict = await oco.settleObservationIfDue('group:20001', 'natural', 0);
    assert.equal(verdict, 'mood_kill');

    // Simulate > 4 hours offline restart -> lambda recalibrated to preset base
    clock += 5 * 3600_000;
    const freshOco = new GroupOcoController(dir, () => clock);
    const restored = await freshOco.loadGroup('group:20001', 'natural');
    assert.equal(restored.lambda, 0.10);
    await oco.flush();
    await freshOco.flush();
  });
});

describe('GroupAttentionCoordinator integration & offline calibration', () => {
  it('injects L1 passive context on @wake, triggers semantic soft wake when idle, and strips routing blocks in handoff', async () => {
    const home = await makeTempDir();
    const paths = resolveAppPaths(home, path.join(home, 'pkg'));
    const {mkdir, writeFile} = await import('node:fs/promises');
    await mkdir(paths.dataDir, {recursive: true});
    await writeFile(paths.configFile, JSON.stringify({
      ownerQQ: '10001',
      allow: {groups: ['20001']},
      snowluma: {botQQ: '10002'},
      embedding: {enabled: true},
      chatting: {
        passiveListen: true,
        mode: 'lively',
        aliases: ['助手'],
        interestPrototypes: ['拉面真好吃'],
        directWindowMs: 0,
        softWindowMs: 0,
      },
    }));
    const config: Config = await loadConfig(paths);
    const clock = 1_000_000;

    const fakeEmbedding: EmbeddingClient = {
      async embed(texts) {
        return texts.map(t => (t.includes('拉面') ? [1, 0, 0] : [0, 1, 0]));
      },
    };

    const delivered: ChatMessage[] = [];
    let ownerBusy = false;
    const scheduler = new GlobalScheduler(10, async msg => {
      delivered.push(coordinator.prepareForRun(msg));
    }, {now: () => clock});
    scheduler.setAvailable(true);

    const coordinator = new GroupAttentionCoordinator({
      config,
      stateDir: paths.stateDir,
      enqueue: msg => scheduler.enqueue(msg),
      hasPendingOwner: () => ownerBusy || scheduler.hasPendingOwner(),
      embeddingClient: fakeEmbedding,
      now: () => clock,
    });

    const gConv = makeConversationRef('group', '20001');
    const makeGroupPlatform = (text: string, overrides: Partial<PlatformMessage> = {}): PlatformMessage => ({
      conversation: gConv,
      conversationId: 'group:20001',
      senderId: '30001',
      senderName: '阿明',
      selfId: '10002',
      mentioned: false,
      parts: [{type: 'text', text}],
      text,
      ...overrides,
    });

    try {
      // 1. Non-waking chatter goes to L1 passive buffer only (blocked when owner is busy for soft wake)
      ownerBusy = true;
      coordinator.handlePlatformMessage(makeGroupPlatform('今天天气一般', {messageId: 'm1'}));
      await coordinator.flushPending();
      assert.equal(delivered.length, 0);

      // 2. When owner is idle and interesting topic arrives -> semantic soft wake fires with L1 context + route hint
      ownerBusy = false;
      coordinator.handlePlatformMessage(makeGroupPlatform('今晚加班好想出去嗦一碗豚骨拉面啊！', {
        messageId: 'm2', senderId: '30002', senderName: '小红',
      }));
      await coordinator.flushPending();
      assert.equal(delivered.length, 1);
      assert.ok(delivered[0]?.text.includes('【最近群聊前情】'));
      assert.ok(delivered[0]?.text.includes('今天天气一般'));
      assert.ok(delivered[0]?.text.includes('【回复语气参考】'));

      // 3. Alias mention wakes immediately as direct and sees prior turns + bot self reply
      coordinator.onBotReplySent('group:20001', '我也想吃叉烧多加一份');
      coordinator.handlePlatformMessage(makeGroupPlatform('助手你觉得哪家拉面好吃', {messageId: 'm3'}));
      await coordinator.flushPending();
      assert.equal(delivered.length, 2);
      assert.ok(delivered[1]?.text.includes('我：我也想吃叉烧多加一份'));

      // 4. Handoff cleanly strips 【最近群聊前情】 and 【回复语气参考】 headers
      const routedSample = applyGroupRoutingContext({
        conversation: gConv, conversationId: 'group:20001', audience: 'group',
        parts: [{type: 'text', text: '[小红] 拉面不错'}], text: '[小红] 拉面不错',
      }, {recentContext: '- 阿明：今天天气一般', route: 'interest'});
      const wrappedText =
        `如需向群内回复，请调用 qq_send_message（凭据为 ama_${'a'.repeat(48)}）；若当前无需回应，请不要调用工具。\n群消息：` +
        routedSample.text;
      const summary = summarizeHandoff({
        type: 'session/snapshot',
        sessionId: 'sess-p1',
        records: [{type: 'user/message', data: {source: {kind: 'user'}, content: [{type: 'text', text: wrappedText}]}}],
      }, true, []);
      assert.equal(summary, JSON.stringify(['用户：[小红] 拉面不错']));
    } finally {
      await coordinator.dispose();
      scheduler.setAvailable(false);
    }
  });

  it('settles merged soft wake charges without double-charging or leaking when coalesced with soft or direct wakes', async () => {
    const home = await makeTempDir();
    const paths = resolveAppPaths(home, path.join(home, 'pkg'));
    const {mkdir, readFile, writeFile} = await import('node:fs/promises');
    await mkdir(paths.dataDir, {recursive: true});
    await writeFile(paths.configFile, JSON.stringify({
      ownerQQ: '10001',
      allow: {groups: ['20001']},
      snowluma: {botQQ: '10002'},
      embedding: {enabled: true},
      chatting: {
        passiveListen: true,
        mode: 'lively',
        interestPrototypes: ['拉面真好吃'],
        directWindowMs: 0,
        softWindowMs: 0,
      },
    }));
    const config: Config = await loadConfig(paths);
    const fakeEmbedding: EmbeddingClient = {
      async embed(texts) {
        return texts.map(() => [1, 0, 0]);
      },
    };

    const delivered: ChatMessage[] = [];
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>(resolve => { releaseFirst = resolve; });
    let count = 0;

    const scheduler = new GlobalScheduler(10, async msg => {
      count++;
      if (count === 1) await firstGate;
      delivered.push(coordinator.prepareForRun(msg));
    }, {coalesceGroup: true, now: () => 1_000_000});
    scheduler.setAvailable(true);

    const coordinator = new GroupAttentionCoordinator({
      config,
      stateDir: paths.stateDir,
      enqueue: msg => scheduler.enqueue(msg),
      hasPendingOwner: () => scheduler.hasPendingOwner(),
      embeddingClient: fakeEmbedding,
      now: () => 1_000_000,
    });

    const gConv = makeConversationRef('group', '20001');
    const oConv = makeConversationRef('private', '10001');
    const makeGroupPlatform = (text: string, overrides: Partial<PlatformMessage> = {}): PlatformMessage => ({
      conversation: gConv, conversationId: 'group:20001', senderId: '30001', senderName: '阿明', selfId: '10002',
      mentioned: false, parts: [{type: 'text', text}], text, ...overrides,
    });

    try {
      // Block scheduler with one active group turn
      scheduler.enqueue({conversation: gConv, conversationId: 'group:20001', audience: 'group', parts: [{type: 'text', text: 'first'}], text: 'first'});

      // Enqueue two soft wakes -> coalesce into 1 turn -> only 1 lambda debit remains (0.05 + 0.10 = 0.15)
      coordinator.handlePlatformMessage(makeGroupPlatform('拉面太香了', {messageId: 's1'}));
      await coordinator.flushPending();
      coordinator.handlePlatformMessage(makeGroupPlatform('叉烧拉面更好吃', {messageId: 's2'}));
      await coordinator.flushPending();

      releaseFirst();
      await waitUntil(() => delivered.length === 2);

      let releaseSecond!: () => void;
      const secondGate = new Promise<void>(resolve => { releaseSecond = resolve; });
      const ocoFile = path.join(paths.stateDir, 'chatting', 'groups', '20001.json');
      await coordinator.dispose();
      const persistedAfterTwoSoft = JSON.parse(await readFile(ocoFile, 'utf8')) as {lambda: number};
      // Mode lively: lambdaBase=0.05, etaLambda=0.10 -> 2 merged soft wakes must only charge once (0.15, not 0.25!)
      assert.ok(Math.abs(persistedAfterTwoSoft.lambda - 0.15) < 1e-6);

      // Also test soft + direct coalescing refunds the soft charge completely
      const scheduler2 = new GlobalScheduler(10, async msg => {
        if (msg.audience === 'owner') await secondGate;
        delivered.push(coord2.prepareForRun(msg));
      }, {coalesceGroup: true, now: () => 1_000_000});
      scheduler2.setAvailable(true);
      const coord2 = new GroupAttentionCoordinator({
        config, stateDir: paths.stateDir,
        enqueue: msg => scheduler2.enqueue(msg),
        hasPendingOwner: () => false,
        embeddingClient: fakeEmbedding,
        now: () => 1_000_000,
      });
      try {
        scheduler2.enqueue({conversation: oConv, conversationId: 'private:10001', audience: 'owner', parts: [{type: 'text', text: 'o1'}], text: 'o1'});
        coord2.handlePlatformMessage(makeGroupPlatform('拉面好吃', {messageId: 's3'}));
        await coord2.flushPending();
        coord2.handlePlatformMessage(makeGroupPlatform('直接问一下', {messageId: 'd1', mentioned: true}));
        await coord2.flushPending();
        releaseSecond();
        await waitUntil(() => delivered.length === 4);
        await coord2.dispose();
        const persistedAfterSoftPlusDirect = JSON.parse(await readFile(ocoFile, 'utf8')) as {lambda: number};
        // Direct merge rolled back s3's soft charge back to 0.15
        assert.ok(Math.abs(persistedAfterSoftPlusDirect.lambda - 0.15) < 1e-6);
      } finally {
        await coord2.dispose();
        scheduler2.setAvailable(false);
      }
    } finally {
      await coordinator.dispose();
      scheduler.setAvailable(false);
    }
  });

  it('fits L2-regularized weights and intercept bias consistently between calibration and runtime scoring', () => {
    const pos: WakeFeatures = {
      s_interest: 0.85, s_memory: 0.4, s_topic_shift: 0.6,
      u_continuity: 0.8, u_question: 0.7, u_chorus: 0.5,
      d_affinity: 0.3, d_pace_fit: 0.9, d_info_len: 0.7,
    };
    const neg: WakeFeatures = {
      s_interest: 0.1, s_memory: 0, s_topic_shift: 0.2,
      u_continuity: 0, u_question: 0, u_chorus: 0.1,
      d_affinity: 0, d_pace_fit: 0.2, d_info_len: 0.2,
    };
    const jsonl = [
      JSON.stringify({features: pos, label: 1}),
      JSON.stringify({features: pos, label: 1}),
      JSON.stringify({features: neg, label: 0}),
      JSON.stringify({features: neg, label: 0}),
    ].join('\n');

    const samples = parseCalibrationJsonl(jsonl);
    const calibrated = calibrateWakeWeights(samples, {epochs: 200});
    assert.equal(calibrated.metrics.accuracy, 1);
    assert.equal(calibrated.metrics.falseWakeRate, 0);
    assert.equal('thresholdBias' in calibrated, false);
    assert.ok(scoreWakeFeatures(pos, calibrated.weights, calibrated.bias).probability >= 0.5);
    assert.ok(scoreWakeFeatures(neg, calibrated.weights, calibrated.bias).probability < 0.5);
  });
});
