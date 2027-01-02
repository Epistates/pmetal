import { describe, expect, test } from 'bun:test';
import {
  buildHistoryTurns,
  buildInferSpec,
  defaultChatParams,
  normalizeMaxTokensValue,
  parseToolArgs,
  visibilityForProfile,
} from './chat';

const allVisible = {
  showReasoningEffort: true,
  showThinkingControls: true,
  showDirectMetal: true,
  showAneControls: true,
  showMtpControls: true,
  showMoeControls: true,
  showPleControls: true,
  showLoopControls: true,
  showVisionInput: true,
  showVideoInput: true,
};

describe('chat helpers', () => {
  test('normalizeMaxTokensValue clamps invalid values to safe defaults', () => {
    expect(normalizeMaxTokensValue(undefined)).toBe(1024);
    expect(normalizeMaxTokensValue(Number.NaN)).toBe(1024);
    expect(normalizeMaxTokensValue(0)).toBe(1);
    expect(normalizeMaxTokensValue(-5)).toBe(1);
    expect(normalizeMaxTokensValue(256.9)).toBe(256);
  });

  test('parseToolArgs accepts JSON objects and fails safe on non-objects', () => {
    expect(parseToolArgs('{"code":"print(1)"}')).toEqual({ code: 'print(1)' });
    expect(parseToolArgs('[1,2,3]')).toEqual({});
    expect(parseToolArgs('not json')).toEqual({});
  });

  test('buildHistoryTurns preserves assistant tool_calls and tool results', () => {
    const turns = buildHistoryTurns([
      { role: 'user', content: 'hi' },
      { role: 'user', content: '   ' },
      {
        role: 'assistant',
        content: '',
        thinking: 'hmm',
        tool_calls: [{ id: 'c1', name: 'python', arguments: '{"code":"1+1"}' }],
      },
      { role: 'tool', tool_call_id: 'c1', tool_name: 'python', content: '2' },
    ]);
    expect(turns).toHaveLength(3);
    expect(turns[1].reasoning_content).toBe('hmm');
    expect(turns[1].tool_calls?.[0].function.name).toBe('python');
    expect(turns[2]).toEqual({ role: 'tool', content: '2', tool_call_id: 'c1' });
  });

  test('buildInferSpec maps turboquant presets and hides disabled profile sections', () => {
    const params = defaultChatParams();
    params.kvQuant = 'tq2_5';
    params.imagePaths = '/tmp/a.png, /tmp/b.png';
    params.pleModel = '/models/ple';
    const spec = buildInferSpec({
      model: 'org/m',
      prompt: 'hello',
      systemMessage: 'sys',
      params,
      visibility: { ...allVisible, showVisionInput: false, showPleControls: false },
    });
    expect(spec.kv_turboquant).toBe(true);
    expect(spec.kv_turboquant_preset).toBe('q2_5');
    expect(spec.image).toBeUndefined();
    expect(spec.ple_model).toBeUndefined();
  });

  test('buildInferSpec gates direct-metal, thinking, ISQ, stop tokens, JSON mode, and MoE cache', () => {
    const params = defaultChatParams();
    params.backend = 'direct-metal';
    params.isq = 'q4';
    params.isqImatrix = '/tmp/im.gguf';
    params.autoLayers = true;
    params.residentLayers = 16;
    params.stopTokens = '<|end|>, ###';
    params.jsonMode = true;
    params.pld = true;
    params.pldDraftTokens = 6;
    params.adaptiveVerify = true;
    params.noThinking = true;
    params.thinkingBudget = 256;
    params.expertCacheMb = 4096;
    params.expertCachePolicy = 'slru';
    params.pinExpertCache = true;
    params.expertPrefetch = 'on';

    const gated = buildInferSpec({
      model: 'org/m',
      prompt: 'hi',
      systemMessage: '',
      params,
      visibility: { ...allVisible, showDirectMetal: false, showThinkingControls: false, showMoeControls: false },
    });
    expect(gated.backend).toBeUndefined();
    expect(gated.no_thinking).toBeUndefined();
    expect(gated.thinking_budget).toBeUndefined();
    expect(gated.expert_cache_mb).toBeUndefined();
    expect(gated.isq).toBe('q4');
    expect(gated.isq_imatrix).toBe('/tmp/im.gguf');
    expect(gated.auto_layers).toBe(true);
    expect(gated.resident_layers).toBeUndefined();
    expect(gated.stop_token).toEqual(['<|end|>', '###']);
    expect(gated.json).toBe(true);
    expect(gated.pld_draft_tokens).toBe(6);
    expect(gated.adaptive_verify).toBe(true);

    // Turning off ISQ, KV quant, PLE offload, and speculation strips dependent knobs.
    const disabled = defaultChatParams();
    disabled.isq = 'off';
    disabled.isqImatrix = '/tmp/im.gguf';
    disabled.autoLayers = false;
    disabled.residentLayers = 12;
    disabled.kvQuant = '0';
    disabled.kvKBits = 4;
    disabled.kvVBits = 4;
    disabled.kvGroupSize = 64;
    disabled.kvQjl = true;
    disabled.pleOffload = 'disable';
    disabled.pleCacheMb = 512;
    disabled.adaptiveVerify = true;
    const stripped = buildInferSpec({
      model: 'org/m',
      prompt: 'hi',
      systemMessage: '',
      params: disabled,
      visibility: allVisible,
    });
    expect(stripped.isq_imatrix).toBeUndefined();
    expect(stripped.resident_layers).toBe(12);
    expect(stripped.kv_k_bits).toBeUndefined();
    expect(stripped.kv_v_bits).toBeUndefined();
    expect(stripped.kv_group_size).toBeUndefined();
    expect(stripped.kv_qjl).toBeUndefined();
    expect(stripped.ple_cache_mb).toBeUndefined();
    expect(stripped.adaptive_verify).toBeUndefined();

    const open = buildInferSpec({
      model: 'org/m',
      prompt: 'hi',
      systemMessage: '',
      params,
      visibility: allVisible,
    });
    expect(open.backend).toBe('direct-metal');
    expect(open.no_thinking).toBe(true);
    expect(open.thinking_budget).toBe(256);
    expect(open.expert_cache_mb).toBe(4096);
    expect(open.expert_cache_policy).toBe('slru');
    expect(open.pin_expert_cache).toBe(true);
    expect(open.expert_prefetch).toBe('on');

    const vis = visibilityForProfile(null, { backend: 'auto', mtp: false });
    expect(vis.showDirectMetal).toBe(true);
    expect(vis.showThinkingControls).toBe(true);
  });
});
