import { describe, expect, test } from 'bun:test';
import {
  buildHistoryTurns,
  buildInferSpec,
  defaultChatParams,
  normalizeMaxTokensValue,
  parseToolArgs,
} from './chat';

const allVisible = {
  showReasoningEffort: true,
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
});
