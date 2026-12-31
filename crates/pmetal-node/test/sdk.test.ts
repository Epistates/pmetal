import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  CancelToken,
  PMetalEngine,
  PMetalError,
  PMETAL_ERR_CANCELLED,
  PMETAL_ERR_INVALID_ARG,
  PMETAL_ERR_NULL_HANDLE,
  PMETAL_ERR_UNAVAILABLE,
  loadPMetalBindings,
} from "../src/index.ts";

describe("@pmetal/node FFI SDK", () => {
  test("loads libpmetal_ffi via bun:ffi and exposes ABI 0.3.0 symbols", async () => {
    const b = await loadPMetalBindings();
    expect(b.backend).toBe("bun:ffi");
    expect(b.abiVersion()).toBe((0 << 16) | (3 << 8) | 0);
    expect(b.statusStr(0)).toBe("ok");
    expect(b.statusStr(10)).toBe("gpu error");
    expect(b.modelConfigSizeof()).toBeGreaterThanOrEqual(24);
    b.clearGpuError();
    expect(b.gpuError()).toBe("");
  });

  test("engine/session lifecycle, grammar, tools, lora, kv_bits, save/restore, and cancellation", async () => {
    const engine = await PMetalEngine.open(".");
    const cfg = engine.getConfig();
    expect(cfg.structSize).toBeGreaterThanOrEqual(24);

    const session = engine.createSession();
    session.setGrammar({ type: "object", properties: { answer: { type: "string" } }, required: ["answer"] });
    session.setTools([
      {
        type: "function",
        function: {
          name: "get_weather",
          description: "Fetch weather for a city",
          parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
        },
      },
    ]);
    session.setLora("/tmp/demo-adapter");
    session.setKvBits(4, 4, 64);
    expect(() => session.setKvBits(7, 4, 64)).toThrow(PMetalError);
    try {
      session.setKvBits(7, 4, 64);
    } catch (err) {
      expect((err as PMetalError).code).toBe(PMETAL_ERR_INVALID_ARG);
    }

    const dir = mkdtempSync(join(tmpdir(), "pmetal-node-state-"));
    const stateFile = join(dir, "session.state");
    try {
      session.saveState(stateFile);
      session.restoreState(stateFile);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }

    expect(session.rollback(4)).toBe(0);

    // AbortSignal / CancelToken short-circuit before native runtime call.
    const token = new CancelToken();
    const ac = new AbortController();
    token.linkAbortSignal(ac.signal);
    ac.abort();
    expect(token.cancelled).toBe(true);
    let cancelCode = -1;
    try {
      for await (const _chunk of session.generate("hello", { cancelToken: token })) {
        // unreachable
      }
    } catch (err) {
      cancelCode = (err as PMetalError).code;
    }
    expect(cancelCode).toBe(PMETAL_ERR_CANCELLED);

    // Without native MLX linked, generate reports PMETAL_ERR_UNAVAILABLE cleanly.
    let unavailCode = -1;
    try {
      await session.generateText("hello");
    } catch (err) {
      unavailCode = (err as PMetalError).code;
    }
    expect(unavailCode).toBe(PMETAL_ERR_UNAVAILABLE);

    // Double close is safe; use-after-close raises PMETAL_ERR_NULL_HANDLE.
    session.close();
    session.close();
    let closedCode = -1;
    try {
      session.rollback(1);
    } catch (err) {
      closedCode = (err as PMetalError).code;
    }
    expect(closedCode).toBe(PMETAL_ERR_NULL_HANDLE);

    engine.close();
    engine.close();
  });
});
