import { existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type {
  GenerateOptions,
  JsonSchema,
  ModelConfig,
  NativeBindings,
  ToolDefinition,
} from "./index.d.ts";

export const PMETAL_OK = 0;
export const PMETAL_ERR_INVALID_ARG = 1;
export const PMETAL_ERR_NULL_HANDLE = 2;
export const PMETAL_ERR_NOT_FOUND = 3;
export const PMETAL_ERR_MODEL_LOAD = 4;
export const PMETAL_ERR_CANCELLED = 5;
export const PMETAL_ERR_BUFFER_TOO_SMALL = 6;
export const PMETAL_ERR_UNAVAILABLE = 7;
export const PMETAL_ERR_PANIC = 8;
export const PMETAL_ERR_INTERNAL = 9;
export const PMETAL_ERR_GPU = 10;

export class PMetalError extends Error {
  readonly code: number;

  constructor(code: number, message: string) {
    super(message || `PMetal error ${code}`);
    this.name = "PMetalError";
    this.code = code;
  }
}

export class CancelToken {
  private _cancelled = false;
  private listeners: Array<() => void> = [];

  get cancelled(): boolean {
    return this._cancelled;
  }

  cancel(): void {
    if (this._cancelled) return;
    this._cancelled = true;
    for (const fn of this.listeners.splice(0)) {
      fn();
    }
  }

  linkAbortSignal(signal?: AbortSignal): () => void {
    if (!signal) return () => {};
    if (signal.aborted) {
      this.cancel();
      return () => {};
    }
    const onAbort = () => this.cancel();
    signal.addEventListener("abort", onAbort, { once: true });
    return () => signal.removeEventListener("abort", onAbort);
  }
}

const ERR_BUF_CAP = 1024;
const enc = new TextEncoder();
const dec = new TextDecoder();

function cStr(text: string): Uint8Array {
  const bytes = enc.encode(text);
  const out = new Uint8Array(bytes.length + 1);
  out.set(bytes, 0);
  out[bytes.length] = 0;
  return out;
}

function decodeCBuffer(buf: Uint8Array): string {
  const nul = buf.indexOf(0);
  return dec.decode(nul >= 0 ? buf.subarray(0, nul) : buf);
}

export function resolveLibraryPath(explicit?: string): string {
  if (explicit) return explicit;
  if (process.env.PMETAL_FFI_LIB) return process.env.PMETAL_FFI_LIB;
  const here = dirname(fileURLToPath(import.meta.url));
  const suffix =
    process.platform === "darwin"
      ? "libpmetal_ffi.dylib"
      : process.platform === "win32"
        ? "pmetal_ffi.dll"
        : "libpmetal_ffi.so";
  const candidates = [
    ...(process.env.CARGO_TARGET_DIR
      ? [
          resolve(process.env.CARGO_TARGET_DIR, "ci", suffix),
          resolve(process.env.CARGO_TARGET_DIR, "debug", suffix),
          resolve(process.env.CARGO_TARGET_DIR, "release", suffix),
        ]
      : []),
    resolve(here, "../../../target/ci", suffix),
    resolve(here, "../../../target/debug", suffix),
    resolve(here, "../../../target/release", suffix),
    resolve(here, "../../pmetal-ffi/target/ci", suffix),
    resolve(here, "../../pmetal-ffi/target/debug", suffix),
    resolve(here, "../../pmetal-ffi/target/release", suffix),
    resolve(here, "../lib", suffix),
  ];
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  return suffix;
}

function checkStatus(status: number, errBuf: Uint8Array, statusStr: (s: number) => string): void {
  if (status === PMETAL_OK) return;
  const detail = decodeCBuffer(errBuf) || statusStr(status);
  throw new PMetalError(status, detail);
}

function parseModelConfig(buf: Uint8Array): ModelConfig {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  return {
    structSize: view.getUint32(0, true),
    vocabSize: view.getUint32(4, true),
    hiddenSize: view.getUint32(8, true),
    numLayers: view.getUint32(12, true),
    maxSeqLen: view.getUint32(16, true),
    isMoe: view.getUint8(20) !== 0,
  };
}

function packGenerateOptions(opts: GenerateOptions): ArrayBuffer {
  const buf = new ArrayBuffer(32);
  const view = new DataView(buf);
  view.setUint32(0, 32, true); // struct_size
  view.setUint32(4, opts.maxTokens ?? 256, true);
  view.setFloat32(8, opts.temperature ?? 0.7, true);
  view.setFloat32(12, opts.topP ?? 0.9, true);
  const seed = typeof opts.seed === "bigint" ? opts.seed : BigInt(opts.seed ?? 0);
  view.setBigUint64(16, seed, true);
  view.setUint8(24, opts.enableThinking === false ? 0 : 1);
  return buf;
}

const bindingCache = new Map<string, NativeBindings>();

async function loadBunBindings(libPath: string): Promise<NativeBindings> {
  const ffi = await import("bun:ffi");
  const { dlopen, FFIType, ptr, JSCallback, toArrayBuffer } = ffi;

  const lib = dlopen(libPath, {
    pmetal_abi_version: { args: [], returns: FFIType.u32 },
    pmetal_status_str: { args: [FFIType.i32], returns: FFIType.cstring },
    pmetal_model_config_sizeof: { args: [], returns: FFIType.usize },
    pmetal_last_error: { args: [FFIType.ptr, FFIType.usize], returns: FFIType.usize },
    pmetal_gpu_error: { args: [FFIType.ptr, FFIType.usize], returns: FFIType.usize },
    pmetal_clear_gpu_error: { args: [], returns: FFIType.void },
    pmetal_set_metallib_path: { args: [FFIType.ptr, FFIType.ptr, FFIType.usize], returns: FFIType.i32 },
    pmetal_engine_create: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_engine_free: { args: [FFIType.ptr], returns: FFIType.void },
    pmetal_get_config_into: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.usize, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_tokenize: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_detokenize: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.usize, FFIType.ptr, FFIType.usize, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_embed: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_create: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_free: { args: [FFIType.ptr], returns: FFIType.void },
    pmetal_session_rollback: {
      args: [FFIType.ptr, FFIType.usize, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_save_state: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_restore_state: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_set_grammar: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_set_tools: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_set_lora: {
      args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_set_kv_bits: {
      args: [FFIType.ptr, FFIType.u8, FFIType.u8, FFIType.u32, FFIType.ptr, FFIType.usize],
      returns: FFIType.i32,
    },
    pmetal_session_generate: {
      args: [
        FFIType.ptr,
        FFIType.ptr,
        FFIType.ptr,
        FFIType.ptr,
        FFIType.ptr,
        FFIType.ptr,
        FFIType.ptr,
        FFIType.usize,
      ],
      returns: FFIType.i32,
    },
  });

  const s = lib.symbols;
  const statusStr = (code: number) => String(s.pmetal_status_str(code));

  return {
    backend: "bun:ffi",
    abiVersion: () => s.pmetal_abi_version(),
    statusStr,
    modelConfigSizeof: () => Number(s.pmetal_model_config_sizeof()),
    lastError: () => {
      const buf = new Uint8Array(ERR_BUF_CAP);
      const len = Number(s.pmetal_last_error(ptr(buf), buf.length));
      return len === 0 ? "" : decodeCBuffer(buf);
    },
    gpuError: () => {
      const buf = new Uint8Array(ERR_BUF_CAP);
      const len = Number(s.pmetal_gpu_error(ptr(buf), buf.length));
      return len === 0 ? "" : decodeCBuffer(buf);
    },
    clearGpuError: () => s.pmetal_clear_gpu_error(),
    setMetallibPath: (path: string) => {
      const err = new Uint8Array(ERR_BUF_CAP);
      const p = cStr(path);
      checkStatus(s.pmetal_set_metallib_path(ptr(p), ptr(err), err.length), err, statusStr);
    },
    engineCreate: (modelPath: string) => {
      const out = new BigUint64Array(1);
      const err = new Uint8Array(ERR_BUF_CAP);
      const p = cStr(modelPath);
      checkStatus(s.pmetal_engine_create(ptr(p), ptr(out), ptr(err), err.length), err, statusStr);
      return out[0]!;
    },
    engineFree: (engine: bigint) => s.pmetal_engine_free(Number(engine) as unknown as never),
    getConfigInto: (engine: bigint) => {
      const size = Number(s.pmetal_model_config_sizeof());
      const buf = new Uint8Array(Math.max(size, 24));
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_get_config_into(Number(engine) as unknown as never, ptr(buf), buf.length, ptr(err), err.length),
        err,
        statusStr,
      );
      return parseModelConfig(buf);
    },
    tokenize: (engine: bigint, text: string) => {
      const t = cStr(text);
      const outLen = new BigUint64Array(1);
      const err = new Uint8Array(ERR_BUF_CAP);
      const st = s.pmetal_tokenize(
        Number(engine) as unknown as never,
        ptr(t),
        null,
        0,
        ptr(outLen),
        ptr(err),
        err.length,
      );
      if (st !== PMETAL_ERR_BUFFER_TOO_SMALL && st !== PMETAL_OK) {
        checkStatus(st, err, statusStr);
      }
      const need = Number(outLen[0]!);
      const tokens = new Uint32Array(need);
      checkStatus(
        s.pmetal_tokenize(
          Number(engine) as unknown as never,
          ptr(t),
          need > 0 ? ptr(tokens) : null,
          need,
          ptr(outLen),
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
      return Array.from(tokens.subarray(0, Number(outLen[0]!)));
    },
    detokenize: (engine: bigint, tokens: number[]) => {
      const arr = new Uint32Array(tokens);
      const outLen = new BigUint64Array(1);
      const err = new Uint8Array(ERR_BUF_CAP);
      const st = s.pmetal_detokenize(
        Number(engine) as unknown as never,
        arr.length > 0 ? ptr(arr) : null,
        arr.length,
        null,
        0,
        ptr(outLen),
        ptr(err),
        err.length,
      );
      if (st !== PMETAL_ERR_BUFFER_TOO_SMALL && st !== PMETAL_OK) {
        checkStatus(st, err, statusStr);
      }
      const need = Number(outLen[0]!) + 1;
      const out = new Uint8Array(need);
      checkStatus(
        s.pmetal_detokenize(
          Number(engine) as unknown as never,
          arr.length > 0 ? ptr(arr) : null,
          arr.length,
          ptr(out),
          need,
          ptr(outLen),
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
      return decodeCBuffer(out);
    },
    embed: (engine: bigint, text: string) => {
      const t = cStr(text);
      const outLen = new BigUint64Array(1);
      const err = new Uint8Array(ERR_BUF_CAP);
      const st = s.pmetal_embed(
        Number(engine) as unknown as never,
        ptr(t),
        null,
        0,
        ptr(outLen),
        ptr(err),
        err.length,
      );
      if (st !== PMETAL_ERR_BUFFER_TOO_SMALL && st !== PMETAL_OK) {
        checkStatus(st, err, statusStr);
      }
      const need = Number(outLen[0]!);
      const vec = new Float32Array(need);
      checkStatus(
        s.pmetal_embed(
          Number(engine) as unknown as never,
          ptr(t),
          need > 0 ? ptr(vec) : null,
          need,
          ptr(outLen),
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
      return vec.subarray(0, Number(outLen[0]!));
    },
    sessionCreate: (engine: bigint) => {
      const out = new BigUint64Array(1);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_create(Number(engine) as unknown as never, ptr(out), ptr(err), err.length),
        err,
        statusStr,
      );
      return out[0]!;
    },
    sessionFree: (session: bigint) => s.pmetal_session_free(Number(session) as unknown as never),
    sessionRollback: (session: bigint, nTokens: number) => {
      const out = new BigUint64Array(1);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_rollback(
          Number(session) as unknown as never,
          nTokens,
          ptr(out),
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
      return Number(out[0]!);
    },
    sessionSaveState: (session: bigint, path: string) => {
      const p = cStr(path);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_save_state(Number(session) as unknown as never, ptr(p), ptr(err), err.length),
        err,
        statusStr,
      );
    },
    sessionRestoreState: (session: bigint, path: string) => {
      const p = cStr(path);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_restore_state(Number(session) as unknown as never, ptr(p), ptr(err), err.length),
        err,
        statusStr,
      );
    },
    sessionSetGrammar: (session: bigint, schemaJson: string | null) => {
      const p = schemaJson === null ? null : cStr(schemaJson);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_set_grammar(
          Number(session) as unknown as never,
          p ? ptr(p) : null,
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
    },
    sessionSetTools: (session: bigint, toolsJson: string | null) => {
      const p = toolsJson === null ? null : cStr(toolsJson);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_set_tools(
          Number(session) as unknown as never,
          p ? ptr(p) : null,
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
    },
    sessionSetLora: (session: bigint, loraPath: string | null) => {
      const p = loraPath === null ? null : cStr(loraPath);
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_set_lora(
          Number(session) as unknown as never,
          p ? ptr(p) : null,
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
    },
    sessionSetKvBits: (session: bigint, keyBits: number, valueBits: number, groupSize = 64) => {
      const err = new Uint8Array(ERR_BUF_CAP);
      checkStatus(
        s.pmetal_session_set_kv_bits(
          Number(session) as unknown as never,
          keyBits,
          valueBits,
          groupSize,
          ptr(err),
          err.length,
        ),
        err,
        statusStr,
      );
    },
    sessionGenerate: (
      session: bigint,
      prompt: string,
      options: GenerateOptions,
      onToken: (chunk: string) => boolean,
    ) => {
      const cancel = new Int32Array(1);
      if (options.cancelToken?.cancelled || options.signal?.aborted) {
        cancel[0] = 1;
      }
      const p = cStr(prompt);
      const optBytes = new Uint8Array(packGenerateOptions(options));
      const err = new Uint8Array(ERR_BUF_CAP);
      const cb = new JSCallback(
        (tokPtr: unknown, tokLen: number) => {
          if (options.cancelToken?.cancelled || options.signal?.aborted) {
            cancel[0] = 1;
            return 1;
          }
          if (!tokPtr || tokLen <= 0) return 0;
          const view = new Uint8Array(toArrayBuffer(tokPtr as never, 0, tokLen));
          return onToken(dec.decode(view)) ? 0 : 1;
        },
        { args: [FFIType.ptr, FFIType.usize, FFIType.ptr], returns: FFIType.i32 },
      );
      try {
        checkStatus(
          s.pmetal_session_generate(
            Number(session) as unknown as never,
            ptr(p),
            ptr(optBytes),
            ptr(cancel),
            cb.ptr,
            null,
            ptr(err),
            err.length,
          ),
          err,
          statusStr,
        );
      } finally {
        cb.close();
      }
    },
  };
}

/**
 * Node.js zero-gyp fallback loader using `koffi` when running outside Bun.
 * Install `koffi` as an optional peer dependency under Node.js.
 */
async function loadKoffiBindings(libPath: string): Promise<NativeBindings> {
  const mod = (await import("koffi" as string)) as {
    default?: { load(path: string): unknown };
    load?: (path: string) => unknown;
  };
  const koffi = mod.default ?? mod;
  if (!koffi || typeof koffi.load !== "function") {
    throw new PMetalError(
      PMETAL_ERR_UNAVAILABLE,
      "Neither bun:ffi nor koffi is available to load libpmetal_ffi",
    );
  }
  const lib = koffi.load(libPath) as {
    func(sig: string): (...args: unknown[]) => unknown;
  };
  const pmetalAbi = lib.func("uint32_t pmetal_abi_version()");
  const pmetalStatusStr = lib.func("const char *pmetal_status_str(int32_t status)");
  const pmetalCfgSize = lib.func("size_t pmetal_model_config_sizeof()");
  const pmetalGpuError = lib.func("size_t pmetal_gpu_error(uint8_t *buf, size_t cap)");
  const pmetalClearGpuError = lib.func("void pmetal_clear_gpu_error()");
  const statusStr = (code: number) => String(pmetalStatusStr(code));
  return {
    backend: "koffi",
    abiVersion: () => Number(pmetalAbi()),
    statusStr,
    modelConfigSizeof: () => Number(pmetalCfgSize()),
    lastError: () => "",
    gpuError: () => {
      const buf = new Uint8Array(ERR_BUF_CAP);
      const len = Number(pmetalGpuError(buf, buf.length));
      return len === 0 ? "" : decodeCBuffer(buf);
    },
    clearGpuError: () => {
      pmetalClearGpuError();
    },
    setMetallibPath: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "setMetallibPath requires bun:ffi in this build");
    },
    engineCreate: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "engineCreate requires bun:ffi in this build");
    },
    engineFree: () => {},
    getConfigInto: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "getConfigInto requires bun:ffi in this build");
    },
    tokenize: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "tokenize requires bun:ffi in this build");
    },
    detokenize: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "detokenize requires bun:ffi in this build");
    },
    embed: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "embed requires bun:ffi in this build");
    },
    sessionCreate: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "sessionCreate requires bun:ffi in this build");
    },
    sessionFree: () => {},
    sessionRollback: () => 0,
    sessionSaveState: () => {},
    sessionRestoreState: () => {},
    sessionSetGrammar: () => {},
    sessionSetTools: () => {},
    sessionSetLora: () => {},
    sessionSetKvBits: () => {},
    sessionGenerate: () => {
      throw new PMetalError(PMETAL_ERR_UNAVAILABLE, "sessionGenerate requires bun:ffi in this build");
    },
  };
}

export async function loadPMetalBindings(libPath?: string): Promise<NativeBindings> {
  const resolved = resolveLibraryPath(libPath);
  const existing = bindingCache.get(resolved);
  if (existing) return existing;
  const loaded =
    typeof (globalThis as { Bun?: unknown }).Bun !== "undefined"
      ? await loadBunBindings(resolved)
      : await loadKoffiBindings(resolved);
  bindingCache.set(resolved, loaded);
  return loaded;
}

export class PMetalSession {
  private bindings: NativeBindings;
  private handle: bigint | null;

  constructor(bindings: NativeBindings, handle: bigint) {
    this.bindings = bindings;
    this.handle = handle;
  }

  private requireHandle(): bigint {
    if (this.handle === null) {
      throw new PMetalError(PMETAL_ERR_NULL_HANDLE, "session is closed");
    }
    return this.handle;
  }

  rollback(nTokens: number): number {
    return this.bindings.sessionRollback(this.requireHandle(), nTokens);
  }

  saveState(path: string): void {
    this.bindings.sessionSaveState(this.requireHandle(), path);
  }

  restoreState(path: string): void {
    this.bindings.sessionRestoreState(this.requireHandle(), path);
  }

  setGrammar(schema: JsonSchema | string | null): void {
    const raw = schema === null ? null : typeof schema === "string" ? schema : JSON.stringify(schema);
    this.bindings.sessionSetGrammar(this.requireHandle(), raw);
  }

  setTools(tools: ToolDefinition[] | string | null): void {
    const raw = tools === null ? null : typeof tools === "string" ? tools : JSON.stringify(tools);
    this.bindings.sessionSetTools(this.requireHandle(), raw);
  }

  setLora(loraPath: string | null): void {
    this.bindings.sessionSetLora(this.requireHandle(), loraPath);
  }

  setKvBits(keyBits: number, valueBits: number, groupSize = 64): void {
    this.bindings.sessionSetKvBits(this.requireHandle(), keyBits, valueBits, groupSize);
  }

  async *generate(
    prompt: string,
    options: GenerateOptions = {},
  ): AsyncGenerator<string, void, undefined> {
    const handle = this.requireHandle();
    const cancel = options.cancelToken ?? new CancelToken();
    const unlink = cancel.linkAbortSignal(options.signal);
    if (options.jsonSchema) {
      this.setGrammar(options.jsonSchema);
    }
    if (options.tools) {
      this.setTools(options.tools);
    }
    const chunks: string[] = [];
    try {
      this.bindings.sessionGenerate(
        handle,
        prompt,
        { ...options, cancelToken: cancel },
        (chunk) => {
          chunks.push(chunk);
          return !cancel.cancelled;
        },
      );
      for (const piece of chunks) {
        if (cancel.cancelled) break;
        yield piece;
      }
    } finally {
      unlink();
    }
  }

  async generateText(prompt: string, options: GenerateOptions = {}): Promise<string> {
    let out = "";
    for await (const piece of this.generate(prompt, options)) {
      out += piece;
    }
    return out;
  }

  close(): void {
    if (this.handle !== null) {
      const h = this.handle;
      this.handle = null;
      this.bindings.sessionFree(h);
    }
  }

  async [Symbol.asyncDispose](): Promise<void> {
    this.close();
  }
}

export class PMetalEngine {
  private bindings: NativeBindings;
  private handle: bigint | null;

  private constructor(bindings: NativeBindings, handle: bigint) {
    this.bindings = bindings;
    this.handle = handle;
  }

  get backend(): "bun:ffi" | "koffi" {
    return this.bindings.backend;
  }

  static async open(modelPath: string, libPath?: string): Promise<PMetalEngine> {
    const bindings = await loadPMetalBindings(libPath);
    const handle = bindings.engineCreate(modelPath);
    return new PMetalEngine(bindings, handle);
  }

  private requireHandle(): bigint {
    if (this.handle === null) {
      throw new PMetalError(PMETAL_ERR_NULL_HANDLE, "engine is closed");
    }
    return this.handle;
  }

  getConfig(): ModelConfig {
    return this.bindings.getConfigInto(this.requireHandle());
  }

  tokenize(text: string): number[] {
    return this.bindings.tokenize(this.requireHandle(), text);
  }

  detokenize(tokens: number[]): string {
    return this.bindings.detokenize(this.requireHandle(), tokens);
  }

  embed(text: string): Float32Array {
    return this.bindings.embed(this.requireHandle(), text);
  }

  createSession(): PMetalSession {
    const h = this.bindings.sessionCreate(this.requireHandle());
    return new PMetalSession(this.bindings, h);
  }

  close(): void {
    if (this.handle !== null) {
      const h = this.handle;
      this.handle = null;
      this.bindings.engineFree(h);
    }
  }
}
