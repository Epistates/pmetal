export declare const PMETAL_OK = 0;
export declare const PMETAL_ERR_INVALID_ARG = 1;
export declare const PMETAL_ERR_NULL_HANDLE = 2;
export declare const PMETAL_ERR_NOT_FOUND = 3;
export declare const PMETAL_ERR_MODEL_LOAD = 4;
export declare const PMETAL_ERR_CANCELLED = 5;
export declare const PMETAL_ERR_BUFFER_TOO_SMALL = 6;
export declare const PMETAL_ERR_UNAVAILABLE = 7;
export declare const PMETAL_ERR_PANIC = 8;
export declare const PMETAL_ERR_INTERNAL = 9;
export declare const PMETAL_ERR_GPU = 10;

export type PMetalStatus =
  | 0
  | 1
  | 2
  | 3
  | 4
  | 5
  | 6
  | 7
  | 8
  | 9
  | 10;

export interface ModelConfig {
  structSize: number;
  vocabSize: number;
  hiddenSize: number;
  numLayers: number;
  maxSeqLen: number;
  isMoe: boolean;
}

export interface JsonSchema {
  type?: string;
  properties?: Record<string, unknown>;
  required?: string[];
  additionalProperties?: boolean;
  [key: string]: unknown;
}

export interface ToolDefinition {
  type: "function";
  function: {
    name: string;
    description?: string;
    parameters?: JsonSchema;
  };
}

export interface GenerateOptions {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  seed?: bigint | number;
  enableThinking?: boolean;
  signal?: AbortSignal;
  cancelToken?: CancelToken;
  jsonSchema?: JsonSchema;
  tools?: ToolDefinition[];
}

export interface NativeBindings {
  backend: "bun:ffi" | "koffi";
  abiVersion(): number;
  statusStr(status: number): string;
  modelConfigSizeof(): number;
  lastError(): string;
  gpuError(): string;
  clearGpuError(): void;
  setMetallibPath(path: string): void;
  engineCreate(modelPath: string): bigint;
  engineFree(engine: bigint): void;
  getConfigInto(engine: bigint): ModelConfig;
  tokenize(engine: bigint, text: string): number[];
  detokenize(engine: bigint, tokens: number[]): string;
  embed(engine: bigint, text: string): Float32Array;
  sessionCreate(engine: bigint): bigint;
  sessionFree(session: bigint): void;
  sessionRollback(session: bigint, nTokens: number): number;
  sessionSaveState(session: bigint, path: string): void;
  sessionRestoreState(session: bigint, path: string): void;
  sessionSetGrammar(session: bigint, schemaJson: string | null): void;
  sessionSetTools(session: bigint, toolsJson: string | null): void;
  sessionSetLora(session: bigint, loraPath: string | null): void;
  sessionSetKvBits(session: bigint, keyBits: number, valueBits: number, groupSize?: number): void;
  sessionGenerate(
    session: bigint,
    prompt: string,
    options: GenerateOptions,
    onToken: (chunk: string) => boolean,
  ): void;
}

export declare class PMetalError extends Error {
  readonly code: number;
  constructor(code: number, message: string);
}

export declare class CancelToken {
  readonly cancelled: boolean;
  cancel(): void;
  linkAbortSignal(signal?: AbortSignal): () => void;
}

export declare class PMetalSession implements AsyncDisposable {
  rollback(nTokens: number): number;
  saveState(path: string): void;
  restoreState(path: string): void;
  setGrammar(schema: JsonSchema | string | null): void;
  setTools(tools: ToolDefinition[] | string | null): void;
  setLora(loraPath: string | null): void;
  setKvBits(keyBits: number, valueBits: number, groupSize?: number): void;
  generate(prompt: string, options?: GenerateOptions): AsyncGenerator<string, void, undefined>;
  generateText(prompt: string, options?: GenerateOptions): Promise<string>;
  close(): void;
  [Symbol.asyncDispose](): Promise<void>;
}

export declare class PMetalEngine {
  readonly backend: "bun:ffi" | "koffi";
  static abiVersion(libPath?: string): number;
  static modelConfigSize(libPath?: string): number;
  static lastGpuError(libPath?: string): string;
  static clearGpuError(libPath?: string): void;
  static setMetallibPath(path: string, libPath?: string): void;
  constructor(modelPath: string, libPath?: string);
  getConfig(): ModelConfig;
  tokenize(text: string): number[];
  detokenize(tokens: number[]): string;
  embed(text: string): Float32Array;
  createSession(): PMetalSession;
  close(): void;
}

export declare function resolveLibraryPath(explicit?: string): string;
export declare function loadPMetalBindings(libPath?: string): NativeBindings;
