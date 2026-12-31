import Foundation
import CPMetal

public struct PMetalError: Error, Sendable, CustomStringConvertible {
    public let code: pmetal_status_t
    public let message: String

    public init(code: pmetal_status_t, message: String) {
        self.code = code
        self.message = message
    }

    public var description: String {
        let label = pmetal_status_str(Int32(code.rawValue)).map { String(cString: $0) } ?? "unknown"
        return message.isEmpty ? label : "\(label): \(message)"
    }
}

public struct GenerateOptions: Sendable {
    public var maxTokens: UInt32
    public var temperature: Float
    public var topP: Float
    public var seed: UInt64
    public var enableThinking: Bool

    public init(
        maxTokens: UInt32 = 256,
        temperature: Float = 0.7,
        topP: Float = 0.9,
        seed: UInt64 = 0,
        enableThinking: Bool = true
    ) {
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.seed = seed
        self.enableThinking = enableThinking
    }

    fileprivate func toC() -> pmetal_generate_options_t {
        var opts = pmetal_generate_options_t()
        pmetal_generate_options_init(&opts)
        opts.max_tokens = maxTokens
        opts.temperature = temperature
        opts.top_p = topP
        opts.seed = seed
        opts.enable_thinking = enableThinking ? 1 : 0
        return opts
    }
}

private func decodeCString(_ buffer: [CChar]) -> String {
    let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
    return String(decoding: bytes, as: UTF8.self)
}

private final class CancelFlag: @unchecked Sendable {
    let ptr: UnsafeMutablePointer<Int32>

    init() {
        ptr = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
        ptr.initialize(to: 0)
    }

    func cancel() {
        pmetal_cancel_flag_store(ptr, 1)
    }

    var isCancelled: Bool {
        pmetal_cancel_flag_load(ptr) != 0
    }

    deinit {
        ptr.deinitialize(count: 1)
        ptr.deallocate()
    }
}

private final class CallbackContext: @unchecked Sendable {
    let continuation: AsyncThrowingStream<String, Error>.Continuation
    let cancelFlag: CancelFlag

    init(
        continuation: AsyncThrowingStream<String, Error>.Continuation,
        cancelFlag: CancelFlag
    ) {
        self.continuation = continuation
        self.cancelFlag = cancelFlag
    }
}

private func tokenCallback(
    tokenUTF8: UnsafePointer<CChar>?,
    tokenLen: Int,
    userData: UnsafeMutableRawPointer?
) -> Int32 {
    guard let userData else { return 1 }
    let ctx = Unmanaged<CallbackContext>.fromOpaque(userData).takeUnretainedValue()
    if ctx.cancelFlag.isCancelled {
        return 1
    }
    guard let tokenUTF8, tokenLen >= 0 else { return 0 }
    let buffer = UnsafeBufferPointer(
        start: UnsafeRawPointer(tokenUTF8).assumingMemoryBound(to: UInt8.self),
        count: tokenLen
    )
    let chunk = String(decoding: buffer, as: UTF8.self)
    ctx.continuation.yield(chunk)
    return 0
}

public final class PMetalEngine: @unchecked Sendable {
    private let lock = NSLock()
    fileprivate var handle: OpaquePointer?

    public static var abiVersion: UInt32 {
        pmetal_abi_version()
    }

    /// Explicitly sets the path to MLX's matching `mlx.metallib` before creating an engine.
    public static func setMetallibPath(_ path: String) throws {
        var errBuf = [CChar](repeating: 0, count: 1024)
        let status = path.withCString { cPath in
            pmetal_set_metallib_path(cPath, &errBuf, errBuf.count)
        }
        guard status == PMETAL_OK else {
            throw PMetalError(code: status, message: decodeCString(errBuf))
        }
    }

    /// Locates `<resourceName>.metallib` inside `bundle` and configures MLX to load it.
    public static func configureMetallib(
        in bundle: Bundle = .main,
        resourceName: String = "mlx"
    ) throws {
        guard let url = bundle.url(forResource: resourceName, withExtension: "metallib") else {
            throw PMetalError(
                code: PMETAL_ERR_NOT_FOUND,
                message: "Missing \(resourceName).metallib in bundle \(bundle.bundlePath)"
            )
        }
        try setMetallibPath(url.path)
    }

    public init(modelPath: String) throws {
        var rawHandle: OpaquePointer?
        var errBuf = [CChar](repeating: 0, count: 1024)
        let status = modelPath.withCString { cPath in
            pmetal_engine_create(cPath, &rawHandle, &errBuf, errBuf.count)
        }
        guard status == PMETAL_OK, let validHandle = rawHandle else {
            throw PMetalError(code: status, message: decodeCString(errBuf))
        }
        self.handle = validHandle
    }

    public func makeSession() throws -> PMetalSession {
        lock.lock()
        defer { lock.unlock() }
        guard let engineHandle = handle else {
            throw PMetalError(code: PMETAL_ERR_NULL_HANDLE, message: "engine is closed")
        }
        var rawSession: OpaquePointer?
        var errBuf = [CChar](repeating: 0, count: 1024)
        let status = pmetal_session_create(engineHandle, &rawSession, &errBuf, errBuf.count)
        guard status == PMETAL_OK, let validSession = rawSession else {
            throw PMetalError(code: status, message: decodeCString(errBuf))
        }
        return PMetalSession(handle: validSession)
    }

    public static var modelConfigSize: Int {
        pmetal_model_config_sizeof()
    }

    public static var lastGpuError: String {
        var buf = [CChar](repeating: 0, count: 1024)
        let len = pmetal_gpu_error(&buf, buf.count)
        return len == 0 ? "" : decodeCString(buf)
    }

    public static func clearGpuError() {
        pmetal_clear_gpu_error()
    }

    public func modelConfig() throws -> pmetal_model_config_t {
        lock.lock()
        defer { lock.unlock() }
        guard let engineHandle = handle else {
            throw PMetalError(code: PMETAL_ERR_NULL_HANDLE, message: "engine is closed")
        }
        var cfg = pmetal_model_config_t()
        var errBuf = [CChar](repeating: 0, count: 1024)
        let status = pmetal_get_config_into(
            engineHandle,
            &cfg,
            MemoryLayout<pmetal_model_config_t>.size,
            &errBuf,
            errBuf.count
        )
        guard status == PMETAL_OK else {
            throw PMetalError(code: status, message: decodeCString(errBuf))
        }
        return cfg
    }

    public func setGrammar(jsonSchema: String?) throws {
        try withSessionHandle { handle, errBuf in
            guard let jsonSchema else {
                return pmetal_session_set_grammar(handle, nil, &errBuf, errBuf.count)
            }
            return jsonSchema.withCString { pmetal_session_set_grammar(handle, $0, &errBuf, errBuf.count) }
        }
    }

    public func setTools(json: String?) throws {
        try withSessionHandle { handle, errBuf in
            guard let json else {
                return pmetal_session_set_tools(handle, nil, &errBuf, errBuf.count)
            }
            return json.withCString { pmetal_session_set_tools(handle, $0, &errBuf, errBuf.count) }
        }
    }

    public func setLoRA(path: String?) throws {
        try withSessionHandle { handle, errBuf in
            guard let path else {
                return pmetal_session_set_lora(handle, nil, &errBuf, errBuf.count)
            }
            return path.withCString { pmetal_session_set_lora(handle, $0, &errBuf, errBuf.count) }
        }
    }

    public func setKVBits(keyBits: UInt8, valueBits: UInt8, groupSize: UInt32 = 64) throws {
        try withSessionHandle { handle, errBuf in
            pmetal_session_set_kv_bits(handle, keyBits, valueBits, groupSize, &errBuf, errBuf.count)
        }
    }

    public func rollback(tokens: Int) throws -> Int {
        var trimmed = 0
        try withSessionHandle { handle, errBuf in
            pmetal_session_rollback(handle, tokens, &trimmed, &errBuf, errBuf.count)
        }
        return trimmed
    }

    private func withSessionHandle(_ body: (OpaquePointer, inout [CChar]) -> pmetal_status_t) throws {
        lock.lock()
        defer { lock.unlock() }
        guard let sessionHandle = handle else {
            throw PMetalError(code: PMETAL_ERR_NULL_HANDLE, message: "session is closed")
        }
        var errBuf = [CChar](repeating: 0, count: 1024)
        let status = body(sessionHandle, &errBuf)
        guard status == PMETAL_OK else {
            throw PMetalError(code: status, message: decodeCString(errBuf))
        }
    }

    public func close() {
        lock.lock()
        let old = handle
        handle = nil
        lock.unlock()
        if let old {
            pmetal_engine_free(old)
        }
    }

    deinit {
        close()
    }
}

public final class PMetalSession: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    fileprivate init(handle: OpaquePointer) {
        self.handle = handle
    }

    public func generate(
        prompt: String,
        options: GenerateOptions = GenerateOptions()
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            let cancelFlag = CancelFlag()

            continuation.onTermination = { _ in
                cancelFlag.cancel()
            }

            let hasHandle: Bool = {
                self.lock.lock()
                defer { self.lock.unlock() }
                return self.handle != nil
            }()

            guard hasHandle else {
                continuation.finish(
                    throwing: PMetalError(code: PMETAL_ERR_NULL_HANDLE, message: "session is closed")
                )
                return
            }

            let ctx = CallbackContext(continuation: continuation, cancelFlag: cancelFlag)
            let cOptions = options.toC()

            DispatchQueue.global(qos: .userInitiated).async { [self] in
                let sessionHandle: OpaquePointer? = {
                    self.lock.lock()
                    defer { self.lock.unlock() }
                    return self.handle
                }()
                guard let sessionHandle else {
                    continuation.finish(
                        throwing: PMetalError(code: PMETAL_ERR_NULL_HANDLE, message: "session is closed")
                    )
                    return
                }
                var errBuf = [CChar](repeating: 0, count: 1024)
                let status = withExtendedLifetime(self) {
                    withExtendedLifetime(ctx) {
                        let userData = Unmanaged.passUnretained(ctx).toOpaque()
                        return prompt.withCString { cPrompt in
                            withUnsafePointer(to: cOptions) { optPtr in
                                pmetal_session_generate(
                                    sessionHandle,
                                    cPrompt,
                                    optPtr,
                                    cancelFlag.ptr,
                                    tokenCallback,
                                    userData,
                                    &errBuf,
                                    errBuf.count
                                )
                            }
                        }
                    }
                }
                if status == PMETAL_OK {
                    continuation.finish()
                } else {
                    continuation.finish(
                        throwing: PMetalError(code: status, message: decodeCString(errBuf))
                    )
                }
            }
        }
    }

    public func setGrammar(jsonSchema: String?) throws {
        try withSessionHandle { handle, errBuf in
            guard let jsonSchema else {
                return pmetal_session_set_grammar(handle, nil, &errBuf, errBuf.count)
            }
            return jsonSchema.withCString { pmetal_session_set_grammar(handle, $0, &errBuf, errBuf.count) }
        }
    }

    public func setTools(json: String?) throws {
        try withSessionHandle { handle, errBuf in
            guard let json else {
                return pmetal_session_set_tools(handle, nil, &errBuf, errBuf.count)
            }
            return json.withCString { pmetal_session_set_tools(handle, $0, &errBuf, errBuf.count) }
        }
    }

    public func setLoRA(path: String?) throws {
        try withSessionHandle { handle, errBuf in
            guard let path else {
                return pmetal_session_set_lora(handle, nil, &errBuf, errBuf.count)
            }
            return path.withCString { pmetal_session_set_lora(handle, $0, &errBuf, errBuf.count) }
        }
    }

    public func setKVBits(keyBits: UInt8, valueBits: UInt8, groupSize: UInt32 = 64) throws {
        try withSessionHandle { handle, errBuf in
            pmetal_session_set_kv_bits(handle, keyBits, valueBits, groupSize, &errBuf, errBuf.count)
        }
    }

    public func rollback(tokens: Int) throws -> Int {
        var trimmed = 0
        try withSessionHandle { handle, errBuf in
            pmetal_session_rollback(handle, tokens, &trimmed, &errBuf, errBuf.count)
        }
        return trimmed
    }

    private func withSessionHandle(_ body: (OpaquePointer, inout [CChar]) -> pmetal_status_t) throws {
        lock.lock()
        defer { lock.unlock() }
        guard let sessionHandle = handle else {
            throw PMetalError(code: PMETAL_ERR_NULL_HANDLE, message: "session is closed")
        }
        var errBuf = [CChar](repeating: 0, count: 1024)
        let status = body(sessionHandle, &errBuf)
        guard status == PMETAL_OK else {
            throw PMetalError(code: status, message: decodeCString(errBuf))
        }
    }

    public func close() {
        lock.lock()
        let old = handle
        handle = nil
        lock.unlock()
        if let old {
            pmetal_session_free(old)
        }
    }

    deinit {
        close()
    }
}
