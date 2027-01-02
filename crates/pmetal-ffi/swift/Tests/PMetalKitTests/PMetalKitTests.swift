import CPMetal
import Foundation
import PMetalKit
import XCTest

final class PMetalKitTests: XCTestCase {
    func testABIVersionAndMetadata() {
        let expectedABI =
            (UInt32(PMETAL_ABI_VERSION_MAJOR) << 16)
            | (UInt32(PMETAL_ABI_VERSION_MINOR) << 8)
            | UInt32(PMETAL_ABI_VERSION_PATCH)
        XCTAssertEqual(PMetalEngine.abiVersion, expectedABI)
        XCTAssertEqual(PMetalEngine.modelConfigSize, MemoryLayout<pmetal_model_config_t>.size)
        PMetalEngine.clearGpuError()
        XCTAssertEqual(PMetalEngine.lastGpuError, "")
    }

    func testSessionConfigurationAndHandleSeparation() throws {
        let engine = try PMetalEngine(modelPath: ".")
        defer { engine.close() }

        let config = try engine.modelConfig()
        XCTAssertEqual(Int(config.struct_size), MemoryLayout<pmetal_model_config_t>.size)

        let session = try engine.makeSession()
        defer { session.close() }

        // Valid session configuration calls must operate cleanly on PMetalSession.
        try session.setGrammar(jsonSchema: #"{"type":"object","required":["ok"]}"#)
        try session.setTools(json: #"[{"type":"function","name":"lookup"}]"#)
        try session.setLoRA(path: "/tmp/pmetal-swift-test-lora")
        try session.setKVBits(keyBits: 4, valueBits: 4, groupSize: 64)

        let trimmed = try session.rollback(tokens: 8)
        XCTAssertEqual(trimmed, 0)

        // Invalid KV bit widths must fail with PMETAL_ERR_INVALID_ARG.
        XCTAssertThrowsError(try session.setKVBits(keyBits: 7, valueBits: 4, groupSize: 64)) { error in
            guard let pmetalError = error as? PMetalError else {
                return XCTFail("Expected PMetalError, got \(error)")
            }
            XCTAssertEqual(pmetalError.code, PMETAL_ERR_INVALID_ARG)
        }

        // Negative rollback token count must fail with PMETAL_ERR_INVALID_ARG.
        XCTAssertThrowsError(try session.rollback(tokens: -1)) { error in
            guard let pmetalError = error as? PMetalError else {
                return XCTFail("Expected PMetalError, got \(error)")
            }
            XCTAssertEqual(pmetalError.code, PMETAL_ERR_INVALID_ARG)
        }

        // Session state save & restore round-trip across two sessions on the same engine.
        let stateURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("pmetal-kit-state-\(UUID().uuidString).txt")
        defer { try? FileManager.default.removeItem(at: stateURL) }

        try session.saveState(to: stateURL.path)
        let restoredSession = try engine.makeSession()
        defer { restoredSession.close() }
        try restoredSession.restoreState(from: stateURL.path)

        // Clearing optional constraints with nil succeeds.
        try restoredSession.setGrammar(jsonSchema: nil)
        try restoredSession.setTools(json: nil)
        try restoredSession.setLoRA(path: nil)
        try restoredSession.setKVBits(keyBits: 0, valueBits: 0, groupSize: 64)
    }

    func testClosedSessionThrowsNullHandleWhileEngineStaysOpen() throws {
        let engine = try PMetalEngine(modelPath: ".")
        defer { engine.close() }

        let session = try engine.makeSession()
        session.close()
        // Double-close is a safe no-op.
        session.close()

        assertNullHandle { try session.setGrammar(jsonSchema: "{}") }
        assertNullHandle { try session.setTools(json: "[]") }
        assertNullHandle { try session.setLoRA(path: "/tmp/adapter") }
        assertNullHandle { try session.setKVBits(keyBits: 4, valueBits: 4) }
        assertNullHandle { _ = try session.rollback(tokens: 1) }

        // Engine handle remains completely intact after closing one of its sessions.
        let nextSession = try engine.makeSession()
        defer { nextSession.close() }
        try nextSession.setKVBits(keyBits: 8, valueBits: 8, groupSize: 64)
    }

    private func assertNullHandle(_ block: () throws -> Void) {
        XCTAssertThrowsError(try block()) { error in
            guard let pmetalError = error as? PMetalError else {
                return XCTFail("Expected PMetalError, got \(error)")
            }
            XCTAssertEqual(pmetalError.code, PMETAL_ERR_NULL_HANDLE)
        }
    }
}
