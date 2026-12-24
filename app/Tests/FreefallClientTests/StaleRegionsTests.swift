import CoreVideo
import Foundation
import ScreenCaptureKit
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Regression: opposite-corner changes must not claim the whole screen
/// changed, while a real change near the target still rejects.
struct StaleRegionsTests {
    static let w = 1280, h = 800
    static let cols = FrameGate.cols, rows = FrameGate.rows

    /// First full frame at seq 1, then the two opposite-corner changes at seq 2.
    func cornerHistory(grid: inout [UInt8]) -> (gate: FrameGate, history: FrameHistory) {
        var gate = FrameGate()
        var history = FrameHistory(staleMs: 1500)
        #expect(gate.feed(grid, width: Self.w, height: Self.h) == [0, 0, Self.w, Self.h])
        #expect(gate.regions == [[0, 0, Self.w, Self.h]])
        history.record(seq: 1, ts: 0.0, changedRegions: gate.regions)
        grid[2 * Self.cols + (Self.cols - 2)] = 200  // clock, top-right
        grid[(Self.rows - 3) * Self.cols + 1] = 200  // spinner, bottom-left
        return (gate, history)
    }

    @Test func oppositeCornerChangesLeaveTheMiddleTargetFresh() {
        var grid = [UInt8](repeating: 80, count: Self.cols * Self.rows)
        var (gate, history) = cornerHistory(grid: &grid)
        let bounds = gate.feed(grid, width: Self.w, height: Self.h)
        #expect(bounds != nil)
        #expect(gate.regions?.count == 2)
        let mid = (x: Self.w / 2, y: Self.h / 2)
        // The wire bounding rect still spans the middle; only the separate
        // regions keep the middle target fresh.
        if let b = bounds {
            #expect(mid.x >= b[0] && mid.x <= b[0] + b[2] && mid.y >= b[1] && mid.y <= b[1] + b[3])
        }
        history.record(seq: 2, ts: 1.0, changedRegions: gate.regions)
        #expect(!history.isStale(seq: 1, now: 3.0, point: mid))
        // Near either real change still rejects.
        #expect(history.isStale(seq: 1, now: 3.0, point: (Self.w - 10, 15)))
        #expect(history.isStale(seq: 1, now: 3.0, point: (10, Self.h - 15)))
    }

    @Test func changeAtTheTargetIsStale() {
        var grid = [UInt8](repeating: 80, count: Self.cols * Self.rows)
        var (gate, history) = cornerHistory(grid: &grid)
        _ = gate.feed(grid, width: Self.w, height: Self.h)
        history.record(seq: 2, ts: 1.0, changedRegions: gate.regions)
        let mid = (x: Self.w / 2, y: Self.h / 2)
        #expect(!history.isStale(seq: 1, now: 3.0, point: mid))
        grid[(Self.rows / 2) * Self.cols + Self.cols / 2] = 200
        #expect(gate.feed(grid, width: Self.w, height: Self.h) != nil)
        history.record(seq: 3, ts: 2.0, changedRegions: gate.regions)
        #expect(history.isStale(seq: 1, now: 3.0, point: mid))
    }

    @Test func reversingASubThresholdMoveFromASentNoiseFrameIsStale() {
        let cols = Self.cols
        let targetCell = 80 * cols + 128  // frame rect [640, 400, 5, 5]
        let noiseCell = 2 * cols + 250  // far top-right corner
        for (model, next) in [(86, 74), (74, 86)] {
            var gate = FrameGate()
            var history = FrameHistory(staleMs: 1500)
            var grid = [UInt8](repeating: 80, count: cols * Self.rows)
            #expect(gate.feed(grid, width: Self.w, height: Self.h) == [0, 0, Self.w, Self.h])
            history.record(seq: 1, ts: 0.0, changedRegions: gate.regions)

            // Distant noise sends a frame whose sub-threshold target move the
            // model then uses (seq 2); the target must not be in its regions.
            grid[targetCell] = UInt8(model)
            grid[noiseCell] = 200
            #expect(gate.feed(grid, width: Self.w, height: Self.h) != nil)
            #expect(gate.regions?.contains([640, 400, 5, 5]) == false)
            history.record(seq: 2, ts: 1.0, changedRegions: gate.regions)

            // Returning toward the old baseline moves more than threshold.
            grid[targetCell] = UInt8(next)
            grid[noiseCell] = 80
            #expect(gate.feed(grid, width: Self.w, height: Self.h) != nil)
            #expect(gate.regions?.contains([640, 400, 5, 5]) == true)
            history.record(seq: 3, ts: 2.0, changedRegions: gate.regions)

            #expect(history.isStale(seq: 2, now: 4.0, point: (642, 402)))
        }
    }

    @Test func sentHeartbeatAtTheTargetIsStaleAfterAReversal() throws {
        var options = CaptureOptions()
        options.hidePasswordManagers = false
        var frames = [CapturedFrame]()
        let capture = ScreenCapturer(options: options, clock: SessionClock()) { frames.append($0) }
        capture.display = SecureFieldMaskTests.area
        capture.fullDisplay = SecureFieldMaskTests.area
        capture.secureFields = { _ in .mask([]) }
        let pb = try SecureFieldMaskTests.white()
        func paint(_ xs: ClosedRange<Int>, _ ys: ClosedRange<Int>, _ value: UInt8) throws {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = try #require(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRow(pb)
            for y in ys {
                for x in xs {
                    let o = y * stride + x * 4
                    base[o] = value
                    base[o + 1] = value
                    base[o + 2] = value
                }
            }
        }
        try paint(0...159, 0...119, 80)
        capture.process(pb, status: .complete, displayTime: nil, captured: nil)
        #expect(frames.count == 1)
        let first = try #require(frames.first)

        // Sub-threshold move at the target, sent only because a heartbeat is due.
        try paint(72...87, 52...67, 86)
        capture.lastSent = -10
        capture.process(pb, status: .complete, displayTime: nil, captured: nil)
        #expect(frames.count == 2)
        let heartbeat = try #require(frames.last)
        #expect(heartbeat.changedRect == [] && heartbeat.historyRegions == [])

        // Reversal: 12 below the value the model saw in the heartbeat.
        try paint(72...87, 52...67, 74)
        capture.process(pb, status: .complete, displayTime: nil, captured: nil)
        #expect(frames.count == 3)
        let reversal = try #require(frames.last)
        let regions = try #require(reversal.historyRegions)
        #expect(regions.contains { r in
            r.count == 4 && 80 + 48 >= r[0] && 80 - 48 <= r[0] + r[2] && 60 + 48 >= r[1] && 60 - 48 <= r[1] + r[3]
        })
        var history = FrameHistory(staleMs: 1500)
        history.record(seq: 1, ts: 0.0, changedRegions: first.historyRegions)
        history.record(seq: 2, ts: 1.0, changedRegions: heartbeat.historyRegions)
        history.record(seq: 3, ts: 2.0, changedRegions: regions)
        #expect(history.isStale(seq: 2, now: 4.0, point: (80, 60)))
    }

    @Test func gateKeepsUnsentChangesForTheNextFrame() {
        var gate = FrameGate()
        var grid = [UInt8](repeating: 80, count: Self.cols * Self.rows)
        #expect(gate.feed(grid, width: Self.w, height: Self.h, commit: false) == [0, 0, Self.w, Self.h])
        // Not committed (frame dropped): the next identical frame still reports it.
        #expect(gate.feed(grid, width: Self.w, height: Self.h, commit: false) == [0, 0, Self.w, Self.h])
        gate.commit(grid)
        #expect(gate.feed(grid, width: Self.w, height: Self.h) == nil)
        grid[2 * Self.cols + 2] = 200
        #expect(gate.feed(grid, width: Self.w, height: Self.h, commit: false) != nil)
        grid[(Self.rows - 3) * Self.cols + 1] = 200
        #expect(gate.feed(grid, width: Self.w, height: Self.h, commit: false) != nil)
        #expect(gate.regions?.count == 2)
        gate.commit(grid)
        #expect(gate.feed(grid, width: Self.w, height: Self.h) == nil)
    }

    @Test func heldFrameChangeIsReportedWhenFramesFlowAgain() throws {
        var options = CaptureOptions()
        options.hidePasswordManagers = false
        var frames = [CapturedFrame]()
        let capture = ScreenCapturer(options: options, clock: SessionClock()) { frames.append($0) }
        capture.display = SecureFieldMaskTests.area
        capture.fullDisplay = SecureFieldMaskTests.area
        capture.secureFields = { _ in .mask([]) }
        let pb = try SecureFieldMaskTests.white()
        capture.process(pb, status: nil, displayTime: nil, captured: nil)
        #expect(frames.count == 1)
        let first = try #require(frames.first)
        #expect(first.changedRect == [0, 0, 160, 120])
        #expect(first.historyRegions == [[0, 0, 160, 120]])

        // Dark block at the target (80, 60) in the 160x120 frame.
        CVPixelBufferLockBaseAddress(pb, [])
        let base = try #require(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(pb)
        for y in 52..<68 {
            for x in 72..<88 {
                let o = y * stride + x * 4
                base[o] = 0
                base[o + 1] = 0
                base[o + 2] = 0
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        // The password mask holds (drops) this frame.
        capture.secureFields = { _ in .hold(.noBounds) }
        capture.process(pb, status: nil, displayTime: nil, captured: nil)
        #expect(frames.count == 1)

        // Frames flow again; the heartbeat is due and the picture is unchanged
        // since the dropped frame. The change must still be reported, not [].
        capture.secureFields = { _ in .mask([]) }
        capture.lastSent = -10
        capture.process(pb, status: nil, displayTime: nil, captured: nil)
        #expect(frames.count == 2)
        let second = try #require(frames.last)
        #expect(second.changedRect != nil && second.changedRect != [])
        let regions = try #require(second.historyRegions)
        #expect(regions.contains { r in
            r.count == 4 && 80 + 48 >= r[0] && 80 - 48 <= r[0] + r[2] && 60 + 48 >= r[1] && 60 - 48 <= r[1] + r[3]
        })
        var history = FrameHistory(staleMs: 1500)
        history.record(seq: 1, ts: 0.0, changedRegions: first.historyRegions)
        history.record(seq: 2, ts: 1.0, changedRegions: second.historyRegions)
        #expect(history.isStale(seq: 1, now: 3.0, point: (80, 60)))
    }

    @Test func heldChangeIsReportedOnTheNextIdleHeartbeat() throws {
        var options = CaptureOptions()
        options.hidePasswordManagers = false
        var frames = [CapturedFrame]()
        let capture = ScreenCapturer(options: options, clock: SessionClock()) { frames.append($0) }
        capture.display = SecureFieldMaskTests.area
        capture.fullDisplay = SecureFieldMaskTests.area
        capture.secureFields = { _ in .mask([]) }
        let pb = try SecureFieldMaskTests.white()
        capture.process(pb, status: .complete, displayTime: nil, captured: nil)
        #expect(frames.count == 1)
        let first = try #require(frames.first)

        // Dark block at the target (80, 60) in the 160x120 frame.
        CVPixelBufferLockBaseAddress(pb, [])
        let base = try #require(CVPixelBufferGetBaseAddress(pb)).assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(pb)
        for y in 52..<68 {
            for x in 72..<88 {
                let o = y * stride + x * 4
                base[o] = 0
                base[o + 1] = 0
                base[o + 2] = 0
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        // The password mask holds (drops) the complete frame with the change.
        capture.secureFields = { _ in .hold(.noBounds) }
        capture.process(pb, status: .complete, displayTime: nil, captured: nil)
        #expect(frames.count == 1)

        // The same changed picture arrives as an idle frame when the
        // heartbeat is due: it must be compared with the last sent baseline.
        capture.secureFields = { _ in .mask([]) }
        capture.lastSent = -10
        capture.process(pb, status: .idle, displayTime: nil, captured: nil)
        #expect(frames.count == 2)
        let second = try #require(frames.last)
        #expect(second.changedRect != nil && second.changedRect != [])
        let regions = try #require(second.historyRegions)
        #expect(regions.contains { r in
            r.count == 4 && 80 + 48 >= r[0] && 80 - 48 <= r[0] + r[2] && 60 + 48 >= r[1] && 60 - 48 <= r[1] + r[3]
        })
        var history = FrameHistory(staleMs: 1500)
        history.record(seq: 1, ts: 0.0, changedRegions: first.historyRegions)
        history.record(seq: 2, ts: 1.0, changedRegions: second.historyRegions)
        #expect(history.isStale(seq: 1, now: 3.0, point: (80, 60)))
    }

    @MainActor func recordMappingChange(second: (Int, Int, DisplayGeometry, [[Int]])) throws -> ClientSession {
        var cfg = SessionConfig()
        cfg.mode = .dryRun
        cfg.captureEnabled = false
        let s = ClientSession(config: cfg)
        let task = s.connection.session.webSocketTask(with: URL(string: "ws://127.0.0.1:1")!)
        s.connection.urlSession(s.connection.session, webSocketTask: task, didOpenWithProtocol: nil)
        #expect(s.connection.isOpen)
        let first = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 200, heightPt: 200, scale: 1)
        s.sendFrame(CapturedFrame(jpeg: Data(), seq: 1, ts: 0.0, width: 200, height: 200, display: first,
                                  changedRect: [0, 0, 200, 200], changedRegions: [[0, 0, 200, 200]]))
        let (w, h, display, regions) = second
        let rect = regions[0]
        s.sendFrame(CapturedFrame(jpeg: Data(), seq: 2, ts: 1.0, width: w, height: h, display: display,
                                  changedRect: rect, changedRegions: regions))
        return s
    }

    @MainActor @Test func shrinkingTheCropMakesAnOldTargetStale() throws {
        let cropped = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 100, heightPt: 100, scale: 1)
        let s = try recordMappingChange(second: (100, 100, cropped, [[0, 0, 40, 40]]))
        #expect(s.latest == Mapping(shotW: 100, shotH: 100, display: cropped))
        #expect(s.history.entries.last?.changedRegions == nil)
        #expect(s.history.isStale(seq: 1, now: 3.0, point: (150, 150)))
    }

    @MainActor @Test func movingTheDisplayWithTheSameSizeMakesAnOldTargetStale() throws {
        let moved = DisplayGeometry(id: 1, x: 600, y: 0, widthPt: 200, heightPt: 200, scale: 1)
        let s = try recordMappingChange(second: (200, 200, moved, [[0, 0, 40, 40]]))
        #expect(s.latest == Mapping(shotW: 200, shotH: 200, display: moved))
        #expect(s.history.entries.last?.changedRegions == nil)
        #expect(s.history.isStale(seq: 1, now: 3.0, point: (150, 150)))
    }

    @MainActor @Test func staleRefusalLogsOnlyAgeAndTarget() throws {
        var cfg = SessionConfig()
        cfg.mode = .dryRun
        cfg.captureEnabled = false
        let s = ClientSession(config: cfg)
        let display = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 1512, heightPt: 982, scale: 1)
        let m = Mapping(shotW: 1512, shotH: 982, display: display)
        s.frames[1] = m
        s.latest = m
        let base = s.clock.now() - 2.0
        s.history.record(seq: 1, ts: base, changedRegions: [[0, 0, 1512, 982]])
        s.history.record(seq: 2, ts: base + 1.0, changedRegions: [[880, 480, 40, 40]])
        var logged = [String](), errors = [String?]()
        s.events.log = { logged.append($0) }
        s.events.commandDone = { _, out in errors.append(out.error) }
        s.queue = [WireCommand(cmdID: "c1", line: "click 900 500", frameSeq: 1, mode: "dry-run")]
        s.pump()
        #expect(errors == ["stale_target"])
        #expect(logged.count == 1)
        let line = try #require(logged.first)
        #expect(line.range(of: #"^cmd c1: stale_target \(frame age [0-9]+ ms, target \(900, 500\)\)$"#,
                           options: .regularExpression) != nil)
    }
}
