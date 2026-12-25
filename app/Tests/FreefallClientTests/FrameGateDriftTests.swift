import Testing
@testable import FreefallClient

struct FrameGateDriftTests {
    @Test func reportsGradualChangesAgainstTheLastChangedFrame() {
        var gate = FrameGate(threshold: 6)
        var grid = [UInt8](repeating: 80, count: FrameGate.cols * FrameGate.rows)
        let changedCell = 10 * FrameGate.cols + 9
        #expect(gate.feed(grid, width: 1280, height: 800) == [0, 0, 1280, 800])

        grid[changedCell] = 84
        #expect(gate.feed(grid, width: 1280, height: 800) == nil)
        grid[changedCell] = 88
        #expect(gate.feed(grid, width: 1280, height: 800) == [45, 50, 5, 5])
        #expect(gate.feed(grid, width: 1280, height: 800) == nil)
    }

    @Test func reportsGradualChangesAtTheTargetDespiteDistantNoise() {
        var gate = FrameGate(threshold: 6)
        let cols = FrameGate.cols
        var grid = [UInt8](repeating: 80, count: cols * FrameGate.rows)
        let targetCell = 80 * cols + 128  // frame rect [640, 400, 5, 5]
        let noiseCell = 2 * cols + 250  // far top-right corner
        #expect(gate.feed(grid, width: 1280, height: 800) == [0, 0, 1280, 800])

        // Each step at the target is below the threshold; a distant corner
        // changing every frame must not absorb the target's drift.
        grid[targetCell] = 84
        grid[noiseCell] = 200
        #expect(gate.feed(grid, width: 1280, height: 800) != nil)
        let noiseRegions = gate.regions ?? []
        #expect(!noiseRegions.contains { r in
            r.count == 4 && r[0] <= 640 && r[0] + r[2] >= 645 && r[1] <= 400 && r[1] + r[3] >= 405
        })

        grid[targetCell] = 88
        grid[noiseCell] = 120
        #expect(gate.feed(grid, width: 1280, height: 800) != nil)
        let regions = gate.regions ?? []
        #expect(regions.contains([640, 400, 5, 5]))
        #expect(gate.feed(grid, width: 1280, height: 800) == nil)
    }

    @Test func sentHeartbeatExtendsBoundsSoAReversalIsReported() {
        var gate = FrameGate(threshold: 6)
        let cols = FrameGate.cols
        var grid = [UInt8](repeating: 80, count: cols * FrameGate.rows)
        let targetCell = 80 * cols + 128  // frame rect [640, 400, 5, 5]
        #expect(gate.feed(grid, width: 1280, height: 800) == [0, 0, 1280, 800])

        // A heartbeat carrying a sub-threshold move: no region, but sent.
        grid[targetCell] = 86
        #expect(gate.feed(grid, width: 1280, height: 800, commit: false) == nil)
        gate.commit(grid)
        #expect(gate.low?[targetCell] == 80 && gate.high?[targetCell] == 86)

        grid[targetCell] = 74
        #expect(gate.feed(grid, width: 1280, height: 800) == [640, 400, 5, 5])
    }

    @Test func gridsOfAnotherShapeAreAFullChange() {
        var gate = FrameGate()
        var grid = [UInt8](repeating: 80, count: 100)  // equal lengths, not cols * rows
        #expect(gate.feed(grid, width: 1280, height: 800) == [0, 0, 1280, 800])
        grid[50] = 200
        #expect(gate.feed(grid, width: 1280, height: 800) == [0, 0, 1280, 800])
        #expect(gate.regions == [[0, 0, 1280, 800]])
    }
}
