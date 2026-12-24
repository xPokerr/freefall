import CoreGraphics
import Foundation

/// Cheap change detection for screen frames: a dense 256 x 160 luma sample
/// grid per frame (one point every ~5 px of a 1280 px frame); a frame counts
/// as changed when any point moves by more than `threshold`. Returns the
/// changed region in frame pixels. Pure, unit tested.
///
/// The grid used to be 32 x 20 with four points per cell, which missed small
/// changes such as a few typed characters or a label update. ScreenCaptureKit
/// then stops delivering frames for the idle screen, so the brain planned and
/// verified on a frame from before the action until something else moved.
public struct FrameGate {
    public static let cols = 256, rows = 160
    public var threshold: Int
    public private(set) var last: [UInt8]?
    /// Separate changed rects `[x, y, w, h]` of the last non-nil `feed` result
    /// (nil after an unchanged feed). `feed` still returns their bounding box.
    public private(set) var regions: [[Int]]?

    public init(threshold: Int = 6) { self.threshold = threshold }

    /// Sample a luma grid from 32-bit BGRA (or RGBA) pixels.
    public static func grid(bytes: UnsafeRawPointer, width: Int, height: Int, bytesPerRow: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: cols * rows)
        let p = bytes.assumingMemoryBound(to: UInt8.self)
        // Sample at cell centers so a cell's point is not always its first pixel.
        let xs = (0..<cols).map { min(width - 1, ($0 * width + width / 2) / cols) * 4 }
        for r in 0..<rows {
            let row = p + min(height - 1, (r * height + height / 2) / rows) * bytesPerRow
            for c in 0..<cols {
                let o = xs[c]
                out[r * cols + c] = UInt8((Int(row[o]) * 29 + Int(row[o + 1]) * 150 + Int(row[o + 2]) * 77) >> 8)
            }
        }
        return out
    }

    /// Feed a grid; returns nil when unchanged, else the changed rect
    /// `[x, y, w, h]` in a `width` x `height` frame. With `commit` false the
    /// baseline is left alone until `commit` is called (a dropped frame).
    public mutating func feed(_ grid: [UInt8], width: Int, height: Int, commit: Bool = true) -> [Int]? {
        guard grid.count == Self.cols * Self.rows, let prev = last, prev.count == grid.count else {
            let rect = [0, 0, width, height]
            if commit { last = grid }
            regions = [rect]
            return rect
        }
        var mask = [Bool](repeating: false, count: grid.count)
        var minC = Int.max, minR = Int.max, maxC = -1, maxR = -1
        for i in 0..<grid.count where abs(Int(grid[i]) - Int(prev[i])) > threshold {
            mask[i] = true
            let r = i / Self.cols, c = i % Self.cols
            minC = min(minC, c); maxC = max(maxC, c); minR = min(minR, r); maxR = max(maxR, r)
        }
        guard maxC >= 0 else {
            regions = nil
            return nil
        }
        let cw = Double(width) / Double(Self.cols), rh = Double(height) / Double(Self.rows)
        func rect(_ minC: Int, _ minR: Int, _ maxC: Int, _ maxR: Int) -> [Int] {
            let x = Int(Double(minC) * cw), y = Int(Double(minR) * rh)
            return [x, y, Int(Double(maxC + 1) * cw) - x, Int(Double(maxR + 1) * rh) - y]
        }
        let bounds = rect(minC, minR, maxC, maxR)
        // Advance the baseline only where a change was reported, so
        // sub-threshold drift elsewhere keeps accumulating across sends.
        if commit { self.commit(grid) }
        // Separate 8-connected pieces so a clock and a spinner in opposite
        // corners do not claim the whole screen changed.
        var found: [[Int]] = []
        var stack: [Int] = []
        let maxRegions = 256
        for i in 0..<mask.count where mask[i] {
            mask[i] = false
            stack.append(i)
            var c0 = Self.cols, r0 = Self.rows, c1 = -1, r1 = -1
            while let j = stack.popLast() {
                let r = j / Self.cols, c = j % Self.cols
                c0 = min(c0, c); c1 = max(c1, c); r0 = min(r0, r); r1 = max(r1, r)
                for dr in -1...1 {
                    let nr = r + dr
                    guard nr >= 0 && nr < Self.rows else { continue }
                    for dc in -1...1 where dr != 0 || dc != 0 {
                        let nc = c + dc
                        guard nc >= 0 && nc < Self.cols else { continue }
                        let k = nr * Self.cols + nc
                        if mask[k] { mask[k] = false; stack.append(k) }
                    }
                }
            }
            found.append(rect(c0, r0, c1, r1))
            // shortcut: more than 256 scattered pieces fall back to their bounding box (can over-reject); raise if real screens hit it.
            if found.count > maxRegions {
                found = [bounds]
                break
            }
        }
        regions = found
        return bounds
    }

    /// Advance the baseline for cells whose change was reported, after the
    /// frame was actually sent.
    public mutating func commit(_ grid: [UInt8]) {
        guard grid.count == Self.cols * Self.rows, var base = last, base.count == grid.count else {
            last = grid
            return
        }
        for i in 0..<grid.count where abs(Int(grid[i]) - Int(base[i])) > threshold {
            base[i] = grid[i]
        }
        last = base
    }

    public mutating func reset() {
        last = nil
        regions = nil
    }
}
