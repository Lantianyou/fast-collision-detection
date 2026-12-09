// Canonical Suite v3 benchmark scenes (12 dynamic over-time trajectories).
//
// SINGLE SOURCE OF TRUTH for the Apple Metal side of the benchmark. Every Metal consumer uses
// this file instead of carrying its own copy of the scene generators:
//
//   * Sources/fcd-bench/main.swift         (Metal scoreboard harness, same SwiftPM target)
//   * baselines/metal_rt/MetalRtBaseline.swift   (compiled together by baselines/metal_rt/run_metal_rt.sh)
//   * baselines/bvtt_front/BvttFrontBaseline.swift (compiled together by baselines/bvtt_front/run_bvtt_front.sh)
//
// The CUDA harness mirrors these scenes in bench/scenes.hpp (which the GIPC reference baseline and
// python/bench_warp.py also consume). Keep the two mirrors 1:1 when editing a scene: the trajectory
// formulas, the LCG constants and the shuffle order below are the contract, not the formatting.
//
// Foundation-only on purpose: the reference baselines compile this file standalone with
// `swiftc -parse-as-library`, without the FastCollision module.

import Foundation

struct Scenario {
    let name: String
    let restPos: [Float]
    let faces: [UInt32]
    let queryRadius: Float
    let steps: Int
    let evalSteps: [Int]
    let makeFrame: (Int) -> [Float]
}

func makeTwoLayerCloth(gridN: Int, size: Float = 0.6, gap: Float = 0.0045) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    let vertsPerLayer = gridN * gridN
    pos.reserveCapacity(vertsPerLayer * 2 * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 4 * 3)

    for layer in 0..<2 {
        let yBase = Float(layer) * gap
        for j in 0..<gridN {
            for i in 0..<gridN {
                let u = Float(i) / Float(gridN - 1) - 0.5
                let v = Float(j) / Float(gridN - 1) - 0.5
                pos.append(u * size)
                pos.append(yBase)
                pos.append(v * size)
            }
        }
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i)
                let b = a + 1
                let c = a + UInt32(gridN)
                let d = c + 1
                faces.append(contentsOf: [a, c, b, b, c, d])
            }
        }
    }
    return (pos, faces)
}

func makeSingleLayerCloth(gridN: Int, size: Float = 0.6) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    pos.reserveCapacity(gridN * gridN * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 2 * 3)
    for j in 0..<gridN {
        for i in 0..<gridN {
            let u = Float(i) / Float(gridN - 1) - 0.5
            let v = Float(j) / Float(gridN - 1) - 0.5
            pos.append(u * size)
            pos.append(0.0)
            pos.append(v * size)
        }
    }
    for j in 0..<(gridN - 1) {
        for i in 0..<(gridN - 1) {
            let a = UInt32(j * gridN + i)
            let b = a + 1
            let c = a + UInt32(gridN)
            let d = c + 1
            faces.append(contentsOf: [a, c, b, b, c, d])
        }
    }
    return (pos, faces)
}

func makeScenarios() -> [Scenario] {
    let dt: Float = 1.0 / 300.0

    // S1: 8K Two-Layer Shear
    let (r8, f8) = makeTwoLayerCloth(gridN: 64, size: 0.6, gap: 0.0045)
    let s1 = Scenario(
        name: "8K Two-Layer Shear",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r8[v * 3], z = r8[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r8[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    // S2: 8K Folding Impact (top layer drops from 1.6 cm down onto bottom layer)
    let s2 = Scenario(
        name: "8K Folding Impact",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [18, 22, 26, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        let drop = max(0.0, 0.016 - 0.35 * t)
        for idx in 0..<n {
            let v = n + idx
            let x = r8[v * 3], z = r8[v * 3 + 2]
            out[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022 * sin(14.0 * x + 22.0 * t) * cos(10.0 * z)
        }
        return out
    }

    // S3: 8K Single-Layer Self-Fold (sharp 2.2mm U-crease testing 1-ring exclusion & crease guard)
    let (rFold, fFold) = makeSingleLayerCloth(gridN: 90, size: 0.6)
    let s3 = Scenario(
        name: "8K Single-Layer Fold",
        restPos: rFold, faces: fFold, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rFold
        let t = Float(step) * dt
        let vCnt = 90 * 90
        let bendR: Float = 0.0022
        let slide = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold[v * 3]
            let z = rFold[v * 3 + 2]
            if x < -bendR {
                out[v * 3 + 0] = -x - bendR
                out[v * 3 + 1] = 0.0
            } else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3 + 0] = -sin(ang) * bendR
                out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3 + 0] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            out[v * 3 + 2] = z
        }
        return out
    }

    // S4: 8K Rotated High-Speed Crossing (adversarial: 45-deg tilted, smaller scale & qR=0.005, faster shear!)
    let (rRotBase, fRot) = makeTwoLayerCloth(gridN: 64, size: 0.42, gap: 0.0032)
    let cosA: Float = 0.70710678, sinA: Float = 0.70710678
    let cosB: Float = 0.86602540, sinB: Float = 0.5
    func rotPoint(_ x: Float, _ y: Float, _ z: Float) -> (Float, Float, Float) {
        // Rotate 45 deg around Z, then 30 deg around X -> fully non-axis-aligned!
        let x1 = x * cosA - y * sinA
        let y1 = x * sinA + y * cosA
        let y2 = y1 * cosB - z * sinB
        let z2 = y1 * sinB + z * cosB
        return (x1, y2, z2)
    }
    var rRot = rRotBase
    for v in 0..<(rRotBase.count / 3) {
        let p = rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2])
        rRot[v * 3] = p.0; rRot[v * 3 + 1] = p.1; rRot[v * 3 + 2] = p.2
    }
    let s4 = Scenario(
        name: "8K Rotated Crossing",
        restPos: rRot, faces: fRot, queryRadius: 0.0050, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rRot
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let bx = rRotBase[v * 3], by = rRotBase[v * 3 + 1], bz = rRotBase[v * 3 + 2]
                let lx = bx + sign * 0.24 * t
                let ly = by + 0.0022 * sin(18.0 * bx + 26.0 * t * sign) * cos(14.0 * bz)
                let lz = bz - sign * 0.16 * t
                let p = rotPoint(lx, ly, lz)
                out[v * 3] = p.0; out[v * 3 + 1] = p.1; out[v * 3 + 2] = p.2
            }
        }
        return out
    }

    // S5: 32K Two-Layer Shear (large-mesh GPU bandwidth & scaling test)
    let (r32, f32) = makeTwoLayerCloth(gridN: 128, size: 0.6, gap: 0.0045)
    let s5 = Scenario(
        name: "32K Two-Layer Shear",
        restPos: r32, faces: f32, queryRadius: 0.0075, steps: 25, evalSteps: [15, 20, 24]
    ) { step in
        var out = r32
        let t = Float(step) * dt
        let n = 128 * 128
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r32[v * 3], z = r32[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r32[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    // S6: 32K Single-Layer Fold (high-res single-component self-fold & sharp crease test)
    let (rFold32, fFold32) = makeSingleLayerCloth(gridN: 180, size: 0.6)
    let s6 = Scenario(
        name: "32K Single-Layer Fold",
        restPos: rFold32, faces: fFold32, queryRadius: 0.0075, steps: 25, evalSteps: [15, 20, 24]
    ) { step in
        var out = rFold32
        let t = Float(step) * dt
        let vCnt = 180 * 180
        let bendR: Float = 0.0022
        let slide = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold32[v * 3]
            let z = rFold32[v * 3 + 2]
            if x < -bendR {
                out[v * 3 + 0] = -x - bendR
                out[v * 3 + 1] = 0.0
            } else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3 + 0] = -sin(ang) * bendR
                out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3 + 0] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            out[v * 3 + 2] = z
        }
        return out
    }

    // S7: 8K Tight Twist (multi-layer pleated wringing — dense bucket pileup & heavy EE scissoring)
    let s7 = Scenario(
        name: "8K Tight Twist",
        restPos: rFold, faces: fFold, queryRadius: 0.0075, steps: 30, evalSteps: [18, 22, 26, 29]
    ) { step in
        var out = rFold
        let t = Float(step) * dt
        let vCnt = 90 * 90
        let twistRate: Float = 14.0 * t // ramps up to ~1.4 rad twist across length
        for v in 0..<vCnt {
            let x = rFold[v * 3]       // [-0.3, 0.3]
            let z = rFold[v * 3 + 2]   // [-0.3, 0.3]
            // 4-pleat accordion folding in X so 4 layers stack ~3.8mm apart in Y
            let u = (x + 0.3) / 0.15   // [0, 4]
            let pleat = min(3, max(0, Int(floor(u))))
            let frac = u - Float(pleat)
            let localX = ((pleat & 1) == 0 ? (frac - 0.5) : (0.5 - frac)) * 0.14
            let localY = (Float(pleat) - 1.5) * 0.0038 + 0.0012 * sin(20.0 * z + 15.0 * t)
            // Twist around Z axis + gentle radial wringing pinch
            let ang = twistRate * (z / 0.3)
            let c = cos(ang), s = sin(ang)
            let pinch = 1.0 - 0.18 * (1.0 - (z / 0.3) * (z / 0.3)) * min(1.0, t * 10.0)
            let rx = (c * localX - s * localY) * pinch
            let ry = (s * localX + c * localY) * pinch
            out[v * 3 + 0] = rx
            out[v * 3 + 1] = ry
            out[v * 3 + 2] = z
        }
        return out
    }

    // S8: 8K Fast Flick (high relative speed v*dt > queryRadius — stresses temporal tracking & amortized BVH8)
    let s8 = Scenario(
        name: "8K Fast Flick",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r8[v * 3], z = r8[v * 3 + 2]
                // Relative speed ~2.4 m/s -> 0.008m/substep (> 0.0075m queryRadius)
                out[v * 3 + 0] = x + sign * 1.2 * t
                out[v * 3 + 1] = r8[v * 3 + 1] + 0.0030 * sin(16.0 * x + 65.0 * t * sign) * cos(12.0 * z)
                out[v * 3 + 2] = z + sign * 0.45 * sin(28.0 * t)
            }
        }
        return out
    }

    // S9: Coarse X-Crossing (avgEdgeLen ~3.5x queryRadius, 45-deg rotated layers — stresses mid-edge EE discovery)
    let (rCoarse, fCoarse) = makeTwoLayerCloth(gridN: 24, size: 0.6, gap: 0.0035)
    let s9 = Scenario(
        name: "Coarse X-Crossing",
        restPos: rCoarse, faces: fCoarse, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rCoarse
        let t = Float(step) * dt
        let n = 24 * 24
        let c45: Float = 0.70710678, s45: Float = 0.70710678
        for layer in 0..<2 {
            for idx in 0..<n {
                let v = layer * n + idx
                let x = rCoarse[v * 3], z = rCoarse[v * 3 + 2]
                if layer == 0 {
                    out[v * 3 + 0] = x + 0.18 * t
                    out[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016 * sin(10.0 * x + 16.0 * t)
                    out[v * 3 + 2] = z
                } else {
                    let rx = c45 * x - s45 * z
                    let rz = s45 * x + c45 * z
                    out[v * 3 + 0] = rx - 0.18 * t
                    out[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016 * cos(10.0 * rz - 16.0 * t)
                    out[v * 3 + 2] = rz
                }
            }
        }
        return out
    }

    // Deterministic LCG helper (identical across Swift & C++ for 1:1 Suite v3 parity)
    func nextRand(_ state: inout UInt64) -> UInt32 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return UInt32(truncatingIfNeeded: state >> 32)
    }
    func nextFloat(_ state: inout UInt64) -> Float {
        return Float(nextRand(&state) >> 8) / Float(1 << 24)
    }

    // Equilateral-ish staggered sheet with interior vertex jitter + random quad diagonal flips
    // (produces irregular valences 4..9 while keeping well-conditioned triangles).
    func makeUnstructuredSheet(nx: Int, nz: Int, size: Float, yBase: Float, seed: UInt64) -> ([Float], [UInt32]) {
        var rng = seed
        var pos = [Float]()
        var faces = [UInt32]()
        pos.reserveCapacity(nx * nz * 3)
        faces.reserveCapacity((nx - 1) * (nz - 1) * 6)
        let dx = size / Float(nx - 1)
        let dz = size / Float(nz - 1)
        for j in 0..<nz {
            let stagger: Float = ((j & 1) == 1) ? 0.5 * dx : 0.0
            for i in 0..<nx {
                var x = (Float(i) / Float(nx - 1) - 0.5) * size + stagger
                var z = (Float(j) / Float(nz - 1) - 0.5) * size
                if i > 0 && i < nx - 1 && j > 0 && j < nz - 1 {
                    x += (nextFloat(&rng) - 0.5) * 0.44 * dx
                    z += (nextFloat(&rng) - 0.5) * 0.44 * dz
                }
                pos.append(x); pos.append(yBase); pos.append(z)
            }
        }
        for j in 0..<(nz - 1) {
            for i in 0..<(nx - 1) {
                let a = UInt32(j * nx + i)
                let b = a + 1
                let c = a + UInt32(nx)
                let d = c + 1
                if (nextRand(&rng) & 1) == 0 {
                    faces.append(contentsOf: [a, c, b, b, c, d])
                } else {
                    faces.append(contentsOf: [a, c, d, a, d, b])
                }
            }
        }
        return (pos, faces)
    }

    // Randomly permute both vertex IDs and face IDs (destroys row-major memory coherence).
    func shuffleMesh(pos: [Float], faces: [UInt32], seed: UInt64) -> ([Float], [UInt32], [Int]) {
        var rng = seed
        let vCnt = pos.count / 3
        let fCnt = faces.count / 3
        var vPerm = Array(0..<vCnt)
        for i in stride(from: vCnt - 1, through: 1, by: -1) {
            let j = Int(nextRand(&rng) % UInt32(i + 1))
            vPerm.swapAt(i, j)
        }
        var oldToNew = [Int](repeating: 0, count: vCnt)
        var newPos = [Float](repeating: 0, count: pos.count)
        for newId in 0..<vCnt {
            let oldId = vPerm[newId]
            oldToNew[oldId] = newId
            newPos[newId * 3 + 0] = pos[oldId * 3 + 0]
            newPos[newId * 3 + 1] = pos[oldId * 3 + 1]
            newPos[newId * 3 + 2] = pos[oldId * 3 + 2]
        }
        var fPerm = Array(0..<fCnt)
        for i in stride(from: fCnt - 1, through: 1, by: -1) {
            let j = Int(nextRand(&rng) % UInt32(i + 1))
            fPerm.swapAt(i, j)
        }
        var newFaces = [UInt32](repeating: 0, count: faces.count)
        for newF in 0..<fCnt {
            let oldF = fPerm[newF]
            newFaces[newF * 3 + 0] = UInt32(oldToNew[Int(faces[oldF * 3 + 0])])
            newFaces[newF * 3 + 1] = UInt32(oldToNew[Int(faces[oldF * 3 + 1])])
            newFaces[newF * 3 + 2] = UInt32(oldToNew[Int(faces[oldF * 3 + 2])])
        }
        return (newPos, newFaces, vPerm)
    }

    // S10: 10K Unstructured Fold (equilateral-ish jittered + random diagonal flips + shuffled vertex/face IDs)
    let (rU10Raw, fU10Raw) = makeUnstructuredSheet(nx: 100, nz: 100, size: 0.6, yBase: 0.0, seed: 0x51A0_0010)
    let (rU10, fU10, _) = shuffleMesh(pos: rU10Raw, faces: fU10Raw, seed: 0x51A0_1010)
    let s10 = Scenario(
        name: "10K Unstructured Fold",
        restPos: rU10, faces: fU10, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rU10
        let t = Float(step) * dt
        let vCnt = rU10.count / 3
        let bendR: Float = 0.0024
        let slide: Float = 0.07 * sin(11.0 * t)
        for v in 0..<vCnt {
            let x = rU10[v * 3], z = rU10[v * 3 + 2]
            if x < -bendR {
                out[v * 3 + 0] = -x - bendR
                out[v * 3 + 1] = 0.0010 * sin(12.0 * x - 14.0 * t) * cos(9.0 * z)
            } else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3 + 0] = -sin(ang) * bendR
                out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3 + 0] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0020 * sin(15.0 * x + 18.0 * t) * cos(11.0 * z)
            }
            out[v * 3 + 2] = z + 0.015 * sin(8.0 * t)
        }
        return out
    }

    // S11: 12K Irregular Sleeve (3D closed cylindrical shell, equilateral-ish irregular + shuffled IDs, radial collapse + twist)
    let sleeveNPhi = 120, sleeveNZ = 100
    let (rSleeveRaw, fSleeveRaw, sleeveTheta, sleeveZ): ([Float], [UInt32], [Float], [Float]) = {
        var rng: UInt64 = 0x51A0_0011
        let radius: Float = 0.055
        let length: Float = 0.42
        let dPhi = 2.0 * Float.pi / Float(sleeveNPhi)
        let dZ = length / Float(sleeveNZ - 1)
        var pos = [Float](); pos.reserveCapacity(sleeveNPhi * sleeveNZ * 3)
        var thetas = [Float](); thetas.reserveCapacity(sleeveNPhi * sleeveNZ)
        var zs = [Float](); zs.reserveCapacity(sleeveNPhi * sleeveNZ)
        for j in 0..<sleeveNZ {
            let stagger: Float = ((j & 1) == 1) ? 0.5 * dPhi : 0.0
            for i in 0..<sleeveNPhi {
                var phi = Float(i) * dPhi + stagger
                var z = (Float(j) / Float(sleeveNZ - 1) - 0.5) * length
                if j > 0 && j < sleeveNZ - 1 {
                    phi += (nextFloat(&rng) - 0.5) * 0.40 * dPhi
                    z += (nextFloat(&rng) - 0.5) * 0.40 * dZ
                }
                thetas.append(phi); zs.append(z)
                pos.append(radius * cos(phi)); pos.append(radius * sin(phi)); pos.append(z)
            }
        }
        var faces = [UInt32](); faces.reserveCapacity(sleeveNPhi * (sleeveNZ - 1) * 6)
        for j in 0..<(sleeveNZ - 1) {
            for i in 0..<sleeveNPhi {
                let iNext = (i + 1) % sleeveNPhi
                let a = UInt32(j * sleeveNPhi + i)
                let b = UInt32(j * sleeveNPhi + iNext)
                let c = UInt32((j + 1) * sleeveNPhi + i)
                let d = UInt32((j + 1) * sleeveNPhi + iNext)
                if (nextRand(&rng) & 1) == 0 {
                    faces.append(contentsOf: [a, c, b, b, c, d])
                } else {
                    faces.append(contentsOf: [a, c, d, a, d, b])
                }
            }
        }
        return (pos, faces, thetas, zs)
    }()
    let (rSleeve, fSleeve, sleevePerm) = shuffleMesh(pos: rSleeveRaw, faces: fSleeveRaw, seed: 0x51A0_1011)
    let s11 = Scenario(
        name: "12K Irregular Sleeve",
        restPos: rSleeve, faces: fSleeve, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rSleeve
        let t = Float(step) * dt
        let vCnt = rSleeve.count / 3
        let collapse = min(1.0, t * 12.0)
        for newV in 0..<vCnt {
            let oldV = sleevePerm[newV]
            let phi0 = sleeveTheta[oldV]
            let z0 = sleeveZ[oldV]
            let zNorm = z0 / 0.21
            // Radial 2-lobe pinch + twist + axial accordion ripples -> 3D multi-directional self-contact
            let phi = phi0 + 5.5 * t * zNorm
            let env = 1.0 - 0.65 * zNorm * zNorm
            let pinchX = 1.0 - 0.92 * collapse * env
            let pinchY = 1.0 + 0.35 * collapse * env
            let ripple = 0.0028 * sin(24.0 * z0 + 18.0 * t) * cos(3.0 * phi0)
            let rx = (0.055 * cos(phi0) * pinchX) + ripple * cos(phi0)
            let ry = (0.055 * sin(phi0) * pinchY) + ripple * sin(phi0)
            let c = cos(phi - phi0), s = sin(phi - phi0)
            out[newV * 3 + 0] = c * rx - s * ry
            out[newV * 3 + 1] = s * rx + c * ry
            out[newV * 3 + 2] = z0 * (1.0 - 0.18 * collapse) + 0.003 * sin(2.0 * phi0 + 10.0 * t)
        }
        return out
    }

    // S12: Coarse-on-Fine Contact (heterogeneous multi-scale unstructured mesh: coarse 28x28 vs fine 90x90, shuffled IDs)
    let (rCoarseL0, fCoarseL0) = makeUnstructuredSheet(nx: 28, nz: 28, size: 0.6, yBase: 0.0, seed: 0x51A0_0012)
    let (rFineL1, fFineL1) = makeUnstructuredSheet(nx: 90, nz: 90, size: 0.6, yBase: 0.0038, seed: 0x51A0_0013)
    let coarseVertCount = rCoarseL0.count / 3
    var rMixedRaw = rCoarseL0
    rMixedRaw.append(contentsOf: rFineL1)
    var fMixedRaw = fCoarseL0
    fMixedRaw.reserveCapacity(fCoarseL0.count + fFineL1.count)
    for idx in fFineL1 { fMixedRaw.append(idx + UInt32(coarseVertCount)) }
    let (rMixed, fMixed, mixedPerm) = shuffleMesh(pos: rMixedRaw, faces: fMixedRaw, seed: 0x51A0_1012)
    let s12 = Scenario(
        name: "Coarse-on-Fine Contact",
        restPos: rMixed, faces: fMixed, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rMixed
        let t = Float(step) * dt
        let vCnt = rMixed.count / 3
        for newV in 0..<vCnt {
            let oldV = mixedPerm[newV]
            let sign: Float = (oldV < coarseVertCount) ? 1.0 : -1.0
            let x = rMixed[newV * 3], z = rMixed[newV * 3 + 2]
            out[newV * 3 + 0] = x + sign * 0.16 * t
            out[newV * 3 + 1] = rMixed[newV * 3 + 1] + 0.0024 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
            out[newV * 3 + 2] = z + sign * 0.09 * sin(7.0 * t)
        }
        return out
    }

    return [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12]
}
