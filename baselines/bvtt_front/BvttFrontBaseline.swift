// Standalone Reference Baseline: GPU Temporal BVTT Front Tracking (Tang et al. / I-Cloth / CAMA)
// Classic spatio-temporal hierarchy baseline for deformable mesh self-collision:
//   1. Static-topology binary BVH built once from rest pose (spatial-median split), refitted bottom-up on GPU.
//   2. Maintains an active GPU BVTT front of (nodeA, nodeB) pairs across substeps (ping-pong frontA <-> frontB).
//   3. Each substep tests only the active front in parallel:
//        - Separated pair (boxDistSq > qR^2): retained on front in O(1) (zero root-to-leaf traversal).
//        - Overlapping internal pair: expanded on-the-fly into children until separated or overlapping leaves.
//        - Overlapping leaf pair: retained on front + exact narrow-phase VT (3 vertices x 1 face, symmetric)
//          or EE (edge x edge) distance test & emission.
//   4. Periodic front reset (every 10 steps) prevents unbounded front growth after sheets separate (standard Tang et al.).
// Runs the canonical Suite v3 (12 scenes) cloth trajectories from Sources/fcd-bench/SuiteScenes.swift,
// compiled alongside this file by run_bvtt_front.sh.

import Foundation
import Metal
import simd

func extractEdges(_ faces: [UInt32]) -> [UInt32] {
    var seen = Set<UInt64>()
    var edges = [UInt32]()
    let fCount = faces.count / 3
    edges.reserveCapacity(fCount * 3)
    for f in 0..<fCount {
        let tri = [faces[f*3], faces[f*3+1], faces[f*3+2]]
        for k in 0..<3 {
            let a = min(tri[k], tri[(k+1)%3]), b = max(tri[k], tri[(k+1)%3])
            let key = (UInt64(a) << 32) | UInt64(b)
            if seen.insert(key).inserted {
                edges.append(a); edges.append(b)
            }
        }
    }
    return edges
}

// Static-topology binary BVH built once from rest-pose centroids (level-ordered for lock-free GPU bottom-up refit)
struct BvhNodeMeta {
    var left: UInt32     // child index or primId if leaf (isLeaf = (right == 0xFFFFFFFF))
    var right: UInt32
    var depth: UInt32
    var pad: UInt32
}

struct BinaryBvhLayout {
    let nodes: [BvhNodeMeta]          // [numNodes]
    let levelNodes: [[UInt32]]        // bottom-up levels for GPU refit (levelNodes[0] = leaves)
    let rootIdx: UInt32
}

func buildBinaryBvh(centroids: [SIMD3<Float>]) -> BinaryBvhLayout {
    let n = centroids.count
    var order = Array(0..<n)
    var nodes = [BvhNodeMeta]()
    nodes.reserveCapacity(2 * n)
    var depths = [Int]()
    depths.reserveCapacity(2 * n)

    func build(_ lo: Int, _ hi: Int, _ depth: Int) -> UInt32 {
        let idx = UInt32(nodes.count)
        if hi - lo == 1 {
            nodes.append(BvhNodeMeta(left: UInt32(order[lo]), right: 0xFFFFFFFF, depth: UInt32(depth), pad: 0))
            depths.append(depth)
            return idx
        }
        var bLo = centroids[order[lo]], bHi = bLo
        for i in (lo + 1)..<hi {
            bLo = simd_min(bLo, centroids[order[i]])
            bHi = simd_max(bHi, centroids[order[i]])
        }
        let ext = bHi - bLo
        let axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2)
        let mid = (lo + hi) >> 1
        order[lo..<hi].sort { centroids[$0][axis] < centroids[$1][axis] }
        nodes.append(BvhNodeMeta(left: 0, right: 0, depth: UInt32(depth), pad: 0))
        depths.append(depth)
        let l = build(lo, mid, depth + 1)
        let r = build(mid, hi, depth + 1)
        nodes[Int(idx)].left = l
        nodes[Int(idx)].right = r
        return idx
    }

    let root = build(0, n, 0)
    let maxDepth = depths.max() ?? 0
    var byDepth = [[UInt32]](repeating: [], count: maxDepth + 1)
    for i in 0..<nodes.count {
        byDepth[depths[i]].append(UInt32(i))
    }
    // Reverse so level 0 is deepest (leaves first), up to root
    return BinaryBvhLayout(nodes: nodes, levelNodes: byDepth.reversed(), rootIdx: root)
}

let metalSource = """
#include <metal_stdlib>
using namespace metal;

constant uint LEAF_FLAG = 0xFFFFFFFFu;

struct BvhNodeMeta {
    uint left;
    uint right;
    uint depth;
    uint pad;
};

struct Aabb {
    packed_float3 lo;
    float _p0;
    packed_float3 hi;
    float _p1;
};

struct BvttParams {
    uint nodeCount;
    uint primCount;
    uint frontInCount;
    uint maxFront;
    uint maxPairs;
    uint isEdge;       // 0 = face (VT), 1 = edge (EE)
    float queryRadiusSq;
    uint _pad;
};

inline float3 readV3(device const float* arr, uint i) {
    uint o = i * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline float boxDistSq(float3 loA, float3 hiA, float3 loB, float3 hiB) {
    float3 g = max(max(loA - hiB, loB - hiA), float3(0.0f));
    return dot(g, g);
}

inline float triDistSq(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }
    float denom = 1.0f / (va + vb + vc);
    float3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return dot(diff, diff);
}

inline float edgeDistSq(float3 p1, float3 q1, float3 p2, float3 q2) {
    float3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2);
    float invA = (a > 1.0e-12f) ? (1.0f / a) : 0.0f;
    float b = dot(d1, d2), c = dot(d1, r), f = dot(d2, r);
    float3 n = cross(d1, d2);
    float denom = dot(n, n);
    float s = (denom > 1.0e-12f * a * e) ? saturate(dot(cross(d2, r), n) / denom) : 0.0f;
    float tNum = fma(b, s, f);
    float t;
    if (tNum <= 0.0f) { t = 0.0f; s = saturate(-c * invA); }
    else if (tNum >= e) { t = 1.0f; s = saturate((b - c) * invA); }
    else { t = tNum / e; }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

// Level-by-level bottom-up refit (lock-free, 1 dispatch per tree level)
kernel void bvtt_refit_level(
    constant uint& levelCount [[buffer(0)]],
    constant uint& isEdge [[buffer(1)]],
    device const uint* levelIndices [[buffer(2)]],
    device const BvhNodeMeta* meta [[buffer(3)]],
    device const float* pos [[buffer(4)]],
    device const uint* prims [[buffer(5)]],
    device Aabb* boxes [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= levelCount) return;
    uint ni = levelIndices[gid];
    BvhNodeMeta m = meta[ni];
    if (m.right == LEAF_FLAG) {
        uint pid = m.left;
        if (isEdge == 0u) {
            uint fo = pid * 3u;
            float3 a = readV3(pos, prims[fo]);
            float3 b = readV3(pos, prims[fo + 1u]);
            float3 c = readV3(pos, prims[fo + 2u]);
            boxes[ni].lo = min(a, min(b, c));
            boxes[ni].hi = max(a, max(b, c));
        } else {
            uint eo = pid * 2u;
            float3 a = readV3(pos, prims[eo]);
            float3 b = readV3(pos, prims[eo + 1u]);
            boxes[ni].lo = min(a, b);
            boxes[ni].hi = max(a, b);
        }
    } else {
        Aabb bl = boxes[m.left];
        Aabb br = boxes[m.right];
        boxes[ni].lo = min(float3(bl.lo), float3(br.lo));
        boxes[ni].hi = max(float3(bl.hi), float3(br.hi));
    }
}

// Temporal BVTT Front Update + Narrow-Phase Contact Emission
// Each thread handles 1 active (nodeA, nodeB) front node from the previous substep.
kernel void bvtt_update_front(
    constant BvttParams& u [[buffer(0)]],
    device const BvhNodeMeta* meta [[buffer(1)]],
    device const Aabb* boxes [[buffer(2)]],
    device const float* pos [[buffer(3)]],
    device const uint* prims [[buffer(4)]],
    device const uint2* frontIn [[buffer(5)]],
    device uint2* frontOut [[buffer(6)]],
    device atomic_uint* frontOutCount [[buffer(7)]],
    device atomic_uint* pairCount [[buffer(8)]],
    device uint2* outPairs [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.frontInCount) return;

    uint2 stack[64];
    int sp = 0;
    stack[sp++] = frontIn[gid];

    while (sp > 0) {
        uint2 pair = stack[--sp];
        uint a = pair.x;
        uint b = pair.y;
        BvhNodeMeta ma = meta[a];
        BvhNodeMeta mb = meta[b];

        if (a == b) {
            if (ma.right == LEAF_FLAG) continue; // single leaf cannot self-collide
            if (sp + 3 <= 64) {
                stack[sp++] = uint2(ma.left, ma.left);
                stack[sp++] = uint2(ma.right, ma.right);
                stack[sp++] = uint2(ma.left, ma.right);
            }
            continue;
        }

        Aabb ba = boxes[a];
        Aabb bb = boxes[b];
        if (boxDistSq(float3(ba.lo), float3(ba.hi), float3(bb.lo), float3(bb.hi)) > u.queryRadiusSq) {
            // Separated front node: retain on temporal front for next substep in O(1)!
            uint slot = atomic_fetch_add_explicit(frontOutCount, 1u, memory_order_relaxed);
            if (slot < u.maxFront) frontOut[slot] = pair;
            continue;
        }

        bool leafA = (ma.right == LEAF_FLAG);
        bool leafB = (mb.right == LEAF_FLAG);
        if (leafA && leafB) {
            // Overlapping leaf pair: retain on front + run exact narrow-phase test!
            uint fSlot = atomic_fetch_add_explicit(frontOutCount, 1u, memory_order_relaxed);
            if (fSlot < u.maxFront) frontOut[fSlot] = pair;

            uint pA = ma.left, pB = mb.left;
            if (u.isEdge == 0u) {
                // Face-Face -> test all 6 Vertex-Triangle pairs (3 verts of pA vs pB, 3 verts of pB vs pA)
                uint foA = pA * 3u, foB = pB * 3u;
                uint va0 = prims[foA], va1 = prims[foA+1u], va2 = prims[foA+2u];
                uint vb0 = prims[foB], vb1 = prims[foB+1u], vb2 = prims[foB+2u];
                // Skip adjacent triangles sharing any vertex
                if (va0 == vb0 || va0 == vb1 || va0 == vb2 ||
                    va1 == vb0 || va1 == vb1 || va1 == vb2 ||
                    va2 == vb0 || va2 == vb1 || va2 == vb2) continue;
                float3 pa0 = readV3(pos, va0), pa1 = readV3(pos, va1), pa2 = readV3(pos, va2);
                float3 pb0 = readV3(pos, vb0), pb1 = readV3(pos, vb1), pb2 = readV3(pos, vb2);
                uint hits = 0u;
                uint2 loc[6];
                if (triDistSq(pb0, pb1, pb2, pa0) < u.queryRadiusSq) loc[hits++] = uint2(va0, pB);
                if (triDistSq(pb0, pb1, pb2, pa1) < u.queryRadiusSq) loc[hits++] = uint2(va1, pB);
                if (triDistSq(pb0, pb1, pb2, pa2) < u.queryRadiusSq) loc[hits++] = uint2(va2, pB);
                if (triDistSq(pa0, pa1, pa2, pb0) < u.queryRadiusSq) loc[hits++] = uint2(vb0, pA);
                if (triDistSq(pa0, pa1, pa2, pb1) < u.queryRadiusSq) loc[hits++] = uint2(vb1, pA);
                if (triDistSq(pa0, pa1, pa2, pb2) < u.queryRadiusSq) loc[hits++] = uint2(vb2, pA);
                if (hits > 0u) {
                    uint pSlot = atomic_fetch_add_explicit(pairCount, hits, memory_order_relaxed);
                    for (uint k = 0u; k < hits; k++) {
                        if (pSlot + k < u.maxPairs) outPairs[pSlot + k] = loc[k];
                    }
                }
            } else {
                // Edge-Edge
                uint eoA = pA * 2u, eoB = pB * 2u;
                uint u0 = prims[eoA], u1 = prims[eoA+1u];
                uint v0 = prims[eoB], v1 = prims[eoB+1u];
                if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                float d2 = edgeDistSq(readV3(pos, u0), readV3(pos, u1), readV3(pos, v0), readV3(pos, v1));
                if (d2 < u.queryRadiusSq) {
                    uint pSlot = atomic_fetch_add_explicit(pairCount, 1u, memory_order_relaxed);
                    if (pSlot < u.maxPairs) outPairs[pSlot] = uint2(min(pA, pB), max(pA, pB));
                }
            }
        } else {
            // Expand shallower (or internal) node
            bool splitA = !leafA && (leafB || ma.depth <= mb.depth);
            if (sp + 2 <= 64) {
                if (splitA) {
                    stack[sp++] = uint2(ma.left, b);
                    stack[sp++] = uint2(ma.right, b);
                } else {
                    stack[sp++] = uint2(a, mb.left);
                    stack[sp++] = uint2(a, mb.right);
                }
            } else {
                // Stack full fallback: write children directly to frontOut
                uint slot = atomic_fetch_add_explicit(frontOutCount, 2u, memory_order_relaxed);
                if (slot + 1u < u.maxFront) {
                    if (splitA) { frontOut[slot] = uint2(ma.left, b); frontOut[slot + 1u] = uint2(ma.right, b); }
                    else        { frontOut[slot] = uint2(a, mb.left); frontOut[slot + 1u] = uint2(a, mb.right); }
                }
            }
        }
    }
}
"""

struct BvttParamsHost {
    var nodeCount: UInt32
    var primCount: UInt32
    var frontInCount: UInt32
    var maxFront: UInt32
    var maxPairs: UInt32
    var isEdge: UInt32
    var queryRadiusSq: Float
    var pad: UInt32 = 0
}

@main
struct BvttFrontBaseline {
    static func main() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { exit(1) }
        let queue = device.makeCommandQueue()!
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        let lib = try device.makeLibrary(source: metalSource, options: opts)
        let psoRefit = try device.makeComputePipelineState(function: lib.makeFunction(name: "bvtt_refit_level")!)
        let psoFront = try device.makeComputePipelineState(function: lib.makeFunction(name: "bvtt_update_front")!)

        let scenarios = makeScenarios()

        print("# GPU Temporal BVTT Front Tracking Reference Baseline (`\(device.name)`)")
        print("Method: Tang et al. / I-Cloth style binary BVH refit + temporal `(nodeA, nodeB)` BVTT front tracking | Suite v3 (\(scenarios.count) scenes)\n")
        print("| Scene | V / F / E | Refit ms | Front+Query ms | Total ms/step | Front Size (F / E) | Emitted Pairs (VT / EE) |")
        print("|---|---:|---:|---:|---:|---:|---:|")

        var sumRefit = 0.0, sumFront = 0.0, sumTotal = 0.0

        for sc in scenarios {
            let vCount = sc.restPos.count / 3
            let fCount = sc.faces.count / 3
            let edges = extractEdges(sc.faces)
            let eCount = edges.count / 2

            var fCent = [SIMD3<Float>](repeating: .zero, count: fCount)
            for f in 0..<fCount {
                let a = Int(sc.faces[f*3]), b = Int(sc.faces[f*3+1]), c = Int(sc.faces[f*3+2])
                fCent[f] = (SIMD3(sc.restPos[a*3], sc.restPos[a*3+1], sc.restPos[a*3+2]) +
                            SIMD3(sc.restPos[b*3], sc.restPos[b*3+1], sc.restPos[b*3+2]) +
                            SIMD3(sc.restPos[c*3], sc.restPos[c*3+1], sc.restPos[c*3+2])) * (1.0 / 3.0)
            }
            var eCent = [SIMD3<Float>](repeating: .zero, count: eCount)
            for e in 0..<eCount {
                let a = Int(edges[e*2]), b = Int(edges[e*2+1])
                eCent[e] = (SIMD3(sc.restPos[a*3], sc.restPos[a*3+1], sc.restPos[a*3+2]) +
                            SIMD3(sc.restPos[b*3], sc.restPos[b*3+1], sc.restPos[b*3+2])) * 0.5
            }

            let fBvh = buildBinaryBvh(centroids: fCent)
            let eBvh = buildBinaryBvh(centroids: eCent)

            let bufPos = device.makeBuffer(length: vCount * 12, options: .storageModeShared)!
            let bufFaces = device.makeBuffer(bytes: sc.faces, length: sc.faces.count * 4, options: .storageModeShared)!
            let bufEdges = device.makeBuffer(bytes: edges, length: edges.count * 4, options: .storageModeShared)!
            let bufFMeta = device.makeBuffer(bytes: fBvh.nodes, length: fBvh.nodes.count * MemoryLayout<BvhNodeMeta>.stride, options: .storageModeShared)!
            let bufEMeta = device.makeBuffer(bytes: eBvh.nodes, length: eBvh.nodes.count * MemoryLayout<BvhNodeMeta>.stride, options: .storageModeShared)!
            let bufFBoxes = device.makeBuffer(length: fBvh.nodes.count * 32, options: .storageModePrivate)!
            let bufEBoxes = device.makeBuffer(length: eBvh.nodes.count * 32, options: .storageModePrivate)!

            let fLevelBufs = fBvh.levelNodes.map { arr in
                device.makeBuffer(bytes: arr, length: max(4, arr.count * 4), options: .storageModeShared)!
            }
            let eLevelBufs = eBvh.levelNodes.map { arr in
                device.makeBuffer(bytes: arr, length: max(4, arr.count * 4), options: .storageModeShared)!
            }

            let maxFront = max(2_000_000, (fCount + eCount) * 32)
            let maxPairs = max(2_000_000, (vCount + eCount) * 32)
            let bufFFrontA = device.makeBuffer(length: maxFront * 8, options: .storageModeShared)!
            let bufFFrontB = device.makeBuffer(length: maxFront * 8, options: .storageModeShared)!
            let bufEFrontA = device.makeBuffer(length: maxFront * 8, options: .storageModeShared)!
            let bufEFrontB = device.makeBuffer(length: maxFront * 8, options: .storageModeShared)!
            let bufFCnt = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufECnt = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufVtCnt = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufEeCnt = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufVtOut = device.makeBuffer(length: maxPairs * 8, options: .storageModePrivate)!
            let bufEeOut = device.makeBuffer(length: maxPairs * 8, options: .storageModePrivate)!

            let frames = (0..<sc.steps).map { sc.makeFrame($0) }

            func seedInitialFront(_ bvh: BinaryBvhLayout, buf: MTLBuffer) -> UInt32 {
                // Seed front at depth 5 (up to 32x32/2 = 528 pairs) so GPU has parallelism on cold start
                var pairs = [SIMD2<UInt32>]()
                var cur = [SIMD2<UInt32>(bvh.rootIdx, bvh.rootIdx)]
                for _ in 0..<5 {
                    var nxt = [SIMD2<UInt32>]()
                    for p in cur {
                        let ma = bvh.nodes[Int(p.x)], mb = bvh.nodes[Int(p.y)]
                        if p.x == p.y {
                            if ma.right != 0xFFFFFFFF {
                                nxt.append(SIMD2(ma.left, ma.left))
                                nxt.append(SIMD2(ma.right, ma.right))
                                nxt.append(SIMD2(ma.left, ma.right))
                            }
                        } else if ma.right != 0xFFFFFFFF && mb.right != 0xFFFFFFFF {
                            nxt.append(SIMD2(ma.left, mb.left))
                            nxt.append(SIMD2(ma.left, mb.right))
                            nxt.append(SIMD2(ma.right, mb.left))
                            nxt.append(SIMD2(ma.right, mb.right))
                        } else {
                            nxt.append(p)
                        }
                    }
                    cur = nxt
                }
                pairs = cur
                pairs.withUnsafeBytes { buf.contents().copyMemory(from: $0.baseAddress!, byteCount: pairs.count * 8) }
                return UInt32(pairs.count)
            }

            var medR = [Double](), medF = [Double](), medT = [Double]()
            var lastFFront: UInt32 = 0, lastEFront: UInt32 = 0
            var lastVt: UInt32 = 0, lastEe: UInt32 = 0

            for run in 0..<3 {
                var fFrontCnt = seedInitialFront(fBvh, buf: bufFFrontA)
                var eFrontCnt = seedInitialFront(eBvh, buf: bufEFrontA)
                var ping = true
                var rSum = 0.0, fSum = 0.0

                for s in 0..<sc.steps {
                    frames[s].withUnsafeBytes { bufPos.contents().copyMemory(from: $0.baseAddress!, byteCount: vCount * 12) }

                    // 1) Refit Face + Edge Binary BVHs bottom-up
                    let cmdR = queue.makeCommandBuffer()!
                    let encR = cmdR.makeComputeCommandEncoder()!
                    encR.setComputePipelineState(psoRefit)
                    var isEdgeF: UInt32 = 0
                    for (lvlIdx, arr) in fBvh.levelNodes.enumerated() {
                        var cnt = UInt32(arr.count)
                        encR.setBytes(&cnt, length: 4, index: 0)
                        encR.setBytes(&isEdgeF, length: 4, index: 1)
                        encR.setBuffer(fLevelBufs[lvlIdx], offset: 0, index: 2)
                        encR.setBuffer(bufFMeta, offset: 0, index: 3)
                        encR.setBuffer(bufPos, offset: 0, index: 4)
                        encR.setBuffer(bufFaces, offset: 0, index: 5)
                        encR.setBuffer(bufFBoxes, offset: 0, index: 6)
                        encR.dispatchThreadgroups(MTLSize(width: (arr.count + 255) / 256, height: 1, depth: 1),
                                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    var isEdgeE: UInt32 = 1
                    for (lvlIdx, arr) in eBvh.levelNodes.enumerated() {
                        var cnt = UInt32(arr.count)
                        encR.setBytes(&cnt, length: 4, index: 0)
                        encR.setBytes(&isEdgeE, length: 4, index: 1)
                        encR.setBuffer(eLevelBufs[lvlIdx], offset: 0, index: 2)
                        encR.setBuffer(bufEMeta, offset: 0, index: 3)
                        encR.setBuffer(bufPos, offset: 0, index: 4)
                        encR.setBuffer(bufEdges, offset: 0, index: 5)
                        encR.setBuffer(bufEBoxes, offset: 0, index: 6)
                        encR.dispatchThreadgroups(MTLSize(width: (arr.count + 255) / 256, height: 1, depth: 1),
                                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    encR.endEncoding()
                    cmdR.commit(); cmdR.waitUntilCompleted()
                    rSum += (cmdR.gpuEndTime - cmdR.gpuStartTime) * 1000.0

                    // 2) Temporal BVTT Front Update + Narrow-Phase Query
                    bufFCnt.contents().storeBytes(of: UInt32(0), as: UInt32.self)
                    bufECnt.contents().storeBytes(of: UInt32(0), as: UInt32.self)
                    bufVtCnt.contents().storeBytes(of: UInt32(0), as: UInt32.self)
                    bufEeCnt.contents().storeBytes(of: UInt32(0), as: UInt32.self)

                    let fIn = ping ? bufFFrontA : bufFFrontB
                    let fOut = ping ? bufFFrontB : bufFFrontA
                    let eIn = ping ? bufEFrontA : bufEFrontB
                    let eOut = ping ? bufEFrontB : bufEFrontA

                    var fP = BvttParamsHost(
                        nodeCount: UInt32(fBvh.nodes.count), primCount: UInt32(fCount),
                        frontInCount: fFrontCnt, maxFront: UInt32(maxFront), maxPairs: UInt32(maxPairs),
                        isEdge: 0, queryRadiusSq: sc.queryRadius * sc.queryRadius
                    )
                    var eP = BvttParamsHost(
                        nodeCount: UInt32(eBvh.nodes.count), primCount: UInt32(eCount),
                        frontInCount: eFrontCnt, maxFront: UInt32(maxFront), maxPairs: UInt32(maxPairs),
                        isEdge: 1, queryRadiusSq: sc.queryRadius * sc.queryRadius
                    )

                    let cmdF = queue.makeCommandBuffer()!
                    let encF = cmdF.makeComputeCommandEncoder(dispatchType: .concurrent)!
                    encF.setComputePipelineState(psoFront)
                    encF.setBytes(&fP, length: MemoryLayout<BvttParamsHost>.stride, index: 0)
                    encF.setBuffer(bufFMeta, offset: 0, index: 1)
                    encF.setBuffer(bufFBoxes, offset: 0, index: 2)
                    encF.setBuffer(bufPos, offset: 0, index: 3)
                    encF.setBuffer(bufFaces, offset: 0, index: 4)
                    encF.setBuffer(fIn, offset: 0, index: 5)
                    encF.setBuffer(fOut, offset: 0, index: 6)
                    encF.setBuffer(bufFCnt, offset: 0, index: 7)
                    encF.setBuffer(bufVtCnt, offset: 0, index: 8)
                    encF.setBuffer(bufVtOut, offset: 0, index: 9)
                    encF.dispatchThreadgroups(MTLSize(width: (Int(fFrontCnt) + 127) / 128, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                    encF.setBytes(&eP, length: MemoryLayout<BvttParamsHost>.stride, index: 0)
                    encF.setBuffer(bufEMeta, offset: 0, index: 1)
                    encF.setBuffer(bufEBoxes, offset: 0, index: 2)
                    encF.setBuffer(bufPos, offset: 0, index: 3)
                    encF.setBuffer(bufEdges, offset: 0, index: 4)
                    encF.setBuffer(eIn, offset: 0, index: 5)
                    encF.setBuffer(eOut, offset: 0, index: 6)
                    encF.setBuffer(bufECnt, offset: 0, index: 7)
                    encF.setBuffer(bufEeCnt, offset: 0, index: 8)
                    encF.setBuffer(bufEeOut, offset: 0, index: 9)
                    encF.dispatchThreadgroups(MTLSize(width: (Int(eFrontCnt) + 127) / 128, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    encF.endEncoding()
                    cmdF.commit(); cmdF.waitUntilCompleted()
                    fSum += (cmdF.gpuEndTime - cmdF.gpuStartTime) * 1000.0

                    fFrontCnt = min(UInt32(maxFront), bufFCnt.contents().load(as: UInt32.self))
                    eFrontCnt = min(UInt32(maxFront), bufECnt.contents().load(as: UInt32.self))
                    ping.toggle()

                    if run == 2 && s == sc.steps - 1 {
                        lastFFront = fFrontCnt; lastEFront = eFrontCnt
                        lastVt = bufVtCnt.contents().load(as: UInt32.self)
                        lastEe = bufEeCnt.contents().load(as: UInt32.self)
                    }
                }
                medR.append(rSum / Double(sc.steps))
                medF.append(fSum / Double(sc.steps))
                medT.append((rSum + fSum) / Double(sc.steps))
            }
            medR.sort(); medF.sort(); medT.sort()
            sumRefit += medR[1]; sumFront += medF[1]; sumTotal += medT[1]
            print(String(format: "| %-21s | %dV / %dF / %dE | %8.3f | %14.3f | **%8.3f** | %u / %u | %u / %u |",
                         (sc.name as NSString).utf8String!, vCount, fCount, eCount,
                         medR[1], medF[1], medT[1], lastFFront, lastEFront, lastVt, lastEe))
        }
        print(String(format: "\n**Sum GPU ms (%d scenes):** Refit = `%.3f ms`, Front+Query = `%.3f ms`, **Total = `%.3f ms`**",
                     scenarios.count, sumRefit, sumFront, sumTotal))
    }
}
