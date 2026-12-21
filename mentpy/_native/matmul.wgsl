// Copyright 2026 Luis Mantilla
// Licensed under the Apache License, Version 2.0.
// Row-major complex matrices. Bits 0 and 1 request the left and right adjoints.
struct Shape { m: u32, k: u32, n: u32, flags: u32 }
@group(0) @binding(0) var<storage, read> a: array<vec2f>;
@group(0) @binding(1) var<storage, read> b: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2f>;
@group(0) @binding(3) var<uniform> shape: Shape;

var<workgroup> left: array<vec2f, 64>;
var<workgroup> right: array<vec2f, 64>;

@compute @workgroup_size(8, 8)
fn multiply(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let row = id.y;
    let col = id.x;
    let x = lane % 8u;
    let y = lane / 8u;
    let m = shape.m;
    let k = shape.k;
    let n = shape.n;
    let ah = (shape.flags & 1u) != 0u;
    let bh = (shape.flags & 2u) != 0u;
    var z = vec2f(0.);
    for (var p = 0u; p < k; p += 8u) {
        left[lane] = vec2f(0.);
        right[lane] = vec2f(0.);
        if (row < m && p + x < k) {
            let i = select(row * k + p + x, (p + x) * m + row, ah);
            let v = a[id.z * m * k + i];
            left[lane] = vec2f(v.x, select(v.y, -v.y, ah));
        }
        if (col < n && p + y < k) {
            let j = select((p + y) * n + col, col * k + p + y, bh);
            let v = b[id.z * k * n + j];
            right[lane] = vec2f(v.x, select(v.y, -v.y, bh));
        }
        workgroupBarrier();
        for (var i = 0u; i < 8u; i++) {
            let u = left[y * 8u + i];
            let v = right[i * 8u + x];
            z += vec2f(u.x*v.x - u.y*v.y, u.x*v.y + u.y*v.x);
        }
        workgroupBarrier();
    }
    if (row < m && col < n) {
        out[(id.z * m + row) * n + col] = z;
    }
}
