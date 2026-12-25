import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  popcount, clz, ctz, nextPow2, isPow2, bitReverse32,
  clamp, signum, fastRange32,
  fastInvSqrt, approxExp, approxLog, approxSigmoid,
  xorshift32, pcg32, float01, splitmix64,
  fxhash32, fxhashStr, wyhash32,
  RingBuffer, toSoA, fromSoA, createArrayPool,
} from '../src/science/numeric_tricks.js';

describe('bit ops', () => {
  it('popcount clz ctz pow2', () => {
    assert.equal(popcount(0b1011), 3);
    assert.equal(clz(0x00ffffff), 8);
    assert.equal(ctz(0b1000), 3);
    assert.equal(nextPow2(5), 8);
    assert.equal(isPow2(16), true);
    assert.equal(isPow2(5), false);
    assert.equal(bitReverse32(0x00000001), 0x80000000);
  });
});

describe('approx math', () => {
  it('invsqrt exp log sigmoid', () => {
    assert.ok(Math.abs(fastInvSqrt(4) - 0.5) < 0.01);
    assert.ok(Math.abs(approxExp(0) - 1) < 1e-6);
    assert.ok(Math.abs(approxExp(1) - Math.E) < 0.01);
    assert.ok(Math.abs(approxLog(Math.E) - 1) < 0.05);
    assert.ok(Math.abs(approxSigmoid(0) - 0.5) < 1e-12);
  });
});

describe('prng hash range', () => {
  it('generators and hash', () => {
    const xs = xorshift32(42);
    assert.notEqual(xs(), xs());
    const p = pcg32();
    assert.ok(float01(p) < 1);
    const sm = splitmix64(1n);
    assert.ok(sm() >= 0);
    assert.ok(fastRange32(xs(), 10) < 10);
    assert.equal(typeof fxhash32(123), 'number');
    assert.equal(typeof fxhashStr('pymath'), 'number');
    assert.equal(typeof wyhash32(new Uint8Array([1, 2, 3])), 'number');
  });
});

describe('ring SoA pool', () => {
  it('ring buffer', () => {
    const r = new RingBuffer(4);
    assert.equal(r.push(1), true);
    assert.equal(r.push(2), true);
    assert.equal(r.pop(), 1);
    assert.equal(r.pop(), 2);
  });
  it('soa and pool', () => {
    const soa = toSoA([{ x: 1, y: 2 }, { x: 3, y: 4 }], ['x', 'y']);
    assert.equal(soa.x[1], 3);
    const rows = fromSoA(soa, ['x', 'y']);
    assert.equal(rows[0].y, 2);
    const pool = createArrayPool(Float64Array, 4);
    const a = pool.acquire(8);
    assert.equal(a.length, 8);
    pool.release(a);
  });
});
