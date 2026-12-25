import test from 'node:test';
import assert from 'node:assert/strict';
import { createRaftNode } from '../src/science/raft-cluster.js';
const memory = () => { let value = null; return { async load(){return value}, async save(v){value=structuredClone(v)} }; };
test('Raft elects a leader, commits through majority and applies on followers', async () => {
 const nodes = new Map(), applied = new Map([['a',[]],['b',[]],['c',[]]]);
 const transport = {
  async requestVote(id, req){ return nodes.get(id).requestVote(req); },
  async appendEntries(id, req){ return nodes.get(id).appendEntries(req); }
 };
 for (const id of ['a','b','c']) nodes.set(id, createRaftNode({id,peers:['a','b','c'].filter(x=>x!==id),storage:memory(),transport,apply:async cmd=>applied.get(id).push(cmd)}));
 await Promise.all([...nodes.values()].map(n=>n.init()));
 assert.equal(await nodes.get('a').campaign(), true);
 assert.equal(nodes.get('a').status().role,'leader');
 const result = await nodes.get('a').replicate({op:'register',worker:'w1'});
 assert.equal(result.committed,true);
 assert.deepEqual(applied.get('a'),[{op:'register',worker:'w1'}]);
 assert.deepEqual(applied.get('b'),[{op:'register',worker:'w1'}]);
 assert.deepEqual(applied.get('c'),[{op:'register',worker:'w1'}]);
});
test('Raft rejects writes on followers and cannot elect without a majority', async () => {
 const offline = { async requestVote(){throw new Error('offline')}, async appendEntries(){throw new Error('offline')} };
 const node = createRaftNode({id:'a',peers:['b','c'],storage:memory(),transport:offline}); await node.init();
 assert.equal(await node.campaign(),false);
 await assert.rejects(()=>node.replicate({x:1}),/not leader/);
});
