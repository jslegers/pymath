/** Minimal Raft consensus core. Networking and durable atomic persistence are supplied by adapters.
 * Storage must provide atomic save(state); peers implement requestVote/appendEntries RPCs.
 */
const clone = x => structuredClone(x);
export function createRaftNode({ id, peers, storage, transport, now = () => Date.now(), electionTimeoutMs = 900, heartbeatMs = 250, apply = async () => {} } = {}) {
  if (!id || !Array.isArray(peers) || peers.includes(id) || !storage?.load || !storage?.save || !transport?.requestVote || !transport?.appendEntries) throw new TypeError('id, peers, durable storage and Raft transport are required');
  const members = [...new Set([id, ...peers])];
  const majority = Math.floor(members.length / 2) + 1;
  let state = { currentTerm: 0, votedFor: null, log: [], commitIndex: -1, lastApplied: -1 };
  let role = 'follower', leaderId = null, lastContact = now(), electionRound = 0;
  const persist = async () => storage.save(clone(state));
  const last = () => ({ index: state.log.length - 1, term: state.log.at(-1)?.term ?? 0 });
  const upToDate = x => x.lastLogTerm > last().term || (x.lastLogTerm === last().term && x.lastLogIndex >= last().index);
  const stepDown = async term => { if (term > state.currentTerm) { state.currentTerm = term; state.votedFor = null; await persist(); } role = 'follower'; leaderId = null; };
  const applyCommitted = async () => { while (state.lastApplied < state.commitIndex) { const entry = state.log[++state.lastApplied]; await apply(clone(entry.command), { index: state.lastApplied, term: entry.term }); } await persist(); };
  async function init() { const saved = await storage.load(); if (saved) state = { ...state, ...saved }; await applyCommitted(); return api.status(); }
  async function requestVote(req) {
    if (req.term < state.currentTerm) return { term: state.currentTerm, voteGranted: false };
    if (req.term > state.currentTerm) await stepDown(req.term);
    const grant = (state.votedFor === null || state.votedFor === req.candidateId) && upToDate(req);
    if (grant) { state.votedFor = req.candidateId; lastContact = now(); await persist(); }
    return { term: state.currentTerm, voteGranted: grant };
  }
  async function appendEntries(req) {
    if (req.term < state.currentTerm) return { term: state.currentTerm, success: false, conflictIndex: state.log.length };
    if (req.term > state.currentTerm) await stepDown(req.term);
    role = 'follower';
    leaderId = req.leaderId; lastContact = now();
    if (req.prevLogIndex >= 0 && (state.log[req.prevLogIndex]?.term !== req.prevLogTerm)) return { term: state.currentTerm, success: false, conflictIndex: Math.min(req.prevLogIndex, state.log.length) };
    let i = 0;
    while (i < (req.entries ?? []).length) {
      const at = req.prevLogIndex + 1 + i, incoming = req.entries[i];
      if (!state.log[at]) break;
      if (state.log[at].term !== incoming.term) { state.log.splice(at); break; }
      i++;
    }
    for (; i < (req.entries ?? []).length; i++) state.log.push(clone(req.entries[i]));
    state.commitIndex = Math.max(state.commitIndex, Math.min(req.leaderCommit, state.log.length - 1));
    await persist(); await applyCommitted();
    return { term: state.currentTerm, success: true, matchIndex: req.prevLogIndex + (req.entries?.length ?? 0) };
  }
  async function campaign() {
    role = 'candidate'; leaderId = null; state.currentTerm++; state.votedFor = id; await persist(); lastContact = now(); const round = ++electionRound, tail = last();
    let votes = 1;
    const replies = await Promise.allSettled(peers.map(peer => transport.requestVote(peer, { term: state.currentTerm, candidateId: id, lastLogIndex: tail.index, lastLogTerm: tail.term })));
    for (const r of replies) if (r.status === 'fulfilled') { if (r.value.term > state.currentTerm) { await stepDown(r.value.term); return false; } if (r.value.voteGranted) votes++; }
    if (round !== electionRound || role !== 'candidate' || votes < majority) { if (role === 'candidate') role = 'follower'; return false; }
    role = 'leader'; leaderId = id; return true;
  }
  async function replicate(command) {
    if (role !== 'leader') throw new Error('not leader; refusing write');
    const entry = { term: state.currentTerm, command: clone(command) }; state.log.push(entry); await persist();
    let ack = 1;
    const results = await Promise.allSettled(peers.map(peer => transport.appendEntries(peer, { term: state.currentTerm, leaderId: id, prevLogIndex: state.log.length - 2, prevLogTerm: state.log.at(-2)?.term ?? 0, entries: [entry], leaderCommit: state.commitIndex })));
    for (const r of results) if (r.status === 'fulfilled') { if (r.value.term > state.currentTerm) { await stepDown(r.value.term); throw new Error('leadership lost during replication'); } if (r.value.success) ack++; }
    if (ack < majority) throw new Error(`Raft write quorum unavailable (${ack}/${majority}); entry remains uncommitted`);
    state.commitIndex = state.log.length - 1; await persist(); await applyCommitted();
    await Promise.allSettled(peers.map(peer => transport.appendEntries(peer, { term: state.currentTerm, leaderId: id, prevLogIndex: state.log.length - 1, prevLogTerm: state.log.at(-1).term, entries: [], leaderCommit: state.commitIndex })));
    return { index: state.commitIndex, term: state.currentTerm, committed: true };
  }
  async function tick() { if (role !== 'leader' && now() - lastContact >= electionTimeoutMs) return campaign(); return false; }
  const api = Object.freeze({ init, requestVote, appendEntries, campaign, replicate, tick, status: () => ({ id, role, leaderId, term: state.currentTerm, commitIndex: state.commitIndex, lastApplied: state.lastApplied, logLength: state.log.length, majority }) });
  return api;
}
