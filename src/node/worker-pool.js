import { Worker } from "node:worker_threads";
import { availableParallelism } from "node:os";

const DEFAULT_WORKER_URL = new URL("./compute-worker.js", import.meta.url);

/**
 * A small round-robin pool backed by Node.js worker_threads.
 *
 * Supported operations: "hypotBatch" and "polynomialBatch".
 * Inputs are structured-cloned by Node; pass ordinary arrays or typed arrays.
 */
export class NodeWorkerPool {
  constructor({
    size = Math.max(1, Math.min(4, availableParallelism() - 1)),
    workerURL = DEFAULT_WORKER_URL,
    resourceLimits,
    workerName = "pymath-worker"
  } = {}) {
    if (!Number.isInteger(size) || size < 1) {
      throw new RangeError("worker pool size must be a positive integer");
    }

    this.workers = [];
    this.pending = new Map();
    this.nextId = 1;
    this.cursor = 0;
    this.closed = false;
    this.resourceLimits = resourceLimits;
    this.workerName = workerName;

    const url = workerURL instanceof URL ? workerURL : new URL(workerURL, `file://${process.cwd()}/`);
    for (let index = 0; index < size; index += 1) this.#spawn(url);
  }

  #spawn(url) {
    const worker = new Worker(url, {
      name: `${this.workerName}-${this.workers.length}`,
      resourceLimits: this.resourceLimits,
      // Do not inherit the parent's execArgv. Test runners and embedders may
      // inject process-only or CLI-only flags that Worker rejects (for example
      // --test, --trace-event-file-pattern, or security/runtime flags).
      // This worker is a plain .js ES module and needs no inherited flags.
      execArgv: []
    });
    const record = { worker, alive: true };
    this.workers.push(record);

    worker.on("message", (message) => {
      const task = this.pending.get(message?.id);
      if (!task || task.record !== record) return;
      this.pending.delete(message.id);
      if (message.error) {
        const error = new Error(message.error.message);
        error.name = message.error.name || "Error";
        task.reject(error);
      } else {
        task.resolve(message.result);
      }
    });

    worker.on("error", (error) => this.#retire(record, error));
    worker.on("messageerror", (error) => this.#retire(record, error));
    worker.on("exit", (code) => {
      if (record.alive) {
        const reason = new Error(`Worker exited unexpectedly with code ${code}`);
        this.#retire(record, reason);
      }
    });
  }

  #retire(record, error) {
    if (!record.alive) return;
    record.alive = false;
    this.workers = this.workers.filter((candidate) => candidate !== record);
    for (const [id, task] of this.pending) {
      if (task.record === record) {
        this.pending.delete(id);
        task.reject(error);
      }
    }
  }

  run(operation, payload = {}, { transferList = [] } = {}) {
    if (this.closed) return Promise.reject(new Error("worker pool is closed"));
    const active = this.workers.filter((record) => record.alive);
    if (active.length === 0) return Promise.reject(new Error("no live workers remain in the pool"));
    if (typeof operation !== "string" || operation.length === 0) {
      return Promise.reject(new TypeError("operation must be a non-empty string"));
    }
    if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
      return Promise.reject(new TypeError("payload must be an object"));
    }

    // Prefer the least-loaded worker; round-robin breaks ties to avoid
    // repeatedly favouring the first worker when tasks complete together.
    const loads = new Map(active.map((record) => [record, 0]));
    for (const task of this.pending.values()) {
      if (loads.has(task.record)) loads.set(task.record, loads.get(task.record) + 1);
    }
    const minimumLoad = Math.min(...loads.values());
    const leastLoaded = active.filter((record) => loads.get(record) === minimumLoad);
    const record = leastLoaded[this.cursor++ % leastLoaded.length];
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, record });
      try {
        record.worker.postMessage({ id, operation, ...payload }, transferList);
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    const error = new Error("worker pool closed before task completed");
    for (const task of this.pending.values()) task.reject(error);
    this.pending.clear();
    const workers = this.workers.splice(0);
    for (const record of workers) record.alive = false;
    await Promise.allSettled(workers.map(({ worker }) => worker.terminate()));
  }

  get size() {
    return this.workers.filter((record) => record.alive).length;
  }

  get pendingCount() {
    return this.pending.size;
  }
}

export default NodeWorkerPool;
