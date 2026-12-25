/**
 * Shared worker operation implementations.
 *
 * Keep computation here so browser Workers and Node worker_threads execute the
 * same algorithms and error semantics. Transport-specific code belongs in the
 * small adapters beside this module.
 */

import { hypotBatch, polynomialBatch } from "../wasm/backend.js";

function groupByPartial(message) {
  const groups = new Map();
  const keys = message.keys ?? [];
  const aggregations = message.aggregations ?? {};

  for (const row of message.values ?? []) {
    const key = keys.map((column) => row[column]);
    // JSON encoding is intentionally the current public worker protocol's key
    // representation; changing it would alter grouping semantics.
    const groupKey = JSON.stringify(key);
    let group = groups.get(groupKey);

    if (!group) {
      const metrics = {};
      for (const [column, requested] of Object.entries(aggregations)) {
        const operations = Array.isArray(requested) ? requested : [requested];
        for (const operation of operations) {
          metrics[`${column}:${operation}`] = {
            sum: 0, count: 0, min: Infinity, max: -Infinity
          };
        }
      }
      group = { key, metrics };
      groups.set(groupKey, group);
    }

    for (const [column, requested] of Object.entries(aggregations)) {
      const value = row[column];
      if (value == null || !Number.isFinite(Number(value))) continue;
      const number = Number(value);
      const operations = Array.isArray(requested) ? requested : [requested];
      for (const operation of operations) {
        const metric = group.metrics[`${column}:${operation}`];
        metric.sum += number;
        metric.count += 1;
        if (number < metric.min) metric.min = number;
        if (number > metric.max) metric.max = number;
      }
    }
  }

  return [...groups.values()];
}

function partitionJoin(message) {
  const left = message.values ?? [];
  const right = message.right ?? [];
  const leftOn = message.leftOn ?? [];
  const rightOn = message.rightOn ?? [];
  const how = message.how ?? "inner";
  const suffixes = message.suffixes ?? ["_x", "_y"];
  const indicator = Boolean(message.indicator);

  if (!["inner", "left", "right", "outer"].includes(how)) {
    throw new TypeError(`Unsupported join type: ${String(how)}`);
  }
  if (leftOn.length === 0 || leftOn.length !== rightOn.length) {
    throw new RangeError("leftOn and rightOn must contain the same non-zero number of columns");
  }

  const keyFor = (row, columns) => {
    const values = columns.map((column) => row[column]);
    if (values.some((value) =>
      value == null || (typeof value === "number" && Number.isNaN(value))
    )) return null;
    return JSON.stringify(values.map((value) =>
      value instanceof Date ? value.getTime() : value
    ));
  };

  const rightIndex = new Map();
  for (let rowIndex = 0; rowIndex < right.length; rowIndex += 1) {
    const row = right[rowIndex];
    const key = keyFor(row, rightOn);
    if (key === null) continue;
    let matches = rightIndex.get(key);
    if (!matches) rightIndex.set(key, matches = []);
    matches.push({ row, index: rowIndex });
  }

  const usedRight = new Set();
  const output = [];
  const combine = (leftRow, rightRow, tag) => {
    const row = { ...leftRow };
    if (rightRow) {
      for (const [column, value] of Object.entries(rightRow)) {
        if (leftOn.includes(column) && rightOn.includes(column)) continue;
        row[column in row ? `${column}${suffixes[1]}` : column] = value;
      }
    }
    if (indicator) row._merge = tag;
    return row;
  };

  for (const leftRow of left) {
    const key = keyFor(leftRow, leftOn);
    const matches = key === null ? [] : (rightIndex.get(key) ?? []);
    if (matches.length) {
      for (const match of matches) {
        usedRight.add(match.index);
        output.push(combine(leftRow, match.row, "both"));
      }
    } else if (how === "left" || how === "outer") {
      output.push(combine(leftRow, null, "left_only"));
    }
  }

  if (how === "right" || how === "outer") {
    const leftColumns = message.leftColumns ?? [];
    for (let index = 0; index < right.length; index += 1) {
      if (usedRight.has(index)) continue;
      const nullLeft = Object.fromEntries(leftColumns.map((column) => [column, null]));
      output.push(combine(nullLeft, right[index], "right_only"));
    }
  }

  return output;
}

export async function executeWorkerOperation(message) {
  if (!message || typeof message !== "object") {
    throw new TypeError("worker message must be an object");
  }

  const { operation } = message;
  switch (operation) {
    case "hypotBatch":
      return hypotBatch(message.values ?? []);
    case "polynomialBatch":
      return polynomialBatch(message.coefficients ?? [], message.xs ?? []);
    case "groupByPartial":
      return groupByPartial(message);
    case "partitionJoin":
      return partitionJoin(message);
    default:
      throw new TypeError(`Unknown worker operation: ${String(operation)}`);
  }
}

export function transferableResult(result, enabled) {
  if (!enabled || !ArrayBuffer.isView(result) || !(result.buffer instanceof ArrayBuffer)) {
    return [];
  }
  return [result.buffer];
}
