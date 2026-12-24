/**
 * Cross-platform file I/O utilities modeled on Python's built-in open(),
 * json.load/dump, numpy.save/load, and pandas.read_csv/to_csv.
 *
 * Browser-safe: uses Blob/URL downloads, File/Blob readers, and in-memory
 * virtual buffers with no static `node:` imports. For filesystem paths in
 * Node.js, use `pymath/node` (`src/node/io.js`).
 */
import { asarray, encodeNPY, decodeNPY } from "../science/ndarray.js";
import { DataFrame, readCSV } from "../science/dataframe.js";
import {
  encodeArrayJSON,
  decodeArrayJSON,
  encodeDataFrameJSON,
  decodeDataFrameJSON,
} from "../science/serialization.js";

/** Read text from a File/Blob, string, or ArrayBuffer/TypedArray. */
export async function readText(source, { encoding = "utf-8" } = {}) {
  if (typeof source === "string") return source;
  if (source && typeof source.text === "function") return source.text();
  if (source instanceof ArrayBuffer) return new TextDecoder(encoding).decode(source);
  if (ArrayBuffer.isView(source)) {
    return new TextDecoder(encoding).decode(
      new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
    );
  }
  throw new TypeError("readText expects a string, File/Blob, ArrayBuffer, or TypedArray");
}

/** Read raw bytes (Uint8Array) from a File/Blob, ArrayBuffer, or TypedArray. */
export async function readBytes(source) {
  if (source instanceof Uint8Array) return source;
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  }
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (source && typeof source.arrayBuffer === "function") {
    return new Uint8Array(await source.arrayBuffer());
  }
  throw new TypeError("readBytes expects a File/Blob, ArrayBuffer, or TypedArray");
}

/** Trigger a browser download for a Blob/text/Uint8Array (no-op return outside DOM). */
export function downloadBlob(data, filename, { mimeType = "application/octet-stream" } = {}) {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mimeType });
  if (typeof document === "undefined" || typeof URL === "undefined" || !URL.createObjectURL) {
    return blob;
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
  return blob;
}

/** Python json.load()-style reader for plain JSON, pymath arrays, or DataFrames. */
export async function loadJSON(source) {
  const text = await readText(source);
  return JSON.parse(text);
}

/** Python json.dump()-style serializer (returns string; optionally triggers browser download). */
export function dumpJSON(value, { space = 2, filename = null } = {}) {
  const text = JSON.stringify(value, null, space);
  if (filename) downloadBlob(text, filename, { mimeType: "application/json" });
  return text;
}

/** Python numpy.load()-style reader for .npy byte buffers or File/Blob objects. */
export async function loadNPY(source) {
  const bytes = await readBytes(source);
  return decodeNPY(bytes);
}

/** Python numpy.save()-style encoder for .npy v1 byte buffers. */
export function saveNPY(arr, { filename = null } = {}) {
  const bytes = encodeNPY(asarray(arr));
  if (filename) downloadBlob(bytes, filename, { mimeType: "application/octet-stream" });
  return bytes;
}

/** Python pandas.read_csv()-style reader from string, File/Blob, or bytes. */
export async function loadCSV(source, options = {}) {
  const text = await readText(source);
  return readCSV(text, options);
}

/** Python DataFrame.to_csv()-style serializer. */
export function saveCSV(df, { filename = null, ...options } = {}) {
  if (!(df instanceof DataFrame)) df = new DataFrame(df);
  const text = df.toCSV(options);
  if (filename) downloadBlob(text, filename, { mimeType: "text/csv" });
  return text;
}

export async function loadArrayJSON(source) {
  return decodeArrayJSON(await readText(source));
}

export function saveArrayJSON(arr, { filename = null } = {}) {
  const text = encodeArrayJSON(arr);
  if (filename) downloadBlob(text, filename, { mimeType: "application/json" });
  return text;
}

export async function loadDataFrameJSON(source) {
  return decodeDataFrameJSON(await readText(source));
}

export function saveDataFrameJSON(df, { filename = null, orient = "records" } = {}) {
  const text = encodeDataFrameJSON(df, { orient });
  if (filename) downloadBlob(text, filename, { mimeType: "application/json" });
  return text;
}

export const files = Object.freeze({
  readText,
  readBytes,
  downloadBlob,
  loadJSON,
  dumpJSON,
  loadNPY,
  saveNPY,
  loadCSV,
  saveCSV,
  loadArrayJSON,
  saveArrayJSON,
  loadDataFrameJSON,
  saveDataFrameJSON,
});

export default files;
