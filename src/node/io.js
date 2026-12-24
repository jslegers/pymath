/**
 * Node.js filesystem file I/O helpers modeled on Python's open(), json.load/dump,
 * numpy.load/save, and pandas.read_csv/to_csv.
 */
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import { asarray, encodeNPY, decodeNPY } from "../science/ndarray.js";
import { DataFrame, readCSV } from "../science/dataframe.js";
import {
  encodeArrayJSON,
  decodeArrayJSON,
  encodeDataFrameJSON,
  decodeDataFrameJSON,
} from "../science/serialization.js";

async function ensureParent(filePath) {
  await mkdir(dirname(filePath), { recursive: true });
}

export async function readTextFile(filePath, { encoding = "utf-8" } = {}) {
  return readFile(filePath, { encoding });
}

export async function writeTextFile(filePath, text, { encoding = "utf-8" } = {}) {
  await ensureParent(filePath);
  await writeFile(filePath, String(text), { encoding });
}

export async function readBytesFile(filePath) {
  const buf = await readFile(filePath);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

export async function writeBytesFile(filePath, bytes) {
  await ensureParent(filePath);
  await writeFile(filePath, bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
}

export async function loadJSONFile(filePath) {
  return JSON.parse(await readTextFile(filePath));
}

export async function saveJSONFile(filePath, value, { space = 2 } = {}) {
  await writeTextFile(filePath, JSON.stringify(value, null, space));
}

export async function loadNPYFile(filePath) {
  return decodeNPY(await readBytesFile(filePath));
}

export async function saveNPYFile(filePath, arr) {
  await writeBytesFile(filePath, encodeNPY(asarray(arr)));
}

export async function loadCSVFile(filePath, options = {}) {
  return readCSV(await readTextFile(filePath), options);
}

export async function saveCSVFile(filePath, df, options = {}) {
  if (!(df instanceof DataFrame)) df = new DataFrame(df);
  await writeTextFile(filePath, df.toCSV(options));
}

export async function loadArrayJSONFile(filePath) {
  return decodeArrayJSON(await readTextFile(filePath));
}

export async function saveArrayJSONFile(filePath, arr) {
  await writeTextFile(filePath, encodeArrayJSON(arr));
}

export async function loadDataFrameJSONFile(filePath) {
  return decodeDataFrameJSON(await readTextFile(filePath));
}

export async function saveDataFrameJSONFile(filePath, df, options = {}) {
  await writeTextFile(filePath, encodeDataFrameJSON(df, options));
}
