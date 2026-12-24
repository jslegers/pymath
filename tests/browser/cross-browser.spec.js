import { test, expect } from "@playwright/test";

const fixtureUrl = "http://127.0.0.1:4173/tests/browser/fixture.html";

test("SharedStorage, DataFrame nullMasks, and transfer helpers work across browsers", async ({ page, browserName }) => {
  await page.goto(fixtureUrl);
  const result = await page.evaluate(async () => {
    const mod = await import("/src/index.js");
    const storage = mod.SharedStorage.fromValues([10, 20, 30, 40], "float64");
    const { payload, transferList } = mod.serializeSharedStorageForTransfer(storage, { transfer: false });
    const hydrated = mod.hydrateSharedStorageFromTransfer(payload);
    const df = mod.dataFrameFromSharedColumns(
      { a: storage, b: mod.SharedStorage.fromValues([1, 2, 3, 4], "float64") },
      { nullMasks: { b: [0, 1, 0, 0] } }
    );
    return {
      hydratedValues: hydrated.toArray(),
      transferListIsArray: Array.isArray(transferList),
      means: df.mean(),
      droppedLength: df.dropna().length,
      hasSharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    };
  });

  expect(result.transferListIsArray).toBe(true);
  expect(result.hydratedValues).toEqual([10, 20, 30, 40]);
  expect(result.means.a).toBe(25);
  expect(result.droppedLength).toBe(3);
  expect(["chromium", "firefox", "webkit"]).toContain(browserName);
});
