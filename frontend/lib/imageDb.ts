// Image files and thumbnails live in the browser's IndexedDB (they are far
// too large for localStorage). Metadata lives in localStorage (see store.tsx).
// Step 5 adds a "segmentations" store holding the per-nucleus tables (JSON objects).
const DB_NAME = "neuroeye-images";
type Store = "images" | "thumbs" | "segmentations";

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 2);
    req.onupgradeneeded = () => {
      // create only what is missing, so existing images/thumbnails survive the upgrade
      for (const name of ["images", "thumbs", "segmentations"]) {
        if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run<T>(store: Store, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise<T>((resolve, reject) => {
    const tx = db.transaction(store, mode);
    const req = fn(tx.objectStore(store));
    tx.oncomplete = () => { db.close(); resolve(req.result); };
    tx.onerror = () => { db.close(); reject(tx.error); };
    tx.onabort = () => { db.close(); reject(tx.error); };
  });
}

export const idbPut = (store: Store, key: string, value: unknown) =>
  run(store, "readwrite", (s) => s.put(value, key));

export const idbGet = <T = Blob>(store: Store, key: string) =>
  run<T | undefined>(store, "readonly", (s) => s.get(key) as IDBRequest<T | undefined>);

export const idbDelete = (store: Store, key: string) =>
  run(store, "readwrite", (s) => s.delete(key));
