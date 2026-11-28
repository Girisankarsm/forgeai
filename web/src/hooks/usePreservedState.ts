import { useEffect, useState } from "react";

export function usePreservedState<T>(key: string, runId: string | undefined, defaultValue: T): [T, (val: T | ((prev: T) => T)) => void] {
  const fullKey = runId ? `forge.ui.${runId}.${key}` : `forge.ui.global.${key}`;

  const [state, setState] = useState<T>(() => {
    try {
      const saved = sessionStorage.getItem(fullKey);
      if (saved !== null) {
        return JSON.parse(saved) as T;
      }
    } catch {
      // quiet fallback
    }
    return defaultValue;
  });

  useEffect(() => {
    try {
      sessionStorage.setItem(fullKey, JSON.stringify(state));
    } catch {
      // quiet fallback
    }
  }, [fullKey, state]);

  return [state, setState];
}
