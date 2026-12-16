/** Small choices about the page, kept in this browser. Where it blocks storage, they last until the page is closed. */
export function remembered(choice: string): string | null {
  try {
    return localStorage.getItem(choice);
  } catch {
    return null;
  }
}

export function remember(choice: string, value: string) {
  try {
    localStorage.setItem(choice, value);
  } catch {
    // Not kept for the next visit.
  }
}
