export const rupees = (x: number) =>
  x.toLocaleString("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 2 });

export const wholeRupees = (x: number) =>
  x.toLocaleString("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 });

export const signedRupees = (x: number) => `${x >= 0 ? "+" : "−"}${wholeRupees(Math.abs(x))}`;

export const percent = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;

export const signedPercent = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(2)}%`;

export const longDate = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-IN", {
    day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
  });
