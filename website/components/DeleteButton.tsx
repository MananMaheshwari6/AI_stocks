"use client";

import { useTransition } from "react";
import { removeAccount } from "@/app/simulator/actions";

export function DeleteButton({ id, name }: { id: number; name: string }) {
  const [pending, start] = useTransition();
  return (
    <button
      type="button"
      className="quiet"
      disabled={pending}
      onClick={() => {
        if (window.confirm(`Delete "${name}" and its whole trading history? This cannot be undone.`)) {
          start(() => removeAccount(id));
        }
      }}
    >
      {pending ? "Deleting…" : "Delete this run"}
    </button>
  );
}
