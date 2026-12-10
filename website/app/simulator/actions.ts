"use server";

import { redirect } from "next/navigation";
import { createAccount, createPair, deleteAccount } from "@/lib/api";

export type FormState = { error: string } | null;

export async function startAccount(_: FormState, form: FormData): Promise<FormState> {
  const mode = String(form.get("mode"));
  if (mode === "live" && form.get("uses") === "both") {
    const pair = await createPair(Number(form.get("capital")));
    if ("error" in pair) return { error: pair.error };
    redirect("/simulator");
  }
  const result = await createAccount({
    mode,
    name: String(form.get("name") || (mode === "live" ? "Live run" : "Replay")),
    capital: Number(form.get("capital")),
    ...(mode === "replay" && { start: String(form.get("start")) }),
  });
  if ("error" in result) return { error: result.error };
  redirect(`/simulator/${result.data.id}`);
}

export async function removeAccount(id: number) {
  const result = await deleteAccount(id);
  if ("error" in result && result.status !== 404) throw new Error(result.error);
  redirect("/simulator");
}
