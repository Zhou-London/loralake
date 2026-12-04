import {$, el} from "./dom.js";

const ERROR_SHOWN_MILLISECONDS = 3500;
const UNDO_OFFERED_MILLISECONDS = 9000;
let toastTimer;

function show(children, isError, milliseconds) {
  const node = $("toast");
  node.replaceChildren(...children);
  node.classList.toggle("error", isError);
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.hidden = true, milliseconds);
}

export const toast = text => show([text], true, ERROR_SHOWN_MILLISECONDS);

export function offerUndo(what, undo) {
  const button = el("button", {onclick: () => { $("toast").hidden = true; undo(); }}, "撤销");
  show([what, button], false, UNDO_OFFERED_MILLISECONDS);
}

export async function api(path, body) {
  try {
    const response = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
                                        body: JSON.stringify(body)});
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || response.status);
    return data;
  } catch (error) {
    toast("保存失败：" + error.message);
    throw error;
  }
}
