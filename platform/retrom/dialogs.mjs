// Retrom additions: GPL-3.0-or-later. Native YU-RIS DIALOG presentation inside the player frame.
const BUTTON_LABELS = {
  ok: "OK",
  cancel: "Cancel",
  yes: "Yes",
  no: "No",
};

export function parsePendingDialogs(raw) {
  if (typeof raw !== "string" || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) return parsed;
    if (parsed && typeof parsed === "object" && Array.isArray(parsed.dialogs)) {
      return parsed.dialogs;
    }
  } catch {}
  return [];
}

export function normalizeDialogText(value) {
  return String(value ?? "").replace(/\r\n|\r/g, "\n");
}

export function normalizeDialogButtons(buttons) {
  if (!Array.isArray(buttons) || buttons.length === 0) {
    return [{index: 1, role: "ok"}];
  }
  return buttons.map((item, i) => {
    if (typeof item === "string") {
      return {index: i + 1, role: item.toLowerCase()};
    }
    const index = Number.isInteger(item?.index) && item.index > 0 ? item.index : i + 1;
    const role = typeof item?.role === "string" && item.role ? item.role.toLowerCase() : "ok";
    return {index, role};
  });
}

export async function showDialog(dialogSpec, command, target = null) {
  const doc = target?.ownerDocument || (typeof target?.createElement === "function" ? target : document);
  const dialog = doc.createElement("dialog");
  const title = doc.createElement("h2");
  const text = doc.createElement("p");
  const actions = doc.createElement("div");
  title.textContent = normalizeDialogText(dialogSpec.caption);
  text.textContent = normalizeDialogText(dialogSpec.text);
  text.style.whiteSpace = "pre-wrap";
  dialog.style.cssText = "max-width:min(90vw,36rem);max-height:90vh;overflow:auto;background:#171923;color:#fff;border:1px solid #777;border-radius:8px;padding:24px;font:16px sans-serif";
  dialog.append(title, text);

  let field = null;
  if (dialogSpec.input) {
    field = doc.createElement("input");
    field.value = dialogSpec.default_input || "";
    if (dialogSpec.input_limit > 0) field.maxLength = dialogSpec.input_limit;
    field.style.cssText = "display:block;width:100%;padding:8px;margin:8px 0;color:#111;background:#fff;box-sizing:border-box";
    dialog.append(field);
  }

  const buttons = normalizeDialogButtons(dialogSpec.buttons);
  const defaultIdx = Number.isInteger(dialogSpec.default_button) && dialogSpec.default_button >= 1
    ? dialogSpec.default_button
    : buttons[0].index;

  let choice;
  try {
    choice = await new Promise(resolve => {
      let settled = false;
      const finish = value => {
        if (settled) return;
        settled = true;
        resolve(value);
      };
      dialog.oncancel = event => {
        event?.preventDefault?.();
        finish(buttons[buttons.length - 1].index);
      };
      if (field) {
        field.onkeydown = event => {
          if (event?.key === "Enter") {
            event.preventDefault?.();
            finish(buttons[0].index);
          }
        };
      }
      let focusButton = null;
      for (const item of buttons) {
        const btn = doc.createElement("button");
        btn.type = "button";
        btn.textContent = BUTTON_LABELS[item.role] || String(item.role || "OK");
        btn.style.cssText = "padding:8px 16px;margin:4px;cursor:pointer";
        btn.onclick = () => finish(item.index);
        if (item.index === defaultIdx) focusButton = btn;
        actions.append(btn);
      }
      dialog.append(actions);
      doc.body.append(dialog);
      dialog.showModal();
      (field || focusButton)?.focus?.();
    });
  } finally {
    try { dialog.close?.(); } catch {}
    dialog.remove?.();
  }

  const inputText = field ? field.value : null;
  await command("answer", {dialogId: dialogSpec.id, button: choice, text: inputText});
}
