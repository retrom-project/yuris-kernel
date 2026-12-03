// Retrom additions: GPL-3.0-or-later. Native YU-RIS DIALOG presentation inside the player frame.
const BUTTON_LABELS = {
  ok: "OK",
  cancel: "Cancel",
  yes: "Yes",
  no: "No",
};

export async function showDialog(dialogSpec, command) {
  const dialog = document.createElement("dialog");
  const title = document.createElement("h2");
  const text = document.createElement("p");
  const actions = document.createElement("div");
  title.textContent = dialogSpec.caption || "";
  text.textContent = dialogSpec.text || "";
  text.style.whiteSpace = "pre-wrap";
  dialog.style.cssText = "max-width:min(90vw,36rem);max-height:90vh;overflow:auto;background:#171923;color:#fff;border:1px solid #777;border-radius:8px;padding:24px;font:16px sans-serif";
  dialog.append(title, text);

  let field = null;
  if (dialogSpec.input) {
    field = document.createElement("input");
    field.value = dialogSpec.default_input || "";
    if (dialogSpec.input_limit > 0) field.maxLength = dialogSpec.input_limit;
    field.style.cssText = "display:block;width:100%;padding:8px;margin:8px 0;color:#111;background:#fff;box-sizing:border-box";
    dialog.append(field);
  }

  const buttons = Array.isArray(dialogSpec.buttons) && dialogSpec.buttons.length > 0
    ? dialogSpec.buttons
    : [{index: 1, role: "ok"}];

  const choice = await new Promise(resolve => {
    dialog.oncancel = event => {
      event.preventDefault();
      resolve(buttons[buttons.length - 1].index);
    };
    for (const item of buttons) {
      const btn = document.createElement("button");
      btn.textContent = BUTTON_LABELS[item.role] || String(item.role || "OK");
      btn.style.cssText = "padding:8px 16px;margin:4px;cursor:pointer";
      btn.onclick = () => resolve(item.index);
      actions.append(btn);
    }
    dialog.append(actions);
    document.body.append(dialog);
    dialog.showModal();
  });

  const inputText = field ? field.value : null;
  dialog.close();
  dialog.remove();
  await command("answer", {dialogId: dialogSpec.id, button: choice, text: inputText});
}
