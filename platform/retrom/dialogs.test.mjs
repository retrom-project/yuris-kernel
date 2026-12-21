import test from "node:test";
import assert from "node:assert/strict";
import {
  normalizeDialogButtons,
  normalizeDialogText,
  parsePendingDialogs,
  showDialog,
} from "./dialogs.mjs";

test("parsePendingDialogs unwraps host_ui dialogs_json protocol envelope and array fallback", () => {
  const envelope = JSON.stringify({
    protocol: 1,
    dialogs: [
      {
        id: 1,
        source: "script",
        task: "SYSTEM",
        caption: "確認",
        text: "起動時にアップデートチェックを行いますか？\r後から変更できます。",
        buttons: ["yes", "no"],
        default_button: 1,
        icon: "question",
        input: false,
        input_limit: 0,
        default_input: "",
      },
    ],
  });
  const list = parsePendingDialogs(envelope);
  assert.equal(list.length, 1);
  assert.equal(list[0].id, 1);
  assert.deepEqual(list[0].buttons, ["yes", "no"]);

  assert.equal(parsePendingDialogs('{"protocol":1,"dialogs":[]}').length, 0);
  assert.equal(parsePendingDialogs("").length, 0);
  assert.equal(parsePendingDialogs("{broken").length, 0);
  assert.deepEqual(parsePendingDialogs('[{"id":7}]'), [{id: 7}]);
});

test("normalizeDialogButtons supports role strings, object items, and empty fallback", () => {
  assert.deepEqual(normalizeDialogButtons(["yes", "no"]), [
    {index: 1, role: "yes"},
    {index: 2, role: "no"},
  ]);
  assert.deepEqual(normalizeDialogButtons(["ok", "cancel"]), [
    {index: 1, role: "ok"},
    {index: 2, role: "cancel"},
  ]);
  assert.deepEqual(normalizeDialogButtons([{index: 2, role: "Cancel"}]), [
    {index: 2, role: "cancel"},
  ]);
  assert.deepEqual(normalizeDialogButtons([]), [{index: 1, role: "ok"}]);
});

test("normalizeDialogText normalizes bare CR and CRLF line breaks to LF", () => {
  assert.equal(normalizeDialogText("line1\rline2\r\nline3\nline4"), "line1\nline2\nline3\nline4");
  assert.equal(normalizeDialogText(null), "");
});

function createMockDocument() {
  const makeNode = tag => {
    const node = {
      tag,
      style: {},
      children: [],
      textContent: "",
      value: "",
      maxLength: 0,
      focused: false,
      closed: false,
      removed: false,
      modalShown: false,
      append(...items) {
        this.children.push(...items);
      },
      focus() {
        this.focused = true;
      },
      showModal() {
        this.modalShown = true;
      },
      close() {
        this.closed = true;
      },
      remove() {
        this.removed = true;
      },
    };
    return node;
  };
  const body = makeNode("body");
  return {
    body,
    createElement: tag => makeNode(tag),
  };
}

test("showDialog renders string-role buttons, normalizes CR text, and posts 1-based answer", async () => {
  const doc = createMockDocument();
  const answers = [];
  const command = async (type, payload) => {
    answers.push({type, payload});
  };
  const spec = {
    id: 42,
    caption: "確認",
    text: "行1\r行2",
    buttons: ["yes", "no"],
    default_button: 2,
    input: false,
  };
  const pending = showDialog(spec, command, {ownerDocument: doc});
  const dialog = doc.body.children[0];
  assert.equal(dialog.modalShown, true);
  const [title, text, actions] = dialog.children;
  assert.equal(title.textContent, "確認");
  assert.equal(text.textContent, "行1\n行2");
  assert.deepEqual(actions.children.map(b => b.textContent), ["Yes", "No"]);
  assert.equal(actions.children[1].focused, true);

  actions.children[0].onclick();
  await pending;
  assert.equal(dialog.closed, true);
  assert.equal(dialog.removed, true);
  assert.deepEqual(answers, [{type: "answer", payload: {dialogId: 42, button: 1, text: null}}]);
});

test("showDialog forwards INPUT text and handles cancel via last button", async () => {
  const doc = createMockDocument();
  const answers = [];
  const command = async (type, payload) => {
    answers.push({type, payload});
  };
  const pendingInput = showDialog(
    {
      id: 9,
      caption: "Name",
      text: "Enter name",
      buttons: ["ok", "cancel"],
      input: true,
      default_input: "Hero",
      input_limit: 12,
    },
    command,
    doc,
  );
  const dialog1 = doc.body.children[0];
  const field = dialog1.children[2];
  assert.equal(field.value, "Hero");
  assert.equal(field.maxLength, 12);
  assert.equal(field.focused, true);
  field.value = "Alice";
  field.onkeydown({key: "Enter", preventDefault() {}});
  await pendingInput;
  assert.deepEqual(answers[0], {type: "answer", payload: {dialogId: 9, button: 1, text: "Alice"}});

  const pendingCancel = showDialog(
    {id: 10, caption: "Quit", text: "Exit?", buttons: ["yes", "no"], input: false},
    command,
    doc,
  );
  const dialog2 = doc.body.children[1];
  dialog2.oncancel({preventDefault() {}});
  await pendingCancel;
  assert.deepEqual(answers[1], {type: "answer", payload: {dialogId: 10, button: 2, text: null}});
});
