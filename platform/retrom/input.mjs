// Retrom additions: GPL-3.0-or-later.
export function attachInput(canvas, send, gesture, inputGate = null) {
  const bindings = [];
  const listen = (target, name, handler, options) => {
    target.addEventListener(name, handler, options);
    bindings.push(() => target.removeEventListener(name, handler, options));
  };
  let logicalWidth = canvas.width || 1280;
  let logicalHeight = canvas.height || 720;
  const point = event => {
    const r = canvas.getBoundingClientRect();
    const x = Math.round((event.clientX - r.left) * logicalWidth / Math.max(r.width, 1));
    const y = Math.round((event.clientY - r.top) * logicalHeight / Math.max(r.height, 1));
    return [x, y];
  };
  for (const type of ["pointermove", "pointerdown", "pointerup"]) {
    listen(canvas, type, event => {
      const [x, y] = point(event);
      if (type === "pointerdown") {
        canvas.focus();
        if (event.isTrusted && typeof canvas.setPointerCapture === "function") {
          try {canvas.setPointerCapture(event.pointerId);} catch {}
        }
        gesture();
        if (inputGate && !inputGate.allowPointerDown(event.button)) {
          event.preventDefault();
          return;
        }
      } else if (type === "pointerup") {
        if (inputGate && !inputGate.allowPointerUp(event.button)) {
          event.preventDefault();
          return;
        }
      } else if (inputGate && !inputGate.allowPointerMove()) {
        event.preventDefault();
        return;
      }
      if (type !== "pointerup" || !inputGate?.isBusy()) {
        send({kind: "cursor", x, y});
      }
      if (type !== "pointermove") {
        send({kind: "pointer", button: event.button, pressed: type === "pointerdown"});
      }
      event.preventDefault();
    });
  }
  const release = () => {
    inputGate?.reset();
    send({kind: "release"});
  };
  listen(canvas, "pointercancel", release);
  listen(window, "blur", release);
  listen(canvas, "contextmenu", event => event.preventDefault());
  listen(canvas, "wheel", event => {
    if (inputGate && !inputGate.allowWheel()) {
      event.preventDefault();
      return;
    }
    const [x, y] = point(event);
    send({kind: "cursor", x, y});
    // YU-RIS wheel_button: positive = MOUSE_U (scroll up / backlog), negative = MOUSE_D (scroll down / advance).
    send({kind: "wheel", deltaY: -event.deltaY});
    event.preventDefault();
  }, {passive: false});
  for (const type of ["keydown", "keyup"]) {
    listen(window, type, event => {
      if (event.isComposing || event.metaKey || !event.code) return;
      const pressed = type === "keydown";
      if (pressed) {
        gesture();
        if (inputGate && !inputGate.allowKeyDown(event.code)) {
          event.preventDefault();
          return;
        }
      } else if (inputGate && !inputGate.allowKeyUp(event.code)) {
        event.preventDefault();
        return;
      }
      send({kind: "key", code: event.code, pressed});
      event.preventDefault();
    });
  }
  const dispose = () => {
    release();
    for (const remove of bindings) remove();
  };
  dispose.release = release;
  dispose.setSize = (width, height) => {
    if (Number.isFinite(width) && width > 0) logicalWidth = width;
    if (Number.isFinite(height) && height > 0) logicalHeight = height;
  };
  return dispose;
}
