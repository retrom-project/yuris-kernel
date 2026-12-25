//! 独立运行面的 GOSUB/RETURN 三组参数帧。
//!
//! 共享 `GosubFrame` 保持 `c1549eb` 的 `args`/`ret` 单组布局;本模块的
//! 三组帧只服务精确 555 商业分支。

use crate::event::JumpKind;
use crate::expr::ParamTy;
use crate::semantics::RefIntParamMode;
use crate::task::StepOutcome;
use crate::value::{ElemType, Value};
use crate::vm::handlers::helpers::{checked_param_index, sp_trace, windows_error};
use crate::vm::handlers::GOSUB_MAX_CALLS;
use crate::vm::{Cmd, ExecState, GosubFrame as SharedFrame, Vm, VmError};

#[derive(Clone, Debug, Default)]
pub(crate) struct GosubFrame {
    pub(crate) args_int: [i64; 16],
    pub(crate) args_flt: [f64; 16],
    pub(crate) args_str: [Option<Vec<u8>>; 16],
    pub(crate) arg_int_mask: u16,
    pub(crate) arg_flt_mask: u16,
    pub(crate) arg_str_mask: u16,
    pub(crate) arg_flags_mask: u16,
    pub(crate) ret_int: [i64; 16],
    pub(crate) ret_flt: [f64; 16],
    pub(crate) ret_str: [Option<Vec<u8>>; 16],
    pub(crate) ret_int_mask: u16,
    pub(crate) ret_flt_mask: u16,
    pub(crate) ret_str_mask: u16,
    pub(crate) ret_flags_mask: u16,
}

#[inline(always)]
fn clear_str_slots(slots: &mut [Option<Vec<u8>>; 16], mask: &mut u16) {
    let mut m = *mask;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        slots[i] = None;
        m &= m - 1;
    }
    *mask = 0;
}

impl GosubFrame {
    #[inline]
    pub(crate) fn reset_for_reuse(&mut self) {
        self.arg_int_mask = 0;
        self.arg_flt_mask = 0;
        if self.arg_str_mask != 0 {
            clear_str_slots(&mut self.args_str, &mut self.arg_str_mask);
        }
        self.arg_flags_mask = 0;
        self.ret_int_mask = 0;
        self.ret_flt_mask = 0;
        if self.ret_str_mask != 0 {
            clear_str_slots(&mut self.ret_str, &mut self.ret_str_mask);
        }
        self.ret_flags_mask = 0;
    }

    #[inline]
    pub(crate) fn clear_returns(&mut self) {
        self.ret_int_mask = 0;
        self.ret_flt_mask = 0;
        if self.ret_str_mask != 0 {
            clear_str_slots(&mut self.ret_str, &mut self.ret_str_mask);
        }
        self.ret_flags_mask = 0;
    }

    #[inline(always)]
    pub(crate) fn get_arg_int(&self, idx: usize) -> i64 {
        if (self.arg_int_mask & (1u16 << idx)) != 0 {
            self.args_int[idx]
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn set_arg_int(&mut self, idx: usize, v: i64) {
        self.args_int[idx] = v;
        self.arg_int_mask |= 1u16 << idx;
    }

    #[inline(always)]
    pub(crate) fn get_arg_flt(&self, idx: usize) -> f64 {
        if (self.arg_flt_mask & (1u16 << idx)) != 0 {
            self.args_flt[idx]
        } else {
            0.0
        }
    }

    #[inline(always)]
    pub(crate) fn get_arg_str(&self, idx: usize) -> Vec<u8> {
        if (self.arg_str_mask & (1u16 << idx)) != 0 {
            self.args_str[idx].clone().unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    #[inline(always)]
    pub(crate) fn get_ret_int(&self, idx: usize) -> i64 {
        if (self.ret_int_mask & (1u16 << idx)) != 0 {
            self.ret_int[idx]
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn get_ret_flt(&self, idx: usize) -> f64 {
        if (self.ret_flt_mask & (1u16 << idx)) != 0 {
            self.ret_flt[idx]
        } else {
            0.0
        }
    }

    #[inline(always)]
    pub(crate) fn get_ret_str(&self, idx: usize) -> Vec<u8> {
        if (self.ret_str_mask & (1u16 << idx)) != 0 {
            self.ret_str[idx].clone().unwrap_or_default()
        } else {
            Vec::new()
        }
    }
}

#[inline(always)]
fn target_same_script(cur: u32, target: u32) -> bool {
    cur == target
}

impl Vm {
    /// 独立运行面 `GOSUB`:三组参数各自落位;控制流仍用共享帧栈。
    pub(crate) fn other_op_gosub(
        &mut self,
        st: &mut ExecState,
        cmd: &Cmd,
    ) -> Result<StepOutcome, VmError> {
        if cmd.windows.is_empty() {
            return Err(windows_error(cmd, "至少需要 # 标签窗口").into());
        }
        let hook_active = self.has_active_text_hook();
        let font_priority = self.text_hook_font_priority();
        let (mut label, label_name) = if hook_active || font_priority {
            let (target, name) = self.label_from_window_with_name(st, cmd, 0)?;
            (target, Some(name))
        } else {
            (self.label_from_window(st, cmd, 0)?, None)
        };
        let shift_pstr3_to_pstr2 = if let Some(name) = label_name.as_deref() {
            if let Some((ttf_target, shift)) = self.redirect_font_cg_gosub(name) {
                label = ttf_target;
                shift
            } else {
                false
            }
        } else {
            false
        };
        let mut frame = self
            .other
            .as_mut()
            .and_then(|s| s.free_frames.pop())
            .unwrap_or_default();
        frame.reset_for_reuse();
        let mut arg_ord = 0u32;
        for w in cmd.windows.iter().skip(1) {
            if w.rec.length == 0 {
                continue;
            }
            let (n, ty) = self.param_plan(cmd.opcode, w.rec.kind);
            let idx = checked_param_index(n, cmd.opcode, w.rec.kind, self, "GOSUB")?;
            // 整数参数窗口若是字符串数组元素引用,官方传变量槽号;宏链
            // 用 `_STR(_PINT(2), i)` 读取参数数组。
            let ref_slot = matches!(ty, ParamTy::Int | ParamTy::Raw)
                && self.semantics().ref_int_param == RefIntParamMode::SlotId
                && w.lvalue_plan
                    .as_ref()
                    .is_some_and(|p| !p.indices.is_empty());
            let bit = 1u16 << idx;
            if matches!(ty, ParamTy::Int | ParamTy::Raw)
                && !ref_slot
                && self.translation.is_none()
                && !hook_active
            {
                let v = match self.eval_window_raw(st, w)? {
                    Ok(i) => i,
                    Err(val) => ty.coerce(val).to_int_lossy(),
                };
                arg_ord += 1;
                frame.args_int[idx] = v;
                frame.arg_int_mask |= bit;
                frame.arg_flags_mask |= bit;
                continue;
            }
            let value = if ref_slot {
                let lv = self.eval_lvalue_window(st, w)?;
                let is_str_array = self
                    .store()
                    .slot(lv.var)
                    .is_some_and(|s| matches!(s.ty, ElemType::Str));
                if !lv.indices.is_empty() && (is_str_array || lv.var.space.is_legacy()) {
                    Value::Int(i64::from(lv.var.id))
                } else {
                    ty.coerce(self.eval_window(st, w)?)
                }
            } else {
                ty.coerce(self.eval_window(st, w)?)
            };
            // 运行时翻译:555 分支同样按调用点 + 求值顺序替换字符串。
            let (value, table_hit) = match self.translation.as_mut() {
                Some(table) => {
                    let prev_hits = table.stats().call_hits;
                    let mapped = table.translate_call_arg(st.script_id, cmd.pc, arg_ord, value);
                    let hit = table.stats().call_hits > prev_hits;
                    (mapped, hit)
                }
                None => (value, false),
            };
            let value = if !table_hit {
                if let Some(name) = label_name.as_deref() {
                    self.translate_gosub_arg_with_hook(name, ty, value)
                } else {
                    value
                }
            } else {
                value
            };
            arg_ord += 1;
            match ty {
                ParamTy::Float => {
                    frame.args_flt[idx] = value.as_f64().unwrap_or(0.0);
                    frame.arg_flt_mask |= bit;
                }
                ParamTy::Str => {
                    let bytes = match value {
                        Value::Str(b) => b,
                        other => other.to_event_repr().into_bytes(),
                    };
                    frame.args_str[idx] = Some(bytes);
                    frame.arg_str_mask |= bit;
                }
                ParamTy::Int | ParamTy::Raw => {
                    frame.args_int[idx] = value.to_int_lossy();
                    frame.arg_int_mask |= bit;
                }
            }
            frame.arg_flags_mask |= bit;
        }
        if shift_pstr3_to_pstr2
            && (frame.arg_str_mask & (1u16 << 2)) != 0
            && frame.args_str[1].as_deref().is_none_or(|b| b.is_empty())
        {
            frame.args_str[1] = frame.args_str[2].take();
            frame.arg_str_mask |= 1u16 << 1;
            frame.arg_flags_mask |= 1u16 << 1;
        }
        if sp_trace() {
            let name = cmd
                .windows
                .first()
                .and_then(|w| {
                    let start = w.payload.iter().position(|b| *b == b'"')?;
                    let rest = &w.payload[start + 1..];
                    let len = rest.iter().position(|b| *b == b'"')?;
                    Some(String::from_utf8_lossy(&rest[..len]).into_owned())
                })
                .unwrap_or_else(|| "<dynamic>".to_string());
            static SP_TRACE_N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = SP_TRACE_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 30 {
                eprintln!(
                    "[sp] s{} pc{} -> {} int_mask={:#x} flt_mask={:#x} str_mask={:#x}",
                    st.script_id,
                    cmd.pc,
                    name,
                    frame.arg_int_mask,
                    frame.arg_flt_mask,
                    frame.arg_str_mask,
                );
            }
        }
        if st.frames.len() > GOSUB_MAX_CALLS {
            if let Some(state) = self.other.as_mut() {
                if state.free_frames.len() < 64 {
                    state.free_frames.push(frame);
                }
            }
            return Err(
                crate::task::nesting_error("GOSUB", st.frames.len() - 1, GOSUB_MAX_CALLS).into(),
            );
        }
        let mut shared = SharedFrame::new(st.script_id, st.pc, st.base_a);
        shared.if_depth = st.if_stack.len();
        shared.loop_depth = st.loops.len();
        st.frames.push(shared);
        if let Some(state) = self.other.as_mut() {
            let free = &mut state.free_frames;
            if st.frames.len() == 2 {
                for mut old in st.other_frames.drain(..) {
                    if free.len() < 64 {
                        old.reset_for_reuse();
                        free.push(old);
                    }
                }
                let mut root = free.pop().unwrap_or_default();
                root.reset_for_reuse();
                st.other_frames.push(root);
            }
            st.other_frames.push(frame);
        }
        let base_a = st.base_a;
        if target_same_script(st.script_id, label.script_id as u32) && !self.record_events {
            st.pc = label.pc;
            st.base_a = base_a;
        } else {
            self.jump_to(
                st,
                label.script_id as u32,
                label.pc,
                base_a,
                JumpKind::Gosub,
                cmd.pc,
            )?;
        }
        Ok(StepOutcome::Continue)
    }

    /// 独立运行面 `RETURN`:写回调用方的三组返回值,再弹共享帧栈。
    pub(crate) fn other_op_return(
        &mut self,
        st: &mut ExecState,
        cmd: &Cmd,
    ) -> Result<StepOutcome, VmError> {
        if st.frames.len() <= 1 {
            return Ok(StepOutcome::Finish);
        }
        // Fast path: 0-value RETURN (most returns) avoids zeroing/dropping 640 bytes of return arrays.
        let has_ret_windows = cmd.windows.iter().any(|w| w.rec.length != 0);
        if !has_ret_windows {
            let shared = st.frames.pop().expect("帧数 > 1");
            st.if_stack.truncate(shared.if_depth);
            st.loops.truncate(shared.loop_depth);
            if let Some(state) = self.other.as_mut() {
                let free = &mut state.free_frames;
                if let Some(mut popped) = st.other_frames.pop() {
                    if free.len() < 64 {
                        popped.reset_for_reuse();
                        free.push(popped);
                    }
                }
                if let Some(caller) = st.other_frames.last_mut() {
                    caller.clear_returns();
                }
            }
            if target_same_script(st.script_id, shared.return_script) && !self.record_events {
                st.pc = shared.return_pc;
                st.base_a = shared.base_a;
            } else {
                self.jump_to(
                    st,
                    shared.return_script,
                    shared.return_pc,
                    shared.base_a,
                    JumpKind::Return,
                    cmd.pc,
                )?;
            }
            return Ok(StepOutcome::Continue);
        }
        let mut ret_int = [0i64; 16];
        let mut ret_flt = [0.0f64; 16];
        let mut ret_str: [Option<Vec<u8>>; 16] = Default::default();
        let mut ret_int_mask = 0u16;
        let mut ret_flt_mask = 0u16;
        let mut ret_str_mask = 0u16;
        let mut ret_flags_mask = 0u16;
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let (n, ty) = self.param_plan(cmd.opcode, w.rec.kind);
            let idx = checked_param_index(n, cmd.opcode, w.rec.kind, self, "RETURN")?;
            let bit = 1u16 << idx;
            match ty {
                ParamTy::Int | ParamTy::Raw => {
                    let v = match self.eval_window_raw(st, w)? {
                        Ok(i) => i,
                        Err(val) => ty.coerce(val).to_int_lossy(),
                    };
                    ret_int[idx] = v;
                    ret_int_mask |= bit;
                }
                ParamTy::Float => {
                    let value = ty.coerce(self.eval_window(st, w)?);
                    ret_flt[idx] = value.as_f64().unwrap_or(0.0);
                    ret_flt_mask |= bit;
                }
                ParamTy::Str => {
                    let value = ty.coerce(self.eval_window(st, w)?);
                    let bytes = match value {
                        Value::Str(b) => b,
                        other => other.to_event_repr().into_bytes(),
                    };
                    ret_str[idx] = Some(bytes);
                    ret_str_mask |= bit;
                }
            }
            ret_flags_mask |= bit;
        }
        let shared = st.frames.pop().expect("帧数 > 1");
        st.if_stack.truncate(shared.if_depth);
        st.loops.truncate(shared.loop_depth);
        if let Some(state) = self.other.as_mut() {
            let free = &mut state.free_frames;
            if let Some(mut popped) = st.other_frames.pop() {
                if free.len() < 64 {
                    popped.reset_for_reuse();
                    free.push(popped);
                }
            }
            if let Some(caller) = st.other_frames.last_mut() {
                caller.clear_returns();
                let mut m = ret_int_mask;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    caller.ret_int[i] = ret_int[i];
                    m &= m - 1;
                }
                caller.ret_int_mask = ret_int_mask;
                let mut m = ret_flt_mask;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    caller.ret_flt[i] = ret_flt[i];
                    m &= m - 1;
                }
                caller.ret_flt_mask = ret_flt_mask;
                let mut m = ret_str_mask;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    caller.ret_str[i] = ret_str[i].take();
                    m &= m - 1;
                }
                caller.ret_str_mask = ret_str_mask;
                caller.ret_flags_mask = ret_flags_mask;
            }
        }
        if target_same_script(st.script_id, shared.return_script) && !self.record_events {
            st.pc = shared.return_pc;
            st.base_a = shared.base_a;
        } else {
            self.jump_to(
                st,
                shared.return_script,
                shared.return_pc,
                shared.base_a,
                JumpKind::Return,
                cmd.pc,
            )?;
        }
        Ok(StepOutcome::Continue)
    }
}
