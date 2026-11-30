//! 值语义与变量域。
//!
//! # 类型模型(手册)
//!
//! `basic/variable.html`:YU-RIS 变量三类型 **INT(i64)/FLT(f64)/STR**;
//! `@` 数值变量、`$` 字符串变量;数组最多 8 维;声明后可赋值。
//! `LET`(`variable/let.html`)是唯一赋值命令,`@A=…` 是它的语法糖。
//!
//! # 取值/赋值通路(引擎取证)
//!
//! `<side-repo>/docs/format-vm-opcodes.md` §3.10(0.495 `yu-ris.exe` sha256
//! `4f5eefa3…`)给出槽位结构(64 字节:kind/动态类型标签/维数/各维长度/
//! 元素总数/三条独立类型数组)与两条硬结论:
//!
//! 1. **写时不转换**:赋值直接改写该槽位的动态类型标签,并按新类型重填整个
//!    数组(标量值填满所有元素)——本文件的 [`VariableStore::write`] 复刻该行为。
//! 2. **读时转换**:INT/FLT 读取时按目标口味互转;STR 读取走名字表。
//!    本内核把「读时转换」实现为:数值类型之间提升为 f64;字符串参与数值运算
//!    时报 [`crate::code::rt::VAR_TYPE`](未取证细节,见 DIV-RT-002)。
//!
//! # 表达式字符串→数值(引擎 opcode 0x69)
//!
//! §3.11:先看 `0x` 前缀走十六进制,否则扫十进制/浮点;扫描后仍有剩余字符
//! 报错。这里实现为 [`Value::cast_to_int`],非法输入返回 `Unimplemented`。

use yu_log::Boundary;

use crate::code;
use crate::diag;

/// 变量空间(源码前缀字节)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VarSpace {
    /// `@`(0x40)数值变量。
    At,
    /// `$`(0x24)字符串变量。
    Dollar,
    /// `` ` ``(0x60)= ERIS 旧式**数值**变量空间(`@G(n)` / `@L(n)`)。
    ///
    /// 证据(官方 0.495 ERIS 语料 4 处,逐条与源码对应):源码
    /// `\DBG.VAR("…", @G(0001))` 编译成 `56 03 00 60 89 04 42 01 00 01 29`
    /// (前缀 0x60、id 1161);YSVR 声明 1161 为 INT 数组 [8192]。
    /// `@L(0101)` 同前缀、id 1163(YSVR: INT [8192])。
    /// 因此该前缀 = 「数值」空间,id 决定具体变量(全局 G / 局部 L 由 YSVR
    /// 的恢复组号区分)。见 DIV-RT-017。
    LegacyNum,
    /// `#`(0x23)= ERIS 旧式**字符串**变量空间(`$G(n)` / `$L(n)`)。
    ///
    /// 同一处源码的 `$G(0001)` → `56 03 00 23 8a 04 …`(id 1162,
    /// YSVR 声明为 STR [8192]);`$L(0001)` → id 1164(STR [8192])。
    LegacyStr,
    /// 其它前缀,原样保留。
    Other(u8),
}

impl VarSpace {
    /// 由前缀字节解析(编译产物里就是源码字符的字节)。
    pub const fn from_prefix(b: u8) -> Self {
        match b {
            0x40 => VarSpace::At,
            0x24 => VarSpace::Dollar,
            0x23 => VarSpace::LegacyStr,
            0x60 => VarSpace::LegacyNum,
            other => VarSpace::Other(other),
        }
    }

    /// 元素类型 → 该类型变量所在的空间(`@` 数值 / `$` 字符串)。
    pub const fn for_elem(ty: ElemType) -> Self {
        match ty {
            ElemType::Int | ElemType::Float => VarSpace::At,
            ElemType::Str => VarSpace::Dollar,
        }
    }

    /// 该空间是否为 ERIS 旧式空间(读取时按 id 的声明类型归一化)。
    pub const fn is_legacy(self) -> bool {
        matches!(self, VarSpace::LegacyNum | VarSpace::LegacyStr)
    }

    /// 前缀字节。
    pub const fn prefix(self) -> u8 {
        match self {
            VarSpace::At => 0x40,
            VarSpace::Dollar => 0x24,
            VarSpace::LegacyStr => 0x23,
            VarSpace::LegacyNum => 0x60,
            VarSpace::Other(b) => b,
        }
    }
}

/// 变量引用:`[前缀][id:u16]`(编译期已把名字消解成 id)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VarRef {
    pub space: VarSpace,
    pub id: u16,
}

impl VarRef {
    pub const fn new(space: VarSpace, id: u16) -> Self {
        Self { space, id }
    }

    /// `@1234` / `$55` 形式,供事件流与诊断。
    pub fn display(&self) -> String {
        format!("{}{}", self.space.prefix() as char, self.id)
    }
}

/// 变量元素类型(与 YSVR 的 `value_type` 1/2/3 一致)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemType {
    Int,
    Float,
    Str,
}

impl ElemType {
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(ElemType::Int),
            2 => Some(ElemType::Float),
            3 => Some(ElemType::Str),
            _ => None,
        }
    }

    pub const fn default_value(self) -> Value {
        match self {
            ElemType::Int => Value::Int(0),
            ElemType::Float => Value::Float(0.0),
            ElemType::Str => Value::Str(Vec::new()),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ElemType::Int => "INT",
            ElemType::Float => "FLT",
            ElemType::Str => "STR",
        }
    }
}

/// 运行时值。字符串保存 **CP932 原始字节**(编码转换属于显示/格式边界)。
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Str(Vec<u8>),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "INT",
            Value::Float(_) => "FLT",
            Value::Str(_) => "STR",
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// 与变量表写入相同的 Int 强转:浮点截断、字符串解析、失败 0。
    ///
    /// 供 `_INT`/`_PINT`/`_DROPFILE_NUM` 这类"按 LET 语义写 int"的分支使用;
    /// 不要用 [`Self::as_int`] 的 `unwrap_or(0)`,那会把浮点/字符串静默写成 0。
    #[must_use]
    pub fn to_int_lossy(&self) -> i64 {
        coerce_int(self)
    }

    /// 官方「整数参数」的收口转换。
    ///
    /// - INT 原样;
    /// - FLT **向零截断** —— 与官方整数路径的 `or 0xC00; fistp qword`
    ///   (`0.495 yu-ris.exe:0x4287e8`,push f64 常量)以及浮点参数求值
    ///   wrapper `0x4268a0` 的收尾转换逐指令对齐;
    /// - STR 维持 `rt.var.type` 致命(此处没有「字符串当计数」的官方证据,
    ///   不静默猜 0)。
    pub fn to_int_param(&self) -> Result<i64, yu_log::Diag> {
        match self {
            Value::Int(v) => Ok(*v),
            Value::Float(v) => Ok(*v as i64),
            Value::Str(_) => Err(diag::fatal(
                code::rt::VAR_TYPE,
                Boundary::Script,
                format!("整数参数收到 {}", self.type_name()),
            )),
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Str(_) => None,
        }
    }

    /// 真值判定:数值非零为真。字符串真值语义未取证(手册未给)。
    pub fn truthy(&self) -> Result<bool, yu_log::Diag> {
        match self {
            Value::Int(v) => Ok(*v != 0),
            Value::Float(v) => Ok(*v != 0.0),
            Value::Str(_) => Err(diag::unimplemented(
                code::rt::UNDETERMINED,
                Boundary::Script,
                "字符串真值语义未取证(手册仅给数值/字符串比较;DIV-RT-002)",
            )),
        }
    }

    pub fn to_event_repr(&self) -> String {
        match self {
            Value::Int(v) => v.to_string(),
            Value::Float(v) => format_float(*v),
            Value::Str(bytes) => format!("{:?}", String::from_utf8_lossy(bytes)),
        }
    }

    /// `+`:`STR+STR` 拼接(手册 `basic/variable.html` 例 6/7:字符串用 `+` 连接);
    /// `INT+INT` i64 环绕(64 位宽度由手册给定,溢出行为未取证 → DIV-RT-002);
    /// 数值混合提升 f64。
    pub fn add(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Str(a), Value::Str(b)) => {
                let mut v = Vec::with_capacity(a.len() + b.len());
                v.extend_from_slice(a);
                v.extend_from_slice(b);
                Ok(Value::Str(v))
            }
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_add(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(Value::Float(a + b)),
                _ => Err(type_mix("+", self, rhs)),
            },
        }
    }

    pub fn sub(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_sub(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(Value::Float(a - b)),
                _ => Err(type_mix("-", self, rhs)),
            },
        }
    }

    pub fn mul(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_mul(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(Value::Float(a * b)),
                _ => Err(type_mix("*", self, rhs)),
            },
        }
    }

    /// `/`。官方 opcode 47(`0x004294ec`)的除零分支**不是**硬件异常:
    ///
    /// - 整数:`or eax,edx; je 0x42954e` → `xor eax,eax` 把结果写 0,
    ///   根本不调用 `__alldiv`(`expr_handlers.txt` opcode 47);
    /// - 浮点:`fcom [0x58ecf8]; je 0x429589` 直接跳到出口,结果保持
    ///   被除数不变(既不产生 ±Inf 也不产生 NaN)。
    ///
    /// 旧实现按 x87/CRT 硬件异常报 Fatal 是误判(DIV-RT-003 勘误,
    /// 2026-11-01 依 REA 反汇编收口)。
    pub fn div(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(_), Value::Int(0)) => Ok(Value::Int(0)),
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_div(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(0.0)) => Ok(Value::Float(a)),
                (Some(a), Some(b)) => Ok(Value::Float(a / b)),
                _ => Err(type_mix("/", self, rhs)),
            },
        }
    }

    /// `%`。opcode 37(`0x004295a0`)与 `/` 同构:整数除数为 0 时直接写 0
    /// (`je 0x429602`);浮点模式直接跳到出口(保持被除数)。
    pub fn rem(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(_), Value::Int(0)) => Ok(Value::Int(0)),
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_rem(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(0.0)) => Ok(Value::Float(a)),
                (Some(a), Some(b)) => Ok(Value::Float(a % b)),
                _ => Err(type_mix("%", self, rhs)),
            },
        }
    }

    /// `==`。数值比较与字符串逐字节比较(手册 `control/if.html` 例 2)。
    /// 字符串与数值互比未取证 → 报 `VAR_TYPE`。
    pub fn eq(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        match (self, rhs) {
            (Value::Str(a), Value::Str(b)) => Ok(a == b),
            (Value::Int(a), Value::Int(b)) => Ok(a == b),
            (Value::Float(a), Value::Float(b)) => Ok(a == b),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(a == b),
                _ => Err(type_mix("==", self, rhs)),
            },
        }
    }

    pub fn ne(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(!self.eq(rhs)?)
    }

    /// 排序比较用的数值槽。
    ///
    /// 字符串按 **0** 参与:官方 `FUN_0042894c`(`0x42894c`)把字符串压进
    /// 表达式栈时,64 位数值槽 `0x7b41c0/0x7b41c4` 两半都清零,类型标签
    /// `0x7b91c2` 只写字符串池索引;`<`/`>`/`<=`/`>=` 处理体
    /// (`0x429244`/`0x4291a8`/`0x429374`/`0x4292dc`)只读数值槽、没有
    /// 字符串分支。因此 `$name < 8192` 在官方是 `0 < 8192`。
    fn ordering_number(&self) -> f64 {
        match self {
            Value::Int(v) => *v as f64,
            Value::Float(v) => *v,
            Value::Str(_) => 0.0,
        }
    }

    /// 排序比较。数值口径;字符串取 [`Self::ordering_number`] 的 0。
    fn cmp(&self, rhs: &Value) -> Result<std::cmp::Ordering, yu_log::Diag> {
        let (a, b) = (self.ordering_number(), rhs.ordering_number());
        Ok(match a.partial_cmp(&b) {
            Some(o) => o,
            None => std::cmp::Ordering::Greater,
        })
    }

    pub fn lt(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? == std::cmp::Ordering::Less)
    }
    pub fn le(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? != std::cmp::Ordering::Greater)
    }
    pub fn gt(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? == std::cmp::Ordering::Greater)
    }
    pub fn ge(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? != std::cmp::Ordering::Less)
    }

    /// 位运算(仅 INT;旁线 §3.9.2:65/79/94 只有整数分支,无浮点分支)。
    pub fn bitand(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a & b)),
            _ => Err(type_mix("&", self, rhs)),
        }
    }
    pub fn bitor(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a | b)),
            _ => Err(type_mix("|", self, rhs)),
        }
    }
    pub fn bitxor(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a ^ b)),
            _ => Err(type_mix("^", self, rhs)),
        }
    }

    /// `&&` / `||`(手册 `control/if.html`:两侧表达式先行求值,无短路)。
    pub fn logand(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        Ok(Value::Int((self.truthy()? && rhs.truthy()?) as i64))
    }
    pub fn logor(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        Ok(Value::Int((self.truthy()? || rhs.truthy()?) as i64))
    }

    pub fn neg(&self) -> Result<Value, yu_log::Diag> {
        match self {
            Value::Int(v) => Ok(Value::Int(v.wrapping_neg())),
            Value::Float(v) => Ok(Value::Float(-v)),
            Value::Str(_) => Err(type_mix("unary -", self, self)),
        }
    }

    /// `$()`(opcode 0x73):INT → 十进制;FLT → `%f`(六位小数)。
    ///
    /// 证据:`<side-repo>/docs/format-vm-opcodes.md` §3.22 —— 引擎字符串化
    /// 浮点用格式串 `%f`(字面量 `0x8081f0`),故 `1.5` → `"1.500000"`。
    /// 手册 `basic/variable.html` 例 1/3 只用整数。
    pub fn cast_to_str(&self) -> Result<Value, yu_log::Diag> {
        Ok(match self {
            Value::Str(_) => self.clone(),
            Value::Int(v) => Value::Str(v.to_string().into_bytes()),
            Value::Float(v) => Value::Str(format!("{v:.6}").into_bytes()),
        })
    }

    /// `@()`(opcode 0x69):字符串 → 数值。
    ///
    /// §3.11:`0x` 前缀按十六进制;否则十进制/浮点。含非法字符 → 引擎报错;
    /// 手册称 β 版行为「不確定」(DIV-RT-002)。这里返回 `Unimplemented`。
    pub fn cast_to_int(&self) -> Result<Value, yu_log::Diag> {
        match self {
            Value::Int(_) => Ok(self.clone()),
            Value::Float(v) => Ok(Value::Int(*v as i64)),
            Value::Str(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                let t = text.trim();
                // 官方 0x4289d4:先扫「`.`/`-`/数字」,扫完**指针等于串尾**
                // 才算合法;空串扫 0 字节即到尾部 ⇒ 走十进制解析,结果为 0。
                // 语料 `es_scenario_macro.yst pc43` 每帧 `@("")` 依赖此行为。
                if t.is_empty() {
                    return Ok(Value::Int(0));
                }
                let parsed =
                    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                        i64::from_str_radix(hex, 16).ok()
                    } else if t.contains('.') {
                        t.parse::<f64>().ok().map(|v| v as i64)
                    } else {
                        t.parse::<i64>().ok()
                    };
                match parsed {
                    Some(v) => Ok(Value::Int(v)),
                    None => Err(diag::unimplemented(
                        code::rt::UNDETERMINED,
                        Boundary::Script,
                        format!("字符串转数值失败:{t:?}(手册:β 版不確定;DIV-RT-002)"),
                    )),
                }
            }
        }
    }
}

/// 浮点事件表示(稳定):整数值省略小数,其余用最短可回读表示。
fn format_float(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v:?}")
    }
}

fn type_mix(op: &str, a: &Value, b: &Value) -> yu_log::Diag {
    // 带上实际操作数:只报类型名时,字符串是数字、空串还是名字无从判断,
    // 取证和复现都得回脚本重跑。
    fn show(value: &Value) -> String {
        match value {
            Value::Int(v) => v.to_string(),
            Value::Float(v) => format!("{v:?}"),
            Value::Str(bytes) => {
                let head = &bytes[..bytes.len().min(32)];
                let text: String = head
                    .iter()
                    .map(|&b| if (0x20..0x7F).contains(&b) { b as char } else { '.' })
                    .collect();
                format!("STR(len={} \"{}\")", bytes.len(), text)
            }
        }
    }
    diag::unimplemented(
        code::rt::VAR_TYPE,
        Boundary::Script,
        format!(
            "{op} 两侧类型不支持:{} {op} {}(引擎读时转换细节未取证;DIV-RT-002)",
            show(a),
            show(b)
        ),
    )
}

/// Compact typed storage backing a [`VarSlot`].
///
/// Scalar integers are stored inline (`ScalarInt(i64)`) with zero heap allocation or indirection;
/// integer arrays use 8-byte `i64` elements instead of 24-byte `Value` enums (3× denser cache).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SlotData {
    ScalarInt(i64),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Str(Vec<Vec<u8>>),
}

/// 一个已声明变量槽:元素类型 + 各维长度 + 行主序数据。
#[derive(Clone, Debug, PartialEq)]
pub struct VarSlot {
    pub ty: ElemType,
    pub dims: Vec<usize>,
    pub(crate) storage: SlotData,
}

impl VarSlot {
    pub fn new(ty: ElemType, dims: &[usize], init: &Value) -> Self {
        let storage = match ty {
            ElemType::Int if dims.is_empty() => SlotData::ScalarInt(coerce_int(init)),
            ElemType::Int => SlotData::Int(vec![coerce_int(init); element_count(dims)]),
            ElemType::Float => SlotData::Float(vec![coerce_float(init); element_count(dims)]),
            ElemType::Str => SlotData::Str(vec![coerce_str(init); element_count(dims)]),
        };
        Self {
            ty,
            dims: dims.to_vec(),
            storage,
        }
    }

    #[inline(always)]
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.storage {
            SlotData::ScalarInt(_) => 1,
            SlotData::Int(v) => v.len(),
            SlotData::Float(v) => v.len(),
            SlotData::Str(v) => v.len(),
        }
    }

    /// First element as a boxed `Value`, if non-empty.
    pub fn first_value(&self) -> Option<Value> {
        if self.len() == 0 {
            None
        } else {
            Some(self.get_value(0))
        }
    }

    /// Materialize boxed `Value` elements (used by save/snapshot serialization).
    pub fn to_values(&self) -> Vec<Value> {
        match &self.storage {
            SlotData::ScalarInt(v) => vec![Value::Int(*v)],
            SlotData::Int(v) => v.iter().copied().map(Value::Int).collect(),
            SlotData::Float(v) => v.iter().copied().map(Value::Float).collect(),
            SlotData::Str(v) => v.iter().cloned().map(Value::Str).collect(),
        }
    }

    #[inline]
    fn get_value(&self, flat: usize) -> Value {
        match &self.storage {
            SlotData::ScalarInt(v) => Value::Int(*v),
            SlotData::Int(v) => Value::Int(v[flat]),
            SlotData::Float(v) => Value::Float(v[flat]),
            SlotData::Str(v) => Value::Str(v[flat].clone()),
        }
    }

    #[inline]
    fn set_value(&mut self, flat: usize, value: &Value) {
        match &mut self.storage {
            SlotData::ScalarInt(v) => *v = coerce_int(value),
            SlotData::Int(v) => v[flat] = coerce_int(value),
            SlotData::Float(v) => v[flat] = coerce_float(value),
            SlotData::Str(v) => v[flat] = coerce_str(value),
        }
    }

    #[inline]
    fn set_value_owned(&mut self, flat: usize, value: Value) {
        match &mut self.storage {
            SlotData::ScalarInt(v) => *v = coerce_int(&value),
            SlotData::Int(v) => v[flat] = coerce_int(&value),
            SlotData::Float(v) => v[flat] = coerce_float(&value),
            SlotData::Str(v) => v[flat] = coerce_str_owned(value),
        }
    }
}

#[inline]
fn coerce_int(v: &Value) -> i64 {
    match v {
        Value::Int(i) => *i,
        Value::Float(f) => trunc_f64_to_i64(*f),
        Value::Str(s) => String::from_utf8_lossy(s).trim().parse::<i64>().unwrap_or(0),
    }
}

#[inline]
fn coerce_float(v: &Value) -> f64 {
    match v {
        Value::Int(i) => *i as f64,
        Value::Float(f) => *f,
        Value::Str(s) => String::from_utf8_lossy(s).trim().parse::<f64>().unwrap_or(0.0),
    }
}

#[inline]
fn coerce_str(v: &Value) -> Vec<u8> {
    match v {
        Value::Str(s) => s.clone(),
        Value::Int(i) => i.to_string().into_bytes(),
        Value::Float(f) => format!("{f:.6}").into_bytes(),
    }
}

#[inline]
fn coerce_str_owned(v: Value) -> Vec<u8> {
    match v {
        Value::Str(s) => s,
        Value::Int(i) => i.to_string().into_bytes(),
        Value::Float(f) => format!("{f:.6}").into_bytes(),
    }
}

/// 浮点 → int 的官方口径(x87 `FISTP qword`)。
///
/// v555 LET 的 int 求值器 `0x420cf4` 置 FPU `RC=11`(向零)后
/// `fistp qword`;超出 i64 范围或 NaN/Inf 时写整数不定值
/// `0x8000000000000000`(= `i64::MIN`)。Rust `as i64` 会饱和到边界,
/// 与 x87 不同;这里显式按官方不定值处理(DIV-RT-077)。
fn trunc_f64_to_i64(f: f64) -> i64 {
    const TWO63: f64 = 9_223_372_036_854_775_808.0;
    if f.is_finite() && f < TWO63 && f >= -TWO63 {
        f as i64
    } else {
        i64::MIN
    }
}

fn element_count(dims: &[usize]) -> usize {
    if dims.is_empty() {
        1
    } else {
        // checked 乘积 + 防御上限(任务书 E R7:畸形维长不再触发
        // 乘法回绕/巨型分配 panic)。上限不是引擎语义,是内核自保:
        // 2^26 元素(int = 512 MiB)远超任何真实声明。
        const MAX_ELEMS: usize = 1 << 26;
        dims.iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .filter(|n| *n <= MAX_ELEMS)
            .unwrap_or(MAX_ELEMS)
    }
}

/// 行主序线性化(最后一维最快)。
///
/// 证据:`docs/format-vm-opcodes.md` §3.10 末尾
/// `flat = Σ_k index[k] · Π_{j>k} dims[j]`。
pub fn linear_offset(dims: &[usize], indices: &[i64]) -> Result<usize, yu_log::Diag> {
    linear_offset_for(None, dims, indices)
}

/// 数组下标越界/负值的官方错误诊断。
///
/// 证据(2026-11-25):
/// - 0.495 表达式区 `0x4284ac..0x4284bb`:`mov ebp,[index]` / `mov esi,[dim]`
///   / `dec esi` / `cmp ebp,esi` / `ja 0x42857a`。`ja` 是**无符号**比较,
///   负下标按 32 位巨值参与比较 ⇒ 与正越界走同一错误 `0x1a202`
///   (`0x42857a push 0x1a202`)。
/// - `FUN_00465cdc(0x1a202,1)` → `FUN_004612b0` 弹官方错误对话框(返回后
///   继续;DIV-RT-043 已证「报一次 + 让出 + 继续」)。
/// - 手册错误文案:「配列に指定した要素値が、配列サイズを超えているか、
///   負の値を指定しています。」——负值与越界是同一错误。
///
/// 因此这里用 `Recoverable`(不是 `Unimplemented`):官方语义已取证,只剩
/// 「内核对空数组/64 位高位截断不复刻越界内存访问」的安全差异。
fn array_index_bounds_error(
    var: Option<VarRef>,
    k: usize,
    idx: i64,
    dim: usize,
    dims: &[usize],
    negative: bool,
) -> yu_log::Diag {
    let who = var.map(|v| format!("{} ", v.display())).unwrap_or_default();
    let detail = if negative && dim == 0 {
        // 官方 `dim-1` 在 32 位下溢成 0xFFFFFFFF,`index=-1` 与它相等 ⇒
        // `ja` 不跳,随后按 flat 越界读。内核不复刻该越界(安全边界)。
        format!(
            "{who}下标[{k}] 为负:{idx}(维长 {dims:?});官方 0x4284b9 的无符号比较在维长 0 时下溢放行,\
             随后越界读;内核对空数组拒绝越界访问(DIV-RT-002)"
        )
    } else if negative {
        format!(
            "{who}下标[{k}] 为负:{idx}(维长 {dims:?});官方按无符号越界报 0x1a202\
             (0.495 0x4284b9 cmp/ja;手册「負の値を指定」),本次访问忽略(DIV-RT-002)"
        )
    } else {
        format!(
            "{who}下标[{k}]={idx} 越界(第 {k} 维长度 {dim},全维 {dims:?});\
             官方报 0x1a202 并走脚本错误路径,本次访问忽略(DIV-RT-002)"
        )
    };
    diag::recoverable(code::rt::VAR_SHAPE, Boundary::Script, detail)
}

/// 同 [`linear_offset`],但诊断里带上变量标识。
pub fn linear_offset_for(
    var: Option<VarRef>,
    dims: &[usize],
    indices: &[i64],
) -> Result<usize, yu_log::Diag> {
    if indices.len() != dims.len() {
        return Err(diag::fatal(
            code::rt::VAR_SHAPE,
            Boundary::Script,
            format!(
                "数组维数不匹配:目标 {} 维,给了 {} 个下标",
                dims.len(),
                indices.len()
            ),
        ));
    }
    let mut flat: usize = 0;
    for (k, (&dim, &idx)) in dims.iter().zip(indices.iter()).enumerate() {
        if idx < 0 {
            return Err(array_index_bounds_error(var, k, idx, dim, dims, true));
        }
        let idx = idx as usize;
        if idx >= dim {
            // 官方判据 `index > dims-1` → 0x1a202;越界与负值同一错误。
            // 商业语料实测存在越界访问(常见于「先声明 1 长度数组、再按
            // 运行期长度用」)。按 DIV-RT-043:报一次 + 该次访问作废。
            return Err(array_index_bounds_error(var, k, idx as i64, dim, dims, false));
        }
        flat = flat * dim + idx;
    }
    Ok(flat)
}

/// 多维数组的**前缀下标**线性化:`rank = indices.len()`。
///
/// 官方引擎的线性化循环 rank 取自“已收下标个数”(旁线
/// `format-vm-opcodes.md` §3.10 `0x7b4173`),因此 `[256,256]` 的
/// `@1177` 用单下标 `@1177[129]` 时落在 flat=129,而不是行 129。
/// 只允许下标数 ≤ 声明维数;多给仍是形状错误。
pub fn linear_offset_prefix_for(
    var: Option<VarRef>,
    dims: &[usize],
    indices: &[i64],
) -> Result<usize, yu_log::Diag> {
    if indices.len() > dims.len() {
        return Err(diag::fatal(
            code::rt::VAR_SHAPE,
            Boundary::Script,
            format!(
                "数组维数不匹配:目标 {} 维,给了 {} 个下标",
                dims.len(),
                indices.len()
            ),
        ));
    }
    let mut flat: usize = 0;
    for (k, &idx) in indices.iter().enumerate() {
        let dim = dims[k];
        if idx < 0 {
            return Err(array_index_bounds_error(var, k, idx, dim, dims, true));
        }
        let idx = idx as usize;
        if idx >= dim {
            return Err(array_index_bounds_error(var, k, idx as i64, dim, dims, false));
        }
        flat = flat * dim + idx;
    }
    Ok(flat)
}

/// 变量域:声明、读、写。键 = `(space,id)`。
///
/// # 扁平 slab(热路径去哈希)
///
/// `read`/`write` 是逐命令热路径:ERIS 场景构建帧实测单帧 52.7 万次 `LET`。
/// 旧实现每次都算 `(VarSpace, u16)` 元组的哈希再查 `FxHashMap`。
///
/// 变量 id 由 `ysv.ybn` 声明,实测分布很窄(ERIS 语料 548..4595,跨度 4048、
/// 实际条目 1781)——够直接数组索引。`id` 本身就是 `u16`,所以
/// `dense[space][id]` 可以覆盖**全部** id:
///
/// - `dense[space]`:`Vec<Option<Box<VarSlot>>>`,下标 = id,零哈希零探测;
/// - `overflow`:仅为防御保留(当前 `id: u16 ⇒ DENSE_CAP = 65536` 恒覆盖),
///   保持「任意 id 都正确」这一约束不被数组上限破坏。
///
/// 与单一哈希表**语义完全等价**:`declare`/`remove`/`iter` 都覆盖两级。
/// 依据:旁线 `docs/architecture.md` §6.1「变量用扁平 slab(按域预分配),
/// 避免哈希表查找」。数组按需增长(首次声明到该 id 才 `resize`),
/// ERIS 实测到 4596 项 × 8 字节 = 37 KB。
#[derive(Clone, Debug, Default)]
pub struct VariableStore {
    /// Direct unboxed slot array (index 0 = numeric `@`, index 1 = string `$`).
    dense: [Vec<Option<VarSlot>>; 2],
    /// `id >= DENSE_CAP` 的兜底(当前不可达,见类型文档)。
    overflow: rustc_hash::FxHashMap<(VarSpace, u16), VarSlot>,
    /// 每次可观察状态变化 +1。`VARACT[INIT]` 的“同掩码且期间无写入”
    /// 快速路径用它判断是否需要真的重建全局槽。
    generation: u64,
    /// 多维数组允许用较少下标访问(v555 商业剧本;由 VM 从
    /// [`SemanticProfile::partial_index`] 注入,旧版保持 false)。
    pub partial_index: bool,
}

/// `dense` 的索引上限 = `u16` 全域(`VarRef::id` 是 `u16`,故全覆盖)。
const DENSE_CAP: usize = u16::MAX as usize + 1;

/// `VarSpace` → `dense` 下标(数值域 = 0,字符串域 = 1)。
///
/// `LegacyNum`/`LegacyStr` 只是**编码前缀**不同,正常路径已由
/// `canonical_var` 归一;这里再折叠一次,保证任何调用顺序都不会把同一个
/// 变量分裂成两个槽。
#[inline(always)]
fn dense_index(space: VarSpace) -> usize {
    match space {
        VarSpace::Dollar | VarSpace::LegacyStr => 1,
        _ => 0,
    }
}

impl VariableStore {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline(always)]
    fn cell(&self, r: VarRef) -> Option<&VarSlot> {
        let index = usize::from(r.id);
        if index >= DENSE_CAP {
            return self.overflow.get(&(r.space, r.id));
        }
        self.dense[dense_index(r.space)]
            .get(index)
            .and_then(Option::as_ref)
    }

    #[inline(always)]
    fn cell_mut(&mut self, r: VarRef) -> Option<&mut VarSlot> {
        let index = usize::from(r.id);
        if index >= DENSE_CAP {
            return self.overflow.get_mut(&(r.space, r.id));
        }
        self.dense[dense_index(r.space)]
            .get_mut(index)
            .and_then(Option::as_mut)
    }

    pub fn is_declared(&self, r: VarRef) -> bool {
        self.cell(r).is_some()
    }

    /// Zero-indirection scalar integer read for `@id` (numeric space).
    #[inline(always)]
    pub fn scalar_int_at(&self, id: u16) -> Option<i64> {
        match self.dense[0].get(usize::from(id)) {
            Some(Some(VarSlot {
                storage: SlotData::ScalarInt(v),
                ..
            })) => Some(*v),
            _ => None,
        }
    }

    /// 标量整数快速读取(表达式热路径):非标量/非 INT 返回 `None`,
    /// 调用方回退到通用 [`Self::read`](保持类型与错误语义)。
    #[inline(always)]
    pub fn scalar_int(&self, r: VarRef) -> Option<i64> {
        match self.cell(r)? {
            VarSlot {
                storage: SlotData::ScalarInt(v),
                ..
            } => Some(*v),
            _ => None,
        }
    }

    pub fn slot(&self, r: VarRef) -> Option<&VarSlot> {
        self.cell(r)
    }

    /// 按**槽号**查找变量(不依赖表达式编码里的 `@`/`$` 前缀)。
    ///
    /// v555 的 `_STR(slot, index)` / `_INT(slot, index)` 只用槽号访问
    /// 变量表(官方 `DAT_0087258c[slot]`);宏调用把 `$array[0]` 这样的
    /// 引用作为参数传递时,`_PINT(2)` 得到的也是槽号。`prefer` 指定优先
    /// 空间(字符串读取优先 `$`,数值读取优先 `@`),找不到再试另一侧。
    #[must_use]
    pub fn find_by_id(&self, id: u16, prefer: VarSpace) -> Option<VarRef> {
        let index = usize::from(id);
        let prefer_str = matches!(prefer, VarSpace::Dollar | VarSpace::LegacyStr);
        let order = if prefer_str { [1usize, 0] } else { [0usize, 1] };
        if index < DENSE_CAP {
            for table in order {
                if self.dense[table]
                    .get(index)
                    .and_then(Option::as_ref)
                    .is_some()
                {
                    let space = if table == 1 {
                        VarSpace::Dollar
                    } else {
                        VarSpace::At
                    };
                    return Some(VarRef { space, id });
                }
            }
        }
        for table in order {
            let space = if table == 1 {
                VarSpace::Dollar
            } else {
                VarSpace::At
            };
            if self.overflow.contains_key(&(space, id)) {
                return Some(VarRef { space, id });
            }
        }
        None
    }

    pub fn declare(&mut self, r: VarRef, ty: ElemType, dims: &[usize], init: &Value) {
        let slot = VarSlot::new(ty, dims, init);
        let index = usize::from(r.id);
        if index >= DENSE_CAP {
            self.overflow.insert((r.space, r.id), slot);
        } else {
            let table = &mut self.dense[dense_index(r.space)];
            if table.len() <= index {
                table.resize_with(index + 1, || None);
            }
            table[index] = Some(slot);
        }
        self.bump();
    }

    /// 声明并**尽量复用已有存储**:类型/维数不变时只重置元素值。
    ///
    /// 与 [`Self::declare`] 的可观察状态相同(每个元素 = `coerce(ty, init)`、
    /// 同 type/dims);区别是不重新分配 Vec。`VARACT[INIT]` 在启动脚本里
    /// 被循环调用数万次,原实现每次重建所有全局槽是首帧 2s 的主因。
    pub fn reset_declared(&mut self, r: VarRef, ty: ElemType, dims: &[usize], init: &Value) {
        if let Some(slot) = self.cell_mut(r) {
            if slot.ty == ty && slot.dims.as_slice() == dims {
                match &mut slot.storage {
                    SlotData::ScalarInt(v) => *v = coerce_int(init),
                    SlotData::Int(v) => v.fill(coerce_int(init)),
                    SlotData::Float(v) => v.fill(coerce_float(init)),
                    SlotData::Str(v) => v.fill(coerce_str(init)),
                }
                self.bump();
                return;
            }
        }
        self.declare(r, ty, dims, init);
    }

    /// Direct `@id` scalar integer reset (bypasses `VarSpace` and `DENSE_CAP` branching).
    #[inline(always)]
    pub fn reset_declared_scalar_int_at(&mut self, id: u16, init: i64) {
        if let Some(Some(VarSlot {
            storage: SlotData::ScalarInt(v),
            ..
        })) = self.dense[0].get_mut(usize::from(id))
        {
            *v = init;
            self.generation = self.generation.wrapping_add(1);
            return;
        }
        self.declare(
            VarRef::new(VarSpace::At, id),
            ElemType::Int,
            &[],
            &Value::Int(init),
        );
    }

    /// Fast scalar integer declaration/reset: direct inline `i64` store with zero allocation.
    #[inline(always)]
    pub fn reset_declared_scalar_int(&mut self, r: VarRef, init: i64) {
        if let Some(slot) = self.cell_mut(r) {
            if let SlotData::ScalarInt(v) = &mut slot.storage {
                *v = init;
                self.bump();
                return;
            }
        }
        self.declare(r, ElemType::Int, &[], &Value::Int(init));
    }

    /// 可观察状态代号(写入/声明/删除/改长度都会改变它)。
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn bump(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// 改变一维数组长度,**保留已有元素**(新增元素取类型零值)。
    ///
    /// 手册 `variable/varact.html` 例 9/10:`DIMSIZE` 只改「数组大小」;
    /// ERIS 的 `VAR.ADD` 宏依赖它做追加(`DIMSIZE+=1` → 写末元素),
    /// 若重填整个数组会把先前追加的元素抹掉(实测:13 次追加只剩最后 1 个)。
    pub fn resize_1d(&mut self, r: VarRef, new_len: usize) -> Result<(), yu_log::Diag> {
        // 防御上限:脚本给的 DIMSIZE 值超出 2^26 ⇒ 拒绝(畸形脚本,任务书 E
        // R7;真实声明最大 .TX.MAX=4096)。不是引擎语义,是内核自保。
        const MAX_ELEMS: usize = 1 << 26;
        if new_len > MAX_ELEMS {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                format!("DIMSIZE 新长度 {new_len} 超出防御上限 {MAX_ELEMS}(畸形脚本)"),
            ));
        }
        let Some(slot) = self.cell_mut(r) else {
            return Err(diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!("DIMSIZE 目标未声明 {}", r.display()),
            ));
        };
        if slot.dims.len() != 1 {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                format!("DIMSIZE 只支持一维数组,目标 {} 维", slot.dims.len()),
            ));
        }
        let old = slot.dims[0];
        if new_len == old {
            return Ok(());
        }
        match &mut slot.storage {
            SlotData::Int(v) => v.resize(new_len, 0),
            SlotData::Float(v) => v.resize(new_len, 0.0),
            SlotData::Str(v) => v.resize(new_len, Vec::new()),
            SlotData::ScalarInt(_) => unreachable!("1D array cannot use ScalarInt"),
        }
        slot.dims[0] = new_len;
        self.bump();
        Ok(())
    }

    /// 一维数组的 PUSH/POP(在 `pos` 处插入/删除一个元素,长度不变,
    /// 空出的位置填类型零值)。
    ///
    /// 与旧实现(整数组读成 `Vec<Value>`、clone、逐元素写回)可观察状态
    /// 相同;这里用切片 rotate 原地搬运,不分配、不 clone 元素。
    /// 证据:手册 `variable/varact.html` 例 9/10 的 `PUSH/POP` 语义。
    pub fn shift_1d(&mut self, r: VarRef, pos: usize, push: bool) -> Result<(), yu_log::Diag> {
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::unimplemented(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!("PUSH/POP 目标未声明 {}", r.display()),
            )
        })?;
        if slot.dims.len() != 1 {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                "PUSH/POP 只支持一维数组",
            ));
        }
        let n = slot.dims[0];
        if n > 0 {
            let p = pos.min(n - 1);
            match &mut slot.storage {
                SlotData::Int(v) => {
                    if push {
                        v[p..n].rotate_right(1);
                        v[p] = 0;
                    } else {
                        v[p..n].rotate_left(1);
                        v[n - 1] = 0;
                    }
                }
                SlotData::Float(v) => {
                    if push {
                        v[p..n].rotate_right(1);
                        v[p] = 0.0;
                    } else {
                        v[p..n].rotate_left(1);
                        v[n - 1] = 0.0;
                    }
                }
                SlotData::Str(v) => {
                    if push {
                        v[p..n].rotate_right(1);
                        v[p].clear();
                    } else {
                        v[p..n].rotate_left(1);
                        v[n - 1].clear();
                    }
                }
                SlotData::ScalarInt(_) => unreachable!("1D array cannot use ScalarInt"),
            }
        }
        self.bump();
        Ok(())
    }

    /// 声明若不存在(用于 YSVR 初值镜像与声明命令)。
    pub fn declare_if_absent(&mut self, r: VarRef, ty: ElemType, dims: &[usize], init: &Value) {
        if self.cell(r).is_some() {
            return;
        }
        self.declare(r, ty, dims, init);
    }

    pub fn remove(&mut self, r: VarRef) -> Option<VarSlot> {
        let index = usize::from(r.id);
        let removed = if index >= DENSE_CAP {
            self.overflow.remove(&(r.space, r.id))
        } else {
            let table = &mut self.dense[dense_index(r.space)];
            table.get_mut(index).and_then(Option::take)
        };
        if removed.is_some() {
            self.bump();
        }
        removed
    }

    /// 数组元素的物理下标。空下标 = 全 0;v555 允许前缀下标。
    #[inline]
    fn flat_offset(
        partial_index: bool,
        r: VarRef,
        dims: &[usize],
        indices: &[i64],
    ) -> Result<usize, yu_log::Diag> {
        if dims.len() == 1 && indices.len() == 1 {
            let idx = indices[0];
            if idx >= 0 && (idx as usize) < dims[0] {
                return Ok(idx as usize);
            }
        } else if dims.len() == 2 && indices.len() == 2 {
            let i0 = indices[0];
            let i1 = indices[1];
            if i0 >= 0 && i1 >= 0 && (i0 as usize) < dims[0] && (i1 as usize) < dims[1] {
                return Ok((i0 as usize) * dims[1] + (i1 as usize));
            }
        }
        if indices.is_empty() {
            if dims.iter().all(|&d| d > 0) {
                return Ok(0);
            }
            let zeros: smallvec::SmallVec<[i64; 4]> = smallvec::smallvec![0i64; dims.len()];
            linear_offset_for(Some(r), dims, &zeros)
        } else if partial_index && indices.len() < dims.len() {
            linear_offset_prefix_for(Some(r), dims, indices)
        } else {
            linear_offset_for(Some(r), dims, indices)
        }
    }

    /// Fast integer element read (scalar or array): direct `i64` access with zero `Value` boxing.
    /// Returns `Ok(None)` for non-`Int` slots so callers fall back to [`Self::read`].
    #[inline(always)]
    pub fn read_int(&self, r: VarRef, indices: &[i64]) -> Result<Option<i64>, yu_log::Diag> {
        let slot = self.cell(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "读取未声明变量 {}(引擎错误「変数を初期化しないで使用しようとしました。」;                     声明来自工程 ysv/声明命令)",
                    r.display()
                ),
            )
        })?;
        match &slot.storage {
            SlotData::ScalarInt(v) if indices.is_empty() => Ok(Some(*v)),
            SlotData::ScalarInt(_) => {
                // Non-empty indices on scalar: let flat_offset produce the exact shape error.
                let _ = Self::flat_offset(self.partial_index, r, &slot.dims, indices)?;
                unreachable!()
            }
            SlotData::Int(v) => {
                let flat = Self::flat_offset(self.partial_index, r, &slot.dims, indices)?;
                Ok(Some(v[flat]))
            }
            SlotData::Float(_) | SlotData::Str(_) => Ok(None),
        }
    }

    /// Zero-copy string element borrow (scalar or array): avoids cloning multi-KB `Vec<u8>`
    /// strings in `VARINFO`/`VARACT` hot loops. Returns `Ok(None)` for non-`Str` slots.
    #[inline]
    pub fn read_str(&self, r: VarRef, indices: &[i64]) -> Result<Option<&[u8]>, yu_log::Diag> {
        let slot = self.cell(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "读取未声明变量 {}(引擎错误「変数を初期化しないで使用しようとしました。」; 声明来自工程 ysv/声明命令)",
                    r.display()
                ),
            )
        })?;
        let SlotData::Str(v) = &slot.storage else {
            return Ok(None);
        };
        let flat = if slot.is_scalar() && indices.is_empty() {
            0
        } else {
            Self::flat_offset(self.partial_index, r, &slot.dims, indices)?
        };
        Ok(v.get(flat).map(Vec::as_slice))
    }

    #[inline(always)]
    fn apply_int_op(cur: i64, code: u8, rhs: i64) -> i64 {
        match code {
            0 => rhs,
            1 => cur.wrapping_add(rhs),
            2 => cur.wrapping_sub(rhs),
            3 => cur.wrapping_mul(rhs),
            6 => cur & rhs,
            7 => cur | rhs,
            8 => cur ^ rhs,
            _ => unreachable!(),
        }
    }

    /// Direct `@id` scalar integer write/compound-assign (`=`, `+=`, `-=`, `*=`, `&=`, `|=`, `^=`).
    /// Returns `true` on fast hit; `false` triggers fallback to `op_let`.
    #[inline(always)]
    pub fn write_scalar_int_at_fast(&mut self, id: u16, code: u8, rhs: i64) -> bool {
        if !matches!(code, 0 | 1 | 2 | 3 | 6 | 7 | 8) {
            return false;
        }
        if let Some(Some(VarSlot {
            storage: SlotData::ScalarInt(cur),
            ..
        })) = self.dense[0].get_mut(usize::from(id))
        {
            *cur = Self::apply_int_op(*cur, code, rhs);
            self.generation = self.generation.wrapping_add(1);
            return true;
        }
        false
    }

    /// Direct `@id` 1D integer array write/compound-assign. Returns `true` on fast in-bounds hit.
    #[inline(always)]
    pub fn write_array1_int_at_fast(&mut self, id: u16, i0: i64, code: u8, rhs: i64) -> bool {
        if !matches!(code, 0 | 1 | 2 | 3 | 6 | 7 | 8) {
            return false;
        }
        let Ok(u0) = usize::try_from(i0) else {
            return false;
        };
        if let Some(Some(slot)) = self.dense[0].get_mut(usize::from(id)) {
            if let SlotData::Int(v) = &mut slot.storage {
                if slot.dims.len() == 1 && u0 < slot.dims[0] {
                    v[u0] = Self::apply_int_op(v[u0], code, rhs);
                    self.generation = self.generation.wrapping_add(1);
                    return true;
                }
            }
        }
        false
    }

    /// Direct `@id` 2D integer array write/compound-assign. Returns `true` on fast in-bounds hit.
    #[inline(always)]
    pub fn write_array2_int_at_fast(
        &mut self,
        id: u16,
        i0: i64,
        i1: i64,
        code: u8,
        rhs: i64,
    ) -> bool {
        if !matches!(code, 0 | 1 | 2 | 3 | 6 | 7 | 8) {
            return false;
        }
        let (Ok(u0), Ok(u1)) = (usize::try_from(i0), usize::try_from(i1)) else {
            return false;
        };
        if let Some(Some(slot)) = self.dense[0].get_mut(usize::from(id)) {
            if let SlotData::Int(v) = &mut slot.storage {
                if slot.dims.len() == 2 && u0 < slot.dims[0] && u1 < slot.dims[1] {
                    let flat = u0 * slot.dims[1] + u1;
                    v[flat] = Self::apply_int_op(v[flat], code, rhs);
                    self.generation = self.generation.wrapping_add(1);
                    return true;
                }
            }
        }
        false
    }

    /// Fast path for scalar integer `LET` (`=`, `+=`, `-=`, `*=`, `&=`, `|=`, `^=`).
    /// Returns `Ok(false)` if the slot is non-scalar, non-Int, or the op code is `/` / `%`,
    /// letting callers fall back to [`Self::write_int_op`]/[`Self::write_owned`].
    #[inline(always)]
    pub fn write_scalar_int_op(
        &mut self,
        r: VarRef,
        code: u8,
        rhs: i64,
    ) -> Result<bool, yu_log::Diag> {
        if !matches!(code, 0 | 1 | 2 | 3 | 6 | 7 | 8) {
            return Ok(false);
        }
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "写入未声明变量 {}(引擎同族错误;脚本先声明或用工程 ysv 初值)",
                    r.display()
                ),
            )
        })?;
        let SlotData::ScalarInt(cur) = &mut slot.storage else {
            return Ok(false);
        };
        *cur = Self::apply_int_op(*cur, code, rhs);
        self.bump();
        Ok(true)
    }

    /// Fast 1D/2D/N-D integer array write/compound-assign without `Value` allocation.
    #[inline(always)]
    pub fn write_array_int_op(
        &mut self,
        r: VarRef,
        indices: &[i64],
        code: u8,
        rhs: i64,
    ) -> Result<bool, yu_log::Diag> {
        if !matches!(code, 0 | 1 | 2 | 3 | 6 | 7 | 8) {
            return Ok(false);
        }
        let partial = self.partial_index;
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "写入未声明变量 {}(引擎同族错误;脚本先声明或用工程 ysv 初值)",
                    r.display()
                ),
            )
        })?;
        match &mut slot.storage {
            SlotData::Int(v) => {
                let flat = Self::flat_offset(partial, r, &slot.dims, indices)?;
                v[flat] = Self::apply_int_op(v[flat], code, rhs);
                self.bump();
                Ok(true)
            }
            SlotData::ScalarInt(cur) if indices.is_empty() => {
                *cur = Self::apply_int_op(*cur, code, rhs);
                self.bump();
                Ok(true)
            }
            SlotData::ScalarInt(_) => {
                let _ = Self::flat_offset(partial, r, &slot.dims, indices)?;
                unreachable!()
            }
            SlotData::Float(_) | SlotData::Str(_) => Ok(false),
        }
    }

    pub fn write_int_op(
        &mut self,
        r: VarRef,
        indices: &[i64],
        code: u8,
        rhs: i64,
    ) -> Result<bool, yu_log::Diag> {
        if !matches!(code, 0 | 1 | 2 | 3 | 6 | 7 | 8) {
            return Ok(false);
        }
        let partial = self.partial_index;
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "写入未声明变量 {}(引擎同族错误;脚本先声明或用工程 ysv 初值)",
                    r.display()
                ),
            )
        })?;
        match &mut slot.storage {
            SlotData::ScalarInt(cur) if indices.is_empty() => {
                *cur = Self::apply_int_op(*cur, code, rhs);
                self.bump();
                Ok(true)
            }
            SlotData::ScalarInt(_) => {
                let _ = Self::flat_offset(partial, r, &slot.dims, indices)?;
                unreachable!()
            }
            SlotData::Int(v) => {
                let flat = Self::flat_offset(partial, r, &slot.dims, indices)?;
                v[flat] = Self::apply_int_op(v[flat], code, rhs);
                self.bump();
                Ok(true)
            }
            SlotData::Float(_) | SlotData::Str(_) => Ok(false),
        }
    }

    /// 读取(标量或数组元素)。未声明 → `rt.var.undeclared`。
    ///
    pub fn read(&self, r: VarRef, indices: &[i64]) -> Result<Value, yu_log::Diag> {
        let slot = self.cell(r).ok_or_else(|| {
            // 引擎错误文案「変数を初期化しないで使用しようとしました。」
            // (ysc.ybn 尾部消息表)。脚本错误 ⇒ Fatal(官方继续策略未取证;
            // DIV-RT-005)。
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "读取未声明变量 {}(引擎错误「変数を初期化しないで使用しようとしました。」;                     声明来自工程 ysv/声明命令)",
                    r.display()
                ),
            )
        })?;
        if slot.is_scalar() && indices.is_empty() {
            return Ok(slot.get_value(0));
        }
        // 引擎 opcode 0x48:数组变量不带下标时读 0 号元素(§3.10)。
        let flat = Self::flat_offset(self.partial_index, r, &slot.dims, indices)?;
        Ok(slot.get_value(flat))
    }

    /// 写入:`indices` 空 = 标量;数组元素写入,类型按**槽位当前类型**转换。
    /// 写时无跨类型转换(§3.10 结论一)——只有同类型的旧值被替换。
    /// 写入。返回值：所有调用方都丢弃(旧签名返回存储值，白白多一次
    /// `Value` 克隆 —— 字符串变量就是一次堆复制)。
    pub fn write(&mut self, r: VarRef, indices: &[i64], value: &Value) -> Result<(), yu_log::Diag> {
        let partial = self.partial_index;
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "写入未声明变量 {}(引擎同族错误;脚本先声明或用工程 ysv 初值)",
                    r.display()
                ),
            )
        })?;
        if slot.is_scalar() && indices.is_empty() {
            slot.set_value(0, value);
            self.bump();
            return Ok(());
        }
        let flat = Self::flat_offset(partial, r, &slot.dims, indices)?;
        slot.set_value(flat, value);
        self.bump();
        Ok(())
    }

    /// 槽位类型/维数(诊断与 `VARINFO` 用)。
    pub fn shape(&self, r: VarRef) -> Option<(ElemType, &[usize])> {
        self.cell(r).map(|s| (s.ty, s.dims.as_slice()))
    }

    /// [`Self::write`] 的所有权版:值已是 owned(`$x = <表达式>` 的 RHS、
    /// `VARACT` 的字符串加工输出),串槽且值为 `Str` 时直接搬字节。
    ///
    /// 可观察状态与 [`Self::write`] 完全一致(`coerce_to_owned` 与
    /// `coerce_to` 逐分支同语义)。
    pub fn write_owned(
        &mut self,
        r: VarRef,
        indices: &[i64],
        value: Value,
    ) -> Result<(), yu_log::Diag> {
        let partial = self.partial_index;
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "写入未声明变量 {}(引擎同族错误;脚本先声明或用工程 ysv 初值)",
                    r.display()
                ),
            )
        })?;
        if slot.is_scalar() && indices.is_empty() {
            slot.set_value_owned(0, value);
            self.bump();
            return Ok(());
        }
        let flat = Self::flat_offset(partial, r, &slot.dims, indices)?;
        slot.set_value_owned(flat, value);
        self.bump();
        Ok(())
    }

    /// 整组恢复(`LOAD[LET]` 写回;B1):目标槽已按同型声明时替换全部元素。
    ///
    /// 手册 `file/load.html`:「保存した配列変数を読み出す時は、保存した時と
    /// 全く同じ配列サイズの配列変数を用意します。サイズが違う場合は、
    /// エラーとなります」——类型/维数/元素数不一致由调用方(VM)先查声明
    /// 并报错;本方法只做一致路径(引擎 `0x447b3d` 同型整写)。
    pub fn restore_elements(&mut self, r: VarRef, data: Vec<Value>) -> Result<(), yu_log::Diag> {
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!("恢复目标未声明 {}(手册:读档前脚本须先声明)", r.display()),
            )
        })?;
        if slot.len() != data.len() {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                format!(
                    "恢复元素数不符:{} 槽 {} 个,块 {} 个",
                    r.display(),
                    slot.len(),
                    data.len()
                ),
            ));
        }
        slot.storage = match slot.ty {
            ElemType::Int if slot.dims.is_empty() => SlotData::ScalarInt(coerce_int(&data[0])),
            ElemType::Int => SlotData::Int(data.iter().map(coerce_int).collect()),
            ElemType::Float => SlotData::Float(data.iter().map(coerce_float).collect()),
            ElemType::Str => SlotData::Str(data.into_iter().map(coerce_str_owned).collect()),
        };
        self.bump();
        Ok(())
    }

    /// 一维数组线性查找(`VARINFO SEARCH`):从 `start` 起找第一个等于
    /// `needle` 的元素下标。
    ///
    /// 直接扫槽内数据;旧实现每个元素走一次 `VmAccess::read`(槽查找 +
    /// `Value` clone,字符串还会复制),169 元素的按钮表搜索要 ~10µs。
    pub fn search_1d(
        &self,
        r: VarRef,
        start: usize,
        needle: &Value,
        ty: ElemType,
    ) -> Option<usize> {
        let slot = self.cell(r)?;
        match (&slot.storage, ty) {
            (SlotData::Str(v), ElemType::Str) => {
                let Value::Str(target) = needle else {
                    return None;
                };
                v.iter()
                    .enumerate()
                    .skip(start)
                    .find_map(|(i, s)| (s == target).then_some(i))
            }
            (SlotData::Int(v), _) => {
                let target = needle.as_f64();
                v.iter()
                    .enumerate()
                    .skip(start)
                    .find_map(|(i, &val)| (Some(val as f64) == target).then_some(i))
            }
            (SlotData::ScalarInt(val), _) => {
                (start == 0 && Some(*val as f64) == needle.as_f64()).then_some(0)
            }
            (SlotData::Float(v), _) => {
                let target = needle.as_f64();
                v.iter()
                    .enumerate()
                    .skip(start)
                    .find_map(|(i, &val)| (Some(val) == target).then_some(i))
            }
            (SlotData::Str(v), _) => {
                let target = needle.as_f64();
                (target.is_none() && start < v.len()).then_some(start)
            }
        }
    }

    /// 键的**确定顺序**遍历(存档/事件用)。
    ///
    /// 顺序契约不变:按 `(space, id)` 升序。两级索引的物理顺序不同
    /// (`dense[0]` 全部数值域、`dense[1]` 全部字符串域),这里显式合并两层
    /// 再排序,保证与旧哈希表实现同样的输出序列。
    pub fn iter(&self) -> impl Iterator<Item = (VarRef, &VarSlot)> {
        let mut rows: Vec<(VarSpace, u16, &VarSlot)> = Vec::with_capacity(self.len());
        for (table_index, table) in self.dense.iter().enumerate() {
            // `dense` 的下标 0 = 数值域(`At`)、1 = 字符串域(`Dollar`)。
            // 存的 `VarRef` 必须回填**真实 space**:`LegacyNum`/`LegacyStr`
            // 编码的前缀不同,但归一化后进 store 的恒为 `At`/`Dollar`
            // (`canonical_var`),与旧实现的键集合一致。
            let space = if table_index == 1 {
                VarSpace::Dollar
            } else {
                VarSpace::At
            };
            for (id, cell) in table.iter().enumerate() {
                if let Some(slot) = cell.as_ref() {
                    rows.push((space, id as u16, slot));
                }
            }
        }
        for (&(space, id), slot) in &self.overflow {
            rows.push((space, id, slot));
        }
        rows.sort_unstable_by_key(|(space, id, _)| (*space, *id));
        rows.into_iter()
            .map(|(space, id, slot)| (VarRef { space, id }, slot))
    }

    pub fn len(&self) -> usize {
        let dense: usize = self
            .dense
            .iter()
            .map(|table| table.iter().filter(|cell| cell.is_some()).count())
            .sum();
        dense + self.overflow.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `@()` 空串 = 0(官方 0x4289d4:扫 0 字节即到串尾,不报错)。
    #[test]
    fn cast_empty_string_to_int_is_zero() {
        assert_eq!(Value::Str(Vec::new()).cast_to_int().unwrap(), Value::Int(0));
        assert_eq!(
            Value::Str(b"  ".to_vec()).cast_to_int().unwrap(),
            Value::Int(0)
        );
    }

    /// 字符串参与排序比较时按官方数值槽 0(`FUN_0042894c` `0x42894c`)。
    #[test]
    fn string_ordering_uses_official_numeric_zero() {
        let name = Value::Str(b"\x83\x6c\x83\x93".to_vec());
        assert!(name.lt(&Value::Int(8192)).unwrap());
        assert!(!name.gt(&Value::Int(8192)).unwrap());
        assert!(name.le(&Value::Int(8192)).unwrap());
        assert!(!name.ge(&Value::Int(8192)).unwrap());
        // 反向:8192 > "名前" 成立。
        assert!(Value::Int(8192).gt(&name).unwrap());
        // 两个字符串的数值槽都是 0:`<=`/`>=` 成立,严格序不成立。
        let other = Value::Str(b"abc".to_vec());
        assert!(!name.lt(&other).unwrap());
        assert!(name.le(&other).unwrap());
        assert!(name.ge(&other).unwrap());
    }

    #[test]
    fn row_major_last_dim_fastest() {
        let dims = [2, 3];
        assert_eq!(linear_offset(&dims, &[0, 0]).unwrap(), 0);
        assert_eq!(linear_offset(&dims, &[0, 2]).unwrap(), 2);
        assert_eq!(linear_offset(&dims, &[1, 0]).unwrap(), 3);
        assert_eq!(linear_offset(&dims, &[1, 2]).unwrap(), 5);
    }

    #[test]
    fn prefix_index_uses_provided_rank() {
        let dims = [256, 256];
        assert_eq!(linear_offset_prefix_for(None, &dims, &[129]).unwrap(), 129);
        assert_eq!(
            linear_offset_prefix_for(None, &dims, &[129, 0]).unwrap(),
            129 * 256
        );
        assert_eq!(
            linear_offset_prefix_for(None, &dims, &[1, 2]).unwrap(),
            256 + 2
        );
        assert!(linear_offset_prefix_for(None, &dims, &[256]).is_err());
    }

    /// v555:`[256,256]` 的 `@1177[129]` 是 flat=129,不是行 129。
    #[test]
    fn partial_index_store_is_opt_in() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1177);
        store.declare(r, ElemType::Int, &[256, 256], &Value::Int(0));
        // 默认(旧版)仍按形状错误处理。
        assert!(store.write(r, &[129], &Value::Int(2)).is_err());
        store.partial_index = true;
        store.write(r, &[129], &Value::Int(2)).unwrap();
        assert_eq!(store.read(r, &[129]).unwrap(), Value::Int(2));
        assert_eq!(store.read(r, &[129, 0]).unwrap(), Value::Int(0));
        assert_eq!(store.read(r, &[0, 129]).unwrap(), Value::Int(2));
    }

    #[test]
    fn array_write_fills_scalar_and_reads_zero_element() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1000);
        store.declare(r, ElemType::Int, &[10], &Value::Int(0));
        store.write(r, &[3], &Value::Int(7)).unwrap();
        // 不带下标读 = 0 号元素(引擎 0x48)
        assert_eq!(store.read(r, &[]).unwrap(), Value::Int(0));
        assert_eq!(store.read(r, &[3]).unwrap(), Value::Int(7));
    }

    #[test]
    fn out_of_range_is_fatal() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1001);
        store.declare(r, ElemType::Int, &[2, 2], &Value::Int(0));
        let d = store.write(r, &[2, 0], &Value::Int(1)).unwrap_err();
        assert_eq!(d.code.as_ref(), code::rt::VAR_SHAPE);
    }

    /// 负下标与正越界是官方同一错误 `0x1a202`(0.495 `0x4284b9` 无符号
    /// `ja`;手册错误文案含「負の値を指定」),不再是「未取证」。
    #[test]
    fn negative_index_is_official_bounds_error() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1002);
        store.declare(r, ElemType::Int, &[50], &Value::Int(0));
        let d = store.read(r, &[-1]).unwrap_err();
        assert_eq!(d.code.as_ref(), code::rt::VAR_SHAPE);
        assert_eq!(d.severity, yu_log::Severity::Recoverable);
        assert!(d.detail.contains("0x1a202"), "{d:?}");
        // 前缀下标路径同一判定。
        let d = linear_offset_prefix_for(None, &[50], &[-1]).unwrap_err();
        assert_eq!(d.severity, yu_log::Severity::Recoverable);
    }

    #[test]
    fn float_div_zero_keeps_dividend() {
        // 官方 opcode 47 浮点分支:`fcom 0; je 出口` ⇒ 除数为 0 时结果槽
        // 原样保留,即被除数(不是 IEEE 的 ±Inf/NaN;DIV-RT-003 勘误)。
        assert_eq!(
            Value::Float(5.0).div(&Value::Float(0.0)).unwrap(),
            Value::Float(5.0)
        );
        assert_eq!(
            Value::Float(-5.0).div(&Value::Float(0.0)).unwrap(),
            Value::Float(-5.0)
        );
        assert_eq!(
            Value::Float(0.0).div(&Value::Float(0.0)).unwrap(),
            Value::Float(0.0)
        );
    }

    #[test]
    fn string_concat_and_int_div_zero() {
        let a = Value::Str(b"ABC".to_vec());
        let b = Value::Str(b".BMP".to_vec());
        assert_eq!(a.add(&b).unwrap(), Value::Str(b"ABC.BMP".to_vec()));
        // 官方整数分支除数 0 → 结果写 0(`0x42954e`),不是 Fatal。
        assert_eq!(Value::Int(1).div(&Value::Int(0)).unwrap(), Value::Int(0));
        assert_eq!(Value::Int(7).rem(&Value::Int(0)).unwrap(), Value::Int(0));
    }

    #[test]
    fn float_to_string_is_six_decimals() {
        assert_eq!(
            Value::Float(1.5).cast_to_str().unwrap(),
            Value::Str(b"1.500000".to_vec())
        );
        assert_eq!(
            Value::Int(123).cast_to_str().unwrap(),
            Value::Str(b"123".to_vec())
        );
    }

    /// v555 int 目标写入的 RHS 转换(DIV-RT-077)。
    ///
    /// 浮点:官方 `0x420cf4` 置 FPU `RC=11`(向零截断)后 `fistp qword`,
    /// 与 Rust `as i64` 同为截断;字符串:十进制解析(官方分支未取证,
    /// 写侧已留可恢复诊断)。
    #[test]
    fn to_int_lossy_truncates_float_toward_zero_and_parses_strings() {
        assert_eq!(Value::Float(3.7).to_int_lossy(), 3);
        assert_eq!(Value::Float(-3.7).to_int_lossy(), -3);
        assert_eq!(Value::Float(0.9).to_int_lossy(), 0);
        assert_eq!(Value::Str(b"42".to_vec()).to_int_lossy(), 42);
        assert_eq!(Value::Str(b" 42 ".to_vec()).to_int_lossy(), 42);
        assert_eq!(Value::Str(b"x".to_vec()).to_int_lossy(), 0);
        assert_eq!(Value::Int(-7).to_int_lossy(), -7);
        // 超出 i64 范围 / NaN / Inf:x87 FISTP 写整数不定值 0x8000…,
        // 不是 Rust `as i64` 的饱和边界。
        assert_eq!(
            Value::Float(9_223_372_036_854_775_808.0).to_int_lossy(),
            i64::MIN
        );
        assert_eq!(
            Value::Float(-9_223_372_036_854_775_808.0).to_int_lossy(),
            i64::MIN
        );
        assert_eq!(Value::Float(f64::INFINITY).to_int_lossy(), i64::MIN);
        assert_eq!(Value::Float(f64::NAN).to_int_lossy(), i64::MIN);
    }

    #[test]
    fn variable_store_fast_int_and_str_paths_match_general_semantics() {
        let mut store = VariableStore::new();
        let i_var = VarRef::new(VarSpace::At, 100);
        store.reset_declared_scalar_int(i_var, 10);
        assert_eq!(store.read_int(i_var, &[]).unwrap(), Some(10));
        // Overwrite existing scalar Int slot in place.
        store.reset_declared_scalar_int(i_var, 25);
        assert_eq!(store.read_int(i_var, &[]).unwrap(), Some(25));
        // Compound int ops: =, +=, -=, *=, &=, |=, ^=
        assert!(store.write_int_op(i_var, &[], 1, 5).unwrap()); // 30
        assert!(store.write_int_op(i_var, &[], 2, 10).unwrap()); // 20
        assert!(store.write_int_op(i_var, &[], 3, 3).unwrap()); // 60
        assert!(store.write_int_op(i_var, &[], 6, 0x0F).unwrap()); // 12
        assert!(store.write_int_op(i_var, &[], 7, 0x30).unwrap()); // 60
        assert!(store.write_int_op(i_var, &[], 8, 0x05).unwrap()); // 57
        assert_eq!(store.read_int(i_var, &[]).unwrap(), Some(57));
        // Unsupported op (div=4) returns Ok(false) without mutating.
        assert!(!store.write_int_op(i_var, &[], 4, 2).unwrap());
        assert_eq!(store.read_int(i_var, &[]).unwrap(), Some(57));

        // Zero-copy string borrow (scalar and 1D array).
        let s_var = VarRef::new(VarSpace::Dollar, 200);
        store.declare(s_var, ElemType::Str, &[], &Value::Str(b"hello".to_vec()));
        assert_eq!(store.read_str(s_var, &[]).unwrap(), Some(b"hello".as_slice()));
        assert_eq!(store.read_int(s_var, &[]).unwrap(), None);
        assert!(!store.write_int_op(s_var, &[], 0, 1).unwrap());

        let arr = VarRef::new(VarSpace::Dollar, 201);
        store.declare(arr, ElemType::Str, &[3], &Value::Str(b"init".to_vec()));
        store
            .write_owned(arr, &[2], Value::Str(b"tail".to_vec()))
            .unwrap();
        assert_eq!(store.read_str(arr, &[]).unwrap(), Some(b"init".as_slice()));
        assert_eq!(store.read_str(arr, &[2]).unwrap(), Some(b"tail".as_slice()));

        // Compact 1D/2D integer array fast read/write + scalar_int_at + to_values parity.
        let iarr = VarRef::new(VarSpace::At, 202);
        store.declare(iarr, ElemType::Int, &[2, 3], &Value::Int(7));
        assert_eq!(store.read_int(iarr, &[0, 0]).unwrap(), Some(7));
        assert!(store.write_array_int_op(iarr, &[1, 2], 0, 42).unwrap());
        assert!(store.write_array_int_op(iarr, &[1, 2], 1, 8).unwrap()); // 50
        assert!(store.write_array_int_op(iarr, &[1, 2], 2, 5).unwrap()); // 45
        assert!(store.write_array_int_op(iarr, &[1, 2], 3, 2).unwrap()); // 90
        assert_eq!(store.read_int(iarr, &[1, 2]).unwrap(), Some(90));
        assert_eq!(store.scalar_int_at(100), Some(57));
        assert_eq!(store.scalar_int_at(202), None);
        assert_eq!(store.read_int(iarr, &[]).unwrap(), Some(7));
        assert_eq!(
            store.cell(iarr).unwrap().to_values(),
            vec![
                Value::Int(7),
                Value::Int(7),
                Value::Int(7),
                Value::Int(7),
                Value::Int(7),
                Value::Int(90),
            ]
        );
        // Out-of-bounds array index reports recoverable VAR_SHAPE error.
        assert!(store.write_array_int_op(iarr, &[2, 0], 0, 1).is_err());
        assert!(store.write_array_int_op(iarr, &[-1, 0], 0, 1).is_err());
        // write_array_int_op on ScalarInt with empty indices must not panic, and non-empty errors cleanly.
        assert!(store.write_array_int_op(i_var, &[], 1, 3).unwrap());
        assert_eq!(store.scalar_int_at(100), Some(60));
        assert!(store.write_array_int_op(i_var, &[0], 0, 1).is_err());
    }

    #[test]
    fn write_array_int_at_fast_rejects_oob_rank_mismatch_and_large_indices() {
        let mut store = VariableStore::new();
        let a1 = VarRef::new(VarSpace::At, 210);
        let a2 = VarRef::new(VarSpace::At, 211);
        store.declare(a1, ElemType::Int, &[4], &Value::Int(10));
        store.declare(a2, ElemType::Int, &[2, 3], &Value::Int(20));

        // Valid writes succeed.
        assert!(store.write_array1_int_at_fast(210, 0, 1, 5));
        assert_eq!(store.read_int(a1, &[0]).unwrap(), Some(15));
        assert!(store.write_array2_int_at_fast(211, 1, 2, 0, 99));
        assert_eq!(store.read_int(a2, &[1, 2]).unwrap(), Some(99));

        // Negative, OOB, u32::MAX+1 (32-bit wasm truncation edge), i64::MAX, and rank mismatch must all fail without mutating slot 0.
        for bad in [-1, 4, i64::from(u32::MAX) + 1, i64::MAX] {
            assert!(!store.write_array1_int_at_fast(210, bad, 0, 777));
            assert!(!store.write_array2_int_at_fast(211, bad, 0, 0, 777));
            assert!(!store.write_array2_int_at_fast(211, 0, bad, 0, 777));
        }
        assert!(!store.write_array1_int_at_fast(211, 0, 0, 777)); // 2D array via 1D fast path
        assert!(!store.write_array2_int_at_fast(210, 0, 0, 0, 777)); // 1D array via 2D fast path
        assert_eq!(store.read_int(a1, &[0]).unwrap(), Some(15));
        assert_eq!(store.read_int(a2, &[0, 0]).unwrap(), Some(20));
    }
}
