//! Portable steps from an acknowledged task, validation, element resolution,
//! recording, and persistent `RoutineStore`.
//!
//! Port of `freefall/tasks/routines.py`. Never serializes a raw command or AX value.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use freefall_lines::commands::{Command, Elements, Parsed, element_name, parse_line, quote};
use freefall_lines::elements::ElementTable;
use freefall_pycompat::text::is_printable;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;
use uuid::Uuid;

use crate::redact::redact;

pub const MAX_STEPS: usize = 40;

pub const ACTIONABLE: &[&str] = &[
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXDisclosureTriangle",
    "AXTab",
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXCell",
    "AXRow",
    "AXSlider",
    "AXIncrementor",
    "AXColorWell",
];

pub const FAST_INPUT_ROLES: &[&str] = &["AXTextField", "AXSearchField", "AXTextArea", "AXComboBox"];

pub const MUTATING_VERBS: &[&str] = &[
    "click",
    "double",
    "drag",
    "scroll",
    "type",
    "press",
    "hold",
    "release",
    "open",
    "el_press",
    "el_type",
    "el_focus",
];

#[derive(Debug, Error)]
#[error("{0}")]
pub struct RoutineError(pub String);

impl RoutineError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

fn sensitive_field_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)(?:",
            "pass|pwd|kennw|wachtw|hasł|hasl|contrase|senha|mot de passe|mdp|parola|",
            "user|benutzer|utilisateur|usuari|utilizador|utente|gebruiker|użytkown|uzytkown|nutzer|",
            "login|log in|logon|sign in|signin|anmeld|einlogg|identifiant|connexion|inloggen|accedi|",
            "mail|courriel|correo|account|konto|compte|cuenta|conta|conto|rekening|",
            "card|karte|karten|carte|tarjeta|cartão|cartao|carta|kaart|karta|karty|",
            "cvv|cvc|csc|cvn|cid|cryptogramme|prüfziffer|pruefziffer|iban|swift|routing|sort code|bank|",
            "code|codice|código|codigo|kod|otp|one-time|one time|einmal|",
            "verif|bestätig|bestatig|vérif|weryfik|controll|",
            "secur|sécur|segur|sicher|sicur|beveilig|bezpiecz|",
            "token|secret|geheim|segredo|secreto|private|privat|privé|privad|",
            "seed|recover|recuper|récupér|wiederherst|herstel|odzysk|ripristin|phrase|mnemonic|wallet|",
            "expir|ablauf|gültig|gultig|verval|vencim|caducid|validade|scadenz|ważno|wazno|",
            "valid thru|valid until|mm/yy|mm / yy|mm/aa|mm/jj|",
            "holder|inhaber|titulaire|titular|titolare|kaarthouder|posiadacz|",
            "digit|ziffer|chiffre|dígito|digito|cifra|cijfer|cyfr|",
            "phone|telefon|téléphone|teléfono|telefone|telefoon|mobil|handy|cell|",
            "address|adress|adresse|direcci|endereç|endereco|indirizz|adres|",
            "birth|geburt|naissance|nacimiento|nascimento|urodz|",
            "passport|passeport|pasaporte|reisepass|paszport|",
            "social security|ssn|steuer|fiscal|tax|nif|cpf|dni|pesel|",
            "number|nummer|numéro|número|numero|numer|",
            "credit|crédit|crédito|kredit|debit|débit|billing|payment|zahlung|paiement|pago|pagamento|pagament|płatn|platn|",
            "auth|2fa|mfa|two-factor|two factor|",
            "clave|sifre|şifre|sandi|losenord|lösenord|salasana|heslo|jelsz|mat khau|mật khẩu|",
            "kart|kartu|thẻ|blz|maiden|answer|respuesta|antwort|reponse|réponse|",
            "карт|код|пароль|парол|пин|пошт|пользоват|логин|учетн|учётн|почт|счет|счёт|банк|телефон|адрес|номер|",
            "подтвержд|провер|безопасн|срок|действ|держател|владел|восстанов|фраз|секрет|ключ|оплат|платеж|платёж|",
            "بطاق|رمز|كود|كلمة المرور|كلمة السر|مستخدم|حساب|بريد|هاتف|جوال|عنوان|رقم|تحقق|أمان|امان|انتهاء|",
            "صلاحية|حامل|سري|استرداد|استعادة|عبارة|مفتاح|دفع|",
            "कार्ड|कोड|पासवर्ड|उपयोगकर्ता|यूज़र|यूजर|पिन|खाता|ईमेल|फ़ोन|फोन|मोबाइल|पता|नंबर|संख्या|सत्यापन|",
            "सुरक्षा|समाप्ति|धारक|ओटीपी|पुनर्प्राप्ति|वाक्यांश|",
            "卡|码|碼|密|用户|用戶|帐|账|帳|户|戶|邮|郵|电话|電話|手机|手機|地址|号|號|验证|驗證|安全|",
            "有效期|持卡|助记|助記|恢复|恢復|私钥|私鑰|支付|",
            "カード|コード|パスワード|ユーザ|暗証|口座|メール|携帯|住所|番号|認証|確認|セキュリティ|有効期限|",
            "名義|秘密|復元|リカバリ|シード|フレーズ|",
            "카드|코드|비밀번호|암호|사용자|아이디|계좌|이메일|메일|전화|휴대|주소|번호|인증|확인|보안|유효|만료|",
            "소유자|명의|복구|시드|문구|비밀|",
            r"\b(?:pin|key|keys|id|ids|dob|otp)\b",
            ")"
        ))
        .unwrap()
    })
}

fn translate_lookalikes(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'а' | 'α' => 'a',
            'в' | 'β' => 'b',
            'е' | 'ё' | 'ε' => 'e',
            'з' => '3',
            'і' | 'ї' | 'ι' => 'i',
            'ј' | 'ϳ' => 'j',
            'к' | 'κ' => 'k',
            'м' => 'm',
            'н' | 'һ' => 'h',
            'о' | 'ο' => 'o',
            'р' | 'ρ' => 'p',
            'с' | 'ϲ' => 'c',
            'т' | 'τ' => 't',
            'у' => 'y',
            'х' | 'χ' => 'x',
            'ѕ' => 's',
            'ԁ' => 'd',
            'ԛ' => 'q',
            'ԝ' => 'w',
            'ӏ' => 'l',
            'η' => 'n',
            'ν' => 'v',
            'υ' => 'u',
            other => other,
        })
        .collect()
}

fn strip_invisible(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            !matches!(
                c,
                '\u{00ad}'
                    | '\u{034f}'
                    | '\u{061c}'
                    | '\u{115f}'
                    | '\u{1160}'
                    | '\u{17b4}'
                    | '\u{17b5}'
                    | '\u{180b}'..='\u{180f}'
                    | '\u{200b}'..='\u{200f}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2060}'..='\u{206f}'
                    | '\u{3164}'
                    | '\u{fe00}'..='\u{fe0f}'
                    | '\u{feff}'
                    | '\u{ffa0}'
            )
        })
        .collect()
}

fn readings(text: &str) -> [String; 2] {
    let norm = strip_invisible(text).to_lowercase();
    let looked = translate_lookalikes(&norm);
    [norm, looked]
}

fn has_sensitive_reading(text: &str) -> bool {
    let re = sensitive_field_re();
    readings(text).iter().any(|r| re.is_match(r))
}

fn fast_name_ok(text: &str) -> bool {
    let norm = strip_invisible(text).to_lowercase();
    let letters: Vec<char> = norm.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.len() < 2 || norm.chars().any(|c| c.is_numeric()) {
        return false;
    }
    let has_latin = letters.iter().any(|c| c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(c));
    let has_cyrillic = letters.iter().any(|c| ('\u{0400}'..='\u{04FF}').contains(c));
    if has_latin && has_cyrillic {
        return false;
    }
    !has_sensitive_reading(text)
}

fn element_dialog(el: &Map<String, Value>) -> &str {
    el.get("dialog").and_then(Value::as_str).unwrap_or("")
}

fn element_names_list(el: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for key in ["title", "label", "placeholder", "help", "id", "ancestor"] {
        if let Some(s) = el.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            out.push(s.to_string());
        }
    }
    out
}

fn fast_field(el: &Map<String, Value>) -> bool {
    let role = el.get("role").and_then(Value::as_str).unwrap_or("");
    let subrole = el.get("subrole").and_then(Value::as_str).unwrap_or("");
    if !FAST_INPUT_ROLES.contains(&role) || format!("{role} {subrole}").to_ascii_lowercase().contains("secure") {
        return false;
    }
    let el_val = Value::Object(el.clone());
    if element_name(&el_val).is_empty() || !element_dialog(el).is_empty() {
        return false;
    }
    let names = element_names_list(el);
    !names.is_empty() && names.iter().all(|n| fast_name_ok(n))
}

fn search_field(el: &Map<String, Value>) -> bool {
    if !fast_field(el) {
        return false;
    }
    let role = el.get("role").and_then(Value::as_str).unwrap_or("");
    let name = element_name(&Value::Object(el.clone()));
    role == "AXSearchField" || name.to_lowercase().contains("search")
}

fn public_line(value: &str, limit: usize) -> bool {
    let len = value.chars().count();
    len > 0 && len <= limit && !value.trim().is_empty() && is_printable(value) && redact(value, &[]) == value
}

fn resolve_word(request: &str, index: Option<usize>) -> Result<String, RoutineError> {
    let words: Vec<&str> = request.split_whitespace().collect();
    let Some(idx) = index else {
        return Err(RoutineError::new("invalid routine word"));
    };
    if idx < 1 || idx > words.len() {
        return Err(RoutineError::new("invalid routine word"));
    }
    let word = words[idx - 1];
    if word.chars().count() > 40 || !word.chars().all(char::is_alphabetic) || !fast_name_ok(word) {
        return Err(RoutineError::new("not a plain search term"));
    }
    Ok(word.to_string())
}

fn valid_goal(request: &str, target: &str) -> bool {
    public_line(request, 512) && public_line(target, 256) && !has_sensitive_reading(request)
}

/// One portable replayable step in a [`Routine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub action: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word: Option<usize>,
}

impl Step {
    pub fn plan() -> Self {
        Self {
            action: "plan".into(),
            role: String::new(),
            label: String::new(),
            word: None,
        }
    }

    pub fn new(action: impl Into<String>, role: impl Into<String>, label: impl Into<String>, word: Option<usize>) -> Self {
        Self {
            action: action.into(),
            role: role.into(),
            label: label.into(),
            word,
        }
    }

    pub fn payload(&self) -> Value {
        if self.action == "plan" && self.role.is_empty() {
            return json!({"action": "plan"});
        }
        let mut obj = Map::new();
        obj.insert("action".into(), Value::String(self.action.clone()));
        obj.insert("role".into(), Value::String(self.role.clone()));
        obj.insert("label".into(), Value::String(self.label.clone()));
        if let Some(w) = self.word {
            obj.insert("word".into(), Value::from(w));
        }
        Value::Object(obj)
    }

    /// Validate and parse a JSON step payload against `request`.
    pub fn read(data: &Value, request: &str, where_: &str) -> Result<Self, RoutineError> {
        let Some(obj) = data.as_object() else {
            return Err(RoutineError::new(format!("{where_}: expected an object")));
        };
        if obj.len() == 1 && obj.get("action").and_then(Value::as_str) == Some("plan") {
            return Ok(Step::plan());
        }
        let action = obj.get("action").and_then(Value::as_str).unwrap_or("");
        if !matches!(action, "press" | "focus" | "type" | "plan") {
            return Err(RoutineError::new(format!(
                "{where_}: unknown action '{action}'; a step is press, focus, type or plan"
            )));
        }
        let Some(role) = obj.get("role").and_then(Value::as_str) else {
            return Err(RoutineError::new(format!(
                "{where_}: role is not one a routine can replay"
            )));
        };
        if !ACTIONABLE.contains(&role) {
            return Err(RoutineError::new(format!(
                "{where_}: role '{role}' is not one a routine can replay"
            )));
        }
        let Some(label) = obj.get("label").and_then(Value::as_str) else {
            return Err(RoutineError::new(format!(
                "{where_}: the label must be 1-200 printable characters with nothing secret in it"
            )));
        };
        if !public_line(label, 200) {
            return Err(RoutineError::new(format!(
                "{where_}: the label must be 1-200 printable characters with nothing secret in it"
            )));
        }

        let word = match obj.get("word") {
            None => None,
            Some(v) => {
                let Some(n) = v.as_u64() else {
                    return Err(RoutineError::new(format!("{where_}: invalid routine word")));
                };
                Some(n as usize)
            }
        };

        let step = Step::new(action, role, label, word);
        if action == "type" {
            let mut probe = Map::new();
            probe.insert("role".into(), Value::String(role.to_string()));
            probe.insert("title".into(), Value::String(label.to_string()));
            if !search_field(&probe) {
                return Err(RoutineError::new(format!(
                    "{where_}: '{label}' is not a search field, so a typed word cannot be replayed"
                )));
            }
            resolve_word(request, step.word).map_err(|e| RoutineError::new(format!("{where_}: {e}")))?;
        } else if obj.contains_key("word") {
            return Err(RoutineError::new(format!("{where_}: only a type step carries a word")));
        }

        let expected = step.payload();
        if data != &expected {
            let expected_keys = expected.as_object().unwrap();
            let extra: Vec<&String> = obj.keys().filter(|k| !expected_keys.contains_key(*k)).collect();
            let detail = if !extra.is_empty() {
                format!(
                    "unexpected field {}",
                    extra.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", ")
                )
            } else {
                "the step does not say what it does".into()
            };
            return Err(RoutineError::new(format!("{where_}: {detail}")));
        }

        Ok(step)
    }

    /// Rebuild an element command for exactly one enabled target in `table`.
    pub fn resolve(&self, table: &ElementTable, request: &str) -> Option<Command> {
        if self.action == "plan" || table.truncated {
            return None;
        }
        let matches: Vec<(i64, &Map<String, Value>)> = table
            .elements
            .iter()
            .filter(|(_, el)| {
                el.get("role").and_then(Value::as_str) == Some(self.role.as_str())
                    && element_name(&Value::Object((*el).clone())) == self.label
            })
            .map(|(n, el)| (*n, el))
            .collect();
        if matches.len() != 1 {
            return None;
        }
        let (n, el) = matches[0];
        if el.get("enabled") == Some(&Value::Bool(false)) || !element_dialog(el).is_empty() {
            return None;
        }
        let mut line = format!("{} #{n}", self.action);
        if self.action == "type" {
            if !search_field(el) {
                return None;
            }
            let w = resolve_word(request, self.word).ok()?;
            line.push(' ');
            line.push_str(&quote(&w));
        }
        let elements = Elements {
            table: Value::String(table.table.clone()),
            items: table
                .elements
                .iter()
                .map(|(id, m)| (*id, Value::Object(m.clone())))
                .collect(),
        };
        match parse_line(
            &line,
            Some(table.width),
            Some(table.height),
            0,
            Some(&elements),
            false,
        ) {
            Some(Parsed::Command(cmd)) => Some(cmd),
            _ => None,
        }
    }
}

/// A validated, portable multi-step routine for one target app.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Routine {
    pub request: String,
    pub target: String,
    pub steps: Vec<Step>,
}

impl Routine {
    pub fn payload(&self) -> Value {
        json!({
            "request": self.request,
            "target": self.target,
            "steps": self.steps.iter().map(Step::payload).collect::<Vec<_>>(),
        })
    }

    /// Validate and parse a JSON routine object.
    pub fn read(data: &Value, where_: &str) -> Result<Self, RoutineError> {
        let Some(obj) = data.as_object() else {
            return Err(RoutineError::new(format!(
                "{where_}: a plan holds exactly request, target and steps"
            )));
        };
        if obj.len() != 3 || !obj.contains_key("request") || !obj.contains_key("target") || !obj.contains_key("steps") {
            return Err(RoutineError::new(format!(
                "{where_}: a plan holds exactly request, target and steps"
            )));
        }
        let Some(request) = obj.get("request").and_then(Value::as_str) else {
            return Err(RoutineError::new(format!(
                "{where_}: the request must be 1-512 printable characters with nothing secret in it"
            )));
        };
        if !public_line(request, 512) {
            return Err(RoutineError::new(format!(
                "{where_}: the request must be 1-512 printable characters with nothing secret in it"
            )));
        }
        if has_sensitive_reading(request) {
            return Err(RoutineError::new(format!(
                "{where_}: the request reads like it holds a secret, so it is never saved"
            )));
        }
        let Some(target) = obj.get("target").and_then(Value::as_str) else {
            return Err(RoutineError::new(format!(
                "{where_}: the target must be 1-256 printable characters with nothing secret in it"
            )));
        };
        if !public_line(target, 256) {
            return Err(RoutineError::new(format!(
                "{where_}: the target must be 1-256 printable characters with nothing secret in it"
            )));
        }
        let Some(steps_arr) = obj.get("steps").and_then(Value::as_array) else {
            return Err(RoutineError::new(format!(
                "{where_}: a plan needs 1-{MAX_STEPS} steps"
            )));
        };
        if steps_arr.is_empty() || steps_arr.len() > MAX_STEPS {
            return Err(RoutineError::new(format!(
                "{where_}: a plan needs 1-{MAX_STEPS} steps"
            )));
        }
        let mut steps = Vec::with_capacity(steps_arr.len());
        for (idx, item) in steps_arr.iter().enumerate() {
            steps.push(Step::read(item, request, &format!("{where_} step {}", idx + 1))?);
        }
        Ok(Self {
            request: request.to_string(),
            target: target.to_string(),
            steps,
        })
    }
}

/// Accumulates acknowledged commands from a live task into a candidate [`Routine`].
#[derive(Debug, Clone)]
pub struct Recording {
    pub request: String,
    pub target: String,
    pub steps: Vec<Step>,
    pub eligible: bool,
}

impl Recording {
    pub fn new(request: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            request: request.into(),
            target: target.into(),
            steps: Vec::new(),
            eligible: true,
        }
    }

    pub fn acknowledge(&mut self, cmd: &Command, hit: Option<&Map<String, Value>>) {
        if !self.eligible || !MUTATING_VERBS.contains(&cmd.verb.as_str()) {
            return;
        }
        if self.steps.len() >= MAX_STEPS || cmd.verb == "type" || cmd.args.contains_key("dictation_id") {
            self.eligible = false;
            return;
        }
        let cmd_el = cmd.args.get("element").and_then(Value::as_object);
        let mut el = hit.or(cmd_el);
        let mut action = if cmd_el.is_some() {
            cmd.verb.strip_prefix("el_").unwrap_or(&cmd.verb).to_string()
        } else {
            "plan".to_string()
        };
        if cmd.verb == "click"
            && cmd.args.get("button").and_then(Value::as_str) == Some("left")
            && cmd.args.get("count").and_then(Value::as_i64) == Some(1)
        {
            el = hit;
            action = "press".to_string();
        }
        let mut word = None;
        if cmd.verb == "el_type" {
            let Some(target_el) = el else {
                self.eligible = false;
                return;
            };
            if !search_field(target_el) {
                self.eligible = false;
                return;
            }
            let typed = cmd.args.get("text").and_then(Value::as_str).unwrap_or("");
            let Some(pos) = self.request.split_whitespace().position(|w| w == typed) else {
                self.eligible = false;
                return;
            };
            let idx = pos + 1;
            if resolve_word(&self.request, Some(idx)).is_err() {
                self.eligible = false;
                return;
            }
            word = Some(idx);
        }
        let Some(target_el) = el else {
            self.steps.push(Step::plan());
            return;
        };
        let role = target_el.get("role").and_then(Value::as_str).unwrap_or("");
        let name = element_name(&Value::Object(target_el.clone()));
        if !ACTIONABLE.contains(&role) || name.is_empty() || !element_dialog(target_el).is_empty() {
            self.steps.push(Step::plan());
        } else {
            self.steps.push(Step::new(action, role, name, word));
        }
    }

    pub fn candidate(&self, status: &str) -> Option<Routine> {
        if status != "done" || !self.eligible || self.steps.is_empty() || !valid_goal(&self.request, &self.target) {
            return None;
        }
        if !self.steps.iter().all(|s| s.role.is_empty() || public_line(&s.label, 200)) {
            return None;
        }
        Some(Routine {
            request: self.request.clone(),
            target: self.target.clone(),
            steps: self.steps.clone(),
        })
    }
}

/// Persistent validated store of named [`Routine`]s backed by a JSON file.
#[derive(Debug, Clone)]
pub struct RoutineStore {
    pub path: Option<PathBuf>,
    routines: BTreeMap<String, Routine>,
}

impl Default for RoutineStore {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl RoutineStore {
    pub fn in_memory() -> Self {
        Self {
            path: None,
            routines: BTreeMap::new(),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, RoutineError> {
        let p = path.as_ref().to_path_buf();
        let mut store = Self {
            path: Some(p.clone()),
            routines: BTreeMap::new(),
        };
        if p.exists() {
            let text = fs::read_to_string(&p)
                .map_err(|e| RoutineError::new(format!("cannot read {}: {e}", p.display())))?;
            if !text.trim().is_empty() {
                let val: Value = serde_json::from_str(&text)
                    .map_err(|e| RoutineError::new(format!("cannot parse {}: {e}", p.display())))?;
                let Some(obj) = val.as_object() else {
                    return Err(RoutineError::new("routines file must be a JSON object"));
                };
                for (name, item) in obj {
                    let routine = Routine::read(item, &format!("routine '{name}'"))?;
                    store.routines.insert(name.clone(), routine);
                }
            }
        }
        Ok(store)
    }

    pub fn insert(&mut self, name: impl Into<String>, routine: Routine) -> Result<(), RoutineError> {
        let name = name.into();
        if !public_line(&name, 128) {
            return Err(RoutineError::new(
                "routine name must be 1-128 printable characters with nothing secret in it",
            ));
        }
        // Re-validate via Routine::read so invalid manually-constructed routines cannot be saved.
        let validated = Routine::read(&routine.payload(), &format!("routine '{name}'"))?;
        self.routines.insert(name, validated);
        self.save()
    }

    pub fn get(&self, name: &str) -> Option<&Routine> {
        self.routines.get(name)
    }

    pub fn remove(&mut self, name: &str) -> Result<Option<Routine>, RoutineError> {
        let removed = self.routines.remove(name);
        if removed.is_some() {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn list(&self) -> Vec<(&str, &Routine)> {
        self.routines.iter().map(|(k, v)| (k.as_str(), v)).collect()
    }

    pub fn find_for_target(&self, target: &str) -> Vec<(&str, &Routine)> {
        let needle = target.trim().to_lowercase();
        self.routines
            .iter()
            .filter(|(_, r)| r.target.trim().to_lowercase() == needle)
            .map(|(k, v)| (k.as_str(), v))
            .collect()
    }

    pub fn save(&self) -> Result<(), RoutineError> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| RoutineError::new(format!("cannot create dir {}: {e}", parent.display())))?;
        }
        let mut obj = Map::new();
        for (name, r) in &self.routines {
            obj.insert(name.clone(), r.payload());
        }
        let body = serde_json::to_string_pretty(&Value::Object(obj))
            .map_err(|e| RoutineError::new(format!("cannot serialize routines: {e}")))?;
        let tmp = path.with_extension(format!("json.{}.tmp", Uuid::new_v4().simple()));
        if let Err(e) = fs::write(&tmp, body).and_then(|()| fs::rename(&tmp, path)) {
            let _ = fs::remove_file(&tmp);
            return Err(RoutineError::new(format!("cannot write {}: {e}", path.display())));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_lines::elements::parse_table;

    fn sample_table() -> ElementTable {
        let data = json!({
            "table": "t1",
            "frame_seq": 1,
            "frame": [800, 600],
            "elements": [
                {"n": 1, "role": "AXSearchField", "title": "Search", "x": 10, "y": 10, "w": 200, "h": 30},
                {"n": 2, "role": "AXButton", "title": "Reload", "x": 220, "y": 10, "w": 80, "h": 30},
                {"n": 3, "role": "AXButton", "title": "Disabled", "enabled": false, "x": 310, "y": 10, "w": 80, "h": 30}
            ]
        });
        parse_table(data.as_object().unwrap()).unwrap()
    }

    #[test]
    fn step_validation_and_resolution() {
        let table = sample_table();
        let raw = json!({"action": "type", "role": "AXSearchField", "label": "Search", "word": 2});
        let step = Step::read(&raw, "find rust docs", "step 1").unwrap();
        let cmd = step.resolve(&table, "find rust docs").unwrap();
        assert_eq!(cmd.verb, "el_type");
        assert_eq!(cmd.args["text"], "rust");

        let btn = Step::new("press", "AXButton", "Reload", None);
        let cmd2 = btn.resolve(&table, "reload").unwrap();
        assert_eq!(cmd2.verb, "el_press");

        // Disabled button does not resolve.
        let dis = Step::new("press", "AXButton", "Disabled", None);
        assert!(dis.resolve(&table, "disabled").is_none());

        // Non-search field refuses type step.
        let bad = json!({"action": "type", "role": "AXTextField", "label": "Password", "word": 1});
        assert!(Step::read(&bad, "secret", "step").is_err());
    }

    #[test]
    fn routine_read_rejects_sensitive_requests() {
        let bad = json!({
            "request": "enter my password in login",
            "target": "Safari",
            "steps": [{"action": "plan"}]
        });
        assert!(Routine::read(&bad, "r").is_err());
    }

    #[test]
    fn routine_store_roundtrip_and_target_lookup() {
        let dir = std::env::temp_dir().join(format!("freefall-rt-{}", Uuid::new_v4().simple()));
        let path = dir.join("routines.json");

        let routine = Routine {
            request: "search rust".into(),
            target: "Safari".into(),
            steps: vec![Step::new("type", "AXSearchField", "Search", Some(2))],
        };

        let mut store = RoutineStore::open(&path).unwrap();
        store.insert("search-docs", routine.clone()).unwrap();
        assert_eq!(store.find_for_target("safari").len(), 1);

        let reloaded = RoutineStore::open(&path).unwrap();
        assert_eq!(reloaded.get("search-docs"), Some(&routine));

        let _ = fs::remove_dir_all(&dir);
    }
}
