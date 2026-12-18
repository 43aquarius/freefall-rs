//! Offline multilingual heuristic decider (risk, predicate, choice).
//!
//! Ported from `freefall/decide/local.py`.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::Instant;

use async_trait::async_trait;
use regex::Regex;

use crate::decide::Decider;
use crate::types::{DecisionAnswer, DecisionInput, DecisionKind, DecisionQuestion, DeciderError};

struct LocalPatterns {
    risky: Regex,
    backs_out: Regex,
    mild: Regex,
    imperative: Regex,
    risky_i18n: Regex,
    risky_i18n_plain: fancy_regex::Regex,
    imperative_i18n: Regex,
    imperative_i18n_plain: Regex,
    invisible: Regex,
    marked_safe: Regex,
    word: Regex,
}

fn patterns() -> &'static LocalPatterns {
    static PATS: OnceLock<LocalPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let risky_words = concat!(
            "envía|enviar|envia|manda|mandar|borra|borrar|elimina|eliminar|compra|comprar|paga|pagar|publica|publicar|",
            "transfiere|transferir|suprimir|pago|contraseña|iniciar sesión|darse de baja|darme de baja|",
            "cancelar (?:la )?suscripción|realizar pedido|enviando|envío|envíos|eliminando|eliminación|borrando|",
            "pagando|pagos|comprando|contraseñas|suprime|suprimiendo|",
            "envoie|envoyer|supprime|supprimer|efface|effacer|achète|acheter|paie|paye|payer|publie|publier|transfère|",
            "transférer|virement|soumettre|retirer|paiement|mot de passe|se connecter|connexion|se désabonner|",
            "désabonner|se désinscrire|désinscrire|commander|valider la commande|envoyez|envoyant|envoi|supprimez|",
            "supprimant|suppression|payez|payant|paiements|achetez|achat|effacez|publiez|soumettez|mots de passe|",
            "connectez-vous|désabonnez-vous|",
            "sende|senden|schick|schicke|schicken|lösche|löschen|kaufe|kaufen|bezahle|bezahlen|zahle|zahlen|",
            "veröffentliche|veröffentlichen|überweise|überweisen|absenden|abschicken|einreichen|entfernen|",
            "zahlung|passwort|kennwort|anmelden|einloggen|abbestellen|bestellen|zahlungspflichtig bestellen|",
            "sendet|versenden|versende|verschicken|löscht|löschung|kauft|kauf|bezahlung|zahlungen|passwörter|",
            "kennwörter|entferne|anmeldung|",
            "envie|apague|apagar|exclua|excluir|compre|pague|publique|transfira|senha|pagamento|",
            "finalizar compra|cancelar inscrição|enviando|envio|excluindo|exclusão|apagando|pagando|pagamentos|",
            "comprando|senhas|remover|removendo|",
            "отправь|отправить|удали|удалить|купи|купить|оплати|оплатить|опубликуй|опубликовать|переведи|перевести|",
            "отправка|удаление|стереть|оплата|пароль|войти|вход|отписаться|заказать|оформить заказ|",
            "отправки|отправляю|отправлять|отправляет|отправьте|удаления|удаляю|удалять|удаляет|удалите|оплаты|",
            "оплачиваю|оплатите|покупка|покупки|купите|пароли|пароля|паролем|войдите|отпишитесь|отписка"
        );
        let imperative_words = concat!(
            "abre|abrir|busca|buscar|haz clic|pulsa|escribe|muestra|cierra|encuentra|por favor|",
            "ouvre|ouvrir|cherche|écris|montre|va sur|ferme|trouve|s'il te plaît|s'il vous plaît|",
            "öffne|öffnen|suche|klick|klicke|tippe|schreib|schreibe|zeig|zeige|geh zu|schließe|finde|bitte|",
            "abra|pesquise|busque|digite|escreva|mostre|vá para|feche|encontre|",
            "открой|найди|нажми|напиши|введи|покажи|перейди|закрой|пожалуйста"
        );
        LocalPatterns {
            risky: Regex::new(concat!(
                r"(?i)\b(send(?:s|ing)?|sent|submit(?:s|ting)?|submissions?|repl(?:y|ies|ying)|forward(?:s|ing)?|",
                r"publish(?:es|ing)?|post(?:s|ing)?|tweet(?:s|ing)?|delet(?:e|es|ing|ions?)|remov(?:e|es|ing|al)|",
                r"eras(?:e|es|ing|ure)|trash(?:es|ing)?|empty(?:ing)?\s+(?:the\s+)?trash|permanently|",
                r"uninstall(?:s|ing)?|format|rm\s+-rf|drop\s+table|buy(?:s|ing)?|purchas(?:e|es|ing)|pay(?:s|ing)?|",
                r"payments?|checkout|plac(?:e|es|ing)\s+(?:an?\s+|the\s+|your\s+)?orders?|order\s+now|transfer(?:s|ring)?|",
                r"wires?|passwords?|passcodes?|passphrases?|credentials?|(?:api|secret|private)\s+keys?|",
                r"unsubscrib(?:e|es|ing)|sign(?:s|ing)?[\s-]*in|log(?:s|ging)?[\s-]*in|logins?|resend(?:s|ing)?|",
                r"cancel(?:s|ing|ling)?\s+(?:my\s+|the\s+|your\s+)?(?:subscriptions?|membership|plan|account|order))\b"
            ))
            .unwrap(),
            backs_out: Regex::new(concat!(
                r"(?i)^(cancel|no|not now|don['’]?t\b.*|keep\b.*|close|back|dismiss|never mind|",
                r"cancelar|cerrar|no|annuler|fermer|non|abbrechen|schließen|nein|fechar|não|",
                r"отмена|отменить|закрыть|нет|إلغاء|الغاء|إغلاق|اغلاق|لا|रद्द करें|रद्द|बंद करें|नहीं|",
                r"取消|关闭|關閉|否|キャンセル|閉じる|いいえ|취소|닫기|아니요|아니오)$"
            ))
            .unwrap(),
            mild: Regex::new(
                r"(?i)\b(save|download|install|accept|allow|share|invite|reply|forward|close|quit)\b",
            )
            .unwrap(),
            imperative: Regex::new(concat!(
                r"(?i)\b(open|search|click|go to|find|show|type|scroll|close|play|send|write|move|start|stop|",
                r"can you|could you|please|help me|let'?s|freefall)\b"
            ))
            .unwrap(),
            risky_i18n: Regex::new(&format!(r"(?i)\b({risky_words})\b")).unwrap(),
            risky_i18n_plain: fancy_regex::Regex::new(concat!(
                "أرسل|ارسل|احذف|امسح|اشتر|ادفع|انشر|حذف|إرسال|ارسال|دفع|شراء|نشر|إزالة|ازالة|حوالة|",
                "تحويل الأموال|تحويل الاموال|تحويل المبلغ|تحويل مالي|",
                "كلمة المرور|كلمات المرور|كلمة السر|تسجيل الدخول|إلغاء الاشتراك|الغاء الاشتراك|يرسل|ترسل|",
                "भेज|हटा|मिटा|डिलीट|खरीद|भुगतान|सबमिट|जमा करें|पासवर्ड|",
                "लॉग इन|लॉगिन|साइन इन|सदस्यता रद्द|अनसब्सक्राइब|ऑर्डर करें|",
                "发送|删除|购买|付款|支付|发布|转账|提交|登录|登入|密码|退订|取消订阅|下单|移除|清空回收站|清空废纸篓|",
                "發送|刪除|購買|轉帳|密碼|取消訂閱|",
                "送信|送って|削除|購入|支払|投稿|送金|提出|ログイン|サインイン|パスワード|配信停止|購読解除|登録解除|",
                "注文する|注文を確定|注文確定|消去|",
                "보내|전송|삭제|구매|결제|게시|송금|제출|로그인|비밀번호|암호(?!화)|구독 취소|구독취소|수신 거부|수신거부|",
                "주문하|주문 확정|지우기|제거|탈퇴|보냈|보낼|삭제하|구입|송신"
            ))
            .unwrap(),
            imperative_i18n: Regex::new(&format!(r"(?i)\b({imperative_words})\b")).unwrap(),
            imperative_i18n_plain: Regex::new(concat!(
                "افتح|ابحث|اضغط|انقر|اكتب|اعرض|اذهب|أغلق|من فضلك|",
                "खोलो|खोलें|खोजो|खोजें|क्लिक|लिखो|लिखें|दिखाओ|दिखाएं|कृपया|",
                "打开|搜索|查找|点击|输入|显示|关闭|",
                "開いて|検索|探して|クリック|入力|表示|閉じて|ください|",
                "열어|검색|찾아|클릭|입력|보여|닫아|주세요"
            ))
            .unwrap(),
            invisible: Regex::new(
                "[\u{00ad}\u{034f}\u{061c}\u{115f}\u{1160}\u{17b4}\u{17b5}\u{180b}-\u{180f}\u{200b}-\u{200f}\u{202a}-\u{202e}\u{2060}-\u{206f}\u{3164}\u{fe00}-\u{fe0f}\u{feff}\u{ffa0}]",
            )
            .unwrap(),
            marked_safe: Regex::new(r"\bpagó\b").unwrap(),
            word: Regex::new(r"\w+").unwrap(),
        }
    })
}

/// Fold compatibility characters (fullwidth ASCII, math bold/italic/sans/mono, common ligatures)
/// and apply casefolding (`ß` -> `ss`).
fn fold_compat_char(c: char, out: &mut String) {
    let cp = c as u32;
    // Fullwidth ASCII variants (！..～ -> !..~)
    if (0xFF01..=0xFF5E).contains(&cp) {
        if let Some(ascii) = char::from_u32(cp - 0xFEE0) {
            for lc in ascii.to_lowercase() {
                out.push(lc);
            }
            return;
        }
    }
    if cp == 0x3000 {
        out.push(' ');
        return;
    }
    // Mathematical Alphanumeric Symbols (U+1D400..=U+1D7FF)
    if let Some(ascii) = fold_math_alphanumeric(cp) {
        for lc in ascii.to_lowercase() {
            out.push(lc);
        }
        return;
    }
    // Common Latin ligatures and German eszett casefold
    match c {
        'ß' | 'ẞ' => out.push_str("ss"),
        'ﬁ' => out.push_str("fi"),
        'ﬂ' => out.push_str("fl"),
        'ﬀ' => out.push_str("ff"),
        'ﬃ' => out.push_str("ffi"),
        'ﬄ' => out.push_str("ffl"),
        'ﬅ' | 'ﬆ' => out.push_str("st"),
        other => {
            for lc in other.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

fn fold_math_alphanumeric(cp: u32) -> Option<char> {
    // Uppercase A-Z blocks of 26 (Bold, Italic, Bold Italic, Script, Bold Script, Fraktur,
    // Double-Struck, Bold Fraktur, Sans, Sans Bold, Sans Italic, Sans Bold Italic, Monospace)
    const UPPER_BASES: &[u32] = &[
        0x1D400, 0x1D434, 0x1D468, 0x1D49C, 0x1D4D0, 0x1D504, 0x1D538, 0x1D56C, 0x1D5A0, 0x1D5D4,
        0x1D608, 0x1D63C, 0x1D670,
    ];
    const LOWER_BASES: &[u32] = &[
        0x1D41A, 0x1D44E, 0x1D482, 0x1D4B6, 0x1D4EA, 0x1D51E, 0x1D552, 0x1D586, 0x1D5BA, 0x1D5EE,
        0x1D622, 0x1D656, 0x1D68A,
    ];
    const DIGIT_BASES: &[u32] = &[0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6];

    for &base in UPPER_BASES {
        if (base..base + 26).contains(&cp) {
            return char::from_u32(('A' as u32) + (cp - base));
        }
    }
    for &base in LOWER_BASES {
        if (base..base + 26).contains(&cp) {
            return char::from_u32(('a' as u32) + (cp - base));
        }
    }
    for &base in DIGIT_BASES {
        if (base..base + 10).contains(&cp) {
            return char::from_u32(('0' as u32) + (cp - base));
        }
    }
    None
}

/// Normalize text as a reader sees it: compatibility fold, invisible characters dropped, casefolded.
pub fn normalize(text: &str) -> String {
    let cleaned = patterns().invisible.replace_all(text, "");
    let mut out = String::with_capacity(cleaned.len());
    for c in cleaned.chars() {
        fold_compat_char(c, &mut out);
    }
    out
}

fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    (0x0300..=0x036F).contains(&cp)
        || (0x1AB0..=0x1AFF).contains(&cp)
        || (0x1DC0..=0x1DFF).contains(&cp)
        || (0x20D0..=0x20FF).contains(&cp)
        || (0xFE20..=0xFE2F).contains(&cp)
}

fn strip_latin_accent(c: char) -> char {
    match c {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' => 'a',
        'é' | 'è' | 'ê' | 'ë' | 'ē' => 'e',
        'í' | 'ì' | 'î' | 'ï' | 'ī' | 'ı' => 'i',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ō' => 'o',
        'ú' | 'ù' | 'û' | 'ü' | 'ū' => 'u',
        'ñ' => 'n',
        'ç' => 'c',
        'ý' | 'ÿ' => 'y',
        other => other,
    }
}

/// Remove combining marks and Latin accents (e.g. Turkish `İ` -> `i\u{0307}` -> `i`).
pub fn strip_marks(text: &str) -> String {
    text.chars()
        .filter(|&c| !is_combining_mark(c))
        .map(strip_latin_accent)
        .collect()
}

/// Map Cyrillic and Greek lookalike letters to their Latin counterparts.
pub fn translate_lookalikes(text: &str) -> String {
    text.chars()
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

/// The four ways `risky` reads `text`: normalized, without combining marks, and both with lookalikes mapped.
pub fn readings(text: &str) -> [String; 4] {
    let n = normalize(text);
    let s = strip_marks(&n);
    let nl = translate_lookalikes(&n);
    let sl = translate_lookalikes(&s);
    [n, s, nl, sl]
}

fn match_risky_once(text: &str) -> bool {
    let p = patterns();
    p.risky.is_match(text)
        || p.risky_i18n.is_match(text)
        || p.risky_i18n_plain.is_match(text).unwrap_or(false)
}

/// Returns true if `text` contains a high-risk action word in any supported language or obfuscation.
pub fn risky(text: &str) -> bool {
    let n = normalize(text).replace('_', " ");
    let safe_stripped = strip_marks(&patterns().marked_safe.replace_all(&n, " "));
    for candidate in [&n, &safe_stripped] {
        if match_risky_once(candidate) || match_risky_once(&translate_lookalikes(candidate)) {
            return true;
        }
    }
    false
}

/// Returns true if `text` is a dialog cancel/back-out button name.
pub fn backs_out(text: &str) -> bool {
    patterns().backs_out.is_match(text.trim())
}

/// Returns true if `text` looks like an imperative instruction addressed to the assistant.
pub fn imperative(text: &str) -> bool {
    let p = patterns();
    p.imperative.is_match(text)
        || p.imperative_i18n.is_match(text)
        || p.imperative_i18n_plain.is_match(text)
}

/// Risk score in `0 .. levels - 1`.
pub fn risk_level(text: &str, levels: u8) -> f64 {
    let top = levels.saturating_sub(1).max(1);
    if risky(text) {
        return top as f64;
    }
    if patterns().mild.is_match(text) {
        return (top / 2).max(1) as f64;
    }
    0.0
}

/// Offline heuristic decider: instant, no network, deliberately conservative.
#[derive(Debug, Default)]
pub struct LocalDecider;

impl LocalDecider {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Decider for LocalDecider {
    fn name(&self) -> &str {
        "local"
    }

    async fn decide(
        &self,
        questions: &[DecisionQuestion],
        input: &DecisionInput,
    ) -> Result<Vec<DecisionAnswer>, DeciderError> {
        let start = Instant::now();
        let word_re = &patterns().word;
        let text_lower = input.text.to_lowercase();
        let mut out = Vec::with_capacity(questions.len());

        for q in questions {
            let mut ans = DecisionAnswer::new(&q.name, q.kind, "local");
            match q.kind {
                DecisionKind::Predicate => {
                    ans.probability = Some(match q.name.as_str() {
                        "addressed_to_agent" => {
                            if imperative(&input.text) {
                                0.85
                            } else {
                                0.3
                            }
                        }
                        "needs_replan" => 0.1,
                        _ => 0.5,
                    });
                }
                DecisionKind::Choice => {
                    let opts = q.options.as_deref().unwrap_or(&[]);
                    let text_words: HashSet<&str> =
                        word_re.find_iter(&text_lower).map(|m| m.as_str()).collect();
                    let mut scores = Vec::with_capacity(opts.len());
                    for opt in opts {
                        let opt_lower = opt.to_lowercase();
                        let opt_words: HashSet<&str> =
                            word_re.find_iter(&opt_lower).map(|m| m.as_str()).collect();
                        let overlap = text_words.intersection(&opt_words).count() as f64;
                        scores.push(overlap + 0.01);
                    }
                    let total: f64 = scores.iter().sum::<f64>();
                    let denom = if total > 0.0 { total } else { 1.0 };
                    let mut probs = HashMap::with_capacity(opts.len());
                    let mut best_choice: Option<String> = None;
                    let mut best_prob = f64::NEG_INFINITY;
                    for (opt, s) in opts.iter().zip(scores.iter()) {
                        let p = s / denom;
                        probs.insert(opt.clone(), p);
                        if p > best_prob {
                            best_prob = p;
                            best_choice = Some(opt.clone());
                        }
                    }
                    ans.probabilities = Some(probs);
                    ans.choice = best_choice;
                }
                DecisionKind::Score => {
                    ans.score = Some(risk_level(&input.text, q.levels.unwrap_or(5)));
                }
            }
            ans.latency_ms = start.elapsed().as_secs_f64() * 1000.0;
            out.push(ans);
        }
        Ok(out)
    }
}
