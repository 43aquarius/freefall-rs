//! Zero-latency local instant command parser, URL/TLD detection, and
//! frame-relative pointer mapping.
//!
//! Port of `freefall/instant.py`, `freefall/open_links.py`, and
//! `freefall/tlds.py`.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use freefall_lines::commands::{MAX_OPEN_CHARS as MAX_LINK_CHARS, MAX_TYPE_CHARS, quote};
use freefall_lines::keys::parse_combo;
pub use freefall_lines::links::{INVALID, REFUSED, link_error};
use freefall_pycompat::text::is_printable;
use regex::Regex;
use thiserror::Error;

use crate::config::resolve_platform;
use crate::types::{DisplayGeometry, Frame};

// ------------------------------------------------------------------ tlds.py

const TLDS_RAW: &str = r#"
aaa aarp abb abbott abbvie abc able abogado abudhabi ac academy accenture accountant accountants aco
actor ad ads adult ae aeg aero aetna af afl africa ag agakhan agency ai aig airbus airforce airtel
akdn al alibaba alipay allfinanz allstate ally alsace alstom am amazon americanexpress
americanfamily amex amfam amica amsterdam analytics android anquan anz ao aol apartments app apple
aq aquarelle ar arab aramco archi army arpa art arte as asda asia associates at athleta attorney au
auction audi audible audio auspost author auto autos aw aws ax axa az azure ba baby baidu banamex
band bank bar barcelona barclaycard barclays barefoot bargains baseball basketball bauhaus bayern bb
bbc bbt bbva bcg bcn bd be beats beauty beer berlin best bestbuy bet bf bg bh bharti bi bible bid
bike bing bingo bio biz bj black blackfriday blockbuster blog bloomberg blue bm bms bmw bn
bnpparibas bo boats boehringer bofa bom bond boo book booking bosch bostik boston bot boutique box
br bradesco bridgestone broadway broker brother brussels bs bt build builders business buy buzz bv
bw by bz bzh ca cab cafe cal call calvinklein cam camera camp canon capetown capital capitalone car
caravan cards care career careers cars casa case cash casino cat catering catholic cba cbn cbre cc
cd center ceo cern cf cfa cfd cg ch chanel channel charity chase chat cheap chintai christmas chrome
church ci cipriani circle cisco citadel citi citic city ck cl claims cleaning click clinic clinique
clothing cloud club clubmed cm cn co coach codes coffee college cologne com commbank community
company compare computer comsec condos construction consulting contact contractors cooking cool coop
corsica country coupon coupons courses cpa cr credit creditcard creditunion cricket crown crs cruise
cruises cu cuisinella cv cw cx cy cymru cyou cz dad dance data date dating datsun day dclk dds de
deal dealer deals degree delivery dell deloitte delta democrat dental dentist desi design dev dhl
diamonds diet digital direct directory discount discover dish diy dj dk dm dnp do docs doctor dog
domains dot download drive dtv dubai dupont durban dvag dvr dz earth eat ec eco edeka edu education
ee eg email emerck energy engineer engineering enterprises epson equipment er ericsson erni es esq
estate et eu eurovision eus events exchange expert exposed express extraspace fage fail fairwinds
faith family fan fans farm farmers fashion fast fedex feedback ferrari ferrero fi fidelity fido film
final finance financial fire firestone firmdale fish fishing fit fitness fj fk flickr flights flir
florist flowers fly fm fo foo food football ford forex forsale forum foundation fox fr free
fresenius frl frogans frontier ftr fujitsu fun fund furniture futbol fyi ga gal gallery gallo gallup
game games gap garden gay gb gbiz gd gdn ge gea gent genting george gf gg ggee gh gi gift gifts
gives giving gl glass gle global globo gm gmail gmbh gmo gmx gn godaddy gold goldpoint golf goodyear
goog google gop got gov gp gq gr grainger graphics gratis green gripe grocery group gs gt gu gucci
guge guide guitars guru gw gy hair hamburg hangout haus hbo hdfc hdfcbank health healthcare help
here hermes hiphop hisamitsu hitachi hiv hk hkt hm hn hockey holdings holiday homedepot homegoods
homes homesense honda horse hospital host hosting hot hotels hotmail house how hr hsbc ht hu hughes
hyatt hyundai ibm icbc ice icu id ie ieee ifm ikano il im imamat imdb immo immobilien in inc
industries infiniti info ing ink institute insurance insure int international intuit investments io
ipiranga iq ir irish is ismaili ist istanbul it itau itv jaguar java jcb je jeep jetzt jewelry jio
jll jm jmp jnj jo jobs joburg jot joy jp jpmorgan jprs juegos kaufen kddi ke kerryhotels
kerryproperties kfh kg kh ki kia kids kim kindle kitchen kiwi km kn koeln komatsu kosher kp kpmg kpn
kr krd kred kuokgroup kw ky kyoto kz la lacaixa lamborghini lamer land landrover lanxess lasalle lat
latino latrobe law lawyer lb lc lds lease leclerc lefrak legal lego lexus lgbt li lidl life
lifeinsurance lifestyle lighting like lilly limited limo lincoln link live living lk llc llp loan
loans locker locus lol london lotte lotto love lpl lplfinancial lr ls lt ltd ltda lu lundbeck luxe
luxury lv ly ma madrid maif maison makeup man management mango map market marketing markets marriott
marshalls mattel mba mc mckinsey md me med media meet melbourne meme memorial men menu merck
merckmsd mg mh miami microsoft mil mini mint mit mitsubishi mk ml mlb mls mm mma mn mo mobi mobile
moda moe moi mom monash money monster mormon mortgage moscow moto motorcycles mov movie mp mq mr ms
msd mt mtn mtr mu museum music mv mw mx my mz na nab nagoya name navy nba nc ne nec net netbank
netflix network neustar new news next nextdirect nexus nf nfl ng ngo nhk ni nico nike nikon ninja
nissan nissay nl no nokia norton now nowruz nowtv np nr nra nrw ntt nu nyc nz obi observer office
okinawa olayan olayangroup ollo om omega one ong onl online ooo open oracle orange org organic
origins osaka otsuka ott ovh pa page panasonic paris pars partners parts party pay pccw pe pet pf
pfizer pg ph pharmacy phd philips phone photo photography photos physio pics pictet pictures pid pin
ping pink pioneer pizza pk pl place play playstation plumbing plus pm pn pnc pohl poker politie porn
post pr praxi press prime pro prod productions prof progressive promo properties property protection
pru prudential ps pt pub pw pwc py qa qpon quebec quest racing radio re read realestate realtor
realty recipes red redumbrella rehab reise reisen reit reliance ren rent rentals repair report
republican rest restaurant review reviews rexroth rich richardli ricoh ril rio rip ro rocks rodeo
rogers room rs rsvp ru rugby ruhr run rw rwe ryukyu sa saarland safe safety sakura sale salon
samsclub samsung sandvik sandvikcoromant sanofi sap sarl sas save saxo sb sbi sbs sc scb schaeffler
schmidt scholarships school schule schwarz science scot sd se search seat secure security seek
select sener services seven sew sex sexy sfr sg sh shangrila sharp shell shia shiksha shoes shop
shopping shouji show si silk sina singles site sj sk ski skin sky skype sl sling sm smart smile sn
sncf so soccer social softbank software sohu solar solutions song sony soy spa space sport spot sr
srl ss st stada staples star statebank statefarm stc stcgroup stockholm storage store stream studio
study style su sucks supplies supply support surf surgery suzuki sv swatch swiss sx sy sydney
systems sz tab taipei talk taobao target tatamotors tatar tattoo tax taxi tc tci td tdk team tech
technology tel temasek tennis teva tf tg th thd theater theatre tiaa tickets tienda tips tires tirol
tj tjmaxx tjx tk tkmaxx tl tm tmall tn to today tokyo tools top toray toshiba total tours town
toyota toys tr trade trading training travel travelers travelersinsurance trust trv tt tube tui
tunes tushu tv tvs tw tz ua ubank ubs ug uk unicom university uno uol ups us uy uz va vacations vana
vanguard vc ve vegas ventures verisign versicherung vet vg vi viajes video vig viking villas vin vip
virgin visa vision viva vivo vlaanderen vn vodka volvo vote voting voto voyage vu wales walmart
walter wang wanggou watch watches weather weatherchannel web webcam weber website wed wedding weibo
weir wf whoswho wien wiki williamhill win windows wine winners wme woodside work works world wow ws
wtc wtf xbox xerox xin xxx xyz yachts yahoo yamaxun yandex ye yodobashi yoga yokohama you youtube yt
yun za zappos zara zero zip zm zone zuerich zw
"#;

pub fn tlds() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| TLDS_RAW.split_whitespace().collect())
}

pub fn is_valid_tld(tld: &str) -> bool {
    tlds().contains(tld.to_ascii_lowercase().as_str())
}

// ------------------------------------------------------------------ open_links.py

fn scheme_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[a-zA-Z][a-zA-Z0-9+.-]*:").unwrap())
}

fn domain_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$").unwrap())
}

/// Recognize explicit URL schemes (even when invalid) or bare domains with a
/// real IANA TLD (becoming `https://...`). Local bundle IDs and common file
/// extensions (`Notes.app`, `budget.csv`, `com.apple.Safari`) return `None`.
pub fn instant_link(name: &str) -> Option<String> {
    let host = name.split(['/', '#', '?']).next().unwrap_or(name);
    let (domain, port) = match host.split_once(':') {
        Some((d, p)) => (d, p),
        None => (host, ""),
    };
    let low = domain.to_ascii_lowercase();
    let local_prefix = (low.starts_with("com.") || low.starts_with("org.") || low.starts_with("net.") || low.starts_with("io."))
        && low.matches('.').count() >= 2;
    let local_suffix = [".app", ".exe", ".txt", ".md", ".pdf", ".docx", ".xlsx"]
        .iter()
        .any(|ext| low.ends_with(ext));
    let tld = low.rsplit_once('.').map(|(_, t)| t).unwrap_or("");
    let port_ok = port.is_empty() || port.bytes().all(|b| b.is_ascii_digit());
    if !local_prefix && !local_suffix && is_valid_tld(tld) && domain_re().is_match(domain) && port_ok {
        return Some(format!("https://{name}"));
    }
    if scheme_re().is_match(name) {
        return Some(name.to_string());
    }
    None
}

// ------------------------------------------------------------------ instant.py

pub const REPEAT_WINDOW_S: f64 = 15.0;
pub const NOTCH_PX: i32 = 120;
pub const DEFAULT_NOTCHES: i32 = 3;
pub const MAX_NOTCHES: i32 = 30;
pub const MAX_OPEN_CHARS: usize = 60;
pub const PAGE_FRACTION: f64 = 0.85;
pub const MAX_PAGES: i32 = 10;

pub const BROWSER_ONLY: &[&str] = &["find", "back", "forward", "reload", "new_tab"];

const BROWSER_NAMES: &[&str] = &[
    "chrome",
    "msedge",
    "edge",
    "arc",
    "orion",
    "zen",
    "zen browser",
    "duckduckgo",
    "librewolf",
    "tor browser",
    "mullvad browser",
    "waterfox",
    "floorp",
    "vivaldi",
    "sigmaos",
    "dia",
    "comet",
    "thorium",
    "yandex",
    "whale",
    "naver whale",
    "epiphany",
    "gnome web",
    "konqueror",
];

/// True when `app` (a reported or target app name) is a known web browser.
pub fn is_browser(app: Option<&str>) -> bool {
    static FAMILY: OnceLock<Regex> = OnceLock::new();
    let Some(app) = app else {
        return false;
    };
    let low = app.trim().to_ascii_lowercase();
    let name = low.strip_suffix(".exe").unwrap_or(&low).trim();
    if BROWSER_NAMES.contains(&name) {
        return true;
    }
    let re = FAMILY.get_or_init(|| {
        Regex::new(r"^(?:google\s+chrome|chromium|microsoft\s+edge|mozilla\s+firefox|firefox|safari|brave(?:\s+browser)?|opera)(?:\s.*)?$").unwrap()
    });
    re.is_match(name)
}

#[derive(Debug, Error)]
#[error("{0}")]
pub struct InstantError(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentKind {
    Open,
    Scroll,
    Press,
    Click,
    Type,
    Repeat,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Intent {
    pub kind: IntentKind,
    pub text: String,
    pub keys: Vec<String>,
    pub dx: i32,
    pub dy: i32,
    pub button: String,
    pub count: u32,
    pub scale: f64,
    pub pages: f64,
}

impl Intent {
    fn of(kind: IntentKind) -> Self {
        Self {
            kind,
            text: String::new(),
            keys: Vec::new(),
            dx: 0,
            dy: 0,
            button: "left".into(),
            count: 1,
            scale: 1.0,
            pages: 0.0,
        }
    }
}

fn quoted(s: &str) -> Option<&str> {
    let s = s.trim();
    let mut chars = s.chars();
    let first = chars.next()?;
    let last = chars.next_back()?;
    if (first == last && matches!(first, '"' | '\'' | '“')) || (first == '“' && last == '”') {
        Some(&s[first.len_utf8()..s.len() - last.len_utf8()])
    } else {
        None
    }
}

fn shortcut_keys(name: &str, platform: Option<&str>) -> Vec<String> {
    let mac = resolve_platform(platform).unwrap_or("macos") == "macos";
    match name {
        "back" => {
            if mac {
                vec!["cmd".into(), "[".into()]
            } else {
                vec!["alt".into(), "left".into()]
            }
        }
        "forward" => {
            if mac {
                vec!["cmd".into(), "]".into()]
            } else {
                vec!["alt".into(), "right".into()]
            }
        }
        other => {
            let key = match other {
                "find" => "f",
                "reload" => "r",
                "new_tab" => "t",
                "undo" => "z",
                _ => return Vec::new(),
            };
            vec![if mac { "cmd" } else { "control" }.into(), key.into()]
        }
    }
}

fn normalize_spanish_accents(s: &str) -> String {
    // Collapse common decomposed accents (e.g. a + U+0301 -> á, n + U+0303 -> ñ).
    s.replace("a\u{0301}", "á")
        .replace("e\u{0301}", "é")
        .replace("i\u{0301}", "í")
        .replace("o\u{0301}", "ó")
        .replace("u\u{0301}", "ú")
        .replace("n\u{0303}", "ñ")
}

/// Match `text` against the zero-latency instant command grammar, or return
/// `None` to fall back to the model.
pub fn match_command(
    text: &str,
    last_scroll: Option<(f64, i32, i32)>,
    now: Option<f64>,
    platform: Option<&str>,
    app: Option<&str>,
) -> Option<Intent> {
    static TASKY: OnceLock<Regex> = OnceLock::new();
    static ARTICLE: OnceLock<Regex> = OnceLock::new();
    static OPEN_NAME: OnceLock<Regex> = OnceLock::new();
    static POLITE: OnceLock<Regex> = OnceLock::new();
    static PLEASE_SUFFIX: OnceLock<Regex> = OnceLock::new();
    static OPEN_RE: OnceLock<Regex> = OnceLock::new();
    static SCROLL_RE: OnceLock<Regex> = OnceLock::new();
    static PAGE_SCROLL_RE: OnceLock<Regex> = OnceLock::new();
    static PAGE_KEY_RE: OnceLock<Regex> = OnceLock::new();
    static ANOTHER_PAGE_RE: OnceLock<Regex> = OnceLock::new();
    static TAB_RE: OnceLock<Regex> = OnceLock::new();
    static ZOOM_RE: OnceLock<Regex> = OnceLock::new();
    static CLICK_RE: OnceLock<Regex> = OnceLock::new();
    static REPEAT_RE: OnceLock<Regex> = OnceLock::new();
    static SHORTCUT_RE: OnceLock<Regex> = OnceLock::new();
    static OPEN_PREFIX: OnceLock<Regex> = OnceLock::new();
    static OPEN_APP_SUFFIX: OnceLock<Regex> = OnceLock::new();
    static OPEN_FOLDER_SUFFIX: OnceLock<Regex> = OnceLock::new();
    static PRESS_PREFIX: OnceLock<Regex> = OnceLock::new();
    static PRESS_SUFFIX: OnceLock<Regex> = OnceLock::new();

    if text.trim().contains('\n') || text.chars().count() > MAX_TYPE_CHARS + 16 {
        return None;
    }

    let polite = POLITE
        .get_or_init(|| Regex::new(r"(?i)^(?:please\s+|hey\s+freefall[,\s]+|freefall[,\s]+|can you\s+|could you\s+)+").unwrap());
    let please_suffix = PLEASE_SUFFIX.get_or_init(|| Regex::new(r"(?i)\splease[.!]*$").unwrap());

    let mut request = polite.replace(text.trim(), "").into_owned();
    if let Some(m) = please_suffix.find(&request) {
        let trimmed = request[..m.start()].trim_end();
        request = trimmed.strip_suffix(',').unwrap_or(trimmed).to_string();
    }

    let open_re = OPEN_RE.get_or_init(|| Regex::new(r"(?i)^open\s+(.+)$").unwrap());
    if let Some(caps) = open_re.captures(&request) {
        let rest = &caps[1];
        let q = quoted(rest);
        if q.is_some() || !rest.chars().any(char::is_whitespace) {
            let mut link = instant_link(q.unwrap_or(rest));
            if q.is_none()
                && rest.ends_with('.')
                && !rest.contains(['/', '#', '?'])
                && !link.as_deref().is_some_and(|l| l.starts_with("https://"))
                && let Some(retry) = instant_link(&rest[..rest.len() - 1])
                && retry.starts_with("https://")
            {
                link = Some(retry);
            }
            if let Some(url) = link {
                let mut intent = Intent::of(IntentKind::Open);
                intent.text = url;
                return Some(intent);
            }
        }
    }

    let s = request.replace('’', "'");
    let s = s.trim_end_matches([' ', '.', '!']).trim();
    if s.is_empty() {
        return None;
    }
    let low = s.to_lowercase();

    let (verb, rest) = match s.split_once(char::is_whitespace) {
        Some((v, r)) => (v.to_lowercase(), r.trim()),
        None => (low.as_str().to_string(), ""),
    };

    if !s.contains(['"', '\'', '“', '”', '‘', '«', '»']) {
        let shortcut_re = SHORTCUT_RE.get_or_init(|| {
            Regex::new(concat!(
                r"(?i)^(?:",
                r"(?P<find>find|find\s+(?:on|in)\s+(?:this\s+|the\s+)?page|(?:open|show)\s+(?:the\s+)?find(?:\s+bar)?|search\s+(?:on\s+)?(?:this|the)\s+page|abr[ea]\s+(?:la\s+)?barra\s+de\s+b[uú]squeda|buscar\s+en\s+(?:la|esta)\s+p[aá]gina)|",
                r"(?P<back>(?:go\s+)?back|go\s+back\s+a\s+page|(?:ir\s+)?atr[aá]s|vuelve\s+atr[aá]s|volver(?:\s+atr[aá]s)?|regresar)|",
                r"(?P<forward>go\s+forward|(?:ir\s+)?adelante|avanzar)|",
                r"(?P<reload>(?:reload|refresh)(?:\s+(?:the|this)\s+page)?|(?:recarga|recargar|actualiza|actualizar)(?:\s+(?:la|esta)\s+p[aá]gina)?)|",
                r"(?P<new_tab>(?:open\s+)?(?:a\s+)?new\s+tab|(?:abr[ea]\s+)?(?:una\s+)?nueva\s+pesta[nñ]a)|",
                r"(?P<undo>undo(?:\s+(?:that|it|this))?|deshac(?:er|e)(?:\s+eso)?)",
                r")$"
            ))
            .unwrap()
        });
        let norm = normalize_spanish_accents(&low);
        let cleaned = norm.trim_start_matches(['¡', '¿']).trim();
        if let Some(caps) = shortcut_re.captures(cleaned) {
            for name in ["find", "back", "forward", "reload", "new_tab", "undo"] {
                if caps.name(name).is_some() {
                    if BROWSER_ONLY.contains(&name) && !is_browser(app) {
                        return None;
                    }
                    let mut intent = Intent::of(IntentKind::Press);
                    intent.keys = shortcut_keys(name, platform);
                    return Some(intent);
                }
            }
        }
    }

    let tasky = TASKY.get_or_init(|| {
        Regex::new(r"(?i)\b(and|then|in|into|on|onto|to|with|for|from|at|about|after|before|until|so|that|which|if)\b|[,;:!?]").unwrap()
    });
    let article = ARTICLE.get_or_init(|| Regex::new(r"(?i)^(a|an|the|my|some|this|that|new)\b").unwrap());

    if verb == "type" && !rest.is_empty() {
        let body = if let Some(q) = quoted(rest) {
            q
        } else {
            if article.is_match(rest) || tasky.is_match(rest) {
                return None;
            }
            rest
        };
        if body.is_empty() || body.chars().count() > MAX_TYPE_CHARS || body.contains('\n') || !is_printable(body) {
            return None;
        }
        let mut intent = Intent::of(IntentKind::Type);
        intent.text = body.to_string();
        return Some(intent);
    }

    if verb == "open" && !rest.is_empty() {
        let open_prefix = OPEN_PREFIX.get_or_init(|| Regex::new(r"(?i)^(the|my)\s+").unwrap());
        let open_app = OPEN_APP_SUFFIX.get_or_init(|| Regex::new(r"(?i)\s(app|application)$").unwrap());
        let open_folder = OPEN_FOLDER_SUFFIX.get_or_init(|| Regex::new(r"(?i)\sfolder$").unwrap());
        let open_name = OPEN_NAME.get_or_init(|| Regex::new(r"^[\w .'&+~/-]+$").unwrap());

        let name = open_prefix.replace(rest, "");
        let name = open_app.replace(name.trim(), "");
        let name = open_folder.replace(name.trim(), "");
        let name = name.trim();
        let name_low = name.to_lowercase();
        if name.is_empty()
            || name.chars().count() > MAX_OPEN_CHARS
            || name.split_whitespace().count() > 4
            || !open_name.is_match(name)
            || article.is_match(name)
            || tasky.is_match(name)
            || matches!(
                name_low.as_str(),
                "tab" | "window" | "it" | "this" | "that" | "up" | "a new tab" | "new tab"
            )
        {
            return None;
        }
        let mut intent = Intent::of(IntentKind::Open);
        intent.text = name.to_string();
        return Some(intent);
    }

    let scroll_re = SCROLL_RE.get_or_init(|| {
        Regex::new(r"(?i)^scroll\s+(up|down)(?:\s+(?:by\s+)?(\d{1,3})(?:\s+(?:times|notches|steps|lines))?|\s+(a\s+(?:little\s+)?bit|a\s+little|a\s+lot|more))?$").unwrap()
    });
    if let Some(caps) = scroll_re.captures(&low) {
        let sign = if &caps[1] == "down" { 1 } else { -1 };
        let mut notches = DEFAULT_NOTCHES;
        if let Some(num) = caps.get(2) {
            notches = num.as_str().parse::<i32>().ok()?;
            if !(1..=MAX_NOTCHES).contains(&notches) {
                return None;
            }
        } else if let Some(word) = caps.get(3) {
            let w = word.as_str();
            notches = if w.contains("lot") {
                8
            } else if w == "more" {
                DEFAULT_NOTCHES
            } else {
                1
            };
        }
        let mut intent = Intent::of(IntentKind::Scroll);
        intent.dy = sign * notches * NOTCH_PX;
        return Some(intent);
    }

    let page_scroll_re = PAGE_SCROLL_RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:scroll|go|move)\s+(up|down)\s+(?:by\s+)?(?:(half)\s+(?:a\s+|of\s+a\s+)?|(a|one|two|three|four|five|\d{1,2})\s+(?:full\s+|whole\s+|entire\s+)?)(?:page|screen)s?$").unwrap()
    });
    if let Some(caps) = page_scroll_re.captures(&low) {
        let sign = if &caps[1] == "down" { 1.0 } else { -1.0 };
        let mut intent = Intent::of(IntentKind::Scroll);
        if caps.get(2).is_some() {
            intent.pages = sign * 0.5;
            return Some(intent);
        }
        let n_str = caps.get(3)?.as_str();
        let n = match n_str {
            "a" | "one" | "1" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            "five" => 5,
            other => other.parse::<i32>().ok()?,
        };
        if !(1..=MAX_PAGES).contains(&n) {
            return None;
        }
        intent.pages = sign * (n as f64);
        return Some(intent);
    }

    let page_key_re = PAGE_KEY_RE.get_or_init(|| Regex::new(r"(?i)^page\s+(up|down)$").unwrap());
    if let Some(caps) = page_key_re.captures(&low) {
        let mut intent = Intent::of(IntentKind::Scroll);
        intent.pages = if &caps[1] == "down" { 1.0 } else { -1.0 };
        return Some(intent);
    }

    let another_page_re = ANOTHER_PAGE_RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:another|one\s+more|next)\s+(?:full\s+)?(?:page|screen)$|^another(?:\s+one)?$").unwrap()
    });
    if another_page_re.is_match(&low) {
        if let (Some((t, dx, dy)), Some(now_t)) = (last_scroll, now)
            && (0.0..=REPEAT_WINDOW_S).contains(&(now_t - t))
            && (dx != 0 || dy != 0)
        {
            let mut intent = Intent::of(IntentKind::Repeat);
            intent.dx = dx;
            intent.dy = dy;
            return Some(intent);
        }
        if low.starts_with("another") && !low.contains("page") && !low.contains("screen") {
            return None;
        }
        let mut intent = Intent::of(IntentKind::Scroll);
        intent.pages = 1.0;
        return Some(intent);
    }

    let tab_re = TAB_RE.get_or_init(|| Regex::new(r"(?i)^(?:(?:go|switch)\s+to\s+)?(?:the\s+)?(next|previous|prev)\s+tab$").unwrap());
    if let Some(caps) = tab_re.captures(&low) {
        let mut intent = Intent::of(IntentKind::Press);
        intent.keys = if &caps[1] == "next" {
            vec!["control".into(), "tab".into()]
        } else {
            vec!["control".into(), "shift".into(), "tab".into()]
        };
        return Some(intent);
    }

    let zoom_re = ZOOM_RE.get_or_init(|| Regex::new(r"(?i)^zoom\s+(in|out)$").unwrap());
    if let Some(caps) = zoom_re.captures(&low) {
        let shortcut = if resolve_platform(platform).unwrap_or("macos") == "macos" {
            "cmd"
        } else {
            "control"
        };
        let mut intent = Intent::of(IntentKind::Press);
        intent.keys = vec![
            shortcut.into(),
            if &caps[1] == "in" { "=" } else { "-" }.into(),
        ];
        return Some(intent);
    }

    if verb == "press" && !rest.is_empty() {
        let press_prefix = PRESS_PREFIX.get_or_init(|| Regex::new(r"(?i)^the\s+").unwrap());
        let press_suffix = PRESS_SUFFIX.get_or_init(|| Regex::new(r"(?i)\s(key|keys)$").unwrap());
        let chord = press_prefix.replace(rest, "");
        let chord = press_suffix.replace(chord.trim(), "");
        let replaced = chord.trim().replace('+', " ");
        let words: Vec<&str> = replaced.split_whitespace().collect();
        if words.is_empty() || words.len() > 5 {
            return None;
        }
        let windows_keys = resolve_platform(platform).unwrap_or("macos") == "windows";
        let keys = parse_combo(&words.join("+"), windows_keys)?;
        let mut intent = Intent::of(IntentKind::Press);
        intent.keys = keys;
        return Some(intent);
    }

    let click_re = CLICK_RE.get_or_init(|| Regex::new(r"(?i)^(?:(double|right)[\s-]+)?click(?:\s+(?:here|there|it|that))?$").unwrap());
    if let Some(caps) = click_re.captures(&low) {
        let mut intent = Intent::of(IntentKind::Click);
        match caps.get(1).map(|m| m.as_str()) {
            Some("double") => intent.count = 2,
            Some("right") => intent.button = "right".into(),
            _ => {}
        }
        return Some(intent);
    }

    let repeat_re = REPEAT_RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:(again|once\s+more|one\s+more\s+time|keep\s+going|keep\s+scrolling|scroll\s+more|more)|((?:a\s+)?(?:little|tiny|bit|wee)(?:\s+bit)?\s+more))$").unwrap()
    });
    if let Some(caps) = repeat_re.captures(&low)
        && let (Some((t, dx, dy)), Some(now_t)) = (last_scroll, now)
        && (0.0..=REPEAT_WINDOW_S).contains(&(now_t - t))
        && (dx != 0 || dy != 0)
    {
        let mut intent = Intent::of(IntentKind::Repeat);
        intent.dx = dx;
        intent.dy = dy;
        intent.scale = if caps.get(2).is_some() { 0.5 } else { 1.0 };
        return Some(intent);
    }

    None
}

fn scaled(v: i32, k: f64) -> i32 {
    if v == 0 {
        return 0;
    }
    let mag = ((v.unsigned_abs() as f64) * k).round().max(40.0) as i32;
    if v < 0 { -mag } else { mag }
}

/// Convert a matched [`Intent`] into command lines for a frame of `width` x `height` pixels.
pub fn plan(intent: &Intent, width: i32, height: i32, pointer: Option<(i32, i32)>) -> Result<Vec<String>, InstantError> {
    if width <= 0 || height <= 0 {
        return Err(InstantError("no screen frame yet".into()));
    }
    let pointer = pointer.filter(|&(px, py)| px >= 0 && px < width && py >= 0 && py < height);
    let (x, y) = pointer.unwrap_or((width / 2, height / 2));

    match intent.kind {
        IntentKind::Scroll => {
            let mut dy = intent.dy;
            if intent.pages != 0.0 {
                let mag = (intent.pages.abs() * (height as f64) * PAGE_FRACTION)
                    .round()
                    .max(NOTCH_PX as f64) as i32;
                dy = if intent.pages < 0.0 { -mag } else { mag };
            }
            Ok(vec![format!("scroll {x} {y} {} {dy}", intent.dx)])
        }
        IntentKind::Repeat => Ok(vec![format!(
            "scroll {x} {y} {} {}",
            scaled(intent.dx, intent.scale),
            scaled(intent.dy, intent.scale)
        )]),
        IntentKind::Press => Ok(vec![format!("press {}", intent.keys.join("+"))]),
        IntentKind::Type => Ok(vec![format!("type {}", quote(&intent.text))]),
        IntentKind::Open => {
            if let Some(err) = link_error(&intent.text) {
                return Err(InstantError(err.to_string()));
            }
            if intent.text.chars().count() > MAX_LINK_CHARS {
                return Err(InstantError(format!(
                    "open address exceeds {MAX_LINK_CHARS} characters"
                )));
            }
            Ok(vec![format!("open {}", quote(&intent.text))])
        }
        IntentKind::Click => {
            if pointer.is_none() {
                return Err(InstantError(
                    "Point at what to click, then hold the talk keys and say “click”: the pointer is not over the screen Freefall sees.".into(),
                ));
            }
            if intent.count == 2 {
                return Ok(vec![format!("double {x} {y}")]);
            }
            if intent.button == "right" {
                Ok(vec![format!("click {x} {y} right")])
            } else {
                Ok(vec![format!("click {x} {y}")])
            }
        }
    }
}

/// Map a global Quartz point `(gx, gy)` to pixels of `frame`, or `None` if outside.
pub fn pointer_in_frame(
    gx: f64,
    gy: f64,
    frame: &Frame,
    displays: &HashMap<u32, DisplayGeometry>,
) -> Option<(i32, i32)> {
    if !gx.is_finite() || !gy.is_finite() {
        return None;
    }
    let (ox, oy, w_pt, h_pt) = if let Some(arr) = frame.meta.get("region").and_then(|v| v.as_array())
        && arr.len() == 4
        && let (Some(a), Some(b), Some(c), Some(d)) = (
            arr[0].as_f64(),
            arr[1].as_f64(),
            arr[2].as_f64(),
            arr[3].as_f64(),
        ) {
        (a, b, c, d)
    } else {
        let disp_id = frame.meta.get("display").and_then(|v| v.as_u64())? as u32;
        let d = displays.get(&disp_id)?;
        (d.x, d.y, d.width_pt, d.height_pt)
    };
    if w_pt <= 0.0 || h_pt <= 0.0 {
        return None;
    }
    let (lx, ly) = (gx - ox, gy - oy);
    if !(0.0 <= lx && lx < w_pt && 0.0 <= ly && ly < h_pt) {
        return None;
    }
    let px = (lx * (frame.width as f64) / w_pt) as i32;
    let py = (ly * (frame.height as f64) / h_pt) as i32;
    Some((px, py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_and_tld_detection() {
        assert!(is_valid_tld("com"));
        assert!(is_valid_tld("dev"));
        assert!(!is_valid_tld("csv"));
        assert_eq!(instant_link("example.com"), Some("https://example.com".into()));
        assert_eq!(instant_link("docs.rs/tokio"), Some("https://docs.rs/tokio".into()));
        assert_eq!(instant_link("Notes.app"), None);
        assert_eq!(instant_link("com.apple.Safari"), None);
        assert_eq!(instant_link("budget.csv"), None);
        assert_eq!(instant_link("mailto:a@example.com"), Some("mailto:a@example.com".into()));
    }

    #[test]
    fn instant_scroll_tab_zoom_press_click_type_open() {
        let i = match_command("scroll down", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["scroll 500 400 0 360"]);

        let i = match_command("next tab", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["press control+tab"]);

        let i = match_command("zoom in", None, None, Some("linux"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["press control+="]);

        let i = match_command("press cmd+t", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["press cmd+t"]);

        let i = match_command("double click", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, Some((120, 340))).unwrap(), vec!["double 120 340"]);
        assert!(plan(&i, 1000, 800, None).is_err());

        let i = match_command("type \"hello world\"", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["type \"hello world\""]);

        // Task-like phrase falls back to the model.
        assert!(match_command("type a reply to Anna", None, None, Some("macos"), None).is_none());

        let i = match_command("please open Safari.", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["open \"Safari\""]);

        // Dictated domain with trailing period becomes https:// link.
        let i = match_command("Open Amazon.com.", None, None, Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["open \"https://Amazon.com\""]);
    }

    #[test]
    fn repeat_and_browser_only_shortcuts() {
        let i = match_command("again", Some((10.0, 0, 360)), Some(15.0), Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["scroll 500 400 0 360"]);

        let i = match_command("a little more", Some((10.0, 0, 360)), Some(12.0), Some("macos"), None).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["scroll 500 400 0 180"]);

        // Expired repeat window.
        assert!(match_command("again", Some((10.0, 0, 360)), Some(30.0), Some("macos"), None).is_none());

        // Browser-only shortcuts only match in known browsers.
        assert!(match_command("reload", None, None, Some("macos"), Some("Xcode")).is_none());
        let i = match_command("reload", None, None, Some("macos"), Some("Google Chrome")).unwrap();
        assert_eq!(plan(&i, 1000, 800, None).unwrap(), vec!["press cmd+r"]);
    }
}
