//! The word lists of the speech normalizer, the same lists as the engine's `trnorm/lexicon.py`.
//!
//! The lists are data only. The matching logic is in `trnorm`.

pub(crate) const MONTHS: &[&str] = &[
    "",
    "Ocak",
    "Şubat",
    "Mart",
    "Nisan",
    "Mayıs",
    "Haziran",
    "Temmuz",
    "Ağustos",
    "Eylül",
    "Ekim",
    "Kasım",
    "Aralık",
];

pub(crate) const LETTER_NAMES: &[(char, &str)] = &[
    ('A', "a"), ('B', "be"), ('C', "ce"), ('Ç', "çe"), ('D', "de"), ('E', "e"), ('F', "fe"),
    ('G', "ge"), ('Ğ', "yumuşak ge"), ('H', "he"), ('I', "ı"), ('İ', "i"), ('J', "je"),
    ('K', "ka"), ('L', "le"), ('M', "me"), ('N', "ne"), ('O', "o"), ('Ö', "ö"), ('P', "pe"),
    ('Q', "kü"), ('R', "re"), ('S', "se"), ('Ş', "şe"), ('T', "te"), ('U', "u"), ('Ü', "ü"),
    ('V', "ve"), ('W', "çift ve"), ('X', "iks"), ('Y', "ye"), ('Z', "ze"),
    ('Â', "a"), ('Î', "i"), ('Û', "u"),
];

pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    LETTER_NAMES.iter().find(|(k, _)| *k == c).map(|(_, v)| *v)
}

/// Acronyms whose usual reading differs from plain spelling or a plain word reading.
pub(crate) const ACRONYMS: &[(&str, &str)] = &[
    ("THY", "te ha ye"),
    ("HDP", "ha de pe"),
    ("AKP", "a ka pe"),
    ("AK", "ak"),
    ("CHP", "ce he pe"),
    ("MHP", "me he pe"),
    ("NTV", "en te ve"),
    ("CNN", "si en en"),
    ("BBC", "bi bi si"),
    ("CEO", "si i o"),
    ("DİSK", "disk"),
    ("TOGG", "tog"),
    ("WC", "ve ce"),
    ("COVID", "kovid"),
    ("UNICEF", "yunisef"),
    ("RTÜK", "re te ü ka"),
    ("İTÜ", "i te ü"),
    ("YTÜ", "ye te ü"),
    ("KTÜ", "ka te ü"),
    ("ODTÜ", "o de te ü"),
    ("MS", "milattan sonra"),
    ("MÖ", "milattan önce"),
    ("TL", "te le"),
    ("IMF", "ay em ef"),
    ("AI", "ey ay"),
    ("PhD", "pi eyç di"),
    ("OK", "okey"),
    ("SOS", "es o es"),
    ("FBI", "ef bi ay"),
    ("CIA", "si ay ey"),
    ("UFO", "ufo"),
    ("LGBT", "le ge be te"),
    ("WWE", "dabılyu dabılyu i"),
    ("HTML", "he te me le"),
    ("CSS", "ce se se"),
    ("API", "a pe i"),
    ("URL", "u re le"),
    ("VIP", "vip"),
    ("IBAN", "iban"),
    ("SMS", "esemes"),
    ("FAST", "fast"),
    ("SIM", "sim"),
    ("POS", "pos"),
    ("MHRS", "me he re se"),
    ("PIN", "pin"),
    ("OTP", "o te pe"),
    ("IKEA", "ikea"),
    ("QR", "kü ar"),
    ("LC", "el si"),
    ("ISBN", "i se be ne"),
    ("IQ", "ay kü"),
    ("IP", "i pe"),
    ("IT", "ay ti"),
    ("ID", "ay di"),
    ("ISO", "iso"),
    ("BIOS", "bayos"),
    ("BIST", "bist"),
    ("BİST", "bist"),
    ("BMW", "be me ve"),
    ("PDF", "pe de ef"),
];

/// Brands and English loanwords whose spelling misleads a Turkish reader.
pub(crate) const FOREIGN_NAMES: &[(&str, &str)] = &[
    ("ChatGPT", "çet ci pi ti"),
    ("OpenAI", "opın ey ay"),
    ("Claude", "klod"),
    ("Gemini", "ceminay"),
    ("Anthropic", "entropik"),
    ("Copilot", "kopaylıt"),
    ("Codex", "kodeks"),
    ("DeepSeek", "dipsik"),
    ("Midjourney", "midcörni"),
    ("Perplexity", "pörpleksiti"),
    ("Hugging Face", "haging feys"),
    ("EMA Lightning", "ema laytning"),
    ("ema-lightning", "ema laytning"),
    ("Lightning", "laytning"),
    ("GitHub", "githab"),
    ("GitLab", "gitleb"),
    ("Docker", "dokır"),
    ("Kubernetes", "kubırnetis"),
    ("Python", "paytın"),
    ("JavaScript", "cavaskript"),
    ("TypeScript", "taypskript"),
    ("Java", "cava"),
    ("React", "riekt"),
    ("Rust", "rast"),
    ("Linux", "linuks"),
    ("Visual Studio Code", "vijuıl stüdyo kod"),
    ("Visual Studio", "vijuıl stüdyo"),
    ("VS Code", "vi es kod"),
    ("Stack Overflow", "stek ovırflov"),
    ("Jira", "cira"),
    ("Notion", "noşın"),
    ("Slack", "slek"),
    ("Zoom", "zum"),
    ("Microsoft", "maykrosoft"),
    ("Windows", "vindovs"),
    ("Office", "ofis"),
    ("Excel", "eksel"),
    ("PowerPoint", "pavırpoynt"),
    ("Outlook", "autluk"),
    ("Teams", "tims"),
    ("OneDrive", "vandrayv"),
    ("Xbox", "eksboks"),
    ("PlayStation", "pleysteyşın"),
    ("Google", "gugıl"),
    ("Gmail", "cimeyl"),
    ("Chrome", "krom"),
    ("Firefox", "fayırfoks"),
    ("Google Play Store", "gugıl pley stor"),
    ("Google Play", "gugıl pley"),
    ("Play Store", "pley stor"),
    ("App Store", "ep stor"),
    ("Apple", "epıl"),
    ("iPhone", "ayfon"),
    ("iPad", "aypad"),
    ("iCloud", "ayklaud"),
    ("iOS", "ay o es"),
    ("macOS", "mek o es"),
    ("MacBook", "mekbuk"),
    ("AirPods", "erpods"),
    ("Galaxy", "geleksi"),
    ("Huawei", "huavey"),
    ("Xiaomi", "şaomi"),
    ("NVIDIA", "envidya"),
    ("Intel", "intel"),
    ("Bluetooth", "blutut"),
    ("Wi-Fi", "vayfay"),
    ("WiFi", "vayfay"),
    ("Max", "maks"),
    ("Plus", "plas"),
    ("YouTube", "yutub"),
    ("WhatsApp", "vatsap"),
    ("Instagram", "instagram"),
    ("Facebook", "feysbuk"),
    ("Twitter", "tivitır"),
    ("LinkedIn", "linkedin"),
    ("Snapchat", "snepçet"),
    ("Pinterest", "pintırest"),
    ("Netflix", "netfliks"),
    ("Spotify", "spotifay"),
    ("Disney+", "disni plas"),
    ("Disney", "disni"),
    ("PayPal", "peypal"),
    ("Mastercard", "mastırkard"),
    ("Airbnb", "erbienbi"),
    ("Turkcell", "türksel"),
    ("Vodafone", "vodafon"),
    ("Coca-Cola", "koka kola"),
    ("Coca Cola", "koka kola"),
    ("McDonald's", "mekdonılds"),
    ("McDonalds", "mekdonılds"),
    ("Burger King", "börgır king"),
    ("Starbucks", "starbaks"),
    ("Nescafé", "neskafe"),
    ("Nescafe", "neskafe"),
    ("Nike", "nayki"),
    ("Waikiki", "vaykiki"),
    ("Mercedes-Benz", "mersedes benz"),
    ("Mercedes", "mersedes"),
    ("Volkswagen", "folksvagen"),
    ("Renault", "reno"),
    ("Peugeot", "pejo"),
    ("Citroën", "sitroen"),
    ("Citroen", "sitroen"),
    ("Chevrolet", "şevrole"),
    ("Porsche", "porşe"),
    ("Jeep", "cip"),
    ("Range Rover", "reync rovır"),
    ("Land Rover", "lend rovır"),
    ("online", "onlayn"),
    ("offline", "oflayn"),
    ("meeting", "miting"),
    ("e-mail", "imeyl"),
    ("email", "imeyl"),
    ("mail", "meyl"),
    ("forward", "forvırd"),
    ("feature", "fiçır"),
    ("deploy", "diploy"),
    ("update", "apdeyt"),
    ("upgrade", "apgreyd"),
    ("download", "davnlod"),
    ("upload", "aplod"),
    ("feedback", "fidbek"),
    ("deadline", "dedlayn"),
    ("brief", "brif"),
    ("team", "tim"),
    ("weekend", "vikend"),
    ("laptop", "leptop"),
    ("software", "softver"),
    ("hardware", "hardver"),
    ("startup", "startap"),
    ("influencer", "influensır"),
    ("podcast", "podkast"),
    ("streaming", "striming"),
    ("story", "stori"),
    ("follower", "folovır"),
    ("password", "pasvord"),
    ("browser", "bravzır"),
    ("server", "sörvır"),
    ("backend", "bekend"),
    ("debug", "dibag"),
    ("release", "rilis"),
    ("commit", "komit"),
    ("chat", "çet"),
    ("gaming", "geyming"),
    ("cloud", "klaud"),
];

/// Keys matched only as written and in Latin ALL CAPS: the lowercase form is an ordinary word.
pub(crate) const FOREIGN_NAMES_EXACT_CASE: &[&str] = &[
    "React", "Rust", "Java", "Office", "Teams", "Plus", "Lightning", "Gemini"];

/// Short Turkish words that appear in ALL-CAPS headlines and must not be spelled.
pub(crate) const CAPS_WORDS: &[&str] = &[
    "VE", "DE", "DA", "BU", "ŞU", "Mİ", "MI", "MU", "MÜ", "NE", "EN", "İLE",
    "Kİ", "YA", "AMA", "BİR", "İKİ", "ÜÇ", "SON", "İLK", "HER", "HİÇ", "YOK",
    "VAR", "ÇOK", "AZ", "İÇ", "DIŞ", "BEN", "SEN", "BİZ", "SİZ", "ŞOK", "ÖN",
    "AÇ", "AT", "AL", "VER", "GEL", "GİT", "OL", "YAP", "UN", "SU", "ON", "AY",
    "YIL", "GÜN",
];

pub(crate) const ABBREVIATIONS: &[(&str, &str)] = &[
    ("Prof. Dr.", "profesör doktor"),
    ("Doç. Dr.", "doçent doktor"),
    ("Yrd. Doç. Dr.", "yardımcı doçent doktor"),
    ("Dr. Öğr. Üyesi", "doktor öğretim üyesi"),
    ("Öğr. Gör.", "öğretim görevlisi"),
    ("Arş. Gör.", "araştırma görevlisi"),
    ("Uzm. Dr.", "uzman doktor"),
    ("Op. Dr.", "operatör doktor"),
    ("Yrd. Doç.", "yardımcı doçent"),
    ("Ltd. Şti.", "limitet şirketi"),
    ("San. ve Tic.", "sanayi ve ticaret"),
    ("Tic. Ltd. Şti.", "ticaret limitet şirketi"),
    ("T.C.", "te ce"),
    ("A.Ş.", "anonim şirketi"),
    ("M.Ö.", "milattan önce"),
    ("M.S.", "milattan sonra"),
    ("Prof.", "profesör"),
    ("Doç.", "doçent"),
    ("Dr.", "doktor"),
    ("Av.", "avukat"),
    ("Uzm.", "uzman"),
    ("Müh.", "mühendis"),
    ("Hz.", "hazreti"),
    ("Sn.", "sayın"),
    ("Alb.", "albay"),
    ("Yzb.", "yüzbaşı"),
    ("Bşk.", "başkanı"),
    ("Gn.", "genel"),
    ("Md.", "müdürü"),
    ("Mah.", "mahallesi"),
    ("Mh.", "mahallesi"),
    ("Cad.", "caddesi"),
    ("Cd.", "caddesi"),
    ("Sok.", "sokak"),
    ("Sk.", "sokak"),
    ("Bulv.", "bulvarı"),
    ("Blv.", "bulvarı"),
    ("Apt.", "apartmanı"),
    ("Ap.", "apartmanı"),
    ("Şti.", "şirketi"),
    ("Ltd.", "limitet"),
    ("Tic.", "ticaret"),
    ("San.", "sanayi"),
    ("vb.", "ve benzeri"),
    ("vs.", "vesaire"),
    ("vd.", "ve diğerleri"),
    ("bkz.", "bakınız"),
    ("Bkz.", "bakınız"),
    ("örn.", "örneğin"),
    ("Örn.", "örneğin"),
    ("yy.", "yüzyıl"),
    ("yak.", "yaklaşık"),
    ("ort.", "ortalama"),
    ("maks.", "maksimum"),
    ("Tel.", "telefon"),
    ("No.", "numara"),
    ("Nu.", "numara"),
    ("No:", "numara:"),
    ("Tel:", "telefon:"),
    ("Faks:", "faks:"),
    ("Fax:", "faks:"),
    ("GSM:", "ge se me:"),
];

/// Titles that are also written in capitals or without the spaces after their dots.
pub(crate) const TITLE_ABBREVIATIONS: &[&str] = &[
    "Prof. Dr.", "Doç. Dr.", "Yrd. Doç. Dr.", "Dr. Öğr. Üyesi", "Öğr. Gör.", "Arş. Gör.",
    "Uzm. Dr.", "Op. Dr.", "Yrd. Doç.", "Prof.", "Doç.", "Dr.", "Uzm.", "Müh.",
];

/// Abbreviations that can also end a sentence: their period doubles as a full stop.
pub(crate) const SENTENCE_FINAL_ABBR: &[&str] = &["vb.", "vs.", "vd.", "yy.", "A.Ş.", "Şti.", "Ltd.", "M.Ö.", "M.S."];

pub(crate) const CURRENCY_WORDS: &[(&str, &str)] = &[
    ("TL", "lira"), ("₺", "lira"), ("TRY", "lira"), ("lira", "lira"),
    ("$", "dolar"), ("USD", "dolar"), ("dolar", "dolar"),
    ("€", "avro"), ("EUR", "avro"), ("avro", "avro"), ("euro", "avro"), ("Euro", "avro"),
    ("£", "sterlin"), ("GBP", "sterlin"), ("sterlin", "sterlin"),
    ("¥", "yen"), ("JPY", "yen"),
    ("₽", "ruble"), ("RUB", "ruble"),
    ("CHF", "isviçre frangı"),
];

pub(crate) const CURRENCY_SUBUNIT: &[(&str, &str)] =
    &[("lira", "kuruş"), ("dolar", "sent"), ("avro", "sent"), ("sterlin", "peni")];

pub(crate) const UNITS: &[(&str, &str)] = &[
    ("km", "kilometre"), ("m", "metre"), ("cm", "santimetre"), ("mm", "milimetre"),
    ("µm", "mikrometre"), ("μm", "mikrometre"), ("nm", "nanometre"),
    ("km²", "kilometrekare"), ("km2", "kilometrekare"), ("m²", "metrekare"), ("m2", "metrekare"),
    ("cm²", "santimetrekare"), ("m³", "metreküp"), ("m3", "metreküp"), ("cm³", "santimetreküp"),
    ("cc", "santimetreküp"), ("ha", "hektar"), ("dönüm", "dönüm"),
    ("kg", "kilogram"), ("g", "gram"), ("gr", "gram"), ("mg", "miligram"), ("µg", "mikrogram"),
    ("mcg", "mikrogram"), ("ton", "ton"),
    ("lt", "litre"), ("l", "litre"), ("L", "litre"), ("ml", "mililitre"), ("mL", "mililitre"),
    ("cl", "santilitre"),
    ("sn", "saniye"), ("sn.", "saniye"), ("dk", "dakika"), ("dk.", "dakika"), ("dak", "dakika"),
    ("sa", "saat"), ("ms", "milisaniye"),
    ("kWh", "kilovatsaat"), ("kW", "kilovat"), ("MW", "megavat"), ("GW", "gigavat"), ("W", "vat"),
    ("V", "volt"), ("mV", "milivolt"), ("kV", "kilovolt"), ("mA", "miliamper"),
    ("mAh", "miliamper saat"),
    ("Hz", "hertz"), ("kHz", "kilohertz"), ("MHz", "megahertz"), ("GHz", "gigahertz"),
    ("dB", "desibel"), ("kcal", "kilokalori"), ("cal", "kalori"), ("bar", "bar"), ("rpm", "devir"),
    ("KB", "kilobayt"), ("kB", "kilobayt"), ("MB", "megabayt"), ("GB", "gigabayt"),
    ("TB", "terabayt"),
    ("Mbps", "megabit"), ("Gbps", "gigabit"), ("px", "piksel"), ("MP", "megapiksel"),
    ("mmHg", "milimetre cıva"),
];

pub(crate) const SPEED_UNITS: &[(&str, &str, &str)] = &[
    ("km/sa", "saatte", "kilometre"),
    ("km/s", "saatte", "kilometre"),
    ("km/h", "saatte", "kilometre"),
    ("m/sn", "saniyede", "metre"),
    ("m/s", "saniyede", "metre"),
];

/// Words that, among the last three before a 5+ digit number, mark it as an identifier.
pub(crate) const ID_CONTEXT: &[&str] = &[
    "numara", "no", "sipariş", "takip", "kod", "hesap", "hesab", "kimlik", "kimliğ",
    "tc", "iban", "ıban", "telefon", "tel", "gsm", "hat", "hatt", "fatura", "referans", "pnr",
    "seri", "şifre", "pin", "pın", "posta", "plaka", "müşteri", "abone", "sicil", "dosya",
    "poliçe", "kart", "başvuru", "rezervasyon", "barkod", "ürün", "hesabı", "numarası",
];

/// Cues that match only as whole words.
pub(crate) const ID_EXACT: &[&str] = &["no", "tc", "tel", "gsm", "hat", "pin", "pın", "pnr", "seri", "otp"];

/// A count is not an identifier: the word right before it names a quantity.
pub(crate) const QUANTITY_BEFORE: &[&str] = &[
    "sayı", "sayısı", "adet", "adedi", "tutar", "tutarı", "borç", "borcu", "limit", "limiti",
    "miktar", "miktarı", "bedel", "bedeli", "ücret", "ücreti", "fiyat", "fiyatı", "bakiye",
    "bakiyesi", "toplam",
];

/// ...or the word after it is a unit or a counted noun.
pub(crate) const QUANTITY_AFTER: &[&str] = &[
    "kişi", "adet", "tane", "lira", "kuruş", "dolar", "avro", "euro", "sterlin", "yıl", "gün",
    "hafta", "saat", "dakika", "saniye", "metre", "kilometre", "kilo", "kilogram", "gram", "ton",
    "litre", "kez", "defa", "personel", "çalışan", "öğrenci", "üye", "takipçi", "abone",
    "başvuru", "konut", "araç", "bit",
];

/// Capitalized words after which "N." is still an ordinal ("3. Lig", "II. Dünya Savaşı").
pub(crate) const ORDINAL_CAP_NOUNS: &[&str] = &[
    "Lig", "Dünya", "Ordu", "Kolordu", "Tümen", "Cadde", "Sokak", "Bölge", "Sınıf", "Kat",
    "Murat", "Selim", "Mehmet", "Ahmet", "Mahmut", "Abdülhamit", "Abdülhamid", "Bayezid",
    "Beyazıt", "Mustafa", "Osman", "Süleyman", "Dönem", "Yasama", "Meclis", "Ulusal",
    "Uluslararası", "Asliye", "Ağır", "İdare", "Sulh", "İcra", "Noter", "Etap", "Kısım",
    "Bölüm", "Ünite", "Sezon", "Hafta", "Tur", "Yıl", "Baskı", "Cilt", "Kitap", "Madde",
    "Fıkra", "Bent", "Ordusu", "Filo", "Tugay", "Alay", "Lige", "Ligde", "Kongre", "Kurultay",
    "Olağan", "Olağanüstü", "Festival", "Yüzyıl", "Murad", "Mehmed", "Ahmed", "Mahmud",
    "Orhan", "Abdülaziz", "Abdülmecid", "Abdülmecit", "Louis", "Charles", "Henry", "George",
    "Edward", "Elizabeth", "Wilhelm", "Friedrich", "Frederick", "Ferdinand", "Karl", "Carlos",
    "Felipe", "Napolyon", "Petro", "Katerina", "Nikola", "Aleksandr", "Konstantin", "Leo",
    "Pius", "Paul", "John", "Juan",
];

pub(crate) const ORDINAL_CAP_PREFIXES: &[&str] = &["Yüzyıl", "Dünya", "Lig"];

/// Titles after which a lone I. or X. is an initial, not an ordinal.
pub(crate) const INITIAL_TITLES: &[&str] = &[
    "dr", "doktor", "prof", "profesör", "doç", "doçent", "av", "avukat", "op", "operatör", "uzm",
    "uzman", "müh", "mühendis", "sn", "sayın", "bay", "bayan", "mr", "mrs", "ms", "görevlisi",
    "üyesi", "hazreti", "üniversitesi",
];

/// Lowercase suffixes that a number takes even without an apostrophe ("1990larda").
pub(crate) const BARE_NUMBER_SUFFIXES: &[&str] = &[
    "de", "da", "te", "ta", "den", "dan", "ten", "tan", "deki", "daki", "teki", "taki",
    "e", "a", "ye", "ya", "i", "ı", "u", "ü", "yi", "yı", "yu", "yü",
    "in", "ın", "un", "ün", "nin", "nın", "nun", "nün",
    "le", "la", "yle", "yla", "ler", "lar", "lerde", "larda", "lerden", "lardan",
    "lere", "lara", "leri", "ları", "lerin", "ların", "li", "lı", "lu", "lü",
    "lik", "lık", "luk", "lük", "şer", "şar",
];

/// Words right before "N/M" that make it an address number ("No: 12/4").
pub(crate) const ADDRESS_NUMBER_CONTEXT: &[&str] = &[
    "no", "nu", "numara", "numarası", "numaralı", "kapı", "daire", "dairesi", "kat", "blok",
    "bina", "apt", "apartman", "apartmanı", "cadde", "caddesi", "sokak", "sokağı", "bulvar",
    "bulvarı",
];

/// Whole words that mark an address: a bare 5-digit number in one is a postcode.
pub(crate) const ADDRESS_CONTEXT: &[&str] = &[
    "adres", "adresi", "adresim", "adresimiz", "adresiniz", "mahalle", "mahallesi", "mah", "mh",
    "cadde", "caddesi", "cad", "cd", "sokak", "sokağı", "sok", "sk", "bulvar", "bulvarı", "bulv",
    "blv", "no", "nu", "numara", "numarası", "kapı", "daire", "dairesi", "kat", "apartman",
    "apartmanı",
];

pub(crate) const SCORE_CONTEXT: &[&str] = &[
    "yendi", "mağlup", "skor", "skorla", "galip", "berabere", "maç", "maçı", "maçta", "set",
    "seti", "galibiyet", "yenilgi", "kazandı",
];

pub(crate) const TIME_CONTEXT: &[&str] = &[
    "saat", "sabah", "akşam", "öğle", "öğlen", "öğleden", "gece", "itibaren", "kadar",
    "sularında", "civarında", "arası", "randevu",
];

/// One-time codes and PINs are read digit by digit even when short ("kodunuz 4821").
pub(crate) const CODE_CONTEXT: &[&str] = &["kod", "şifre", "pin", "pın", "otp", "doğrulama", "kodunuz"];

/// Acronyms that are spelled out when read.
pub(crate) const EVAL_ACRONYMS: &[&str] = &[
    "ABD", "AB", "BM", "TBMM", "CHP", "AKP", "MHP", "HDP", "DEM", "SGK", "KDV", "ÖTV", "TL",
    "TRT", "PTT", "THY", "TCDD", "TC", "AVM", "ATM", "SMS", "PDF", "USB", "GPS", "DNA", "MR",
    "EKG", "AİHM", "AYM", "YSK", "ÖSYM", "YKS", "LGS", "KPSS", "TSK", "TÜİK", "BDDK", "SPK",
    "TCMB", "İBB", "İETT", "ABB", "PKK", "IMF", "NBA", "CEO", "TV", "KKTC", "AİHS", "HSK",
    "MSB", "EGM", "BTK", "EPDK", "RTÜK", "KOBİ", "SSK", "TMSF", "KVKK", "EFT", "TBB", "TFF",
    "UEFA", "FIFA", "NATO", "AFAD", "MEB", "YÖK", "MİT", "NTV", "CNN", "BBC", "UNICEF", "FBI",
    "CIA", "LGBT", "HTML", "CSS",
];

pub(crate) fn currency_word(sym: &str) -> Option<&'static str> {
    CURRENCY_WORDS.iter().find(|(k, _)| *k == sym).map(|(_, v)| *v)
}

pub(crate) fn subunit(word: &str) -> Option<&'static str> {
    CURRENCY_SUBUNIT.iter().find(|(k, _)| *k == word).map(|(_, v)| *v)
}

pub(crate) fn unit_word(unit: &str) -> Option<&'static str> {
    UNITS.iter().find(|(k, _)| *k == unit).map(|(_, v)| *v)
}

pub(crate) fn speed_unit(unit: &str) -> Option<(&'static str, &'static str)> {
    SPEED_UNITS.iter().find(|(k, _, _)| *k == unit).map(|(_, per, word)| (*per, *word))
}

pub(crate) fn acronym_word(tok: &str) -> Option<&'static str> {
    ACRONYMS.iter().find(|(k, _)| *k == tok).map(|(_, v)| *v)
}
