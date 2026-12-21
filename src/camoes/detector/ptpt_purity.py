"""Porteiro ortográfico e lexical estrito para Português Europeu (pt-PT, AO90).

Projetado a partir do diagnóstico empírico da auditoria cega do `CAMÕES-35B-v0.1`
para eliminar na origem (durante a geração *on-policy* SFT e a mineração DPO)
as quatro causas reais de impureza linguística invisíveis aos detetores de pt-BR:

1. **Scripts estranhos / CJK residuais** (Hanzi/Kanji, Hiragana, Katakana, Hangul,
   Cirílico, Árabe, Hebraico, Devanagari, Tailandês).
2. **Pré-AO90 residual** (`analyze_pre_ao90`).
3. **Espanholismos / portunhol** e **code-switching inglês intruso** em prosa pt-PT.
4. **Palavras inventadas / estropiadas** fora do dicionário oficial pt-PT AO90
   (LibreOffice/Natura `pt_PT` via `spylls`, complementado por lista branca técnica,
   culinária e institucional de Portugal + morfologia produtiva regular) e **erros
   grosseiros de concordância de género**.
"""

from __future__ import annotations

import re
import threading
import urllib.request
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from camoes.detector.analyzer import analyze_text, strip_non_prose
from camoes.detector.ao90 import analyze_pre_ao90

PURITY_GATE_VERSION = "0.2.0"

_DEFAULT_DICT_DIR = Path(__file__).resolve().parents[3] / "data" / "cache" / "hunspell_pt_pt"
_LIBREOFFICE_PTPT_BASE = "https://raw.githubusercontent.com/LibreOffice/dictionaries/master/pt_PT"

# 1. Scripts estranhos (CJK, Hiragana, Katakana, Hangul, Cirílico, Árabe, Hebraico, Devanagari, Thai)
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F"
    r"\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u3400-\u4DBF\u4E00-\u9FFF"
    r"\uAC00-\uD7AF\uF900-\uFAFF]"
)

# 2. Espanholismos / portunhol inequívocos + palavras estropiadas da auditoria cega
# (verificados contra o dicionário pt_PT AO90 para garantir 0 falsos positivos em pt-PT moderno)
SPANISH_PORTUNHOL_WORDS: frozenset[str] = frozenset(
    {
        # Auditoria cega v0.1 + portunhol frequente em LLMs
        "árbores", "algarrobo", "adelfa", "vidrio", "alfombra", "alfombras",
        "microcemento", "arruga", "arrugas", "antiarrugas", "anti-arrugas",
        "estrella", "estrellas", "colagén", "berinjena", "berinjenas", "berenjena",
        "berenjenas", "glorieta", "glorietas", "hoja", "hojas", "torrades", "cozar",
        "rodaja", "rodajas", "levadura", "levaduras", "anacardo", "anacardos",
        "helado", "helados", "ofrenda", "ofrendas", "parfumeria", "parfumerias",
        "perfumería", "perfumerías", "sérun", "esmokado", "patana", "sacatortil",
        "tempena", "betonciclo", "vasilho", "mangarrombos", "apontalápises",
        "condoino", "condoinos", "inquino", "inquinos", "autocarrros", "loleta",
        "epareme", "vinegre", "leixia", "culicao", "noda", "nóda", "saquê",
        # Espanholismos lexicais inequívocos (inexistentes em pt-PT moderno)
        "jabón", "cuchara", "cucharas", "tenedor", "tenedores", "cuchillo", "cuchillos",
        "sartén", "sartenes", "mantequilla", "harina", "azúcar", "leche", "huevos",
        "cebolla", "cebollas", "patata", "patatas", "queso", "quesos", "pollo", "cerdo",
        "desayuno", "almuerzo", "nevera", "neveras", "cocina", "cocinas", "baño",
        "habitación", "habitaciones", "salón", "suelo", "suelos", "techo", "techos",
        "pared", "ventana", "ventanas", "puerta", "puertas", "escalera",
        "autobús", "estación", "estaciones", "aeropuerto", "calle", "calles", "plaza",
        "tienda", "tiendas", "escuela", "escuelas", "dinero", "tarjetas",
        "teléfono", "teléfonos", "pantalla", "pantallas", "ratón", "impresora",
        "canción", "canciones",
        "pantalón", "pantalones", "zapatos", "zapato", "calcetines", "bufanda",
        "guantes", "guante", "llave", "llaves", "reloj", "relojes", "gafas", "paraguas",
        "almohada", "almohadas", "sábana", "sábanas", "toalla", "toallas", "espejo",
        "espejos", "cepillo", "cepillos", "peine", "champú", "maquillaje", "limpieza",
        "basura", "reciclaje", "bricolaje", "herramienta", "herramientas", "tornillo",
        "tornillos", "martillo", "destornillador", "taladro", "baldosa", "baldosas",
        "ladrillo", "ladrillos", "hormigón", "cemento", "yeso", "madera", "hierro",
        "acero", "cartón", "cuero", "algodón", "mezcla", "mezclar", "calentar",
        "hervir", "hornear", "rallar", "añadir", "limpiar", "planchar",
        "ahorrar", "precio", "precios", "descuento", "descuentos", "siempre",
        "también", "tampoco", "además", "aunque", "mientras", "después", "ahora",
        "luego", "entonces", "aquí", "allí", "lejos", "fuera", "abajo",
        "debajo", "delante", "izquierda", "derecha", "hacia",
        "según", "rotonda", "rotondas", "carretera", "carreteras",
        "autopista", "autopistas", "acera", "aceras", "aparcamiento", "estacionamiento",
        "billete", "billetes", "equipaje", "pasaporte", "aduana", "vuelo", "vuelos",
        "retraso", "retrasos", "cancelación", "queja", "quejas", "reclamación",
        "ayuntamiento", "alcalde", "gobierno", "impuesto", "impuestos", "jubilación",
        "pensión", "sueldo", "nómina", "huelga", "vivienda", "alquiler",
        "vecino", "vecinos", "mantenimiento", "avería", "averías", "fontanero",
        "carpintero", "albañil", "jardinero", "césped", "árbol", "árboles", "raíz",
        "semilla", "semillas", "riego", "tierra", "maceta", "macetas", "invernadero",
        "hierba", "hierbas", "hongos", "humedad", "moho", "suciedad",
        "desagüe", "tubería", "tuberías", "fregadero", "bañera",
        "lavavajillas", "horno", "tostadora", "cafetera", "batidora", "escoba",
        "fregona", "lejía", "enjuagar", "estropajo", "paño",
        "servilleta", "servilletas", "mantel", "cuenco", "cacerola", "cazuela",
        "rallador", "abrelatas", "sacacorchos", "tijeras",
        "perejil", "albahaca", "romero", "tomillo", "pimienta", "pimentón", "azafrán",
        "jengibre", "puerro", "zanahoria", "zanahorias", "calabacín",
        "calabaza", "pimiento", "pimientos", "lechuga", "espinaca", "espinacas",
        "guisantes", "judías", "garbanzos", "lentejas", "alubias", "fideos",
        "macarrones", "espaguetis", "postre", "postres", "bizcocho", "galleta",
        "galletas", "mermelada", "miel", "merienda", "bocadillo", "jamón", "chorizo",
        "salchichón", "morcilla", "aceituna", "aceitunas", "almendra", "almendras",
        "nuez", "nueces", "avellana", "avellanas", "cacahuete", "cacahuetes", "piñón",
        "piñones", "melocotón", "albaricoque", "cereza", "cerezas", "frambuesa",
        "frambuesas", "arándano", "arándanos", "manzana", "manzanas", "naranja",
        "naranjas", "limón", "piña", "sandía", "melón", "higo", "higos",
        "membrillo", "níspero", "aguacate",
    }
)

_SPANISH_PHRASES_RE = re.compile(
    r"\b(?:pontos?\s+limp[ao]s?|puntos?\s+limpios?|poupa\s+t[eé]rmica|"
    r"sin\s+embargo|a\s+la\s+plancha|al\s+horno|paso\s+de\s+cebra|"
    r"seguridad\s+social|azeite\s+de\s+oliva|frango\s+[àa]\s+passarinho)\b",
    re.IGNORECASE | re.UNICODE,
)

# 3. Code-switching inglês intruso (apenas palavras SEM homógrafo válido em pt-PT)
ENGLISH_INTRUSION_WORDS: frozenset[str] = frozenset(
    {
        # Palavras funcionais / advérbios / conectores ingleses (nunca pertencem a prosa pt-PT)
        "the", "and", "with", "from", "that", "this", "these", "those", "they", "them",
        "their", "there", "where", "which", "while", "although", "however", "therefore",
        "because", "without", "within", "through", "between", "during", "before",
        "after", "should", "would", "could", "might", "must", "about", "around",
        "always", "never", "often", "usually", "sometimes", "slowly", "quickly",
        "easily", "actually", "really", "genuinely", "especially", "particularly",
        "specifically", "generally", "commonly", "typically", "commomently", "certain",
        "certainly", "clearly", "simply", "directly", "properly", "effectively",
        "avoid", "ensure", "provide", "include", "including", "using", "based",
        "establishing", "creating", "making", "taking", "getting", "keeping",
        "checking", "working", "running", "following", "requires", "required",
        "needed", "necessary", "important", "different", "specific", "available",
        "possible", "useful", "helpful", "better", "worse", "worst", "other",
        "another", "both", "each", "every", "many", "much", "several", "various",
        "most", "enough", "also", "still", "already", "just", "only", "even",
        "again", "instead", "otherwise", "have", "been", "will", "were", "your",
        "into", "onto", "upon", "over", "under", "above", "below", "until", "unless",
        "since", "whether", "either", "neither",
        # Substantivos/verbos/adjetivos ingleses comuns da auditoria cega e fugas de LLMs
        "repair", "repairs", "actuator", "actuators", "mechanismo", "mechanism",
        "mechanisms", "focuses", "focused", "glows", "straighte", "circumstance",
        "circumstances", "kitchen", "bathroom", "bedroom", "garden", "street",
        "water", "weather", "window", "windows", "floor", "ceiling", "wall", "walls",
        "door", "doors", "table", "chair", "chairs", "cleaning", "washing", "cooking",
        "heating", "cooling", "replace", "apply", "prevent", "reduce",
        "increase", "maintain", "choose", "prefer", "consider", "remember",
        "warning", "example", "examples", "result", "results", "problem", "problems",
        "solution", "solutions", "issue", "issues", "method", "methods", "option",
        "options", "reason", "reasons", "effect", "effects", "benefit", "benefits",
        "risk", "risks", "cost", "costs", "price", "prices", "situation", "situations",
        "condition", "conditions", "surface", "surfaces", "temperature", "pressure",
        "energy", "speed", "weight", "height", "width", "length", "shape", "colour",
        "strong", "weak", "heavy", "fresh", "warm", "cold", "small", "large", "high",
        "fast", "slow", "good", "right", "wrong", "true", "false", "unsafe",
        "easy", "difficult", "lunch", "breakfast", "dinner", "cherrys",
    }
)

# 4. Erros grosseiros de concordância artigo + substantivo (capturados na auditoria cega)
_GENDER_ERROR_RE = re.compile(
    r"\b(?:"
    r"(?:o|um|no|ao|do|pelo)\s+(?:bagagem|sandes|trovoada|garagem|viagem|imagem|"
    r"mensagem|passagem|paisagem|aprendizagem|vantagem|paragem|lavagem|secagem|"
    r"montagem|desmontagem|embalagem|percentagem|reciclagem|manutenção|refeição|"
    r"solução|opção|estação|inspeção|ligação|reparação|construção|produção|"
    r"redução|condução|alimentação|habitação|iluminação|ventilação|instalação|"
    r"utilização|informação|comunicação|educação|proteção|prevenção|limpeza|"
    r"segurança|mudança)"
    r"|(?:a|uma|na|à|da|pela)\s+(?:fiambre|cartão|pão|sabão|limão|melão|feijão|"
    r"coração|algodão|fogão|colchão|portão|botão|chão|verão|inverno|outono|"
    r"almoço|jantar|pequeno-almoço|telemóvel|automóvel|frigorífico|computador|"
    r"televisor|exaustor|esquentador|aspirador|aquecedor|condicionador|secador|"
    r"teto|vidro|espelho|tapete|sofá|armário|guarda-roupa|lavatório|chuveiro|"
    r"balde|sabonete|detergente|vinagre|azeite|óleo|açúcar|arroz|milho|trigo|"
    r"queijo|presunto|bacalhau|polvo|atum|salmão|frango|borrego|cabrito|coelho|"
    r"leite|iogurte|sumo|vinho|chá|café)"
    r"|as\s+piscas"
    r"|dos\s+todos"
    r")\b",
    re.IGNORECASE | re.UNICODE,
)

# 5. Lista branca técnica, culinária, institucional e quotidiana de Portugal
#    (palavras válidas em pt-PT contemporâneo ausentes do pt_PT.dic base do LibreOffice)
PTPT_WHITELIST: frozenset[str] = frozenset(
    {
        # Quotidiano, habitação, bricolage, automóvel e vestuário em Portugal
        "curgete", "curgetes", "courgette", "courgettes", "pladur", "capoto",
        "toalhita", "toalhitas", "escapadinha", "escapadinhas", "autocaravana",
        "autocaravanas", "infusor", "infusores", "removedor", "removedores",
        "selante", "selantes", "esfoliante", "esfoliantes", "desengordurante",
        "desengordurantes", "descalcificante", "descalcificantes", "impermeabilizante",
        "impermeabilizantes", "antiderrapante", "antiderrapantes", "antimofo",
        "antifúngico", "antifúngicos", "anticorrosivo", "anticorrosivos",
        "antioxidante", "antioxidantes", "anti-inflamatório", "anti-inflamatórios",
        "micelar", "sérum", "séruns", "champô", "champôs", "amaciador", "amaciadores",
        "cadeirões", "cadeirão", "estores", "estore", "caixilharia", "caixilharias",
        "termoacumulador", "termoacumuladores", "esquentador", "esquentadores",
        "exaustor", "exaustores", "exaustão", "poliuretano", "vinílico", "vinílicos",
        "vinílica", "vinílicas", "epóxi", "silicone", "silicones", "terracota",
        "laminado", "laminados", "flutuante", "flutuantes", "rodapé", "rodapés",
        "biorresíduos", "biorresíduo", "ecoponto", "ecopontos", "ecocentro",
        "ecocentros", "indiferenciados", "indiferenciado", "compostor", "compostores",
        "compostagem", "reutilizável", "reutilizáveis", "biodegradável", "biodegradáveis",
        "airbag", "airbags", "capô", "capôs", "para-brisas", "para-choques",
        "para-lamas", "chassis", "betonilha", "betonilhas", "cuvete", "cuvetes",
        "bowling", "isofix", "i-size", "carsharing", "bikesharing", "trotinete",
        "trotinetes", "trotineta", "trotinetas", "ciclovia", "ciclovias",
        "afia-lápis", "x-ato", "matraquilhos", "tupperware", "tupperwares",
        "micro-ondas", "fritadeira", "fritadeiras", "airfryer", "varinha",
        "passe-vite", "mandolina", "ralador", "descascador", "escorredor",
        "descaroçador", "espremedor", "batedeira", "picadora", "torradeira",
        "tostadeira", "sanduicheira", "chaleira", "cafeteira", "moinho",
        # Gastronomia e nutrição corrente em Portugal
        "bechamel", "ricota", "mozzarella", "muçarela", "parmesão", "mascarpone",
        "cheddar", "gorgonzola", "brie", "camembert", "feta", "halloumi", "burrata",
        "tofu", "seitan", "tempeh", "edamame", "quinoa", "chia", "linhaça",
        "psyllium", "tahini", "húmus", "homus", "guacamole", "pesto", "risotto",
        "risoto", "gnocchi", "lasanha", "tagliatelle", "fetuccine", "fusilli",
        "penne", "esparguete", "macarrão", "cuscuz", "bulgur", "aveia", "granola",
        "muesli", "kefir", "kombucha", "matcha", "chai", "miso", "shiitake",
        "nori", "wakame", "wasabi", "teriyaki", "curry", "caril", "açafrão",
        "curcuma", "cúrcuma", "cardamomo", "cominhos", "orégãos", "manjericão",
        "coentros", "cebolinho", "sálvia", "alecrim", "tomilho", "estrago",
        "estragão", "paprika", "paprica", "piripíri", "piripiri", "tabasco",
        "crocante", "crocantes", "gratinar", "gratinado", "gratinados", "gratinada",
        "gratinadas", "saltear", "salteado", "salteados", "salteada", "salteadas",
        "estufar", "estufado", "estufados", "refogado", "refogar", "marinar",
        "marinado", "marinada", "caramelizar", "caramelizado", "caramelizada",
        "emulsionar", "emulsão", "triturar", "triturado", "peneirar", "peneirado",
        "grumos", "grumo", "pectina", "xantana", "gelatina", "ágar", "agar",
        "patê", "patês", "chantilly", "ganache", "praliné", "nougat", "merengue",
        "bruschetta", "bruschettas", "focaccia", "ciabatta", "croissant", "croissants",
        "brioche", "panqueca", "panquecas", "waffle", "waffles", "brownie", "brownies",
        "muffin", "muffins", "cheesecake", "tiramisu", "crumble", "mousse", "sorvete",
        "granizado", "smoothie", "smoothies", "milkshake", "cappuccino", "espresso",
        "latte", "tisana", "tisanas", "descafeinado", "abatanado", "cimbalino",
        "mazagran", "bifana", "bifanas", "francesinha", "francesinhas", "alheira",
        "alheiras", "farinheira", "farinheiras", "morcela", "morcelas", "chouriça",
        "chouriço", "chouriços", "linguiça", "paio", "salpicão", "presunto",
        "fiambre", "tremoços", "tremoço", "amêijoas", "berbigão", "percebes",
        "lapas", "cracas", "choco", "chocos", "lulas", "polvo", "robalo", "dourada",
        "sargo", "pargo", "carapau", "carapaus", "sardinha", "sardinhas", "faneca",
        "pescada", "tamboril", "pata-roxa", "raia", "pataniscas", "rissóis", "rissol",
        "croquetes", "bolinhos", "pastéis", "azevias", "filhós", "rabanadas",
        "aletria", "toucinho", "queijadas", "travesseiros", "bolo-rei", "bolo-rainha",
        "pão-de-ló", "açorda", "migas", "cataplana", "caldeirada", "chanfana",
        "rojões", "feijoada", "dobrada", "tripas", "sarrabulho", "cabidela",
        "dióspiro", "dióspiros", "tangerina", "tangerinas", "clementina", "clementinas",
        "mirtilo", "mirtilos", "groselha", "physalis", "maracujá", "papaia", "líchia",
        "romã", "nêspera", "nêsperas", "marmelo", "marmelos", "amêndoa", "amêndoas",
        "avelã", "avelãs", "caju", "cajus", "pistácio", "pistácios", "pinhão", "pinhões",
        "tâmara", "tâmaras", "passas", "uvas-passas", "snack", "snacks", "brunch",
        # Instituições, serviços e tecnologia em Portugal (empréstimos técnicos aceites)
        "multibanco", "mbway", "e-fatura", "teletrabalho", "videoconferência",
        "webinar", "webinars", "podcast", "podcasts", "streaming", "online",
        "offline", "email", "emails", "website", "websites", "site", "sites",
        "blog", "blogs", "app", "apps", "link", "links", "login", "logout",
        "password", "passwords", "wifi", "wi-fi", "bluetooth", "smartphone",
        "smartphones", "smartwatch", "tablet", "tablets", "laptop", "laptops",
        "desktop", "router", "routers", "modem", "software", "hardware", "firmware",
        "backup", "backups", "cloud", "cookie", "cookies", "phishing", "malware",
        "ransomware", "spam", "firewall", "proxy", "vpn", "pixel", "pixels",
        "byte", "bytes", "megabyte", "gigabyte", "terabyte", "chip", "chips",
        "laser", "radar", "scanner", "scanners", "drone", "drones", "robot", "robots",
        "robô", "robôs", "algoritmo", "algoritmos", "interface", "interfaces",
        "servidor", "servidores", "navegador", "navegadores", "descarregar",
        "carregador", "carregadores", "auriculares", "auscultadores", "colunas",
        "ecrã", "ecrãs", "teclado", "rato", "impressora", "fotocopiadora",
        "cardio", "fitness", "yoga", "ioga", "pilates", "crossfit", "alongamento",
        "alongamentos", "aquecimento", "aeróbico", "anaeróbico", "musculação",
        "spa", "sauna", "jacuzzi", "wellness", "mindfulness", "burnout", "stress",
        "stresse", "estrés", "check-in", "check-out", "briefing", "feedback",
        "workshop", "workshops", "coworking", "freelancer", "freelancers", "startup",
        "startups", "marketing", "design", "designer", "designers", "branding",
        "stock", "stocks", "budget", "low-cost", "take-away", "catering", "camping",
        "glamping", "hostel", "hostels", "resort", "resorts", "voucher", "vouchers",
        "bilheteira", "bilheteiras", "diuturnidades", "subvenção", "subsídio",
        "alvará", "coima", "coimas", "caução", "condómino", "condóminos",
        "condomínio", "senhorio", "inquilino", "arrendamento", "arrendatário",
        "fiador", "escritura", "hipoteca", "spread", "euribor", "tan", "taeg",
        "aprox", "máx", "mín", "tel", "n.º", "art.º", "sr.ª",
        # Química / física / saúde correntes
        "árgon", "argon", "hélio", "néon", "crípter", "grafito", "grafite",
        "quartzo", "calcário", "granito", "xisto", "basalto", "mármore",
        "bicarbonato", "peróxido", "hipoclorito", "etanol", "metanol", "glicerina",
        "colagénio", "elastina", "queratina", "melatonina", "serotonina", "dopamina",
        "adrenalina", "cortisol", "insulina", "glúten", "lactose", "frutose",
        "sacarose", "glicose", "maltose", "celulose", "amido", "fibra", "fibras",
        "probiótico", "probióticos", "prebiótico", "prebióticos", "ómega", "vitamina",
        "vitaminas", "mineral", "minerais", "eletrólito", "eletrólitos", "hidratação",
        "desidratação", "alergénio", "alergénios", "anafilaxia", "ibuprofeno",
        "paracetamol", "antihistamínico", "anti-histamínico", "antibiótico",
        "analgésico", "antipirético", "antisséptico", "desinfetante", "desinfetantes",
        "spray", "sprays", "gel", "géis", "loção", "loções", "pomada", "pomadas",
        "bálsamo", "bálsamos", "tónico", "tónicos", "hidrolato",
        # Unidades e termos gerais
        "kWh", "kwh", "kcal", "mg", "ml", "cl", "dl", "cm", "mm", "km", "kg",
        "m²", "m³", "rpm", "fps", "dpi", "ghz", "mhz", "mbps", "gbps",
        "watt", "watts", "volt", "volts", "ampere", "amperes", "lúmen", "lúmens",
        "decibel", "decibéis", "kelvin", "celsius", "fahrenheit", "ph", "spf", "fps",
        "vintage", "minimalista", "ergonómico", "ergonómicos", "ergonómica",
        "sustentável", "sustentáveis", "personalizável", "personalizáveis",
        "mastigável", "mastigáveis", "lavável", "laváveis", "dobrável", "dobráveis",
        "empilhável", "empilháveis", "ajustável", "ajustáveis", "regulável", "reguláveis",
        "removível", "removíveis", "desmontável", "desmontáveis", "impermeável",
        "impermeáveis", "respirável", "respiráveis", "reciclável", "recicláveis",
        "compostável", "compostáveis", "durável", "duráveis", "portátil", "portáteis",
        "versátil", "versáteis", "tátil", "táteis", "fácil", "fáceis", "útil", "úteis",
        "body", "bodies", "leggings", "t-shirt", "t-shirts", "sweatshirt", "sweatshirts",
        "jeans", "blazer", "cardigan", "parka", "anorak", "smoking",
        "side-by-side", "no-frost", "inverter", "led", "oled", "qled", "amoled",
        "cremosidade", "crocância", "stressante", "stressantes", "imersivo", "imersiva",
        "imersivos", "imersivas", "bio", "capot", "elastano", "neoprene", "cartonado",
        "cartonados", "ricotta", "gruyère", "verbena", "páprica",
        # Marcas, plataformas e entidades frequentes no quotidiano em Portugal
        "amazon", "samsung", "bosch", "google", "apple", "microsoft", "whatsapp",
        "instagram", "youtube", "spotify", "netflix", "uber", "bolt", "airbnb",
        "booking", "ikea", "leroy", "decathlon", "continente", "auchan", "lidl",
        "aldi", "mercadona", "fnac", "worten", "kuantokusta", "millennium",
        "santander", "novobanco", "activobank", "revolut", "paypal", "meo",
        "vodafone", "digi", "edp", "galp", "endesa", "iberdrola", "repsol",
        "ryanair", "easyjet", "flixbus", "carris", "fertagus", "transtejo",
        "via-verde", "sns24", "e-fatura",
        # Abreviaturas, SO/dispositivos e termos correntes encontrados na calibração SFT
        "min", "seg", "art", "gov", "internet", "intranet", "extranet",
        "ctrl", "alt", "shift", "esc", "enter", "iphone", "ipad", "macbook",
        "ios", "android", "macos", "windows", "linux", "push", "ebook", "ebooks",
        "esim", "puk", "docx", "xlsx", "pptx", "jpg", "jpeg", "png", "mp3", "mp4",
        "kva", "sifão", "sifões", "imperdível", "imperdíveis", "lavanda",
        "liquidificador", "liquidificadores", "enxaguamento", "enxaguamentos",
        "manete", "manetes", "sombreamento", "rastreamento", "saciante", "saciantes",
        "perlite", "vermiculite", "guard-rail", "guard-rails",
        "antifúngica", "antifúngicas", "luminária", "luminárias", "isopropílico",
        "powerbank", "powerbanks", "tanino", "taninos", "biogás", "loendro",
        "loendros", "hialurónico", "retinol", "bakuchiol", "péptido", "péptidos",
        "pleurotus", "recapitulativo", "recapitulativa", "anticapotamento",
    }
)

_PRODUCTIVE_PREFIXES: tuple[str, ...] = (
    "anti", "auto", "bio", "co", "contra", "des", "eco", "euro", "ex", "extra",
    "geo", "hidro", "hiper", "homo", "infra", "inter", "intra", "macro", "mega",
    "meta", "micro", "mini", "mono", "multi", "neo", "neuro", "omni", "orto",
    "para", "poli", "pos", "pós", "pre", "pré", "pro", "pró", "proto", "pseudo",
    "psico", "radio", "re", "retro", "semi", "sobre", "socio", "sócio", "sub",
    "super", "supra", "tele", "termo", "trans", "tri", "ultra", "uni", "vice",
)

_TOKEN_RE = re.compile(r"(?<![\w])([a-zA-ZÀ-ÿ]+(?:-[a-zA-ZÀ-ÿ]+)*)(?![\w])", re.UNICODE)
_URL_EMAIL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+|`[^`]+`", re.IGNORECASE)
_LATEX_RE = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\[a-zA-Z]+(?:\{[^}]*\})*")

_DICT_LOCK = threading.Lock()
_CACHED_DICTIONARY: Any | None = None
_DICT_LOAD_ATTEMPTED = False


def ensure_ptpt_hunspell_dict(dict_dir: Path | None = None, *, auto_download: bool = True) -> Path | None:
    """Garante a presença dos ficheiros `pt_PT.dic` e `pt_PT.aff` (LibreOffice/Natura AO90)."""
    target_dir = dict_dir or _DEFAULT_DICT_DIR
    dic_path = target_dir / "pt_PT.dic"
    aff_path = target_dir / "pt_PT.aff"
    if dic_path.exists() and aff_path.exists() and dic_path.stat().st_size > 100_000:
        return target_dir / "pt_PT"
    if not auto_download:
        return None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("pt_PT.dic", "pt_PT.aff"):
            url = f"{_LIBREOFFICE_PTPT_BASE}/{fname}"
            urllib.request.urlretrieve(url, target_dir / fname)
        if dic_path.exists() and aff_path.exists() and dic_path.stat().st_size > 100_000:
            return target_dir / "pt_PT"
    except Exception:
        return None
    return None


def get_ptpt_dictionary(*, dict_dir: Path | None = None, auto_download: bool = True) -> Any | None:
    """Carrega (uma única vez, *thread-safe*) o dicionário Hunspell `pt_PT` AO90 via `spylls`."""
    global _CACHED_DICTIONARY, _DICT_LOAD_ATTEMPTED
    if _CACHED_DICTIONARY is not None:
        return _CACHED_DICTIONARY
    with _DICT_LOCK:
        if _CACHED_DICTIONARY is not None:
            return _CACHED_DICTIONARY
        if _DICT_LOAD_ATTEMPTED and dict_dir is None:
            return None
        _DICT_LOAD_ATTEMPTED = True
        try:
            from spylls.hunspell import Dictionary
        except ImportError:
            return None
        prefix = ensure_ptpt_hunspell_dict(dict_dir=dict_dir, auto_download=auto_download)
        if prefix is None:
            return None
        _CACHED_DICTIONARY = Dictionary.from_files(str(prefix))
        return _CACHED_DICTIONARY


@lru_cache(maxsize=65536)
def _lookup_in_ptpt_dict(word: str) -> bool:
    """Consulta *thread-safe* e com cache LRU no dicionário Hunspell pt_PT + morfologia produtiva."""
    wl = word.lower()
    if wl in PTPT_WHITELIST:
        return True
    d = get_ptpt_dictionary(auto_download=True)
    if d is None:
        return True  # Degradação graciosa se spylls/dicionário indisponível
    if d.lookup(word) or d.lookup(wl):
        return True
    # Plurais regulares simples
    if wl.endswith("s") and len(wl) > 4:
        if d.lookup(wl[:-1]) or wl[:-1] in PTPT_WHITELIST:
            return True
        if wl.endswith("es") and len(wl) > 5 and (d.lookup(wl[:-2]) or wl[:-2] in PTPT_WHITELIST):
            return True
        if wl.endswith("ões") and len(wl) > 5 and d.lookup(wl[:-3] + "ão"):
            return True
        if wl.endswith("ais") and len(wl) > 5 and d.lookup(wl[:-3] + "al"):
            return True
        if wl.endswith("eis") and len(wl) > 5 and d.lookup(wl[:-3] + "el"):
            return True
        if wl.endswith("éis") and len(wl) > 5 and d.lookup(wl[:-3] + "el"):
            return True
    # Diminutivos produtivos regulares (-inho/-inha/-ito/-ita)
    for suf in ("inhos", "inhas", "inho", "inha", "itos", "itas", "ito", "ita"):
        if wl.endswith(suf) and len(wl) > len(suf) + 3:
            stem = wl[: -len(suf)]
            if d.lookup(stem + "o") or d.lookup(stem + "a") or d.lookup(stem + "e") or d.lookup(stem):
                return True
    # Prefixos produtivos regulares (ex.: auto+caravana, des+calcificar, pré+lavagem)
    for pref in _PRODUCTIVE_PREFIXES:
        if wl.startswith(pref) and len(wl) >= len(pref) + 4:
            rest = wl[len(pref) :]
            if rest.startswith("r") and len(rest) > 4 and rest[1] == "r":
                if d.lookup(rest[1:]) or rest[1:] in PTPT_WHITELIST:
                    return True
            if rest.startswith("s") and len(rest) > 4 and rest[1] == "s":
                if d.lookup(rest[1:]) or rest[1:] in PTPT_WHITELIST:
                    return True
            if d.lookup(rest) or rest in PTPT_WHITELIST:
                return True
    return False


@dataclass
class PurityReport:
    is_pure: bool
    reasons: list[str] = field(default_factory=list)
    cjk_hits: int = 0
    pt_br_hits: int = 0
    pre_ao90_hits: int = 0
    spanish_hits: list[str] = field(default_factory=list)
    english_hits: list[str] = field(default_factory=list)
    gender_hits: list[str] = field(default_factory=list)
    oov_words: list[str] = field(default_factory=list)
    dictionary_active: bool = False
    gate_version: str = PURITY_GATE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_quoted_titles(prose: str) -> str:
    """Remove citações curtas entre aspas («...» / \"...\") para não penalizar títulos estrangeiros citados."""
    prose = re.sub(r"«[^»]{1,60}»", " ", prose)
    prose = re.sub(r"\"[^\"\n]{1,60}\"", " ", prose)
    return prose


def check_ptpt_purity(
    text: str,
    *,
    prompt_text: str = "",
    rule_scope: str = "all",
    check_oov: bool = True,
    max_oov: int = 0,
    allow_foreign_scripts: bool = False,
) -> PurityReport:
    """Avalia a pureza ortográfica e lexical pt-PT (AO90) de uma resposta em prosa.

    Parâmetros:
        text: Resposta do assistente (blocos `<think>` e código são ignorados automaticamente).
        prompt_text: Texto do prompt/contexto do utilizador; palavras já presentes no prompt
            são automaticamente toleradas como eco legítimo (ex.: nomes próprios/marcas).
        rule_scope: Escopo do detetor pt-BR (`"all"` por omissão para máxima pureza na geração).
        check_oov: Se `True`, ativa verificação ortográfica via Hunspell `pt_PT` AO90.
        max_oov: Número máximo de palavras OOV toleradas (por omissão `0` = estrito).
        allow_foreign_scripts: Só `True` em tarefas explícitas de tradução/ensino de línguas.
    """
    prose = strip_non_prose(text, strip_thinking=True)
    prose_clean = _LATEX_RE.sub(" ", _URL_EMAIL_RE.sub(" ", prose))

    # Palavras presentes no prompt do utilizador são permitidas (evita rejeitar ecos legítimos)
    prompt_words = {
        m.group(1).lower()
        for m in _TOKEN_RE.finditer(prompt_text or "")
    }
    # Permitir também componentes individuais de termos hifenizados do prompt
    for pw in list(prompt_words):
        if "-" in pw:
            prompt_words.update(pw.split("-"))

    # 1. CJK e scripts estranhos
    cjk_hits = 0 if allow_foreign_scripts else len(_FOREIGN_SCRIPT_RE.findall(prose_clean))

    # 2. pt-BR (core + held_out)
    pt_br_res = analyze_text(text, rule_scope=rule_scope)
    pt_br_hits = pt_br_res.hit_count
    flagged_lower: set[str] = set()
    for m in pt_br_res.matches:
        flagged_lower.update(tok.lower() for tok in _TOKEN_RE.findall(m.matched_text))

    # 3. pré-AO90
    ao90_res = analyze_pre_ao90(text)
    pre_ao90_hits = ao90_res.hit_count
    for m in ao90_res.matches:
        flagged_lower.update(tok.lower() for tok in _TOKEN_RE.findall(m.matched_text))

    # 4. Expressões espanholas/portunhol multi-palavra + erros grosseiros de género
    prose_no_quotes = _strip_quoted_titles(prose_clean)
    spanish_hits: list[str] = [m.group(0) for m in _SPANISH_PHRASES_RE.finditer(prose_no_quotes)]
    gender_hits: list[str] = []
    _PREP_A_PREFIX_RE = re.compile(
        r"\b(?:sabor|sabe|saber|sabem|cheiro|cheira|cheirar|cheiram|aroma|gosto|toque|notas|umami|"
        r"al[eé]rgic\w*|alergia|intolerant\w*|intoler[aâ]ncia|resistent\w*|exposiç[aã]o|sensibilidade|"
        r"saltead\w*|regad\w*|temperad\w*|rechead\w*|aromatizad\w*)\b[^.,;:\n]{0,20}\s+$",
        re.IGNORECASE | re.UNICODE,
    )
    for m in _GENDER_ERROR_RE.finditer(prose_no_quotes):
        hit = m.group(0)
        if hit.lower().startswith("a "):
            before = prose_no_quotes[max(0, m.start() - 36) : m.start()]
            if _PREP_A_PREFIX_RE.search(before):
                continue
        gender_hits.append(hit)

    # 5. Tokenização única para espanholismos, anglicismos intrusos e OOV pt-PT
    english_hits: list[str] = []
    oov_words: list[str] = []
    dict_obj = get_ptpt_dictionary(auto_download=True) if check_oov else None
    dict_active = dict_obj is not None

    for m in _TOKEN_RE.finditer(prose_no_quotes):
        w = m.group(1)
        wl = w.lower()
        if len(wl) <= 2:
            continue
        if wl in prompt_words:
            continue

        # Blacklist de espanholismos / palavras estropiadas (prioridade máxima)
        if wl in SPANISH_PORTUNHOL_WORDS:
            spanish_hits.append(w)
            continue

        # Blacklist de code-switching inglês intruso (prioridade máxima)
        # Ignora acrónimos em MAIÚSCULAS (ex.: AND como porta lógica) e nomes próprios no meio da frase
        if wl in ENGLISH_INTRUSION_WORDS:
            if w.isupper() and len(w) <= 5:
                continue
            start = m.start()
            before = prose_no_quotes[max(0, start - 4) : start]
            is_proper_mid = (
                w[0].isupper()
                and not w.isupper()
                and bool(re.search(r"[a-zA-ZÀ-ÿ0-9,;]\s+$", before))
                and wl not in {"those", "these", "their", "there", "which", "while", "certain", "slowly", "establishing"}
            )
            if not is_proper_mid:
                english_hits.append(w)
                continue

        # 6. Verificação ortográfica pt-PT (Hunspell AO90 + whitelist + morfologia)
        if not dict_active:
            continue
        if wl in flagged_lower:
            continue  # Já contabilizado em pt_br ou pre_ao90 (métricas ortogonais)
        if w.isupper() and len(w) <= 6:  # Siglas (NIF, SNS, IBAN, IPMA, CTT, IVA...)
            continue
        if _lookup_in_ptpt_dict(w):
            continue
        # Compostos hifenizados (ex.: pós-treino, guarda-redes, dá-me, enviar-te)
        if "-" in wl:
            parts = [p for p in wl.split("-") if p]
            if parts and all(len(p) <= 2 or p in prompt_words or _lookup_in_ptpt_dict(p) for p in parts):
                continue
        # Heurística de nome próprio/marca capitalizado no meio de frase (não início de frase/bullet)
        start = m.start()
        before = prose_no_quotes[max(0, start - 4) : start]
        is_mid_proper = w[0].isupper() and not w.isupper() and bool(re.search(r"[a-zA-ZÀ-ÿ0-9,;]\s+$", before))
        if is_mid_proper:
            continue

        oov_words.append(w)

    reasons: list[str] = []
    if cjk_hits > 0:
        reasons.append(f"foreign_script:{cjk_hits}")
    if pt_br_hits > 0:
        reasons.append(f"pt_br:{pt_br_hits}")
    if pre_ao90_hits > 0:
        reasons.append(f"pre_ao90:{pre_ao90_hits}")
    if spanish_hits:
        reasons.append(f"spanish:{len(spanish_hits)}")
    if english_hits:
        reasons.append(f"english:{len(english_hits)}")
    if gender_hits:
        reasons.append(f"gender:{len(gender_hits)}")
    if check_oov and len(oov_words) > max_oov:
        reasons.append(f"oov:{len(oov_words)}")

    return PurityReport(
        is_pure=not reasons,
        reasons=reasons,
        cjk_hits=cjk_hits,
        pt_br_hits=pt_br_hits,
        pre_ao90_hits=pre_ao90_hits,
        spanish_hits=spanish_hits,
        english_hits=english_hits,
        gender_hits=gender_hits,
        oov_words=oov_words,
        dictionary_active=dict_active,
    )
