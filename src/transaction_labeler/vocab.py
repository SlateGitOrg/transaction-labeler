"""Category vocabularies and distributions used by the transaction simulator.

Everything here is invented. Merchant names are real-sounding on purpose so the rules look like
rules an accountant would write, but no value comes from a real data set.
"""

from __future__ import annotations

# Documented category shares of the 20,000 simulated transactions (sum to 1).
SHARES: dict[str, float] = {
    "software": 0.13,
    "travel": 0.09,
    "meals": 0.21,
    "utilities": 0.08,
    "payroll": 0.12,
    "rent": 0.07,
    "office_supplies": 0.15,
    "other": 0.15,
}

# Head merchants (name, weight). Several names are deliberately ambiguous and appear under more
# than one category (AMAZON MKTPLACE, APPLE.COM/BILL), or collide with a keyword of another
# category (DELTA DENTAL, UNITED WAY, GOOGLE ADS).
HEAD: dict[str, list[tuple[str, int]]] = {
    "software": [
        ("GITHUB", 10),
        ("SLACK", 9),
        ("ZOOM.US", 8),
        ("NOTION LABS", 6),
        ("ATLASSIAN", 6),
        ("FIGMA", 5),
        ("ADOBE CREATIVE", 8),
        ("DROPBOX", 6),
        ("MICROSOFT 365", 9),
        ("QUICKBOOKS ONLINE", 6),
        ("MAILCHIMP", 4),
        ("DIGITALOCEAN", 9),
        ("CLOUDFLARE", 8),
        ("DATADOG", 3),
        ("1PASSWORD", 3),
        ("HEROKU", 3),
        ("AWS EMEA", 10),
        ("GOOGLE WORKSPACE", 7),
        ("APPLE.COM/BILL", 6),
        ("AMAZON WEB SERVICES", 7),
        ("LINEAR APP", 3),
        ("ZAPIER", 4),
        ("TWILIO", 3),
        ("ADS MANAGER PRO", 3),
    ],
    "travel": [
        ("DELTA AIR LINES", 9),
        ("UNITED AIRLINES", 8),
        ("SOUTHWEST AIR", 7),
        ("MARRIOTT", 6),
        ("HILTON", 6),
        ("HYATT", 4),
        ("AIRBNB", 5),
        ("UBER TRIP", 9),
        ("LYFT RIDE", 6),
        ("HERTZ", 4),
        ("ENTERPRISE RENT-A-CAR", 3),
        ("EXPEDIA", 4),
        ("AMTRAK", 4),
        ("COSTCO GAS", 3),
        ("TRAVEL INSURANCE", 3),
        ("AWS SUMMIT TRAVEL", 2),
    ],
    "meals": [
        ("STARBUCKS", 9),
        ("BLUE BOTTLE", 5),
        ("CHIPOTLE", 7),
        ("DOORDASH", 8),
        ("GRUBHUB", 5),
        ("MCDONALDS", 6),
        ("PANERA", 5),
        ("DOMINOS PIZZA", 4),
        ("SUBWAY", 4),
        ("UBER EATS", 7),
        ("LUIGIS PIZZA", 3),
        ("CORNER CAFE", 4),
        ("GOLDEN GRILL", 3),
        ("SUSHI HOUSE", 3),
        ("DUNKIN", 4),
        ("PEETS COFFEE", 4),
        ("COSTCO FOOD COURT", 3),
        ("MARRIOTT LOBBY BAR", 3),
    ],
    "utilities": [
        ("PG&E", 7),
        ("COMCAST BUSINESS", 8),
        ("VERIZON WIRELESS", 8),
        ("AT&T", 6),
        ("CON EDISON", 5),
        ("SPECTRUM", 5),
        ("CITY WATER DEPT", 5),
        ("STATE ELECTRIC CO", 5),
        ("METRO GAS CO", 4),
        ("WASTE MANAGEMENT", 5),
        ("T-MOBILE", 4),
    ],
    "payroll": [
        ("GUSTO", 10),
        ("ADP PAYROLL", 10),
        ("PAYCHEX", 8),
        ("RIPPLING", 6),
        ("TRINET", 4),
        ("JUSTWORKS", 4),
        ("OYSTER HR", 2),
        ("DEEL", 2),
    ],
    "rent": [
        ("MAIN ST REALTY", 6),
        ("BAYVIEW PROPERTIES", 6),
        ("OAKWOOD LEASING", 5),
        ("CITY CENTER MGMT", 4),
        ("WEWORK", 5),
        ("REGUS", 4),
    ],
    "office_supplies": [
        ("STAPLES", 9),
        ("OFFICE DEPOT", 8),
        ("AMAZON MKTPLACE", 10),
        ("ULINE", 5),
        ("IKEA", 3),
        ("BEST BUY", 5),
        ("COSTCO WHSL", 5),
        ("TARGET", 3),
        ("WB MASON", 3),
        ("PAPER SOURCE", 3),
        ("PIZZA BOX SUPPLY", 3),
        ("ELECTRIC SUPPLY CO", 3),
        ("LEGAL PAD OUTLET", 3),
        ("FEDEX OFFICE PRINT", 4),
    ],
    "other": [
        ("GOOGLE ADS", 8),
        ("FACEBK ADS", 6),
        ("LINKEDIN ADS", 3),
        ("HARTFORD INSURANCE", 4),
        ("SMITH LEGAL LLP", 4),
        ("USPS", 4),
        ("FEDEX", 4),
        ("UPS STORE", 3),
        ("STATE DMV", 2),
        ("BANK FEE", 3),
        ("AMAZON MKTPLACE", 4),
        ("DELTA DENTAL", 2),
        ("UNITED WAY", 2),
        ("APPLE.COM/BILL", 2),
        ("COSTCO MEMBERSHIP", 3),
        ("TARGET GIFT CARDS", 2),
        ("GRILL REPAIR SERVICE", 3),
        ("PIZZA FRANCHISE FEES", 2),
        ("WATER COOLER RENTAL", 4),
        ("AWS TRAINING COURSE", 3),
        ("EXPEDIA PARTNER FEE", 2),
    ],
}

# Tail words: category-flavoured tokens that no rule's keyword list contains. A rule other than a
# keyword rule can still label such rows, which is how the end model learns them.
TAIL: dict[str, list[str]] = {
    "software": [
        "CODEBASE",
        "DEVTOOLS",
        "BYTEWORKS",
        "CLOUDDESK",
        "APPSTACK",
        "LOGSTREAM",
        "PIXELFORGE",
        "API HOST",
    ],
    "travel": [
        "SKYWAYS",
        "ROAD TRIP",
        "AIRPORT PARKING",
        "TRAVELODGE",
        "JETSTREAM CHARTER",
        "BAGGAGE CLAIM",
        "TOLL ROAD",
        "RAILWAYS",
    ],
    "meals": [
        "TAQUERIA",
        "BISTRO",
        "BBQ SMOKEHOUSE",
        "NOODLE BAR",
        "DINER",
        "DELI",
        "BAGEL",
        "KITCHEN",
        "BAKERY",
        "FOOD TRUCK",
    ],
    "utilities": [
        "TELECOM",
        "BROADBAND",
        "FIBER NET",
        "POWER AND LIGHT",
        "SEWER DISTRICT",
        "MUNICIPAL SERVICES",
        "ENERGY COOP",
        "DATA LINES",
    ],
    "payroll": [
        "WAGE RUN",
        "STAFF PAY",
        "TEAM SALARY",
        "HR BATCH",
        "WORKFORCE PAY",
        "EMPLOYEE PAY",
        "SALARY BATCH",
    ],
    "rent": [
        "SUITE LEASE",
        "OFFICE PARK",
        "LANDLORD TRUST",
        "TENANT SERVICES",
        "BUILDING OWNERS",
        "TOWER HOLDINGS",
    ],
    "office_supplies": [
        "PAPER",
        "PEN AND INK",
        "DESK WORLD",
        "OFFICE FURNITURE",
        "TONER",
        "SUPPLY CO",
        "BINDER",
        "PRINT SHOP",
    ],
    "other": [
        "CONSULTING",
        "GENERAL SERVICES",
        "ASSOCIATES",
        "HOLDINGS",
        "ENTERPRISES",
        "TRADING CO",
        "SOLUTIONS GROUP",
        "PARTNERS LLP",
    ],
}

GENERIC_NAMES = [
    "ACME TRADING",
    "J&K ENTERPRISES",
    "PREMIER SERVICES",
    "UNIVERSAL CORP",
    "NORTHSTAR GROUP",
    "BLUE RIVER CO",
    "SUMMIT VENTURES",
    "PINNACLE LLC",
]
SURNAMES = [
    "SMITH",
    "GARCIA",
    "CHEN",
    "PATEL",
    "KIM",
    "OLSEN",
    "ROSSI",
    "NGUYEN",
    "BROWN",
    "KHAN",
    "LOPEZ",
    "WALSH",
]
CITIES = [
    "SAN JOSE CA",
    "AUSTIN TX",
    "DENVER CO",
    "BOSTON MA",
    "SEATTLE WA",
    "CHICAGO IL",
    "MIAMI FL",
]

# Probability that a merchant is a tail merchant, per category.
P_TAIL: dict[str, float] = {
    "software": 0.42,
    "travel": 0.42,
    "meals": 0.52,
    "utilities": 0.40,
    "payroll": 0.35,
    "rent": 0.45,
    "office_supplies": 0.42,
    "other": 0.50,
}
P_GENERIC = 0.10  # a name that says nothing about the category
P_TYPO = 0.05  # one character deleted from the name
P_FAVOURITE = 0.7  # a business reuses its own favourite merchants this often

PREFIXES = ("SQ *", "POS ", "PAYPAL *", "")
P_PREFIX: dict[str, tuple[float, float, float, float]] = {
    "software": (0.01, 0.01, 0.11, 0.87),
    "travel": (0.04, 0.02, 0.06, 0.88),
    "meals": (0.26, 0.06, 0.01, 0.67),
    "utilities": (0.01, 0.01, 0.01, 0.97),
    "payroll": (0.00, 0.00, 0.01, 0.99),
    "rent": (0.01, 0.01, 0.01, 0.97),
    "office_supplies": (0.05, 0.14, 0.05, 0.76),
    "other": (0.06, 0.06, 0.09, 0.79),
}

# MCC codes per category with weights. Overlaps are deliberate: software is sold under retail MCCs
# (5732, 5999) and a network-services MCC (4816), delivery meals under the taxi MCC (4121).
MCC: dict[str, list[tuple[int, float]]] = {
    "software": [
        (7372, 0.30),
        (7371, 0.10),
        (5734, 0.25),
        (5732, 0.12),
        (5999, 0.08),
        (4816, 0.10),
        (7399, 0.05),
    ],
    "travel": [
        (3007, 0.10),
        (3058, 0.08),
        (3501, 0.12),
        (3503, 0.08),
        (4111, 0.07),
        (4121, 0.12),
        (4511, 0.13),
        (4722, 0.08),
        (7011, 0.10),
        (7512, 0.07),
        (5541, 0.05),
    ],
    "meals": [
        (5812, 0.55),
        (5814, 0.25),
        (5811, 0.05),
        (5813, 0.03),
        (5462, 0.05),
        (5499, 0.04),
        (4121, 0.03),
    ],
    "utilities": [
        (4900, 0.35),
        (4814, 0.25),
        (4899, 0.10),
        (4816, 0.05),
        (7389, 0.05),
        (6513, 0.02),
        (9399, 0.18),
    ],
    "payroll": [(7361, 0.25), (8999, 0.20), (6012, 0.20), (6051, 0.10), (7399, 0.15), (7392, 0.10)],
    "rent": [
        (6513, 0.55),
        (6552, 0.10),
        (7011, 0.05),
        (8999, 0.10),
        (6012, 0.05),
        (7299, 0.10),
        (5999, 0.05),
    ],
    "office_supplies": [
        (5111, 0.25),
        (5943, 0.25),
        (5712, 0.10),
        (5732, 0.15),
        (5999, 0.10),
        (5310, 0.05),
        (5411, 0.05),
        (5399, 0.05),
    ],
    "other": [
        (7299, 0.15),
        (7392, 0.15),
        (7399, 0.10),
        (8111, 0.10),
        (6300, 0.10),
        (4215, 0.08),
        (9399, 0.10),
        (5999, 0.07),
        (7311, 0.15),
    ],
}

# Log-normal amounts (median, sigma) per category. Software is a mixture: 15% of its charges are
# cheap app subscriptions, which an `amount < 15` rule catches as if they were meals.
AMOUNT: dict[str, tuple[float, float]] = {
    "software": (70.0, 0.8),
    "travel": (320.0, 0.85),
    "meals": (24.0, 0.6),
    "utilities": (140.0, 0.5),
    "payroll": (9000.0, 0.45),
    "rent": (2400.0, 0.4),
    "office_supplies": (60.0, 0.9),
    "other": (110.0, 1.0),
}
APP_SUBSCRIPTION = (0.15, (9.0, 0.35))  # (share of software, (median, sigma))

# Probability that a non-recurring transaction lands on a weekend.
P_WEEKEND: dict[str, float] = {
    "software": 0.10,
    "travel": 0.25,
    "meals": 0.72,
    "utilities": 0.10,
    "payroll": 0.0,
    "rent": 0.10,
    "office_supplies": 0.10,
    "other": 0.12,
}

# Recurring series (3-6 consecutive monthly charges, same merchant, same amount, same day).
P_RECURRING: dict[str, float] = {"software": 0.45, "utilities": 0.60, "rent": 0.80}
DAY_CHOICES: dict[str, tuple[list[int], list[float] | None]] = {
    "rent": ([1, 2, 3, 5], [0.55, 0.20, 0.15, 0.10]),
    "software": (list(range(1, 21)), None),
    "utilities": (list(range(8, 29)), None),
}

# Share of transactions whose MCC code no shipped rule maps (so the rules abstain on it).
P_MCC_UNLISTED = 0.62
UNLISTED_MCC = [
    5200,
    5251,
    5300,
    5651,
    5921,
    5965,
    5969,
    7230,
    7298,
    7922,
    7991,
    8062,
    8099,
    8398,
    8661,
]
